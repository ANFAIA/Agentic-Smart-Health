"""`uos-export-agent`: `TwinSnapshot` → `.uos`. El sexto canal de exportacion.

**Que aporta sobre los otros cinco.** Los demas materializan UNA cosa —la malla, el campo,
el compuesto, el paquete del visor, el render—. Este empaqueta el caso entero con sus
relaciones declaradas: que asset viene de que visita, en que frame vive cada uno, y con
que transformada se alinean. Es la diferencia entre entregar ficheros y entregar una
escena.

**El frame canonico es el ESCANER, no el CBCT** (§3.2), y eso invierte lo que
hace el pipeline. Aqui se trabaja centrado en el CBCT porque es donde vive el campo
gaussiano; UOS pone el escaner de hub porque es la geometria de referencia de un caso
dental —la mide un escaner optico con exactitud de micras, no un volumen de 0,3 mm—. La
inversion se hace aqui, en el borde, y se DECLARA como registracion en vez de reescribir
nada: el `.uos` lleva `reg.ct_to_ios` con su matriz, su metodo y su error.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
from core_schemas import ColumnaCampo, Derivation, ModalityStatus, TwinSnapshot
from export_agents.base import BaseExportAgent, ExportOutput, sin_rutas
from export_agents.field import esquema_de_propiedades

from uos.auditoria import (
    append_audit,
    build_records,
    record_image_encoding,
    record_mesh_precision,
)
from uos.clinico import OBSERVATIONS, clinical_layer, colour_layer, huellas
from uos.contenedor import (
    asset_de,
    asset_de_bytes,
    asset_de_directorio,
    json_de,
    partes_y_rango,
    ruta_uos,
    write_uos,
)
from uos.contradicciones import compare_sources, review_reasons
from uos.derivados import (
    INVESTIGACIONAL,
    SEG_GAUSSIANAS,
    SEG_GAUSSIANAS_META,
    SEGMENTACION,
    SEGMENTACION_META,
    codifica_etiquetas,
    completa_sidecars,
    meta_segmentacion,
    separa_region_id,
    sha256_de_fichero,
)
from uos.escena import (
    MEDIA_GLB,
    DensityReading,
    GSNode,
    build_glb,
    columnas_de,
    lee_stl_binario,
    lleva_densidad,
)
from uos.ficha import (
    RECORD,
    Record,
    identifying,
    name_files,
    prefill,
    problems,
    ready,
    to_json,
)
from uos.ficha.falta import facts, missing, notices
from uos.fidelidad import Process
from uos.identificadores import (
    ESQUEMA_RECORD,
    EXT_RECORD,
    LECTURA_DE_DENSIDAD,
    PERFIL_TWIN_FITTED,
    normaliza_perfil,
)
from uos.manifiesto import (
    MEDIA_TYPE,
    UOS_VERSION,
    Acquisition,
    AssetKind,
    Consent,
    Deidentification,
    Extension,
    FHIRResource,
    Frame,
    Manifest,
    OcclusionRecord,
    PHIState,
    Projection,
    Provenance,
    PurposeOfUse,
    Registration,
    RegistrationFitness,
    Regulatory,
    Subject,
    Tool,
    Visit,
)
from uos.procedencia import CHAIN, de_otro_paciente, encadena, lee_version_previa
from uos.vistas import VIEWS, View, build_views
from uos.volumen import (
    SIDECAR,
    describe_series,
    fecha_del_estudio,
    identificables_en,
    marco_de_referencia,
    nombres_con_palabras,
    sin_geometria,
)

# A que recurso FHIR R4 corresponde cada clase de asset (§4.24). El conector con el PMS
# —Open Dental primero— necesita saber QUE crear, y eso se puede decir sin servidor.
#
# ⚠️ Lo que NO se declara es una referencia concreta, como `ImagingStudy/is-9911`: este caso no
# ha pasado por ningun PMS y no hay identificador que citar. Inventar uno haria que un conector
# intentara resolverlo. Se afirma el tipo, que es verdad hoy, y se deja `resource` vacio.
_RECURSO = {
    AssetKind.IMAGE2D: ("Media", "clinical photograph; `Media` is the resource for images that "
                        "are not DICOM"),
    AssetKind.VOLUME: ("ImagingStudy", "DICOM series"),
    AssetKind.MESH_GS_SCENE: (
        "DocumentReference",
        "3D mesh or Gaussians: FHIR R4 has no resource for dental geometry, and `Media` is for "
        "photo, video and audio. `DocumentReference` is the generic envelope for clinical "
        "binaries, which is what they are",
    ),
    AssetKind.DOCUMENT: ("DocumentReference", "a report or another document of the case"),
    AssetKind.DERIVED_SEG: (
        "Observation", "output of a model: not an acquisition but a reading of one"),
}

#: El modelo que puso los números de diente del escaneo.
SEGMENTADOR = "ash-seg-teeth"

FRAME_IOS = "frame.ios_master"
FRAME_CBCT = "frame.ct_001"
# Lo que vive en el marco del CBCT, o sale de algo que vive en el: sin registracion no entra.
ASSETS_DEL_CBCT = frozenset({"asset.ct_001", "asset.field", "asset.field_fit"})

_MEDIA = {
    ".stl": "model/stl",
    ".obj": "model/obj",
    ".ply": "model/ply",  # no está en la lista de IANA: un PLY no tiene tipo registrado
    ".glb": "model/gltf-binary",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".pdf": "application/pdf",
    ".txt": "text/plain",
    ".md": "text/markdown",
}


def _calidad_frontera(malla: Any, etq: Any) -> dict[int, dict] | None:
    """Por pieza, si su recorte esta dentro de lo que hacen las etiquetas de experto.

    Devuelve `None` si no se puede calcular, que es distinto de «todas mal»: el sidecar no
    declara el bloque en vez de declararlo vacio.
    """
    try:
        import numpy as _np
        from analysis_agents.frontera import calidad_por_pieza

        caras = _np.asarray(malla.get("faces"))
        if caras is None or caras.size == 0:
            return None
        return calidad_por_pieza(_np.asarray(malla["positions"], float), caras, etq)
    except Exception:
        return None


#: El papel de la capa de apariencia: entrenada, o con los pixeles de las fotos.
APARIENCIA_ENTRENADA = "real appearance trained with gsplat"
APARIENCIA_DE_FOTOS = "real appearance projected from the photographs"


def _splats_khr(ruta_ply: Path, columnas: Any, ganancia: float = 1.0,
                nombre: str = APARIENCIA_ENTRENADA) -> Any:
    """El PLY de apariencia leido y convertido a las convenciones de `KHR_gaussian_splatting`.

    `ganancia` es lo que el relieve del grado 1 aclara una cara que mira a la camara. La serie
    entera sale dividida por ella: asi esa cara enseña su color en cualquier programa, sepa o no
    lo que es un `.uos`. Para leer el color hay que deshacerlo (`color_gain` del descriptor).

    ⚠️ **Se lee el FICHERO recien escrito, no los arrays del almacen**, asi que la primitiva del
    glTF y el PLY que queda al lado del `.uos` salen de los mismos numeros.
    Reconstruirlo de `params` volveria a pasar por las correcciones de
    normalizacion de Blender, y basta que una se aplique dos veces —o ninguna— para que la
    nube salga 32 veces mas pequeña con el descriptor afirmando milimetros. Ya pasó.

    ⚠️ **Y las unidades se PREGUNTAN al esquema, columna a columna.** La extension exige
    opacidad lineal en `[0,1]` y escala lineal no negativa; nuestro PLY las guarda en logit
    y en logaritmo. Cual es cual lo dice el descriptor (`unit: "logit"`, `unit: "log(mm)"`),
    no una lista de nombres escrita aqui: la primera version de este tipo de conversion
    transformaba `scale_0..2` porque «las escalas son tres» y reventaba en cuanto el
    descriptor traia una sola.

    ⚠️ `columnas` es la LISTA de columnas —lo que devuelve `esquema_apariencia`— y se acepta
    tambien el descriptor entero que la contiene. Esta escrito pidiendo un `dict` con clave
    `columns` y recibia la lista: el `AttributeError` resultante no lo cogia ningun `except`
    de aqui y tumbaba la exportacion ENTERA, con el gate diciendo solo «uos-export-agent
    fallo». Que reviente es correcto —un contenedor a medias seria peor— pero que reviente
    por una forma de argumento no lo es.
    """
    import numpy as np

    from uos.escena import SplatsKHR, escala_color

    crudo = ruta_ply.read_bytes()
    fin = crudo.index(b"end_header\n") + len(b"end_header\n")
    tipos = {"float": "<f4", "double": "<f8", "int": "<i4", "uint": "<u4",
             "short": "<i2", "ushort": "<u2", "char": "<i1", "uchar": "<u1"}
    n = 0
    campos: list[tuple[str, str]] = []
    for linea in crudo[:fin].decode("ascii", "replace").splitlines():
        if linea.startswith("element vertex"):
            n = int(linea.split()[-1])
        elif linea.startswith("property "):
            _, tipo, nom = linea.split()
            campos.append((nom, tipos[tipo]))
    tabla = np.frombuffer(crudo, np.dtype(campos), count=n, offset=fin)
    col = {nom: np.asarray(tabla[nom], np.float64) for nom, _ in campos}
    esquema = columnas.get("columns", []) if isinstance(columnas, dict) else (columnas or [])
    for c in esquema:
        # ⚠️ **La misma columna llega con dos nombres de campo segun de donde venga**, y
        # asumir uno costo dos exportaciones muertas: `esquema_apariencia` devuelve objetos
        # `ColumnaCampo` con atributos en castellano (`nombre`, `unidad`) y el sidecar que
        # acaba en el `.uos` los serializa en ingles (`name`, `unit`). Son la misma
        # informacion y este conversor tiene que poder leer las dos, porque las dos existen
        # y las dos llegan aqui.
        nom_col = c["name"] if isinstance(c, dict) else getattr(c, "nombre", None)
        unidad = (c.get("unit") if isinstance(c, dict) else getattr(c, "unidad", "")) or ""
        if nom_col not in col:
            continue
        # La convencion viaja en la UNIDAD y no en un campo aparte: `logit` para la
        # opacidad, `log(mm)` para las escalas. Ver `esquema_apariencia`.
        if unidad == "logit":
            col[nom_col] = 1.0 / (1.0 + np.exp(-col[nom_col]))
        elif unidad.startswith("log"):
            col[nom_col] = np.exp(col[nom_col])

    apila = lambda *ns: np.stack([col[x] for x in ns], 1)  # noqa: E731
    # ⚠️ El cuaternion cambia de ORDEN, no de valor. El PLY INRIA lo guarda `(w,x,y,z)` y
    # glTF lo quiere `(x,y,z,w)`. Escribirlo tal cual no revienta: coloca cada elipse
    # girada, que es exactamente el tipo de fallo que nadie ve hasta que mira de cerca.
    rot = apila("rot_1", "rot_2", "rot_3", "rot_0")
    largo = np.linalg.norm(rot, axis=1, keepdims=True)
    rot = np.divide(rot, largo, out=np.zeros_like(rot), where=largo > 0)

    sh1 = None
    if all(f"f_rest_{k}" in col for k in range(9)):
        # Grado 1: tres coeficientes, cada uno RGB. El PLY los guarda por canal —los tres
        # de rojo, los tres de verde, los tres de azul— y la extension los quiere por
        # coeficiente, asi que hay que trasponer y no solo recortar.
        crudo_sh1 = np.stack([col[f"f_rest_{k}"] for k in range(9)], 1).reshape(-1, 3, 3)
        sh1 = np.transpose(crudo_sh1, (0, 2, 1))
    sh0 = apila("f_dc_0", "f_dc_1", "f_dc_2")
    if sh1 is not None and ganancia != 1.0:
        sh0, sh1 = escala_color(sh0, 1 / ganancia), sh1 / ganancia

    return SplatsKHR(
        posiciones=apila("x", "y", "z").astype(np.float32),
        rotacion=rot.astype(np.float32),
        escala=apila("scale_0", "scale_1", "scale_2").astype(np.float32),
        opacidad=col["opacity"].astype(np.float32),
        sh0=sh0.astype(np.float32),
        sh1=None if sh1 is None else sh1.astype(np.float32),
        # La oclusion y las normales viajan si el PLY las trae. Sin `ao` el visor dibuja la
        # arcada sin sombreado; sin normales no pasa nada al dibujar —el relieve ya esta en
        # el grado 1— pero se pierde el dato con el que se calculo.
        ao=(col["ao"].astype(np.float32) if "ao" in col else None),
        normales=(apila("nx", "ny", "nz").astype(np.float32)
                  if all(k in col for k in ("nx", "ny", "nz")) else None),
        nombre=nombre,
    )


def _texto(artefacto: Any, clave: str) -> str | None:
    """Un texto que va en el artefacto de la apariencia, donde todo son arrays."""
    valor = artefacto.get(clave)
    return None if valor is None else np.asarray(valor, dtype=np.uint8).tobytes().decode()


def _en_otras_unidades(unidades: str | None) -> str:
    """Por que no entra una capa que no esta en milimetros. Convertirla exigiria una escala
    que el fichero no trae; meterla tal cual la pinta como una mota en el origen."""
    return f"su fichero dice estar en {unidades!r} y el contenedor va en mm (§3.2)"


def _lectura(perfil: str, campo: dict[str, Any]) -> dict[str, Any]:
    """El bloque `density` del descriptor de una capa: cómo se lee y qué gris es cada valor."""
    if perfil not in LECTURA_DE_DENSIDAD:
        return {}
    rango = campo.get("hu_range")
    return {"density": DensityReading(
        reading=LECTURA_DE_DENSIDAD[perfil],
        grey_range=None if rango is None else (float(rango[0]), float(rango[1])),
    ).model_dump(mode="json", exclude_none=True)}


def _columna(c: ColumnaCampo) -> dict[str, Any]:
    """Una columna de una capa de gaussianas, como la declara su `.gs.json`."""
    return {"name": c.nombre, "unit": c.unidad, "scale": c.escala,
            "measured": c.medido, "derived_from": c.derivado_de,
            "meaning": c.significado, "vocabulary": c.vocabulario}


class UOSExportAgent(BaseExportAgent):
    """Empaqueta el twin como Unified Oral Scene.

    ⚠️ **Referencia, no transcodifica** (§1.2). Los originales no se tocan ni viajan: el
    manifiesto los nombra por el `sha256` de sus bytes (§3.4.3). Es lo que permite decir que
    el contenedor no degrada nada, y a quien tenga un original, comprobar que es el de este
    caso sin confiar en nosotros.
    """

    name = "uos-export-agent"
    version = "0.28.0"

    def __init__(self, store: Any, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.store = store

    def _export(  # type: ignore[override]
        self,
        snapshot: TwinSnapshot,
        destination: Path,
        *,
        pseudonimo: str | None = None,
        # El seudonimo se calculo con una sal que conoce cualquiera (la de desarrollo).
        sal_publica: bool = False,
        malla: Path | None = None,
        escena_gs: Path | None = None,
        campo: Path | None = None,
        imagenes: list[Path] | None = None,
        # ⚠️ **Los informes del caso, tal como llegaron.** Antes NO viajaba ninguno: el
        # `report-agent` los leia, sacaba lo que podia y el PDF se quedaba fuera. Para un
        # informe tabulado eso casi no se nota —la transcripcion lleva lo que decia—, pero
        # para uno ESCANEADO se pierde entero: el gate dice «hay un PDF que nadie pudo
        # leer» y el documento no esta en ninguna parte para que alguien lo lea.
        #
        # El caso que lo destapo: un pasaporte de implantes escaneado, con tres implantes
        # (marca, referencia, lote, fecha y posicion FDI) que NO aparecen en ningun otro
        # documento del caso. Era la unica constancia, y se caia — ni dentro ni declarado.
        #
        # Se declaran como todo original adquirido: por su `sha256`, y los custodia otro
        # sistema. Lo que se arregla aqui no es que viajen —no viaja ninguno—, es que
        # EXISTAN en el manifiesto.
        informes: list[Path] | None = None,
        motivos: list[str] | None = None,
        # Los ficheros del caso, para reconocer su ruta en los motivos y quitarla.
        entradas: Sequence[Path] = (),
        etiquetas_ios: Any | None = None,
        modelo_segmentacion: Path | None = None,
        # El sha256 de esos pesos, si el llamante lo tiene y no el fichero. Gana sobre
        # `modelo_segmentacion`. Sin ninguno de los dos, `weights_sha256` va a null.
        pesos_segmentacion_sha256: str | None = None,
        # El sha256 de los pesos que dijeron qué puntos del CBCT son diente, y si su número es el
        # del diente del escaneo que tienen al lado.
        pesos_campo_sha256: str | None = None,
        campo_con_numeros_del_escaner: bool = False,
        # Lo que hizo `analysis_agents.frontera.ancla_al_pliegue` por pieza. Viaja al
        # sidecar de `derived/seg_teeth`; `None` = no se ejecuto.
        margen_gingival: dict[str, Any] | None = None,
        # La lista de piezas con la que se numeró el escáner (`analysis_agents.denticion`)
        # y sus conflictos. Mismo sidecar; `None` = se numeró sin lista.
        denticion: dict[str, Any] | None = None,
        # Si las etiquetas del escáner son las que escribió el modelo, y los dientes cuyo borde
        # corrigió una persona (`analysis_agents.correccion`). Mismo sidecar; `None` = nadie lo ha
        # comprobado.
        estado_etiquetas: str | None = None,
        correcciones: dict[str, Any] | None = None,
        # Version declarada del segmentador. `None` -> el sidecar dice `null`.
        version_segmentador: str | None = None,
        cbct: Path | None = None,
        # ⚠️ **Perfil ligero: los originales se DECLARAN y no viajan.** El `.uos` sale con
        # el campo gaussiano, la escena y el manifiesto; el STL del escaner y la serie
        # DICOM quedan como assets `external`, con su `uri` logica y su `sha256`, y quien
        # los custodia es otro sistema.
        #
        # Lo que cambia es la garantia, no la forma: con ellos dentro el contenedor afirma
        # «el DICOM que sale es el que entro» y el validador lo comprueba; sin ellos afirma
        # «se el hash de lo que deberia haber ahi». Sigue siendo auditable y ya NO cumple el
        # ⚠️ **Ningun fichero original viaja dentro. Es el formato, no un perfil.**
        # El encargo del proyecto es «regenerar ficheros STL e imagenes a partir del Digital
        # Twin»: regenerar, no transportar. Un contenedor que lleva el escaner dentro no
        # demuestra reversibilidad —demuestra que sabe copiar un fichero—, y ademas
        # multiplica su peso por lo que ya esta representado en el gemelo.
        #
        # Lo que viaja de cada original es su DIRECCION DE CONTENIDO: `uri` pasa a ser
        # `sha256:<hex>` y `external` a `true`. Quien reciba el contenedor puede comprobar
        # que el fichero que le den es exactamente el que se ingirio, sin que el fichero
        # tenga que estar dentro.
        #
        # ⚠️ **Perfil de solo gaussianas: fuera tambien la malla convertida.** `scene.glb`
        # no es un original —es presentacion, el STL convertido a float32— pero sigue
        # siendo una malla, y la decision de producto es que el contenedor lleve el campo
        # gaussiano y el manifiesto.
        #
        # Tiene una consecuencia que hay que ver antes de activarlo: `derived/seg_teeth`
        # indexa los VERTICES de esa malla. Sin ella, esa segmentacion no indexa nada, asi
        # que tampoco viaja — el FDI tiene que ir entonces por gaussiana, en el propio
        # campo. Por eso las dos cosas van juntas y no por separado.
        sin_malla: bool = False,
        previo: Path | None = None,
        # Quien calculo la registracion, para su `operator` (§4.4). Lo sabe el orquestador
        # —tiene la salida de la fusion geometrica— y este agente no puede deducirlo.
        registrador: str | None = None,
        # Y como la calculo, para el `method`.
        metodo_registro: str = "icp_surface",
        # El campo ajustado (gaussian-engine) y su informe de ajuste. Va APARTE en el
        # `.uos` como `asset.field_fit`, sin sustituir la semilla del snapshot.
        # `campo_ajustado` es un ref (hash/URI del almacén); `ajuste` es un dataclass
        # `Ajuste` con `rmse_hu`, `rmse_hu_por_region`, `compresion`.
        campo_ajustado: str | None = None,
        ajuste: Any | None = None,
        # El descriptor del campo ajustado (dict plano, construido fuera de este paquete
        # para no acoplarlo a `gaussian_engine`). Se vuelca tal cual en el sidecar.
        campo_ajustado_descriptor: dict | None = None,
        process_records: dict[str, Process] | None = None,
        # La ficha del caso (`uos.ficha.read_record`): lo que rellenó una persona. De ella
        # salen también `purpose_of_use` y `subject.consent`. `None` = el caso no la lleva.
        ficha: Record | None = None,
    ) -> ExportOutput:
        if not pseudonimo:
            # ⚠️ **No se cae al `acquisition_id`**, y es deliberado: ese identificador sale
            # del nombre del directorio del caso, que en un sistema real lleva el nombre
            # del paciente o su numero de historia. Un seudonimo por defecto que resulta
            # ser el dato identificable es peor que no tener seudonimo, porque el
            # `phi_state` diria `pseudonymized` mintiendo.
            return self._outcome(
                ModalityStatus.FAILED,
                detail=(
                    "No se aporto seudonimo del paciente: ni se dio su identificador ni el "
                    "CBCT trae uno que valga. UOS declara `phi_state`, y declararlo "
                    "`pseudonymized` sin un seudonimo de verdad seria afirmar algo falso "
                    "sobre datos identificables."
                ),
                format="uos",
            )
        if malla is None or not malla.exists():
            # UOS-Core exige `mesh_gs_scene`, y sin malla no hay frame canonico: el hub
            # geometrico ES el escaner. Sin el, todo lo demas queda sin ancla.
            return self._outcome(
                ModalityStatus.MISSING,
                detail=(
                    "Sin malla del escaner no hay frame canonico que declarar: en UOS el "
                    "hub geometrico es el escaner intraoral (§3.2). No se empaqueta."
                ),
                format="uos",
            )

        pesos_segmentador = pesos_segmentacion_sha256 or (
            None if modelo_segmentacion is None else sha256_de_fichero(modelo_segmentacion))
        visita = Visit(id="v1", date=snapshot.timestamp.date().isoformat(),
                        label="Baseline")
        ficheros: dict[str, Path] = {}
        extras_escena: dict[str, bytes | str] = {}
        aviso_derivados: list[str] = []
        rutas = [*entradas, malla, cbct, destination, ruta_uos(destination), previo,
                 escena_gs, *(imagenes or []), *(informes or []),
                 getattr(self.store, "root", None)]
        assets = []

        # ⚠️ El nombre del fichero NO viaja, tampoco el de la malla. Los de un proveedor
        # llevan identificadores: un escaner escribe algo como "0000 UpperJawScan", y ese
        # numero es el del caso en la clinica. Se nombra por su papel en la escena y la
        # trazabilidad la da el sha256, que es mas fuerte que un nombre.
        uri = f"scene/scan{malla.suffix.lower()}"
        # ⚠️ `document`, no `mesh_gs_scene` (§7): la escena es el `.glb`. Declarar tambien el
        # original como escena haria que un visor viera dos y no supiera cual montar.
        assets.append(asset_de(
            malla, uri, id_="asset.ios", kind=AssetKind.DOCUMENT, visit=visita.id,
            frame=FRAME_IOS, media_type=_MEDIA.get(malla.suffix.lower(), "model/stl"),
            # Una malla no dice cuándo se escaneó, y puede ser de otro día que el CBCT.
            acquisition=Acquisition(),
            external=True,
        ))
        # ⚠️ **La ESCENA, ademas del original.** `scene/scene.glb` es el escaneo convertido a
        # glTF, y el original se queda declarado (§5.1). Hace falta porque un STL no puede
        # llevar ni indices ni atributos, ni se le pueden colgar las gaussianas. Se construye
        # desde la malla INGERIDA para que el orden de vertices —y con el las etiquetas— se
        # conserve (§5.3).
        # ⚠️ **La registracion se calcula ANTES que la escena**, y no es un detalle de
        # orden: el §5.2 pide que la relacion GS→malla vaya codificada como `matrix` del
        # nodo de gaussianas colgado bajo el de la malla. Sin la transformada no se puede
        # construir la escena, solo un `.glb` con la malla suelta.
        registros = self._registros(snapshot, registrador, metodo_registro)
        # Sin la posición de sus cortes o sin el tamaño del píxel, la ingesta ya no carga la serie.
        # Antes los suponía, a 1 mm, y con eso se hacían el campo y el registro: los de entonces
        # tampoco valen.
        falta = sin_geometria(cbct) if cbct is not None and cbct.is_dir() else None
        if falta:
            registros = []
        al_canonico = registros[0].transform_4x4_row_major if registros else None
        # ⚠️ **Sin registracion, del CBCT no entra NADA: ni la serie ni el campo.** Un asset
        # cuyo frame no conecta con el canonico invalida el manifiesto, y con razon: un visor
        # no sabria donde ponerlo. La serie ya se quedaba fuera (mas abajo) y el campo no, asi
        # que un caso con escaner y CBCT sin registrar no escribia ningun `.uos` y se perdian
        # la malla, las fotos y la capa clinica, que estaban bien.
        # Lo que se queda sin viajar, en dos palabras cada cosa: va en la nota de la cadena.
        fuera: list[str] = []
        if not registros:
            sin_sitio = {que: en for que, en, hay in (
                ("la serie DICOM", "the DICOM series", cbct is not None and cbct.is_dir()),
                ("el campo de densidad", "the density field",
                 campo is not None or campo_ajustado is not None),
            ) if hay}
            cbct = campo = campo_ajustado = None
            process_records = {k: v for k, v in (process_records or {}).items()
                               if k not in ASSETS_DEL_CBCT}
            if sin_sitio:
                por_que = "not registered"
                dicho = ("el snapshot no trae la transformada de la fusion, asi que su frame no "
                         "conecta con el canonico y un visor lo colocaria en cualquier sitio. "
                         "Registrar el escaner contra el CBCT lo desbloquea.")
                if falta:
                    por_que = f"no `{falta[0]}`"
                    dicho = f"{falta[1]}. Volver a exportar la serie en DICOM puede arreglarlo."
                if snapshot.gaussian_field_ref is None:
                    por_que = por_que if falta else "it could not be read"
                    # El motivo ya lo da la ingesta, y dicho dos veces parecerían dos problemas.
                    dicho = "la ingesta no lo ha podido cargar."
                fuera += [f"{en} ({por_que})" for en in sin_sitio.values()]
                aviso_derivados.append(
                    f"el CBCT NO viaja (se queda fuera: {' y '.join(sin_sitio)}): {dicho}")
        marco_campo = FRAME_CBCT
        if len(registros) > 1 and registros[1].id == "reg.ct_centered_to_ios":
            marco_campo = registros[1].source_frame
            al_canonico = registros[1].transform_4x4_row_major
        nodos_gs: list[GSNode] = []

        # ── Apariencia entrenada (gsplat contra fotos) ─────────────────────
        # El PLY INRIA con color real del paciente, entrenado contra renders de
        # Blender. Viaja como `asset.appearance`, en `derived/`: qué color lleva cada punto
        # depende de los números de diente que puso un modelo.
        # El esquema de columnas es INRIA (f_dc_*, opacity, scale en log), NO
        # el del campo de densidad — por eso pasamos `esquema_override`.
        #
        # ⚠️ **Los arrays en el almacén** (`means`, `quats`, `opacities`, `colors`)
        # no coinciden con las claves de `_escribe_ply` (`centers`, `rotations`,
        # `density`). Usamos `escribe_inria` que conoce el formato INRIA de
        # primera mano — el mismo que escribe el PLY en el pipeline.
        etiquetas_apariencia = None
        splats_khr = None
        descripcion_ap: dict[str, Any] = {}
        proceso_ap: Process | None = None
        # La red que leyo las fotos, si se han puesto sobre el escaneo: dice que pixeles son de
        # que diente.
        red_fotos: dict[str, Any] | None = None
        if (snapshot.apariencia_ref is not None and self.store is not None):
            try:
                from gaussian_engine.agente_apariencia import esquema_apariencia
                from gaussian_engine.apariencia import (
                    escribe_inria as _escribe_inria,
                )
                from gaussian_engine.apariencia import ganancia_de_frente
                datos_ap = self.store.load(snapshot.apariencia_ref)
                if "processing_json" in datos_ap:
                    proceso_ap = Process.model_validate_json(
                        np.asarray(datos_ap["processing_json"], dtype=np.uint8).tobytes(),
                    )
                if "fotos_proyectadas" in datos_ap:
                    from gaussian_engine.dientes_foto import MODELO

                    red_fotos = {"name": MODELO, "weights_sha256": (
                        None if proceso_ap is None else proceso_ap.weights_sha256)}
                # ⚠️ **El PLY se escribe y NO viaja: es un paso intermedio.** La capa de
                # apariencia va separada en `derived/appearance.glb` como primitiva
                # `KHR_gaussian_splatting`, y llevarla ademas como `.ply` suelto eran 12,5
                # MB duplicando un dato que ya esta ahi — con el riesgo clasico de dos
                # copias: que diverjan y nadie sepa cual manda.
                #
                # Se sigue escribiendo porque es de donde salen los numeros: `escribe_inria`
                # aplica las correcciones de normalizacion de Blender (`scan_scale`,
                # `scan_offset`) y reconstruirlas aparte seria tenerlas en dos sitios. El
                # fichero se queda en `destination` para inspeccion y no se declara como
                # asset.
                uri_ap = "scene/appearance.ply"
                destino_ap = destination / uri_ap
                destino_ap.parent.mkdir(parents=True, exist_ok=True)
                _escribe_inria(
                    destino_ap, datos_ap,
                    n_vistas=datos_ap.get("n_vistas", 0),
                    iteraciones=datos_ap.get("iteraciones", 0),
                )
                _u_ap, _n_ap, _props_ap = self._cabecera_ply(destino_ap)
                if _u_ap not in (None, "mm"):
                    raise ValueError(_en_otras_unidades(_u_ap))
                # ⚠️ El esquema se deriva de las propiedades QUE TRAE EL PLY recien
                # escrito, no de una lista fija. `escribe_inria` emite `region_id` solo
                # cuando hay segmentacion, y la lista fija no lo declaraba nunca: el
                # codigo FDI viajaba en los bytes y no en el sidecar.
                #
                # ⚠️ **`region_id` se cae aqui, y el descriptor tiene que caerse con el.**
                # La primitiva `KHR_gaussian_splatting` no lleva `_REGION_ID`: los codigos
                # van en `derived/seg_gaussians.appearance`. Declararlo igualmente
                # describiria una columna que el contenedor no lleva, que es exactamente el
                # fallo que este bloque arreglo la primera vez.
                # El esquema de LECTURA: describe el PLY entero, y solo sirve para que
                # `_splats_khr` sepa en que unidad viene cada columna (logit, log(mm)).
                # Dos maneras de hacerla: entrenada contra renders, o con el pixel de las fotos
                # en cada punto del escaneo (`gaussian_engine.apariencia_foto`).
                de_fotos = "fotos_proyectadas" in datos_ap
                papel_ap = APARIENCIA_DE_FOTOS if de_fotos else APARIENCIA_ENTRENADA
                esq_lectura = esquema_apariencia(_props_ap, proyectada=de_fotos)
                # El descriptor se COMPONE aqui y se escribe abajo, cuando ya se
                # sabe que columnas lleva la primitiva que viaja.
                def _descriptor(esq):
                    return self._descriptor_gs(
                        snapshot,
                        papel=papel_ap,
                        medido=False,
                        marco=FRAME_IOS,
                        # ⚠️ **La nota se LEE del PLY, no se escribe aqui.** Este literal
                        # describia el color como «un degradado de DOS tonos interpolado por
                        # altura z» mucho despues de que el color pasara a medirse corona a
                        # corona: la cabecera del fichero decia una cosa y su propio sidecar
                        # otra, y el panel del visor mostraba la vieja. Es el mismo fallo que
                        # ya se arreglo dos veces aqui —las unidades y el esquema— y la misma
                        # cura: quien describe, pregunta al fichero.
                        nota=self._nota_color_ply(destino_ap),
                        esquema_override=esq,
                        perfil_override="uos-gs-appearance/1.0",
                        # Del FICHERO, no de `datos_ap`: el optimizador divide y poda, asi que
                        # el numero de gaussianas escritas no es el de la semilla que se le dio.
                        n_primitives_override=(_n_ap or len(datos_ap["means"])),
                        unidades_override=_u_ap,
                )
                # ⚠️ **No hay `asset.apariencia` ni `GSNode`: la capa ES la primitiva.**
                # Habia las dos cosas —un `.ply` de 12,5 MB declarado como asset y un nodo
                # con `extras.uos_gs_uri` apuntandolo— porque era el fallback que el
                # borrador admitia mientras `KHR_gaussian_splatting` no estaba ratificada. Con
                # la primitiva dentro, mantenerlos seria llevar el mismo dato dos veces y
                # dejar que diverjan sin que nadie sepa cual manda.
                #
                # Lo que SI se conserva es el descriptor: sigue siendo donde se declara que
                # `region_id` es inferencia y no medida, que `f_dc` es color medido por
                # pieza y que `ao` es visualizacion. La extension no tiene donde decir nada
                # de eso, asi que cuelga de `asset.scene` como su `sidecar_uri`.
                # ⚠️ **La primitiva PRIMERO, y el descriptor derivado de ella.** El
                # descriptor se sacaba del PLY intermedio —que no viaja— asi que describia
                # otro fichero. Coincidian mientras la primitiva era copia fiel del PLY;
                # dejaron de coincidir con B-1 y se tapo con un filtro. Ahora se le
                # pregunta a lo que se envia, que es lo unico que un lector va a abrir.
                # Solo si lleva el relieve de este emisor: sin grado 1 no hay nada que compensar.
                ganancia = ganancia_de_frente() if "sh1" in datos_ap else 1.0
                try:
                    splats_khr = _splats_khr(destino_ap, esq_lectura, ganancia, papel_ap)
                except (KeyError, ValueError) as e:
                    splats_khr = None
                    aviso_derivados.append(
                        f"la apariencia entrenada NO viaja: no se pudo construir la primitiva "
                        f"`KHR_gaussian_splatting` desde el campo entrenado: {e}"
                    )
                if splats_khr is not None:
                    etiquetas_partidas = separa_region_id(destino_ap.read_bytes())
                    if etiquetas_partidas is not None:
                        etiquetas_apariencia = etiquetas_partidas[1]
                    # Como van en el glTF, que no es como van en el PLY del que salen: la
                    # escala y la opacidad en lineal, y el cuaternion en otro orden.
                    descripcion_ap = _descriptor(
                        esquema_apariencia(columnas_de(splats_khr), en_gltf=True,
                                           proyectada=de_fotos))
                    if ganancia != 1.0:
                        descripcion_ap["color_gain"] = ganancia
            except (KeyError, OSError, ValueError) as e:
                aviso_derivados.append(f"la apariencia entrenada NO viaja: {e}")
            if splats_khr is None:
                fuera.append("the trained appearance")

        # Las capas de gaussianas. Son cosas distintas con el mismo `kind`, asi que cada una
        # lleva su descriptor: el campo es densidad MEDIDA y la apariencia, reconstruccion contra
        # renders. El compuesto de CBCT y escaner no viaja: lo que lleva ya va en el campo y en
        # la malla, y pesaba casi la mitad del contenedor.
        #
        # La apariencia que se entreno para el caso sustituye a la de `escena_gs`. Si esa no
        # ha podido entrar, entra esta.
        for ruta, id_, papel, medido, marco, nota in (
            (campo, "asset.field", "twin density field", True, marco_campo,
             "density MEASURED by the CBCT: `density` is normalised sigma, not opacity, and "
             "scales are in linear millimetres, NOT logarithms"),
            (escena_gs if splats_khr is None else None,
             "asset.gs", "scanner appearance", False, FRAME_IOS,
             "reconstructed by training 3DGS against renders of the mesh, NOT measured. Its "
             "colour and opacity are the model's, not the patient's"),
        ):
            if ruta is None or not ruta.exists():
                continue
            # ⚠️ **`n_primitives` sale del FICHERO, no del snapshot**, que lleva el del campo
            # semilla. Un descriptor describe lo que tiene delante o no describe nada.
            _u, _n, _props = self._cabecera_ply(ruta)
            if _u not in (None, "mm"):
                aviso_derivados.append(f"la capa «{papel}» NO viaja: {_en_otras_unidades(_u)}")
                fuera.append(papel)
                continue
            # El nombre dentro del contenedor describe QUE es, no de que variable sale.
            # `asset.gs` daria `scene/gs.ply`, que no dice nada a quien lo abra.
            corto = {"asset.gs": "appearance"}.get(id_, id_.split(".")[1])
            prefijo = "derived" if id_ == "asset.gs" else "scene"
            uri = f"{prefijo}/{corto}{ruta.suffix.lower()}"
            descriptor = f"{prefijo}/{corto}.gs.json"
            ficheros[uri] = ruta
            # ⚠️ **`region_id` no entra en el contenedor dentro de la capa (B-1).** Es el
            # codigo FDI por gaussiana y sale del segmentador, o sea Layer 3. Viajaba dentro
            # de un PLY de `scene/`, asi que quitar `derived/` dejaba la inferencia
            # puesta — el mismo fallo que la escena partida por diente, en otro fichero y
            # sin que ningun check lo mirase. Se extrae y se reescribe al lado, indexado
            # por gaussiana, que es el hermano de `derived/seg_teeth` para estas capas.
            partido = separa_region_id(ruta.read_bytes())
            if partido is not None:
                sin_region, etq_gs = partido
                ficheros.pop(uri)
                extras_escena[uri] = sin_region
                uri_seg = SEG_GAUSSIANAS.format(corto=corto)
                meta_seg = SEG_GAUSSIANAS_META.format(corto=corto)
                crudo_seg = codifica_etiquetas(etq_gs)
                extras_escena[uri_seg] = crudo_seg
                extras_escena[meta_seg] = json_de(
                    meta_segmentacion(
                        etq_gs, asset_origen=id_, modelo="segmentation-agent",
                        version=None, unidad="gaussian",
                        pesos_sha256=pesos_campo_sha256 if medido else None,
                    )
                )
                # ⚠️ **Y se DECLARAN como assets.** Viajaban solo en `extras_escena`, o
                # sea dentro del ZIP y fuera del manifiesto: sin hash que los acredite, sin
                # capa regulatoria y sin nadie que los enlace con la capa que indexan —
                # justo lo que el §14.6 prohibe. Lo cazo el check nuevo de T-3, no una
                # relectura: es la forma que tendria una fuga.
                assets.append(asset_de_bytes(
                    crudo_seg, uri_seg, id_=f"asset.seg_{corto}",
                    kind=AssetKind.DERIVED_SEG, visit=visita.id, frame=marco,
                    media_type="application/octet-stream",
                    regulatory=INVESTIGACIONAL,
                    sidecar_uri=meta_seg,
                    derived_from=[id_],
                ))
            # Con que paso y que umbral se eligieron las gaussianas del CBCT, si el artefacto
            # lo trae. Lo exige el perfil de una capa medida (§5.6).
            semilla = self._campo_semilla(snapshot) if medido else {}
            # El esquema tambien sale del fichero, y describe lo que VIAJA: `region_id` no viaja.
            _props = [c for c in _props if c != "region_id"]
            _esq, _perfil = (esquema_de_propiedades(_props) if _props else None), None
            if "f_dc_0" in _props:
                # ⚠️ Un PLY de apariencia (`--gs-apariencia`) se describia con el esquema del
                # campo de densidad: mismos nombres de columna y otro significado. La escala
                # va en LOGARITMO y salia declarada en milimetros, y el color ni se nombraba.
                from gaussian_engine.agente_apariencia import esquema_apariencia
                _esq, _perfil = esquema_apariencia(_props), "uos-gs-appearance/1.0"
                # Y de donde sale el color, tambien: hay PLY con falso color por diente.
                nota = f"{nota}. {self._nota_color_ply(ruta)}"
            meta_gs = self._descriptor_gs(
                snapshot, papel=papel, medido=medido, marco=marco, nota=nota,
                submuestreo=self._submuestreo(semilla),
                esquema_override=_esq,
                perfil_override=_perfil,
                n_primitives_override=_n,
                unidades_override=_u,
            )
            if "density" in _props:
                meta_gs.update(_lectura(meta_gs["profile"], semilla))
            if id_ == "asset.gs":
                meta_gs.update({
                    "model": {"name": "per-case-3DGS-appearance", "weights_sha256": None},
                    "source_assets": ["asset.ios"],
                    "source_status": "unresolved",
                    "encoding": {"format": "PLY"},
                })
            extras_escena[descriptor] = json_de(meta_gs)
            # ⚠️ El asset se declara sobre los bytes QUE VIAJAN. Al extraer `region_id`
            # el payload cambia, y hashear el fichero de disco dejaria el manifiesto
            # declarando un sha256 que el contenedor no contiene.
            declara = (
                partial(asset_de, ruta) if partido is None
                else partial(asset_de_bytes, sin_region)
            )
            assets.append(declara(
                uri, id_=id_, kind=AssetKind.MESH_GS_SCENE, visit=visita.id,
                frame=marco, media_type="application/octet-stream",
                # El orden de carga del §4.2: malla 10 -> fotos 20 -> GS 25 -> volumen 30.
                load_priority=25, sidecar_uri=descriptor,
                # La apariencia es capa 3: su color puede venir de los numeros de diente que
                # puso un modelo, y el PLY no siempre lo dice.
                **({"regulatory": Regulatory(layer=3), "derived_from": ["asset.ios"]}
                   if id_ == "asset.gs" else {}),
            ))
            if id_ != "asset.gs":
                nodos_gs.append(GSNode(
                uri=uri, nombre=papel,
                # Lo que esta en el marco del CBCT necesita la transformada al canonico;
                # la apariencia ya vive en el del escaner, que ES el canonico.
                matriz_fila=(al_canonico if marco == marco_campo else None),
                extras={"uos_descriptor_uri": descriptor, "uos_measured": medido},
                ))

        # ── Campo ajustado (gaussian-engine) ──────────────────────────────────
        # El ajuste optimiza el campo semilla contra la densidad medida. El resultado
        # viaja APARTE en el `.uos` como `asset.field_fit`, sin sustituir la semilla, que es
        # la que lleva el dato medido. Ajustado diente a diente depende de los números que
        # puso un modelo: capa 3, en `derived/`. Si no, es cómputo: capa 2, en `scene/`.
        #
        # `campo_ajustado` es un ref (hash/URI del almacén); `campo_ajustado_descriptor`
        # es un dict plano que construye `gaussian_engine.descriptor` — este paquete no importa
        # `gaussian_engine`.
        if (campo_ajustado is not None and campo_ajustado_descriptor is not None
                and self.store is not None):
            try:
                datos_aj = self.store.load(campo_ajustado)
                condicionado = "region_id" in datos_aj
                prefijo_fit = "derived" if condicionado else "scene"
                uri_fit = f"{prefijo_fit}/field_fit.ply"
                ficheros[uri_fit] = self._escribe_ply(
                    destination / uri_fit, datos_aj,
                )
                descriptor_fit = f"{prefijo_fit}/field_fit.gs.json"
                descriptor_fit_data = {
                    "profile": PERFIL_TWIN_FITTED, **campo_ajustado_descriptor,
                    "frame": marco_campo, **_lectura(PERFIL_TWIN_FITTED, datos_aj)}
                # ⚠️ **Las columnas salen del FICHERO, como en las demas capas.** Quien llama
                # describe las que conoce —y sus textos se respetan: avisan de que la escala
                # es un ajuste—, pero un campo segmentado trae ademas `region_id`, que viajaba
                # en los bytes sin que el descriptor lo dijera.
                descritas = {c["name"]: c for c in descriptor_fit_data.get("columns", [])}
                _u, _n, props_fit = self._cabecera_ply(destination / uri_fit)
                if _n is not None:
                    descriptor_fit_data["n_primitives"] = _n
                descriptor_fit_data["columns"] = [
                    descritas.get(c.nombre) or _columna(c)
                    for c in esquema_de_propiedades(props_fit)
                ]
                fuentes_fit = ["asset.field"]
                if condicionado:
                    fuentes_fit += [a.id for a in assets if a.id == "asset.seg_field"]
                    descriptor_fit_data.update({
                        "model": {"name": "segmentation-conditioned-density-optimization",
                                  "weights_sha256": None},
                        "source_assets": fuentes_fit,
                        "encoding": {"format": "PLY", "profile": descriptor_fit_data["profile"]},
                    })
                extras_escena[descriptor_fit] = json_de(descriptor_fit_data)
                assets.append(asset_de(
                    destination / uri_fit, uri_fit,
                    id_="asset.field_fit",
                    kind=AssetKind.MESH_GS_SCENE, visit=visita.id,
                    frame=marco_campo, media_type="application/octet-stream",
                    load_priority=25, sidecar_uri=descriptor_fit,
                    regulatory=Regulatory(layer=3 if condicionado else 2),
                    derived_from=fuentes_fit,
                ))
                if not condicionado:
                    nodos_gs.append(GSNode(
                    uri=uri_fit,
                    nombre="density field fitted to the measured one",
                    matriz_fila=al_canonico,
                    extras={
                        "uos_descriptor_uri": descriptor_fit,
                        "uos_measured": False,
                    },
                    ))
            except (KeyError, OSError, ValueError) as e:
                aviso_derivados.append(f"el campo ajustado NO viaja: {e}")
                fuera.append("the fitted field")

        # La ESCENA, con la malla y los nodos GS colgando de ella.
        malla_ingerida = self._malla_ingerida(snapshot)
        if malla_ingerida is None:
            # Respaldo: convertir el fichero del escaner. Sale una sopa de triangulos y,
            # sobre todo, SIN etiquetas — indexan el orden deduplicado del `mesh-agent`.
            try:
                if malla.suffix.lower() != ".stl":
                    raise ValueError("no se pudo ingerir, y por su cuenta aquí solo se lee un STL")
                pos_stl, caras_stl = lee_stl_binario(malla.read_bytes())
                malla_ingerida = {"positions": pos_stl, "faces": caras_stl}
                if etiquetas_ios is not None:
                    aviso_derivados.append(
                        "la segmentacion NO viaja: la escena se construyo del fichero STL "
                        "y no de la malla ingerida, asi que las etiquetas no indexan sus "
                        "vertices"
                    )
                    etiquetas_ios = None
            except ValueError as e:
                aviso_derivados.append(
                    f"la malla del escaner no se ha podido convertir en escena "
                    f"(`scene/scene.glb`): {e}"
                )
                fuera.append("the mesh")
        if malla_ingerida is not None:
            glb = build_glb(
                malla_ingerida["positions"], malla_ingerida["faces"],
                malla_ingerida.get("normals"), nombre="scan",
                generador=f"{self.name}@{self.version}",
                nodos_gs=nodos_gs,
                # Appearance is exported separately: colour may depend on inferred labels.
                splats=None,
                # ⚠️ La escena NO se parte por diente y NO lleva el FDI (§5.3). Partirla
                # dejaria seleccionar un diente en un visor ajeno, y el precio seria hornear
                # Layer 3 fuera de `derived/`: quitar ese directorio dejaria de quitar la
                # inferencia. Las etiquetas viajan en
                # `derived/seg_teeth`, indexadas por vertice, y quien las quiera las cruza
                # por indice — que es exacto porque la escena conserva el orden.
                extras={
                    "uos_frame": FRAME_IOS,
                    "uos_units": "mm",
                    "uos_source_asset": "asset.ios",
                    # ⚠️ Decia «el asset reversible es asset.ios, byte-identico al
                    # fichero del escaner». Cierto como identidad —ese hash ES el fichero
                    # del escaner— pero se escribio cuando el STL viajaba dentro, y ahora
                    # se lee como si el contenedor lo custodiara. No lo custodia: lo
                    # nombra. Y la reversibilidad no es devolverlo, es regenerar la malla
                    # desde esta escena (extension `uos_reversible`).
                    "uos_note": (
                        "presentation in float32. From an STL the conversion loses nothing, "
                        "because a binary STL is float32 already; from an OBJ it does. The "
                        "original is asset.ios, named by its content address and not included "
                        "here; the mesh is regenerated from this scene"
                    ),
                },
            )
            if not sin_malla:
                extras_escena["scene/scene.glb"] = glb
                assets.append(asset_de_bytes(
                    glb, "scene/scene.glb", id_="asset.scene", kind=AssetKind.MESH_GS_SCENE,
                    visit=visita.id, frame=FRAME_IOS, media_type=MEDIA_GLB,
                    load_priority=10,
                    # De donde sale esta malla, DICHO EN EL MANIFIESTO. Es el escaner
                    # reindexado a glTF —misma geometria, mismos 220.085 triangulos—, y sin
                    # esta linea la unica forma de saberlo era parsear el GLB entero.
                    derived_from=["asset.ios"],
                ))

            # `derived/` — la segmentacion, Layer 3 y desmontable (§9.1).
            # ⚠️ Solo si la escena viaja: estas etiquetas indexan sus vertices por posicion,
            # asi que sin ella serian una lista de codigos que no indexa nada. Un derivado
            # que no se puede cruzar con nada es peor que no llevarlo.
            if etiquetas_ios is not None and not sin_malla:
                etq = np.asarray(etiquetas_ios)
                if len(etq) == len(malla_ingerida["positions"]):
                    crudo = codifica_etiquetas(etq)
                    meta = meta_segmentacion(
                        etq, asset_origen="asset.scene",
                        modelo=SEGMENTADOR,
                        # ⚠️ La version del SEGMENTADOR, no la de este agente. Aqui se
                        # escribia `self.version` —la del exportador— en el unico campo
                        # que existe para saber que modelo produjo la inferencia. Es el
                        # mismo fallo de atribucion que el `operator` de la registracion.
                        # Sin dato se deja `null`: §9.1 admite no saberlo, no admite
                        # inventarlo. El hash de los pesos sigue siendo lo que identifica
                        # el checkpoint de verdad.
                        version=version_segmentador,
                        pesos_sha256=pesos_segmentador,
                        calidad=_calidad_frontera(malla_ingerida, etq),
                        margen=margen_gingival,
                        denticion=denticion,
                        estado=estado_etiquetas,
                        # De dónde salió lo escribe una persona, y puede haber puesto una ruta.
                        correcciones={k: {**c, "source": sin_rutas(c["source"], rutas)}
                                      for k, c in (correcciones or {}).items()},
                        # T-4 · el hash del array de POSITION tal y como va en la escena.
                        # Es lo unico que convierte la union posicional en comprobable.
                        posiciones_sha256=hashlib.sha256(
                            np.ascontiguousarray(
                                malla_ingerida["positions"], dtype=np.float32
                            ).tobytes()
                        ).hexdigest(),
                    )
                    extras_escena[SEGMENTACION] = crudo
                    extras_escena[SEGMENTACION_META] = json_de(meta)
                    assets.append(asset_de_bytes(
                        crudo, SEGMENTACION, id_="asset.seg_teeth",
                        kind=AssetKind.DERIVED_SEG, visit=visita.id, frame=FRAME_IOS,
                        media_type="application/octet-stream",
                        regulatory=INVESTIGACIONAL,
                        sidecar_uri=SEGMENTACION_META,
                        derived_from=["asset.scene"],
                    ))
                    for a in assets:
                        if (campo_con_numeros_del_escaner and a.id == "asset.seg_field"
                                and a.sidecar_uri):
                            a.derived_from.append("asset.seg_teeth")
                            extras_escena[a.sidecar_uri] = json_de({
                                **json.loads(extras_escena[a.sidecar_uri]),
                                "source_assets": a.derived_from})
                else:
                    aviso_derivados.append(
                        f"la segmentacion NO viaja en `derived/`: trae {len(etq)} "
                        f"etiquetas y la escena {len(malla_ingerida['positions'])} "
                        "vertices, asi que no se pueden cruzar por indice"
                    )
        if splats_khr is not None and malla_ingerida is None:
            aviso_derivados.append(
                "la apariencia entrenada NO viaja: sin la malla del escaner no tiene donde ir")
            fuera.append("the trained appearance")
        elif splats_khr is not None and malla_ingerida is not None:
            uri_ap = "derived/appearance.glb"
            meta_ap = "derived/appearance.meta.json"
            fuentes_ap = [a.id for a in assets if a.id == "asset.ios"
                          or a.id == "asset.seg_teeth"]
            fuentes_ap += [f"asset.img_{i:03d}" for i, image in enumerate(imagenes or [])
                           if image.exists()]
            modelo_ap = red_fotos or {"name": "gaussian-engine.apariencia", "weights_sha256": None}
            descripcion_ap.update({
                "model": dict(modelo_ap),
                "source_assets": fuentes_ap,
                "source_status": (
                    "resolved" if "uses_inferred_labels" in datos_ap
                    and (not bool(np.asarray(datos_ap["uses_inferred_labels"]).item())
                         or "asset.seg_teeth" in fuentes_ap) else "unresolved"
                ),
                "encoding": {"format": "glTF", "extension": "KHR_gaussian_splatting"},
                # De donde sale el color lo dice la nota, que se leyo del PLY. Alli va entero.
                "note": descripcion_ap["note"].rstrip(".")
                        + (". In this file that colour is divided by `color_gain`"
                           if ganancia != 1.0 else "")
                        + ". Per-case appearance model; label-conditioned colour may contain "
                          "inference",
            })
            extras_escena[meta_ap] = json_de(descripcion_ap)
            glb_ap = build_glb(
                malla_ingerida["positions"], malla_ingerida["faces"],
                nombre="appearance", generador=f"{self.name}@{self.version}",
                splats=splats_khr, include_mesh=False,
            )
            extras_escena[uri_ap] = glb_ap
            assets.append(asset_de_bytes(
                glb_ap, uri_ap, id_="asset.appearance", kind=AssetKind.MESH_GS_SCENE,
                visit=visita.id, frame=FRAME_IOS, media_type=MEDIA_GLB,
                regulatory=Regulatory(layer=3), derived_from=fuentes_ap, sidecar_uri=meta_ap,
            ))
            if etiquetas_apariencia is not None:
                uri_etq = "derived/seg_gaussians.appearance.bin"
                meta_etq = "derived/seg_gaussians.appearance.meta.json"
                raw_etq = codifica_etiquetas(etiquetas_apariencia)
                extras_escena[uri_etq] = raw_etq
                # ⚠️ La apariencia no numera: copia el codigo de la corona mas cercana. Si con ella
                # viajan la huella y la version del modelo que numero el escaner, se dice ese y no
                # este.
                pesos_ap = _texto(datos_ap, "labels_weights_sha256")
                extras_escena[meta_etq] = json_de(meta_segmentacion(
                    etiquetas_apariencia, asset_origen="asset.appearance",
                    modelo="gaussian-engine.apariencia" if pesos_ap is None else SEGMENTADOR,
                    version=_texto(datos_ap, "labels_version"), unidad="gaussian",
                    pesos_sha256=pesos_ap,
                ))
                assets.append(asset_de_bytes(
                    raw_etq, uri_etq, id_="asset.seg_appearance", kind=AssetKind.DERIVED_SEG,
                    visit=visita.id, frame=FRAME_IOS, media_type="application/octet-stream",
                    regulatory=INVESTIGACIONAL, sidecar_uri=meta_etq,
                    derived_from=["asset.appearance"],
                ))
            if proceso_ap is not None:
                proceso_ap.model = modelo_ap["name"]
                process_records = {**(process_records or {}), "asset.appearance": proceso_ap}

        if not any(a.kind is AssetKind.MESH_GS_SCENE for a in assets):
            # Pasa con el perfil de solo gaussianas y un caso sin registrar: la malla se queda
            # fuera porque asi se pidio, y el campo porque no se sabe donde va. Un contenedor
            # valido y sin nada que ver no es un exito, es un hueco que hay que declarar.
            no_hay = ("no se escribe el .uos: no queda ni malla ni gaussianas que llevar"
                      + (" (la malla no se ha metido porque asi se pidio)" if sin_malla else ""))
            return self._outcome(
                ModalityStatus.MISSING, format="uos",
                hitl_reasons=[*(motivos or []), *aviso_derivados, no_hay],
                detail="; ".join([no_hay, *aviso_derivados]),
            )

        for i, foto in enumerate(imagenes or []):
            if not foto.exists():
                continue
            # ⚠️ El nombre del fichero NO viaja: los de un proveedor llevan identificadores
            # del paciente. Se renumera y la trazabilidad la da el sha256.
            uri = f"images/img_{i:03d}{foto.suffix.lower()}"
            # ⚠️ **Las fotos son originales, igual que el STL y el DICOM.** Estuvieron
            # atadas a `sin_malla` —el perfil de solo gaussianas— en vez de a la regla de
            # los originales, y un contenedor que decia no llevarlos llevaba 18 MB de
            # fotografias del paciente dentro. Es el mismo criterio para las tres cosas: lo
            # que viaja es la direccion de contenido, no el fichero.
            assets.append(asset_de(
                foto, uri, id_=f"asset.img_{i:03d}", kind=AssetKind.IMAGE2D, visit=visita.id,
                external=True,
                frame=FRAME_IOS,
                media_type=_MEDIA.get(foto.suffix.lower(), "image/jpeg"),
                # Lo que se supone de una foto suelta (§7). Si la ficha dice qué es o qué piezas
                # enseña, manda la ficha (`_ficha`).
                # `fdi_targets` va vacio porque nadie anoto a que diente apunta cada una,
                # y vacio significa «no consta» — deducirlo de los pixeles exige la fusion
                # foto↔malla, que esta medida y no converge barata sin calibracion.
                projection=Projection(type="intraoral_photo"),
            ))

        for i, doc in enumerate(informes or []):
            if not doc.exists():
                continue
            # ⚠️ El nombre NO viaja: los de una clinica llevan apellidos del paciente.
            # Se renumera, igual que las fotos.
            uri = f"clinical/documents/doc_{i:03d}{doc.suffix.lower()}"
            # ⚠️ Obedecen la MISMA regla que el STL y las fotos. Un informe no es un caso
            # aparte: ningun original adquirido viaja, y una excepcion para los PDF haria
            # que la regla significara una cosa distinta segun el asset. Se declaran por su
            # direccion de contenido —`sha256:<hex>`— igual que el resto, y es el mismo
            # hash con el que el gate nombra el que nadie pudo leer.
            assets.append(asset_de(
                doc, uri, id_=f"asset.doc_{i:03d}", kind=AssetKind.DOCUMENT, visit=visita.id,
                external=True,
                frame=FRAME_IOS,
                media_type=_MEDIA.get(doc.suffix.lower(), "application/pdf"),
                # Layer 1 (§3.1): es el registro que firmo una persona, no salida de un
                # modelo. La TRANSCRIPCION de lo que dice vive aparte, en
                # `clinical/observations.json`, y declara su propia `derivation`.
                regulatory=Regulatory(layer=1),
            ))

        # La capa clinica: lo que el informe dice de cada pieza, las medidas que no caben
        # ⚠️ La version anterior se lee AQUI y no donde se usa, porque si su cadena esta
        # rota el aviso tiene que entrar en `motivos` ANTES de que la capa clinica los
        # congele. Un aviso de procedencia que no llega al gate de revision es un aviso que
        # nadie lee.
        for ruta in (previo, ruta_uos(destination)):
            if ruta is not None and (de_otro := de_otro_paciente(ruta, pseudonimo)):
                raise ValueError(de_otro)
        _prev_sha, _prev_cadena, _aviso_cadena = lee_version_previa(
            previo or ruta_uos(destination))
        if _aviso_cadena:
            motivos = [*(motivos or []), _aviso_cadena]

        # en una pieza, y los motivos del gate. Ver `clinico.py` — es EXTENSION nuestra.
        def stable_provenance(value):
            source = value.provenance.source_file
            for j, doc in enumerate(informes or []):
                if not doc.exists():
                    continue
                asset = next((a for a in assets if a.id == f"asset.doc_{j:03d}"), None)
                if asset is not None and (
                    source == asset.uri or (not source.startswith("sha256:")
                                            and Path(source).resolve() == doc.resolve())
                ):
                    return value.model_copy(update={"provenance": value.provenance.model_copy(
                        update={"source_file": asset.uri},
                    )})
            return value

        snapshot = snapshot.model_copy(update={
            "regional": [stable_provenance(value) for value in snapshot.regional],
            "medidas": [stable_provenance(value) for value in snapshot.medidas],
        })

        def mete_inferido(
            i: int, contenido: dict[str, Any], modelo: dict[str, Any], fuentes: list[str],
            completas: bool,
        ) -> str:
            """Un documento clínico de capa 3, con quién lo produjo y de qué sale."""
            nonlocal motivos
            uri, meta_uri = f"derived/clinical_{i:03d}.json", f"derived/clinical_{i:03d}.meta.json"
            if not completas:
                motivos = [*(motivos or []),
                           f"{uri}: fuente de extraccion no resuelta; requiere revision"]
            crudo = json_de(contenido)
            extras_escena[uri] = crudo
            extras_escena[meta_uri] = json_de({
                "schema": "uos-clinical-inference/1.0",
                "model": modelo,
                "source_assets": fuentes,
                "source_status": "resolved" if completas else "unresolved",
                "encoding": {"format": "json", "schema": "uos-clinical/2.0"},
            })
            assets.append(asset_de_bytes(
                crudo.encode("utf-8"), uri, id_=f"asset.clinical_inferred_{i:03d}",
                kind=AssetKind.DOCUMENT, visit=visita.id, frame=FRAME_IOS,
                media_type="application/json", regulatory=Regulatory(layer=3),
                sidecar_uri=meta_uri, derived_from=fuentes,
            ))
            return assets[-1].id

        # Una observacion por asset evita mezclar modelos o pisar valores del mismo FDI.
        # Both regional values and global measurements can be inferred (e.g. OCR).
        valores = [
            (obs, snapshot.model_copy(update={"regional": [obs], "medidas": []}))
            for obs in snapshot.regional
        ] + [
            (medida, snapshot.model_copy(update={"regional": [], "medidas": [medida]}))
            for medida in snapshot.medidas
        ]
        for i, (obs, entrada) in enumerate(valores):
            if obs.provenance.derivation is not Derivation.INFERRED:
                continue
            inferido = clinical_layer(entrada, [], inferred=True)
            if not inferido["teeth"] and not inferido["measurements"]:
                continue
            # Un informe, o los dos escaneos sobre los que se mide la mordida. El del antagonista
            # puede no estar en el caso: entonces se nombra el que esta y se dice que falta otro.
            citadas = set(huellas(obs.provenance.source_file))
            fuentes = [a.id for a in assets if a.uri in citadas]
            mete_inferido(i, inferido, {"name": obs.provenance.model, "weights_sha256": None},
                          fuentes, bool(citadas) and citadas <= {a.uri for a in assets})

        # El color de cada diente, todos en uno. Se mide en las fotos, y se va con la inferencia
        # porque de qué diente es cada píxel lo dicen los números que puso un modelo.
        numeros = next((a.id for a in assets if a.uri == SEGMENTACION), None)
        colores = colour_layer(snapshot, numeros)
        if colores["teeth"]:
            fotos = {a.uri: a.id for a in assets if a.kind is AssetKind.IMAGE2D}
            citadas = {d["color"]["value"]["from_photo"] for d in colores["teeth"]}
            fuentes = sorted(fotos[c] for c in citadas & fotos.keys())
            if numeros is not None:
                fuentes.append(numeros)
            # Si una red leyo las fotos, el modelo es ella. Al que puso los numeros del escaneo lo
            # nombra la ficha de `numeros`, que es una de las fuentes.
            modelo_color = red_fotos or {"name": SEGMENTADOR, "version": version_segmentador,
                                         "weights_sha256": pesos_segmentador}
            id_ = mete_inferido(len(valores), colores, modelo_color, fuentes,
                                numeros is not None and citadas <= fotos.keys())
            process_records = {**(process_records or {}), id_: Process(
                operation="median-colour-per-tooth",
                agent="gaussian-engine." + ("apariencia_foto" if red_fotos else "tono_foto"),
                reproducibility="deterministic", model=modelo_color["name"],
                weights_sha256=modelo_color["weights_sha256"])}

        frame_cbct = Frame(id=FRAME_CBCT,
                           description="CBCT volume, in the coordinates of its DICOM series")
        directorios: dict[str, Path] = {}
        extras: dict[str, str] = {}
        aviso_volumen: list[str] = []
        # Sin registracion o sin su geometria, `cbct` ya es `None`: se decidio arriba.
        if cbct is not None and cbct.is_dir() and (
            identificables := identificables_en(cbct)
        ):
            # ⚠️ **La serie lleva datos identificables en sus cabeceras y se queda fuera.**
            # El DICOM viaja intacto —es el punto del formato— asi que sus tags viajarian
            # con el, y el manifiesto afirma `phi_state: pseudonymized`. Un contenedor que
            # dice estar seudonimizado y lleva el nombre del paciente dentro es PEOR que
            # uno que declara `identified`: quien lo reciba se fia del campo y no abre 397
            # cabeceras a comprobarlo. El resto del caso sale igual, en UOS-Core.
            aviso_volumen.append(
                "el CBCT NO viaja en el .uos: su serie DICOM trae "
                + ", ".join(f"`{t}`" for t in identificables)
                + " con valor, y el contenedor declara `phi_state: pseudonymized`. "
                "Anonimizar la serie en origen lo desbloquea."
            )
            fuera.append("the DICOM series (it carries identifying data)")
        elif cbct is not None and cbct.is_dir() and marco_de_referencia(cbct) is None:
            # Sin el identificador que DICOM da a su sistema de coordenadas el manifiesto no
            # valida, y se perdia el caso entero por una etiqueta de la serie.
            aviso_volumen.append(
                "el CBCT NO viaja en el .uos: su serie DICOM no trae `FrameOfReferenceUID` "
                "(0020,0052), y sin el nadie puede saber que otra copia de la serie esta en el "
                "mismo sitio. El campo de densidad si viaja. Volver a exportarla desde el equipo "
                "puede arreglarlo."
            )
            fuera.append("the DICOM series (no `FrameOfReferenceUID`)")
        elif cbct is not None and cbct.is_dir():
            # ⚠️ La serie DICOM se declara ENTERA, corte a corte, y no viaja (§3.4.2): quien la
            # tenga puede decir que corte no es el de este caso, y no solo que la serie no casa.
            uri = "volume/ct_001/"
            sidecar_uri = SIDECAR.format(id="ct_001")
            # Una sola pasada sobre la serie: de ella salen las partes con su identidad
            # DICOM (D-3) y el rango de valores (T-2), y las dos cosas se reparten.
            partes_cbct, rango_cbct = partes_y_rango(cbct)
            sidecar, aviso_volumen = describe_series(cbct, frame=FRAME_CBCT, rango=rango_cbct)
            if n := nombres_con_palabras(cbct):
                aviso_volumen.append(
                    f"{n} de los {len(partes_cbct)} ficheros de la carpeta del CBCT llevan "
                    "palabras en el nombre, y esos nombres viajan en el manifiesto: comprobar que "
                    "no sean los del paciente antes de compartir el caso"
                )
            # D-1/D-2 · el frame del volumen se ancla al UID que DICOM ya define y declara
            # su convencion anatomica. Se LEE del sidecar, que a su vez lo leyo de la
            # serie: aqui no se inventa ninguno de los dos.
            # ⚠️ Se reconstruye en vez de `model_copy(update=...)`: ese camino NO valida,
            # y dejaba `anatomical` como `str` donde el contrato declara un enum. Pydantic
            # solo avisa al serializar, asi que el fallo salia en un warning y no aqui.
            frame_cbct = Frame(**{
                **frame_cbct.model_dump(),
                "dicom_frame_of_reference_uid": sidecar.get(
                    "dicom_frame_of_reference_uid"),
                "anatomical": sidecar.get("anatomical"),
            })
            # ⚠️ El sidecar del volumen SI viaja, y es lo que hace utilizable un volumen
            # referenciado: dice dimensiones, espaciado y orientacion sin parsear DICOM
            # (§6.1). Sin el, el contenedor no podria ni situar el volumen que referencia.
            extras[sidecar_uri] = json_de(sidecar)
            estudio = fecha_del_estudio(cbct)
            assets.append(asset_de_directorio(
                cbct, uri, id_="asset.ct_001", kind=AssetKind.VOLUME, visit=visita.id,
                partes=partes_cbct,
                frame=FRAME_CBCT, media_type="application/dicom",
                acquisition=Acquisition(time=None if estudio is None else datetime(
                    estudio.year, estudio.month, estudio.day, tzinfo=UTC)),
                sidecar_uri=sidecar_uri,
                series_instance_uid=sidecar["series_instance_uid"],
                study_instance_uid=sidecar["study_instance_uid"],
                external=True,
            ))

        # La capa clinica, al final: lleva los motivos de revision, y hasta aqui no se sabe todo
        # lo que se ha quedado sin viajar. Quien reciba el caso no ve la consola de quien lo hizo.
        # ⚠️ **Sin rutas.** Un motivo cita el fichero que fallo, y la carpeta de una clinica se
        # llama como el paciente: su nombre entraba en un contenedor que dice no llevarlo.
        clinico = clinical_layer(snapshot, [
            sin_rutas(m, rutas) for m in (*(motivos or []), *aviso_volumen, *aviso_derivados)])
        # Sin informe sale sin dientes, y es lo único que lleva los motivos de revisión.
        if any((clinico["teeth"], clinico["measurements"], colores["teeth"],
                clinico["review"]["reasons"])):
            crudo_clinico = json_de(clinico)
            extras_escena[OBSERVATIONS] = crudo_clinico
            assets.append(asset_de_bytes(
                crudo_clinico.encode("utf-8"), OBSERVATIONS, id_="asset.clinical",
                kind=AssetKind.DOCUMENT, visit=visita.id, frame=FRAME_IOS,
                media_type="application/json", load_priority=15,
            ))

        case_id = f"urn:uuid:{uuid.uuid5(uuid.NAMESPACE_URL, snapshot.acquisition_id)}"
        _de_volumen = [
            a.id for a in assets if a.kind is AssetKind.MESH_GS_SCENE
            and lleva_densidad(json.loads(extras_escena.get(a.sidecar_uri or "", "{}")))
        ]
        # ⚠️ Sin consentimiento declarado no se inventa un alcance: `purpose_of_use` se
        # queda a `None` y el validador avisa. Ponerle `treatment` por defecto seria
        # afirmar un acto juridico que nadie ha consentido.
        proposito: PurposeOfUse | None = None
        consentimiento: Consent | None = None
        # Dónde no coincide la ficha con lo demás, por si luego no se pueden comparar las fuentes.
        sin_comparar: list[str] = []
        # El número de serie de un implante lleva hasta el paciente, así que con él dentro el
        # caso no se puede declarar seudonimizado.
        identifican = identifying(ficha) if ficha is not None else []
        if ficha is not None:
            originales = [
                ("cbct", "asset.ct_001"), (malla.name, "asset.ios"),
                *((f.name, f"asset.img_{i:03d}") for i, f in enumerate(imagenes or [])),
                *((d.name, f"asset.doc_{i:03d}") for i, d in enumerate(informes or [])),
            ]
            crudo_ficha, proposito, consentimiento, _motivos_ficha, sin_comparar = self._ficha(
                ficha, snapshot, assets, {**extras_escena, **extras}, originales=originales,
                denticion=denticion, case_id=case_id,
                identificado=bool(_de_volumen or identifican),
            )
            extras_escena[RECORD] = crudo_ficha
            assets.append(asset_de_bytes(
                crudo_ficha.encode("utf-8"), RECORD, id_="asset.record",
                kind=AssetKind.DOCUMENT, visit=visita.id, frame=FRAME_IOS,
                media_type="application/json", load_priority=15,
            ))
            motivos = [*(motivos or []), *_motivos_ficha]

        completa_sidecars(assets, extras_escena)
        fhir = self._fhir(assets)
        extensiones = self._extensiones(assets)
        records = build_records(
            assets, {**extras_escena, **extras}, agent=f"{self.name}@{self.version}",
            process_records=process_records,
        )
        for asset in assets:
            if asset.frame in (FRAME_CBCT, marco_campo):
                records[asset.id].registrations_used = [r.id for r in registros]
        if "asset.scene" in records and malla_ingerida is not None:
            record_mesh_precision(records["asset.scene"], malla_ingerida["positions"], "asset.ios")
        for i, image in enumerate(imagenes or []):
            id_ = f"asset.img_{i:03d}"
            if id_ in records:
                record_image_encoding(records[id_], image, id_)
        append_audit(assets, records, extras_escena, extensiones)
        ids_assets = {a.id for a in assets}
        vistas, aviso_vistas = self._vistas(
            snapshot, visita, etiquetas_ios,
            con_apariencia=bool(ids_assets & {"asset.appearance", "asset.gs"}),
            # Los controles de volumen del §10 —`mpr`, `clip_planes`, la capa `volume`—
            # solo se escriben si el caso lleva volumen. En uno sin el darian a
            # entender que hay un plano que cortar.
            con_volumen=any(a.kind is AssetKind.VOLUME for a in assets),
        )
        salida = ruta_uos(destination)
        # La version anterior del caso, si la hay: de ella salen `prev_manifest_sha256` y
        # la cadena que este contenedor continua. Por defecto es el propio destino, que
        # es lo que hace que reexportar encima produzca una version N+1 y no un borrado.
        # ── PHI: que se hizo, y que se puede afirmar con eso (B-3, B-4) ──────
        # `applied_to` es la lista de assets sobre los que se ejecuto de verdad. No estar
        # en ella significa «no se le aplico nada», no «no hacia falta».
        con_serie = any(a.kind is AssetKind.VOLUME for a in assets)
        desident = Deidentification(
            profile="DICOM PS3.15 E.1 Basic Application Level Confidentiality Profile",
            # ⚠️ Lo que este pipeline hace HOY, y nada mas. Anadir aqui una opcion que no
            # se ejecuta seria la peor clase de mentira: la que un auditor lee como
            # garantia. El defacing NO esta implementado.
            options=[Deidentification.FECHAS_EXACTAS,
                     *([Deidentification.UID_ORIGINALES] if con_serie else [])],
            applied_to=[a.id for a in assets
                        if a.kind in (AssetKind.VOLUME, AssetKind.IMAGE2D)],
            tool=Tool(name="agentic-smart-health", version=self.version),
            note=("the patient identifier is replaced by a truncated HMAC-SHA256, "
                  + ("made with the development salt, which is PUBLIC: whoever has a list of "
                     "patients can check which one it is" if sal_publica else
                     "with a salt of the issuer (`ASH_PSEUDONYM_SALT`), stable across "
                     "acquisitions and not invertible without that salt")
                  + ". Descriptors and recognisable visual features are NOT cleaned, and dates "
                  "are exact, not shifted"
                  + (". The UIDs of the series are the original ones" if con_serie else "")),
        )
        if sal_publica:
            motivos = list(motivos or []) + [
                "el seudonimo del paciente esta hecho con la sal de desarrollo, que es publica: "
                "quien tenga una lista de pacientes puede comprobar de cual es el caso. Antes "
                "de compartirlo, definir `ASH_PSEUDONYM_SALT` y repetir la ejecucion"
            ]
        phi = PHIState.PSEUDONYMIZED
        if _de_volumen:
            phi = PHIState.IDENTIFIED
            motivos = list(motivos or []) + [
                "phi_state: identified — el contenedor lleva "
                f"{', '.join(_de_volumen)}, capa(s) con la densidad del CBCT y su tejido "
                "blando, y de un campo asi se reconstruye la superficie facial. El "
                "identificador del paciente si esta seudonimizado; el contenido no. Para "
                "poder declarar `pseudonymized` hace falta limpiar rasgos reconocibles "
                "(defacing, PS3.15 E) ANTES de generar la capa, y no esta implementado"
            ]
        if identifican:
            phi = PHIState.IDENTIFIED
            motivos = list(motivos or []) + [
                "phi_state: identified — la ficha lleva "
                f"{', '.join(f'`{c}`' for c in identifican)}, y por ese numero se llega al "
                "paciente. Para que el caso pueda salir, identificar el implante por su nombre "
                "comercial y su lote"
            ]

        previo_sha, cadena_previa = _prev_sha, _prev_cadena
        manifiesto = Manifest(
            uos_version=UOS_VERSION,
            case_id=case_id,
            generator={"name": "agentic-smart-health", "version": self.version},
            # ⚠️ **Lo que se declara depende de lo que se lleve dentro (B-3).** El
            # pipeline seudonimiza el identificador del paciente con HMAC, y eso basta
            # para las ETIQUETAS. No basta para el contenedor: si viaja una capa
            # gaussiana `measured` del CBCT, lleva tejido blando y de ahi se reconstruye
            # una superficie facial — «imagen comparable» a una foto de cara completa bajo
            # Safe Harbor, dato biometrico bajo el RGPD. Sin limpieza de rasgos
            # reconocibles, decir `pseudonymized` seria afirmar algo que el contenido
            # desmiente, asi que se declara lo que hay y el motivo sube al gate.
            phi_state=phi,
            deidentification=desident,
            purpose_of_use=proposito,
            subject=Subject(pseudonym=pseudonimo, consent=consentimiento),
            canonical_frame=Frame(
                id=FRAME_IOS,
                description="Intraoral scan, the geometric hub of the case",
            ),
            # Solo los que alguien nombra. El del CBCT se declaraba siempre, tambien sin nada
            # del CBCT dentro: un marco que no conecta con el canonico y que nadie usa.
            frames=[f for f in (
                frame_cbct,
                Frame(id=marco_campo,
                      description="Gaussian field centred by its recorded DICOM origin")
                if marco_campo != FRAME_CBCT else None,
            ) if f is not None and f.id in (
                {a.frame for a in assets}
                | {m for r in registros for m in (r.source_frame, r.target_frame)}
            )],
            visits=[visita],
            assets=assets,
            registrations=registros,
            # D-9 · el pipeline ingiere UNA arcada, asi que la respuesta honesta es que no
            # hay relacion entre arcadas que registrar. Callarlo dejaria al lector sin
            # saber si es que no se registro o si es que no habia dos arcadas, y son
            # cosas distintas: la primera es una falta y la segunda no.
            occlusion=OcclusionRecord.NO_APLICA,
            fhir_map=fhir,
            # ⚠️ Nada nuestro va en `extensions_required`. Todo lo que anadimos SUMA
            # informacion; un visor conforme tiene que poder abrir el caso sin
            # entender ninguna de ellas y ensenar la escena, el volumen y las fotos.
            extensions=extensiones,
            extensions_used=sorted(extensiones),
            provenance=Provenance(prev_manifest_sha256=previo_sha, chain=CHAIN),
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        # El manifiesto se serializa UNA vez y se hashea eso mismo: el eslabon de la
        # cadena tiene que apuntar a los bytes que acaban en el ZIP, no a una segunda
        # serializacion que se le parezca.
        json_manifiesto = manifiesto.json_canonico()
        cadena = encadena(
            case_id=manifiesto.case_id,
            manifiesto_json=json_manifiesto,
            previo_sha256=previo_sha,
            cadena_previa=cadena_previa,
            generator=manifiesto.generator,
            assets=len(assets),
            note=f"{len(vistas)} view(s), {len(registros)} registration(s)"
                 + ("; the registration is not taken as good (confidence 0)"
                    if registros and not registros[0].fit_for else "")
                 + (f"; left out: {', '.join(fuera)}" if fuera else ""),
        )
        # ⚠️ **Se valida antes de ocupar el sitio.** Se escribia encima y se validaba despues:
        # una exportacion fallida dejaba el contenedor invalido donde estaba el bueno, y la
        # siguiente se encadenaba a el.
        from uos.validador import validate

        provisional = salida.with_name(salida.name + ".sin-validar")
        try:
            write_uos(provisional, manifiesto, ficheros.items(),
                      directorios=directorios,
                      json_manifiesto=json_manifiesto, extras={
                VIEWS: json_de({"views": [v.model_dump(mode="json") for v in vistas]}),
                CHAIN: cadena.json_canonico(),
                **extras_escena,
                **extras,
            })
            # Se RELEE y se valida lo que se acaba de escribir, igual que hace el exportador
            # de STL: el sha256 de cada asset se recomputa desde el contenedor. Si cuadra, la
            # desviacion del ciclo es exactamente cero y esta MEDIDA, no afirmada — el
            # contenedor referencia, no transcodifica, y esto lo demuestra fichero a fichero.
            informe = validate(provisional)
            if not informe.valid:
                raise ValueError(
                    "el .uos recien escrito no valida contra su propio manifiesto: "
                    + "; ".join(informe.errors[:3])
                )
            provisional.replace(salida)
        finally:
            provisional.unlink(missing_ok=True)

        # Se comparan las fuentes en el contenedor escrito, como hará quien lo reciba. ⚠️ Ya es
        # válido y está en su sitio: si esto falla se dice, y el caso no se pierde.
        try:
            choques = review_reasons(compare_sources(salida), motivos or [])
        except Exception as e:
            choques = ["no se han podido comparar las fuentes del caso, así que nadie ha mirado si "
                       f"se contradicen ({type(e).__name__})", *sin_comparar]
        avisos = (list(motivos or []) + aviso_vistas + aviso_volumen
                  + aviso_derivados + list(informe.warnings) + choques)
        if not informe.distributable:
            avisos.append(
                "NO es UOS-Distributable, asi que no debe salir de la organizacion que lo "
                "emite: " + "; ".join(informe.not_distributable_because)
            )
        # Lo estructurado vive en el MANIFIESTO, que es el registro del caso. Meterlo
        # tambien en `ExportOutput` daria dos sitios donde la misma verdad puede divergir,
        # y el contrato de exportacion es compartido: ensancharlo por un canal obliga a
        # los otros cinco a cargar con campos que no usan.
        return self._outcome(
            ModalityStatus.OK, path=salida, format="uos",
            # Cero MEDIDO, no afirmado: el validador recomputo el sha256 de cada asset
            # desde el contenedor ya escrito y cuadran todos.
            max_deviation_mm=next((metric.value
                for metric in records["asset.scene"].metrics
                if metric.name == "max_vertex_rounding_error"), None)
                if "asset.scene" in records else None,
            hitl_reasons=avisos,
            detail=(
                f"{','.join(n.value for n in informe.levels)}"
                f"{' · UOS-Distributable' if informe.distributable else ''} · "
                f"{len(assets)} assets declarados; hashes incluidos verificados, "
                f"{informe.external_count} externos sin verificar; "
                f"{len(registros)} registracion(es), {informe.views} "
                f"vista(s), version {informe.version} de la cadena, frame canonico "
                f"{FRAME_IOS}"
            ),
        )

    def _ficha(
        self, ficha: Record, snapshot: TwinSnapshot, assets: list, dentro: dict, *,
        originales: list[tuple[str, str]], denticion: dict[str, Any] | None, case_id: str,
        identificado: bool,
    ) -> tuple[str, PurposeOfUse | None, Consent | None, list[str], list[str]]:
        """El `record.json`, para qué se envía el caso, con qué permiso y qué hay que mirar. Lo
        último, solo si no se pueden comparar las fuentes.

        ⚠️ Lo que falta viaja dentro del fichero, para que lo lea quien lo recibe, y sale además
        por la compuerta. Un bloqueo no impide escribir el `.uos`, que es también el registro de
        la clínica: lo que hace es que no sea `UOS-Distributable`.
        """
        uris = {a.id: a.uri for a in assets}
        nombres = [(nombre, uris[id_]) for nombre, id_ in originales if id_ in uris]
        # Un nombre que llevan dos ficheros distintos no dice cuál es: se pide otro.
        unicos = {n: u for n, u in nombres if {v for m, v in nombres if m == n} == {u}}
        if fallos := problems(ficha):
            raise ValueError("la ficha no encaja con el catálogo: " + "; ".join(fallos))
        permiso, destino = ficha.consent or [], ficha.purpose
        del_cbct = sorted({f"`{e.field}`" for e in ficha.entries
                           if e.source_ref == "cbct" and not e.personal})
        ficha, motivos, sin_comparar = prefill(
            name_files(ficha, unicos), snapshot, denticion,
            [a.uri for a in assets if a.kind is AssetKind.VOLUME],
            lista_dentro=SEGMENTACION_META in dentro)
        if del_cbct and "cbct" not in unicos:
            motivos.append(f"la ficha saca del CBCT {', '.join(del_cbct)}, y su serie no va en el "
                           "`.uos`: viaja sin decir de dónde sale")
        ficha = ready(ficha, case_id)
        if fallos := problems(ficha, uris.values()):
            raise ValueError("la ficha no puede viajar: " + "; ".join(fallos))
        if fuera := {e.target.image for e in ficha.entries} - {None, *uris.values()}:
            motivos.append(f"la ficha describe {len(fuera)} imagen(es) que no van en el caso: "
                           "quien lo reciba sabrá que existen y no las tendrá")
        # Lo que la ficha dice de una imagen manda sobre lo que se supone de una foto suelta.
        dice = {(e.target.image, e.field): e.value for e in ficha.entries}
        for a in assets:
            if a.kind is AssetKind.IMAGE2D:
                tipo, piezas = (dice.get((a.uri, c)) for c in ("image_kind", "image_teeth"))
                a.projection = Projection(
                    type="intraoral_photo" if tipo in (None, "photo") else str(tipo),
                    fdi_targets=piezas if isinstance(piezas, list) else [])
        faltas = [] if destino is None else missing(ficha, destino, facts(
            assets, dentro.__getitem__, declared=identificado, consent=permiso, purpose=destino))
        avisos = notices(faltas)
        if destino is None:
            motivos.append("la ficha no dice para qué se envía el caso (`purpose`), así que no "
                           "se ha comprobado qué le falta")
        elif destino not in permiso:
            motivos.append(f"el contenedor no declara `purpose_of_use`: la ficha es para "
                           f"`{destino}` y su `consent` no dice que el paciente lo permita")
        for accion, que in (("block", "a la ficha le falta"),
                            ("unchecked", "en la ficha queda sin comprobar")):
            if suyas := [str(f) for f in faltas if f.action == accion]:
                motivos.append(f"{que}, para `{destino}`: " + "; ".join(suyas))
        if avisos:
            motivos.append(f"la ficha viaja con {len(avisos)} aviso(s) de lo que falta para "
                           f"`{destino}` (`notices` en {RECORD})")
        return (to_json(ficha, None if destino is None else avisos),
                destino if destino in permiso else None,
                Consent(scope=permiso) if permiso else None, motivos, sin_comparar)

    def _escribe_ply(self, destino: Path, datos: dict) -> Path:
        """PLY binario little-endian desde los arrays de un campo gaussiano.

        Misma estructura que ``field.escribe_ply``, pero aqui no podemos importar
        ``export_agents`` (seria una dependencia cruzada entre paquetes). Los arrays
        llegan como ``centers`` (N,3), ``scales`` (N,3), ``rotations`` (N,4) y
        ``density`` (N,), y se mapean a las propiedades PLY ``x/y/z``, ``scale_*``,
        ``rot_*`` y ``density``.
        """
        import numpy as np

        _MAPEO = {
            "centers": ("x", "y", "z"),
            "scales": ("scale_0", "scale_1", "scale_2"),
            "rotations": ("rot_0", "rot_1", "rot_2", "rot_3"),
            "density": ("density",),
            "region_id": ("region_id",),
        }
        _TIPOS_PLY = {
            "x": ("double", np.float64), "y": ("double", np.float64),
            "z": ("double", np.float64),
            "scale_0": ("float", np.float32), "scale_1": ("float", np.float32),
            "scale_2": ("float", np.float32),
            "rot_0": ("float", np.float32), "rot_1": ("float", np.float32),
            "rot_2": ("float", np.float32), "rot_3": ("float", np.float32),
            "density": ("float", np.float32),
            "region_id": ("short", np.int16),
        }

        cols = []
        for arr_key, ply_names in _MAPEO.items():
            if arr_key in datos:
                arr = np.asarray(datos[arr_key])
                if arr.ndim == 2:
                    for i, pn in enumerate(ply_names):
                        cols.append((pn, arr[:, i]))
                else:
                    cols.append((ply_names[0], arr))

        n = len(cols[0][1]) if cols else 0
        cabecera = ["ply", "format binary_little_endian 1.0",
                     f"element vertex {n}"]
        cabecera += [f"property {_TIPOS_PLY[nombre][0]} {nombre}"
                     for nombre, _ in cols]
        cabecera.append("end_header")

        dtype = np.dtype([(nombre, _TIPOS_PLY[nombre][1]) for nombre, _ in cols])
        filas = np.empty(n, dtype=dtype)
        for nombre, arr in cols:
            filas[nombre] = arr

        destino.parent.mkdir(parents=True, exist_ok=True)
        with destino.open("wb") as fh:
            fh.write(("\n".join(cabecera) + "\n").encode("ascii"))
            fh.write(filas.tobytes())
        return destino

    def _registros(
        self, snapshot: TwinSnapshot, operador: str | None, metodo: str,
    ) -> list[Registration]:
        """La relacion CBCT ↔ escaner, INVERTIDA al canonico y declarada.

        La fusion geometrica registra el escaner SOBRE el CBCT, asi que su transformada va
        de escaner a CBCT. UOS quiere todo relativo al escaner, y la inversa de una rigida
        es exacta por construccion — es lo mismo que hace reversible el resto del sistema.

        ⚠️ **`operador` lo pasa quien exporta, y no se deduce del snapshot.** Aqui se
        escribia `auto:{snapshot.provenance.agent}`, que es el ULTIMO agente que toco la
        procedencia —la fusion semantica— y no el que calculo la ICP. El contenedor
        acreditaba una medida a quien no la hizo, en el unico campo que existe para saber
        quien la hizo. Sin dato se deja `None`: §4.4 admite no saberlo, no admite inventarlo.
        """
        t = snapshot.provenance.transform
        if t is None:
            return []
        from fusion_agents.registration import quaternion_to_matrix

        ahora = datetime.now(UTC)
        m = np.eye(4)
        m[:3, :3] = np.asarray(quaternion_to_matrix(t.rotation), dtype=np.float64)
        m[:3, 3] = np.asarray(t.translation, dtype=np.float64)
        # Con confianza cero —el registro se ha vetado, o casi no habia con que emparejar— no se
        # declara apto ni para mirar. Vacia, la lista dice «no evaluado».
        apto = [RegistrationFitness.VISUALIZACION] if snapshot.provenance.confidence > 0 else []
        result = [Registration(
            id="reg.ct_to_ios",
            source_frame=FRAME_CBCT,
            target_frame=FRAME_IOS,
            transform_4x4_row_major=[float(x) for x in np.linalg.inv(m).ravel()],
            method=metodo,
            # ⚠️ El campo del contrato se llama `rms_mm`; aqui se leia `rms_error_mm` con
            # un `getattr(..., None)` que tapaba el fallo de nombre en silencio, asi que
            # TODOS los contenedores salian con `rms_error_mm: null` teniendo el numero
            # medido a mano. Importa porque una registracion automatica sin verificar es
            # provisional (§4.4), y el residuo es lo unico que dice cuanto de provisional:
            # 0,666 mm y 6 mm no permiten lo mismo. Se lee como atributo, no con `getattr`,
            # para que el dia que alguien lo renombre falle en vez de escribir null.
            rms_error_mm=t.rms_mm,
            computed=ahora,
            operator=operador,
            # ⚠️ **La capa se DECLARA, no se hereda de un defecto (B-5).** Es la 2 porque la
            # transformada la calcula un programa. Eso no quiere decir que no dependa de un
            # modelo: `crown_edge` sabe que parte del escaneo es corona por los numeros de
            # diente, que los puso uno. Se queda al quitar la inferencia, porque sin ella el
            # CBCT no tiene sitio, y `remove_inference` lo deja dicho en la cadena.
            regulatory=Regulatory(layer=2),
            # ⚠️ **Solo visualizacion, y es una afirmacion medida (D-9).** El residuo que
            # tenemos es el RMS sobre la poblacion solapada; no hay TRE ni error maximo
            # local, y sin ellos no se puede declarar apto para medir ni para planificar
            # una cirugia. Declarar la lista corta es lo que impide que un lector suponga
            # el resto — vacia significaria «no declarado» y seria peor.
            fit_for=apto,
        )]
        origin = self._campo_semilla(snapshot).get("origin")
        if origin is not None:
            shift = np.eye(4)
            shift[:3, 3] = np.asarray(origin, dtype=np.float64)
            result.append(Registration(
                id="reg.ct_centered_to_ios", source_frame=f"{FRAME_CBCT}.centered",
                target_frame=FRAME_IOS,
                transform_4x4_row_major=(np.linalg.inv(m) @ shift).ravel().tolist(),
                method=f"recorded_origin_then_{metodo}", computed=ahora,
                rms_error_mm=t.rms_mm,
                operator=f"auto:{self.name}@{self.version}",
                regulatory=Regulatory(layer=2),
                fit_for=apto,
            ))
        return result

    def _vistas(
        self, snapshot: TwinSnapshot, visita: Visit, etiquetas: Any | None,
        *, con_apariencia: bool, con_volumen: bool = False,
    ) -> tuple[list[View], list[str]]:
        """Las vistas del caso (§10), medidas sobre la malla EN EL FRAME CANONICO.

        Las posiciones salen del almacen, no del STL: son las mismas que ingirio el
        `mesh-agent` y siguen SIN transformar, que es justo lo que las hace estar en
        `frame.ios_master`. Las que usa el visor no valen — aquellas ya estan llevadas al
        marco del twin, que es el del CBCT, y encuadrarian la escena desde otro sitio.

        Las piezas con vista propia son las que llevan algo anotado. Una vista por diente
        etiquetado serian catorce entradas equivalentes; lo que hace util un deep-link es
        que apunte a donde alguien miro.
        """
        if etiquetas is None or snapshot.surface_ref is None:
            return [], [
                f"el .uos no lleva vistas ({VIEWS} va vacio): sin las etiquetas FDI del "
                "escaner no hay con que medir los ejes anatomicos, y bautizar los ejes "
                "principales de la nube produce nombres plausibles y a veces invertidos"
            ]
        malla = self.store.load(snapshot.surface_ref)
        return build_views(
            np.asarray(malla["positions"], dtype=np.float64),
            np.asarray(etiquetas),
            visita=visita.id,
            piezas=sorted({obs.region_id for obs in snapshot.regional}),
            con_apariencia=con_apariencia,
            con_volumen=con_volumen,
        )

    def _fhir(self, assets: list) -> dict[str, FHIRResource]:
        """El mapeo a FHIR R4 (§4.24): un TIPO de recurso por asset, y el caso entero.

        `case` no es un asset: es el `.uos` completo, como `DocumentReference` con el media
        type del formato en el adjunto. La clave es la del manifiesto de ejemplo (apendice C).
        """
        fuera = {
            "case": FHIRResource(
                resource_type="DocumentReference",
                note=f"the whole .uos as an attachment, content_type {MEDIA_TYPE}",
            )
        }
        for a in assets:
            if a.id == "asset.clinical" or a.id.startswith("asset.clinical_inferred_"):
                # ⚠️ NO `DocumentReference` como el resto de documentos: lo que lleva son
                # medidas por diente, y el recurso de FHIR para una medida clinica es
                # `Observation`. Mapearlo como adjunto lo dejaria fuera del alcance de
                # cualquier consulta del PMS, que es para lo que sirve el mapeo.
                fuera[a.id] = FHIRResource(
                    resource_type="Observation",
                    note="one Observation per tooth and per measurement, with its `subject` and "
                         "its FDI `bodySite`",
                )
                continue
            tipo, nota = _RECURSO[a.kind]
            fuera[a.id] = FHIRResource(resource_type=tipo, note=nota)
        return fuera

    def _malla_ingerida(self, snapshot: TwinSnapshot) -> dict | None:
        """La malla tal como la guardo el `mesh-agent`: vertices, caras y normales.

        ⚠️ **Esta y no el fichero STL**, y la diferencia importa: el STL es sopa de
        triangulos y esta es la malla deduplicada cuyo ORDEN DE VERTICES indexan las
        etiquetas FDI. Construir la escena del STL daria tres veces mas vertices y ninguna
        forma de casar la segmentacion con ellos.
        """
        if snapshot.surface_ref is None or self.store is None:
            return None
        try:
            malla = self.store.load(snapshot.surface_ref)
        except (KeyError, OSError, ValueError):
            return None
        return malla if "positions" in malla and "faces" in malla else None

    def _campo_semilla(self, snapshot: TwinSnapshot) -> dict[str, Any]:
        """Los arrays del campo que sembró el CBCT, o nada si no se pueden leer."""
        if snapshot.gaussian_field_ref is None or self.store is None:
            return {}
        try:
            return self.store.load(snapshot.gaussian_field_ref)
        except (KeyError, OSError, ValueError):
            return {}

    @staticmethod
    def _submuestreo(datos: dict[str, Any]) -> dict | None:
        """De `paso` y `n_origen` del campo semilla, cada cuántos vóxeles se quedó uno.

        El `cbct-agent` guarda el paso de submuestreo (el array de 3 enteros que
        indica cada cuántos vóxeles se quedó uno) y el número de vóxeles originales.
        Esto permite al consumidor del `.uos` saber cuántos vóxeles había antes: un
        PLY con 500K gaussianas y paso (3,3,1) indica ~4,5M vóxeles originales.
        """
        if "paso" not in datos or "n_origen" not in datos:
            return None
        import numpy as np

        paso_arr = np.asarray(datos["paso"], dtype=int)
        n_origen = int(datos["n_origen"])
        n_final = int(datos["centers"].shape[0])
        # `paso` viene en orden (z, y, x) del `occupied`; lo pasamos a (x, y, z)
        # para que el consumidor lo entienda sin conocer la interna del agente.
        paso_xyz = paso_arr[::-1].tolist()
        # ⚠️ **El umbral es parte del submuestreo, y faltaba (D-8).** «Una primitiva por
        # voxel OCUPADO» implica un umbral de densidad, y ese umbral **decide que tejido
        # aparece**: subirlo borra la dentina antes que el esmalte. Un descriptor que
        # declara `measured: true` y calla el umbral esta aplicando al reves la regla del
        # silencio — afirma que el campo es la medida cuando es la medida por encima de un
        # corte que alguien eligio. Con el, la capa se reproduce desde el DICOM
        # referenciado; sin el, no.
        rango = datos.get("hu_range")
        ocupacion = None
        if rango is not None:
            umbral = float(np.asarray(rango).ravel()[0])
            ocupacion = {
                "threshold": umbral,
                # La unidad es la del volumen de origen, y NO se llama HU: un CBCT no esta
                # calibrado en Hounsfield (D-7). El sidecar del volumen lo declara en
                # `calibrated_hu`.
                "unit": "grey_value",
                "note": (
                    "one primitive per voxel above this threshold. Raising it erases dentine "
                    "before enamel, so it changes WHICH TISSUE appears. Not HU unless the volume "
                    "sidecar declares `calibrated_hu: true`"
                ),
            }
        return {
            "step_voxels": paso_xyz,
            "from": n_origen,
            "to": n_final,
            # Paso uniforme, no aleatorio: la ingesta tiene que ser reproducible para que
            # la fiabilidad se pueda medir. Declararlo permite reproducir la capa.
            "method": "stride",
            **({} if ocupacion is None else {"occupancy": ocupacion}),
        }

    @staticmethod
    def _nota_color_ply(ruta: Path) -> str:
        """Lo que el PLY dice de su propio color, para que el sidecar no lo repita a mano.

        Se toman los `comment` desde el que abre `f_dc_*` hasta el ultimo seguido: son los
        que `gaussian_engine.apariencia._comentarios_color` escribe describiendo de donde
        salio el color y cuanto de el es medido. Si el fichero no los trae se dice eso, en
        vez de afirmar nada sobre un color que no se ha podido leer.
        """
        try:
            with ruta.open("rb") as f:
                crudo = f.read(65536)
        except OSError:
            return "the appearance PLY could not be read to describe its colour"
        fin = crudo.find(b"end_header")
        lineas = crudo[: fin if fin >= 0 else len(crudo)].decode("ascii", "replace")
        recogiendo, partes = False, []
        for linea in lineas.splitlines():
            if not linea.startswith("comment "):
                continue
            cuerpo = linea[len("comment "):].strip()
            if cuerpo.startswith("f_dc_"):
                recogiendo = True
            elif recogiendo and cuerpo.startswith(("opacity", "scale", "rot ", "units",
                                                   "unidades", "trained", "entrenado",
                                                   "region_id", "nx,ny,nz", "f_rest_")):
                break
            if recogiendo:
                partes.append(cuerpo)
        if not partes:
            return "the appearance PLY does not say where its colour comes from"
        return " ".join(partes)

    @staticmethod
    def _cabecera_ply(ruta: Path) -> tuple[str | None, int | None, list[str]]:
        """`(unidades, n_primitivas, propiedades)` leidas DEL FICHERO.

        ⚠️ **El descriptor describe el fichero, asi que pregunta al fichero.** Antes
        afirmaba `units: "mm"` con un literal y `n_primitives` con el numero del snapshot;
        el PLY de apariencia estaba en el espacio normalizado de Blender y tenia 118.041
        gaussianas, y el sidecar decia milimetros y 1.341.990. Las dos mentiras eran
        invisibles porque nada las contrastaba con el fichero que describian.

        ⚠️ **Las propiedades tambien salen del fichero.** El esquema de la apariencia se
        enumeraba a mano en `esquema_apariencia()`; el escritor paso a emitir `region_id` y
        la lista no se entero, asi que el dato viajaba en el PLY **sin declararse en el
        sidecar** — invisible para cualquier lector que no sea el nuestro.

        Se lee solo la cabecera —ASCII, hasta `end_header`— y por eso no importa que el
        PLY pese ochenta megas. Y devuelve `None` en vez de un valor por defecto cuando el
        fichero no lo declara: ese es justo el caso en el que suponer volvio a fallar.
        """
        try:
            with ruta.open("rb") as f:
                crudo = f.read(65536)
        except OSError:
            return None, None, []
        fin = crudo.find(b"end_header")
        texto = crudo[: fin if fin >= 0 else len(crudo)].decode("ascii", "replace")
        unidades = n = None
        propiedades: list[str] = []
        for linea in texto.splitlines():
            # `units` es lo que se escribe hoy; `unidades`, lo que decian los ficheros de
            # antes. Aqui se siguio buscando solo la palabra vieja, y una apariencia en el
            # espacio de Blender volvia a salir declarada en milimetros.
            if linea.startswith(("comment units ", "comment unidades ")):
                unidades = linea.split(maxsplit=2)[2].strip()
            elif linea.startswith("element vertex "):
                try:
                    n = int(linea.split()[2])
                except (IndexError, ValueError):
                    n = None
            elif linea.startswith("property ") and not linea.startswith("property list"):
                partes = linea.split()
                if len(partes) == 3:
                    propiedades.append(partes[2])
        return unidades, n, propiedades

    def _descriptor_gs(
        self, snapshot: TwinSnapshot, *, papel: str, medido: bool, marco: str,
        nota: str, submuestreo: dict | None = None,
        esquema_override: list | None = None,
        perfil_override: str | None = None,
        n_primitives_override: int | None = None,
        unidades_override: str | None = None,
    ) -> dict[str, Any]:
        """El sidecar de un asset de gaussianas: que es y con que semantica.

        ⚠️ **`esquema_campo` viaja tal cual**, y es la pieza que evita el fallo silencioso
        que el contrato del twin ya documenta: el PLY de facto de 3DGS usa `scale_0..2` y
        `rot_0..3` con los MISMOS nombres y guarda el LOGARITMO de la escala; aqui van
        milimetros lineales. Un visor estandar abriendo esto no fallaria — exponenciaria
        nuestros milimetros y renderizaria basura con muy buen aspecto. Por eso las
        columnas se declaran en vez de suponerse.

        ⚠️ **Overrides para la capa de apariencia.** La capa `asset.gs` tiene un esquema
        de columnas DISTINTO al campo de densidad (INRIA: `f_dc_*`, `opacity` en logit,
        `scale_*` en log). Los overrides permiten al UOS usar el esquema correcto sin
        cambiar el snapshot (que sigue apuntando al campo de densidad).
        """
        esquema = esquema_override if esquema_override is not None else snapshot.esquema_campo
        # ⚠️ Normalizado: un snapshot persistido antes de la 0.4 dice `histora-twin/1.0`, y
        # un contenedor 0.4 no puede llevar dentro un nombre 0.3 (`uos.identificadores`).
        perfil = normaliza_perfil(
            perfil_override if perfil_override is not None else snapshot.perfil_campo
        )
        n_prim = (n_primitives_override
                  if n_primitives_override is not None
                  else snapshot.n_primitives)
        resultado: dict[str, Any] = {
            "role": papel,
            "measured": medido,
            "note": nota,
            "profile": perfil,
            "frame": marco,
            # ⚠️ `mm` es el defecto del formato, no una afirmacion sobre este fichero: los
            # campos de densidad se escriben aqui mismo y en milimetros por construccion.
            # Un asset escrito por otro paquete —la apariencia— pasa lo que su fichero
            # DECLARA, y si no declara nada eso se ve en el sidecar. Ver `_cabecera_ply`.
            "units": unidades_override or "mm",
            "n_primitives": n_prim,
            "columns": [_columna(c) for c in esquema],
        }
        if submuestreo is not None:
            # `subsampling` y no `submuestreo`: es formato de cable, lo lee un tercero.
            resultado["subsampling"] = submuestreo
        return resultado

    def _extensiones(self, assets: list) -> dict[str, Extension]:
        """Las extensiones que lleva este caso (§12), dichas en voz alta.

        Sin esto, un lector ajeno ignora nuestras extensiones **sin enterarse de que las
        ignora**, que convierte un formato abierto en uno que solo su emisor lee entero.
        Con esto puede decidir: leerlas, saltarlas a sabiendas, o avisar al usuario.
        """
        ids = {a.id: a.uri for a in assets}
        fuera: dict[str, Extension] = {}
        if "asset.clinical" in ids:
            fuera["uos_clinical"] = Extension(
                name="uos_clinical", version="2.0", uri=ids["asset.clinical"],
                schema_id="uos-clinical/2.0",
                description=(
                    "clinical attributes per tooth (pH, roots, canals, findings) and measurements "
                    "that belong to no tooth, each with where it comes from. The base format sends "
                    "them to FHIR, and then a .uos on its own could not answer what the report "
                    "says about a tooth"
                ),
            )
        if "asset.record" in ids:
            fuera[EXT_RECORD] = Extension(
                name=EXT_RECORD, version="1.0", uri=ids["asset.record"],
                schema_id=ESQUEMA_RECORD,
                description=(
                    "the dental record, filled in by a person: why the patient comes, their "
                    "health, the state of the mouth and what is asked for. Each entry says whether "
                    "it is on record, absent, unknown or was never asked, and the record carries "
                    "the notices of what is missing for its purpose"
                ),
            )
        if any(a.id.startswith("asset.clinical_inferred_") for a in assets):
            fuera["uos_clinical_inference"] = Extension(
                name="uos_clinical_inference", version="1.0",
                schema_id="uos-clinical-inference/1.0",
                description="clinical values in derived/ that come from a model or depend on one, "
                            "payload uos-clinical/2.0, with model and sources. An unresolved "
                            "source asks for review",
            )
        if "asset.field" in ids:
            fuera["uos_gs_measured"] = Extension(
                name="uos_gs_measured", version="1.0",
                description=(
                    "a `.gs.json` descriptor per Gaussian layer: whether it is MEASURED or "
                    "reconstructed, how its density is read and what each column is. 3DGS is "
                    "usually appearance; here there are layers with the density of a CBCT, in the "
                    "frame of the patient"
                ),
            )
        # ⚠️ **La reversibilidad existe y el contenedor no la declaraba.** De este `.uos`
        # sale una malla de arcada con color por vertice, codigo FDI y la marca de que
        # vertices llevan color MEDIDO — sin tocar el escaner original, que viaja fuera.
        # Eso es lo que el proyecto entiende por reversible: regenerar, no transportar. Y
        # sin embargo no habia nada en el manifiesto que lo dijera: quien recibiera el
        # fichero sin conocer nuestro script no tenia forma de saber que se puede hacer,
        # con que assets ni que columnas saldrian. Un formato abierto cuya propiedad
        # principal solo conoce el emisor no es abierto.
        #
        # No se mete la malla mejorada DENTRO a proposito: ya esta ahi, repartida entre la
        # geometria de `asset.scene` y el color de `asset.appearance`. Llevarla ademas
        # serian 19 MB para duplicar una geometria que el contenedor sabe reconstruir, y
        # dos verdades sobre la misma superficie que pueden divergir.
        if "asset.scene" in ids:
            fuera["uos_reversible"] = Extension(
                name="uos_reversible", version="1.0",
                schema_id="uos-reversible/1.0",
                description=(
                    "the mesh of the arch is regenerated from `asset.scene`, with the geometry and "
                    "the vertex order of the scan. What a model decided is added from `derived/` "
                    "while it is there: the FDI code of each vertex from `derived/seg_teeth`, by "
                    "index, and its colour from `derived/appearance.glb`: that of the Gaussians "
                    "covering it within 3 sigmas, weighted by alpha, each with the colour of its "
                    "degree 0 times `color_gain`. A column says which vertices got one"
                ),
            )
        return fuera
