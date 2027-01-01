"""Exporta el **campo gaussiano** del `TwinSnapshot` a PLY binario, en mm reales.

Es el segundo canal de la familia de exportación: `gaussian_field_ref` → fichero. El
primero (`stl.py`) materializa la superficie medida por el escáner; éste materializa lo
que el escáner no puede ver, que es el interior que sembró el CBCT.

## Por qué NO es un `.ply` de 3D Gaussian Splatting

La convención de INRIA guarda `opacity` y armónicos esféricos `f_dc_*`/`f_rest_*`, o sea
**color y transparencia**. Este campo no tiene ninguno de los dos: el contrato sustituye
la opacidad α por `density` (σₙ ≥ 0), que es atenuación radiológica Beer-Lambert, y un
CBCT no mide color. Escribir un PLY con la cabecera de INRIA lo haría abrible en
cualquier visor de splats — y ese visor pintaría un color inventado sobre una magnitud
física, que es peor que no abrirlo.

Así que se escriben **las propiedades que existen** y la cabecera declara las unidades.
Quien quiera un splat de color tiene que decidir de dónde saca el color, y eso es una
decisión de producto, no una conversión de formato.

## Dos marcos, los dos definidos por el dato

El `cbct-agent` centra el campo en el origen (`centers -= mundo.mean(0)`) y **guarda el
desplazamiento** en `origin`. Con eso hay dos preguntas legítimas:

* `frame="twin"` (por defecto) — tal como vive en el twin, centrado. Es el marco en el
  que están las coordenadas del snapshot.
* `frame="cbct"` — devuelto a los milímetros del DICOM, sumando `origin`. Es el que
  superpone con la serie original y con cualquier medida hecha sobre ella.

⚠ **Diferencia con `stl.py`, y no es cosmética.** Allí `frame="twin"` aplica
`Provenance.transform`, que la escribe la fusión geométrica registrando contra lo que el
llamante le pase como `target` — el pipeline no fija ese marco. Aquí los dos marcos salen
de arrays del propio artefacto, así que no dependen de quién llamó. Cerrar ese hueco del
contrato de fusión es trabajo del protocolo entre agentes, no de un exportador.

## Precisión: se escribe `double`, a propósito

Un splat convencional usa float32. Aquí las posiciones van en float64 para que la
verificación por relectura mida **bugs** —endianness, orden de propiedades, un stride mal
calculado— y no el redondeo del formato. Si el número que sale de `_verify` no es 0, hay
un fallo real que buscar; con float32 saldría siempre un ruido de fondo que taparía uno
pequeño.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any, Literal

import numpy as np
from core_schemas import ColumnaCampo, ModalityStatus, TwinSnapshot

from export_agents.base import (
    REVERSIBILITY_BUDGET_MM,
    BaseExportAgent,
    ExportOutput,
    SurfaceStore,
)

FieldFrame = Literal["twin", "cbct"]
FIELD_FRAMES: tuple[FieldFrame, ...] = ("twin", "cbct")

_PROPIEDADES: tuple[tuple[str, str], ...] = (
    ("x", "double"), ("y", "double"), ("z", "double"),
    ("scale_0", "float"), ("scale_1", "float"), ("scale_2", "float"),
    ("rot_0", "float"), ("rot_1", "float"), ("rot_2", "float"), ("rot_3", "float"),
    ("density", "float"),
)

# Propiedades que solo existen si alguien las produjo. `region_id` la escribe el
# `segmentation-agent`, y un campo sin segmentar no la tiene — declararla siempre
# obligaría a rellenarla con ceros, que en el convenio del agente significan «sin
# asignar» y son indistinguibles de un campo que sí se segmentó y no encontró nada.
_OPCIONALES: tuple[tuple[str, str], ...] = (
    ("region_id", "short"),
    # De qué modalidad viene cada gaussiana. Solo la escribe el compuesto, porque solo él
    # mezcla dos: un campo de una sola fuente no la necesita. Ver `compuesto.py`.
    ("source_modality", "short"),
)
_TIPOS = {"double": np.float64, "float": np.float32, "short": np.int16}

_CLAVES_MINIMAS = ("centers", "scales", "rotations", "density")

# Qué columnas escribe cada array del campo. Lo declara el exportador porque es quien lo
# sabe: `centers` sale como x/y/z y `rotations` como `rot_*`, y ninguna regla de recorte
# de cadenas acierta con las dos.
#
# Sirve además de contrato hacia fuera: un array del campo que NO esté aquí es uno que
# este exportador no sabe escribir, y por tanto se pierde al exportar. Eso es exactamente
# lo que le pasó a `region_id`, y el orquestador lo comprueba con este mapa
# (`IngestionPipeline._columnas_del_campo`).
COLUMNAS_DE_ARRAY: dict[str, tuple[str, ...]] = {
    "centers": ("x", "y", "z"),
    "scales": ("scale_0", "scale_1", "scale_2"),
    "rotations": ("rot_0", "rot_1", "rot_2", "rot_3"),
    "density": ("density",),
    "region_id": ("region_id",),
    "source_modality": ("source_modality",),
}


# Qué es cada columna, **en máquina**. Vive aquí, junto a `COLUMNAS_DE_ARRAY`, porque es
# el mismo conocimiento: el exportador es quien sabe qué escribe y con qué semántica.
#
# ⚠️ Lo importante de esta tabla es `escala`. El PLY de facto de 3DGS usa `scale_0..2` y
# `rot_0..3` con los MISMOS nombres y guarda el **logaritmo** de la escala; aquí van
# milímetros lineales. Un visor estándar abriendo este fichero no fallaría: exponenciaría
# nuestros milímetros y renderizaría basura con buen aspecto. Por eso el snapshot declara
# además `perfil_campo`, para que un lector pueda negarse en vez de adivinar.
ESQUEMA_COLUMNAS: dict[str, dict] = {
    "x": {"unidad": "mm", "significado": "Gaussian centre"},
    "y": {"unidad": "mm", "significado": "Gaussian centre"},
    "z": {"unidad": "mm", "significado": "Gaussian centre"},
    "scale_0": {"unidad": "mm", "significado": "ellipsoid sigma, NOT its logarithm"},
    "scale_1": {"unidad": "mm", "significado": "ellipsoid sigma, NOT its logarithm"},
    "scale_2": {"unidad": "mm", "significado": "ellipsoid sigma, NOT its logarithm"},
    "rot_0": {"significado": "normalised quaternion (w, x, y, z) — w component"},
    "rot_1": {"significado": "normalised quaternion (w, x, y, z) — x component"},
    "rot_2": {"significado": "normalised quaternion (w, x, y, z) — y component"},
    "rot_3": {"significado": "normalised quaternion (w, x, y, z) — z component"},
    "density": {
        "unidad": "normalised_sigma",
        "significado": "normalised attenuation in [0,1] over the grey range. NOT opacity",
    },
    "region_id": {
        "significado": "tooth the Gaussian belongs to; 0 = unassigned",
        "vocabulario": "ISO-3950",
        "medido": False,
        "derivado_de": "segmentation-agent",
    },
    "source_modality": {
        "significado": "modality it comes from: 0 = CBCT (measured density), "
        "1 = intraoral scanner (measured shape)",
        "medido": False,
        "derivado_de": "composite-export-agent",
    },
}


def esquema_del_campo(arrays: dict) -> list[ColumnaCampo]:
    """Las columnas que este exportador escribiria para `arrays`, ya descritas.

    Se deriva de lo que el campo trae, no de una lista fija: un campo sin segmentar no
    declara `region_id`, igual que no la escribe. Declarar de mas seria tan mentira como
    declarar de menos.
    """
    columnas = []
    for clave in arrays:
        for prop in COLUMNAS_DE_ARRAY.get(clave, ()):
            spec = ESQUEMA_COLUMNAS.get(prop)
            if spec is not None:
                columnas.append(ColumnaCampo(nombre=prop, **spec))
    return columnas


def esquema_de_propiedades(propiedades: Iterable[str]) -> list[ColumnaCampo]:
    """Las columnas de un PLY ya escrito, descritas a partir de **sus** propiedades.

    ⚠️ **Existe porque el esquema de un fichero se saca del fichero, no del snapshot.**
    El sidecar del compuesto reutilizaba `esquema_campo`, que describe el campo SEMILLA, y
    el compuesto trae ademas `source_modality` —de que modalidad viene cada gaussiana—. Esa columna
    viajaba en los bytes y no en el descriptor: un lector ajeno no podia separar el CBCT
    del escaner dentro de un fichero que mezcla los dos, que es justo para lo que existe.

    Es el mismo fallo que ya se arreglo aqui con `n_primitives` (el sidecar decia 1.341.990
    sobre un fichero de 1.454.057): se corrigio la cuenta y no la lista de columnas.

    Se respeta el orden recibido — quien reconstruya el registro desde `columns` lo
    necesita —, y una propiedad que este exportador no sabe describir se omite en vez de
    inventarse una semantica.
    """
    return [
        ColumnaCampo(nombre=p, **ESQUEMA_COLUMNAS[p])
        for p in propiedades
        if p in ESQUEMA_COLUMNAS
    ]


def densidad_a_hu(density: np.ndarray, hu_range: np.ndarray) -> np.ndarray:
    """Deshace la normalización del `cbct-agent`: σ ∈ [0, 1] → unidades Hounsfield.

    ⚠ **No es invertible en la saturación.** El agente satura a 1 todo lo que pasa de
    `hu_range[1]`, así que un σ de 1,0 significa «≥ ese valor», no «ese valor». El esmalte
    cae ahí de lleno. Se devuelve el extremo porque es la cota inferior correcta, pero
    quien mida densidades absolutas de esmalte tiene que volver al DICOM.
    """
    bajo, alto = float(hu_range[0]), float(hu_range[1])
    return np.asarray(density, dtype=np.float64) * (alto - bajo) + bajo


def escribe_ply(destino: Path, columnas: dict[str, np.ndarray], *, comentarios: list[str]) -> None:
    """PLY binario little-endian: `_PROPIEDADES` en ese orden, más las opcionales que haya.

    Las obligatorias no se buscan en `columnas`: si falta una, esto revienta, que es lo
    correcto — un campo gaussiano sin `density` no es un campo gaussiano.
    """
    props = [*_PROPIEDADES, *(p for p in _OPCIONALES if p[0] in columnas)]
    n = len(columnas["x"])
    cabecera = ["ply", "format binary_little_endian 1.0"]
    cabecera += [f"comment {c}" for c in comentarios]
    cabecera.append(f"element vertex {n}")
    cabecera += [f"property {tipo} {nombre}" for nombre, tipo in props]
    cabecera.append("end_header")

    dtype = np.dtype([(nombre, _TIPOS[tipo]) for nombre, tipo in props])
    filas = np.empty(n, dtype=dtype)
    for nombre, _ in props:
        filas[nombre] = columnas[nombre]

    destino.parent.mkdir(parents=True, exist_ok=True)
    with destino.open("wb") as fh:
        fh.write(("\n".join(cabecera) + "\n").encode("ascii"))
        fh.write(filas.tobytes())


def metadatos_ply(ruta: Path) -> dict[str, str]:
    """Las lineas `comment` de la cabecera, indexadas por su primera palabra.

    `comment frame twin` sale como `{"frame": "twin"}`. La cabecera ya declaraba estas
    cosas —el marco, el `origin_mm`, el `grey_range`— y hasta hoy no las leia nadie: eran
    prosa para una persona. Que sean legibles es lo que permite a un consumidor **leer**
    en que marco viene el fichero en vez de deducirlo de los datos.

    ⚠️ Esa deduccion es justo el fallo que este lector existe para cerrar. El verificador
    del render recentraba restando el centroide de la nube, lo cual era exacto **mientras**
    `origin` fuese la media —el `cbct-agent` la escribe asi—. El `gaussian-engine` ajusta
    elipsoides y mueve el centroide 4,4 mm, y aquella resta inocua paso a ser una
    traslacion: el ciclo caia a 14,1 dB comparando dos encuadres distintos. Un dato que el
    fichero DECLARA no se adivina.
    """
    fuera: dict[str, str] = {}
    with ruta.open("rb") as fh:
        while True:
            linea = fh.readline()
            if not linea:
                raise ValueError(f"{ruta} se acaba sin `end_header`: no es un PLY completo.")
            texto = linea.decode("ascii", errors="replace").strip()
            if texto == "end_header":
                return fuera
            if texto.startswith("comment "):
                partes = texto[len("comment "):].split(maxsplit=1)
                if partes:
                    # Se conserva la PRIMERA: la cabecera lleva varias lineas de prosa y
                    # una clave repetida significaria que alguien anadio una frase que
                    # empieza igual, no que el valor haya cambiado.
                    fuera.setdefault(partes[0], partes[1] if len(partes) > 1 else "")


def lee_ply(ruta: Path) -> dict[str, np.ndarray]:
    """Relee lo escrito por `escribe_ply`. Es la mitad que hace medible el round-trip.

    Se parsea la cabecera de verdad —no se asume el orden ni el número de propiedades—
    porque el punto de releer es cazar precisamente ese tipo de desajuste.
    """
    with ruta.open("rb") as fh:
        lineas: list[str] = []
        while True:
            linea = fh.readline()
            if not linea:
                raise ValueError(f"{ruta} se acaba sin `end_header`: no es un PLY completo.")
            texto = linea.decode("ascii").strip()
            lineas.append(texto)
            if texto == "end_header":
                break
        if lineas[0] != "ply":
            raise ValueError(f"{ruta} no empieza por `ply`.")
        if "binary_little_endian" not in lineas[1]:
            raise ValueError(f"Formato no soportado: {lineas[1]!r}")

        n = next(
            (int(x.split()[2]) for x in lineas if x.startswith("element vertex")), None
        )
        if n is None:
            raise ValueError(f"{ruta} no declara `element vertex`.")
        props = [
            (x.split()[2], x.split()[1]) for x in lineas if x.startswith("property ")
        ]
        dtype = np.dtype([(nombre, _TIPOS[tipo]) for nombre, tipo in props])
        crudo = fh.read()

    esperado = n * dtype.itemsize
    if len(crudo) != esperado:
        raise ValueError(
            f"{ruta} declara {n} vértices ({esperado} bytes de carga) pero trae "
            f"{len(crudo)}. El fichero está truncado o la cabecera miente."
        )
    filas = np.frombuffer(crudo, dtype=dtype, count=n)
    return {nombre: np.asarray(filas[nombre]) for nombre, _ in props}


# -----------------------------------------------------------------------
# PLY INRIA 3DGS — formato de apariencia (color real del paciente)
# -----------------------------------------------------------------------

# Coeficiente DC de los armonicos esfericos (grado 0).
C0 = 0.28209479177387814

# Propiedades INRIA 3DGS grado 0 (las mismas que usa el visor web).
PROPIEDADES_INRIA = (
    "x", "y", "z",
    "nx", "ny", "nz",
    "f_dc_0", "f_dc_1", "f_dc_2",
    "opacity",
    "scale_0", "scale_1", "scale_2",
    "rot_0", "rot_1", "rot_2", "rot_3",
)


def escribe_inria(
    destino: Path,
    params: dict[str, np.ndarray],
    *,
    perfil: str = "uos-gs-appearance/1.0",
    n_vistas: int = 0,
    iteraciones: int = 0,
    acquisition_id: str = "",
) -> None:
    """PLY binario en formato INRIA 3DGS (grado 0 de armonicos esfericos).

    Propiedades:
    - x, y, z: double (float64) — centro de la gaussiana en mm
    - nx, ny, nz: float (float32) — normales (0,0,0 para campos)
    - f_dc_0..2: float (float32) — color RGB (coeficiente DC de SH)
    - opacity: float (float32) — opacidad (logit)
    - scale_0..2: float (float32) — escala (logaritmo de mm)
    - rot_0..3: float (float32) — cuaternion (w, x, y, z)

    Diferencia con `escribe_ply`:
    - density → opacity (con transformacion logit)
    - sin region_id (la apariencia no segmenta)
    - scale en log (convencion INRIA, no lineal)
    - color por gaussiana (f_dc_*)
    """
    n = len(params["means"])
    pos = params["means"].astype(np.float64)
    col = params["colors"].astype(np.float64)  # ya en [0,1]
    esc = params["scales"].astype(np.float64)  # ya en log
    rot = params["quats"].astype(np.float64)   # ya normalizado
    opa = params["opacities"].astype(np.float64)  # ya en logit

    # Color RGB → SH DC coefficient: f_dc = (color - 0.5) / C0
    f_dc = (col - 0.5) / C0

    cabecera = [
        "ply",
        "format binary_little_endian 1.0",
        f"comment written by gaussian-engine@{perfil}",
        f"comment acquisition_id {acquisition_id}",
        "comment INRIA 3DGS degree-0 profile - APPEARANCE, not measured",
        "comment the Gaussians are NOT the scanner vertices: the optimiser moved,",
        "comment split and pruned them. No 1:1 correspondence with what was measured.",
        "comment f_dc_* = the patient's real RGB colour (SH DC coefficient)",
        "comment opacity = display opacity (logit), NOT radiological attenuation",
        "comment scale is logarithmic (INRIA convention), NOT linear mm",
        "comment rot is a normalised quaternion (w,x,y,z)",
        f"comment trained against {n_vistas} EEVEE renders, {iteraciones} iterations",
        f"element vertex {n}",
        *(f"property float {p}" for p in PROPIEDADES_INRIA),
        "end_header",
    ]

    # Construir array estructurado
    dtype = np.dtype([
        ("x", "<f8"), ("y", "<f8"), ("z", "<f8"),
        ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
        ("f_dc_0", "<f4"), ("f_dc_1", "<f4"), ("f_dc_2", "<f4"),
        ("opacity", "<f4"),
        ("scale_0", "<f4"), ("scale_1", "<f4"), ("scale_2", "<f4"),
        ("rot_0", "<f4"), ("rot_1", "<f4"), ("rot_2", "<f4"), ("rot_3", "<f4"),
    ])
    filas = np.empty(n, dtype=dtype)
    filas["x"] = pos[:, 0]
    filas["y"] = pos[:, 1]
    filas["z"] = pos[:, 2]
    filas["nx"] = 0.0
    filas["ny"] = 0.0
    filas["nz"] = 0.0
    filas["f_dc_0"] = f_dc[:, 0].astype(np.float32)
    filas["f_dc_1"] = f_dc[:, 1].astype(np.float32)
    filas["f_dc_2"] = f_dc[:, 2].astype(np.float32)
    filas["opacity"] = opa.astype(np.float32)
    filas["scale_0"] = esc[:, 0].astype(np.float32)
    filas["scale_1"] = esc[:, 1].astype(np.float32)
    filas["scale_2"] = esc[:, 2].astype(np.float32)
    filas["rot_0"] = rot[:, 0].astype(np.float32)
    filas["rot_1"] = rot[:, 1].astype(np.float32)
    filas["rot_2"] = rot[:, 2].astype(np.float32)
    filas["rot_3"] = rot[:, 3].astype(np.float32)

    destino.parent.mkdir(parents=True, exist_ok=True)
    with destino.open("wb") as f:
        f.write(("\n".join(cabecera) + "\n").encode("ascii"))
        f.write(filas.tobytes())


class FieldExportAgent(BaseExportAgent):
    """Materializa `gaussian_field_ref` como PLY, y mide cuánto se parece al twin.

    Como en `stl.py`, **la medida es el producto tanto como el fichero**:
    `max_deviation_mm` sale de releer lo que se acaba de escribir, no de estimar el error
    del formato.
    """

    name = "field-export-agent"
    version = "0.1.0"

    def __init__(
        self,
        store: SurfaceStore,
        *,
        frame: FieldFrame = "twin",
        verify: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if frame not in FIELD_FRAMES:
            raise ValueError(f"frame debe ser uno de {FIELD_FRAMES}, no {frame!r}")
        self.store = store
        self.frame: FieldFrame = frame
        self.verify = verify

    def _export(  # type: ignore[override]
        self, snapshot: TwinSnapshot, destination: Path, *, frame: FieldFrame | None = None
    ) -> ExportOutput:
        marco: FieldFrame = frame or self.frame
        if marco not in FIELD_FRAMES:
            raise ValueError(f"frame debe ser uno de {FIELD_FRAMES}, no {marco!r}")

        # `gaussian_field_ref` es obligatorio en el contrato: sin campo no hay snapshot,
        # así que aquí una referencia ausente no es «modalidad que falta» sino un twin
        # mal formado. `load` lanza si cuelga, y `export` lo convierte en FAILED.
        arrays = self.store.load(snapshot.gaussian_field_ref)
        faltan = [k for k in _CLAVES_MINIMAS if k not in arrays]
        if faltan:
            raise ValueError(
                f"El artefacto {snapshot.gaussian_field_ref} no contiene "
                f"{', '.join(f'`{k}`' for k in faltan)}: no es un campo gaussiano exportable."
            )

        centers = np.asarray(arrays["centers"], dtype=np.float64)
        comentarios = [
            f"written by {self.qualified}",
            f"acquisition_id {snapshot.acquisition_id}",
            f"frame {marco}",
            "density is normalised sigma_n in [0,1] (Beer-Lambert attenuation), NOT opacity",
            "scale in mm; rot is a quaternion (w,x,y,z)",
        ]

        if marco == "cbct":
            if "origin" not in arrays:
                # Fail-loud del ADR 001: el desplazamiento depende del dato y ninguna
                # versión del agente lo recomputa. Entregar el campo centrado diciendo
                # que va en coordenadas del CBCT sería el fallo callado que peor escala:
                # todo lo que se mida encima saldría desplazado y con buen aspecto.
                raise ValueError(
                    f"El artefacto {snapshot.gaussian_field_ref} no trae `origin`, así que "
                    "no se puede devolver a coordenadas del CBCT. Lo ingirió una versión "
                    "del `cbct-agent` anterior a que se guardase el centrado; hay que "
                    "reingerir la serie. Usa frame='twin' para exportarlo tal como está."
                )
            origin = np.asarray(arrays["origin"], dtype=np.float64)
            centers = centers + origin
            comentarios.append(
                "origin_mm " + " ".join(repr(float(v)) for v in origin)
            )
            comentarios.append("coordinates in DICOM mm (centers + origin)")
        else:
            comentarios.append("coordinates centred on the origin; add `origin` for the CBCT")

        if "hu_range" in arrays:
            # Se llama `grey` y no HU: un CBCT no esta calibrado en Hounsfield (D-7).
            bajo, alto = np.asarray(arrays["hu_range"], dtype=np.float64)
            comentarios.append(
                f"grey_range {float(bajo)!r} {float(alto)!r}  (grey = density*(high-low)+low)"
            )

        escalas = np.asarray(arrays["scales"], dtype=np.float32)
        rotaciones = np.asarray(arrays["rotations"], dtype=np.float32)
        densidad = np.asarray(arrays["density"], dtype=np.float32)
        columnas: dict[str, np.ndarray] = {
            "x": centers[:, 0], "y": centers[:, 1], "z": centers[:, 2],
            "scale_0": escalas[:, 0], "scale_1": escalas[:, 1], "scale_2": escalas[:, 2],
            "rot_0": rotaciones[:, 0], "rot_1": rotaciones[:, 1],
            "rot_2": rotaciones[:, 2], "rot_3": rotaciones[:, 3],
            "density": densidad,
        }

        # El campo segmentado trae una etiqueta FDI por gaussiana, y perderla al exportar
        # dejaría el fichero mudo sobre lo único que el pipeline sabe de anatomía: qué
        # trozo es qué diente. Se escribe solo si existe — ver `_OPCIONALES`.
        if "region_id" in arrays:
            region = np.asarray(arrays["region_id"], dtype=np.int16)
            columnas["region_id"] = region
            dientes = np.unique(region[region > 0])
            comentarios.append(
                f"region_id is the per-Gaussian FDI code, 0 = unassigned "
                f"({len(dientes)} tooth/teeth labelled)"
            )

        motivos = self._partial_reasons(snapshot)
        if motivos:
            comentarios.append("PARTIAL: this twin needs human review")
        escribe_ply(destination, columnas, comentarios=comentarios)

        desviacion = self._verify(destination, centers) if self.verify else None
        if desviacion is not None and desviacion > REVERSIBILITY_BUDGET_MM:
            motivos.append(
                f"el campo exportado se desvía {desviacion:.4f} mm del del twin, por "
                f"encima del presupuesto de {REVERSIBILITY_BUDGET_MM} mm del brief."
            )

        return self._outcome(
            ModalityStatus.OK,
            path=destination,
            format="ply",
            frame=marco,
            # Una gaussiana es un vértice del PLY. No hay caras: un campo no es una malla,
            # y dejar `n_faces` a None lo dice mejor que un 0 que parece una malla vacía.
            n_vertices=int(len(centers)),
            max_deviation_mm=desviacion,
            hitl_reasons=motivos,
        )

    def _verify(self, ruta: Path, centers: np.ndarray) -> float:
        """Desviación máxima entre lo que se quiso escribir y lo que quedó en disco."""
        leido = lee_ply(ruta)
        vuelta = np.column_stack([leido["x"], leido["y"], leido["z"]])
        if vuelta.shape != centers.shape:
            raise ValueError(
                f"La relectura de {ruta} da {vuelta.shape} y se escribieron "
                f"{centers.shape}: el fichero no representa el campo."
            )
        return float(np.abs(vuelta - centers).max())
