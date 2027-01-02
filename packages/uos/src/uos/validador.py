"""`uos-valida`: comprueba que un `.uos` es lo que dice ser (§13.2).

Los niveles de conformidad del spec —Core, Vol, Sig, Full— no son etiquetas: son lo que
permite a un implementador decir «soporto esto» sin ambiguedad, y a un emisor saber si su
fichero se va a poder abrir. Se comprueban aqui y no en el escritor porque **un validador
tiene que poder correr sobre un fichero que escribio otro**.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import zipfile
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, get_args

from core_schemas import MeasurementError
from pydantic import BaseModel, ValidationError

from uos.clinico import OBSERVATIONS
from uos.contenedor import (
    MANIFIESTO,
    empieza_por_el_manifiesto,
    identidad_dicom_de,
    read_manifest_from,
)
from uos.derivados import LabelCorrection, ModelOutput
from uos.escena import DensityReading, lleva_densidad
from uos.ficha import RECORD, Record, identifying, problems, shape_errors
from uos.identificadores import (
    ESQUEMA_CLINICAL,
    ESQUEMA_CLINICAL_INFERENCE,
    ESQUEMA_RECORD,
    EXT_RECORD,
    LECTURA_DE_DENSIDAD,
    LEGADO_0_3,
    PERFIL_TWIN,
    canonico,
    nombres_legados,
)
from uos.manifiesto import (
    UOS_VERSION,
    AnatomicalConvention,
    Asset,
    AssetKind,
    Deidentification,
    Manifest,
    PHIState,
    Registration,
    RegistrationFitness,
    digesto_de_partes,
    mal_nombrada,
)
from uos.procedencia import CHAIN, SIGNATURES, Chain, desorden, revisa_cadena
from uos.version import Lectura, como_leer
from uos.vistas import VIEWS, View

# La version del INFORME, que no es la del contenedor validado: el esquema publicado
# `schemas/uos-validation-report-<v>.schema.json` la exige con un `const`, y hasta ahora
# estaba escrita dos veces —aqui a mano y alli a mano— con el resultado previsible: el
# esquema pedia "0.2" mientras esto emitia "0.3", asi que un informe de la implementacion
# de referencia NO validaba contra su propio esquema. Va atada a `UOS_VERSION` porque hoy
# avanzan juntas; si algun dia el formato del informe cambia sin que cambie el del
# contenedor, este es el sitio donde separarlas, y se vera.
REPORTE_VERSION = UOS_VERSION


class Conformance(StrEnum):
    CORE = "UOS-Core"      # manifiesto + mesh_gs_scene + image2d
    VOL = "UOS-Vol"        # + volumen
    SIG = "UOS-Sig"        # + senales
    FULL = "UOS-Full"


_EXIGE = {
    Conformance.CORE: {AssetKind.MESH_GS_SCENE},
    Conformance.VOL: {AssetKind.MESH_GS_SCENE, AssetKind.VOLUME},
    Conformance.SIG: {AssetKind.MESH_GS_SCENE, AssetKind.SIGNAL},
    Conformance.FULL: {AssetKind.MESH_GS_SCENE, AssetKind.VOLUME, AssetKind.SIGNAL},
}


class Finding(str):
    """Un hallazgo del validador: **es** su mensaje, y ademas lleva con que regla choca.

    Hereda de `str` a proposito. Todo lo que ya trataba `errors` como una lista de
    cadenas —comparar, buscar una subcadena, unirlas— sigue funcionando igual, y a la vez
    un consumidor que no sea una persona puede leer `.code` y decidir. Un agente actua
    sobre codigos, no sobre oraciones: el mensaje esta escrito para quien depura, y
    cambiarlo no deberia romper a quien automatiza.
    """

    code: str
    severity: str
    check: str
    path: str | None
    #: Aviso que da casi cualquier contenedor y no dice nada de este caso (§13.2). No esta en
    #: `as_dict`: el esquema del informe ya esta publicado y no admite mas campos.
    routine: bool

    def __new__(cls, mensaje: str, *, severity: str, check: str, path: str | None = None,
                routine: bool = False):
        obj = super().__new__(cls, mensaje)
        obj.severity = severity
        obj.check = check
        obj.path = path
        obj.routine = routine
        num = re.match(r"(\d+)([a-z]*)", check)
        cuerpo = f"{int(num.group(1)):03d}{num.group(2)}" if num else check
        obj.code = f"UOS-{'E' if severity == 'error' else 'W'}-{cuerpo}"
        return obj

    def as_dict(self) -> dict[str, object]:
        return {"code": self.code, "severity": self.severity, "check": self.check,
                "path": self.path, "message": str(self)}


@dataclass
class Report:
    """Lo que el validador encontro. `errores` invalida; `avisos` no."""

    # `list[Finding]` y no `list[str]`: un `Finding` ES un `str`, asi que todo el que
    # solo quiera leer la frase sigue funcionando, pero quien procesa el informe
    # necesita `code`, `severity` y `path`, y con `list[str]` el tipo los negaba.
    errors: list[Finding] = field(default_factory=list)
    warnings: list[Finding] = field(default_factory=list)
    levels: list[Conformance] = field(default_factory=list)
    # ⚠️ **Perfil ORTOGONAL a los niveles, y por eso va aparte (B-6).** Los niveles dicen
    # que TIPOS de asset lleva el contenedor, o sea si un lector puede abrirlo. Ninguno
    # dice si el contenedor esta en condiciones de salir de la organizacion que lo emitio,
    # que es una pregunta distinta y la que se hace antes de mandarlo a alguien. Se
    # DERIVA igual que los niveles: no se elige, se comprueba.
    distributable: bool = False
    #: Que le falta para serlo. Vacio cuando `distribuible` es cierto.
    not_distributable_because: list[str] = field(default_factory=list)
    # Cuantas versiones del caso hay encadenadas (§11.1) y cuantas vistas guardadas (§10).
    # `version` es 0 cuando el contenedor no declara cadena: no es «la primera», es que
    # no hay historial que recorrer, y son cosas distintas.
    version: int = 0
    views: int = 0
    # Cuantos originales adquiridos REFERENCIA el contenedor sin custodiarlos.
    #
    # ⚠️ Es un RECUENTO y no un aviso por asset, y la diferencia importa: que los
    # originales no viajen es la definicion del formato, no una excepcion. Un aviso por
    # cada uno saltaria en todos los assets de todos los contenedores siempre, y un aviso
    # que nunca distingue nada deja de leerse — enterrando los que si dicen algo.
    external_count: int = 0

    def error(self, check: str, mensaje: str, path: str | None = None) -> None:
        """Un hallazgo que invalida el contenedor, atado al check que lo encontro."""
        self.errors.append(Finding(mensaje, severity="error", check=check, path=path))

    def warn(self, check: str, mensaje: str, path: str | None = None, *,
             routine: bool = False) -> None:
        """Un hallazgo que no invalida, atado al check que lo encontro."""
        self.warnings.append(
            Finding(mensaje, severity="warning", check=check, path=path, routine=routine))

    @property
    def valid(self) -> bool:
        return not self.errors

    def as_dict(self) -> dict[str, object]:
        """El informe entero, para quien no lo lee sino que lo procesa.

        Es la otra mitad de `Finding`: un validador que solo imprime prosa obliga a
        cualquier automatismo a hacer expresiones regulares sobre frases que cambian.
        """
        return {
            "uos_validation_report": REPORTE_VERSION,
            "valid": self.valid,
            "findings": [f.as_dict() for f in (*self.errors, *self.warnings)],
            "levels": [str(n) for n in self.levels],
            "distributable": self.distributable,
            "not_distributable_because": list(self.not_distributable_because),
            "version": self.version,
            "views": self.views,
            "external_count": self.external_count,
        }


class _Contenedor(zipfile.ZipFile):
    """Recuerda qué entrada se leyó la última, para poder decir cuál es la que está mal."""

    leida: str | None = None

    def read(self, name: str | zipfile.ZipInfo, pwd: bytes | None = None) -> bytes:
        self.leida = name if isinstance(name, str) else name.filename
        return super().read(name, pwd)


def _revisa(inf: Report, z: _Contenedor, check: str, comprueba: Callable[..., Any],
            *args: Any) -> Any:
    """Lo que no se puede comprobar es un error del contenedor, no una excepción nuestra (G-4).

    Lo que llega lo ha escrito otro: puede venir dañado, cifrado o con otra forma. Se dice de qué
    fichero y no qué ponía, que puede ser un dato del paciente.
    """
    z.leida = None
    try:
        return comprueba(*args)
    except (MemoryError, OSError):  # eso es de la máquina, no del fichero
        raise
    except Exception as e:  # noqa: BLE001
        inf.error(check, f"no se ha podido comprobar: {z.leida or 'el contenedor'} está dañado o "
                  f"no tiene la forma que pide el formato ({type(e).__name__})", path=z.leida)
        return None


def _glb(z: zipfile.ZipFile, uri: str) -> tuple[dict, bytes]:
    """El JSON y el binario de un GLB. Cortado o de otra cosa, es un `ValueError`."""
    crudo = z.read(uri)
    if crudo[:4] != b"glTF" or len(crudo) < int.from_bytes(crudo[8:12], "little"):
        raise ValueError("no es un GLB entero")
    largo = int.from_bytes(crudo[12:16], "little")
    return json.loads(crudo[20:20 + largo]), crudo[20 + largo + 8:]


def _extras(x: dict) -> dict:
    """Los `extras` de un objeto glTF. El estandar admite cualquier JSON, no solo un objeto."""
    extras = x.get("extras")
    return extras if isinstance(extras, dict) else {}


def _motivo(e: Exception) -> str:
    """Qué no encaja, sin citar el valor."""
    return shape_errors(e) if isinstance(e, ValidationError) else str(e)


def _no_encaja(modelo: type[BaseModel], valor: Any) -> str:
    """Qué tiene mal un trozo de JSON para ser de ese modelo, sin citarlo. Vacío si encaja."""
    try:
        modelo.model_validate_json(json.dumps(valor), strict=True)
    except ValidationError as e:
        return shape_errors(e)
    return ""


def _sidecars(z: zipfile.ZipFile, m: Manifest) -> Iterator[tuple[Asset, dict[str, Any]]]:
    """Cada asset que viaja, con su sidecar. Del que no se puede leer ya avisa `_valida_assets`."""
    dentro = set(z.namelist())
    for a in m.assets:
        if a.sidecar_uri not in dentro or a.uri not in dentro:
            continue
        try:
            meta = json.loads(z.read(a.sidecar_uri))
        except (ValueError, RuntimeError, zipfile.BadZipFile):
            continue
        if isinstance(meta, dict):
            yield a, meta


#: Lo que dice `not_distributable_because` de un contenedor que no es válido.
NO_VALIDA = "no valida contra su propio manifiesto"


def validate(ruta: Path) -> Report:
    """Estructura, hashes, cadena de procedencia, vistas, frames y reglas regulatorias."""
    # Si se corta antes de mirar el perfil, lo que falta es que sea válido.
    inf = Report(not_distributable_because=[NO_VALIDA])
    try:
        z = _Contenedor(ruta)
    except (zipfile.BadZipFile, NotImplementedError, UnicodeDecodeError):
        inf.error("1", "no es un ZIP, o está cortado: no se puede leer ninguna entrada")
        return inf
    with z:
        # Un desplazamiento negativo da `OSError` al leer, y no es de la máquina.
        if any(i.header_offset < 0 for i in z.infolist()):
            inf.error("1", "no es un ZIP, o está cortado: no se puede leer ninguna entrada")
            return inf
        if not empieza_por_el_manifiesto(z):
            # Sin decir cual es: si alguien comprime la carpeta a mano, se llama como el paciente.
            inf.error("1", f"la primera entrada del ZIP no es {MANIFIESTO!r}, y el spec lo exige")
            return inf
        if comprimidas := sum(i.compress_type != zipfile.ZIP_STORED for i in z.infolist()):
            inf.error("2", f"{comprimidas} de {len(z.infolist())} entradas van comprimidas; el "
                      "spec exige STORE para que el acceso aleatorio por rangos funcione")
            # Y se para: una entrada comprimida puede ocupar en memoria mil veces lo que
            # ocupa en disco, y lo que sigue las lee enteras.
            return inf
        # ⚠️ La rama de version PRIMERO: si el contenedor declara una mayor superior esto
        # eleva, y es lo correcto — no se valida lo que no se sabe interpretar (§15).
        # ⚠️ **Un manifiesto ilegible es un ERROR, no una excepcion.** Esto reventaba con
        # `ValidationError` en cuanto el manifiesto no encajaba en el contrato, asi que un
        # contenedor de otro emisor con un fallo de forma tumbaba al validador en vez de
        # ser reportado por el. Un validador que revienta con dato malo no sirve para lo
        # que existe: lo que le llega es, por definicion, dato en el que no se confia.
        # Lo encontro el banco de conformidad la primera vez que se ejecuto (G-4).
        try:
            crudo = z.read(MANIFIESTO)
            m, ignorados = read_manifest_from(crudo, nombre=MANIFIESTO)
        except (ValueError, RuntimeError, zipfile.BadZipFile) as e:
            inf.error("4", f"{MANIFIESTO} no encaja en el contrato del formato: {_motivo(e)}")
            return inf
        # Se dice siempre, tambien sin campos nuevos: lo que no se conoce puede ir en un sidecar.
        mas_nueva = como_leer(m.uos_version) is Lectura.PERMISIVA
        if mas_nueva:
            inf.warn("4", f"el contenedor declara uos_version {m.uos_version!r} y se lee como "
                f"{UOS_VERSION!r}: este validador no puede emitir una version nueva de este caso"
                + (f": se han IGNORADO {len(ignorados)} campo(s) que no conoce: "
                   + ", ".join(ignorados) if ignorados else "")
            )
        # Los nombres de la 0.3 se leen como los de la 0.4, y se DICE: quien procese el
        # informe tiene que saber que este contenedor no usa los nombres que el lee.
        if legados := _nombres_legados_del_manifiesto(m):
            inf.warn("4", f"el contenedor declara uos_version {m.uos_version!r} y usa "
                f"{len(legados)} identificador(es) de la 0.3, que se leen con su nombre "
                f"{UOS_VERSION}: " + ", ".join(f"{v} -> {LEGADO_0_3[v]}" for v in legados)
            )
        # El esquema publicado no admite campos desconocidos, y una menor mas nueva puede traerlos
        # (§15.2): contrastarla con el la daria por mala justo en lo que promete.
        if mas_nueva:
            inf.warn("4", "no se contrasta contra el JSON Schema publicado: el contenedor declara "
                "una version menor superior y sus campos nuevos saldrian como desconocidos"
            )
        else:
            _valida_esquema(crudo, inf)
        from uos.auditoria import validate_audit

        _revisa(inf, z, "4", _valida_ids, m, inf)
        _revisa(inf, z, "5", _valida_assets, z, m, inf)
        _revisa(inf, z, "17b", _valida_capas_en_la_escena, z, m, inf)
        _revisa(inf, z, "17d", _valida_capas_clinicas, z, m, inf)
        _revisa(inf, z, "17r", _valida_errores, z, m, inf)
        ficha = _revisa(inf, z, "17p", _valida_ficha, z, m, inf)
        _revisa(inf, z, "17f", _valida_derivados, z, m, inf)
        _revisa(inf, z, "20", validate_audit, z, m, inf)
        _revisa(inf, z, "17i", _valida_gs, z, m, inf)
        _revisa(inf, z, "17t", _valida_lectura, z, m, inf)
        _revisa(inf, z, "17m", _valida_matrices_gs, z, m, inf)
        _revisa(inf, z, "20", _valida_unidades, z, m, inf)
        _revisa(inf, z, "17q", _valida_uid_del_sidecar, z, m, inf)
        _revisa(inf, z, "17b", _valida_capas_descritas, z, m, inf)
        _revisa(inf, z, "17j", _valida_union_segmentacion, z, m, inf)
        _revisa(inf, z, "17s", _valida_correcciones, z, m, inf)
        _revisa(inf, z, "17g", _valida_entradas_declaradas, z, m, inf)
        _revisa(inf, z, "17e", _valida_phi, z, m, inf)
        _revisa(inf, z, "9", _valida_procedencia, z, m, hashlib.sha256(crudo).hexdigest(), inf)
        _revisa(inf, z, "13", _valida_vistas, z, m, inf)

    _revisa(inf, z, "15", _valida_frames, m, inf)
    _revisa(inf, z, "17", _valida_regulatorio, m, inf)
    _revisa(inf, z, "17o", _valida_locators, m, inf)
    _revisa(inf, z, "18", _valida_extensiones, m, inf)
    if m.canonical_frame.units != "mm":
        inf.error("20", f"el frame canonico declara unidades {m.canonical_frame.units!r}; "
            "la convencion del spec es milimetros"
        )
    inf.levels = [n for n, exige in _EXIGE.items()
                   if exige <= {a.kind for a in m.assets}]
    _perfil_distribuible(m, inf, ficha)
    return inf


def _puede_identificar(m: Manifest) -> bool:
    """Si se trata como dato identificable. En cuarentena nadie lo ha mirado todavía."""
    return m.phi_state in (PHIState.IDENTIFIED, PHIState.QUARANTINED)


def _perfil_distribuible(m: Manifest, inf: Report, ficha: Record | None = None) -> None:
    """UOS-Distributable: si el contenedor puede salir de quien lo emitio (B-6).

    ⚠️ **«Abrible» y «distribuible» son preguntas distintas y solo se contestaba la
    primera.** Core/Vol/Sig/Full describen que tipos de asset hay dentro; nada describia
    si el caso esta en condiciones de mandarse a un laboratorio o a un colega. Son las
    condiciones de B-1, B-3 y B-4 juntas, y juntas porque de una en una no deciden nada:
    un contenedor con el proposito declarado y la cara dentro no se puede mandar igual.

    No es un error: un contenedor puede ser perfectamente valido y no ser distribuible —
    es lo normal mientras el caso vive dentro de la clinica. Lo que no puede es que nadie
    lo sepa antes de adjuntarlo a un correo.
    """
    faltan: list[str] = []
    if _puede_identificar(m):
        faltan.append(f"declara `phi_state: {m.phi_state}`: " + (
            "lleva dato identificable dentro" if m.phi_state is PHIState.IDENTIFIED
            else "nadie ha mirado todavía si identifica a alguien"))
    if m.deidentification is None:
        faltan.append("no declara `deidentification`: no dice que medidas se aplicaron")
    if m.purpose_of_use is None:
        faltan.append(
            "no declara `purpose_of_use`: quien lo reciba tendria que suponer para que se "
            "le manda"
        )
    fuera = [a.id for a in m.assets
             if a.regulatory.layer == 3 and not a.uri.startswith("derived/")]
    if fuera:
        faltan.append(
            f"lleva capa 3 fuera de derived/ ({', '.join(fuera)}): borrar ese directorio "
            "no quitaria la inferencia"
        )
    # Una capa de gaussianas es un `.ply` con su descriptor. Sin el nadie sabe si es una medida, y
    # la regla de la cara (17e) no se puede comprobar.
    if mudas := [a.id for a in m.assets if a.kind is AssetKind.MESH_GS_SCENE and not a.external
                 and not a.sidecar_uri and a.uri.endswith(".ply")]:
        faltan.append(
            f"{', '.join(mudas)} no lleva descriptor (`.gs.json`) y no se sabe si es una medida: "
            "de la densidad de un CBCT se reconstruye la cara"
        )
    # Los errores del propio validador cuentan: un contenedor que no cuadra consigo mismo
    # no se manda a nadie, por muy declarado que este todo lo demas.
    if inf.errors:
        faltan.append(NO_VALIDA)
    # ⚠️ **Un locator identificante es una fuga de salida.** El contenedor puede estar
    # impecablemente de-identificado y aun asi llevar escrito el camino de vuelta.
    con_ruta = [a.id for a in m.assets for loc in a.locators if loc.identifying]
    if con_ruta:
        faltan.append(
            f"lleva locators marcados `identifying` en {sorted(set(con_ruta))}: la ruta "
            "hacia el original identifica aunque el payload no lo haga"
        )
    # La ficha: lo que bloquea para su destino, y lo que nadie ha leído por si nombra a alguien.
    if ficha is not None:
        # Callarlos no es decir que no falta nada: es que nadie lo ha mirado.
        if "notices" not in ficha.model_fields_set:
            faltan.append("la ficha no trae `notices`: nadie ha mirado qué le falta")
        if bloquea := [" o ".join(n.fields) for n in ficha.notices if n.action == "block"]:
            faltan.append(f"a la ficha le falta lo que bloquea para `{ficha.purpose}`: "
                          + ", ".join(dict.fromkeys(bloquea)))
        if sin_leer := sum(e.reviewed is False for e in ficha.entries):
            faltan.append(f"la ficha lleva {sin_leer} texto(s) sin revisar (`reviewed`), que "
                          "pueden nombrar a alguien")
    elif EXT_RECORD in m.extensions:
        faltan.append("lleva una ficha que no se ha podido comprobar")
    inf.not_distributable_because = faltan
    inf.distributable = not faltan


def _valida_esquema(crudo: bytes, inf: Report) -> None:
    """El manifiesto contra el **JSON Schema publicado** (§1.5).

    ⚠️ **No es redundante con `model_validate_json`, y la diferencia importa.** Pydantic
    comprueba que el manifiesto encaje en NUESTRO contrato; el esquema publicado es el
    unico artefacto que un tercero puede usar para comprobar el suyo. Correrlo aqui es lo
    que garantiza que el esquema que publicamos es el que de verdad aceptamos: si los dos
    se separan, este chequeo lo dice antes que un implementador de fuera.

    Un fallo aqui es AVISO y no error: el que manda sobre si el contenedor es valido sigue
    siendo el contrato. Lo que este chequeo detecta es que el esquema publicado se quedo
    atras, que es un problema de nuestra publicacion y no del fichero que alguien trae.
    """
    try:
        import jsonschema
    except ModuleNotFoundError:  # pragma: no cover - dependencia opcional
        return
    from uos.esquema import esquema_del_manifiesto

    try:
        jsonschema.validate(json.loads(crudo), esquema_del_manifiesto())
    except jsonschema.ValidationError as e:
        inf.warn("3", f"el manifiesto no valida contra el JSON Schema publicado en "
            f"{'.'.join(str(x) for x in e.absolute_path) or '(raiz)'}: {e.message}. "
            "El contrato lo acepta, asi que lo que se ha quedado atras es el esquema."
        )


def _valida_ids(m: Manifest, inf: Report) -> None:
    """Que cada id nombre una sola cosa y que lo que cita el manifiesto exista (4 y 17v)."""
    def repetidos(cosas: Iterable[Any]) -> str:
        return ", ".join(sorted(x for x, n in Counter(c.id for c in cosas).items() if n > 1))

    if varios := repetidos(m.assets):
        inf.error("4", f"hay mas de un asset con el id {varios}: no se sabe a cual se refiere "
                  "quien lo cite")
    marcos = [m.canonical_frame, *m.frames]
    for que, cosas in (("frame", marcos), ("registro", m.registrations), ("visita", m.visits)):
        if varios := repetidos(cosas):
            inf.warn("17v", f"hay mas de un {que} con el id {varios}: cada lector puede quedarse "
                     "con uno distinto")
    visitas = {v.id for v in m.visits}
    for a in m.assets:
        if a.visit not in visitas:
            inf.warn("17v", f"asset {a.id}: es de la visita {a.visit!r}, que no esta en `visits`",
                     path=f"assets[{a.id}]")
    # Las unidades del canonico ya las mira la 20.
    for f in marcos:
        if f.handedness != "right" or (f is not m.canonical_frame and f.units != "mm"):
            inf.warn("17v", f"frame {f.id}: no va en milimetros y mano derecha, y un lector que lo "
                     "de por hecho coloca mal lo que lleva", path=f"frames[{f.id}]")


def _valida_assets(z: zipfile.ZipFile, m: Manifest, inf: Report) -> None:
    """Cada asset existe y su hash cuadra. Un lector DEBE comprobarlo (§3.4.1)."""
    dentro = set(z.namelist())
    referenciados: list[str] = []
    for a in m.assets:
        if a.sidecar_uri and a.sidecar_uri not in dentro:
            inf.error("8", f"asset {a.id}: declara el sidecar {a.sidecar_uri} y no esta en el "
                      "contenedor", path=f"assets[{a.id}]")
        elif a.sidecar_uri:
            try:
                legible = isinstance(json.loads(z.read(a.sidecar_uri)), dict)
            except (ValueError, RuntimeError, zipfile.BadZipFile):
                legible = False
            if not legible:
                inf.error("8", f"asset {a.id}: su sidecar esta dañado o no es un objeto JSON",
                          path=f"assets[{a.id}]")
        if a.external:
            referenciados.append(a.id)
            # ⚠️ **Del externo no se comprueba nada AQUI, y no es un hueco (T-3).** La
            # revision pedia verificar que su `uri` sea una direccion de contenido y que
            # case con su `sha256` —«en las dos direcciones», §3.4.3—. Ya se hace, una capa
            # antes: `Asset._direccion_y_custodia` es un validador de modelo, asi que un
            # manifiesto con esa incoherencia ni siquiera llega a parsearse y el check 4 lo
            # reporta. Repetirlo aqui seria codigo que no puede ejecutarse nunca, que es
            # peor que no tenerlo: aparenta una cobertura que en realidad viene de otro
            # sitio. Lo que faltaba era decir DONDE vive la regla, y eso va en la spec.
            if a.parts:
                _valida_digesto(a, inf)
            continue
        if a.uri.endswith("/"):
            _valida_serie(z, a, dentro, inf)
            continue
        if a.uri not in dentro:
            inf.error(
                "5",
                f"asset {a.id}: {a.uri} no esta en el contenedor",
                path=f"assets[{a.id}]",
            )
            continue
        try:
            crudo = z.read(a.uri)
        except (RuntimeError, zipfile.BadZipFile):
            inf.error("5", f"asset {a.id}: {a.uri} esta dañado o cifrado y no se puede leer",
                      path=f"assets[{a.id}]")
            continue
        if (real := hashlib.sha256(crudo).hexdigest()) != a.sha256:
            inf.error("5", f"asset {a.id}: el sha256 declarado no es el del fichero "
                f"({a.sha256[:12]}… vs {real[:12]}…)"
            , path=f"assets[{a.id}]")
        if len(crudo) != a.bytes:
            inf.error("5", f"asset {a.id}: declara {a.bytes} bytes y tiene {len(crudo)}"
            , path=f"assets[{a.id}]")

    # ⚠️ **Una linea por CONTENEDOR, no una por asset.** Los originales adquiridos se
    # referencian y no viajan: es el formato (ver `Asset.external`), asi que avisar de cada
    # uno seria repetir la definicion tantas veces como assets tenga el caso. Lo que sigue
    # mereciendo decirse una vez es que de estos el validador no puede comprobar NADA: su
    # `sha256` acredita cual es el fichero, y quien lo custodie tendra que demostrarlo.
    if referenciados:
        inf.external_count = len(referenciados)
        inf.warn(
            "6",
            f"el contenedor REFERENCIA {len(referenciados)} original(es) adquirido(s) que "
            "no custodia, asi que su contenido no se verifica aqui: "
            + ", ".join(referenciados),
            routine=True,
        )


def _valida_serie(z: zipfile.ZipFile, a, dentro: set[str], inf: Report) -> None:
    """Un asset que es un DIRECTORIO: cada `Part` existe y cuadra, y el digesto tambien.

    Se comprueba fichero a fichero y no solo el digesto del conjunto: la diferencia es
    entre poder decir «esta serie no cuadra» y poder decir «el corte 214 esta corrupto».
    Y se comprueba **en los dos sentidos** — un corte que esta dentro y que el manifiesto
    no declara es tan grave como uno declarado que falta: significa que la serie que sale
    no es la que se dice que entro.
    """
    hijos = {n for n in dentro if n.startswith(a.uri) and not n.endswith("/")}
    if not hijos:
        inf.error("7", f"asset {a.id}: el directorio {a.uri} esta vacio", path=f"assets[{a.id}]")
        return
    if not a.parts:
        inf.error("7", f"asset {a.id}: es un directorio con {len(hijos)} fichero(s) y no declara "
            "`parts`, asi que no hay contra que verificarlos uno a uno"
        , path=f"assets[{a.id}]")
        return
    declarados = {a.uri + p.name for p in a.parts}
    if sobran := hijos - declarados:
        inf.error(
            "7",
            f"asset {a.id}: {len(sobran)} fichero(s) dentro de {a.uri} que el manifiesto "
            f"no declara ({sorted(sobran)[0]}…)",
            path=f"assets[{a.id}]",
        )
    for parte in a.parts:
        ruta = a.uri + parte.name
        if ruta not in hijos:
            inf.error(
                "7",
                f"asset {a.id}: falta {ruta}, que el manifiesto declara",
                path=f"assets[{a.id}]",
            )
            continue
        try:
            crudo = z.read(ruta)
        except (RuntimeError, zipfile.BadZipFile):
            inf.error("7", f"asset {a.id}: {parte.name} esta dañado o cifrado y no se puede leer",
                      path=f"assets[{a.id}]")
            continue
        # UID y PixelData almacenado son comprobaciones parciales, no identidad semantica.
        identidad_ok = None
        if parte.sop_instance_uid and parte.pixel_data_sha256:
            uid, px, _bajo, _alto = identidad_dicom_de(crudo)
            identidad_ok = (uid == parte.sop_instance_uid
                            and px == parte.pixel_data_sha256)
            if not identidad_ok:
                inf.error(
                    "7",
                    f"asset {a.id}: {parte.name} NO es la instancia declarada (SOP Instance "
                    "UID o PixelData almacenado distinto); no se ha probado equivalencia semantica",
                    path=f"assets[{a.id}]",
                )
        if hashlib.sha256(crudo).hexdigest() != parte.sha256:
            if identidad_ok:
                inf.error(
                    "7",
                    f"asset {a.id}: {parte.name} conserva UID y PixelData almacenado, "
                    "pero su sha256 no cuadra. No se puede verificar que los cambios "
                    "de cabecera preserven geometria, rescale o significado clinico; "
                    "una reescritura requiere regenerar el manifiesto",
                    path=f"assets[{a.id}]",
                )
            else:
                inf.error(
                    "7",
                    f"asset {a.id}: el sha256 de {parte.name} no cuadra",
                    path=f"assets[{a.id}]",
                )
        if len(crudo) != parte.bytes:
            inf.error(
                "7",
                f"asset {a.id}: {parte.name} declara {parte.bytes} bytes y tiene {len(crudo)}",
                path=f"assets[{a.id}]",
            )
    _valida_digesto(a, inf)


def _valida_digesto(a: Asset, inf: Report) -> None:
    """La huella y el tamaño de una serie contra los de sus partes. Basta con el manifiesto, así que
    se mira también si no viaja (§3.4.2)."""
    if (real := digesto_de_partes(a.parts)) != a.sha256:
        inf.error("7", f"asset {a.id}: el digesto declarado del directorio no es el de sus partes "
            f"({a.sha256[:12]}… vs {real[:12]}…)"
        , path=f"assets[{a.id}]")
    if sum(p.bytes for p in a.parts) != a.bytes:
        inf.error("7", f"asset {a.id}: declara {a.bytes} bytes y sus partes suman "
            f"{sum(p.bytes for p in a.parts)}"
        , path=f"assets[{a.id}]")


_FDI = {str(x) for x in (
    *range(11, 19), *range(21, 29), *range(31, 39), *range(41, 49),
    # ISO 3950 cubre tambien la denticion TEMPORAL, y el validador tiene que aceptarla:
    # un caso pediatrico no es un caso invalido (D-9).
    *range(51, 56), *range(61, 66), *range(71, 76), *range(81, 86),
)} | {"0"}


def _no_declarados(citas: Iterable[Any], ids: set[str]) -> str:
    """Las citas que no son de ningún asset. Lo que no parece un id no se copia: puede ser
    cualquier cosa."""
    return ", ".join(c if c.startswith("asset.") else "algo que no es un id"
                     for c in map(str, citas) if c not in ids)


def _valida_derivados(z: zipfile.ZipFile, m: Manifest, inf: Report) -> None:
    """Lo que `derived/` promete de si mismo, comprobado (T-3).

    El §9 pide que TODO asset bajo `derived/` traiga un sidecar que diga que modelo lo
    produjo, con que pesos y sobre que assets. El check que habia solo verificaba que los
    sidecars **declarados** existieran: uno que no se declarase no lo miraba nadie, asi que
    la regla se podia incumplir sin que saltara nada.
    """
    dentro = set(z.namelist())
    ids = {a.id for a in m.assets}
    for a in m.assets:
        if not a.uri.startswith("derived/"):
            continue
        if not a.sidecar_uri:
            inf.error(
                "17f",
                f"asset {a.id}: vive en derived/ y no declara `sidecar_uri`. Sin el nadie "
                "puede saber que modelo lo produjo, y esa es la condicion del §9",
                path=f"assets[{a.id}]",
            )
            continue
        if a.sidecar_uri not in dentro:
            continue
        try:
            meta = json.loads(z.read(a.sidecar_uri))
        except ValueError:
            inf.error(
                "17f",
                f"asset {a.id}: su sidecar {a.sidecar_uri} no es JSON valido",
                path=f"assets[{a.id}]",
            )
            continue
        modelo = meta.get("model") or {}
        if not modelo.get("name"):
            inf.error(
                "17f",
                f"asset {a.id}: su sidecar no dice `model.name`. «Lo produjo un modelo» "
                "sin decir cual no se puede auditar ni reproducir",
                path=f"assets[{a.id}]",
            )
        if not meta.get("source_assets"):
            sin_fuente = (canonico(meta.get("schema"), m.uos_version)
                          == ESQUEMA_CLINICAL_INFERENCE
                          and meta.get("source_status") == "unresolved")
            registrar = inf.warn if sin_fuente else inf.error
            registrar(
                "17f",
                f"asset {a.id}: su sidecar declara `source_assets` vacio. Una inferencia "
                "sin entradas declaradas no se puede rehacer",
                path=f"assets[{a.id}]",
            )
        if colgando := _no_declarados(meta.get("source_assets") or [], ids):
            inf.error("17f", f"asset {a.id}: su sidecar dice que sale de {colgando}, que el "
                      "manifiesto no declara", path=f"assets[{a.id}]")
        if not meta.get("encoding"):
            inf.error(
                "17f",
                f"asset {a.id}: su sidecar no declara `encoding`. Un `int16` suelto sin "
                "decir que indexa es un monton de numeros",
                path=f"assets[{a.id}]",
            )
        # No invalida: el escritor de referencia no lo puso todo hasta su 0.26.0.
        if calla := [f"model.{k}" for k in ("version", "weights_sha256") if k not in modelo] + [
                k for k in ("regulatory", "generated") if k not in meta]:
            inf.warn("17f", f"asset {a.id}: su sidecar no lleva {', '.join(calla)}. Lo que no se "
                     "sabe se escribe `null`", path=f"assets[{a.id}]", routine=True)
        # T-3 · las etiquetas tienen que ser codigos FDI de verdad, no enteros cualesquiera.
        vocabulario = (meta.get("labels") or {}).get("present")
        if vocabulario is not None:
            malos = sorted({str(c) for c in vocabulario} - _FDI)
            if malos:
                inf.error(
                    "17f",
                    f"asset {a.id}: su sidecar declara etiquetas que no son codigos ISO "
                    f"3950: {', '.join(malos)}",
                    path=f"assets[{a.id}]",
                )

    # T-3 · `derived_from` tiene que apuntar a algo declarado.
    for a in m.assets:
        if colgando := _no_declarados(a.derived_from, ids):
            inf.error("17f", f"asset {a.id}: su `derived_from` cita {colgando}, que el "
                "manifiesto no declara. Una procedencia que no resuelve no es procedencia"
            , path=f"assets[{a.id}]")


def _valida_entradas_declaradas(z: zipfile.ZipFile, m: Manifest, inf: Report) -> None:
    """Que no viaje nada que el manifiesto no nombre (§14.6, T-3), ni con un nombre que al
    extraerlo saque el fichero de su carpeta (§2.1).

    ⚠️ **Es la direccion que faltaba.** Se comprobaba que todo lo declarado estuviera; no
    que todo lo que esta estuviera declarado. Un fichero de mas en el ZIP viaja sin que
    nadie lo haya declarado, sin hash que lo acredite y sin capa regulatoria — que es
    exactamente la forma que tendria una fuga.
    """
    # Estas no llevan asset. El resto, sí: también `clinical/observations.json`.
    declarados = {MANIFIESTO, VIEWS, CHAIN, SIGNATURES}
    for a in m.assets:
        # ⚠️ El sidecar de un asset EXTERNO si viaja: es lo que permite situar un volumen
        # que el contenedor referencia sin custodiar. Lo que no viaja es el asset.
        if a.sidecar_uri:
            declarados.add(a.sidecar_uri)
        if a.external:
            continue
        declarados.add(a.uri)
        for parte in a.parts:
            declarados.add(a.uri + parte.name)
    sobran = [
        n for n in z.namelist()
        if not n.endswith("/")
        and n not in declarados
        and not any(n.startswith(d) for d in declarados if d.endswith("/"))
    ]
    if sobran:
        inf.error("17g", "el contenedor lleva ficheros que el manifiesto no declara: "
            + ", ".join(sorted(sobran))
            + ". Todo lo que viaja tiene que estar declarado (§14.6)"
        )
    # `orig_filename` es el que trae el fichero: `filename` ya lo ha cambiado `zipfile`.
    if malas := sorted(i.orig_filename for i in z.infolist() if mal_nombrada(i.orig_filename)):
        inf.error("17g", f"{', '.join(map(ascii, malas))}: el nombre de una entrada es relativo, "
                  "va con `/`, en ASCII y sin `..`. Quien la extraiga por su nombre puede escribir "
                  "fuera de su carpeta")
    # Por nombre solo se lee la ultima, y otro lector puede leer la primera.
    if repetidas := sorted(n for n, k in Counter(z.namelist()).items() if k > 1):
        inf.error("17g", f"hay mas de una entrada llamada {', '.join(repetidas)}: solo se "
                  "comprueba una, y otro programa puede leer la otra")
    if llenas := sorted(i.filename for i in z.infolist()
                        if i.filename.endswith("/") and i.file_size):
        inf.error("17g", f"{', '.join(llenas)} tiene nombre de directorio y lleva contenido, que "
                  "ningun asset declara")


def _valida_frames(m: Manifest, inf: Report) -> None:
    """Que los frames que se nombran esten declarados y conecten con el canonico (§3.2).

    Sin esto un asset puede declarar un frame que no se sabe alinear con nada, y el visor
    lo colocaria en el sitio equivocado sin poder detectarlo.
    """
    from uos.marcos import (
        TOLERANCIA_COEFICIENTES,
        TOLERANCIA_RIGIDEZ,
        conectados,
        discrepancia_maxima,
    )

    canonico = m.canonical_frame.id
    alcanzables = conectados(m)
    declarados = {canonico, *(f.id for f in m.frames)}
    for r in m.registrations:
        if fuera := sorted({r.source_frame, r.target_frame} - declarados):
            inf.error("15", f"registro {r.id}: nombra {', '.join(fuera)}, que no es el canonico ni "
                      "esta en `frames`", path=f"registrations[{r.id}]")
    for asset in m.assets:
        if asset.frame not in declarados:
            inf.error("15", f"asset {asset.id}: su frame {asset.frame!r} no es el canonico ni esta "
                      "en `frames`, y no se sabe en que ejes ni en que unidades va",
                      path=f"assets[{asset.id}]")
        elif asset.frame not in alcanzables:
            inf.error(
                "15",
                f"asset {asset.id}: su frame {asset.frame!r} no conecta con el canonico "
                f"{canonico!r} por ninguna registracion",
            )
    import numpy as np

    rigidas = True
    manos = {f.id: f.handedness for f in (*m.frames, m.canonical_frame)}
    for r in m.registrations:
        if r.provisional:
            inf.warn("16", f"registro {r.id}: automatico, o sin decir quien lo calculo, y sin "
                     "`verified_by` — el visor debe presentarlo como PROVISIONAL",
                     path=f"registrations[{r.id}]")
        t = np.asarray(r.transform_4x4_row_major, dtype=np.float64).reshape(4, 4)
        giro = t[:3, :3]
        lejos = max(np.abs(giro @ giro.T - np.eye(3)).max(), np.abs(t[3] - [0, 0, 0, 1]).max())
        # Entre un marco de mano derecha y uno de mano izquierda, la matriz buena es un espejo.
        espejo = {manos.get(f) for f in (r.source_frame, r.target_frame)} == {"right", "left"}
        if not (np.isfinite(t).all() and lejos <= TOLERANCIA_RIGIDEZ
                and (espejo or np.linalg.det(giro) > 0)):
            rigidas = False
            inf.error("15", f"registro {r.id}: su matriz no es solo un giro y una traslacion. Con "
                      "escala, espejo o ceros coloca las piezas donde no estan",
                      path=f"registrations[{r.id}]")
    if not rigidas:
        return

    # ⚠️ **Dos caminos al canonico que no coinciden (15b).** El grafo se recorre como no
    # dirigido, asi que nada impide que haya mas de un camino; lo que no puede es que dos
    # den poses distintas y el visor elija una en silencio. Se declara, que es lo que el
    # formato hace con todo lo que no se puede resolver por el.
    for marco in sorted({a.frame for a in m.assets} & alcanzables):
        d, todos = discrepancia_maxima(m, marco)
        if d is not None and d > TOLERANCIA_COEFICIENTES:
            inf.warn("15b", f"frame {marco!r}: hay mas de un camino de registraciones hasta el "
                f"canonico y no coinciden (maxima diferencia de coeficientes: {d:.4g}). "
                "El lector usa el mas corto por convencion, no por precision. Este chequeo "
                "algebraico NO mide distancia en mm, TRE ni incertidumbre clinica",
                path=f"frames[{marco}]")
        if not todos:
            inf.warn("15b", f"desde el frame {marco!r} hay demasiados caminos al canonico para "
                     "compararlos todos: aqui se para, y los frames que quedan no se han mirado",
                     path=f"frames[{marco}]")
            break


def _valida_regulatorio(m: Manifest, inf: Report) -> None:
    """`derived/` implica layer 3 y sidecar `meta.json` (§9), y al reves."""
    de_un_modelo = {a.id for a in m.assets if a.regulatory.layer == 3}
    for a in m.assets:
        en_derived = a.uri.startswith("derived/")
        # Callarla es decir capa 1, que es lo que alguien midió o firmó.
        if not (a.external or en_derived or "layer" in a.regulatory.model_fields_set):
            inf.warn("17n", f"asset {a.id}: viaja y no dice su capa (`regulatory.layer`), asi que "
                     "se lee como algo adquirido, de la 1", path=f"assets[{a.id}]")
        if en_derived and a.regulatory.layer != 3:
            inf.error("17", f"asset {a.id}: vive en derived/ y declara layer {a.regulatory.layer}; "
                "todo lo que sale de inferencia es layer 3"
            , path=f"assets[{a.id}]")
        if a.regulatory.layer == 3 and not en_derived:
            inf.error("17", f"asset {a.id}: declara layer 3 y NO vive en derived/, asi que no se "
                "puede desmontar borrando ese directorio"
            , path=f"assets[{a.id}]")
        # ⚠️ **LayerState 2 sin `derived_from` es una afirmacion que no se puede comprobar.**
        # La capa 2 dice «esto es computo reproducible a partir de capa 1». Si no se
        # declara a partir de QUE, no hay nada que reproducir y la etiqueta solo sirve
        # para sacar el asset del escrutinio que tendria como capa 3.
        # Con la extension de perdidas, las dos cosas las mira la 21.
        if "uos_fidelity_provenance" not in m.extensions:
            if a.regulatory.layer == 2 and not a.derived_from:
                inf.error("17c", f"asset {a.id}: declara layer 2 y no dice `derived_from`. La capa "
                    "2 es computo reproducible; sin sus fuentes esa afirmacion no se puede "
                    "comprobar"
                , path=f"assets[{a.id}]")
            if (a.regulatory.layer != 3 and not en_derived
                    and (suyas := de_un_modelo.intersection(a.derived_from))):
                inf.error("17c", f"asset {a.id}: declara layer {a.regulatory.layer} y sale de "
                          f"{', '.join(sorted(suyas))}, que es layer 3. Lo que depende de un "
                          "modelo tambien lo es, y se quedaria al quitar la inferencia",
                          path=f"assets[{a.id}]")
        # `clearances: []` significa NO DECLARADO, por definicion escrita. En un asset de
        # capa 3 —que es el que un regulador miraria— el silencio se avisa.
        if a.regulatory.layer == 3 and not a.regulatory.clearances:
            inf.warn("17n", f"asset {a.id}: es layer 3 y no declara ninguna `clearance`. Vacio "
                "significa «no consta», no «no hace falta»"
            , path=f"assets[{a.id}]", routine=True)
    # ── D-9 · la mordida, dicha o declarada ausente, nunca callada ─────────────
    if m.occlusion is None and not any(r.id == Registration.OCLUSION for r in m.registrations):
        inf.warn(
            "17n",
            "el contenedor no declara `occlusion`. Mandibula<->maxila es la registracion "
            "clinicamente mas importante de un caso dental; en uno de una sola arcada la "
            "respuesta es `single_arch`, pero hay que darla",
        )
    for r in m.registrations:
        # ⚠️ Aptitud de uso: `rms_error_mm` es un PROMEDIO y no decide un uso clinico.
        # 0,666 mm de RMS vale para mirar y no para planificar una cirugia guiada, y un
        # lector que no tenga esta lista no puede distinguirlo — supondra, que es lo que
        # hay que impedir.
        if r.fit_for and RegistrationFitness.CIRUGIA_GUIADA in r.fit_for and r.max_error_mm is None:
            inf.error("17q", f"registro {r.id}: se declara apto para cirugia guiada y no trae "
                "`max_error_mm`. Para ese uso decide el error maximo local, no el promedio"
            , path=f"registrations[{r.id}]")
        if not r.fit_for:
            inf.warn(
                "17n",
                f"registro {r.id}: `fit_for` vacio, o sea NO DECLARADO. Un lector no debe "
                "suponer que sirve para medir ni para planificar",
                path=f"registrations[{r.id}]",
            )

    # ── D-1 y D-2 · los frames se anclan a DICOM y declaran su convencion ──────
    de_volumen = {a.frame for a in m.assets if a.kind == AssetKind.VOLUME}
    for f in [m.canonical_frame, *m.frames]:
        if f.id in de_volumen:
            if not f.dicom_frame_of_reference_uid:
                inf.error("17q", f"frame {f.id}: lo declara un asset `volume` y no trae "
                    "`dicom_frame_of_reference_uid`. DICOM ya identifica un sistema de "
                    "coordenadas con `(0020,0052)`; sin el, un lector que reciba la serie "
                    "por otro canal solo puede fiarse del nombre"
                )
            if f.anatomical != AnatomicalConvention.LPS:
                inf.error("17q", f"frame {f.id}: lo declara un asset `volume` y su `anatomical` es "
                    f"{f.anatomical or 'null'}. DICOM impone LPS; «diestro» fija la "
                    "quiralidad, no que direccion es anterior o superior del paciente"
                )
    canonico = m.canonical_frame
    if canonico.anatomical in (None, AnatomicalConvention.DISPOSITIVO):
        anatomicos = {f.id for f in [canonico, *m.frames]
                      if f.anatomical in (AnatomicalConvention.LPS, AnatomicalConvention.RAS)}
        conecta = any(r.source_frame == canonico.id and r.target_frame in anatomicos
                      or r.target_frame == canonico.id and r.source_frame in anatomicos
                      for r in m.registrations)
        if not conecta:
            inf.warn("17n", f"el frame canonico {canonico.id} no declara convencion anatomica y no "
                "hay registracion que lo lleve a un frame LPS o RAS: nadie puede medir un "
                "angulo ni una distancia a una estructura sin mirar la imagen", routine=True
            )
    for r in m.registrations:
        # ⚠️ Una registracion que calculo una maquina es COMPUTO, no adquisicion, y tiene
        # que decirlo. Antes `regulatory` tenia defecto y toda registracion llegaba con
        # `layer: 1` puesto: la capa del calculo automatico era indistinguible de la de un
        # dato medido, y nadie podia ver la diferencia porque no habia diferencia escrita.
        if r.automatico and r.regulatory is None:
            inf.error(
                "17c",
                f"registro {r.id}: " + (f"lo calculo `{r.operator}`" if r.operator else
                                        "no dice quien lo calculo (`operator`)")
                + " y no declara `regulatory`. Un alineamiento automatico es computo (layer 2), "
                "no adquisicion",
                path=f"registrations[{r.id}]",
            )


def _columnas_ply(z: zipfile.ZipFile, uri: str) -> set[str]:
    """Las columnas que declara la cabecera de un PLY."""
    cabecera, final, _ = z.read(uri).partition(b"end_header")
    if not (final and cabecera.startswith(b"ply")):
        raise ValueError("no es un PLY")
    return {lin.split()[-1] for lin in cabecera.decode("ascii", "replace").splitlines()
            if lin.startswith("property ")}


def _valida_capas_en_la_escena(z: zipfile.ZipFile, m: Manifest, inf: Report) -> None:
    """Que ningun fichero que no sea de Layer 3 lleve dentro el codigo FDI (B-1).

    ⚠️ **Este es el check que hace verificable la removibilidad de `derived/`.** El de
    `_valida_regulatorio` comprueba donde se DECLARA la capa 3; este comprueba donde esta
    su CONTENIDO, que es otra cosa. Durante la 0.4.0 el manifiesto declaraba la escena
    como Layer 1 —y pasaba— mientras la escena viajaba partida en un *primitive* por
    diente con `extras.uos_fdi`, o sea con la salida del segmentador horneada dentro.
    Borrar `derived/` no borraba la inferencia, y el §3.1 promete que si.

    El codigo FDI aparece de TRES formas y las tres son Layer 3: `extras.uos_fdi` por
    *primitive* de malla, `_REGION_ID` por gaussiana en el glTF, y la columna `region_id`
    de un PLY de gaussianas. En un asset de Layer 3 las tres son licitas; fuera de el, no.
    La tercera es la que sobrevivio a la primera pasada de B-1: la revision externa nombro
    las dos del glTF porque reviso la spec, no este contenedor.
    """
    for a in m.assets:
        if a.regulatory.layer == 3:
            continue
        if a.uri.endswith(".ply"):
            try:
                columnas = _columnas_ply(z, a.uri)
            except KeyError:
                continue
            if "region_id" in columnas:
                inf.error(
                    "17b",
                    f"asset {a.id}: {a.uri} declara la columna `region_id` y el asset es "
                    f"layer {a.regulatory.layer}; el codigo FDI por gaussiana es salida de "
                    "modelo y va en derived/seg_gaussians, no dentro de la capa",
                    path=f"assets[{a.id}]",
                )
            continue
        if not a.uri.endswith(".glb"):
            continue
        try:
            doc, _ = _glb(z, a.uri)
        except KeyError:  # que no este ya lo dice `_valida_assets`
            continue
        for malla in doc.get("meshes", []):
            for pr in malla.get("primitives", []):
                if "uos_fdi" in _extras(pr):
                    inf.error(
                        "17b",
                        f"asset {a.id}: un primitive de {a.uri} declara `extras.uos_fdi` "
                        f"y el asset es layer {a.regulatory.layer}; el codigo FDI sale de "
                        "un segmentador, asi que borrar derived/ no quitaria la inferencia",
                        path=f"assets[{a.id}]",
                    )
                if "_REGION_ID" in (pr.get("attributes") or {}):
                    inf.error(
                        "17b",
                        f"asset {a.id}: un primitive de {a.uri} lleva `_REGION_ID` y el "
                        f"asset es layer {a.regulatory.layer}; el FDI por gaussiana es "
                        "salida de modelo y no puede viajar en un plano que no se desmonta",
                        path=f"assets[{a.id}]",
                    )


def _aparte(doc: dict, indice: int) -> bool:
    """Si los datos de un accesor no estan, sin mas, en el binario del GLB. Es glTF correcto."""
    acc = doc["accessors"][indice]
    if "sparse" in acc or "bufferView" not in acc:
        return True
    buffer = doc["bufferViews"][acc["bufferView"]].get("buffer", 0)
    return buffer != 0 or "uri" in doc["buffers"][buffer]


#: Lo que lleva siempre una primitiva de gaussianas (§5.4).
_OBLIGATORIOS = ("POSITION", *(f"KHR_gaussian_splatting:{x}" for x in (
    "ROTATION", "SCALE", "OPACITY", "SH_DEGREE_0_COEF_0")))


def _valida_gs(z: zipfile.ZipFile, m: Manifest, inf: Report) -> None:
    """La primitiva `KHR_gaussian_splatting`, contra lo que la extension exige (T-3).

    ⚠️ **El texto decia «la implementacion de referencia revienta con las dos» y el
    algoritmo no las comprobaba.** Una escala negativa o una opacidad fuera de `[0,1]` no
    rompen el fichero: lo pintan mal, en silencio, en el visor de otro. Y un cuaternion sin
    normalizar codifica una escala encubierta que gira cada elipse un poco.

    Y los grados de armonicos esfericos: si existe el grado *l*, tienen que existir todos
    los inferiores COMPLETOS. Un grado 1 con dos de sus tres coeficientes no es «casi»
    correcto — un lector que itere por grados leera basura del buffer contiguo.
    """
    import numpy as np

    for a in m.assets:
        if not a.uri.endswith(".glb") or a.external:
            continue
        try:
            doc, binario = _glb(z, a.uri)
        except KeyError:
            continue

        def _lee(indice: int, doc: dict = doc, binario: bytes = binario) -> np.ndarray:
            acc = doc["accessors"][indice]
            vista = doc["bufferViews"][acc["bufferView"]]
            tipos = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
            n = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[acc["type"]]
            dt = np.dtype(tipos[acc["componentType"]])
            off = vista.get("byteOffset", 0) + acc.get("byteOffset", 0)
            arr = np.ndarray((acc["count"], n), dt, binario, off,
                             (vista.get("byteStride", dt.itemsize * n), dt.itemsize))
            if acc.get("normalized"):
                arr = np.maximum(arr / np.iinfo(dt).max, -1.0)
            if not np.isfinite(arr).all():
                raise ValueError("hay valores que no son un número")
            return arr

        for pr in _splats(doc):
            attrs = pr.get("attributes") or {}
            if ((pr.get("extensions") or {}).get("KHR_gaussian_splatting") or {}).get(
                    "extensions") or any(_aparte(doc, i) for i in attrs.values()):
                inf.warn("17i", f"asset {a.id}: sus gaussianas van comprimidas, o sus datos "
                         "estan fuera del GLB, y no se comprueban", path=f"assets[{a.id}]")
                continue
            if faltan := [k for k in _OBLIGATORIOS if k not in attrs]:
                inf.error("17i", f"asset {a.id}: a sus gaussianas les falta {', '.join(faltan)}, "
                          "sin lo que no se pueden dibujar", path=f"assets[{a.id}]")
                continue
            if float(np.min(_lee(attrs["KHR_gaussian_splatting:SCALE"]))) < 0:
                inf.error("17i", f"asset {a.id}: `SCALE` de la primitiva de gaussianas tiene "
                          "valores negativos. La extension pide escala lineal NO negativa",
                          path=f"assets[{a.id}]")
            opacidad = _lee(attrs["KHR_gaussian_splatting:OPACITY"])
            if float(np.min(opacidad)) < 0 or float(np.max(opacidad)) > 1:
                inf.error("17i", f"asset {a.id}: `OPACITY` fuera de [0,1]. La extension pide "
                          "opacidad LINEAL, y un PLY de INRIA la guarda en logit: confundirlas "
                          "pinta la escena entera mal sin que nada falle",
                          path=f"assets[{a.id}]")
            giro = _lee(attrs["KHR_gaussian_splatting:ROTATION"])
            # En 8 bits, un cuaternion unitario se queda a menos de una centesima.
            if float(np.max(np.abs(np.linalg.norm(giro, axis=1) - 1.0))) > (
                    1e-3 if giro.dtype == np.float32 else 1e-2):
                inf.error("17i", f"asset {a.id}: `ROTATION` no es unitario. Un cuaternion sin "
                          "normalizar codifica una escala encubierta", path=f"assets[{a.id}]")
            # Grados SH completos: si esta el grado l, estan todos los inferiores.
            grados: dict[int, set[int]] = {}
            for k in attrs:
                if ":SH_DEGREE_" in k:
                    _, cola = k.split(":SH_DEGREE_")
                    grado, _, coef = cola.partition("_COEF_")
                    grados.setdefault(int(grado), set()).add(int(coef))
            tope = max(grados)
            for grado in range(tope + 1):
                # El grado g tiene 2g+1 coeficientes.
                if grados.get(grado, set()) != set(range(2 * grado + 1)):
                    inf.error("17i", f"asset {a.id}: los armonicos esfericos declaran hasta el "
                              f"grado {tope} y el grado {grado} esta incompleto. Un lector que "
                              "itere por grados leera basura del buffer contiguo",
                              path=f"assets[{a.id}]")
                    break


def _valida_lectura(z: zipfile.ZipFile, m: Manifest, inf: Report) -> None:
    """Que una capa de gaussianas diga bien cómo se leen sus valores (17t), y que no dé por medidas
    las columnas de una capa que no es una medida (17u).

    Callarlo no es un fallo: entonces la densidad se lee como diga el perfil, y el color, tal cual.
    """
    for a, meta in _sidecars(z, m):
        if a.kind is not AssetKind.MESH_GS_SCENE:
            continue
        fallos = []
        columnas = [c for c in meta.get("columns") or [] if isinstance(c, dict)]
        if "density" in meta:
            suya = LECTURA_DE_DENSIDAD.get(canonico(meta.get("profile"), m.uos_version) or "")
            if fallo := _no_encaja(DensityReading, meta["density"]):
                fallos.append(f"su bloque `density` no vale: {fallo}")
            elif suya and suya != (dice := meta["density"]["reading"]):
                fallos.append(f"su `density` se lee como `{dice}` y la de su perfil, como "
                              f"`{suya}`: leida al reves sale casi el doble, o la mitad")
            if not any(c.get("name") == "density" for c in columnas):
                fallos.append("su bloque `density` habla de una columna que no declara")
        ganancia = meta.get("color_gain", 1.0)
        if type(ganancia) not in (int, float) or not 0 < ganancia < math.inf:
            fallos.append("su `color_gain` no es un número mayor que cero")
        for fallo in fallos:
            inf.error("17t", f"asset {a.id}: {fallo}", path=f"assets[{a.id}]")
        if meta.get("measured") is False and (
                medidas := sum(c.get("measured") is True for c in columnas)):
            inf.warn("17u", f"asset {a.id}: su descriptor dice que no es una medida, y que "
                     f"{medidas} de sus columnas si lo son", path=f"assets[{a.id}]")


def _vertices_ply(crudo: bytes) -> int:
    """Cuantos vertices, o gaussianas, declara la cabecera de un PLY."""
    return int(re.findall(rb"^element vertex (\d+)", crudo.partition(b"end_header")[0], re.M)[0])


def _cuenta_vertices(z: zipfile.ZipFile, a) -> int:
    """Cuantos vertices declara el accesor `POSITION` de un GLB, o la cabecera de un PLY."""
    if a.uri.endswith(".ply"):
        return _vertices_ply(z.read(a.uri))
    doc, _ = _glb(z, a.uri)
    idx = doc["meshes"][0]["primitives"][0]["attributes"]["POSITION"]
    return int(doc["accessors"][idx]["count"])


def _hash_posiciones(z: zipfile.ZipFile, a) -> str | None:
    """SHA-256 del accesor `POSITION` de un GLB, 12 bytes por vertice y en su orden (T-4). `None` si
    sus datos van comprimidos o fuera del GLB."""
    import numpy as np

    doc, binario = _glb(z, a.uri)
    indice = doc["meshes"][0]["primitives"][0]["attributes"]["POSITION"]
    if _aparte(doc, indice):
        return None
    acc = doc["accessors"][indice]
    vista = doc["bufferViews"][acc["bufferView"]]
    off = vista.get("byteOffset", 0) + acc.get("byteOffset", 0)
    # De una a la siguiente hay mas de 12 bytes si van mezcladas con las normales.
    salto = vista.get("byteStride", 12)
    posiciones = np.ndarray((acc["count"], 3), "<f4", binario, off, (salto, 4))
    return hashlib.sha256(posiciones.tobytes()).hexdigest()


def _valida_uid_del_sidecar(z: zipfile.ZipFile, m: Manifest, inf: Report) -> None:
    """El frame of reference del sidecar contra el del frame (D-1).

    Son dos sitios donde vive el mismo dato. Si divergen, uno de los dos miente y un lector
    que resuelva por el equivocado cree estar en un espacio en el que no esta — sin nada
    que se lo indique, porque cada uno por separado es coherente.
    """
    for a in m.assets:
        if a.kind != AssetKind.VOLUME or not a.sidecar_uri:
            continue
        try:
            sc = json.loads(z.read(a.sidecar_uri))
        except KeyError:
            continue
        frame = next((f for f in [m.canonical_frame, *m.frames] if f.id == a.frame), None)
        suyo = sc.get("dicom_frame_of_reference_uid")
        if (frame is not None and suyo and frame.dicom_frame_of_reference_uid
                and suyo != frame.dicom_frame_of_reference_uid):
            inf.error(
                "17q",
                f"asset {a.id}: su sidecar declara el frame of reference {suyo} y el frame "
                f"{frame.id} declara {frame.dicom_frame_of_reference_uid}. Uno de los dos "
                "miente",
                path=f"assets[{a.id}]",
            )


#: Lo que sale al leer algo que no tiene la forma que pide glTF, o que esta dañado.
_ILEGIBLE = (ValueError, LookupError, TypeError, AttributeError, RuntimeError, zipfile.BadZipFile)


def _dicc(x: Any) -> dict:
    """`x` si es un objeto JSON; si no, uno vacio."""
    return x if isinstance(x, dict) else {}


def _es_splat(primitiva: dict) -> bool:
    """Si es de gaussianas: porque lleva la extension o algun atributo suyo."""
    return "KHR_gaussian_splatting" in _dicc(primitiva.get("extensions")) or any(
        k.startswith("KHR_gaussian_splatting:") for k in primitiva.get("attributes") or {})


def _primitivas(doc: dict) -> list[dict]:
    return [p for malla in doc.get("meshes", []) for p in malla.get("primitives", [])]


def _splats(doc: dict) -> list[dict]:
    """Las primitivas de gaussianas de un glTF."""
    return [p for p in _primitivas(doc) if _es_splat(p)]


def _cuantas_gaussianas(z: zipfile.ZipFile, a: Asset) -> int | None:
    """Las que lleva el fichero, o `None` si no se sabe contarlas."""
    try:
        if a.uri.endswith(".ply"):
            return _vertices_ply(z.read(a.uri))
        doc, _ = _glb(z, a.uri)
        return sum(doc["accessors"][p["attributes"]["POSITION"]]["count"] for p in _splats(doc))
    except _ILEGIBLE:
        return None


ESCENA = "scene/scene.glb"
#: Las cuatro formas de mover un nodo de glTF, sin mover nada.
_QUIETO: dict[str, list[int]] = {
    "matrix": [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
    "translation": [0, 0, 0], "rotation": [0, 0, 0, 1], "scale": [1, 1, 1],
}


def _raiz_canonica(doc: dict) -> bool:
    """Si la escena empieza en un solo nodo que lleva la malla sin moverla (§5.2)."""
    import numpy as np

    try:
        [raiz] = doc["scenes"][0]["nodes"]
        nodo = doc["nodes"][raiz]
        malla = doc["meshes"][nodo["mesh"]]
        return not all(map(_es_splat, malla["primitives"])) and all(
            np.allclose(nodo.get(k, nada), nada) for k, nada in _QUIETO.items())
    except _ILEGIBLE:
        return False


def _mueve(nodo: dict) -> Any:
    """Lo que mueve un nodo de glTF, por filas: su `matrix`, o su traslacion, giro y escala."""
    import numpy as np

    if "matrix" in nodo:
        return np.asarray(nodo["matrix"], dtype=np.float64).reshape(4, 4).T
    x, y, z, w = map(float, nodo.get("rotation", _QUIETO["rotation"]))
    t = np.eye(4)
    t[:3, :3] = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]) * np.asarray(nodo.get("scale", _QUIETO["scale"]), dtype=np.float64)
    t[:3, 3] = nodo.get("translation", _QUIETO["translation"])
    return t


def _lo_de_encima(doc: dict) -> dict[int, Any]:
    """Lo que mueven a cada nodo de un glTF los que hay entre la raiz y el.

    Lo que mueva a la raiz no cuenta: la raiz es el marco canonico, y que se mueva lo avisa la 17w.
    """
    import numpy as np

    nodos = doc.get("nodes", [])
    hijos = {h for n in nodos for h in n.get("children", [])}
    encima: dict[int, Any] = {}
    pila = [(i, np.eye(4), True) for i in range(len(nodos)) if i not in hijos]
    while pila:
        i, mueve, es_raiz = pila.pop()
        if i in encima:
            continue
        encima[i] = mueve
        if (suyos := nodos[i].get("children", [])) and not es_raiz:
            mueve = mueve @ _mueve(nodos[i])
        pila += [(h, mueve, False) for h in suyos]
    return encima


def _valida_capas_descritas(z: zipfile.ZipFile, m: Manifest, inf: Report) -> None:
    """Que lo que se dice de una capa sea de esa capa, y que no falte nada (17w). No invalida.

    De lo que no se deja leer ya dan error otras comprobaciones, asi que aqui se pasa de largo.
    """
    def avisa(a: Asset, que: str) -> None:
        inf.warn("17w", f"asset {a.id}: {que}", path=f"assets[{a.id}]")

    for a in m.assets:
        if a.kind is AssetKind.VOLUME and not a.sidecar_uri:
            avisa(a, "es un volumen y no lleva sidecar: sin la serie no se sabe ni su tamaño")
    for a, meta in _sidecars(z, m):
        if a.kind is not AssetKind.MESH_GS_SCENE:
            continue
        if meta.get("frame", a.frame) != a.frame:
            avisa(a, "su descriptor dice que va en otro frame")
        dice, lleva = meta.get("n_primitives"), _cuantas_gaussianas(z, a)
        if None not in (dice, lleva) and dice != lleva:
            avisa(a, f"su descriptor no dice las {lleva} gaussianas que lleva")
        if canonico(meta.get("profile"), m.uos_version) == PERFIL_TWIN:
            como_salio = _dicc(meta.get("subsampling"))
            faltan = [] if como_salio.get("occupancy") else [
                "a partir de que umbral (`occupancy`), que es lo que decide que tejido sale"]
            if como_salio.get("method") not in ("stride", "mean", "max"):
                faltan.append("como se eligieron sus voxeles (`method`)")
            if faltan:
                avisa(a, "es una medida y su `subsampling` no dice " + ", ni ".join(faltan))

    nombradas: set[str] = set()
    colgadas: set[str] = set()
    solo_gaussianas: set[str] = set()
    hay_malla = False
    for a in m.assets:
        if not a.uri.endswith(".glb") or a.external:
            continue
        try:
            doc, _ = _glb(z, a.uri)
            suyas = [str(_extras(n).get("uos_gs_uri")) for n in doc.get("nodes", [])]
            mal_raiz = a.uri == ESCENA and not _raiz_canonica(doc)
            nombradas.update(suyas)
            # Solo cuentan los hijos de la raiz. Si la que esta mal es ella, ya se avisa.
            if a.uri == ESCENA and not mal_raiz:
                [raiz] = doc["scenes"][0]["nodes"]
                suyas = [suyas[i] for i in doc["nodes"][raiz].get("children", [])]
            colgadas.update(suyas)
            como = [(p.get("mode"), _dicc(_dicc(p.get("extensions")).get("KHR_gaussian_splatting")))
                    for p in _splats(doc)]
            if como and len(como) == len(_primitivas(doc)) and a.uri != ESCENA:
                solo_gaussianas.add(a.uri)
            elif a.regulatory.layer != 3:
                hay_malla = True
        except _ILEGIBLE:
            continue
        if mal_raiz:
            avisa(a, "la escena no empieza en un solo nodo con la malla, sin mover: quien cuelgue "
                     "de el una capa no sabe si la deja en el marco canonico")
        if any(modo != 0 or ext.get("kernel") != "ellipse" or ext.get("colorSpace") not in
               ("srgb_rec709_display", "lin_rec709_display") for modo, ext in como):
            avisa(a, "a sus gaussianas les falta algo de lo que dice como se pintan: `mode` 0, "
                     "`kernel` y `colorSpace`")
    for a in m.assets:
        if a.uri in nombradas and a.regulatory.layer == 3:
            avisa(a, "es de la capa 3 y cuelga de la escena, que la nombraria despues de quitarla")
        # Sin malla no hay escena de la que colgar: la capa se coloca por su `frame`.
        if (hay_malla and a.kind is AssetKind.MESH_GS_SCENE and a.regulatory.layer != 3
                and not a.external and (a.uri.endswith(".ply") or a.uri in solo_gaussianas)
                and a.uri not in colgadas):
            avisa(a, "es una capa de gaussianas y no cuelga del nodo de la malla: un visor que "
                     "siga la escena no la enseña, o la pone en otro sitio")


def _valida_unidades(z: zipfile.ZipFile, m: Manifest, inf: Report) -> None:
    """Que una escena vaya en la unidad de su marco, si dice en cuál va (20).

    glTF manda metros y aqui son milimetros (§5.1): una escena en metros sale mil veces mas pequeña
    que lo que se cuelga de ella.
    """
    unidades = {f.id: f.units for f in (*m.frames, m.canonical_frame)}
    for a in m.assets:
        if not a.uri.endswith(".glb") or a.external:
            continue
        try:
            dice = _extras(_glb(z, a.uri)[0]).get("uos_units")
        except _ILEGIBLE:  # ya lo dice otra
            continue
        if dice is not None and dice != unidades.get(a.frame, dice):
            inf.error("20", f"asset {a.id}: su `extras.uos_units` no es la unidad de su marco, "
                      f"{unidades[a.frame]}. Va a otra escala que el resto del caso",
                      path=f"assets[{a.id}]")


def _valida_matrices_gs(z: zipfile.ZipFile, m: Manifest, inf: Report) -> None:
    """Que cada capa de la escena este donde dice el manifiesto (T-3, punto 12).

    ⚠️ **Es el fallo clasico de este sitio y no lo comprobaba nadie.** glTF guarda las
    matrices **por columnas** y el manifiesto **por filas**; confundirlas no revienta nada:
    coloca la nube girada y espejada, con muy buen aspecto, en el visor de otro. El §5.2
    declara normativo que la `matrix` de un nodo colgado del canonico codifique la
    registracion que lleva su frame alli, y hasta ahora esa afirmacion vivia solo en el
    codigo del escritor.

    Se compara con tolerancia: son `float32` en el GLB y `float64` en el manifiesto. Y cuenta lo que
    mueva a los nodos que haya entre la capa y la raiz.
    """
    import numpy as np

    from uos.marcos import resuelve_al_canonico

    for a in m.assets:
        if not a.uri.endswith(".glb") or a.external:
            continue
        try:
            doc, _ = _glb(z, a.uri)
        except KeyError:
            continue
        encima = _lo_de_encima(doc)
        for i, nodo in enumerate(doc.get("nodes", [])):
            uri_gs = _extras(nodo).get("uos_gs_uri")
            if uri_gs is None:
                continue
            capa = next((x for x in m.assets if x.uri == uri_gs), None)
            if capa is None:
                inf.error("17m", f"asset {a.id}: un nodo apunta a {uri_gs!r} con `uos_gs_uri` y el "
                    "manifiesto no declara ese asset"
                , path=f"assets[{a.id}]")
                continue
            pose = resuelve_al_canonico(m, capa.frame)
            # Si no hay camino ya da error la 15, y un nodo que se cuelga de si mismo no se dibuja.
            if pose is None or i not in encima:
                continue
            queda = encima[i] @ _mueve(nodo)
            if not np.allclose(queda, np.asarray(pose).reshape(4, 4), atol=1e-4):
                inf.error(
                    "17m",
                    f"asset {a.id}: el nodo de {capa.id} no queda donde lo pone el manifiesto. Su "
                    "`matrix` es la traspuesta de la que lleva su frame al canonico, porque glTF "
                    "guarda por columnas y el manifiesto por filas. Y cuenta lo que mueva a los "
                    "nodos de los que cuelga",
                    path=f"assets[{a.id}]",
                )


def _valida_union_segmentacion(z: zipfile.ZipFile, m: Manifest, inf: Report) -> None:
    """Que `derived/seg_*` indexe de verdad lo que dice indexar (T-3).

    La union entre la segmentacion y la escena es POSICIONAL: el codigo `i` es del vertice
    `i`. Si el recuento no cuadra, esa union no existe y las etiquetas se pintan sobre
    piezas equivocadas — en silencio, que es lo unico que importa aqui.
    """
    dentro = set(z.namelist())
    for a in m.assets:
        if not a.uri.startswith("derived/") or not a.sidecar_uri:
            continue
        if a.sidecar_uri not in dentro or a.uri not in dentro:
            continue
        try:
            meta = json.loads(z.read(a.sidecar_uri))
        except ValueError:
            continue
        codificacion = meta.get("encoding") or {}
        # Lo que indexa: el primero de sus origenes que tenga vertices que contar.
        fuente = next((x for de in meta.get("source_assets") or [] for x in m.assets
                       if x.id == de and x.uri.endswith((".glb", ".ply"))), None)
        # T-4 · el hash del array de posiciones del asset fuente, si el sidecar lo declara.
        esperado = codificacion.get("source_positions_sha256")
        if esperado and fuente is not None and fuente.uri.endswith(".glb"):
            real = _hash_posiciones(z, fuente)
            if real is None:
                inf.warn("17j", f"asset {a.id}: las posiciones de {fuente.id} van comprimidas, o "
                         "fuera del GLB, y no se comprueba que sus vertices sigan en orden",
                         path=f"assets[{a.id}]")
            elif real != esperado:
                inf.error("17j", f"asset {a.id}: su sidecar acredita el orden de vertices con "
                    f"{esperado[:12]}… y el asset fuente da {real[:12]}…. La union es "
                    "posicional: con el orden cambiado, las etiquetas se pintan sobre las "
                    "piezas equivocadas"
                , path=f"assets[{a.id}]")
        # Una etiqueta por vertice, en `int16`. Una segmentacion puede ir en otro formato (un
        # volumen con etiquetas, un STL por diente), y ahi no hay nada que contar.
        tipo, es_lista = codificacion.get("dtype"), a.uri.rpartition("/")[2].startswith("seg_")
        if es_lista and tipo not in (None, "int16-le"):
            inf.error("17j", f"asset {a.id}: un `seg_*` va en `int16-le` y su sidecar declara otro "
                      "`dtype`: leido como dice, cada codigo sale en otro sitio",
                      path=f"assets[{a.id}]")
            continue
        if not es_lista and tipo != "int16-le":
            if a.kind is AssetKind.DERIVED_SEG:
                inf.warn("17j", f"asset {a.id}: su sidecar no dice que sea una lista de codigos "
                         "(`dtype: int16-le`), asi que no se ha comprobado que cada uno caiga en "
                         "su sitio", path=f"assets[{a.id}]")
            continue
        cuenta = codificacion.get("count")
        if isinstance(cuenta, float) and cuenta.is_integer():
            cuenta = int(cuenta)
        if not isinstance(cuenta, int):
            inf.error("17j", f"asset {a.id}: su sidecar no dice en `encoding.count` cuantos "
                      "codigos lleva, asi que no se sabe si cada uno cae en su sitio",
                      path=f"assets[{a.id}]")
            continue
        # `int16` little-endian: dos bytes por codigo.
        esperados = cuenta * 2
        crudo_seg = z.read(a.uri)
        if len(crudo_seg) != esperados:
            inf.error(
                "17j",
                f"asset {a.id}: su sidecar declara {cuenta} codigos ({esperados} bytes) y "
                f"el fichero tiene {len(crudo_seg)}. La union con la escena es posicional, "
                "asi que un desajuste pinta las etiquetas sobre las piezas equivocadas",
                path=f"assets[{a.id}]",
            )
            continue

        # ⚠️ **T-3, punto 8: contra el asset FUENTE y no solo contra si mismo.** Que el
        # sidecar cuadre con su propio binario no dice nada: los dos los escribe el mismo
        # emisor en la misma linea. Lo que hace verificable la union es que el recuento
        # coincida con los vertices de la escena que dice indexar.
        if fuente is not None:
            vertices = _cuenta_vertices(z, fuente)
            if vertices != cuenta:
                inf.error("17j", f"asset {a.id}: indexa {cuenta} elementos y {fuente.id} declara "
                    f"{vertices} vertices. La union es por indice: con recuentos distintos "
                    "no existe"
                , path=f"assets[{a.id}]")

        # ⚠️ **T-3, punto 7: los CODIGOS, no la lista que el sidecar dice tener.** Se
        # validaba `labels.present`, que es lo que el emisor afirma; esto lee los int16 que
        # de verdad viajan. Un codigo que no es ISO 3950 no es un diente y nadie sabra que
        # pintar con el.
        import numpy as np

        codigos = np.frombuffer(crudo_seg, dtype="<i2")
        fuera = sorted({str(int(c)) for c in np.unique(codigos)} - _FDI)
        if fuera:
            inf.error("17j", f"asset {a.id}: su contenido trae codigos que no son ISO 3950 ni 0: "
                + ", ".join(fuera[:8]) + ("…" if len(fuera) > 8 else "")
            , path=f"assets[{a.id}]")


def _valida_correcciones(z: zipfile.ZipFile, m: Manifest, inf: Report) -> None:
    """Que lo que una persona corrigió de unas etiquetas encaje con las que viajan (17s).

    No decir nada no es un fallo: significa que nadie lo declaró. Un bloque vacío sí, porque
    parece que no se corrigió nada.
    """
    import numpy as np

    for a, meta in _sidecars(z, m):
        if a.kind is not AssetKind.DERIVED_SEG:
            continue

        def falla(que: str, asset: Asset = a) -> None:
            inf.error("17s", f"asset {asset.id}: {que}", path=f"assets[{asset.id}]")

        estado, corregidos = meta.get("model_output"), meta.get("corrections")
        if "model_output" in meta and estado not in get_args(ModelOutput):
            falla("`model_output` no es " + ", ".join(f"`{x}`" for x in get_args(ModelOutput)))
        if "corrections" not in meta:
            continue
        if not isinstance(corregidos, dict) or not corregidos:
            falla("`corrections` va por diente y lleva al menos uno. Si no consta ninguna "
                  "corrección, no se escribe")
            continue
        if estado == "unchanged":
            falla("lleva dientes corregidos y dice que las etiquetas son las que escribió el "
                  "modelo")
        # De las etiquetas que viajan. De otro formato solo se sabe lo que dice el sidecar.
        tope, estan = None, {str(c) for c in (meta.get("labels") or {}).get("present") or []}
        if (meta.get("encoding") or {}).get("dtype") == "int16-le":
            puestas = np.frombuffer(z.read(a.uri), dtype="<i2")
            tope, estan = len(puestas), {str(c) for c in np.unique(puestas)}
        for diente, dato in corregidos.items():
            if diente not in estan - {"0"}:
                # Sin citar lo que no sea un código: puede ser cualquier cosa, también un nombre.
                falla(f"corrige {diente if diente in _FDI else 'algo que no es un código FDI'}, "
                      "que no está en sus etiquetas")
            elif fallo := _no_encaja(LabelCorrection, dato):
                falla(f"la corrección de la {diente} no vale: {fallo}")
            elif tope is not None and dato["vertices_changed"] > tope:
                falla(f"la corrección de la {diente} cambia más vértices de los que hay")


def _valida_capas_clinicas(z: zipfile.ZipFile, m: Manifest, inf: Report) -> None:
    """Que en `clinical/` no haya nada de un modelo, y que lo calculado diga de qué sale (B-2).

    ⚠️ **La capa de un valor es la suya y, si no la dice, la del fichero.** El grueso es la
    transcripcion de un informe firmado —capa 1—, pero puede llevar valores que calculo un
    programa: en los contenedores anteriores a la 0.23.0 del escritor, el `color` de cada diente.

    Dos reglas del §8:

    1. Ninguno es capa 3 ni `inferred`, diga la capa que diga: lo de un modelo vive SOLO bajo
       `derived/`, que es lo unico que hace cierto que borrar ese directorio quita la inferencia.
    2. Uno de capa 2 dice de que sale, en `derived_from`.

    Y de todo lo clinico, tambien lo de `derived/`: el codigo del diente es un texto, porque quien
    busque el "24" no encontrara un 24 y dira que de ese diente no consta nada; es de un diente que
    existe, que solo se avisa; y la confianza va de 0 a 1. Bajo `derived/`, ademas, ningun valor es
    de la capa 1 ni de la 2: un lector lo daria por firmado.
    """
    doc = json.loads(z.read(OBSERVATIONS)) if OBSERVATIONS in z.namelist() else {}
    del_fichero = (doc.get("regulatory") or {}).get("layer")

    def mira(de: str, valores: Iterable[dict[str, Any]]) -> None:
        dicen = {((x.get("regulatory") or {}).get("layer", del_fichero), x.get("derivation"),
                  bool(x.get("derived_from"))) for x in valores}
        inferido = any(como == "inferred" for _, como, _ in dicen)
        if inferido or any(capa == 3 for capa, _, _ in dicen):
            que = "inferred" if inferido else "layer 3"
            inf.error("17d", f"{OBSERVATIONS}: `{de}` es {que}, y lo que sale de un modelo vive "
                      "solo bajo derived/. Aqui no se puede desmontar", path=OBSERVATIONS)
        if any(capa == 2 and not fuentes for capa, _, fuentes in dicen):
            inf.error("17d", f"{OBSERVATIONS}: `{de}` es layer 2 y no dice `derived_from`; sin sus "
                      "fuentes no se puede reproducir", path=OBSERVATIONS)

    for de, valor in _campos(doc):
        if isinstance(valor, dict) and valor.get("alternatives"):
            inf.warn("21", f"{de}: several observations; selection not reviewed")
        mira(de, _valores(valor))
    for uri, suyo, conocida in _capas_clinicas(z, m):
        if not conocida:
            inf.warn("17d", f"{uri}: no es de la version que conoce este validador "
                     f"(`{ESQUEMA_CLINICAL}`), y no se comprueban sus dientes ni sus medidas",
                     path=uri)
            continue
        por_defecto = (suyo.get("regulatory") or {}).get("layer")
        for de, valor in _campos(suyo):
            valores = list(_valores(valor))
            if any(not _confianza(x.get("confidence")) for x in valores):
                inf.error("17d", f"{uri}: la `confidence` de `{de}` no es un numero de 0 a 1",
                          path=uri)
            if uri.startswith("derived/") and {(x.get("regulatory") or {}).get(
                    "layer", por_defecto) for x in valores} - {3, None}:
                inf.error("17d", f"{uri}: `{de}` dice que no es layer 3, y todo lo que va bajo "
                          "derived/ lo es. Un lector lo daria por medido o firmado", path=uri)
        codigos = [diente.get("fdi") for diente in suyo.get("teeth", [])]
        if mal := [str(i) for i, c in enumerate(codigos) if not isinstance(c, str)]:
            inf.error("17d", f"{uri}: en `teeth/{', '.join(mal)}` el `fdi` no esta, o no es un "
                      'texto ("24", no 24), y quien busque ese diente no lo encontrara', path=uri)
        # Sin citarlo: puede ser cualquier cosa.
        if raros := [str(i) for i, c in enumerate(codigos)
                     if isinstance(c, str) and c not in _FDI - {"0"}]:
            inf.warn("17d", f"{uri}: el `fdi` de `teeth/{', '.join(raros)}` no es un codigo de ISO "
                     "3950", path=uri)


def _campos(doc: dict[str, Any]) -> Iterator[tuple[str, Any]]:
    """Cada campo de cada diente, y de cada medida lo que dice de sí misma, con cómo nombrarlo."""
    for pieza in doc.get("teeth", []):
        for campo, valor in pieza.items():
            if campo not in ("fdi", "body_site"):
                yield f"{pieza.get('fdi', '?')}.{campo}", valor
    for i, medida in enumerate(doc.get("measurements", [])):
        yield f"measurements/{i}", medida.get("provenance") or {}


def _confianza(x: Any) -> bool:
    """Si vale como `confidence`: un número de 0 a 1, o nada, que es no declarada."""
    return x is None or (type(x) in (int, float) and 0 <= x <= 1)


def _valores(nodo: Any, lo_es: bool = True) -> Iterator[dict[str, Any]]:
    """Un valor clínico, y lo que dentro de él también lo es: cada hallazgo suyo y cada una de sus
    `alternatives`. El que no dice nada de sí mismo sale vacío."""
    dic = nodo if isinstance(nodo, dict) else {}
    if lo_es or dic.keys() & {"regulatory", "derivation"}:
        yield dic
    for hijo in nodo if isinstance(nodo, list) else [v for k, v in dic.items()
                                                     if k != "alternatives"]:
        yield from _valores(hijo, False)
    for otro in dic.get("alternatives") or []:
        yield from _valores(otro)


def _capas_clinicas(
    z: zipfile.ZipFile, m: Manifest,
) -> Iterator[tuple[str, dict[str, Any], bool]]:
    """Lo clínico que viaja, fichero a fichero: lo que transcribe los informes y lo que depende de
    un modelo. Con cada uno, si es de la versión que sabe mirar este validador."""
    capas = [(OBSERVATIONS, True)] if OBSERVATIONS in z.namelist() else []
    for a, meta in _sidecars(z, m):
        suya = str(canonico(meta.get("schema"), m.uos_version))
        if suya.partition("/")[0] == ESQUEMA_CLINICAL_INFERENCE.partition("/")[0]:
            capas.append((a.uri, suya == ESQUEMA_CLINICAL_INFERENCE))
    for uri, conocida in capas:
        doc = json.loads(z.read(uri))
        yield uri, doc, conocida and canonico(
            doc.get("schema"), m.uos_version) == ESQUEMA_CLINICAL


def _valida_errores(z: zipfile.ZipFile, m: Manifest, inf: Report) -> None:
    """Que el error de una medida diga de qué clase es, cuánto vale y cómo se calculó (17r).

    Una medida sin `error` no es un fallo: nadie lo declaró. Una con `error: null` sí, porque no
    se sabe si alguien lo intentó.
    """
    for uri, doc, conocida in _capas_clinicas(z, m):
        for i, medida in enumerate(doc.get("measurements", []) if conocida else []):
            if "error" in medida and (fallo := _no_encaja(MeasurementError, medida["error"])):
                inf.error("17r", f"{uri}: el `error` de `measurements/{i}` no es un error de "
                          f"medida: {fallo}", path=uri)


def _valida_ficha(z: zipfile.ZipFile, m: Manifest, inf: Report) -> Record | None:
    """Que `clinical/record.json` encaje con el catálogo de campos (17p). Devuelve la ficha.

    ⚠️ Que falte un dato NO es un fallo: un caso con huecos es válido. Lo que falta lo calculó
    quien lo escribió y viaja en `notices`; lo que bloquea quita el perfil distribuible.
    """
    ext = m.extensions.get(EXT_RECORD)
    esta = any(a.uri == RECORD and not a.external for a in m.assets)
    if ext is None and not esta:
        return None
    if ext is None or ext.uri != RECORD or not esta:
        inf.error("17p", f"{RECORD} y la extensión `{EXT_RECORD}` van juntos: el fichero viaja "
            "como asset y la extensión lo nombra en su `uri`"
        )
        return None
    if ext.version != "1.0":
        inf.warn("17p", f"{RECORD} es de la versión {ext.version} de `{EXT_RECORD}` y este "
            "validador implementa la 1.0: no se comprueba"
        )
        return None
    try:
        ficha = Record.model_validate_json(z.read(RECORD))
    except ValidationError as e:
        inf.error("17p", f"{RECORD} no tiene la forma de `{ESQUEMA_RECORD}`: {shape_errors(e)}")
        return None
    except KeyError:
        inf.error("17p", f"el manifiesto declara {RECORD} y no está en el contenedor")
        return None
    uris = {a.uri for a in m.assets}
    for fallo in problems(ficha, uris):
        inf.error("17p", f"{RECORD}: {fallo}")
    if ficha.purpose and m.purpose_of_use and ficha.purpose != m.purpose_of_use:
        inf.error("17p", f"{RECORD} se comprobó para `{ficha.purpose}` y el contenedor se "
            f"emite para `{m.purpose_of_use}`: sus avisos son de otro envío"
        )
    identificado = _puede_identificar(m)
    if not identificado and (campos := identifying(ficha)):
        inf.error("17p", f"{RECORD} lleva {', '.join(f'`{c}`' for c in campos)}, que llevan hasta "
            f"el paciente, y el contenedor declara `phi_state: {m.phi_state}`"
        )
    if not identificado and (
            sin_revisar := sum(dato.reviewed is False for dato in ficha.entries)):
        inf.warn("17p", f"{RECORD} lleva {sin_revisar} texto(s) libre(s) sin revisar, que pueden "
            f"nombrar a alguien, y el contenedor declara `phi_state: {m.phi_state}`"
        )
    for dato in ficha.entries:
        if (dato.source_ref or "").startswith("sha256:") and dato.source_ref not in uris:
            inf.warn("17p", f"{RECORD}: `{dato.field}` sale de un documento que ningún asset "
                "declara: no se puede seguir hasta él"
            )
    return ficha


def _valida_procedencia(
    z: zipfile.ZipFile, m: Manifest, manifiesto_sha256: str, inf: Report
) -> None:
    """La cadena de hashes entre versiones (§11.1), si el manifiesto la declara.

    Declararla y que no cuadre es peor que no declararla: un lector que ve
    `provenance.chain` da por hecho que puede recorrer el historial del caso.
    """
    dentro = set(z.namelist())
    # ⚠️ Las firmas no se verifican, y por eso se AVISAN. Ignorarlas en silencio dejaria
    # un `.uos` que parece firmado ante quien lo abra y que nadie ha comprobado.
    if firmas := [n for n in dentro if n.startswith(SIGNATURES) and not n.endswith("/")]:
        inf.warn("12", f"{len(firmas)} firma(s) en {SIGNATURES} que este validador NO comprueba: "
            "la norma todavia no dice como se firma (§11)"
        )
    if m.provenance.chain is None:
        if m.provenance.prev_manifest_sha256 is not None:
            inf.warn("10", "el manifiesto viene de una version anterior y no declara "
                f"`chain`: el historial existe pero no hay {CHAIN} que recorrer"
            )
        if CHAIN in dentro:
            inf.error("11", f"el contenedor lleva {CHAIN} y el manifiesto no lo declara: "
                "una cadena que nadie referencia no se puede verificar"
            )
        return
    if m.provenance.chain != CHAIN:
        inf.error("9", f"el manifiesto declara la cadena en {m.provenance.chain!r} y el spec la "
            f"situa en {CHAIN!r}"
        )
        return
    if CHAIN not in dentro:
        inf.error("9", f"el manifiesto declara {CHAIN} y no esta en el contenedor")
        return
    try:
        cadena = Chain.model_validate_json(z.read(CHAIN))
    except ValueError as e:
        inf.error("9", f"{CHAIN} no es una cadena valida: {_motivo(e)}")
        return
    # Por `inf.error` y no `inf.errors +=`: `revisa_cadena` devuelve frases, y metidas
    # crudas en la lista se quedaban sin `code`, sin `severity` y sin `path` —
    # `as_dict()` reventaba al llegar a ellas. Son la comprobacion 9.
    for fallo in revisa_cadena(
        cadena, case_id=m.case_id, manifiesto_sha256=manifiesto_sha256,
        prev_declarado=m.provenance.prev_manifest_sha256,
    ):
        inf.error("9", fallo, path=CHAIN)
    for fallo in desorden(cadena):
        inf.error("17l", fallo, path=CHAIN)
    inf.version = len(cadena.links)


def _valida_vistas(z: zipfile.ZipFile, m: Manifest, inf: Report) -> None:
    """Las vistas (§10) apuntan a visitas que existen y no repiten identificador."""
    if VIEWS not in set(z.namelist()):
        inf.warn("14", f"el contenedor no lleva {VIEWS}: no hay vistas guardadas")
        return
    try:
        crudo = json.loads(z.read(VIEWS))
        vistas = [View.model_validate(v) for v in crudo.get("views", [])]
    except (ValueError, AttributeError) as e:
        inf.error("13", f"{VIEWS} no es una lista de vistas valida: {_motivo(e)}")
        return
    visitas = {v.id for v in m.visits}
    hay_volumen = any(a.kind == AssetKind.VOLUME for a in m.assets)
    vistos: set[str] = set()
    for v in vistas:
        if v.visit not in visitas:
            inf.error(
                "13",
                f"vista {v.id}: apunta a la visita {v.visit!r}, que el manifiesto no declara",
                path=f"views[{v.id}]",
            )
        if v.id in vistos:
            inf.error(
                "13",
                f"vista {v.id}: identificador repetido en {VIEWS}",
                path=f"views[{v.id}]",
            )
        vistos.add(v.id)
        # T-3 · `mpr` y `clip_planes` solo cuando hay volumen, y el §10 lo declara
        # normativo. Una vista con controles de volumen en un contenedor sin volumen le
        # promete a un visor una capa que no existe.
        if (v.mpr is not None or v.clip_planes is not None) != hay_volumen:
            inf.error("17k", f"vista {v.id}: declara controles de volumen (`mpr`/`clip_planes`) "
                + ("y el contenedor no lleva ninguno" if not hay_volumen
                   else "que faltan, y el contenedor SI lleva volumen")
            , path=f"views[{v.id}]")
        # T-3 · una camara que no encuadra nada. El `up` paralelo a la direccion de vista
        # deja la matriz de vista degenerada y el visor pinta negro, o nada.
        import numpy as np

        d = np.asarray(v.camera.target, float) - np.asarray(v.camera.position, float)
        u = np.asarray(v.camera.up, float)
        nd, nu = float(np.linalg.norm(d)), float(np.linalg.norm(u))
        if nd == 0:
            inf.error(
                "13",
                f"vista {v.id}: la camara mira a su propia posicion",
                path=f"views[{v.id}]",
            )
        elif nu == 0 or abs(float(np.dot(d / nd, u / nu))) > 0.999:
            inf.warn(
                "17k",
                f"vista {v.id}: `up` es (casi) paralelo a la direccion de vista; la matriz "
                "de vista queda degenerada y un visor pintara negro",
                path=f"views[{v.id}]",
            )
        if not 1.0 < v.camera.fov < 179.0:
            inf.warn(
                "17k",
                f"vista {v.id}: `fov` de {v.camera.fov} grados esta fuera de lo razonable",
                path=f"views[{v.id}]",
            )
    inf.views = len(vistas)


def _ensena_la_cara(z: zipfile.ZipFile, a: Asset) -> bool:
    """Si de un asset sale la cara: es un volumen que viaja, o una capa de gaussianas con la
    densidad de uno. Eso lo dice su descriptor o, si lo calla, la columna de su PLY."""
    if a.kind is AssetKind.VOLUME:
        return not a.external
    if a.kind is not AssetKind.MESH_GS_SCENE:
        return False
    dentro = set(z.namelist())
    return (a.sidecar_uri in dentro and lleva_densidad(json.loads(z.read(a.sidecar_uri)))) or (
        a.uri.endswith(".ply") and a.uri in dentro and "density" in _columnas_ply(z, a.uri))


def _valida_phi(z: zipfile.ZipFile, m: Manifest, inf: Report) -> None:
    """Que `phi_state` sea una afirmacion sostenible, y que el proposito conste (B-3, B-4).

    ⚠️ **`phi_state` hablaba de etiquetas DICOM y el contenedor identifica sin etiquetas.**
    Un campo gaussiano medido sobre un CBCT lleva tejido blando: de ahi se reconstruye una
    superficie facial, que HIPAA Safe Harbor cuenta como «imagen comparable» a una
    fotografia de cara completa y el RGPD como dato biometrico. Ningun valor de `phi_state`
    convierte esto en dato no personal; lo unico que se puede declarar con honradez es QUE
    SE HIZO, en el vocabulario de DICOM PS3.15 Anexo E.
    """
    identificado = _puede_identificar(m)
    d = m.deidentification
    if not identificado and d is None:
        inf.error("17e", f"el manifiesto declara `phi_state: {m.phi_state.value}` y no trae bloque "
            "`deidentification`. Decir el estado sin decir que medidas lo produjeron es "
            "una afirmacion que nadie puede comprobar"
        )
    if d is not None:
        aplicado = set(d.applied_to)
        if sobran := _no_declarados(d.applied_to, {a.id for a in m.assets}):
            inf.warn("17e", f"`deidentification.applied_to` nombra {sobran}, que el manifiesto no "
                     "declara: dice que se limpio algo que no esta en el caso")
        for a in m.assets:
            if a.kind in (AssetKind.VOLUME, AssetKind.IMAGE2D) and a.id not in aplicado:
                inf.warn("17e", f"asset {a.id}: es {a.kind.value} y no aparece en "
                    "`deidentification.applied_to`. No estar en la lista significa que no "
                    "se le aplico nada"
                , path=f"assets[{a.id}]")
        # ⚠️ **La cara.** Si viaja un volumen, o una capa con su densidad, y no se declara la
        # limpieza de rasgos reconocibles, el contenedor lleva una superficie facial
        # reconstruible. Nada impide hoy generar el campo del CBCT original y aplicar el
        # defacing solo a la serie referenciada, que es la que nadie ve.
        # La senal es lo que el asset lleva, no su nombre: una lista de ids dejaria de valer
        # el dia que uno se llame distinto.
        if not identificado and Deidentification.LIMPIA_RASGOS not in d.options and (
                con_cara := [a.id for a in m.assets if _ensena_la_cara(z, a)]):
            inf.error(
                "17e",
                f"el contenedor lleva {', '.join(con_cara)} —un volumen, o la densidad de uno, "
                "medida o ajustada— y `deidentification.options` no incluye "
                f"`{Deidentification.LIMPIA_RASGOS}`. De un volumen con tejido blando se "
                "reconstruye la cara: eso es un identificador, con etiquetas o sin",
            )
        if d.date_shift_days is not None and not identificado:
            inf.error("17e", "`deidentification.date_shift_days` viaja con "
                f"`phi_state: {m.phi_state.value}`. El desplazamiento es la clave de "
                "re-identificacion: publicarlo deshace la medida que dice haber aplicado"
            )
    # B-4 · no se puede emitir para algo que el paciente no consintio.
    if m.purpose_of_use is not None:
        alcance = m.subject.consent.scope if m.subject.consent else []
        if m.purpose_of_use not in alcance:
            inf.error("17e", f"el contenedor se emite para `{m.purpose_of_use.value}` y "
                + ("el consentimiento no declara ese alcance"
                   if alcance else "el sujeto no declara consentimiento")
            )
    elif m.assets:
        inf.warn(
            "17e",
            "el contenedor no declara `purpose_of_use`: salir hacia un laboratorio, hacia "
            "una segunda opinion o hacia un entrenamiento son actos distintos y quien lo "
            "reciba tendra que suponerlo",
            routine=True,
        )


def _valida_locators(m: Manifest, inf: Report) -> None:
    """Que una pista de localizacion no se convierta en la fuga (17o).

    Un locator resuelve el paso que le faltaba al direccionamiento por contenido —donde
    esta el original— y abre a cambio una via de escape: la ruta hacia el sitio que SI
    guarda el original identificado suele identificar al paciente, a la clinica o a las
    dos. Por eso `identifying` no tiene defecto en el modelo y por eso se comprueba aqui
    contra lo que el contenedor afirma de si mismo.
    """
    for a in m.assets:
        if not a.locators:
            continue
        if not a.external:
            inf.error("17o", f"asset {a.id}: declara `locators` y no es `external`. Un locator "
                "dice donde encontrar lo que el contenedor NO lleva; sobre un asset que "
                "viaja dentro no significa nada", path=f"assets[{a.id}]")
        identificadores = [loc for loc in a.locators if loc.identifying]
        if identificadores and m.phi_state in (PHIState.PSEUDONYMIZED, PHIState.ANONYMIZED):
            inf.error("17o", f"asset {a.id}: el contenedor declara `phi_state` "
                f"{m.phi_state.value!r} y lleva {len(identificadores)} locator(s) marcados "
                "`identifying`. La de-identificacion del payload no vale de nada si la "
                "ruta hacia el original identifica igual", path=f"assets[{a.id}]")
        inf.warn("17o", f"asset {a.id}: {len(a.locators)} locator(s). Son PISTAS: apuntan "
            "fuera del contenedor, nadie ha comprobado que respondan, y la identidad del "
            "fichero la decide el hash y no la ruta", path=f"assets[{a.id}]")


def _nombres_legados_del_manifiesto(m: Manifest) -> list[str]:
    """Los nombres 0.3 que el manifiesto usa. Vacia si no declara la 0.3 (§15.3)."""
    idents: list[object] = [*m.extensions, *m.extensions_used, *m.extensions_required]
    idents += [e.schema_id for e in m.extensions.values()]
    return nombres_legados(idents, m.uos_version)


def _valida_extensiones(m: Manifest, inf: Report) -> None:
    """Lo que se usa se declara, y lo que se exige se usa.

    ⚠️ Una extension `required` que este lector no conoce es un ERROR, no un aviso: el
    emisor esta diciendo «sin entender esto no abras el fichero», y abrirlo igual seria
    desobedecer la unica instruccion que el formato da al respecto. Una `used` que no se
    conoce es un aviso — se puede leer el caso sin ella y se dice que se esta ignorando.
    """
    declaradas = set(m.extensions)
    if huerfanas := set(m.extensions_used) - declaradas:
        inf.error("18", f"el manifiesto usa {sorted(huerfanas)} y no las declara en `extensions`: "
            "un lector no tiene forma de saber que son"
        )
    if fuera := set(m.extensions_required) - set(m.extensions_used):
        inf.error("18", f"el manifiesto EXIGE {sorted(fuera)} y no las declara como usadas: "
            "exigir algo que el fichero no usa deja el caso sin abrir para nada"
        )
    if sobran := declaradas - set(m.extensions_used):
        inf.warn(
            "19",
            f"el manifiesto declara {sorted(sobran)} y no las usa: sobran en `extensions`",
        )
    for nombre in m.extensions_required:
        inf.warn("19", f"la extension `{nombre}` es OBLIGATORIA: un lector que no la implemente no "
            "debe abrir este contenedor"
        )
    dentro = None
    for nombre, ext in m.extensions.items():
        if ext.uri is None:
            continue
        if dentro is None:
            dentro = {a.uri for a in m.assets}
        if ext.uri not in dentro:
            inf.error("18", f"la extension `{nombre}` apunta a `{ext.uri}`, que no es ningun asset "
                "declarado: una extension que referencia lo que no esta no se puede leer"
            )
