"""El control de un CBCT antes de trabajar con él, en las tres formas en que hace falta.

- `texto`, para el dentista: si la serie sirve, qué cubre y qué hay que mirar.
- `informe`, para los demás programas: lo mismo en JSON.
- `adjunta`, dentro del caso: una versión nueva del `.uos`, encadenada a la anterior.

**Qué entra en el caso y en qué capa.** El estado de la serie lo calcula un programa a partir del
DICOM, sin ningún modelo: capa 2. Quién ha mirado cada región lo dice una persona: capa 1. Las dos
piezas son extensiones que nadie está obligado a leer. Que alguien haya comprobado el encaje del
escaneo va en el campo que el formato ya tiene para eso, `verified_by`. Qué dientes entran en el
campo se queda fuera: sale de los números que puso un modelo, y se vuelve a calcular en un segundo
a partir de lo que el caso ya trae.
"""

from __future__ import annotations

import json
import textwrap
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from fusion_agents.registration import EPSILON_IOS_CBCT_MM

from uos.auditoria import (
    EXTENSION,
    open_for_rewrite,
    read_fidelity,
    rewrite_audit,
    write_successor,
)
from uos.cobertura import Pieza
from uos.contenedor import asset_de_bytes, json_de, read_manifest
from uos.fidelidad import AssetRecord, Process
from uos.identificadores import (
    ESQUEMA_VOLUME_CHECK,
    ESQUEMA_VOLUME_READING,
    EXT_VOLUME_CHECK,
    EXT_VOLUME_READING,
)
from uos.inventario import clave
from uos.lectura import (
    ESTADOS,
    GUIA,
    QUIEN,
    REGIONES,
    SIN_MIRAR,
    Lectura,
    campo_pequeno,
    de_documento,
    documento,
    hechas,
)
from uos.manifiesto import Asset, AssetKind, Extension, Manifest, Registration, Regulatory
from uos.procedencia import de_otro_paciente, lee_version_previa
from uos.serie import PARTES, Revision, coma, huella

AGENTE = "uos.control@1.0"
ESQUEMA_INFORME = "ash-cbct-control/1.0"
CONTROL = "volume/{id}.check.json"
LECTURA = "clinical/volume_reading.json"

SIRVE = {"yes": "Sí", "with_limits": "Solo en parte", "no": "No"}
_DONDE = {"inside": "dentro", "partly": "a medias", "outside": "fuera", "unknown": "no se sabe"}
_CAJA = {SIN_MIRAR: "[ ]", "reviewed": "[x]", "not_in_field": "[–]", "not_assessable": "[!]"}

Encajes = Mapping[tuple[str, str, tuple[float, ...]], str | None]
"""Quién ha comprobado cada encaje, por lo que une y su matriz. Si cambia, se vuelve a mirar."""


# ── El encaje del escaneo ─────────────────────────────────────────────────────────────────

def es_persona(quien: str | None) -> bool:
    """Una firma `auto:` es la de un programa, y si no hay firma no lo ha comprobado nadie."""
    firma = (quien or "").strip().lower()
    return bool(firma) and not firma.startswith(Registration.AUTO)


def pose_de(manifiesto: Manifest, marco: str) -> dict[str, Any] | None:
    """Lo que consta del encaje del escaneo en el CBCT, que está en `marco`."""
    entre = {marco, manifiesto.canonical_frame.id}
    encaje = min((g for g in manifiesto.registrations if {g.source_frame, g.target_frame} == entre),
                 key=lambda g: g.id, default=None)
    return None if encaje is None else {
        "rms_error_mm": encaje.rms_error_mm,
        "target_registration_error_mm": encaje.target_registration_error_mm,
        "reviewed": es_persona(encaje.verified_by),
    }


def por_que_no(piezas: Sequence[Pieza] | None, pose: dict[str, Any] | None) -> str | None:
    """Por qué no se puede decir qué dientes entran en el campo, o `None` si se puede.

    ⚠️ El error que declara el propio registro no sirve para saberlo. Se mide en los puntos que ya
    casan, así que sale por debajo de 1 mm aunque el escaneo haya quedado a 33 de su sitio.
    """
    if pose is None:
        return "hace falta el caso, con el escaneo de la boca encajado en este CBCT."
    error = pose["target_registration_error_mm"]
    if error is None and not pose["reviewed"]:
        return ("no consta que nadie haya comprobado que el escaneo está en su sitio. Míralo en un "
                "visor y, si las coronas de los dos coinciden, dilo con «--encaja si».")
    if error is not None and not 0 <= error <= EPSILON_IOS_CBCT_MM:
        return (f"el escaneo está mal encajado en este CBCT, con {coma(error)} mm de error medido "
                "con puntos. Hay que volver a encajarlo.")
    return None if piezas else "el caso no trae numerados los dientes del escaneo."


def union_de(g: Registration) -> tuple[str, str, tuple[float, ...]]:
    """Con qué se apunta un encaje en `Encajes`."""
    return g.source_frame, g.target_frame, tuple(g.transform_4x4_row_major)


def comprueba_encaje(manifiesto: Manifest, marco: str, quien: str | None) -> Encajes:
    """Apunta quién ha mirado que el escaneo encaja en el CBCT, o que nadie si `quien` es `None`.

    Son dos uniones y un solo encaje: la del CBCT y la de su campo gaussiano, que va centrado. La de
    otro escaneo con ese mismo CBCT, como el de la cara, no se toca: esa no la ha mirado.
    """
    if pose_de(manifiesto, marco) is None:
        raise ValueError("el escaneo del caso no está encajado en este CBCT: no hay qué comprobar")
    boca = manifiesto.canonical_frame.id
    suyas = [g for g in manifiesto.registrations if boca in (g.source_frame, g.target_frame)
             and any(f"{f}.".startswith(f"{marco}.") for f in (g.source_frame, g.target_frame))]
    for g in suyas:
        g.verified_by = quien
    return {union_de(g): quien for g in suyas}


# ── Para los demás programas ──────────────────────────────────────────────────────────────

def revisado(r: Revision) -> dict[str, Any]:
    """El estado de la serie. Es el documento que viaja en el caso."""
    return {
        "schema": ESQUEMA_VOLUME_CHECK,
        "series_key": r.clave,
        "slices": r.cortes,
        "matrix": r.matriz,
        "voxel_mm": r.voxel_mm and [round(x, 4) for x in r.voxel_mm],
        "usable": r.sirve,
        "problems": [{
            "code": p.code, "level": p.level, "count": p.count,
            "heights_mm": [[round(a, 3), round(b, 3)] for a, b in p.ranges_mm],
            "stops": list(p.stops), "weakens": list(p.weakens),
            "message": p.message, "advice": p.advice,
        } for p in r.problemas],
        "field": None if r.campo is None else {
            "shape": r.campo.forma,
            "size_mm": [round(x, 1) for x in (r.campo.ancho_mm, r.campo.fondo_mm, r.campo.alto_mm)],
            "z_mm": [round(z, 3) for z in r.campo.z_mm],
            "height_8_cm_or_less": campo_pequeno(r.campo.alto_mm),
        },
        "language": "es",
        "scope": "Describes the file, not the patient: it finds no lesion and does not say whether "
                 "the image is good enough to diagnose. Heights are measured from the lowest "
                 "slice. Grey levels are not calibrated Hounsfield units. `stops` and `weakens` "
                 "name the parts of the pipeline that wrote this file.",
    }


def informe(r: Revision, lectura: Lectura, piezas: Sequence[Pieza] | None = None,
            pose: dict[str, Any] | None = None) -> dict[str, Any]:
    """Todo el control en un documento, con la cobertura por diente si se sabe."""
    motivo = por_que_no(piezas, pose)
    return {
        "schema": ESQUEMA_INFORME,
        "check": revisado(r),
        "identifying_tags": list(r.identificables),
        "coverage": {
            "pose": pose,
            "unknown_because": motivo,
            "teeth": None if motivo else [
                {"fdi": p.fdi, "crown": p.corona, "edge_mm": round(p.borde_mm, 1),
                 "apex_estimate": p.apice,
                 "crown_without_slices_mm": round(p.sin_cortes_mm, 1)} for p in piezas or ()],
            "note": "Tooth numbers come from a model. The apex was not measured: it is where a "
                    "tooth of that kind can reach. `rms_error_mm` is measured on the points that "
                    "already match, so it cannot tell a bad pose.",
        },
        "reading": documento(lectura, r.huella),
    }


# ── Para el dentista ──────────────────────────────────────────────────────────────────────

def _parrafo(texto: str, sangria: str = "   ") -> str:
    return textwrap.fill(texto, 96, initial_indent=sangria, subsequent_indent=" " * len(sangria))


def texto_serie(r: Revision) -> str:
    """La primera parte sola: si la serie sirve y qué le pasa."""
    lineas = [f"1. ¿SIRVE LA SERIE?  {SIRVE[r.sirve]}", ""]
    for p in r.problemas:
        lineas += [_parrafo(p.message, "   • "), _parrafo(p.advice, " " * 5)]
        if p.code == "unreadable_files":
            mas = [f"{len(r.sueltos) - 5} más"] if len(r.sueltos) > 5 else []
            lineas.append(_parrafo(f"Se llama{'n' * (len(r.sueltos) > 1)}: "
                                   f"{', '.join([*r.sueltos[:5], *mas])}.", " " * 5))
        if "load" in p.stops:
            lineas.append(_parrafo("No funcionará nada: el proyecto no puede cargarla.", " " * 5))
        else:
            for titulo, partes in (("No funcionará", p.stops), ("Irá peor", p.weakens)):
                if partes:
                    lineas.append(_parrafo(
                        f"{titulo}: {'; '.join(PARTES[x] for x in partes)}.", " " * 5))
        lineas.append("")
    if any(p.ranges_mm for p in r.problemas):
        lineas += [_parrafo("Las alturas se cuentan desde el corte más bajo."), ""]
    if not r.problemas:
        lineas += [_parrafo("No se ha encontrado ningún problema: ni huecos, ni cortes repetidos, "
                            "ni grises recortados."), ""]
    return "\n".join(lineas)


def texto_campo(r: Revision) -> str:
    """El principio de la segunda parte: cuánto mide el campo. De los dientes no dice nada."""
    dicho = "No se puede saber hasta arreglar lo de arriba."
    if r.campo is not None:
        ancho, fondo, alto = (coma(x / 10) for x in (
            r.campo.ancho_mm, r.campo.fondo_mm, r.campo.alto_mm))
        dicho = (f"Un cilindro de {ancho} cm de ancho y {alto} cm de alto."
                 if r.campo.forma == "cylinder"
                 else f"Una caja de {ancho} × {fondo} cm y {alto} cm de alto.")
        dicho += (" Si el que pediste era más alto, puede que falten cortes arriba o abajo: eso, "
                  "desde aquí, no siempre se ve.")
    return f"2. ¿QUÉ CUBRE?\n\n{_parrafo(dicho)}"


def _cubre(r: Revision, piezas: Sequence[Pieza] | None, pose: dict[str, Any] | None) -> list[str]:
    lineas = [texto_campo(r)]
    if r.campo is None:
        return [*lineas, ""]
    motivo = por_que_no(piezas, pose)
    if motivo or not piezas or not pose:
        return [*lineas, _parrafo(f"Qué dientes entran no se sabe: {motivo}"), ""]
    fuera = [str(p.fdi) for p in piezas if p.corona != "inside"]
    lineas.append(_parrafo(f"De los {len(piezas)} dientes del escaneo, " + (
        "todos tienen la corona dentro." if not fuera
        else f"no tienen la corona entera dentro: {', '.join(fuera)}.")))
    if sin_cortes := [str(p.fdi) for p in piezas if p.sin_cortes_mm > 0]:
        cuales = ("todas las coronas" if len(sin_cortes) == len(piezas)
                  else f"estas coronas: {', '.join(sin_cortes)}")
        lineas.append(_parrafo(f"Faltan cortes a la altura de {cuales}. Ahí el volumen no se ve."))
    lineas += ["", "   Diente   Corona     Ápice (estimado)   Hasta el borde   Corona sin cortes"]
    for p in piezas:
        borde = f"{coma(abs(p.borde_mm))} mm" + (" fuera" if p.borde_mm < 0 else "")
        sin = f"{coma(p.sin_cortes_mm)} mm" if p.sin_cortes_mm > 0 else "—"
        lineas.append(f"   {p.fdi:<8} {_DONDE[p.corona]:<10} {_DONDE[p.apice]:<18} {borde:<16} "
                      f"{sin}")
    error = pose["target_registration_error_mm"]
    encaje = ("Que el escaneo está en su sitio lo ha comprobado una persona." if error is None
              else f"El error del encaje, medido con puntos, es de {coma(error)} mm.")
    return [*lineas, "", _parrafo(
        f"El número de cada diente lo puso un modelo. {encaje} El ápice no se ha medido: se mira "
        "hasta dónde puede llegar un diente de ese tipo."), ""]


ESPECIALISTA = ("* La norma pide formación de especialista para informar de estas regiones. Si no "
                "la tienes, que las informe un radiólogo. El programa deja que las marques, pero "
                "no comprueba tu formación.")


def en_pantalla(region: str) -> str:
    """El nombre de una región, con asterisco si la norma la deja a un especialista."""
    r = REGIONES[region]
    return f"{r.nombre} *" if r.especialista else r.nombre


def _mirar(r: Revision, lectura: Lectura) -> list[str]:
    lineas = [f"3. ¿QUÉ HAY QUE MIRAR?  Hechas {hechas(lectura)} de {len(REGIONES)}", "", _parrafo(
        "Quien hace un CBCT responde del volumen entero, no solo de la pieza por la que lo pidió. "
        f"La lista es la de una norma publicada: {GUIA['issuer']}, {GUIA['date'][:4]}."), ""]
    dudosas: list[str] = []
    if r.campo and campo_pequeno(r.campo.alto_mm):
        dudosas = [id_ for id_, region in REGIONES.items() if region.especialista]
    for id_ in sorted(REGIONES, key=lambda i: i in dudosas):
        if dudosas and id_ == dudosas[0]:
            lineas += ["", _parrafo(
                "En un campo de 8 cm de alto o menos la norma no espera las siguientes. Si alguna "
                "asoma, hay que mirarla igual; si no, márcala como fuera del campo."), ""]
        m = lectura.get(id_)
        estado = m.estado if m else SIN_MIRAR
        quien = (f" ({QUIEN[m.quien]}, {m.cuando.astimezone():%d/%m/%Y})"
                 if m and estado != SIN_MIRAR else "")
        lineas.append(f"   {_CAJA[estado]} {en_pantalla(id_)}: {ESTADOS[estado]}{quien}")
    return [*lineas, "", _parrafo(ESPECIALISTA), ""]


def texto(r: Revision, lectura: Lectura, piezas: Sequence[Pieza] | None = None,
          pose: dict[str, Any] | None = None) -> str:
    """El control para leerlo en la consola."""
    return "\n".join([
        f"CONTROL DEL CBCT  ·  {r.cortes} cortes" + (f"  ·  serie {r.clave}" if r.clave else ""),
        "", texto_serie(r), *_cubre(r, piezas, pose), *_mirar(r, lectura),
        _parrafo("Esto describe el fichero. No dice si la imagen basta para diagnosticar ni si hay "
                 "algo que tratar.", ""), ""])


# ── Dentro del caso ───────────────────────────────────────────────────────────────────────

def volumen_de(manifiesto: Manifest, contenido: dict[str, bytes], r: Revision) -> Asset:
    """El CBCT del caso, si es el de esta carpeta. Si se mezclaran dos, no saltaría ningún aviso."""
    volumen = next((a for a in manifiesto.assets if a.kind is AssetKind.VOLUME), None)
    suya = suyas = None
    if volumen is not None and volumen.sidecar_uri is not None:
        suya = clave(json.loads(contenido[volumen.sidecar_uri]).get("series_instance_uid"))
        suyas = huella(p.pixel_data_sha256 for p in volumen.parts or ())
    if volumen is None or not (suya or suyas):
        raise ValueError(
            "el caso no lleva constancia de ningún CBCT, así que no se puede comprobar que sea el "
            "de esta carpeta")
    if suya != r.clave:
        raise ValueError("el CBCT del caso no es el de esta carpeta: son series distintas")
    if suyas and suyas != r.huella:
        raise ValueError(
            "el CBCT del caso es de esta misma serie, pero con otras imágenes: faltan, sobran o "
            "han cambiado. Hay que volver a montar el caso con esta carpeta")
    return volumen


def retoma(doc: Mapping[str, Any], r: Revision) -> tuple[Lectura, str | None]:
    """Las marcas de una lista guardada, si se hicieron sobre estas imágenes. Si no, por qué no."""
    lectura = de_documento(doc)
    if r.clave and r.huella and doc.get("images_sha256") == r.huella:
        return lectura, None
    if not (n := hechas(lectura)):
        return {}, None
    que = "no son las mismas" if r.clave else "no traen identificador de serie y pueden ser otras"
    return {}, (f"Alguien había marcado {n} {'región' if n == 1 else 'regiones'}, pero estas "
                f"imágenes {que}: se empieza de cero.")


def lectura_del_caso(contenido: dict[str, bytes], r: Revision) -> tuple[Lectura, str | None]:
    """Las marcas que lleva dentro un caso, o por qué no valen para estas imágenes."""
    return retoma(json.loads(contenido[LECTURA]), r) if LECTURA in contenido else ({}, None)


def lo_anterior(caso: Path, r: Revision) -> tuple[Lectura, str | None, Encajes]:
    """Lo que una persona dejó dicho en `caso`: qué regiones miró y qué encajes comprobó.

    El exportador escribe cada versión desde cero. Sin esto, volver a exportar un caso borraría lo
    que un dentista ya había marcado. Por lo mismo, un caso que no se puede leer es un error.
    """
    manifiesto, contenido = open_for_rewrite(caso)
    return (*lectura_del_caso(contenido, r), {
        union_de(g): g.verified_by
        for g in manifiesto.registrations if es_persona(g.verified_by)})


def ultima_version(caso: Path, destino: Path) -> Path:
    """De dónde sale la versión que se va a escribir en `destino`: de la que ya haya ahí, si la hay.

    Así, repetir la orden otro día no borra lo que se marcó el primero. Y si lo que hay es de otro
    paciente, o no viene de `caso`, se niega: se perdería.
    """
    suya, _, _ = lee_version_previa(caso)
    if suya is None or not destino.exists():
        return caso      # si no se puede leer, ya lo dirá quien lo abra
    esta, cadena, _ = lee_version_previa(destino)
    if esta == suya:
        return caso
    if (cadena is None or suya not in {e.manifest_sha256 for e in cadena.links}
            or de_otro_paciente(destino, read_manifest(caso).subject.pseudonym)):
        raise ValueError(
            f"{destino.name} ya existe, y no es una versión posterior del caso que has dado: no lo "
            "piso, porque se perdería lo que lleva. Elige otro nombre.")
    return destino


def adjunta(caso: Path, destino: Path, r: Revision, lectura: Lectura,
            encajes: Encajes | None = None) -> Path:
    """Escribe en `destino` una versión nueva del caso con el control y la lista dentro."""
    manifiesto, contenido = open_for_rewrite(caso)
    volumen = volumen_de(manifiesto, contenido, r)
    for g in manifiesto.registrations:
        g.verified_by = (encajes or {}).get(union_de(g), g.verified_by)
    auditoria = read_fidelity(caso) if EXTENSION in manifiesto.extensions else None
    origen: Literal["computed", "transcribed"]
    for id_, uri, doc, capa, origen, ext, esquema, que in (
        ("asset.volume_check", CONTROL.format(id=volumen.id.removeprefix("asset.")), revisado(r),
         2, "computed", EXT_VOLUME_CHECK, ESQUEMA_VOLUME_CHECK,
         "Whether the CBCT series is complete and readable, and the size of its field"),
        ("asset.volume_reading", LECTURA, documento(lectura, r.huella), 1, "transcribed",
         EXT_VOLUME_READING, ESQUEMA_VOLUME_READING,
         "Which regions of the CBCT a person says they have looked at; never what they saw"),
    ):
        crudo = json_de(doc).encode()
        manifiesto.assets = [a for a in manifiesto.assets if a.id != id_] + [asset_de_bytes(
            crudo, uri, id_=id_, kind=AssetKind.DOCUMENT, visit=volumen.visit, frame=volumen.frame,
            media_type="application/json", regulatory=Regulatory(layer=capa),
            derived_from=[volumen.id])]
        contenido[uri] = crudo
        manifiesto.extensions[ext] = Extension(
            name=ext, version="1.0", uri=uri, schema_id=esquema, description=que)
        manifiesto.extensions_used = sorted({*manifiesto.extensions_used, ext})
        if auditoria is not None:
            auditoria.assets[id_] = AssetRecord(
                origin=origen, sources=[volumen.id], source_status="resolved",
                process=Process(operation=que, agent=AGENTE))
    if auditoria is not None:
        rewrite_audit(auditoria, manifiesto, contenido)
    return write_successor(caso, destino, manifiesto, contenido,
                           note="CBCT series check and reading list"
                                + ("; who checked the scan-to-CBCT fit" if encajes else ""))
