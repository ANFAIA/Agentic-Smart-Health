"""El control de un CBCT antes de trabajar con él, en las tres formas en que hace falta.

- `texto`, para el dentista: si la serie sirve, qué cubre y qué hay que mirar.
- `informe`, para los demás programas: lo mismo en JSON.
- `adjunta`, dentro del caso: una versión nueva del `.uos`, encadenada a la anterior.

**Qué entra en el caso y en qué capa.** El estado de la serie lo calcula un programa a partir del
DICOM, sin ningún modelo: capa 2. Quién ha mirado cada región lo dice una persona: capa 1. Qué
dientes entran en el campo se queda fuera: sale de los números que puso un modelo, y se vuelve a
calcular en un segundo a partir de lo que el caso ya trae. Las dos piezas son extensiones que nadie
está obligado a leer.
"""

from __future__ import annotations

import json
import textwrap
from collections.abc import Sequence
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
from uos.contenedor import asset_de_bytes, json_de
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
)
from uos.manifiesto import Asset, AssetKind, Extension, Manifest, Regulatory
from uos.serie import PARTES, Revision, coma

AGENTE = "uos.control@1.0"
ESQUEMA_INFORME = "ash-cbct-control/1.0"
CONTROL = "volume/{id}.check.json"
LECTURA = "clinical/volume_reading.json"

SIRVE = {"yes": "Sí", "with_limits": "Solo en parte", "no": "No"}
_DONDE = {"inside": "dentro", "partly": "a medias", "outside": "fuera", "unknown": "no se sabe"}
_CAJA = {SIN_MIRAR: "[ ]", "reviewed": "[x]", "not_in_field": "[–]", "not_assessable": "[!]"}


def encaje_sirve(pose: dict[str, Any]) -> bool:
    """Si el escaneo está lo bastante bien puesto en el CBCT como para hablar de sus dientes.

    En un caso real estaba a 16,8 mm: la tabla salía igual, y no quería decir nada. El límite es el
    del registro, el error a partir del cual el proyecto da el encaje por inservible.
    """
    rms = pose["rms_error_mm"]
    return bool(pose["reviewed"]) if rms is None else rms <= EPSILON_IOS_CBCT_MM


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
            "eight_cm_or_less": campo_pequeno(
                r.campo.ancho_mm, r.campo.fondo_mm, r.campo.alto_mm),
        },
        "language": "es",
        "scope": "Describes the file, not the patient: it finds no lesion and does not say whether "
                 "the image is good enough to diagnose. Heights are measured from the lowest "
                 "slice. Grey levels are not calibrated Hounsfield units. `stops` and `weakens` "
                 "name the parts of the pipeline that wrote this file.",
    }


def informe(r: Revision, lectura: Lectura, piezas: Sequence[Pieza] | None = None,
            pose: dict[str, Any] | None = None) -> dict[str, Any]:
    """Todo el control en un documento, con la cobertura por diente si se conoce."""
    return {
        "schema": ESQUEMA_INFORME,
        "check": revisado(r),
        "identifying_tags": list(r.identificables),
        "coverage": None if pose is None else {
            "pose": {**pose, "usable": encaje_sirve(pose)},
            "note": "Tooth numbers come from a model and the pose from an automatic registration. "
                    "The apex was not measured: it is where a tooth of that kind can reach.",
            "teeth": None if piezas is None else [
                {"fdi": p.fdi, "crown": p.corona, "edge_mm": round(p.borde_mm, 1),
                 "apex_estimate": p.apice,
                 "crown_without_slices_mm": round(p.sin_cortes_mm, 1)} for p in piezas],
        },
        "reading": documento(lectura),
    }


# ── Para el dentista ──────────────────────────────────────────────────────────────────────

def _parrafo(texto: str, sangria: str = "   ") -> str:
    return textwrap.fill(texto, 96, initial_indent=sangria, subsequent_indent=" " * len(sangria))


def texto_serie(r: Revision) -> str:
    """La primera parte sola: si la serie sirve y qué le pasa."""
    lineas = [f"1. ¿SIRVE LA SERIE?  {SIRVE[r.sirve]}", ""]
    for p in r.problemas:
        lineas += [_parrafo(p.message, "   • "), _parrafo(p.advice, " " * 5)]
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
        lineas += [_parrafo("No se ha encontrado ningún problema: no hay huecos ni cortes "
                            "repetidos, y los grises no están recortados."), ""]
    return "\n".join(lineas)


def _cubre(r: Revision, piezas: Sequence[Pieza] | None, pose: dict[str, Any] | None) -> list[str]:
    lineas = ["2. ¿QUÉ CUBRE?", ""]
    if r.campo is None:
        return [*lineas, _parrafo("No se puede saber hasta arreglar lo de arriba."), ""]
    ancho, fondo, alto = (coma(x / 10) for x in (
        r.campo.ancho_mm, r.campo.fondo_mm, r.campo.alto_mm))
    lineas.append(_parrafo((
        f"Un cilindro de {ancho} cm de ancho y {alto} cm de alto." if r.campo.forma == "cylinder"
        else f"Una caja de {ancho} × {fondo} cm y {alto} cm de alto."
    ) + " Si el que pediste era más alto, puede que falten cortes arriba o abajo: eso, desde aquí, "
        "no se ve."))
    if pose is None:
        return [*lineas, _parrafo("Qué dientes entran no se sabe todavía: hace falta el caso con "
                                  "el escaneo de la boca ya encajado en este CBCT."), ""]
    if piezas is None:
        error = pose["rms_error_mm"]
        return [*lineas, _parrafo("Qué dientes entran no se puede decir: " + (
            "no consta con cuánto error está encajado el escaneo, y nadie lo ha comprobado."
            if error is None else
            f"el escaneo está mal encajado en este CBCT, con {coma(error)} mm de error. Hay que "
            "volver a encajarlo antes.")), ""]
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
    comprobado = ("y lo ha comprobado una persona" if pose["reviewed"]
                  else "y nadie lo ha comprobado")
    return [*lineas, "", _parrafo(
        "El número de cada diente lo puso un modelo. El encaje del escaneo lo calculó un "
        f"programa, {comprobado}. El ápice no se ha medido: se mira hasta dónde puede llegar un "
        "diente de ese tipo."), ""]


def _mirar(r: Revision, lectura: Lectura) -> list[str]:
    lineas = [f"3. ¿QUÉ HAY QUE MIRAR?  Hechas {len(lectura)} de {len(REGIONES)}", "", _parrafo(
        "Quien hace un CBCT responde del volumen entero, no solo de la pieza por la que lo pidió. "
        f"La lista es la de una norma publicada: {GUIA['issuer']}, {GUIA['date'][:4]}."), ""]
    dudosas: list[str] = []
    if r.campo and campo_pequeno(r.campo.ancho_mm, r.campo.fondo_mm, r.campo.alto_mm):
        dudosas = [id_ for id_, region in REGIONES.items() if not region.campo_pequeno]
    for id_ in sorted(REGIONES, key=lambda i: i in dudosas):
        if dudosas and id_ == dudosas[0]:
            lineas += ["", _parrafo(
                "En un campo de 8 cm o menos la guía no espera las siguientes. Si alguna asoma, "
                "hay que mirarla igual; si no, márcala como fuera del campo."), ""]
        m = lectura.get(id_)
        estado = m.estado if m else SIN_MIRAR
        quien = f" ({QUIEN[m.quien]}, {m.fecha:%d/%m/%Y})" if m else ""
        lineas.append(f"   {_CAJA[estado]} {REGIONES[id_].nombre}: {ESTADOS[estado]}{quien}")
    return [*lineas, ""]


def texto(r: Revision, lectura: Lectura, piezas: Sequence[Pieza] | None = None,
          pose: dict[str, Any] | None = None) -> str:
    """El control para leerlo en la consola."""
    return "\n".join([
        f"CONTROL DEL CBCT  ·  {r.cortes} cortes" + (f"  ·  serie {r.clave}" if r.clave else ""),
        "", texto_serie(r), *_cubre(r, piezas, pose), *_mirar(r, lectura),
        _parrafo("Esto describe el fichero. No dice si la imagen basta para diagnosticar ni si hay "
                 "algo que tratar.", ""), ""])


# ── Dentro del caso ───────────────────────────────────────────────────────────────────────

def volumen_de(manifiesto: Manifest, contenido: dict[str, bytes], serie: str | None) -> Asset:
    """El CBCT del caso, si es el de esta serie. Mezclar dos exploraciones no daría ni un aviso."""
    volumen = next((a for a in manifiesto.assets if a.kind is AssetKind.VOLUME), None)
    if volumen is None or volumen.sidecar_uri is None:
        raise ValueError(
            "el caso no lleva constancia de ningún CBCT, así que no se puede comprobar que sea el "
            "de esta carpeta")
    if clave(json.loads(contenido[volumen.sidecar_uri]).get("series_instance_uid")) != serie:
        raise ValueError("el CBCT del caso no es el de esta carpeta: son series distintas")
    return volumen


def lectura_del_caso(contenido: dict[str, bytes]) -> Lectura:
    """Las regiones ya marcadas en un caso. Vacía si nadie ha marcado ninguna."""
    return de_documento(json.loads(contenido[LECTURA])) if LECTURA in contenido else {}


def lectura_previa(caso: Path, serie: str | None) -> Lectura:
    """Las marcas que ya había en `caso`, si es de este mismo CBCT.

    El exportador escribe cada versión desde cero. Sin esto, volver a exportar un caso borraría lo
    que un dentista ya había marcado. Por lo mismo, un caso que no se puede leer es un error.
    """
    manifiesto, contenido = open_for_rewrite(caso)
    try:
        volumen_de(manifiesto, contenido, serie)
    except ValueError:
        return {}
    return lectura_del_caso(contenido)


def adjunta(caso: Path, destino: Path, r: Revision, lectura: Lectura) -> Path:
    """Escribe en `destino` una versión nueva del caso con el control y la lista dentro."""
    manifiesto, contenido = open_for_rewrite(caso)
    volumen = volumen_de(manifiesto, contenido, r.clave)
    auditoria = read_fidelity(caso) if EXTENSION in manifiesto.extensions else None
    origen: Literal["computed", "transcribed"]
    for id_, uri, doc, capa, origen, ext, esquema, que in (
        ("asset.volume_check", CONTROL.format(id=volumen.id.removeprefix("asset.")), revisado(r),
         2, "computed", EXT_VOLUME_CHECK, ESQUEMA_VOLUME_CHECK,
         "Whether the CBCT series is complete and readable, and the size of its field"),
        ("asset.volume_reading", LECTURA, documento(lectura), 1, "transcribed",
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
                           note="CBCT series check and reading list")
