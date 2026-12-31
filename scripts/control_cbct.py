#!/usr/bin/env python
"""¿Sirve este CBCT, qué parte de la boca cubre y qué hay que mirar en él?

    uv run python scripts/control_cbct.py CARPETA

CARPETA es la que tiene los cortes en DICOM, uno por fichero. No se cambia nada en ella.

Para saber además qué dientes caben en el campo, se le da el caso ya montado, con el escaneo de la
boca encajado en ese mismo CBCT. Solo lo dice si alguien ha comprobado que encaja, y eso se apunta
una vez, después de mirarlo en un visor:

    uv run python scripts/control_cbct.py CARPETA --caso caso.uos --encaja si --soy dentista \
        --escribe-caso caso.uos

Para ir marcando lo que se ha mirado, región a región, y guardarlo:

    uv run python scripts/control_cbct.py CARPETA --marcar --soy dentista --json control.json

La próxima vez, con el mismo `--json` y las mismas imágenes, las marcas siguen ahí.
`--escribe-caso` las guarda también dentro de una versión nueva del caso.

Termina con 0 si la serie se puede usar y con 1 si no. Nunca dice si hay o no hay una lesión.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from collections import defaultdict
from datetime import UTC, datetime
from itertools import count
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
import pydicom

RESUMEN_EN = ("Checks a CBCT series before anyone works with it: whether it is usable, what it "
              "covers and which regions to read.")
RAIZ = Path(__file__).resolve().parent.parent
for _src in sorted(RAIZ.glob("packages/*/src")):
    sys.path.insert(0, str(_src))
sys.path.insert(0, str(RAIZ / "scripts"))

from ingestion_agents.cbct_agent import cortes_de  # noqa: E402
from malla_mejorada import lee_glb  # noqa: E402
from uos import control, read_manifest  # noqa: E402
from uos.auditoria import open_for_rewrite  # noqa: E402
from uos.cobertura import Pieza, cobertura  # noqa: E402
from uos.derivados import SEGMENTACION  # noqa: E402
from uos.lectura import (  # noqa: E402
    ESTADOS,
    REGIONES,
    SIN_MIRAR,
    Lectura,
    hechas,
    junta,
    marca,
)
from uos.manifiesto import Manifest  # noqa: E402
from uos.marcos import resuelve_al_canonico  # noqa: E402
from uos.serie import Revision, revisa  # noqa: E402

FUNCION = {"dentista": "dentist", "radiologo": "radiologist"}
TECLA = {"m": "reviewed", "f": "not_in_field", "v": "not_assessable", "s": SIN_MIRAR}


def carpeta_de_la_serie(raiz: Path) -> Path:
    """Dónde están los cortes. Si hay más de una carpeta con cortes, no elige por nadie."""
    if not raiz.is_dir():
        raise ValueError(f"{raiz} no es una carpeta. Si es un ZIP, descomprímelo antes.")
    if cortes_de(raiz)[0]:
        return raiz
    con_cortes = {d: cortes for d in sorted(raiz.rglob("*"))
                  if d.is_dir() and (cortes := cortes_de(d)[0])}
    if len(con_cortes) > 1:
        por_serie = defaultdict(list)
        for d, cortes in con_cortes.items():
            for serie in series_de(cortes):
                por_serie[serie].append(d)
        cuales, dice = list(con_cortes), "Hay cortes en varias carpetas. Repite con una de ellas:"
        if partida := next((ds for ds in por_serie.values() if len(ds) > 1), None):
            cuales, dice = partida, ("La misma serie está en varias carpetas. Junta todos sus "
                                     "cortes en una sola, sin duplicar ninguno, y repite con ella:")
        raise ValueError(dice + "".join(
            f"\n   {d} ({len(con_cortes[d])} cortes)" for d in cuales))
    return next(iter(con_cortes), raiz)


def series_de(cortes: list[Path]) -> set[str]:
    """De qué series dicen ser unos cortes."""
    series = set()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for corte in cortes:
            try:
                ds = pydicom.dcmread(corte, stop_before_pixels=True,
                                     specific_tags=["SeriesInstanceUID"])
            except Exception:  # noqa: BLE001 — si no se puede leer, ya lo dirá el control
                continue
            series.add(str(getattr(ds, "SeriesInstanceUID", "") or ""))
    return series - {""}


def dientes_del_caso(
    manifiesto: Manifest, contenido: dict[str, bytes], marco: str, r: Revision,
) -> list[Pieza] | None:
    """Qué dientes del escaneo entran en el campo del CBCT, que está en `marco`.

    `None` si el caso no los trae numerados, o si el escaneo no está encajado.
    """
    al_escaneo = resuelve_al_canonico(manifiesto, marco)
    if r.campo is None or al_escaneo is None or SEGMENTACION not in contenido:
        return None
    al_cbct = np.linalg.inv(np.reshape(al_escaneo, (4, 4)))
    vertices, _ = lee_glb(contenido["scene/scene.glb"])
    return cobertura(r.campo, r.huecos, vertices @ al_cbct[:3, :3].T + al_cbct[:3, 3],
                     np.frombuffer(contenido[SEGMENTACION], dtype="<i2"))


def pregunta(lectura: Lectura, quien: str) -> Lectura:
    """Recorre la lista en la consola. Enter deja la región como estaba, y Ctrl-D, el resto."""
    print("\nm = mirada · f = fuera del campo · v = no se puede valorar · s = sin mirar · "
          "Enter = dejarla como está\n* = la norma pide formación de especialista\n")
    for id_ in REGIONES:
        ahora = ESTADOS[lectura[id_].estado if id_ in lectura else SIN_MIRAR]
        pide = f"{control.en_pantalla(id_)} [{ahora}]: "
        try:
            while (tecla := input(pide).strip().lower()) not in ("", *TECLA):
                print("   m, f, v, s o Enter")
        except EOFError:
            break
        if tecla:
            lectura = marca(lectura, id_, TECLA[tecla], quien, datetime.now(UTC))
    return lectura


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("carpeta", type=Path, help="La carpeta con los cortes en DICOM.")
    ap.add_argument("--caso", type=Path, metavar="CASO.uos",
                    help="El caso con el escaneo encajado en este CBCT.")
    ap.add_argument("--encaja", choices=("si", "no"),
                    help="Has mirado en un visor si el escaneo cae sobre los dientes del CBCT. "
                         "«no» quita lo que se dijera antes. Se guarda en --escribe-caso.")
    ap.add_argument("--json", type=Path, metavar="FICHERO",
                    help="Guarda el resultado y las marcas, y retoma las que ya hubiera.")
    ap.add_argument("--marcar", action="store_true", help="Pregunta región a región.")
    ap.add_argument("--marca", action="append", default=[], metavar="REGIÓN=ESTADO",
                    help=f"Marca una región sin preguntar. Regiones: {', '.join(REGIONES)}. "
                         f"Estados: {', '.join(ESTADOS)}. Se puede repetir.")
    ap.add_argument("--soy", choices=FUNCION, help="Quién marca, por su función. Nunca el nombre.")
    ap.add_argument("--escribe-caso", type=Path, metavar="NUEVO.uos",
                    help="Escribe ahí una versión nueva de --caso con el control dentro. Si ya hay "
                         "una posterior, sigue desde ella. Lo que no sea ese caso no lo pisa.")
    args = ap.parse_args(argv)
    if (args.marcar or args.marca) and not (args.soy and (args.json or args.escribe_caso)):
        ap.error("para marcar hace falta --soy, y --json o --escribe-caso para guardarlo")
    if args.encaja and not (args.soy and args.escribe_caso):
        ap.error("--encaja necesita --soy, y --escribe-caso para guardarlo")
    if args.escribe_caso and not args.caso:
        ap.error("--escribe-caso necesita --caso")

    quien = FUNCION.get(args.soy, "")
    try:
        r = revisa(carpeta_de_la_serie(args.carpeta))
        lectura: Lectura = {}
        no_valen = no_valen_en_el_caso = piezas = pose = None
        if args.json and args.json.is_file():
            previo = json.loads(args.json.read_text("utf-8"))
            if not isinstance(previo, dict) or previo.get("schema") != control.ESQUEMA_INFORME:
                raise ValueError(f"{args.json.name} no lo ha escrito esta orden: no lo piso.")
            if previo["check"]["series_key"] != r.clave:
                raise ValueError(f"{args.json.name} es de otra serie: guarda esta en otro fichero.")
            lectura, no_valen = control.retoma(previo["reading"], r)
        encajes: control.Encajes = {}
        if args.caso:
            mirado = args.caso
            if args.escribe_caso:
                ultima = control.ultima_version(args.caso, args.escribe_caso)
                if ultima != args.caso:
                    print(f"Se sigue desde {ultima.name}, que ya es una versión posterior.\n")
                args.caso = ultima
            manifiesto, contenido = open_for_rewrite(args.caso)
            marco = control.volumen_de(manifiesto, contenido, r).frame
            del_caso, no_valen_en_el_caso = control.lectura_del_caso(contenido, r)
            lectura = junta(del_caso, lectura)
            if args.encaja:
                encajes = control.comprueba_encaje(
                    manifiesto, marco, quien if args.encaja == "si" else None)
                # Se firma lo que se ha mirado, y se ha mirado `--caso`. Si después se volvió a
                # registrar, en la versión posterior el escaneo está en otro sitio.
                if not encajes.keys() <= {
                        control.union_de(g) for g in read_manifest(mirado).registrations}:
                    raise ValueError(
                        f"en {args.caso}, que es posterior, el escaneo está en otro sitio que en "
                        f"{mirado}. Míralo ahí y, si encaja, repite con «--caso {args.caso}».")
            piezas = dientes_del_caso(manifiesto, contenido, marco, r)
            pose = control.pose_de(manifiesto, marco)
        for par in args.marca:
            region, _, estado = par.partition("=")
            lectura = marca(lectura, region, estado, quien, datetime.now(UTC))
        print(control.texto(r, lectura, piezas, pose))
        for aviso in {no_valen, no_valen_en_el_caso} - {None}:
            print(f"⚠ {aviso}")
        if args.marcar:
            lectura = pregunta(lectura, quien)
            print(f"\nHechas {hechas(lectura)} de {len(REGIONES)}.")
        if args.escribe_caso:
            print(f"Caso: {control.adjunta(args.caso, args.escribe_caso, r, lectura, encajes)}")
        if args.json:
            if no_valen:   # lo que marcó una persona no se tira
                aparte = next(p for n in count(1) if not (
                    p := args.json.with_suffix(f".anterior-{n}.json")).exists())
                args.json.replace(aparte)
                print(f"Las marcas de antes quedan en {aparte.name}.")
            args.json.parent.mkdir(parents=True, exist_ok=True)
            args.json.write_text(json.dumps(control.informe(r, lectura, piezas, pose), indent=2,
                                            ensure_ascii=False) + "\n", encoding="utf-8")
            print(f"Guardado: {args.json}")
    except (ValueError, OSError, BadZipFile) as exc:
        print(f"No se puede hacer el control: {exc}", file=sys.stderr)
        return 1
    return 1 if r.sirve == "no" else 0


if __name__ == "__main__":
    sys.exit(main())
