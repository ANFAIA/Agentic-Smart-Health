#!/usr/bin/env python
"""¿Sirve este CBCT, qué parte de la boca cubre y qué hay que mirar en él?

    uv run python scripts/control_cbct.py CARPETA

CARPETA es la que tiene los cortes en DICOM, uno por fichero. No se cambia nada en ella.

Para saber además qué dientes caben en el campo, se le da el caso ya montado, con el escaneo de la
boca encajado en ese mismo CBCT:

    uv run python scripts/control_cbct.py CARPETA --caso caso.uos

Para ir marcando lo que se ha mirado, región a región, y guardarlo:

    uv run python scripts/control_cbct.py CARPETA --marcar --soy dentista --json control.json

La próxima vez, con el mismo `--json`, las marcas siguen ahí. `--escribe-caso` las guarda también
dentro de una versión nueva del caso.

Termina con 0 si la serie se puede usar y con 1 si no. Nunca dice si hay o no hay una lesión.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

RESUMEN_EN = ("Checks a CBCT series before anyone works with it: whether it is usable, what it "
              "covers and which regions to read.")
RAIZ = Path(__file__).resolve().parent.parent
for _src in sorted(RAIZ.glob("packages/*/src")):
    sys.path.insert(0, str(_src))
sys.path.insert(0, str(RAIZ / "scripts"))

from ingestion_agents.cbct_agent import cortes_de  # noqa: E402
from malla_mejorada import lee_glb  # noqa: E402
from uos import control  # noqa: E402
from uos.auditoria import open_for_rewrite  # noqa: E402
from uos.cobertura import cobertura  # noqa: E402
from uos.derivados import SEGMENTACION  # noqa: E402
from uos.lectura import (  # noqa: E402
    ESTADOS,
    REGIONES,
    SIN_MIRAR,
    Lectura,
    de_documento,
    marca,
)
from uos.manifiesto import Manifest  # noqa: E402
from uos.marcos import resuelve_al_canonico  # noqa: E402
from uos.serie import revisa  # noqa: E402

FUNCION = {"dentista": "dentist", "radiologo": "radiologist"}
TECLA = {"m": "reviewed", "f": "not_in_field", "v": "not_assessable", "": SIN_MIRAR}


def carpeta_de_la_serie(raiz: Path) -> Path:
    """Dónde están los cortes. Si hay más de una carpeta con cortes, no elige por nadie."""
    if not raiz.is_dir():
        raise ValueError(f"{raiz} no es una carpeta. Si es un ZIP, descomprímelo antes.")
    if cortes_de(raiz)[0]:
        return raiz
    con_cortes = {d: n for d in sorted(raiz.rglob("*"))
                  if d.is_dir() and (n := len(cortes_de(d)[0]))}
    if len(con_cortes) > 1:
        raise ValueError("Hay cortes en varias carpetas. Repite con una de ellas:\n" + "\n".join(
            f"   {d} ({n} cortes)" for d, n in con_cortes.items()))
    return next(iter(con_cortes), raiz)


def dientes_del_caso(
    manifiesto: Manifest, contenido: dict[str, bytes], serie: str | None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Los vértices del escaneo en el marco del CBCT, su número FDI, y qué se sabe del encaje."""
    volumen = control.volumen_de(manifiesto, contenido, serie)
    if SEGMENTACION not in contenido:
        raise ValueError("el caso no trae los dientes del escaneo numerados")
    al_escaneo = resuelve_al_canonico(manifiesto, volumen.frame)
    if al_escaneo is None:
        raise ValueError("el escaneo del caso no está encajado en el CBCT")
    al_cbct = np.linalg.inv(np.reshape(al_escaneo, (4, 4)))
    vertices, _ = lee_glb(contenido["scene/scene.glb"])
    encaje = next(r for r in manifiesto.registrations if r.source_frame == volumen.frame)
    return (vertices @ al_cbct[:3, :3].T + al_cbct[:3, 3],
            np.frombuffer(contenido[SEGMENTACION], dtype="<i2"),
            {"rms_error_mm": encaje.rms_error_mm, "reviewed": bool(encaje.verified_by)})


def pregunta(lectura: Lectura, quien: str, fecha: date) -> Lectura:
    """Recorre la lista en la consola. Enter deja la región como estaba, y Ctrl-D, el resto."""
    print("\nm = mirada · f = fuera del campo · v = no se puede valorar · "
          "Enter = dejarla como está\n")
    for id_, region in REGIONES.items():
        ahora = ESTADOS[lectura[id_].estado if id_ in lectura else SIN_MIRAR]
        try:
            while (tecla := input(f"{region.nombre} [{ahora}]: ").strip().lower()) not in TECLA:
                print("   m, f, v o Enter")
        except EOFError:
            break
        if tecla:
            lectura = marca(lectura, id_, TECLA[tecla], quien, fecha)
    return lectura


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("carpeta", type=Path, help="La carpeta con los cortes en DICOM.")
    ap.add_argument("--caso", type=Path, metavar="CASO.uos",
                    help="El caso con el escaneo encajado en este CBCT.")
    ap.add_argument("--json", type=Path, metavar="FICHERO",
                    help="Guarda el resultado y las marcas, y retoma las que ya hubiera.")
    ap.add_argument("--marcar", action="store_true", help="Pregunta región a región.")
    ap.add_argument("--marca", action="append", default=[], metavar="REGIÓN=ESTADO",
                    help=f"Marca una región sin preguntar. Regiones: {', '.join(REGIONES)}. "
                         f"Estados: {', '.join(ESTADOS)}. Se puede repetir.")
    ap.add_argument("--soy", choices=FUNCION, help="Quién marca, por su función. Nunca el nombre.")
    ap.add_argument("--fecha", type=date.fromisoformat, default=date.today(), metavar="AAAA-MM-DD",
                    help="Cuándo se miró. Por defecto, hoy.")
    ap.add_argument("--escribe-caso", type=Path, metavar="NUEVO.uos",
                    help="Escribe ahí una versión nueva de --caso con el control dentro.")
    args = ap.parse_args(argv)
    if (args.marcar or args.marca) and not (args.soy and (args.json or args.escribe_caso)):
        ap.error("para marcar hace falta --soy, y --json o --escribe-caso para guardarlo")
    if args.escribe_caso and not args.caso:
        ap.error("--escribe-caso necesita --caso")

    try:
        r = revisa(carpeta_de_la_serie(args.carpeta))
        lectura: Lectura = {}
        if args.json and args.json.is_file():
            previo = json.loads(args.json.read_text("utf-8"))
            if previo.get("schema") != control.ESQUEMA_INFORME:
                raise ValueError(f"{args.json.name} no lo ha escrito esta orden: no lo piso.")
            if previo["check"]["series_key"] != r.clave:
                raise ValueError(f"{args.json.name} es de otra serie: guarda esta en otro fichero.")
            lectura = de_documento(previo["reading"])
        piezas = pose = None
        if args.caso:
            caso = open_for_rewrite(args.caso)
            lectura = {**control.lectura_del_caso(caso[1]), **lectura}
            if r.campo:
                vertices, etiquetas, pose = dientes_del_caso(*caso, r.clave)
                if control.encaje_sirve(pose):
                    piezas = cobertura(r.campo, r.huecos, vertices, etiquetas)
        for par in args.marca:
            region, _, estado = par.partition("=")
            if estado not in ESTADOS:
                raise ValueError(f"«{par}»: el estado tiene que ser {', '.join(ESTADOS)}")
            lectura = marca(lectura, region, estado, FUNCION[args.soy], args.fecha)
        print(control.texto(r, lectura, piezas, pose))
        if args.marcar:
            lectura = pregunta(lectura, FUNCION[args.soy], args.fecha)
            print(f"\nHechas {len(lectura)} de {len(REGIONES)}.")
        if args.escribe_caso:
            print(f"Caso: {control.adjunta(args.caso, args.escribe_caso, r, lectura)}")
        if args.json:
            args.json.parent.mkdir(parents=True, exist_ok=True)
            args.json.write_text(json.dumps(control.informe(r, lectura, piezas, pose), indent=2,
                                            ensure_ascii=False) + "\n", encoding="utf-8")
            print(f"Guardado: {args.json}")
    except ValueError as exc:
        print(f"No se puede hacer el control: {exc}", file=sys.stderr)
        return 1
    return 1 if r.sirve == "no" else 0


if __name__ == "__main__":
    sys.exit(main())
