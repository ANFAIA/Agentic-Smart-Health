#!/usr/bin/env python
"""benchmark_color_fotos.py — ¿De qué diente es el color que se toma de cada foto?

    uv run python scripts/benchmark_color_fotos.py CARPETA --salida medida.json

Sobre bocas simuladas, donde se sabe qué diente hay en cada píxel. Qué se mide y qué tiene que
cumplirse está en `docs/research/color-de-las-fotos.md`, escrito antes de ejecutarlo.

`CARPETA/<caso>/` lleva `escaneo-superior.stl`; `verdad.npz`, con el diente de cada vértice (`fdi`);
`fotos/<foto>.jpg` con su `<foto>.fdi.npz`, que dice qué diente se ve en cada píxel (`m`: 0 es encía
y -1, fondo); y lo que sale de numerar ese escaneo con el modelo: `etiquetas.npz` (`modelo`, sin
saber qué piezas faltan, y `lista`, sabiéndolo) y `denticion.json`, el registro de la lista.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps
from scipy.spatial import cKDTree

RESUMEN_EN = (
    "Checks which tooth each photo colour is given to, on simulated mouths where it is known.")

RAIZ = Path(__file__).resolve().parents[1]
for src in sorted(RAIZ.glob("packages/*/src")):
    sys.path.insert(0, str(src))
sys.path.insert(0, str(RAIZ / "scripts"))

from caso_completo import entorno_de_software, piezas_en_duda, revision_de_codigo  # noqa: E402
from gaussian_engine.apariencia import _eje_oclusal  # noqa: E402
from gaussian_engine.tira_foto import ARCO, mira_el_escaneo  # noqa: E402
from gaussian_engine.tono_foto import coronas_de_la_fila, dientes_de_la_foto  # noqa: E402
from ingestion_agents.mesh_agent import read_mesh  # noqa: E402

SEMILLA = 20261231
#: Cuántas veces se ensucian las etiquetas del experto.
VECES = 3
#: Una corona se ve entera si se ve esta parte de lo que se ve la mediana.
ENTERA = 0.6
VUELTAS = {"tal cual": lambda a: a, "en espejo": lambda a: a[:, ::-1],
           "del revés": lambda a: a[::-1, ::-1]}
DE_OTRA = "de otra persona"


def desborda(V: np.ndarray, q: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Las etiquetas como las deja un modelo: cada diente se come algo de encía, y alguno mucha."""
    encia, diente = np.flatnonzero(q == 0), np.flatnonzero(q > 0)
    a_diente, i = cKDTree(V[diente]).query(V[encia])
    a_encia, _ = cKDTree(V[encia]).query(V[diente])
    salida = q.copy()
    for f in np.unique(q[diente]):
        mm = rng.normal(0.3, 0.3) if rng.random() > 0.2 else rng.uniform(0.8, 3.0)
        if mm > 0:
            salida[encia[(q[diente][i] == f) & (a_diente <= mm)]] = f
        else:
            salida[diente[(q[diente] == f) & (a_encia <= -mm)]] = 0
    return salida


def primera(mapa: np.ndarray) -> int:
    """Lo que diría una persona: el primer diente de arriba que se ve entero, por la izquierda."""
    area = {f: int((mapa == f).sum()) for f in ARCO}
    tipica = np.median([a for a in area.values() if a > 300])
    vistos = [f for f, a in area.items() if a >= ENTERA * tipica]
    return min(vistos, key=lambda f: float(np.flatnonzero((mapa == f).any(axis=0)).mean()))


def numeraciones(d: Path, V: np.ndarray, experto: np.ndarray,
                 rng: np.random.Generator) -> dict[str, tuple[np.ndarray, set[int]]]:
    """`nombre → (etiquetas, de qué piezas se guarda el color con su número)`."""
    modelo = np.load(d / "etiquetas.npz")
    lista = json.loads((d / "denticion.json").read_text())
    fuera = {"experto": (experto, None)}
    for vez in range(VECES):
        fuera[f"desbordada {vez + 1}"] = (desborda(V, experto, rng), None)
    fuera["modelo sin lista"] = (modelo["modelo"].astype(np.int64), None)
    fuera["modelo con lista"] = (modelo["lista"].astype(np.int64), lista)
    salida = {}
    for nombre, (q, bloque) in fuera.items():
        codigos = {int(c) for c in np.unique(q) if c > 0}
        # Los números del experto están comprobados. Los del modelo, solo si los confirma la lista.
        duda = piezas_en_duda(sorted(codigos), bloque) if nombre.startswith("modelo") else set()
        salida[nombre] = (q, codigos - duda)
    return salida


def dientes_de(q: np.ndarray, experto: np.ndarray) -> dict[int, list[int]]:
    """Encima de qué dientes de verdad está cada pieza de `q`: su sitio, tenga el número que tenga.

    Pueden ser dos: el modelo a veces los junta. Lo que se mete en el de al lado no cuenta.
    """
    salida = {}
    for n in np.unique(q[q > 0]):
        suyos = experto[(q == n) & (experto > 0)]
        cuales, cuantos = np.unique(suyos, return_counts=True)
        salida[int(n)] = [int(c) for c in cuales[cuantos >= 0.2 * max(len(suyos), 1)]]
    return salida


def mide_caso(d: Path, otra: Path) -> list[dict[str, Any]]:
    """Una fila por lectura: `(foto, vuelta, numeración)`. Las de `otra` persona, tal cual."""
    malla = read_mesh(d / "escaneo-superior.stl")
    V = np.asarray(malla["positions"], np.float64)
    experto = np.load(d / "verdad.npz")["fdi"].astype(np.int64)
    rng = np.random.default_rng([SEMILLA, int(d.name)])
    escaneos = [(nombre, mira_el_escaneo(V, malla["faces"], q, _eje_oclusal(V, q)),
                 dientes_de(q, experto), seguras)
                for nombre, (q, seguras) in numeraciones(d, V, experto, rng).items()]
    hueco = any(x not in experto and any(y // 10 == x // 10 and y % 10 > x % 10
                                         for y in np.unique(experto)) for x in ARCO)
    fotos = [(foto, vuelta) for foto in sorted((d / "fotos").glob("*.jpg")) for vuelta in VUELTAS]
    fotos += [(foto, DE_OTRA) for foto in sorted((otra / "fotos").glob("*.jpg"))]
    filas = []
    for foto, vuelta in fotos:
        gira = VUELTAS.get(vuelta, VUELTAS["tal cual"])
        derecho = np.load(foto.with_suffix(".fdi.npz"))["m"].astype(int)
        imagen = np.asarray(ImageOps.exif_transpose(Image.open(foto)).convert("RGB"))
        mapa = gira(derecho)
        with tempfile.NamedTemporaryFile(suffix=".png") as t:
            Image.fromarray(gira(imagen)).save(t.name)
            _, dientes, costura = dientes_de_la_foto(Path(t.name))
        for numeracion, vistas, sitio, seguras in escaneos:
            tira = coronas_de_la_fila(dientes, costura, vistas)
            filas.append({
                "case": d.name, "gap": hueco, "photo": foto.stem, "turn": vuelta,
                "labels": numeracion.rstrip("0123 "), "declared": primera(derecho),
                "accepts": [] if tira is None else tira.primeras,
                "error_mm": None if tira is None else round(tira.error_mm, 3),
                "crowns": [] if tira is None else [
                    {"fdi": n, "saved": n in seguras,
                     "own_pixels": round(float(np.isin(mapa[m], sitio[n]).mean()), 3),
                     "number_pixels": round(float((mapa[m] == n).mean()), 3)}
                    for n, m in tira.coronas]})
    return filas


def resume(filas: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Una línea por condición: lecturas, cuántas dan color, y las coronas pintadas y guardadas.

    `declared` es lo que dice la persona. «Lo que sea» es el peor caso: que diga justo el diente con
    el que esa lectura se da por buena.
    """
    grupos: dict[tuple[str, ...], list[list[dict[str, Any]]]] = defaultdict(list)
    for f in filas:
        foto = "de frente" if "frente" in f["photo"] else "de lado"
        for dice, vale in (("la primera entera", f["declared"] in f["accepts"]),
                           ("lo que sea", True)):
            grupos[f["turn"], f["labels"], dice, foto,
                   "con hueco" if f["gap"] else "completa"].append(f["crowns"] if vale else [])
    salida = []
    for clave, suyas in sorted(grupos.items()):
        coronas = [c for f in suyas for c in f]
        guardadas = [c for c in coronas if c["saved"]]
        salida.append(dict(zip(("turn", "labels", "declared", "photo", "mouth"), clave,
                               strict=True)) | {
            "readings": len(suyas), "with_colour": sum(bool(f) for f in suyas),
            "painted": len(coronas), "painted_wrong": sum(c["own_pixels"] < 0.5 for c in coronas),
            "saved": len(guardadas),
            "saved_wrong": sum(c["number_pixels"] < 0.5 for c in guardadas),
            "lowest_own_pixels": min((c["own_pixels"] for c in coronas), default=None)})
    return salida


def criterios(lineas: list[dict[str, Any]]) -> dict[str, Any]:
    def suma(clave: str, **como: Any) -> int:
        return sum(x[clave] for x in lineas if all(
            x[k] in v if isinstance(v, tuple) else x[k] == v for k, v in como.items()))

    tal_cual = {"turn": "tal cual", "declared": "lo que sea"}
    pintadas, guardadas = suma("painted_wrong", **tal_cual), suma("saved_wrong", **tal_cual)
    no_deben = {"turn": ("en espejo", "del revés", DE_OTRA), "declared": "lo que sea"}
    color = suma("with_colour", **no_deben)
    de_lado = {"turn": "tal cual", "labels": "experto", "declared": "la primera entera",
               "photo": "de lado"}
    leidas, total = suma("with_colour", **de_lado), suma("readings", **de_lado)
    return {"C1_painted_on_the_wrong_tooth": {
                "value": pintadas, "of": suma("painted", **tal_cual), "limit": 0,
                "pass": pintadas == 0},
            "C1_saved_with_the_wrong_number": {
                "value": guardadas, "of": suma("saved", **tal_cual), "limit": 0,
                "pass": guardadas == 0},
            "C2_wrong_photos_with_colour": {
                "value": color, "of": suma("readings", **no_deben), "limit": 0, "pass": color == 0},
            "C3_side_photos_with_colour": {
                "value": leidas, "of": total, "pass": leidas >= total / 2}}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("carpeta", type=Path)
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--procesos", type=int, default=1)
    ap.add_argument("--arbol-sucio", action="store_true",
                    help="Dejar que se ejecute con cambios sin confirmar. Solo para el diseño.")
    args = ap.parse_args()
    codigo = revision_de_codigo()
    if codigo["git_dirty"] and not args.arbol_sucio:
        raise SystemExit("⚠ hay código sin confirmar: la medida se ejecuta desde un commit limpio.")
    if args.salida.exists():
        raise SystemExit(f"⚠ {args.salida} ya existe. La medida se ejecuta una sola vez.")
    casos = sorted(x for x in args.carpeta.iterdir() if x.is_dir())
    with ProcessPoolExecutor(args.procesos) as varios:
        filas = [f for suyas in varios.map(mide_caso, casos, casos[1:] + casos[:1]) for f in suyas]
    lineas = resume(filas)
    fallos = criterios(lineas)
    args.salida.write_text(json.dumps(
        {"argv": sys.argv, "code": codigo, "environment": entorno_de_software(),
         "criteria": fallos, "summary": lineas, "readings": filas},
        ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("\n| Foto | Números del escaneo | La persona dice | Vista | Boca | Lecturas | "
          "Con color | Pintadas | Mal | Guardadas | Mal | Parte propia mínima |\n"
          "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for x in lineas:
        print("| " + " | ".join(str(v) for v in x.values()) + " |")
    print()
    for nombre, c in fallos.items():
        print(("CUMPLE   " if c["pass"] else "NO CUMPLE"), nombre, c)
    return 0


if __name__ == "__main__":
    sys.exit(main())
