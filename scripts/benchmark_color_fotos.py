#!/usr/bin/env python
"""benchmark_color_fotos.py — ¿De qué diente es el color que se toma de cada foto?

    uv run --extra vision python scripts/benchmark_color_fotos.py CARPETA --salida medida.json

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
from gaussian_engine.tira_foto import ARCO, lee_tira, mira_el_escaneo  # noqa: E402
from gaussian_engine.tono_foto import tira_de_coronas  # noqa: E402
from ingestion_agents.mesh_agent import read_mesh  # noqa: E402

SEMILLA = 20261231
#: Cuántas veces se ensucian las etiquetas del experto.
VECES = 3
#: Una corona cuenta como primera de la fila si se ve esta parte de lo que se ve la mediana.
PRIMERA = {"entera": 0.6, "la que asoma": 0.15}
VUELTAS = {"tal cual": lambda a: a, "en espejo": lambda a: a[:, ::-1],
           "del revés": lambda a: a[::-1, ::-1]}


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


def primera(mapa: np.ndarray, minimo: float) -> int:
    """Lo que diría una persona: el diente de arriba que se ve más a la izquierda."""
    area = {f: int((mapa == f).sum()) for f in ARCO}
    tipica = np.median([a for a in area.values() if a > 300])
    vistos = [f for f, a in area.items() if a >= minimo * tipica]
    return min(vistos, key=lambda f: float(np.flatnonzero((mapa == f).any(axis=0)).mean()))


def del_otro_lado(fdi: int) -> int:
    return fdi + 10 if fdi // 10 == 1 else fdi - 10


def numeraciones(d: Path, V: np.ndarray, experto: np.ndarray,
                 rng: np.random.Generator) -> dict[str, tuple[np.ndarray, set[int]]]:
    """`nombre → (etiquetas, piezas en duda)`: el experto, y lo que habría en un caso de verdad."""
    ausentes = [str(f) for f in ARCO if f not in experto]
    modelo = np.load(d / "etiquetas.npz")
    lista = json.loads((d / "denticion.json").read_text())

    def codigos(q: np.ndarray) -> list[int]:
        return [int(c) for c in np.unique(q) if c > 0]

    fuera: dict[str, tuple[np.ndarray, set[int]]] = {"experto": (experto, set())}
    for vez in range(VECES):
        fuera[f"desbordada {vez + 1}"] = (desborda(V, experto, rng), set())
    for nombre, q, bloque, faltan in (
            ("modelo e informe", modelo["modelo"], None, ausentes),
            ("modelo y lista", modelo["lista"], lista, []),
            ("modelo a secas", modelo["modelo"], None, [])):
        q = q.astype(np.int64)
        fuera[nombre] = (q, piezas_en_duda(codigos(q), bloque, faltan))
    return fuera


def mide_caso(d: Path) -> list[dict[str, Any]]:
    """Una fila por lectura: `(foto, vuelta, numeración, lo que se dice)`."""
    V = np.asarray(read_mesh(d / "escaneo-superior.stl")["positions"], np.float64)
    experto = np.load(d / "verdad.npz")["fdi"].astype(np.int64)
    rng = np.random.default_rng([SEMILLA, int(d.name)])
    escaneos = {n: (mira_el_escaneo(V, q, _eje_oclusal(V, q)), duda)
                for n, (q, duda) in numeraciones(d, V, experto, rng).items()}
    filas = []
    for foto in sorted((d / "fotos").glob("*.jpg")):
        derecho = np.load(foto.with_suffix(".fdi.npz"))["m"].astype(int)
        imagen = ImageOps.exif_transpose(Image.open(foto)).convert("RGB")
        dicho = {n: primera(derecho, m) for n, m in PRIMERA.items()}
        for vuelta, gira in VUELTAS.items():
            mapa = gira(derecho)
            with tempfile.NamedTemporaryFile(suffix=".png") as t:
                Image.fromarray(gira(np.asarray(imagen))).save(t.name)
                _, formas = tira_de_coronas(Path(t.name))
            dicen = dict(dicho)
            if vuelta == "en espejo":
                dicen |= {f"{n}, por lo que parece": del_otro_lado(primera(mapa, m))
                          for n, m in PRIMERA.items()}
            for numeracion, (vistas, duda) in escaneos.items():
                otros = ({f"otro: {f}": f for f in vistas.piezas if f not in dicho.values()}
                         if vuelta == "tal cual" and numeracion == "experto" else {})
                for quien, f in (dicen | otros).items():
                    tira = lee_tira(formas, vistas, f)
                    coronas = [] if isinstance(tira, str) else [
                        {"fdi": n, "own_pixels": round(float((mapa[m] == n).mean()), 3)}
                        for n, m in tira.coronas if n not in duda]
                    filas.append({"case": d.name, "gap": any(
                        x not in experto and any(y // 10 == x // 10 and y % 10 > x % 10
                                                 for y in np.unique(experto)) for x in ARCO),
                        "photo": foto.stem, "turn": vuelta, "labels": numeracion.rstrip("0123 "),
                        "declared_as": quien.split(":")[0], "declared": f, "crowns": coronas})
    return filas


def resume(filas: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Una línea por condición: lecturas, cuántas dan color, coronas bien y coronas mal."""
    grupos: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for f in filas:
        foto = "de frente" if "frente" in f["photo"] else "de lado"
        grupos[f["turn"], f["labels"], f["declared_as"], foto,
               "con hueco" if f["gap"] else "completa"].append(f)
    salida = []
    for clave, suyas in sorted(grupos.items()):
        coronas = [c for f in suyas for c in f["crowns"]]
        mal = sum(c["own_pixels"] < 0.5 for c in coronas)
        salida.append(dict(zip(("turn", "labels", "declared_as", "photo", "mouth"), clave,
                               strict=True)) | {
            "readings": len(suyas), "with_colour": sum(bool(f["crowns"]) for f in suyas),
            "right": len(coronas) - mal, "wrong": mal})
    return salida


def criterios(lineas: list[dict[str, Any]]) -> dict[str, Any]:
    def suma(clave: str, **como: Any) -> int:
        return sum(x[clave] for x in lineas if all(
            x[k] in v if isinstance(v, tuple) else x[k] == v for k, v in como.items()))

    cuentan = ("experto", "desbordada", "modelo e informe", "modelo y lista")
    c1 = suma("wrong", turn="tal cual", labels=cuentan, declared_as=tuple(PRIMERA))
    c2 = sum(suma("right", turn=t, declared_as=tuple(PRIMERA))
             + suma("wrong", turn=t, declared_as=tuple(PRIMERA)) for t in ("en espejo",
                                                                           "del revés"))
    c3 = suma("wrong", turn="tal cual", declared_as="otro")
    de_lado = {"turn": "tal cual", "labels": "experto", "declared_as": "entera",
               "photo": "de lado"}
    leidas, total = suma("with_colour", **de_lado), suma("readings", **de_lado)
    return {"C1_wrong_crowns": {"value": c1, "limit": 0, "pass": c1 == 0},
            "C2_crowns_from_turned_photos": {"value": c2, "limit": 0, "pass": c2 == 0},
            "C3_wrong_crowns_if_the_person_errs": {"value": c3, "limit": 0, "pass": c3 == 0},
            "C4_side_photos_with_colour": {"value": leidas, "of": total,
                                           "pass": leidas >= total / 2}}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("carpeta", type=Path)
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--arbol-sucio", action="store_true",
                    help="Dejar que se ejecute con cambios sin confirmar. Solo para el diseño.")
    args = ap.parse_args()
    codigo = revision_de_codigo()
    if codigo["git_dirty"] and not args.arbol_sucio:
        raise SystemExit("⚠ hay código sin confirmar: la medida se ejecuta desde un commit limpio.")
    if args.salida.exists():
        raise SystemExit(f"⚠ {args.salida} ya existe. La medida se ejecuta una sola vez.")
    filas = []
    for d in sorted(x for x in args.carpeta.iterdir() if x.is_dir()):
        filas += mide_caso(d)
        print(d.name, flush=True)
    lineas = resume(filas)
    fallos = criterios(lineas)
    args.salida.write_text(json.dumps(
        {"argv": sys.argv, "code": codigo, "environment": entorno_de_software(),
         "criteria": fallos, "summary": lineas, "readings": filas},
        ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("\n| Foto | Números del escaneo | Se dice | Vista | Boca | Lecturas | Con color | "
          "Coronas bien | Mal |\n|---|---|---|---|---|---:|---:|---:|---:|")
    for x in lineas:
        print("| " + " | ".join(str(v) for v in x.values()) + " |")
    print()
    for nombre, c in fallos.items():
        print(("CUMPLE   " if c["pass"] else "NO CUMPLE"), nombre, c)
    return 0


if __name__ == "__main__":
    sys.exit(main())
