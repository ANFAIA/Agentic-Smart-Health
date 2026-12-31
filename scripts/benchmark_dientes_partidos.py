#!/usr/bin/env python
"""¿Cuántas coronas del escaneo llevan dos números, antes y después de `separa_piezas`?

    uv run python scripts/benchmark_dientes_partidos.py diseno
    uv run python scripts/benchmark_dientes_partidos.py medida
    uv run python scripts/benchmark_dientes_partidos.py repaso

**Los datos.** Las arcadas de Poseidon3D con el número que les puso el modelo sin ayuda, tal como
las dejó guardadas `benchmark_huecos.py`, y la etiqueta del experto. Encima van el filtro de
terceros molares y las cinco limpiezas de `caso_completo.py`. No hace falta tarjeta gráfica.

- `diseno`: 61 arcadas, con las que se eligieron el método y sus umbrales. No prueba nada.
- `medida`: las otras 98. Se miraron **una sola vez**, desde un commit limpio, con los criterios
  P1-P4 de abajo. Se habían usado para medir la numeración con huecos, y nunca para esto. La primera
  versión no pasó P3.
- `repaso`: las mismas 98 con una versión corregida, una vez por commit. Ya se habían visto, así que
  no confirma nada; por eso lleva un criterio más, P5.

Ver `docs/research/dientes-partidos.md`.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
for _src in sorted(RAIZ.glob("packages/*/src")):
    sys.path.insert(0, str(_src))
sys.path.insert(0, str(RAIZ / "scripts"))

import benchmark_huecos as bh  # noqa: E402
from analysis_agents.identidad import quita_terceros_molares_pequenos  # noqa: E402
from analysis_agents.margen_metricas import area_por_vertice  # noqa: E402
from analysis_agents.separacion import separa_piezas  # noqa: E402
from benchmark_margen import limpieza_actual  # noqa: E402

RESUMEN_EN = "Counts scanned crowns split between two tooth numbers, before and after separation."

PREDICHAS = {"diseno": "dfe43a9ae1ab", "medida": "8a2c244dc7a9"}  # las carpetas de `bh.SALIDA`
SALIDA = RAIZ / "data/processed/benchmark-dientes-partidos"
# De las 106 de medida, las que llevan los pacientes simulados de diseño: con ellas se eligió.
VISTAS = (
    "000047_lower", "000061_lower", "000067_upper", "000080_lower",
    "000087_lower", "000101_lower", "000128_upper", "000139_upper",
)
PARTIDA = 0.10      # una corona está partida si más de esta parte de su área lleva otro número

# ── Criterios, fijados antes de mirar `medida` ──────────────────────────────────────────
#   P1  las coronas partidas quedan en la mitad o menos.
#   P2  como mucho un 0,5 % de las coronas pierde más de 5 puntos del área que lleva su número.
#   P3  no baja el recuento de coronas cuyo número principal es el del experto.
#   P4  no sube el recuento de dientes que comparten número principal con otro.
MITAD = 0.5
PIERDE = 0.05
MAXIMO_QUE_PIERDEN = 0.005
#   P5  (solo `repaso`) como mucho ese mismo 0,5 % pierde el número que tenía bien puesto. P3 da el
#       saldo, y con él doce que se pierden y nueve que se ganan parecen solo tres.


def arcadas(parte: str) -> list[tuple[str, str]]:
    """`(carpeta, arcada)` de cada parte."""
    d, m = ([(p, c) for c in bh.arcadas_de(p)] for p in ("diseno", "medida"))
    vistas = [x for x in m if x[1] in VISTAS]
    return d + vistas if parte == "diseno" else [x for x in m if x[1] not in VISTAS]


def pierden_numero(filas: list[dict[str, Any]]) -> list[tuple[str, int, int]]:
    """Las coronas que llevaban su número y ya no: `(arcada, diente, el que llevan ahora)`."""
    return [(x["arch"], q, x["after"][q]["main"]) for x in filas for q, r in x["before"].items()
            if r["main"] == q and x["after"][q]["main"] != q]


def reparto(etq: np.ndarray, experto: np.ndarray, area: np.ndarray) -> dict[int, dict[str, Any]]:
    """Por diente del experto: su número principal, el segundo, la parte que lleva el principal y la
    que lleva otro."""
    salida = {}
    for q in np.unique(experto[experto > 0]).tolist():
        suyo = experto == q
        por = np.bincount(etq[suyo], weights=area[suyo], minlength=100)
        total = por.sum()
        por[0] = 0.0
        principal = int(por.argmax()) if por.any() else 0
        otros = por.sum() - por[principal]
        propio, por[principal] = float(por[principal] / total), 0.0
        salida[int(q)] = {"main": principal, "second": int(por.argmax()) if por.any() else 0,
                          "own": propio, "other": float(otros / total)}
    return salida


def una(caso: tuple[str, str]) -> dict[str, Any]:
    parte, nombre = caso
    m = bh.fp.carga(bh.ABIERTAS / f"{nombre}.npz")
    pos, tri = m["pos"].astype(np.float64), m["tri"].astype(np.int64)
    with np.load(bh.SALIDA / parte / PREDICHAS[parte] / f"{nombre}.npz") as z:
        cruda = z["libre"].astype(np.int64)
    antes = limpieza_actual(pos, quita_terceros_molares_pequenos(pos, tri, cruda)[0])
    ahora, parejas = separa_piezas(pos, tri, antes)
    experto, area = m["labels"].astype(np.int64), area_por_vertice(pos, tri)
    return {"arch": nombre, "before": reparto(antes, experto, area),
            "after": reparto(ahora, experto, area), "pairs": parejas}


def resume(filas: list[dict[str, Any]]) -> dict[str, Any]:
    """Las cifras de la tabla y los criterios."""
    def suma(cuando: str, f: Any) -> int:
        return sum(int(f(q, r)) for x in filas for q, r in x[cuando].items())

    def comparten(cuando: str) -> int:
        numeros = [[r["main"] for r in x[cuando].values() if r["main"]] for x in filas]
        return sum(len(n) - len(set(n)) for n in numeros)

    coronas = suma("before", lambda q, r: True)
    pierden = [(x["arch"], q, round(x["after"][q]["own"] - r["own"], 3))
               for x in filas for q, r in x["before"].items()
               if x["after"][q]["own"] < r["own"] - PIERDE]
    partidas = {c: suma(c, lambda q, r: r["other"] > PARTIDA) for c in ("before", "after")}
    bien = {c: suma(c, lambda q, r: r["main"] == q) for c in ("before", "after")}
    juntas = {c: comparten(c) for c in ("before", "after")}
    # De las coronas que siguen partidas, cuáles señala un aviso: el que nombra sus dos números. Que
    # en la arcada haya un aviso de otra pareja no cuenta.
    siguen = [[sorted((r["main"], r["second"])) in [p["pair"] for p in x["pairs"] if p["review"]]
               for r in x["after"].values() if r["other"] > PARTIDA] for x in filas]
    siguen = [avisos for avisos in siguen if avisos]
    return {
        "arches": len(filas), "crowns": coronas, "split": partidas,
        "arches_with_split": {c: sum(any(r["other"] > PARTIDA for r in x[c].values())
                                     for x in filas) for c in ("before", "after")},
        "well_numbered": bien, "sharing_a_number": juntas, "losing": pierden,
        "losing_their_number": pierden_numero(filas),
        "split_and_flagged": sum(map(sum, siguen)), "arches_still_split": len(siguen),
        "of_those_flagged": sum(map(all, siguen)),
        "arches_flagged": sum(any(p["review"] for p in x["pairs"]) for x in filas),
        "criteria": {
            "P1": partidas["after"] <= MITAD * partidas["before"],
            "P2": len(pierden) <= MAXIMO_QUE_PIERDEN * coronas,
            "P3": bien["after"] >= bien["before"],
            "P4": juntas["after"] <= juntas["before"],
            "P5": len(pierden_numero(filas)) <= MAXIMO_QUE_PIERDEN * coronas,
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("parte", choices=("diseno", "medida", "repaso"))
    ap.add_argument("--procesos", type=int, default=4)
    args = ap.parse_args()
    registro: dict[str, Any] = {}
    if args.parte != "diseno":
        registro = bh._commit_limpio()[1]
        cual = "" if args.parte == "medida" else registro["code"]["git_head"][:12]
        if hechos := sorted(SALIDA.glob(f"{args.parte}-{cual}*.json")):
            raise SystemExit(f"⚠ `{args.parte}` ya se hizo: {hechos[0].name}. Es una sola vez.")
    with ProcessPoolExecutor(args.procesos) as ex:
        filas = list(ex.map(una, arcadas(args.parte)))
    r = resume(filas)
    print(json.dumps({k: v for k, v in r.items()}, indent=2, ensure_ascii=False))
    SALIDA.mkdir(parents=True, exist_ok=True)
    commit = registro.get("code", {}).get("git_head", "sin-commit")[:12]
    (SALIDA / f"{args.parte}-{commit}.json").write_text(
        json.dumps({"run": registro, "summary": r, "arches": filas}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
