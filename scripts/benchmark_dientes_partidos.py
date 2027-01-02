#!/usr/bin/env python
"""¿Cuántas coronas del escaneo llevan dos números, antes y después de `separa_piezas`?

    uv run python scripts/benchmark_dientes_partidos.py diseno
    uv run python scripts/benchmark_dientes_partidos.py medida
    uv run python scripts/benchmark_dientes_partidos.py repaso
    uv run python scripts/benchmark_dientes_partidos.py aviso-diseno
    uv run python scripts/benchmark_dientes_partidos.py aviso --modelo c3

**Los datos.** Las arcadas de Poseidon3D con el número que les puso el modelo sin ayuda, tal como
las dejó guardadas `benchmark_huecos.py`, y la etiqueta del experto. Encima van el filtro de
terceros molares y las cinco limpiezas de `caso_completo.py`. No hace falta tarjeta gráfica.

- `diseno`: 61 arcadas, con las que se eligieron el método y sus umbrales. No prueba nada.
- `medida`: las otras 98. Se miraron **una sola vez**, desde un commit limpio, con los criterios
  P1-P4 de abajo. Se habían usado para medir la numeración con huecos, y nunca para esto. La primera
  versión no pasó P3.
- `repaso`: las mismas 98 con una versión corregida, una vez por commit. Ya se habían visto, así que
  no confirma nada; por eso lleva un criterio más, P5.

**El aviso de las que siguen partidas** (`separacion.desiguales`) se mide aparte, con V1-V3:

- `aviso-diseno`: las 159 arcadas de arriba, con las que se eligió su umbral.
- `aviso`: las 201 arcadas de IOSLandmarks-1k del examen del modelo abierto, con los números que
  les puso allí cada modelo. Una sola vez, desde un commit limpio. Nadie las ha mirado para esto.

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
from analysis_agents.separacion import desiguales, separa_piezas  # noqa: E402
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

# ── Criterios del aviso, fijados antes de mirar `aviso` ─────────────────────────────────
#   V1  de las coronas que siguen partidas, un aviso nombra los dos números de 4 de cada 5 o más.
#   V2  de las arcadas en las que solo avisa `desiguales`, 3 de cada 4 o más tienen algo mal.
#   V3  de las arcadas sin nada mal, `desiguales` avisa en 1 de cada 10 como mucho.
SENALADAS = 0.80
ACIERTAN = 0.75
EN_BALDE = 0.10
# Un número está sobre la encía si el experto marca ahí encía en más de esta parte, y abarca dos
# dientes si el segundo se lleva de él más de `PARTIDA`.
SOBRE_ENCIA = 0.85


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


# ── El aviso de las que siguen partidas ─────────────────────────────────────────────────

def que_esta_mal(etq: np.ndarray, experto: np.ndarray, area: np.ndarray) -> dict[str, Any]:
    """Lo que hay mal en una arcada ya separada, según el experto.

    `split` son las coronas partidas, con sus dos números. `wrong` dice si además hay alguna sin
    número o con el de otra, un número sobre la encía o uno que abarca dos dientes.
    """
    por = reparto(etq, experto, area)
    partidas = [[q, *sorted((r["main"], r["second"]))] for q, r in por.items()
                if r["other"] > PARTIDA]
    mal = bool(partidas) or any(r["main"] != q for q, r in por.items())
    for n in np.unique(etq[etq > 0]):
        suyos = experto[etq == n]
        dientes = np.sort(np.unique(suyos[suyos > 0], return_counts=True)[1])[::-1]
        mal |= bool((suyos == 0).mean() > SOBRE_ENCIA)
        mal |= bool(len(dientes) > 1 and dientes[1] > PARTIDA * dientes.sum())
    return {"split": partidas, "wrong": mal}


def avisos_de(pos: np.ndarray, etq: np.ndarray, parejas: list[dict[str, Any]]
              ) -> dict[str, list[list[int]]]:
    """Las parejas que nombra cada aviso: los que ya había (`old`) y el del ancho (`new`)."""
    return {"old": [sorted(p["pair"]) for p in parejas if p["review"]],
            "new": [sorted(p) for p in desiguales(pos, etq)]}


def una_con_aviso(caso: tuple[str, str]) -> dict[str, Any]:
    """Una arcada de Poseidon3D (`parte`, `arcada`) o del examen (`modelo`, `arcada`)."""
    de, nombre = caso
    if de in PREDICHAS:
        m = bh.fp.carga(bh.ABIERTAS / f"{nombre}.npz")
        pos, tri = m["pos"].astype(np.float64), m["tri"].astype(np.int64)
        experto = m["labels"].astype(np.int64)
        with np.load(bh.SALIDA / de / PREDICHAS[de] / f"{nombre}.npz") as z:
            cruda = z["libre"].astype(np.int64)
        limpias = limpieza_actual(pos, quita_terceros_molares_pequenos(pos, tri, cruda)[0])
    else:
        import benchmark_modelo_abierto as bma

        pos, tri, marcado = bma.malla_de("examen", nombre)
        assert marcado is not None
        experto = marcado
        limpias = bma._limpias(pos, tri, bma.cruda_de(de, "examen", nombre),
                               bma.tallas_de(de, "examen"))
    etq, parejas = separa_piezas(pos, tri, limpias)
    return {"arch": nombre, **que_esta_mal(etq, experto, area_por_vertice(pos, tri)),
            **avisos_de(pos, etq, parejas)}


def resume_aviso(filas: list[dict[str, Any]]) -> dict[str, Any]:
    """V1-V3, y lo mismo sin el aviso nuevo."""
    partidas = [(x, p[1:]) for x in filas for p in x["split"]]
    antes = sum(p in x["old"] for x, p in partidas)
    ahora = sum(p in x["old"] + x["new"] for x, p in partidas)
    solas = [x for x in filas if x["new"] and not x["old"]]
    bien = [x for x in filas if not x["wrong"]]
    aciertan = sum(x["wrong"] for x in solas)
    en_balde = sum(bool(x["new"]) for x in bien)
    return {
        "arches": len(filas), "arches_wrong": len(filas) - len(bien), "split": len(partidas),
        "named_before": antes, "named_now": ahora,
        "arches_flagged": {"old": sum(bool(x["old"]) for x in filas),
                           "new": sum(bool(x["new"]) for x in filas),
                           "either": sum(bool(x["old"] or x["new"]) for x in filas)},
        "flagged_and_wrong": {k: sum(bool(x[k]) and x["wrong"] for x in filas)
                              for k in ("old", "new")},
        "only_new": len(solas), "only_new_and_wrong": aciertan,
        "fine": len(bien), "fine_flagged": {k: sum(bool(x[k]) for x in bien)
                                            for k in ("old", "new")},
        "criteria": {"V1": ahora >= SENALADAS * len(partidas),
                     "V2": aciertan >= ACIERTAN * len(solas),
                     "V3": en_balde <= EN_BALDE * len(bien)},
    }


def mide_aviso(args: argparse.Namespace) -> int:
    """`aviso-diseno`, o `aviso` con los números que puso un modelo en su examen."""
    registro: dict[str, Any] = {}
    if args.parte == "aviso":
        import benchmark_modelo_abierto as bma

        registro = bh._commit_limpio()[1]
        casos = [(args.modelo, c) for c in bma.casos_de("examen")]
    else:
        casos = arcadas("diseno") + arcadas("medida")
    salida = SALIDA / f"{args.parte}{f'-{args.modelo}' if args.parte == 'aviso' else ''}.json"
    if args.parte == "aviso" and salida.exists():
        raise SystemExit(f"⚠ esto ya se midió: {salida.name}. Es una sola vez.")
    with ProcessPoolExecutor(args.procesos) as ex:
        filas = list(ex.map(una_con_aviso, casos))
    r = resume_aviso(filas)
    print(json.dumps(r, indent=2, ensure_ascii=False))
    SALIDA.mkdir(parents=True, exist_ok=True)
    salida.write_text(json.dumps({"run": registro, "summary": r, "arches": filas}, indent=1) + "\n")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("parte", choices=("diseno", "medida", "repaso", "aviso-diseno", "aviso"))
    ap.add_argument("--procesos", type=int, default=4)
    ap.add_argument("--modelo", default="c3", help="(solo `aviso`) de quién son los números")
    args = ap.parse_args()
    if args.parte.startswith("aviso"):
        return mide_aviso(args)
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
