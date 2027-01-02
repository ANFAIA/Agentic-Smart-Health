#!/usr/bin/env python
"""Banco de la numeración con huecos: ¿numera mejor si se le dice qué piezas faltan?

    ~/.venvs/dental-gpu/bin/python scripts/benchmark_huecos.py predice --parte diseno --trozo 0/3
    uv run python scripts/benchmark_huecos.py evalua --parte diseno

**Qué responde.** Si dar al pipeline la lista de piezas del paciente (`core_schemas.Denticion`)
hace que los dientes de un cuadrante con hueco lleven su número, sin estropear los que ya
estaban bien, y si el aviso salta cuando tiene que saltar. Ver
`docs/research/numeracion-con-huecos.md`.

**Los datos.** Las 159 arcadas abiertas y numeradas de Poseidon3D (`fetch_poseidon3d.py`),
partidas en dos ANTES de ejecutar ningún modelo sobre ellas:

- `diseno`, un tercio: para elegir el método y sus constantes. Lo que salga ahí no es prueba.
- `medida`, el resto: se ejecuta **una sola vez**, desde el commit que fija el método, con los
  criterios C1-C4 de abajo. ⚠️ **Ya se gastó** el 2026-12-28, desde `8a2c244`: cumple los cuatro.

**Se mide lo que se ejecuta.** La inferencia es `segmentar_fdi.segmenta_con_referencias`, con la
configuración por defecto: marco por el borde abierto, 18 referencias, voto entre 3, filtro de
terceros molares y las cinco limpiezas de `caso_completo.py`. Con la lista numera
`analysis_agents.colocacion.coloca`, sin volver a ejecutar el modelo. La lista es la del
experto, o sea, perfecta y completa, terceros molares incluidos. Una lista real puede tener
errores.

⚠️ **Un diente inventado no cuenta en C1.** Lleva un número ausente y la lista lo quita: esa
mejora sale por definición. Lo que se mide es si cada diente PRESENTE lleva su número, o sea, si
al menos la mitad de su área lo lleva.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

RESUMEN_EN = "Scores tooth numbering on scans with missing teeth, with and without a tooth list."
RAIZ = Path(__file__).resolve().parent.parent
for _src in sorted(RAIZ.glob("packages/*/src")):
    sys.path.insert(0, str(_src))

from analysis_agents.colocacion import Colocacion, coloca  # noqa: E402
from analysis_agents.denticion import (  # noqa: E402
    CUADRANTES,
    MEDIO_DIENTE,
    area_normal,
    avisos,
    codigos_de_arcada,
    codigos_prohibidos,
    compara,
    registro,
)
from analysis_agents.identidad import (  # noqa: E402
    areas_de_instancia,
    quita_terceros_molares_pequenos,
)
from analysis_agents.margen_metricas import area_por_vertice  # noqa: E402
from analysis_agents.pose_votada import vota  # noqa: E402
from core_schemas import Denticion  # noqa: E402


def _carga(nombre: str):  # type: ignore[no-untyped-def]
    if nombre in sys.modules:
        return sys.modules[nombre]
    spec = importlib.util.spec_from_file_location(nombre, RAIZ / f"scripts/{nombre}.py")
    assert spec and spec.loader
    modulo = importlib.util.module_from_spec(spec)
    sys.modules[nombre] = modulo
    spec.loader.exec_module(modulo)
    return modulo


fp = _carga("fetch_poseidon3d")

ABIERTAS = fp.NPZ / "abiertas"
SALIDA = RAIZ / "data/processed/benchmark-huecos"
N_REFERENCIAS = 18
PARTES = ("diseno", "medida")
# Lo que sale del modelo: el pipeline de siempre, y solo quitarle los números que faltan.
PREDICHAS = ("libre", "prohibir")
# El método que se juzga, elegido en `diseno`: colocar los dientes de la lista. Los demás solo se
# informan. `lista_sin_8` es el mismo sin decirle qué pasa con los terceros molares.
METODO = "lista"
VARIANTES = (*PREDICHAS, METODO, "lista_sin_8")

# ── Reparto, fijado el 2026-12-27 antes de ejecutar ningún modelo sobre Poseidon3D ──────
FRACCION_DISENO = 1 / 3
HUELLAS = {
    "diseno": "8adac0901bc99f21ff5a692a634174fe388904742cfbe76e618f3e43a36c3cca",   # 53 arcadas
    "medida": "17d1ec39005e33b95a7d404c90fd08971a9b2d9df69494e9d5b029125d40b2bc",   # 106
}

# ── Criterios de aceptación, fijados en el mismo commit que el reparto ──────────────────
#
# Se leen en `medida`, para `METODO`. «Bien» es que cada diente PRESENTE del cuadrante lleve su
# número. Los cambios de §5.4 de la nota (lado, definición de «bien», método y qué avisa) se
# hicieron en `diseno`, antes de tocar `medida`.
#   C1  los cuadrantes con hueco que están bien son más con la lista que sin ella. Prueba de
#       signos exacta, de una cola, con la ARCADA como unidad: los dos cuadrantes de una boca
#       no son independientes.
#   C2  de los cuadrantes que sin la lista estaban bien, de cualquier tipo, pocos se estropean.
#   C3  el aviso salta en los cuadrantes con hueco que sin la lista están mal.
#   C4  el aviso casi no salta en los que sin la lista están bien y sin nada inventado.
# La lista se aplica por defecto solo con C1 y C2; el aviso se queda solo con C3 y C4.
ALFA = 0.05
MAXIMO_ESTROPEADOS = 0.02
MINIMO_AVISO = 0.85
MAXIMO_AVISO_DE_MAS = 0.10


# ── Los datos y su reparto ──────────────────────────────────────────────────────

def tipo_de_cuadrante(posiciones: set[int]) -> str:
    """`gap` si falta una pieza de la 1 a la 7 y hay otra detrás; `complete` si están las 7."""
    if any(p not in posiciones and any(x > p for x in posiciones) for p in range(1, 8)):
        return "gap"
    return "complete" if set(range(1, 8)) <= posiciones else "short"


def cuadrantes_de(codigos: list[int], arcada: str) -> dict[int, set[int]]:
    """`cuadrante → posiciones presentes`. Un cuadrante sin ningún diente no sale."""
    por_cuadrante: dict[int, set[int]] = {}
    for c in codigos:
        por_cuadrante.setdefault(c // 10, set()).add(c % 10)
    return {q: por_cuadrante[q] for q in CUADRANTES[arcada] if q in por_cuadrante}


def arcadas_abiertas() -> list[dict[str, Any]]:
    return arcadas_de_indice(ABIERTAS)


def arcadas_de_indice(carpeta: Path) -> list[dict[str, Any]]:
    """Las arcadas numeradas del índice que deja `fetch_poseidon3d.py`."""
    indice = json.loads((carpeta / "indice.json").read_text())
    if indice["source_sha256"] != fp.SHA256:
        raise SystemExit("⚠ el índice no sale del fichero de Poseidon3D que se fijó.")
    return [f for f in indice["arches"] if f["codes"]]


def nombre(fila: dict[str, Any]) -> str:
    return f"{fila['case']}_{fila['arch']}"


def particion(filas: list[dict[str, Any]]) -> dict[str, list[str]]:
    """`diseno` y `medida`, con la misma proporción de arcadas con hueco y de cada maxilar.

    El orden sale de un sha256 del nombre y no de un generador aleatorio: no depende de la
    versión de ninguna biblioteca y cualquiera lo rehace.
    """
    grupos: dict[tuple[str, bool], list[str]] = defaultdict(list)
    for f in filas:
        hueco = any(tipo_de_cuadrante(p) == "gap"
                    for p in cuadrantes_de(f["codes"], f["arch"]).values())
        grupos[f["arch"], hueco].append(nombre(f))
    partes: dict[str, list[str]] = {p: [] for p in PARTES}
    for grupo in grupos.values():
        orden = sorted(grupo, key=lambda c: hashlib.sha256(f"huecos:{c}".encode()).hexdigest())
        corte = round(FRACCION_DISENO * len(orden))
        partes["diseno"] += orden[:corte]
        partes["medida"] += orden[corte:]
    return {p: sorted(v) for p, v in partes.items()}


def huella(nombres: list[str]) -> str:
    return hashlib.sha256("\n".join(nombres).encode()).hexdigest()


def arcadas_de(parte: str) -> list[str]:
    partes = particion(arcadas_abiertas())
    for p, lista in partes.items():
        if huella(lista) != HUELLAS[p]:
            raise SystemExit(f"⚠ `{p}` no es el reparto que se fijó: {huella(lista)}")
    return partes[parte]


def lista_de(presentes: set[int], arcada: str, con_8: bool = True) -> Denticion:
    """La lista completa del experto: lo que no está presente, está ausente."""
    return Denticion(origen="persona", revisada=True, piezas={
        str(c): "presente" if c in presentes else "ausente" for c in codigos_de_arcada(arcada)
        if con_8 or c % 10 < 8})


def errores_de_lista(caso: str, presentes: set[int]) -> list[tuple[str, int]]:
    """`(error, pieza)`: qué fallos de una lista real se prueban, de uno en uno.

    - `outdated`: da por presente la primera que falta en un hueco. Se extrajo después.
    - `typo`: da por ausente una que está, con otras detrás. Cuál, lo dice un sha256.
    """
    fuera = []
    for q, posiciones in cuadrantes_de(sorted(presentes), caso.split("_")[1]).items():
        delante = [p for p in range(1, 8) if any(x > p for x in posiciones)]
        faltan = [10 * q + p for p in delante if p not in posiciones]
        estan = [10 * q + p for p in delante if p in posiciones]
        if faltan:
            fuera.append(("outdated", faltan[0]))
        if estan:
            fuera.append(("typo", min(estan, key=lambda c: hashlib.sha256(
                f"errata:{caso}:{c}".encode()).hexdigest())))
    return fuera


def lista_equivocada(presentes: set[int], arcada: str) -> set[int]:
    """Las piezas presentes según una lista que confunde el hueco con el diente de detrás.

    Es el error de lista que más se parece al del modelo. En cada cuadrante con hueco, la
    primera que falta se da por presente y la primera presente detrás de ella, por ausente.
    """
    otras = set(presentes)
    for q, posiciones in cuadrantes_de(sorted(presentes), arcada).items():
        if tipo_de_cuadrante(posiciones) != "gap":
            continue
        falta = next(p for p in range(1, 8)
                     if p not in posiciones and any(x > p for x in posiciones))
        detras = min(x for x in posiciones if x > falta)
        otras = (otras - {10 * q + detras}) | {10 * q + falta}
    return otras


# ── Predicción (GPU) ────────────────────────────────────────────────────────────

def _commit_limpio() -> tuple[str, dict[str, Any]]:
    cc = _carga("caso_completo")
    codigo = cc.revision_de_codigo()
    if codigo["git_head"] is None or codigo["git_dirty"]:
        raise SystemExit("⚠ hay código sin confirmar: esto se ejecuta desde un commit limpio.")
    return codigo["git_head"], {"schema": "ash-run-record/1.0", "argv": list(sys.argv),
                                "code": codigo, "environment": cc.entorno_de_software()}


def resultado_de_medida() -> Path | None:
    """El cerrojo: el primer resultado escrito sobre `medida`."""
    hechos = sorted(SALIDA.glob("medida-*.json"))
    return hechos[0] if hechos else None


def predice(args: argparse.Namespace) -> int:
    import torch
    from analysis_agents.orientacion import marco_orientado

    if args.guarda_logp and args.parte != "diseno":
        raise SystemExit("--guarda-logp es solo para `diseno`.")
    head, registro = _commit_limpio()
    carpeta = SALIDA / args.parte / head[:12]
    if args.parte == "medida":
        otras = [d.name for d in (SALIDA / "medida").glob("*") if d.name != head[:12]]
        if otras or resultado_de_medida():
            raise SystemExit(f"⚠ `medida` ya se empezó desde {otras or resultado_de_medida()}. "
                             "Se ejecuta una sola vez y desde un solo commit.")
    seg = _carga("segmentar_fdi")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = seg.CHECKPOINT_C3  # con el que se midió todo esto
    modelo, codigos, n_clases, meta = seg.carga_modelo(checkpoint, dev)
    sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    print(f"modelo {meta['name']} · sha256 {sha[:12]} · {dev} · commit {head[:12]}", flush=True)
    marcos = {a: {r.stem: seg.marco_de_referencia(r)
                  for r in seg.referencias_de_entrenamiento(N_REFERENCIAS, a)}
              for a in CUADRANTES}
    i, n = (int(x) for x in args.trozo.split("/"))
    suyas = arcadas_de(args.parte)[i::n]
    if args.limite:
        suyas = suyas[:args.limite]
    carpeta.mkdir(parents=True, exist_ok=True)
    (carpeta / f"run-record-{i}-{n}.json").write_text(json.dumps(
        {**registro, "checkpoint_sha256": sha, "references": list(marcos["upper"])},
        indent=2) + "\n")
    for k, caso in enumerate(suyas, 1):
        destino = carpeta / f"{caso}.npz"
        if destino.is_file():
            continue
        arcada = caso.split("_")[1]
        m = fp.carga(ABIERTAS / f"{caso}.npz")
        V, tri = m["pos"].astype(np.float64), m["tri"].astype(np.int64)
        N = seg.normales_vtk(m["pos"], tri).astype(np.float64)
        centro, R, razon, volteado = marco_orientado(V, tri)
        presentes = {int(c) for c in np.unique(m["labels"]) if c > 0}
        votadas = seg.segmenta_con_referencias(
            modelo, codigos, n_clases, V, N, (centro, R), marcos[arcada], arcada, dev,
            trozo=meta["num_points"],
            listas=(codigos_prohibidos(lista_de(presentes, arcada), arcada),))
        salida: dict[str, Any] = {"razon": np.float32(razon), "volteado": volteado}
        for variante, x in zip(PREDICHAS, votadas, strict=True):
            etiquetas, voto = vota(x.segmentaciones, x.confianzas)
            salida[variante] = etiquetas.astype(np.int16)
            salida[f"voto_{variante}"] = json.dumps(voto)
        if args.guarda_logp:
            # Solo encía y los 16 códigos de la arcada: los demás ya están prohibidos.
            columnas = [codigos.index(c) for c in [0, *codigos_de_arcada(arcada)]]
            libre = votadas[0]
            refs = list(libre.logps)
            np.savez(carpeta / f"{caso}.logp.npz", refs=np.array(refs),
                     codigos=np.array([0, *codigos_de_arcada(arcada)]),
                     logp=np.stack([libre.logps[r][:, columnas] for r in refs]).astype(np.float16),
                     etiquetas=np.stack([libre.segmentaciones[r] for r in refs]).astype(np.int16),
                     confianza=np.array([libre.confianzas[r] for r in refs]))
        temporal = destino.with_suffix(".tmp.npz")
        np.savez_compressed(temporal, **salida)
        temporal.replace(destino)
        print(f"  [{k}/{len(suyas)}] {caso}", flush=True)
    return 0


# ── Evaluación (CPU) ────────────────────────────────────────────────────────────

def bien_numeradas(pred: np.ndarray, experto: np.ndarray, area: np.ndarray) -> set[int]:
    """Las piezas del experto con al menos la mitad de su área etiquetada con su número.

    Se mira desde el diente y no desde la etiqueta. `identidad_de_piezas` llama fantasma a una
    etiqueta con más de la mitad fuera de los dientes, y en estos escaneos la del último molar
    se desborda sobre el reborde: es un problema de margen, no de número.
    """
    bien = set()
    for c in np.unique(experto[experto > 0]):
        suyo = experto == c
        if area[suyo & (pred == c)].sum() >= 0.5 * area[suyo].sum():
            bien.add(int(c))
    return bien


def evalua_arcada(trabajo: tuple[str, Path]) -> dict[str, Any]:
    caso, carpeta = trabajo
    bm = _carga("benchmark_margen")
    arcada = caso.split("_")[1]
    m = fp.carga(ABIERTAS / f"{caso}.npz")
    pos, tri = m["pos"].astype(np.float64), m["tri"].astype(np.int64)
    experto = m["labels"].astype(np.int64)
    area = area_por_vertice(pos, tri)
    presentes = {int(c) for c in np.unique(experto) if c > 0}
    limpias: dict[str, np.ndarray] = {}
    with np.load(carpeta / f"{caso}.npz") as z:
        for v in PREDICHAS:
            e, _ = quita_terceros_molares_pequenos(pos, tri, z[v].astype(np.int64))
            limpias[v] = bm.limpieza_actual(pos, e)
        volteado = bool(z["volteado"])
    ve = areas_de_instancia(pos, tri, limpias["libre"])

    def con_lista(piezas: set[int], con_8: bool = True) -> tuple[np.ndarray, Colocacion, set[int]]:
        """Las etiquetas que siguen esa lista, qué se hizo y en qué cuadrantes avisa."""
        lista = lista_de(piezas, arcada, con_8)
        c = coloca(pos, tri, limpias["libre"], lista, arcada)
        bloque = registro(lista, arcada, ve, compara(ve, lista, arcada), aplicada=True,
                          colocacion=c.como_dict(limpias["libre"]))
        return bm.limpieza_actual(pos, c.etiquetas), c, set(avisos(bloque))

    limpias[METODO], colocada, avisan = con_lista(presentes)
    limpias["lista_sin_8"] = con_lista(presentes, con_8=False)[0]
    con_error = con_lista(lista_equivocada(presentes, arcada))[2]
    areas = {v: areas_de_instancia(pos, tri, limpias[v]) for v in VARIANTES}
    bien = {v: bien_numeradas(limpias[v], experto, area) for v in VARIANTES}
    errores: dict[int, dict[str, Any]] = defaultdict(dict)
    for error, pieza in errores_de_lista(caso, presentes):
        etiquetas, _, avisa = con_lista(presentes ^ {pieza})
        q = pieza // 10
        otros = {c for c in presentes if c // 10 == q and c != pieza}
        errores[q][error] = {
            "tooth": pieza, "right_without_list": otros <= bien["libre"],
            "right": otros <= bien_numeradas(etiquetas, experto, area), "alert": q in avisa}
    diente, encia = experto > 0, experto == 0
    fila: dict[str, Any] = {
        "case": caso, "jaw": arcada, "flipped": volteado, "quadrants": [],
        "placement": colocada.como_dict(limpias["libre"]),
        "tooth_as_gum": {v: float(area[diente & (limpias[v] == 0)].sum() / area[diente].sum())
                         for v in VARIANTES},
        "gum_as_tooth": {v: float(area[encia & (limpias[v] > 0)].sum() / area[encia].sum())
                         for v in VARIANTES}}
    for q, posiciones in cuadrantes_de(sorted(presentes), arcada).items():
        suyos = sorted(10 * q + p for p in posiciones)
        inventados = {v: [c for c in range(10 * q + 1, 10 * q + 8) if c not in presentes
                          and areas[v].get(c, 0.0) >= MEDIO_DIENTE * area_normal(c)]
                      for v in VARIANTES}
        fila["quadrants"].append({
            "quadrant": q, "kind": tipo_de_cuadrante(posiciones), "teeth": suyos,
            "correct": {v: sorted(bien[v] & set(suyos)) for v in VARIANTES},
            "invented": inventados, "alert": q in avisan, "alert_wrong_list": q in con_error,
            "list_errors": errores[q]})
    return fila


def p_signos(diferencias: list[int]) -> float:
    """P(una suma tan alta o más) si ganar o perder en cada arcada fuera a cara o cruz.

    Exacta: la distribución de la suma con los signos al azar, por convolución.
    """
    dist = {0: 1.0}
    for d in (abs(int(x)) for x in diferencias if x):
        nueva: dict[int, float] = defaultdict(float)
        for s, p in dist.items():
            nueva[s + d] += p / 2
            nueva[s - d] += p / 2
        dist = nueva
    total = sum(int(x) for x in diferencias)
    return float(min(1.0, sum(p for s, p in dist.items() if s >= total)))


def criterios(filas: list[dict[str, Any]], variante: str) -> dict[str, Any]:
    """C1-C4 de `variante` frente a `libre`."""
    def ok(c: dict[str, Any], v: str) -> bool:
        return c["correct"][v] == c["teeth"]

    todos = [c for f in filas for c in f["quadrants"]]
    huecos = [c for c in todos if c["kind"] == "gap"]
    diferencias = [d for d in (sum(ok(c, variante) - ok(c, "libre") for c in f["quadrants"]
                                   if c["kind"] == "gap") for f in filas)]
    p = p_signos(diferencias)
    bien = [c for c in todos if ok(c, "libre")]
    rotos = [c for c in bien if not ok(c, variante)]
    malos = [c for c in huecos if not ok(c, "libre")]
    limpios = [c for c in bien if not c["invented"]["libre"]]
    avisados, de_mas = sum(c["alert"] for c in malos), sum(c["alert"] for c in limpios)
    k: dict[str, Any] = {
        "C1_gap_quadrants": {
            "before": sum(ok(c, "libre") for c in huecos),
            "after": sum(ok(c, variante) for c in huecos), "quadrants": len(huecos),
            "arches_up": sum(d > 0 for d in diferencias),
            "arches_down": sum(d < 0 for d in diferencias), "p": p, "pass": p < ALFA},
        "C2_broken": {"broken": len(rotos), "right_before": len(bien),
                      "pass": len(rotos) <= MAXIMO_ESTROPEADOS * len(bien)},
        "C3_alert_when_wrong": {"alerted": avisados, "wrong": len(malos),
                                "pass": avisados >= MINIMO_AVISO * len(malos)},
        "C4_alert_when_right": {"alerted": de_mas, "right": len(limpios),
                                "pass": de_mas <= MAXIMO_AVISO_DE_MAS * len(limpios)},
    }
    k["list_applied"] = k["C1_gap_quadrants"]["pass"] and k["C2_broken"]["pass"]
    k["alert_kept"] = k["C3_alert_when_wrong"]["pass"] and k["C4_alert_when_right"]["pass"]
    return k


def resumen(filas: list[dict[str, Any]]) -> dict[str, Any]:
    """Lo que se informa sin criterio, por tipo de cuadrante y variante."""
    fuera: dict[str, Any] = {}
    for tipo in ("gap", "short", "complete"):
        suyos = [c for f in filas for c in f["quadrants"] if c["kind"] == tipo]
        fuera[tipo] = {"quadrants": len(suyos), "teeth": sum(len(c["teeth"]) for c in suyos),
                       "alerts": sum(c["alert"] for c in suyos)}
        for v in VARIANTES:
            mal = [c for c in suyos if c["correct"][v] != c["teeth"]]
            fuera[tipo][v] = {
                "right": len(suyos) - len(mal),
                "teeth_right": sum(len(c["correct"][v]) for c in suyos),
                "invented": sum(len(c["invented"][v]) for c in suyos),
                "wrong_and_silent": sum(not c["alert"] for c in mal)}
    huecos = [c for f in filas for c in f["quadrants"] if c["kind"] == "gap"]
    fuera["wrong_list"] = {"quadrants": len(huecos),
                           "alerted": sum(c["alert_wrong_list"] for c in huecos)}
    for error in ("outdated", "typo"):
        x = [c["list_errors"][error] for f in filas for c in f["quadrants"]
             if error in c["list_errors"]]
        fuera[f"{error}_list"] = {
            "quadrants": len(x), "right_without_list": sum(e["right_without_list"] for e in x),
            "right": sum(e["right"] for e in x), "alerted": sum(e["alert"] for e in x),
            "broken": sum(e["right_without_list"] and not e["right"] for e in x),
            "broken_and_silent": sum(e["right_without_list"] and not e["right"]
                                     and not e["alert"] for e in x)}
    fuera["area_share"] = {v: {k: float(np.mean([f[k][v] for f in filas]))
                               for k in ("tooth_as_gum", "gum_as_tooth")} for v in VARIANTES}
    return fuera


def informe_md(r: dict[str, Any]) -> str:
    si = lambda b: "cumple" if b else "**no cumple**"  # noqa: E731
    lineas = [f"# Numeración con huecos · `{r['part']}` · commit `{r['commit'][:12]}`", "",
              f"{r['arches']} arcadas de Poseidon3D. «Bien» es que cada diente presente del "
              "cuadrante lleve su número.", "",
              "| Cuadrantes | Cuántos | " + " | ".join(f"Bien, {v}" for v in VARIANTES)
              + " | Dientes bien | Avisos |",
              "|---|---:|" + "---:|" * len(VARIANTES) + "---|---:|"]
    s = r["summary"]
    for tipo, titulo in (("gap", "Con hueco"), ("short", "Cortos"), ("complete", "Completos")):
        x = s[tipo]
        lineas.append(f"| {titulo} | {x['quadrants']} | "
                      + " | ".join(str(x[v]["right"]) for v in VARIANTES) + " | "
                      + " → ".join(str(x[v]["teeth_right"]) for v in VARIANTES)
                      + f" de {x['teeth']} | {x['alerts']} |")
    for v, k in r["criteria"].items():
        c1, c2, c3, c4 = (k[x] for x in ("C1_gap_quadrants", "C2_broken", "C3_alert_when_wrong",
                                         "C4_alert_when_right"))
        lineas += ["", f"## `{v}` frente a `libre`"
                   + (": el método que se juzga" if v == METODO else ": solo se informa"), "",
                   "| Criterio | Medido | |", "|---|---|---|",
                   f"| C1 · con hueco, bien | {c1['before']} → {c1['after']} de "
                   f"{c1['quadrants']}; {c1['arches_up']} arcadas suben y {c1['arches_down']} "
                   f"bajan, p = {c1['p']:.4f} | {si(c1['pass'])} |",
                   f"| C2 · se estropean | {c2['broken']} de {c2['right_before']} | "
                   f"{si(c2['pass'])} |",
                   f"| C3 · avisa si está mal | {c3['alerted']} de {c3['wrong']} | "
                   f"{si(c3['pass'])} |",
                   f"| C4 · avisa si está bien | {c4['alerted']} de {c4['right']} | "
                   f"{si(c4['pass'])} |"]
    w, tipos = s["wrong_list"], ("gap", "short", "complete")
    lineas += ["", "Sin criterio:", "",
               "- Cuadrantes que acaban mal y sin aviso: " + ", ".join(
                   f"{v} {sum(s[t][v]['wrong_and_silent'] for t in tipos)}" for v in VARIANTES)
               + f", de {sum(s[t]['quadrants'] for t in tipos)}.",
               f"- Con la lista equivocada, el aviso salta en {w['alerted']} de "
               f"{w['quadrants']}.",
               *(f"- Lista {titulo}: los demás dientes del cuadrante, bien en "
                 f"{x['right_without_list']} → {x['right']} de {x['quadrants']}. Estropea "
                 f"{x['broken']}, {x['broken_and_silent']} sin avisar. Avisa en {x['alerted']}."
                 for titulo, x in (("desfasada, da por presente el que falta", s["outdated_list"]),
                                   ("con errata, da por ausente uno que está", s["typo_list"]))),
               "- Diente que queda como encía: " + ", ".join(
                   f"{v} {s['area_share'][v]['tooth_as_gum']:.1%}" for v in VARIANTES)
               + ". Encía que queda como diente: " + ", ".join(
                   f"{v} {s['area_share'][v]['gum_as_tooth']:.1%}" for v in VARIANTES) + ".", ""]
    return "\n".join(lineas)


def evalua(args: argparse.Namespace) -> int:
    casos = arcadas_de(args.parte)
    carpetas = sorted(d for d in (SALIDA / args.parte).glob("*") if d.is_dir()
                      and (args.commit is None or d.name.startswith(args.commit[:12])))
    if len(carpetas) != 1:
        raise SystemExit(f"⚠ hace falta una carpeta de predicciones, hay {len(carpetas)}: "
                         "elige con --commit.")
    carpeta = carpetas[0]
    faltan = [c for c in casos if not (carpeta / f"{c}.npz").is_file()]
    if faltan:
        raise SystemExit(f"⚠ faltan {len(faltan)} predicciones de {len(casos)}.")
    if args.parte == "medida" and resultado_de_medida():
        raise SystemExit(f"⚠ `medida` ya se evaluó ({resultado_de_medida()}). Es una vez.")
    head, registro = _commit_limpio()
    if args.parte == "medida" and head[:12] != carpeta.name:
        raise SystemExit("⚠ `medida` se evalúa desde el mismo commit que la predijo.")
    with ProcessPoolExecutor(args.trabajos) as ex:
        filas = list(ex.map(evalua_arcada, [(c, carpeta) for c in casos]))
    r = {"part": args.parte, "commit": head, "predictions": carpeta.name, "arches": len(filas),
         "criteria": {v: criterios(filas, v) for v in VARIANTES if v != "libre"},
         "summary": resumen(filas), "run_record": registro, "per_arch": filas,
         "scope": "Poseidon3D only, expert tooth list; not the project's clinical cases"}
    destino = SALIDA / f"{args.parte}-{carpeta.name}.json"
    destino.write_text(json.dumps(r, indent=1) + "\n")
    destino.with_suffix(".md").write_text(informe_md(r))
    print(informe_md(r))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ordenes = ap.add_subparsers(dest="orden", required=True)
    p = ordenes.add_parser("predice", help="Segmenta las arcadas de una parte (GPU).")
    p.add_argument("--parte", choices=PARTES, required=True)
    p.add_argument("--trozo", default="0/1", metavar="i/n",
                   help="Reparte en n procesos: la agregación es de un núcleo.")
    p.add_argument("--guarda-logp", action="store_true",
                   help="Guarda las log-probabilidades por referencia, para probar métodos sin "
                        "volver a ejecutar el modelo. Solo en `diseno`.")
    p.add_argument("--limite", type=int, default=None)
    p.set_defaults(func=predice)
    e = ordenes.add_parser("evalua", help="Puntúa las predicciones (CPU).")
    e.add_argument("--parte", choices=PARTES, required=True)
    e.add_argument("--commit", default=None, help="Carpeta de predicciones, si hay varias.")
    e.add_argument("--trabajos", type=int, default=8)
    e.set_defaults(func=evalua)
    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
