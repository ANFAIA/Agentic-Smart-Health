#!/usr/bin/env python
"""benchmark_informes.py — ¿Lee bien un modelo local los informes escritos en prosa?

    uv run python scripts/benchmark_informes.py muestra diseno          # reparte y copia los textos
    uv run python scripts/benchmark_informes.py acuerdo diseno          # junta dos anotaciones
    uv run python scripts/benchmark_informes.py lee diseno --modelo M   # lecturas crudas
    uv run python scripts/benchmark_informes.py puntua diseno --modelo M

Los informes son de Bite2Text: ortodoncistas describiendo un escaneo o unas fotos, en italiano. El
corpus sintético de `report_corpus.py` es español y corto, y lo escribimos nosotros; esto es prosa
que nadie escribió pensando en el programa.

**Reparto.** Por paciente y por su huella, así que no depende del orden: uno de cada cinco es de
`diseno` y los demás de `prueba`. De cada paciente se toma un solo informe. La muestra se compone
a propósito: informes que nombran una pieza junto a una ausencia, una restauración, una caries o
un aparato; informes que nombran piezas por otra cosa (donde lo correcto es callar); e informes que
no nombran ninguna.

**La verdad** está en `verdad-<parte>.json`, fuera del repositorio: los textos son CC BY-NC-SA. Por
informe, `afirmado`, `dudoso` y `no_puntua`, listas de `[pieza, hallazgo]`. Lo que el informe duda y
el lector da por hecho cuenta como falso. La guía de anotación está en
`docs/research/informes-en-prosa-local.md`.

`--idioma es` usa los mismos informes traducidos al español: lo que dicen de cada pieza no cambia.

`frases-diseno` y `frases-prueba` son otra cosa: informes cortos en español, escritos aquí, cada uno
con algo en lo que es fácil equivocarse. Están en `fixtures/informes/`, con su respuesta.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "packages/ingestion-agents/src"))

from ingestion_agents import lector_local  # noqa: E402
from ingestion_agents.report_agent import _CAMPOS_ENTEROS, _limite  # noqa: E402

RESUMEN_EN = "Scores a local language model reading free-text dental reports, tooth by tooth."

BITE2TEXT = Path.home() / "anfaia/Bite2Text"
SALIDA = RAIZ / "data/processed/benchmark-informes"
PARTES = {"diseno": (40, 14, 6), "prueba": (110, 35, 15)}
"""Informes por grupo: con hallazgos, con piezas nombradas por otra cosa, y sin piezas."""
FRASES = RAIZ / "fixtures/informes"
SEMILLA = 20261228

_PIEZA = re.compile(r"(?<![\d.,/])[1-8]\.?[1-8](?![\d.,]*\s*(?:mm|°|%)|\d)")
_TEMA = re.compile(
    r"mancan|assen|agenes|estratt|non (?:è|sono) present|ricostruz|otturaz|restaur|protes|intars"
    r"|overlay|conservativ|carie|carios|attach|bracket|splint|contenz|botton", re.IGNORECASE)


def parte_de(caso: str) -> str:
    huella = int(hashlib.sha256(f"informes:{caso}".encode()).hexdigest(), 16)
    return "diseno" if huella % 5 == 0 else "prueba"


def grupo_de(texto: str) -> int:
    frases = [f for f in re.split(r"(?<=[.;\n])\s+", texto) if _PIEZA.search(f)]
    if not frases:
        return 2
    return 0 if any(_TEMA.search(f) for f in frases) else 1


def muestra(parte: str) -> list[dict[str, str]]:
    """Los informes de una parte: uno por paciente, con la composición de `PARTES`."""
    azar = random.Random(SEMILLA)
    grupos: list[list[dict[str, str]]] = [[], [], []]
    casos = sorted(d.name for d in BITE2TEXT.iterdir() if d.is_dir() and parte_de(d.name) == parte)
    azar.shuffle(casos)
    for caso in casos:
        rutas = sorted((BITE2TEXT / caso).glob("reports_*_it/*.txt"))
        if not rutas:
            continue
        ruta = azar.choice(rutas)
        texto = ruta.read_text(encoding="utf-8", errors="replace").strip()
        grupos[grupo_de(texto)].append({
            "id": f"{caso}-{ruta.stem}", "tipo": ruta.parent.name[8:-3],
            "grupo": str(grupo_de(texto)), "texto": texto})
    elegidos = [fila for g, n in zip(grupos, PARTES[parte], strict=True) for fila in g[:n]]
    azar.shuffle(elegidos)
    return elegidos


def carga(nombre: str) -> Any:
    return json.loads((SALIDA / f"{nombre}.json").read_text(encoding="utf-8"))


ETIQUETAS = ("afirmado", "dudoso", "no_puntua")


def textos_y_verdad(parte: str, idioma: str = "") -> tuple[list[dict[str, str]], dict[str, Any]]:
    if parte.startswith("frases-"):
        filas = json.loads((FRASES / f"{parte}.json").read_text(encoding="utf-8"))
        return filas, {f["id"]: {e: [v.split() for v in f.get(e, [])] for e in ETIQUETAS}
                       for f in filas}
    ruta = SALIDA / f"verdad-{parte}.json"
    return carga(f"textos-{parte}{idioma}"), (
        json.loads(ruta.read_text(encoding="utf-8")) if ruta.exists() else {})


def _por_valor(anotacion: dict[str, Any]) -> dict[tuple[str, str], str]:
    return {(str(p), h): e for e in ETIQUETAS for p, h in anotacion.get(e, [])}


def acuerdo(parte: str) -> int:
    """Junta las dos anotaciones a ciegas. Lo que no coincide lo decide `arbitraje-<parte>`."""
    a, b = carga(f"anotacion-{parte}-a"), carga(f"anotacion-{parte}-b")
    ruta = SALIDA / f"arbitraje-{parte}.json"
    arbitraje = json.loads(ruta.read_text(encoding="utf-8")) if ruta.exists() else {}
    verdad: dict[str, dict[str, list[list[str]]]] = {}
    iguales = distintos = 0
    pendientes = []
    for fila in carga(f"textos-{parte}"):
        de_a, de_b = _por_valor(a[fila["id"]]), _por_valor(b[fila["id"]])
        final = {}
        for v in sorted(set(de_a) | set(de_b)):
            if de_a.get(v) == de_b.get(v):
                iguales += 1
                final[v] = de_a[v]
                continue
            distintos += 1
            decidido = arbitraje.get(fila["id"], {}).get(" ".join(v))
            if decidido is None:
                pendientes.append({"id": fila["id"], "valor": " ".join(v), "texto": fila["texto"],
                                   "a": de_a.get(v, "nada"), "b": de_b.get(v, "nada")})
            elif decidido != "nada":
                final[v] = decidido
        verdad[fila["id"]] = {e: [list(v) for v, x in final.items() if x == e] for e in ETIQUETAS}
    print(f"{iguales} valores iguales y {distintos} distintos "
          f"({iguales / max(iguales + distintos, 1):.1%} de acuerdo)")
    if pendientes:
        ruta = SALIDA / f"pendientes-{parte}.json"
        ruta.write_text(json.dumps(pendientes, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{len(pendientes)} por decidir en {ruta}")
        return 1
    ruta = SALIDA / f"verdad-{parte}.json"
    ruta.write_text(json.dumps(verdad, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{ruta}\nsha256 {hashlib.sha256(ruta.read_bytes()).hexdigest()}")
    return 0


def _nombre(modelo: str) -> str:
    return re.sub(r"[^\w.-]+", "_", modelo)


def lee(parte: str, modelo: str, idioma: str) -> Path:
    """Lecturas crudas del modelo, guardadas según llegan para poder seguir tras un corte."""
    destino = SALIDA / f"lecturas-{parte}{idioma}-{_nombre(modelo)}.json"
    hechas = json.loads(destino.read_text(encoding="utf-8")) if destino.exists() else {}
    textos = textos_y_verdad(parte, idioma)[0]
    for i, fila in enumerate(textos):
        if fila["id"] in hechas:
            continue
        t0 = time.time()
        try:
            lectura: dict[str, Any] = lector_local.lee(fila["texto"], modelo)
        except (RuntimeError, ValueError, KeyError) as exc:
            lectura = {"error": f"{type(exc).__name__}: {exc}"}
        hechas[fila["id"]] = {"lectura": lectura, "segundos": round(time.time() - t0, 2)}
        destino.write_text(json.dumps(hechas, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"\r{i + 1}/{len(textos)}", end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)
    return destino


def pares(clinicos: dict[str, dict[str, Any]]) -> set[tuple[str, str]]:
    return {(p, h.value) for p, c in clinicos.items() for h in c.get("hallazgos", ())}


def cuentas(textos: list[dict[str, str]], verdad: dict[str, Any], lecturas: dict[str, Any],
            barrera: bool = True) -> list[Counter[str]]:
    """Por informe: aciertos, falsos, dudosos dados por hechos, perdidos y rechazos."""
    limites = {c: _limite(c) for c in _CAMPOS_ENTEROS}
    fuera = []
    for fila in textos:
        v, lectura = verdad[fila["id"]], lecturas[fila["id"]]["lectura"]
        afirmado, dudoso, no_puntua = (
            {(str(p), h) for p, h in v.get(k, [])} for k in ETIQUETAS)
        if barrera:
            _, clinicos, rechazos, _ = lector_local.valida_lectura(fila["texto"], lectura, limites)
            leido = pares(clinicos)
        else:
            rechazos = []
            leido = {(str(p), str(h.get("hallazgo"))) for h in lectura.get("hallazgos", [])
                     if h.get("certeza") == "afirmado" for p in h.get("piezas", [])}
        leido -= no_puntua
        fuera.append(Counter(
            informes=1, afirmados=len(afirmado), dudosos=len(dudoso), leidos=len(leido),
            aciertos=len(leido & afirmado), dudoso_como_hecho=len(leido & dudoso),
            inventados=len(leido - afirmado - dudoso), perdidos=len(afirmado - leido),
            rechazos=len(rechazos), errores="error" in lectura,
            vacios=not afirmado, vacios_con_algo=bool(not afirmado and leido)))
    return fuera


def intervalo(filas: list[Counter[str]], num: str, den: str, n: int = 4000) -> tuple[float, float]:
    """El 95 % por remuestreo de informes: los valores de un mismo informe no son independientes."""
    a = np.array([[f[num], f[den]] for f in filas], dtype=float)
    i = np.random.default_rng(SEMILLA).integers(0, len(a), (n, len(a)))
    s = a[i].sum(1)
    r = s[:, 0] / np.maximum(s[:, 1], 1)
    return float(np.quantile(r, 0.025)), float(np.quantile(r, 0.975))


def puntua(parte: str, modelo: str, idioma: str, detalle: bool) -> int:
    textos, verdad = textos_y_verdad(parte, idioma)
    lecturas = carga(f"lecturas-{parte}{idioma}-{_nombre(modelo)}")
    for barrera in (False, True):
        filas = cuentas(textos, verdad, lecturas, barrera)
        t = sum(filas, Counter())
        print(f"\n{modelo} · {parte}{idioma} · {'con' if barrera else 'sin'} barrera")
        for nombre, total in (("precisión", "leidos"), ("cobertura", "afirmados")):
            bajo, alto = intervalo(filas, "aciertos", total)
            print(f"  {nombre} {t['aciertos'] / max(t[total], 1):6.1%} [{bajo:.1%}, {alto:.1%}]"
                  f"   {t['aciertos']}/{t[total]}")
        print(f"  inventados {t['inventados']} · dudosos dados por hechos {t['dudoso_como_hecho']}"
              f" de {t['dudosos']} · informes sin nada que leer donde lee algo"
              f" {t['vacios_con_algo']}/{t['vacios']} · rechazos {t['rechazos']}"
              f" · errores {t['errores']}")
    seg = sorted(v["segundos"] for v in lecturas.values())
    print(f"  segundos por informe: mediana {seg[len(seg) // 2]:.1f}, máximo {seg[-1]:.1f}")
    if detalle:
        limites = {c: _limite(c) for c in _CAMPOS_ENTEROS}
        for fila in textos:
            v = verdad[fila["id"]]
            _, clinicos, rechazos, _ = lector_local.valida_lectura(
                fila["texto"], lecturas[fila["id"]]["lectura"], limites)
            afirmado = {(str(p), h) for p, h in v.get("afirmado", [])}
            leido = pares(clinicos) - {(str(p), h) for p, h in v.get("no_puntua", [])}
            if leido != afirmado:
                print(f"\n[{fila['id']}] {fila['texto'][:900]}")
                print("  sobra :", sorted(leido - afirmado))
                print("  falta :", sorted(afirmado - leido))
                print("  rechazos:", [f"{r.que} → {r.motivo}" for r in rechazos][:8])
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("orden", choices=("muestra", "acuerdo", "lee", "puntua"))
    ap.add_argument("parte", choices=(*PARTES, *(f"frases-{p}" for p in PARTES)))
    ap.add_argument("--modelo", default="")
    ap.add_argument("--idioma", choices=("it", "es"), default="it")
    ap.add_argument("--detalle", action="store_true", help="Los informes donde no acierta todo.")
    args = ap.parse_args()
    SALIDA.mkdir(parents=True, exist_ok=True)
    if args.orden in ("muestra", "acuerdo") and args.parte not in PARTES:
        ap.error("eso solo vale para los informes de Bite2Text")
    if args.orden == "muestra":
        filas = muestra(args.parte)
        ruta = SALIDA / f"textos-{args.parte}.json"
        ruta.write_text(json.dumps(filas, ensure_ascii=False, indent=1), encoding="utf-8")
        grupos = Counter(f["grupo"] for f in filas)
        print(f"{len(filas)} informes {dict(sorted(grupos.items()))} en {ruta}")
        print("sha256", hashlib.sha256(ruta.read_bytes()).hexdigest())
        return 0
    if args.orden == "acuerdo":
        return acuerdo(args.parte)
    if not args.modelo:
        ap.error("hace falta --modelo")
    idioma = "" if args.idioma == "it" else f"-{args.idioma}"
    if args.orden == "lee":
        print(lee(args.parte, args.modelo, idioma))
        return 0
    return puntua(args.parte, args.modelo, idioma, args.detalle)


if __name__ == "__main__":
    raise SystemExit(main())
