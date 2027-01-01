#!/usr/bin/env python
"""benchmark_informes.py — ¿Lee bien un modelo local los informes escritos en prosa?

    uv run python scripts/benchmark_informes.py muestra cbct-diseno     # reparte y copia los textos
    uv run python scripts/benchmark_informes.py acuerdo cbct-prueba     # junta dos anotaciones
    uv run python scripts/benchmark_informes.py lee cbct-diseno frases-diseno --modelo M
    uv run python scripts/benchmark_informes.py repite cbct-diseno       # ¿contesta lo mismo?
    uv run python scripts/benchmark_informes.py puntua cbct-diseno frases-diseno --modelo M

El corpus sintético de `report_corpus.py` es corto y lo escribimos nosotros. Aquí hay prosa que
nadie escribió pensando en el programa, en italiano:

- `escaneos`: Bite2Text, ortodoncistas describiendo un escaneo o unas fotos.
- `cbct`: CBCT-Report, el informe de un CBCT. Los pacientes con un solo informe.
- `frases`: informes cortos en español, escritos aquí, cada uno con algo en lo que es fácil
  equivocarse. Están en `fixtures/informes/`, con su respuesta.
- `tablas`: informes de 32 piezas en español, sacados al azar en cinco maquetaciones. Miran que el
  modelo no le ponga a una pieza lo de la de al lado.

**Reparto.** Por paciente y por su huella, así que no depende del orden: uno de cada cinco es de
`diseno` y los demás de `prueba`. De cada paciente se toma un informe. En `escaneos` la muestra se
compone a propósito: informes que nombran una pieza junto a un hallazgo, informes que nombran piezas
por otra cosa (donde lo correcto es callar) e informes que no nombran ninguna.

`prueba2` es la segunda prueba, con textos que no están en las otras dos partes. Sus frases y sus
tablas las hizo quien no conocía el lector, y están en `fixtures/informes/`. `diseno2` son 60 frases
y 351 expresiones más, también de quien no lo conocía, para diseñarlo.

**La verdad** está en `verdad-<conjunto>.json`, fuera del repositorio, como los textos: por
informe, `afirmado`, `dudoso` y `no_puntua`, listas de `[pieza, hallazgo]`. Lo que el informe duda y
el lector da por hecho cuenta como falso. Cómo se anota está en
`docs/research/informes-en-prosa-local.md`.

`--idioma es` usa los mismos informes traducidos al español: lo que dicen de cada pieza no cambia.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import textwrap
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "packages/ingestion-agents/src"))

from ingestion_agents import lector_local  # noqa: E402

RESUMEN_EN = "Scores a local language model reading free-text dental reports, tooth by tooth."

BITE2TEXT = Path.home() / "anfaia/Bite2Text"
CBCT_REPORT = (Path.home() / "anfaia/research_notes/informes-en-prosa-local/muestras/cbct_report"
               / "repo/data/ToothFairy3/reportsTr")
SALIDA = RAIZ / "data/processed/benchmark-informes"
FRASES = RAIZ / "fixtures/informes"
PARTES = {"diseno": (40, 14, 6), "prueba": (110, 35, 15), "prueba2": (110, 35, 15)}
"""Informes de `escaneos` por grupo: con hallazgos, con piezas por otra cosa, y sin piezas."""
CBCT_PRUEBA2 = 136
"""Tantos informes de `cbct` como en `prueba`."""
CONJUNTOS = [f"{fuente}-{parte}" for fuente in ("escaneos", "cbct", "frases", "tablas")
             for parte in PARTES] + ["frases-diseno2", "tablas-diseno2"]
ETIQUETAS = ("afirmado", "dudoso", "no_puntua")
SEMILLA = 20261228

_PIEZA = re.compile(r"(?<![\d.,/])[1-8]\.?[1-8](?![\d.,]*\s*(?:mm|°|%)|\d)")
_TEMA = re.compile(
    r"mancan|assen|agenes|estratt|non (?:è|sono) present|ricostruz|otturaz|restaur|protes|intars"
    r"|overlay|conservativ|carie|carios|attach|bracket|splint|contenz|botton", re.IGNORECASE)


# --------------------------------------------------------------------------- #
# Los textos y su verdad
# --------------------------------------------------------------------------- #
def parte_de(caso: str) -> str:
    huella = int(hashlib.sha256(f"informes:{caso}".encode()).hexdigest(), 16)
    return "diseno" if huella % 5 == 0 else "prueba"


def grupo_de(texto: str) -> int:
    frases = [f for f in re.split(r"(?<=[.;\n])\s+", texto) if _PIEZA.search(f)]
    if not frases:
        return 2
    return 0 if any(_TEMA.search(f) for f in frases) else 1


def _texto(ruta: Path) -> str:
    return ruta.read_text(encoding="utf-8", errors="replace").strip()


def de_escaneos(parte: str) -> list[dict[str, str]]:
    azar = random.Random(SEMILLA)
    grupos: list[list[dict[str, str]]] = [[], [], []]
    casos = sorted(d.name for d in BITE2TEXT.iterdir() if d.is_dir())
    if parte == "prueba2":
        usados = {f["id"].rsplit("-", 1)[0] for p in ("diseno", "prueba") for f in de_escaneos(p)}
        casos = [c for c in casos if c not in usados]
    else:
        casos = [c for c in casos if parte_de(c) == parte]
    azar.shuffle(casos)
    for caso in casos:
        rutas = sorted((BITE2TEXT / caso).glob("reports_*_it/*.txt"))
        if rutas:
            ruta = azar.choice(rutas)
            texto = _texto(ruta)
            grupos[grupo_de(texto)].append({"id": f"{caso}-{ruta.stem}", "texto": texto})
    elegidos = [fila for g, n in zip(grupos, PARTES[parte], strict=True) for fila in g[:n]]
    azar.shuffle(elegidos)
    return elegidos


def de_cbct(parte: str) -> list[dict[str, str]]:
    pacientes: dict[str, list[Path]] = {}
    for ruta in sorted(CBCT_REPORT.glob("*.txt")):
        pacientes.setdefault(ruta.stem.rsplit("_", 1)[0], []).append(ruta)
    if parte == "prueba2":  # los que tienen varios informes, que no entraron en las otras dos
        azar = random.Random(SEMILLA)
        varios = azar.sample([r for r in pacientes.values() if len(r) > 1], CBCT_PRUEBA2)
        return [{"id": r.stem, "texto": _texto(r)} for r in map(azar.choice, varios)]
    return [{"id": p, "texto": _texto(rutas[0])} for p, rutas in pacientes.items()
            if len(rutas) == 1 and parte_de(p) == parte]


TABLAS = {"diseno": range(10), "prueba": range(100, 120)}
DICE = {
    "diseno": {
        "ausente": ["ausente"],
        "caries": ["signos de caries (dentina)", "signos de caries (esmalte, oclusal)", "caries"],
        "restauracion": ["restauración presente", "obturación", "corona"],
        "calculo_pulpar": ["cálculo pulpar", "calcificación pulpar"],
        "perdida_osea_periodontal": ["pérdida de hueso periodontal", "pérdida ósea horizontal"],
        "aparato_ortodoncico": ["aparato de ortodoncia (banda) presente", "bracket"]},
    "prueba": {
        "ausente": ["ausente", "extraído"],
        "caries": ["lesión cariosa (dentina)", "caries recidivante", "caries interproximal"],
        "restauracion": ["empaste de composite", "reconstrucción", "corona metal-cerámica"],
        "calculo_pulpar": ["pulpolito", "calcificación en la cámara pulpar"],
        "perdida_osea_periodontal": ["reabsorción ósea vertical", "pérdida ósea moderada"],
        "aparato_ortodoncico": ["bracket cementado", "tubo adherido"]}}


def _renglon(estilo: int, pieza: str, dicho: list[str], falta: bool) -> list[str]:
    if estilo == 0:
        partes = dicho if falta else ["Diente", "1 raíz", *dicho]
        return [f"Diente {pieza} {', '.join(p.capitalize() for p in partes)}."]
    if estilo == 1:
        return [f"{pieza}: {', '.join(dicho) or 'sin hallazgos'}."]
    if estilo == 2:
        return [f"Pieza {pieza[0]}.{pieza[1]} - {'; '.join(dicho) or 'sana'}."]
    if estilo == 3:
        return [f"Diente {pieza}", *(dicho or ["Sin hallazgos"])]
    if falta or not dicho:
        return [f"El {pieza}, {dicho[0] if falta else 'sin hallazgos'}."]
    return [f"El {pieza} presenta {' y '.join(dicho)}."]


def de_tablas(parte: str) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Un informe por semilla: cada pieza falta, está sana o lleva hallazgos al azar."""
    filas, verdad = [], {}
    for semilla in TABLAS[parte]:
        azar, estilo = random.Random(semilla), semilla % 5
        lineas: list[str] = []
        valores: list[list[str]] = []
        for pieza in (f"{q}{p}" for q in (1, 2, 3, 4) for p in range(1, 9)):
            falta = azar.random() < (0.4 if pieza[1] == "8" else 0.06)
            hallazgos = ["ausente"] if falta else [
                h for h in DICE[parte] if h != "ausente" and azar.random() < 0.18]
            valores += [[pieza, h] for h in hallazgos]
            lineas += _renglon(estilo, pieza, [azar.choice(DICE[parte][h]) for h in hallazgos],
                               falta)
        if estilo == 4:  # en párrafos, con las líneas cortadas como las deja un PDF
            lineas = [x for i in range(0, 32, 8)
                      for x in [*textwrap.wrap(" ".join(lineas[i:i + 8]), 90), ""]]
        filas.append({"id": f"t{semilla}", "texto": "\n".join(lineas)})
        verdad[f"t{semilla}"] = {"afirmado": valores}
    return filas, verdad


def carga(nombre: str) -> Any:
    ruta = SALIDA / f"{nombre}.json"
    return json.loads(ruta.read_text(encoding="utf-8")) if ruta.exists() else {}


def guarda(nombre: str, datos: Any) -> Path:
    SALIDA.mkdir(parents=True, exist_ok=True)
    ruta = SALIDA / f"{nombre}.json"
    a_medias = ruta.with_suffix(".parte")  # si se corta a media escritura, queda lo de antes
    a_medias.write_text(json.dumps(datos, ensure_ascii=False, indent=1), encoding="utf-8")
    return a_medias.replace(ruta)


def textos_y_verdad(conjunto: str, idioma: str) -> tuple[list[dict[str, str]], dict[str, Any]]:
    if (ruta := FRASES / f"{conjunto}.json").exists():
        filas = json.loads(ruta.read_text(encoding="utf-8"))
        return filas, {f["id"]: {e: [v.split() for v in f.get(e, [])] for e in ETIQUETAS}
                       for f in filas}
    if conjunto.startswith("tablas-"):
        return de_tablas(conjunto.removeprefix("tablas-"))
    return carga(f"textos-{conjunto}{idioma}"), carga(f"verdad-{conjunto}")


def acuerdo(conjunto: str) -> int:
    """Junta las dos anotaciones a ciegas.

    Lo que uno de los dos ve discutible, no puntúa. Si uno afirma y el otro duda o calla, lo decide
    `arbitraje-<conjunto>`.
    """
    def por_valor(anotacion: dict[str, Any]) -> dict[tuple[str, str], str]:
        return {(str(p), h): e for e in ETIQUETAS for p, h in anotacion.get(e, [])}

    a, b = carga(f"anotacion-{conjunto}-a"), carga(f"anotacion-{conjunto}-b")
    arbitraje = carga(f"arbitraje-{conjunto}")
    verdad: dict[str, dict[str, list[list[str]]]] = {}
    cruce: Counter[tuple[str, ...]] = Counter()
    pendientes = []
    for fila in carga(f"textos-{conjunto}"):
        de_a, de_b = por_valor(a[fila["id"]]), por_valor(b[fila["id"]])
        final = {}
        for v in sorted(set(de_a) | set(de_b)):
            dicen = tuple(sorted((de_a.get(v, "nada"), de_b.get(v, "nada"))))
            cruce[dicen] += 1
            if dicen[0] == dicen[1] or "no_puntua" in dicen:
                final[v] = "no_puntua" if "no_puntua" in dicen else dicen[0]
                continue
            decidido = arbitraje.get(fila["id"], {}).get(" ".join(v))
            if decidido is None:
                pendientes.append({"id": fila["id"], "valor": " ".join(v), "texto": fila["texto"],
                                   "a": de_a.get(v, "nada"), "b": de_b.get(v, "nada")})
            elif decidido != "nada":
                final[v] = decidido
        verdad[fila["id"]] = {e: [list(v) for v, x in final.items() if x == e] for e in ETIQUETAS}
    print(conjunto, "·", ", ".join(f"{' / '.join(d)} {n}" for d, n in cruce.most_common()))
    if pendientes:
        print(f"{len(pendientes)} por decidir en {guarda(f'pendientes-{conjunto}', pendientes)}")
        return 1
    ruta = guarda(f"verdad-{conjunto}", verdad)
    print(f"{ruta}\nsha256 {hashlib.sha256(ruta.read_bytes()).hexdigest()}")
    return 0


# --------------------------------------------------------------------------- #
# Leer
# --------------------------------------------------------------------------- #
def huella_del_lector(modelo: str) -> str:
    """El modelo, con la huella de sus pesos, y la de lo que se le dice."""
    (bloque,) = lector_local.bloques("Caries en el 16.")
    dicho = json.dumps([[lector_local._mensajes(bloque, forma), lector_local._ficha(bloque, forma)]
                        for forma in lector_local.FORMAS], ensure_ascii=False)
    return f"{lector_local.version(modelo)} {hashlib.sha256(dicho.encode()).hexdigest()[:12]}"


def _nombre(conjunto: str, idioma: str, modelo: str) -> str:
    return f"lecturas-{conjunto}{idioma}-" + re.sub(r"[^\w.-]+", "_", modelo)


def _preguntas(texto: str) -> list[lector_local.Bloque]:
    return [] if lector_local.otra_numeracion(texto) else lector_local.bloques(texto)


def lee(conjunto: str, modelo: str, idioma: str) -> None:
    """Lo que contesta el modelo, sin tocar. Se guarda según llega para seguir tras un corte."""
    nombre, lector = _nombre(conjunto, idioma, modelo), huella_del_lector(modelo)
    hecho = carga(nombre)
    if hecho.get("lector") != lector:  # con otras instrucciones, las lecturas de antes no valen
        hecho = {"lector": lector, "informes": {}}
    textos = textos_y_verdad(conjunto, idioma)[0]
    for i, fila in enumerate(textos, 1):
        if "respuestas" in hecho["informes"].get(fila["id"], {}):
            continue
        t0, preguntas = time.time(), _preguntas(fila["texto"])
        try:
            lectura: dict[str, Any] = {"respuestas": {
                forma: [lector_local.pregunta(b, modelo, forma) for b in preguntas]
                for forma in lector_local.FORMAS}}
            for respuestas in lectura["respuestas"].values():  # lo que no valga es un error suyo
                lector_local.valida(list(zip(preguntas, respuestas, strict=True)))
        except (RuntimeError, ValueError, KeyError) as exc:
            lectura = {"error": f"{type(exc).__name__}: {exc}"}
        hecho["informes"][fila["id"]] = lectura | {"segundos": round(time.time() - t0, 2)}
        guarda(nombre, hecho)
        print(f"\r{conjunto}{idioma} {i}/{len(textos)}", end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)


def repite(conjunto: str, modelo: str, idioma: str) -> None:
    """Vuelve a preguntar en el orden contrario y cuenta las casillas que cambian."""
    lecturas = carga(_nombre(conjunto, idioma, modelo))["informes"]
    total = cambian = 0
    for fila in reversed(textos_y_verdad(conjunto, idioma)[0]):
        for forma, antes in reversed(lecturas[fila["id"]].get("respuestas", {}).items()):
            for bloque, respuestas in zip(_preguntas(fila["texto"]), antes, strict=True):
                ahora = lector_local.pregunta(bloque, modelo, forma)
                total += len(bloque.casillas)
                cambian += sum(set(ahora[c.clave]) != set(respuestas[c.clave])
                               for c in bloque.casillas)
    print(f"{conjunto}{idioma}: al repetir cambian {cambian} de {total} casillas")


# --------------------------------------------------------------------------- #
# Puntuar
# --------------------------------------------------------------------------- #
def compara(texto: str, verdad: dict[str, Any], lectura: dict[str, Any]) -> dict[str, set[Any]]:
    """Los valores de un informe: lo que dice, lo que se lee y lo que sale a revisión."""
    afirmado, dudoso, no_puntua = ({(str(p), h) for p, h in verdad.get(e, [])} for e in ETIQUETAS)
    if "error" in lectura:
        leido, revisar = set(), set()
    else:
        hallazgos, rechazos = lector_local.junta([
            lector_local.valida(list(zip(_preguntas(texto), respuestas, strict=True)))
            for respuestas in lectura["respuestas"].values()])
        leido = {(p, h.value) for p, h in hallazgos} - no_puntua
        revisar = {tuple(r.que.split(": ")) for r in rechazos}
    return {"afirmados": afirmado, "dudosos": dudoso, "leidos": leido,
            "aciertos": leido & afirmado, "dudosos_como_hechos": leido & dudoso,
            "inventados": leido - afirmado - dudoso, "perdidos": afirmado - leido,
            "perdidos_a_revision": (afirmado - leido) & revisar, "avisos": revisar}


def intervalo(filas: list[Counter[str]], num: str, den: str, n: int = 4000) -> tuple[float, float]:
    """El 95 % por remuestreo de informes: los valores de un mismo informe no son independientes."""
    a = np.array([[f[num], f[den]] for f in filas], dtype=float)
    i = np.random.default_rng(SEMILLA).integers(0, len(a), (n, len(a)))
    s = a[i].sum(1)
    r = s[:, 0] / np.maximum(s[:, 1], 1)
    return float(np.quantile(r, 0.025)), float(np.quantile(r, 0.975))


def puntua(conjunto: str, modelo: str, idioma: str, detalle: bool) -> None:
    textos, verdad = textos_y_verdad(conjunto, idioma)
    lecturas = carga(_nombre(conjunto, idioma, modelo))
    casos = [(fila, compara(fila["texto"], verdad[fila["id"]], lecturas["informes"][fila["id"]]))
             for fila in textos]
    filas = [Counter({k: len(v) for k, v in c.items()} | {
        "vacios": not c["afirmados"], "vacios_con_algo": bool(not c["afirmados"] and c["leidos"]),
        "errores": "error" in lecturas["informes"][fila["id"]]}) for fila, c in casos]
    t = sum(filas, Counter())
    print(f"\n{conjunto}{idioma} · {len(textos)} informes · {lecturas['lector']}")
    for nombre, total in (("precisión", "leidos"), ("cobertura", "afirmados")):
        bajo, alto = intervalo(filas, "aciertos", total)
        print(f"  {nombre} {t['aciertos'] / max(t[total], 1):6.1%} [{bajo:.1%}, {alto:.1%}]"
              f"   {t['aciertos']}/{t[total]}")
    print(f"  inventados {t['inventados']} · dudas dadas por hechos {t['dudosos_como_hechos']} de "
          f"{t['dudosos']} · perdidos que salen a revisión {t['perdidos_a_revision']} de "
          f"{t['perdidos']}\n  informes sin nada que leer donde lee algo {t['vacios_con_algo']} de "
          f"{t['vacios']} · avisos para revisar {t['avisos']} · errores {t['errores']}")
    seg = sorted(v["segundos"] for v in lecturas["informes"].values())
    print(f"  segundos por informe: mediana {seg[len(seg) // 2]:.1f}, máximo {seg[-1]:.1f}")
    for fila, c in casos if detalle else ():
        if c["leidos"] != c["afirmados"]:
            print(f"\n  [{fila['id']}] {fila['texto'][:900]}")
            print("    sobra:", sorted(c["leidos"] - c["afirmados"]))
            print("    falta:", sorted(c["perdidos"]))


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("orden", choices=("muestra", "acuerdo", "lee", "repite", "puntua"))
    ap.add_argument("conjuntos", nargs="+", choices=CONJUNTOS)
    ap.add_argument("--modelo", default=lector_local.MODELO)
    ap.add_argument("--idioma", choices=("it", "es"), default="it")
    ap.add_argument("--detalle", action="store_true", help="Los informes donde no acierta todo.")
    args = ap.parse_args()
    for conjunto in args.conjuntos:
        fuente, parte = conjunto.split("-")
        idioma = "-es" if args.idioma == "es" and fuente in ("escaneos", "cbct") else ""
        if args.orden in ("muestra", "acuerdo") and fuente in ("frases", "tablas"):
            ap.error(f"{fuente} ya trae su respuesta")
        if args.orden == "muestra":
            filas = de_escaneos(parte) if fuente == "escaneos" else de_cbct(parte)
            ruta = guarda(f"textos-{conjunto}", filas)
            print(f"{len(filas)} informes en {ruta}\n"
                  f"sha256 {hashlib.sha256(ruta.read_bytes()).hexdigest()}")
        elif args.orden == "acuerdo":
            if acuerdo(conjunto):
                return 1
        elif args.orden == "lee":
            lee(conjunto, args.modelo, idioma)
        elif args.orden == "repite":
            repite(conjunto, args.modelo, idioma)
        else:
            puntua(conjunto, args.modelo, idioma, args.detalle)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
