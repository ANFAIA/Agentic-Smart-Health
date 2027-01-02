#!/usr/bin/env python
"""Banco de la mordida: ¿el resalte y el solapamiento medidos dicen lo que escribe un clínico?

    ~/.venvs/dental-gpu/bin/python scripts/benchmark_mordida.py numera --parte nuevos --minutos 20
    uv run python scripts/benchmark_mordida.py evalua --parte nuevos

**Qué responde.** Si `analysis_agents.mordida`, sobre las dos arcadas numeradas con
`segmentar_fdi.py`, coincide con un clínico tanto como dos clínicos entre sí al decir si el
resalte y el solapamiento son reducidos, normales o aumentados. Ver `docs/research/mordida.md`.

**Los datos.** Bite2Text (`docs/research/dataset-bite2text.md`): dos arcadas en mordida y lo que
escribió el clínico al verlas. No se versiona nada de él y sus casos no salen de la máquina.

- `diseno`, los 80 casos que ya se habían mirado: para elegir cómo se mide y los límites. Lo que
  salga ahí no es prueba.
- `medida`, casos cuya mordida nadie había mirado y con un informe de cada uno de los dos clínicos:
  se ejecuta **una sola vez**, desde el commit que fija el método. Fue el 2026-12-31, desde
  `b2972a7`. El resalte cumplió su criterio y el solapamiento no. Ya están gastados.
- `nuevos`, el segundo intento del solapamiento: casos cuya mordida tampoco ha mirado nadie, con el
  informe de un solo clínico. También **una sola vez**. Los límites nuevos salen de los casos
  gastados, con `limites`.

⚠️ **Bite2Text no trae milímetros.** Aquí se compara una palabra con otra. De la exactitud en
milímetros este banco no dice nada.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import random
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from modulefinder import ModuleFinder
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize

RESUMEN_EN = "Scores measured overjet and overbite against the words two clinicians wrote."
RAIZ = Path(__file__).resolve().parent.parent
for _src in sorted(RAIZ.glob("packages/*/src")):
    sys.path.insert(0, str(_src))

from analysis_agents.mordida import (  # noqa: E402
    NIVELES,
    NORMAL_MM,
    Arcada,
    NoMedible,
    mide,
    nivel,
)

BITE2TEXT = Path.home() / "anfaia/Bite2Text"
SALIDA = RAIZ / "data/processed/benchmark-mordida"
PARTES = ("diseno", "medida", "nuevos")
UNA_VEZ = ("medida", "nuevos")
ARCADAS = ("upper", "lower")
N_REFERENCIAS = 18
MEDIDAS = tuple(NORMAL_MM)
# Los dos clínicos que firman casi todos los informes, por el prefijo del fichero.
CLINICOS = DOCE, DIECIOCHO = ("12", "18")
NO_MEDIDO = "sin medida"
# Los pesos con los que se numera: C3, `fdi-8k-rot15-s0-gastadas.pt`.
CHECKPOINT = RAIZ / "data/processed/a3-checkpoints/fdi-8k-rot15-s0-gastadas.pt"
PESOS = "b0a280644590e2dc7861d3f448b8321115d459d1f38b9158d74089a3f37006ea"
SIN_ACABAR = 75   # código de salida: quedan arcadas por numerar
# Lo que falla por la máquina y no por el escaneo se vuelve a numerar: no es «sin medida».
DE_LA_MAQUINA = re.compile(r"cuda|cudnn|cublas|memory|allocat|no space", re.IGNORECASE)

# ── Reparto, fijado antes de numerar o medir ningún caso ────────────────────────────────
# El de `medida`, el 2026-12-28, y el de `nuevos`, el 2027-01-01.
HUELLAS = {
    "diseno": "f77d314925b4fd201ec7a8f6eec59fb5b744d621e54224003489a3b69236755b",   # 80 casos
    "medida": "4b831791be1249f0d83758bc21d0c514d6d01ed882b08bc1a358b021b89fe9a5",   # 376
    "nuevos": "08c3a302a177810eecf6d87855430b2c1c246c4d76248ae19df2122ed99f3c91",   # 282
}

# ── Criterio de aceptación, fijado en el mismo commit que el reparto ────────────────────
#
# Para cada medida por separado, sobre los casos de `medida` en los que los dos clínicos dicen
# la palabra:
#
#     Δ = media de κ(sistema, clínico 1) y κ(sistema, clínico 2) − κ(clínico 1, clínico 2)
#
# Se da por buena si el límite inferior de Δ (percentil 100·ALFA de REMUESTRAS remuestreos por
# casos) queda por encima de −MARGEN. Un caso que el sistema no mide cuenta como desacuerdo con
# los dos.
MARGEN = 0.10
ALFA = 0.05
REMUESTRAS = 10_000

# ── Segundo intento del solapamiento, fijado el 2027-01-01 ──────────────────────────────
#
# Ya no quedan casos con un informe de cada clínico, así que los dos acuerdos salen de casos
# distintos, y cada grupo se remuestrea por su lado:
#
#     Δ = κ(sistema, `12`) en `nuevos` − κ(`18`, `12`) en los pares de `medida`
#
# El margen, el percentil y lo que cuenta un caso sin medir son los de arriba. Para que los dos
# grupos se puedan comparar, los casos son de la misma serie de escaneos que los pares, y el `12`
# escribió en ellos cada palabra en la misma proporción: κ depende de eso. El resalte se informa y
# no decide.
DECIDE = "solapamiento"
# La otra va del F1979 al F2189, y de ella el `18` no leyó nada.
SERIE_DE_LOS_PARES = "F4000"
# El banco del modelo abierto ya les midió la mordida. Nadie ha mirado lo que salió, pero existe.
YA_MEDIDOS = ("F4670", "F4672", "F4837", "F5192", "F5319", "F5320")


def _carga(nombre: str):  # type: ignore[no-untyped-def]
    if nombre in sys.modules:
        return sys.modules[nombre]
    spec = importlib.util.spec_from_file_location(nombre, RAIZ / f"scripts/{nombre}.py")
    assert spec and spec.loader
    modulo = importlib.util.module_from_spec(spec)
    sys.modules[nombre] = modulo
    spec.loader.exec_module(modulo)
    return modulo


# ── Los datos y su reparto ──────────────────────────────────────────────────────

def informes_de(caso: str) -> dict[str, list[Path]]:
    """`clínico → sus informes sobre el escaneo`, en italiano, que es como los escribió."""
    por_clinico: dict[str, list[Path]] = {}
    for f in sorted((BITE2TEXT / caso / "reports_ios_it").glob("*.txt")):
        por_clinico.setdefault(f.stem.split("_")[0], []).append(f)
    return por_clinico


def _con_malla() -> list[str]:
    return [p.name for p in sorted(BITE2TEXT.iterdir())
            if (p / "ios/ios_upper.stl").is_file() and (p / "reports_ios_en").is_dir()]


def particion() -> dict[str, list[str]]:
    """`diseno`, los casos gastados; `medida`, todos los pares sin tocar.

    Un par es un caso con un informe de cada uno de los dos clínicos y ninguno más.
    """
    con_malla = _con_malla()
    # La misma muestra al azar que se sacó el 2026-12-27 en la exploración.
    diseno = random.Random(0).sample(con_malla, 80)
    return {"diseno": sorted(diseno),
            "medida": [c for c in con_malla if c not in diseno and {
                k: len(v) for k, v in informes_de(c).items()} == dict.fromkeys(CLINICOS, 1)]}


def sorteo() -> list[str]:
    """`nuevos`: casos sin tocar de la serie de los pares, con las palabras del `12` en la misma
    proporción que en ellos. Son todos los que caben: manda la palabra de la que quedan menos.

    Cuenta lo que escribió del solapamiento, que es lo que se decide. Solo se miran los textos.
    """
    fuera = set(YA_MEDIDOS).union(*particion().values())
    sin_tocar: dict[str, list[str]] = {n: [] for n in NIVELES}
    for caso in _con_malla():
        if caso >= SERIE_DE_LOS_PARES and caso not in fuera and (
                dice := palabras_de(caso).get(DOCE, {}).get(DECIDE)):
            sin_tocar[dice].append(caso)
    en_los_pares = Counter(doce for _, doce in los_pares(DECIDE))
    escasa = min(NIVELES, key=lambda n: len(sin_tocar[n]) / en_los_pares[n])
    azar = random.Random(0)
    return sorted(c for n in NIVELES for c in azar.sample(
        sin_tocar[n], len(sin_tocar[escasa]) * en_los_pares[n] // en_los_pares[escasa]))


def huella(casos: list[str]) -> str:
    return hashlib.sha256("\n".join(casos).encode()).hexdigest()


def casos_de(parte: str) -> list[str]:
    casos = sorteo() if parte == "nuevos" else particion()[parte]
    if huella(casos) != HUELLAS[parte]:
        raise SystemExit(f"⚠ `{parte}` no es el reparto que se fijó: {huella(casos)}")
    return casos


# ── La palabra del informe ──────────────────────────────────────────────────────

_PALABRAS = (("aumentado", r"aumentat|profond|accentuat|eccessiv|deepbite"),
             ("reducido", r"ridott|diminuit|negativ|null|apert|openbite"),
             ("normal", r"norma\b|normal|corrett"),
             ("sin valorar", r"valutabil|definibil"))
# «Non è nella norma», «inferiore alla norma»: la palabra no dice eso, y no se adivina qué dice.
_NO_ES = re.compile(r"\b(?:non|senza|assenza|superior\w|inferior\w|sopra|sotto|oltre|maggior\w|"
                    r"minor\w)\b[^,.;]{0,30}$")
# Lo único que puede haber entre «overjet» y «overbite» para que compartan palabra.
_NEXO = re.compile(r"(?:\W|\b(?:e|ed|è|o|l|così|come|anche|pure|mentre)\b)*")
_IGUAL_QUE = re.compile(r"\b(?:come|anche|pure|e)\b\W*(?:mentre)?\W*l?\W*$")


def _primera(texto: str) -> str:
    """El nivel que aparece ANTES: «nella norma o lievemente ridotto» es normal."""
    donde = [(m.start(), n) for n, p in _PALABRAS if (m := re.search(p, texto))]
    if not donde:
        return ""
    inicio, palabra = min(donde)
    return "sin valorar" if _NO_ES.search(texto[:inicio]) else palabra


def lee_palabras(informe: str) -> dict[str, str | None]:
    """`medida → reducido | normal | aumentado`, o `None` si el informe no se pronuncia."""
    t = re.sub(r"\s+", " ", informe.lower())
    t = re.sub(r"\b(over|open|deep)[ -](jet|bite)", r"\1\2", t)
    leido: dict[str, str] = {}
    for frase in re.split(r"[.;]", t):
        trozos = re.split(r"(overjet|overbite)", frase)
        niveles = [_primera(cola) for cola in trozos[2::2]]
        for i, termino in enumerate(trozos[1::2]):
            # El que no lleva palabra toma la del otro solo si van juntos: «overjet e overbite nella
            # norma», «overjet aumentato così come l'overbite». Si no, es que no se ha entendido.
            suyo = niveles[i]
            if not suyo and i + 1 < len(niveles):
                suyo = niveles[i + 1] if _NEXO.fullmatch(trozos[2 * i + 2]) else "sin valorar"
            elif not suyo and i and _IGUAL_QUE.search(trozos[2 * i]):
                suyo = niveles[i - 1]
            if suyo:
                leido.setdefault("resalte" if termino == "overjet" else "solapamiento", suyo)
    if "solapamiento" not in leido:
        for clausula in re.split(r"[.;]|\bmentre\b", t):
            if re.search(r"morso profondo|deepbite", clausula):
                leido["solapamiento"] = "aumentado"
            elif re.search(r"(morso aperto|openbite)(?! (laterale|posteriore))", clausula):
                leido["solapamiento"] = "reducido"
            elif "vertical" in clausula and "rapporti" in clausula:
                leido["solapamiento"] = _primera(clausula)
            if leido.get("solapamiento"):
                break
    return {m: leido[m] if leido.get(m) in NIVELES else None for m in MEDIDAS}


def _lee(informe: Path) -> dict[str, str | None]:
    return lee_palabras(informe.read_text(encoding="utf-8", errors="replace"))


def palabras_de(caso: str) -> dict[str, dict[str, str | None]]:
    """`clínico → lo que dice su informe`. Si escribió más de uno, el primero."""
    return {clinico: _lee(fs[0]) for clinico, fs in informes_de(caso).items()}


def los_pares(medida: str) -> list[tuple[str, str]]:
    """Las palabras del `18` y del `12` en cada caso de `medida` donde los dos la dicen."""
    dichas = [[palabras_de(c)[q][medida] for q in (DIECIOCHO, DOCE)] for c in casos_de("medida")]
    return [(a, b) for a, b in dichas if a and b]


# ── Numerar las arcadas (GPU) ───────────────────────────────────────────────────

def codigo_que_numera() -> list[str]:
    """Los ficheros del repositorio que carga `segmentar_fdi.py`, siguiendo sus importaciones y los
    scripts que abre por su ruta. Se leen sin ejecutarlos: donde se evalúa no hay torch."""
    vistos: set[Path] = set()
    pendientes = [RAIZ / "scripts/segmentar_fdi.py"]
    while pendientes:
        buscador = ModuleFinder([str(p) for p in (*RAIZ.glob("packages/*/src"), RAIZ / "scripts")])
        buscador.run_script(str(pendientes.pop()))
        nuevos = {Path(m.__file__) for m in buscador.modules.values() if m.__file__} - vistos
        vistos |= nuevos
        por_ruta = {RAIZ / s for f in nuevos
                    for s in re.findall(r'"(scripts/\w+\.py)"', f.read_text(encoding="utf-8"))}
        pendientes += por_ruta - vistos
    return sorted(str(f.relative_to(RAIZ)) for f in vistos)


def _lo_que_usa(funcion: str, texto: str) -> dict[str, str]:
    """El código de esa función y el de todo lo de este fichero que usa. Menos `_registro`, que
    decide si se puede ejecutar y qué se anota, pero no qué sale."""
    donde = {nombre: nodo for nodo in ast.parse(texto).body for nombre in (
        [nodo.name] if isinstance(nodo, ast.FunctionDef) else
        [x.id for x in getattr(nodo, "targets", ()) if isinstance(x, ast.Name)])}
    usa: dict[str, str] = {}
    pendientes = [funcion]
    while pendientes:
        nombre = pendientes.pop()
        if nombre in donde and nombre not in usa and nombre != "_registro":
            usa[nombre] = ast.get_source_segment(texto, donde[nombre]) or ""
            pendientes += [x.id for x in ast.walk(donde[nombre]) if isinstance(x, ast.Name)]
    return usa


def cambios_al_numerar(antes: str, ahora: str) -> list[str]:
    """Qué ha cambiado entre dos commits de lo que se ejecuta al numerar, byte a byte."""
    def git(*orden: str) -> str:
        return subprocess.run(["git", "-C", str(RAIZ), *orden], check=True, capture_output=True,
                              text=True).stdout

    cambiados = git("diff", "--name-only", antes, ahora, "--", *codigo_que_numera()).splitlines()
    banco = "scripts/benchmark_mordida.py"
    una, otra = (_lo_que_usa("numera", git("show", f"{c}:{banco}")) for c in (antes, ahora))
    return cambiados + [f"{banco}: {n}" for n in sorted(una.keys() | otra.keys())
                        if una.get(n) != otra.get(n)]


def _registro(parte: str) -> dict[str, Any]:
    """El registro de ejecución. En lo que se abre una vez exige commit limpio, y que lo que ya esté
    numerado desde otro commit lo haya hecho exactamente el mismo código."""
    cc = _carga("caso_completo")
    codigo = cc.revision_de_codigo()
    numerado: dict[str, Any] = {}
    if parte in UNA_VEZ:
        if codigo["git_head"] is None or codigo["git_dirty"]:
            raise SystemExit(f"⚠ hay código sin confirmar: `{parte}` sale de un commit limpio.")
        if (SALIDA / f"{parte}.json").exists():
            raise SystemExit(f"⚠ `{parte}` ya se evaluó. Se ejecuta una sola vez.")
        otros = {json.loads(f.read_text())["code"]["git_head"]
                 for f in (SALIDA / parte).glob("run-record-*.json")} - {codigo["git_head"]}
        for otro in sorted(otros):
            if cambiados := cambios_al_numerar(otro, codigo["git_head"]):
                raise SystemExit(f"⚠ `{parte}` se numeró desde otro commit, {otro}, y desde "
                                 f"entonces ha cambiado lo que numera: {cambiados}")
        if otros:
            numerado = {"numbered_from": {"commits": sorted(otros), "weights_sha256": PESOS,
                                          "identical_files": codigo_que_numera()}}
    return {"schema": "ash-run-record/1.0", "argv": list(sys.argv), "code": codigo, **numerado,
            "environment": cc.entorno_de_software()}


def numera(args: argparse.Namespace) -> int:
    """Pasa `segmentar_fdi.py`, con C3 y lo demás por defecto, por cada arcada.

    Si una no se puede numerar deja escrito por qué y sigue. Al relanzar se vuelve a intentar.
    Con `--minutos` suelta la gráfica al pasar ese tiempo y sale con el código 75: repitiendo la
    orden sigue donde se quedó.
    """
    registro = _registro(args.parte)
    seg = _carga("segmentar_fdi")
    i, n = (int(x) for x in args.trozo.split("/"))
    carpeta = SALIDA / args.parte
    carpeta.mkdir(parents=True, exist_ok=True)
    (carpeta / f"run-record-{i}-{n}.json").write_text(json.dumps(registro, indent=2) + "\n")
    casos = casos_de(args.parte)[i::n]
    empieza = time.monotonic()
    for k, caso in enumerate(casos, 1):
        destino = carpeta / caso
        for arcada in ARCADAS:
            if (destino / f"fdi_{arcada}.json").is_file():
                continue
            if args.minutos and time.monotonic() - empieza > 60 * args.minutos:
                print("tanda acabada: repite la orden para seguir", flush=True)
                return SIN_ACABAR
            sys.argv = ["segmentar_fdi.py", "--arcada", arcada, "--salida", str(destino),
                        "--escaneo", str(BITE2TEXT / caso / f"ios/ios_{arcada}.stl"),
                        "--checkpoint", str(CHECKPOINT),
                        "--referencias-entrenamiento", str(N_REFERENCIAS)]
            error = destino / f"error_{arcada}.txt"
            error.unlink(missing_ok=True)
            try:
                seg.main()
            except Exception as fallo:
                destino.mkdir(exist_ok=True)
                error.write_text(f"{type(fallo).__name__}: {fallo}\n")
                print(f"⚠ {caso} {arcada}: {error.read_text()}", flush=True)
                continue
            # Lo que no hace falta para medir: pesa treinta veces más que lo que sí.
            shutil.rmtree(destino / "_store")
            for sobra in ("logprob", "etiquetas"):
                (destino / f"{sobra}_{arcada}.npy").unlink()
        print(f"  [{k}/{len(casos)}] {caso}", flush=True)
    return 0


# ── Medir y comparar (CPU) ──────────────────────────────────────────────────────

def mide_caso(trabajo: tuple[str, str]) -> dict[str, Any]:
    """La palabra de cada clínico y la del sistema. Si no se puede medir, «sin medida» y por qué."""
    parte, caso = trabajo
    carpeta = SALIDA / parte / caso
    fila: dict[str, Any] = {"case": caso, "words": palabras_de(caso)}
    errores = sorted(carpeta.glob("error_*.txt"))
    try:
        if errores:
            raise NoMedible(f"sin numerar: {errores[0].read_text().strip()}")
        z = [np.load(carpeta / f"segmentacion_{a}.npz") for a in ARCADAS]
        m = mide(*(Arcada(x["V"], x["F"], x["limpias"]) for x in z))
    except NoMedible as motivo:
        return {**fila, "reason": str(motivo), "system": dict.fromkeys(MEDIDAS, NO_MEDIDO)}
    mm = {"resalte": m.resalte_mm, "solapamiento": m.solapamiento_mm}
    return {**fila, "mm": mm, "system": {k: nivel(k, v) for k, v in mm.items()},
            "error_mm": {"resalte": m.error_resalte_mm, "solapamiento": m.error_solapamiento_mm},
            "per_incisor": m.por_incisivo}


def kappa(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """κ entre dos series de respuestas, codificadas como enteros. Los casos, en el último eje."""
    observado = (x == y).mean(-1)
    azar = sum((x == k).mean(-1) * (y == k).mean(-1) for k in range(len(NIVELES) + 1))
    with np.errstate(invalid="ignore"):         # todos la misma palabra: κ no existe y no pasa
        return np.asarray((observado - azar) / (1 - azar))


def kappas(T: np.ndarray) -> np.ndarray:
    """`κ(sistema, clínico 1), κ(sistema, clínico 2), κ(clínico 1, clínico 2)`.

    `T` es `(..., casos, 3)` con las tres respuestas en ese orden, codificadas como enteros.
    """
    return np.stack([kappa(T[..., i], T[..., j]) for i, j in ((0, 1), (0, 2), (1, 2))], -1)


def _codifica(respuestas: list[tuple[str, ...]]) -> np.ndarray:
    codigo = {n: i for i, n in enumerate((*NIVELES, NO_MEDIDO))}
    return np.array([[codigo[x] for x in r] for r in respuestas], dtype=np.int8)


def criterio(ternas: list[tuple[str, str, str]]) -> dict[str, Any]:
    """Δ, su límite inferior y si pasa. Cada terna es (sistema, clínico 1, clínico 2)."""
    T = _codifica([*ternas])

    def delta(k: np.ndarray) -> np.ndarray:
        return k[..., :2].mean(-1) - k[..., 2]

    k = kappas(T)
    azar = np.random.default_rng(0).integers(0, len(T), (REMUESTRAS, len(T)))
    limite = float(np.percentile(delta(kappas(T[azar])), 100 * ALFA))
    return {"cases": len(T), "kappa_system_1": float(k[0]), "kappa_system_2": float(k[1]),
            "kappa_clinicians": float(k[2]), "delta": float(delta(k)), "lower_limit": limite,
            "pass": limite > -MARGEN}


def criterio_nuevos(nuevos: list[tuple[str, str]], pares: list[tuple[str, str]]
                    ) -> dict[str, Any]:
    """Δ entre dos grupos de casos distintos, su límite inferior y si pasa.

    `nuevos` son parejas (sistema, `12`), y `pares`, (`18`, `12`).
    """
    azar = np.random.default_rng(0)
    k, k_azar = [], []
    for T in (_codifica([*nuevos]), _codifica([*pares])):
        i = azar.integers(0, len(T), (REMUESTRAS, len(T)))
        k.append(float(kappa(T[:, 0], T[:, 1])))
        k_azar.append(kappa(T[i, 0], T[i, 1]))
    limite = float(np.percentile(k_azar[0] - k_azar[1], 100 * ALFA))
    return {"cases": len(nuevos), "pairs": len(pares), "kappa_system_12": k[0],
            "kappa_18_12": k[1], "delta": k[0] - k[1], "lower_limit": limite,
            "pass": limite > -MARGEN}


def _cuenta(parejas: list[tuple[str, str]]) -> dict[str, int]:
    return {f"{a}|{b}": n for (a, b), n in sorted(Counter(parejas).items())}


def _milimetros(filas: list[dict[str, Any]], medida: str, clinicos: tuple[str, ...]
                ) -> dict[str, Any]:
    """Los milímetros que hay detrás de cada palabra y el error que declara el sistema."""
    dichas = [(f["words"][c][medida], f["mm"][medida]) for f in filas if "mm" in f
              for c in clinicos if f["words"].get(c, {}).get(medida)]
    # Sin el otro incisivo el error no se conoce.
    errores = [f["error_mm"][medida] for f in filas if "mm" in f]
    conocidos = [e for e in errores if e is not None]
    return {"mm_by_word": {n: [float(q) for q in np.percentile(
                [mm for p, mm in dichas if p == n], (10, 25, 50, 75, 90))]
                for n in NIVELES if any(p == n for p, _ in dichas)},
            "error_mm": [float(q) for q in np.percentile(conocidos or [np.nan], (50, 90))],
            "unknown_error": len(errores) - len(conocidos)}


def resume(filas: list[dict[str, Any]], medida: str) -> dict[str, Any]:
    """El criterio y lo que se informa sin criterio, para una medida."""
    pares = [f for f in filas if all(f["words"].get(c, {}).get(medida) for c in CLINICOS)]
    ternas = [(f["system"][medida], *(f["words"][c][medida] for c in CLINICOS)) for f in pares]
    r = criterio(ternas)
    acuerdo = {nombre: sum(t[i] == t[j] for t in ternas)
               for nombre, i, j in (("system_1", 0, 1), ("system_2", 0, 2), ("clinicians", 1, 2))}
    unanimes = [t for t in ternas if t[1] == t[2]]
    return {**r, "agree": acuerdo,
            "not_measured": sum(t[0] == NO_MEDIDO for t in ternas),
            # Llamar reducido a lo que los dos dan por aumentado, o al revés.
            "opposite": sum({t[0], t[1]} == {"reducido", "aumentado"} for t in unanimes),
            "both_clinicians_agree": len(unanimes),
            "system_agrees_with_both": sum(t[0] == t[1] for t in unanimes),
            "confusion": _cuenta([(t[0], t[c]) for t in ternas for c in (1, 2)]),
            "confusion_clinicians": _cuenta([(t[1], t[2]) for t in ternas]),
            **_milimetros(filas, medida, CLINICOS)}


def resume_nuevos(filas: list[dict[str, Any]], medida: str) -> dict[str, Any]:
    """Lo mismo para `nuevos`, donde solo se compara con el `12`."""
    parejas = [(f["system"][medida], dice) for f in filas if (dice := f["words"][DOCE][medida])]
    pares = los_pares(medida)
    return {**criterio_nuevos(parejas, pares), "decides": medida == DECIDE,
            "agree": sum(a == b for a, b in parejas),
            "agree_18_12": sum(a == b for a, b in pares),
            "not_measured": sum(a == NO_MEDIDO for a, _ in parejas),
            "opposite": sum({a, b} == {"reducido", "aumentado"} for a, b in parejas),
            "confusion": _cuenta(parejas), "confusion_18_12": _cuenta(pares),
            **_milimetros(filas, medida, (DOCE,))}


def _cabecera_md(r: dict[str, Any]) -> list[str]:
    otros = r["run_record"].get("numbered_from", {}).get("commits", [])
    return [f"# Mordida · `{r['part']}` · commit `{r['commit'][:12]}`", "",
            *(f"Arcadas numeradas desde `{c[:12]}`, con el mismo código.\n" for c in otros),
            f"{r['cases']} casos, {r['not_measured']} sin medida.", ""]


def informe_md(r: dict[str, Any]) -> str:
    lineas = [*_cabecera_md(r),
              "| Medida | Casos | κ sistema–12 | κ sistema–18 | κ 12–18 | Δ | Límite inferior | |",
              "|---|---:|---:|---:|---:|---:|---:|---|"]
    for m, x in r["measures"].items():
        lineas.append(f"| {m} | {x['cases']} | {x['kappa_system_1']:.2f} | "
                      f"{x['kappa_system_2']:.2f} | {x['kappa_clinicians']:.2f} | "
                      f"{x['delta']:+.3f} | {x['lower_limit']:+.3f} | "
                      f"{'cumple' if x['pass'] else '**no cumple**'} (> {-MARGEN:+.2f}) |")
    for m, x in r["measures"].items():
        a = x["agree"]
        lineas += ["", f"## {m}", "",
                   f"- Coinciden: sistema y 12, {a['system_1']}; sistema y 18, {a['system_2']}; "
                   f"12 y 18, {a['clinicians']}; de {x['cases']}.",
                   f"- Donde los dos clínicos dicen lo mismo, el sistema también en "
                   f"{x['system_agrees_with_both']} de {x['both_clinicians_agree']}; dice lo "
                   f"contrario (reducido por aumentado, o al revés) en {x['opposite']}.",
                   f"- Sin medida: {x['not_measured']}.", *_milimetros_md(x),
                   f"- Sistema|clínico: {x['confusion']}", f"- 12|18: {x['confusion_clinicians']}"]
    return "\n".join([*lineas, *_sin_medida_md(r), ""])


def informe_nuevos_md(r: dict[str, Any]) -> str:
    lineas = [*_cabecera_md(r),
              "| Medida | Casos | κ sistema–12 | Pares | κ 18–12 | Δ | Límite inferior | |",
              "|---|---:|---:|---:|---:|---:|---:|---|"]
    for m, x in r["measures"].items():
        cumple = "cumple" if x["pass"] else "**no cumple**"
        lineas.append(f"| {m} | {x['cases']} | {x['kappa_system_12']:.2f} | {x['pairs']} | "
                      f"{x['kappa_18_12']:.2f} | {x['delta']:+.3f} | {x['lower_limit']:+.3f} | "
                      f"{cumple if x['decides'] else 'solo se informa'} (> {-MARGEN:+.2f}) |")
    for m, x in r["measures"].items():
        lineas += ["", f"## {m}", "",
                   f"- Coinciden: sistema y 12, {x['agree']} de {x['cases']}; 18 y 12, en los "
                   f"pares, {x['agree_18_12']} de {x['pairs']}.",
                   f"- Dice lo contrario (reducido por aumentado, o al revés) en {x['opposite']}.",
                   f"- Sin medida: {x['not_measured']}.", *_milimetros_md(x),
                   f"- Sistema|12: {x['confusion']}", f"- 18|12: {x['confusion_18_12']}"]
    return "\n".join([*lineas, *_sin_medida_md(r), ""])


def _milimetros_md(x: dict[str, Any]) -> list[str]:
    return [f"- Error declarado, mediana y percentil 90: {x['error_mm'][0]:.2f} y "
            f"{x['error_mm'][1]:.2f} mm. Con un solo incisivo, sin error conocido: "
            f"{x['unknown_error']}.",
            "- mm según la palabra (p10, p25, mediana, p75, p90): " + "; ".join(
                f"{n} " + " ".join(f"{q:.1f}" for q in v)
                for n, v in x["mm_by_word"].items()) + "."]


def _sin_medida_md(r: dict[str, Any]) -> list[str]:
    return ["", "## Sin medida", "", *(f"- {f['case']}: {f['reason']}" for f in r["per_case"]
                                       if "reason" in f)]


def evalua(args: argparse.Namespace) -> int:
    casos = casos_de(args.parte)
    carpetas = [SALIDA / args.parte / c for c in casos]
    faltan = [c for c in carpetas if not all(any(
        (c / f).is_file() for f in (f"fdi_{a}.json", f"error_{a}.txt")) for a in ARCADAS)]
    if faltan:
        raise SystemExit(f"⚠ faltan por numerar {len(faltan)} de {len(casos)}.")
    repetir = [f for c in carpetas for f in sorted(c.glob("error_*.txt"))
               if DE_LA_MAQUINA.search(f.read_text())]
    if repetir:
        raise SystemExit(f"⚠ {len(repetir)} arcadas fallaron por la máquina y no por el escaneo: "
                         "vuelve a numerar.")
    pesos = {json.loads(f.read_text())["checkpoint"]["sha256"]
             for c in carpetas for f in c.glob("fdi_*.json")}
    if pesos != {PESOS}:
        raise SystemExit(f"⚠ hay arcadas numeradas con otros pesos: {pesos - {PESOS}}")
    registro = _registro(args.parte)
    with ProcessPoolExecutor(args.trabajos) as ex:
        filas = list(ex.map(mide_caso, [(args.parte, c) for c in casos]))
    resumen, informe = ((resume_nuevos, informe_nuevos_md) if args.parte == "nuevos"
                        else (resume, informe_md))
    r = {"part": args.parte, "commit": registro["code"]["git_head"], "cases": len(filas),
         "not_measured": sum("reason" in f for f in filas),
         "measures": {m: resumen(filas, m) for m in MEDIDAS}, "normal_mm": NORMAL_MM,
         "run_record": registro, "per_case": filas,
         "scope": "Bite2Text only, words and not millimetres; not clinical validation"}
    (SALIDA / f"{args.parte}.json").write_text(json.dumps(r, indent=1, ensure_ascii=False) + "\n")
    (SALIDA / f"{args.parte}.md").write_text(informe(r))
    print(informe(r))
    return 0


# ── Los límites nuevos y cuántos casos hacen falta (CPU) ────────────────────────

def ajusta_limites(mm: np.ndarray, palabra: np.ndarray, peso: np.ndarray) -> tuple[float, float]:
    """Entre qué dos valores «normal» es la palabra más probable, por máxima verosimilitud.

    La probabilidad de «reducido» baja con los milímetros y la de «aumentado» sube, las dos en
    forma de S y con la misma pendiente. Lo que queda es «normal».
    """
    def en_contra(p: np.ndarray) -> float:
        a, b, ancho = p[0], p[0] + np.exp(p[1]), np.exp(p[2])
        reducido, aumentado = (1 / (1 + np.exp(np.clip(x / ancho, -50, 50)))
                               for x in (mm - a, b - mm))
        suya = np.choose(palabra, [reducido, 1 - reducido - aumentado, aumentado])
        return float(-(peso * np.log(np.clip(suya, 1e-9, 1))).sum())

    mejor = min((minimize(en_contra, p, method="Nelder-Mead",
                          options={"maxiter": 4000, "xatol": 1e-4, "fatol": 1e-6})
                 for p in ([1.0, 0.7, -0.5], [0.5, 1.0, 0.0])), key=lambda r: r.fun)
    return float(mejor.x[0]), float(mejor.x[0] + np.exp(mejor.x[1]))


def limites_de(casos: list[tuple[float, dict[str, list[str]]]]) -> tuple[float, float]:
    """Los límites, sin redondear. Cada caso son sus milímetros y `clínico → sus palabras`.

    Cuentan todos los informes, y los dos clínicos pesan lo mismo aunque uno haya escrito más.
    """
    dichas = [(mm, NIVELES.index(p), c) for mm, dicho in casos for c, suyas in dicho.items()
              for p in suyas]
    mm, palabra, quien = (np.array(x) for x in zip(*dichas, strict=True))
    cuantas = Counter(quien.tolist())
    return ajusta_limites(mm, palabra, np.array([1 / cuantas[c] for c in quien.tolist()]))


def limites(args: argparse.Namespace) -> int:
    """Los del solapamiento, con los casos gastados, y cuánto bailan al remuestrearlos."""
    medidos = {f["case"]: f["mm"][DECIDE] for parte in args.parte for f in json.loads(
        (SALIDA / f"{parte}.json").read_text())["per_case"] if "mm" in f}
    casos = [(mm, {c: [p for f in informes_de(caso).get(c, []) if (p := _lee(f)[DECIDE])]
                   for c in CLINICOS}) for caso, mm in medidos.items()]
    a, b = limites_de(casos)
    azar = np.random.default_rng(0)
    otros = np.array([limites_de([casos[i] for i in azar.integers(0, len(casos), len(casos))])
                      for _ in range(200)])
    (a0, b0), (a1, b1) = np.percentile(otros, (5, 95), axis=0)
    print(f"{DECIDE}, {len(casos)} casos medidos: «normal» de {a:.2f} a {b:.2f} mm; redondeado, de "
          f"{round(2 * a) / 2:g} a {round(2 * b) / 2:g}.\nRemuestreando los casos, 90 de cada 100 "
          f"veces el de abajo sale entre {a0:.2f} y {a1:.2f}, y el de arriba, entre {b0:.2f} y "
          f"{b1:.2f}.")
    return 0


def cuantos(args: argparse.Namespace) -> int:
    """Cada cuánto se daría por bueno un programa que coincidiera con el `12` justo como el `18`.

    Solo con textos: a cada caso le contesta lo que dijo el `18` en un par cualquiera en el que el
    `12` escribió esa misma palabra.
    """
    pares = los_pares(DECIDE)
    dice = {n: [a for a, b in pares if b == n] for n in NIVELES}
    azar = np.random.default_rng(0)
    for n in (200, 250, len(casos_de("nuevos")), 320, len(pares)):
        bien = sum(criterio_nuevos(
            [(str(x), p) for p, suyas in dice.items()
             for x in azar.choice(suyas, round(n * len(suyas) / len(pares)))],
            pares)["pass"] for _ in range(args.veces))
        print(f"{n} casos: {bien / args.veces:.0%}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ordenes = ap.add_subparsers(dest="orden", required=True)
    n = ordenes.add_parser("numera", help="Numera las arcadas de una parte (GPU).")
    n.add_argument("--parte", choices=PARTES, required=True)
    n.add_argument("--trozo", default="0/1", metavar="i/n", help="Reparte en n procesos.")
    n.add_argument("--minutos", type=float, default=0.0,
                   help="Pasado este tiempo no empieza otra arcada, suelta la gráfica y sale con "
                        "el código 75. Se sigue repitiendo la orden.")
    n.set_defaults(func=numera)
    e = ordenes.add_parser("evalua", help="Mide y compara con los clínicos (CPU).")
    e.add_argument("--parte", choices=PARTES, required=True)
    e.add_argument("--trabajos", type=int, default=3)
    e.set_defaults(func=evalua)
    li = ordenes.add_parser("limites", help="Los límites del solapamiento, con casos gastados.")
    li.add_argument("--parte", choices=PARTES[:2], nargs="+", default=PARTES[:2])
    li.set_defaults(func=limites)
    c = ordenes.add_parser("cuantos", help="Cuántos casos hacen falta en `nuevos`.")
    c.add_argument("--veces", type=int, default=1000, help="Simulaciones con cada número de casos.")
    c.set_defaults(func=cuantos)
    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
