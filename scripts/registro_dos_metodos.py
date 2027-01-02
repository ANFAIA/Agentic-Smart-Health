#!/usr/bin/env python
"""registro_dos_metodos.py — ¿Ponen el escaneo en el mismo sitio dos registros muy distintos?

    P=data/processed/registro-en-personas S=data/processed/registro-simulado
    uv run python scripts/registro_dos_metodos.py mide reserva --salida $P/reserva
    uv run python scripts/registro_dos_metodos.py resume $P/reserva
    uv run python scripts/registro_dos_metodos.py simulados $S/diseno/* --salida $P/simulados

Es el segundo intento de saber si el registro acierta en personas. El primero
(`registro_en_personas.py`) comparaba las dos arcadas, y eso solo dice algo de quien mordía en el
CBCT: una persona de cada cinco. Este vale también con la boca abierta. Cada escaneo se coloca dos
veces, y ninguna sabe nada de la otra:

- con el registro del programa, que solo ve **los dientes impares**;
- con un ICP corriente, que solo ve **los pares**. Busca su sitio él solo, por toda la dentadura.

`E` es lo que va de donde deja cada punto de las coronas el uno a donde lo deja el otro. Si los dos
aciertan es casi cero. No ve lo que les pase a los dos a la vez: que la imagen esté corrida, o que
mida mal. Para la altura, que es donde más se nota, está además el hueco entre las muelas: el que se
ve en el CBCT y el que dejan los dos escaneos, cada uno donde lo pone su registro.

Qué se mide, con qué criterios y cómo se eligieron: `docs/research/registro-en-personas-2.md`.

`mide` escribe un JSON por persona y se salta los que ya están: si se corta, se vuelve a lanzar
igual. Con `--espera`, se queda esperando a quien todavía no ha llegado. `simulados` mide lo mismo
donde se sabe el error de verdad.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import sys
import time
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
from scipy import fft
from scipy import ndimage as ndi

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "scripts"))

import registro_en_personas as rp  # noqa: E402  (antes que nada: pone los paquetes en el camino)
from caso_completo import escribe_registro, registro_ejecucion  # noqa: E402
from export_agents.anatomia import anatomical_frame  # noqa: E402
from fusion_agents import bordes  # noqa: E402
from fusion_agents.marco import EJES_LPS, pose_inicial  # noqa: E402
from fusion_agents.registration import rotacion_de_vector  # noqa: E402
from ingestion_agents import cbct_agent  # noqa: E402
from ingestion_agents.mesh_agent import read_mesh  # noqa: E402
from registro_comparado import CORRIENTE, Destino, Superficie, icp, superficie  # noqa: E402
from registro_en_personas import ARCADAS, ESCALA_CBCT, Escaneo, vale  # noqa: E402
from registro_simulado import _a_json  # noqa: E402
from registro_simulado import lee_escaneo as lee_simulado  # noqa: E402

RESUMEN_EN = "Places each scan with two registrations that share nothing, and measures the gap."

Pose = tuple[np.ndarray, np.ndarray]
Donde = tuple[Superficie, np.ndarray, np.ndarray]  # el contorno, y la caja de la dentadura

FORK = multiprocessing.get_context("fork")
LECTOR = FORK.Semaphore(1)  # los CBCT, de uno en uno

SIMULADAS = {"upper": "superior", "lower": "inferior"}
FALTA = {"": "Entero", "cuspides": "Hasta media corona, sin las cúspides",
         "raices": "Hasta media corona, sin las raíces"}
ESPERA_S = 20
BORDES = "fusion_agents.bordes"  # como llama el programa a su registro

# --- los criterios ---------------------------------------------------------- #
PERSONAS = 139  # las de la reserva: con otras no se juzga nada
E_MEDIANA_MM = 0.10  # C1
E_PEOR_MM = 0.5  # C2: ningún punto de la corona más lejos que esto…
CASI_TODOS = 0.95  # …en 95 de cada 100. Lo mismo para C4 y C5
HUECO_MM, HUECO_PARTE = 0.5, 0.85  # C3
FUERA = 0.1  # si queda fuera del CBCT más parte de las coronas que esta, se cuenta aparte

# --- el ICP que busca su sitio él solo --------------------------------------- #
# Los giros desde la orientación que dan los códigos FDI, en grados, y el tamaño de celda con el que
# se prueban todos los sitios.
CABECEOS, LADEOS, GIROS = np.arange(-30.0, 31.0, 10.0), (-10.0, 0.0, 10.0), (-10.0, 0.0, 10.0)
CELDA_MM, ALCANCE_MM = 2.0, 3.0
ARRANQUES, FINALES = 40, 5  # de cuántos sitios sale, y cuántos de los que llegan se afinan
APARTE_MM, APARTE_GRADOS = 2.5, 8.0  # dos arranques más parecidos que esto son el mismo
VERTICES_BUSQUEDA, VERTICES_AJUSTE = 1500, 12000
GORDO_MM = 0.6  # para buscar, un punto del contorno en cada cubo de este lado
DE_LEJOS: dict = {"angulo": 45.0, "recorta": 0.8, "topes": (4.0, 2.0, 1.0), "vueltas": 25,
                  "quieto_mm": 0.02}
DE_CERCA: dict = CORRIENTE | {"topes": (1.0, 0.5)}
MARGEN_MM = 10.0  # alrededor de la dentadura, hasta dónde se saca el contorno
CERCA_MM = 0.5  # lo que se aleja del contorno, como mucho, un punto que encaja

# Lo que tiene que seguir el CBCT, hacia arriba y hacia abajo, desde donde se juntan las dos arcadas
# para que salgan las coronas enteras: una corona de las largas y la mitad de una boca abierta.
SIGUE_MM = 15.0


class Cortado(Exception):
    """La máquina no ha podido, y no es culpa del registro."""


def contorno(serie: cbct_agent.Serie) -> Donde:
    """`(superficie, esquina, esquina)`: el contorno de los dientes en el CBCT, y la caja en la que
    está la dentadura. El gris del contorno es la mitad del que separa los dientes del hueso."""
    ejes = rp.ejes_de(serie)
    umbral, p = rp.dentadura(serie.volume, ejes)
    lo, hi = np.percentile(p, (0.5, 99.5), axis=0)
    caja = tuple(slice(*np.searchsorted(e, (a - MARGEN_MM, b + MARGEN_MM)))
                 for e, a, b in zip(ejes, lo[::-1], hi[::-1], strict=True))
    suyos = [e[c] for e, c in zip(ejes, caja, strict=True)]
    return superficie(serie.volume[caja], umbral / 2, suyos), lo, hi


def aclara(s: Superficie, lado: float) -> Superficie:
    """Un punto de la superficie en cada cubo de `lado` mm."""
    k = np.floor((s.puntos - s.puntos.min(axis=0)) / lado).astype(np.int64)
    _, i = np.unique(np.ravel_multi_index(k.T, k.max(axis=0) + 1), return_index=True)
    return Superficie(s.puntos[i], s.normales[i])


def encaja(P: np.ndarray, N: np.ndarray, d: Destino, pose: Pose, cerca: float) -> float:
    """Qué parte de la corona queda a menos de `cerca` mm del contorno, mirando al mismo lado."""
    R, t = pose
    lejos, j = d(P @ R.T + t, np.zeros(len(P)))
    igual = np.einsum("ij,ij->i", N @ R.T, d.normales[j]) > np.cos(np.radians(DE_CERCA["angulo"]))
    return float(((lejos < cerca) & igual).mean())


def arranques(P: np.ndarray, N: np.ndarray, s: Superficie, rot0: np.ndarray, lo: np.ndarray,
              hi: np.ndarray) -> list[Pose]:
    """De dónde sale el ICP: las poses, de todos los giros y todos los sitios de la caja, en las que
    más corona tiene cerca un contorno que mira hacia su mismo lado.

    Para un giro dado, la cuenta de todos los sitios a la vez es una correlación, y se hace con FFT.
    """
    forma = np.ceil((hi - lo) / CELDA_MM).astype(int) + 1
    k = np.round((s.puntos - lo) / CELDA_MM).astype(int)
    dentro = ((k >= 0) & (k < forma)).all(axis=1)
    suma = np.zeros((*forma, 3))
    np.add.at(suma, tuple(k[dentro].T), s.normales[dentro])
    largo = np.linalg.norm(suma, axis=-1, keepdims=True)
    lejos, cual = ndi.distance_transform_edt(largo[..., 0] == 0, sampling=CELDA_MM,
                                             return_indices=True)
    hacia = (suma / np.maximum(largo, 1e-9))[tuple(cual)]
    campo = np.clip(1 - lejos / ALCANCE_MM, 0, None)[..., None] * hacia

    centro = P.mean(axis=0)
    radio = int(np.linalg.norm(P - centro, axis=1).max() / CELDA_MM) + 2
    n = [fft.next_fast_len(int(q) + 2 * radio, real=True) for q in forma]
    espectro = fft.rfftn(campo, n, axes=(0, 1, 2))
    derecha, anterior, superior = EJES_LPS
    salen: list[tuple[float, np.ndarray, np.ndarray]] = []
    for grados in product(CABECEOS, LADEOS, GIROS):
        cabeceo, ladeo, giro = np.radians(grados)
        rot = (rotacion_de_vector(derecha * cabeceo) @ rotacion_de_vector(anterior * ladeo)
               @ rotacion_de_vector(superior * giro) @ rot0)
        celda = np.round((P - centro) @ rot.T / CELDA_MM).astype(int) % n
        plana = np.ravel_multi_index(celda.T, n)
        corona = np.stack([np.bincount(plana, q, int(np.prod(n))).reshape(n)
                           for q in (N @ rot.T).T], axis=-1)
        puntos = fft.irfftn((espectro * np.conj(fft.rfftn(corona, axes=(0, 1, 2)))).sum(-1), n)
        puntos = puntos[tuple(slice(q) for q in forma)]
        cimas = np.argwhere(puntos == ndi.maximum_filter(puntos, 3))
        altura = puntos[tuple(cimas.T)]
        for c in np.argsort(-altura)[:12]:
            salen.append((float(altura[c]), rot, lo + cimas[c] * CELDA_MM - rot @ centro))
    salen.sort(key=lambda q: -q[0])
    elegidas: list[Pose] = []
    for _, rot, t in salen:
        if all(np.linalg.norm(rot @ centro + t - r @ centro - u) > APARTE_MM
               or np.trace(rot @ r.T) < 1 + 2 * np.cos(np.radians(APARTE_GRADOS))
               for r, u in elegidas):
            elegidas.append((rot, t))
        if len(elegidas) == ARRANQUES:
            break
    return elegidas


def icp_solo(e: Escaneo, donde: Donde) -> dict:
    """La pose del escaneo según un ICP corriente que busca su sitio él solo.

    Lo único que sabe de antemano es hacia dónde mira la boca, que sale de los códigos FDI, y dónde
    hay dientes en el CBCT, sin saber cuáles.
    """
    s, lo, hi = donde
    marco, motivo = anatomical_frame(e.V, e.fdi)
    if marco is None:
        raise ValueError(motivo)
    rot0 = pose_inicial(np.stack([marco.derecha, marco.anterior, marco.superior]))
    P, N, _ = bordes.corona_del_escaner(e.V, e.F, e.fdi)
    (p, n), (pf, nf) = ((P[c], N[c]) for c in (slice(None, None, max(1, len(P) // k))
                                               for k in (VERTICES_BUSQUEDA, VERTICES_AJUSTE)))
    pocos = aclara(s, GORDO_MM)
    gordo, fino = (Destino({0: q}, por_diente=False) for q in (pocos, s))
    ceros = np.zeros(len(pf))

    llegan = [icp(p, n, ceros[:len(p)], gordo, *pose, **DE_LEJOS)
              for pose in arranques(p, n, pocos, rot0, lo, hi)]
    llegan.sort(key=lambda q: -encaja(p, n, gordo, q, 0.8))
    finas = [icp(pf, nf, ceros, fino, *pose, **DE_CERCA) for pose in llegan[:FINALES]]
    cuanto = [encaja(pf, nf, fino, pose, CERCA_MM) for pose in finas]
    R, t = finas[int(np.argmax(cuanto))]
    return {"rotation": R, "translation": t, "fit": max(cuanto)}


# --------------------------------------------------------------------------- #
# Una persona
# --------------------------------------------------------------------------- #
def aparte(f: Callable[..., Any], *args: Any) -> Any:
    """Lo que devuelve `f`, hecho en otro proceso: al acabar, toda la memoria que pidió vuelve al
    sistema. Leer un CBCT gasta 2 GB, y registrar después, uno."""
    lee, escribe = FORK.Pipe(duplex=False)

    def hija() -> None:
        try:
            escribe.send((f(*args), None))
        except Exception as x:
            escribe.send((None, x))

    with LECTOR:
        p = FORK.Process(target=hija)
        p.start()
        escribe.close()
        try:
            dato, fallo = lee.recv()
        except EOFError:
            raise Cortado("se ha cortado leyendo un CBCT, quizá por falta de memoria") from None
        finally:
            p.join()
    if fallo is not None:
        raise fallo
    return dato


def lee_el_cbct(serie: cbct_agent.Serie, carpeta: Path) -> tuple[dict, Donde | None, Any]:
    """`(si salen las dos arcadas y cuánto se separan, el contorno de los dientes, lo que ingiere el
    programa)`. Lo primero se decide aquí, mirando solo el CBCT y antes de registrar nada."""
    try:
        boca = rp.entre_muelas(serie, SIGUE_MM) | {"arches": True}
    except (ValueError, IndexError) as x:
        boca = {"closed": None, "why": str(x), "arches": not isinstance(x, rp.SinArcadas)}
    try:
        donde = contorno(serie)
    except ValueError:
        donde = None
    return boca, donde, rp.ingiere(serie, carpeta)


def la_mitad(e: Escaneo, pares: bool) -> Escaneo:
    """El mismo escaneo, con números solo en los dientes pares, o solo en los impares."""
    return replace(e, fdi=np.where(e.fdi % 2 == (0 if pares else 1), e.fdi, 0))


def con_los_dos(ingerido: Any, donde: Donde | None, escaneos: dict[str, Escaneo], carpeta: Path
                ) -> dict[str, dict[str, dict]]:
    """Dónde pone cada escaneo el programa, con todos sus dientes y con los impares; dónde, el ICP
    con los pares; y `E`, en todas las coronas, también en las que uno de los dos no vio.

    Si con los impares no le bastan los dientes, el programa usa su ICP de siempre. Eso ya no es
    comparar dos registros distintos, y no hay `E`."""
    salida = {"own": rp.coloca(ingerido, escaneos, carpeta),
              "own_odd": rp.coloca(ingerido, {a: la_mitad(e, pares=False)
                                              for a, e in escaneos.items()}, carpeta),
              "icp_even": {}, "E": {}, "E_used": {}}
    for a, e in escaneos.items():
        inicio = time.perf_counter()
        try:
            if donde is None:
                raise ValueError("no se encuentra la dentadura")
            d = icp_solo(la_mitad(e, pares=True), donde)
        except (ValueError, IndexError) as x:
            d = {"exception": f"{type(x).__name__}: {x}"}
        salida["icp_even"][a] = d | {"seconds": round(time.perf_counter() - inicio, 1)}
        for clave, uno in (("E", "own_odd"), ("E_used", "own")):
            suya = salida[uno][a]
            if "rotation" in d and "rotation" in suya and suya["method"] == BORDES:
                salida[clave][a] = rp.desacuerdo(suya, d, e.coronas)
    return salida


def mira_persona(caso: str, otro: str, datos: Path, etiquetas: Path, tmp: Path) -> dict:
    """Todo lo de una persona: los dos registros, el hueco entre las muelas, `D` y el escaneo de
    otra. Y el suyo con el CBCT tal como viene, sin corregir el tamaño."""
    suyos, ajenos = ({a: rp.lee_escaneo(datos, etiquetas, quien, a) for a in ARCADAS}
                     for quien in (caso, otro))
    with TemporaryDirectory(dir=tmp) as carpeta:
        def lee() -> tuple:
            serie = rp.lee_nifti(datos / caso / f"{caso}_cbct.nii.gz")
            return *lee_el_cbct(rp.a_escala(serie, 1 / ESCALA_CBCT), Path(carpeta)), (
                rp.ingiere(serie, Path(carpeta)))

        boca, donde, ingerido, tal_cual = aparte(lee)
        salida: dict = {"mouth": boca, "scans_in_bite": rp.en_mordida(*suyos.values())}
        salida |= con_los_dos(ingerido, donde, suyos, Path(carpeta))
        salida["other_scan"] = rp.coloca(ingerido, ajenos, Path(carpeta))
        salida["own_as_is"] = rp.coloca(tal_cual, suyos, Path(carpeta))
    X = np.vstack([e.coronas for e in suyos.values()])
    if len(X) and all("rotation" in salida["own"][a] for a in ARCADAS):
        salida["D_own"] = rp.desacuerdo(*salida["own"].values(), X)
    if "right_mm" in boca and all(acepta(salida["own"][a]) for a in ARCADAS):
        try:
            entre = rp.hueco_de_los_escaneos(suyos, salida["own"])
            salida["gap"] = {q: [boca[f"{q}_mm"], entre[f"{q}_mm"]] for q in ("right", "left")}
        except ValueError as x:
            salida["gap"] = {"why": str(x)}
    return salida


def escribe(ruta: Path, que: dict) -> None:
    """El JSON, entero o nada: el que ya está no se vuelve a medir."""
    ruta.with_suffix(".tmp").write_text(
        json.dumps(_a_json(que), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    ruta.with_suffix(".tmp").replace(ruta)


def mide_persona(caso: str, otro: str, datos: Path, etiquetas: Path, destino: Path, commit: str
                 ) -> str:
    """Lo de una persona, en un JSON. Si ya está, no se repite."""
    ruta = destino / f"{caso}.json"
    if ruta.is_file():
        return caso
    inicio = time.perf_counter()
    salida = {"person": caso, "other": otro, "commit": commit}
    try:
        salida |= mira_persona(caso, otro, datos, etiquetas, destino)
    except Cortado:
        raise  # un fallo de la máquina no cuenta: esa persona se repite
    except Exception as x:  # un fichero que no se puede leer cuenta en contra, y se dice cuál
        nada = dict.fromkeys(ARCADAS, {"exception": f"{type(x).__name__}: {x}"})
        salida |= {"mouth": {"closed": None, "why": "no se ha podido mirar", "arches": None},
                   "scans_in_bite": False, "E": {}, "E_used": {},
                   **dict.fromkeys(("own", "own_odd", "icp_even", "other_scan", "own_as_is"), nada)}
    escribe(ruta, salida | {"seconds": round(time.perf_counter() - inicio, 1)})
    return caso


# --------------------------------------------------------------------------- #
# Donde se sabe el error de verdad
# --------------------------------------------------------------------------- #
def simulado(carpeta: Path, nombre: str) -> Escaneo:
    stl, V, fdi = lee_simulado(carpeta, nombre)
    return Escaneo(stl, V, np.asarray(read_mesh(stl)["faces"]), fdi)


def a_media_corona(serie: cbct_agent.Serie, z: np.ndarray, arcada: str, falta: str
                   ) -> cbct_agent.Serie:
    """Un CBCT que se acaba por la mitad de las coronas de una arcada. Le faltan sus cúspides, y con
    ellas la otra arcada, o le faltan sus raíces. `z` es a qué altura están esas coronas."""
    medio, arriba = np.median(z), (arcada == "upper") == (falta == "cuspides")
    dentro = np.flatnonzero(serie.z >= medio if arriba else serie.z <= medio)
    return cbct_agent.recorta_serie(serie, int(dentro[0]), int(dentro[-1]) + 1)


def mide_simulado(carpeta: Path, otra: Path, destino: Path, falta: str) -> str:
    """Lo mismo en un paciente simulado, y a cuánto de su sitio deja las coronas cada registro. Con
    el CBCT entero, también los escaneos de otro. Con `falta`, cada arcada va con un CBCT que se
    acaba por medio de sus coronas, y le falta eso."""
    quien = f"{carpeta.parent.name}-{carpeta.name}"
    ruta = destino / f"{quien}{'-sin-' + falta if falta else ''}.json"
    if ruta.is_file():
        return ruta.name
    suyos, ajenos = ({a: simulado(c, n) for a, n in SIMULADAS.items()} for c in (carpeta, otra))
    with np.load(carpeta / "verdad.npz") as z:
        corona = {a: z[f"{n}_fdi"] > 0 for a, n in SIMULADAS.items()}
        sitio = {a: z[f"{n}_sitio"][corona[a]].astype(np.float64) for a, n in SIMULADAS.items()}
    salida: dict = {"patient": quien, "missing": falta, "mouth": [], "own_scan": {},
                    "other_scan": {}, "error": {}}
    with TemporaryDirectory(dir=destino) as tmp:
        for cuales in [(a,) for a in ARCADAS] if falta else [ARCADAS]:
            def lee(cuales: tuple = cuales) -> tuple:
                serie = cbct_agent._read_series(carpeta / "serie")
                if falta:
                    serie = a_media_corona(serie, sitio[cuales[0]][:, 2], cuales[0], falta)
                return lee_el_cbct(serie, Path(tmp))

            boca, donde, ingerido = aparte(lee)
            salida["mouth"].append(boca)
            suyo = con_los_dos(ingerido, donde, {a: suyos[a] for a in cuales}, Path(tmp))
            for clave, dicen in suyo.items():
                salida["own_scan"].setdefault(clave, {}).update(dicen)
            if not falta:
                salida["other_scan"] = con_los_dos(ingerido, donde, ajenos, Path(tmp))
    for clave, a in product(("own", "own_odd", "icp_even"), ARCADAS):
        dice = salida["own_scan"][clave][a]
        if "rotation" in dice:
            d = np.linalg.norm(rp.lleva(dice, suyos[a].V[corona[a]]) - sitio[a], axis=1)
            salida["error"].setdefault(clave, {})[a] = {
                "median_mm": float(np.median(d)), "max_mm": float(d.max())}
    escribe(ruta, salida)
    return ruta.name


def relacion(filas: list[dict]) -> str:
    """`E` frente al error de verdad del registro entero, que es el que se usa."""
    def rango(v: np.ndarray) -> str:
        return f"{np.median(v):.2f} ({v.min():.2f}-{v.max():.2f})" if len(v) else "—"

    lineas = ["| CBCT | Acepta | Lo que se equivoca, de mediana | En el peor punto | `E`, en el "
              "peor punto |", "|---|---|---|---|---|"]
    error, e, aceptados = (np.array(q) for q in zip(*(
        (list(x["error"]["own"][a].values()),
         x["own_scan"]["E"].get(a, {"max_mm": np.nan})["max_mm"], acepta(x["own_scan"]["own"][a]))
        for x in filas for a in x["error"]["own"]), strict=True))
    cual = np.array([x["missing"] for x in filas for _ in x["error"]["own"]])
    for falta in sorted(set(cual)):
        suyos = (cual == falta) & aceptados
        lineas.append(f"| {FALTA[falta]} | {suyos.sum()} de "
                      f"{2 * sum(x['missing'] == falta for x in filas)} | "
                      + " | ".join(map(rango, (*error[suyos].T, e[suyos & ~np.isnan(e)]))) + " |")
    cuadra, mal = e <= E_PEOR_MM, error[:, 1] > rp.PEOR_PUNTO_MM
    otros = np.array([x["max_mm"] for f in filas for x in f["other_scan"].get("E", {}).values()])
    return "\n".join((
        *lineas, "", "Aceptados o no:",
        f"- Con `E` de {E_PEOR_MM} mm o menos en todos los puntos hay {cuadra.sum()}. El que más "
        f"se equivoca, {error[cuadra, 0].max():.2f} mm de mediana y {error[cuadra, 1].max():.2f} "
        "en el peor punto.",
        f"- Con algún punto a más de {rp.PEOR_PUNTO_MM} mm de su sitio hay {mal.sum()}, y el "
        f"programa acepta {(mal & aceptados).sum()}. `E` pasa de {E_PEOR_MM} en "
        f"{(mal & (e > E_PEOR_MM)).sum()}, y en {(mal & np.isnan(e)).sum()} no hay `E`.",
        f"- Sin `E`, {np.isnan(e).sum()}.",
        f"- Con el escaneo de otro, {len(otros)}: `E` va de {otros.min():.2f} a {otros.max():.2f} "
        f"mm en el peor punto, y pasa de {E_PEOR_MM} en {(otros > E_PEOR_MM).sum()}."))


# --------------------------------------------------------------------------- #
# El resumen
# --------------------------------------------------------------------------- #
def acepta(dice: dict) -> bool:
    """Si el programa da una pose y se fía algo de ella."""
    return vale(dice) and dice["confidence"] > 0


def rechaza(dice: dict) -> bool:
    """Si el programa dice que no se fía nada. Un escaneo que no se ha podido ni mirar no cuenta
    como rechazado."""
    return dice.get("confidence") == 0


def cifras_de_e(e: list[dict]) -> dict | None:
    """Las cifras de `E` en un grupo de escaneos."""
    if not e:
        return None
    mediana, peor, plano, alto = (
        np.array([x[q] for x in e]) for q in ("median_mm", "max_mm", "flat_mm", "up_mm"))
    return {"scans": len(e), "median_mm": float(np.median(mediana)),
            "median_interval_mm": rp._intervalo(mediana),
            "range_mm": [float(mediana.min()), float(mediana.max())],
            "worst_median_mm": float(np.median(peor)), "worst_mm": float(peor.max()),
            "flat_mm": float(np.median(plano)), "up_mm": float(np.median(np.abs(alto)))}


def cifras_del_hueco(filas: list[dict]) -> dict | None:
    """El hueco entre las muelas de cada lado, donde en el CBCT se ve bien: el que dejan los
    escaneos menos el que se ve."""
    lados = np.array([v for x in filas for q, v in x.get("gap", {}).items() if q != "why"])
    if not len(lados):
        return None
    lados = lados[lados[:, 0] >= rp.HUECO_A_LA_VISTA_MM]
    d = lados[:, 1] - lados[:, 0]
    return {"sides": len(d), "median_mm": float(np.median(d)), "within": int(
        (np.abs(d) <= HUECO_MM).sum()), "worst_mm": float(np.abs(d).max())}


def tamano(dice: dict) -> float | None:
    """Cuántas veces más grande que el escaneo ve el programa el CBCT. Si no lo sabe, `None`."""
    escala = dice.get("report", {}).get("scale")
    return None if escala is None else escala["cbct_over_scan"]


def dice_el_tamano(dice: dict) -> bool:
    """Si el programa dice que el CBCT y el escaneo no miden lo mismo."""
    k = tamano(dice)
    return k is not None and abs(k - 1) > bordes.ESCALA_MAXIMA


def queda_fuera(x: dict) -> float:
    """Qué parte de las coronas queda fuera del CBCT donde pone el programa el escaneo, en la arcada
    que más. Lo dice él desde la versión 0.7.0."""
    return max((x["own"][a].get("report") or {}).get("crowns_cut_off") or 0.0 for a in ARCADAS)


def resume(filas: list[dict]) -> dict:
    """Las cifras y los criterios. A nadie se le quita por lo que salga.

    Donde el CBCT no trae enteras las dos arcadas, rechazar es lo que toca. Esas personas se apartan
    de C1 a C4, y quién es se decide mirando solo el CBCT. Al lado va la cuenta con todas. Las que
    tienen coronas fuera del CBCT según la pose se dicen aparte, y no se quitan de ninguna cuenta.

    Un escaneo suyo que el programa no acepta cuenta en contra en C4. Uno que acepta y del que no
    hay `E` cuenta en contra en C2. Un criterio es `None` si no están todas las personas.
    """
    def de(grupo: list[dict]) -> tuple[list[tuple[dict, str]], list[tuple[dict, str]]]:
        escaneos = [(x, a) for x in grupo for a in ARCADAS]
        return escaneos, [(x, a) for x, a in escaneos if acepta(x["own"][a])]

    def juntos(quienes: list[tuple[dict, str]]) -> int:
        return sum(a in x["E"] and x["E"][a]["max_mm"] <= E_PEOR_MM for x, a in quienes)

    (todos, todos_aceptados), (escaneos, aceptados) = de(filas), de(
        [x for x in filas if x["mouth"]["arches"] is not False])
    rechazados = sum(rechaza(x["other_scan"][a]) for x, a in todos)
    e = cifras_de_e([x["E"][a] for x, a in aceptados if a in x["E"]])
    hueco, estan = cifras_del_hueco(filas), len(filas) == PERSONAS
    tal_cual = [x["own_as_is"][a] for x, a in escaneos if "own_as_is" in x]
    acepta_tal_cual = [dice for dice in tal_cual if acepta(dice)]
    mide = [k for k in map(tamano, acepta_tal_cual) if k is not None]
    return {
        "commits": sorted({x["commit"] for x in filas}), "people": len(filas), "E": e,
        "E_used": cifras_de_e([x["E_used"][a] for x, a in aceptados if a in x["E_used"]]),
        "no_E": [f"{x['person']} {a}" for x, a in todos_aceptados if a not in x["E"]],
        "apart": {f"{x['person']} {a}": x["E"][a]["max_mm"] for x, a in todos_aceptados
                  if a in x["E"] and x["E"][a]["max_mm"] > E_PEOR_MM},
        "gap": hueco,
        "without_arches": [x["person"] for x in filas if x["mouth"]["arches"] is False],
        "cut_off": {x["person"]: queda_fuera(x) for x in filas if queda_fuera(x) > FUERA},
        "refused": [f"{x['person']} {a}" for x, a in todos if not acepta(x["own"][a])],
        "other_not_refused": [f"{x['person']} {a}" for x, a in todos
                              if not rechaza(x["other_scan"][a])],
        "errors": [x["person"] for x in filas if any(
            "exception" in r for k in ("own", "other_scan") for r in x[k].values())],
        "D": rp.cifras_de_d([x["D_own"] for x in filas if rp.se_juzga(x)]),
        # Con el CBCT tal como viene, sin corregir: cuántos acepta y en cuántos dice lo del tamaño.
        "as_is": {"accepted": len(acepta_tal_cual), "of": len(tal_cual),
                  "says_size": sum(map(dice_el_tamano, tal_cual)),
                  "says_size_accepted": sum(map(dice_el_tamano, acepta_tal_cual)),
                  "cbct_over_scan": float(np.median(mide)) if mide else None},
        "says_size": sum(dice_el_tamano(x["own"][a]) for x, a in escaneos),
        "criteria": {
            "C1": {"met": e["median_mm"] <= E_MEDIANA_MM if estan and e else None,
                   "median_mm": e["median_mm"] if e else None},
            "C2": {"met": juntos(aceptados) >= CASI_TODOS * len(aceptados) if estan else None,
                   "count": juntos(aceptados), "of": len(aceptados),
                   "all": [juntos(todos_aceptados), len(todos_aceptados)]},
            "C3": {"met": hueco["within"] >= HUECO_PARTE * hueco["sides"]
                   if estan and hueco else None,
                   "count": hueco["within"] if hueco else 0, "of": hueco["sides"] if hueco else 0},
            "C4": {"met": len(aceptados) >= CASI_TODOS * len(escaneos) if estan else None,
                   "count": len(aceptados), "of": len(escaneos),
                   "all": [len(todos_aceptados), len(todos)]},
            "C5": {"met": rechazados >= CASI_TODOS * len(todos) if estan else None,
                   "count": rechazados, "of": len(todos)}},
        "seconds_median": float(np.median([x["seconds"] for x in filas]))}


def informe_md(r: dict, filas: list[dict]) -> str:
    """Las tablas que van a la nota."""
    c, e, e_used, hueco, d = r["criteria"], r["E"], r["E_used"], r["gap"], r["D"]
    lineas = [f"Medido con el código de {', '.join(f'`{q}`' for q in r['commits'])}: "
              f"{r['people']} personas.", "", "| Criterio | ¿Se cumple? | |", "|---|---|---|"]
    textos = {
        "C1": f"`E` mediana de {E_MEDIANA_MM:.2f} mm como mucho",
        "C2": f"ningún punto a más de {E_PEOR_MM} mm, en 95 de cada 100 escaneos aceptados",
        "C3": f"el hueco entre las muelas, a {HUECO_MM} mm como mucho del que se ve, en "
              f"{100 * HUECO_PARTE:.0f} de cada 100 lados",
        "C4": "sus escaneos, aceptados, en 95 de cada 100",
        "C5": "los de otra persona, rechazados, en 95 de cada 100"}
    si = {True: "sí", False: "no", None: "no se juzga"}
    for k, texto in textos.items():
        cuantos = (f"{c[k]['count']} de {c[k]['of']}" if "count" in c[k] else
                   f"{e['median_mm']:.2f} mm" if e else "")
        lineas.append(f"| {k} · {texto} | {si[c[k]['met']]} | {cuantos} |")
    lineas += ["", "| Escaneos aceptados | Cuántos | Mediana (mm) | Del que menos al que más | "
               "Peor punto: mediana y peor escaneo | En horizontal | En vertical |",
               "|---|---|---|---|---|---|---|"]
    for nombre, q in (("`E`: programa con impares, ICP con pares", e),
                      ("Programa con todos, ICP con pares", e_used)):
        if q:
            lineas.append("| {} | {} | {:.3f} ({:.3f}-{:.3f}) | {:.2f}-{:.2f} | {:.2f} y {:.2f} | "
                          "{:.2f} | {:.2f} |".format(
                              nombre, q["scans"], q["median_mm"], *q["median_interval_mm"],
                              *q["range_mm"], q["worst_median_mm"], q["worst_mm"], q["flat_mm"],
                              q["up_mm"]))
    lineas += ["", "CBCT sin las dos arcadas enteras, apartados de C1 a C4: "
               f"{', '.join(r['without_arches']) or 'ninguno'}. Con ellos, C2 sería "
               "{} de {}, y C4, {} de {}.".format(*c["C2"]["all"], *c["C4"]["all"]),
               f"Con más de un {100 * FUERA:.0f} % de las coronas fuera del CBCT, sin quitarlas de "
               f"ninguna cuenta: {', '.join(r['cut_off']) or 'ninguna'}.",
               f"Con el tamaño corregido dice que no miden lo mismo en {r['says_size']} de "
               f"{c['C4']['of']}."]
    if (q := r["as_is"])["cbct_over_scan"]:
        lineas.append(f"Con el CBCT tal como viene acepta {q['accepted']} de {q['of']} escaneos "
                      f"suyos, y según ellos mide {q['cbct_over_scan']:.3f} veces lo que el "
                      "escaneo, de mediana. Dice que no miden lo mismo en "
                      f"{q['says_size_accepted']} de esos, y en "
                      f"{q['says_size'] - q['says_size_accepted']} de los que rechaza.")
    if hueco:
        lineas.append(f"Hueco entre las muelas, en {hueco['sides']} lados: entre los escaneos hay "
                      f"{hueco['median_mm']:+.2f} mm, de mediana; el que más se aparta, "
                      f"{hueco['worst_mm']:.2f}.")
    if d:
        lineas.append("`D`, en {} personas que mordían: {:.2f} mm de mediana, y {} con algún punto "
                      "a más de {} mm.".format(d["people"], d["median_mm"],
                                               d["people"] - d["within"], rp.PEOR_PUNTO_MM))
    for frase, quien in (
            (f"Aceptados con algún punto a más de {E_PEOR_MM} mm",
             [f"{q} ({mm:.2f})" for q, mm in r["apart"].items()]),
            ("Aceptados sin `E`", r["no_E"]), ("Suyos que no acepta", r["refused"]),
            ("De otra persona que no rechaza", r["other_not_refused"]),
            ("Personas en las que algo se ha roto", r["errors"])):
        lineas.append(f"{frase}: {', '.join(quien) or 'ninguno'}.")
    lineas += ["", "| Persona | `E` arriba y abajo (mm) | Su peor punto | Hueco en el CBCT, der. e "
               "izq. | Entre los escaneos | `D` |", "|---|---|---|---|---|---|"]
    for x in filas:
        por = [" y ".join(f"{x['E'][a][q]:.2f}" if a in x["E"] else "—" for a in ARCADAS)
               for q in ("median_mm", "max_mm")]
        g, m = x.get("gap", {}), x["mouth"]
        ve, queda = (" y ".join(f"{g[q][k]:.2f}" for q in ("right", "left"))
                     if "right" in g else "—" for k in (0, 1))
        ve = ve if "right" in g else m.get("why", "—")
        lineas.append("| {} | {} | {} | {} | {} | {} |".format(
            x["person"], *por, ve, queda,
            f"{x['D_own']['median_mm']:.2f}" if rp.se_juzga(x) else "—"))
    return "\n".join(lineas) + "\n"


def llegan(casos: list[str], datos: Path, etiquetas: Path, horas: float
           ) -> Iterator[tuple[str, str]]:
    """`(persona, la siguiente del sorteo)`, según están sus ficheros y sus números. Espera a los
    que faltan `horas` como mucho, para poder medir mientras se baja y se numera."""
    faltan, hasta = list(zip(casos, casos[1:] + casos[:1], strict=True)), time.time() + 3600 * horas
    while faltan:
        no_estan = {c: rp.que_falta([c], datos, etiquetas) for c in casos}
        listos = [q for q in faltan if not any(any(no_estan[c]) for c in q)]
        yield from listos
        faltan = [q for q in faltan if q not in listos]
        if faltan and time.time() > hasta:
            que = [f for c, _ in faltan for cual in no_estan[c] for f in cual]
            raise SystemExit(f"⚠ no están: {', '.join(que)}")
        if faltan:
            time.sleep(ESPERA_S)


def avisa(hecha: Future) -> None:
    print(f"{datetime.now():%H:%M} {hecha.exception() or hecha.result()}", flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    orden = ap.add_subparsers(dest="orden", required=True)
    m = orden.add_parser("mide", help="Mide a las personas de un grupo del sorteo.")
    m.add_argument("grupo", choices=("diseno", "examen", "reserva"))
    m.add_argument("--espera", type=float, default=0.0, metavar="HORAS",
                   help="Lo que se espera a quien todavía no se ha bajado o numerado.")
    m.add_argument("--datos", type=Path, default=rp.DATOS)
    m.add_argument("--etiquetas", type=Path, default=rp.ETIQUETAS)
    q = orden.add_parser("simulados", help="Lo mismo donde se sabe el error de verdad.")
    q.add_argument("pacientes", type=Path, nargs="+")
    q.add_argument("--falta", choices=sorted(filter(None, FALTA)), default="",
                   help="El CBCT se acaba por medio de las coronas, y esto no lo trae.")
    for p in (m, q):
        p.add_argument("--salida", type=Path, required=True)
        p.add_argument("--procesos", type=int, default=1)
    r = orden.add_parser("resume", help="Las tablas y los criterios de una carpeta ya medida.")
    r.add_argument("salida", type=Path)
    args = ap.parse_args(argv)
    args.salida.mkdir(parents=True, exist_ok=True)
    if args.orden == "simulados":
        grupo = args.pacientes
        with ProcessPoolExecutor(args.procesos, mp_context=FORK) as ex:
            list(ex.map(mide_simulado, grupo, grupo[1:] + grupo[:1],
                        [args.salida] * len(grupo), [args.falta] * len(grupo)))
        print(relacion([json.loads(p.read_text()) for p in sorted(args.salida.glob("*.json"))]))
        return 0
    if args.orden == "mide":
        ejecucion = registro_ejecucion(sys.argv if argv is None else argv, 0)
        codigo = ejecucion["code"]
        commit = codigo["git_head"][:10] + (" con cambios" if codigo["git_dirty"] else "")
        casos = json.loads(rp.SORTEO.read_text(encoding="utf-8"))[args.grupo]
        hechas = []
        with ProcessPoolExecutor(args.procesos, mp_context=FORK) as ex:
            for caso, otro in llegan(casos, args.datos, args.etiquetas, args.espera):
                hechas.append(ex.submit(mide_persona, caso, otro, args.datos, args.etiquetas,
                                        args.salida, commit))
                hechas[-1].add_done_callback(avisa)
        for hecha in hechas:
            hecha.result()  # si la máquina ha fallado en alguna, aquí se ve, y se vuelve a lanzar
        ejecucion["finished_at"] = datetime.now(UTC).isoformat()
        escribe_registro(ejecucion, args.salida)
    filas = [json.loads(p.read_text(encoding="utf-8"))
             for p in sorted(args.salida.glob(rp.PERSONA_JSON))]
    resumen = resume(filas)
    texto = informe_md(resumen, filas)
    for nombre, que in (("resumen.json", json.dumps(resumen, indent=2) + "\n"),
                        ("resumen.md", texto)):
        (args.salida / nombre).write_text(que, encoding="utf-8")
    print(texto)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
