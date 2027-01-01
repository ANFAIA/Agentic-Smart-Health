#!/usr/bin/env python
"""registro_entre_cbct.py — registra un CBCT sobre otro del mismo paciente.

    uv run python scripts/registro_entre_cbct.py \\
        --cbct1 DIR_SERIE_1 --cbct2 DIR_SERIE_2 --arcada upper --salida DIR

Da la transformación CBCT₂→CBCT₁. Hace falta para comparar lo que un mismo escaneo dice
sobre dos CBCT, o las dos series entre sí, y no sale de ningún escáner.

**Qué hace.**

1. De cada CBCT toma el contorno de las coronas de la arcada, corte a corte
   (`contorno_de_corona`), alrededor de la altura a la que se concentra el esmalte
   (`perfil_de_esmalte`). Nada más se lee del volumen.
2. **Arranque**: sin girar, porque los dos están en los ejes del paciente que fija el DICOM,
   y con la traslación que hace coincidir el centroide de los contornos en planta y las dos
   alturas de esmalte. Un solo arranque, sin azar.
3. **Ajuste**: ICP punto a plano recortado (`TRIM`) del contorno de CBCT₂ al de CBCT₁, con
   las normales del DESTINO, hasta que el paso mueve menos de `TOL_MM`.
4. **Dejar fuera un sextante** cada vez (los dientes de la izquierda, los de delante o los de la
   derecha) y reajustar desde la solución. Cuánto se mueve dice si el ajuste cuelga de una
   zona; los dientes que se han movido entre las dos adquisiciones lo disparan.

⚠️ **Las normales son 3-D, aunque el contorno sea de un corte.** La normal del contorno está en
el plano del corte. Con TODAS las normales del destino horizontales, la columna de la
traslación vertical de JᵀWJ es cero: `paso_punto_plano` (mínimos cuadrados de norma mínima) no
mueve nunca t_z, la altura queda fijada por el arranque y dejar fuera un sextante no la mueve. Eso
no es precisión: es una dirección que el ajuste no ve presentada como si estuviera medida. Por
defecto (`NORMALES = "pca"`) la normal se estima en 3-D por PCA de los `K_NORMAL` vecinos del
contorno, que abarcan varios cortes y ven la pendiente de la pared; el signo se toma de la
normal 2-D. Donde los vecinos caen en un solo corte, se usa la 2-D con z = 0 y se cuenta.
`--normales plano` las usa todas así, para ver la diferencia; el condicionamiento de la
traslación va siempre al informe.

**Lo que no hace.**

- No comprueba que los dos CBCT sean del mismo paciente ni de la misma visita: eso lo
  dice `scripts/inventario_series_cbct.py` y lo juzga una persona.
- No es un TRE: un sesgo común a los dos contornos (el umbral, el medio paso del borde)
  se cancela.
- Es rígido: si los dientes se han movido entre las adquisiciones, ninguna pose encaja
  todas las piezas, y eso es lo que se ve al dejar fuera un sextante, no lo que corrige.
- Si los campos de visión difieren mucho, la cobertura (`coverage`) lo dice.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

RAIZ = Path(__file__).resolve().parent.parent
for _src in sorted(RAIZ.glob("packages/*/src")):
    sys.path.insert(0, str(_src))
sys.path.insert(0, str(RAIZ / "apps/agent-orchestrator/src"))
sys.path.insert(0, str(RAIZ / "scripts"))

from fusion_agents.marco import EJES_LPS  # noqa: E402
from fusion_agents.preparacion import HU_ARBITRO  # noqa: E402
from fusion_agents.registration import (  # noqa: E402
    DEFAULT_OVERLAP_MM,
    informacion_6dof,
    paso_punto_plano,
)

RESUMEN_EN = "Registers one CBCT onto another of the same patient with point-to-plane ICP."

MAX_PRIMITIVAS = 1_500_000
"""Cuántas gaussianas se guardan de cada CBCT, como mucho."""

# --- el contorno de las coronas ---------------------------------------------- #
HU_ESMALTE = HU_ARBITRO
UMBRAL_CONTORNO = 1400.0
LOSA_MM = (-4.0, 14.0)
"""Alturas que se miran, desde la del esmalte hacia la raíz de la arcada. Caben las coronas
aunque la boca esté inclinada unos 10° y la altura se haya tomado 2 mm más allá."""
RADIO_ESMALTE_MM = 1.5
"""Un punto de contorno es de corona si en su corte hay esmalte a menos de esto: el grosor del
esmalte en la pared de una corona (1–2,5 mm) más un vóxel. Lo demás es raíz o hueso."""
MINIMO_CONTORNO = 500

# --- la altura del esmalte --------------------------------------------------- #
SUAVIZADO_PERFIL_MM = 1.0
SEPARACION_PICOS_MM = 3.0
"""Dos picos más juntos que esto son de la misma arcada."""
PICO_SECUNDARIO_RELATIVO = 0.25
"""Por debajo de esta fracción del primero, el segundo pico no es la otra arcada: unas pocas
gaussianas sueltas sobre un perfil casi vacío también dan un máximo."""
VALLE_RELATIVO = 0.75

# --- el ajuste --------------------------------------------------------------- #
TRIM = 0.8
ITERACIONES = 200
TOL_MM = 1e-4
TOPE_PASO = (math.radians(5.0), 2.0)
CORRESPONDENCIAS_MINIMAS = 100
ANGULO_MAX_GRADOS = 30.0
"""Dos CBCT del mismo paciente no salen más girados que esto: si sale, no es esa pose."""

NORMALES = "pca"
"""Cómo se lleva a 3-D la normal del contorno destino: `pca` (por defecto) o `plano` (la
2-D con z = 0, que deja la altura sin medir; ver el módulo)."""

K_NORMAL = 16
"""Vecinos 3-D para la PCA de la normal: con cortes de 0,3–0,6 mm y puntos de borde cada
~0,3 mm, 16 vecinos abarcan dos o tres cortes."""

SEPARACION_Z_MIN_MM = 0.05
"""Si los vecinos no se separan al menos esto en z, están en un corte y la PCA no ve la
pendiente: se usa la normal 2-D."""

ANGULO_SEXTANTE_GRADOS = 35.0
"""Un punto es del sextante anterior si su dirección en planta desde el centroide del contorno
está a menos de esto del eje anterior (≈ los caninos)."""

MINIMO_GRUPO = 200
"""Un sextante con menos puntos de destino que esto no se deja fuera: su reajuste no se
distinguiría del de no quitar nada."""

TOL_COBERTURA_MM = DEFAULT_OVERLAP_MM


# --------------------------------------------------------------------------- #
def perfil_de_esmalte(z: np.ndarray) -> dict[str, Any]:
    """Perfil de la altura del esmalte: uno o dos picos, y dónde.

    Se cuenta el esmalte **por corte** y se suaviza con un núcleo gaussiano normalizado por los
    cortes que hay cerca (Nadaraya–Watson). Un histograma de anchura fija no sirve: con cortes
    cada 0,3–0,4 mm unas casillas reciben dos cortes y otras ninguno, y salen picos de muestreo;
    y en una serie con huecos, los huecos parecerían valles.
    """
    zs, cuenta = np.unique(np.round(np.asarray(z, dtype=np.float64), 3), return_counts=True)
    rejilla = np.arange(zs.min(), zs.max() + 1e-9, 0.1)
    k = np.exp(-0.5 * ((rejilla[:, None] - zs[None]) / SUAVIZADO_PERFIL_MM) ** 2)
    perfil = (k @ cuenta) / np.maximum(k.sum(axis=1), 1e-300)
    picos = [
        i for i in range(1, len(perfil) - 1)
        if perfil[i] >= perfil[i - 1] and perfil[i] > perfil[i + 1]
    ]
    picos = sorted(picos, key=lambda i: -perfil[i])
    salida: dict[str, Any] = {"mode_mm": round(float(rejilla[int(np.argmax(perfil))]), 2),
                              "bimodal": False}
    segundo = next(
        (j for j in picos[1:] if abs(rejilla[j] - rejilla[picos[0]]) >= SEPARACION_PICOS_MM),
        None,
    )
    if segundo is None:
        return salida
    salida["second_peak_ratio"] = round(float(perfil[segundo] / perfil[picos[0]]), 4)
    if perfil[segundo] < PICO_SECUNDARIO_RELATIVO * perfil[picos[0]]:
        return salida | {"second_peak_ignored_mm": round(float(rejilla[segundo]), 2)}
    a, b = sorted((picos[0], segundo))
    valle = a + int(np.argmin(perfil[a : b + 1]))
    return salida | {
        "bimodal": bool(perfil[valle] < VALLE_RELATIVO * min(perfil[a], perfil[b])),
        "peaks_mm": [round(float(rejilla[a]), 2), round(float(rejilla[b]), 2)],
        "valley_mm": round(float(rejilla[valle]), 2),
        "valley_ratio": round(float(perfil[valle] / min(perfil[a], perfil[b])), 3),
    }


def contorno_de_corona(
    centros: np.ndarray, hu: np.ndarray, altura: float, arcada: str
) -> tuple[np.ndarray, np.ndarray]:
    """`(P, N2)`: el borde de las coronas de la arcada, corte a corte, y su normal hacia fuera en
    el plano del corte.

    Es borde el punto por encima de `UMBRAL_CONTORNO` al que en su corte le falta algún vecino de
    la rejilla. Ese punto está DENTRO del diente, así que se lleva hacia fuera, contra la media de
    los vecinos que sí son diente. Con la vecindad de 8, en una pared de normal (nx, ny) los
    puntos de borde quedan a profundidades uniformes en [0, (|nx|+|ny|)·paso): de ahí el medio
    paso multiplicado por |nx|+|ny|.
    """
    abajo, arriba = LOSA_MM if arcada == "upper" else (-LOSA_MM[1], -LOSA_MM[0])
    z = np.round(centros[:, 2], 3)
    h = centros[:, 2] - altura
    en_losa = (h >= abajo) & (h <= arriba)
    puntos, normales = [np.empty((0, 3))], [np.empty((0, 2))]
    for corte in np.unique(z[en_losa]):
        suyos = en_losa & (z == corte)
        duro, esmalte = (centros[suyos & (hu >= u)] for u in (UMBRAL_CONTORNO, HU_ESMALTE))
        if len(duro) < 10 or len(esmalte) == 0:
            continue
        arbol = cKDTree(duro[:, :2])
        paso = float(np.median(arbol.query(duro[:, :2], k=2)[0][:, 1]))
        # Con radio 1,5 pasos entran los 8 vecinos de la rejilla y el propio punto.
        vecinos = arbol.query_ball_point(duro[:, :2], r=1.5 * paso)
        borde = np.flatnonzero([len(v) < 9 for v in vecinos])
        if len(borde) == 0:
            continue
        fuera = np.array([duro[i, :2] - duro[vecinos[i], :2].mean(0) for i in borde])
        largo = np.linalg.norm(fuera, axis=1, keepdims=True)
        fuera = np.divide(fuera, largo, out=np.zeros_like(fuera), where=largo > 1e-9)
        p = duro[borde]
        p[:, :2] += (0.5 * paso * np.abs(fuera).sum(axis=1))[:, None] * fuera
        corona = cKDTree(esmalte[:, :2]).query(p[:, :2])[0] <= RADIO_ESMALTE_MM
        puntos.append(p[corona])
        normales.append(fuera[corona])
    return np.vstack(puntos), np.vstack(normales)


@dataclass(frozen=True, eq=False)
class Variante:
    """El contorno de las coronas de un CBCT, mirado alrededor de una de sus alturas."""

    ancla: float            # desde el pico del esmalte, mm
    altura: float           # en el DICOM, mm
    P: np.ndarray
    N2: np.ndarray          # su normal 2-D hacia fuera


@dataclass(frozen=True, eq=False)
class CbctPreparado:
    """Lo que el registro entre CBCT lee de un volumen."""

    variantes: tuple[Variante, ...]
    informe: dict


def prepara(centros: np.ndarray, hu: np.ndarray, arcada: str) -> CbctPreparado:
    """El contorno de las coronas de un CBCT: uno por cada altura donde puede estar la mordida.

    Si el esmalte forma un pico, la mordida está en él. Si forma dos, uno por arcada, puede
    estar también en el valle entre ellos, y el perfil no dice en cuál: cada altura da su
    contorno y `registra_entre_cbct` prueba las combinaciones.
    """
    centros, hu = np.asarray(centros, dtype=np.float64), np.asarray(hu)
    esmalte = centros[hu >= HU_ESMALTE]
    if len(esmalte) < MINIMO_CONTORNO:
        raise ValueError(f"solo {len(esmalte)} gaussianas de esmalte (HU ≥ {HU_ESMALTE:.0f}): no "
                         "hay con qué situar las coronas")
    perfil = perfil_de_esmalte(esmalte[:, 2])
    pico = perfil["mode_mm"]
    anclas = [0.0]
    if perfil["bimodal"]:
        anclas.append(round(float(perfil["valley_mm"] - pico), 3))
    variantes = []
    for ancla in anclas:
        P, N2 = contorno_de_corona(centros, hu, pico + ancla, arcada)
        if len(P) >= MINIMO_CONTORNO:
            variantes.append(Variante(ancla=ancla, altura=pico + ancla, P=P, N2=N2))
    if not variantes:
        raise ValueError("no hay bastante contorno de corona en este CBCT")
    return CbctPreparado(tuple(variantes), {"enamel_profile": perfil, "anchors_mm": anclas})


def normales_3d(P: np.ndarray, N2: np.ndarray, modo: str = NORMALES) -> tuple[np.ndarray, dict]:
    """`(N3, informe)`: la normal 3-D de cada punto de contorno. Ver el módulo."""
    P = np.asarray(P, dtype=np.float64)
    elevada = np.c_[N2, np.zeros(len(N2))]
    elevada /= np.maximum(np.linalg.norm(elevada, axis=1, keepdims=True), 1e-300)
    if modo == "plano":
        return elevada, {"mode": "plano", "fraction_2d": 1.0}
    if modo != "pca":
        raise ValueError(f"modo de normales desconocido: {modo!r} (pca o plano)")
    _, j = cKDTree(P).query(P, k=min(K_NORMAL, len(P)))
    vecinos = P[j]
    centrado = vecinos - vecinos.mean(axis=1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", centrado, centrado)
    _, vec = np.linalg.eigh(cov)
    n = vec[:, :, 0]
    n *= np.where(np.einsum("ij,ij->i", n[:, :2], N2) < 0, -1.0, 1.0)[:, None]
    plano = np.ptp(vecinos[:, :, 2], axis=1) < SEPARACION_Z_MIN_MM
    n[plano] = elevada[plano]
    return n, {"mode": "pca", "k": K_NORMAL, "fraction_2d": round(float(plano.mean()), 4)}


def grupos_por_sextante(P: np.ndarray) -> np.ndarray:
    """1 = izquierda del paciente, 2 = anterior, 3 = derecha."""
    derecha, anterior, _ = EJES_LPS
    desde_el_centro = P - P.mean(axis=0)
    angulo = np.degrees(np.arctan2(desde_el_centro @ derecha, desde_el_centro @ anterior))
    g = np.full(len(P), 2, dtype=np.int64)
    g[angulo > ANGULO_SEXTANTE_GRADOS] = 3
    g[angulo < -ANGULO_SEXTANTE_GRADOS] = 1
    return g


def traslacion_de_partida(v1: Variante, v2: Variante) -> np.ndarray:
    """Centroides del contorno en planta y las dos alturas de esmalte."""
    t = v1.P.mean(axis=0) - v2.P.mean(axis=0)
    t[2] = v1.altura - v2.altura
    return t


def cobertura(q: np.ndarray, arbol_dst: cKDTree, dst: np.ndarray) -> tuple[float, float, float]:
    """`(C, C_origen, C_destino)`: fracción a ≤ `TOL_COBERTURA_MM` en cada sentido; C, el
    mínimo. Es lo que elige la combinación de alturas, no el residuo que se ajusta."""
    a = float(np.mean(arbol_dst.query(q, workers=-1)[0] <= TOL_COBERTURA_MM))
    b = float(np.mean(cKDTree(q).query(dst, workers=-1)[0] <= TOL_COBERTURA_MM))
    return min(a, b), a, b


def ajusta(
    R: np.ndarray, t: np.ndarray, src: np.ndarray, arbol: cKDTree, dst: np.ndarray,
    normales: np.ndarray, *, permitido: np.ndarray | None = None, iters: int = ITERACIONES,
    tol: float = TOL_MM,
) -> tuple[np.ndarray, np.ndarray, int, bool]:
    """ICP punto a plano recortado de `src` (CBCT₂) a `dst` (CBCT₁), desde `(R, t)`.

    `permitido` marca los puntos de destino que pueden emparejarse (dejar fuera un sextante).
    """
    convergido, hechas = False, 0
    for k in range(1, iters + 1):
        hechas = k
        q = src @ R.T + t
        d, j = arbol.query(q, workers=-1)
        ok = np.ones(len(q), dtype=bool) if permitido is None else permitido[j]
        idx = np.flatnonzero(ok)
        if len(idx) < CORRESPONDENCIAS_MINIMAS:
            break
        usa = idx[d[idx] <= np.quantile(d[idx], TRIM)]
        dr, dt = paso_punto_plano(q[usa], dst[j[usa]], normales[j[usa]], tope=TOPE_PASO)
        R, t = dr @ R, dr @ t + dt
        movido = float(np.max(np.linalg.norm(q[usa] @ dr.T + dt - q[usa], axis=1)))
        if movido < tol:
            convergido = True
            break
    return R, t, hechas, convergido


def _condicionamiento(q: np.ndarray, dst: np.ndarray, normales: np.ndarray) -> dict:
    valores, vectores, sigma = informacion_6dof(q, dst, normales)
    m = (vectores * valores) @ vectores.T
    tras = m[3:, 3:] - m[3:, :3] @ np.linalg.pinv(m[:3, :3]) @ m[:3, 3:]
    lt, vt = np.linalg.eigh(tras)
    peor = EJES_LPS @ vt[:, 0]
    return {
        "translation_eigenvalues": [float(x) for x in lt],
        "worst_direction_anatomical": dict(zip(("right", "anterior", "superior"),
                                               (round(float(c), 3) for c in peor),
                                               strict=True)),
        "worst_axis": ["right", "anterior", "superior"][int(np.argmax(np.abs(peor)))],
        "residual_sigma_mm": round(float(sigma), 4),
        "formal_sigma_worst_mm": (round(float(sigma / math.sqrt(lt[0])), 5)
                                  if lt[0] > 1e-12 else None),
        "formal_is_optimistic": True,
    }


def registra_entre_cbct(c1: CbctPreparado, c2: CbctPreparado, *, normales: str = NORMALES
                        ) -> dict:
    """La transformación CBCT₂→CBCT₁ (mm DICOM a mm DICOM) y su informe.

    Se ajusta desde cada combinación de alturas (una de cada CBCT, ver `prepara`) y se queda la
    de mayor cobertura simétrica C; empates de menos de 1e-3, la primera en orden.
    """
    candidatas = []
    for v1 in c1.variantes:
        N1, info_normales = normales_3d(v1.P, v1.N2, normales)
        arbol = cKDTree(v1.P)
        for v2 in c2.variantes:
            t0 = traslacion_de_partida(v1, v2)
            R, t, iters, conv = ajusta(np.eye(3), t0, v2.P, arbol, v1.P, N1)
            C, Ca, Cb = cobertura(v2.P @ R.T + t, arbol, v1.P)
            candidatas.append({"v1": v1, "v2": v2, "N1": N1, "arbol": arbol,
                               "normales": info_normales, "t0": t0, "R": R, "t": t,
                               "iterations": iters, "converged": conv, "C": C,
                               "C_source": Ca, "C_target": Cb})
    mejor_c = max(c["C"] for c in candidatas)
    elegida = next(c for c in candidatas if mejor_c - c["C"] < 1e-3)
    v1, v2, N1, arbol = elegida["v1"], elegida["v2"], elegida["N1"], elegida["arbol"]
    R, t = elegida["R"], elegida["t"]

    q = v2.P @ R.T + t
    d, j = arbol.query(q, workers=-1)
    r = np.einsum("ij,ij->i", q - v1.P[j], N1[j])
    usa = d <= np.quantile(d, TRIM)
    # Lo que gira cada eje del paciente (derecha, anterior, superior).
    angulos = np.degrees(np.arccos(np.clip(np.diag(R), -1.0, 1.0)))
    veto = None
    if angulos.max() > ANGULO_MAX_GRADOS:
        veto = ("los ejes de CBCT₂ llevados a CBCT₁ quedan a "
                + "/".join(f"{a:.0f}" for a in angulos)
                + f"° de los de CBCT₁ (máximo {ANGULO_MAX_GRADOS:.0f}°)")

    # Dejar fuera un sextante cada vez, desde la solución.
    grupos = grupos_por_sextante(v1.P)
    # Δ_k es lo que cada reajuste mueve un punto de CBCT₁: el contorno se lleva a CBCT₂ con la
    # inversa de la solución y vuelve con cada reajuste.
    Xen2 = (v1.P - t) @ R
    base_x = Xen2 @ R.T + t
    deltas, por_grupo = [], {}
    for g in (1, 2, 3):
        fuera = grupos == g
        if int(fuera.sum()) < MINIMO_GRUPO:
            por_grupo[str(g)] = {"n_points": int(fuera.sum()), "skipped": "pocos puntos"}
            continue
        Rk, tk, _, ck = ajusta(R, t, v2.P, arbol, v1.P, N1, permitido=~fuera)
        delta = (Xen2 @ Rk.T + tk) - base_x
        deltas.append(delta)
        norma = np.linalg.norm(delta, axis=1)
        por_grupo[str(g)] = {"n_points": int(fuera.sum()), "converged": ck,
                             "median_mm": round(float(np.median(norma)), 4),
                             "max_mm": round(float(norma.max()), 4)}
    if len(deltas) >= 2:
        D = np.stack(deltas)
        dm = D - D.mean(axis=0)
        n = len(deltas)
        sigma = np.sqrt((n - 1) / n * np.sum(dm**2, axis=(0, 2)))
        sigma_v = np.sqrt((n - 1) / n * np.sum(dm[..., 2] ** 2, axis=0))
        navaja = {"n_groups": n, "sigma_median_mm": round(float(np.median(sigma)), 4),
                  "sigma_p95_mm": round(float(np.percentile(sigma, 95)), 4),
                  "sigma_vertical_p95_mm": round(float(np.percentile(sigma_v, 95)), 4)}
    else:
        navaja = {"n_groups": len(deltas), "sigma_median_mm": None, "sigma_p95_mm": None,
                  "sigma_vertical_p95_mm": None}

    return {
        "R": R, "t": t,
        "informe": {
            "method": "scripts/registro_entre_cbct.py",
            "normals": elegida["normales"],
            "anchor_combinations": [
                {"anchor_cbct1_mm": c["v1"].ancla, "anchor_cbct2_mm": c["v2"].ancla,
                 "C": round(c["C"], 4), "C_source": round(c["C_source"], 4),
                 "C_target": round(c["C_target"], 4), "iterations": c["iterations"],
                 "converged": c["converged"], "chosen": c is elegida}
                for c in candidatas
            ],
            "start": {"translation_mm": elegida["t0"].tolist()},
            "iterations": elegida["iterations"],
            "converged": elegida["converged"],
            "n_points": {"cbct1": int(len(v1.P)), "cbct2": int(len(v2.P))},
            "rms_point_plane_mm": round(float(np.sqrt(np.mean(r**2))), 4),
            "rms_point_plane_trimmed_mm": round(float(np.sqrt(np.mean(r[usa] ** 2))), 4),
            "coverage": round(elegida["C"], 4),
            "axis_angles_deg": [round(float(a), 3) for a in angulos],
            "veto": veto,
            "conditioning": _condicionamiento(q[usa], v1.P[j[usa]], N1[j[usa]]),
            "leave_one_out": {"mode": "sextants_by_angle", "groups": por_grupo,
                              "jackknife": navaja},
            "cbct1_frame": c1.informe,
            "cbct2_frame": c2.informe,
            "limitations": [
                "rígido: dientes movidos entre adquisiciones no se corrigen, se miden en la "
                "navaja",
                "un arranque por combinación de alturas, sin girar; la combinación se elige "
                "por cobertura, sin búsqueda de cuencas",
                "precisión entre dos contornos al mismo umbral, no un TRE",
                "se deja fuera un sextante por ángulo en planta "
                f"(±{ANGULO_SEXTANTE_GRADOS:.0f}° del anterior), no un diente",
                *([] if normales == "pca" else [
                    "normales 2-D con z = 0: la traslación vertical no está restringida "
                    "por el ajuste y queda la del arranque"]),
            ],
        },
    }


# --------------------------------------------------------------------------- #
def ingiere_cbct(pipe: Any, ruta: Path, nombre: str) -> tuple[dict, np.ndarray]:
    """`(campo, hu)` de un CBCT, cargados como `IngestionPipeline.prepara_registro`."""
    from agent_orchestrator import CaseInput
    from export_agents import densidad_a_hu

    r = pipe.run(CaseInput(acquisition_id=nombre, cbct=ruta, mesh=None, reports=[],
                           images=[]))
    if r.snapshot is None or not r.snapshot.gaussian_field_ref:
        raise SystemExit(f"{nombre}: la ingesta del CBCT no produjo campo.")
    campo = pipe.store.load(r.snapshot.gaussian_field_ref)
    if "hu_range" not in campo or "density" not in campo:
        raise SystemExit(f"{nombre}: el campo no trae HU.")
    return campo, densidad_a_hu(campo["density"], campo["hu_range"])


def centros_de(campo: dict) -> np.ndarray:
    c = np.asarray(campo["centers"], dtype=np.float64)
    return c + np.asarray(campo["origin"], dtype=np.float64) if "origin" in campo else c


def _a_json(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _a_json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_a_json(v) for v in x]
    if isinstance(x, np.ndarray):
        return _a_json(x.tolist())
    if isinstance(x, (float, np.floating)):
        return float(x) if math.isfinite(float(x)) else None
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cbct1", type=Path, required=True, help="Directorio de la serie destino.")
    ap.add_argument("--cbct2", type=Path, required=True, help="Directorio de la serie origen.")
    ap.add_argument("--arcada", choices=("upper", "lower"), required=True)
    ap.add_argument("--normales", choices=("pca", "plano"), default=NORMALES)
    ap.add_argument("--salida", type=Path, required=True)
    args = ap.parse_args()

    from agent_orchestrator import IngestionPipeline
    from caso_completo import entorno_de_software, revision_de_codigo
    from ingestion_agents import ArtifactStore

    if args.salida.exists():
        raise SystemExit(f"{args.salida} ya existe: una ejecución no se pisa.")
    args.salida.mkdir(parents=True)
    registro = {"schema": "ash-run-record/1.0",
                "argv": [a if "/" not in a else "<ruta local>" for a in sys.argv],
                "code": revision_de_codigo(), "environment": entorno_de_software(),
                "started_at": datetime.now(UTC).isoformat()}
    (args.salida / "run-record.json").write_text(json.dumps(registro, indent=2) + "\n")

    pipe = IngestionPipeline(ArtifactStore(args.salida / "artifacts"),
                             quarantine_dir=args.salida / "quarantine",
                             cbct_recorte_dental=True, cbct_max_primitivas=MAX_PRIMITIVAS,
                             segmenter_factory=None)
    campo1, hu1 = ingiere_cbct(pipe, args.cbct1, "cbct1")
    campo2, hu2 = ingiere_cbct(pipe, args.cbct2, "cbct2")
    c1 = prepara(centros_de(campo1), hu1, args.arcada)
    c2 = prepara(centros_de(campo2), hu2, args.arcada)
    salida = registra_entre_cbct(c1, c2, normales=args.normales)
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = salida["R"], salida["t"]
    resultado = {"transform_cbct2_to_cbct1_4x4": m.tolist(), **salida["informe"]}
    texto = json.dumps(_a_json(resultado), indent=2, ensure_ascii=False) + "\n"
    (args.salida / "resultado.json").write_text(texto)
    registro["finished_at"] = datetime.now(UTC).isoformat()
    registro["outputs"] = {"resultado.json": hashlib.sha256(texto.encode()).hexdigest()}
    (args.salida / "run-record.json").write_text(json.dumps(registro, indent=2) + "\n")

    inf = salida["informe"]
    print(f"· CBCT₂→CBCT₁: {inf['iterations']} iteraciones, convergido {inf['converged']}, "
          f"rms {inf['rms_point_plane_mm']} mm, cobertura {inf['coverage']}, "
          f"ejes {inf['axis_angles_deg']}°, veto {inf['veto']}")
    print(f"· navaja ({inf['leave_one_out']['mode']}): {inf['leave_one_out']['jackknife']}")
    print(f"· peor dirección: {inf['conditioning']['worst_axis']} "
          f"(λ {inf['conditioning']['translation_eigenvalues']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
