#!/usr/bin/env python
"""parecido_cbct.py — ¿Se parece un CBCT simulado a uno de verdad? Con la misma regla para los dos.

    uv run python scripts/parecido_cbct.py --reales SERIE_A SERIE_B --simulados SERIE [SERIE ...] \\
        --salida data/processed/registro-simulado/parecido.json

Mide en cada serie DICOM, sin que nadie marque nada:

- **el borde del esmalte contra el aire**, corte a corte: qué anchura tiene (del 10 al 90 % del
  salto) y a cuánto de la mitad del salto cae cada umbral con que el registro dibuja el contorno
  del diente. Eso segundo es lo que mueve el registro;
- **los grises** de esmalte, dentina (a 3 mm del borde de la corona) y hueso cortical;
- **el ruido**, en tejido blando.

Las tolerancias están fijadas en `docs/research/registro-simulado.md` §3 antes de medir ninguna
serie. De las series reales solo salen cifras agregadas: el JSON no lleva rutas ni nombres.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

RAIZ = Path(__file__).resolve().parent.parent
for _paquete in ("ingestion-agents", "core-schemas"):
    sys.path.insert(0, str(RAIZ / f"packages/{_paquete}/src"))

from ingestion_agents import cbct_agent  # noqa: E402

RESUMEN_EN = "Compares simulated CBCT series with real ones: enamel edge, greys and noise."

PASO_MM = 0.3                       # todo se compara a este tamaño de vóxel
ESMALTE, METAL = 1800.0, 3500.0     # el umbral del `cbct-agent`, y por encima de qué hay metal
UMBRALES = (1100.0, 1400.0, 1900.0)  # los del contorno en `fusion_agents.por_cortes`
S = np.arange(-4.0, 3.0001, 0.05)   # mm a lo largo de la normal: negativo, hacia dentro
MINIMO_BORDES = 200
SEMILLA = 0

# Cuánto se puede salir la mediana de los simulados del intervalo que forman los reales.
TOLERANCIAS = {"width_mm": ("x", 1.25), "noise": ("x", 1.5), "enamel": ("+", 200.0),
               "dentin": ("+", 200.0), "bone": ("+", 200.0), "offset_1100_mm": ("+", 0.1),
               "offset_1400_mm": ("+", 0.1), "offset_1900_mm": ("+", 0.1)}


def a_paso_comun(serie: cbct_agent.Serie) -> tuple[np.ndarray, np.ndarray]:
    """`(volumen, z)` a 0,3 mm: promedia píxeles y cortes contiguos si la serie es más fina."""
    v, z = serie.volume, serie.z
    k = max(1, round(PASO_MM / serie.spacing[0]))
    if k > 1:
        filas, columnas = (n // k * k for n in v.shape[1:])
        v = v[:, :filas, :columnas].reshape(len(v), filas // k, k, columnas // k, k).mean((2, 4))
        paso = float(np.median(np.diff(z)))
        juntos = [i for i in range(0, len(z) - k + 1)
                  if z[i + k - 1] - z[i] < 1.5 * paso * (k - 1)][::k]
        v = np.stack([v[i:i + k].mean(0) for i in juntos])
        z = np.array([z[i:i + k].mean() for i in juntos])
    return v, z


def bordes(corte: np.ndarray, nivel: float, sitio: np.ndarray, paso: float,
           rng: np.random.Generator, cuantos: int = 150) -> np.ndarray:
    """Perfiles `(n, len(S))` que cruzan el contorno a `nivel` de un corte, por su normal."""
    suave = ndi.gaussian_filter(corte, 0.3 / paso)
    dentro = (suave >= nivel) & sitio
    borde = np.argwhere(dentro & ~ndi.binary_erosion(suave >= nivel))
    if len(borde) == 0:
        return np.empty((0, len(S)))
    borde = borde[rng.permutation(len(borde))[:cuantos]]
    g = np.stack(np.gradient(suave), -1)[tuple(borde.T)]
    norma = np.linalg.norm(g, axis=1)
    borde, g = borde[norma > 0], g[norma > 0] / norma[norma > 0, None]
    puntos = borde[:, None, :] - g[:, None, :] * (S[None, :, None] / paso)
    return ndi.map_coordinates(corte, puntos.reshape(-1, 2).T, order=1, mode="nearest"
                               ).reshape(len(borde), len(S))


def cruce(perfil: np.ndarray, nivel: float) -> float:
    """Dónde baja el perfil de `nivel`, andando hacia fuera desde el máximo del esmalte."""
    desde = int(np.argmax(np.where((S >= -1.5) & (S <= 0.3), perfil, -np.inf)))
    bajo = np.flatnonzero(perfil[desde:] < nivel)
    if len(bajo) == 0 or bajo[0] == 0:
        return float("nan")
    i = desde + bajo[0]
    a, b = perfil[i - 1], perfil[i]
    return float(S[i - 1] + (a - nivel) / (a - b) * (S[i] - S[i - 1]))


def mide(serie: cbct_agent.Serie) -> dict[str, float]:
    """Las cifras de una serie. Lanza `ValueError` si no hay bastantes bordes limpios."""
    rng = np.random.default_rng(SEMILLA)
    v, z = a_paso_comun(serie)
    paso = serie.spacing[0] * max(1, round(PASO_MM / serie.spacing[0]))
    caja = cbct_agent._caja_dental(v, (paso, paso, PASO_MM), z)
    if caja is None:
        raise ValueError("no se localiza la dentadura")
    x, y = np.arange(v.shape[2]) * paso, np.arange(v.shape[1]) * paso
    en_caja = (((y >= caja[0][1]) & (y <= caja[1][1]))[:, None]
               & ((x >= caja[0][0]) & (x <= caja[1][0]))[None, :])
    corona, hueso, ruido, blando = [], [], [], []
    for k in np.flatnonzero((z >= caja[0][2]) & (z <= caja[1][2])):
        corte = v[k]
        lejos_esmalte = ndi.distance_transform_edt(corte < ESMALTE, sampling=paso) > 6.0
        cerca_metal = ndi.distance_transform_edt(corte < METAL, sampling=paso) <= 3.0
        corona.append(bordes(corte, 1000.0, en_caja & ~cerca_metal, paso, rng))
        hueso.append(bordes(corte, 500.0, en_caja & lejos_esmalte, paso, rng))
        media = ndi.gaussian_filter(corte, 1.0 / paso)
        liso = (np.abs(media - 50) < 250) & en_caja & (
            ndi.maximum_filter(media, round(3 / paso)) - ndi.minimum_filter(media, round(3 / paso))
            < 200)
        ruido.append((corte - media)[liso])
        blando.append(media[liso])
    c, h = np.vstack(corona), np.vstack(hueso)
    junto = (S >= -1.5) & (S <= 0.3)
    pico = np.where(junto, c, -np.inf).max(1)
    lejos = (S >= 1.0) & (S <= 2.0)
    fuera = c[:, lejos]
    limpio = (pico >= ESMALTE) & (c.max(1) < METAL) & (fuera.max(1) < 0)
    aire = limpio & (np.median(fuera, 1) < -500)
    if aire.sum() < MINIMO_BORDES:
        raise ValueError(f"solo {int(aire.sum())} bordes limpios de esmalte contra aire")
    # Cada perfil se centra en la mitad de su salto y se toma la mediana de todos.
    centrados = []
    for p, arriba in zip(c[aire], pico[aire], strict=True):
        medio = cruce(p, (arriba + np.median(p[lejos])) / 2)
        if np.isfinite(medio):
            centrados.append(np.interp(S + medio, S, p))
    perfil = np.median(centrados, 0)
    alto = perfil[(S >= -1.5) & (S <= 0)].max()
    bajo = np.median(perfil[lejos])
    en = {f: cruce(perfil, bajo + f * (alto - bajo)) for f in (0.1, 0.5, 0.9)}
    pico_hueso = h[:, (S >= -2.0) & (S <= 0.3)].max(1)
    es_hueso = (pico_hueso < ESMALTE) & (h[:, lejos].max(1) < 400)
    r, b = np.concatenate(ruido), np.concatenate(blando)
    return {
        "n_edges": int(aire.sum()), "air_share": float(aire.sum() / max(limpio.sum(), 1)),
        "width_mm": en[0.1] - en[0.9], "enamel": float(alto),
        "dentin": float(np.interp(-3.0, S, perfil)),
        **{f"offset_{u:.0f}_mm": cruce(perfil, u) - en[0.5] for u in UMBRALES},
        "bone": float(np.median(pico_hueso[es_hueso])) if es_hueso.any() else float("nan"),
        "soft": float(np.median(b)) if len(b) else float("nan"),
        "noise": 1.4826 * float(np.median(np.abs(r - np.median(r)))) if len(r) else float("nan"),
        "profile": [round(float(q)) for q in perfil],
    }


def compara(reales: list[dict], simulados: list[dict]) -> dict[str, dict]:
    """Para cada cifra: el intervalo de los reales, el admitido y la mediana de los simulados."""
    salida = {}
    for clave, (modo, tol) in TOLERANCIAS.items():
        r = [m[clave] for m in reales]
        lo, hi = min(r), max(r)
        admitido = (lo / tol, hi * tol) if modo == "x" else (lo - tol, hi + tol)
        s = float(np.median([m[clave] for m in simulados])) if simulados else float("nan")
        salida[clave] = {"real": [lo, hi], "allowed": list(admitido), "simulated_median": s,
                         "ok": bool(admitido[0] <= s <= admitido[1])}
    return salida


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reales", type=Path, nargs="+", required=True)
    ap.add_argument("--simulados", type=Path, nargs="*", default=[])
    ap.add_argument("--salida", type=Path, required=True)
    args = ap.parse_args()
    reales = [mide(cbct_agent._read_series(d)) for d in args.reales]
    simulados = [mide(cbct_agent._read_series(d)) for d in args.simulados]
    tabla = compara(reales, simulados)
    args.salida.parent.mkdir(parents=True, exist_ok=True)
    args.salida.write_text(json.dumps(
        {"schema": "ash-cbct-likeness/1.0", "real": reales, "simulated": simulados,
         "comparison": tabla}, indent=2) + "\n", encoding="utf-8")
    for clave, t in tabla.items():
        print(f"{clave:16s} reales {t['real'][0]:8.2f} … {t['real'][1]:8.2f}   admite "
              f"{t['allowed'][0]:8.2f} … {t['allowed'][1]:8.2f}   simulados "
              f"{t['simulated_median']:8.2f}  {'sí' if t['ok'] else 'NO'}")
    return 0 if all(t["ok"] for t in tabla.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
