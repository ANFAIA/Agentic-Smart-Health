#!/usr/bin/env python
"""parecido_cbct.py — ¿Se parece un CBCT simulado a uno de verdad? Con la misma regla para los dos.

    uv run python scripts/parecido_cbct.py --reales SERIE_A SERIE_B \\
        --simulados data/processed/registro-simulado/diseno/*/serie --salida parecido.json

Solo mira la serie DICOM. No usa ningún escaneo, porque para eso habría que registrarlo, y el
registro es justo lo que está en duda. Los bordes de corona son los que hay a `ALTO_MM` del plano
oclusal y pegados al esmalte, y el plano sale del propio esmalte.

Corte a corte, y sin que nadie marque nada, se mide:

- **el borde de las coronas**: su anchura (del 10 al 90 % del salto), cuánto gris alcanza el
  esmalte, cuánto queda a 3 mm hacia dentro (dentina) y a qué distancia de la mitad del salto cae
  cada umbral con que el registro dibuja el contorno del diente. Eso último es lo que lo mueve;
- **el hueso cortical**, en los bordes que hay por encima de las coronas;
- **el ruido**, en tejido blando.

Las tolerancias se fijaron en `docs/research/registro-simulado.md` §3 antes de medir ninguna
serie. De las reales solo salen cifras agregadas: el JSON no lleva rutas ni nombres.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

RAIZ = Path(__file__).resolve().parent.parent
for _src in sorted(RAIZ.glob("packages/*/src")):
    sys.path.insert(0, str(_src))
sys.path.insert(0, str(RAIZ / "scripts"))

from ingestion_agents import cbct_agent  # noqa: E402

RESUMEN_EN = "Compares simulated CBCT series with real ones: crown edge, greys and noise."

PASO_MM = 0.3                        # todo se compara a este tamaño de vóxel
METAL = 3500.0
UMBRALES = (1100.0, 1400.0, 1900.0)  # los del contorno en `fusion_agents.por_cortes`
S = np.arange(-4.0, 3.0001, 0.05)    # mm a lo largo de la normal: negativo, hacia dentro
DENTRO, FUERA = (S >= -1.5) & (S <= 0.0), (S >= 0.8) & (S <= 1.6)
ALTO_MM, VECINO_MM = 5.0, 4.0        # dónde hay corona: desde el plano oclusal y desde el esmalte
HUESO_MM = (12.0, 20.0)              # dónde hay hueso del maxilar, desde el plano oclusal
BUSCA_MM = 2.0                       # cuánto se puede apartar el borde de su contorno a 700
SALTO_MINIMO = 800.0
FUERA_MAXIMO = 500.0                 # por encima, lo de fuera no es blando: otro diente o hueso
SEMILLA = 0

# Cuánto se puede salir la mediana de los simulados del intervalo que forman los reales.
TOLERANCIAS = {"width_mm": ("x", 1.25), "noise": ("x", 1.5), "enamel": ("+", 200.0),
               "dentin": ("+", 200.0), "bone": ("+", 200.0), "offset_1100_mm": ("+", 0.1),
               "offset_1400_mm": ("+", 0.1), "offset_1900_mm": ("+", 0.1)}


def a_paso_comun(serie: cbct_agent.Serie) -> tuple[np.ndarray, int]:
    """`(volumen a 0,3 mm en el plano, cuántos píxeles se han promediado por lado)`."""
    k = max(1, round(PASO_MM / serie.spacing[0]))
    v = serie.volume
    filas, columnas = (n // k * k for n in v.shape[1:])
    return v[:, :filas, :columnas].reshape(
        len(v), filas // k, k, columnas // k, k).mean((2, 4)), k


def perfiles(corte: np.ndarray, puntos: np.ndarray, normales: np.ndarray) -> np.ndarray:
    """`(n, len(S))`: el corte a lo largo de cada normal, centrado en el borde más fuerte."""
    largo = np.arange(S[0] - BUSCA_MM, S[-1] + BUSCA_MM + 0.01, 0.05)
    xy = puntos[:, None, :] + normales[:, None, :] * largo[None, :, None]
    crudo = ndi.map_coordinates(corte, xy[..., ::-1].reshape(-1, 2).T / PASO_MM, order=1,
                                mode="nearest").reshape(len(puntos), len(largo))
    baja = np.gradient(ndi.gaussian_filter1d(crudo, 4, axis=1), axis=1)
    sitio = largo[np.argmin(np.where(np.abs(largo) <= BUSCA_MM, baja, np.inf), axis=1)]
    return np.stack([np.interp(S + s, largo, p) for s, p in zip(sitio, crudo, strict=True)])


def cruce(perfil: np.ndarray, nivel: float) -> float:
    """Dónde baja el perfil de `nivel`, andando hacia fuera desde el máximo de dentro."""
    desde = int(np.argmax(np.where(DENTRO, perfil, -np.inf)))
    bajo = np.flatnonzero(perfil[desde:] < nivel)
    if len(bajo) == 0 or bajo[0] == 0:
        return float("nan")
    i = desde + bajo[0]
    a, b = perfil[i - 1], perfil[i]
    return float(S[i - 1] + (a - nivel) / (a - b) * (S[i] - S[i - 1]))


def limpios(p: np.ndarray) -> np.ndarray:
    """Los perfiles de un borde de tejido duro contra blando o aire, sin metal ni vecino."""
    alto, fuera = p[:, DENTRO].max(1), p[:, FUERA]
    return p[(p.max(1) < METAL) & (alto - np.median(fuera, 1) > SALTO_MINIMO)
             & (fuera.max(1) < FUERA_MAXIMO)]


def mide(serie: cbct_agent.Serie) -> dict:
    """Las cifras de una serie."""
    rng = np.random.default_rng(SEMILLA)
    (v, juntos), z = a_paso_comun(serie), serie.z
    # La dentadura, como la localiza la ingesta, sin el margen que le deja para las raíces.
    caja = cbct_agent._caja_dental(v, (PASO_MM,) * 3, z)
    assert caja is not None, "no se encuentra la dentadura"
    lados = cbct_agent.MARGEN_LATERAL_MM
    margen = np.array([lados, lados, cbct_agent.MARGEN_RAIZ_MM])
    lo, hi = caja[0] + margen, caja[1] - margen
    k, i, j = np.nonzero((v >= cbct_agent.HU_ESMALTE) & (v < METAL))
    esmalte = np.c_[j * PASO_MM, i * PASO_MM, z[k]]
    dentro = ((esmalte >= lo) & (esmalte <= hi)).all(1)
    centro = esmalte[dentro].mean(0)
    # El plano oclusal: por donde el esmalte de las dos arcadas es más delgado.
    eje = np.linalg.svd(esmalte[dentro] - centro, full_matrices=False)[2][2]
    eje *= np.sign(eje[2])
    lejos = np.ones(v.shape[1:], dtype=bool)
    lejos[i[dentro], j[dentro]] = False
    junto = ndi.distance_transform_edt(lejos) * PASO_MM <= VECINO_MM
    y, x = np.indices(v.shape[1:]) * PASO_MM
    cerca = (x > lo[0] - 12) & (x < hi[0] + 12) & (y > lo[1] - 12) & (y < hi[1] + 12)
    de_corona, de_hueso, ruido, blando = [], [], [], []
    for corte, zk in zip(v, z, strict=True):
        if not lo[2] - 12 < zk < hi[2] + 25:
            continue
        alto = np.tensordot(eje, np.stack([x, y, np.full_like(x, zk)]) - centro[:, None, None], 1)
        suave = ndi.gaussian_filter(corte, 1.0)
        g = np.stack(np.gradient(suave), -1)
        g /= -np.maximum(np.linalg.norm(g, axis=2, keepdims=True), 1e-9)
        for nivel, donde, lista in ((700, junto & (np.abs(alto) <= ALTO_MM), de_corona),
                                    (500, cerca & (alto > HUESO_MM[0]) & (alto < HUESO_MM[1]),
                                     de_hueso)):
            borde = np.argwhere((suave >= nivel) & donde & ~ndi.binary_erosion(suave >= nivel))
            borde = borde[rng.permutation(len(borde))[:300]]
            if len(borde):
                lista.append(perfiles(corte, borde[:, ::-1] * PASO_MM, g[tuple(borde.T)][:, ::-1]))
        media = ndi.gaussian_filter(corte, 1.0 / PASO_MM)
        lado = round(3 / PASO_MM)
        liso = cerca & (np.abs(media) < 300) & (
            ndi.maximum_filter(media, lado) - ndi.minimum_filter(media, lado) < 200)
        ruido.append((corte - media)[liso])
        blando.append(media[liso])
    todos = np.vstack(de_corona)
    c = limpios(todos)
    # Cada perfil se centra en la mitad de su propio salto y se toma la mediana de todos.
    mitad = [cruce(p, (p[DENTRO].max() + np.median(p[FUERA])) / 2) for p in c]
    c = np.array([np.interp(S + m, S, p) for m, p in zip(mitad, c, strict=True) if m == m])
    perfil = np.median(c, 0)
    alto, bajo = perfil[DENTRO].max(), np.median(perfil[FUERA])
    en_nivel = {q: cruce(perfil, bajo + q * (alto - bajo)) for q in (0.1, 0.9)}
    pico = c[:, DENTRO].max(1)
    h = limpios(np.vstack(de_hueso))
    r, b = np.concatenate(ruido), np.concatenate(blando)
    return {
        "n_edges": len(c), "clean_share": len(c) / len(todos),
        "metal_share": float((todos.max(1) >= METAL).mean()),
        "occlusal_tilt_deg": float(np.degrees(np.arccos(eje[2]))),
        "width_mm": en_nivel[0.1] - en_nivel[0.9],
        "enamel": float(np.median(pico)), "dentin": float(np.interp(-3.0, S, perfil)),
        **{f"offset_{u:.0f}_mm": float(np.nanmedian([cruce(p, u) for p in c[pico > u]]))
           for u in UMBRALES},
        **{f"reach_{u:.0f}": float((pico > u).mean()) for u in UMBRALES},
        "bone": float(np.median(h[:, DENTRO].max(1))),
        "outside": float(bajo), "soft": float(np.median(b)),
        # Los cortes no se promedian, porque pueden faltar: su parte del ruido se quita aquí.
        "noise": 1.4826 * float(np.median(np.abs(r - np.median(r)))) / juntos**0.5,
        "enamel_percentiles": [round(float(q)) for q in np.percentile(pico, [5, 25, 75, 95])],
        "profile": [round(float(q)) for q in perfil[::5]],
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
    ap.add_argument("--reales", type=Path, nargs="+", required=True, metavar="SERIE")
    ap.add_argument("--simulados", type=Path, nargs="*", default=[], metavar="SERIE")
    ap.add_argument("--salida", type=Path, required=True)
    args = ap.parse_args()
    reales, simulados = ([mide(cbct_agent._read_series(d)) for d in series]
                         for series in (args.reales, args.simulados))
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
