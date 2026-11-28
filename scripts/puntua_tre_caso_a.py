#!/usr/bin/env python
"""puntua_tre_caso_a.py — Lo que §6 y §7 del pre-registro del TRE del caso A piden y
`tre_puntos.py` no da: agregados por tipo de diente, componente vertical con signo, suelo de
altura por punto, U por punto, criterio A1 y las lecturas fijadas de antemano.

    uv run python scripts/puntua_tre_caso_a.py previo \\
        --obs1 <entrega 1> --obs2 <entrega 2> --stl-obs1 lps --stl-obs2 lps \\
        --puntuacion data/processed/puntos-anatomicos/puntuacion-<fecha>
    # ... los comandos de §5 (`tre_puntos.py`), con el convenio que fija `previo` ...
    uv run python scripts/puntua_tre_caso_a.py puntua \\
        --obs1 <entrega 1> --obs2 <entrega 2> --dudosos "" \\
        --cbct-serie data/processed/verification-20261007/input/series-c1bd42bdd9d7 \\
        --puntuacion data/processed/puntos-anatomicos/puntuacion-<fecha> \\
        --prediccion <prediccion.json del sesgo vertical>

Protocolo, comandos y lectura: `docs/research/registro-caso-a-puntos-preregistro.md`. Este
script **no cambia ningún criterio**: solo calcula lo que allí está fijado. Cada función cita
la sección que la manda.

- `previo` (§5, antes de puntuar y sin leer ningún registro): la prueba del convenio del STL
  de cada observadora (distancia de sus puntos del escáner a la superficie del STL, en
  coordenadas del fichero) y, si las dos usaron convenios distintos, la copia de la segunda
  lista pasada al convenio de la primera (cambio de signo en x e y). Lista además las
  descripciones no vacías y los puntos sin colocar, para fijar las exclusiones por dudas
  **antes** de puntuar (§6). No toca los ficheros recibidos.
- `puntua` (§6, §7, §10 y §11): lee las salidas de `tre_puntos.py` de cada registro
  (`<puntuacion>/<R>/` con las dos observadoras y `<R>-obs1/`, `<R>-obs2/` con cada una) y
  **recalcula** cada punto desde las mismas entregas con `fusion_agents.tre`, porque la
  herramienta fijada solo guarda normas. Si lo recalculado no coincide con su `tre.json`, se
  niega: esa salida no sale de estas entregas. La herramienta de §5 no se modifica.

**Vector del TRE**, el convenio acordado con la predicción del sesgo vertical: punto del
escáner llevado al marco del CBCT con el registro, menos el punto del CBCT, en LPS del DICOM.
Su componente vertical es la z del DICOM, positiva hacia +S: hacia la raíz en la arcada
superior. Su norma es la misma que la de `tre_puntos.py`, que mide en el marco del escáner.

**Ensayo.** Con `--ensayo` no exige árbol limpio ni las entregas anotadas en el documento, y a
cambio se niega a leer o escribir bajo `data/processed/puntos-anatomicos/` y solo corre si la
carpeta de entregas sigue sin ningún fichero. Sirve para ensayar la cadena con puntos
sintéticos, nunca para puntuar.

Ninguna ruta de entrega ni ningún nombre llega a las salidas: el `argv` se guarda por papeles y
cada entrega se identifica por su SHA-256.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
for _src in sorted(RAIZ.glob("packages/*/src")):
    sys.path.insert(0, str(_src))
sys.path.insert(0, str(RAIZ / "apps/agent-orchestrator/src"))
sys.path.insert(0, str(RAIZ / "scripts"))

import registro_navaja_arranques as rn  # noqa: E402
import tre_puntos as tp  # noqa: E402
from consistencia_registro import _sha  # noqa: E402
from fusion_agents.registration import EPSILON_IOS_CBCT_MM  # noqa: E402
from fusion_agents.tre import a_coordenadas_stl, lee_puntos, sobre_cortes  # noqa: E402
from precision_registro import _a_json, _git_rastrea  # noqa: E402
from uos import read_manifest  # noqa: E402

RESUMEN_EN = ("Scores case A's landmark TRE as its pre-registration fixes: STL convention "
              "check, per-tooth-type aggregates, signed vertical component, per-point "
              "uncertainty, criterion A1 and the pre-registered readings.")

PROTOCOLO = "docs/research/registro-caso-a-puntos-preregistro.md"

# =========================================================================== #
# Constantes del protocolo. El documento las fija; aquí solo se copian.
# =========================================================================== #
PUNTOS = "data/processed/puntos-anatomicos"
"""§5: las puntuaciones viven bajo esta carpeta de la copia principal."""
FICHEROS = {"cbct": "cbct.mrk.json", "escaner": "escaner.mrk.json"}
"""§3: lo que cada observadora entrega en su carpeta."""

CONTENEDORES = {
    "R1": ("data/processed/verification-20261109/series-c1bd42bdd9d7/run-6/export/"
           "another_patient.uos",
           "239e258e077d7b53a561740d67d8188705992dd00a3e992f38b5d05819f8034a"),
    "R2": ("data/processed/verification-20261120/series-c1bd42bdd9d7/anatomico-543e289/export/"
           "another_patient.uos",
           "c84b978db2b83bd62c8268be05df44d0a05d5c9ed4d47af359833494fcc15b50"),
    "R2b": ("data/processed/verification-20261120/series-c1bd42bdd9d7/anatomico-0088740/export/"
            "another_patient.uos",
            "3bbd881602bd2b46e232835adec98a8c4124da0f4d6f8b9e6f7abac051c8d736"),
}
"""§4: los tres registros que se puntúan, con el SHA-256 anotado de cada contenedor."""
VETADOS = ("R2", "R2b")
"""§4 y §7: los registros vetados, a los que se aplica la lectura del veto y la del sesgo
vertical. R2b recibe «la misma regla de lectura que R1 y R2 (§7)»; que eso incluya la lectura
del sesgo vertical es una elección declarada en §5.1, antes de ver ningún punto."""

ENVIO_ZIP = "data/processed/envio/caso-A-puntos.zip"
STL_EN_ZIP = "escaneo-superior.stl"
STL_SHA256 = "abca87e971dab2d6a49d60edfe7f73f95ce62410603df86e72373a8c874197cb"
"""§2: el STL que recibieron las observadoras, por su papel dentro del paquete y su hash."""
DISTANCIA_STL_MAX_MM = 0.5
"""§5: cada punto del escáner a menos de esta distancia de la superficie del STL, en
coordenadas del fichero, con el convenio declarado."""

DECLARACION_R1 = "data/processed/incertidumbre-arranque/r1-2fe061d6d7a4/declaracion.json"
DECLARACION_R1_SHA256 = "0490152ed579df1b84d7f83a9f8e365bb69c669159605e928ca24aa69036c1ff"
"""§10: la U declarada para R1 (`U_mm`), escrita una vez desde `2fe061d`."""

TIPO_POR_FDI = {16: "molar", 26: "molar", 14: "premolar", 24: "premolar",
                13: "canino", 23: "canino", 11: "incisivo", 21: "incisivo"}
"""§6: molar 16/26, premolar 14/24, canino 13/23, incisivo 11/21."""
TIPOS = ("molar", "premolar", "canino", "incisivo")
CUADRANTES = (1, 2)
"""§7, «al menos uno por cuadrante»: los de la arcada superior que se marca (§2)."""
N_MINIMO = 6
"""§7: un registro solo puede cumplir con al menos estos puntos comunes."""
EPSILON_MM = EPSILON_IOS_CBCT_MM
"""§6 y §7: el umbral de A1."""
COHERENCIA_MM = 1e-6
"""Lo que puede diferir un valor recalculado aquí del que escribió `tre_puntos.py` con las
mismas entregas: redondeo de coma flotante, nada más."""

LECTURA_VETO = {
    "cumple": ("el veto fue una falsa alarma en este caso. Es compatible con una guarda "
               "demasiado estricta en esta serie; no dice nada de otras series y no fija un "
               "mínimo nuevo: recalibrar la guarda exige otro conjunto que no sean estos "
               "puntos."),
    "falla": "el veto acertó; el registro es malo en este caso.",
    "indeterminado": "no se puede decir, y se dice así.",
}
"""§7, literal."""
LECTURA_U_R1 = {True: "compatible con la incertidumbre declarada",
                False: "la incertidumbre declarada no cubre el error en este caso"}
"""§10, literal: TRE mediano ≤ U (True) o > U (False)."""
LECTURA_SESGO = "es coherente con el sesgo de §11. No prueba su causa."
"""§7, literal."""
NOTA_SESGO = ("El §11 que cita §7 es el de registro-anatomico.md (el sesgo hacia la raíz en el "
              "fantasma), no la enmienda §11 del pre-registro del TRE.")
"""Aclaración, aparte de la frase literal (§5.1)."""
LINEA_DUDOSOS = "Dudosos fijados antes de puntuar:"
"""§6 y §5.1: la línea del pre-registro que fija la lista de exclusiones por dudas antes de
puntuar, con las etiquetas separadas por comas o `ninguno`. Tiene que haber exactamente una, al
principio de una línea, y `--dudosos` tiene que ser esa lista."""
NO_CONFORME = ("no conforme al protocolo, que exige dos observadoras: sin suelo entre "
               "observadoras, sin la lectura de §7 y sin veredicto sobre el veto")
"""§3."""


# =========================================================================== #
# Entregas
# =========================================================================== #
@dataclass
class Entrega:
    """Lo que entregó una observadora, leído sin tocar los ficheros."""

    papel: str
    cbct: dict[str, np.ndarray]                       # LPS del DICOM
    escaner_lps: dict[str, np.ndarray]                # LPS del visor de marcado
    sha256: dict[str, str]
    sin_colocar: dict[str, list[str]] = field(default_factory=dict)
    descripciones: dict[str, dict[str, str]] = field(default_factory=dict)


def _extras(ruta: Path) -> tuple[list[str], dict[str, str]]:
    """Lo que `lee_puntos` no mira: puntos sin colocar y descripciones no vacías (§6)."""
    datos = json.loads(Path(ruta).read_text(encoding="utf-8"))
    sin, desc = [], {}
    for p in (datos.get("markups") or [{}])[0].get("controlPoints", []):
        etiqueta = str(p.get("label", "")).strip()
        if str(p.get("positionStatus", "defined")).lower() != "defined":
            sin.append(etiqueta)
        texto = str(p.get("description") or "").strip()
        if texto:
            desc[etiqueta] = texto
    return sorted(sin), desc


def lee_entrega(carpeta: Path, papel: str) -> Entrega:
    rutas = {m: Path(carpeta) / f for m, f in FICHEROS.items()}
    for m, r in rutas.items():
        if not r.is_file():
            raise SystemExit(f"La entrega de la {papel} no tiene `{FICHEROS[m]}` (§3).")
    sin, desc = {}, {}
    for m, r in rutas.items():
        sin[m], desc[m] = _extras(r)
    return Entrega(papel=papel, cbct=lee_puntos(rutas["cbct"]),
                   escaner_lps=lee_puntos(rutas["escaner"]),
                   sha256={m: _sha(r) for m, r in rutas.items()},
                   sin_colocar=sin, descripciones=desc)


def fdi(etiqueta: str) -> int | None:
    cabeza = etiqueta.split("-", 1)[0].strip()
    return int(cabeza) if len(cabeza) == 2 and cabeza.isdigit() else None


def tipo(etiqueta: str) -> str:
    """§6: el tipo de diente por el FDI de la etiqueta; fuera del protocolo, `otro`."""
    return TIPO_POR_FDI.get(fdi(etiqueta) or 0, "otro")


# =========================================================================== #
# §5 · Convenio del STL, sin mirar ningún registro
# =========================================================================== #
def _punto_triangulo(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Distancia de un punto a cada triángulo (a, b, c), exacta (Ericson, §5.1.5)."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = (ab * ap).sum(1), (ac * ap).sum(1)
    bp = p - b
    d3, d4 = (ab * bp).sum(1), (ac * bp).sum(1)
    cp = p - c
    d5, d6 = (ab * cp).sum(1), (ac * cp).sum(1)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    with np.errstate(divide="ignore", invalid="ignore"):
        den = va + vb + vc
        v, w = vb / den, vc / den
        q = a + ab * v[:, None] + ac * w[:, None]                       # interior
        casos = [
            ((d1 <= 0) & (d2 <= 0), a),
            ((d3 >= 0) & (d4 <= d3), b),
            ((d6 >= 0) & (d5 <= d6), c),
            ((vc <= 0) & (d1 >= 0) & (d3 <= 0), a + ab * (d1 / (d1 - d3))[:, None]),
            ((vb <= 0) & (d2 >= 0) & (d6 <= 0), a + ac * (d2 / (d2 - d6))[:, None]),
            ((va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0),
             b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)))[:, None]),
        ]
    hecho = np.zeros(len(a), dtype=bool)
    for mascara, punto in casos:
        nuevo = mascara & ~hecho
        q[nuevo] = punto[nuevo]
        hecho |= nuevo
    return np.linalg.norm(p - q, axis=1)


def distancia_a_superficie(puntos: np.ndarray, triangulos: np.ndarray) -> np.ndarray:
    """Distancia exacta de cada punto a la superficie (sopa de triángulos `(M, 3, 3)`).

    Candidatos por cota: el triángulo más cercano está a menos de la distancia al centroide
    más cercano, y un triángulo cuyo centroide dista más que eso más su radio no puede serlo.
    """
    from scipy.spatial import cKDTree

    centros = triangulos.mean(axis=1)
    radio = float(np.linalg.norm(triangulos - centros[:, None], axis=2).max())
    arbol = cKDTree(centros)
    salida = np.empty(len(puntos))
    for i, p in enumerate(np.asarray(puntos, dtype=np.float64)):
        d0 = float(arbol.query(p)[0])
        cand = np.asarray(arbol.query_ball_point(p, d0 + radio + 1e-9), dtype=int)
        t = triangulos[cand]
        # Un triángulo degenerado da NaN en el interior; los otros lo cubren.
        salida[i] = float(np.nanmin(_punto_triangulo(p[None], t[:, 0], t[:, 1], t[:, 2])))
    return salida


def _opuesto(convenio: str) -> str:
    return "RAS" if convenio.upper() == "LPS" else "LPS"


def prueba_convenio(escaner_lps: dict[str, np.ndarray], triangulos: np.ndarray,
                    declarado: str) -> dict:
    """§5: con el declarado, todos los puntos a < 0,5 mm del STL; si no, con el contrario.

    Si falla con los dos, el convenio queda **sin resolver**: §5 no dice qué hacer, y
    `puntua` se niega hasta que el documento lo diga.
    """
    etiquetas = sorted(escaner_lps)
    if not etiquetas:
        raise SystemExit("La lista del escáner está vacía: no hay convenio que comprobar.")

    def mide(convenio: str) -> dict[str, float]:
        f = a_coordenadas_stl(escaner_lps, convenio)
        d = distancia_a_superficie(np.array([f[k] for k in etiquetas]), triangulos)
        return {k: round(float(x), 4) for k, x in zip(etiquetas, d, strict=True)}

    decl = declarado.upper()
    con_declarado, con_opuesto = mide(decl), mide(_opuesto(decl))
    pasa_decl = max(con_declarado.values()) < DISTANCIA_STL_MAX_MM
    pasa_opu = max(con_opuesto.values()) < DISTANCIA_STL_MAX_MM
    usado = decl if pasa_decl else (_opuesto(decl) if pasa_opu else None)
    return {"declared": decl, "used": usado, "corrected": usado is not None and usado != decl,
            "resolved": usado is not None, "limit_mm": DISTANCIA_STL_MAX_MM,
            "distance_mm_declared": con_declarado, "distance_mm_opposite": con_opuesto,
            "passes_declared": pasa_decl, "passes_opposite": pasa_opu}


def carga_stl(checkout: Path) -> np.ndarray:
    """El STL del paquete de envío (§2), por su papel dentro del ZIP y comprobado por hash."""
    from uos.escena import lee_stl_binario

    zip_ = checkout / ENVIO_ZIP
    if not zip_.is_file():
        raise SystemExit(f"No está {ENVIO_ZIP} en la copia principal.")
    with zipfile.ZipFile(zip_) as z:
        crudo = z.read(STL_EN_ZIP)
    import hashlib

    if hashlib.sha256(crudo).hexdigest() != STL_SHA256:
        raise SystemExit("El STL del paquete no es el que fija §2 (SHA-256 distinto).")
    pos, caras = lee_stl_binario(crudo)
    return pos[caras]


def convierte_escaner(origen: Path, destino: Path) -> None:
    """§5: la lista del escáner pasada al convenio contrario (signo de x e y), sin tocar el
    original. Vale en LPS y en RAS: los dos cambian x e y a la vez, así que el `coordinateSystem`
    declarado se conserva."""
    datos = json.loads(Path(origen).read_text(encoding="utf-8"))
    for p in datos["markups"][0].get("controlPoints", []):
        if "position" in p:
            x, y, z = (float(v) for v in p["position"])
            p["position"] = [-x, -y, z]
    destino.write_text(json.dumps(datos, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


# =========================================================================== #
# §6 y §7 · Puntuación de un registro
# =========================================================================== #
@dataclass
class Observadora:
    """Una observadora ya en los marcos de la medida: CBCT en LPS del DICOM, escáner en
    coordenadas del fichero STL con su convenio resuelto en `previo`."""

    cbct: dict[str, np.ndarray]
    escaner: dict[str, np.ndarray]
    sin_colocar: set[str] = field(default_factory=set)


def descompone(matriz: Sequence[float] | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    t = np.asarray(matriz, dtype=np.float64).reshape(4, 4)
    rot, tr = t[:3, :3], t[:3, 3]
    if not (np.allclose(t[3], [0, 0, 0, 1]) and np.allclose(rot.T @ rot, np.eye(3), atol=1e-9)
            and np.linalg.det(rot) > 0):
        raise SystemExit("La transformada del registro no es rígida.")
    return rot, tr


def vector_tre(rot: np.ndarray, tr: np.ndarray, cbct: np.ndarray,
               escaner: np.ndarray) -> np.ndarray:
    """Punto del escáner llevado al marco del CBCT, menos el del CBCT (LPS; z = +S)."""
    return rot.T @ (escaner - tr) - cbct


def _mediana(x: Sequence[float]) -> float | None:
    return float(np.median(x)) if len(x) else None


def _maximo(x: Sequence[float]) -> float | None:
    return float(np.max(x)) if len(x) else None


def _media(x: Sequence[float]) -> float | None:
    return float(np.mean(x)) if len(x) else None


def por_tipo(filas: list[dict], claves: Sequence[str]) -> dict:
    """§6: por tipo de diente, mediana y máximo de cada valor por punto (más la media de la
    componente vertical, que lleva signo)."""
    salida: dict = {}
    for t in (*TIPOS, "otro"):
        suyas = [f for f in filas if f["type"] == t]
        if not suyas and t == "otro":
            continue
        bloque: dict = {"n": len(suyas), "labels": [f["label"] for f in suyas]}
        for c in claves:
            v = [f[c] for f in suyas if f.get(c) is not None]
            bloque[c] = {"median": _mediana(v), "max": _maximo(v)}
            if c == "vertical_mm":
                bloque[c]["mean"] = _media(v)
        salida[t] = bloque
    return salida


def a1_punto(tre: float, u: float) -> str:
    """§7: cumple si TRE + U ≤ ε, falla si TRE − U > ε, si no indeterminado."""
    if tre + u <= EPSILON_MM:
        return "cumple"
    if tre - u > EPSILON_MM:
        return "falla"
    return "indeterminado"


def a1_registro(filas: list[dict]) -> dict:
    """§7: cumple si cumplen todos, con n ≥ 6 y uno por cuadrante; falla si falla alguno;
    si no, incluido n < 6, indeterminado."""
    veredictos = [f["A1"] for f in filas]
    cuadrantes = sorted({(fdi(f["label"]) or 0) // 10 for f in filas})
    cubiertos = all(c in cuadrantes for c in CUADRANTES)
    if "falla" in veredictos:
        v = "falla"
    elif veredictos and all(x == "cumple" for x in veredictos) and len(filas) >= N_MINIMO \
            and cubiertos:
        v = "cumple"
    else:
        v = "indeterminado"
    return {"verdict": v, "n": len(filas), "minimum_n": N_MINIMO,
            "quadrants": cuadrantes, "required_quadrants": list(CUADRANTES),
            "points": {x: veredictos.count(x) for x in ("cumple", "falla", "indeterminado")}}


def _comprueba(nombre: str, condicion: bool, detalle: str) -> None:
    if not condicion:
        raise SystemExit(f"{nombre}: el `tre.json` no sale de estas entregas ({detalle}). "
                         "Se vuelve a ejecutar §5 con ellas; no se puntúa.")


def _cerca(a: float, b: float) -> bool:
    return abs(float(a) - float(b)) <= COHERENCIA_MM


def puntua_registro(nombre: str, matriz: Sequence[float] | np.ndarray,
                    observadoras: list[Observadora], alturas: np.ndarray, dudosos: set[str],
                    tre_conjunto: dict, tre_por_obs: list[dict | None]) -> dict:
    """§6 y §7 para un registro: recalcula cada punto desde las entregas y lo compara con lo
    que escribió `tre_puntos.py`."""
    rot, tr = descompone(matriz)
    dos = len(observadoras) == 2
    cortes = []
    for o in observadoras:
        dentro, info = sobre_cortes(o.cbct, alturas)
        cortes.append((dentro, info))
    previo_cortes = (tre_conjunto.get("cbct_slices") or {})
    _comprueba(nombre, previo_cortes.get("slices") == len(alturas),
               "no se ejecutó con `--cbct-serie` de esta serie")
    for i, (_, info) in enumerate(cortes):
        suyo = previo_cortes["per_observer"][i]
        _comprueba(nombre, suyo["height_floor_mm"] == info["height_floor_mm"]
                   and suyo["off_slice_mm"] == info["off_slice_mm"],
                   f"cortes de la observadora {i + 1}; ¿el orden de §5, la 1 primero?")

    sin_colocar = set().union(*(o.sin_colocar for o in observadoras))
    todas = set().union(*(set(o.cbct) | set(o.escaner) for o in observadoras))
    comunes = set.intersection(*(set(d) for d, _ in cortes),
                               *(set(o.escaner) for o in observadoras))
    comunes -= dudosos | sin_colocar
    etiquetas = sorted(comunes)

    # §6: puntos excluidos y por qué.
    excluidos: dict[str, list[str]] = {}
    for k in sorted(todas - comunes):
        motivos = []
        for i, (o, (_, info)) in enumerate(zip(observadoras, cortes, strict=True)):
            if k not in o.cbct:
                motivos.append(f"obs{i + 1}: no marcado en el CBCT")
            elif k in info["off_slice_mm"]:
                motivos.append(f"obs{i + 1}: fuera de un corte real "
                               f"({info['off_slice_mm'][k]} mm)")
            if k not in o.escaner:
                motivos.append(f"obs{i + 1}: no marcado en el escáner")
            if k in o.sin_colocar:
                motivos.append(f"obs{i + 1}: sin colocar (positionStatus)")
        if k in dudosos:
            motivos.append("dudoso según la observadora (lista fijada antes de puntuar)")
        excluidos[k] = motivos

    reg = tre_conjunto["existing_registration"]
    por_punto = reg.get("per_point_mm", {})
    _comprueba(nombre, set(por_punto) - dudosos - sin_colocar == comunes,
               "las etiquetas emparejadas no son las mismas")

    filas = []
    for k in etiquetas:
        c = np.mean([d[k] for d, _ in cortes], axis=0)
        s = np.mean([o.escaner[k] for o in observadoras], axis=0)
        v = vector_tre(rot, tr, c, s)
        tre = float(np.linalg.norm(v))
        _comprueba(nombre, _cerca(tre, por_punto[k]), f"TRE de {k}")
        suelos = [info["height_floor_mm"][k] for _, info in cortes]
        fila: dict[str, Any] = {
            "label": k, "type": tipo(k), "quadrant": (fdi(k) or 0) // 10,
            "tre_mm": tre, "vector_lps_mm": v, "vertical_mm": float(v[2]),
            "height_floor_mm_per_observer": suelos, "height_floor_mm": float(max(suelos)),
        }
        if dos:
            (c1, _), (c2, _) = cortes
            d_cbct = float(np.linalg.norm(c1[k] - c2[k]))
            d_ios = float(np.linalg.norm(observadoras[0].escaner[k]
                                         - observadoras[1].escaner[k]))
            disp = tre_conjunto["observers"]
            _comprueba(nombre, _cerca(d_cbct, disp["cbct"]["max_pairwise_mm_per_point"][k])
                       and _cerca(d_ios, disp["ios"]["max_pairwise_mm_per_point"][k]),
                       f"desacuerdo entre observadoras en {k}")
            u = math.sqrt(d_cbct ** 2 + d_ios ** 2 + fila["height_floor_mm"] ** 2)
            fila.update(disagreement_cbct_mm=d_cbct, disagreement_ios_mm=d_ios,
                        disagreement_cbct_vertical_mm=float(abs(c1[k][2] - c2[k][2])),
                        U_mm=u, A1=a1_punto(tre, u))
        fila["A1_plain"] = tre <= EPSILON_MM
        filas.append(fila)

    claves = ["tre_mm", "vertical_mm", "height_floor_mm"]
    if dos:
        claves += ["disagreement_cbct_mm", "disagreement_ios_mm",
                   "disagreement_cbct_vertical_mm", "U_mm"]
    tres = [f["tre_mm"] for f in filas]
    verticales = [f["vertical_mm"] for f in filas]
    resultado: dict[str, Any] = {
        "registration": nombre, "registration_id": tre_conjunto["registration"]["id"],
        "observers": len(observadoras), "conformant": dos,
        "n": len(filas), "points": filas, "excluded": excluidos,
        "doubtful_fixed_before_scoring": sorted(dudosos),
        "tre_mm": {"median": _mediana(tres), "max": _maximo(tres), "mean": _media(tres)},
        "vertical_mm": {"mean": _media(verticales), "median": _mediana(verticales)},
        "height_floor_mm_mean": _media([f["height_floor_mm"] for f in filas]),
        "per_type": por_tipo(filas, claves),
        "per_region_from_tre_puntos": reg.get("per_region", {}),
        "per_region_note": ("Tabla de `tre_puntos.py` tal cual (§6); incluye los puntos "
                            "dudosos o sin colocar, si los hay, que aquí se excluyen."),
        # §6: A1 como máximo ≤ ε; la lectura es la de §7.
        "A1_plain": {"max_le_epsilon": bool(filas) and max(tres) <= EPSILON_MM,
                     "epsilon_mm": EPSILON_MM},
    }
    if dos:
        resultado["disagreement_cbct_vertical_mm_mean"] = _media(
            [f["disagreement_cbct_vertical_mm"] for f in filas])
        resultado["A1"] = a1_registro(filas)
    else:
        resultado["not_conformant"] = NO_CONFORME

    # §6: TRE de cada observadora por separado, como sensibilidad.
    sensibilidad = []
    for i, (o, (dentro, _), tre_i) in enumerate(zip(observadoras, cortes, tre_por_obs,
                                                    strict=True)):
        if tre_i is None:
            continue
        suyas = sorted((set(dentro) & set(o.escaner)) - dudosos - o.sin_colocar)
        pp = tre_i["existing_registration"].get("per_point_mm", {})
        _comprueba(f"{nombre}-obs{i + 1}", set(pp) - dudosos - o.sin_colocar == set(suyas),
                   "las etiquetas emparejadas no son las mismas")
        filas_i = []
        for k in suyas:
            v = vector_tre(rot, tr, dentro[k], o.escaner[k])
            _comprueba(f"{nombre}-obs{i + 1}", _cerca(np.linalg.norm(v), pp[k]), f"TRE de {k}")
            filas_i.append({"label": k, "type": tipo(k), "tre_mm": float(np.linalg.norm(v)),
                            "vertical_mm": float(v[2])})
        sensibilidad.append({
            "observer": i + 1, "n": len(filas_i), "points": filas_i,
            "tre_mm": {"median": _mediana([f["tre_mm"] for f in filas_i]),
                       "max": _maximo([f["tre_mm"] for f in filas_i])},
            "vertical_mm": {"mean": _media([f["vertical_mm"] for f in filas_i])},
            "per_type": por_tipo(filas_i, ["tre_mm", "vertical_mm"])})
    resultado["per_observer"] = sensibilidad
    return resultado


# =========================================================================== #
# §7, §10 y §11 · Lecturas fijadas de antemano
# =========================================================================== #
def lectura_veto(r: dict) -> dict | None:
    """§7: solo con dos observadoras (§3), para R2 y R2b."""
    if not r["conformant"]:
        return None
    v = r["A1"]["verdict"]
    return {"verdict": v, "reading": LECTURA_VETO[v]}


def lectura_sesgo(r: dict) -> dict | None:
    """§7: media de la componente vertical hacia la raíz frente a suelo medio de altura más
    desacuerdo vertical medio en el CBCT (las dos medias sobre los puntos comunes)."""
    if not r["conformant"] or not r["n"]:
        return None
    media = r["vertical_mm"]["mean"]
    umbral = r["height_floor_mm_mean"] + r["disagreement_cbct_vertical_mm_mean"]
    supera = media > umbral
    return {"vertical_mean_mm": media, "height_floor_mean_mm": r["height_floor_mm_mean"],
            "disagreement_cbct_vertical_mean_mm": r["disagreement_cbct_vertical_mm_mean"],
            "threshold_mm": umbral, "exceeds": supera,
            "reading": LECTURA_SESGO if supera else
            "no supera la suma: la lectura de §7 no se da.",
            "reference_note": NOTA_SESGO}


def lee_declaracion(checkout: Path) -> dict | None:
    """§10: el `U_mm` de R1, o `None` si no está o no es el fijado."""
    ruta = checkout / DECLARACION_R1
    if not ruta.is_file():
        return None
    if _sha(ruta) != DECLARACION_R1_SHA256:
        raise SystemExit(f"{DECLARACION_R1} no es la declaración fijada en §10 (SHA-256).")
    d = json.loads(ruta.read_text())
    return {"path": DECLARACION_R1, "sha256": DECLARACION_R1_SHA256, "U_mm": float(d["U_mm"])}


def lectura_u_r1(r1: dict, declaracion: dict | None) -> dict:
    """§10: mediana del TRE de R1 frente a la U declarada; descriptiva."""
    if declaracion is None:
        return {"done": False, "reading": "la declaración de R1 no existe: esta lectura no se "
                                          "hace, y se dice (§10)."}
    if not r1["n"]:
        return {"done": False, "reading": "R1 no tiene puntos comunes: no hay mediana."}
    mediana = r1["tre_mm"]["median"]
    cubre = mediana <= declaracion["U_mm"]
    salida = {"done": True, "tre_median_mm": mediana, "U_mm": declaracion["U_mm"],
              "covered": cubre, "reading": LECTURA_U_R1[cubre],
              "note": ("Descriptiva: no decide A1, no excluye puntos y no ajusta nada (§10).")}
    if not r1["conformant"]:
        salida["not_conformant"] = NO_CONFORME
    return salida


PREDICCIONES = "data/processed/sesgo-vertical"
"""§11: la predicción del sesgo vertical de R1 la escribe `scripts/sesgo_vertical.py` una sola vez,
en `<esta carpeta>/<commit[:12]>/prediccion.json`."""
ESQUEMA_PREDICCION = "histora-sesgo-vertical/1.0"


def busca_prediccion(checkout: Path, ruta: Path | None) -> Path | None:
    """La predicción pedida, o la única que hay en la copia principal; `None` si no hay."""
    if ruta is not None:
        if not Path(ruta).is_file():
            raise SystemExit("La predicción indicada no existe.")
        return Path(ruta)
    halladas = sorted((checkout / PREDICCIONES).glob("*/prediccion.json"))
    if len(halladas) > 1:
        raise SystemExit(f"Hay {len(halladas)} predicciones bajo {PREDICCIONES}: se indica "
                         "cuál con `--prediccion`.")
    return halladas[0] if halladas else None


def _texto_protocolo() -> str:
    return (RAIZ / PROTOCOLO).read_text(encoding="utf-8")


def _primer_commit(texto: str) -> str | None:
    """El commit más antiguo que cambia cuántas veces aparece `texto` en el pre-registro: el
    que lo anotó."""
    try:
        r = subprocess.run(["git", "log", "--reverse", "--format=%H", "-S", texto, "--",
                            PROTOCOLO], cwd=RAIZ, capture_output=True, text=True)
    except OSError:
        return None
    lineas = r.stdout.split()
    return lineas[0] if r.returncode == 0 and lineas else None


def _antecesor_estricto(a: str, b: str) -> bool:
    if a == b:
        return False
    try:
        return subprocess.run(["git", "merge-base", "--is-ancestor", a, b], cwd=RAIZ,
                              capture_output=True).returncode == 0
    except OSError:
        return False


def problemas_de_prediccion(ruta: Path, sha: str, entregas: Sequence[Entrega],
                            ensayo: bool) -> list[str]:
    """§11: por qué no se puede hacer la lectura con esta predicción; vacía si se puede.

    - Su `run-record.json`: `status: ok`, árbol limpio, y la carpeta de entregas vacía al
      empezar y justo antes de escribir la predicción.
    - Real, no en ensayo: su SHA-256 anotado en el pre-registro, en un commit **anterior**
      (antecesor estricto) al que anotó cualquier entrega (§3, §11)."""
    problemas = []
    rr_ruta = Path(ruta).parent / "run-record.json"
    rr = json.loads(rr_ruta.read_text()) if rr_ruta.is_file() else None
    if rr is None:
        problemas.append("la predicción no tiene su run-record.json")
    else:
        if rr.get("status") != "ok":
            problemas.append(f"su ejecución acabó en `{rr.get('status')}`, no en `ok`")
        if (rr.get("code") or {}).get("git_dirty") is not False:
            problemas.append("no consta que se ejecutara con el árbol limpio")
        guarda = rr.get("annotations_guard") or {}
        cheques = guarda.get("checks") or []
        if not (guarda.get("empty") is True and len(cheques) >= 2
                and all(c.get("empty") is True for c in cheques)):
            problemas.append("no consta la carpeta de entregas vacía al empezar y antes de "
                             "escribir la predicción")
    if ensayo:
        return problemas
    if sha not in _texto_protocolo():
        problemas.append(f"su SHA-256 no está anotado en {PROTOCOLO}")
        return problemas
    suyo = _primer_commit(sha)
    for e in entregas:
        for m, h in e.sha256.items():
            otro = _primer_commit(h)
            if suyo is None or otro is None or not _antecesor_estricto(suyo, otro):
                problemas.append(f"su SHA-256 no se anotó en un commit anterior al que anotó "
                                 f"`{FICHEROS[m]}` de la {e.papel}")
    return problemas


def lee_prediccion(ruta: Path | None, entregas: Sequence[Entrega] = (),
                   ensayo: bool = True) -> dict | None:
    """El fichero de la predicción, comprobado por su esquema, y lo que impide leerlo
    (`problems`, §11); `None` si no hay."""
    if ruta is None:
        return None
    d = json.loads(Path(ruta).read_text())
    if d.get("schema") != ESQUEMA_PREDICCION or d.get("stage") != "prediccion":
        raise SystemExit(f"La predicción no es un `prediccion.json` de {ESQUEMA_PREDICCION}.")
    sha = _sha(Path(ruta))
    return {"sha256": sha, "prediction": d.get("prediction"), "reason": d.get("reason"),
            "problems": problemas_de_prediccion(Path(ruta), sha, entregas, ensayo)}


def lectura_prediccion(r1: dict, prediccion: dict | None) -> dict:
    """§11: la media de la componente vertical de R1 frente al intervalo predicho.

    La redacción y la regla (dentro, fuera, no legible) son las de `sesgo_vertical.lectura`, que
    fija la predicción; aquí solo se le pasan los valores de §6. Una predicción que no consta
    hecha y fijada antes de la primera entrega no se lee, y se dice por qué."""
    import sesgo_vertical

    if prediccion is not None and prediccion.get("problems"):
        return {"done": False, "inside": None, "readable": None,
                "reading": "no se hace: " + "; ".join(prediccion["problems"]),
                "problems": prediccion["problems"], "prediction_sha256": prediccion["sha256"]}
    media = r1["vertical_mm"]["mean"] if r1["n"] else None
    salida = sesgo_vertical.lectura(
        media, prediccion["prediction"] if prediccion else None,
        observadoras=r1["observers"],
        desacuerdo_vertical_mm=r1.get("disagreement_cbct_vertical_mm_mean"))
    salida["done"] = salida["inside"] is not None or salida["readable"] is False
    salida["prediction_sha256"] = prediccion["sha256"] if prediccion else None
    return salida


# =========================================================================== #
# Informe
# =========================================================================== #
def _f(x: float | None) -> str:
    return "—" if x is None else f"{x:.2f}"


def _fs(x: float | None) -> str:
    return "—" if x is None else f"{x:+.2f}"


def informe_md(salida: dict) -> str:
    lin = ["# TRE del caso A: lo que piden §6 y §7 del pre-registro", ""]
    if salida.get("rehearsal"):
        lin += ["**ENSAYO con puntos sintéticos.** No es una puntuación ni un TRE.", ""]
    lin += [salida["scope"], ""]
    for nombre, r in salida["registrations"].items():
        lin += [f"## {nombre}", ""]
        if r is None:
            lin += ["Sin salida de `tre_puntos.py`: no puntuado.", ""]
            continue
        if not r["conformant"]:
            lin += [f"**{r['not_conformant'].capitalize()}.**", ""]
        lin += [f"Puntos comunes: {r['n']}. TRE mediano {_f(r['tre_mm']['median'])} mm, "
                f"máximo {_f(r['tre_mm']['max'])} mm. Componente vertical media "
                f"{_fs(r['vertical_mm']['mean'])} mm (+ hacia +S, la raíz).", ""]
        cab = "| Punto | Tipo | TRE (mm) | Vertical (mm) | Suelo (mm) |"
        sep = "|---|---|---:|---:|---:|"
        if r["conformant"]:
            cab += " d CBCT | d escáner | Δz CBCT | U | A1 |"
            sep += "---:|---:|---:|---:|---|"
        lin += [cab, sep]
        for f in r["points"]:
            fila = (f"| {f['label']} | {f['type']} | {f['tre_mm']:.2f} | "
                    f"{f['vertical_mm']:+.2f} | {f['height_floor_mm']:.2f} |")
            if r["conformant"]:
                fila += (f" {f['disagreement_cbct_mm']:.2f} | {f['disagreement_ios_mm']:.2f} | "
                         f"{f['disagreement_cbct_vertical_mm']:.2f} | {f['U_mm']:.2f} | "
                         f"{f['A1']} |")
            lin.append(fila)
        lin += ["", "| Tipo | n | TRE mediana | TRE máximo | Vertical media |",
                "|---|---:|---:|---:|---:|"]
        for t, b in r["per_type"].items():
            lin.append(f"| {t} | {b['n']} | {_f(b['tre_mm']['median'])} | "
                       f"{_f(b['tre_mm']['max'])} | {_fs(b['vertical_mm']['mean'])} |")
        lin.append("")
        if r["excluded"]:
            lin += ["Excluidos:", ""]
            lin += [f"- {k}: {'; '.join(m)}" for k, m in r["excluded"].items()]
            lin.append("")
        lin.append(f"A1 de §6 (máximo ≤ {EPSILON_MM} mm): "
                   f"{'sí' if r['A1_plain']['max_le_epsilon'] else 'no'}.")
        if r["conformant"]:
            a = r["A1"]
            lin.append(f"A1 de §7: **{a['verdict']}** ({a['points']}, n = {a['n']}, "
                       f"cuadrantes {a['quadrants']}).")
        for s in r["per_observer"]:
            lin.append(f"Sensibilidad, observadora {s['observer']}: TRE mediano "
                       f"{_f(s['tre_mm']['median'])} mm, máximo {_f(s['tre_mm']['max'])} mm, "
                       f"vertical media {_fs(s['vertical_mm']['mean'])} mm.")
        lin.append("")
    lin += ["## Lecturas fijadas", ""]
    for nombre, lec in salida["readings"]["veto"].items():
        lin.append(f"- Veto de {nombre} (§7): " + (f"**{lec['verdict']}**: {lec['reading']}"
                                                   if lec else "no se lee (§3)."))
    for nombre, lec in salida["readings"]["vertical_bias"].items():
        lin.append(f"- Sesgo vertical de {nombre} (§7): " + (
            f"media {_fs(lec['vertical_mean_mm'])} mm frente a {lec['threshold_mm']:.2f} mm; "
            f"{lec['reading']}" if lec else "no se lee (§3)."))
    u = salida["readings"]["R1_declared_uncertainty"]
    lin.append("- U declarada de R1 (§10): " + (
        f"TRE mediano {u['tre_median_mm']:.2f} mm frente a U = {u['U_mm']:.2f} mm: "
        f"«{u['reading']}»." if u["done"] else u["reading"]))
    p = salida["readings"]["R1_vertical_prediction"]
    if p.get("inside") is not None:
        lo, hi = p["prediction"]["interval_mm"]
        texto = (f"media {_fs(p['mean_vertical_mm'])} mm frente a [{lo:+.2f}, {hi:+.2f}] mm: "
                 f"«{p['reading']}».")
    else:
        texto = f"«{p['reading']}»."
    lin.append("- Predicción vertical de R1 (§11): " + texto)
    lin += ["", "No es validación clínica: un caso, una arcada, como mucho ocho puntos (§9).", ""]
    return "\n".join(lin)


# =========================================================================== #
# Disciplina: guardas, salidas
# =========================================================================== #
def checkout_principal() -> Path:
    return rn.checkout_principal()


def _revision() -> dict:
    return rn._revision()


def _entorno() -> dict:
    return rn._entorno()


def _protocolo_sin_cambios() -> bool:
    try:
        return subprocess.run(["git", "diff", "--quiet", "HEAD", "--", PROTOCOLO], cwd=RAIZ,
                              capture_output=True).returncode == 0
    except OSError:
        return False


def comprueba_protocolo() -> dict:
    """El pre-registro está versionado y sin cambios; se guarda su blob de git."""
    if not _git_rastrea(PROTOCOLO):
        raise SystemExit(f"{PROTOCOLO} no está en git.")
    if not _protocolo_sin_cambios():
        raise SystemExit(f"{PROTOCOLO} tiene cambios sin confirmar: se puntúa desde el commit "
                         "que los anota.")
    blob = subprocess.run(["git", "rev-parse", f"HEAD:{PROTOCOLO}"], cwd=RAIZ, check=True,
                          capture_output=True, text=True).stdout.strip()
    return {"path": PROTOCOLO, "git_blob": blob}


def _dentro_de(ruta: Path, carpeta: Path) -> bool:
    try:
        ruta.resolve().relative_to(carpeta.resolve())
    except ValueError:
        return False
    return True


def comprueba_rutas(args: argparse.Namespace, checkout: Path) -> None:
    """Real: entregas en la carpeta de entregas y puntuación bajo `puntos-anatomicos/`.
    Ensayo: lo contrario, y solo mientras la carpeta de entregas no tenga ningún fichero."""
    entregas = checkout / rn.ANOTACIONES
    obs = [p for p in (args.obs1, args.obs2) if p is not None]
    if args.ensayo:
        rn.comprueba_anotaciones(entregas)
        for p in [*obs, args.puntuacion]:
            if _dentro_de(p, checkout / PUNTOS):
                raise SystemExit("Un ensayo no lee ni escribe bajo "
                                 f"{PUNTOS}: es donde van las entregas y la puntuación real.")
        return
    for p in obs:
        if not _dentro_de(p, entregas) or p.resolve().parent != entregas.resolve():
            raise SystemExit(f"Cada entrega es una carpeta de {rn.ANOTACIONES} (§3).")
    if not _dentro_de(args.puntuacion, checkout / PUNTOS) or _dentro_de(args.puntuacion,
                                                                       entregas):
        raise SystemExit(f"La puntuación vive bajo {PUNTOS} (§5), fuera de la carpeta de "
                         "entregas: los ficheros recibidos no se tocan (§6).")


def comprueba_entregas_anotadas(entregas: list[Entrega]) -> None:
    """§3: «Al recibir cada entrega se anota su SHA-256 y la fecha, antes de ejecutar nada.»"""
    texto = _texto_protocolo()
    for e in entregas:
        for m, h in e.sha256.items():
            if h not in texto:
                raise SystemExit(f"El SHA-256 de `{FICHEROS[m]}` de la {e.papel} no está "
                                 f"anotado en {PROTOCOLO} (§3).")


def dudosos_anotados(texto: str) -> list[set[str]]:
    """§6: cada línea del pre-registro que empieza por `LINEA_DUDOSOS` (tras un guion o unas
    negritas), con su lista; `ninguno` es la lista vacía."""
    patron = re.compile(r"^\s*(?:[-*]\s+)?(?:\*\*)?" + re.escape(LINEA_DUDOSOS)
                        + r"(?:\*\*)?\s*(.*?)\s*\.?\s*$", re.M)
    salida = []
    for m in patron.finditer(texto):
        valor = m.group(1).strip()
        salida.append(set() if valor.lower() == "ninguno" else _lista(valor))
    return salida


def _dudosos_de(registro: dict) -> set[str] | None:
    argv = registro.get("argv") or []
    if "--dudosos" not in argv:
        return None
    i = argv.index("--dudosos")
    return _lista(argv[i + 1]) if i + 1 < len(argv) else set()


def comprueba_dudosos(dudosos: set[str], base: Path) -> None:
    """§6: «La lista de exclusiones por notas se fija y se anota antes de ejecutar la
    puntuación.» Real: la lista es la de la única línea `LINEA_DUDOSOS` del pre-registro, y la
    de toda puntuación anterior de esta carpeta."""
    anotadas = dudosos_anotados(_texto_protocolo())
    if len(anotadas) != 1:
        raise SystemExit(f"{PROTOCOLO} tiene {len(anotadas)} líneas «{LINEA_DUDOSOS}»: la lista "
                         "de dudosos se anota una vez, antes de puntuar (§6).")
    if anotadas[0] != dudosos:
        raise SystemExit(f"`--dudosos` no es la lista anotada en {PROTOCOLO} (§6).")
    for previa in sorted(base.glob("lectura-*/run-record.json")) if base.is_dir() else []:
        suyos = _dudosos_de(json.loads(previa.read_text()))
        if suyos is not None and suyos != dudosos:
            raise SystemExit(f"{previa.parent.name} puntuó con otra lista de dudosos: la lista "
                             "no cambia después de ver un TRE (§6).")


def argv_registrado(args: argparse.Namespace) -> list[str]:
    """Los argumentos ya interpretados, con cada ruta sustituida por su papel."""
    salida = ["scripts/puntua_tre_caso_a.py", args.sub, "--obs1", "<observadora 1>"]
    if args.obs2 is not None:
        salida += ["--obs2", "<observadora 2>"]
    if args.sub == "previo":
        salida += ["--stl-obs1", args.stl_obs1]
        if args.stl_obs2:
            salida += ["--stl-obs2", args.stl_obs2]
    else:
        salida += ["--dudosos", ",".join(sorted(_lista(args.dudosos))),
                   "--cbct-serie", "<serie CBCT>"]
        if args.prediccion is not None:
            salida += ["--prediccion", "<predicción>"]
    salida += ["--puntuacion", "<puntuación>"]
    return salida + (["--ensayo"] if args.ensayo else [])


def _lista(texto: str) -> set[str]:
    return {x.strip() for x in texto.split(",") if x.strip()}


def analizador() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 allow_abbrev=False)
    sub = ap.add_subparsers(dest="sub", required=True)
    comunes = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    comunes.add_argument("--obs1", type=Path, required=True,
                         help="Carpeta de la entrega de la observadora 1 (§3).")
    comunes.add_argument("--obs2", type=Path,
                         help="La de la observadora 2. Sin ella, todo es no conforme (§3).")
    comunes.add_argument("--puntuacion", type=Path, required=True,
                         help="La carpeta `puntuacion-<fecha>` de §5.")
    comunes.add_argument("--ensayo", action="store_true",
                         help="Ensayo con puntos sintéticos: ver la ayuda general.")
    p = sub.add_parser("previo", parents=[comunes], allow_abbrev=False,
                       help="§5: convenio del STL, antes de puntuar.")
    p.add_argument("--stl-obs1", choices=("lps", "ras"), required=True,
                   help="Cómo declara la observadora 1 que cargó el STL.")
    p.add_argument("--stl-obs2", choices=("lps", "ras"),
                   help="Cómo declara la observadora 2 que cargó el STL.")
    q = sub.add_parser("puntua", parents=[comunes], allow_abbrev=False,
                       help="§6, §7, §10 y §11 sobre las salidas de `tre_puntos.py`.")
    q.add_argument("--dudosos", required=True,
                   help="Etiquetas que una observadora señaló como dudosas, separadas por "
                        "comas, fijadas antes de puntuar (§6). \"\" si ninguna.")
    q.add_argument("--cbct-serie", type=Path, required=True,
                   help="La serie marcada, la misma que se pasó a `tre_puntos.py`.")
    q.add_argument("--prediccion", type=Path,
                   help="El `prediccion.json` del sesgo vertical de R1 (§11). Por omisión, "
                        f"el único que haya bajo {PREDICCIONES}.")
    return ap


def _escribe(ruta: Path, datos: dict) -> None:
    if ruta.exists():
        raise SystemExit(f"{ruta.name} ya existe: no se pisa.")
    ruta.write_text(json.dumps(_a_json(datos), indent=1, ensure_ascii=False) + "\n")


def ejecuta_previo(args: argparse.Namespace, entregas: list[Entrega], checkout: Path,
                   salida: Path) -> dict:
    triangulos = carga_stl(checkout)
    declarados = [args.stl_obs1, args.stl_obs2][:len(entregas)]
    if len(entregas) == 2 and declarados[1] is None:
        raise SystemExit("Falta `--stl-obs2`: cada observadora declara su convenio (§5).")
    # §5.1: un punto sin colocar cuenta como no marcado; su posición es la que deja Slicer por
    # omisión, no una marca, así que no entra en la prueba del convenio.
    fuera = [sorted(set(e.sin_colocar.get("escaner", []))) for e in entregas]
    pruebas = [prueba_convenio({k: v for k, v in e.escaner_lps.items() if k not in f},
                               triangulos, d)
               for e, f, d in zip(entregas, fuera, declarados, strict=True)]
    resuelto = all(p["resolved"] for p in pruebas)
    comun = pruebas[0]["used"]
    escaner_para_tre = {"obs1": "original"}
    if len(entregas) == 2:
        escaner_para_tre["obs2"] = "original"
        if resuelto and pruebas[1]["used"] != comun:
            convierte_escaner(Path(args.obs2) / FICHEROS["escaner"],
                              salida / "obs2-escaner.convertido.mrk.json")
            escaner_para_tre["obs2"] = "previo/obs2-escaner.convertido.mrk.json"
    datos = {
        "stl_sha256": STL_SHA256, "rehearsal": args.ensayo,
        "deliveries": [{"observer": i + 1, "sha256": e.sha256} for i, e in enumerate(entregas)],
        "convention": [{"observer": i + 1, **p, "not_placed_excluded": f}
                       for i, (p, f) in enumerate(zip(pruebas, fuera, strict=True))],
        "resolved": resuelto,
        "tre_puntos_stl_loaded_as": comun.lower() if resuelto and comun else None,
        "scanner_file_for_tre_puntos": escaner_para_tre if resuelto else None,
        "not_placed": [{"observer": i + 1, **e.sin_colocar} for i, e in enumerate(entregas)],
        "descriptions": [{"observer": i + 1, **e.descripciones} for i, e in enumerate(entregas)],
        "note": ("Las etiquetas con descripción o notas de duda se fijan en `--dudosos` y se "
                 "anotan en el pre-registro antes de puntuar (§6). Sin registro: nada de esto "
                 "depende de la pose."),
    }
    _escribe(salida / "previo.json", datos)
    for i, p in enumerate(pruebas):
        estado = (f"usa {p['used']}" + (" (corregido)" if p["corrected"] else "")
                  if p["resolved"] else "SIN RESOLVER")
        print(f"· observadora {i + 1}: declarado {p['declared']}, {estado}")
    return {"stages": ["previo"]}


def _tre(carpeta: Path) -> dict | None:
    ruta = carpeta / "tre.json"
    return json.loads(ruta.read_text()) if ruta.is_file() else None


def matriz_de(nombre: str, checkout: Path) -> tuple[str, np.ndarray, dict]:
    """§4: el registro del contenedor fijado, comprobado por su SHA-256, elegido como lo
    elige `tre_puntos.py`."""
    rel, sha = CONTENEDORES[nombre]
    ruta = checkout / rel
    if not ruta.is_file() or _sha(ruta) != sha:
        raise SystemExit(f"{nombre}: el contenedor no es el que fija §4.")
    ident, matriz, _, _ = tp.registro_del_volumen(read_manifest(ruta), None)
    return ident, matriz, {"path": rel, "sha256": sha}


def ejecuta_puntua(args: argparse.Namespace, entregas: list[Entrega], checkout: Path,
                   salida: Path) -> dict:
    ruta_previo = Path(args.puntuacion) / "previo" / "previo.json"
    if not ruta_previo.is_file():
        raise SystemExit("Falta `previo/previo.json`: el convenio del STL se comprueba antes "
                         "de puntuar (§5).")
    previo = json.loads(ruta_previo.read_text())
    if previo.get("rehearsal") != args.ensayo:
        raise SystemExit("`previo` y `puntua` no son los dos ensayo o los dos reales.")
    if [d["sha256"] for d in previo["deliveries"]] != [e.sha256 for e in entregas]:
        raise SystemExit("Las entregas no son las que comprobó `previo`.")
    if not previo["resolved"]:
        raise SystemExit("El convenio del STL quedó sin resolver en `previo` (§5): el "
                         "documento dice qué hacer antes de puntuar.")
    observadoras = [
        Observadora(cbct=e.cbct,
                    escaner=a_coordenadas_stl(e.escaner_lps, c["used"]),
                    sin_colocar=set(e.sin_colocar.get("cbct", []))
                    | set(e.sin_colocar.get("escaner", [])))
        for e, c in zip(entregas, previo["convention"], strict=True)]
    alturas = tp.alturas_de_la_serie(args.cbct_serie)
    dudosos = _lista(args.dudosos)
    marcadas = set().union(*(set(e.cbct) | set(e.escaner_lps) for e in entregas))
    if dudosos - marcadas:
        raise SystemExit(f"`--dudosos` nombra etiquetas que nadie marcó: "
                         f"{sorted(dudosos - marcadas)}.")
    dos = len(entregas) == 2
    registros: dict[str, Any] = {}
    contenedores: dict[str, Any] = {}
    for nombre in CONTENEDORES:
        base = Path(args.puntuacion)
        conjunto = _tre(base / nombre)
        if conjunto is None:
            if not args.ensayo:
                raise SystemExit(f"Falta `{nombre}/tre.json`: §6 informa los tres registros.")
            registros[nombre] = None
            continue
        por_obs: list[dict | None] = (
            [_tre(base / f"{nombre}-obs{i + 1}") for i in range(len(entregas))] if dos
            else [None])
        if dos and any(x is None for x in por_obs) and not args.ensayo:
            raise SystemExit(f"Faltan las ejecuciones por observadora de {nombre} (§5).")
        ident, matriz, contenedores[nombre] = matriz_de(nombre, checkout)
        if conjunto["registration"]["id"] != ident:
            raise SystemExit(f"{nombre}: `tre.json` evaluó otro registro.")
        if conjunto["observers"]["cbct"]["observers"] != len(entregas):
            raise SystemExit(f"{nombre}: `tre.json` no tiene {len(entregas)} observadora(s).")
        registros[nombre] = puntua_registro(nombre, matriz, observadoras, alturas, dudosos,
                                            conjunto, por_obs)
    r1 = registros.get("R1")
    lecturas = {
        "veto": {n: lectura_veto(registros[n]) for n in VETADOS if registros.get(n)},
        "vertical_bias": {n: lectura_sesgo(registros[n]) for n in VETADOS
                          if registros.get(n)},
        "R1_declared_uncertainty": (lectura_u_r1(r1, lee_declaracion(checkout)) if r1 else
                                    {"done": False, "reading": "R1 no puntuado."}),
        "R1_vertical_prediction": (
            lectura_prediccion(r1, lee_prediccion(busca_prediccion(checkout, args.prediccion),
                                                  entregas, args.ensayo))
            if r1 else {"done": False, "reading": "R1 no puntuado."}),
    }
    datos = {
        "rehearsal": args.ensayo, "conformant": dos,
        "deliveries": [{"observer": i + 1, "sha256": e.sha256} for i, e in enumerate(entregas)],
        "containers": contenedores, "slices": len(alturas),
        "vector_convention": ("registered scanner landmark in the CBCT frame minus CBCT "
                              "landmark, DICOM LPS; vertical = z, positive towards +S (towards "
                              "the root in the upper arch)"),
        "registrations": registros, "readings": lecturas,
        "scope": ("TRE con puntos anatómicos de este caso. No es validación clínica, no mide el "
                  "método en general y no se escribe en el .uos (§8, §9)."),
    }
    _escribe(salida / "puntuacion.json", datos)
    (salida / "puntuacion.md").write_text(informe_md(_a_json(datos)), encoding="utf-8")
    for nombre, r in registros.items():
        if r is None:
            print(f"· {nombre}: sin salida de tre_puntos.py")
            continue
        a1 = r["A1"]["verdict"] if r["conformant"] else "no conforme"
        print(f"· {nombre}: n {r['n']}, TRE mediano {_f(r['tre_mm']['median'])} mm, "
              f"vertical media {_fs(r['vertical_mm']['mean'])} mm, A1 §7 {a1}")
    return {"stages": ["puntuacion"]}


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv if argv is None else argv)
    args = analizador().parse_args(argv[1:])
    checkout = checkout_principal()

    # --- Disciplina, antes de leer ningún punto.
    codigo = _revision()
    protocolo = None
    if not args.ensayo:
        if codigo["git_head"] is None or codigo["git_dirty"]:
            raise SystemExit("El árbol de código está sucio (o no hay git): se puntúa desde "
                             "un commit limpio.")
        protocolo = comprueba_protocolo()
    comprueba_rutas(args, checkout)
    entregas = [lee_entrega(args.obs1, "observadora 1")]
    if args.obs2 is not None:
        entregas.append(lee_entrega(args.obs2, "observadora 2"))
    base = Path(args.puntuacion)
    if not args.ensayo:
        comprueba_entregas_anotadas(entregas)
        if args.sub == "puntua":
            comprueba_dudosos(_lista(args.dudosos), base)
    if args.sub == "previo":
        salida = base / "previo"
    else:
        etiqueta = "ensayo" if args.ensayo else "lectura"
        salida = base / f"{etiqueta}-{(codigo['git_head'] or 'sin-git')[:12]}"
    if salida.exists():
        raise SystemExit(f"{salida.name} ya existe: una ejecución no se pisa.")
    previas = sorted(p.name for p in base.glob("lectura-*")) if base.is_dir() else []

    registro: dict[str, Any] = {
        "schema": "histora-run-record/1.0", "script": "scripts/puntua_tre_caso_a.py",
        "subcommand": args.sub, "status": "running", "argv": argv_registrado(args),
        "rehearsal": args.ensayo, "protocol": protocolo, "code": codigo,
        "environment": _entorno(),
        "deliveries": [{"observer": i + 1, "sha256": e.sha256} for i, e in enumerate(entregas)],
        "previous_scoring_runs": previas,
        "started_at": datetime.now(UTC).isoformat(), "finished_at": None,
        "scope": "Case A landmark TRE as pre-registered. Not clinical validation.",
    }
    salida.mkdir(parents=True)
    rn.escribe_registro(salida, registro)
    estado, tipo_error = "error", "desconocido"
    resultado: dict = {}
    try:
        if args.sub == "previo":
            resultado = ejecuta_previo(args, entregas, checkout, salida)
        else:
            resultado = ejecuta_puntua(args, entregas, checkout, salida)
        estado, tipo_error = "ok", ""
    except BaseException as exc:
        tipo_error = type(exc).__name__
        raise
    finally:
        registro.update(resultado)
        registro["status"] = estado
        registro["error_type"] = tipo_error or None
        registro["finished_at"] = datetime.now(UTC).isoformat()
        registro["outputs"] = {p.name: _sha(p) for p in sorted(salida.iterdir())
                               if p.is_file() and p.name != "run-record.json"}
        rn.escribe_registro(salida, registro)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
