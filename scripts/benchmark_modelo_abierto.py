#!/usr/bin/env python
"""Banco del modelo abierto: ¿numera y separa los dientes tan bien como C3, en arcadas sin ver?

    ~/.venvs/dental-gpu/bin/python scripts/benchmark_modelo_abierto.py predice --parte dificiles \\
        --checkpoint data/processed/modelo-fdi-abierto-2/pruebas/firme157-s1.pt
    uv run python scripts/benchmark_modelo_abierto.py evalua --parte dificiles \\
        --modelo c3 --modelo firme157-s1

Ver `docs/research/modelo-fdi-abierto.md`. La medida de la primera versión, `abierto-1`, se hizo
desde `849995d`, con otras partes cerradas.

**Se mide lo que se ejecuta.** Los números los pone `segmentar_fdi.numera`, y después va la cadena
entera, como en un caso: el filtro de terceros molares, las cinco limpiezas de `caso_completo.py` y
la frontera entre dientes al surco (`separa_piezas`). Sin la lista de piezas del paciente (`libre`)
y con ella (`lista`, la del experto, completa y sin errores).

**Las partes**

- `elegir`, 38 arcadas abiertas de Poseidon3D, y `dificiles`, las 39 de sus dos `test`, con las que
  se midió `abierto-1`: para elegir la receta. Lo que salga no es prueba.
- `ejemplo`, las dos del caso de ejemplo, que tampoco están en el entrenamiento.
- `clinica-vista`, 80 casos de Bite2Text: para saber qué esperar fuera de Poseidon3D.
- `examen`, 201 arcadas numeradas de IOSLandmarks-1k que nadie ha visto
  (`fetch_ioslandmarks.py`), y `clinica`, los demás casos de Bite2Text en los que se puede mirar
  algo. ⚠️ Se miden **una sola vez**, con los pesos ya fijados (`PESOS`) y desde un commit limpio:
  `predice` con cada modelo y después `medida`. En `clinica` C3 y `abierto-1` ya se midieron. Con
  ella no se ha elegido nada, y lo que C3 puso allí se reutiliza.

**Los escaneos de Bite2Text** son de pacientes de una clínica, con otro escáner, y no traen los
dientes marcados. Lo que se mira es si los números de cada cuadrante pueden ser: seguidos desde el
incisivo, y sin los que el informe da por ausentes (`secuencia_posible`). Sirven para medir, no para
entrenar: su licencia no deja usarlos en un producto.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import importlib.util
import io
import json
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

RESUMEN_EN = "Scores the openly licensed scanner FDI model against C3 on unseen scans."
RAIZ = Path(__file__).resolve().parent.parent
for _src in sorted(RAIZ.glob("packages/*/src")):
    sys.path.insert(0, str(_src))

from analysis_agents.colocacion import coloca  # noqa: E402
from analysis_agents.denticion import (  # noqa: E402
    TALLAS_TEETH3DS,
    Limites,
    Seguridad,
    Tallas,
    area_minima,
    avisos,
    avisos_de_duda,
    codigos_de_arcada,
    compara,
    dudas,
    registro,
)
from analysis_agents.identidad import (  # noqa: E402
    areas_de_instancia,
    quita_terceros_molares_pequenos,
)
from analysis_agents.margen_metricas import (  # noqa: E402
    CORONA_MINIMA_CONSERVADA,
    area_por_vertice,
    metricas_de_arcada,
)
from analysis_agents.separacion import separa_piezas  # noqa: E402


def _carga(nombre: str):  # type: ignore[no-untyped-def]
    if nombre in sys.modules:
        return sys.modules[nombre]
    spec = importlib.util.spec_from_file_location(nombre, RAIZ / f"scripts/{nombre}.py")
    assert spec and spec.loader
    modulo = importlib.util.module_from_spec(spec)
    sys.modules[nombre] = modulo
    spec.loader.exec_module(modulo)
    return modulo


ea = _carga("entrena_fdi_abierto")
bh, fp = ea.bh, ea.fp
bm = _carga("benchmark_margen")
bmo = _carga("benchmark_mordida")
fi = _carga("fetch_ioslandmarks")

SALIDA = RAIZ / "data/processed/modelo-fdi-abierto-2"
CLINICA = ("clinica-vista", "clinica")
UNA_VEZ = ("examen", "clinica")
PARTES = ("elegir", "dificiles", "ejemplo", "clinica-vista", *UNA_VEZ)
VARIANTES = ("libre", "lista")
PARTIDA = 0.10            # una corona está partida si más de esta parte lleva otro número
# Los dos modelos que se comparan en lo que se abre una vez, por la huella de sus pesos.
ABIERTO, C3 = "fdi-abierto-2", "c3"
PESOS = {
    ABIERTO: "278b3fd95518e30db1ca6ba2bcfaddc58a8d7c4fdb4562b0ed316c1afe1161b8",
    C3: bmo.PESOS,
}
# Las arcadas de la clínica son las 804 con las que se midió `abierto-1`, menos las dos de este
# paciente: según la versión 4 de Bite2Text, su escaneo de arriba y el de abajo están cambiados.
CAMBIADO = "F4748"
CLINICA_SHA256 = "709d87b2b3e4c7b77b4baa5f107e224cf57d4c708318243ea7a826e697865318"
# Las fotos de esos pacientes con cada diente numerado por un ortodoncista (IOP-Compass,
# CC BY-NC-SA 4.0, <https://ditto.ing.unimore.it/iop-compass/>). Solo para medir.
IOP = RAIZ / "data/raw/iop-compass"
# Con qué tamaño se cuenta un diente al medir: el mismo para todos los modelos, y el de los bancos
# anteriores. Lo que cada uno usa por dentro es suyo (`tallas_de`).
VARA = TALLAS_TEETH3DS

# Los límites de `para_publicar` y `para_sustituir`, fijados antes de abrir `examen`.
# Ninguno es más fácil que los que se pidieron a `abierto-1`.
MINIMO_LIBRE = 0.90
MINIMO_LISTA = 0.95       # también contando solo las arcadas a las que les falta algún diente
MAXIMO_HUNDIDAS = 0.025   # de las arcadas; a `abierto-1` se le pidió 1 de 39
MAXIMO_DANADAS = 0.02
MAXIMO_BORDE_MM = 0.25
MINIMO_CLINICA = 0.85
MARGEN = 0.01             # de los dientes o de los cuadrantes: lo que se admite por debajo de C3
MARGEN_BORDE_MM = 0.05


# ── De dónde sale cada arcada ───────────────────────────────────────────────────

def casos_de(parte: str) -> list[str]:
    """Los nombres de las arcadas de una parte, `<caso>_<arcada>`."""
    if parte == "ejemplo":
        return list(ea.EJEMPLO)
    if parte == "dificiles":
        return list(ea.arcadas_de("test"))
    if parte == "examen":
        filas = json.loads((fi.NPZ / "revision.json").read_text())["arches"]
        casos = fi.reparto(filas)[parte]
        if fi.huella(casos) != fi.EXAMEN_SHA256:
            raise SystemExit("⚠ las arcadas del examen no son las que se fijaron.")
        return list(casos)
    if parte == "elegir":
        return list(ea.arcadas_de(parte))
    vistos = bmo.casos_de("diseno")
    if parte == "clinica-vista":
        return [f"{c}_{a}" for c in vistos for a in bmo.ARCADAS]
    # Los casos con un informe de cada clínico, con sus dos arcadas: C3 ya las numeró. Y de los
    # demás, las arcadas en las que el informe dice que falta un diente con otro detrás.
    pares = bmo.casos_de("medida")
    casos = [f"{c}_{a}" for c in pares for a in bmo.ARCADAS] + [
        f"{p.name}_{a}" for p in sorted(bmo.BITE2TEXT.iterdir())
        if p.name not in {*vistos, *pares} and (faltan := _faltan(p.name))
        for a in bmo.ARCADAS if (p / f"ios/ios_{a}.stl").is_file()
        and any(f and hay_hueco(f) for q in fp.CUADRANTES[a] if (f := faltan[q]))]
    casos = [c for c in casos if not c.startswith(CAMBIADO)]
    if fi.huella(casos) != CLINICA_SHA256:
        raise SystemExit("⚠ las arcadas de la clínica no son las que se fijaron.")
    return casos


def malla_de(parte: str, caso: str) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Vértices, caras y, donde lo hay, el número que le da el experto a cada vértice."""
    if parte in CLINICA:
        from ingestion_agents.mesh_agent import read_mesh

        paciente, arcada = caso.rsplit("_", 1)
        m = read_mesh(bmo.BITE2TEXT / paciente / f"ios/ios_{arcada}.stl")
        return m["positions"].astype(np.float64), np.asarray(m["faces"], dtype=np.int64), None
    m = fp.carga(fi.NPZ / parte / f"{caso}.npz" if parte == "examen" else ea.ruta_de(caso))
    return (m["pos"].astype(np.float64), m["tri"].astype(np.int64),
            m["labels"].astype(np.int64))


# ── Lo que sale de una arcada ───────────────────────────────────────────────────

def cadena(pos: np.ndarray, tri: np.ndarray, cruda: np.ndarray, arcada: str, tallas: Tallas,
           presentes: set[int], seguridad: Seguridad | None = None
           ) -> tuple[dict[str, np.ndarray], set[int]]:
    """Las etiquetas finales con y sin lista, y en qué cuadrantes salta algún aviso con ella."""
    limpias = _limpias(pos, tri, cruda, tallas)
    lista = bh.lista_de(presentes, arcada)
    areas = areas_de_instancia(pos, tri, limpias)
    c = coloca(pos, tri, limpias, lista, arcada, tallas=tallas, seguridad=seguridad)
    bloque = registro(lista, arcada, areas, compara(areas, lista, arcada, tallas), aplicada=True,
                      colocacion=c.como_dict(limpias))
    avisan = set(avisos(bloque))
    if seguridad is not None:
        avisan |= set(avisos_de_duda([d.como_dict() for d in dudas(
            limpias, area_por_vertice(pos, tri), seguridad, tallas)]))
    return ({"libre": separa_piezas(pos, tri, limpias)[0],
             "lista": separa_piezas(pos, tri, bm.limpieza_actual(pos, c.etiquetas))[0]}, avisan)


def _limpias(pos: np.ndarray, tri: np.ndarray, cruda: np.ndarray, tallas: Tallas) -> np.ndarray:
    e, _ = quita_terceros_molares_pequenos(pos, tri, cruda.astype(np.int64),
                                           tallas.tercer_molar_mm2)
    return np.asarray(bm.limpieza_actual(pos, e))


def mide_arcada(pos: np.ndarray, tri: np.ndarray, pred: np.ndarray, experto: np.ndarray,
                arcada: str) -> dict[str, Any]:
    """Una arcada contra su experto. «Diente bien» es que al menos media corona lleve su número."""
    area = area_por_vertice(pos, tri)
    presentes = sorted(int(c) for c in np.unique(experto) if c > 0)
    bien, perdidos, partidas = [], [], []
    for c in presentes:
        suyo = experto == c
        por = np.bincount(pred[suyo], weights=area[suyo], minlength=100) / area[suyo].sum()
        if por[c] >= 0.5:
            bien.append(c)
        if por[0] > 0.5:
            perdidos.append(c)
        if 1 - por[0] - por[1:].max() > PARTIDA:
            partidas.append(c)
    areas = {int(c): float(area[pred == c].sum()) for c in np.unique(pred) if c > 0}
    inventados = [c for c in codigos_de_arcada(arcada)
                  if c not in presentes and areas.get(c, 0.0) >= area_minima(c, VARA)]
    m = metricas_de_arcada(pos, tri, pred, experto)
    return {
        "teeth": presentes, "right": bien, "lost": perdidos, "invented": inventados,
        "split_crowns": partidas,
        "damaged": [int(t) for t, v in m["per_tooth"].items()
                    if v["retained"] < CORONA_MINIMA_CONSERVADA],
        "contacts_mm": [x["p50_mm"] for x in m["separation"]["contacts"]],
        "bleeding": m["separation"]["teeth_bleeding"],
        "margin_p50_mm": m["margin"]["symmetric_p50_mm"],
        "gum_as_tooth": float(area[(experto == 0) & (pred > 0)].sum() / area[experto == 0].sum()),
        "tooth_as_gum": float(area[(experto > 0) & (pred == 0)].sum() / area[experto > 0].sum()),
        "quadrants": [{
            "quadrant": q, "kind": bh.tipo_de_cuadrante(p),
            "right": all(10 * q + x in bien for x in p),
            "invented": [c for c in inventados if c // 10 == q],
        } for q, p in bh.cuadrantes_de(presentes, arcada).items()],
    }


def _una(trabajo: tuple[str, str, str, Tallas]) -> dict[str, Any]:
    modelo, parte, caso, tallas = trabajo
    arcada = caso.rsplit("_", 1)[1]
    pos, tri, experto = malla_de(parte, caso)
    assert experto is not None
    presentes = {int(c) for c in np.unique(experto) if c > 0}
    finales, avisan = cadena(pos, tri, cruda_de(modelo, parte, caso), arcada, tallas, presentes,
                             seguridad_de(modelo, parte, caso))
    fila: dict[str, Any] = {
        "case": caso, "jaw": arcada, "alerts": sorted(avisan),
        **{v: mide_arcada(pos, tri, finales[v], experto, arcada) for v in VARIANTES}}
    for q in fila["libre"]["quadrants"]:
        q["alert"] = q["quadrant"] in avisan
    return fila


def resume(filas: list[dict[str, Any]], variante: str) -> dict[str, Any]:
    """Las cifras de un modelo sobre una parte con los dientes marcados."""
    x = [f[variante] for f in filas]
    con_falta = [f for f in x if fi.les_falta(f["teeth"])]
    contactos = [c for f in x for c in f["contacts_mm"] if c is not None]
    fuera: dict[str, Any] = {
        "arches": len(x), "teeth": sum(len(f["teeth"]) for f in x),
        **{k: sum(len(f[k]) for f in x) for k in ("right", "lost", "invented", "split_crowns",
                                                  "damaged")},
        "missing": {"arches": len(con_falta), "teeth": sum(len(f["teeth"]) for f in con_falta),
                    "right": sum(len(f["right"]) for f in con_falta)},
        "invented_8": sum(c % 10 == 8 for f in x for c in f["invented"]),
        "bleeding": sum(f["bleeding"] for f in x),
        "contact_p50_mm": float(np.median(contactos)),
        "contacts_over_1mm": sum(c > 1.0 for c in contactos), "contacts": len(contactos),
        "unresolved_contacts": sum(c is None for f in x for c in f["contacts_mm"]),
        "margin_p50_mm": float(np.median([f["margin_p50_mm"] for f in x
                                          if f["margin_p50_mm"] is not None])),
        "gum_as_tooth": float(np.mean([f["gum_as_tooth"] for f in x])),
        "tooth_as_gum": float(np.mean([f["tooth_as_gum"] for f in x])),
        "worst_arch": min(len(f["right"]) / len(f["teeth"]) for f in x),
        "arches_under_half": sum(2 * len(f["right"]) < len(f["teeth"]) for f in x),
    }
    for tipo in ("complete", "gap", "short"):
        suyos = [q for f in x for q in f["quadrants"] if q["kind"] == tipo]
        fuera[tipo] = {"quadrants": len(suyos), "right": sum(q["right"] for q in suyos),
                       "whole": sum(q["right"] and not q["invented"] for q in suyos)}
    if variante == "libre":
        todos = [q for f in x for q in f["quadrants"]]
        mal = [q for q in todos if not q["right"]]
        bien = [q for q in todos if q["right"] and not q["invented"]]
        fuera["alerts"] = {"when_wrong": sum(q["alert"] for q in mal), "wrong": len(mal),
                           "when_right": sum(q["alert"] for q in bien), "right": len(bien)}
    return fuera


def _de(a: str, b: str):  # type: ignore[no-untyped-def]
    return lambda r: f"{r[a]} de {r[b]}"


def tabla(por_modelo: dict[str, dict[str, Any]]) -> str:
    """Las cifras de varios modelos, una columna cada uno."""
    filas: list[tuple[str, Any]] = [
        ("Dientes con su número", lambda r: f"{r['right']} de {r['teeth']} "
                                            f"({r['right'] / r['teeth']:.1%})"),
        ("… en las arcadas a las que les falta alguno",
         lambda r: f"{_de('right', 'teeth')(r['missing'])} "
                   f"({r['missing']['right'] / max(r['missing']['teeth'], 1):.1%})"),
        *((f"Cuadrantes {n}, bien", lambda r, t=t: _de("right", "quadrants")(r[t]))
          for n, t in (("completos", "complete"), ("con hueco", "gap"), ("cortos", "short"))),
        ("… y sin nada inventado", lambda r: "{} · {} · {}".format(
            *(r[t]["whole"] for t in ("complete", "gap", "short")))),
        ("Dientes perdidos", lambda r: str(r["lost"])),
        ("Dientes inventados (terceros molares)",
         lambda r: f"{r['invented']} ({r['invented_8']})"),
        ("Coronas dañadas (< 85 %)", lambda r: str(r["damaged"])),
        ("Coronas partidas (> 10 %)", lambda r: str(r["split_crowns"])),
        ("Dientes que sangran al vecino", lambda r: str(r["bleeding"])),
        ("Borde entre vecinos, mediana", lambda r: f"{r['contact_p50_mm']:.3f} mm"),
        ("Bordes a más de 1 mm", _de("contacts_over_1mm", "contacts")),
        ("Margen con la encía, mediana", lambda r: f"{r['margin_p50_mm']:.2f} mm"),
        ("Encía marcada diente", lambda r: f"{r['gum_as_tooth']:.1%}"),
        ("Diente marcado encía", lambda r: f"{r['tooth_as_gum']:.1%}"),
        ("Peor arcada, dientes bien", lambda r: f"{r['worst_arch']:.0%}"),
        ("Arcadas con menos de medio acierto", lambda r: str(r["arches_under_half"])),
    ]
    if all("alerts" in r for r in por_modelo.values()):
        filas += [("El aviso salta si está mal", lambda r: _de("when_wrong", "wrong")(r["alerts"])),
                  ("… y si está bien", lambda r: _de("when_right", "right")(r["alerts"]))]
    return _tabla(filas, por_modelo)


def _tabla(filas: list[tuple[str, Any]], por_modelo: dict[str, dict[str, Any]]) -> str:
    return "\n".join(["| | " + " | ".join(por_modelo) + " |",
                      "|---|" + "---:|" * len(por_modelo),
                      *(f"| {n} | " + " | ".join(f(r) for r in por_modelo.values()) + " |"
                        for n, f in filas)])


# ── Escaneos de una clínica: lo que dice el informe ─────────────────────────────

_COD = r"[1-4][1-8]"
_Y = (r"\s*(?:[-–,]|,?\s*\bed?\b)\s*(?:(?:il|l'|del|dell'|degli|dei|di)\s*)?"
      r"(?:element[oi]\s+)?")
_SUJETO = rf"\b{_COD}\b(?:{_Y}{_COD}\b)*"
# «…assenti 35-45 e il 31 è ruotato»: el 31 ya es de otra frase.
_ITEM = rf"{_COD}\b(?!\s+(?:è|sta|presenta|sono|ha|che)\b)"
_LISTA = rf"\b{_ITEM}(?:{_Y}{_ITEM})*"
_RELLENO = (r"(?:\s*(?:(?:in|una)\s+arcata(?:\s+(?:superiore|inferiore))?|nemmeno|neanche|anche|"
            r"infatti|inoltre|quindi|già|attualmente))*")
_DE = (rf"{_RELLENO}\s*(?:degli|dell[ao']|dei|del|di|gli|l'|i|il|lo)?\s*"
       r"(?:element[oi]|dent[ei])?\s*")
_ES = r"(?:è|sono|risulta(?:no)?)"
_NO_ESTA = [re.compile(p, re.IGNORECASE) for p in (
    rf"\bassent[ei]\b{_DE}({_LISTA})", rf"\bassenza\b{_DE}({_LISTA})",
    rf"\bmanca(?:nza|no)?\b{_DE}({_LISTA})", rf"\bagenesi[ae]?\b{_DE}({_LISTA})",
    rf"\bnon\s+{_ES}{_RELLENO}\s+present[ei]\b{_DE}({_LISTA})",
    rf"({_SUJETO})\s+(?:non\s+{_ES}{_RELLENO}\s+present[ei]|{_ES}{_RELLENO}\s+assent[ei])\b")]
# Dientes de leche, sin salir, raíces sueltas, piezas repuestas, o que falta uno y no dice cuál:
# ahí «ausente» no dice qué se ve en el escaneo.
_DUDA = re.compile(
    r"decidu|\bmist[ao]\b|erott|erutt|eruzion|erompe|inclus|ritenut|ritenzion|radic|residu|coronat|"
    r"impiant|protes|sostitu|ponte|sovr?annumer|estrat|estrazion|persist|ectopi|anchil|malform|"
    r"\bperso\b|perdut|latte|\b[5-8][1-5]\b|(?:assen|manca|agenes|non\s+(?:è|sono)\s+present)"
    r"[^.;]{0,80}?\b(?:(?:un|due|tre|quattro|primi|secondi|terzi)\s+(?:incisiv|premolar|molar)|"
    r"settimi|sesti)", re.IGNORECASE)


def dientes_que_faltan(informe: str) -> set[int] | None:
    """Los permanentes que un informe en italiano da por ausentes, o `None` si no está claro."""
    t = re.sub(r"\s+", " ", informe.replace("’", "'"))
    if _DUDA.search(t):
        return None
    fuera: set[int] = set()
    for patron in _NO_ESTA:
        for m in patron.finditer(t):
            # «35-37» puede ser dos dientes o el tramo entero.
            if any(a[0] == b[0] and abs(int(a[1]) - int(b[1])) > 1
                   for a, b in re.findall(rf"(?=\b({_COD})\s*[-–]\s*({_COD}))", m[1])):
                return None
            fuera |= {int(c) for c in re.findall(rf"\b{_COD}\b", m[1])}
    return fuera


def faltan_por_cuadrante(informes: list[str]) -> dict[int, set[int] | None] | None:
    """`cuadrante → posiciones ausentes`, de la 1 a la 7. Sin decir nada, el conjunto vacío.

    Un cuadrante es `None` si dos informes dicen ausentes distintos, y todo lo es si uno tiene
    dudas. Un informe que no nombra ninguno no contradice al que sí.
    """
    leidos = [dientes_que_faltan(x) for x in informes]
    if not leidos or any(x is None for x in leidos):
        return None
    salida: dict[int, set[int] | None] = {}
    for q in range(1, 5):
        dicen = {frozenset(c % 10 for c in x if c // 10 == q and c % 10 < 8)
                 for x in leidos if x} or {frozenset[int]()}
        salida[q] = set(next(iter(dicen))) if len(dicen) == 1 else None
    return salida


def secuencia_posible(piezas: set[int], faltan: set[int]) -> bool:
    """Si un cuadrante puede tener esos números: todos del 1 al 7 menos los que faltan.

    El 7 puede no estar sin que el informe lo diga, porque aún no ha salido o porque el escáner no
    llega. Si falta el 6 sí tiene que estar: es el que hay detrás del hueco.
    """
    todos = set(range(1, 8)) - faltan
    return piezas == todos or (6 not in faltan and piezas == todos - {7})


def hay_hueco(faltan: set[int]) -> bool:
    """Si detrás de alguno de los que faltan queda un diente."""
    return any(f < p for f in faltan for p in range(1, 8) if p not in faltan)


def _faltan(paciente: str) -> dict[int, set[int] | None] | None:
    """`faltan_por_cuadrante` con todos los informes de su escaneo."""
    return faltan_por_cuadrante([f.read_text(encoding="utf-8", errors="replace")
                                 for fs in bmo.informes_de(paciente).values() for f in fs])


def numeros_de_las_fotos(pacientes: list[str]) -> dict[str, dict[int, set[int]]]:
    """`paciente → cuadrante → posiciones`, de la 1 a la 7, que un ortodoncista ve en sus fotos.

    Sin ese conjunto no se sabe nada de nadie. Los casos guardados para la mordida no se miran.
    """
    if not IOP.is_dir():
        return {p: {} for p in pacientes}
    with (IOP / "patient_id_mapping.csv").open() as f:
        suyo = {r["bite2text_v03"]: r["iop_compass_v5"].removeprefix("Patient_")
                for r in csv.DictReader(f)}
    guardados, fuera = set(bmo.casos_de("nuevos")), {}
    for p in pacientes:
        fotos = {q: IOP / f"marcas/IOP_{vista}_{suyo.get(p)}.json"
                 for vista, cuales in (("Upper", (1, 2)), ("Down", (3, 4))) for q in cuales}
        fuera[p] = {} if p in guardados else {
            q: {int(d["FDI_NUM"]) % 10 for d in json.loads(foto.read_text())["teeth"]
                if int(d["FDI_NUM"]) // 10 == q and int(d["FDI_NUM"]) % 10 < 8}
            for q, foto in fotos.items() if foto.is_file()}
    return fuera


def mismos_numeros(piezas: set[int], foto: set[int]) -> bool:
    """Si el escaneo lleva los números de la foto, hasta el último diente que sale en los dos."""
    hasta = min(max(piezas, default=0), max(foto, default=0))
    return hasta > 0 and {p for p in piezas if p <= hasta} == {p for p in foto if p <= hasta}


def _un_paciente(trabajo: tuple[str, str, str, list[str], Tallas, dict[int, set[int]]]
                 ) -> dict[str, Any]:
    """Qué números salen en cada cuadrante de un escaneo de la clínica, si avisa, y su resalte."""
    modelo, parte, paciente, suyas, tallas, fotos = trabajo
    faltan = _faltan(paciente)
    fila: dict[str, Any] = {"case": paciente, "quadrants": []}
    arcadas = {}
    for arcada in suyas:
        caso = f"{paciente}_{arcada}"
        pos, tri, _ = malla_de(parte, caso)
        limpias = _limpias(pos, tri, cruda_de(modelo, parte, caso), tallas)
        arcadas[arcada] = bmo.Arcada(pos, tri, limpias)
        seguridad = seguridad_de(modelo, parte, caso)
        duda = None if seguridad is None else {
            d.fdi // 10 for d in dudas(limpias, area_por_vertice(pos, tri), seguridad, tallas)}
        areas = areas_de_instancia(pos, tri, separa_piezas(pos, tri, limpias)[0])
        for q in fp.CUADRANTES[arcada]:
            suyo = None if faltan is None else faltan[q]
            piezas = {c % 10 for c, a in areas.items()
                      if c // 10 == q and c % 10 < 8 and a >= area_minima(c, VARA)}
            fila["quadrants"].append({
                "quadrant": q, "found": sorted(piezas),
                "missing": None if suyo is None else sorted(suyo),
                "possible": None if suyo is None else secuencia_posible(piezas, suyo),
                "photo": sorted(fotos[q]) if q in fotos else None,
                "as_in_photo": mismos_numeros(piezas, fotos[q]) if q in fotos else None,
                "alert": None if duda is None else q in duda})
    if len(arcadas) < 2:
        return fila
    fila["words"] = {clinico: bmo.lee_palabras(fs[0].read_text(encoding="utf-8", errors="replace"))
                     for clinico, fs in bmo.informes_de(paciente).items()}
    try:
        m = bmo.mide(arcadas["upper"], arcadas["lower"])
    except bmo.NoMedible as motivo:
        return {**fila, "reason": str(motivo), "system": dict.fromkeys(bmo.MEDIDAS, bmo.NO_MEDIDO)}
    mm = {"resalte": m.resalte_mm, "solapamiento": m.solapamiento_mm}
    return {**fila, "mm": mm, "system": {k: bmo.nivel(k, v) for k, v in mm.items()},
            "error_mm": {"resalte": m.error_resalte_mm, "solapamiento": m.error_solapamiento_mm}}


def resume_clinica(filas: list[dict[str, Any]]) -> dict[str, Any]:
    """Cuántos cuadrantes llevan números que pueden ser, y si el resalte sigue valiendo."""
    claros = [q for f in filas for q in f["quadrants"] if q["missing"] is not None]
    grupos = {"nothing_missing": [q for q in claros if not q["missing"]],
              "gap": [q for q in claros if hay_hueco(set(q["missing"]))],
              "back_missing": [q for q in claros
                               if q["missing"] and not hay_hueco(set(q["missing"]))]}
    vistos = [q for f in filas for q in f["quadrants"] if q["photo"]]
    fotos: dict[str, list[bool]] = {"complete": [], "gap": [], "short": []}
    for q in vistos:
        hueco = hay_hueco(set(range(1, 8)) - set(q["photo"]))
        fotos["gap" if hueco else "complete" if len(q["photo"]) > 5 else "short"].append(
            q["as_in_photo"])
    # El resalte, solo en los casos en los que ya se midió con C3: así se compara con lo publicado.
    de_la_mordida = {*bmo.casos_de("diseno"), *bmo.casos_de("medida")}
    return {"patients": len(filas),
            **{k: {"quadrants": len(v), "possible": sum(q["possible"] for q in v)}
               for k, v in grupos.items()},
            "photos": {k: {"quadrants": len(v), "right": sum(v)} for k, v in fotos.items()},
            # C3 no dice cuándo duda.
            "alerts": {k: {"quadrants": len(v), "alerted": sum(q["alert"] is True for q in v)}
                       for k, v in (("wrong", [q for q in vistos if not q["as_in_photo"]]),
                                    ("right", [q for q in vistos if q["as_in_photo"]]))},
            "overjet": bmo.resume([f for f in filas if "words" in f and f["case"] in de_la_mordida],
                                  "resalte")}


def tabla_clinica(por_modelo: dict[str, dict[str, Any]]) -> str:
    return _tabla([
        *((f"Cuadrantes {n}, con números posibles",
           lambda r, k=k: _de("possible", "quadrants")(r[k]))
          for n, k in (("sin nada ausente", "nothing_missing"), ("con hueco", "gap"),
                       ("sin los del fondo", "back_missing"))),
        *((f"Cuadrantes {n} en las fotos, con los números del ortodoncista",
           lambda r, k=k: _de("right", "quadrants")(r["photos"][k]))
          for n, k in (("completos", "complete"), ("con hueco", "gap"), ("cortos", "short"))),
        *((f"… avisa en los que los llevan {n}",
           lambda r, k=k: _de("alerted", "quadrants")(r["alerts"][k]))
          for n, k in (("mal", "wrong"), ("bien", "right"))),
        ("Resalte: κ con cada clínico", lambda r: "{kappa_system_1:.2f} y {kappa_system_2:.2f}"
         .format(**r["overjet"])),
        ("… y entre ellos", lambda r: f"{r['overjet']['kappa_clinicians']:.2f}"),
        ("… Δ, límite inferior", lambda r: f"{r['overjet']['lower_limit']:+.3f}"),
        ("… casos sin medida", lambda r: f"{r['overjet']['not_measured']} de "
                                         f"{r['overjet']['cases']}"),
    ], por_modelo)


# ── Criterios, fijados antes de abrir `examen` ──────────────────────────────────

@dataclass(frozen=True)
class Criterio:
    """Una fila: qué se pide, qué ha salido y si cumple."""

    clave: str
    que: str
    limite: str
    medido: str
    cumple: bool


def para_publicar(a: dict[str, dict[str, Any]], clinica: dict[str, Any]) -> list[Criterio]:
    """¿Es bastante bueno para publicarlo? `a` es el resumen de `examen`, `libre` y `lista`.

    Lo mismo que se le pidió a `abierto-1`: P7, donde falta algún diente, solo es para sustituir.
    """
    libre, lista = a["libre"], a["lista"]
    nada = clinica["nothing_missing"]
    return [
        _al_menos("P1", "Dientes con su número, sin lista", libre["right"], libre["teeth"],
                  MINIMO_LIBRE),
        _al_menos("P2", "Dientes con su número, con lista", lista["right"], lista["teeth"],
                  MINIMO_LISTA),
        _como_mucho("P3", "Arcadas con menos de la mitad de los dientes bien, sin lista",
                    libre["arches_under_half"], MAXIMO_HUNDIDAS * libre["arches"]),
        _como_mucho("P4", "Coronas dañadas, sin lista", libre["damaged"],
                    MAXIMO_DANADAS * libre["teeth"]),
        _como_mucho("P5", "Borde entre vecinos, mediana en mm", libre["contact_p50_mm"],
                    MAXIMO_BORDE_MM),
        _al_menos("P6", "Escaneos de la clínica: cuadrantes sin nada ausente, posibles",
                  nada["possible"], nada["quadrants"], MINIMO_CLINICA),
    ]


def para_sustituir(a: dict[str, dict[str, Any]], c3: dict[str, dict[str, Any]],
                   clinica: dict[str, Any], clinica_c3: dict[str, Any]) -> list[Criterio]:
    """¿Puede ir por defecto en lugar de C3? Además de esto, todo lo de publicar y S11."""
    dientes, donde_falta = a["libre"]["teeth"], a["lista"]["missing"]

    def no_menos(clave: str, que: str, suyo: int, el_de_c3: int, margen: float) -> Criterio:
        return Criterio(clave, que, f"≥ {el_de_c3 - margen:.1f} (C3, {el_de_c3})", str(suyo),
                        suyo >= el_de_c3 - margen)

    nada, nada_c3 = clinica["nothing_missing"], clinica_c3["nothing_missing"]
    return [
        _al_menos("P7", "Dientes con su número, con lista, donde falta alguno",
                  donde_falta["right"], donde_falta["teeth"], MINIMO_LISTA),
        no_menos("S1", "Dientes con su número, sin lista", a["libre"]["right"],
                 c3["libre"]["right"], MARGEN * dientes),
        no_menos("S2", "Dientes con su número, con lista", a["lista"]["right"],
                 c3["lista"]["right"], MARGEN * dientes),
        no_menos("S3", "Cuadrantes completos bien, sin lista", a["libre"]["complete"]["right"],
                 c3["libre"]["complete"]["right"], MARGEN * a["libre"]["complete"]["quadrants"]),
        no_menos("S4", "Cuadrantes con hueco bien, sin lista", a["libre"]["gap"]["right"],
                 c3["libre"]["gap"]["right"], 0),
        _como_mucho("S5", "Dientes inventados, sin lista", a["libre"]["invented"],
                    c3["libre"]["invented"]),
        _como_mucho("S6", "Coronas dañadas, sin lista", a["libre"]["damaged"],
                    c3["libre"]["damaged"] + MARGEN * dientes),
        _como_mucho("S7", "Borde entre vecinos, mediana en mm", a["libre"]["contact_p50_mm"],
                    c3["libre"]["contact_p50_mm"] + MARGEN_BORDE_MM),
        no_menos("S8", "Clínica: cuadrantes sin nada ausente, posibles", nada["possible"],
                 nada_c3["possible"], MARGEN * nada["quadrants"]),
        no_menos("S9", "Clínica: cuadrantes con hueco, posibles", clinica["gap"]["possible"],
                 clinica_c3["gap"]["possible"], 0),
        Criterio("S10", "Clínica: el resalte coincide con los clínicos",
                 f"límite inferior > {-bmo.MARGEN:+.2f}",
                 f"{clinica['overjet']['lower_limit']:+.3f}", clinica["overjet"]["pass"]),
    ]


def dientes_marcados(puntuado: dict[str, Any], marcados: list[int]) -> Criterio:
    """S11, de lo que da `puntua_margen.py`. Es lo mismo que se le pidió a C3."""
    curvas, por = puntuado["curves"], puntuado["labels"]["per_tooth"]
    mal = {int(f) for f in (*curvas["renumbered"], *curvas["only_annotated"])}
    bien = [f for f in marcados if f not in mal
            and por[str(f)]["retained"] >= CORONA_MINIMA_CONSERVADA]
    return Criterio("S11", "Escaneo clínico: dientes marcados a ciegas, con su número y su corona",
                    f"los {len(marcados)}", f"{len(bien)} de {len(marcados)}",
                    len(bien) == len(marcados))


def caso_clinico(segmentado: Path, linea: Path) -> Criterio:
    """S11, de la carpeta que dejó `segmentar_fdi.py` y la de la anotación a ciegas."""
    (ficha,) = segmentado.glob("fdi_*.json")
    if json.loads(ficha.read_text())["checkpoint"]["sha256"] != PESOS[ABIERTO]:
        raise SystemExit("⚠ el escaneo clínico no se numeró con los pesos fijados.")
    with np.load(segmentado / f"segmentacion_{ficha.stem.split('_')[1]}.npz") as z:
        pos, tri = z["V"].astype(np.float64), z["F"].astype(np.int64)
        final = separa_piezas(pos, tri, z["limpias"].astype(np.int64))[0]
    pm = _carga("puntua_margen")
    curvas = pm.lee_anotacion(linea, "lps")
    puntuado = pm.puntua(pos, tri, {ABIERTO: final}, {"linea": curvas})["scores"]["linea"][ABIERTO]
    return dientes_marcados(puntuado, sorted(int(f) for f in curvas))


def _al_menos(clave: str, que: str, suyo: int, de: int, fraccion: float) -> Criterio:
    return Criterio(clave, que, f"≥ {fraccion:.0%}", f"{suyo} de {de} ({suyo / max(de, 1):.1%})",
                    suyo >= fraccion * de)


def _como_mucho(clave: str, que: str, suyo: float, limite: float) -> Criterio:
    return Criterio(clave, que, f"≤ {limite:.3g}", f"{suyo:.3g}", suyo <= limite)


# ── Predicciones ────────────────────────────────────────────────────────────────

def ruta_pred(modelo: str, parte: str) -> Path:
    return Path(SALIDA / "pred" / modelo / parte)


def cruda_de(modelo: str, parte: str, caso: str) -> np.ndarray:
    """Las etiquetas que puso un modelo, sin limpiar. Muchas de las de C3 ya existían."""
    if modelo == C3:
        for ruta, clave in _de_c3(parte, caso):
            if ruta.is_file():
                with np.load(ruta) as z:
                    return np.asarray(z[clave], dtype=np.int64)
    with np.load(ruta_pred(modelo, parte) / f"{caso}.npz") as z:
        return np.asarray(z["etiquetas"], dtype=np.int64)


def seguridad_de(modelo: str, parte: str, caso: str) -> Seguridad | None:
    """Lo que cree el modelo de cada vértice, si es de los que dicen cuándo no fiarse. C3 no."""
    if modelo == C3:
        return None
    limites = json.loads((ruta_pred(modelo, parte) / "modelo.json").read_text())["limits"]
    with np.load(ruta_pred(modelo, parte) / f"{caso}.npz") as z:
        return None if limites is None else Seguridad(
            z["prob"].astype(np.float32), tuple(int(c) for c in z["codigos"]), Limites(**limites))


def _de_c3(parte: str, caso: str) -> list[tuple[Path, str]]:
    """Dónde están las de C3 de otros bancos, hechas con sus 18 referencias como se usa hoy."""
    de_abierto_1 = ea.SALIDA / "pred" / C3
    if parte in CLINICA:
        paciente, arcada = caso.rsplit("_", 1)
        return [(de_abierto_1 / parte / f"{caso}.npz", "etiquetas")] + [
            (bmo.SALIDA / p / paciente / f"segmentacion_{arcada}.npz", "etiquetas")
            for p in ("diseno", "medida")]
    return [(de_abierto_1 / "cerradas" / f"{caso}.npz", "etiquetas")] + [
        (bh.SALIDA / p / f"{caso}.npz", "libre")
        for p in ("medida/8a2c244dc7a9", "diseno/dfe43a9ae1ab")]


def tallas_de(modelo: str, parte: str) -> Tallas:
    """Las tallas de diente que usa por dentro cada modelo. Las del abierto viajan con sus pesos."""
    if modelo == C3:
        return TALLAS_TEETH3DS
    return Tallas(**json.loads((ruta_pred(modelo, parte) / "modelo.json").read_text())["sizes"])


def puntua(modelo: str, parte: str, trabajos: int) -> list[dict[str, Any]]:
    """Una fila por arcada con los dientes marcados, o por paciente de la clínica."""
    tallas, casos = tallas_de(modelo, parte), casos_de(parte)
    with ProcessPoolExecutor(trabajos) as ex:
        if parte not in CLINICA:
            return list(ex.map(_una, [(modelo, parte, c, tallas) for c in casos]))
        pacientes: dict[str, list[str]] = {}
        for caso in casos:
            paciente, arcada = caso.rsplit("_", 1)
            pacientes.setdefault(paciente, []).append(arcada)
        fotos = numeros_de_las_fotos(list(pacientes))
        return list(ex.map(_un_paciente, [(modelo, parte, p, x, tallas, fotos[p])
                                          for p, x in pacientes.items()]))


def _registro_de_una_vez() -> dict[str, Any]:
    """El registro de ejecución de lo que se abre una sola vez; si no se puede abrir, se para."""
    if (SALIDA / "medida.json").exists():
        raise SystemExit("⚠ esto ya se midió, y se mide una sola vez.")
    cc = _carga("caso_completo")
    codigo = cc.revision_de_codigo()
    if codigo["git_head"] is None or codigo["git_dirty"]:
        raise SystemExit("⚠ hay código sin confirmar: se abre desde un commit limpio.")
    return {"schema": "ash-run-record/1.0", "argv": list(sys.argv), "code": codigo,
            "environment": cc.entorno_de_software()}


def medida(args: argparse.Namespace) -> int:
    """Puntúa los dos modelos en lo que estaba cerrado y aplica los criterios. Una sola vez."""
    registro_ = _registro_de_una_vez()
    for modelo in PESOS:
        # Lo que puso C3 en la clínica ya estaba hecho: es de cuando se midió `abierto-1`.
        for parte in UNA_VEZ if modelo != C3 else UNA_VEZ[:1]:
            hecho = json.loads((ruta_pred(modelo, parte) / "modelo.json").read_text())
            if hecho["sha256"] != PESOS[modelo]:
                raise SystemExit(f"⚠ `{parte}` no se predijo con los pesos fijados de {modelo}.")
            if hecho["run_record"]["code"]["git_head"] != registro_["code"]["git_head"]:
                raise SystemExit(f"⚠ `{parte}` se predijo con {modelo} desde otro commit.")
    s11 = caso_clinico(args.caso, args.linea)
    filas = {(m, p): puntua(m, p, args.trabajos) for m in PESOS for p in UNA_VEZ}
    examen = {m: {v: resume(filas[m, "examen"], v) for v in VARIANTES} for m in PESOS}
    clinica = {m: resume_clinica(filas[m, "clinica"]) for m in PESOS}
    criterios = {
        "publish": para_publicar(examen[ABIERTO], clinica[ABIERTO]),
        "replace_c3": [*para_sustituir(examen[ABIERTO], examen[C3], clinica[ABIERTO],
                                       clinica[C3]), s11]}
    si = {k: all(c.cumple for c in v) for k, v in criterios.items()}
    si["replace_c3"] &= si["publish"]
    texto = [f"# Modelo abierto · commit `{registro_['code']['git_head'][:12]}`"]
    for k, titulo in (("publish", "¿Es bastante bueno para publicarlo?"),
                      ("replace_c3", "¿Puede ir por defecto en lugar de C3?")):
        texto += ["", f"## {titulo} {'Sí' if si[k] else 'No'}", "",
                  "| | Criterio | Límite | Medido | |", "|---|---|---|---|---|",
                  *(f"| {c.clave} | {c.que} | {c.limite} | {c.medido} | "
                    f"{'cumple' if c.cumple else '**no cumple**'} |" for c in criterios[k])]
    for v in VARIANTES:
        texto += ["", f"## IOSLandmarks-1k, `examen` · {v}", "",
                  tabla({m: r[v] for m, r in examen.items()})]
    texto += ["", "## Bite2Text, `clinica`", "", tabla_clinica(clinica), ""]
    (SALIDA / "medida.json").write_text(json.dumps(
        {"verdict": si, "criteria": {k: [asdict(c) for c in v] for k, v in criterios.items()},
         "exam": examen, "clinic": clinica, "run_record": registro_, "weights": PESOS,
         "scope": "IOSLandmarks-1k and Bite2Text scans; not clinical validation",
         "per_case": {f"{p}-{m}": f for (m, p), f in filas.items()}}, indent=1) + "\n")
    (SALIDA / "medida.md").write_text("\n".join(texto))
    print("\n".join(texto))
    return 0


def evalua(args: argparse.Namespace) -> int:
    resumenes: dict[str, dict[str, Any]] = {}
    for modelo in args.modelo:
        filas = puntua(modelo, args.parte, args.trabajos)
        resumenes[modelo] = (resume_clinica(filas) if args.parte in CLINICA
                             else {v: resume(filas, v) for v in VARIANTES})
        destino = SALIDA / "eval" / f"{args.parte}-{modelo}.json"
        destino.parent.mkdir(parents=True, exist_ok=True)
        destino.write_text(json.dumps({"summary": resumenes[modelo], "per_case": filas}, indent=1)
                           + "\n")
    if args.parte in CLINICA:
        print(tabla_clinica(resumenes))
        return 0
    for v in VARIANTES:
        print(f"\n## {args.parte} · {v}\n")
        print(tabla({m: r[v] for m, r in resumenes.items()}))
    return 0


def reparte(casos: list[str], cual: str) -> list[str]:
    """`2/3`: la segunda de cada tres. Para pasar varias arcadas a la vez, en procesos distintos."""
    i, n = (int(x) for x in cual.split("/"))
    if not 1 <= i <= n:
        raise SystemExit(f"⚠ --reparte {cual}: se espera I/N, con I de 1 a N.")
    return casos[i - 1::n]


def guarda(destino: Path, etiquetas: np.ndarray, pose: dict[str, Any], logp: np.ndarray,
           codigos: list[int], limites: Limites | None) -> None:
    """Los números de una arcada y, si el modelo dice cuándo no fiarse, lo que cree de ella."""
    cree = {}
    if limites is not None:
        suyos = [0, *codigos_de_arcada(destino.stem.rsplit("_", 1)[1])]
        columnas = [codigos.index(c) for c in suyos]
        cree = {"codigos": suyos, "prob": np.exp(logp[:, columnas]).astype(np.float16)}
    temporal = destino.with_suffix(".tmp.npz")
    np.savez_compressed(temporal, etiquetas=etiquetas.astype(np.int16), pose=json.dumps(pose),
                        **cree)
    temporal.replace(destino)


def predice(args: argparse.Namespace) -> int:
    """Numera una parte con `segmentar_fdi.numera`, igual que si fuera un caso."""
    import torch

    seg = _carga("segmentar_fdi")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    modelo, codigos, n_clases, meta = seg.carga_modelo(args.checkpoint, dev)
    if args.poses:
        meta["poses"] = {k: ea.POSES[k] for k in args.poses.split(",")}
    nombre = args.nombre or args.checkpoint.stem
    sha = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    registro_ = None
    if args.parte in UNA_VEZ:
        if args.poses or sha not in PESOS.values():
            raise SystemExit(f"⚠ `{args.parte}` solo se abre con los pesos ya fijados.")
        registro_ = _registro_de_una_vez()
        nombre = next(m for m, huella in PESOS.items() if huella == sha)
    limites = meta["limits"]
    carpeta = ruta_pred(nombre, args.parte)
    carpeta.mkdir(parents=True, exist_ok=True)
    ficha = carpeta / f"modelo.{args.reparte.replace('/', '-')}.tmp"
    ficha.write_text(json.dumps(
        {"name": meta["name"], "sha256": sha, "poses": list(meta["poses"]),
         "sizes": asdict(meta["sizes"]), "limits": limites and asdict(limites),
         "run_record": registro_}, indent=1) + "\n")
    ficha.replace(carpeta / "modelo.json")
    print(f"{meta['name']} · sha256 {sha[:12]} · {dev} · {args.parte}", flush=True)
    casos = [c for c in reparte(casos_de(args.parte), args.reparte)
             if not (carpeta / f"{c}.npz").is_file()
             and not (nombre == C3 and any(r.is_file() for r, _ in _de_c3(args.parte, c)))]
    t0 = time.perf_counter()
    for k, caso in enumerate(casos, 1):
        if args.minutos and (time.perf_counter() - t0) / 60 > args.minutos:
            print(f"tanda acabada; quedan {len(casos) - k + 1}", flush=True)
            return int(ea.SIN_ACABAR)
        arcada = caso.rsplit("_", 1)[1]
        V, tri, _ = malla_de(args.parte, caso)
        N = seg.normales_vtk(V.astype(np.float32), tri).astype(np.float64)
        opciones = argparse.Namespace(
            arcada=arcada, referencia=None, referencias_entrenamiento=bh.N_REFERENCIAS,
            marco_canonico=False, sin_restringir=False)
        with contextlib.redirect_stdout(io.StringIO()):
            logp, _, etiquetas, pose = seg.numera(opciones, modelo, codigos, n_clases, meta, V,
                                                  N, tri, dev)
        guarda(carpeta / f"{caso}.npz", etiquetas, pose, logp, codigos, limites)
        print(f"  [{k}/{len(casos)}] {caso}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ordenes = ap.add_subparsers(dest="orden", required=True)
    p = ordenes.add_parser("predice", help="Pasa un modelo por una parte (GPU).")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--parte", choices=PARTES, required=True)
    p.add_argument("--nombre", default=None, help="Con qué nombre se guarda; por defecto, el "
                                                  "del fichero de pesos.")
    p.add_argument("--poses", default=None, metavar="A,B",
                   help="Usa estas poses de `entrena_fdi_abierto.POSES` y no las del modelo.")
    p.add_argument("--reparte", default="1/1", metavar="I/N",
                   help="Hace una de cada N arcadas, desde la I. Lo que sale de cada una no "
                        "depende de las demás.")
    p.add_argument("--minutos", type=float, default=0.0,
                   help="Para pasados estos minutos y suelta la gráfica; repitiendo la orden sigue "
                        "donde iba. Sale con el código 75.")
    p.set_defaults(func=predice)
    e = ordenes.add_parser("evalua", help="Puntúa las predicciones (CPU).")
    e.add_argument("--modelo", action="append", required=True,
                   help="`c3`, o el nombre con que se guardó. Repetible.")
    e.add_argument("--parte", choices=[p for p in PARTES if p not in UNA_VEZ], required=True)
    e.add_argument("--trabajos", type=int, default=8)
    e.set_defaults(func=evalua)
    m = ordenes.add_parser("medida", help="Abre lo cerrado y aplica los criterios (CPU). Una vez.")
    m.add_argument("--caso", type=Path, required=True,
                   help="La carpeta que deja `segmentar_fdi.py` con el escaneo clínico (S11).")
    m.add_argument("--linea", type=Path, required=True,
                   help="La anotación a ciegas de ese escaneo: un `.mrk.json` por diente.")
    m.add_argument("--trabajos", type=int, default=6)
    m.set_defaults(func=medida)
    args = ap.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
