#!/usr/bin/env python
"""¿Encuentra `uos.contradicciones` lo que se siembra, y calla donde no hay nada?

    uv run python scripts/benchmark_contradicciones.py diseno
    uv run python scripts/benchmark_contradicciones.py medida

Inventa bocas y hace que hablen de cada una los informes, un modelo que los lee, la ficha, la lista
de piezas, el escaneo y el CBCT. El `.uos` lo escribe el escritor de verdad, y los avisos que ya
existían los dan los agentes de verdad.

- **Casos limpios.** Todo lo que dicen las fuentes es verdad a la vez, y lo que podría parecer una
  contradicción —un implante, un puente, una extracción— está apuntado en alguna. No puede salir
  ningún aviso.
- **Casos sembrados.** A un caso limpio se le cambia lo que dice una fuente. Tiene que salir esa
  contradicción, con su regla, su pieza y las dos fuentes, y nada más.

`diseno` es para trabajar. `medida` va con otras semillas, se ejecuta con ellas **una sola vez** y
desde un commit limpio; los criterios son los de `docs/research/contradicciones-entre-fuentes.md`.

⚠️ Las bocas las inventa quien escribió las reglas. Esto dice que el programa hace lo que se pensó,
no que lo pensado sirva en una clínica.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import struct
import sys
import tempfile
import zipfile
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

RESUMEN_EN = "Checks that seeded contradictions are found and that consistent cases stay silent."
RAIZ = Path(__file__).resolve().parent.parent
for _src in sorted(RAIZ.glob("packages/*/src")):
    sys.path.insert(0, str(_src))

from analysis_agents.denticion import area_normal, compara, motivos, registro  # noqa: E402
from core_schemas import (  # noqa: E402
    ClinicalAttributes,
    Denticion,
    Derivation,
    EstadoPieza,
    Hallazgo,
    Modality,
    Provenance,
    RecordEntry,
    RecordTarget,
    RegionalObservation,
    RigidTransform,
    TwinSnapshot,
)
from export_agents.field import escribe_ply  # noqa: E402
from fusion_agents import SemanticFusionAgent  # noqa: E402
from uos import Record, UOSExportAgent, contradicciones, validate  # noqa: E402
from uos.contradicciones import (  # noqa: E402
    RULES,
    Comparison,
    Contradiction,
    Statement,
    compare_sources,
    fuentes,
)
from uos.ficha.catalogo import CATALOG  # noqa: E402
from uos.manifiesto import PurposeOfUse  # noqa: E402

SALIDA = RAIZ / "data/processed/benchmark-contradicciones"
FIXTURES = RAIZ / "fixtures/uos-0.4"
#: Primera semilla de cada parte. Las de `medida` no se usan para nada más. Las que empiezan en
#: 9.000.000 son las de la primera, y están gastadas.
SEMILLAS = {"diseno": 1_000_000, "medida": 11_000_000}
N_LIMPIOS, N_POR_VARIANTE = 2000, 25

ARCADAS = {"upper": [f"{q}{n}" for q, ns in (("1", "87654321"), ("2", "12345678")) for n in ns],
           "lower": [f"{q}{n}" for q, ns in (("4", "87654321"), ("3", "12345678")) for n in ns]}
#: Cuántas raíces tiene cada pieza, de la 1 a la 8. Anatomía corriente.
RAICES = {"upper": (1, 1, 1, 2, 1, 3, 3, 3), "lower": (1, 1, 1, 1, 1, 2, 2, 2)}
NOMBRES_DE_RAIZ = {1: ["single"], 2: ["mesial", "distal"],
                   3: ["mesiobuccal", "distobuccal", "palatal"]}
DE_MODELO = {"informe": "report", "informe2": "report", "modelo": "model", "modelo2": "model",
             "ficha": "record", "lista": "list", "escaneo": "scan", "cbct": "cbct",
             "caso": "manifest"}
DOCS = ("informe", "informe2", "modelo", "modelo2")


def arcada_de(pieza: str) -> str:
    return "upper" if pieza[0] in "1256" else "lower"


def de_leche(pieza: str) -> str:
    return f"{int(pieza[0]) + 4}{pieza[1]}"


def espejo(pieza: str) -> str:
    return {"1": "2", "2": "1", "3": "4", "4": "3"}[pieza[0]] + pieza[1]


def dato(campo: str, valor: Any, dia: date, **kw: Any) -> RecordEntry:
    """Una entrada de la ficha bien hecha."""
    c = CATALOG[campo]
    sitio = {k: kw.pop(k) for k in list(kw) if k in RecordTarget.model_fields}
    return RecordEntry(
        field=campo, status="known", value=valor, target=RecordTarget(**sitio), observed=dia,
        author="dentist", unit=c.unit or None, reviewed=True if c.type == "text" else None, **kw)


# ── Lo que dice cada fuente ────────────────────────────────────────────────────────────
@dataclass
class Informe:
    fecha: date | None                              # sin ella vale la del fichero, que es la de hoy
    modelo: bool                                    # si lo leyó un modelo y no un patrón
    piezas: dict[str, dict[str, Any]] = field(default_factory=dict)


@dataclass
class Caso:
    hoy: date
    arcada: str                                     # la escaneada
    verdad: dict[str, str]                          # posición -> qué hay
    raices: dict[str, tuple[int, int]]              # posición -> raíces y conductos
    informes: dict[str, Informe] = field(default_factory=dict)
    ficha: list[RecordEntry] | None = None
    destino: PurposeOfUse | None = None
    lista: dict[str, str] | None = None             # pieza -> palabra del contrato
    escaneo: dict[str, int] | None = None           # código -> vértices, según el modelo solo
    cbct: dict[str, int] | None = None
    sigue_la_lista: bool = True
    foto: bool = False
    nino: bool = False
    dos_visitas: bool = False                       # la ficha es de una visita posterior
    informes_en_la_segunda: bool = False            # su fichero, aunque ellos sean de antes
    sin_fechas: bool = False                        # del escaneo, del informe ni en la ficha
    trampas: Counter[str] = field(default_factory=Counter)

    @property
    def dia_escaneo(self) -> date:
        return self.hoy - timedelta(days=25)

    @property
    def dia_ficha(self) -> date:
        return self.hoy - timedelta(days=3)


# ── Una boca y lo que se diría de ella ─────────────────────────────────────────────────
#: Lo que solo se entiende sabiendo de cuándo es cada cosa.
CON_FECHA = ("implante_nuevo", "extraida")
RARAS = ("falta", "implante", "puente", "quita_y_pon", "sin_salir", "resto", "de_leche",
         "tratada_y_perdida", "recien_salida", "entre_visitas", *CON_FECHA)


def limpia(rng: random.Random, con: Iterable[str] = (), naturales: Iterable[str] = (),
           arcada: str | None = None, sin: Iterable[str] = ()) -> Caso:
    """Un caso en el que todo es verdad.

    `con` obliga a que hable una fuente, `naturales` son piezas que se dejan corrientes y `sin`,
    lo que no puede haber en la boca.
    """
    con, naturales = set(con), set(naturales)
    hoy = datetime.now(UTC).date()
    hay = {f for f, p in (("informe", .8), ("informe2", .3), ("modelo", .4), ("modelo2", .1),
                          ("ficha", .8), ("escaneo", .9), ("cbct", .6)) if rng.random() < p} | con
    if "escaneo" in hay and rng.random() < .5 or "lista" in con:
        hay |= {"lista", "escaneo"}
    c = Caso(hoy, arcada or rng.choice(["upper", "lower"]), {}, {},
             foto=rng.random() < .5, sigue_la_lista=rng.random() < .7,
             nino="ficha" in hay and not con and rng.random() < .3,
             dos_visitas="ficha" in hay and not con and rng.random() < .1,
             sin_fechas=not con and rng.random() < .4)
    c.informes_en_la_segunda = c.dos_visitas and not c.sin_fechas and rng.random() < .5
    if c.sin_fechas:
        c.trampas["ninguna fecha" + (", y es un niño" if c.nino else "")] += 1
        sin = {*sin, *CON_FECHA}
    # Lo que se presta a confusión tiene que estar apuntado en algún sitio: si no, no es limpio.
    for p in (*ARCADAS["upper"], *ARCADAS["lower"]):
        c.verdad[p] = "natural"
        if p not in naturales and rng.random() < (.5 if p[1] == "8" else .2):
            posibles = {"falta"}
            if "ficha" in hay:
                posibles |= set(RARAS) - {
                    "entre_visitas", "sin_salir", "de_leche", "recien_salida"}
                posibles |= {"recien_salida"} if c.nino else set()
                posibles |= {"entre_visitas"} if c.dos_visitas else set()
                posibles |= {"sin_salir"} if p[1] in "3578" else set()
            elif "lista" in hay and arcada_de(p) == c.arcada:
                posibles |= {"implante"}
            if p[1] <= "5" and ("ficha" in hay or "lista" in hay and arcada_de(p) == c.arcada):
                posibles |= {"de_leche"}
            c.verdad[p] = rng.choice(sorted(posibles - set(sin)))
            c.trampas[c.verdad[p]] += 1
        n = RAICES[arcada_de(p)][int(p[1]) - 1]
        c.raices[p] = (n, n + rng.randint(0, 1))
    for f in DOCS:
        if f in hay:
            hace = timedelta(days=rng.randint(40, 400))
            c.informes[f] = Informe(None if c.sin_fechas else hoy - hace, "modelo" in f, {
                p: x for q in c.verdad if rng.random() < .6
                for p, x in _informe_dice(c, q, rng).items()})
    if "ficha" in hay:
        c.ficha = _ficha_dice(c, rng, hay)
    if "escaneo" in hay:
        c.escaneo = _se_ve(c, rng, parcial=not con and rng.random() < .2)
        if c.ficha is not None:
            c.ficha += _encargos(c, rng)
    if c.sin_fechas and c.ficha is not None:
        c.ficha = [e.model_copy(update={"observed": None}) for e in c.ficha]
    if "cbct" in hay:
        c.cbct = _se_ve(c, rng, cbct=True)
    if "lista" in hay:
        c.lista = _lista_dice(c, rng)
    return c


def _informe_dice(c: Caso, p: str, rng: random.Random) -> dict[str, dict[str, Any]]:
    """Un informe describe la boca de cuando se hizo: antes que el escaneo y que la ficha."""
    que = c.verdad[p]
    ausente, restauracion = {"hallazgos": [Hallazgo.AUSENTE]}, {
        "hallazgos": [Hallazgo.RESTAURACION]}
    if que == "de_leche":
        return {de_leche(p): rng.choice([restauracion, {"hallazgos": [Hallazgo.CARIES]}]),
                **({p: ausente} if rng.random() < .4 else {})}
    if que == "recien_salida":
        antes = {de_leche(p): {"hallazgos": [Hallazgo.CARIES]}} if p[1] <= "5" else {}
        return {p: ausente} | (antes if rng.random() < .5 else {})
    opciones = {
        "falta": [ausente, {"ph": 6.2}], "tratada_y_perdida": [ausente], "quita_y_pon": [ausente],
        "puente": [ausente, restauracion], "sin_salir": [ausente, {}],
        "implante": [ausente, restauracion, {"ph": 6.1},
                     {"hallazgos": [Hallazgo.PERDIDA_OSEA_PERIODONTAL]}],
        "resto": [ausente, {"hallazgos": [Hallazgo.CARIES]}, {"n_raices": c.raices[p][0]}],
    }.get(que)
    if opciones:
        x = rng.choice(opciones)
        return {p: x} if x else {}
    raices, conductos = c.raices[p]
    x = rng.choice([
        restauracion, {"ph": 5.8}, {"n_conductos": conductos},
        {"n_raices": raices, "n_conductos": conductos, "ph": 6.4},
        {"hallazgos": [Hallazgo.CARIES, Hallazgo.APARATO_ORTODONCICO]},
        {"hallazgos": [Hallazgo.PERDIDA_OSEA_PERIODONTAL]},
        {"hallazgos": [Hallazgo.CALCULO_PULPAR]}])
    return {p: x}


def _nota_de_diente(c: Caso, p: str, rng: random.Random) -> list[RecordEntry]:
    """Algo que la ficha apunta y que pide un diente natural, sin decir que está."""
    dia, n = c.dia_ficha, c.raices[p][0]
    notas: list[Callable[[], list[RecordEntry]]] = [
        lambda: [dato("caries", True, dia, tooth=p)],
        lambda: [dato("mobility", "1", dia, tooth=p, scale="Miller")],
        lambda: [dato("pulp_status", "normal", dia, tooth=p)],
        lambda: [dato("restoration_type", "filling", dia, tooth=p)],
        lambda: [dato("procedure", "Endodoncia hace años", dia, tooth=p)],
        lambda: [dato("planned_procedure", "Tratamiento de conductos", dia, tooth=p)],
        lambda: [dato("apical_status", "normal", dia, tooth=p, root=r)
                 for r in (NOMBRES_DE_RAIZ[n] if n != 2 or p[0] in "34" else [])]
        or [dato("pulp_status", "normal", dia, tooth=p)],
    ]
    if n > 1:
        notas.append(lambda: [dato("furcation", "II", dia, tooth=p, entrance="B",
                                   scale="Glickman")])
    return rng.choice(notas)()


def _ficha_dice(c: Caso, rng: random.Random, hay: set[str]) -> list[RecordEntry]:
    dia, sale = c.dia_ficha, []
    quitada = c.hoy - timedelta(days=15)             # después del informe y del escaneo
    hace = [c.hoy.replace(year=c.hoy.year - n, day=1) for n in (3, 5)]

    def estado(p: str, valor: str, siempre: bool = False) -> None:
        if siempre or rng.random() < .75:
            sale.append(dato("tooth_status", valor, dia, tooth=p))

    for p, que in c.verdad.items():
        if que == "natural" and rng.random() < .7:
            estado(p, rng.choice(["present"] * 9 + ["partially_erupted"]))
            if rng.random() < .3:
                sale += _nota_de_diente(c, p, rng)
            if rng.random() < .1:
                sale.append(dato("restoration_type", "crown", dia, tooth=p, item=2))
                sale.append(dato("probing_depth", 3, dia, tooth=p, site="B"))
        elif que == "falta":
            estado(p, "missing")
            if rng.random() < .1:                    # lleva el número de la que tiene al lado
                c.trampas["supernumerario"] += 1
                sale.append(dato("tooth_status", "present", dia, tooth=p, supernumerary=True))
            if rng.random() < .1:
                c.trampas["tratamiento cancelado"] += 1
                sale += [dato("planned_procedure", "Endodoncia", dia, tooth=p),
                         dato("planned_procedure_status", "cancelled", dia, tooth=p)]
        elif que == "tratada_y_perdida":
            sale += [dato("procedure", "Endodoncia", dia, tooth=p),
                     dato("procedure_date", str(hace[1]), dia, tooth=p)]
            if rng.random() < .5:
                sale += [dato("procedure", "Extracción", dia, tooth=p, item=2),
                         dato("procedure_date", str(hace[0]), dia, tooth=p, item=2)]
            else:
                estado(p, "missing", siempre=True)
        elif que == "implante":
            if rng.random() < .7:
                estado(p, "implant", siempre=True)
            else:
                sale.append(dato("implant_product", "Uno de rosca", dia, tooth=p))
            if rng.random() < .5:
                sale.append(dato("implant_placed", str(hace[0]), dia, tooth=p))
        elif que == "implante_nuevo":
            estado(p, "implant")
            sale.append(dato("implant_placed", str(quitada), dia, tooth=p))
        elif que in ("puente", "quita_y_pon"):
            estado(p, "missing")
            tipo = "bridge_unit" if que == "puente" else "partial_denture"
            sale.append(dato("restoration_type", tipo, dia, tooth=p))
        elif que == "sin_salir":
            estado(p, rng.choice(["unerupted", "impacted"]), siempre=True)
            if rng.random() < .3:
                sale.append(dato("planned_procedure", "Extracción", dia, tooth=p))
        elif que == "resto":
            estado(p, "retained_root", siempre=True)
        elif que == "de_leche":
            sale.append(dato("tooth_status", "present", dia, tooth=de_leche(p)))
            estado(p, rng.choice(["missing", "unerupted"]))
        elif que == "extraida":
            estado(p, "missing")
            sale += [dato("procedure", "Exodoncia", dia, tooth=p),
                     dato("procedure_date", str(quitada), dia, tooth=p)]
        elif que == "entre_visitas":
            estado(p, "missing", siempre=True)
        elif que == "recien_salida":
            estado(p, "present")
            if p[1] <= "5" and rng.random() < .3:
                sale.append(dato("tooth_status", "missing", dia, tooth=de_leche(p)))

    # La fecha de las imágenes: hace falta para saber que una extracción es posterior.
    pide = any(q in CON_FECHA for q in c.verdad.values())
    for imagen in ("cbct", "escaneo.stl", *(["foto.jpg"] if c.foto else [])):
        if pide or (not c.sin_fechas and rng.random() < .5):
            sale.append(dato("image_date", str(c.dia_escaneo), dia, image=imagen))
        if imagen == "cbct":
            sale.append(dato("image_kind", "cbct", dia, image=imagen))
    if c.nino or rng.random() < .5:
        anos = rng.randint(9, 12) if c.nino else rng.randint(40, 80)
        sale.append(dato("birth_year", c.hoy.year - anos, dia))
    if rng.random() < .1:
        sale.append(dato("priority", "urgent", dia))
        c.destino = PurposeOfUse.TRATAMIENTO
    return sale


def _encargos(c: Caso, rng: random.Random) -> list[RecordEntry]:
    """Lo que se pide al laboratorio, en piezas que el escaneo enseña."""
    assert c.escaneo is not None
    dia, sale = c.dia_ficha, []
    por_estado = defaultdict(list)
    for p in c.escaneo:
        if p[1] != "8" and c.escaneo[p] > 1:
            por_estado[c.verdad[p]].append(p)
    if por_estado["natural"] and rng.random() < .5:
        c.trampas["encargo"] += 1
        sale += [dato("work_type", rng.choice(["crown", "veneer", "inlay"]), dia, order=1),
                 dato("work_teeth", [rng.choice(por_estado["natural"])], dia, order=1)]
    if por_estado["implante"] and rng.random() < .5:
        c.trampas["encargo"] += 1
        sale += [dato("work_type", "implant_crown", dia, order=2),
                 dato("work_teeth", [rng.choice(por_estado["implante"])], dia, order=2)]
    if por_estado["puente"] and rng.random() < .5:
        c.trampas["encargo"] += 1
        p = rng.choice(por_estado["puente"])
        sale += [dato("work_type", "bridge", dia, order=3), dato("work_teeth", [p], dia, order=3),
                 dato("bridge_role", "pontic", dia, order=3, tooth=p)]
    if rng.random() < .1:
        sale += [dato("work_type", "splint", dia, order=4),
                 dato("splint_arch", c.arcada, dia, order=4)]
    if rng.random() < .1:
        # De la otra arcada, y su fichero va con el caso.
        c.trampas["encargo de la otra arcada, adjunta"] += 1
        c.foto = True
        otra = "lower" if c.arcada == "upper" else "upper"
        sanas = [p for p in ARCADAS[otra] if c.verdad[p] == "natural"]
        sale += [dato("work_type", "crown", dia, order=5),
                 dato("work_teeth", [rng.choice(sanas)], dia, order=5),
                 dato(f"{otra}_arch_file", "foto.jpg", dia, order=5)]
    if rng.random() < .3 and por_estado["natural"]:
        sale.append(dato("concern_teeth", [rng.choice(por_estado["natural"])], dia))
    if sale and rng.random() < .3:                   # que se adjunte no choca con nada
        c.trampas["arcadas anunciadas"] += 1
        sale.append(dato("enclosure", ["upper_arch", "lower_arch", "bite"], dia, order=1))
    return sale


def _lista_dice(c: Caso, rng: random.Random) -> dict[str, str]:
    """Las piezas del escaneo que se numera. Lo que ya no se ve en la boca, según se mire."""
    sale = {}
    for p in ARCADAS[c.arcada]:
        que = c.verdad[p]
        sale[p] = {"natural": "presente", "extraida": "presente", "entre_visitas": "presente",
                   "implante_nuevo": "presente", "recien_salida": "presente",
                   "implante": "implante",
                   **dict.fromkeys(("resto", "puente", "quita_y_pon"),
                                   rng.choice(["presente", "ausente"])),
                   "sin_salir": rng.choice(["ausente", "ausente", "presente"])}.get(que, "ausente")
        if que == "de_leche":
            sale[de_leche(p)] = "presente"
        elif que not in ("implante", "de_leche") and rng.random() < .05:
            sale[p] = "no_examinada"
    return sale


def _se_ve(c: Caso, rng: random.Random, *, cbct: bool = False, parcial: bool = False
           ) -> dict[str, int]:
    """Los códigos que pone el modelo. El CBCT se toma el mismo día que el escaneo."""
    prob = {"natural": 1.0, "extraida": 1.0, "entre_visitas": 1.0, "implante_nuevo": 1.0,
            "recien_salida": 1.0, "de_leche": 1.0, "implante": .7, "puente": 1.0,
            "quita_y_pon": .5, "resto": .3}
    if cbct:
        prob |= {"implante": .5, "puente": .7, "quita_y_pon": 0.0, "resto": .5, "sin_salir": .4}
    arcos = ARCADAS.values() if cbct and rng.random() < .3 else [ARCADAS[c.arcada]]
    codigos = {}
    for arco in arcos:
        arco = [p for p in arco if p[1] != "8"]
        if parcial:
            c.trampas["escaneo parcial"] += 1
            desde = rng.randint(0, 6)
            arco = arco[desde:desde + rng.randint(5, 8)]
        for p in arco:
            if rng.random() < prob.get(c.verdad[p], 0):
                codigos[p] = rng.randint(10, 20)
            elif rng.random() < .3:
                c.trampas["mota"] += 1
                codigos[p] = 1                       # unos vértices sueltos con ese número
        for p in (arco[0][0] + "8", arco[-1][0] + "8"):
            if arco[0 if p[0] == arco[0][0] else -1][1] == "7" and rng.random() < .5:
                if c.verdad[p] != "natural":
                    c.trampas["8 sobre la encía"] += 1
                codigos[p] = 12
    return codigos


# ── Escribir el contenedor ─────────────────────────────────────────────────────────────
class _Almacen:
    """El almacén del pipeline, con la malla del escaneo y nada más."""

    def __init__(self, puntos: np.ndarray) -> None:
        self.puntos = puntos

    def load(self, _: str) -> dict[str, np.ndarray]:
        caras = np.arange(len(self.puntos) // 3 * 3, dtype=np.int32).reshape(-1, 3)
        return {"positions": self.puntos, "faces": caras}


def _nube(codigos: dict[str, int]) -> tuple[np.ndarray, np.ndarray]:
    """Puntos en forma de arco, con el código de cada uno. El cero es encía."""
    etiquetas = np.array([int(p) for p, n in codigos.items() for _ in range(n)] + [0] * 40)
    puntos = np.empty((len(etiquetas), 3))
    ruido = np.random.default_rng(0).normal(0, 1.2, (len(etiquetas), 3))
    for i, codigo in enumerate(etiquetas):
        q, n = divmod(int(codigo), 10)
        angulo = np.pi * i / len(etiquetas) if codigo == 0 else np.pi / 2 + (
            1 if q in (1, 4) else -1) * np.deg2rad(10 + 11 * (n - 1))
        puntos[i] = 25 * np.cos(angulo), 25 * np.sin(angulo), -4 if codigo == 0 else 4
    return puntos + ruido, etiquetas


def escribe(c: Caso, carpeta: Path) -> tuple[Path, list[str], list[str]]:
    """El `.uos`, los avisos que ya daban otros y todos los del escritor."""
    carpeta.mkdir(parents=True, exist_ok=True)
    malla = carpeta / "escaneo.stl"
    malla.write_bytes(b"UOS".ljust(80, b"\0") + struct.pack("<I", 1) + bytes(50))
    ahora = datetime.now(UTC)
    docs, regional = [], []
    for nombre, informe in c.informes.items():
        docs.append(carpeta / f"{nombre}.pdf")
        docs[-1].write_bytes(f"%PDF {nombre}".encode())
        regional += [RegionalObservation(
            region_id=p, attributes=ClinicalAttributes(**x),
            timestamp=(datetime.combine(informe.fecha, datetime.min.time(), UTC)
                       if informe.fecha else ahora),
            provenance=Provenance(
                source_file=str(docs[-1]), modality=Modality.REPORT, agent="report-agent@0",
                derivation=Derivation.INFERRED if informe.modelo else Derivation.DETERMINISTIC,
                model="lector" if informe.modelo else None)) for p, x in informe.piezas.items()]
    fotos = []
    if c.foto:
        fotos = [carpeta / "foto.jpg"]
        fotos[0].write_bytes(b"\xff\xd8\xff\xe0")

    etiquetas, bloque = dict(c.escaneo or {}), None
    if c.lista is not None:
        lista = Denticion(origen="persona", revisada=True,
                          piezas={p: EstadoPieza(e) for p, e in c.lista.items()})
        areas = {p: area_normal(int(p)) * min(n / 10, 1) for p, n in etiquetas.items()
                 if p[1] != "8"}
        por_codigo = {int(p): a for p, a in areas.items()}
        bloque = registro(lista, c.arcada, por_codigo, compara(por_codigo, lista, c.arcada),
                          aplicada=c.sigue_la_lista)
        if c.sigue_la_lista:                         # lo que la lista da por ausente, se quita
            etiquetas = {p: n for p, n in etiquetas.items()
                         if int(p) not in bloque["absent_codes"]}
    puntos, etq = _nube(etiquetas)
    campo = None
    if c.cbct is not None:
        campo = carpeta / "campo.ply"
        xyz, codigos = _nube(c.cbct)
        uno = np.ones(len(xyz))
        escribe_ply(campo, {
            **{e: xyz[:, k] for k, e in enumerate("xyz")}, "density": uno * .5,
            **{f"scale_{k}": uno * .2 for k in range(3)}, "region_id": codigos,
            **{f"rot_{k}": uno * (k == 0) for k in range(4)}}, comentarios=["frame twin"])
    snapshot = TwinSnapshot(
        acquisition_id="sintetico", timestamp=ahora, regional=regional,
        gaussian_field_ref="sha256:0", surface_ref="sha256:1",
        provenance=Provenance(
            source_file="x", modality=Modality.CBCT, agent="cbct-agent@0",
            transform=RigidTransform(rotation=(1., 0., 0., 0.), translation=(0., 0., 0.),
                                     rms_mm=.5)))
    dichos = motivos(bloque) if bloque else []
    if detectadas := {p: .9 for p in (c.cbct or etiquetas)}:
        fusion = SemanticFusionAgent().fuse(snapshot, detected=detectadas)
        snapshot, dichos = fusion.snapshot or snapshot, [*fusion.hitl_reasons, *dichos]
    ficha = None if c.ficha is None else Record(
        schema="uos-record/1.0", entries=c.ficha, purpose=c.destino,
        consent=[c.destino] if c.destino else None)
    salida = UOSExportAgent(_Almacen(puntos)).export(
        snapshot, carpeta / "caso", pseudonimo="P-1", malla=malla, informes=docs, imagenes=fotos,
        etiquetas_ios=etq if c.escaneo is not None else None, denticion=bloque, campo=campo,
        ficha=ficha, motivos=dichos)
    if not salida.ok or salida.path is None:
        raise RuntimeError(salida.detail)
    if c.dos_visitas:
        _en_dos_visitas(salida.path, c)
    return salida.path, dichos, [str(m) for m in salida.hitl_reasons]


def _en_dos_visitas(uos: Path, c: Caso) -> None:
    """La ficha pasa a ser de una visita posterior. El escritor solo sabe escribir una."""
    with zipfile.ZipFile(uos) as z:
        dentro = {n: z.read(n) for n in z.namelist() if not n.startswith("provenance/")}
    m = json.loads(dentro.pop("manifest.json"))
    m["provenance"] = {"chain": None, "prev_manifest_sha256": None}
    m["visits"] = [{"id": "v1", "date": str(c.dia_escaneo), "label": ""},
                   {"id": "v2", "date": str(c.dia_ficha), "label": ""}]
    segunda = ("clinical/record.json", *(
        ("clinical/observations.json", "derived/clinical_") if c.informes_en_la_segunda else ()))
    for a in m["assets"]:
        a["visit"] = "v2" if a["uri"].startswith(segunda) else "v1"
    with zipfile.ZipFile(uos, "w") as z:
        z.writestr("manifest.json", json.dumps(m))
        for nombre, crudo in dentro.items():
            z.writestr(nombre, crudo)


# ── Sembrar ────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Esperado:
    regla: str
    piezas: tuple[str, ...]
    fuentes: tuple[str, ...]                        # `report`, `record`…; repetida si son dos


def calla(c: Caso, pieza: str, *fuentes: str) -> None:
    """Quita lo que dicen de una pieza. El escaneo y el CBCT no callan: enseñan lo que hay."""
    for f in fuentes:
        if f in DOCS and f in c.informes:
            c.informes[f].piezas.pop(pieza, None)
        elif f == "ficha" and c.ficha is not None:
            encargos = {e.target.order for e in c.ficha
                        if isinstance(e.value, list) and pieza in e.value} - {None}
            c.ficha = [e for e in c.ficha if e.target.tooth != pieza
                       and e.target.order not in encargos
                       and not (isinstance(e.value, list) and pieza in e.value)]
        elif f == "lista" and c.lista is not None:
            c.lista.pop(pieza, None)


def dice(c: Caso, fuente: str, pieza: str, que: str, rng: random.Random) -> None:
    """Hace que una fuente diga algo de una pieza, y nada más que eso."""
    calla(c, pieza, fuente)
    dia = c.dia_ficha
    if fuente in DOCS:
        c.informes[fuente].piezas[pieza] = {
            "falta": lambda: {"hallazgos": [Hallazgo.AUSENTE]},
            "diente": lambda: rng.choice([
                {"hallazgos": [Hallazgo.CARIES]}, {"hallazgos": [Hallazgo.CALCULO_PULPAR]},
                {"n_raices": c.raices[pieza][0]}, {"n_conductos": c.raices[pieza][1], "ph": 6.0}]),
            "apunta": lambda: rng.choice([
                {"hallazgos": [Hallazgo.CARIES]}, {"n_raices": c.raices[pieza][0], "ph": 5.9},
                {"hallazgos": [Hallazgo.PERDIDA_OSEA_PERIODONTAL]}]),
        }[que]()
    elif fuente == "ficha":
        assert c.ficha is not None
        quitada = [dato("procedure", "Exodoncia de la pieza", dia, tooth=pieza)]
        c.ficha += {
            "hay": lambda: [dato("tooth_status", "present", dia, tooth=pieza)],
            "falta": lambda: [dato("tooth_status", "missing", dia, tooth=pieza)],
            "sin_salir": lambda: [dato("tooth_status", "unerupted", dia, tooth=pieza)],
            "diente": lambda: rng.choice([
                [dato("tooth_status", "present", dia, tooth=pieza)],
                _nota_de_diente(c, pieza, rng)]),
            "apunta": lambda: rng.choice([
                _nota_de_diente(c, pieza, rng),
                [dato("probing_depth", 4, dia, tooth=pieza, site="B")],
                [dato("planned_procedure", "Extracción", dia, tooth=pieza)],
                [dato("work_type", "crown", dia, order=9),
                 dato("work_teeth", [pieza], dia, order=9)]]),
            "extraccion": lambda: [dato("planned_procedure", "Extracción", dia, tooth=pieza)],
            "implante": lambda: rng.choice([
                [dato("tooth_status", "implant", dia, tooth=pieza)],
                [dato("implant_diameter", 4.1, dia, tooth=pieza)],
                [dato("work_type", "implant_crown", dia, order=9),
                 dato("work_teeth", [pieza], dia, order=9)]]),
            "quitada": lambda: quitada,
            "quitada_antes": lambda: [*quitada, dato(
                "procedure_date", str(c.hoy - timedelta(days=500)), dia, tooth=pieza)],
        }[que]()
    elif fuente == "lista":
        assert c.lista is not None
        c.lista[pieza] = {"hay": "presente", "falta": "ausente", "implante": "implante"}[que]
    else:
        codigos = c.escaneo if fuente == "escaneo" else c.cbct
        assert codigos is not None
        codigos.pop(pieza, None)
        if que == "hay":
            codigos[pieza] = 15


#: Regla, quién dice que hay diente, y quién que no. La fuente y lo que dice, separados por `:`. El
#: número, si lo hay, son las piezas que valen: un canino que un informe viejo daba por ausente solo
#: avisa, y lo que no ha salido solo choca con lo que se ve en la 6 y la 7.
PARES = [x.split() for x in """
presence-people ficha:hay informe:falta 456
presence-people lista:hay informe:falta 456
presence-people ficha:hay lista:falta
presence-people lista:hay ficha:falta
needs-people informe:apunta informe2:falta 456
needs-people informe:apunta ficha:falta
needs-people informe:apunta lista:falta
needs-people ficha:apunta informe:falta
needs-people ficha:extraccion informe:falta 38
needs-people ficha:apunta lista:falta
needs-model modelo:apunta informe:falta
needs-model informe:apunta modelo:falta
needs-model modelo:apunta ficha:falta
needs-model modelo:apunta lista:falta
needs-model ficha:apunta modelo:falta
needs-model modelo:apunta modelo2:falta
presence-seen ficha:hay modelo:falta
presence-seen lista:hay modelo:falta
presence-seen escaneo:hay informe:falta
presence-seen escaneo:hay ficha:falta
presence-seen escaneo:hay lista:falta
presence-seen escaneo:hay ficha:sin_salir 67
presence-seen cbct:hay informe:falta
presence-seen cbct:hay ficha:falta
presence-seen cbct:hay lista:falta
presence-seen informe:apunta escaneo:falta
presence-seen ficha:hay escaneo:falta
presence-seen ficha:apunta escaneo:falta
presence-seen lista:hay escaneo:falta
presence-seen informe:apunta cbct:falta
presence-seen ficha:hay cbct:falta
presence-seen lista:hay cbct:falta
presence-models escaneo:hay modelo:falta
presence-models cbct:hay modelo:falta
presence-models modelo:apunta escaneo:falta
presence-models modelo:apunta cbct:falta
presence-models escaneo:hay cbct:falta
presence-models cbct:hay escaneo:falta
implant-people informe:diente ficha:implante
implant-people informe:diente lista:implante
implant-people ficha:diente lista:implante
implant-people lista:hay ficha:implante
implant-model modelo:diente ficha:implante
implant-model modelo:diente lista:implante
presence-lost informe:apunta informe2:falta
presence-lost informe:apunta ficha:falta
presence-lost informe:apunta lista:falta
presence-lost informe:diente ficha:implante
presence-lost informe:diente lista:implante
presence-lost lista:hay ficha:falta
presence-lost lista:hay ficha:implante
presence-late ficha:hay informe:falta 38
presence-late lista:hay informe:falta 38
presence-late informe:apunta informe2:falta 38
presence-removed informe:apunta ficha:quitada
presence-removed modelo:apunta ficha:quitada
presence-removed escaneo:hay ficha:quitada
presence-removed lista:hay ficha:quitada
presence-removed informe:apunta ficha:quitada_antes
""".strip().splitlines()]


def _pieza(rng: random.Random, digitos: str = "3456") -> tuple[str, set[str]]:
    """Una pieza con sus vecinas y sus simétricas, para que ahí la boca sea corriente."""
    p = rng.choice("1234") + rng.choice(digitos)
    n = int(p[1])
    cerca = {p, *(f"{p[0]}{k}" for k in (n - 1, n + 1) if k < 8)}
    return p, cerca | {espejo(x) for x in cerca}


def _ordena(c: Caso, si: str, no: str, antes: bool) -> None:
    """Que conste que lo que habla del diente es anterior a lo que lo niega, o que no lo es."""
    if si in DOCS and not antes:
        c.informes[si].fecha = c.hoy - timedelta(days=1)
    elif si in DOCS and no in DOCS:
        c.informes[si].fecha = c.informes[no].fecha - timedelta(days=200)
    if no == "lista" or (si, no) == ("lista", "ficha"):
        # La lista es del día del escaneo, y ese día solo lo dice la ficha.
        assert c.ficha is not None
        dia = c.dia_ficha if si == "lista" and not antes else c.dia_escaneo
        c.ficha = [e for e in c.ficha if e.target.image != "escaneo.stl"] + [
            dato("image_date", str(dia), c.dia_ficha, image="escaneo.stl")]


def siembra_par(rng: random.Random, regla: str, si: str, no: str, piezas: str = "3456"
                ) -> tuple[Caso, Esperado]:
    (quien_si, que_si), (quien_no, que_no) = si.split(":"), no.split(":")
    p, cerca = _pieza(rng, piezas)
    perdida, bloquea = regla == "presence-lost", RULES[regla].action == "block"
    sin_fecha = que_no == "quitada"                  # nadie dice de cuándo es el escaneo
    en_orden = bloquea or regla in ("presence-lost", "presence-late")
    c = limpia(rng, con={quien_si, quien_no, *(
        ["ficha"] if perdida or (en_orden and quien_no == "lista") else [])}, naturales=cerca,
               arcada=arcada_de(p), sin=CON_FECHA if sin_fecha or en_orden else ())
    # Solo hablan de ella las dos que chocan. Si la regla avisa, siempre: otra cosa escrita podría
    # chocar también, y entonces sí bloquearía.
    if not bloquea or rng.random() < .5:
        calla(c, p, *DOCS, "ficha", "lista")
    if sin_fecha and c.ficha is not None:
        c.ficha = [e for e in c.ficha if e.field != "image_date"]
    if en_orden:
        _ordena(c, quien_si, quien_no, antes=perdida)
        # El orden no depende de que el informe traiga su fecha: sin ella, es el más antiguo.
        for q in (quien_si, quien_no):
            if q in DOCS and (perdida or quien_si not in DOCS) and rng.random() < .5:
                c.informes[q].fecha = None
    if quien_no == "ficha" and rng.random() < .5:
        # Un niño. A él le salen piezas, pero no las que faltan en lo último que se escribió.
        assert c.ficha is not None
        c.ficha = [e for e in c.ficha if e.field != "birth_year"] + [
            dato("birth_year", c.hoy.year - rng.randint(9, 12), c.dia_ficha)]
        if quien_si in DOCS and bloquea:
            c.informes[quien_si].fecha = c.dia_ficha
    dice(c, quien_si, p, que_si, rng)
    dice(c, quien_no, p, que_no, rng)
    return c, Esperado(regla, (p,), (DE_MODELO[quien_si], DE_MODELO[quien_no]))


def siembra_lado(rng: random.Random, regla: str, una: str, otra: str) -> tuple[Caso, Esperado]:
    """Una fuente dice de la 36 lo que la otra dice de la 46. A medias, la otra calla de la 36."""
    p, cerca = _pieza(rng)
    m = espejo(p)
    c = limpia(rng, con={una, otra}, naturales=cerca, arcada=arcada_de(p))
    for x in (p, m):
        calla(c, x, *DOCS, "ficha", "lista")
    c.verdad[p] = "falta"
    for codigos in (c.escaneo, c.cbct):
        if codigos is not None:
            codigos.pop(p, None)
    medio = regla == "side-half"
    for quien, falta, esta in ((una, p, m), (otra, m, p)):
        dice(c, quien, falta, "falta", rng)
        if quien == una or not medio:
            dice(c, quien, esta, "apunta" if quien in DOCS else "hay", rng)
    return c, Esperado(regla, (m,) if medio else tuple(sorted((p, m))),
                       (DE_MODELO[una], DE_MODELO[otra]))


def siembra_raices(rng: random.Random, regla: str, una: str, otra: str) -> tuple[Caso, Esperado]:
    p, cerca = _pieza(rng, "6")
    c = limpia(rng, con={una, otra}, naturales=cerca, arcada=arcada_de(p))
    calla(c, p, *DOCS, "ficha")
    dia = c.dia_ficha
    if otra == "ficha":
        assert c.ficha is not None
        cuenta, apuntes = rng.choice([
            ({"n_raices": 1}, [dato("furcation", "I", dia, tooth=p, entrance="B",
                                    scale="Glickman")]),
            ({"n_raices": 1}, [dato("apical_status", "normal", dia, tooth=p, root=r)
                               for r in ("mesial", "distal")]),
            ({"n_raices": 3}, [dato("apical_status", "normal", dia, tooth=p, root="single")]),
            ({"n_conductos": 2}, [dato("apical_status", "normal", dia, tooth=p, root=r)
                                  for r in NOMBRES_DE_RAIZ[3]])])
        c.informes[una].piezas[p] = cuenta
        c.ficha += apuntes
    else:
        c.informes[una].piezas[p], c.informes[otra].piezas[p] = rng.choice([
            ({"n_raices": 2}, {"n_raices": 3}), ({"n_conductos": 4}, {"n_conductos": 3}),
            ({"n_raices": 3}, {"n_conductos": 2}), ({"n_conductos": 1}, {"n_raices": 2})])
    return c, Esperado(regla, (p,), (DE_MODELO[una], DE_MODELO[otra]))


def siembra_zona(rng: random.Random, regla: str, como: str, _: str) -> tuple[Caso, Esperado]:
    p, cerca = _pieza(rng)
    escaneada = arcada_de(p) if como == "otro_lado" else (
        "lower" if arcada_de(p) == "upper" else "upper")
    c = limpia(rng, con={"ficha", "escaneo"}, naturales=cerca, arcada=escaneada)
    assert c.ficha is not None and c.escaneo is not None
    calla(c, p, *DOCS, "ficha", "lista")
    dia, piezas = c.dia_ficha, (p,)
    c.ficha = [e for e in c.ficha if not e.field.endswith("_arch_file") and e.target.order != 5
               and e.field not in ("concern_teeth", "enclosure")]
    if como == "otro_lado":                          # el escaneo solo es del lado de enfrente
        c.escaneo = {q: n for q, n in c.escaneo.items() if q[0] == espejo(p)[0]}
        c.lista = c.cbct = None
        c.ficha = [e for e in c.ficha if e.target.order is None]
    if como == "caso":
        c.cbct, c.foto = None, False
        c.ficha = [e for e in c.ficha if e.target.image != "foto.jpg"]
        c.ficha.append(dato("concern_teeth", [p], dia))
    elif como.startswith("ferula"):
        piezas = ()
        c.ficha += [dato("work_type", "splint", dia, order=9),
                    dato("splint_arch", arcada_de(p), dia, order=9)]
    elif como == "fichero":
        piezas = ()
        c.ficha.append(dato(f"{arcada_de(p)}_arch_file", "escaneo.stl", dia))
    else:
        c.ficha += [dato("work_type", "crown", dia, order=9),
                    dato("work_teeth", [p], dia, order=9)]
    if como.endswith("anunciada"):                   # consta que va aparte, y no hay fichero
        c.ficha.append(dato("enclosure", ["upper_arch", "lower_arch", "bite"], dia, order=9))
    return c, Esperado(regla, piezas, ("record", "scan"))


def siembra_fecha(rng: random.Random, regla: str, como: str, _: str) -> tuple[Caso, Esperado]:
    c = limpia(rng, con={"ficha", "informe"}, sin=CON_FECHA)
    assert c.ficha is not None
    c.ficha = [e for e in c.ficha if e.field != "birth_year"]
    dia, tarde = c.dia_ficha, c.hoy + timedelta(days=rng.randint(3, 400))
    quienes = ("record", "manifest")
    if como == "observado":
        c.ficha.append(dato("symptoms", "Dolor", tarde))
    elif como == "tratamiento":
        c.ficha += [dato("procedure", "Limpieza", dia), dato("procedure_date", str(tarde), dia)]
    elif como == "informe":
        c.informes["informe"].fecha = tarde
        quienes = ("report", "manifest")
    elif como == "imagen":
        c.ficha = [e for e in c.ficha if e.target.image != "escaneo.stl"]
        c.ficha.append(dato("image_date", str(tarde), dia, image="escaneo.stl"))
    elif como == "nacio_despues_del_informe":
        c.informes["informe"].fecha = c.hoy.replace(year=c.hoy.year - 9, day=1)
        sana = next(p for p, que in c.verdad.items() if que == "natural")
        c.informes["informe"].piezas = {sana: {"hallazgos": [Hallazgo.CARIES]}}
        c.ficha.append(dato("birth_year", c.hoy.year - 7, dia))
        quienes = ("record", "report")
    else:
        c.ficha.append(dato("birth_year", c.hoy.year + 1, dia))
    return c, Esperado(regla, (), quienes)


VARIANTES: list[tuple[Callable[..., tuple[Caso, Esperado]], list[str]]] = [
    *((siembra_par, x) for x in PARES),
    *((siembra_lado, x.split()) for x in (
        "side-people ficha informe", "side-people ficha lista", "side-people informe lista",
        "side-people informe informe2", "side-seen escaneo informe", "side-seen escaneo ficha",
        "side-seen escaneo lista", "side-seen cbct ficha", "side-seen modelo ficha",
        "side-half informe ficha", "side-half lista ficha", "side-half escaneo ficha")),
    *((siembra_raices, x.split()) for x in (
        "roots-people informe informe2", "roots-people informe ficha",
        "roots-model informe modelo", "roots-model modelo ficha", "roots-model modelo modelo2")),
    *((siembra_zona, x.split()) for x in (
        "area-order otra_arcada -", "area-order otro_lado -", "area-order ferula -",
        "area-enclosed otra_arcada_anunciada -", "area-enclosed ferula_anunciada -",
        "area-file fichero -", "area-concern caso -")),
    *((siembra_fecha, x.split()) for x in (
        "date-future observado -", "date-future tratamiento -", "date-future informe -",
        "date-image imagen -",
        "date-birth nacio_despues_del_informe -", "date-birth nacio_despues_de_la_visita -")),
]


# ── Comprobar ──────────────────────────────────────────────────────────────────────────
HALLAZGOS = {"ausente": "ausente", "caries": "caries", "calculo_pulpar": "cálculo pulpar",
             "perdida_osea_periodontal": "pérdida de hueso", "restauracion": "restauración",
             "aparato_ortodoncico": "aparato de ortodoncia"}
EN_LA_LISTA = {"present": "presente", "absent": "ausente", "implant": "implante"}


def rutas_malas(uos: Path, hallada: Contradiction) -> list[str]:
    """Las rutas que no llevan a lo que se dice, o con otra capa. Lee el ZIP por su cuenta."""
    malas = []
    with zipfile.ZipFile(uos) as z:
        assets = json.loads(z.read("manifest.json"))["assets"]
        for s in hallada.statements:
            fichero, _, puntero = s.path.partition("#/")
            nodos = [json.loads(z.read(fichero))]
            for clave in puntero.split("/"):
                nodo = nodos[-1]
                nodos.append(nodo[int(clave)] if isinstance(nodo, list) else nodo[clave])
            capa = next((a["regulatory"]["layer"] for a in assets
                         if fichero in (a["uri"], a.get("sidecar_uri"))), None)
            if "clinical/observations" in fichero or "derived/clinical_" in fichero:
                marca = nodos[-2]["provenance"] if puntero.endswith("display") else nodos[-2]
                capa = marca["regulatory"]["layer"]
            if capa != s.layer or not _lleva_a_lo_que_dice(s, fichero, puntero, nodos):
                malas.append(f"{s} [{s.path}] lleva a {str(nodos[-1])[:80]!r}, capa {capa}")
    return malas


def _lleva_a_lo_que_dice(s: Statement, fichero: str, puntero: str, nodos: list[Any]) -> bool:
    """`nodos` es lo que hay en cada paso de la ruta; el último, el valor."""
    valor, texto = nodos[-1], s.text.split(", y ")[0]
    # El modelo le pone a un diente de leche el número del que lo sustituye.
    codigo = int(s.tooth) - (40 if s.tooth[0] > "4" else 0) if s.tooth else None
    if fichero == "manifest.json" or puntero.endswith("/observed"):
        return str(valor)[:10] in texto
    if "clinical_" in fichero or fichero.endswith("observations.json"):
        dicho = {"ph": "pH", "n_roots": f"raíces: {valor}", "n_canals": f"conductos: {valor}"}
        return nodos[2]["fdi"] == s.tooth and (
            HALLAZGOS.get(str(valor)) or dicho[puntero.split("/")[2]]) in texto
    if fichero == "clinical/record.json":
        campo, pieza = CATALOG[nodos[2]["field"]], nodos[2].get("target", {}).get("tooth")
        if puntero.endswith("/root"):
            return s.tooth == pieza and "raíces: " in texto or "raíz única" in texto
        if campo.name == "tooth_status":
            return s.tooth == pieza and texto == campo.options[valor]
        if campo.type == "date" and str(valor) not in texto:
            return False
        return s.tooth in ("", valor) or (s.tooth == pieza and campo.es in texto)
    if "dentition/states/" in puntero:
        return puntero.endswith(s.tooth) and EN_LA_LISTA[valor] == texto
    if "dentition/primary_teeth/" in puntero:
        return puntero.endswith(s.tooth) and valor == codigo
    if "dentition/conflicts/" in puntero:
        return str(valor["fdi"]) == s.tooth and (
            valor["kind"] == "absent_but_found") == (s.answer == "SÍ")
    # `labels/present`: lo que enseña está en la lista, y lo que no enseña, no.
    return codigo not in valor if isinstance(valor, list) else valor == codigo


def compuerta_mal(hallado: Comparison, dichos: list[str], todos: list[str]) -> list[str]:
    """Una contradicción sale una vez en la compuerta, o ninguna si otro agente ya la dio entera."""
    def ya(par: frozenset[str], pieza: str) -> bool:
        if len(par) != 2 or not par & {"scan", "cbct"}:
            return False
        [otra] = par - {"scan", "cbct"} or {""}
        cuadrante = (int(pieza[0]) - 1) % 4 + 1
        aviso = {"list": f"numeración del escáner, cuadrante {cuadrante}: la lista de piezas",
                 "report": f"FDI {pieza}: el informe lo", "model": f"FDI {pieza}: el informe lo",
                 }.get(otra)
        return aviso is not None and any(d.startswith(aviso) for d in dichos)

    mal = [f"{todos.count(str(x))} veces en la compuerta: {x}" for x in hallado.contradictions
           if todos.count(str(x)) != int(not x.teeth or not all(
               ya(par, p) for par in x.pairs for p in x.teeth))]
    n = sum(t.startswith("contradicción") for t in todos)
    return mal + ([] if n <= len(hallado.contradictions) else ["la compuerta dice de más"])


def evalua(tarea: tuple[int, int | None]) -> dict[str, Any]:
    """Un caso: la semilla y qué variante se siembra; `None`, ninguna."""
    semilla, k = tarea
    rng = random.Random(semilla)
    esperado = None
    if k is None:
        caso = limpia(rng)
    else:
        siembra, argumentos = VARIANTES[k]
        caso, esperado = siembra(rng, *argumentos)
    with tempfile.TemporaryDirectory(prefix="contradicciones-") as d:
        uos, dichos, todos = escribe(caso, Path(d))
        informe = validate(uos)
        if not informe.valid:
            raise RuntimeError(f"semilla {semilla}: {informe.errors[:2]}")
        hallado = compare_sources(uos)
        malas = [m for x in hallado.contradictions for m in rutas_malas(uos, x)]
        sin = {} if esperado else {e: _avisa_sin(e, uos) for e in EXCEPCIONES}
    urge = caso.destino is not None
    buenas = [x for x in hallado.contradictions if esperado and _es(x, esperado, urge)]
    return {
        "semilla": semilla, "variante": k, "encontrada": len(buenas) == 1,
        "de_mas": [str(x) for x in hallado.contradictions if x not in buenas],
        "rutas_malas": malas, "trampas": dict(caso.trampas), "fuentes": hallado.sources,
        "afirmaciones": sum(len(x.statements) for x in hallado.contradictions),
        "compuerta_mal": [] if caso.dos_visitas else compuerta_mal(hallado, dichos, todos),
        "calladas": 0 if caso.dos_visitas else sum(
            str(x) not in todos for x in hallado.contradictions),
        "avisa_sin": sin,
    }


def _es(x: Contradiction, esperado: Esperado, urge: bool) -> bool:
    """La que se sembró: su regla, sus piezas, sus dos fuentes y su gravedad en la tabla."""
    quienes = Counter(s.source for s in {(s.source, s.who): s for s in x.statements}.values())
    return (esperado.regla in x.rules and x.teeth == esperado.piezas
            and Counter(esperado.fuentes) <= quienes
            and x.action == ("warn" if urge else RULES[esperado.regla].action))


#: Lo que hace que un caso limpio no avise, y cómo se apaga para ver si se estaba probando.
EXCEPCIONES: dict[str, tuple[Any, str, Any]] = {
    "implantes, prótesis, sin salir y restos": (contradicciones, "_EXPLICA", {}),
    "fechas y visitas": (contradicciones, "_en_el_tiempo", lambda _f, _a, _b, pregunta: pregunta),
    "lo que pasa al crecer": (contradicciones, "_crecer", lambda _f, _a, _b: False),
    "dientes de leche": (fuentes, "de_leche", lambda _: "-"),
    "motas": (fuentes, "MOTA", 0.0),
}


def _avisa_sin(excepcion: str, uos: Path) -> bool:
    with mock.patch.object(*EXCEPCIONES[excepcion]):
        return bool(compare_sources(uos).contradictions)


def fixtures_mal() -> list[str]:
    """El banco del formato: los válidos, sin avisos; los rotos, rechazados por la orden."""
    import contextlib
    import io

    orden = _carga("contradicciones")
    mal = []
    for x in json.loads((FIXTURES / "expected.json").read_text(encoding="utf-8"))["cases"]:
        uos, debe = FIXTURES / x["file"], 2 if x["expects"] == "error" else 0
        argv, sys.argv = sys.argv, ["contradicciones.py", str(uos)]
        with contextlib.redirect_stdout(io.StringIO()) as texto, contextlib.redirect_stderr(texto):
            sale = orden.main()
        sys.argv = argv
        if sale != debe or (debe == 0 and "AVISA" in texto.getvalue()):
            mal.append(f"{uos.name}: sale con {sale} y se esperaba {debe}")
    return mal


def _carga(nombre: str) -> Any:
    spec = importlib.util.spec_from_file_location(nombre, RAIZ / f"scripts/{nombre}.py")
    assert spec and spec.loader
    modulo = importlib.util.module_from_spec(spec)
    sys.modules[nombre] = modulo
    spec.loader.exec_module(modulo)
    return modulo


def nombre_de(k: int) -> str:
    return " ".join(x for x in VARIANTES[k][1] if x != "-" and not x.isdigit())


def resume(filas: list[dict[str, Any]]) -> dict[str, Any]:
    limpios = [f for f in filas if f["variante"] is None]
    sembrados = [f for f in filas if f["variante"] is not None]
    trampas: Counter[str] = Counter()
    for f in limpios:
        trampas.update(f["trampas"].keys())
    por_variante: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for f in sembrados:
        por_variante[nombre_de(f["variante"])].append(f)
    return {
        "limpios": len(limpios), "limpios_con_aviso": sum(bool(f["de_mas"]) for f in limpios),
        "limpios_con_cada_trampa": dict(trampas.most_common()),
        "limpios_que_avisarian_sin": {
            e: sum(f["avisa_sin"][e] for f in limpios) for e in EXCEPCIONES},
        "sembrados": len(sembrados), "encontrados": sum(f["encontrada"] for f in sembrados),
        "sembrados_con_aviso_de_mas": sum(bool(f["de_mas"]) for f in sembrados),
        "por_variante": {v: f"{sum(f['encontrada'] for f in fs)}/{len(fs)}"
                         for v, fs in por_variante.items()},
        "afirmaciones": sum(f["afirmaciones"] for f in filas),
        "rutas_malas": sum(len(f["rutas_malas"]) for f in filas),
        "compuerta_mal": sum(len(f["compuerta_mal"]) for f in filas),
        "calladas_porque_ya_se_dijeron": sum(f["calladas"] for f in filas),
        "fixtures_mal": fixtures_mal(),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("parte", choices=list(SEMILLAS))
    ap.add_argument("--procesos", type=int, default=3)
    args = ap.parse_args()
    base = SEMILLAS[args.parte]
    ruta, registro_ = SALIDA / f"{args.parte}-{base}.json", {}
    if args.parte == "medida":
        if ruta.exists():
            raise SystemExit(f"⚠ {ruta} ya existe: con estas semillas se ejecuta una sola vez.")
        cc = _carga("caso_completo")
        registro_ = {"argv": sys.argv, "code": cc.revision_de_codigo(),
                     "environment": cc.entorno_de_software()}
        if registro_["code"]["git_head"] is None or registro_["code"]["git_dirty"]:
            raise SystemExit("⚠ hay código sin confirmar: esto se ejecuta desde un commit limpio.")
    tareas: list[tuple[int, int | None]] = [(base + i, None) for i in range(N_LIMPIOS)]
    tareas += [(base + 100_000 + 1000 * k + i, k) for k in range(len(VARIANTES))
               for i in range(N_POR_VARIANTE)]
    with ProcessPoolExecutor(args.procesos) as pool:
        filas = list(pool.map(evalua, tareas, chunksize=20))
    resumen = resume(filas)
    SALIDA.mkdir(parents=True, exist_ok=True)
    fallan = [f for f in filas if f["de_mas"] or f["rutas_malas"] or f["compuerta_mal"]
              or (f["variante"] is not None and not f["encontrada"])]
    ruta.write_text(json.dumps({**registro_, "resumen": resumen, "fallan": fallan},
                               indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(resumen, indent=1, ensure_ascii=False))
    print(f"→ {ruta} · {len(fallan)} caso(s) con algo mal")
    return int(bool(fallan or resumen["fixtures_mal"]))


if __name__ == "__main__":
    raise SystemExit(main())
