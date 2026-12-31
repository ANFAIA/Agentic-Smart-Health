"""Lo que dice cada fuente de un caso sobre cada pieza, leído de su `.uos`.

Un `Statement` es un valor del contenedor: quién lo dice, de qué pieza, qué da a entender, dónde
está escrito y con qué capa. Qué da a entender cada cosa apuntada es una tabla, `dice.csv`. Las
palabras de su columna `says`:

- `present`, `missing`, `implant`, `hidden` (no ha salido) y `root` (queda la raíz): lo que es.
- `natural`: algo que pide un diente, como una caries. `any`: un diente o un implante, como un
  sondaje. `visible`: algo que se ve y que también puede ser un póntico, como una corona.
- `replaced`: hay un puente o una prótesis. Vacía: no dice nada de si la pieza está.

Un modelo solo dice si la enseña o no: `shown` y `not_shown`. Aquí no se compara nada; eso lo hace
`uos.contradicciones`.
"""

from __future__ import annotations

import csv
import json
import re
import unicodedata
import zipfile
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from datetime import timedelta
from importlib.resources import files
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from core_schemas import AuthorRole, EntryStatus, RecordEntry

from uos.clinico import OBSERVATIONS
from uos.contenedor import MANIFIESTO, read_manifest_from
from uos.ficha import FDI, RECORD, Record, mismo_sitio
from uos.ficha.catalogo import CATALOG
from uos.ficha.falta import ARCO, de_leche
from uos.identificadores import ESQUEMA_CLINICAL, ESQUEMA_CLINICAL_INFERENCE, canonico
from uos.manifiesto import Asset, AssetKind

#: Cuántas primitivas tiene que tener un código para contar como un diente, en fracción del que
#: más tiene. El menor de los dientes ronda la cuarta parte del mayor: por debajo de la décima
#: son motas (`docs/research/segmentacion-fdi-escaner.md`, §6.24).
MOTA = 0.1

FUENTES = {
    "report": "el informe", "model": "lo que un modelo leyó en el informe", "record": "la ficha",
    "list": "la lista de piezas", "scan": "el escaneo", "cbct": "el CBCT",
}
#: Lo que el modelo ve por su cuenta. Solo se compara con la lista: las etiquetas ya la siguen.
SIN_LISTA = "el escaneo, sin la lista"


@dataclass(frozen=True)
class Statement:
    """Una cosa que dice una fuente, y dónde la pone."""

    source: str           # una clave de `FUENTES`, o `manifest`
    who: str              # «el informe 2»: dos informes son dos fuentes
    tooth: str
    says: str             # la palabra de `dice.csv`; de un modelo, `shown` o `not_shown`
    text: str
    path: str             # `clinical/record.json#/entries/12/value`
    layer: int | None
    noted: bool = False   # no lo afirma: se deduce de algo que apunta
    past: bool = False    # un tratamiento ya hecho: había diente entonces
    date: str = ""
    visit: int = 0
    answer: str = ""      # lo que contesta a la pregunta en la que choca con otra

    def __str__(self) -> str:
        fecha = f" ({self.date})" if self.date else ""
        return (f"{self.who}: {self.text}{fecha}" if self.past
                else f"{self.who}{fecha}: {self.text}")

    @property
    def where(self) -> str:
        """En qué sitio del contenedor lo pone, y con qué capa si la tiene."""
        return self.path if self.layer is None else f"{self.path} · capa {self.layer}"


def filas(nombre: str) -> list[dict[str, str]]:
    texto = (files("uos.contradicciones") / nombre).read_text(encoding="utf-8")
    return list(csv.DictReader(texto.splitlines()))


#: `(fuente, campo) -> [(valor, qué da a entender, cómo se dice)]`, en el orden de la tabla.
DICE: dict[tuple[str, str], list[tuple[str, str, str]]] = defaultdict(list)
for _f in filas("dice.csv"):
    DICE[_f["source"], _f["field"]].append((_f["value"], _f["says"], _f["es"]))


def dia_de(x: object) -> str:
    """El día de una fecha escrita por otro, sin la hora, o vacío si no lo es."""
    m = re.match(r"\d{4}(-\d{2}){0,2}(?=T|$)", str(x))
    return m.group() if m else ""


def _dia_del_informe(x: object) -> str:
    """El día que un informe trae escrito, o vacío si no lo trae.

    ⚠️ Antes de la 0.3.1, si no lo encontraba, `report-agent` ponía la fecha del fichero. Lleva hora,
    y suele ser la del día en que alguien lo copió: con ella, un informe de hace años parece de hoy.
    """
    m = re.fullmatch(r"(\d{4}-\d{2}-\d{2})(T00:00(:00(\.0+)?)?(Z|[+-]\d{2}:?\d{2})?)?", str(x))
    return m[1] if m else ""


def antes(a: str, b: str) -> bool:
    """Si `a` es anterior a `b`, con la precisión que tengan las dos. Sin fecha no se sabe."""
    n = min(len(a), len(b))
    return a[:n] < b[:n]


def cuadrante(pieza: str) -> str:
    """El suyo, del 1 al 4. El de un diente de leche es el de su sitio."""
    return str((int(pieza[0]) - 1) % 4 + 1)


def zona(cuadrantes: Iterable[str]) -> str:
    """`{"1", "2"}` es arriba; `{"3"}`, abajo a la izquierda."""
    suyos = set(cuadrantes)
    return " y ".join(
        sitio if len(lados) == 2 else f"{sitio} a la {lados[0]}"
        for sitio, par in (("arriba", {"1": "derecha", "2": "izquierda"}),
                           ("abajo", {"4": "derecha", "3": "izquierda"}))
        if (lados := [lado for q, lado in par.items() if q in suyos]))


def _significa(e: RecordEntry) -> tuple[str, str]:
    """Qué da a entender una entrada de la ficha y cómo se dice; dos vacíos si nada.

    ⚠️ De un texto libre se busca una palabra de la tabla y se enseña la de la tabla: lo que
    alguien escribió en un caso ajeno no se repite.
    """
    c = CATALOG[e.field]
    for vale, says, es in DICE.get(("record", e.field), []):
        if c.type == "text":
            llano = unicodedata.normalize("NFD", str(e.value).lower())
            llano = "".join(x for x in llano if unicodedata.category(x) != "Mn")
            if not re.search(vale, llano):
                continue
        elif vale and e.value not in vale.split():
            continue
        if c.type in ("number", "date"):
            es = f"{e.value} {c.unit}".strip().replace(".", ",")
        return says, es or c.options.get(str(e.value), "")
    return "", ""


class Fuentes:
    """Un `.uos` válido, abierto para comparar lo que dicen sus fuentes."""

    def __init__(self, ruta: Path) -> None:
        self.dichos: list[Statement] = []
        self.cuentas: list[tuple[Statement, int]] = []  # raíces y conductos
        self.fechados: dict[str, tuple[str, Statement]] = {}  # la fecha de cada informe
        self.quitada: dict[str, str] = {}               # pieza -> cuándo se quitó, si se sabe
        self.cuadrantes: set[str] = set()               # los que tienen dientes en el escaneo
        self.sin_numerar = False                        # si hay otro escaneo sin etiquetas
        self.escaneo: Statement | None = None           # de qué zona es
        self.entradas: list[tuple[int, RecordEntry]] = []
        self.ficha: Record | None = None
        self.nacio: int | None = None                   # el año, si la ficha lo dice
        self.notas: list[str] = []
        self.hay: set[str] = set()                      # qué fuentes trae el caso
        self.hoy = ""                                   # después de este día no ha pasado nada
        with zipfile.ZipFile(ruta) as z:
            self.m = read_manifest_from(z.read(MANIFIESTO))[0]
            # Un día de más, por si la clínica y el ordenador no van en la misma hora.
            self.hoy = (self.m.created.date() + timedelta(days=1)).isoformat()
            self.visitas = sorted(self.m.visits, key=lambda v: v.date)
            dentro = set(z.namelist())
            # Un CBCT es un volumen o una capa que mide densidad.
            self.medidos = {a.id: a.frame for a in self.m.assets if a.kind is AssetKind.VOLUME or (
                a.kind is AssetKind.MESH_GS_SCENE and a.sidecar_uri in dentro
                and json.loads(z.read(a.sidecar_uri)).get("measured"))}
            self._lee(z, dentro)

    def _lee(self, z: zipfile.ZipFile, dentro: set[str]) -> None:
        informes, etiquetas = [], []
        for a in self.m.assets:
            meta = (json.loads(z.read(a.sidecar_uri))
                    if a.regulatory.layer == 3 and a.sidecar_uri in dentro else {})
            inferido = self._es(meta, ESQUEMA_CLINICAL_INFERENCE)
            if a.uri in dentro and (inferido or a.uri == OBSERVATIONS):
                doc = json.loads(z.read(a.uri))
                if self._es(doc, ESQUEMA_CLINICAL):
                    informes.append((a, doc, inferido))
                else:
                    self.notas.append(f"{a.uri}: es de una versión que este programa no conoce")
            elif a.kind is AssetKind.DERIVED_SEG:
                etiquetas.append(_codigos(a, meta, z.read(a.uri) if a.uri in dentro else b""))
        if RECORD in dentro:
            try:
                self.ficha = Record.model_validate_json(z.read(RECORD))
            except ValueError:
                self.notas.append(f"{RECORD}: es de una versión que este programa no conoce")
            else:
                self.entradas = [(i, e) for i, e in enumerate(self.ficha.entries)
                                 if e.status is EntryStatus.KNOWN and not e.target.supernumerary]

        # El orden importa: lo que muestra el escaneo se lee sabiendo qué dientes son de leche.
        self._informes(informes)
        for x in etiquetas:
            if x.lista:
                self._lista(x)
        if self.ficha:
            self._ficha()
        tomas = defaultdict(list)  # por visita: una pieza puede estar en una y en la siguiente no
        for x in etiquetas:
            if x.donde:
                tomas["cbct" if self.es_cbct(x.asset) else "scan", x.asset.visit].append(x)
        for (fuente, _), suyas in tomas.items():
            self._etiquetas(fuente, suyas)
        # Las etiquetas van sobre la malla convertida, y esa sale de la del escáner, que es capa 1.
        numeradas = {i for x in etiquetas if x.donde for i in x.asset.derived_from}
        numeradas |= {i for a in self.m.assets if a.id in numeradas for i in a.derived_from}
        self.sin_numerar = any(a.uri in self.mallas() and a.regulatory.layer == 1
                               and a.id not in numeradas for a in self.m.assets)

    def _es(self, doc: dict[str, Any], esquema: str) -> bool:
        return canonico(doc.get("schema"), self.m.uos_version) == esquema

    def es_cbct(self, a: Asset) -> bool:
        """Si sale del CBCT y no del escáner. Cada toma va en su marco: la de otra arcada o la de
        otra visita tampoco van en el canónico."""
        return bool(self.medidos.keys() & {a.id, *a.derived_from}) or (
            a.frame != self.m.canonical_frame.id and a.frame in self.medidos.values())

    def mallas(self, visita: str = "") -> set[str]:
        """Las `uri` de los escaneos, o los de esa visita."""
        return {a.uri for a in self.m.assets if a.media_type.startswith("model/")
                and not self.es_cbct(a) and visita in ("", a.visit)}

    def _visita(self, a: Asset, fecha: str = "") -> int:
        """El orden de la visita. Lo que lleva fecha es de la última que ya había sido."""
        if fecha and len(self.visitas) > 1:
            return max((i for i, v in enumerate(self.visitas) if dia_de(v.date) <= fecha),
                       default=0)
        return next((i for i, v in enumerate(self.visitas) if v.id == a.visit), 0)

    # ── El informe, y lo que un modelo leyó en él ──────────────────────────────────────
    def _informes(self, docs: list[tuple[Asset, dict[str, Any], bool]]) -> None:
        valores = [(a, inferido, v) for a, doc, inferido in docs for v in _valores(doc)]
        refs = {v.marca.get("source_ref") for _, _, v in valores}
        citados = [a.uri for a in self.m.assets if a.uri in refs]
        numero = {r: f" {n}" for n, r in enumerate(citados, 1)} if len(citados) > 1 else {}
        for a, inferido, v in valores:
            fuente = "model" if inferido or v.marca.get("derivation") == "inferred" else "report"
            self.hay.add(fuente)
            quien = FUENTES[fuente] + numero.get(str(v.marca.get("source_ref")), "")
            dia = _dia_del_informe(v.marca.get("observed"))
            # Con una fecha que aún no ha llegado no se ordena nada. Se avisa de ella aparte.
            fecha = "" if dia > self.hoy else dia
            capa = 3 if inferido else (v.marca.get("regulatory") or {}).get("layer")
            dicho = Statement(
                fuente, quien, v.pieza, "", "", f"{a.uri}#{v.ruta}",
                next((n for n in (1, 2, 3) if n == capa), None),  # otra cosa no es una capa
                noted=v.campo != "ausente", date=fecha, visit=self._visita(a, fecha))
            for _, says, es in DICE.get(("report", v.campo), []):
                texto = es.format(v.valor)
                if says:
                    self.dichos.append(replace(
                        dicho, says=says, text=f"apunta «{texto}»" if dicho.noted else texto))
                if v.campo in ("n_roots", "n_canals"):
                    self.cuentas.append((replace(dicho, says=v.campo, text=texto), int(v.valor)))
            previa = self.fechados.get(quien)
            if dia and (previa is None or dia < previa[0]):
                self.fechados[quien] = dia, replace(
                    dicho, tooth="", text=f"es del {dia}", date="",
                    path=f"{a.uri}#{v.ruta_marca}/observed")

    # ── La ficha ───────────────────────────────────────────────────────────────────────
    def apunte(self, i: int, texto: str, clave: str = "value") -> Statement:
        """Lo que dice la entrada `i`."""
        capa = next(a.regulatory.layer for a in self.m.assets if a.uri == RECORD)
        return Statement(
            "record", FUENTES["record"], "", "", texto, f"{RECORD}#/entries/{i}/{clave}", capa)

    def _ficha(self) -> None:
        asset = next(a for a in self.m.assets if a.uri == RECORD)
        viaja_la_lista = "list" in self.hay
        self.hay.add("record")
        valor = {(e.field, mismo_sitio(e.target)): e.value for _, e in self.entradas}
        self.nacio = next((e.value for _, e in self.entradas if e.field == "birth_year"
                           and isinstance(e.value, int)), None)
        encargos = {e.target.order: (i, e.value) for i, e in self.entradas
                    if e.field == "work_teeth" and isinstance(e.value, list)}
        for i, e in self.entradas:
            t, fecha = e.target, e.observed.isoformat() if e.observed else ""
            if e.field == "planned_procedure" and valor.get(
                    ("planned_procedure_status", mismo_sitio(t))) == "cancelled":
                continue  # ya no se va a hacer: no pide nada
            claro, hecho = e.field == "tooth_status", e.field == "procedure"
            dicho = replace(
                self.apunte(i, ""), tooth=t.tooth or "", noted=not claro, past=hecho,
                date=str(valor.get(("procedure_date", mismo_sitio(t)), "")) if hecho else fecha,
                visit=self._visita(asset, fecha))
            if e.author is AuthorRole.SOFTWARE:
                # Una copia de la lista de piezas o de un informe, que ya hablan por sí mismos.
                # Solo cuenta si la lista no viaja en otro sitio.
                if not claro or viaja_la_lista or any(
                        d.tooth == t.tooth and d.says == "missing" for d in self.dichos):
                    continue
                dicho = replace(dicho, source="list", who=FUENTES["list"], date="")
                self.hay.add("list")
            says, dice = _significa(e)
            nombre = CATALOG[e.field].es
            texto = dice if claro else f"apunta «{nombre}{f' ({dice})' if dice else ''}»"
            piezas = [(t.tooth, dicho.path)] if t.tooth else []
            if e.field == "work_type" and t.order in encargos:
                j, del_trabajo = encargos[t.order]
                piezas = [(p, f"{RECORD}#/entries/{j}/value/{k}")
                          for k, p in enumerate(del_trabajo)]
            if says:
                self.dichos += [replace(dicho, tooth=p, says=says, text=texto, path=r)
                                for p, r in piezas]
            if t.tooth and (e.field == "implant_placed" or (
                    hecho and says in ("missing", "implant"))):
                cuando = dicho.date if hecho else str(e.value)
                antes_de = self.quitada.get(t.tooth, "")
                self.quitada[t.tooth] = min(filter(None, (cuando, antes_de)), default="")
            if t.tooth and e.field == "furcation":
                self.cuentas.append((replace(
                    dicho, says="at_least", text=f"{texto}, que pide al menos dos raíces"), 2))
        self._raices()

    def _raices(self) -> None:
        """La ficha no cuenta raíces, pero las nombra."""
        nombradas: dict[str, dict[str, int]] = defaultdict(dict)
        for i, e in self.entradas:
            if e.target.tooth and e.target.root:
                nombradas[e.target.tooth].setdefault(e.target.root, i)
        for pieza, raices in nombradas.items():
            unica = "single" in raices
            texto = "nombra una raíz única" if unica else f"nombra raíces: {len(raices)}"
            self.cuentas.append((replace(
                self.apunte(max(raices.values()), texto, "target/root"), tooth=pieza,
                says="n_roots" if unica else "at_least"), len(raices)))

    def _tomada(self, fuente: str, visita: str) -> str:
        """Cuándo se tomó el escaneo o el CBCT de esa visita, si la ficha lo dice."""
        suyas = self.mallas(visita) if fuente == "scan" else {
            *(a.uri for a in self.m.assets if a.kind is AssetKind.VOLUME and a.visit == visita),
            *(e.target.image or "" for _, e in self.entradas
              if e.field == "image_kind" and e.value == "cbct")}
        return next((str(e.value) for _, e in self.entradas
                     if e.field == "image_date" and e.target.image in suyas), "")

    # ── La lista con la que se numeró, y lo que ve un modelo ───────────────────────────
    def _imagen(self, fuente: str, a: Asset, clave: str) -> Statement:
        """Lo que dice el fichero de unas etiquetas. La lista es la del escaneo que se numeró."""
        self.hay.add(fuente)
        return Statement(
            fuente, FUENTES[fuente], "", "", "", f"{a.sidecar_uri}#/{clave}", a.regulatory.layer,
            date=self._tomada("cbct" if fuente == "cbct" else "scan", a.visit),
            visit=self._visita(a))

    def _lista(self, x: _Etiquetas) -> None:
        base = self._imagen("list", x.asset, "dentition")
        leche = {c: "present" for c in x.lista.get("primary_teeth") or {}}
        for clave, estados in (("states", x.lista.get("states") or {}), ("primary_teeth", leche)):
            for c, estado in estados.items():
                for _, says, es in DICE.get(("list", estado), []) if FDI.fullmatch(c) else ():
                    self.dichos.append(replace(
                        base, tooth=c, says=says, text=es, path=f"{base.path}/{clave}/{c}"))

    def _etiquetas(self, fuente: str, suyas: list[_Etiquetas]) -> None:
        base = self._imagen(fuente, suyas[0].asset, "labels/present")
        puestos = {c for x in suyas for c in x.donde}  # los códigos que hay, aunque sean motas
        vistos = {c: x.donde[c] for x in reversed(suyas) for c in x.enteros}
        # Los que quitó la lista: el modelo los veía, así que no se dice que no estén.
        puestos |= {str(k["fdi"]) for x in suyas for k in x.lista.get("conflicts") or []
                    if k["kind"] == "absent_but_found"}
        # Nuestro modelo no conoce los dientes de leche: a un 55 le pone 15. Otros sí. El 15 es el
        # 55 si alguien habla de él, nadie dice que se cayera, y nadie da el 15 por salido.
        conoce = any(c > "5" for c in puestos)
        dicen: dict[str, set[str]] = defaultdict(set)
        for d in self.dichos:
            dicen[d.says].add(d.tooth)
        de_leche_ahi = (dicen["present"] | dicen["natural"] | dicen["any"] | dicen["visible"]
                        ) - dicen["missing"]
        dentro: set[str] = set()  # con piezas a los dos lados: hasta ahí el escaneo llega
        for orden in ARCO.values():
            # Sin los 8: el modelo pone a menudo uno sobre la encía de detrás del último molar.
            orden = [c for c in orden if c[1] != "8"]
            sitios = {i: vistos[x] for i, c in enumerate(orden)
                      for x in (c, de_leche(c)) if x in vistos}
            for i, c in enumerate(orden):
                leche = de_leche(c)
                hay_leche = leche in vistos or (
                    leche in de_leche_ahi and c not in dicen["present"])
                piezas = [(c, c)] if conoce or not hay_leche else []
                piezas += [(leche, leche if conoce else c)] if hay_leche else []
                for pieza, codigo in piezas:
                    if sitios and min(sitios) < i < max(sitios):
                        dentro.add(pieza)
                    if codigo in vistos:
                        self.dichos.append(replace(
                            base, tooth=pieza, says="shown", text="la muestra",
                            path=vistos[codigo]))
                    elif pieza in dentro and codigo not in puestos:
                        self.dichos.append(replace(
                            base, tooth=pieza, says="not_shown",
                            text="no la muestra, y sí piezas a los dos lados",
                            path=re.sub(r"/\d+$", "", sitios[min(sitios)])))
        if fuente == "scan":
            self.cuadrantes |= {cuadrante(c) for c in vistos if c[1] != "8"}
            self.escaneo = replace(base, text=f"solo trae dientes de {zona(self.cuadrantes)}")
            self._sin_lista(suyas, dentro)

    def _sin_lista(self, suyas: list[_Etiquetas], dentro: set[str]) -> None:
        """Lo que el modelo ve sin la lista: con ella puesta no la puede contradecir."""
        for x in suyas:
            base = replace(self._imagen("scan", x.asset, "dentition/conflicts"), who=SIN_LISTA)
            for i, k in enumerate(x.lista.get("conflicts") or []):
                pieza = str(k["fdi"])
                if k["kind"] == "absent_but_found":
                    says, texto = "shown", "el modelo ve ahí un diente"
                elif pieza in dentro:
                    says, texto = "not_shown", "el modelo no la encuentra"
                else:
                    continue  # puede ser que el escaneo no llegue hasta ahí
                self.dichos.append(replace(
                    base, tooth=pieza, says=says, text=texto, path=f"{base.path}/{i}"))


class _Etiquetas(NamedTuple):
    """Las etiquetas de un escaneo o de un CBCT, y la lista con la que se numeraron."""

    asset: Asset
    lista: dict[str, Any]
    donde: dict[str, str]     # cada código que hay, y en qué sitio del contenedor lo pone
    enteros: set[str]         # los que tienen tamaño de diente: los demás son motas


def _codigos(a: Asset, meta: dict[str, Any], crudo: bytes) -> _Etiquetas:
    """Los códigos de unas etiquetas. El sidecar puede no decirlos: entonces, los del fichero.

    El cero es encía, y lo que no es un código de diente no dice nada de ninguna pieza.
    """
    tamano: dict[str, int] = {}
    if (meta.get("encoding") or {}).get("dtype") == "int16-le":
        codigos, cuantas = np.unique(np.frombuffer(crudo, dtype="<i2"), return_counts=True)
        tamano = {str(c): int(n) for c, n in zip(codigos, cuantas, strict=True)
                  if FDI.fullmatch(str(c))}
    dichos = (meta.get("labels") or {}).get("present") or []
    donde = {str(c): f"{a.sidecar_uri}#/labels/present/{i}" for i, c in enumerate(dichos)
             if FDI.fullmatch(str(c))} or dict.fromkeys(tamano, a.uri)
    minimo = MOTA * max(tamano.values(), default=0)
    return _Etiquetas(a, meta.get("dentition") or {}, donde,
                      {c for c in donde if not tamano or tamano.get(c, 0) >= minimo})


class _Valor(NamedTuple):
    """Un valor de un informe, con su procedencia y dónde están los dos."""

    pieza: str
    campo: str           # `ph`, `n_roots`, `n_canals` o el hallazgo
    valor: Any
    marca: dict[str, Any]
    ruta: str
    ruta_marca: str


def _valores(doc: dict[str, Any]) -> Iterator[_Valor]:
    """Los de todas las piezas. Si dos informes dan cifras distintas, las dos."""
    for i, diente in enumerate(doc.get("teeth") or []):
        pieza = str(diente.get("fdi"))
        if not FDI.fullmatch(pieza):
            continue
        for campo in ("ph", "n_roots", "n_canals"):
            ruta, nodo = f"/teeth/{i}/{campo}", diente.get(campo) or {}
            for sitio, x in [(ruta, nodo), *(
                    (f"{ruta}/alternatives/{j}", otro)
                    for j, otro in enumerate(nodo.get("alternatives") or []))]:
                if isinstance(x.get("value"), int | float):
                    yield _Valor(pieza, campo, x["value"], x, f"{sitio}/value", sitio)
        for j, h in enumerate((diente.get("findings") or {}).get("value") or []):
            if isinstance(h, dict):
                sitio = f"/teeth/{i}/findings/value/{j}"
                yield _Valor(pieza, str(h.get("display")), None, h.get("provenance") or {},
                             f"{sitio}/display", f"{sitio}/provenance")
