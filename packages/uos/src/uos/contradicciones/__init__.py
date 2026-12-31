"""¿Se contradicen las fuentes de un mismo caso? Se mira en el propio `.uos` (ADR 008).

En un caso hablan los informes, lo que un modelo leyó en ellos, la ficha que rellena una persona,
la lista de piezas con la que se numeró el escaneo, y lo que un modelo ve en el escaneo y en el
CBCT. Qué se compara, y si bloquea o avisa, son filas de `reglas.csv`.

**Una contradicción** es que dos fuentes digan dos cosas que no pueden ser verdad a la vez, o que
solo lo serían con algo que nadie ha apuntado: un implante, una prótesis, una extracción con su
fecha. Apuntarlo en la ficha es lo que apaga el aviso.

⚠️ **No dice quién tiene razón.** Cada una lleva lo que afirma cada fuente, dónde está escrito y
con qué capa, y decide una persona. Solo se cruzan fuentes distintas: lo que una se contradice a
sí misma no se mira.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from datetime import date, timedelta
from itertools import combinations, permutations
from pathlib import Path

from uos.contradicciones.fuentes import (
    FUENTES,
    SIN_LISTA,
    Fuentes,
    Statement,
    antes,
    cuadrante,
    dia_de,
    filas,
    zona,
)
from uos.ficha.catalogo import CATALOG
from uos.ficha.falta import urgent
from uos.manifiesto import AssetKind

#: Lo que se contesta a cada pregunta: quien dice que hay diente, y quien dice que no.
_RESPUESTAS = {"presence": ("SÍ", "NO"), "implant": ("DIENTE", "IMPLANTE")}
#: Si alguien dice lo primero, lo segundo ya tiene explicación. Donde va un implante falta el
#: diente. Una prótesis se ve, hay quien la da por presente, y se quita para escanear. De un resto
#: de raíz unos dicen que la pieza falta y otros la ven. La que no ha salido parece que falta, y
#: solo se ve en el CBCT.
_EXPLICA = {"implant": {"missing", "shown", "not_shown"},
            "replaced": {"present", "shown", "not_shown"},
            "root": {"missing", "shown", "not_shown"}, "hidden": {"missing", "not_shown"}}
#: Lo escrito. Lo demás lo dice un modelo.
_ESCRITO = ("report", "list", "record")
#: En qué orden se suele escribir o tomar. Vale cuando falta alguna fecha: la lista es del día del
#: escaneo, y ese día solo lo dice la ficha.
_TURNO = {"report": 0, "model": 0, "list": 1, "scan": 1, "cbct": 1, "record": 2}
_ARCADAS = {"upper": {"1", "2"}, "lower": {"3", "4"}}  # los cuadrantes de cada una
#: Los campos de la ficha que cuentan algo que ya pasó.
_YA_PASO = {
    "procedure_date", "implant_placed", "implant_removed", "image_date", "image_report_date",
    "pain_onset", "problem_onset", "medication_start", "bone_drug_start", "tobacco_quit",
    "prescription_date"}


@dataclass(frozen=True)
class Rule:
    """Una fila de `reglas.csv`. Las fuentes de `a` se cruzan con las de `b`."""

    id: str
    question: str
    a: tuple[str, ...]
    b: tuple[str, ...]
    action: str
    es: str


RULES = {f["id"]: Rule(f["id"], f["question"], tuple(f["a"].split()), tuple(f["b"].split()),
                       f["action"], f["es"]) for f in filas("reglas.csv")}


@dataclass(frozen=True)
class Contradiction:
    """Dos o más fuentes que no dicen lo mismo, con lo que dice cada una."""

    rules: tuple[str, ...]                 # la primera le da título
    action: str                            # `block` o `warn`
    teeth: tuple[str, ...]
    statements: tuple[Statement, ...]
    pairs: frozenset[frozenset[str]]       # qué fuentes chocan, de dos en dos

    @property
    def title(self) -> str:
        piezas = " y ".join(filter(None, [", ".join(self.teeth[:-1]), *self.teeth[-1:]]))
        return " · ".join(filter(None, [piezas, RULES[self.rules[0]].es]))

    def answered(self, s: Statement) -> str:
        """Lo que contesta una fuente, con la pieza si aquí se habla de más de una: `46 NO`."""
        varias = len({x.tooth for x in self.statements if x.tooth}) > 1
        return " ".join(filter(None, [s.tooth if varias else "", s.answer]))

    def said(self, s: Statement) -> str:
        """Lo que dice una fuente, con lo que eso contesta: `NO  el informe: ausente`."""
        return " ".join(filter(None, [self.answered(s), str(s)]))

    def __str__(self) -> str:
        que = ("contradicción que hay que aclarar antes de enviar el caso"
               if self.action == "block" else "contradicción")
        return f"{que}: {self.title} " + "; ".join(
            f"{self.said(s)} [{s.where}]" for s in self.statements)


@dataclass(frozen=True)
class Comparison:
    """Lo que se ha comparado de un caso y dónde no cuadra."""

    sources: dict[str, int]                # fuente -> de cuántas piezas dice algo
    contradictions: list[Contradiction]
    notes: list[str]                       # lo que no se ha podido comparar


def compare_sources(path: Path) -> Comparison:
    """Las contradicciones de un `.uos` válido, primero las que bloquean."""
    f = Fuentes(path)
    halladas = [*_piezas(f), *_raices(f), *_zonas(f), *_fechas(f)]
    if f.ficha and urgent(f.ficha, f.m.purpose_of_use or f.ficha.purpose):
        halladas = [replace(c, action="warn") for c in halladas]
    piezas = {s: {d.tooth for d in f.dichos if d.source == s} for s in FUENTES if s in f.hay}
    return Comparison(
        {s: len(suyas) for s, suyas in piezas.items()},
        sorted(halladas, key=lambda c: (c.action, list(RULES).index(c.rules[0]), c.teeth)),
        f.notas)


def review_reasons(found: Comparison, said: Iterable[str]) -> list[str]:
    """Una línea por contradicción para la compuerta, sin repetir lo que `said` ya dice.

    `semantic-fusion-agent` cruza el informe con la segmentación y `analysis_agents.denticion`, la
    lista con el escaneo. Solo se calla lo que ya está dicho entero: si choca otra fuente más, va.
    """
    dicho = "\n".join(said)
    ve = ("scan", "cbct")

    def ya(c: Contradiction) -> set[frozenset[str]]:
        informe = all(f"FDI {t}: el informe lo " in dicho for t in c.teeth)
        lista = all(f"cuadrante {cuadrante(t)}: la lista de piezas" in dicho for t in c.teeth)
        return {frozenset((x, y)) for y in ve for x in (
            *(("report", "model") if informe else ()), *(("list",) if lista else ()))}

    return [str(c) for c in found.contradictions if not (c.teeth and c.pairs <= ya(c))]


def _hallada(reglas: Iterable[str], teeth: Iterable[str], pares: Iterable[tuple[Statement, ...]]
             ) -> Contradiction:
    """Junta lo que choca en una sola, con una línea por fuente y respuesta."""
    pares = list(pares)
    fuentes = [*FUENTES, "manifest"]
    grupos: dict[tuple[str, str, str], list[Statement]] = defaultdict(list)
    for s in sorted({s for par in pares for s in par},
                    key=lambda s: (s.tooth, fuentes.index(s.source), s.who, s.noted, s.path)):
        grupos[s.tooth, s.who, s.answer].append(s)
    ids = tuple(dict.fromkeys(reglas))
    return Contradiction(
        ids, "block" if any(RULES[r].action == "block" for r in ids) else "warn", tuple(teeth),
        tuple(replace(g[0], text=g[0].text + (f", y {len(g) - 1} más" if g[1:] else ""))
              for g in grupos.values()),
        frozenset(frozenset(s.source for s in par) for par in pares))


def _en_orden(reglas: Iterable[str]) -> list[str]:
    """Sin repetir, primero las que bloquean."""
    return sorted(set(reglas), key=lambda r: (RULES[r].action, list(RULES).index(r)))


def _regla(pregunta: str, a: Statement, b: Statement) -> str:
    """La fila que cruza esas dos fuentes."""
    return next(r.id for r in RULES.values() if r.question == pregunta and (
        (a.source in r.a and b.source in r.b) or (b.source in r.a and a.source in r.b)))


# ── ¿Está la pieza? ¿Es un implante? ───────────────────────────────────────────────────
def _piezas(f: Fuentes) -> Iterator[Contradiction]:
    por_pieza: dict[str, dict[str, list[Statement]]] = defaultdict(lambda: defaultdict(list))
    for d in f.dichos:
        por_pieza[d.tooth][d.who].append(d)
    choques: dict[tuple[str, str], list[tuple[str, Statement, Statement]]] = defaultdict(list)
    for pieza, fuentes in por_pieza.items():
        dichos = [d for suyos in fuentes.values() for d in _vigente(suyos)]
        explicado = {x for d in dichos for x in _EXPLICA.get(d.says, ())}
        for a, b in permutations([d for d in dichos if d.says not in explicado], 2):
            if a.who == b.who or (
                    SIN_LISTA in (a.who, b.who) and "list" not in (a.source, b.source)):
                continue
            pregunta = _choque(a, b)
            if pregunta and (pregunta := _en_el_tiempo(f, a, b, pregunta)):
                que = "implant" if b.says == "implant" else "presence"
                si, no = _RESPUESTAS[que]
                choques[que, pieza].append((
                    _regla(pregunta, a, b), replace(a, answer=si), replace(b, answer=no)))
    while choques:
        (que, pieza), suyos = choques.popitem()
        # Lo que una fuente dice de la 36 y otra de la 46, y al revés: puede ser el lado.
        otra = "21436587"[int(pieza[0]) - 1] + pieza[1]
        cruzados = [_regla("side", a, b) for _, a, b in suyos
                    for _, c, d in choques.get((que, otra), []) if (a.who, b.who) == (d.who, c.who)]
        # Y si la segunda calla de la 36, se ve en que la primera la da por ausente.
        medios = [] if cruzados else [
            (replace(c, answer="IMPLANTE" if c.says == "implant" else "NO"), b)
            for _, a, b in suyos if not por_pieza[otra].get(b.who)
            for c in _vigente(por_pieza[otra].get(a.who, []))
            if c.says in ("missing", "implant", "not_shown")]
        if cruzados:
            suyos += choques.pop((que, otra))
        yield _hallada([*_en_orden(cruzados), *(_regla("half", c, b) for c, b in medios),
                        *_en_orden(r for r, _, _ in suyos)],
                       sorted([pieza, otra]) if cruzados else [pieza],
                       [*((a, b) for _, a, b in suyos), *medios])


def _vigente(dichos: list[Statement]) -> list[Statement]:
    """De lo que una fuente dice de una pieza, lo que cuenta.

    Si afirma cómo está, sobra deducirlo de lo que apunta. Un puente solo explica algo si no dice
    que ahí está la pieza: entonces se apoya en ella. Y de un implante que se quitó ya no se habla.
    """
    if any(d.says == "missing" and d.noted and not d.past for d in dichos):
        dichos = [d for d in dichos if d.says != "implant" or not d.noted]
    claro = {d.says for d in dichos if not d.noted}
    cuenta = {"missing": {"replaced", "implant"}, "present": set()}
    return [d for d in dichos if not claro or not d.noted
            or all(d.says in cuenta.get(x, {"replaced"}) for x in claro)]


def _choque(a: Statement, b: Statement) -> str:
    """La pregunta en la que `a` dice que hay diente y `b` que no. Vacía si caben las dos."""
    if b.says == "missing" and a.says in ("present", "natural", "any", "shown"):
        return "needs" if a.noted and not b.noted else "presence"
    if b.says == "not_shown" and a.says in ("present", "natural", "any", "visible", "shown"):
        return "presence"
    if b.says == "implant" and a.says in ("present", "natural", "hidden", "root"):
        return "implant"
    # Lo que se ve en el sitio de una pieza sin salir puede ser el de leche, o el 8 de encía.
    # En la 6 y la 7 no hay ni uno ni otro.
    if b.says == "hidden" and a.says == "shown" and a.source == "scan" and a.tooth[1] in "67":
        return "presence"
    return ""


def _en_el_tiempo(f: Fuentes, a: Statement, b: Statement, pregunta: str) -> str:
    """La pregunta, o vacía si se explica porque primero hubo diente y luego no, o al revés.

    Para callar hace falta que conste: dos visitas, una extracción o un implante apuntados y con
    fecha posterior, o el año en que nació un niño. Si pudo pasar y no consta, avisa y no bloquea:
    se apuntó sin fecha, lo escrito sobre el diente es más antiguo y nadie apuntó que se quitara, o
    es de los que salen tarde.
    """
    quitada = f.quitada.get(a.tooth)  # None: nadie apunta que se quitara
    if a.visit < b.visit or (a.past and (quitada is not None or antes(a.date, b.date))) or (
            pregunta != "implant" and _crecer(f, a, b)):
        return ""
    if quitada is not None:
        return "" if antes(a.date, quitada) else "removed"
    if not {a.source, b.source} <= set(_ESCRITO):
        return pregunta
    if pregunta != "implant" and _tardia(a, b):
        return "late"
    # De dos informes sin fecha no se sabe cuál fue antes, y los dientes se pierden.
    pudo = _primero(a, b) or (not (a.date and b.date) and (
        (a.past and a.date != "") or a.source == b.source == "report"))
    return "lost" if pudo else pregunta


def _primero(a: Statement, b: Statement) -> bool:
    """Si lo que dice `a` es de antes que lo de `b`. Sin alguna de las dos fechas, por `_TURNO`."""
    if a.date and b.date:
        return antes(a.date, b.date)
    return _TURNO[a.source] < _TURNO[b.source]


def _crecer(f: Fuentes, a: Statement, b: Statement) -> bool:
    """Si es lo que pasa al crecer: el de leche se cae solo y el definitivo sale después.

    Lo segundo pide que conste el año de nacimiento. La 7, la última, sale hacia los 13 años, y las
    muelas del juicio, hasta los 25.
    """
    if a.tooth[0] > "4":
        return _primero(a, b)
    # Una que se quitó no vuelve a salir.
    if f.nacio is None or a.tooth in f.quitada or not _primero(b, a):
        return False
    # Sin alguna fecha, solo un informe puede ser de mucho antes: la lista y la ficha son de ahora.
    if not (a.date and b.date) and _TURNO[b.source]:
        return False
    # Y sin la suya, la edad que tiene ahora: entonces no tenía más. Con cero años no hay informe:
    # `report-agent` ha tomado por suya la fecha de nacimiento, que venía antes.
    entonces = int(b.date[:4]) if b.date else f.m.created.year
    return 0 < entonces - f.nacio <= (25 if a.tooth[1] == "8" else 14)


def _tardia(a: Statement, b: Statement) -> bool:
    """Si es un canino o una muela del juicio que un informe anterior daba por ausente.

    Salen a cualquier edad, y no hay dónde apuntarlo. Si la ficha solo apunta algo que necesita la
    pieza, eso sí tiene arreglo: decir cómo está.
    """
    return (a.tooth[0] < "5" and a.tooth[1] in "38" and b.source == "report" and _primero(b, a)
            and not (a.source == "record" and a.noted))


# ── Raíces y conductos ─────────────────────────────────────────────────────────────────
def _raices(f: Fuentes) -> Iterator[Contradiction]:
    por_pieza: dict[str, list[tuple[Statement, Statement]]] = defaultdict(list)
    for (a, n), (b, m) in combinations(f.cuentas, 2):
        if a.tooth == b.tooth and a.who != b.who and (
                _no_cuadran(a.says, n, b.says, m) or _no_cuadran(b.says, m, a.says, n)):
            por_pieza[a.tooth].append((a, b))
    for pieza, pares in por_pieza.items():
        yield _hallada(_en_orden(_regla("roots", a, b) for a, b in pares), [pieza], pares)


def _no_cuadran(x: str, n: int, y: str, m: int) -> bool:
    """Cada raíz tiene al menos un conducto: puede haber más conductos que raíces, y no menos."""
    if x == y:
        return n != m and x != "at_least"
    return n < m and (x, y) in (
        ("n_canals", "n_roots"), ("n_canals", "at_least"), ("n_roots", "at_least"))


# ── La zona ────────────────────────────────────────────────────────────────────────────
def _zonas(f: Fuentes) -> Iterator[Contradiction]:
    """La ficha pide algo de un sitio que no está en el escaneo."""
    if f.escaneo is None or not f.cuadrantes:
        return
    if f.sin_numerar:
        f.notas.append("si lo que se pide está en lo escaneado: hay otro escaneo sin numerar, y no "
                       "se sabe de qué zona es")
        return
    escaneo = f.escaneo
    escaneos = f.mallas()
    con_imagen = "cbct" in f.hay or any(
        a.kind in (AssetKind.VOLUME, AssetKind.IMAGE2D) for a in f.m.assets)
    sin_diente = {d.tooth for d in f.dichos if d.says in ("missing", "implant", "replaced")}
    # Una prótesis de quitar va donde no hay dientes: que ese lado esté vacío es lo normal.
    protesis = {e.target.order for _, e in f.entradas if e.field == "work_type"
                and e.value in ("partial_denture", "complete_denture")}
    sin_diente |= {p for _, e in f.entradas if e.field == "work_teeth"
                   and e.target.order in protesis and isinstance(e.value, list) for p in e.value}
    # Las que la ficha dice que van adjuntas: puede ser aparte, en otro fichero o en escayola.
    adjuntas = {a for _, e in f.entradas if e.field == "enclosure" and isinstance(e.value, list)
                for a in _ARCADAS if f"{a}_arch" in e.value}
    resueltas = set()  # las arcadas que trae otro fichero, o de las que ya se ha avisado
    for i, e in f.entradas:
        arcada = e.field.removesuffix("_arch_file")
        if arcada not in _ARCADAS or (e.value in escaneos and f.cuadrantes & _ARCADAS[arcada]):
            continue
        resueltas.add(arcada)
        if e.value in escaneos:
            yield _hallada(["area-file"], [], [
                (f.apunte(i, f"dice que ese fichero es la arcada de {zona(_ARCADAS[arcada])}"),
                 escaneo)])

    def falta(arcada: str) -> bool:
        return arcada not in resueltas and not f.cuadrantes & _ARCADAS[arcada]

    def arcada_de(pieza: str) -> str:
        return next(a for a, suyos in _ARCADAS.items() if cuadrante(pieza) in suyos)

    def fuera(pieza: str) -> bool:
        """Un cuadrante vacío puede ser que no tenga dientes, y no que no se haya escaneado."""
        arcada = arcada_de(pieza)
        return falta(arcada) or (arcada not in resueltas and cuadrante(pieza) not in f.cuadrantes
                                 and pieza not in sin_diente)

    def pedida(arcadas: Iterable[str]) -> str:
        """Si alguien dice que lo que falta va adjunto, se avisa y no se bloquea."""
        return ("area-enclosed" if all(falta(a) and a in adjuntas for a in arcadas)
                else "area-order")

    for i, e in f.entradas:
        if e.field == "splint_arch":
            suyas = [a for a in _ARCADAS if e.value in (a, "both")]
            if any(map(falta, suyas)):
                sitio = zona(set().union(*(_ARCADAS[a] for a in suyas)))
                yield _hallada([pedida(filter(falta, suyas))], [], [
                    (f.apunte(i, f"la férula es de {sitio}"), escaneo)])
        elif e.field == "work_teeth" or (e.field == "concern_teeth" and not con_imagen):
            suyas = [p for p in e.value if fuera(p)] if isinstance(e.value, list) else []
            regla, que = ((pedida(map(arcada_de, suyas)), "el encargo es")
                          if e.field == "work_teeth" else ("area-concern", "el caso trata"))
            if suyas:
                sitio = zona(map(cuadrante, suyas))
                yield _hallada([regla], suyas, [(f.apunte(i, f"{que} de {sitio}"), escaneo)])


# ── Las fechas ─────────────────────────────────────────────────────────────────────────
def _el_siguiente(dia: str) -> str:
    """El día después. Un mes o un año sueltos se quedan como están."""
    try:
        return str(date.fromisoformat(dia) + timedelta(days=1))
    except ValueError:
        return dia


def _fechas(f: Fuentes) -> Iterator[Contradiction]:
    if f.ficha is None and not f.fechados:
        return
    if f.m.deidentification and f.m.deidentification.date_shift_days:
        f.notas.append("las fechas del caso se movieron a propósito, así que no se miran")
        return

    def caso(texto: str, ruta: str) -> Statement:
        return Statement("manifest", "el caso", "", "", texto, f"manifest.json#/{ruta}", None)

    escrito = f.m.created.date()
    # Cuándo se tomó cada imagen según el caso: su hora o, si no la trae, el día de su visita.
    visitas = {v.id: (dia_de(v.date), f"visits/{k}/date") for k, v in enumerate(f.m.visits)}
    tomada = {a.uri: (str(a.acquisition.time.date()), f"assets/{k}/acquisition/time")
              if a.acquisition.time else visitas.get(a.visit, ("", ""))
              for k, a in enumerate(f.m.assets)}
    tarde = [s for fecha, s in f.fechados.values() if antes(f.hoy, fecha)]
    for i, e in enumerate(f.ficha.entries if f.ficha else ()):
        nombre = CATALOG[e.field].es
        if e.observed and antes(f.hoy, e.observed.isoformat()):
            tarde.append(f.apunte(i, f"fecha «{nombre}» el {e.observed}", "observed"))
        if e.field not in _YA_PASO or e.value is None:
            continue
        dia, ruta = tomada.get(e.target.image or "", ("", ""))
        if e.field == "image_date" and dia:
            if antes(_el_siguiente(dia), str(e.value)):
                yield _hallada(["date-image"], [], [(
                    f.apunte(i, f"la imagen es del {e.value}"),
                    caso(f"la da por tomada el {dia}", ruta))])
        elif antes(f.hoy, str(e.value)):
            tarde.append(f.apunte(i, f"«{nombre}»: {e.value}"))
    if tarde:
        se_escribio = caso(f"se escribió el {escrito}", "created")
        yield _hallada(["date-future"], [], [(s, se_escribio) for s in tarde])

    previos = [*f.fechados.values(), *(
        (el, caso(f"tiene una visita del {el}", f"visits/{k}/date"))
        for k, v in enumerate(f.m.visits) if (el := dia_de(v.date)))]
    for i, e in f.entradas:
        if e.field == "birth_year" and (
                suyos := [s for fecha, s in previos if antes(fecha, str(e.value))]):
            yield _hallada(["date-birth"], [], [
                (f.apunte(i, f"nació en {e.value}"), s) for s in suyos])
