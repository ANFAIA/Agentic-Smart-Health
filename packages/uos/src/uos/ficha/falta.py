"""¿Falta algo? Qué bloquea y qué avisa antes de enviar un caso.

⚠️ **No es validez.** Un caso con huecos es un `.uos` válido; esto dice si está completo para
quien lo va a recibir. Encuentra huecos, no errores: lo que está escrito puede estar mal.

- Solo bloquea un campo en blanco. «No lo tiene» vale; «no se sabe» y «no se preguntó» dejan
  salir el caso con un aviso.
- En el laboratorio no: sin el dato no se puede fabricar, así que ahí también bloquean.
- Un caso urgente no se bloquea ni en tratamiento ni en segunda opinión.
- Lo que depende de una pregunta que nadie ha contestado queda «sin comprobar», y también se dice.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from datetime import date

from core_schemas import AuthorRole, EntryStatus, RecordEntry, RecordTarget

from uos.ficha import Notice, Record, dice, free_text
from uos.ficha.catalogo import CATALOG, LEVELS, RULES, Campo, Condicion, Regla, cita
from uos.manifiesto import Asset, AssetKind, PurposeOfUse

CASO = RecordTarget()
_URGENTE = ("urgent", "asap", "stat")
_SIN_BLOQUEO_SI_URGE = (PurposeOfUse.TRATAMIENTO, PurposeOfUse.SEGUNDA_OPINION)
_GRAVEDAD = ("block", "warn", "remind", "unchecked")

ARCO = {"upper": ("18 17 16 15 14 13 12 11 21 22 23 24 25 26 27 28").split(),
        "lower": ("48 47 46 45 44 43 42 41 31 32 33 34 35 36 37 38").split()}
_PUNTOS = ("MB", "B", "DB", "ML", "L", "DL")

# ── Cómo se dice en español ────────────────────────────────────────────────────────────
_HECHOS = {"@scan": "Si el caso lleva escaneo o CBCT", "@cbct": "Si el caso lleva un CBCT"}
_POR_QUE = {"unknown": "no se sabe", "not_asked": "no se preguntó", "outdated": "es antiguo"}
_SITIOS = {
    "arch": {"upper": "arriba", "lower": "abajo"},
    "sextant": {
        "upper_right": "arriba a la derecha", "upper_front": "arriba delante",
        "upper_left": "arriba a la izquierda", "lower_left": "abajo a la izquierda",
        "lower_front": "abajo delante", "lower_right": "abajo a la derecha"},
}
_NUMERADOS = {"order": "encargo", "lesion": "lesión", "image": "imagen", "item": "n.º"}


@dataclass(frozen=True)
class Falta:
    """Una cosa que falta, o que no se ha podido comprobar (`unchecked`)."""

    action: str
    fields: str                         # el campo; `a|b` si basta con uno
    state: str                          # blank, unknown, not_asked, outdated, unusual, unchecked
    rule: Regla
    targets: tuple[RecordTarget, ...] = ()
    # Los valores que faltan. De un atributo, los campos que no lo llevan. De algo sin
    # comprobar, los campos que dependen de él.
    values: tuple[str, ...] = ()

    def __str__(self) -> str:
        """En una línea: qué falta, dónde y, si algo consta, por qué no basta."""
        if not self.fields:
            return self.rule.es
        if self.action == "unchecked":
            if self.fields in _HECHOS or _primero(self.fields).type == "manifest":
                return f"{_nombra(self.fields)}: se sabe al hacer el `.uos`"
            return (f"{_nombra(self.fields)}: no consta, y de eso depende si hace falta: "
                    + "; ".join(_nombra(v) for v in self.values))
        sitios = [s for s in map(_sitio, self.targets) if s]
        detalle = [
            ", ".join(_valor(self.fields, v) for v in self.values),
            ", ".join(sitios[:6]) + (f" y {len(sitios) - 6} más" if len(sitios) > 6 else ""),
            _POR_QUE.get(self.state, ""),
        ]
        return f"{_nombra(self.fields)} (`{self.fields}`): {' · '.join(filter(None, detalle))}"\
            .removesuffix(": ")


def _primero(campos: str) -> Campo:
    """De `a|b`, la fila de `a`: las dos son de la misma clase."""
    return CATALOG[campos.split("|")[0]]


def _nombra(campos: str) -> str:
    return _HECHOS.get(campos) or " / ".join(CATALOG[n].es for n in campos.split("|"))


def _valor(campos: str, valores: str) -> str:
    """Una opción de la lista cerrada; o, si falta un atributo, el campo que no lo lleva."""
    campo = _primero(campos)
    if campo.type == "attribute":
        return CATALOG[valores].es
    opciones = [campo.options[v] for v in valores.split("|")]
    return " / ".join(opciones[:3] + ["…"] * (len(opciones) > 3))


def _sitio(t: RecordTarget) -> str:
    """`16 MB`, `arriba delante`, `encargo 1` o `16 (encargo 1)`."""
    boca, numerados = [], []
    for clave, valor in t.model_dump(exclude_defaults=True).items():
        texto = _SITIOS.get(clave, {}).get(str(valor), str(valor))
        if clave in _NUMERADOS:
            corto = texto[:19] + "…" if texto.startswith("sha256:") else texto
            numerados.append(f"{_NUMERADOS[clave]} {corto}")
        else:
            boca.append("de más" if clave == "supernumerary" else texto)
    if boca and numerados:
        return f"{' '.join(boca)} ({', '.join(numerados)})"
    return " ".join(boca) or ", ".join(numerados)


def _sextante(fdi: str) -> str:
    cuadrante = (int(fdi[0]) - 1) % 4 + 1
    if int(fdi[1]) <= 3:
        return "upper_front" if cuadrante <= 2 else "lower_front"
    return ("upper_right", "upper_left", "lower_left", "lower_right")[cuadrante - 1]


_SEXTANTES = tuple(dict.fromkeys(_sextante(p) for p in ARCO["upper"] + ARCO["lower"][::-1]))


def _claves(t: RecordTarget) -> dict[str, object]:
    """El sitio con todo lo que implica: la 16 es de arriba y de su sextante.

    Sin el número de `item`: ese no dice dónde, dice cuál (`_numero`).
    """
    d = t.model_dump(exclude_defaults=True, exclude={"item"})
    if t.tooth:
        d["sextant"] = _sextante(t.tooth)
        if d.pop("supernumerary", False):
            d["tooth"] = f"{t.tooth}+"  # el diente de más no es su vecino
    if "sextant" in d:
        d["arch"] = str(d["sextant"]).split("_")[0]
    return d


def _casan(a: Mapping[str, object], b: Mapping[str, object]) -> bool:
    """Si lo dicho de `a` habla de `b`: uno contiene al otro y no se contradicen."""
    comunes = a.keys() & b.keys()
    return all(a[k] == b[k] for k in comunes) and len(comunes) == min(len(a), len(b))


def _numero(e: RecordEntry) -> int | None:
    """Cuál es, de un campo que se repite: la que no lleva número es la primera."""
    return (e.target.item or 1) if CATALOG[e.field].repeat else None


def _une(a: RecordTarget, b: RecordTarget) -> RecordTarget:
    return RecordTarget(**{**a.model_dump(exclude_defaults=True),
                           **b.model_dump(exclude_defaults=True)})


def _recorta(campos: str, t: RecordTarget) -> RecordTarget:
    """El sitio, solo con lo que esos campos distinguen."""
    filas = [CATALOG[n] for n in campos.split("|")]
    claves = {k for c in filas for n in c.levels for k in LEVELS.get(n, ())}
    if "tooth" in claves:
        claves |= {"arch", "sextant"}
    if any(c.repeat for c in filas):
        claves.add("item")
    return RecordTarget(**t.model_dump(include=claves, exclude_defaults=True))


class _Caso:
    def __init__(self, record: Record, hechos: Mapping[str, bool], hoy: date) -> None:
        # Lo personal no se envía, así que para quien recibe el caso no está.
        self.entradas = [(e, _claves(e.target)) for e in record.entries if not e.personal]
        self.hechos, self.hoy = hechos, hoy

    def de(self, campos: str, sitio: RecordTarget = CASO) -> list[RecordEntry]:
        """Las entradas de `campos` que dicen algo de `sitio`. El resultado del primer
        tratamiento no lo es del segundo."""
        nombres, claves = campos.split("|"), _claves(sitio)
        return [e for e, suyas in self.entradas if e.field in nombres and _casan(suyas, claves)
                and (sitio.item is None or _numero(e) in (None, sitio.item))]

    def valores(self, campos: str, sitio: RecordTarget = CASO) -> list[str]:
        return [str(v) for e in self.de(campos, sitio) if e.status is EntryStatus.KNOWN
                for v in (e.value if isinstance(e.value, list) else [e.value])]

    # ── Cuándo y dónde se aplica una regla ─────────────────────────────────────────────
    def donde(self, r: Regla) -> tuple[list[RecordTarget], list[str]]:
        """Los sitios donde se aplica, y los campos que faltan para saberlo."""
        de_encargo = any("order" in CATALOG[n].levels for f in r.fields for n in f.split("|"))
        encargos = sorted({e.target.order for e, _ in self.entradas if e.target.order})
        sitios = [RecordTarget(order=n) for n in encargos] if de_encargo and encargos else [CASO]
        pendientes: list[str] = []
        for c in (c for c in r.when if c.op != "!="):
            siguientes = []
            for s in sitios:
                cumple = self.cumple(c, s)
                if cumple is None:
                    pendientes.append("birth_year" if c.field == "age" else c.field)
                siguientes += cumple or []
            sitios = siguientes
        sitios = [t for s in sitios for t in self.cada(r.each, s)]
        # Lo que excluye se mira en cada sitio: el póntico se quita de un puente pieza a pieza.
        for c in (c for c in r.when if c.op == "!="):
            sitios = [s for s in sitios if self.cumple(c, s)]
        return sitios, pendientes

    def cumple(self, c: Condicion, sitio: RecordTarget) -> list[RecordTarget] | None:
        """Los sitios donde se da la condición; `None` si no se puede saber."""
        if c.field.startswith("@"):
            hecho = self.hechos.get(c.field)
            return None if hecho is None else [sitio] if hecho else []
        if c.field == "age":
            nacido = self.valores("birth_year")
            if not nacido:
                return None
            # Con solo el año, la edad baila uno: en la duda, la condición se da.
            edad, limite = self.hoy.year - int(nacido[0]), int(c.values[0])
            return [sitio] if (edad <= limite if c.op == "<" else edad >= limite) else []
        if c.field == "work_arch":  # si no constan las piezas, ya se piden por su lado
            suyas = {_sextante(p).split("_")[0] for p in self.valores("work_teeth", sitio)}
            for v in self.valores("splint_arch", sitio):
                suyas |= {"upper", "lower"} if v == "both" else {v}
            return [sitio] if suyas & set(c.values) else []
        entradas = self.de(c.field, sitio)
        casan = [e for e in entradas if any(dice(e, v) for v in c.values or (None,))]
        if c.op == "!=":
            return [] if casan else [sitio]
        if casan:
            return [_une(sitio, e.target.model_copy(update={"item": _numero(e)})) for e in casan]
        sin_saber = (EntryStatus.UNKNOWN, EntryStatus.NOT_ASKED)
        return None if all(e.status in sin_saber for e in entradas) else []

    def cada(self, each: tuple[str, ...], s: RecordTarget) -> list[RecordTarget]:
        """La regla se repite por pieza, por punto o por imagen."""
        def en(piezas: Iterable[str]) -> list[RecordTarget]:
            return [_une(s, RecordTarget(tooth=p)) for p in piezas if s.tooth in (None, p)]

        match each:
            case ("tooth",):
                return en(self.valores("work_teeth", s)) or [s]
            case ("position",):
                dichas = {str(suyas.get("tooth")): e for e, suyas in self.entradas
                          if e.field == "tooth_status"}
                return en(q for p in ARCO["upper"] + ARCO["lower"]
                          if (q := _por_cual(p, dichas)))
            case ("sextant",):
                return [RecordTarget.model_validate({"sextant": x}) for x in _SEXTANTES]
            case ("site",):
                presentes = [e.target.tooth for e in self.de("tooth_status", s)
                             if any(dice(e, v) for v in ("present", "partially_erupted",
                                                         "implant"))]
                return [RecordTarget.model_validate({"tooth": p, "site": x})
                        for p in presentes for x in _PUNTOS] or [s]
            case ("image",):
                nombres = {e.target.image for e, _ in self.entradas if e.target.image}
                return [RecordTarget(image=n) for n in sorted(nombres)]
            case ("lesion",):
                numeros = {e.target.lesion for e, _ in self.entradas if e.target.lesion}
                return [RecordTarget(lesion=n) for n in sorted(numeros)] or [s]
            case ("concern_site",):
                return [_une(s, RecordTarget.model_validate({"tooth": p, "site": x}))
                        for p in self.valores("concern_teeth") for x in _PUNTOS] or [s]
            case ("neighbor",):
                return en(dict.fromkeys(
                    v for p in self.valores("concern_teeth") for v in _con_vecinas(p)
                    if v == p or not self.sin_diente(v))) or [s]
            case ():
                return [s]
        return en(each)

    def sin_diente(self, fdi: str) -> bool:
        """Si consta que ahí no hay un diente al que hacerle las pruebas."""
        return any(dice(e, v) for e in self.de("tooth_status", RecordTarget(tooth=fdi))
                   for v in ("missing", "implant", "unerupted", "impacted"))

    # ── Qué hay en un sitio ────────────────────────────────────────────────────────────
    def estado(self, campos: str, sitio: RecordTarget,
               needs: tuple[str, ...]) -> tuple[str, tuple[str, ...]]:
        """`("", ())` si consta. Si no, por qué no y qué valores faltan."""
        if _primero(campos).type == "manifest":
            hecho = self.hechos.get(campos)
            return ("unchecked" if hecho is None else "" if hecho else "blank"), ()
        entradas = self.de(campos, sitio)
        estados = {e.status for e in entradas}
        tiene = set(self.valores(campos, sitio))
        # De `a|b`, los valores que hacen falta son de `a`. Con `b` también vale: el motivo por
        # el que no hay imágenes contesta por la radiografía que se pide.
        otros = campos.partition("|")[2]
        faltan = () if otros and self.valores(otros, sitio) else tuple(
            n for n in needs if not tiene & set(n.split("|")))
        if not faltan and estados & {EntryStatus.KNOWN, EntryStatus.ABSENT}:
            return "", ()
        for s in (EntryStatus.UNKNOWN, EntryStatus.NOT_ASKED):
            if s in estados:
                return s.value, faltan
        return "blank", faltan

    def caducada(self, r: Regla, e: RecordEntry) -> bool:
        """Lo que consta y es demasiado viejo: por el tiempo, o por un tratamiento posterior."""
        if " " in r.stale:
            cuantos, unidad = r.stale.split()
            dias = int(cuantos) * {"days": 1, "months": 30.44}[unidad]
            return e.observed is not None and (self.hoy - e.observed).days > dias
        dia = str(e.value)
        # Una imagen que no dice qué piezas enseña se compara con todos los tratamientos.
        sitios = [RecordTarget(tooth=p) for p in self.valores("image_teeth", e.target)] or [CASO]
        hechos = [f for s in sitios for f in self.valores(r.stale, s)]
        return e.status is EntryStatus.KNOWN and any(
            dia[:n] < f[:n] for f in hechos for n in [min(len(dia), len(f))])

    def sin_marca(self, atributo: str) -> list[RecordEntry]:
        """Las entradas a las que les falta un atributo: la fecha, el autor o la revisión."""
        def falta(e: RecordEntry) -> bool:
            if atributo == "reviewed":
                return free_text(e) and not e.reviewed
            if atributo == "observed" and (
                    e.author is AuthorRole.SOFTWARE or e.target.image
                    or e.status is EntryStatus.NOT_ASKED):
                return False  # el programa no la sabe, una imagen lleva la suya, o no la hay
            return getattr(e, atributo) is None

        return [e for e, _ in self.entradas if falta(e)]


def de_leche(fdi: str) -> str:
    """La pieza de leche que ocupa el sitio de una definitiva; `-` si no hay."""
    return f"{int(fdi[0]) + 4}{fdi[1]}" if fdi[1] <= "5" else "-"


def _por_cual(fdi: str, dichas: Mapping[str, RecordEntry]) -> str | None:
    """Por qué pieza preguntar en el sitio de `fdi`; `None` si ya consta la que lo ocupa.

    ⚠️ La de leche solo contesta por la definitiva si consta que está. Decir de ella que nadie la
    miró no dice qué hay en el sitio, y si se cayó falta saber si salió la otra.
    """
    leche = dichas.get(de_leche(fdi))
    if fdi in dichas or leche is None or dice(leche, "missing"):
        return fdi
    return None if leche.status is EntryStatus.KNOWN else leche.target.tooth


def _con_vecinas(fdi: str) -> list[str]:
    arco = next((a for a in ARCO.values() if fdi in a), [fdi])
    i = arco.index(fdi)
    return arco[max(0, i - 1):i + 2]


def urgent(record: Record, purpose: PurposeOfUse | None) -> bool:
    """Si urge y es para tratar u opinar: entonces nada lo bloquea."""
    return purpose in _SIN_BLOQUEO_SI_URGE and any(
        e.field == "priority" and e.value in _URGENTE and not e.personal for e in record.entries)


def missing(
    record: Record, purpose: PurposeOfUse, facts: Mapping[str, bool] | None = None,
    today: date | None = None,
) -> list[Falta]:
    """Lo que falta para enviar el caso a `purpose`, lo más grave primero.

    `facts` es lo que ya se sabe por el contenedor (`uos.ficha.falta.facts`). Sin él, lo que
    dependa de eso sale como `unchecked`.
    """
    caso = _Caso(record, facts or {}, today or date.today())
    urge = urgent(record, purpose)
    laboratorio = purpose is PurposeOfUse.FABRICACION
    vistas: dict[tuple[str, RecordTarget, tuple[str, ...]], Falta] = {}
    sin_comprobar: dict[str, Falta] = {}

    def pendiente(r: Regla, de: str) -> None:
        nuevos = tuple(n for f in r.fields for n in f.split("|"))
        if previa := sin_comprobar.get(de):
            nuevos = previa.values + nuevos
            r = replace(r, source=tuple(dict.fromkeys(previa.rule.source + r.source)))
        sin_comprobar[de] = Falta("unchecked", de, "unchecked", r,
                                  values=tuple(dict.fromkeys(nuevos)))

    def apunta(r: Regla, campos: str, sitio: RecordTarget, estado: str,
               valores: tuple[str, ...] = ()) -> None:
        accion = r.action
        if accion == "block" and (
                urge or (estado in ("unknown", "not_asked") and not laboratorio)):
            accion = "warn"
        clave = (campos or r.es, sitio, valores)
        vieja = vistas.get(clave)
        if vieja is None or _GRAVEDAD.index(accion) < _GRAVEDAD.index(vieja.action):
            vistas[clave] = Falta(accion, campos, estado, r, (sitio,), valores)

    for r in RULES:
        if purpose not in r.purposes:
            continue
        sitios, pendientes = caso.donde(r)
        for campo in pendientes:
            pendiente(r, campo)
        if not r.fields and sitios:
            apunta(r, "", CASO, "unusual")
        for campos in r.fields:
            if _primero(campos).type == "attribute":
                sin = tuple(dict.fromkeys(e.field for e in caso.sin_marca(campos)))
                if sin:
                    apunta(r, campos, CASO, "blank", sin)
                continue
            for sitio in dict.fromkeys(_recorta(campos, s) for s in sitios):
                if r.stale:
                    for e in caso.de(campos, sitio):
                        if caso.caducada(r, e):
                            apunta(r, campos, e.target, "outdated")
                    continue
                estado, valores = caso.estado(campos, sitio, r.needs)
                if estado == "unchecked":
                    pendiente(r, campos)
                elif estado:
                    apunta(r, campos, sitio, estado, valores)

    juntas: dict[tuple[object, ...], Falta] = {}
    for f in vistas.values():
        clave = (f.action, f.fields, f.state, f.values, id(f.rule))
        previa = juntas.get(clave)
        juntas[clave] = f if previa is None else replace(
            previa, targets=previa.targets + f.targets)
    dichas = [f for f in juntas.values() if not any(_incluye(g, f) for g in juntas.values())]
    return sorted([*dichas, *sin_comprobar.values()], key=lambda f: _GRAVEDAD.index(f.action))


def _incluye(g: Falta, f: Falta) -> bool:
    """Si `g` ya pide lo de `f` y algo más: quien adjunta las dos arcadas adjunta la de arriba."""
    suyos = set(g.values)
    return ((f.fields, f.action) == (g.fields, g.action) and set(f.targets) <= set(g.targets)
            and bool(f.values) and not suyos <= set(f.values)
            and all({v, *v.split("|")} & suyos for v in f.values))


def notices(faltas: Iterable[Falta]) -> list[Notice]:
    """Lo que falta y lo que no se ha podido comprobar, en la forma en que viaja.

    ⚠️ Lo que bloquea también viaja, y marcado: el `.uos` se escribe igual, porque es el registro
    de la clínica, y quien lo reciba tiene que leer que no estaba para enviar.
    """
    return [
        Notice.model_validate({
            "action": "block" if f.action == "block" else "warn",
            "fields": f.fields.split("|") if f.fields else [], "state": f.state,
            "targets": [t for t in f.targets if t != CASO], "values": f.values,
            "note": f.rule.en or None,
            "source": list(dict.fromkeys(cita(s)[1] for s in f.rule.source)),
        })
        for f in faltas if f.action != "remind"
    ]


def facts(
    assets: Iterable[Asset], read: Callable[[str], str | bytes], *, declared: bool,
    consent: Iterable[PurposeOfUse], purpose: PurposeOfUse,
) -> dict[str, bool]:
    """Lo que el contenedor ya dice y ninguna entrada tiene que repetir.

    `declared` es si el manifiesto dice qué pasa con la cara del paciente: o se declara
    `identified`, o declara que se limpió.
    """
    assets = list(assets)
    volumenes = [a for a in assets if a.kind is AssetKind.VOLUME]
    sidecars = {a.id: json.loads(read(a.sidecar_uri)) for a in assets if a.sidecar_uri
                and a.kind in (AssetKind.VOLUME, AssetKind.MESH_GS_SCENE)}
    medido = any(s.get("measured") for s in sidecars.values())
    dentro = medido or any(not a.external for a in volumenes)
    return {
        "@scan": any(a.kind in (AssetKind.VOLUME, AssetKind.MESH_GS_SCENE) for a in assets),
        "@cbct": medido or bool(volumenes),
        "patient_code": True,  # `subject.pseudonym` es obligatorio
        "consent_scope": purpose in consent,
        "recognizable_person": declared or not dentro,
        "cbct_model": any(a.acquisition and a.acquisition.device.model for a in volumenes),
        "cbct_voxel": any(sidecars.get(a.id, {}).get("spacing_mm") for a in volumenes),
    }
