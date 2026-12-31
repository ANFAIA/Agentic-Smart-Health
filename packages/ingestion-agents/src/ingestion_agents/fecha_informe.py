"""¿De qué día es un informe?

Cada dato de un informe es un punto en la historia del paciente: con otra fecha, la historia se lee
en otro orden. Y un informe trae más fechas que la suya: la de nacimiento, la de una endodoncia de
hace años, la de la próxima cita. Por eso no vale la primera que salga. Vale la que lleva su
etiqueta, «Fecha del estudio: 11/03/2024»; y si ninguna la lleva, la de «En Madrid, a 11 de marzo de
2024», la del título o la de debajo del título, si no hay otra que la contradiga.

**Cuando no se sabe, no se adivina.** Los datos van sin fecha y la compuerta lo dice. La del fichero
no sirve: suele ser la del día en que alguien lo copió.

Cada palabra se cambia por una letra, la de lo que es, y las reglas se escriben con letras: «Fecha
del informe: 11/03/2024» es `Fai_D`. Lo que no se conoce es una `x`, y con una `x` en medio no se
adivina.
"""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from collections.abc import Iterator
from datetime import UTC, date, datetime
from typing import NamedTuple

_MESES = ("enero febrero marzo abril mayo junio julio agosto septiembre octubre noviembre"
          " diciembre").split()
_MES = "|".join(f"{m[:3]}(?:{m[3]}(?:{m[4:]})?)?" for m in _MESES)  # «sep», «sept» o «septiembre»
_DIA = (r"(?<![\d/.,-])(?:(?:19|20)\d\d(?P<s1>[-/.])\d\d?(?P=s1)\d\d?"
        r"|\d\d?(?P<s2>[-/.])\d\d?(?P=s2)(?:(?:19|20)\d\d|\d\d)"
        rf"|\d\d? (?:de )?(?:{_MES})\.? (?:del? )?"
        r"(?:19|20)\d\d)(?![\d/-]|\.\d)")
_SEMANA = r"(?:(?:lunes|martes|miercoles|jueves|viernes|sabado|domingo),? )?"
# A un PDF se le caen los dos puntos de la hora: «11 mar 2024, 10 35».
_HORA = (r"(?:[ ,-]{0,3}(?:T|a las |hora:? ?)?\d\d?(?::\d\d(?::\d\d)?|[^\w/-]\d\d(?=\W*$))Z?"
         r"(?: ?h(?:s|oras)?\b)?(?: ?[+-]\d\d'?:?\d\d'?)?)?")
_LETRAS = {
    "D": rf"{_SEMANA}(?P<dia>{_DIA}){_HORA}",
    "_": ":",
    # Las que no son la del informe: la de nacer, la de caducar, la de imprimirlo.
    "b": r"nac(?!ional)\w*|f[./]? ?n|d\.?o\.?b|birth|born",
    "n": r"caduc\w*|cad|venc\w*|valid\w*|vigencia|impres\w*|generad\w*|printed",
    "F": r"fecha|date|f(?=\. ?(?:de |del |de la )?(?:nac|inf|emi|est|exp|exa|adq|rea|con|vis))",
    # De qué puede ser la suya: de cuando se miró al paciente, de cuando se escribió o de la imagen.
    # «Fecha de prueba», sin el «la», es la de probar una corona.
    "e": r"exploracion(?: clinica)?|estudio|adquisicion|examen|(?:^|(?<=la ))prueba|analisis"
         r"|medicion|test|toma(?! de )|realizacion|evaluacion|valoracion|exam|examination|study"
         r"|scan|acquisition",
    "v": r"visita|consulta|visit",
    "i": r"informe|emision|redaccion|elaboracion|documento|report",
    "c": r"cbct|tac|tc|rx|opg|tomografia|radiografia|ortopantomografia|panoramica"
         r"|escane(?:r|o|ado)|odontograma|periodontograma",
    # Lo que las acompaña sin cambiar de qué hablan: palabras de enlace, y adjetivos.
    "a": r"y|de|del|la|el|los|en|con|of|the",
    "q": r"a|hora|hoy|actual|realizad[oa]|clinico|dental|oral|intraoral|3d|computarizada|periapical"
         r"|digital|(?:odonto|radio)logic[oa]|(?:radio|tomo)grafic[oa]|dd|mm|aaaa|yyyy",
    # Los campos de la cabecera, quién hace el informe y dónde, y la firma o el saludo de una carta.
    # Tras el motivo puede nombrarse un tratamiento sin que sea de ningún día.
    "p": r"paciente|nombre|apellidos?|edad|\d\d? anos(?=\W*$)|sexo|genero|mujer|hombre|varon|dni"
         r"|nif|id|identificacion|nacionalidad|profesion|domicilio|direccion|cp|poblacion|localidad"
         r"|provincia|movil|mutua|seguro|aseguradora|compania|datos personales"
         r"|datos del (?:paciente|estudio|informe)|historia(?: clinica)?|n?hc|n\.?o|num|numero"
         r"|codigo|ref|referencia|expediente|registro|dra?|doctora?|medic[oa]|dentista|profesional"
         r"|especialidad|colegiad[oa]|responsable|autora?|solicitante|remitente|procedencia|tipo de"
         r"|(?:realiz|inform|solicit|valor|elabor|redact)ad[oa] por|(?:remit|refer|atend)id[oa] por"
         r"|modalidad|equipo|confidencial|pag|pagina|patient|name|age|sex",
    "m": r"motivo|indicacion|asunto|zona|region",
    "s": r"clinica|centro|hospital|consultorio|gabinete|servicio de|\w+olog(?:o|a|ia)|\w+doncista"
         r"|tel|telefono|c(?=/)|calle|avda|avenida|plaza|paseo|rua|web|www|e-?mail|correo|cif",
    "f": r"fdo|firma|firmad[oa]|signed|(?<!fecha )estimad[oa]s?",
    "t": r"dientes?|piezas?|tooth|teeth|p ?h",  # y a partir de aquí, los datos
    # Otro día u otro papel, y lo que se le hace a un paciente en una fecha.
    "z": r"previ[oa]s?|anterior(?:es)?|ultim[oa]s?|proxim[oa]s?|siguientes?|otr[oa]|inicial"
         r"|antecedentes|historial|aporta\w*|adjunt\w*|trae|segun|compar\w*|previous|prior|last|next"
         r"|history",
    "o": r"tratam\w*|implant\w*|endodon\w*|exodon\w*|extrac\w*|cirug\w*|interven\w*|coloca\w*"
         r"|cita\w*|revision\w*|control\w*|primera?|plan|presupuest\w*|lote|alta|ingreso|entrega",
    "x": r"\w+",
}
_PALABRA = re.compile("|".join(
    f"(?P<{letra}>{p})" if letra in "D_" else rf"(?P<{letra}>\b(?:{p})\b)"
    for letra, p in _LETRAS.items()), re.IGNORECASE)
_CIUDAD = r"[A-Z][\w'-]*(?: (?:de|del|la|las|los|el|[A-Z][\w'-]*))*"
_NOMBRE = re.compile(r"\W*[A-Z][a-z]+(?:,? (?:de|del|la|las|los|y|[A-Z][a-z]+))*,? [A-Z][a-z]+\W*")
_LUGAR = re.compile(rf"\W*(?:A |(?:E[nN] )?{_CIUDAD},? [aA] |E[nN] {_CIUDAD},? )")
_LUGAR_Y_FIRMA = re.compile(rf"\W*{_CIUDAD}, ")  # «Vigo, 11 de marzo de 2024»
_INGLES = re.compile(r"\b(?:the|of|and|with|is|are|for|tooth|teeth|report|patient|date|exam"
                     r"|findings|bone|left|right|upper|lower)\b", re.IGNORECASE)
_CASTELLANO = re.compile(r"\b(?:el|la|los|las|de|del|y|en|con|por|se|sin|dientes?|piezas?|paciente"
                         r"|informe|fecha|hallazgos)\b", re.IGNORECASE)
_MES_DELANTE = re.compile(
    r"(?<![\d/.-])(?:0?\d|1[0-2])([/.-])(?:1[3-9]|[23]\d)\1(?:19|20)\d\d(?!\d)")
_APARTADO = re.compile(  # «1.», «a)», «2.1»
    r"(?m)^[^\w\n]*(?:(?:[a-zA-Z]?\d\d?(?:\.\d\d?)*|[a-z])[.)]|\d\d?\.\d\d?)\s")


def _llano(texto: str) -> str:
    """Sin tildes, sin el número de los apartados y sin lo que un PDF pega: «estudio11.03.2024»."""
    texto = "".join(c for c in unicodedata.normalize("NFKD", texto) if not unicodedata.combining(c))
    texto = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", re.sub(r"[–—]", "-", texto))
    texto = re.sub(_DIA, r" \g<0> ", texto, flags=re.IGNORECASE)
    return _APARTADO.sub("", re.sub(r"[^\S\n]+", " ", texto))


class _Renglon(NamedTuple):
    texto: str = ""
    letras: str = ""
    fechas: tuple[re.Match[str], ...] = ()

    def mancha(self) -> set[str]:
        """De qué otra cosa habla, si no lleva fecha: la que venga al lado puede ser de eso.

        No cuenta lo que va con el título o con el nombre de la clínica: «Informe de implantes».
        """
        return set() if self.fechas else set("bnoz") & set(
            re.sub("m.*|[eics][aqo]*", "", self.letras))

    def nombre(self) -> bool:
        return self.letras[:1] == "x" and _NOMBRE.fullmatch(self.texto) is not None

    def raro(self) -> bool:
        """Si no se entiende de qué habla. Un nombre con apellidos sí se entiende."""
        return self.letras[:1] == "x" and not (self.fechas or self.nombre())


def _renglones(texto: str) -> list[_Renglon]:
    """Los que dicen algo, con uno vacío por encima y dos por debajo."""
    r = [_Renglon()]
    for renglon in _llano(texto).splitlines():
        if re.search(r"\w", renglon):
            palabras = list(_PALABRA.finditer(renglon))
            r.append(_Renglon(renglon, "".join(m.lastgroup or "" for m in palabras),
                              tuple(m for m in palabras if m.lastgroup == "D")))
    return [*r, _Renglon(), _Renglon()]


def _con_etiqueta(antes: str, despues: str) -> str | None:
    """De qué dice la etiqueta que es la fecha, o `None` si no se entiende o es de otra cosa."""
    resto, _, detras = antes.rpartition("F")
    campos = resto.rstrip("evicaq")
    delante = resto[len(campos):]  # «Report date», y también «INFORME DE CBCT  Fecha»
    if (delante[:1] in ("a", "q") or not re.fullmatch("[evicaqf]*_?[aq]*", detras)
            or not re.fullmatch("(?:[peicsvf][^Fbnozm]*)?(?:m[^Fbn]*)?", campos)
            or not re.match("[evicaq]*(?:$|[pmstf]|[Fbn][^D]*_D)", despues)):
        return None
    de = set(delante + detras)
    return ("informe" if "i" in de else "estudio" if de & {"e", "v"} else
            "imagen" if "c" in de else "fecha")


def _sin_etiqueta(yo: _Renglon, antes: str, despues: str, arriba: _Renglon, abajo: _Renglon,
                  empieza: bool) -> str | None:
    """«lugar», la de «En Madrid, a…» y la de la firma. «titulo», la del título, la que va sola
    debajo de él y la de la fila de un dato.
    """
    delante = yo.texto[:yo.fechas[0].start()]
    acaba = despues[:1] in ("", *"fps")
    firmada = "f" in (despues[:1] or arriba.letras[:1] + abajo.letras[:1])
    sola = not antes + despues and not abajo.mancha() and not abajo.raro()
    if not re.search("[^aqsx]", antes) and (
            _LUGAR.fullmatch(delante) or firmada and _LUGAR_Y_FIRMA.fullmatch(delante)):
        return "lugar" if acaba else None
    if sola and arriba.letras[:1] == "f":
        return "lugar"
    debajo = arriba.letras[:1] in ("", *"eics")
    if re.fullmatch("[eic][eicaqt]*_?[aq]*", antes):
        vale = acaba and delante.strip()[:1].isupper() and (debajo or "i" in antes)
    else:
        vale = debajo and (sola or not antes and re.match("_?t[^oz]*$", despues) is not None)
    return "titulo" if vale and empieza else None


def _dias(dia: str, en_dos: bool, con_etiqueta: bool) -> set[date | None]:
    """Los días que puede ser: dos si no se sabe cuál es el mes, y `None` si no existe.

    Sin etiqueta no vale cualquiera: «14/15/16» también son tres piezas, y una de antes del 2000 es
    la de nacer.
    """
    trozos = [t for t in re.findall(r"\w+", dia.lower()) if t not in ("de", "del")]
    a, b, c = (int(t) if t.isdigit() else [m[:3] for m in _MESES].index(t[:3]) + 1 for t in trozos)
    hoy = date.today()
    corto = len(trozos[2]) == 2 and len(trozos[0]) < 4
    if corto:
        c += 2000 if 2000 + c <= hoy.year else 1900
    try:
        d = date(a, b, c) if len(trozos[0]) == 4 else date(c, b, a)
    except ValueError:  # 31 de febrero, o un mes 25: aquí el día va delante
        d = None
    if d is None or d > hoy:
        return {None} if con_etiqueta else set()
    if not con_etiqueta and (corto or d.year < 2000):
        return set()
    return {d, date(c, a, b)} if en_dos and trozos[1].isdigit() and a <= 12 else {d}


def _fechas(texto: str) -> Iterator[tuple[str, set[date | None]]]:
    """Las que pueden ser la suya, con lo que se sabe de cada una y los días que puede ser."""
    r = _renglones(texto)
    # En inglés no se sabe si va delante el mes; ni en un informe que en otra fecha lo pone delante.
    en_duda = (len(_INGLES.findall(texto)) > len(_CASTELLANO.findall(texto))
               or _MES_DELANTE.search(texto) is not None)
    # Las etiquetas sin fecha en su renglón. La suya puede estar en el de debajo; si no, puede ser
    # cualquiera de las que van sueltas.
    rotulos = [n for n, x in enumerate(r)
               if re.match("[^xD]*[Fbn][^D]*$|[^D]*[Fbn][^D]*_$", x.letras)]
    debajo = {n + 1 for n in rotulos if r[n + 1].letras == "D" and r[n + 2].letras[:1] != "D"
              and n - 1 not in rotulos}
    por_rellenar = [n for n in rotulos if n + 1 not in debajo]
    visto: set[str] = set()
    manchas: set[str] = set()
    sueltas: set[date | None] = set()
    nombre = False  # tras el de alguien, una sola en su renglón puede ser la de nacer
    for n, yo in enumerate(r):
        partes = yo.letras.split("D")
        en_dos = en_duda or bool(re.search(r"(?i)\bdate\b", f"{r[n - 1].texto} {yo.texto}"))
        for k, m in enumerate(yo.fechas):
            antes, despues = partes[k], partes[k + 1] + ("D" if k + 1 < len(yo.fechas) else "")
            arriba, abajo = r[n - 1], r[n + 1]
            if n in debajo and (not por_rellenar or por_rellenar[0] > n):
                antes, arriba = arriba.letras, r[n - 2]
            if arriba.letras[-1:] == "a":  # la frase viene del renglón de encima
                antes = "?" + antes
            que: str | None
            if "F" in antes:
                que = _con_etiqueta(antes, despues)
                cerca = arriba.mancha() | abajo.mancha() & set("oz")
                if abajo.raro() and (yo.letras == "D" or "t" in visto):
                    cerca.add("x")
                # «Fecha» a secas no dice de qué es: tiene que decirlo lo que tiene alrededor.
                estorba = (manchas | cerca if que == "fecha" else
                           {"z"} & (arriba.mancha() if que == "informe" else manchas))
                firma = antes + (despues[:1] or arriba.letras[:1] + abajo.letras[:1])
                if estorba and "f" not in firma:
                    que = "otra fecha" if que == "fecha" and not cerca else None
                elif que == "estudio" and "t" in visto:  # puede ser el de otro día, que se cita
                    que = "otro estudio"
            else:
                que = None if k else _sin_etiqueta(
                    yo, antes, despues, arriba, abajo,
                    empieza=not (manchas or visto & set("pmtFbnD") or nombre and yo.letras == "D"))
                if que is None and not re.search("[bnoz]", yo.letras):
                    que = "dudosa"
                if yo.letras == "D" and not (arriba.mancha() | abajo.mancha()) & set("oz"):
                    sueltas |= _dias(m["dia"], en_dos, True)
            if que is not None:
                yield que, _dias(m["dia"], en_dos, que not in ("lugar", "titulo", "dudosa"))
        if yo.raro() and visto & set("eicpmtFbnD"):  # antes del título va el membrete
            manchas.add("x")
        nombre = yo.nombre() or nombre and yo.letras[:1] not in ("e", "i", "c")
        visto |= set(re.sub("(?<=m).*", "", yo.letras))
        manchas |= yo.mancha() & set("oz")
    # Las etiquetas por un lado y las fechas por otro, como en la tabla de una cabecera. Si solo son
    # la de nacer y la suya, y hay dos días, el de nacer es el primero.
    suyas = [n for n in por_rellenar if re.fullmatch("[evicaq]*F[evicaq]*_?", r[n].letras)]
    dos = sorted(d for d in sueltas if d)
    if 0 < len(suyas) < len(por_rellenar) and len(dos) == len(sueltas) == 2 and all(
            "b" in r[n].letras for n in por_rellenar if n not in suyas):
        yield "aparte", {dos[1]}


def report_date(text: str) -> datetime | None:
    """El día del informe, o `None` si no lo dice, o si dice varios y no se sabe cuál es.

    Si trae la del estudio y la del informe, vale la del estudio: es de cuando son los datos. Pero
    la de un CBCT, o la de un estudio que se nombra más abajo, solo si no hay otra.
    """
    de: defaultdict[str, set[date | None]] = defaultdict(set)
    for que, dias in _fechas(text):
        de[que] |= dias
    estudio = de["estudio"] and de["estudio"] | de["otro estudio"]
    suyos = next(filter(None, (
        # Con dos estudios dentro, la del informe es una sola.
        estudio if len(estudio) == 1 or not de["informe"] else de["informe"],
        de["fecha"] and de["fecha"] | de["otra fecha"] | de["lugar"] | de["otro estudio"],
        de["aparte"],
        de["lugar"] and de["lugar"] | de["titulo"],
        de["titulo"] and de["titulo"] | de["dudosa"] | de["otro estudio"],
        (de["imagen"] or de["otro estudio"]) and
        de["imagen"] | de["otro estudio"] | de["dudosa"])), set())
    dia = suyos.pop() if len(suyos) == 1 else None
    return datetime.combine(dia, datetime.min.time(), UTC) if dia else None
