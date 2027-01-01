"""¿De qué día es un informe?

Cada dato de un informe es un punto en la historia del paciente: con otra fecha, la historia se lee
en otro orden. Y un informe trae más fechas que la suya: la de nacimiento, la de una endodoncia de
hace años, la de la próxima cita. Por eso no vale la primera que salga. Vale la que lleva su
etiqueta, «Fecha del estudio: 11/03/2024»; y si ninguna la lleva, la de «En Madrid, a 11 de marzo de
2024», la del título o la de debajo del título, si no hay otra que la contradiga.

**Cuando no se sabe, no se adivina.** Los datos van sin fecha y la compuerta lo dice. La del fichero
no sirve: suele ser la del día en que alguien lo copió. Y si la suya está y no se entiende, no vale
otra en su lugar.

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
from itertools import pairwise
from typing import NamedTuple

_MESES = [m.split() for m in (  # y en gallego, catalán y portugués
    "enero xaneiro gener janeiro", "febrero febreiro febrer fevereiro", "marzo marco", "abril",
    "mayo maio maig", "junio xuno juny junho", "julio xullo juliol julho", "agosto agost",
    "septiembre setiembre setembro setembre", "octubre outubro", "noviembre novembro novembre",
    "diciembre decembro desembre dezembro")]
_MES = "|".join(f"{m[:3]}(?:{m[3]}(?:{m[4:]})?)?" for ms in _MESES for m in ms)  # «sep» o «sept»
_DIA = (r"(?<![\d/.,-])(?:(?:19|20)\d\d(?P<s1>[-/.])\d\d?(?P=s1)\d\d?"
        r"|\d\d?(?P<s2>[-/.]| [-/.] )\d\d?(?P=s2)(?:(?:19|20)\d\d|\d\d)"
        rf"|\d\d?(?P<s3>[-/])(?:{_MES})(?P=s3)(?:(?:19|20)\d\d|\d\d)"
        rf"|\d\d? (?:de |d['’])?(?:{_MES})\.? (?:del? )?"
        r"(?:19|20)\d\d)(?![\d/-]|\.\d)")
_SEMANA = r"(?:(?:lunes|martes|miercoles|jueves|viernes|sabado|domingo),? )?"
# A un PDF se le caen los dos puntos de la hora: «11 mar 2024, 10 35».
_HORA = (r"(?:[ ,-]{0,3}(?:T|a las |hora:? ?)?\d\d?(?::\d\d(?::\d\d)?|[^\w/-]\d\d(?=\W*$))Z?"
         r"(?: ?h(?:s|oras)?\b)?(?: ?[+-]\d\d'?:?\d\d'?)?)?")
_TRATAR = (r"tratam\w*|implant\w*|endodon\w*|exodon\w*|extrac\w*|cirug\w*|interven\w*"
           r"|coloca\w*")
# Lo que va entre el título y la fecha y no es de otro día ni un tratamiento: qué papel es y para
# quién.
_PAPEL = (
    r"caso|ejemplo|datos (?:de ejemplo|simulados|inventados|ficticios)|titulo(?= ?:)|hoja|borrador"
    r"|copia|duplicado|original|urgente|version (?:definitiva|final)"
    r"|(?:solo )?(?:para )?uso (?:interno|clinico|profesional)|cc(?= ?:)|a la atencion|atn"
    r"|(?:para|enviad[oa] (?:por|a)) ?:? ?(?:el |la )?(?:dra?|doctora?)|para el paciente(?=\W*$)"
    r"|(?:solicitud|peticion|episodio|orden|factura)(?=\W*\d)|(?:peso|talla|tutora?)(?= ?:)"
    r"|(?:alergias?|medicacion|embarazo|fumadora?) ?: ?(?:no|sin|ninguna)")
# Cómo se hizo la imagen. Solo lo que no puede ser otra cosa: ni «Exposición del canino», ni
# «Técnica: colgajo», ni «Modelo: BLX», que es un implante. `_llano` separa «kV» y «mGy».
_IMAGEN = (
    r"campo(?= ?:| de vision)|fov|voxel|tamano (?:de|del) (?:voxel|campo|corte)|cortes? de \d"
    r"|espesor de corte|k ?vp?|m ?a(?= ?:| ?\d)|(?:con|sin) contraste|boca (?:cerrada|abierta)"
    r"|volumen completo|calidad(?= ?:| (?:de|del) )|artefactos?|limitaciones|software(?= ?:)"
    r"|(?:tecnica|protocolo|parametros|exposicion|resolucion|dosis)(?=.{0,80}(?:\d ?(?:s|mm)\b"
    r"|grafi[ac]|\b(?:cbct|tc|tac|haz|voxel|fov|k ?vp?|m ?gy|adquisicion)\b))")
# Y qué se ve en ella, si el renglón no dice nada más.
_ARCADA = (
    r"(?:(?:ambas )?arcadas?|(?:bi|hemi)?maxilar|(?:hemi)?mandibula|senos maxilares|atm|sector)"
    r"(?:[ ,]+(?:y|maxilar|mandibula|superior(?:es)?|inferior(?:es)?|derech[oa]|izquierd[oa]"
    r"|anterior|posterior|complet[oa]))*(?=\W*$)")
_LETRAS = {
    "D": rf"{_SEMANA}(?P<dia>{_DIA}){_HORA}",
    "_": ":",
    # Las que no son la del informe: la de nacer, la de caducar, la de imprimirlo y la del impreso,
    # «Versión: 3  Fecha: 15/01/2022» o «Rev. 3 - 15/01/2022  Pág. 1». «Rev. 3: 11/03/2024», sin la
    # página, es una revisión.
    "b": r"nac(?!ional)\w*|f[./]? ?n|d\.?o\.?b|birth|born|nto|naix\w*|nasc\w*|jaio\w*",
    "n": r"caduc\w*|cad|venc\w*|valid(?!a[cd])\w*|vigencia|impres\w*|generad\w*|printed"
         r"|(?:version|edicion|rev(?=\W.*\bpag))\W{1,3}(?!\d\d?[-/.]\d\d?[-/.]\d\d)\d[\w.]*\W{1,5}"
         r"(?:fecha|(?=\d))",
    "F": r"fecha|date|f(?=\. ?(?:de |del |de la )?(?:nac|inf|emi|est|exp|exa|adq|rea|con|vis))",
    # De qué puede ser la suya: de cuando se miró al paciente, de cuando se escribió o de la imagen.
    # «Fecha de prueba», sin el «la», es la de probar una corona.
    "e": r"exploracion(?: clinica)?|estudio|adquisicion|examen|(?:^|(?<=la ))prueba|analisis"
         r"|medicion|test|toma(?! de )|realizacion|evaluacion|valoracion|exam|examination|study"
         r"|scan|acquisition|odontograma|periodontograma",
    "v": r"visita|consulta|visit",
    "i": r"informe|emision|redaccion|elaboracion|documento|report",
    "c": r"cbct|tac|tc|rx|opg|tomografia|radiografia|ortopantomografia|panoramica"
         r"|escane(?:r|o|ado)",
    # Lo que las acompaña sin cambiar de qué hablan: palabras de enlace, y adjetivos.
    "a": r"y|de|del|la|el|los|en|con|of|the|este(?= (?:informe|documento|estudio)\b)",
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
         r"|modalidad|equipo|confidencial|pag|pagina|patient|name|age|sex"
         rf"|{_PAPEL}|{_IMAGEN}|{_ARCADA}",
    "m": r"motivo|indicacion|asunto|zona|region|diagnostico de presuncion"
         r"|(?:objetivo|sospecha|(?:justificacion|informacion|datos)(?: clinic[oa]s?)?)(?= ?:)",
    "s": r"clinica|centro|hospital|consultorio|gabinete|servicio de|\w+olog(?:o|a|ia)|\w+doncista"
         r"|tel|telefono|c(?=/)|calle|avda|avenida|plaza|paseo|rua|web|www|e-?mail|correo|cif"
         r"|departamento|dpto|unidad de|sede|sucursal|radiodiagnostico"
         r"|diagnostico por (?:la )?imagen",
    "f": r"fdo|asdo|firma|firmad[oa]|asinad[oa]|signed|(?<!fecha )estimad[oa]s?",
    "t": r"dientes?|piezas?|tooth|teeth|p ?h",  # y a partir de aquí, los datos
    # Otro día u otro papel, y lo que se le hace a un paciente en una fecha.
    "z": r"previ[oa]s?|anterior(?:es)?|ultim[oa]s?|prox(?:im[oa]s?)?|siguientes?|otr[oa]|inicial"
         r"|previst[oa]s?|parto"
         r"|antecedentes|historial|aporta\w*|adjunt\w*|trae|segun|compar\w*|previous|prior|last|next"
         r"|history",
    "o": _TRATAR + r"|cita\w*|revision\w*|control\w*|primera?|plan|presupuest\w*|lote|alta"
                   r"|ingreso|entrega",
    "x": r"\w+",
}
_PALABRA = re.compile("|".join(
    f"(?P<{letra}>{p})" if letra in "D_" else rf"(?P<{letra}>\b(?:{p})\b)"
    for letra, p in _LETRAS.items()), re.IGNORECASE)
_APARTE = re.compile(  # la de nacer, la de imprimirlo y lo que está por venir
    rf"\b(?:{_LETRAS['b']}|{_LETRAS['n']}|prox(?:im[oa]s?)?|siguientes?|next|previst[oa]s?|parto)\b",
    re.IGNORECASE)
_TRATAMIENTO = re.compile(  # si es de lo primero que habla: «Revisión del implante» es otra visita
    r"(?:(?!\b(?:visita|consulta|cita|sesion|revision|control|seguimiento|evolucion|medi(?:cion|da)"
    r"|exploracion|examen|evaluacion|valoracion|hoy|acude|fecha\W+\d)).)*"
    rf"\b(?:{_TRATAR})\b", re.IGNORECASE)
_CIUDAD = r"[A-Z][\w'-]*(?: (?:de|del|la|las|los|el|[A-Z][\w'-]*))*"
_NOMBRE = re.compile(r"\W*[A-Z][a-z]+(?:,? (?:de|del|la|las|los|y|[A-Z][a-z]+))*,? [A-Z][a-z]+\W*")
_LUGAR = re.compile(rf"\W*(?:A |(?:E[nN] )?{_CIUDAD},? [aA] |E[nN] {_CIUDAD},? )")
_LUGAR_Y_FIRMA = re.compile(rf"\W*{_CIUDAD}, ")  # «Vigo, 11 de marzo de 2024»
_INGLES = re.compile(r"\b(?:the|of|and|with|is|are|for|tooth|teeth|report|patient|date|exam"
                     r"|findings|bone|left|right|upper|lower)\b", re.IGNORECASE)
_CASTELLANO = re.compile(r"\b(?:el|la|los|las|de|del|y|en|con|por|se|sin|dientes?|piezas?|paciente"
                         r"|informe|fecha|hallazgos)\b", re.IGNORECASE)
_MES_DELANTE = re.compile(
    r"(?<![\d/.-])(?:0?\d|1[0-2])([/.-])(?:1[3-9]|[23]\d)\1(?:19|20)\d\d(?!\d)"
    r"|\bmm ?[/.-] ?dd\b", re.IGNORECASE)
_DIAS_EN_ESCRIBIRLO = 31
_TRES_PIEZAS = re.compile(r"(?:[1-4][1-8]\W+){2}[1-4][1-8]")
_PH = re.compile(r"\bp ?h\b", re.IGNORECASE)
_APARTADO = re.compile(  # «1.», «a)», «2.1»
    r"(?m)^[^\w\n]*(?:(?:[a-zA-Z]?\d\d?(?:\.\d\d?)*|[a-z])[.)]|\d\d?\.\d\d?)\s")


def _llano(texto: str) -> str:
    """Sin tildes, sin el número de los apartados y sin lo que un PDF pega: «estudio11.03.2024»."""
    texto = "".join(c for c in unicodedata.normalize("NFKD", texto) if not unicodedata.combining(c))
    texto = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", re.sub(r"[–—]", "-", texto))
    texto = re.sub(_DIA, r" \g<0> ", texto, flags=re.IGNORECASE)
    return _APARTADO.sub("", re.sub(r"(?:[^\S\n]|_)+", " ", texto))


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

    def de_alguien(self) -> bool:
        """Si puede nombrar a alguien: dos palabras seguidas que no se conocen. «LÓPEZ GARCÍA, ANA»,
        «Informe de Ana López»."""
        sin_cifras = _PALABRA.finditer(re.sub(r"\b\w*\d\w*", " ", self.texto))
        return "xx" in "".join(m.lastgroup or "" for m in sin_cifras)

    def raro(self) -> bool:
        """Si no se entiende de qué habla. Un nombre con apellidos sí se entiende."""
        return self.letras[:1] == "x" and not (self.fechas or _NOMBRE.fullmatch(self.texto))


def _renglones(texto: str) -> list[_Renglon]:
    """Los que dicen algo, con uno vacío por encima y tres por debajo."""
    r = [_Renglon()]
    for renglon in _llano(texto).splitlines():
        if re.search(r"\w", renglon):
            palabras = list(_PALABRA.finditer(renglon))
            letras = "".join(m.lastgroup or "" for m in palabras)
            if not re.search("[Fb]|^D$", letras):  # «Implantes en 11/12/21» son tres piezas
                letras = "".join("x" if letra == "D" and _TRES_PIEZAS.fullmatch(m["dia"]) else letra
                                 for letra, m in zip(letras, palabras, strict=True))
            r.append(_Renglon(renglon, letras, tuple(
                m for letra, m in zip(letras, palabras, strict=True) if letra == "D")))
    return [*r, _Renglon(), _Renglon(), _Renglon()]


def _con_etiqueta(antes: str, despues: str) -> str | None:
    """De qué dice la etiqueta que es la fecha, o `None` si no se entiende o es de otra cosa."""
    resto, _, detras = antes.rpartition("F")
    campos = resto.rstrip("evicaq")
    delante = resto[len(campos):]  # «Report date», y también «INFORME DE CBCT  Fecha»
    if (delante[:1] in ("a", "q") or not re.fullmatch("[evicaqf]*_?[aq]*", detras)
            or "a_" in detras  # «Fecha de : 12/05/2015»: falta de qué
            or not re.fullmatch("(?:[peicsvf][^Fbnozm]*)?(?:m[^Fbn]*)?", campos)
            or not re.match("[evicaq]*(?:$|[pmstf]|[Fbnz][^D]*_D)", despues)):
        return None
    de = set(delante + detras)
    return ("informe" if "i" in de else "estudio" if de & {"e", "v"} else
            "imagen" if "c" in de else "fecha")


def _por_leer(renglon: _Renglon) -> Iterator[str]:
    """De qué son las etiquetas suyas que llevan algo que no se entiende: «Fecha: 11 03 2024».

    «en el aire», si no llevan nada: su fecha puede estar en otro sitio.
    """
    if "F" not in renglon.letras:
        return
    palabras = list(_PALABRA.finditer(renglon.texto))
    for tramo in re.finditer("[^D]+D?", renglon.letras):
        campos = tramo[0].partition("F")[0]
        for m in re.finditer("F([evicaqf]*_?)([^FD]*)(D?)", tramo[0]):
            etiqueta, valor, fecha = m.groups()
            que = _con_etiqueta(f"{campos}F{etiqueta}", "")
            llena = valor[:1] == "x" and (
                etiqueta[-1:] == "_" or palabras[tramo.start() + m.start(2)][0][0].isdigit())
            # «Fecha prevista: …» o «Fecha entrega…» no son la suya.
            if que and not fecha and (llena or not re.match("[bnoz]|x.*_", valor)):
                yield que if llena else "en el aire"


def _es_otra(yo: _Renglon, k: int, arriba: _Renglon, tras_los_datos: bool) -> bool:
    """Si la fecha `k` puede ser posterior a la del informe: la de imprimirlo o la próxima cita.

    La de la última visita no: el informe es de después. Y la de una revisión o un implante, solo
    tras los dientes: antes puede ser la de hoy, «Fecha de la revisión: 11/03/2024».
    """
    # En «Emitido: 11/03/2024  F. nac.: 12/05/1980», lo de en medio habla de la segunda.
    suyo = yo.texto[yo.fechas[k - 1].end() if k else 0:
                    yo.fechas[k].start() if k + 1 < len(yo.fechas) else None]
    letras = {m.lastgroup for m in _PALABRA.finditer(suyo)}
    # Lo de encima, si es solo una etiqueta: «Próxima cita», y no «Próxima cita en 6 meses».
    etiqueta = "" if {*"xD"} & {*arriba.letras} else arriba.texto
    return _APARTE.search(f"{etiqueta}\n{suyo}") is not None or tras_los_datos and (
        "o" in letras or "F" not in letras and "o" in arriba.mancha())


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
    if not (vale and empieza):
        return None
    return "imagen" if (antes or arriba.letras)[:1] == "c" else "titulo"


def _dias(dia: str, en_dos: bool, con_etiqueta: bool) -> set[date | None]:
    """Los días que puede ser: dos si no se sabe cuál es el mes, y `None` si no existe.

    Sin etiqueta no vale cualquiera: «14/15/16» también son tres piezas, y una de antes del 2000 es
    la de nacer.
    """
    trozos = [t for t in re.findall(r"\w+", dia.lower()) if t not in ("d", "de", "del")]
    a, b, c = (int(t) if t.isdigit() else next(
        n for n, ms in enumerate(_MESES, 1) if t[:3] in {m[:3] for m in ms}) for t in trozos)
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
              and n - 1 not in rotulos
              # Ni es de la etiqueta de debajo, si el PDF da antes el valor que la etiqueta.
              and not (n + 2 in rotulos and r[n + 3].letras != "D")}
    por_rellenar = [n for n in rotulos if n + 1 not in debajo]
    ph = _PH.search(texto) is not None
    cuerpo = next((n for n, x in enumerate(r) if x.letras[:1] == "t"), len(r))
    for n, x in enumerate(r):
        for suya in _por_leer(x) if n + 1 not in debajo else ():
            yield suya, {None}  # está, y no se sabe cuál es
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
            if re.search("b[^F]*$", antes):
                yield "nacer", _dias(m["dia"], False, True)
            que: str | None
            if "F" in antes:
                que = _con_etiqueta(antes, despues)
                # «Radiografía panorámica» y, debajo, «Fecha». Y en un informe de pH, «CBCT. Fecha
                # del estudio»: ese estudio es la imagen, y no el día en que se midió.
                if (que == "fecha" or que == "estudio" and ph) and (
                        re.fullmatch("[aq]*c[acq]*_?", arriba.letras) or "c" in antes):
                    que = "imagen"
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
                    empieza=not (manchas or visto & set("pmtFbnD") or yo.letras == "D" and (
                        nombre or any(set("Fb") & set(r[i].letras) for i in por_rellenar
                                      if i < cuerpo))))
                if que is None and not re.search("[bnoz]", yo.letras):
                    que = "dudosa"
                if yo.letras == "D" and not (arriba.mancha() | abajo.mancha()) & set("oz"):
                    sueltas |= _dias(m["dia"], en_dos, True)
            # Las que no se sabe de qué son, para que el informe no salga de meses antes que ellas.
            # La que lleva hora y ninguna etiqueta es la de imprimirlo.
            if not _es_otra(yo, k, r[n - 1], "t" in visto) and (
                    "F" in antes or m[0].endswith(m["dia"])):
                vale = "F" in antes or not _TRES_PIEZAS.fullmatch(m["dia"])
                yield "sin saber", _dias(m["dia"], en_dos, vale) - {None}
            if que is not None:
                yield que, _dias(m["dia"], en_dos, que not in ("lugar", "titulo", "dudosa"))
        if yo.raro() and visto & set("eicpmtFbnD"):  # antes del título va el membrete
            manchas.add("x")
        nombre = yo.de_alguien() if yo.letras[:1] in ("e", "i", "c") else (
            nombre or yo.letras[:1] != "s" and yo.de_alguien())
        visto |= set(re.sub("(?<=m).*", "", yo.letras))
        manchas |= yo.mancha() & set("oz")
    # Las etiquetas por un lado y las fechas por otro, como en la tabla de una cabecera. Si solo son
    # la de nacer y la suya, y hay dos días, el de nacer es el primero. Con otra más, «Alta», uno de
    # los dos días puede ser el suyo.
    if not por_rellenar:
        return
    suyas = [n for n in por_rellenar if re.fullmatch("[evicaq]*F[evicaq]*_?", r[n].letras)]
    primera = next((n for n, x in enumerate(r) if n > por_rellenar[0] and x.letras == "D"), len(r))
    juntas = [n for n in por_rellenar if n < primera]  # la cabecera se repite en cada página
    dos = sorted(d for d in sueltas if d)
    if 0 < len(suyas) < len(por_rellenar) and len(dos) == len(sueltas) == 2 and all(
            "b" in r[n].letras for n in por_rellenar if n not in suyas) and not any(
            x.mancha() & set("oz") or x.raro() and (
                x.letras[-1:] == "_" or juntas[0] < n < juntas[-1])
            for n, x in enumerate(r[:cuerpo])):
        yield "aparte", {dos[1]}


def _de_otro_dia(texto: str, dia: date) -> bool:
    """Si trae dientes de otro día.

    Lo son los que van debajo de otra fecha, «Revisión 25/03/2024». Y los primeros, si la suya sale
    después de ellos y arriba hay otra.
    """
    dias: set[date | None] = set()
    suyo: set[date | None] = set()
    cabecera: set[date | None] = set()
    datos = False
    for arriba, x in pairwise(_renglones(texto)):
        for k, m in enumerate(x.fechas):
            de_hoy = _dias(m["dia"], False, "F" in x.letras or not _TRES_PIEZAS.fullmatch(m["dia"]))
            # No abren otra visita la de un tratamiento ni la de un diente, «Diente 36, roto el…»,
            # si no son de después del informe.
            hecho = not any(d and d > dia for d in de_hoy) and (
                x.letras[:2] == "tx" or _TRATAMIENTO.match(x.texto))
            if not (hecho or _es_otra(x, k, arriba, False)):
                if datos:
                    suyo = de_hoy or suyo
                else:
                    cabecera |= de_hoy
        if "t" in x.letras.rpartition("D")[2]:
            dias |= suyo
        datos = datos or x.letras[:1] == "t"
    return bool(dias - {dia} or dias and cabecera and dia not in cabecera)


def report_date(text: str) -> datetime | None:
    """El día del informe, o `None` si no lo dice, o si dice varios y no se sabe cuál es.

    Si trae la del estudio y la del informe, vale la del estudio: es de cuando son los datos. Pero
    no si hay otra de meses después. La de un CBCT, o la de un estudio que se nombra más abajo, solo
    si no hay otra, tampoco una que no se haya podido leer. Y la de una imagen nunca es la de un pH,
    que se mide en la boca.
    """
    de: defaultdict[str, set[date | None]] = defaultdict(set)
    for que, dias in _fechas(text):
        de[que] |= dias
    if de["imagen"] and _PH.search(text):
        de["imagen"] = {None}
    suyos = next(filter(None, (
        # Con dos estudios dentro, la del informe es una sola.
        de["estudio"] if len(de["estudio"]) == 1 else de["informe"],
        de["fecha"] and de["fecha"] | de["otra fecha"] | de["lugar"] | de["otro estudio"],
        de["aparte"],
        de["lugar"] and de["lugar"] | de["titulo"],
        de["titulo"] and de["titulo"] | de["dudosa"] | de["otro estudio"])), set())
    margen = _DIAS_EN_ESCRIBIRLO if suyos else 0
    suyos = suyos or de["imagen"] | de["otro estudio"] | de["en el aire"]
    dia = suyos.pop() if len(suyos) == 1 else None
    if dia is None or any(n and n >= dia for n in de["nacer"]):
        return None  # nadie nace después de su informe: si sale así, están cruzadas
    # Un informe se escribe a los pocos días del estudio. Si lleva otra fecha de meses después, el
    # estudio puede ser uno que se cita: «Fecha: 11/03/2024», o «Emitido el 11/03/2024», y más abajo
    # «CBCT. Fecha del estudio: 05/06/2021». Y tras la de una imagen, basta con que sea del día
    # siguiente: «Emitido el 14/03/2024» y «CBCT del 20/02/2024».
    if any(d is None or (d - dia).days > margen
           for d in de["informe"] | de["fecha"] | de["lugar"] | de["sin saber"]):
        return None
    if _de_otro_dia(text, dia):
        return None
    return datetime.combine(dia, datetime.min.time(), UTC)
