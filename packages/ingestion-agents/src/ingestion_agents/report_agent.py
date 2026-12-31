"""`report-agent` — informe clínico (PDF/texto) → soporte **regional** (pH por FDI).

Modalidad `report`, soporte `REGIONAL`. Es el **único agente de ingesta con un LLM
de verdad**, y solo cuando hace falta: es la única modalidad cuya entrada **no
tiene esquema**. Un DICOM y un OBJ son formatos; un informe es prosa.

Tres backends, misma salida (`list[RegionalObservation]`):

| backend | cómo extrae | cuándo usarlo |
|---|---|---|
| `rules` (por defecto) | regex sobre el texto, línea a línea | informes tabulados;
  **determinista**, sin red, sin coste — es el que corre en CI |
| `local` | las reglas y un modelo que corre en esta máquina (`lector_local`) | prosa:
  el informe no sale de la máquina |
| `llm` | Claude con *structured output* (tool use) | prosa, si el texto puede salir |

Los tres cubren los mismos campos —pH, anatomía radicular y hallazgos— y devuelven la
misma forma. Lo único que cambia es quién lee el texto.

**Por qué `rules` es el defecto.** No sobre-agentificar: el LLM entra donde la
entrada es ambigua, no por costumbre. Además el backend determinista da el
suelo medible contra el que comparar al LLM, y ya está medido: **97,8 % en informes
tabulados, 43,5 % en prosa** y ningún valor falso sobre el corpus de `report_corpus.py`.
Ese reparto es el que decide dónde vale la pena gastar una llamada al modelo.

**Un dato solo entra si lo dan dos lecturas.** Una sencilla, que solo conoce la fila «Diente 16
Diente, 3 raíces, Signos de caries» y el renglón «Diente 16: pH 5,2» (`_lectura_simple`). Y otra
estricta, que pide además que se entienda lo que lo rodea, porque dentro de una frase puede
querer decir otra cosa: «lesión en dos raíces», «sin caries» (`_es_dato_suelto`). Lo demás se
descarta y lo decide una persona.

**Human-in-the-loop.** El agente **no** decide qué se persiste: emite cada
observación con su `Provenance.confidence` y es el orquestador quien aplica el
umbral y para el flujo si hace falta revisión humana. Separar extracción de
decisión mantiene la responsabilidad única.

**Descartar no es perder.** Un valor que no supera la validación de la ontología
—un `pH 74` que era un `7.4`, un `Diente 19` que no existe— se rechaza, pero
**nunca en silencio**: se registra como `Discard` con su motivo, entra en el
`detail` del resultado y baja la confianza por debajo del umbral del gate. Si no,
el informe diría una cosa y el twin otra sin que nadie pudiera notarlo — el fallo
clínico silencioso que el ADR 003 nombra como riesgo.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, NamedTuple

from core_schemas import (
    ClinicalAttributes,
    Derivation,
    Hallazgo,
    Medida,
    Modality,
    Provenance,
    RegionalObservation,
    Support,
)

from ingestion_agents import lector_local, ontology
from ingestion_agents.base import BaseIngestionAgent, IngestionOutput

# Valor de pH: "pH 5.4", "pH: 5,4", "pH = 5.4", "pH de 5,4", "pH cercano a 5,4".
_PH_RE = re.compile(
    r"\bpH(?:\b|(?=\d))\s*(?:[:=]|de\b|cercano\s+a\b)?\s*(\d{1,2}(?:[.,]\d+)?)", re.IGNORECASE)
_DATE_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")

_LLM_MODEL = "claude-sonnet-5"
_BACKENDS = ("rules", "local", "llm")
# Confianza que se asigna a una extracción por regex: alta pero no 1.0 — el patrón
# acertó, pero nadie ha verificado que el informe dijera lo que parece decir.
_RULES_CONFIDENCE = 0.9
# Confianza cuando se descartó algún hallazgo. Está POR DEBAJO del umbral de
# human-in-the-loop del orquestador (0.7) a propósito: un descarte significa que
# el informe decía algo que el twin no recoge, y eso lo decide una persona.
_DISCARD_CONFIDENCE = 0.6
# Lo que un modelo local entiende de una frase. También por debajo del umbral: acierta casi
# siempre (`scripts/benchmark_informes.py`), y una persona lo compara con el informe antes de
# darlo por bueno.
_LOCAL_CONFIDENCE = 0.6

# ⚠️ **Un informe leido por OCR NO vale lo que uno con capa de texto, y el numero lo dice.**
# Por debajo del umbral del gate (0,70) a proposito: el OCR convierte un fichero ilegible en
# uno ingerido, no en uno verificado. Que pase la ingesta y siga parando en revision humana
# es exactamente lo que tiene que ocurrir.
_OCR_CONFIDENCE = 0.5

# 300 ppp sobre un escaneo de formulario: las pegatinas impresas de un pasaporte de
# implantes —REF y numero de lote— son tipografia de 5-6 pt, y por debajo de 300 se pierden.
_OCR_DPI = 300
# Cuántos descartes se detallan en el `detail` antes de resumir el resto.
_MAX_DISCARDS_IN_DETAIL = 5
# Confianza que se asume si el modelo no la declara. Deliberadamente baja: una
# extracción sin confianza declarada no es una extracción segura.
_LLM_CONFIDENCE_FALLBACK = 0.5
# Campos enteros de `ClinicalAttributes` que el backend LLM puede proponer. Sus
# límites NO se copian aquí: se leen del contrato (`_limite`).
_CAMPOS_ENTEROS = ("n_raices", "n_conductos")


@dataclass(frozen=True)
class Discard:
    """Un hallazgo que el informe declaraba y la ingesta **no** escribió al contrato.

    Existe para que un descarte no sea silencioso. El caso que lo motiva: un
    informe dice «Diente 47: pH 74» (un 7.4 mal tecleado o mal OCReado); el valor
    se rechaza —correctamente— pero, sin este registro, el twin acabaría sin ese
    diente y **nadie sabría que se perdió algo**. Es el fallo clínico silencioso
    que el ADR 003 nombra como riesgo.
    """

    que: str
    """La pieza y el valor, sin el texto del informe: es lo que se guarda con el caso."""
    reason: str
    line: str = ""
    """La frase del informe. Solo para enseñarla: puede llevar el nombre del paciente."""

    def __str__(self) -> str:
        return f"{self.que} → {self.reason}"

    def con_frase(self) -> str:
        return f"{self} — «{self.line}»" if self.line else str(self)


class RuleExtraction(NamedTuple):
    """Resultado del backend determinista: lo que entra **y lo que se cae**."""

    findings: dict[str, float]
    discards: list[Discard]


# --------------------------------------------------------------------------- #
# Extracción de texto
# --------------------------------------------------------------------------- #
def extract_text(path: Path) -> str:
    """Texto plano del informe. `.txt`/`.md` directo; `.pdf` vía `pypdf`."""
    suffix = path.suffix.lower()
    if suffix in {".txt", ".md"}:
        return path.read_text(encoding="utf-8", errors="replace")
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError(
                "Leer PDF requiere el extra `pdf` de `ingestion-agents` (pypdf)."
            ) from exc
        reader = PdfReader(str(path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    raise ValueError(f"`report-agent` no sabe leer {suffix!r} (usa .pdf, .txt o .md).")


class OcrNoDisponible(RuntimeError):
    """No hay con que hacer OCR en esta maquina. Se dice cual falta, no «fallo el OCR»."""


def ocr_disponible() -> str:
    """`""` si se puede hacer OCR; si no, que binario falta y como se instala."""
    faltan = [b for b in ("pdftoppm", "tesseract") if shutil.which(b) is None]
    if not faltan:
        return ""
    return (
        f"falta {' y '.join(faltan)} en esta maquina "
        "(poppler y tesseract-ocr; en Arch/Manjaro `pacman -S poppler tesseract "
        "tesseract-data-spa tesseract-data-eng`)"
    )


def ocr_pdf(path: Path, *, dpi: int = _OCR_DPI, idiomas: str = "spa+eng") -> str:
    """Texto de un PDF **escaneado**, rasterizando y pasando `tesseract`.

    ⚠️ **Esto NO es `extract_text` con otro nombre y no debe fundirse con el.** Una capa de
    texto es lo que el generador del PDF escribio; esto es una lectura de pixeles con error,
    y quien la consuma tiene que poder distinguirlas. Por eso vive aparte, por eso el
    llamante baja la confianza a `_OCR_CONFIDENCE` y por eso el gate lo declara.

    `--psm 1` incluye deteccion de orientacion: el caso real que motivo esto es un pasaporte
    de implantes escaneado **girado 90 grados**, y sin OSD tesseract devuelve basura sin
    avisar de que el problema era la rotacion.
    """
    if falta := ocr_disponible():
        raise OcrNoDisponible(falta)
    trozos: list[str] = []
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp) / "pag"
        subprocess.run(
            ["pdftoppm", "-r", str(dpi), "-png", str(path), str(base)],
            check=True, capture_output=True,
        )
        for png in sorted(Path(tmp).glob("pag*.png")):
            salida = subprocess.run(
                ["tesseract", str(png), "stdout", "-l", idiomas, "--psm", "1"],
                check=True, capture_output=True, text=True,
            )
            trozos.append(salida.stdout)
    return "\n".join(trozos)


def report_date(text: str) -> datetime | None:
    """Fecha del informe (`YYYY-MM-DD`), si la declara."""
    match = _DATE_RE.search(text)
    if not match:
        return None
    year, month, day = (int(group) for group in match.groups())
    try:
        return datetime(year, month, day, tzinfo=UTC)
    except ValueError:
        return None  # p. ej. "2026-13-45": el patrón encaja pero la fecha no existe


# --------------------------------------------------------------------------- #
# Backend determinista: qué es un dato suelto
# --------------------------------------------------------------------------- #
# Un informe en tabla da cada dato suelto: «pH 5,2», «3 raíces». En una frase, el mismo patrón
# encuentra «lesión en dos raíces», «no tiene dos raíces» o el pH de la saliva. La lista de lo que
# cambia el sentido no se acaba nunca, así que se mira al revés: un dato se transcribe si se
# reconoce TODO lo que la frase dice antes de él, lo que lo sigue y el título bajo el que va. Si hay
# una palabra que no está aquí, lo decide una persona. Y no basta: lo que se acepta aquí tiene que
# salir también de `_lectura_simple`.

# Un número en cifra o en letra. «Una» no: en «una raíz fracturada» no cuenta raíces.
_CARDINALES = {"dos": 2, "tres": 3, "cuatro": 4, "cinco": 5, "seis": 6, "siete": 7, "ocho": 8}
_NUMERO = rf"(?:\d+|{'|'.join(_CARDINALES)})"
# El informe alterna «conducto» y «canal» para lo mismo. Un vocabulario controlado existe
# precisamente para que esa variación no llegue al twin.
_COSA = r"(?:ra[íi](?:z|ces)|conductos?|canal(?:es)?)"
# «3 raíces» y «Raíces: 3» en un solo patrón: por separado, en «Raíces: 3⏎Conductos: 4» el
# primero leía «3 conductos».
_CUENTA_RE = re.compile(
    rf"\b(?P<campo>{_COSA})\s*[:=]\s*(?P<valor>{_NUMERO})\b"
    rf"|(?:\b|(?<!\d)(?=\d))(?P<cuantos>{_NUMERO})\s+(?P<cosa>{_COSA})\b", re.IGNORECASE)
_CUENTA = rf"\b(?:{_COSA}\s*[:=]\s*{_NUMERO}|{_NUMERO}\s+{_COSA})\b"

_HALLAZGOS_RE: tuple[tuple[re.Pattern[str], Hallazgo], ...] = (
    (re.compile(r"\bausente\b", re.I), Hallazgo.AUSENTE),
    (re.compile(r"\bcaries\b", re.I), Hallazgo.CARIES),
    (re.compile(r"\brestauraci[óo]n\b", re.I), Hallazgo.RESTAURACION),
    (re.compile(r"c[áa]lculo\s+pulpar", re.I), Hallazgo.CALCULO_PULPAR),
    # Con lo que se ha perdido, si lo dice: «(3 mm)», «moderada, 30 %».
    (re.compile(r"p[ée]rdida\s+de\s+hueso\s+periodontal(?:(?:[\s,]+(?:leve|moderada|severa|avanzada"
                r"|horizontal|vertical|angular))*\s*\(?[1-9]\d?(?:[.,]\d+)?\s*(?:mm|%)\)?)?", re.I),
     Hallazgo.PERDIDA_OSEA_PERIODONTAL),
    (re.compile(r"aparato\s+de\s+ortodoncia", re.I), Hallazgo.APARATO_ORTODONCICO),
)


def _solo(*que: str, signos: str = r"[\s,.;:)\]|/#•·□–—-]|\*\s|\((?!\s*\))|\[(?!\s*\])"
          ) -> re.Pattern[str]:
    """Un patrón para un texto donde no hay más que eso, espacios y puntuación.

    Una casilla vacía, «[ ]», no es puntuación: dice que lo de al lado no lo tiene.
    """
    # `*+` no vuelve atrás: un informe largo no puede hacer que tarde una eternidad.
    return re.compile(rf"(?:{signos}|{'|'.join(que)})*+", re.IGNORECASE)


_RELLENO = (
    r"\b(?:el|la|un|una|su|se|ha|est[áa]|con|y|e|tiene|presenta|muestra|da|marca|registra|mide"
    r"|midi[óo]|medido|registr[óo]|obtuvo)\b")
# «Restauración por caries»: la caries es la razón, y ya no está.
_NO_ES_LA_RAZON = (r"(?!\s+(?:la\s+|una?\s+)?(?:signos|caries|restauraci|c[áa]lculo|p[ée]rdida"
                   r"|aparato))")
_ES_LA_RAZON = re.compile(
    r"(?:\bpor|(?<!signos )\bde|\bdel|\btras)\s+(?:la\s+|una?\s+)?(?:signos\s+de\s+)?$",
    re.IGNORECASE)
_COMO_ES = (
    rf"\b(?:en|del?{_NO_ES_LA_RAZON}|presente|suave|leve|ligera|incipiente|moderad[oa]"
    r"|sever[oa]|grave|avanzad[oa]|dentina|esmalte|pulpa|cara|tercio|(?:oclusal|mesial|distal"
    r"|vestibular|lingual|cervical|proximal|interproximal|radicular)(?:es)?|palatin[oa]s?|furca"
    r"|banda|brackets?|composite|amalgama)\b")
# El nombre de una pieza solo vale pegado a su número. Suelto, «Tercer molar: caries» es de otra.
_NOMBRE = (
    r"\b(?:dientes?|piezas?|elemento|dental|primer|segundo|tercer|premolar|molar|incisivo|canino"
    r"|central|lateral|superior|inferior|derecho|izquierdo|n[úu]mero|n\.?[º°]|n[.]|n[º°])(?!\w)")
_CON_SU_NOMBRE = re.compile(
    rf"(?:{_NOMBRE}[\s.(]*+)*+□+(?:[\s.,:(|/–—-]*+{_NOMBRE})*+(?:\s*[-=]>)?", re.IGNORECASE)
# Cómo es un hallazgo: «caries secundaria bajo restauración», «restauración clase II».
_SU_DETALLE = (
    rf"(?:{_COMO_ES}|\b(?:la|con|y|bajo|clase\s+[iv\d]+|grado\s+[1-9]|icdas\s+[1-6]|profund[oa]"
    r"|superficial|secundari[oa]|recurrente|extens[oa]|activ[oa]|afectaci[óo]n|pulpar|met[áa]lic[oa]"
    r"|cer[áa]mic[oa]|est[ée]tic[oa]|resina|horizontal|vertical|angular|localizad[oa]"
    rf"|generalizad[oa]|por{_NO_ES_LA_RAZON}|extra[íi]d[oa]|extracci[óo]n|agenesia)\b)")
_OTROS_HALLAZGOS = (
    r"\b(?:signos\s+de\s+)?(?:" + "|".join(p.pattern for p, h in _HALLAZGOS_RE
                                           if h is not Hallazgo.AUSENTE)
    + rf")(?:[\s(]*{_SU_DETALLE})*+")
# Alrededor de una cuenta no vale ni un «en»: «caries en dos raíces» no dice cuántas tiene. Detrás
# puede venir otra celda de la tabla, pero no «2 raíces con caries».
_CUENTAS = _solo(_RELLENO, _CUENTA, _PH_RE.pattern)
_TRAS_CUENTA = _solo(rf"\b(?:y|e|con)\s+(?={_CUENTA})", _CUENTA, _PH_RE.pattern, _OTROS_HALLAZGOS)
# Detrás de un hallazgo no valen los dos puntos ni una casilla: «Caries: », «Caries [ ]».
_TRAS_HALLAZGO = _solo(_SU_DETALLE, _OTROS_HALLAZGOS, signos=r"[\s.)\]]|\((?=\w)")
# «Ausente» no está: una pieza que falta no tiene raíces, ni pH, ni caries. Y antes de «ausente»
# no vale nada más que la pieza: de «bracket ausente» o «caries: ausente», el diente no falta.
_NO_CAMBIAN = (
    _RELLENO, _COMO_ES, _CUENTA, _PH_RE.pattern, _OTROS_HALLAZGOS,
    r"\b(?:san[oa]|signos|sin\s+(?:signos\s+de\s+)?(?:hallazgos|caries)|endodoncia"
    r"|tratamiento\s+endod[óo]ntico|lesi[óo]n\s+periapical|corona|obturaci[óo]n|perno|incluido"
    r"|impactado)\b",
    rf"\bfecha:?\s*{_DATE_RE.pattern}")
_CONOCIDO = _solo(*_NO_CAMBIAN)
_SOLO_LA_PIEZA = _solo(_RELLENO)
_TRAS_PH = _solo(*_NO_CAMBIAN, r"\b(?:riesgo|alto|medio|bajo|normal|[áa]cido|neutro|u|uds)\b")
_CORTE = re.compile(
    r"(?<!\d),|,(?!\d)|[;•·|\t\n]|[.!?](?!\d)|\s[-–—]\s(?!\d)|\s/\s(?!\d)| {2,}")

_EN_DUDA = re.compile(
    r"\?|\bcorrecci[óo]n|\bcorri[jg]|\brectific|\bperd[óo]n\b|\berrata|\ben realidad\b"
    r"|\bdudos|\bconfirmar|\bno se (?:aprecia|ve|distingue)\b|\bno valorable|\bfiable"
    r"|\banulad|\baproximad", re.IGNORECASE)
# Las raíces de un diente no cambian. Su pH y sus caries sí, y un pH puede ser el de otra cosa.
_CAMBIA = re.compile(r"\b(?:hoy|ahora|actual\w*|tratad\w*|curad\w*|saliva\w*|gel|colutorio|enjuague"
                     r"|agua)\b", re.IGNORECASE)
_NIEGA = re.compile(r"\b(?:sin|ni|no)\b[^.;\n]*$", re.IGNORECASE)
# En cualquier frase del informe, aunque no sea la fila de la pieza.
_NO_HAY = r"sin|descart\w+|ning[úu]n[oa]?|libres? de|ausencia de"
_LO_NIEGA = re.compile(rf"\b(?:no|ni|confirmar|{_NO_HAY})\b[^.;\n]*$", re.IGNORECASE)
# De todas las piezas, con su verbo: en la leyenda de un dibujo, «No valorado · Sano · Ausente».
_LO_NIEGA_DE_TODAS = re.compile(
    rf"\b(?:no (?:se|hay|exist\w+|presenta|tiene|muestra|refiere)|{_NO_HAY})\b[^.;\n]*$",
    re.IGNORECASE)
_NEGADO_DETRAS = re.compile(
    r"[^.,;\n\w]*no\b|[^.;\n]{0,40}?\b(?:descartad|resuelt|curad|eliminad|no se)", re.IGNORECASE)
_FRASE = re.compile(
    r"(?<=[.;])\s|,\s+(?=(?:el |la )?(?:diente|pieza|elemento)\s+\d)", re.IGNORECASE)
_ERA_UN_ERROR = re.compile(r"\bfals[oa]\b|\bartefacto|\berr[óo]ne|\bpor error\b", re.IGNORECASE)
_NO_ES_DE_TODAS = re.compile(
    r"\b(?:otr[oa]s?|m[áa]s|resto|dem[áa]s|salvo|excepto|nuev[oa]s?|previ[oa]s?|arcada|sector"
    r"|cuadrante|maxilar|mand[íi]bula|lado|superior|inferior|anterior|posterior|zona|\w*molar"
    r"|incisivo|canino)", re.IGNORECASE)
_SIN_ESTO = re.compile(r"\bsin\s+(?:signos\s+de\s+)?$", re.IGNORECASE)
# La casilla de al lado de un hallazgo puede ser su respuesta: «Caries | No», «Caries | | …».
_RESPUESTA = re.compile(r"\s*(?:\||(?:no|s[ií]|x|0)\b|[-–—]\s*(?:$|\n))", re.IGNORECASE)
# Y tiene que entenderse: «caries, descartada», «restauración, 60 €».
_AL_LADO = _solo(*_NO_CAMBIAN, _SU_DETALLE)
# Las demás de su fila basta con que no digan que está por hacer o que ya no está.
_YA_NO = re.compile(
    r"(?:[|,;.•·(:–—-]\s*|(?<!\s)(?:\t|\s\s)\s*+)(?:pendiente|previst|propuest|presupuest"
    r"|sospech|dudos|posible|probable|antigu|en (?:duda|estudio|observaci)|(?:a|por) \w+[aei]r\b"
    r"|(?:(?:no )?(?!(?:realiz|termin|coloc|moder|avanz|localiz|generaliz|impact|inclu)[ai]d)"
    r"\w+(?:[ai]d|uelt)[oa]s?|no)\s*(?:$|[|\t.,;)]|\s\s))", re.IGNORECASE)
# La de un número basta con que no lo anule: ahí suele venir un hallazgo que no está en la lista.
_NO_LO_ANULA = re.compile(
    r"(?!\W*\d*\s*(?:posible|probable|seg[úu]n|estimad|te[óo]ric|objetivo|descart|error|repet"
    r"|promedio|media\b|calibra|lo normal|esperad|ausente|visible|extra[íi]d"
    r"|no (?:v[áa]lid|visible|medid|confirm|concluy)))[\s\S]*", re.IGNORECASE)
# O que lo diga la nota de debajo: «Nota: descartada en la exploración clínica».
_NOTA = re.compile(
    r"\n\W*(?:nota|observaci|comentario|aclaraci|correcci)[^\n]*\b(?:no\b|descart|artefact|fals"
    r"|err[óo]|dud|posible|probable|confirm|revis|corr[ei]g|repet|antigu|previ|pendient)",
    re.IGNORECASE)
# Un dato solo en su renglón: puede ser el título de la lista que sigue.
_RENGLON_SOLO = re.compile(r"\n[\s•*-]*(?:signos de )?$", re.IGNORECASE)
# El pH de una lista de datos de la boca: «Diente 16: caries. pH: 6,8. Placa: moderada».
_DE_LA_BOCA = re.compile(r"\bboca\b|\b(?:placa|higiene|flujo|saliva\w*)\s*:", re.IGNORECASE)
# Y detrás de un pH, si es otro número: «pH 5,4 | 6,8» son dos medidas.
_OTRO_NUMERO = re.compile(rf"\s*\d[\d.,]*+(?!\s*{_COSA})", re.IGNORECASE)

# Con los títulos, lo mismo. Los que dicen que lo de debajo no es lo que hay hoy (un plan, una
# sospecha, la visita de hace cinco años) no se acaban nunca: vale el que se entiende entero.
_DE_TITULO = """
    hallazgo estudio exploraci[óo]n an[áa]lisi resultado ex[áa]men odontograma periodontograma
    medici[óo]n medid valor lectur diagn[óo]stic impresi[óo]n interpretaci[óo]n descripci[óo]n
    informe detalle registro tabla lista listado relaci[óo]n dato valoraci[óo]n evaluaci[óo]n
    resumen conclusi[óo]n observacione comentario nota estado situaci[óo]n anatom[íi]
    morfolog[íi] patolog[íi] caries numeraci[óo]n n[úu]mero c[óo]digo control seguimiento
    im[áa]gen radiograf[íi] ortopantomograf[íi] tomograf[íi] cbct tac rx esc[áa]ner ph ra[íi]z
    ra[íi]c conducto canal diente pieza dentici[óo]n maxilar mand[íi]bul arcad hemiarcad
    cuadrante sextante sector zona regi[óo]n lado boc superficie car localizaci[óo]n grado
    severidad oclusi[óo]n cl[íi]nic f[íi]sic radiol[óo]gic radiogr[áa]fic odontol[óo]gic
    patol[óo]gic dental dentari periodontal radicular endod[óo]ntic bucal bucodental oral
    intraoral oclusal general complet panor[áa]mic principal relevante actual hoy autom[áa]tic
    presente detectad encontrad observad registrad examinad evaluad analizad explorad permanente
    temporal superior inferior anterior posterior derech izquierd primer segund tercer cuart
    i{1,3} iv iso fdi ia inteligencia artificial caso sint[ée]tic continuaci[óo]n cont por de
    del l el en con y cad""".split()
_TITULO_CLARO = _solo(
    r"\b(?:diente a diente|pieza a pieza|grupo (?:ant|post)erior|\d(?:er)?|[23]d|ai)\b|\d[ºª°]"
    r"|\bn(?:[.º°]|[úu]m\b)+\s*\d*|\b[a-h][.)]",
    rf"\b(?:{'|'.join(_DE_TITULO)})(?:e?s|[ao]s?)?\b", signos=r"[^\w?¿]|_")
# De los que se entienden, los que cierran un plan o unos antecedentes. Bajo «Visita anterior» no
# valen: también se explora ese día.
_OTRO_APARTADO = re.compile(
    r"\b(?:hallazgo|exploraci|ex[áa]men|odontograma|periodontograma|diagn[óo]stic|medici|resultado"
    r"|an[áa]lisi|actual|hoy)", re.IGNORECASE)
_ES_DE_HOY = re.compile(r"\b(?:actual|hoy)", re.IGNORECASE)
# Y los que valen de título cuando el de encima no se conoce. Los demás solo dicen dónde («Cuadrante
# 1»), de qué es cada columna o cómo sigue, y mandan los que llevan encima.
_ES_UN_TITULO = re.compile(
    rf"{_OTRO_APARTADO.pattern}|\b(?:informe|estado|situaci|anatom|morfolog|patolog|medid|lectur"
    r"|estudio|valoraci|evaluaci|impresi|interpretaci|radiograf|ortopanto|tomograf|cbct|tac|rx"
    r"|esc[áa]ner|ph|dientes\s+(?:\w+[ao]d|pres)|piezas\s+(?:\w+[ao]d|pres))", re.IGNORECASE)
_COLUMNAS = re.compile(
    r"[|\t]|\S {2,}\S|^\W*(?:n(?:[.º°]|[úu]m)|c[óo]digo\b|fdi\b|(?:diente|pieza|elemento)\b)",
    re.IGNORECASE)
# De quién es el informe y quién lo hace.
_MAYUSCULA = r"(?-i:[A-ZÁÉÍÓÚÑ])"
_MEMBRETE = re.compile(
    r"^\W*(?:cl[íi]nica|centro|consultorio|consulta(?=\W*(?:\d|dra?\b|$))|hospital|instituto"
    r"|policl[íi]nica|gabinete|dra?|nombre|colegiad[oa]|fdo|firmado|calle|avda|avenida|plaza|c/"
    rf"|contin[úu]a en|n?hc|paciente(?=\s*:|\s+n?[.º°]*\s*\d|\s+{_MAYUSCULA}[^:]*$)"
    r"|(?:elabor|realiz|redact|inform|firm|emit|solicit|remit|revis|valid|atend|deriv|envi)[ai]do"
    rf" por(?=\s*:|\s+(?:el |la )?(?:dra?\b|doctora?\b|{_MAYUSCULA}))"
    r"|ref(?:erencia)?\s*[.:]\s*\S+)(?!\w)"
    r"|\b(?:tel[ée]fono|telf?|m[óo]vil|confidencial|www|https?|fov|v[óo]xel|kvp?)\b|@"
    rf"|\b\d{{5}}\s+{_MAYUSCULA}"
    r"|(?:^\W*|,\s*|\(|\bedad:?\s*|\b(?:mujer|var[óo]n|hombre|ni[ñn][oa]|paciente) de )\d\d?\d?\s*"
    r"(?:a[ñn]os\b|y\.\s*o\b)", re.IGNORECASE)
_DICE_CUANDO = re.compile(
    r"\b(?:(?:19|20)\d\d|hace|pasad[oa]|enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre"
    r"|octubre|noviembre|diciembre)\b", re.IGNORECASE)
# Lo que sigue mandando aunque haya otra cosa en medio. En una frase, solo lo que está por hacer.
_POR_HACER = re.compile(
    r"\btratamiento(?!s? (?:endod|de conducto))|\bplan\b|\bfases?\b|presupuest|recom|aconsej"
    r"|propuest|propon|indicaci|necesi|precis|requier|pendient|previst|\bpr[óo]xim"
    r"|\b(?:a|por) \w+[aei]r\b|sospech|posible|probab|descart", re.IGNORECASE)
_ES_UN_PLAN = re.compile(
    r"\bplan\b|presupuest|propuest|^\W*tratamientos?\W*$", re.IGNORECASE)
_PACIENTE = re.compile(
    r"^\W*(?:paciente|nombre(?: y apellidos| del paciente)?)\s*"
    rf"(?::|(?=n?[.º°]*\s*\d)|(?=\s{_MAYUSCULA}))\W*(\w+(?:\W+\w+)?)", re.IGNORECASE)
_VISITA = r"(?:visita|control|revisi[óo]n|cita|sesi[óo]n|consulta)"
_QUE_ESTUDIO = re.compile(
    r"^\W*(?:(?:(?:primer|segund|tercer|cuart)[oa]?|\d(?:[ºª°]|er|do))\s+(?:cbct|tac|rx|radiograf|ortopanto"
    r"|tomograf|estudio|informe|exploraci|ex[áa]men|medici|registro)\w*|(?:cbct|tac|rx|estudio|informe"
    r"|exploraci[óo]n|ex[áa]men|medici[óo]n|registro|caso)\s*(?:n[.º°]+\s*)?\d\b(?!\s*(?:de|/|\.)))",
    re.IGNORECASE)
# «Anterior» es de antes, salvo que diga dónde: «dientes anteriores», «anterior superior».
_DE_ANTES = re.compile(
    r"inicial|\bprevi[oa]|\bantigu"
    r"|(?<!sector )(?<!sectores )(?<!dientes )(?<!diente )(?<!piezas )(?<!pieza )(?<!zona )"
    r"(?<!regi[óo]n )(?<!grupo )(?<!maxilar )(?<!superior )(?<!inferior )(?<!cara )"
    r"\banterior(?:es)?\b(?! superior| inferior)"
    rf"|\b{_VISITA}\s*(?:n[.º°]+\s*)?\d"
    rf"|(?:\b(?:primer|segund|tercer|[úu]ltim)[oa]?|\d[ºª°])\s+{_VISITA}", re.IGNORECASE)
_DE_OTRO_DIA = re.compile(
    rf"{_DE_ANTES.pattern}|antecedent|histori|anamnesis|dudos|diferencial|\bde referencia"
    r"|^\W*referencias?\s*$|valores normales|objetivo|leyenda|saliva|^\W*ejemplo\b"
    r"|\b(?:de|por) ejemplo\b|\ben (?:estudio|control|seguimiento|observaci[óo]n|duda)\b",
    re.IGNORECASE)
_UN_ESTUDIO = re.compile(
    rf"\b(?:cbct|tac|rx|radiograf|ortopanto|tomograf|esc[áa]ner|estudio|informe|exploraci|estado"
    rf"|situaci|{_VISITA})", re.IGNORECASE)
_DICE_QUE_NO = re.compile(r"[^:]*:\s*(?:no|sin|ningun[oa]?)\b", re.IGNORECASE)
_DICE_LA_FECHA = re.compile(r"\W*fecha\b", re.IGNORECASE)
# Una fecha, con la hora si la lleva. A un PDF se le caen los dos puntos, y «11 26» no son piezas.
_FECHA = re.compile(
    r"\b(\d{4}-\d\d-\d\d|\d\d?[/.-]\d\d?[/.-](?:\d{4}|\d\d)"
    r"|(?:0?[1-9]|1[0-2])[/-](?:19|20)\d\d|\d\d? (?:de )?[a-z]{3,10}\.? (?:de )?\d{4}"
    r"|(?<=^)(?:19|20)\d\d(?=\W*$))\b"
    r"(?:[\s,]+\d\d?(?:(?::\d\d){1,2}\b|\W\d\d\s*$))?", re.IGNORECASE)
_FECHA_DELANTE = re.compile(rf"^\W*(?:fecha:?\s*)?{_FECHA.pattern}[\s:,–—-]*", re.IGNORECASE)
_HOJA = re.compile(r"\b(?:p[áa]g(?:ina|\.)?|hoja)\s*\d|^\W*\d\d?\s*(?:/|de)\s*\d\d?\W*$"
                   r"|^\W*(?:impreso|emitido|(?:informe |documento )?generad[oa])\b", re.IGNORECASE)
_UN_DATO = re.compile("|".join((_PH_RE.pattern, _CUENTA, *(p.pattern for p, _ in _HALLAZGOS_RE))),
                      re.IGNORECASE)
_NO_ES_LA_DE_LAS_FILAS = re.compile(rf"{_HOJA.pattern}|\bnac(?:\.|imiento)", re.IGNORECASE)
# El número de un apartado no es una pieza: «3.2 Plan de tratamiento».
_DE_APARTADO = re.compile(r"^\W*\d\d?(?:\.\d\d?)*[.)]?\s+(?=[^\W\d_]{3})")
_PUNTO = re.compile(r"^\W*\d\d?[.)]\s+")  # el número del punto de una lista

_ERRATAS = re.compile(r"\bfe de erratas\b|\bdonde (?:dice|pone)\b|\bdebe decir\b", re.IGNORECASE)

_NO_SUELTO = "la frase no lo da como un dato suelto"
_DE_OTRA = "puede ser de otra pieza"
_OTRA_COSA = "puede no ser lo que hay hoy: mira el título o la fecha que lleva encima"


def _tapa(frase: str, codigos: Iterable[tuple[int, int, str]]) -> str:
    """La frase con sus piezas tapadas, cada una con su nombre: «el primer molar (16)»."""
    frase = frase.replace("□", "☐")
    for ini, fin, _ in codigos:
        frase = frase[:ini] + "□" * (fin - ini) + frase[fin:]
    return _CON_SU_NOMBRE.sub(lambda m: "□" * len(m[0]), frase)


def _dudosos(renglones: Sequence[str]) -> list[bool]:
    """De cada renglón, si lo que dice de una pieza puede no ser lo que hay hoy.

    Puede no serlo bajo un título que no se conoce, si delante de la pieza hay algo que no se
    reconoce, y en todo un informe que junta varias fechas o varios pacientes.
    """
    renglones = [r.strip() for r in renglones]
    repetidos = {r for r, veces in Counter(r.lower() for r in renglones).items() if veces > 1}
    fuera: list[bool] = []
    otra = visita = False  # el apartado es un plan, unos antecedentes… · es de una visita anterior
    raro = aviso = False  # su título no se conoce · la frase de encima habla de algo por hacer
    ficha = False  # va debajo de una pieza sola
    vistos: set[str] = set()  # lo que ya ha salido: si vuelve a salir, es la cabecera de la hoja
    estudios: set[str] = set()  # «CBCT 1», «Segunda exploración»
    raros: set[str] = set()  # los que no se conocen y no tienen debajo ninguna fila
    de_hoja: set[str] = set()  # de esos, los que un título claro dejó atrás: es una cabecera
    cabecera: set[str] = set()
    fechas: set[str] = set()  # las de cada fila de dientes
    fecha = ""
    for r in renglones:
        suyas = _FECHA.findall(r)
        limpio = _FECHA.sub("", r)
        vacio = not _UN_DATO.search(limpio)
        titulo = _DE_APARTADO.sub("", limpio)
        vacio = vacio or bool(re.match(r"\W*\d+\.", limpio) and (
            _POR_HACER.search(titulo) or _DE_OTRO_DIA.search(titulo)))
        if vacio:
            limpio = titulo
        codigos = lector_local.codigos_de(  # «Presupuesto nº 1234» no nombra la 12
            re.sub(r"\d{3,}", lambda m: "#" * len(m[0]), limpio))
        tapado = _tapa(limpio, codigos)
        antes, pieza, _ = tapado.partition("□")
        una_frase = limpio.endswith(".") and len(limpio.split()) > 3
        if vacio and (_POR_HACER.search(antes) or _DE_OTRO_DIA.search(antes)):
            limpio, pieza = antes, ""  # «Plan de tratamiento de la 16» es un título
        # Una fila es de una pieza: empieza por ella o la llama por su nombre, «Diente 16».
        fila = bool(pieza) and (not re.search(r"\w", antes) or len(antes) < codigos[0][0])
        texto = (antes if fila else limpio).strip()
        propio = False
        if fila:
            fechas.add(suyas[0] if _FECHA_DELANTE.match(r) else fecha)
            ficha = not re.search(r"[^\W\d_]{2}", tapado)
            propio = not (_CONOCIDO.fullmatch(f"{texto} ") or texto.endswith(":"))
            raros.clear()
        elif not r:
            ficha = False
        otra_cosa = _POR_HACER.search(texto) or _DE_OTRO_DIA.search(texto)
        # Debajo de una pieza sola en su renglón va lo que tiene: se conoce, o se repite en otras.
        hoja = not otra_cosa and bool(
            _HOJA.search(r) or r.lower() in (repetidos if ficha else de_hoja)
            or ficha and _AL_LADO.fullmatch(texto)
            or not fila and _MEMBRETE.search(r) and not _DICE_CUANDO.search(limpio))
        if not texto:
            pass
        elif fila and texto[-1] != ":":
            aviso = aviso or bool(_POR_HACER.search(texto))  # «Se recomienda en el Diente 16»
        elif not re.search(r"[^\W\d_]{2}", texto):
            # Letras sueltas son los iconos de un odontograma, y el título de encima era el suyo.
            # Una raya, no: subraya el título.
            if re.search(r"[^\W\d_]", texto):
                raro = aviso = False
        elif hoja:
            pass
        elif clave := re.match(r"([^:]+):\s*\S", texto):  # «Paciente: …», «Plan: …»
            si = not ficha and not _DICE_QUE_NO.match(texto)
            aviso = si and bool(_POR_HACER.search(texto))
            if si and _DE_OTRO_DIA.search(clave[1]) and _UN_ESTUDIO.search(clave[1]):
                otra = True  # «CBCT previo: Clínica Robles»
                visita = visita or bool(_DE_ANTES.search(clave[1]))
            otra = otra or si and bool(_ES_UN_PLAN.search(clave[1]))  # «Presupuesto: 118»
        elif not fila and (pieza or len(texto) > 80 or una_frase):
            aviso = bool(_POR_HACER.search(re.sub(r"\b(?:sin|no)\b.*", "", texto)))
        elif otra_cosa:
            otra = True  # y si es un campo con su fecha, «Última visita: 12/05/2023», nada más
            visita = visita or bool(_DE_ANTES.search(texto)) and not re.search(r":\s*\S", r)
        elif _DICE_LA_FECHA.match(texto):
            pass
        elif not _TITULO_CLARO.fullmatch(texto):
            raro = True
            raros.add(r.lower())
        elif not _COLUMNAS.search(texto) and r.lower() not in vistos:
            if _ES_DE_HOY.search(texto) or not visita and _OTRO_APARTADO.search(texto):
                otra = visita = aviso = False
            if _ES_UN_TITULO.search(texto):
                raro = False
                de_hoja |= raros
        if not fila and (cual := _QUE_ESTUDIO.match(texto)):
            estudios.add(cual[0].lower())
        if suyas and not fila and not _NO_ES_LA_DE_LAS_FILAS.search(r):
            nueva = next((f for f in suyas if f not in cabecera), "")
            if (":" not in r or _UN_ESTUDIO.match(limpio)) and r.lower() not in vistos or (
                    _DICE_LA_FECHA.match(r) and not fechas):
                fecha = nueva or suyas[-1]  # «Control del 12/03/2019», y la del informe
            elif fechas:
                fecha = nueva or fecha
            cabecera.update(suyas)
        vistos.add(r.lower())
        fuera.append(otra or raro or aviso or propio)
    pacientes = {m[1].lower() for m in map(_PACIENTE.match, renglones) if m}
    return [True] * len(fuera) if max(map(len, (fechas, pacientes, estudios))) > 1 else fuera


def _es_dato_suelto(frase: str, ini: int, fin: int, antes: re.Pattern[str],
                    despues: re.Pattern[str], al_lado: re.Pattern[str] = _NO_LO_ANULA) -> bool:
    """Si se reconoce lo que acompaña a `frase[ini:fin]`: todo lo de antes y lo que lo sigue.

    Antes no corta nada. En «Mancha blanca en la 36. Saliva: pH 6,8» lo que cambia el dato está al
    otro lado del punto. `antes` y `despues` son lo que se admite en su misma parte de la frase, y
    `al_lado`, en la siguiente.
    """
    cortes = [m.span() for m in _CORTE.finditer(frase)]
    desde = max((b for _, b in cortes if b <= ini), default=0)
    hasta, sigue = min((c for c in cortes if c[0] >= fin), default=(len(frase), len(frase)))
    acaba = min((a for a, _ in cortes if a >= sigue), default=len(frase))
    # El renglón de debajo ya es otra cosa, salvo si van de uno en uno.
    otro_renglon = frase[hasta:sigue] == "\n" and not _RENGLON_SOLO.search(frase[:ini])
    return bool(_CONOCIDO.fullmatch(frase, 0, desde) and antes.fullmatch(frase, desde, ini)
                and despues.fullmatch(frase, fin, hasta) and not _EN_DUDA.search(frase)
                and (otro_renglon or al_lado.fullmatch(frase, sigue, acaba)))


# Lo que puede ir delante de un número suelto para que sea una pieza. En «muestra 12» no lo es.
_ANTES_DE_PIEZA = re.compile(r"(?:^|[^\w\s]|\b(?:el|la|en|del?))\s*$", re.IGNORECASE)


def _prepara(text: str) -> str:
    """El informe sin lo que estorba para leerlo por filas: la negrita, el número del punto y la
    coma final. Un título en minúsculas («plan:») o a mitad de línea va en su renglón, y también lo
    que un PDF pega a la fila: «HallazgosDiente 16 Diente, 3 raíces»."""
    text = text.replace("**", "")
    text = re.sub(r"(?<=\w)(?=(?:Diente|DIENTE)\s+\d\d\s)", "\n", text)
    text = re.sub(r"(?mi)^([ \t]*)\d\d?[.)][ \t]+(?=(?:diente|pieza|elemento)\b)", r"\1", text)
    text = re.sub(r"(?m)^[ \t]*[a-zñáéíóú](?=[^\n:.]{0,40}:[ \t]*$)", lambda m: m[0].upper(), text)
    text = re.sub(r"(?i)(?<=[.;])[ \t]+(\w)(?=[^\n.:;]+:?[ \t]+(?:diente|pieza|elemento)[ \t]+\d)",
                  lambda m: f"\n{m[1].upper()}", text)
    return re.sub(r"(?i),[ \t]*(?=\n[ \t]*(?:diente|pieza|elemento)\b)", "", text)


# La lectura de siempre: un patrón por fila, sin mirar lo que la rodea.
_FILA_RE = re.compile(r"Diente\s+(\d{2})\s+(.*?)(?=Diente\s+\d{2}\s|\Z)", re.S)
_PIEZA_RE = re.compile(r"(?<![\d.,])(\d)\.?(\d)(?![\d.,])")
_PH_SIMPLE_RE = re.compile(r"\bpH\b\s*[:=]?\s*(\d{1,2}(?:[.,]\d+)?)", re.IGNORECASE)
_OTRA_FORMA = ("no va en una fila de las que se leen solas, como «Diente 16 3 raíces Signos de "
               "caries» o «Diente 16: pH 5,2»")


def _lectura_simple(text: str) -> dict[str, dict[str, Any]]:
    """Lo que leería un patrón por fila, `FDI → campos`. Solo conoce dos formas: la fila «Diente 16
    Diente, 3 raíces, Signos de caries» y el renglón con un pH y su pieza.

    ⚠️ **Lo que no sale de aquí no entra**, aunque la lectura estricta lo entienda. Ella conoce más
    formas, «Diente 16, caries» o «Raíces: 3», y en cada una de cinco revisiones alguna metió un
    dato falso que esta no metía. Con las dos, la estricta solo puede quitar.
    """
    fuera: dict[str, dict[str, Any]] = {}
    for codigo, cuerpo in _FILA_RE.findall(text):
        campos: dict[str, Any] = {
            campo: int(m[1]) for campo, cosa in (("n_raices", "ra[íi](?:z|ces)"),
                                                 ("n_conductos", "(?:conducto|canal)e?s?"))
            if (m := re.search(rf"(\d+)\s+{cosa}\b", cuerpo, re.IGNORECASE))}
        if hallazgos := [h for patron, h in _HALLAZGOS_RE if patron.search(cuerpo)]:
            campos["hallazgos"] = hallazgos
        if campos and ontology.is_valid_fdi(codigo):
            fuera[codigo] = campos
    for linea in text.splitlines():
        if m := _PH_SIMPLE_RE.search(linea):
            valor = float(m[1].replace(",", "."))
            resto = f"{linea[: m.start()]} {linea[m.end():]}"
            pieza = next(filter(ontology.is_valid_fdi, map("".join, _PIEZA_RE.findall(resto))), "")
            if pieza and ontology.PH.accepts(valor):
                fuera.setdefault(pieza, {}).setdefault("ph", valor)
    return fuera


def extract_ph_by_rules(text: str) -> RuleExtraction:
    """Extrae `{código FDI: pH}` frase a frase, **y registra lo que descarta**.

    Un pH entra si su frase nombra una sola pieza y lo da como un dato suelto. No se mira más
    allá de la línea: un informe enumera un hallazgo por línea, y buscar el diente en la de al
    lado colgaría valores del diente equivocado. Las que un PDF corta a mitad se juntan antes.

    Descartar es correcto —mejor no ingerir que ingerir mal—, pero **descartar en
    silencio no lo es**: cada pH que no acaba en el contrato se devuelve como `Discard`
    con su motivo, para que el orquestador pueda pararlo en el gate humano en vez de
    perder el dato sin dejar rastro.
    """
    found: dict[str, float] = {}
    discards: list[Discard] = []
    citas: dict[str, Discard] = {}
    americana = lector_local.otra_numeracion(text)

    # «pH» en mayúsculas al empezar un renglón, para que no se junte con el de encima: es otro.
    lineas = lector_local.lineas(re.sub(r"(?m)^([ \t]*)pH", r"\1PH", _prepara(text)))
    dudosos = _dudosos(lineas)
    for n, frase in ((n, f) for n, linea in enumerate(lineas) for f in lector_local.trozos(linea)):
        frase = _FECHA_DELANTE.sub("", frase)  # si hay varias, todo el informe es dudoso
        codigos = lector_local.codigos_de(frase)
        tapada = _tapa(frase, codigos)
        piezas = sorted({c for *_, c in codigos})
        con_nombre = bool(codigos) and tapada.index("□") < codigos[0][0]
        for m in _PH_RE.finditer(frase):
            value = float(m.group(1).replace(",", "."))
            de_quien = f"{piezas[0]}: " if len(piezas) == 1 else ""
            # En «pH 5,8 en la 36» la pieza va detrás, y con ella acaba el dato.
            hasta = max(m.end(), tapada.rfind("□") + 1)
            corte = _CORTE.search(tapada, hasta)
            motivo = ""
            if not ontology.PH.accepts(value):
                motivo = (f"fuera del rango plausible "
                          f"({ontology.PH.minimum:g}–{ontology.PH.maximum:g})")
            elif not piezas:
                no_existe = lector_local.NO_EXISTE.search(frase)
                motivo = (f"código FDI inexistente ({no_existe[1]})" if no_existe
                          else "pH sin diente asociado en la línea")
            elif len(piezas) > 1:
                motivo = "la frase nombra varias piezas"
            elif americana and frase[: codigos[0][0]].endswith("#"):
                motivo = "la pieza puede ir en numeración americana"
            elif _CAMBIA.search(frase) or _PUNTO.match(frase) or _DE_LA_BOCA.search(
                    lineas[n]) or corte and _OTRO_NUMERO.match(tapada, corte.end()) or not (
                    (con_nombre or _ANTES_DE_PIEZA.search(frase[: codigos[0][0]]))
                    and _CONOCIDO.fullmatch(tapada, m.end(), hasta)
                    and _es_dato_suelto(tapada, m.start(), hasta, _CONOCIDO, _TRAS_PH)):
                motivo = _NO_SUELTO
            elif dudosos[n]:
                motivo = _OTRA_COSA
            elif found.get(piezas[0], value) != value:
                motivo = "el diente ya tenía un pH en el informe"
            if motivo:
                discards.append(Discard(f"{de_quien}pH {value:g}", motivo, frase))
            else:
                found[piezas[0]] = value
                citas[piezas[0]] = Discard(f"{de_quien}pH {value:g}", _OTRA_FORMA, frase)

    simple = _lectura_simple(text)
    for pieza in [p for p, v in found.items() if v != simple.get(p, {}).get("ph")]:
        del found[pieza]
        discards.append(citas[pieza])
    return RuleExtraction(found, discards)


# --------------------------------------------------------------------------- #
# Informes de CBCT con IA: anatomía radicular y hallazgos por pieza
# --------------------------------------------------------------------------- #
# Estos informes NO traen pH — que era lo único que la capa regional sabía recoger — y sí
# traen, línea a línea, «Diente 16 Diente, 3 raíces, 4 canales, Signos de caries». Es
# exactamente el soporte regional del contrato, en un formato que el extractor de pH no
# ve. Sin esto, un informe con hallazgos de 28 piezas se ingería con 0 observaciones.
_DIENTE = r"\b(?:Diente|DIENTE)\s+(?:[Nn][.º°]+\s*)?(?=\d{2}(?!\d))"
_DIENTE_RE = re.compile(rf"{_DIENTE}((\d\d).*?)(?={_DIENTE}|\Z)", re.S)
# Que falta, dicho de cualquier manera: «Dientes 14 y 15 ausentes». No se lee, y hay que avisar.
_FALTA = re.compile(
    r"\bausen(?:te|cia)s?\b|\bfaltan?\b|\bperdid[oa]s?\b(?!\s+hueso)|\bextra(?:[íi]d[oa]|cci|j)"
    r"|\bexodoncia|\b(?:ed[ée]ntul|desdentad)|\bagenesia|\bno (?:presente|conserva|est[áa]\W*$)"
    r"|\bsin (?:(?:el|las?|los) )?(?:(?:dientes?|piezas?) )?\d\d\b", re.IGNORECASE)
_TITULO_FALTA = re.compile(
    rf"(?:los\s+)?(?:dientes|piezas)\s+(?:{_FALTA.pattern})\w*", re.IGNORECASE)


# Un índice de instrumentación con su rango de referencia al lado. La forma la fija el
# informe, no nosotros:
#
#     POC TA      88.09%  I        83≤(%)≤100
#     ASIM         4.58%          -10≤(%)≤10
#
# El nombre puede llevar espacios (`POC TA`, `POC ECM`), la lateralidad es opcional y el
# rango puede venir con cualquiera de los dos extremos negativos.
_INDICE_RE = re.compile(
    r"^\s*(?P<nombre>[A-Z][A-Z ]{1,20}?)\s+"
    r"(?P<valor>-?\d+(?:[.,]\d+)?)\s*(?P<unidad>%|mm|N)?\s*"
    r"(?P<lado>[IDA])?\s+"
    r"(?P<lo>-?\d+(?:[.,]\d+)?)\s*≤\s*\(?(?P=unidad)?\)?\s*≤\s*(?P<hi>-?\d+(?:[.,]\d+)?)\s*$",
    re.MULTILINE,
)


def extract_medidas_by_rules(texto: str) -> list[dict]:
    """Índices del informe con el rango de referencia que el propio informe declara.

    **No se interpreta ninguno.** No hay tabla de qué significa `TORS` ni `POC ECM`, y no
    debería haberla: inventarle semántica clínica a la sigla de un fabricante es
    exactamente el tipo de suposición que este pipeline no hace. Lo que sí se puede hacer
    —y es mucho— es capturar el valor **junto al intervalo que el documento imprime al
    lado**, porque eso permite señalar lo anómalo sin entender la magnitud.

    Medido sobre un estudio real de oclusión: ocho índices, y **dos fuera de su propio
    rango normal** (`TORS` 89,34 con normal 90-100; `POC ECM` 81,20 con normal 83-100).
    Antes de esto el informe entero salía con cero hallazgos y confianza 0,00.

    Solo se recogen las líneas que traen rango. Un número suelto sin intervalo no se puede
    ni validar ni señalar, y meterlo aquí solo añadiría ruido con aspecto de dato.
    """
    fuera = []
    for m in _INDICE_RE.finditer(texto):
        nombre = " ".join(m.group("nombre").split())
        if len(nombre) < 2:
            continue
        fuera.append({
            "nombre": nombre,
            "valor": float(m.group("valor").replace(",", ".")),
            "unidad": m.group("unidad") or "",
            "normal_min": float(m.group("lo").replace(",", ".")),
            "normal_max": float(m.group("hi").replace(",", ".")),
            "lado": m.group("lado"),
            "texto": " ".join(m.group(0).split()),
        })
    return fuera


def _entero(texto: str) -> int:
    return _CARDINALES.get(texto.lower()) or int(texto)


class Tabla(NamedTuple):
    """Lo que las reglas leen de cada pieza de un informe tabulado."""

    piezas: dict[str, dict[str, Any]]
    """`FDI → {n_raices, n_conductos, hallazgos}`: lo que el informe da como un dato suelto."""
    discards: list[Discard]
    """Los números que no entran."""
    dudosos: dict[tuple[str, Hallazgo], Discard]
    """Los hallazgos que el informe nombra, pero dentro de una frase."""
    faltan: list[Discard]
    """Las piezas de otras frases que hablan de que algo falta: «Dientes 14 y 15 ausentes»."""


def _desmentidos(text: str, suelto: str) -> set[tuple[str, Hallazgo]]:
    """Lo que alguna frase niega de una pieza: «en la 36 no se confirma la caries».

    Con la pieza vacía, lo que una frase de `suelto` niega de todas: «no hay caries». `suelto` es lo
    que no va en la fila de ninguna: en una fila, «sin caries» solo habla de la suya.
    """
    fuera: set[tuple[str, Hallazgo]] = set()
    for texto, de_todas in ((text, False), (suelto, True)):
        for frase in (f for r in lector_local.lineas(texto) for f in _FRASE.split(r)):
            piezas = {c for *_, c in lector_local.codigos_de(frase)}
            if bool(piezas) is de_todas or de_todas and _NO_ES_DE_TODAS.search(frase):
                continue
            niega = _LO_NIEGA_DE_TODAS if de_todas else _LO_NIEGA
            negados = {h for patron, h in _HALLAZGOS_RE for m in patron.finditer(frase)
                       if niega.search(frase[: m.start()])
                       or not de_todas and _NEGADO_DETRAS.match(frase, m.end())}
            if piezas and re.search(r"\bsan[oa]s?\b", frase, re.IGNORECASE):
                negados.add(Hallazgo.CARIES)
            if piezas and _ERA_UN_ERROR.search(frase):
                negados.update(Hallazgo)
            fuera.update((c, h) for h in negados for c in piezas or [""])
    return fuera


def _descarte(que: str, motivo: str, cuerpo: str, m: re.Match[str]) -> Discard:
    """El descarte de un dato de esa pieza, con lo que el informe dice de ella hasta ahí."""
    cita = " ".join(f"Diente {cuerpo[: m.end() + 80]}".split())[-200:]
    return Discard(f"{cuerpo[:2]}: {que}", motivo, cita)


def lee_tabla(text: str) -> Tabla:
    """Raíces, conductos y hallazgos de un informe tabulado por diente.

    El texto se parte en bloques por el marcador `Diente NN`, no línea a línea: el PDF
    corta descripciones largas a mitad («…Signos de caries (Dentina,» + salto), y un
    extractor por líneas perdería el resto del hallazgo sin avisar.

    Un número o un hallazgo entra si es de esa pieza y el informe lo da como un dato suelto. Si el
    informe se contradice —dos números distintos, una pieza ausente con raíces, un hallazgo que
    luego se niega—, no se elige.
    """
    simple = _lectura_simple(text)
    citas: dict[tuple[str, str], Discard] = {}
    # Primero se juntan las líneas que corta el PDF.
    text = re.sub(r"(?<![\n.])\n[ \t]*(?=[a-zñáéíóú(])|(?<=[,(])[ \t]*\n[ \t]*(?=\S)", " ",
                  _prepara(text))
    dudosos_por_titulo = _dudosos(text.split("\n"))
    fichas: dict[str, dict[str, Any]] = {}
    discards: list[Discard] = []
    dudosos: dict[tuple[str, Hallazgo], Discard] = {}
    dichos: dict[tuple[str, str], set[int]] = {}
    negados: set[tuple[str, Hallazgo]] = set()
    bloques = [b for b in _DIENTE_RE.finditer(text) if ontology.is_valid_fdi(b[2])]
    # Un formulario sin rellenar trae en todas las piezas los mismos hallazgos, y más de uno.
    parrafos = [re.split(r"\n[ \t]*\n", b[1][2:], maxsplit=1)[0] for b in bloques]
    hallados = {tuple(h for patron, h in _HALLAZGOS_RE if patron.search(p)) for p in parrafos}
    iguales = len({" ".join(p.split("\n")[0].split()) for p in parrafos}) == 1
    en_blanco = len(bloques) > 2 - iguales and len(hallados) == 1 and len(min(hallados)) > 1
    suelto = [text[: bloques[0].start()]] if bloques else []
    for n, bloque in enumerate(bloques):
        cuerpo, codigo = bloque.groups()  # el cuerpo empieza por el número
        # Lo que dice de esta pieza: hasta un párrafo nuevo o hasta que nombra otra. El signo que
        # queda al final no se reconoce, para que en «caries en la 37» no sea de esta.
        suyo = re.split(r"\n[ \t]*\n", cuerpo, maxsplit=1)[0]
        otras = [ini for ini, *_ in lector_local.codigos_de(suyo) if ini > 0]
        suyo = _tapa(suyo[: otras[0]] + "¿" if otras else suyo, [(0, 2, codigo)])
        suelto.append(cuerpo[otras[0] if otras else len(suyo):])
        titulo = ""
        if dudosos_por_titulo[text.count("\n", 0, bloque.start())]:
            titulo = _OTRA_COSA
        elif n and _POR_HACER.search(bloques[n - 1][1].rpartition("\n")[2]):
            titulo = _OTRA_COSA  # «Diente 16 caries, plan Diente 26 restauración»
        elif n and re.fullmatch(r"(?:[^\w\n]|\b(?:y|e|o|al?)\b)*", bloques[n - 1][1][2:]):
            titulo = _DE_OTRA  # «Diente 16 | Diente 17» y debajo «Caries | Restauración»
        elif en_blanco:
            titulo = "todas las piezas dicen lo mismo: puede ser un formulario sin rellenar"
        if re.search(r"\bsan[oa]\b", suyo, re.IGNORECASE):
            negados.add((codigo, Hallazgo.CARIES))
        en_la_fila = bool(re.search(r"[^\W\d_]{2}", suyo.split("\n")[0]))
        siguiente = bloques[n + 1][1][2:] if n + 1 < len(bloques) else ""
        ficha = fichas.setdefault(codigo, {"n_raices": None, "n_conductos": None, "hallazgos": []})

        for m in _CUENTA_RE.finditer(cuerpo, 2):
            cosa = (m["campo"] or m["cosa"]).lower()
            campo = "n_raices" if cosa.startswith("ra") else "n_conductos"
            valor = _entero(m["valor"] or m["cuantos"])
            minimo, maximo = _limite(campo)
            if m.start() < len(suyo):
                dichos.setdefault((codigo, campo), set()).add(valor)
            motivo = titulo
            if not minimo <= valor <= maximo:
                motivo = f"fuera del rango del contrato ({minimo}–{maximo})"
            elif m.start() >= len(suyo):
                motivo = _DE_OTRA
            elif not _es_dato_suelto(suyo, *m.span(), _CUENTAS, _TRAS_CUENTA):
                motivo = _NO_SUELTO
            dato = " ".join(m[0].split())
            if motivo:
                discards.append(_descarte(dato, motivo, cuerpo, m))
            else:
                ficha[campo] = valor
                citas[codigo, campo] = _descarte(dato, _OTRA_FORMA, cuerpo, m)

        for patron, h in _HALLAZGOS_RE:
            for m in patron.finditer(cuerpo):
                if _SIN_ESTO.search(cuerpo[: m.start()]):
                    if m.start() < len(suyo):
                        negados.add((codigo, h))
                    continue  # el informe dice que no lo hay
                corte = _CORTE.search(suyo, m.end())
                antes = suyo[: m.start()]
                motivo = titulo
                if m.start() >= len(suyo):
                    motivo = _DE_OTRA
                elif (_NIEGA.search(antes) or _CAMBIA.search(suyo) or _ES_LA_RAZON.search(antes)
                      or _YA_NO.search(suyo[m.end():].split("\n")[0]) or _NOTA.search(suyo, m.end())
                      or corte and _RESPUESTA.match(suyo, corte.end())
                      or h is Hallazgo.AUSENTE and (not _SOLO_LA_PIEZA.fullmatch(antes)
                                                    or "presente" in suyo.lower())
                      or not _es_dato_suelto(suyo, *m.span(), _CONOCIDO, _TRAS_HALLAZGO,
                                             _AL_LADO)):
                    motivo = _NO_SUELTO
                    if _NIEGA.search(antes) or _EN_DUDA.search(suyo):
                        negados.add((codigo, h))
                elif _RENGLON_SOLO.search(antes) and antes.rstrip(" \t\n•*-")[-1] not in ",:;" and (
                        en_la_fila or siguiente and not re.search(r"\w", siguiente)
                        and not re.search(r"\w", suyo[m.end():])):
                    motivo = _DE_OTRA
                if motivo:
                    dudosos.setdefault((codigo, h), _descarte(h.value, motivo, cuerpo, m))
                elif h not in ficha["hallazgos"]:
                    ficha["hallazgos"].append(h)
                    citas[codigo, h] = _descarte(h.value, _OTRA_FORMA, cuerpo, m)

    negados |= _desmentidos(text, "\n".join(suelto))
    ausentes = {c for c, h in dudosos if h is Hallazgo.AUSENTE} | {
        c for c, f in fichas.items() if Hallazgo.AUSENTE in f["hallazgos"]}
    for codigo, ficha in fichas.items():
        for campo, cosas in (("n_raices", "raíces"), ("n_conductos", "conductos")):
            valores = sorted(dichos.get((codigo, campo), ()))
            if ficha[campo] is not None and len(valores) > 1:
                ficha[campo] = None
                discards.append(Discard(f"{codigo}: {' y '.join(map(str, valores))} {cosas}",
                                        "el informe da dos números distintos"))
        for h in [h for h in ficha["hallazgos"] if {(codigo, h), ("", h)} & negados]:
            ficha["hallazgos"].remove(h)
            discards.append(Discard(f"{codigo}: {h.value}", "el informe lo dice y lo niega"))
        falta = Hallazgo.AUSENTE in ficha["hallazgos"]
        if falta and (len(ficha["hallazgos"]) > 1 or ficha["n_raices"] or ficha["n_conductos"]):
            ficha.update(n_raices=None, n_conductos=None, hallazgos=[])
            discards.append(Discard(f"{codigo}: ausente",
                                    "el informe la da por ausente y también dice lo que tiene"))
        elif not falta and ficha["hallazgos"] and (codigo, Hallazgo.AUSENTE) in dudosos:
            hallazgos, ficha["hallazgos"] = ficha["hallazgos"], []
            discards += [Discard(f"{codigo}: {h.value}", "no está claro si la pieza está")
                         for h in hallazgos]
    dudosos = {(c, h): d for (c, h), d in dudosos.items() if h not in fichas[c]["hallazgos"]}
    for codigo, ficha in fichas.items():
        visto = simple.get(codigo, {})
        for campo in _CAMPOS_ENTEROS:
            if ficha[campo] not in (None, visto.get(campo)):
                ficha[campo] = None
                discards.append(citas[codigo, campo])
        for h in [h for h in ficha["hallazgos"] if h not in visto.get("hallazgos", ())]:
            ficha["hallazgos"].remove(h)
            dudosos[codigo, h] = citas[codigo, h]
    faltan: dict[str, Discard] = {}
    previo = ""
    for r in filter(None, lector_local.lineas(text)):  # «Faltan:» puede llevar la lista debajo
        lista = previo.endswith(":") or _TITULO_FALTA.fullmatch(previo)
        for frase in lector_local.trozos(f"{previo} {r}" if lista else r):
            for x in lector_local.casillas(0, frase) if _FALTA.search(frase) else ():
                for c in (*x.piezas, *x.quiza):  # «Faltan del 14 al 16»
                    if c not in ausentes:
                        faltan.setdefault(c, Discard(f"{c}: ausente", _NO_SUELTO, frase))
        previo = r
    return Tabla({c: f for c, f in fichas.items() if any(f.values())}, discards, dudosos,
                 list(faltan.values()))


def extract_hallazgos_by_rules(text: str) -> dict[str, dict]:
    """`FDI → {n_raices, n_conductos, hallazgos}` de un informe tabulado por diente."""
    return lee_tabla(text).piezas


def _describe_discards(discards: list[Discard]) -> str:
    """Resumen legible de los descartes para el `detail` del resultado."""
    cabeza = "; ".join(str(d) for d in discards[:_MAX_DISCARDS_IN_DETAIL])
    resto = len(discards) - _MAX_DISCARDS_IN_DETAIL
    sufijo = f" (+{resto} más)" if resto > 0 else ""
    plural = "s" if len(discards) != 1 else ""
    return f"{len(discards)} hallazgo{plural} descartado{plural}: {cabeza}{sufijo}"


# --------------------------------------------------------------------------- #
# Backend LLM (structured output)
# --------------------------------------------------------------------------- #
_EXTRACTION_TOOL: dict[str, Any] = {
    "name": "registrar_dientes",
    "description": (
        "Registra, diente a diente, lo que el informe afirma explícitamente: el pH "
        "medido, la anatomía radicular y los hallazgos del vocabulario controlado. "
        "Incluye un diente solo si el informe dice algo de él, y omite los campos que "
        "ese diente no declare."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "dientes": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "fdi": {
                            "type": "string",
                            # El patrón no sustituye a `ontology.is_valid_fdi` —admite el
                            # 56, que no existe— pero impide lo que la validación no
                            # puede recuperar: la cadena vacía. Medido con un modelo
                            # local, que rellenaba `fdi=""` y hacía perder el diente
                            # entero; con el patrón, la decodificación restringida ya no
                            # deja construir ese token.
                            "pattern": "^[1-8][1-8]$",
                            "description": "Código ISO-FDI de dos dígitos, p. ej. '16'.",
                        },
                        "ph": {"type": "number", "minimum": 3.0, "maximum": 9.0},
                        "n_raices": {"type": "integer", "minimum": 1, "maximum": 5},
                        "n_conductos": {"type": "integer", "minimum": 1, "maximum": 8},
                        "hallazgos": {
                            "type": "array",
                            "items": {"type": "string", "enum": [h.value for h in Hallazgo]},
                            "description": (
                                "Vocabulario CERRADO. Lo que no esté en la lista se omite; "
                                "no se aproxima al término más parecido."
                            ),
                        },
                        "confianza": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                    },
                    "required": ["fdi", "confianza"],
                },
            }
        },
        "required": ["dientes"],
    },
}
"""Esquema de la tool: la barrera que impide que el modelo devuelva prosa.

`ph` dejó de ser obligatorio cuando el backend pasó a cubrir la anatomía: un informe
de CBCT con IA no mide pH, y exigirlo obligaba al modelo a inventarlo o a callarse el
diente entero. El vocabulario de `hallazgos` va como `enum` **generado desde
`Hallazgo`**, no copiado: añadir un término al contrato lo añade aquí sin tocar nada.
"""

_SYSTEM_PROMPT = (
    "Eres un extractor de datos de informes odontológicos. Devuelves únicamente lo "
    "que el informe afirma explícitamente. No infieres, no completas dientes que no "
    "aparecen y no conviertes notaciones dudosas: si un código dental es ambiguo, "
    "baja la confianza en vez de adivinar. Numeración ISO-FDI de dos dígitos.\n"
    "\n"
    "Reglas que se incumplen con más frecuencia:\n"
    "- Una negación no es un hallazgo. «Sin signos de caries» significa que NO hay "
    "caries: no la registres.\n"
    "- Un antecedente no es el estado actual. «Caries tratada en 2024, hoy "
    "restaurada» registra la restauración, no la caries.\n"
    "- El vocabulario de hallazgos es cerrado. Si el informe describe algo que no "
    "está en la lista —una fractura radicular, por ejemplo—, omítelo.\n"
    "- Omite el campo que el informe no declare. Un informe de CBCT no trae pH y uno "
    "de pH no trae anatomía radicular: devolverlos vacíos es correcto.\n"
    "- Un rango son varias piezas. «Dientes 16-18» son el 16, el 17 y el 18: "
    "enumera cada una por separado.\n"
    "- Si el informe usa otra numeración (Universal, Palmer) y no declara cuál, no "
    "la conviertas: omite el diente."
)
"""Las reglas del prompt salen de lo que el corpus mide que falla, no de la intuición.

Cada viñeta corresponde a una familia de `report_corpus.py` (negación, antecedente,
vocabulario, rango, notación ajena). Si mañana el corpus mide un fallo nuevo, la
viñeta se añade aquí y `scripts/eval_informes.py` dice si sirvió de algo.
"""


class LLMExtraction(NamedTuple):
    """Resultado del backend LLM: pH, campos clínicos **y lo que se cayó**."""

    findings: dict[str, tuple[float, float]]
    """`FDI → (pH, confianza)`."""
    clinicos: dict[str, dict[str, Any]]
    """`FDI → {n_raices, n_conductos, hallazgos}`, con los campos no declarados ausentes."""
    discards: list[Discard]
    confianza: dict[str, float] = {}
    """`FDI → confianza` de todo lo que se dice de la pieza, traiga pH o no."""


def _limite(campo: str) -> tuple[int, int]:
    """Rango que **el contrato** impone a un campo entero de `ClinicalAttributes`.

    Se lee de `model_fields` en vez de copiarse aquí: duplicar el 1–5 de las raíces
    crearía dos verdades que se separan en cuanto alguien toque una. La barrera del
    agente y la del contrato tienen que ser la misma o el agente deja pasar cosas que
    después revientan en `RegionalObservation`.
    """
    minimo = maximo = None
    for restriccion in ClinicalAttributes.model_fields[campo].metadata:
        minimo = getattr(restriccion, "ge", minimo)
        maximo = getattr(restriccion, "le", maximo)
    if minimo is None or maximo is None:  # pragma: no cover - el contrato los declara
        raise RuntimeError(f"`ClinicalAttributes.{campo}` no declara rango.")
    return int(minimo), int(maximo)


def _propuesta(item: Mapping[str, Any]) -> str:
    """La propuesta del modelo tal cual, para que el descarte diga qué se cayó."""
    return " ".join(f"{clave}={valor}" for clave, valor in item.items())


def _confianza(valor: object) -> float:
    return (
        min(1.0, max(0.0, float(valor)))  # type: ignore[arg-type]
        if isinstance(valor, int | float)
        else _LLM_CONFIDENCE_FALLBACK
    )


def valida_propuestas(items: Iterable[Mapping[str, Any]]) -> LLMExtraction:
    """Filtra lo que el modelo propone contra la ontología y el contrato.

    **Pura y sin red.** Toda la política del backend `llm` vive aquí, así que se
    prueba entera sin `anthropic` instalado y sin clave. Lo único que queda fuera es
    la llamada HTTP, que no tiene decisiones dentro.

    **Se valida campo a campo, no diente a diente.** Un informe que dice «Diente 16,
    3 raíces, pH 74» trae un valor malo y dos buenos; tumbar la pieza entera perdería
    los dos buenos. Cae solo el que falla, y cae **registrado**: que lo haya propuesto
    un LLM no es motivo para perderlo en silencio, igual que no lo es en el regex.

    **Por qué la validación no puede delegarse en Pydantic.** `ClinicalAttributes`
    también rechazaría `n_raices=9`, pero lanzando — y el envoltorio *fail-loud* del
    agente convertiría eso en un informe **entero** en `FAILED` y en cuarentena. Un
    valor implausible tiene que costar ese valor, no el documento.
    """
    findings: dict[str, tuple[float, float]] = {}
    clinicos: dict[str, dict[str, Any]] = {}
    discards: list[Discard] = []
    confianzas: dict[str, float] = {}

    for item in items:
        code = str(item.get("fdi", "")).replace(".", "")
        if not ontology.is_valid_fdi(code):
            discards.append(
                Discard(_propuesta(item), "código FDI inexistente (propuesto por el LLM)")
            )
            continue

        confianza = _confianza(item.get("confianza"))
        campos: dict[str, Any] = {}

        ph = item.get("ph")
        if isinstance(ph, int | float):
            valor = float(ph)
            if not ontology.PH.accepts(valor):
                discards.append(
                    Discard(
                        f"fdi={code} pH={valor:g}",
                        f"pH fuera del rango plausible "
                        f"({ontology.PH.minimum:g}–{ontology.PH.maximum:g})",
                    )
                )
            elif code in findings:
                discards.append(
                    Discard(f"fdi={code} pH={valor:g}", f"el diente {code} ya tenía un pH")
                )
            else:
                findings[code] = (valor, confianza)
        elif ph is not None:
            discards.append(Discard(f"fdi={code} pH={ph!r}", "el pH no es un número"))

        for campo in _CAMPOS_ENTEROS:
            propuesto = item.get(campo)
            if propuesto is None:
                continue
            minimo, maximo = _limite(campo)
            if not isinstance(propuesto, int) or isinstance(propuesto, bool):
                discards.append(
                    Discard(f"fdi={code} {campo}={propuesto!r}", f"{campo} no es un entero")
                )
            elif not minimo <= propuesto <= maximo:
                discards.append(
                    Discard(
                        f"fdi={code} {campo}={propuesto}",
                        f"{campo} fuera del rango del contrato ({minimo}–{maximo})",
                    )
                )
            else:
                campos[campo] = propuesto

        hallazgos: list[Hallazgo] = []
        for propuesto in item.get("hallazgos") or []:
            try:
                hallazgos.append(Hallazgo(str(propuesto)))
            except ValueError:
                discards.append(
                    Discard(
                        f"fdi={code} hallazgo={propuesto!r}",
                        "hallazgo fuera del vocabulario controlado",
                    )
                )
        if hallazgos:
            campos["hallazgos"] = hallazgos

        if campos:
            clinicos.setdefault(code, {}).update(campos)
        if campos or code in findings:
            confianzas[code] = min(confianza, confianzas.get(code, 1.0))

    return LLMExtraction(findings, clinicos, discards, confianzas)


def extract_by_llm(text: str, *, model: str = _LLM_MODEL) -> LLMExtraction:
    """Extrae con Claude (salida forzada por esquema) y valida lo que devuelve.

    Aquí no hay política: se llama al modelo y se delega en `valida_propuestas`, que
    es lo que decide qué entra. La separación es lo que permite probar el backend
    completo sin red — y lo que deja claro que el esquema de la tool no basta como
    barrera: el modelo puede respetarlo y aun así proponer un diente que no existe.
    """
    try:
        from anthropic import Anthropic
    except ImportError as exc:  # pragma: no cover - depende del extra `llm`
        raise RuntimeError(
            "El backend `llm` requiere el extra `llm` de `ingestion-agents` (anthropic)."
        ) from exc
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise RuntimeError("Falta ANTHROPIC_API_KEY para el backend `llm` del report-agent.")

    client = Anthropic()
    response = client.messages.create(
        model=model,
        max_tokens=4096,
        system=_SYSTEM_PROMPT,
        tools=[_EXTRACTION_TOOL],
        tool_choice={"type": "tool", "name": "registrar_dientes"},
        messages=[{"role": "user", "content": text}],
    )
    propuestas = [
        item
        for block in response.content
        if getattr(block, "type", None) == "tool_use"
        for item in block.input.get("dientes", [])  # type: ignore[union-attr]
    ]
    return valida_propuestas(propuestas)


# --------------------------------------------------------------------------- #
# Backend local: las reglas y un modelo de esta máquina leen el mismo informe
# --------------------------------------------------------------------------- #
class Leido(NamedTuple):
    """Lo que se lee de un informe por una misma vía."""

    piezas: dict[str, dict[str, Any]]
    """`FDI → campos de ClinicalAttributes`."""
    confianza: dict[str, float]
    derivation: Derivation
    model: str | None


def lee_en_local(text: str, *, model: str) -> tuple[list[Leido], list[Discard], list[str]]:
    """Las reglas leen los números y el modelo los hallazgos. Los de las reglas se cotejan.

    Un hallazgo es una transcripción si lo leen los dos y además el informe lo da suelto en su
    fila: «Diente 16 Signos de caries». Que coincidan no basta, porque dentro de una frase se
    equivocan en lo mismo: en «ausente en el informe anterior» los dos ven un diente que falta. Lo
    demás que lee el modelo entra declarado como inferido y con una confianza que lo manda a
    revisión. Lo que solo leen las reglas no entra: «sin caries» contiene «caries». Lo decide una
    persona.

    Lo tercero que devuelve es para esa persona: cada valor inferido con la frase de la que sale.
    """
    version = lector_local.version(model)
    hallazgos, rechazos = lector_local.lee(text, model)
    if lector_local.otra_numeracion(text):
        return [], [Discard(*r) for r in rechazos], []

    ph, descartes = extract_ph_by_rules(text)
    tabla = lee_tabla(text)
    de_reglas = {(pieza, h) for pieza, campos in tabla.piezas.items() for h in campos["hallazgos"]}
    orden = list(Hallazgo).index

    def ficha(leidos: set[tuple[str, Hallazgo]]) -> dict[str, dict[str, Any]]:
        return {pieza: {"hallazgos": sorted((h for p, h in leidos if p == pieza), key=orden)}
                for pieza in {p for p, _ in leidos}}

    transcrito = ficha(de_reglas & set(hallazgos))
    for pieza, campos in tabla.piezas.items():
        for campo in _CAMPOS_ENTEROS:
            if campos[campo] is not None:
                transcrito.setdefault(pieza, {})[campo] = campos[campo]
    for pieza, valor in ph.items():
        transcrito.setdefault(pieza, {})["ph"] = valor

    solo_modelo = sorted(set(hallazgos) - de_reglas)
    inferido = ficha(set(solo_modelo))
    return [
        Leido(transcrito, dict.fromkeys(transcrito, _RULES_CONFIDENCE),
              Derivation.DETERMINISTIC, None),
        Leido(inferido, dict.fromkeys(inferido, _LOCAL_CONFIDENCE), Derivation.INFERRED,
              f"local:{version}"),
    ], [
        *descartes, *tabla.discards,
        *(Discard(*r) for r in rechazos),
        *(Discard(f"{pieza}: {h.value}", "lo leen las reglas y el modelo no")
          for pieza, h in sorted((de_reglas | set(tabla.dudosos)) - set(hallazgos))),
    ], [f"{pieza}: {h.value} — «{hallazgos[pieza, h]}»"
        + (f" ({_OTRA_COSA})" if (d := tabla.dudosos.get((pieza, h))) and d.reason == _OTRA_COSA
           else "") for pieza, h in solo_modelo]


# --------------------------------------------------------------------------- #
# Agente
# --------------------------------------------------------------------------- #
def _sha256(ruta: Path) -> str:
    """El sha256 de un fichero, leido a trozos. Identifica sin poder identificar a nadie."""
    import hashlib

    h = hashlib.sha256()
    with Path(ruta).open("rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def _paginas_de_imagen(ruta: Path) -> str:
    """Que clase de fichero ilegible es, en una frase para el gate de revision humana."""
    try:
        from pypdf import PdfReader

        r = PdfReader(ruta)
        con_imagen = sum(1 for pg in r.pages if pg.images)
        if con_imagen:
            return (f"PDF escaneado: {len(r.pages)} pagina(s), {con_imagen} de imagen y "
                    "ninguna capa de texto. Necesita lectura humana o OCR")
        return f"PDF de {len(r.pages)} pagina(s) sin texto ni imagenes"
    except Exception:
        return "no se ha podido inspeccionar su estructura"


class ReportAgent(BaseIngestionAgent):
    """Ingiere el informe clínico y produce la capa dispersa de atributos por FDI."""

    name = "report-agent"
    version = "0.3.0"
    modality = Modality.REPORT
    support = Support.REGIONAL

    def __init__(
        self,
        *,
        backend: str = "rules",
        model: str | None = None,
        default_timestamp: datetime | None = None,
        quarantine_dir: str | Path | None = None,
    ) -> None:
        super().__init__(quarantine_dir=quarantine_dir)
        if backend not in _BACKENDS:
            raise ValueError(
                f"Backend desconocido: {backend!r} (usa {' o '.join(map(repr, _BACKENDS))})."
            )
        self.backend = backend
        self.model = model or {"llm": _LLM_MODEL, "local": lector_local.MODELO}.get(backend, "")
        self.default_timestamp = default_timestamp

    def _derivation(self) -> tuple[Derivation, str | None]:
        """El único agente de ingesta cuya respuesta depende de cómo se le construyó.

        `rules` es un patrón: reproducible y auditable leyendo el regex. Los otros dos
        son un modelo interpretando prosa, y el twin tiene que poder decir **cuál** —
        no es lo mismo `claude-sonnet-5` que un 7B local, y dentro de un año importará
        saber con cuál se ingirió este informe.
        """
        if self.backend == "rules":
            return Derivation.DETERMINISTIC, None
        return Derivation.INFERRED, f"{self.backend}:{self.model}"

    def _lee(self, text: str) -> tuple[list[Leido], list[Discard], list[str]]:
        """Quién lee el informe. El pH y los hallazgos los lee siempre el mismo."""
        if self.backend == "local":
            return lee_en_local(text, model=self.model)
        if self.backend == "llm":
            con_confianza, clinicos, discards, confianza = extract_by_llm(text, model=self.model)
            ph = {code: valor for code, (valor, _) in con_confianza.items()}
        elif lector_local.dice_otra_numeracion(text):
            return [], [Discard(lector_local.TODAS, "el informe dice que numera a la americana, "
                                "que no es FDI: no se ha leído")], []
        else:
            ph, discards = extract_ph_by_rules(text)
            clinicos, mas, dudosos, faltan = lee_tabla(text)
            discards += [*mas, *dudosos.values(), *faltan]
            confianza = dict.fromkeys(set(ph) | set(clinicos), _RULES_CONFIDENCE)
        piezas = {code: {"ph": ph.get(code), **clinicos.get(code, {})} for code in confianza}
        return [Leido(piezas, confianza, *self._derivation())], discards, []

    def _ingest(self, source: Path) -> IngestionOutput:
        text = extract_text(source)
        leido_por_ocr, estorbo_ocr = False, ""
        if not text.strip() and source.suffix.lower() == ".pdf":
            # ⚠️ **El OCR va aqui y no dentro de `extract_text`.** Fundirlos haria que el
            # resto del agente no pudiera distinguir lo que el generador del PDF escribio de
            # lo que un motor leyo de unos pixeles, y esa distincion es la que sostiene la
            # confianza que se declara mas abajo.
            try:
                text = ocr_pdf(source)
                leido_por_ocr = bool(text.strip())
            except OcrNoDisponible as exc:
                estorbo_ocr = f" No se ha intentado OCR: {exc}"
            except (subprocess.CalledProcessError, OSError) as exc:
                estorbo_ocr = f" El OCR fallo: {type(exc).__name__}"
        if not text.strip():
            # ⚠️ **Ni la ruta ni el nombre: el HASH.** Este mensaje acaba en
            # `review.reasons` y de ahi dentro del `.uos`. Primero iba la ruta entera, que
            # lleva el directorio del paciente; se cambio al nombre del fichero, y eso
            # tampoco vale — en un caso real uno de los informes se llama
            # `APELLIDOS_NOMBRE_Informe_...pdf`. Un nombre de fichero clinico es dato del
            # paciente tan a menudo como no lo es, y no hay forma de saber cual toca.
            #
            # El hash identifica el fichero sin poder llevar nada dentro, que es el mismo
            # razonamiento por el que un asset externo se nombra `sha256:<hex>` en vez de
            # con su ruta. Quien tenga el fichero delante lo reconoce; quien solo tenga el
            # contenedor, no puede sacar de ahi un nombre.
            # ⚠️ **Y se dice QUE clase de fichero es, no solo que fallo.** «No contiene
            # texto extraible» se lee como «esta corrupto», y en la carpeta de una clinica
            # casi nunca lo esta: es un PDF escaneado. Sobre este caso, el que fallaba
            # resulto ser el PASAPORTE DE IMPLANTES —tres implantes con su posicion FDI, su
            # fecha, su marca y su numero de lote, escritos a mano sobre un formulario
            # escaneado a 1600x2293—. Dato clinico de primer orden que se estaba tirando
            # como si fuera basura. Decir «N paginas de imagen» convierte un fallo en una
            # tarea para el gate de revision humana.
            raise ValueError(
                "El informe no contiene texto extraíble: "
                f"sha256:{_sha256(source)[:16]}{Path(source).suffix} — "
                f"{_paginas_de_imagen(source)}. El documento se identifica por ese "
                "`sha256` en el manifiesto" + estorbo_ocr
            )

        # La fecha del informe manda: una observación regional es un punto de la
        # serie temporal del paciente, y fecharla mal desordena la evolución.
        timestamp = (
            report_date(text)
            or self.default_timestamp
            or datetime.fromtimestamp(source.stat().st_mtime, tz=UTC)
        )

        # Los informes de CBCT con IA no traen pH: traen anatomía radicular y hallazgos.
        # No compiten con el pH —son otro campo del mismo `ClinicalAttributes`— y un
        # informe puede traer los dos, uno o ninguno. Lo que cambia con el backend es
        # **quién los lee**. Antes salían siempre del regex, también con `backend="llm"`:
        # el modelo quedaba enchufado al campo tabulado (el pH, que el patrón ya cubre) y
        # ausente del que viene en prosa, que es donde el regex baja al 43,5 %.
        # Medido en `scripts/eval_informes.py` sobre `report_corpus.py`.
        lecturas, discards, para_revisar = self._lee(text)
        if _ERRATAS.search(text):
            discards.append(Discard(lector_local.TODAS, "el informe corrige algo, y puede ser "
                                    "cualquier dato"))

        # Y lo que el contrato NO interpreta. Va aparte de `findings`/`clinicos` porque no
        # es por diente y porque no está validado contra ningún rango clínico nuestro: lo
        # único que lo acota es el intervalo que el propio informe imprime. Ver `Medida`.
        medidas = [
            # `derivation` explícito y no el del agente: los índices los saca
            # `extract_medidas_by_rules` **con los tres backends**, así que un informe
            # ingerido con modelo llevaría índices marcados como inferidos sin serlo.
            # El campo existe para no mentir, y mentiría en el sentido contrario.
            Medida(
                **m,
                provenance=self._provenance(
                    source,
                    confidence=_RULES_CONFIDENCE,
                    derivation=Derivation.DETERMINISTIC,
                ),
            )
            for m in extract_medidas_by_rules(text)
        ]

        observations = [
            RegionalObservation(
                region_id=code,
                attributes=ClinicalAttributes(**leido.piezas[code]),
                timestamp=timestamp,
                provenance=self._provenance(
                    source, leido.confianza[code],
                    derivation=leido.derivation, model=leido.model,
                ),
            )
            for leido in lecturas
            for code in sorted(leido.piezas)
        ]

        # Un informe del que no se extrae nada no es un éxito vacío: puede ser un
        # PDF escaneado sin OCR o un formato inesperado. Se declara con confianza
        # baja para que el gate de human-in-the-loop lo pare.
        agent_confidence = min(
            (o.provenance.confidence for o in observations),
            default=_RULES_CONFIDENCE if medidas else 0.0,
        )

        # Y un informe del que se extrae *parte* tampoco lo es. Si algo se
        # descartó, el informe decía algo que el twin no recoge: la confianza baja
        # por debajo del umbral del gate para que lo mire una persona y decida si
        # era un error de tecleo del clínico o un dato que hay que recuperar.
        motivos = (
            []
            if (observations or medidas)
            else ["No se extrajo ningún hallazgo regional del informe."]
        )
        # Un índice fuera del rango que el propio informe declara es lo más accionable que
        # sale de aquí, y el agente **no lo interpreta**: lo repite. Decir «TORS 89,34 con
        # normal 90-100» no es un diagnóstico, es leer el documento en voz alta.
        anomalas = [m for m in medidas if m.fuera_de_rango]
        if anomalas:
            motivos.append(
                f"{len(anomalas)} de {len(medidas)} índice(s) fuera del rango que el "
                "propio informe declara: "
                + ", ".join(
                    f"{m.nombre} {m.valor:g}{m.unidad} (normal "
                    f"{m.normal_min:g}-{m.normal_max:g})" for m in anomalas
                )
            )
        if discards:
            agent_confidence = min(agent_confidence, _DISCARD_CONFIDENCE)
            motivos.append(_describe_discards(discards))
        # ⚠️ **Y que el texto venga de un OCR se declara SIEMPRE**, aunque de el se haya
        # sacado todo. Un numero de lote de implante mal leido —un 8 por un 6— es un fallo
        # de trazabilidad que nadie detecta leyendo el `.uos`, porque el dato esta ahi y
        # parece bueno. Bajar la confianza por debajo del umbral es lo que hace que una
        # persona compare contra el documento, que viaja en el propio contenedor.
        if leido_por_ocr:
            agent_confidence = min(agent_confidence, _OCR_CONFIDENCE)
            motivos.append(
                "El informe no traia capa de texto y se leyo por OCR: lo extraido es una "
                "lectura de pixeles con error, no lo que el documento dice. Hay que "
                "cotejarlo con el original, que viaja en el contenedor por su `sha256`."
            )

        if leido_por_ocr:
            # OCR is model output even when regex reads the recognised text afterwards.
            # Approval must preserve that origin rather than laundering it into transcription.
            valores: list[RegionalObservation | Medida] = [*observations, *medidas]
            for value in valores:
                model = value.provenance.model
                value.provenance = Provenance(**{
                    **value.provenance.model_dump(),
                    "derivation": Derivation.INFERRED,
                    "model": "ocr:tesseract" + (f"|{model}" if model else ""),
                    "confidence": min(value.provenance.confidence, _OCR_CONFIDENCE),
                })
        outcome = self._success(
            source,
            confidence=agent_confidence,
            regional=observations,
            medidas=medidas,
            detail=" ".join(motivos) if motivos else None,
            para_revisar=[*para_revisar, *(d.con_frase() for d in discards)],
        )
        if leido_por_ocr and outcome.provenance is not None:
            model = outcome.provenance.model
            outcome.provenance = Provenance(**{
                **outcome.provenance.model_dump(), "derivation": Derivation.INFERRED,
                "model": "ocr:tesseract" + (f"|{model}" if model else ""),
            })
        return outcome

    def _provenance(
        self, source: Path, confidence: float = 1.0, *,
        derivation: Derivation | None = None, model: str | None = None,
    ) -> Provenance:
        provenance = super()._provenance(
            source, confidence, derivation=derivation, model=model,
        )
        if not source.is_file():
            # A failed ingestion still needs a provenance record, without inventing a hash.
            return provenance
        return provenance.model_copy(update={"source_file": f"sha256:{_sha256(source)}"})
