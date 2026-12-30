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
suelo medible contra el que comparar al LLM, y ya está medido: **100 % en informes
tabulados, 60,9 % en prosa** y ningún valor falso sobre el corpus de `report_corpus.py`.
Ese reparto es el que decide dónde vale la pena gastar una llamada al modelo.

**Un dato solo entra si el informe lo da suelto**: «pH 5,2», «3 raíces», «caries». Dentro
de una frase puede querer decir otra cosa («lesión en dos raíces», «sin caries»), así que
se descarta y lo decide una persona. Ver `_es_dato_suelto`.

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
# reconoce TODO lo que la frase dice antes de él, y lo que lo sigue hasta la coma. Si hay una
# palabra que no está aquí, lo decide una persona.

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
    rf"|\b(?P<cuantos>{_NUMERO})\s+(?P<cosa>{_COSA})\b", re.IGNORECASE)

_HALLAZGOS_RE: tuple[tuple[re.Pattern[str], Hallazgo], ...] = (
    (re.compile(r"\bausente\b", re.I), Hallazgo.AUSENTE),
    (re.compile(r"\bcaries\b", re.I), Hallazgo.CARIES),
    (re.compile(r"\brestauraci[óo]n\b", re.I), Hallazgo.RESTAURACION),
    (re.compile(r"c[áa]lculo\s+pulpar", re.I), Hallazgo.CALCULO_PULPAR),
    (re.compile(r"p[ée]rdida\s+de\s+hueso\s+periodontal", re.I),
     Hallazgo.PERDIDA_OSEA_PERIODONTAL),
    (re.compile(r"aparato\s+de\s+ortodoncia", re.I), Hallazgo.APARATO_ORTODONCICO),
)


def _solo(*que: str, signos: str = r"[\s,.;:()\[\]|/#•·□–—-]|\*\s") -> re.Pattern[str]:
    """Un patrón para un texto donde no hay más que eso, espacios y puntuación."""
    # `*+` no vuelve atrás: un informe largo no puede hacer que tarde una eternidad.
    return re.compile(rf"(?:{signos}|{'|'.join(que)})*+", re.IGNORECASE)


_RELLENO = (
    r"\b(?:el|la|un|una|su|se|ha|con|y|e|tiene|presenta|muestra|da|marca|registra|mide|midi[óo]"
    r"|medido|registr[óo]|obtuvo|diente|pieza|elemento|primer|segundo|tercer|molar|premolar|incisivo"
    r"|canino|central|lateral|superior|inferior|derecho|izquierdo)\b")
_COMO_ES = (
    r"\b(?:en|del?|presente|suave|leve|ligera|incipiente|moderad[oa]|sever[oa]|grave|avanzad[oa]"
    r"|dentina|esmalte|oclusal|mesial|distal|vestibular|lingual|palatin[oa]|cervical|interproximal"
    r"|furca|boca|banda|brackets?|composite|amalgama)\b")
# Alrededor de una cuenta no vale ni un «en»: «caries en dos raíces» no dice cuántas tiene.
_CUENTAS = _solo(_RELLENO, _CUENTA_RE.pattern, _PH_RE.pattern)
# Detrás de un hallazgo no valen los dos puntos ni una casilla: «Caries: », «Caries [ ]».
_TRAS_HALLAZGO = _solo(_COMO_ES, r"\bla\b", signos=r"[\s.)]|\((?=\w)")
# «Ausente» no está: una pieza que falta no tiene raíces, ni pH, ni caries.
_CONOCIDO = _solo(
    _RELLENO, _COMO_ES, _CUENTA_RE.pattern, _PH_RE.pattern, rf"\bfecha:?\s*{_DATE_RE.pattern}",
    r"\b(?:san[oa]|signos)\b", r"\b(?:sin\s+(?:signos\s+de\s+)?)?(?:hallazgos|"
    + "|".join(p.pattern for p, h in _HALLAZGOS_RE if h is not Hallazgo.AUSENTE) + r")\b")
_CORTE = re.compile(
    r"(?<!\d),|,(?!\d)|[;•·|\t\n]|[.!?](?!\d)|\s[-–—]\s(?!\d)|\s/\s(?!\d)| {2,}")

_EN_DUDA = re.compile(
    r"\?|\bcorrecci[óo]n|\bcorri[jg]|\brectific|\bperd[óo]n\b|\berrata|\ben realidad\b"
    r"|\bdudos|\bsin confirmar|\bno se (?:aprecia|ve|distingue)\b|\bno valorable|\bfiable"
    r"|\banulad|\baproximad", re.IGNORECASE)
# Las raíces de un diente no cambian. Su pH y sus caries sí, y un pH puede ser el de otra cosa.
_CAMBIA = re.compile(r"\b(?:hoy|ahora|actual\w*|tratad\w*|curad\w*|saliva\w*|gel|colutorio|enjuague"
                     r"|agua)\b", re.IGNORECASE)
_NIEGA = re.compile(r"\b(?:sin|ni|no)\b[^.;\n]*$", re.IGNORECASE)
_SIN_ESTO = re.compile(r"\bsin\s+(?:signos\s+de\s+)?$", re.IGNORECASE)
# La casilla de al lado, si en vez de otro dato es la respuesta: «Caries | No», «Caries | | …».
_RESPUESTA = re.compile(
    r"\s*(?:\||(?:no|s[ií]|x|0)\b|negativ|ningun|[-–—]\s*(?:$|\n))", re.IGNORECASE)
# Y detrás de un pH, si es otro número: «pH 5,4 | 6,8» son dos medidas.
_OTRO_NUMERO = re.compile(rf"\s*\d[\d.,]*+(?!\s*{_COSA})", re.IGNORECASE)

# El título bajo el que va también cambia un dato: lo del plan de tratamiento aún no ha pasado.
_OTRO_APARTADO = re.compile(
    r"plan de tratamiento|^\W*(?:plan|tratamientos?)\W*$|presupuesto|recomendaci|antecedente"
    r"|\btratamientos? (?:propuest|recomendad|previst|a realizar)|\bpendiente|\bpr[óo]xim"
    r"|\b(?:a|por) (?:tratar|hacer)\b"
    r"|\b(?:visita|informe|control|estudio|registro|situaci[óo]n|exploraci[óo]n) (?:anterior|previ)"
    r"|\bde referencia\b|valores normales|\bobjetivo|\bejemplo|\bleyenda|\bsaliva", re.IGNORECASE)
_ESTE_APARTADO = re.compile(
    r"hallazgo|exploraci|an[áa]lisis|resultado|examen|odontograma|medici|\bactual|diagn[óo]stic"
    r"|\binforme\b", re.IGNORECASE)

_ERRATAS = re.compile(r"\bfe de erratas\b|\bdonde (?:dice|pone)\b|\bdebe decir\b", re.IGNORECASE)

_NO_SUELTO = "la frase no lo da como un dato suelto"
_DE_OTRA = "puede ser de otra pieza"
_OTRA_COSA = "va bajo un título que habla de otra cosa"


def _titulo(linea: str) -> str:
    """La línea, si hace de título, o nada. «Antecedentes: ninguno» no lo es: ya dice lo suyo."""
    if codigos := lector_local.codigos_de(linea):  # «Plan de tratamiento: Diente 16, corona»
        linea = re.sub(r"(?<=:)[^:]*$", "", linea[: codigos[0][0]])
        return linea if linea.endswith(":") else ""
    linea = linea.strip()
    return "" if len(linea) > 80 or linea.endswith(".") or ":" in linea[:-1] else linea


def _en_otro_apartado(antes: Sequence[str]) -> bool:
    """Si el último título de esas líneas anuncia un plan, un antecedente o una referencia."""
    for titulo in map(_titulo, reversed(antes)):
        if _OTRO_APARTADO.search(titulo):
            return True
        if _ESTE_APARTADO.search(titulo):
            return False
    return False


def _es_dato_suelto(frase: str, ini: int, fin: int, antes: re.Pattern[str] = _CONOCIDO,
                    despues: re.Pattern[str] = _CONOCIDO) -> bool:
    """Si se reconoce lo que acompaña a `frase[ini:fin]`: antes, todo; después, hasta la coma.

    Antes no corta nada. En «Mancha blanca en la 36. Saliva: pH 6,8» lo que cambia el dato está al
    otro lado del punto. `antes` y `despues` son lo que se admite en su misma parte de la frase.
    """
    cortes = [m.span() for m in _CORTE.finditer(frase)]
    desde = max((b for _, b in cortes if b <= ini), default=0)
    hasta = min((a for a, _ in cortes if a >= fin), default=len(frase))
    return bool(_CONOCIDO.fullmatch(frase, 0, desde) and antes.fullmatch(frase, desde, ini)
                and despues.fullmatch(frase, fin, hasta) and not _EN_DUDA.search(frase))


# Lo que puede ir justo delante de un número para que sea una pieza. En «muestra 12» no lo es.
_ANTES_DE_PIEZA = re.compile(
    r"(?:(?:^|[^\w\s])\s*|\b(?:el|la|en|del?|diente|pieza|elemento|molar|premolar|incisivo|canino"
    r"|superior|inferior|derecho|izquierdo)\s+)$", re.IGNORECASE)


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
    americana = lector_local.otra_numeracion(text)

    lineas = lector_local.lineas(text)
    for n, frase in ((n, f) for n, linea in enumerate(lineas) for f in lector_local.trozos(linea)):
        codigos = lector_local.codigos_de(frase)
        tapada = frase  # sin la pieza, para mirar qué hay alrededor
        for ini, fin, _ in codigos:
            tapada = tapada[:ini] + "□" * (fin - ini) + tapada[fin:]
        piezas = sorted({c for *_, c in codigos})
        for m in _PH_RE.finditer(frase):
            value = float(m.group(1).replace(",", "."))
            de_quien = f"{piezas[0]}: " if len(piezas) == 1 else ""
            # En «pH 5,8 en la 36» la pieza va detrás, y con ella acaba el dato.
            hasta = max([m.end(), *(fin for _, fin, _ in codigos)])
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
            elif _CAMBIA.search(frase) or corte and _OTRO_NUMERO.match(
                    tapada, corte.end()) or not (
                    _ANTES_DE_PIEZA.search(frase[: codigos[0][0]])
                    and _CONOCIDO.fullmatch(tapada, m.end(), hasta)
                    and _es_dato_suelto(tapada, m.start(), hasta)):
                motivo = _NO_SUELTO
            elif _en_otro_apartado(lineas[:n]):
                motivo = _OTRA_COSA
            elif piezas[0] in found:
                motivo = "el diente ya tenía un pH en el informe"
            if motivo:
                discards.append(Discard(f"{de_quien}pH {value:g}", motivo, frase))
            else:
                found[piezas[0]] = value

    return RuleExtraction(found, discards)


# --------------------------------------------------------------------------- #
# Informes de CBCT con IA: anatomía radicular y hallazgos por pieza
# --------------------------------------------------------------------------- #
# Estos informes NO traen pH — que era lo único que la capa regional sabía recoger — y sí
# traen, línea a línea, «Diente 16 Diente, 3 raíces, 4 canales, Signos de caries». Es
# exactamente el soporte regional del contrato, en un formato que el extractor de pH no
# ve. Sin esto, un informe con hallazgos de 28 piezas se ingería con 0 observaciones.
_DIENTE_RE = re.compile(
    r"\b(?:Diente|DIENTE)\s+(\d{2})(?!\d)(.*?)(?=\b(?:Diente|DIENTE)\s+\d{2}(?!\d)|\Z)", re.S)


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


def _descarte(que: str, motivo: str, codigo: str, cuerpo: str, m: re.Match[str]) -> Discard:
    """El descarte de un dato de esa pieza, con lo que el informe dice de ella hasta ahí."""
    cita = " ".join(f"Diente {codigo}{cuerpo[: m.end() + 80]}".split())[-200:]
    return Discard(f"{codigo}: {que}", motivo, cita)


def lee_tabla(text: str) -> Tabla:
    """Raíces, conductos y hallazgos de un informe tabulado por diente.

    El texto se parte en bloques por el marcador `Diente NN`, no línea a línea: el PDF
    corta descripciones largas a mitad («…Signos de caries (Dentina,» + salto), y un
    extractor por líneas perdería el resto del hallazgo sin avisar.

    Un número o un hallazgo entra si es de esa pieza y el informe lo da como un dato suelto. Si el
    informe se contradice —dos números distintos, una pieza ausente con raíces—, no se elige.
    """
    text = re.sub(r"(?<!\n)\n[ \t]*(?=[a-zñáéíóú(])", " ", text)  # las líneas que corta el PDF
    fichas: dict[str, dict[str, Any]] = {}
    discards: list[Discard] = []
    dudosos: dict[tuple[str, Hallazgo], Discard] = {}
    dichos: dict[tuple[str, str], set[int]] = {}
    for bloque in _DIENTE_RE.finditer(text):
        codigo, cuerpo = bloque.groups()
        if not ontology.is_valid_fdi(codigo):
            continue
        # Lo que dice de esta pieza: hasta un párrafo nuevo o hasta que nombra otra. El signo que
        # queda al final no se reconoce, para que en «caries en la 37» no sea de esta.
        suyo = re.split(r"\n[ \t]*\n", cuerpo, maxsplit=1)[0]
        if otras := lector_local.codigos_de(suyo):
            suyo = suyo[: otras[0][0]] + "¿"
        titulo = _OTRA_COSA if _en_otro_apartado(text[: bloque.start()].splitlines()) else ""
        ficha = fichas.setdefault(codigo, {"n_raices": None, "n_conductos": None, "hallazgos": []})

        for m in _CUENTA_RE.finditer(cuerpo):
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
            elif not _es_dato_suelto(suyo, *m.span(), _CUENTAS, _CUENTAS):
                motivo = _NO_SUELTO
            if motivo:
                discards.append(_descarte(" ".join(m[0].split()), motivo, codigo, cuerpo, m))
            else:
                ficha[campo] = valor

        for patron, h in _HALLAZGOS_RE:
            for m in patron.finditer(cuerpo):
                if _SIN_ESTO.search(cuerpo[: m.start()]):
                    continue  # el informe dice que no lo hay
                corte = _CORTE.search(suyo, m.end())
                motivo = titulo
                if m.start() >= len(suyo):
                    motivo = _DE_OTRA
                elif (_NIEGA.search(cuerpo[: m.start()]) or _CAMBIA.search(suyo)
                      or corte and _RESPUESTA.match(suyo, corte.end())
                      or not _es_dato_suelto(suyo, *m.span(), _CONOCIDO, _TRAS_HALLAZGO)):
                    motivo = _NO_SUELTO
                if motivo:
                    dudosos.setdefault(
                        (codigo, h), _descarte(h.value, motivo, codigo, cuerpo, m))
                elif h not in ficha["hallazgos"]:
                    ficha["hallazgos"].append(h)

    for codigo, ficha in fichas.items():
        for campo, cosas in (("n_raices", "raíces"), ("n_conductos", "conductos")):
            valores = sorted(dichos.get((codigo, campo), ()))
            if ficha[campo] is not None and len(valores) > 1:
                ficha[campo] = None
                discards.append(Discard(f"{codigo}: {' y '.join(map(str, valores))} {cosas}",
                                        "el informe da dos números distintos"))
        if Hallazgo.AUSENTE in ficha["hallazgos"] and (
                len(ficha["hallazgos"]) > 1 or ficha["n_raices"] or ficha["n_conductos"]):
            ficha.update(n_raices=None, n_conductos=None, hallazgos=[])
            discards.append(Discard(f"{codigo}: ausente",
                                    "el informe la da por ausente y también dice lo que tiene"))
    dudosos = {(c, h): d for (c, h), d in dudosos.items() if h not in fichas[c]["hallazgos"]}
    return Tabla({c: f for c, f in fichas.items() if any(f.values())}, discards, dudosos)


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

    Un hallazgo es una transcripción si lo leen los dos y además el informe lo da como un dato
    suelto: «Diente 16, caries». Que coincidan no basta, porque dentro de una frase se equivocan
    en lo mismo: en «ausente en el informe anterior» los dos ven un diente que falta. Lo demás que
    lee el modelo entra declarado como inferido y con una confianza que lo manda a revisión. Lo que
    solo leen las reglas no entra: «sin caries» contiene «caries». Lo decide una persona.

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
            return [], [Discard("todas las piezas", "el informe dice que numera a la americana, "
                                "que no es FDI: no se ha leído")], []
        else:
            ph, discards = extract_ph_by_rules(text)
            clinicos, mas, dudosos = lee_tabla(text)
            discards += [*mas, *dudosos.values()]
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
        # ausente del que viene en prosa, que es donde el regex baja al 61%.
        # Medido en `scripts/eval_informes.py` sobre `report_corpus.py`.
        lecturas, discards, para_revisar = self._lee(text)
        if _ERRATAS.search(text):
            discards.append(Discard("todo el informe", "corrige algo, y puede ser cualquier dato"))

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
