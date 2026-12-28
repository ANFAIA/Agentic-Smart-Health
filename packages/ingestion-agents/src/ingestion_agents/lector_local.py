"""Leer un informe en prosa con un modelo que corre en esta máquina.

Los patrones de `report_agent` leen casi todo lo que viene en tabla y menos de la mitad de lo
que viene en prosa. Aquí lee un modelo de lenguaje, y el informe no sale de la máquina: la
prosa es la única modalidad donde un nombre puede estar en cualquier frase.

**El modelo propone y el código decide.** Por cada hallazgo el modelo tiene que copiar la frase
del informe que lo dice y nombrar las piezas. `valida_lectura` lo rechaza si:

- la frase no está en el informe, palabra por palabra;
- la frase no nombra la pieza, con su número o dentro de un tramo escrito («del 33 al 43»);
- la pieza, el hallazgo o el valor no existen en el vocabulario.

Lo que el informe solo sospecha («posible caries») no entra como hallazgo: el contrato no tiene
dónde guardar la duda y quien lo leyera la tomaría por un hecho. Sale como descarte con su
motivo, que es lo que ve la persona que revisa. Igual con todo lo rechazado: nada se pierde en
silencio.

La cita no protege de que el modelo entienda mal una frase real, por ejemplo una negación. Eso
es lo que mide `scripts/benchmark_informes.py`.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from collections.abc import Iterable, Mapping
from typing import Any, NamedTuple
from urllib.parse import urlsplit

from core_schemas import Hallazgo

from ingestion_agents import ontology

SERVIDOR = "http://127.0.0.1:11434"
"""Donde escucha Ollama. Se cambia con `OLLAMA_HOST`, y solo vale una dirección de esta máquina."""

MODELO = "qwen3.5:9b"
"""El modelo que se usa si no se dice otro."""

CONTEXTO = 8192
"""Tokens de contexto. Va explícito porque el servidor recorta sin avisar lo que no cabe."""

CERTEZAS = ("afirmado", "dudoso")

_PIEZA = {"type": "string", "pattern": "^[1-8][1-8]$"}
_CITA = {"type": "string", "description": "La frase del informe, copiada tal cual."}

ESQUEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "hallazgos": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "cita": _CITA,
                    "hallazgo": {"type": "string", "enum": [h.value for h in Hallazgo]},
                    "piezas": {"type": "array", "items": _PIEZA},
                    "certeza": {"type": "string", "enum": list(CERTEZAS)},
                },
                "required": ["cita", "hallazgo", "piezas", "certeza"],
            },
        },
        "anatomia": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "cita": _CITA,
                    "pieza": _PIEZA,
                    "n_raices": {"type": ["integer", "null"]},
                    "n_conductos": {"type": ["integer", "null"]},
                },
                "required": ["cita", "pieza", "n_raices", "n_conductos"],
            },
        },
        "ph": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"cita": _CITA, "pieza": _PIEZA, "ph": {"type": "number"}},
                "required": ["cita", "pieza", "ph"],
            },
        },
    },
    "required": ["hallazgos", "anatomia", "ph"],
}
"""La forma de la respuesta, que el servidor impone. La cita va primero a propósito: el modelo
copia lo que lee antes de interpretarlo."""

INSTRUCCIONES = """\
Lees informes dentales, en español, italiano o inglés, y copias a una ficha lo que dicen de cada \
pieza. No diagnosticas y no completas lo que falta.

La numeración es FDI: dos cifras, la primera es el cuadrante. «16-15-24» son tres piezas. «Del 33 \
al 43» es un tramo: 33, 32, 31, 41, 42 y 43.

HALLAZGOS
- ausente: la pieza falta en la boca (ausencia, agenesia, extraída, perdida).
- restauracion: empaste, obturación, reconstrucción, incrustación, corona protésica o puente \
apoyado en la pieza.
- caries: lesión de caries actual.
- calculo_pulpar: calcificación dentro de la pulpa.
- perdida_osea_periodontal: pérdida de hueso alrededor de la pieza.
- aparato_ortodoncico: bracket, banda, botón, attachment o ferulización pegados a la pieza.

REGLAS
1. En `cita` copias la frase del informe letra por letra, sin traducir ni corregir.
2. En `piezas` solo van números escritos en esa frase, o los de un tramo escrito en ella. Si la \
frase dice «los molares» sin número, no la registres.
3. Una negación no es un hallazgo: «sin caries en el 26» no se registra.
4. Lo pasado y resuelto no es lo actual: «caries tratada en 2024» es una restauración, no una \
caries.
5. `certeza` es «dudoso» si la frase duda: posible, podría, sospecha, parece, vigilar, forse, \
potrebbe, possible. Si lo afirma, «afirmado».
6. Lo que no está en la lista no se registra ni se cambia por lo más parecido: recesiones, \
sellados, pigmentaciones, rotaciones, piezas incluidas o sin erupcionar, mordidas cruzadas.
7. «Ausencia» de otra cosa no es una pieza ausente: «en ausencia de mordida cruzada en el 12» no \
dice que falte el 12.
8. `anatomia` y `ph` solo si el informe da el número de raíces, de conductos o el pH de una pieza.

Si el informe no dice nada de esto, devuelve las tres listas vacías."""


# --------------------------------------------------------------------------- #
# La barrera
# --------------------------------------------------------------------------- #
_ARCADAS = (
    [f"1{p}" for p in range(8, 0, -1)] + [f"2{p}" for p in range(1, 9)],
    [f"4{p}" for p in range(8, 0, -1)] + [f"3{p}" for p in range(1, 9)],
    [f"5{p}" for p in range(5, 0, -1)] + [f"6{p}" for p in range(1, 6)],
    [f"8{p}" for p in range(5, 0, -1)] + [f"7{p}" for p in range(1, 6)],
)
_CODIGO = re.compile(r"(?<!\d)(?:([1-8])\.?([1-8])|([1-8][1-8])([1-8][1-8]))(?!\d)")
"""Un código FDI, con o sin punto, o dos pegados («1322»), que es como sale una errata."""
_HASTA = re.compile(r"\b(?:a|al|all|hasta|fino|to|through)\b", re.IGNORECASE)
_GUION = re.compile(r"\s*[-–]\s*")
_SIGNOS = str.maketrans("’‘“”–—", "''\"\"--")


def _llano(texto: str) -> str:
    """El texto sin diferencias de mayúsculas, espacios, comillas ni guiones."""
    return " ".join(texto.translate(_SIGNOS).lower().split())


def _tramo(a: str, b: str) -> list[str]:
    """Las piezas de `a` a `b` siguiendo la arcada, o nada si no son de la misma."""
    for arcada in _ARCADAS:
        if a in arcada and b in arcada:
            i, j = sorted((arcada.index(a), arcada.index(b)))
            return arcada[i:j + 1]
    return []


def piezas_nombradas(cita: str) -> set[str]:
    """Las piezas que una frase nombra: las escritas y las de un tramo escrito en ella.

    Un guion solo es un tramo si une dos números sueltos («dientes 16-18»). En una lista
    («16-15-24») separa, y tomarlo por un tramo dejaría pasar piezas que nadie nombró.
    """
    codigos = [(m.start(), m.end(), c) for m in _CODIGO.finditer(cita)
               for c in ([m[1] + m[2]] if m[1] else [m[3], m[4]]) if ontology.is_valid_fdi(c)]
    nombradas = {c for *_, c in codigos}
    for k, ((_, fin, a), (inicio, _, b)) in enumerate(zip(codigos, codigos[1:], strict=False)):
        entre = cita[fin:inicio]
        en_lista = any(
            _GUION.fullmatch(cita[codigos[i][1]:codigos[i + 1][0]])
            for i in (k - 1, k + 1) if 0 <= i < len(codigos) - 1
        )
        if _HASTA.search(entre) or (_GUION.fullmatch(entre) and not en_lista):
            nombradas.update(_tramo(a, b))
    return nombradas


class Rechazo(NamedTuple):
    """Algo que el modelo propuso y no entra."""

    que: str
    """La pieza y el hallazgo, sin el texto del informe: es lo que se guarda con el caso."""
    motivo: str
    cita: str
    """La frase. Solo para enseñarla en el momento: puede llevar el nombre del paciente."""


class Lectura(NamedTuple):
    """Lo que entra en la ficha y lo que no."""

    ph: dict[str, float]
    clinicos: dict[str, dict[str, Any]]
    """`pieza → {hallazgos, n_raices, n_conductos}`, sin las claves que el informe no da."""
    rechazos: list[Rechazo]
    citas: dict[tuple[str, str, Any], str] = {}
    """`(pieza, campo, valor) → frase` de lo que entra, para que alguien lo compare."""


def _motivo(texto: str, cita: str, pieza: str) -> str | None:
    """Por qué no se admite lo que se dice de `pieza`, o `None` si se admite."""
    if not ontology.is_valid_fdi(pieza):
        return f"la pieza {pieza} no existe"
    if not cita.strip() or _llano(cita) not in texto:
        return "la frase citada no está en el informe"
    if pieza not in piezas_nombradas(cita):
        return f"la frase citada no nombra la pieza {pieza}"
    return None


def valida_lectura(
    texto: str, lectura: Mapping[str, Any], limites: Mapping[str, tuple[int, int]],
) -> Lectura:
    """Lo que se admite de una lectura del modelo.

    Pura y sin red: aquí está toda la política, y se prueba sin ningún modelo. `limites` son los
    rangos que el contrato pone a las raíces y los conductos.
    """
    llano = _llano(texto)
    ph: dict[str, float] = {}
    clinicos: dict[str, dict[str, Any]] = {}
    rechazos: list[Rechazo] = []
    citas: dict[tuple[str, str, Any], str] = {}

    def rechaza(que: str, motivo: str, cita: str = "") -> None:
        if (que, motivo) not in {(r.que, r.motivo) for r in rechazos}:
            rechazos.append(Rechazo(que, motivo, cita))

    def filas(campo: str) -> Iterable[Mapping[str, Any]]:
        return (f for f in lectura.get(campo) or [] if isinstance(f, Mapping))

    vistos: dict[str, set[Hallazgo]] = {}
    for fila in filas("hallazgos"):
        cita, nombre = str(fila.get("cita", "")), str(fila.get("hallazgo", ""))
        for pieza in dict.fromkeys(str(p) for p in fila.get("piezas") or []):
            motivo = _motivo(llano, cita, pieza)
            if motivo is None and nombre not in {h.value for h in Hallazgo}:
                motivo = "hallazgo fuera del vocabulario"
            if motivo is None and fila.get("certeza") != "afirmado":
                motivo = "el informe no lo afirma: lo decide una persona"
            if motivo:
                rechaza(f"{pieza}: {nombre}", motivo, cita)
            else:
                vistos.setdefault(pieza, set()).add(Hallazgo(nombre))
                citas.setdefault((pieza, "hallazgos", Hallazgo(nombre)), cita)
    for pieza, hallazgos in vistos.items():
        if Hallazgo.AUSENTE in hallazgos and len(hallazgos) > 1:
            # Una pieza que falta no tiene caries. Se queda la ausencia y lo demás lo ve alguien.
            for h in sorted(hallazgos - {Hallazgo.AUSENTE}, key=lambda h: h.value):
                rechaza(f"{pieza}: {h.value}", "el mismo informe da la pieza por ausente")
            hallazgos = {Hallazgo.AUSENTE}
        clinicos[pieza] = {"hallazgos": [h for h in Hallazgo if h in hallazgos]}

    for fila in filas("anatomia"):
        cita, pieza = str(fila.get("cita", "")), str(fila.get("pieza", ""))
        for campo, (minimo, maximo) in limites.items():
            valor = fila.get(campo)
            if valor is None:
                continue
            motivo = _motivo(llano, cita, pieza)
            if motivo is None and (not isinstance(valor, int) or not minimo <= valor <= maximo):
                motivo = f"{campo} fuera del rango del contrato ({minimo}–{maximo})"
            if motivo is None and clinicos.get(pieza, {}).get(campo, valor) != valor:
                motivo = f"el informe da dos valores distintos de {campo}"
            if motivo:
                rechaza(f"{pieza}: {campo}={valor}", motivo, cita)
            else:
                clinicos.setdefault(pieza, {})[campo] = valor
                citas.setdefault((pieza, campo, valor), cita)

    for fila in filas("ph"):
        cita, pieza, leido = str(fila.get("cita", "")), str(fila.get("pieza", "")), fila.get("ph")
        motivo = _motivo(llano, cita, pieza)
        if motivo is None and not (
            isinstance(leido, int | float) and ontology.PH.accepts(float(leido))
        ):
            motivo = (f"pH fuera del rango plausible "
                      f"({ontology.PH.minimum:g}–{ontology.PH.maximum:g})")
        if motivo is None and ph.get(pieza, leido) != leido:
            motivo = "el informe da dos pH distintos"
        if motivo:
            rechaza(f"{pieza}: pH={leido}", motivo, cita)
        else:
            ph[pieza] = float(leido)  # type: ignore[arg-type]
            citas.setdefault((pieza, "ph", ph[pieza]), cita)
    return Lectura(ph, clinicos, rechazos, citas)


# --------------------------------------------------------------------------- #
# El modelo
# --------------------------------------------------------------------------- #
def servidor() -> str:
    """La dirección del servidor de modelos. Falla si no es de esta máquina."""
    url = os.environ.get("OLLAMA_HOST") or SERVIDOR
    if "://" not in url:
        url = f"http://{url}"
    if urlsplit(url).hostname not in ("127.0.0.1", "localhost", "::1"):
        raise RuntimeError(
            "`OLLAMA_HOST` apunta fuera de esta máquina, y un informe clínico no sale de ella."
        )
    return url.rstrip("/")


def _pide(ruta: str, cuerpo: Mapping[str, Any] | None = None, espera_s: float = 600.0) -> Any:
    datos = None if cuerpo is None else json.dumps(cuerpo).encode()
    peticion = urllib.request.Request(  # noqa: S310 - `servidor` solo admite esta máquina
        f"{servidor()}{ruta}", datos, {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(peticion, timeout=espera_s) as r:  # noqa: S310
            return json.load(r)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"Ollama responde con un error: {exc.read().decode()[:200]}") from exc
    except OSError as exc:
        raise RuntimeError(f"No hay un servidor de modelos en {servidor()}. Se arranca con "
                           "`ollama serve`.") from exc


def version(modelo: str) -> str:
    """El nombre del modelo con la huella de lo descargado: la etiqueta puede cambiar de pesos."""
    huellas = {m["name"]: m["digest"][:12] for m in _pide("/api/tags")["models"]}
    if modelo not in huellas:
        raise RuntimeError(f"Falta el modelo {modelo}: se descarga con `ollama pull {modelo}`.")
    return f"{modelo}@{huellas[modelo]}"


def lee(texto: str, modelo: str) -> dict[str, Any]:
    """Lo que el modelo propone, sin validar. `temperature=0` y semilla fija: se puede repetir."""
    respuesta = _pide("/api/chat", {
        "model": modelo,
        "messages": [{"role": "system", "content": INSTRUCCIONES},
                     {"role": "user", "content": f"INFORME\n{texto.strip()}"}],
        "format": ESQUEMA,
        "options": {"temperature": 0, "seed": 0, "num_ctx": CONTEXTO},
        "think": False,
        "stream": False,
    })
    if respuesta.get("done_reason") == "length":
        raise RuntimeError("El modelo no terminó la lectura: el informe no cabe en el contexto.")
    lectura = json.loads(respuesta["message"]["content"])
    if not isinstance(lectura, dict):
        raise RuntimeError("El modelo devolvió algo que no es una lectura.")
    return lectura
