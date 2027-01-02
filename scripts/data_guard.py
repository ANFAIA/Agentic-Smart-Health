#!/usr/bin/env python
"""data_guard.py — Impide que datos ajenos entren al repositorio sin permiso.

    uv run python scripts/data_guard.py            # informe completo
    uv run python scripts/data_guard.py --quiet    # solo los problemas (CI)

**Por qué existe.** La issue 45 se abrió porque 156 MiB de PDF de terceros —nueve
de ellos con licencia que prohíbe redistribuirlos— llevaban meses versionados sin
que nadie lo notase. Limpiarlo costó reescribir la historia con `git filter-repo`
y un `force-push`: una operación cara e irreversible que ninguna revisión humana
habría hecho falta si un `grep` hubiese fallado el día del primer `git add`.

**El `.gitignore` no basta, y ese es el punto.** Ignorar un patrón evita el
descuido, no el `git add -f`, ni el fichero que ya estaba dentro antes de escribir
la regla, ni la regla que alguien borra en un merge. Este guardián comprueba el
resultado —lo que git *sigue de verdad*— y además verifica que las reglas siguen
vivas, preguntándoselo a git en vez de leyendo el fichero.

**Las comprobaciones, todas nacidas de un fallo real de este repositorio** (el
registro vivo es `COMPROBACIONES`, ahí abajo; `docs_sync` compara sus identificadores
con la tabla de la ficha, así que añadir una y olvidar documentarla se cae en el CI):

- `extensiones`: ningún binario de datos versionado. Es la que habría cazado la 45.
- `tamano`: nada por encima del límite. Un dataset entra por peso antes que por
  extensión, y la historia de git no olvida.
- `ignore`: las rutas protegidas siguen ignorándose. Si alguien borra una
  línea del `.gitignore`, salta aquí y no tres meses después.
- `manifiesto`: el inventario de la knowledge base está completo, con licencia
  declarada y sin apuntar a ficheros que estén versionados.
- `incrustados`: un HTML, SVG o notebook no lleva en base64 nada que no sea una imagen
  o una fuente. Una malla embebida en un visor pasaba por debajo del veto de `.stl`. Y
  ningún fichero de texto lleva cientos de puntos escritos como una lista de números.
- `procedencia`: un notebook versionado que lleva imágenes dentro tiene que citar
  un dataset con ficha. Los renders de una cohorte son un derivado del dato, y
  viajan escondidos en base64 donde ninguna regla de extensión los ve.
- `fichas`: toda ficha de dataset declara su licencia. Sin eso no se puede saber
  si un derivado se puede publicar — que fue exactamente la duda de Bite2Text.

**Determinista y sin LLM**: no hay nada que interpretar. O el fichero está
versionado o no lo está.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import yaml

RESUMEN_EN = "Blocks third-party, oversized or clinical data from entering the repository."

REPO = Path(__file__).resolve().parent.parent
MANIFIESTO = REPO / "data" / "research-agent" / "knowledge_base" / "manifest.yaml"

# Formatos de dato clínico, malla, volumen o modelo. Ninguno se versiona: se
# regeneran desde su origen o se descargan con su script.
_VETADAS = (
    ".pdf "  # documentos de terceros
    ".ply .splat .stl .obj .glb .gltf "  # mallas y nubes de puntos
    ".dcm .nii .gz .nrrd .mha .mhd .mnc .img .hdr "  # volúmenes clínicos
    ".npz .npy .ckpt .pt .pth .safetensors"  # pesos y artefactos de ML
)
EXTENSIONES_VETADAS = frozenset(_VETADAS.split())

# 5 MiB. Subido desde 2 MiB el 2026-08-18, y el motivo importa porque relajar el
# guardián que evitó la issue 45 no es gratis: el notebook del registro por diente pesa
# 3,9 MiB de renders del caso `histora`, que es dato clínico PROPIO y con consentimiento
# de publicación (ver `docs/research/dataset-histora.md`). No es un dataset colándose:
# es el producto del repositorio, y la regla `procedencia` —que exige ficha de dataset
# para cualquier notebook con imágenes— es la que de verdad vigila ese caso.
#
# El límite sigue cortando un dataset en seco: una serie DICOM o una cohorte de mallas
# están dos órdenes de magnitud por encima. Lo que ya no corta es un notebook con
# figuras, que es trabajo normal.
LIMITE_BYTES = 5 * 1024 * 1024

# Rutas sonda: no existen: se le pregunta a git si *las ignoraría*. Comprobar el
# comportamiento y no el texto del `.gitignore` sobrevive a que alguien reordene
# las reglas, y detecta que las ha borrado.
SONDAS_IGNORADAS = (
    "data/raw/cohorte.npy",
    "data/processed/nube.ply",
    "data/external/tercero.zip",
    "data/interim/salida.npz",
    "data/research-agent/knowledge_base/paper.pdf",
    "notebooks/malla.stl",
    "estudio.dcm",
    "volumen.nii.gz",
)

CAMPOS_MANIFIESTO = ("fichero", "titulo", "fuente", "url", "licencia", "redistribuible", "sha256")


def versionados() -> dict[str, int]:
    """Fichero versionado -> tamaño en bytes. Fuente de verdad: lo que git sigue."""
    salida = subprocess.run(
        ["git", "ls-files", "-z"], cwd=REPO, capture_output=True, text=True, check=True
    ).stdout
    rutas = [r for r in salida.split("\0") if r]
    tamanos = {}
    for ruta in rutas:
        fichero = REPO / ruta
        tamanos[ruta] = fichero.stat().st_size if fichero.exists() else 0
    return tamanos


def revisar_extensiones(ficheros: dict[str, int]) -> list[str]:
    problemas = []
    for ruta in sorted(ficheros):
        sufijos = Path(ruta).suffixes
        # `.nii.gz` y compañía: se mira el último sufijo y también el penúltimo.
        vetada = next((s for s in reversed(sufijos[-2:]) if s.lower() in EXTENSIONES_VETADAS), None)
        if vetada:
            problemas.append(
                f"`{ruta}` está versionado y es un `{vetada}`. Ese formato no se sube: "
                "si es dato, va a `data/` (ignorado) y se regenera; si es un PDF de "
                "referencia, va al `manifest.yaml` y lo baja `fetch_knowledge_base.py`."
            )
    return problemas


def revisar_tamano(ficheros: dict[str, int]) -> list[str]:
    problemas = []
    for ruta, tam in sorted(ficheros.items(), key=lambda f: -f[1]):
        if tam > LIMITE_BYTES:
            problemas.append(
                f"`{ruta}` pesa {tam / 1048576:.1f} MiB y el límite son "
                f"{LIMITE_BYTES / 1048576:.0f} MiB. Un binario entra en la historia de git "
                "para siempre: sacarlo obliga a reescribirla."
            )
    return problemas


def revisar_reglas_ignore() -> list[str]:
    problemas = []
    for sonda in SONDAS_IGNORADAS:
        ignorada = subprocess.run(["git", "check-ignore", "-q", sonda], cwd=REPO).returncode == 0
        if not ignorada:
            problemas.append(
                f"`{sonda}` ya NO está ignorada: alguien quitó o rompió su regla en "
                "`.gitignore`. Mientras siga así, un `git add .` mete ese dato en el repo."
            )
    return problemas


def revisar_manifiesto(ficheros: dict[str, int]) -> list[str]:
    if not MANIFIESTO.exists():
        return [
            f"Falta `{MANIFIESTO.relative_to(REPO)}`: sin inventario no se sabe qué "
            "documentos usa el research-agent ni bajo qué licencia."
        ]

    problemas = []
    datos = yaml.safe_load(MANIFIESTO.read_text(encoding="utf-8"))
    documentos = datos.get("documentos") or []
    directorio = datos.get("directorio", "")
    vistos: set[str] = set()

    for i, doc in enumerate(documentos, 1):
        etiqueta = doc.get("fichero") or doc.get("titulo") or f"entrada {i}"
        for campo in CAMPOS_MANIFIESTO:
            if doc.get(campo) in (None, ""):
                problemas.append(f"`{etiqueta}`: le falta el campo `{campo}` en el manifiesto.")
        if not isinstance(doc.get("redistribuible"), bool):
            problemas.append(
                f"`{etiqueta}`: `redistribuible` tiene que ser `true` o `false`. "
                "Es el campo que decide si el documento se puede volver a publicar."
            )
        sha = str(doc.get("sha256", ""))
        if not re.fullmatch(r"[0-9a-f]{64}", sha):
            problemas.append(f"`{etiqueta}`: `sha256` no es un hash hexadecimal de 64 caracteres.")
        if not str(doc.get("url", "")).startswith(("http://", "https://")):
            problemas.append(f"`{etiqueta}`: `url` no apunta a un origen descargable.")
        if doc.get("fichero") in vistos:
            problemas.append(f"`{etiqueta}`: aparece dos veces en el manifiesto.")
        vistos.add(doc.get("fichero"))

        # Lo que el manifiesto inventaría NO puede estar además versionado: el
        # inventario existe precisamente para no guardar el binario.
        ruta = f"{directorio}/{doc.get('fichero')}"
        if ruta in ficheros:
            problemas.append(
                f"`{ruta}` está versionado y a la vez inventariado. El manifiesto sustituye "
                "al fichero, no lo acompaña."
            )
    return problemas


def _fichas_dataset() -> dict[str, Path]:
    """Slug -> ficha, leyendo `docs/research/dataset-*.md`."""
    return {
        p.name[len("dataset-") : -len(".md")]: p
        for p in sorted((REPO / "docs" / "research").glob("dataset-*.md"))
    }


def revisar_procedencia(ficheros: dict[str, int]) -> list[str]:
    """Notebook versionado con imágenes dentro ↔ dataset con ficha.

    Las salidas de un notebook llevan PNG en base64. Ahí puede viajar el render de
    una cohorte con acuerdo de uso sin que ninguna regla de extensión lo vea, que
    es como estuvimos a un `git add` de publicar imágenes de un CBCT ajeno.
    """
    problemas = []
    slugs = _fichas_dataset()
    for ruta in sorted(r for r in ficheros if r.endswith(".ipynb")):
        try:
            cuaderno = json.loads((REPO / ruta).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            problemas.append(f"`{ruta}` no se puede leer como notebook: {e}")
            continue

        imagenes, texto = 0, []
        for celda in cuaderno.get("cells", []):
            texto.append("".join(celda.get("source", [])))
            for salida in celda.get("outputs", []):
                imagenes += sum(1 for k in (salida.get("data") or {}) if k.startswith("image/"))
        if not imagenes:
            continue

        cuerpo = " ".join(texto).lower()
        if not any(slug.lower() in cuerpo for slug in slugs):
            problemas.append(
                f"`{ruta}` lleva {imagenes} imagen(es) embebida(s) y no cita ningún dataset "
                f"con ficha en `docs/research/` (hay: {', '.join(sorted(slugs)) or 'ninguna'}). "
                "Un render es un derivado del dato: sin ficha no se sabe si se puede publicar."
            )
    return problemas


def revisar_fichas() -> list[str]:
    problemas = []
    for slug, ficha in _fichas_dataset().items():
        texto = ficha.read_text(encoding="utf-8").lower()
        if "licencia" not in texto:
            problemas.append(
                f"`{ficha.relative_to(REPO)}` no declara licencia. Es el dato que decide "
                f"si se puede publicar un derivado del dataset `{slug}`."
            )
    return problemas


# --------------------------------------------------------------------------- #
# Geometría o volúmenes embebidos en base64.
#
# ⚠️ **El punto ciego que esto cierra se encontró construyendo un visor con geometría
# real de un paciente** (2026-08-09): se vetan `.stl` y `.ply`, pero un `.html` con esa
# misma malla en base64 solo chocaba con el límite de tamaño, que no es el criterio. La
# regla es mecánica, como las demás: en los ficheros de texto que suelen embeber binarios,
# un bloque base64 grande solo pasa si EMPIEZA por la firma de una imagen o una fuente.
# Lo demás se veta y se dice qué parece. No se juzga el contenido de la imagen: eso es
# `procedencia`.
EXTENSIONES_CON_INCRUSTADOS = (".html", ".htm", ".svg", ".ipynb")
# 4096 caracteres son 3 KiB decodificados: por debajo no cabe una malla que importe, y
# por encima ya entran las PNG de los notebooks, que son lo que hay que dejar pasar.
MINIMO_BASE64 = 4096
_BASE64 = re.compile(rb"[A-Za-z0-9+/]{%d,}={0,2}" % MINIMO_BASE64)
_PERMITIDAS = (
    (b"\x89PNG\r\n\x1a\n", "PNG"), (b"\xff\xd8\xff", "JPEG"), (b"GIF8", "GIF"),
    (b"wOFF", "WOFF"), (b"wOF2", "WOFF2"),
)


def _firma(cabeza: bytes) -> str:
    """Qué parece un binario por sus primeros bytes. Solo para el mensaje."""
    if cabeza.startswith(b"ply"):
        return "PLY"
    if cabeza.startswith(b"glTF"):
        return "glTF binario"
    if cabeza.startswith(b"solid"):
        return "STL de texto"
    if cabeza.startswith(b"\x93NUMPY"):
        return "array NumPy"
    if cabeza.startswith(b"PK\x03\x04"):
        return "ZIP (podría ser un .uos)"
    if cabeza[128:132] == b"DICM":
        return "DICOM"
    if len(cabeza) >= 84 and int.from_bytes(cabeza[80:84], "little") > 0:
        return "binario sin firma conocida (¿STL binario o array float de un visor?)"
    return "binario sin firma conocida"


def bloques_no_imagen(contenido: bytes) -> list[tuple[int, str]]:
    """`(bytes decodificados, qué parece)` de cada bloque base64 que no es imagen ni fuente.

    Los notebooks guardan el base64 partido en líneas JSON (`\\n` literal) y los HTML,
    a veces, en líneas reales: se unen antes de buscar.
    """
    import base64

    # Una lista JSON de líneas (`"abc\\n", "def\\n"`) se une primero: si no, cada trozo
    # de 76 caracteres quedaría por debajo del mínimo y el bloque entero pasaría.
    plano = re.sub(rb'\\n"\s*,\s*"', b"", contenido)
    plano = plano.replace(b"\\n", b"").replace(b"\n", b"").replace(b"\r", b"")
    hallados = []
    for bloque in _BASE64.finditer(plano):
        texto = bloque.group(0)
        try:
            cabeza = base64.b64decode(texto[:256], validate=False)
        except ValueError:
            continue
        if any(cabeza.startswith(f) for f, _ in _PERMITIDAS):
            continue
        if cabeza[:4] == b"RIFF" and cabeza[8:12] == b"WEBP":
            continue
        hallados.append((len(texto) * 3 // 4, _firma(cabeza)))
    return hallados


# La misma malla, escrita como números: `[1.2,3.4,5.6,…]`, `{"x": 1.2, "y": …}` o un OBJ pegado.
# No tiene firma, así que se cuentan. Con 200 puntos ya se dibuja un diente, y lo versionado no
# pasa de 200 números seguidos (2027-01-02). Casi sin nada entre uno y otro: en una tabla de
# resultados, entre dos cifras va el nombre de la segunda.
PUNTOS, ENTRE_NUMEROS = 200, 16
_NUMERO = re.compile(rb"(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def listas_de_puntos(contenido: bytes) -> list[int]:
    """Cuántos números tiene cada lista que puede ser una forma: seguidos y, la mitad o más, con
    decimales. Un fichero binario no tiene ninguna."""
    if b"\0" in contenido[:4096]:
        return []
    listas: list[list[int]] = []
    acaba = -1 - ENTRE_NUMEROS
    for x in _NUMERO.finditer(contenido):  # sin una sola expresión para todo: tardaría horas
        if x.start() - acaba > ENTRE_NUMEROS:
            listas.append([0, 0])
        listas[-1][0] += 1
        listas[-1][1] += b"." in x.group()
        acaba = x.end()
    return [n for n, decimales in listas if n >= 3 * PUNTOS and 2 * decimales >= n]


def revisar_incrustados(ficheros: dict[str, int]) -> list[str]:
    problemas = []
    for ruta in sorted(ficheros):
        fichero = REPO / ruta
        if not fichero.exists():
            continue
        contenido = fichero.read_bytes()
        for cuantos in listas_de_puntos(contenido):
            problemas.append(
                f"`{ruta}` lleva {cuantos} números con decimales seguidos: pueden ser los puntos "
                "de una malla. Escritos como texto son el mismo dato que un `.stl`, y el "
                "repositorio es público."
            )
        if not ruta.lower().endswith(EXTENSIONES_CON_INCRUSTADOS):
            continue
        for tam, parece in bloques_no_imagen(contenido):
            problemas.append(
                f"`{ruta}` lleva {tam / 1024:.0f} KiB en base64 que no son una imagen ni "
                f"una fuente: parece {parece}. Una malla o un volumen embebidos en un visor "
                "son el mismo dato que un `.stl` o un `.nii`, y el repositorio es público."
            )
    return problemas


# --------------------------------------------------------------------------- #
# El registro: identificador, título para la persona que lo lee, y la función.
#
# El identificador va aparte del título a propósito. El título se escribe para quien
# mira la salida y puede reformularse sin consecuencias; el identificador es el que
# aparece en la ficha de `AGENTS.md` y el que compara `docs_sync`, así que es un
# nombre estable y sin acentos, no una frase.
COMPROBACIONES: tuple[tuple[str, str, Callable[[dict[str, int]], list[str]]], ...] = (
    ("extensiones", "extensiones vetadas", revisar_extensiones),
    ("tamano", "tamaño de los ficheros", revisar_tamano),
    ("ignore", "reglas de ignore vivas", lambda _: revisar_reglas_ignore()),
    ("manifiesto", "manifiesto de la knowledge base", revisar_manifiesto),
    ("incrustados", "mallas y binarios dentro de un texto", revisar_incrustados),
    ("procedencia", "procedencia de los notebooks", revisar_procedencia),
    ("fichas", "fichas de dataset", lambda _: revisar_fichas()),
)


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--quiet", action="store_true", help="Imprime solo los problemas (para CI).")
    args = ap.parse_args()

    ficheros = versionados()
    problemas: list[str] = []
    for _, nombre, revision in COMPROBACIONES:
        fallos = revision(ficheros)
        if not args.quiet or fallos:
            estado = "✗" if fallos else "✓"
            detalle = f"{len(fallos)} problema(s)" if fallos else "limpio"
            print(f"{estado} {nombre}: {detalle}")
        problemas += fallos

    if not problemas:
        if not args.quiet:
            print(f"\n{len(ficheros)} ficheros versionados, ninguno es un dato ajeno.")
        return 0
    print("\n" + "\n\n".join(f"  - {p}" for p in problemas))
    print(
        "\nSi alguno es un falso positivo, la regla se cambia aquí y se razona en el "
        "commit: no se sortea con `git add -f`."
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
