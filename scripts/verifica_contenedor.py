#!/usr/bin/env python
"""verifica_contenedor.py — que el `.uos` diga la verdad SOBRE SI MISMO.

    uv run python scripts/verifica_contenedor.py CASO.uos

## Por que existe, y por que no basta con el validador

`uos.validador` comprueba el **contrato**: que el ZIP este bien formado, que los hashes
cuadren, que el grafo de marcos sea conexo, que `derived/` sea Layer 3. Todo eso puede
estar perfecto mientras un descriptor afirma algo que su fichero no sostiene.

Y paso, ocho veces en un dia, sobre codigo que llevaba semanas escrito:

- el sidecar de la apariencia declaraba `units: "mm"` sobre un PLY en el espacio
  normalizado de Blender: la nube salia **32 veces mas pequena** y el visor pintaba una
  mota en el origen;
- ese mismo sidecar declaraba `n_primitives: 1.341.990` y el fichero traia **118.325**;
- la cabecera del PLY llevaba **7 bytes no-ASCII** —el formato la define ASCII— y un
  lector estricto ajeno la habria rechazado;
- el campo semilla viajaba **diezmado 9 a 1 sobre un solo eje** sin declararlo;
- el sidecar de la apariencia declaraba **catorce columnas sobre un PLY de dieciocho
  propiedades**: `region_id` —el codigo FDI por gaussiana— viajaba en los bytes y no en el
  descriptor, asi que para cualquier lector que no fuera el nuestro no existia.

Ninguno lo detecta el validador, porque ninguno es una violacion del contrato: son
**afirmaciones falsas dentro de un contenedor valido**. Y todos se ven en un minuto si
alguien compara lo que el manifiesto dice con lo que los bytes traen — que es lo unico
que hace este script.

⚠️ **Comprueba coherencia, no correccion.** Que las unidades declaradas sean las del
fichero no dice que el fichero este bien: dice que no miente sobre lo que es. Es un liston
bajo, y aun asi es el que se cayo ocho veces.
"""

from __future__ import annotations

import argparse
import json
import re
import struct
import sys
import zipfile
from pathlib import Path

import numpy as np

RESUMEN_EN = "Verifies that a `.uos` container tells the truth about itself."

RAIZ = Path(__file__).resolve().parent.parent
for _src in sorted(RAIZ.glob("packages/*/src")):
    sys.path.insert(0, str(_src))

from uos.identificadores import canonico  # noqa: E402

#: Perfiles de gaussianas que este formato emite. Uno desconocido es un fallo, no un aviso:
#: las columnas se llaman igual que las del 3DGS de facto y significan otra cosa. Un
#: contenedor 0.3 los escribia `histora-*`, y se leen con su nombre 0.4 (`uos.identificadores`).
PERFILES = {"uos-twin/1.0", "uos-twin-fitted/1.0", "uos-gs-appearance/1.0"}


def _cabecera_ply(crudo: bytes) -> tuple[dict[str, str], int, list[str], list[str]]:
    """`(comentarios, n_vertices, no_ascii, propiedades)` de un PLY, solo la cabecera."""
    fin = crudo.find(b"end_header")
    if fin < 0:
        return {}, -1, [], []
    cab = crudo[:fin]
    malos = [f"pos {i}: {hex(c)}" for i, c in enumerate(cab) if c > 127]
    texto = cab.decode("ascii", "replace")
    comentarios: dict[str, str] = {}
    propiedades: list[str] = []
    n = -1
    for linea in texto.splitlines():
        if linea.startswith("comment "):
            resto = linea[8:].strip()
            esp = resto.find(" ")
            if esp > 0:
                comentarios.setdefault(resto[:esp], resto[esp + 1:])
        elif linea.startswith("element vertex "):
            try:
                n = int(linea.split()[2])
            except (IndexError, ValueError):
                n = -1
        elif linea.startswith("property ") and not linea.startswith("property list"):
            partes = linea.split()
            if len(partes) == 3:
                propiedades.append(partes[2])
    return comentarios, n, malos, propiedades


def _json_glb(crudo: bytes) -> dict:
    """El trozo JSON de un `.glb`."""
    largo = struct.unpack("<I", crudo[12:16])[0]
    return json.loads(crudo[20:20 + largo].decode("utf-8"))


#: Que columnas del descriptor son cada atributo de una primitiva de gaussianas. Un atributo
#: que no este aqui se nombra a si mismo, y entonces el descriptor tiene que nombrarlo igual.
_COLUMNAS_GLTF = {
    "POSITION": ("x", "y", "z"),
    "NORMAL": ("nx", "ny", "nz"),
    "_AO": ("ao",),
    "_REGION_ID": ("region_id",),
    "KHR_gaussian_splatting:SCALE": ("scale_0", "scale_1", "scale_2"),
    "KHR_gaussian_splatting:ROTATION": ("rot_0", "rot_1", "rot_2", "rot_3"),
    "KHR_gaussian_splatting:OPACITY": ("opacity",),
    "KHR_gaussian_splatting:SH_DEGREE_0_COEF_0": ("f_dc_0", "f_dc_1", "f_dc_2"),
    # El PLY guarda el grado 1 por canal y glTF por coeficiente: el k es el k de cada color.
    **{f"KHR_gaussian_splatting:SH_DEGREE_1_COEF_{k}":
       (f"f_rest_{k}", f"f_rest_{k + 3}", f"f_rest_{k + 6}") for k in range(3)},
}


def _gaussianas_glb(crudo: bytes) -> tuple[int, list[str]]:
    """`(cuantas, columnas)` de la primitiva de gaussianas de un glTF; `(-1, [])` si no hay."""
    doc = _json_glb(crudo)
    for malla in doc.get("meshes", []):
        for primitiva in malla["primitives"]:
            atributos = primitiva.get("attributes", {})
            if any(a.startswith("KHR_gaussian_splatting:") for a in atributos):
                n = doc["accessors"][atributos["POSITION"]]["count"]
                return n, [c for a in atributos for c in _COLUMNAS_GLTF.get(a, (a,))]
    return -1, []


def _rutas(m: dict, dentro: set[str]) -> list[str]:
    """Que lo declarado viaje, y que lo externo se nombre por su contenido."""
    fallos: list[str] = []
    for a in m["assets"]:
        uri, sidecar = a["uri"], a.get("sidecar_uri")
        if a.get("external"):
            # Un asset externo se nombra por su contenido, no por una ruta.
            if not uri.startswith("sha256:"):
                fallos.append(f"{a['id']}: es externo y su uri {uri!r} es una ruta")
            elif uri.split(":", 1)[1] != a["sha256"]:
                fallos.append(f"{a['id']}: la direccion de contenido no es su sha256")
            continue
        if sidecar and sidecar not in dentro:
            fallos.append(f"{a['id']}: declara el sidecar {sidecar} y no viaja")
        if not uri.endswith("/") and uri not in dentro:
            fallos.append(f"{a['id']}: declara {uri} y no viaja")
    return fallos


def _capa(id_: str, d: dict, perfil: str | None, crudo: bytes) -> list[str]:
    """Una capa de gaussianas, sea un PLY o la primitiva de un glTF, contra su descriptor."""
    fallos: list[str] = []
    es_glb = crudo[:4] == b"glTF"
    que = "glTF" if es_glb else "PLY"
    com: dict[str, str] = {}
    no_ascii: list[str] = []
    if es_glb:
        n, props = _gaussianas_glb(crudo)
    else:
        com, n, no_ascii, props = _cabecera_ply(crudo[:65536])
    if no_ascii:
        fallos.append(
            f"{id_}: la cabecera del PLY trae {len(no_ascii)} byte(s) "
            f"no-ASCII ({no_ascii[0]}); el formato PLY la define ASCII"
        )
    if n < 0:
        return [*fallos, f"{id_}: el sidecar describe gaussianas y en el fichero no hay "
                         "ninguna que se pueda leer"]
    dice = d.get("n_primitives")
    if dice != n:
        fallos.append(
            f"{id_}: el sidecar dice {f'{dice:,}' if isinstance(dice, int) else dice} "
            f"primitivas y el fichero trae {n:,}"
        )
    # Las unidades: si el fichero las declara, tienen que ser las del sidecar. Se escriben
    # `units`; los ficheros de antes decian `unidades`.
    if (u := com.get("units") or com.get("unidades")) and u != d.get("units"):
        fallos.append(
            f"{id_}: el fichero dice unidades {u!r} y el sidecar {d.get('units')!r}"
        )

    # ⚠️ **Un campo MEDIDO dice con que paso y que umbral se eligio cada gaussiana** (§5.3 del
    # formato). Subir el umbral borra dentina antes que esmalte, asi que callarlo afirma que
    # el campo es la medida cuando es la medida por encima de un corte. En el compuesto, el
    # bloque habla solo de las del CBCT, y por eso alli no tienen que ser todas.
    sub = d.get("subsampling") or {}
    if perfil == "uos-twin/1.0" and d.get("measured") and not (
            sub.get("method") and sub.get("occupancy")):
        fallos.append(f"{id_}: es una capa medida y el sidecar no dice con que paso ni con "
                      "que umbral se eligieron sus gaussianas")
    quedan = sub.get("to")
    if quedan is not None and (quedan > n or (quedan != n and "source_modality" not in props)):
        fallos.append(f"{id_}: el sidecar dice que el submuestreo dejo {quedan:,} gaussianas "
                      f"y el fichero trae {n:,}")

    # ⚠️ **Las columnas declaradas tienen que ser las propiedades del fichero.**
    # El sidecar de la apariencia declaraba catorce columnas sobre un PLY de
    # dieciocho propiedades: `region_id` —el codigo FDI por gaussiana, que es lo
    # que permite encender una pieza sin malla— viajaba en los bytes y no en el
    # descriptor. Ningun lector ajeno podia saber que estaba ahi, y el fichero
    # tampoco se rompia: simplemente el dato no existia para nadie mas.
    #
    # Se mira en las dos direcciones porque las dos son mentiras distintas:
    # declarar de menos esconde un dato, declarar de mas promete uno que no esta
    # y descoloca a quien monte el registro desde `columns`.
    if props and isinstance(d.get("columns"), list):
        declaradas = [c.get("name") for c in d["columns"]]
        sobran = [c for c in declaradas if c not in props]
        faltan = [p for p in props if p not in declaradas]
        if faltan:
            fallos.append(f"{id_}: el {que} trae {len(faltan)} propiedad(es) que el "
                          f"sidecar no declara ({', '.join(faltan)})")
        if sobran:
            fallos.append(f"{id_}: el sidecar declara {len(sobran)} columna(s) que el "
                          f"{que} no trae ({', '.join(str(c) for c in sobran)})")
        elif not faltan and declaradas != props and not es_glb:
            # En un glTF cada atributo se busca por su nombre: el orden no significa nada.
            fallos.append(f"{id_}: el sidecar declara las mismas columnas en otro orden "
                          "que el PLY; quien monte el registro desde `columns` lee cruzado")
    return fallos


def _capas(z: zipfile.ZipFile, m: dict, dentro: set[str]) -> list[str]:
    """Cada capa de gaussianas contra su descriptor, que es lo que nadie mas compara."""
    fallos: list[str] = []
    for a in m["assets"]:
        sc = a.get("sidecar_uri")
        # La apariencia viaja como glTF y su descriptor se llama `.meta.json`: buscando solo
        # `.gs.json` se quedaba sin mirar, y es la capa por la que existe este fichero.
        if not sc or sc not in dentro or not (
                sc.endswith(".gs.json") or a.get("kind") == "mesh_gs_scene"):
            continue
        d = json.loads(z.read(sc))
        perfil = canonico(d.get("profile"), str(m.get("uos_version", "")))
        if perfil not in PERFILES:
            fallos.append(f"{a['id']}: perfil desconocido {d.get('profile')!r}")
        if (u := d.get("units")) not in (None, "mm"):
            fallos.append(f"{a['id']}: el sidecar dice que las posiciones estan en {u!r} y el "
                          "formato las coloca en mm: un visor la pinta a otro tamaño")
        if a["uri"] in dentro:
            fallos += _capa(a["id"], d, perfil, z.read(a["uri"]))
    return fallos


def _terminos(hallazgos: object) -> set[str]:
    """Los hallazgos de una pieza como palabras, en cualquiera de las formas en que viajan.

    ⚠️ Empezaron siendo una lista de palabras y hoy son un bloque con `value`, donde cada una
    va codificada (`{system, code, display}`). Este fichero siguió buscando la palabra suelta:
    la comparación daba siempre que no, y la contradicción que existe para cazar pasaba.
    """
    if isinstance(hallazgos, dict):
        hallazgos = hallazgos.get("value")
    if not isinstance(hallazgos, list):
        return set()
    return {str(h.get("display") if isinstance(h, dict) else h) for h in hallazgos}


#: Un codigo FDI suelto en un texto. Ni el 28 de `0.28` ni el de `1.280`.
_FDI = re.compile(r"(?<![\d.,])([1-8][1-8])(?![\d]|[.,]\d)")


def _ya_avisadas(clinico: dict, listas: list[dict]) -> set[int]:
    """Las piezas cuyo desacuerdo el contenedor ya explica o ya manda revisar."""
    fuera: set[int] = set()
    for lista in listas:
        # Un implante no es la pieza y lleva corona; un diente de leche lleva en las etiquetas
        # el codigo del que le sucede. Las dos cosas son «ausente» y «hay un diente ahi».
        fuera |= {int(p) for p, e in (lista.get("states") or {}).items() if e == "implant"}
        fuera |= {int(c) for c in (lista.get("primary_teeth") or {}).values()}
        fuera |= {int(c["fdi"]) for c in lista.get("conflicts") or []}
    for motivo in (clinico.get("review") or {}).get("reasons") or []:
        if "ausente" in motivo.lower():
            fuera |= {int(c) for c in _FDI.findall(motivo)}
    return fuera


def _ausentes(z: zipfile.ZipFile, m: dict, dentro: set[str]) -> list[str]:
    """Piezas que el informe da por ausentes y un modelo pone, sin que el caso lo avise.

    ⚠️ **El desacuerdo no es el fallo; callarlo si.** En un caso real el informe decia «Diente
    28 Ausente» —transcripcion de un documento que firmo una persona, Layer 1— y la
    segmentacion emitia un FDI 28 de 275 vertices, que ademas obligaba al watershed de la pose
    a partir la foto en una pieza de mas. Las dos afirmaciones viajaban juntas y nadie las
    cruzaba. Pero el informe y el modelo tambien discrepan por motivos buenos —un implante, un
    diente de leche— y entonces lo que se pide es que el contenedor lo diga.

    Va aqui, en el verificador, y no solo aguas arriba: el formato promete que un `.uos` no se
    contradice, y esa promesa la tiene que poder comprobar quien lo RECIBE, sin acceso al
    pipeline que lo escribio.
    """
    obs = next((a["uri"] for a in m["assets"]
                if a["uri"].endswith("clinical/observations.json") and a["uri"] in dentro), None)
    # Las del escaner y las de cada capa de gaussianas: en un caso de solo gaussianas son las
    # unicas que hay.
    segs = [a for a in m["assets"] if a["uri"] in dentro
            and a["uri"].startswith("derived/seg_") and a["uri"].endswith(".bin")]
    if obs is None or not segs:
        return []
    clinico = json.loads(z.read(obs))
    ausentes = {
        int(t["fdi"]) for t in clinico.get("teeth", [])
        if "ausente" in _terminos(t.get("findings")) and str(t.get("fdi", "")).isdigit()
    }
    listas = [json.loads(z.read(a["sidecar_uri"])).get("dentition") or {}
              for a in segs if a.get("sidecar_uri") in dentro]
    ausentes -= _ya_avisadas(clinico, listas)
    puesto: dict[int, list[str]] = {}
    for a in segs:
        codigos = np.frombuffer(z.read(a["uri"]), dtype="<i2")
        de = "vertice(s)" if a["uri"].startswith("derived/seg_teeth") else "gaussiana(s)"
        for c in sorted(ausentes & {int(c) for c in np.unique(codigos)}):
            puesto.setdefault(c, []).append(
                f"{int((codigos == c).sum()):,} {de} en {a['uri']}")
    return [
        f"el informe da por AUSENTE la pieza FDI {c} y la segmentacion la pone "
        f"({'; '.join(donde)}), sin que nada lo avise. Puede ser un implante, un diente de "
        "leche o la numeracion corrida: lo tiene que mirar una persona"
        for c, donde in sorted(puesto.items())
    ]


def _escena(z: zipfile.ZipFile, m: dict, dentro: set[str]) -> list[str]:
    """Que las etiquetas del escaner indexen los vertices de su escena."""
    seg = next((a for a in m["assets"] if a["uri"].startswith("derived/seg_teeth")), None)
    if seg is None:
        return []
    # La de `scene/`: la apariencia tambien es un glTF, y sus vertices son gaussianas.
    glb = next((a for a in m["assets"]
                if a.get("media_type") == "model/gltf-binary"
                and a["uri"] in dentro and not a["uri"].startswith("derived/")), None)
    if glb is None:
        return ["derived/seg_teeth viaja y la escena glTF no: esas etiquetas indexan sus "
                "vertices, asi que no indexan nada"]
    if seg["uri"] not in dentro:
        return []
    doc = _json_glb(z.read(glb["uri"]))
    vertices = doc["accessors"][
        doc["meshes"][0]["primitives"][0]["attributes"]["POSITION"]]["count"]
    codigos = len(z.read(seg["uri"])) // 2
    if vertices == codigos:
        return []
    return [f"seg_teeth trae {codigos:,} codigos y la escena {vertices:,} vertices: "
            "no se pueden cruzar por indice"]


def verifica(ruta: Path) -> list[str]:
    """Las incoherencias encontradas. Vacia si el contenedor no se contradice."""
    with zipfile.ZipFile(ruta) as z:
        dentro = set(z.namelist())
        m = json.loads(z.read("manifest.json"))
        return [*_rutas(m, dentro), *_capas(z, m, dentro),
                *_ausentes(z, m, dentro), *_escena(z, m, dentro)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("caso", type=Path)
    args = ap.parse_args()

    fallos = verifica(args.caso)
    if not fallos:
        print(f"✓ {args.caso.name}: no se contradice a si mismo")
        return 0
    print(f"✗ {args.caso.name}: {len(fallos)} incoherencia(s)")
    for f in fallos:
        print(f"  · {f}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
