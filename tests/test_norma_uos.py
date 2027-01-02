"""Lo que la norma del formato enseña con código y con ejemplos funciona de verdad.

Una receta que no se ejecuta envejece sin que nadie se entere: la de añadir un fichero y la de
escribir la versión siguiente llamaban a funciones que ya no existían.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import zipfile
from pathlib import Path
from typing import Any

import pytest

RAIZ = Path(__file__).resolve().parents[1]
NORMA = (RAIZ / "docs" / "spec" / "uos-format-spec-v0.4.tex").read_text(encoding="utf-8")


def _listados(estilo: str, texto: str = NORMA) -> list[str]:
    entorno = rf"\\begin\{{lstlisting\}}\[style={estilo}[^\]]*\]\n(.*?)\\end\{{lstlisting\}}"
    return re.findall(entorno, texto, re.S)


def test_las_recetas_se_ejecutan_tal_como_estan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from uos import UOSExportAgent, read_manifest, validate

    shutil.copy(RAIZ / "fixtures" / "uos-0.4" / "gaussian-layers.uos", tmp_path / "case.uos")
    (tmp_path / "photo_09.jpg").write_bytes(b"\xff\xd8\xff\xd9")
    monkeypatch.chdir(tmp_path)
    recetas = _listados("py", NORMA.split(r"\section{Recipes}", 1)[1])
    assert len(recetas) == 3
    espacio: dict[str, Any] = {}
    for receta in recetas:
        exec(compile(receta, "<receta de la norma>", "exec"), espacio)  # noqa: S102

    antes, despues = read_manifest(Path("case.uos")), read_manifest(Path("case-v2.uos"))
    informe = validate(Path("case-v2.uos"))
    assert informe.valid, informe.errors
    assert informe.version == validate(Path("case.uos")).version + 1
    assert {a.id for a in despues.assets} - {a.id for a in antes.assets} == {"asset.img_009"}
    # El manifiesto nuevo dice cuándo y con qué se escribió él, no el anterior.
    assert despues.created > antes.created
    assert despues.generator["version"] == UOSExportAgent.version


def test_el_digesto_de_una_serie_es_el_que_calcula_el_programa() -> None:
    from uos.manifiesto import Part, digesto_de_partes

    codigo = next(c for c in _listados("py") if "def digest_of_parts" in c)
    espacio: dict[str, Any] = {"hashlib": hashlib}
    exec(compile(codigo, "<norma>", "exec"), espacio)  # noqa: S102
    con_uid = [Part(name=f"{i}.dcm", sha256=f"{i}" * 64, bytes=i, sop_instance_uid=f"1.2.{9 - i}",
                    pixel_data_sha256=f"{i + 1}" * 64) for i in range(1, 5)]
    sin_uid = [p.model_copy(update={"sop_instance_uid": None}) for p in con_uid]
    for partes in (con_uid, sin_uid, [*con_uid[:2], *sin_uid[2:]]):
        assert espacio["digest_of_parts"](partes) == digesto_de_partes(partes)


#: Mapas cuyas claves son nombres (de assets, de dientes, de programas) y no campos.
_POR_NOMBRE = {"fhir_map", "extensions", "corrections", "assets", "software", "seeds", "when"}
#: Notas para una persona y ajustes de cada programa: la norma dice que están, no qué llevan.
_LIBRES = {"dentition", "gingival_margin", "per_tooth_boundary", "parameters"}


def _claves(nodo: Any, por_nombre: bool = False) -> set[str]:
    if isinstance(nodo, list):
        return {c for hijo in nodo for c in _claves(hijo)}
    if not isinstance(nodo, dict):
        return set()
    return (set() if por_nombre else set(nodo)).union(
        *(_claves(hijo, c in _POR_NOMBRE) for c, hijo in nodo.items() if c not in _LIBRES))


def test_la_norma_nombra_cada_clave_que_escribe_el_programa() -> None:
    """Una clave que sale en un contenedor y no está en la norma no la entiende nadie de fuera."""
    texto = NORMA.split("% generado: manifiesto-completo")
    texto = (texto[0] + texto[1].split("% /generado: manifiesto-completo")[1]).replace(
        r"\allowbreak", "")
    claves: dict[str, str] = {}
    for fichero in sorted((RAIZ / "fixtures" / "uos-0.4").glob("*.uos")):
        if fichero.name == "another-writers-extension.uos":
            continue
        with zipfile.ZipFile(fichero) as z:
            for entrada in z.infolist():
                if (entrada.filename.endswith(".json") and not entrada.flag_bits & 1
                        and not entrada.filename.startswith("planning/")):
                    for clave in _claves(json.loads(z.read(entrada))):
                        claves.setdefault(clave, f"{fichero.name}:{entrada.filename}")
    claves.pop("field_from_the_future")
    faltan = {c: d for c, d in claves.items()
              if c.replace("_", r"\_") not in texto and f'"{c}"' not in texto}
    assert not faltan, faltan


@pytest.mark.parametrize(("pista", "modelo"), [
    ('"transform_4x4_row_major"', "Registration"),
    ('"id": "asset.ios"', "Asset"),
    ('"profile": "DICOM', "Deidentification"),
    ('"projection":', "Projection"),
])
def test_los_ejemplos_enteros_encajan_en_el_contrato(pista: str, modelo: str) -> None:
    from uos import manifiesto

    texto = next(c for c in _listados("js") if pista in c)
    datos = json.loads(texto if texto.lstrip().startswith("{") else "{" + texto + "}")
    if len(datos) == 1:
        datos = next(iter(datos.values()))
    getattr(manifiesto, modelo).model_validate(datos)
