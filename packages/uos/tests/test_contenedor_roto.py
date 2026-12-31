"""Lo que llega dañado o con otra forma se DICE: el validador ni revienta ni lo salta callando.

Lo que se le pasa a un validador lo ha escrito otro, y puede venir cortado de una descarga, con un
byte cambiado, cifrado o con un JSON de otra forma. Parte del banco de `fixtures/`.
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import pytest
from uos import validate
from uos.contenedor import MANIFIESTO

BANCO = Path(__file__).resolve().parents[3] / "fixtures" / "uos-0.4"
VALIDO, SERIE = BANCO / "valid.uos", BANCO / "series-complete.uos"
SIDECAR = "volume/ct_001.volume.json"


def _codigos(ruta: Path) -> set[str]:
    return {e.code.removeprefix("UOS-E-0").lstrip("0") for e in validate(ruta).errors}


def _con_un_byte_cambiado(origen: Path, entrada: str, destino: Path) -> Path:
    """El mismo fichero con un byte de `entrada` cambiado en el disco, como lo dejaría un fallo."""
    with zipfile.ZipFile(origen) as z:
        i = z.getinfo(entrada)
    crudo = bytearray(origen.read_bytes())
    crudo[i.header_offset + 30 + len(i.filename.encode()) + len(i.extra) + i.file_size // 2] ^= 255
    destino.write_bytes(crudo)
    return destino


def _con(origen: Path, destino: Path, cambios: dict[str, bytes | None], toca=lambda doc: None
         ) -> Path:
    """`origen` con otras entradas (`None` la quita), y el manifiesto con sus hash al día."""
    with zipfile.ZipFile(origen) as z:
        entradas = {i.filename: z.read(i.filename) for i in z.infolist()}
    doc = json.loads(entradas.pop(MANIFIESTO))
    entradas = {n: cambios.get(n, c) for n, c in entradas.items()
                if not n.startswith("provenance/")}
    doc["provenance"] = {"chain": None, "prev_manifest_sha256": None}
    for a in doc["assets"]:
        if (nuevo := cambios.get(a["uri"])) is not None:
            a["sha256"], a["bytes"] = hashlib.sha256(nuevo).hexdigest(), len(nuevo)
    toca(doc)
    with zipfile.ZipFile(destino, "w") as z:
        z.writestr(MANIFIESTO, json.dumps(doc))
        for nombre, crudo in entradas.items():
            if crudo is not None:
                z.writestr(nombre, crudo)
    return destino


@pytest.mark.parametrize(("origen", "entrada", "check"), [
    (VALIDO, MANIFIESTO, "4"),
    (VALIDO, "scene/scene.glb", "5"),
    (VALIDO, "clinical/observations.json", "5"),
    (VALIDO, "views.json", "13"),
    (VALIDO, "provenance/chain.json", "9"),
    (SERIE, "volume/ct_001/slice_0007.dcm", "7"),
    (SERIE, SIDECAR, "17q"),
])
def test_un_byte_cambiado_es_un_error_y_dice_de_que_fichero(origen, entrada, check, tmp_path):
    roto = _con_un_byte_cambiado(origen, entrada, tmp_path / "roto.uos")
    assert check in _codigos(roto)
    assert any(entrada.rsplit("/", 1)[-1] in e for e in validate(roto).errors)


def test_un_asset_danado_no_esconde_al_siguiente(tmp_path):
    roto = _con_un_byte_cambiado(VALIDO, "scene/scene.glb", tmp_path / "uno.uos")
    roto = _con_un_byte_cambiado(roto, "clinical/observations.json", tmp_path / "dos.uos")
    assert {e.path for e in validate(roto).errors if e.check == "5"} == {
        "assets[asset.scene]", "assets[asset.clinical]"}


@pytest.mark.parametrize("crudo", [b"", b"esto no es un zip", VALIDO.read_bytes()[:20_000]])
def test_lo_que_no_es_un_zip_o_esta_cortado_es_un_error(crudo, tmp_path):
    (tmp_path / "x.uos").write_bytes(crudo)
    assert _codigos(tmp_path / "x.uos") == {"1"}


def test_una_entrada_cifrada_es_un_error(tmp_path):
    crudo = bytearray(VALIDO.read_bytes())
    with zipfile.ZipFile(VALIDO) as z:
        ultima = z.infolist()[-1]
    crudo[ultima.header_offset + 6] |= 1
    crudo[crudo.rindex(b"PK\x01\x02") + 8] |= 1
    (tmp_path / "x.uos").write_bytes(crudo)
    assert "5" in _codigos(tmp_path / "x.uos")


def _glb(doc: bytes) -> bytes:
    doc += b" " * (-len(doc) % 4)
    return (b"glTF\x02\0\0\0" + (20 + len(doc)).to_bytes(4, "little")
            + len(doc).to_bytes(4, "little") + b"JSON" + doc)


@pytest.mark.parametrize(("origen", "entrada", "crudo", "check"), [
    (VALIDO, "clinical/observations.json", b"{no es json", "17d"),
    (VALIDO, "clinical/observations.json", b"[]", "17d"),
    (VALIDO, "clinical/observations.json", b'{"teeth": null}', "17d"),
    (VALIDO, "clinical/observations.json", b'{"teeth": [{"ph": {"regulatory": 1}}]}', "17d"),
    (VALIDO, "clinical/observations.json", b'{"measurements": ["x"]}', "17d"),
    (VALIDO, "views.json", b"[]", "13"),
    (VALIDO, "views.json", b'{"views": null}', "13"),
    (VALIDO, "scene/scene.glb", _glb(b"{no es json"), "17b"),
    (VALIDO, "scene/scene.glb", _glb(b'{"meshes": [3]}'), "17b"),
    (VALIDO, "scene/scene.glb", _glb(b'{"nodes": [3]}'), "17m"),
    (SERIE, SIDECAR, b"{no es json", "17q"),
    (SERIE, SIDECAR, b"[]", "17q"),
])
def test_un_json_de_otra_forma_es_un_error_de_su_comprobacion(origen, entrada, crudo, check,
                                                              tmp_path):
    """Que lo que hay que mirar no se deje leer no es que esté bien."""
    assert check in _codigos(_con(origen, tmp_path / "x.uos", {entrada: crudo}))


@pytest.mark.parametrize("crudo", [b"[]", b"null", b"3"])
def test_un_manifiesto_que_no_es_un_objeto_es_un_error(crudo, tmp_path):
    with zipfile.ZipFile(tmp_path / "x.uos", "w") as z:
        z.writestr(MANIFIESTO, crudo)
    assert _codigos(tmp_path / "x.uos") == {"4"}


@pytest.mark.parametrize(("cambios", "toca"), [
    ({"clinical/observations.json": b'{"teeth": {"Ana Ejemplo": 1}}'}, lambda doc: None),
    ({"views.json": b'{"views": [{"id": "Ana Ejemplo"}]}'}, lambda doc: None),
    ({"metadata/fidelity-provenance.json": b'{"assets": "Ana Ejemplo"}'}, lambda doc: None),
    ({}, lambda doc: doc.update(subject="Ana Ejemplo")),
])
def test_el_error_no_cita_lo_que_ponia(cambios, toca, tmp_path):
    """El informe de validación se pega en un correo o en un registro; el contenido, no."""
    informe = validate(_con(VALIDO, tmp_path / "x.uos", cambios, toca))
    assert not informe.valid
    assert "Ana Ejemplo" not in json.dumps(informe.as_dict(), ensure_ascii=False)


def test_un_sidecar_declarado_que_no_viaja_es_un_error_tambien_si_el_original_no_viaja(tmp_path):
    """⚠️ Solo se miraba en las series que van dentro, y lo normal es que no vayan.

    Y no era solo un fichero de menos: si una capa medida de un CBCT pierde el suyo, nadie sabe
    que es medida y la regla de la cara (17e) se da por cumplida.
    """
    assert _codigos(_con(SERIE, tmp_path / "a.uos", {SIDECAR: None})) == {"8"}

    def lo_declara(doc: dict) -> None:
        externo = next(a for a in doc["assets"] if a["external"])
        externo["sidecar_uri"] = "volume/ct_001.volume.json"

    assert _codigos(_con(VALIDO, tmp_path / "b.uos", {}, lo_declara)) == {"8"}
