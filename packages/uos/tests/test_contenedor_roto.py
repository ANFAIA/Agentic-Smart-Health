"""Lo que llega dañado o con otra forma se DICE: el validador ni revienta ni lo salta callando.

Lo que se le pasa a un validador lo ha escrito otro, y puede venir cortado de una descarga, con un
byte cambiado, cifrado o con un JSON de otra forma. Parte del banco de `fixtures/`.
"""

from __future__ import annotations

import hashlib
import json
import struct
import warnings
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
from uos import read_manifest, validate, write_uos
from uos.contenedor import MANIFIESTO
from uos.manifiesto import Manifest
from uos.validador import NO_VALIDA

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


@pytest.mark.parametrize("roto", ["compressed", "manifest-not-first", "repeated-key"])
def test_lo_que_se_deja_de_mirar_tampoco_se_puede_mandar_y_se_dice_por_que(roto):
    """Si se cortaba antes de mirar el perfil, salía «no» sin ninguna razón."""
    informe = validate(BANCO / f"{roto}.uos")
    assert not informe.distributable and informe.not_distributable_because == [NO_VALIDA]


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


# --- un contenedor pequeño, escrito a mano --------------------------------------- #
IDENTIDAD = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]


def _asset(id_: str, uri: str, crudo: bytes, capa: int = 1, **mas: Any) -> dict[str, Any]:
    return {"id": id_, "kind": "mesh_gs_scene", "visit": "v1", "uri": uri,
            "sha256": hashlib.sha256(crudo).hexdigest(), "bytes": len(crudo),
            "media_type": "application/octet-stream", "frame": "f",
            "regulatory": {"layer": capa, "clearances": []}, **mas}


def _caja(ruta: Path, assets: list[dict], dentro: list[tuple[str, bytes]], **mas: Any) -> Path:
    doc = {"uos_version": "0.4", "case_id": "c", "created": "2026-12-01T10:00:00Z",
           "generator": {"name": "otro", "version": "1"}, "phi_state": "identified",
           "subject": {"pseudonym": "A1"}, "canonical_frame": {"id": "f"},
           "visits": [{"id": "v1", "date": "2026-12-01"}], "assets": assets,
           "occlusion": "single_arch", **mas}
    with zipfile.ZipFile(ruta, "w") as z, warnings.catch_warnings():
        warnings.simplefilter("ignore")  # dos entradas con el mismo nombre, a propósito
        z.writestr(MANIFIESTO, json.dumps(doc))
        for nombre, crudo in dentro:
            z.writestr(nombre, crudo)
    return ruta


def _nube(opacidad: float = 0.5, sin: str = "", binario: bool = True, enteros: bool = False,
          toca=lambda doc: None) -> bytes:
    """Un GLB con dos gaussianas bien escritas, menos lo que se pida."""
    giro = ("VEC4", (0, 0, 0, 127) * 2) if enteros else ("VEC4", (0, 0, 0, 1) * 2)
    datos = {"POSITION": ("VEC3", (0, 0, 0, 1, 1, 1)), "ROTATION": giro,
             "SCALE": ("VEC3", (.1,) * 6), "OPACITY": ("SCALAR", (opacidad, .5)),
             "SH_DEGREE_0_COEF_0": ("VEC3", (0,) * 6)}
    crudo, accesores, vistas, atributos = b"", [], [], {}
    for i, (nombre, (tipo, v)) in enumerate(datos.items()):
        clave = nombre if nombre == "POSITION" else f"KHR_gaussian_splatting:{nombre}"
        if nombre != sin:
            atributos[clave] = i
        entero = enteros and nombre == "ROTATION"
        bytes_ = struct.pack(f"<{len(v)}{'b' if entero else 'f'}", *v)
        accesores.append({"bufferView": i, "componentType": 5120 if entero else 5126, "count": 2,
                          "type": tipo, **({"normalized": True} if entero else {})})
        vistas.append({"buffer": 0, "byteOffset": len(crudo), "byteLength": len(bytes_)})
        crudo += bytes_
    doc = {"asset": {"version": "2.0"}, "accessors": accesores, "bufferViews": vistas,
           "buffers": [{"byteLength": len(crudo)}], "nodes": [{}],
           "meshes": [{"primitives": [{"mode": 0, "attributes": atributos}]}]}
    toca(doc)
    texto = json.dumps(doc).encode()
    texto += b" " * (-len(texto) % 4)
    trozos = struct.pack("<I4s", len(texto), b"JSON") + texto
    if binario:
        trozos += struct.pack("<I4s", len(crudo), b"BIN\0") + crudo
    return b"glTF" + struct.pack("<II", 2, 12 + len(trozos)) + trozos


ESCENA = "scene/scene.glb"


def _escena(ruta: Path, crudo: bytes, **mas: Any) -> Path:
    return _caja(ruta, [_asset("asset.e", ESCENA, crudo)], [(ESCENA, crudo)], **mas)


def test_el_contenedor_pequeno_es_valido(tmp_path):
    """Si no lo fuera, los demás no probarían nada."""
    assert not validate(_escena(tmp_path / "x.uos", _nube())).errors


@pytest.mark.parametrize("donde", ["versión necesaria", "dónde empieza", "nombre con tilde"])
def test_un_byte_cambiado_en_las_cabeceras_del_zip_es_un_error(donde, tmp_path):
    """Cada uno acababa en una excepción distinta de `zipfile`, y una parecía de la máquina."""
    e = _nube()
    ruta = _caja(tmp_path / "x.uos", [_asset("asset.e", ESCENA, e)], [(ESCENA, e), ("ñ.txt", b"x")])
    crudo = bytearray(ruta.read_bytes())
    pos, valor = {"versión necesaria": (crudo.rindex(b"PK\x01\x02") + 6, 64),
                  "dónde empieza": (crudo.rindex(b"PK\x05\x06") + 18, 128),
                  "nombre con tilde": (crudo.rindex("ñ".encode()), 255)}[donde]
    crudo[pos] = valor
    ruta.write_bytes(crudo)
    assert _codigos(ruta) == {"1"}


@pytest.mark.parametrize("matriz", [
    [0] * 16,
    [2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 1],
    [-1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
    [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 5, 0, 0, 1],
    [1, 0, 0, float("nan"), 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
])
@pytest.mark.parametrize("dos_caminos", [False, True])
def test_una_registracion_que_no_es_un_giro_y_una_traslacion_es_un_error(matriz, dos_caminos,
                                                                         tmp_path):
    """Con la matriz a cero y un solo camino pasaba por buena; con dos, reventaba al invertirla."""
    e = _nube()
    r = {"id": "r1", "source_frame": "g", "target_frame": "f", "method": "manual",
         "operator": "user:x", "transform_4x4_row_major": IDENTIDAD}
    mala = {**r, "id": "r2", "transform_4x4_row_major": matriz}
    if dos_caminos:
        mala |= {"source_frame": "f", "target_frame": "g"}
    ruta = _caja(tmp_path / "x.uos", [_asset("asset.e", ESCENA, e, frame="g")], [(ESCENA, e)],
                 frames=[{"id": "g"}], registrations=[r, mala] if dos_caminos else [mala])
    assert [(e.check, e.path) for e in validate(ruta).errors] == [("15", "registrations[r2]")]


ESPEJO = [[1, 0, 0], [0, 1, 0], [0, 0, -1]]


@pytest.mark.parametrize("mano, giro, codigos", [
    ("right", [[-.538, .334, -.775], [-.238, .821, .519], [.809, .463, -.362]], set()),
    ("left", ESPEJO, set()), ("Right", ESPEJO, {"15"})])
def test_un_giro_con_tres_decimales_vale_y_un_espejo_solo_entre_manos_distintas(
        mano, giro, codigos, tmp_path):
    e = _nube()
    matriz = [*giro[0], 10, *giro[1], 20, *giro[2], 30, 0, 0, 0, 1]
    r = {"id": "r1", "source_frame": "g", "target_frame": "f", "method": "manual",
         "operator": "user:x", "transform_4x4_row_major": matriz}
    ruta = _caja(tmp_path / "x.uos", [_asset("asset.e", ESCENA, e, frame="g")], [(ESCENA, e)],
                 frames=[{"id": "g", "handedness": mano}], registrations=[r])
    assert _codigos(ruta) == codigos


def _etiquetas(ruta: Path, escena: bytes, codigos: tuple[int, int] = (11, 12), de: str = "asset.e",
               uri: str = "derived/seg.bin", _meta: dict[str, Any] | None = None,
               **encoding: Any) -> Path:
    crudo = struct.pack("<2h", *codigos)
    meta = json.dumps({"model": {"name": "m"}, "source_assets": [de],
                       "encoding": {"dtype": "int16-le", **encoding}, **(_meta or {})}).encode()
    seg = _asset("asset.s", uri, crudo, 3, sidecar_uri="derived/seg.meta.json", kind="derived_seg")
    return _caja(ruta, [_asset("asset.e", ESCENA, escena), seg],
                 [(ESCENA, escena), (uri, crudo), ("derived/seg.meta.json", meta)])


def test_una_segmentacion_en_otro_formato_vale_y_se_dice_que_no_se_ha_comprobado(tmp_path):
    """Un volumen con etiquetas o un STL por diente no son una lista de códigos."""
    for uri, formato in (("derived/ct_labels.nii.gz", "NIfTI-1"), ("derived/11.stl", "STL")):
        informe = validate(_etiquetas(tmp_path / "x.uos", _nube(), uri=uri, dtype=None,
                                      format=formato))
        assert informe.valid and [w for w in informe.warnings if w.check == "17j"]
    # Si se llama `seg_*`, tiene que serlo, y no decir que sus números son de otro tamaño.
    for encoding in ({"dtype": None}, {"dtype": "uint8", "count": 2}):
        assert _codigos(_etiquetas(tmp_path / "x.uos", _nube(), uri="derived/seg_x.bin",
                                   **encoding)) == {"17j"}


def test_lo_que_no_se_puede_leer_no_se_da_por_bueno(tmp_path):
    """Un hash al día no dice que lo de dentro se entienda, y esto salía `valid`."""
    x = tmp_path / "x.uos"
    with zipfile.ZipFile(VALIDO) as z:
        entera = z.read(ESCENA)
    assert "17i" in _codigos(_escena(x, entera[: len(entera) // 2]))
    assert _codigos(_escena(x, _nube(binario=False))) == {"17i"}
    assert _codigos(_escena(x, _nube(opacidad=float("nan")))) == {"17i"}
    assert _codigos(_caja(x, [_asset("asset.p", "scene/campo.ply", b"nada")],
                          [("scene/campo.ply", b"nada")])) == {"17b"}
    assert not _codigos(_etiquetas(x, _nube(), count=2))
    assert not _codigos(_etiquetas(x, _nube(), count=2.0))
    assert _codigos(_etiquetas(x, _nube())) == {"17j"}
    assert _codigos(_etiquetas(x, _nube(), codigos=(999, 999))) == {"17j"}
    assert _codigos(_etiquetas(x, _nube(), count="dos")) == {"17j"}
    assert _codigos(_etiquetas(x, _nube(), count=2, de="asset.nadie")) == {"17f"}
    assert _codigos(_etiquetas(x, _nube(sin="POSITION"), count=2,
                               source_positions_sha256="0" * 64)) == {"17i", "17j"}


def test_un_descriptor_danado_en_disco_es_un_error(tmp_path):
    """Es quien dice si la capa es una medida, y de eso depende la regla de la cara (17e)."""
    e, descriptor = _nube(), b'{"measured": true}'
    ruta = _caja(tmp_path / "x.uos", [_asset("asset.e", ESCENA, e, sidecar_uri="scene/d.gs.json")],
                 [(ESCENA, e), ("scene/d.gs.json", descriptor)])
    assert not _codigos(ruta)
    crudo = bytearray(ruta.read_bytes())
    crudo[crudo.index(descriptor) + 5] = 0
    ruta.write_bytes(crudo)
    assert _codigos(ruta) == {"8"}


def _pon(doc: dict, donde: str, valor: Any) -> None:
    *camino, ultimo = [int(x) if x.isdigit() else x for x in donde.split(".")]
    for paso in camino:
        doc = doc[paso]
    doc[ultimo] = valor


@pytest.mark.parametrize(("como", "avisa"), [
    ({"enteros": True}, False),
    ({"toca": lambda doc: _pon(doc, "nodes.0.extras", "un texto")}, False),
    ({"toca": lambda doc: _pon(doc, "meshes.0.primitives.0.extras", 7)}, False),
    ({"toca": lambda doc: _pon(doc, "meshes.0.primitives.0.extensions",
                               {"KHR_gaussian_splatting": {"extensions": {"OTRA": {}}}})}, True),
    ({"toca": lambda doc: doc["accessors"][1].pop("bufferView")}, True),
    ({"toca": lambda doc: _pon(doc, "buffers.0.uri", "aparte.bin")}, True),
])
def test_un_gltf_correcto_no_se_rechaza(como, avisa, tmp_path):
    """Lo que el estándar admite y este validador no sabe comprobar se avisa."""
    informe = validate(_escena(tmp_path / "x.uos", _nube(**como)))
    assert not informe.errors
    assert ("17i" in {w.check for w in informe.warnings}) is avisa


@pytest.mark.parametrize(
    "falta", ["POSITION", "ROTATION", "SCALE", "OPACITY", "SH_DEGREE_0_COEF_0"])
def test_una_gaussiana_a_la_que_le_falta_algo_es_un_error(falta, tmp_path):
    """La extensión pide los cinco, y sin uno el visor no sabe dibujarla."""
    [error] = validate(_escena(tmp_path / "x.uos", _nube(sin=falta))).errors
    assert error.check == "17i" and falta in error


@pytest.mark.parametrize(("extension", "errores", "avisos"), [
    ({}, {"17i"}, False), ({"extensions": {"OTRA": {"bufferView": 0}}}, set(), True)])
def test_lo_que_dice_ser_una_gaussiana_se_mira_aunque_no_traiga_atributos(
        extension, errores, avisos, tmp_path):
    """Comprimida puede no traerlos: eso es glTF correcto y se avisa de que no se comprueba."""
    def toca(doc: dict) -> None:
        doc["meshes"][0]["primitives"][0] = {
            "mode": 0, "attributes": {}, "extensions": {"KHR_gaussian_splatting": extension}}

    informe = validate(_escena(tmp_path / "x.uos", _nube(toca=toca)))
    assert {e.check for e in informe.errors} == errores
    assert ("17i" in {w.check for w in informe.warnings}) is avisos


def test_no_se_cuela_nada_entre_los_nombres(tmp_path):
    """Por nombre solo se lee una de las repetidas, y otro programa puede leer la otra."""
    e = _nube()
    a = [_asset("asset.e", ESCENA, e)]
    assert _codigos(_caja(tmp_path / "a.uos", a, [(ESCENA, b"otra"), (ESCENA, e)])) == {"17g"}
    assert _codigos(_caja(tmp_path / "b.uos", a, [(ESCENA, e), ("otra/", b"algo")])) == {"17g"}


@pytest.mark.parametrize("nombre", [
    "volume/a/../../malo.dcm", "../x.json", "/etc/x.json", "C:/x.json", "scene\\x.json",
    "Peña.json", "x\ny.json"])
def test_ninguna_entrada_lleva_un_nombre_que_la_saque_de_su_carpeta(nombre, tmp_path):
    """Solo se miraba la `uri` de los assets, y quien extraiga lo demás escribe donde no debe."""
    e = _nube()
    ruta = _caja(tmp_path / "x.uos", [_asset("asset.e", ESCENA, e, sidecar_uri=nombre)],
                 [(ESCENA, e), (nombre, b"{}")])
    assert _codigos(ruta) == {"17g"}
    # Y el escritor no lo escribe, venga de donde venga.
    (serie := tmp_path / "serie").mkdir()
    (serie / "Peña.dcm").write_bytes(b"x")
    for mas in ({"extras": {nombre: "{}"}}, {"directorios": {"volume/a/": serie}}):
        with pytest.raises(ValueError, match="§2.1") as e_info:
            write_uos(tmp_path / "y.uos", read_manifest(VALIDO).model_copy(
                update={"assets": []}), [], **mas)
        assert "Peña" not in str(e_info.value) and not (tmp_path / "y.uos").exists()


def _con_el_indice_en_otro_orden(ruta: Path, primero: str) -> Path:
    """Las mismas entradas que `_escena`, con una delante en el fichero y el índice al revés."""
    entradas = {MANIFIESTO: b"", ESCENA: b""}
    with zipfile.ZipFile(_escena(ruta, _nube())) as z:
        entradas = {n: z.read(n) for n in entradas}
    with zipfile.ZipFile(ruta, "w") as z:
        for n in sorted(entradas, key=lambda n: n != primero):
            z.writestr(n, entradas[n])
        z.filelist.reverse()
    return ruta


def test_lo_primero_es_el_manifiesto_en_el_fichero_y_no_en_el_indice(tmp_path):
    """El índice va al final del ZIP y puede ir en otro orden. Quien lee los primeros bytes, no."""
    bien = _con_el_indice_en_otro_orden(tmp_path / "bien.uos", MANIFIESTO)
    mal = _con_el_indice_en_otro_orden(tmp_path / "mal.uos", ESCENA)
    assert not _codigos(bien) and read_manifest(bien).case_id == "c"
    assert _codigos(mal) == {"1"}
    (tmp_path / "con_algo_delante.uos").write_bytes(b"#!/bin/sh\n" + bien.read_bytes())
    assert _codigos(tmp_path / "con_algo_delante.uos") == {"1"}
    for ruta in (mal, tmp_path / "con_algo_delante.uos"):
        with pytest.raises(ValueError, match="lo primero del fichero"):
            read_manifest(ruta)


def test_una_firma_se_avisa_aunque_no_haya_cadena(tmp_path):
    e = _nube()
    informe = validate(_caja(tmp_path / "x.uos", [_asset("asset.e", ESCENA, e)],
                             [(ESCENA, e), ("provenance/signatures/a.sig", b"x")]))
    assert "12" in {w.check for w in informe.warnings}


def _con_una_capa(ruta: Path, columna: str, descriptor: dict | None, phi: str = "pseudonymized",
                  opciones: tuple[str, ...] = ()) -> Path:
    """Un caso listo para mandarse que lleva una capa de gaussianas de una sola columna."""
    ply = (f"ply\nformat binary_little_endian 1.0\nelement vertex 0\nproperty float {columna}\n"
           "end_header\n").encode()
    uri, gs = "scene/campo.ply", "scene/campo.gs.json"
    return _caja(
        ruta, [_asset("asset.campo", uri, ply, sidecar_uri=gs if descriptor else None)],
        [(uri, ply)] + ([(gs, json.dumps(descriptor).encode())] if descriptor else []),
        phi_state=phi, purpose_of_use="second_opinion",
        deidentification={"profile": "DICOM PS3.15 E.1", "options": opciones, "applied_to": []},
        subject={"pseudonym": "A1", "consent": {"scope": ["second_opinion"]}})


@pytest.mark.parametrize(("columna", "descriptor", "sale_la_cara"), [
    ("density", {"measured": True}, True),
    ("density", {"measured": False}, True),
    ("density", None, True),
    ("x", {"measured": True}, True),
    ("x", {"measured": False, "columns": [{"name": "density"}]}, True),
    ("f_dc_0", {"measured": False, "columns": [{"name": "f_dc_0"}]}, False),
])
def test_con_la_densidad_de_un_cbct_no_se_puede_decir_seudonimizado(
    columna, descriptor, sale_la_cara, tmp_path
):
    """Ni con la que midió ni con la que se ajustó a ella, lo diga su descriptor o no."""
    informe = validate(_con_una_capa(tmp_path / "x.uos", columna, descriptor))
    assert {e.check for e in informe.errors} == ({"17e"} if sale_la_cara else set())
    assert informe.distributable is not sale_la_cara
    # Sí, si se limpiaron los rasgos antes de hacer la capa o si no se dice seudonimizado.
    limpia = _con_una_capa(tmp_path / "l.uos", columna, descriptor,
                           opciones=("CleanRecognizableVisualFeatures",))
    assert not _codigos(limpia)
    assert not _codigos(_con_una_capa(tmp_path / "i.uos", columna, descriptor, phi="identified"))


def _para_mandar(doc: dict, *opciones: str) -> None:
    doc["deidentification"]["options"] = list(opciones)
    doc["purpose_of_use"] = "second_opinion"
    doc["subject"]["consent"] = {"scope": ["second_opinion"]}


def test_un_cbct_que_viaja_dentro_tambien_da_la_cara(tmp_path):
    """La regla solo miraba las gaussianas: con la serie entera dentro salía seudonimizado y listo
    para mandarse."""
    def sin_limpiar(doc: dict) -> None:
        _para_mandar(doc)

    def limpio(doc: dict) -> None:
        _para_mandar(doc, "CleanRecognizableVisualFeatures")

    def no_viaja(doc: dict) -> None:
        sin_limpiar(doc)
        [volumen] = doc["assets"]
        volumen.update(external=True, uri=f"sha256:{volumen['sha256']}")

    def identificado(doc: dict) -> None:
        sin_limpiar(doc)
        doc["phi_state"] = "identified"

    with zipfile.ZipFile(SERIE) as z:
        cortes = dict.fromkeys(n for n in z.namelist() if n.startswith("volume/ct_001/"))
    for toca, cambios, codigos, sale in (
            (sin_limpiar, {}, {"17e"}, False), (limpio, {}, set(), True),
            (no_viaja, cortes, set(), True), (identificado, {}, set(), False)):
        ruta = _con(SERIE, tmp_path / "x.uos", cambios, toca)
        assert (_codigos(ruta), validate(ruta).distributable) == (codigos, sale), toca.__name__


def test_decir_que_se_limpio_algo_que_no_esta_se_avisa(tmp_path):
    def dice(*ids: str):
        return lambda doc: doc["deidentification"].update(applied_to=["asset.ct_001", *ids])

    assert not [w for w in _avisos(_con(SERIE, tmp_path / "x.uos", {}, dice()), "17e")
                if not w.routine]
    for de_mas, cita in (("asset.ct_002", True), ("Ana Ejemplo", False)):
        [aviso] = [w for w in _avisos(_con(SERIE, tmp_path / "x.uos", {}, dice(de_mas)), "17e")
                   if not w.routine]
        assert (de_mas in aviso) is cita


def test_una_capa_sin_descriptor_no_se_puede_mandar(tmp_path):
    """Nadie sabe si es una medida."""
    callada = validate(_con_una_capa(tmp_path / "x.uos", "x", None))
    assert callada.valid and not callada.distributable
    assert any("asset.campo" in x for x in callada.not_distributable_because)


@pytest.mark.parametrize(("cambios", "toca"), [
    ({"clinical/observations.json": b'{"teeth": {"Ana Ejemplo": 1}}'}, lambda doc: None),
    ({"views.json": b'{"views": [{"id": "Ana Ejemplo"}]}'}, lambda doc: None),
    ({"metadata/fidelity-provenance.json": b'{"assets": "Ana Ejemplo"}'}, lambda doc: None),
    ({}, lambda doc: doc.update(subject="Ana Ejemplo")),
    ({}, lambda doc: doc["assets"][0].update(uri="fotos/Ana Ejemplo Ñ.jpg")),
    ({}, lambda doc: doc["assets"][0].update(uri="C:/Ana Ejemplo/a.stl", external=True)),
    ({}, lambda doc: doc.update(uos_version="9.0")),
])
def test_el_error_no_cita_lo_que_ponia(cambios, toca, tmp_path):
    """El informe de validación se pega en un correo o en un registro; el contenido, no.

    Tampoco el nombre del `.uos`, que sale de la carpeta del caso.
    """
    informe = validate(_con(VALIDO, tmp_path / "Ana Ejemplo.uos", cambios, toca))
    assert not informe.valid
    assert "Ana Ejemplo" not in json.dumps(informe.as_dict(), ensure_ascii=False)


@pytest.mark.parametrize("como", [zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED])
def test_una_carpeta_comprimida_a_mano_no_deja_el_nombre_en_el_informe(como, tmp_path):
    with zipfile.ZipFile(tmp_path / "x.uos", "w") as z:
        if como is zipfile.ZIP_DEFLATED:
            z.writestr(MANIFIESTO, "{}")
        z.writestr("Ana Ejemplo/manifest.json", "{}", compress_type=como)
    informe = validate(tmp_path / "x.uos")
    assert {e.check for e in informe.errors} == {"2" if como is zipfile.ZIP_DEFLATED else "1"}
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


def _avisos(ruta: Path, check: str) -> list[str]:
    informe = validate(ruta)
    assert not informe.errors, informe.errors
    return [w for w in informe.warnings if w.check == check]


REGISTRO = {"id": "r1", "source_frame": "g", "target_frame": "f", "method": "manual",
            "operator": "user:x", "transform_4x4_row_major": IDENTIDAD}


@pytest.mark.parametrize(("marco", "declara", "donde"), [
    ("f", [], ["registrations[r1]"]),
    ("g", [], ["registrations[r1]", "assets[asset.e]"]),
    ("h", [{"id": "g"}], ["assets[asset.e]"]),
    ("g", [{"id": "g"}], []),
])
def test_todo_marco_que_se_nombra_esta_declarado(marco, declara, donde, tmp_path):
    """Sin declarar no se sabe en qué ejes va, y un volumen se saltaba además la 17q."""
    e = _nube()
    ruta = _caja(tmp_path / "x.uos", [_asset("asset.e", ESCENA, e, frame=marco)], [(ESCENA, e)],
                 frames=declara, registrations=[REGISTRO])
    assert [(x.check, x.path) for x in validate(ruta).errors] == [("15", d) for d in donde]


@pytest.mark.parametrize(("dice", "errores", "avisos"), [
    ({"operator": None}, {"17c"}, 1),
    ({"operator": None, "regulatory": {"layer": 2}}, set(), 1),
    ({"operator": None, "regulatory": {"layer": 2}, "verified_by": "user:y"}, set(), 0),
    ({"operator": ""}, {"17c"}, 1),
    ({"operator": "user:x"}, set(), 0),
])
def test_de_un_registro_que_no_dice_quien_lo_hizo_no_se_supone_que_fue_una_persona(
        dice, errores, avisos, tmp_path):
    """Sin `operator`, sin capa y sin revisar salía válido y sin un aviso."""
    e = _nube()
    ruta = _caja(tmp_path / "x.uos", [_asset("asset.e", ESCENA, e, frame="g")], [(ESCENA, e)],
                 frames=[{"id": "g"}], registrations=[{**REGISTRO, **dice}])
    assert _codigos(ruta) == errores
    assert sum(w.check == "16" for w in validate(ruta).warnings) == avisos


@pytest.mark.parametrize("nombre", ["clinical/observations.json", "derived/seg_teeth.meta.json"])
def test_lo_que_ningun_asset_declara_no_viaja(nombre, tmp_path):
    """La capa clínica pasaba por el sitio en el que está, y un `.meta.json`, por su vecino."""
    e, seg = _nube(), struct.pack("<2h", 11, 12)
    meta = json.dumps({"model": {"name": "m"}, "source_assets": ["asset.e"],
                       "encoding": {"dtype": "int16-le", "count": 2}}).encode()
    assets = [_asset("asset.e", ESCENA, e), _asset(
        "asset.s", "derived/seg_teeth.bin", seg, 3, kind="derived_seg",
        sidecar_uri="derived/otro.json")]
    dentro = [(ESCENA, e), ("derived/seg_teeth.bin", seg), ("derived/otro.json", meta)]
    assert not _codigos(_caja(tmp_path / "a.uos", assets, dentro))
    assert _codigos(_caja(tmp_path / "b.uos", assets, [*dentro, (nombre, b"{}")])) == {"17g"}


def test_en_cuarentena_se_trata_como_identificado(tmp_path):
    """Nadie ha mirado todavía si identifica a alguien: no se le pide que lo diga, ni se manda."""
    for phi, motivo in (("identified", "lleva dato"), ("quarantined", "nadie ha mirado")):
        informe = validate(_con_una_capa(tmp_path / "x.uos", "density", {"measured": True}, phi))
        assert informe.valid and not informe.distributable
        assert any(motivo in x for x in informe.not_distributable_because)
    e = _nube()
    assert not _codigos(_escena(tmp_path / "y.uos", e, phi_state="quarantined"))
    assert _codigos(_escena(tmp_path / "y.uos", e, phi_state="anonymized")) == {"17e"}


def test_un_manifiesto_sin_version_o_con_algo_repetido_es_un_error(tmp_path):
    x = tmp_path / "x.uos"
    assert _codigos(_con(VALIDO, x, {}, lambda doc: doc.pop("uos_version"))) == {"4"}
    e = _nube()
    dos = [_asset("asset.e", ESCENA, e), _asset("asset.e", "scene/otra.glb", e)]
    assert _codigos(_caja(x, dos, [(ESCENA, e), ("scene/otra.glb", e)])) == {"4"}
    # Un lector se queda con la primera clave y otro con la última.
    for repite in ('{"phi_state": "anonymized", ', '{"subject": {"pseudonym": "Ana Ejemplo", '
                   '"pseudonym": "A1"}, '):
        with zipfile.ZipFile(_escena(x, e)) as z:
            doc = json.loads(z.read(MANIFIESTO))
        if "subject" in repite:
            del doc["subject"]
        with zipfile.ZipFile(x, "w") as z:
            z.writestr(MANIFIESTO, repite + json.dumps(doc)[1:])
            z.writestr(ESCENA, e)
        [error] = validate(x).errors
        assert error.check == "4" and "Ana Ejemplo" not in error


@pytest.mark.parametrize(("mas", "vale"), [
    ({"uos_version": "00.4"}, False), ({"uos_version": "0.4.0"}, False),
    ({"uos_version": " 0.4"}, False), ({"uos_version": "0"}, False),
    ({"visits": [{"id": "v1", "date": "2026-12"}]}, True),
    ({"visits": [{"id": "v1", "date": "2026"}]}, True),
    ({"visits": [{"id": "v1", "date": "01/12/2026"}]}, False),
    ({"visits": [{"id": "v1", "date": "2026-02-30"}]}, False),
    ({"visits": [{"id": "v1", "date": ""}]}, False),
    ({"created": "2026-12-01T10:00:00.5+02:00"}, True),
    ({"created": "2026-12-01T10:00:00"}, False), ({"created": "2026-12-01"}, False),
    ({"created": "2026-12-01 10:00:00Z"}, False), ({"created": "1700000000"}, False),
    ({"created": 1700000000}, False),
    ({"frames": [{"id": "g"}], "registrations": [{**REGISTRO, "computed": "2026-12-01"}]}, False),
])
def test_la_version_el_dia_y_la_hora_van_de_una_sola_manera(mas, vale, tmp_path):
    """Una fecha que cada uno lee a su modo es otra fecha: `01/12/2026` es enero o diciembre."""
    assert _codigos(_escena(tmp_path / "x.uos", _nube(), **mas)) == (set() if vale else {"4"})


def test_una_hora_sin_zona_tampoco_se_escribe():
    with pytest.raises(ValueError, match="RFC 3339"):
        Manifest.model_validate({**read_manifest(VALIDO).model_dump(),
                                 "created": datetime(2026, 12, 1, 10)})


@pytest.mark.parametrize("mas", [
    {"frames": [{"id": "g"}, {"id": "g", "handedness": "right"}]},
    {"registrations": [REGISTRO, REGISTRO], "frames": [{"id": "g"}]},
    {"visits": [{"id": "v1", "date": "2026-12-01"}] * 2},
    {"visits": []},
    {"frames": [{"id": "g", "units": "cm"}]},
    {"canonical_frame": {"id": "f", "handedness": "left"}},
])
def test_lo_que_se_cita_por_su_id_existe_y_es_uno(mas, tmp_path):
    assert len(_avisos(_escena(tmp_path / "x.uos", _nube(), **mas), "17v")) == 1
    assert not _avisos(_escena(tmp_path / "y.uos", _nube(), frames=[{"id": "g"}]), "17v")


PINTA = {"KHR_gaussian_splatting": {"kernel": "ellipse", "colorSpace": "srgb_rec709_display"}}


def _con_malla(doc: dict, *colgados: dict, raiz: dict | None = None) -> None:
    """La escena como la pide la norma: un solo nodo, con la malla, y las capas colgadas de él."""
    doc["meshes"].append({"primitives": [{"attributes": {"POSITION": 0}}]})
    doc["scenes"] = [{"nodes": [0]}]
    doc["nodes"] = [{"mesh": 1, "children": list(range(1, len(colgados) + 1)), **(raiz or {})},
                    *colgados]


def _dos_capas(ruta: Path, *, cuelga: str | None = "scene/campo.ply", capa: int = 1,
               pinta: dict = PINTA, escena=lambda doc: None, **descriptor: Any) -> Path:
    """Una escena con su malla y sus gaussianas, y otra capa, la que midió un CBCT, colgada de
    ella."""
    def toca(doc: dict) -> None:
        doc["meshes"][0]["primitives"][0]["extensions"] = pinta
        _con_malla(doc, *([{"extras": {"uos_gs_uri": cuelga}}] if cuelga else []))
        escena(doc)

    e = _nube(toca=toca)
    ply = b"ply\nformat ascii 1.0\nelement vertex 3\nproperty float density\nend_header\n"
    meta = json.dumps({
        "measured": True, "profile": "uos-twin/1.0", "frame": "f", "n_primitives": 3,
        "subsampling": {"occupancy": {"threshold": 300}, "method": "stride"},
        "model": {"name": "m"},
        "source_assets": ["asset.e"], "encoding": {"format": "PLY"}, **descriptor}).encode()
    uri, gs = (f"{'derived' if capa == 3 else 'scene'}/campo.{x}" for x in ("ply", "gs.json"))
    return _caja(ruta, [_asset("asset.e", ESCENA, e), _asset("asset.c", uri, ply, capa,
                                                             sidecar_uri=gs)],
                 [(ESCENA, e), (uri, ply), (gs, meta)])


@pytest.mark.parametrize("mal", [
    {"frame": "otro"}, {"n_primitives": 2}, {"subsampling": None}, {"subsampling": ["x"]},
    {"subsampling": {"method": "stride"}}, {"subsampling": {"occupancy": {"threshold": 300}}},
    {"subsampling": {"occupancy": {"threshold": 300}, "method": "a ojo"}},
    {"cuelga": None}, {"capa": 3, "cuelga": "derived/campo.ply"},
    {"pinta": {}}, {"pinta": {"KHR_gaussian_splatting": {"kernel": "ellipse"}}},
    {"escena": lambda doc: doc["scenes"][0]["nodes"].append(1)},
    {"escena": lambda doc: doc.pop("scenes")},
    {"escena": lambda doc: doc["nodes"][0].update(mesh=0)},
    {"escena": lambda doc: doc["nodes"][0].pop("mesh")},
    {"escena": lambda doc: doc["nodes"][0].update(translation=[0, 0, 5])},
    {"escena": lambda doc: doc["nodes"][0].update(matrix=[1, 2, 3])},
])
def test_lo_que_se_dice_de_una_capa_es_de_esa_capa(mal, tmp_path):
    """No invalida, pero quien se fíe de ello dibuja o mide otra cosa."""
    assert not _avisos(_dos_capas(tmp_path / "bien.uos"), "17w")
    assert len(_avisos(_dos_capas(tmp_path / "mal.uos", **mal), "17w")) == 1


@pytest.mark.parametrize(("capa", "cuelga", "avisa"), [(2, True, False), (2, False, True),
                                                        (3, False, False)])
def test_una_capa_en_su_glb_tambien_cuelga_de_la_escena(capa, cuelga, avisa, tmp_path):
    """Solo se miraban las `.ply`. La de capa 3 no cuelga: se iría con la inferencia."""
    uri = "derived/color.glb" if capa == 3 else "scene/color.glb"

    def pinta(doc: dict) -> None:
        doc["meshes"][0]["primitives"][0]["extensions"] = PINTA

    def escena(doc: dict) -> None:
        pinta(doc)
        _con_malla(doc, *([{"extras": {"uos_gs_uri": uri}}] if cuelga else []))

    e, color = _nube(toca=escena), _nube(toca=pinta)
    meta = json.dumps({"frame": "f", "n_primitives": 2, "model": {"name": "m"},
                       "source_assets": ["asset.e"], "encoding": {"format": "glTF"}}).encode()
    ruta = _caja(tmp_path / "x.uos", [_asset("asset.e", ESCENA, e), _asset(
        "asset.c", uri, color, capa, sidecar_uri="derived/color.meta.json",
        derived_from=["asset.e"])],
        [(ESCENA, e), (uri, color), ("derived/color.meta.json", meta)])
    assert len(_avisos(ruta, "17w")) == avisa


CAMARA = {"position": [0, -100, 0], "target": [0, 0, 0], "up": [0, 0, 1]}
PLANO = {"point": [0, 0, 0], "normal": [0, 0, 1]}


@pytest.mark.parametrize(("mas", "codigos"), [
    ({"time_cursor_s": 1.5}, set()),
    ({"de_otro": {"lo": "que sea"}, "camera": {**CAMARA, "lente": "gran angular"}}, set()),
    ({"mpr": {"enabled": True, "plane": PLANO, "window": {"center": 800, "width": 2400}},
      "clip_planes": [PLANO]}, set()),
    ({"time_cursor_s": "pronto"}, {"13"}),
    ({"mpr": {"plane": {"normal": [0, 0, 1]}}}, {"13"}),
    ({"mpr": {"plane": {**PLANO, "normal": [0, 0, 0]}}}, {"13"}),
    ({"mpr": {"window": {"center": 800, "width": 0}}}, {"13"}),
    ({"clip_planes": [[0, 0, 1, 5]]}, {"13"}),
])
def test_de_una_vista_se_pide_lo_que_define_la_norma_y_lo_demas_se_pasa_por_alto(
        mas, codigos, tmp_path):
    """Una vista con `time_cursor_s`, que la norma define, salía mal."""
    vista = {"id": "view.x", "label": "x", "visit": "v1", "camera": CAMARA, "mpr": {},
             "clip_planes": [], **mas}
    vistas = json.dumps({"views": [vista]}).encode()
    assert _codigos(_con(SERIE, tmp_path / "x.uos", {"views.json": vistas})) == codigos


@pytest.mark.parametrize("fdi", [24, None])
def test_el_codigo_de_un_diente_es_un_texto(fdi, tmp_path):
    """Quien busca el "24" no encuentra un 24, y contesta que de ese diente no consta nada."""
    def con(ruta: str, valor: object) -> set[str]:
        e = _nube()
        doc = json.dumps({"schema": "uos-clinical/2.0", "teeth": [{"fdi": valor}]}).encode()
        meta = json.dumps({"schema": "uos-clinical-inference/1.0", "model": {"name": "m"},
                           "source_assets": ["asset.e"], "encoding": {"format": "json"}}).encode()
        derivado = ruta.startswith("derived/")
        clinico = _asset("asset.c", ruta, doc, 3 if derivado else 1, kind="document",
                         sidecar_uri="derived/c.meta.json" if derivado else None)
        return _codigos(_caja(
            tmp_path / "x.uos", [_asset("asset.e", ESCENA, e), clinico],
            [(ESCENA, e), (ruta, doc)] + [("derived/c.meta.json", meta)] * derivado))

    for ruta in ("clinical/observations.json", "derived/clinical_000.json"):
        assert con(ruta, "24") == set()
        assert con(ruta, fdi) == {"17d"}


LEIDO = {"value": 6.2, "regulatory": {"layer": 1}, "derivation": "deterministic"}


@pytest.mark.parametrize("donde", [
    lambda otro: {"ph": otro},
    lambda otro: {"ph": {**LEIDO, "alternatives": [LEIDO, otro]}},
    lambda otro: {"findings": {**LEIDO, "value": [{"display": "caries", "provenance": otro}]}},
])
@pytest.mark.parametrize(("otro", "codigos"), [
    (LEIDO, set()), ({**LEIDO, "regulatory": {"layer": 3}}, {"17d"}),
    ({**LEIDO, "derivation": "inferred"}, {"17d"}),
    ({**LEIDO, "regulatory": {"layer": 2}}, {"17d"}),
])
def test_la_capa_de_un_valor_clinico_se_mira_este_donde_este(donde, otro, codigos, tmp_path):
    """Las otras observaciones y cada hallazgo son valores enteros, con su capa y su origen."""
    e, uri = _nube(), "clinical/observations.json"
    doc = json.dumps({"schema": "uos-clinical/2.0",
                      "teeth": [{"fdi": "24", **donde(otro)}]}).encode()
    ruta = _caja(tmp_path / "x.uos", [_asset("asset.e", ESCENA, e),
                                      _asset("asset.c", uri, doc, kind="document")],
                 [(ESCENA, e), (uri, doc)])
    assert _codigos(ruta) == codigos
    assert len(validate(ruta).errors) == len(codigos)


def _clinica(ruta: Path, del_fichero: int | None, **doc: Any) -> Path:
    """Un caso con una capa clínica, que dice o no la capa de lo que no dice la suya."""
    e, uri = _nube(), "clinical/observations.json"
    crudo = json.dumps({"schema": "uos-clinical/2.0", **doc, **(
        {} if del_fichero is None else {"regulatory": {"layer": del_fichero}})}).encode()
    return _caja(ruta, [_asset("asset.e", ESCENA, e), _asset("asset.c", uri, crudo,
                                                             kind="document")],
                 [(ESCENA, e), (uri, crudo)])


@pytest.mark.parametrize(("del_fichero", "suyo", "codigos"), [
    (1, {"derivation": "inferred"}, {"17d"}),
    (3, {"derivation": "deterministic"}, {"17d"}),
    (3, {}, {"17d"}),
    (2, {}, {"17d"}),
    (1, {"regulatory": {"layer": 2}, "derivation": "inferred", "derived_from": ["asset.e"]},
     {"17d"}),
    (None, {"derivation": "inferred"}, {"17d"}),
    (3, {"regulatory": {"layer": 1}}, set()),
    (2, {"derived_from": ["asset.e"]}, set()),
    (1, {"regulatory": {"layer": 2}, "derived_from": ["asset.e"]}, set()),
    (1, {}, set()),
])
def test_lo_de_un_modelo_no_pasa_por_dato_clinico_callando_su_capa(
        del_fichero, suyo, codigos, tmp_path):
    """Un valor que no dice su capa tiene la del fichero. Solo se miraba la escrita en cada uno, y
    una capa clínica entera de un modelo salía válida y sin avisos."""
    x = tmp_path / "x.uos"
    assert _codigos(_clinica(x, del_fichero, teeth=[
        {"fdi": "24", "ph": {"value": 6.2, **suyo}}])) == codigos
    assert _codigos(_clinica(x, del_fichero, measurements=[
        {"name": "x", "value": 1, "provenance": suyo}])) == codigos


def test_un_diente_que_no_existe_se_avisa(tmp_path):
    for fdi, avisa in (("24", False), ("64", False), ("99", True), ("0", True), ("Ana", True)):
        ruta = _clinica(tmp_path / "x.uos", 1, teeth=[{"fdi": "11"}, {"fdi": fdi}])
        avisos = _avisos(ruta, "17d")
        assert len(avisos) == avisa
        assert not avisa or ("teeth/1" in avisos[0] and "Ana" not in avisos[0])


def test_lo_que_calla_el_sidecar_de_una_inferencia_se_avisa_y_no_invalida(tmp_path):
    """Los contenedores de antes del escritor 0.26.0 no lo llevan todo."""
    def con(**meta: Any) -> list[str]:
        ruta = _etiquetas(tmp_path / "x.uos", _nube(), count=2, _meta=meta)
        avisos = [w for w in validate(ruta).warnings if w.check == "17f"]
        assert not validate(ruta).errors and all(w.routine for w in avisos)
        return avisos

    entero = {"model": {"name": "m", "version": None, "weights_sha256": None},
              "regulatory": {"layer": 3}, "generated": "2026-12-01T10:00:00Z"}
    assert con(**entero) == []
    [aviso] = con(**{**entero, "model": {"name": "m", "version": "1"}})
    assert "model.weights_sha256" in aviso and "version" not in aviso
    [aviso] = con()
    assert all(x in aviso for x in ("model.version", "regulatory", "generated"))


def _a(x: float, y: float, z: float) -> list[float]:
    """Una traslación por filas, como va en el manifiesto."""
    return [1, 0, 0, x, 0, 1, 0, y, 0, 0, 1, z, 0, 0, 0, 1]


def _salto(de: str, a: str, matriz: list[float]) -> dict:
    return {**REGISTRO, "id": f"{de}-{a}", "source_frame": de, "target_frame": a,
            "transform_4x4_row_major": matriz}


EN_SU_SITIO = {"matrix": [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 5, 6, 7, 1]}


@pytest.mark.parametrize(("nodo", "marco", "saltos", "codigos"), [
    (EN_SU_SITIO, "g", [("g", "f", _a(5, 6, 7))], set()),
    (EN_SU_SITIO, "g", [("f", "g", _a(-5, -6, -7))], set()),
    (EN_SU_SITIO, "g", [("g", "h", _a(5, 0, 0)), ("h", "f", _a(0, 6, 7))], set()),
    ({"matrix": _a(5, 6, 7)}, "g", [("g", "f", _a(5, 6, 7))], {"17m"}),
    ({}, "g", [("g", "f", _a(5, 6, 7))], {"17m"}),
    ({"translation": [5, 6, 7]}, "g", [("g", "f", _a(5, 6, 7))], set()),
    ({"translation": [5, 6, 8]}, "g", [("g", "f", _a(5, 6, 7))], {"17m"}),
    # Un cuarto de vuelta alrededor de z: el eje x del nodo apunta al y de la malla.
    ({"rotation": [0, 0, .5 ** .5, .5 ** .5], "translation": [5, 6, 7]}, "g",
     [("g", "f", [0, -1, 0, 5, 1, 0, 0, 6, 0, 0, 1, 7, 0, 0, 0, 1])], set()),
    ({"rotation": [0, 0, -(.5 ** .5), .5 ** .5], "translation": [5, 6, 7]}, "g",
     [("g", "f", [0, -1, 0, 5, 1, 0, 0, 6, 0, 0, 1, 7, 0, 0, 0, 1])], {"17m"}),
    ({"scale": [2, 2, 2]}, "f", [], {"17m"}),
    ({}, "f", [], set()),
    (EN_SU_SITIO, "f", [], {"17m"}),
    ({"extras": {"uos_gs_uri": "scene/otra.ply"}}, "f", [], {"17m"}),
])
def test_cada_capa_cuelga_donde_dice_el_manifiesto(nodo, marco, saltos, codigos, tmp_path):
    """Por el camino de la norma: también al revés o en dos saltos, que antes eran un error."""
    def cuelga(doc: dict) -> None:
        doc["nodes"] = [{"extras": {"uos_gs_uri": "scene/campo.ply"}, **nodo}]

    e, uri = _nube(toca=cuelga), "scene/campo.ply"
    ply = b"ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nend_header\n0\n"
    assets = [_asset("asset.e", ESCENA, e), _asset("asset.c", uri, ply, frame=marco)]
    ruta = _caja(tmp_path / "x.uos", assets, [(ESCENA, e), (uri, ply)],
                 frames=[{"id": "g"}, {"id": "h"}], registrations=[_salto(*s) for s in saltos])
    assert _codigos(ruta) == codigos


@pytest.mark.parametrize(("encima", "suyo", "codigos"), [
    ({}, {}, set()),
    ({"translation": [0, 0, 100]}, {}, {"17m"}),
    ({"translation": [0, 0, 100]}, {"translation": [0, 0, -100]}, set()),
    ({"translation": [0, 0, 100]}, {"translation": [0, 0, -100], "rotation": [1, 0, 0, 0]},
     {"17m"}),
])
def test_lo_que_mueve_a_un_nodo_mueve_a_la_capa_que_lleva_debajo(encima, suyo, codigos, tmp_path):
    """Solo se miraba el nodo de la capa, y colgado de otro movido 100 mm no se decía nada.

    Aunque quede en su sitio se avisa: la norma manda que sea hijo del de la malla.
    """
    def cuelga(doc: dict) -> None:
        doc["nodes"] = [{"mesh": 1, "children": [1]}, {**encima, "children": [2]},
                        {"extras": {"uos_gs_uri": "scene/campo.ply"}, **suyo}]

    caso = _dos_capas(tmp_path / "x.uos", escena=cuelga)
    assert _codigos(caso) == codigos
    assert any("no cuelga del nodo de la malla" in w for w in validate(caso).warnings)


def test_un_nodo_suelto_no_esta_en_la_escena(tmp_path):
    """Un visor no lo dibuja, y bastaba con que nombrara la capa."""
    suelta = _dos_capas(tmp_path / "x.uos", escena=lambda doc: doc["nodes"][0].pop("children"))
    [aviso] = _avisos(suelta, "17w")
    assert "no cuelga del nodo de la malla" in aviso


@pytest.mark.parametrize("cita", ["asset.x", "Ana Ejemplo"])
def test_los_origenes_de_un_asset_estan_en_el_caso(cita, tmp_path):
    """Solo se miraba lo que empezaba por `asset.`, y un id puede empezar por cualquier cosa."""
    e, seg = _nube(), struct.pack("<2h", 11, 12)
    for de_la_escena, de_las_etiquetas in (([cita], ["asset.e"]), ([], ["asset.e", cita])):
        meta = json.dumps({"model": {"name": "m"}, "source_assets": de_las_etiquetas,
                           "encoding": {"dtype": "int16-le", "count": 2}}).encode()
        ruta = _caja(tmp_path / "x.uos", [
            _asset("asset.e", ESCENA, e, derived_from=de_la_escena), _asset(
                "asset.s", "derived/seg_teeth.bin", seg, 3, kind="derived_seg",
                sidecar_uri="derived/seg.meta.json")],
            [(ESCENA, e), ("derived/seg_teeth.bin", seg), ("derived/seg.meta.json", meta)])
        [error] = validate(ruta).errors
        assert error.check == "17f" and ("asset.x" in error) == (cita == "asset.x")
        assert "Ana" not in error


def test_los_codigos_de_una_nube_son_tantos_como_sus_gaussianas(tmp_path):
    """Con un `.glb` se contaba y con un `.ply`, que es donde va la del CBCT, no."""
    ply = b"ply\nformat ascii 1.0\nelement vertex 2\nproperty float x\nend_header\n0\n0\n"
    uri, seg = "scene/campo.ply", "derived/seg_gaussians.campo.bin"
    for lleva, codigos in ((2, set()), (3, {"17j"})):
        crudo = struct.pack(f"<{lleva}h", *[11] * lleva)
        meta = json.dumps({"model": {"name": "m"}, "source_assets": ["asset.c"],
                           "encoding": {"dtype": "int16-le", "count": lleva}}).encode()
        ruta = _caja(tmp_path / "x.uos", [_asset("asset.c", uri, ply), _asset(
            "asset.s", seg, crudo, 3, kind="derived_seg", sidecar_uri="derived/seg.meta.json")],
            [(uri, ply), (seg, crudo), ("derived/seg.meta.json", meta)])
        assert _codigos(ruta) == codigos


def test_un_volumen_sin_sidecar_se_avisa(tmp_path):
    def se_lo_quita(doc: dict) -> None:
        doc["assets"][0]["sidecar_uri"] = None

    assert not _avisos(SERIE, "17w")
    assert len(_avisos(_con(SERIE, tmp_path / "x.uos", {SIDECAR: None}, se_lo_quita), "17w")) == 1


def test_sin_escaneo_no_hay_escena_y_una_capa_no_tiene_de_donde_colgar(tmp_path):
    """Un CBCT solo no podía cumplir la regla, y avisaba siempre."""
    uri = "scene/campo.ply"
    ply = b"ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nend_header\n0\n"
    capa = _asset("asset.c", uri, ply, frame="g")
    colocada = {"frames": [{"id": "g"}], "registrations": [REGISTRO]}
    assert not _avisos(_caja(tmp_path / "x.uos", [capa], [(uri, ply)], **colocada), "17w")

    def sin_malla(doc: dict) -> None:
        doc.update(meshes=[], scenes=[{"nodes": [0]}],
                   nodes=[{"children": [1]}, {"extras": {"uos_gs_uri": uri}}])

    # Con una malla en el caso sí hay de dónde. Y una escena sin ella no es una escena.
    con_malla = _nube(toca=lambda doc: doc["meshes"][0]["primitives"][0].update(
        attributes={"POSITION": 0}))
    for donde, glb, dice in (("scene/escaneo.glb", con_malla, "no cuelga"),
                             (ESCENA, _nube(toca=sin_malla), "no empieza")):
        [aviso] = _avisos(_caja(
            tmp_path / "x.uos", [capa, _asset("asset.e", donde, glb)],
            [(uri, ply), (donde, glb)], **colocada), "17w")
        assert dice in aviso


def test_lo_que_viaja_sin_decir_su_capa_se_avisa(tmp_path):
    """Callarla es decir que es de la 1, o sea algo que alguien midió o firmó."""
    def con(**cambia: Any) -> list[str]:
        e = _nube()
        suyo = {k: v for k, v in {**_asset("asset.e", ESCENA, e), **cambia}.items()
                if v is not None}
        dentro = [] if suyo.get("external") else [(ESCENA, e)]
        return [w for w in _avisos(_caja(tmp_path / "x.uos", [suyo], dentro), "17n")
                if "no dice su capa" in w]

    assert not con()
    assert len(con(regulatory=None)) == len(con(regulatory={"clearances": []})) == 1
    huella = hashlib.sha256(_nube()).hexdigest()
    assert not con(regulatory=None, external=True, uri=f"sha256:{huella}")


@pytest.mark.parametrize("cambia", [
    lambda partes: partes.pop(),
    lambda partes: partes[3].update(sha256="0" * 64, pixel_data_sha256="0" * 64),
    lambda partes: partes[3].update(bytes=partes[3]["bytes"] + 1),
])
def test_una_serie_que_no_viaja_cuadra_con_sus_partes(cambia, tmp_path):
    """Para verlo basta el manifiesto, y con un corte de menos salía válida."""
    def toca(doc: dict) -> None:
        cambia(next(a for a in doc["assets"] if a.get("parts"))["parts"])

    fuera = BANCO / "registration-in-two-steps.uos"
    assert not _codigos(_con(fuera, tmp_path / "bien.uos", {}))
    assert _codigos(_con(fuera, tmp_path / "mal.uos", {}, toca)) == {"7"}


@pytest.mark.parametrize(("dice", "va_en", "codigos"), [
    ("mm", "mm", set()), ("m", "mm", {"20"}), ("cm", "cm", set()), ("mm", "cm", {"20"}),
])
def test_una_escena_va_en_la_unidad_de_su_marco(dice, va_en, codigos, tmp_path):
    """glTF manda metros, y con una en metros lo que cuelga de ella sale mil veces más grande."""
    e = _nube(toca=lambda doc: doc.update(extras={"uos_units": dice}))
    assert _codigos(_caja(
        tmp_path / "x.uos", [_asset("asset.e", ESCENA, e, frame="g")], [(ESCENA, e)],
        frames=[{"id": "g", "units": va_en}], registrations=[REGISTRO])) == codigos


def test_lo_hecho_con_algo_de_un_modelo_es_de_la_capa_3(tmp_path):
    """Solo lo miraba la extensión de pérdidas. Sin ella, se quedaba al quitar la inferencia."""
    e, seg = _nube(), struct.pack("<2h", 11, 12)
    meta = json.dumps({"model": {"name": "m"}, "source_assets": ["asset.e"],
                       "encoding": {"dtype": "int16-le", "count": 2}}).encode()
    suyo = json.dumps({"model": {"name": "m"}, "source_assets": ["asset.e", "asset.s"],
                       "encoding": {"format": "glTF"}}).encode()
    for capa, uri, codigos in ((1, "scene/b.glb", {"17c"}), (2, "scene/b.glb", {"17c"}),
                               (3, "derived/b.glb", set())):
        assert _codigos(_caja(tmp_path / "x.uos", [
            _asset("asset.e", ESCENA, e),
            _asset("asset.h", uri, e, capa, derived_from=["asset.e", "asset.s"],
                   sidecar_uri="derived/b.meta.json"),
            _asset("asset.s", "derived/seg_teeth.bin", seg, 3, kind="derived_seg",
                   sidecar_uri="derived/seg.meta.json")],
            [(ESCENA, e), (uri, e), ("derived/b.meta.json", suyo), ("derived/seg_teeth.bin", seg),
             ("derived/seg.meta.json", meta)])) == codigos


def _de_un_modelo(ruta: Path, **doc: Any) -> Path:
    """Un caso con valores clínicos bajo `derived/`."""
    e, uri, gs = _nube(), "derived/clinical_000.json", "derived/clinical_000.meta.json"
    crudo = json.dumps({"schema": "uos-clinical/2.0", **doc}).encode()
    meta = json.dumps({"schema": "uos-clinical-inference/1.0", "model": {"name": "m"},
                       "source_assets": ["asset.e"], "encoding": {"format": "json"}}).encode()
    return _caja(ruta, [_asset("asset.e", ESCENA, e), _asset(
        "asset.c", uri, crudo, 3, kind="document", sidecar_uri=gs)],
        [(ESCENA, e), (uri, crudo), (gs, meta)])


@pytest.mark.parametrize(("del_fichero", "suyo", "codigos"), [
    (None, {}, set()), (3, {}, set()), (1, {"regulatory": {"layer": 3}}, set()),
    (3, {"regulatory": {"layer": 1}}, {"17d"}), (3, {"regulatory": {"layer": 2}}, {"17d"}),
    (1, {}, {"17d"}),
])
def test_nada_de_lo_de_un_modelo_dice_ser_de_otra_capa(del_fichero, suyo, codigos, tmp_path):
    """Cuenta la capa del valor, y un lector daba por firmado uno que decía ser de la 1."""
    x = tmp_path / "x.uos"
    capa = {} if del_fichero is None else {"regulatory": {"layer": del_fichero}}
    assert _codigos(_de_un_modelo(x, teeth=[
        {"fdi": "24", "ph": {"value": 6.2, **suyo}}], **capa)) == codigos
    assert _codigos(_de_un_modelo(x, measurements=[
        {"name": "x", "value": 1, "provenance": suyo}], **capa)) == codigos


@pytest.mark.parametrize(("confianza", "codigos"), [
    (0, set()), (0.745, set()), (1, set()), (None, set()),
    (7.5, {"17d"}), (-0.1, {"17d"}), ("0.9", {"17d"}), (True, {"17d"}),
])
def test_una_confianza_va_de_0_a_1(confianza, codigos, tmp_path):
    x, suya = tmp_path / "x.uos", {"derivation": "deterministic", "confidence": confianza}
    diente = {"fdi": "24", "ph": {"value": 6.2, "alternatives": [{"value": 6.1, **suya}]}}
    for caso in (_clinica(x, 1, teeth=[diente]),
                 _clinica(x, 1, measurements=[{"name": "x", "value": 1, "provenance": suya}]),
                 _de_un_modelo(x, teeth=[{"fdi": "24", "findings": {
                     "value": [{"display": "caries", "provenance": suya}]}}])):
        assert _codigos(caso) == codigos


def test_de_lo_clinico_de_otra_version_se_dice_que_no_se_ha_mirado(tmp_path):
    """Un error negativo pasaba sin que nadie dijera que no se había comprobado."""
    malo = {"measurements": [{"name": "x", "value": 1, "error": {
        "kind": "precision", "value": -1, "method": "m"}}]}
    for caso in (_clinica, lambda ruta, _, **doc: _de_un_modelo(ruta, **doc)):
        assert _codigos(caso(tmp_path / "x.uos", None, **malo)) == {"17r"}
        [aviso] = _avisos(caso(tmp_path / "y.uos", None, schema="uos-clinical/2.1", **malo), "17d")
        assert "no se comprueban" in aviso


@pytest.mark.parametrize("como", ["seguidas", "mezcladas", "comprimidas"])
def test_la_huella_de_los_vertices_es_la_de_sus_posiciones(como, tmp_path):
    """Mezcladas con las normales, que en glTF es correcto, salía otra y se rechazaba la escena."""
    posiciones = struct.pack("<6f", 0, 0, 0, 1, 1, 1)

    def toca(doc: dict) -> None:
        if como == "mezcladas":  # cada una, seguida de otros 12 bytes
            doc["accessors"][0]["bufferView"] = len(doc["bufferViews"])
            doc["bufferViews"].append({"buffer": 0, "byteOffset": doc["buffers"][0]["byteLength"],
                                       "byteLength": 48, "byteStride": 24})
            doc["buffers"][0]["byteLength"] += 48
        elif como == "comprimidas":
            del doc["accessors"][0]["bufferView"]

    e = _nube(toca=toca)
    if como == "mezcladas":
        cola = posiciones[:12] + b"\1" * 12 + posiciones[12:] + b"\1" * 12
        largo = int.from_bytes(e[12:16], "little")
        del_bin = len(e) - (20 + largo + 8)
        e = (e[:8] + struct.pack("<I", len(e) + 48) + e[12:20 + largo]
             + struct.pack("<I", del_bin + 48) + e[20 + largo + 4:] + cola)
    huella = hashlib.sha256(posiciones).hexdigest()
    ruta = _etiquetas(tmp_path / "x.uos", e, count=2, source_positions_sha256=huella)
    assert _codigos(ruta) == set()
    assert len(_avisos(ruta, "17j")) == (como == "comprimidas")
    otra = _etiquetas(tmp_path / "y.uos", e, count=2, source_positions_sha256="0" * 64)
    assert _codigos(otra) == (set() if como == "comprimidas" else {"17j"})
