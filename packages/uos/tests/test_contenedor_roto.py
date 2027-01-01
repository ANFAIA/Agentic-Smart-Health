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
from pathlib import Path
from typing import Any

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
             "SCALE": ("VEC3", (.1,) * 6), "OPACITY": ("SCALAR", (opacidad, .5))}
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
               uri: str = "derived/seg.bin", **encoding: Any) -> Path:
    crudo = struct.pack("<2h", *codigos)
    meta = json.dumps({"model": {"name": "m"}, "source_assets": [de],
                       "encoding": {"dtype": "int16-le", **encoding}}).encode()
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
                               source_positions_sha256="0" * 64)) == {"17j"}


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


def test_no_se_cuela_nada_entre_los_nombres(tmp_path):
    """Por nombre solo se lee una de las repetidas, y otro programa puede leer la otra."""
    e = _nube()
    a = [_asset("asset.e", ESCENA, e)]
    assert _codigos(_caja(tmp_path / "a.uos", a, [(ESCENA, b"otra"), (ESCENA, e)])) == {"17g"}
    assert _codigos(_caja(tmp_path / "b.uos", a, [(ESCENA, e), ("otra/", b"algo")])) == {"17g"}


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
