"""La apariencia reutilizada se renumera con las etiquetas del escáner de esta ejecución."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import struct
import sys
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

_RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_RAIZ / "scripts"))
_spec = importlib.util.spec_from_file_location(
    "restaura_apariencia", _RAIZ / "scripts" / "restaura_apariencia.py")
assert _spec is not None and _spec.loader is not None
ra = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ra)


def test_reetiqueta_sigue_a_las_etiquetas_nuevas_y_cuenta_los_cambios() -> None:
    rng = np.random.default_rng(0)
    # Dos coronas en mm, separadas 20 mm, y una gaussiana lejos de todo.
    a = rng.normal(scale=0.5, size=(40, 3))
    b = rng.normal(scale=0.5, size=(40, 3)) + [20.0, 0.0, 0.0]
    vertices = np.vstack([a, b])
    etiquetas = np.array([11] * 40 + [21] * 40)
    escala, offset = 0.05, np.array([1.0, 2.0, 3.0])
    centros_mm = np.vstack([a[:5], b[:5], [[10.0, 30.0, 0.0]]])
    params = {
        "means": (centros_mm - offset) * escala,
        "scan_scale": np.asarray(escala),
        "scan_offset": offset,
        # Numeración vieja: todo 12, como si otro modelo lo hubiera numerado.
        "region_id": np.full(11, 12, dtype=np.int16),
    }
    cambian, cruzan = ra.reetiqueta(params, vertices, etiquetas)

    assert params["region_id"].tolist() == [11] * 5 + [21] * 5 + [0]
    assert cambian == 11
    # La lejana pasa de diente (12) a encía (0): cruza la frontera.
    assert cruzan == 1


def test_cambiar_de_pieza_no_cruza_la_frontera_diente_encia() -> None:
    # El color se entrenó condicionado a «diente o encía»: pasar de 12 a 11 no lo
    # contradice, pasar de diente a encía sí. Sólo lo segundo hace rechazar la reutilización.
    rng = np.random.default_rng(1)
    vertices = rng.normal(scale=0.5, size=(40, 3))
    etiquetas = np.full(40, 11)
    escala, offset = 0.05, np.zeros(3)
    params = {
        "means": (vertices[:6] - offset) * escala,
        "scan_scale": np.asarray(escala),
        "scan_offset": offset,
        "region_id": np.full(6, 12, dtype=np.int16),
    }
    cambian, cruzan = ra.reetiqueta(params, vertices, etiquetas)

    assert cambian == 6
    assert cruzan == 0


def test_las_fotos_puestas_sobre_el_escaneo_conservan_su_numero() -> None:
    """Ninguna gaussiana se ha movido de la superficie: con las mismas etiquetas no cambia nada.

    Por votos, la que está en la esquina de un diente pasaría a ser encía y no se podría reutilizar.
    """
    from gaussian_engine.apariencia_foto import numeros

    x, y = np.meshgrid(np.arange(20.0), np.arange(20.0))
    vertices = np.column_stack([x.ravel(), y.ravel(), np.zeros(400)]) * 0.2
    etiquetas = np.where((vertices[:, 0] < 1) & (vertices[:, 1] < 1), 11, 0)
    centros = (vertices + [0.02, 0.01, 0.0]).astype(np.float32)
    params = {"means": centros, "scan_scale": np.asarray(1.0), "scan_offset": np.zeros(3),
              "region_id": numeros(centros, vertices, etiquetas)}
    assert ra.reetiqueta({**params, "fotos_proyectadas": np.asarray(3)}, vertices,
                         etiquetas) == (0, 0)
    assert ra.reetiqueta(dict(params), vertices, etiquetas)[1] > 0


def test_al_reutilizarla_sigue_diciendo_que_red_leyo_las_fotos(tmp_path: Path) -> None:
    caso = _caso(tmp_path)
    proceso = {"operation": "photo-projection", "agent": "x", "weights_sha256": "ab" * 32}
    caso.apariencia |= {
        "fotos_proyectadas": np.array(1), "fotos_leidas": np.array(2),
        "uses_inferred_labels": np.array(True),
        "processing_json": np.frombuffer(json.dumps(proceso).encode(), dtype=np.uint8)}
    np.savez(caso.artefacto, **caso.apariencia)
    params, *_ = ra.restaura(caso.exporta("antes", caso.apariencia), caso.artefacto, caso.malla,
                             [caso.foto])
    meta = _apariencia_de(caso.exporta("otra", params))[1]
    assert meta["model"] == {"name": "ash-photo-teeth", "version": None,
                             "weights_sha256": "ab" * 32}


def _caso(tmp_path: Path) -> SimpleNamespace:
    """Una apariencia entrenada de dos gaussianas, con su relieve, y cómo se exporta su caso."""
    from core_schemas import (
        ClinicalAttributes,
        ColorCorona,
        Modality,
        Provenance,
        RegionalObservation,
        TwinSnapshot,
    )
    from gaussian_engine.apariencia import _relieve_sh1
    from uos import UOSExportAgent

    centros, colores = np.array([[0.0, 0, 0], [1, 1, 1]]), np.array([[0.8, 0.7, 0.6], [0.3] * 3])
    normales, sh1 = _relieve_sh1(centros, centros, np.array([[1.0, 0, 0], [0, 1, 0]]), colores,
                                 np.array([0.0, 0, 1]))
    apariencia = {
        "means": centros.astype(np.float32), "colors": colores.astype(np.float32),
        "quats": np.array([[1, 0, 0, 0]] * 2, dtype=np.float32),
        "scales": np.full((2, 3), -1, dtype=np.float32),
        "opacities": np.zeros(2, dtype=np.float32),
        "normales": normales, "sh1": sh1, "ao": np.ones(2),
        "region_id": np.array([11, 12], dtype=np.int16),
        "scan_scale": np.array(1.0), "scan_offset": np.zeros(3),
        "tonos_contra_escaneo": np.array(1),
    }
    np.savez(artefacto := tmp_path / "apariencia.npz", **apariencia)
    (malla := tmp_path / "escaneo.stl").write_bytes(
        bytes(80) + struct.pack("<I", 1) + struct.pack("<12fH", *[0] * 5, 1, 0, 0, 0, 1, 0, 0, 0))
    (foto := tmp_path / "foto.jpg").write_bytes(b"foto")
    origen = {"source_file": "x", "agent": "a@0"}
    tono = ColorCorona(cervical=(70, 1, 2), medio=(71, 1, 2), incisal=(72, 1, 2), n_pixeles=9,
                       foto_sha256=hashlib.sha256(foto.read_bytes()).hexdigest())
    snapshot = TwinSnapshot(
        acquisition_id="a", timestamp=datetime.now(UTC), gaussian_field_ref="sha256:0",
        apariencia_ref="sha256:1", provenance=Provenance(modality=Modality.MESH, **origen),
        regional=[RegionalObservation(
            region_id="11", attributes=ClinicalAttributes(color=tono), timestamp=datetime.now(UTC),
            provenance=Provenance(modality=Modality.IMAGE, **origen))])

    def exporta(nombre: str, params: dict[str, np.ndarray]) -> Path:
        salida = UOSExportAgent(SimpleNamespace(load=lambda _ref: params)).export(
            snapshot, tmp_path / nombre, malla=malla, imagenes=[foto], pseudonimo="P-1")
        assert salida.ok, salida.detail
        return salida.path

    return SimpleNamespace(apariencia=apariencia, artefacto=artefacto, malla=malla, foto=foto,
                           exporta=exporta)


def _apariencia_de(uos: Path) -> tuple[bytes, dict]:
    with zipfile.ZipFile(uos) as z:
        return z.read("derived/appearance.glb"), json.loads(z.read("derived/appearance.meta.json"))


@pytest.mark.parametrize("relieve", ["compensado", "sin compensar", "sin relieve"])
def test_exportar_reutilizar_y_exportar_otra_vez_da_la_misma_apariencia(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, relieve: str
) -> None:
    """El color del fichero va dividido por lo que el relieve aclara. Quien lo reutiliza tiene que
    deshacerlo, y los `.uos` de antes, que no lo llevan, se reutilizan igual."""
    from malla_mejorada import lee_apariencia_glb

    caso = _caso(tmp_path)
    if relieve == "sin compensar":  # como se escribía antes del 2027-01-01
        monkeypatch.setattr("gaussian_engine.apariencia.ganancia_de_frente", lambda: 1.0)
    elif relieve == "sin relieve":
        del caso.apariencia["sh1"]
        np.savez(caso.artefacto, **caso.apariencia)
    antes = caso.exporta("antes", caso.apariencia)
    params, tonos, motivos = ra.restaura(antes, caso.artefacto, caso.malla, [caso.foto])
    assert params["region_id"].tolist() == [11, 12]
    assert [(t.fdi, t.lab, t.n_pixeles) for t in tonos] == [
        (11, ((70, 1, 2), (71, 1, 2), (72, 1, 2)), 9)]
    assert motivos == []

    (glb, meta), (otro, _) = _apariencia_de(antes), _apariencia_de(caso.exporta("otra", params))
    assert glb == otro
    assert ("color_gain" in meta) is (relieve == "compensado")
    leido = lee_apariencia_glb(glb, meta)
    dc = np.stack([leido[f"f_dc_{i}"] for i in range(3)], 1)
    assert np.allclose(0.5 + 0.28209479177387814 * dc, caso.apariencia["colors"], atol=1e-6)


def test_una_cara_de_frente_ensena_su_color_en_cualquier_programa(tmp_path: Path) -> None:
    """Se dibuja como lo haría uno que no sabe nada de UOS: los dos grados, tal cual van."""
    caso = _caso(tmp_path)
    glb, meta = _apariencia_de(caso.exporta("caso", caso.apariencia))
    largo = int.from_bytes(glb[12:16], "little")
    doc = json.loads(glb[20:20 + largo])
    atributos = doc["meshes"][0]["primitives"][0]["attributes"]

    def lee(nombre: str) -> np.ndarray:
        vista = doc["bufferViews"][doc["accessors"][atributos[nombre]]["bufferView"]]
        return np.frombuffer(glb, "<f4", 6, 28 + largo + vista["byteOffset"]).reshape(2, 3)

    grado = "KHR_gaussian_splatting:SH_DEGREE_{}_COEF_{}".format
    x, y, z = (-lee("NORMAL")).T[:, :, None]  # de la cámara a la cara
    se_ve = 0.5 + 0.28209479177387814 * lee(grado(0, 0)) + 0.4886025119029199 * (
        -y * lee(grado(1, 0)) + z * lee(grado(1, 1)) - x * lee(grado(1, 2)))
    assert np.allclose(se_ve, caso.apariencia["colors"], atol=1e-6)
    # Y el descriptor dice cómo se lee el color, que ya no es el grado 0 a secas.
    textos = {c["name"]: c["meaning"] for c in meta["columns"]}
    assert all("`color_gain`" in textos[c] for c in ("f_dc_0", "f_rest_0"))


def _tonos(*piezas: int) -> list[SimpleNamespace]:
    return [SimpleNamespace(fdi=f) for f in piezas]


def test_un_color_que_nadie_comprobo_contra_el_escaneo_no_se_da_por_bueno() -> None:
    """Antes del 2026-12-31 el color de una foto se repartía sin mirar qué dientes hay, y donde
    faltaba uno se quedaba con su número el de detrás. Ya no se puede saber cuáles están bien."""
    region = np.array([24] * 9 + [25] * 9)
    valen, motivos = ra.tonos_que_valen({"region_id": region}, _tonos(24, 25), region)
    assert valen == [] and len(motivos) == 1 and "--entrena-apariencia" in motivos[0]
    # Si no llevaba ninguno, no hay nada que decir.
    assert ra.tonos_que_valen({"region_id": region}, [], region) == ([], [])


def test_un_color_no_se_queda_con_el_numero_que_ha_pasado_a_otro_diente() -> None:
    """El escaneo se numeró sin saber que falta el 26 y el 27 llevaba su número. Al corregirlo, el
    color archivado como «26» es el del 27."""
    antes = np.array([25] * 9 + [26] * 9 + [0] * 5)
    ahora = np.array([25] * 9 + [27] * 9 + [0] * 5)
    ahora[8] = 27  # en el contacto, alguna gaussiana cambia siempre
    params = {"region_id": ahora, "tonos_contra_escaneo": np.array(1),
              "n_piezas_con_tono": np.array(2)}
    valen, motivos = ra.tonos_que_valen(params, _tonos(25, 26), antes)
    assert [t.fdi for t in valen] == [25]
    assert len(motivos) == 1 and "26" in motivos[0] and "25" not in motivos[0]


def test_si_la_apariencia_lleva_colores_que_no_se_guardaron_se_dice() -> None:
    """Se entrenó sin lista de dientes. Al reutilizarla con ella, esos colores ya no se saben."""
    region = np.array([24] * 9 + [25] * 9)
    params = {"region_id": region, "tonos_contra_escaneo": np.array(1),
              "n_piezas_con_tono": np.array(2)}
    valen, motivos = ra.tonos_que_valen(params, [], region)
    assert valen == [] and len(motivos) == 1 and "2 dientes" in motivos[0]
