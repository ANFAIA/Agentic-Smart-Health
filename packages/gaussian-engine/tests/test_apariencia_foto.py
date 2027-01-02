"""La capa de gaussianas con los píxeles de las fotos: lo que lleva y lo que dice de sí misma."""

from __future__ import annotations

import json
from pathlib import Path

import boca_de_prueba as bp
import numpy as np
import pytest
from gaussian_engine import apariencia_foto as af
from gaussian_engine import foto_real as fr
from gaussian_engine.agente_apariencia import esquema_apariencia
from PIL import Image


class LectorDePrueba:
    """Hace de red: devuelve lo que se le ha dicho, foto a foto."""

    sha256, dispositivo = "f" * 64, "cpu"

    def __init__(self, lecturas) -> None:
        self.lecturas = iter(lecturas)

    def lee(self, rgb: np.ndarray):
        return next(self.lecturas)


@pytest.fixture(scope="module")
def caso(mallas, boca, frente, tmp_path_factory):
    """Una foto buena y otra que no encaja, puestas sobre la arcada de arriba."""
    dientes, mapa, camara = frente
    carpeta = tmp_path_factory.mktemp("caso")
    rutas = [carpeta / "Maria Perez 1.png", carpeta / "Maria Perez 2.png"]
    for k, ruta in enumerate(rutas):
        Image.fromarray(bp.pinta_foto(mapa, dientes, luz=1 - 0.1 * k).rgb).save(ruta)
    # El 24 del escaneo es el 25 en la foto.
    buena = bp.situada(dientes, camara, sin=(24,))
    i = next(i for i, d in enumerate(dientes) if d.fdi == 24)
    dientes = [fr.DienteFoto(25, 1.0, d.contorno) if k == i else d for k, d in enumerate(dientes)]
    situadas = iter([buena, fr.Situada(fr.NO_ENCAJA)])
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(af, "prepara_boca", lambda *_: boca)
        mp.setattr(af, "situa_foto", lambda *_: next(situadas))
        # En la boca inventada no hay surco al que llevar el cuello.
        mp.setattr(af, "para_el_contorno", lambda malla: (malla, set()))
        params, color = af.proyecta_apariencia(
            *mallas[0], rutas, LectorDePrueba([dientes, dientes]), otra=tuple(mallas[1]),
            destino=carpeta / "sale")
    assert params is not None
    return params, color, carpeta / "sale/apariencia.ply", rutas


def test_cada_gaussiana_es_un_punto_del_escaneo_tumbado_en_su_superficie(caso, mallas) -> None:
    params, color, _, _ = caso
    n = len(params["means"])
    assert color.n_gaussianas == n and all(
        len(params[k]) == n for k in ("quats", "scales", "opacities", "colors", "ao", "region_id"))
    w, x, y, z = params["quats"].T
    eje = np.column_stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])
    m = fr.muestrea(*mallas[0])
    assert np.allclose(eje, m.normales, atol=1e-3)
    lados = np.exp(params["scales"])
    assert np.allclose(lados[:, 0], lados[:, 1]) and np.allclose(lados[:, 2], 0.3 * lados[:, 0],
                                                                 rtol=1e-3)
    en_diente = m.pieza > 0
    assert 0.08 < np.median(lados[en_diente, 0]) < 0.2


def test_lleva_el_numero_de_su_diente(caso, mallas) -> None:
    params, *_ = caso
    m = fr.muestrea(*mallas[0])
    dentro = (m.pieza > 0) & (m.al_cuello > 1)
    assert (params["region_id"][dentro] == m.pieza[dentro]).mean() > 0.99


def test_dice_cuantas_fotos_se_han_usado_y_que_diente_no_sale(caso) -> None:
    params, color, _, rutas = caso
    assert (color.fotos, color.situadas) == (2, 1) and 0.1 < color.de_foto < 0.8
    assert int(params["fotos_proyectadas"]) == 1 and int(params["fotos_leidas"]) == 2
    todo = "\n".join(color.motivos)
    assert fr.NO_ENCAJA in todo and "sha256:" in todo
    # El nombre del fichero puede ser el del paciente.
    assert "Maria" not in todo and not any(r.name in todo for r in rutas)
    assert "sin color en ninguna foto: FDI" in todo and "24" in todo
    assert "se lee el 25 donde el escaneo dice 24" in todo


def test_el_proceso_lleva_la_huella_de_la_red(caso) -> None:
    proceso = json.loads(caso[0]["processing_json"].tobytes())
    assert proceso["weights_sha256"] == "f" * 64
    assert proceso["parameters"]["photographs_used"] == 1
    assert proceso["parameters"]["device"] == "cpu" and "torch" in proceso["software"]
    assert bool(caso[0]["uses_inferred_labels"])


def test_donde_hay_foto_no_se_oscurece_otra_vez(caso, mallas) -> None:
    params, *_ = caso
    assert params["ao"].max() <= 1 and params["ao"].min() >= 0
    assert (params["ao"] == 1).sum() >= int(params["n_de_foto"])


def test_el_tono_de_cada_diente_sale_de_su_foto(caso) -> None:
    _, color, _, _ = caso
    tonos = {t.fdi: t for t in color.tonos}
    assert 24 not in tonos and len(tonos) >= 8
    amarillo, azul = tonos[11], tonos[12]
    assert amarillo.lab.shape == (3, 3)
    assert amarillo.lab[:, 2].min() > 5 > -5 > azul.lab[:, 2].max()
    assert int(caso[0]["n_piezas_con_tono"]) == len(tonos)


def test_el_fichero_dice_que_los_colores_son_pixeles_y_que_no_se_ha_entrenado(caso) -> None:
    _, _, ply, _ = caso
    cabecera = ply.read_bytes().split(b"end_header")[0].decode("ascii")
    assert "1 of 2 photographs are used" in cabecera
    assert "trained: no" in cabecera and "NOT a shade reading" in cabecera
    assert "EEVEE" not in cabecera and "comment units mm" in cabecera


def test_el_esquema_no_habla_de_entrenar_si_no_se_ha_entrenado() -> None:
    for en_gltf in (False, True):
        columnas = {c.nombre: c for c in esquema_apariencia(en_gltf=en_gltf, proyectada=True)}
        assert "photograph" in columnas["f_dc_0"].significado
        assert "not moved" in columnas["x"].significado
        antes = {c.nombre: c for c in esquema_apariencia(en_gltf=en_gltf)}
        assert antes["f_dc_0"].significado != columnas["f_dc_0"].significado
        assert antes["f_dc_0"].unidad == columnas["f_dc_0"].unidad


def test_si_no_vale_ninguna_foto_no_hay_capa(mallas, boca, frente, tmp_path, monkeypatch) -> None:
    dientes, mapa, _ = frente
    ruta = tmp_path / "una.png"
    Image.fromarray(bp.pinta_foto(mapa, dientes).rgb).save(ruta)
    visto = []
    monkeypatch.setattr(af, "prepara_boca", lambda *que: visto.append(que) or boca)
    monkeypatch.setattr(af, "situa_foto", lambda *_: fr.Situada(fr.EN_ESPEJO))
    monkeypatch.setattr(af, "para_el_contorno", lambda malla: (malla, set()))
    # La arcada de enfrente no tiene ningún diente con número: como si no estuviera.
    v, f, q = mallas[1]
    params, color = af.proyecta_apariencia(*mallas[0], [ruta], LectorDePrueba([dientes]),
                                           otra=(v, f, 0 * q), destino=tmp_path / "sale")
    assert visto[0][1] is None
    assert params is None and color.situadas == 0
    assert any("en espejo" in m for m in color.motivos)
    assert not (tmp_path / "sale").exists()


def test_para_el_contorno_se_quitan_las_motas(mallas) -> None:
    v, f, q = mallas[0]
    sucia = q.copy()
    encia = np.flatnonzero(q == 0)
    sucia[encia[:3]] = 16
    limpia = af.para_el_contorno((v, f, sucia))[0][2]
    assert not (limpia[encia[:3]] == 16).any()
    assert (limpia[q == 16] == 16).mean() > 0.9


def test_para_el_contorno_una_muela_lleva_un_solo_numero() -> None:
    # Donde falta el 15, el modelo le pone su número a media muela de al lado.
    v, f, q = bp.arcada(True, faltan=(15,))
    muela = q == 16
    media = muela & (v[:, 1] > np.median(v[muela, 1]))
    limpia = af.para_el_contorno((v, f, np.where(media, 15, q)))[0][2][muela]
    assert len(set(limpia[limpia > 0].tolist())) == 1 and (limpia > 0).mean() > 0.8


def test_para_el_contorno_dice_en_que_dientes_no_se_ve_el_cuello(mallas, monkeypatch) -> None:
    from analysis_agents import frontera

    monkeypatch.setattr(frontera, "ancla_al_pliegue", lambda v, f, q, **_: (
        q, {11: {"declined": True}, 12: {"declined": False}}))
    assert af.para_el_contorno(tuple(mallas[0]))[1] == {11}


def test_la_ruta_de_la_foto_se_abre_derecha(tmp_path: Path) -> None:
    im = Image.fromarray(np.dstack([np.tile(np.arange(60, dtype=np.uint8) * 4, (40, 1))] * 3))
    exif = Image.Exif()
    exif[274] = 3
    im.save(tmp_path / "del-reves.png", exif=exif)
    rgb = fr.abre_foto(tmp_path / "del-reves.png")
    assert rgb.shape == (40, 60, 3) and rgb[0, 0, 0] > rgb[0, -1, 0]
    assert max(fr.abre_foto(tmp_path / "del-reves.png", lado=30).shape) == 30


def test_una_radiografia_y_un_fichero_roto_se_dicen_y_no_paran_lo_demas(
        mallas, boca, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(af, "prepara_boca", lambda *_: boca)
    monkeypatch.setattr(af, "para_el_contorno", lambda malla: (malla, set()))
    gris = tmp_path / "gris.png"
    Image.fromarray(np.random.default_rng(0).integers(0, 255, (60, 80), np.uint8)).save(gris)
    rota = tmp_path / "rota.jpg"
    rota.write_bytes(b"no es una foto")
    # La red no llega a leer ninguna de las dos.
    params, color = af.proyecta_apariencia(*mallas[0], [gris, rota], LectorDePrueba([]))
    assert params is None and color.fotos == 2
    assert fr.POCOS in color.motivos[0] and "no se puede abrir" in color.motivos[1]
