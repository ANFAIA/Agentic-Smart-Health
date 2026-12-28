"""`analysis_agents.mordida` sobre una boca de cajas en la que se saben el resalte y el solape."""

from __future__ import annotations

import numpy as np
import pytest
from analysis_agents import mordida
from analysis_agents.mordida import NoMedible, como_medidas, mide, nivel
from core_schemas import Derivation

# Centro (x, y) y ancho de cada posición, de la línea media hacia atrás, en mm.
SITIO = {1: (4.4, 0.0, 8.0), 2: (11.5, -2.0, 6.5), 3: (17.5, -6.0, 7.0), 4: (21.5, -12.5, 7.0),
         5: (24.0, -19.5, 7.0), 6: (26.5, -28.0, 10.0), 7: (28.0, -38.0, 10.0)}
ALTO = 7.0


def _caja(x: float, y: float, z: float, ancho: float, fondo: float, hacia: int) -> np.ndarray:
    """Caras de delante y de detrás y filo de una corona que acaba en `z` y crece hacia `hacia`."""
    u = np.linspace(-ancho / 2, ancho / 2, int(ancho / 0.2) + 1)
    v = np.linspace(0, ALTO, 36)
    w = np.linspace(-fondo, 0, 11)
    U, V = np.meshgrid(u, v, indexing="ij")
    U2, W = np.meshgrid(u, w, indexing="ij")
    caras = [np.stack([U, np.full_like(U, d), hacia * V], -1).reshape(-1, 3) for d in (0, -fondo)]
    filo = np.stack([U2, W, np.zeros_like(W)], -1).reshape(-1, 3)
    return np.concatenate([*caras, filo]) + [x, y, z]


def _boca(resalte: float = 2.5, solape: float = 2.0) -> dict[str, np.ndarray]:
    """Las dos arcadas en mordida: x hacia la derecha, y hacia delante, z hacia arriba.

    `y` es la cara vestibular de cada diente. Las muelas muerden en z = 0.
    """
    arcadas = {}
    for arcada, (der, izq), hacia in (("sup", (10, 20), 1), ("inf", (40, 30), -1)):
        V, E = [np.array([[0.0, -20.0, hacia * 12.0]])], [0]   # un punto de encía
        for p, (x, y, ancho) in SITIO.items():
            delantero = p <= 3
            z = -hacia * solape / 2 if delantero else 0.0
            atras = resalte if arcada == "inf" and delantero else 0.0
            for cuadrante, lado in ((der, 1), (izq, -1)):
                X = _caja(lado * x, y - atras, z, ancho, 2.0 if delantero else 6.0, hacia)
                V.append(X)
                E += [cuadrante + p] * len(X)
        arcadas[f"V_{arcada}"], arcadas[f"E_{arcada}"] = np.concatenate(V), np.array(E)
    return arcadas


def _mueve(V: np.ndarray, semilla: int) -> np.ndarray:
    """Un giro y una traslación cualesquiera: como si lo escribiera otro escáner."""
    rng = np.random.default_rng(semilla)
    Q = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    Q *= np.sign(np.linalg.det(Q))
    return V @ Q.T + rng.normal(0, 50, 3)


def _mide(b: dict[str, np.ndarray], semilla: int | None = None) -> mordida.Mordida:
    sup, inf = b["V_sup"], b["V_inf"]
    if semilla is not None:
        sup, inf = _mueve(sup, semilla), _mueve(inf, semilla)
    return mide(sup, b["E_sup"], inf, b["E_inf"])


@pytest.mark.parametrize(("resalte", "solape"), [
    (2.5, 2.0), (6.0, 5.0), (1.0, 0.5), (4.0, -1.5), (-2.0, 1.5)],
    ids=["normal", "aumentados", "justo", "mordida abierta", "cruzada anterior"])
def test_mide_lo_que_hay_lo_escriba_como_lo_escriba_el_escaner(
        resalte: float, solape: float) -> None:
    for semilla in range(4):
        r = _mide(_boca(resalte, solape), semilla)
        assert r.resalte_mm == pytest.approx(resalte, abs=0.1)
        assert r.solapamiento_mm == pytest.approx(solape, abs=0.1)
        assert set(r.por_incisivo) == {11, 21}


def test_el_resalte_se_mide_a_la_altura_del_borde_de_arriba() -> None:
    """La cara del inferior no es vertical: aquí avanza 0,5 mm por cada mm que baja."""
    b = _boca(resalte=4.0, solape=3.0)
    V, delante = b["V_inf"], (b["E_inf"] % 10 <= 3) & (b["E_inf"] > 0)
    b["V_inf"] = V + np.outer(np.where(delante, 0.5 * (1.5 - V[:, 2]), 0.0), [0.0, 1.0, 0.0])
    assert _mide(b).resalte_mm == pytest.approx(4.0 - 0.5 * 3.0, abs=0.15)


def test_si_la_mandibula_se_mueve_la_medida_se_mueve_lo_mismo() -> None:
    b = _boca()
    antes = _mide(b)
    b["V_inf"] = b["V_inf"] + [0.0, 0.7, -0.4]                 # 0,7 adelante y 0,4 abajo
    despues = _mide(b)
    assert despues.resalte_mm - antes.resalte_mm == pytest.approx(-0.7, abs=0.02)
    assert despues.solapamiento_mm - antes.solapamiento_mm == pytest.approx(-0.4, abs=0.02)


def test_el_incisivo_de_abajo_se_busca_por_donde_esta_y_no_por_su_numero() -> None:
    """Con la línea media corrida o un incisivo inferior mal numerado sale lo mismo."""
    b = _boca()
    b["E_inf"] = np.where(b["E_inf"] == 41, 42, np.where(b["E_inf"] == 42, 43, b["E_inf"]))
    r = _mide(b)
    assert set(r.por_incisivo) == {11, 21}
    assert r.resalte_mm == pytest.approx(2.5, abs=0.05)
    assert r.solapamiento_mm == pytest.approx(2.0, abs=0.05)


def test_la_encia_pintada_con_el_numero_del_incisivo_no_cuenta() -> None:
    """Pasa en escaneos reales: un trozo de vestíbulo con la etiqueta 11, tan grande como el 11."""
    b = _boca()
    encia = _caja(12.0, 2.0, 9.0, 20.0, 1.0, 1)
    r = _mide(_con(b, V_sup=np.concatenate([b["V_sup"], encia]),
                   E_sup=np.concatenate([b["E_sup"], np.full(len(encia), 11)])))
    assert r.por_incisivo[11] == pytest.approx((2.5, 2.0), abs=0.1)


def test_cada_incisivo_cuenta_y_el_caso_es_su_media() -> None:
    b = _boca()
    b["V_sup"] = b["V_sup"] + np.where(b["E_sup"][:, None] == 11, [0.0, 2.0, 0.0], 0.0)
    r = _mide(b)
    assert r.por_incisivo[11][0] == pytest.approx(4.5, abs=0.1)
    assert r.por_incisivo[21][0] == pytest.approx(2.5, abs=0.1)
    assert r.resalte_mm == pytest.approx(3.5, abs=0.1)
    solo = {**b, "E_sup": np.where(b["E_sup"] == 11, 0, b["E_sup"])}
    assert set(_mide(solo).por_incisivo) == {21}


def test_el_error_sube_si_los_incisivos_o_las_arcadas_no_dicen_lo_mismo() -> None:
    igual = _mide(_boca())
    assert max(igual.error_resalte_mm, igual.error_solapamiento_mm) < 0.2
    b = _boca()
    # El 11, 2 mm más adelante que el 21: el valor es la media y queda a 1 mm de cada uno.
    uno = _con(b, V_sup=b["V_sup"] + np.where(b["E_sup"][:, None] == 11, [0.0, 2.0, 0.0], 0.0))
    assert _mide(uno).error_resalte_mm == pytest.approx(1.0, abs=0.1)
    # Los seis de delante de arriba, 4 mm más salidos: inclinan el plano de su arcada y no el otro.
    salidos = (b["E_sup"] % 10 <= 3) & (b["E_sup"] > 0)
    r = _mide(_con(b, V_sup=b["V_sup"] + np.where(salidos[:, None], [0.0, 0.0, -4.0], 0.0)))
    assert r.solapamiento_mm == pytest.approx(6.0, abs=0.1)
    assert 0.1 < r.error_solapamiento_mm < 0.5


def _con(b: dict[str, np.ndarray], **cambios: np.ndarray) -> dict[str, np.ndarray]:
    return {**b, **cambios}


def test_no_mide_si_la_numeracion_tiene_los_lados_cambiados() -> None:
    b = _boca()
    otro_lado = {10: 20, 20: 10, 30: 40, 40: 30, 0: 0}
    cambia = np.vectorize(lambda c: otro_lado[c // 10 * 10] + c % 10)
    with pytest.raises(NoMedible, match="lados"):
        _mide(_con(b, E_sup=cambia(b["E_sup"]), E_inf=cambia(b["E_inf"])))


def test_no_mide_dos_arcadas_que_no_se_tocan() -> None:
    b = _boca()
    with pytest.raises(NoMedible, match="mordida"):
        _mide(_con(b, V_inf=b["V_inf"] - [0.0, 0.0, 8.0]))


def test_no_mide_sin_incisivos_centrales_ni_con_cuatro_dientes() -> None:
    b = _boca()
    with pytest.raises(NoMedible, match="incisivo central"):
        _mide(_con(b, E_sup=np.where(b["E_sup"] % 10 == 1, 0, b["E_sup"])))
    with pytest.raises(NoMedible, match="dientes"):
        _mide(_con(b, E_inf=np.where(np.isin(b["E_inf"], [31, 41, 36, 46]), b["E_inf"], 0)))


def test_la_palabra_sale_de_los_limites_y_los_limites_son_normales() -> None:
    for medida, (minimo, maximo) in mordida.NORMAL_MM.items():
        assert nivel(medida, minimo) == nivel(medida, maximo) == "normal"
        assert nivel(medida, minimo - 0.01) == nivel(medida, -3.0) == "reducido"
        assert nivel(medida, maximo + 0.01) == "aumentado"


def test_en_el_contrato_van_como_inferidas_con_su_error_y_su_origen() -> None:
    m = mordida.Mordida(resalte_mm=2.514, solapamiento_mm=-1.0, error_resalte_mm=0.42,
                        error_solapamiento_mm=0.2, por_incisivo={21: (2.9, -1.2), 11: (2.1, -0.8)})
    resalte, solapamiento = como_medidas(m, escaneos=("aaa", "bbb"), modelo="c3", confianza=0.9)
    assert (resalte.valor, solapamiento.valor) == (2.51, -1.0)
    assert resalte.unidad == solapamiento.unidad == "mm"
    assert "2.5 ± 0.4 mm" in resalte.texto and "11: 2.1 mm; 21: 2.9 mm" in resalte.texto
    assert "-1.0 ± 0.2 mm" in solapamiento.texto and "11: -0.8 mm" in solapamiento.texto
    assert "normal:" in resalte.texto and "reducido:" in solapamiento.texto
    for x, (minimo, maximo) in zip((resalte, solapamiento), mordida.NORMAL_MM.values(),
                                   strict=True):
        assert f"de {minimo:g} a {maximo:g} mm" in x.texto
    for x in (resalte, solapamiento):
        # En el contrato el rango lo pone el informe, y aquí no hay informe.
        assert x.normal_min is None and x.normal_max is None and x.fuera_de_rango is None
        # La geometría es una cuenta, pero qué diente es cada uno lo dijo un modelo.
        assert x.provenance.derivation is Derivation.INFERRED and x.provenance.model == "c3"
        assert x.provenance.confidence == 0.9
        assert "aaa" in x.provenance.source_file and "bbb" in x.provenance.source_file
