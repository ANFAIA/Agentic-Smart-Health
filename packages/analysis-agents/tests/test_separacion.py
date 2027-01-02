"""Cada diente del escaneo, entero y con un solo número. Ver `analysis_agents.separacion`."""

from __future__ import annotations

import numpy as np
from analysis_agents.separacion import desiguales, separa_piezas

PASO = 0.25


def _arcada(
    centros: list[float], ancho: float = 9.0, fisura: float = 0.0, cruzada: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unas coronas en fila sobre la encía. Donde se juntan dos queda un surco, como en la boca.

    `fisura` es lo que se hunde la cara de morder a lo largo de la última corona, en mm. `cruzada`
    es a cuántos mm de su centro la cruza, de lado a lado, otra fisura de 1 mm.
    """
    borde = ancho / 2 + 2.5
    x = np.arange(centros[0] - borde, centros[-1] + borde, PASO)
    y = np.arange(-7.0, 7.0, PASO)
    X, Y = np.meshgrid(x, y, indexing="ij")
    alto = np.zeros_like(X)
    cual = np.zeros(X.shape, dtype=np.int64)
    for k, c in enumerate(centros):
        r = ((X - c) / (ancho / 2)) ** 4 + (Y / 4.5) ** 4
        h = 6.0 * np.sqrt(np.clip(1.0 - r, 0.0, None))
        if k == len(centros) - 1:
            hondo = fisura * np.exp(-((Y / 0.5) ** 2))
            if cruzada is not None:
                hondo = hondo + np.exp(-(((X - c - cruzada) / 0.5) ** 2))
            h = np.maximum(h - hondo, np.minimum(h, 0.3))
        cual[h > np.maximum(alto, 0.2)] = k + 1
        alto = np.maximum(alto, h)
    n, m = X.shape
    i, j = (a.ravel() for a in np.meshgrid(np.arange(n - 1), np.arange(m - 1), indexing="ij"))
    a, b, c, d = i * m + j, (i + 1) * m + j, (i + 1) * m + j + 1, i * m + j + 1
    tri = np.concatenate([np.column_stack([a, b, c]), np.column_stack([a, c, d])])
    return np.column_stack([X.ravel(), Y.ravel(), alto.ravel()]), tri, cual.ravel()


def test_la_frontera_vuelve_al_surco() -> None:
    """La 16 le había comido un tercio a la 17: con la vecina en el fichero, y la 17 coja."""
    pos, tri, cual = _arcada([0.0, 8.8])
    etq = np.where(cual == 1, 16, np.where(cual == 2, 17, 0))
    mal = np.where((cual == 2) & (pos[:, 0] < 7.5), 16, etq)

    bien, parejas = separa_piezas(pos, tri, mal)

    assert np.mean(mal[cual == 2] == 16) > 0.3, "el ejemplo no partía ninguna corona"
    assert np.mean(bien[cual > 0] == etq[cual > 0]) > 0.98
    assert [(p["pair"], p["action"], p["review"]) for p in parejas] == [([16, 17], "cut", False)]


def test_la_encia_no_se_toca() -> None:
    pos, tri, cual = _arcada([0.0, 8.8, 17.6])
    mal = np.where(cual == 0, 0, np.where(pos[:, 0] < 6.0, 45, np.where(pos[:, 0] < 15, 46, 47)))

    bien, _ = separa_piezas(pos, tri, mal)

    assert np.array_equal(bien == 0, mal == 0)
    for numero, corona in ((45, 1), (46, 2), (47, 3)):
        assert np.mean(bien[cual == corona] == numero) > 0.98


def test_dos_numeros_en_una_sola_corona_se_juntan_y_se_avisa() -> None:
    """Falta la 16 y el modelo le pone su número a un trozo de la 17. No hay surco: es un diente."""
    pos, tri, cual = _arcada([0.0])
    mal = np.where(cual == 0, 0, np.where(pos[:, 0] < -1.5, 16, 17))

    bien, parejas = separa_piezas(pos, tri, mal)

    assert set(np.unique(bien)) == {0, 17}
    assert parejas[0]["action"] == "joined" and parejas[0]["kept_code"] == 17
    assert parejas[0]["review"] is True


def test_una_muela_no_se_parte_por_la_fisura_que_la_cruza() -> None:
    """No hay 47, y el modelo le pone ese número a la punta de la 46. El surco más cercano es la
    fisura que cruza la muela: cortar por ahí la dejaría en dos mitades, y sin avisar."""
    pos, tri, cual = _arcada([0.0], ancho=11.0, cruzada=0.0)
    mal = np.where(cual == 0, 0, np.where(pos[:, 0] < 3.5, 46, 47))

    bien, parejas = separa_piezas(pos, tri, mal)

    assert set(np.unique(bien)) == {0, 46}
    assert [(p["action"], p["kept_code"], p["review"]) for p in parejas] == [("joined", 46, True)]


def test_delante_un_surco_si_separa_dos_dientes() -> None:
    """Dos incisivos de abajo muy estrechos caben en el ancho de uno. Pero un incisivo no tiene
    fisuras: si hay un surco entre los dos, son dos. Se avisa, porque no parece haber sitio."""
    pos, tri, cual = _arcada([0.0, 3.4], ancho=3.6)
    bien = np.where(cual == 1, 41, np.where(cual == 2, 31, 0))
    mal = np.where((cual == 2) & (pos[:, 0] < 2.5), 41, bien)

    despues, parejas = separa_piezas(pos, tri, mal)

    assert np.mean(despues[cual > 0] == bien[cual > 0]) > 0.97
    assert parejas[0]["action"] != "joined"
    assert parejas[0]["narrow"] is True and parejas[0]["review"] is True


def test_si_un_corte_deja_medio_diente_se_avisa() -> None:
    """Lo mismo con una muela que parece más ancha de lo que es, porque su número coge también
    encía. No se puede saber si son dos dientes, y lo tiene que ver alguien."""
    pos, tri, cual = _arcada([0.0], ancho=17.0, cruzada=3.5)
    antes = np.where(cual == 0, 0, np.where(pos[:, 0] < 6.0, 46, 47))

    _, parejas = separa_piezas(pos, tri, antes)

    assert [(p["action"], p["narrow"], p["review"]) for p in parejas] == [("cut", True, True)]


def test_un_ocho_sin_surco_es_un_trozo_del_siete() -> None:
    """El modelo pone una muela del juicio que no hay en la parte de atrás de la segunda muela."""
    pos, tri, cual = _arcada([0.0])
    mal = np.where(cual == 0, 0, np.where(pos[:, 0] < -1.5, 37, 38))

    bien, parejas = separa_piezas(pos, tri, mal)

    assert np.count_nonzero(mal == 38) > np.count_nonzero(mal == 37)
    assert set(np.unique(bien)) == {0, 37} and parejas[0]["kept_code"] == 37


def test_no_se_le_da_al_vecino_una_corona_entera() -> None:
    """El 12 lleva dos dientes, y el surco entre esos dos es el más barato. Pero la frontera con el
    11 está al otro lado, casi en su sitio: llevarla hasta allí le daría un diente entero."""
    pos, tri, cual = _arcada([0.0, 8.95, 16.4])
    antes = np.where(cual == 0, 0, np.where(pos[:, 0] < 11.7, 12, 11))

    despues, _ = separa_piezas(pos, tri, antes)

    assert np.mean(despues[cual == 2] == 12) > 0.98
    assert np.mean(despues[cual == 3] == 11) > 0.98


def test_la_fisura_de_una_muela_no_es_una_frontera() -> None:
    """El 35 se había quedado con media muela, hasta la fisura. La fisura también es un surco."""
    pos, tri, cual = _arcada([0.0, 8.8], fisura=1.0)
    bien = np.where(cual == 1, 35, np.where(cual == 2, 36, 0))
    mal = np.where((cual == 2) & (pos[:, 1] < 0.0), 35, bien)

    despues, parejas = separa_piezas(pos, tri, mal)

    assert np.mean(mal[cual == 2] == 35) > 0.4, "el ejemplo no partía la muela"
    assert np.mean(despues[cual == 2] == 36) > 0.98
    assert parejas[0]["review"] is False


def test_un_trozo_suelto_de_un_diente_no_cambia_de_numero() -> None:
    """El mismo caso, con un trozo del 36 aparte, como en un escaneo a pedazos. No toca al 35."""
    pos, tri, cual = _arcada([0.0, 8.8], fisura=1.0)
    suelto = (cual == 0) & (np.hypot(pos[:, 0] - 5.0, pos[:, 1] - 6.0) < 1.0)
    mal = np.where(cual == 1, 35, np.where((cual == 2) | suelto, 36, 0))
    mal[(cual == 2) & (pos[:, 1] < 0.0)] = 35

    despues, _ = separa_piezas(pos, tri, mal)

    assert suelto.sum() > 40
    assert (despues[suelto] == 36).all()


def test_una_frontera_que_corre_por_encima_de_una_corona_se_avisa() -> None:
    """No hay surco recto que la arregle: se queda como estaba, y lo tiene que ver alguien."""
    pos, tri, cual = _arcada([0.0], ancho=18.0)
    antes = np.where(cual == 0, 0, np.where(pos[:, 1] + 0.3 * pos[:, 0] < 0.0, 16, 17))

    _, parejas = separa_piezas(pos, tri, antes)

    assert parejas[0]["action"] == "kept" and parejas[0]["review"] is True


def test_sin_surco_y_demasiado_ancho_no_se_junta() -> None:
    """Dos dientes que el escáner ha fundido en uno siguen siendo dos: se quedan como estaban."""
    pos, tri, cual = _arcada([0.0], ancho=18.0)
    antes = np.where(cual == 0, 0, np.where(pos[:, 0] < 0.0, 16, 17))

    despues, parejas = separa_piezas(pos, tri, antes)

    assert np.array_equal(antes, despues)
    assert parejas[0]["action"] == "kept"


def test_lo_que_ya_estaba_bien_se_queda_como_estaba() -> None:
    pos, tri, cual = _arcada([0.0, 8.8])
    etq = np.where(cual == 1, 16, np.where(cual == 2, 17, 0))

    una, _ = separa_piezas(pos, tri, etq)
    otra, _ = separa_piezas(pos, tri, una)

    assert np.mean(una == etq) > 0.99
    assert np.array_equal(una, otra)


def test_un_escaneo_sin_dientes_o_con_uno_no_falla() -> None:
    pos, tri, cual = _arcada([0.0])
    for etq in (np.zeros(len(pos), dtype=np.int64), np.where(cual == 1, 11, 0)):
        salida, parejas = separa_piezas(pos, tri, etq)
        assert np.array_equal(salida, etq) and parejas == []


def _fila() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cinco coronas de 9 mm con sus números: cada una mide lo que su tabla, o casi."""
    pos, _, cual = _arcada([0.0, 8.8, 17.6, 26.4, 35.2])
    return pos, cual, np.array([0, 17, 16, 11, 21, 26])[cual]


def test_una_fila_de_dientes_enteros_no_avisa() -> None:
    pos, _, etq = _fila()

    assert desiguales(pos, etq) == []


def test_avisa_si_un_numero_se_lleva_media_corona_de_al_lado() -> None:
    """La frontera entre la 17 y la 16 ha caído en mitad de la 16: las dos parecen un diente."""
    pos, cual, etq = _fila()
    mal = np.where((cual == 2) & (pos[:, 0] < 9.5), 17, etq)

    assert (17, 16) in desiguales(pos, mal)


def test_avisa_si_un_numero_abarca_dos_dientes() -> None:
    pos, cual, etq = _fila()
    mal = np.where(cual == 3, 16, etq)

    assert desiguales(pos, mal) == [(17, 16), (16, 21)]


def test_lo_que_se_desborda_por_la_encia_no_cuenta_como_ancho() -> None:
    """La etiqueta de una muela baja 4 mm por la encía de detrás: la corona sigue midiendo igual."""
    pos, cual, etq = _fila()
    largas = pos * [1.0, 1.0, 1.5]  # coronas de 9 mm de alto: la encía queda lejos de la punta
    mal = np.where((cual == 0) & (pos[:, 0] < -4.0), 17, etq)

    assert desiguales(largas, mal) == []


def test_el_escaneo_girado_da_lo_mismo() -> None:
    pos, cual, etq = _fila()
    mal = np.where(cual == 3, 16, etq)
    giro = np.linalg.qr(np.random.default_rng(0).normal(size=(3, 3)))[0]
    giro = giro * np.sign(np.linalg.det(giro))

    assert desiguales(pos @ giro.T + 40.0, mal) == desiguales(pos, mal)


def test_sin_arco_o_sin_encia_no_dice_nada() -> None:
    pos, cual, etq = _fila()
    mal = np.where(cual == 3, 16, etq)

    assert desiguales(pos[cual > 0], mal[cual > 0]) == []
    assert desiguales(pos, np.where(np.isin(mal, (17, 16)), mal, 0)) == []
    assert desiguales(pos, np.zeros(len(pos), dtype=np.int64)) == []
