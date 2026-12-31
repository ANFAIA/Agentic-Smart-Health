"""Cada diente del escaneo, entero y con un solo número. Ver `analysis_agents.separacion`."""

from __future__ import annotations

import numpy as np
from analysis_agents.separacion import separa_piezas

PASO = 0.25


def _arcada(
    centros: list[float], ancho: float = 9.0, fisura: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unas coronas en fila sobre la encía. Donde se juntan dos queda un surco, como en la boca.

    `fisura` es lo que se hunde la cara de morder a lo largo de la última corona, en mm.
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
            h = np.maximum(h - fisura * np.exp(-((Y / 0.5) ** 2)), np.minimum(h, 0.3))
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
