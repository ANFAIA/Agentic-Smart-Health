"""`analysis_agents.mordida` sobre una boca de cajas en la que se saben el resalte y el solape."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest
from analysis_agents import mordida
from analysis_agents.mordida import Arcada, NoMedible, avisos, como_medidas, mide, nivel
from core_schemas import Derivation

# Centro (x, y) y ancho de cada posición, de la línea media hacia atrás, en mm.
SITIO = {1: (4.4, 0.0, 8.0), 2: (11.5, -2.0, 6.5), 3: (17.5, -6.0, 7.0), 4: (21.5, -12.5, 7.0),
         5: (24.0, -19.5, 7.0), 6: (26.5, -28.0, 10.0), 7: (28.0, -38.0, 10.0)}
ALTO = 7.0

Boca = tuple[Arcada, Arcada]


def _cara(a: np.ndarray, b: np.ndarray, punto: Callable) -> tuple[np.ndarray, np.ndarray]:
    """Vértices y triángulos de un rectángulo con una malla de `a` por `b`."""
    A, B = np.meshgrid(a, b, indexing="ij")
    V = np.stack(np.broadcast_arrays(*punto(A, B)), -1).reshape(-1, 3)
    i = np.arange(len(V)).reshape(A.shape)
    q = [x.ravel() for x in (i[:-1, :-1], i[1:, :-1], i[:-1, 1:], i[1:, 1:])]
    return V, np.concatenate([np.stack([q[0], q[1], q[2]], 1), np.stack([q[1], q[3], q[2]], 1)])


def _corona(ancho: float, fondo: float, hacia: int, basta: bool) -> tuple[np.ndarray, np.ndarray]:
    """Cara de delante (y = 0), cara de detrás y filo (z = 0) de una corona que crece `hacia`.

    Con `basta`, la cara de delante son dos triángulos y las otras dos siguen siendo finas.
    """
    x, z, y = (np.linspace(*r) for r in ((-ancho / 2, ancho / 2, int(ancho / 0.2) + 1),
                                         (0, ALTO, 36), (-fondo, 0, 11)))
    trozos = [_cara(x[[0, -1]] if basta else x, z[[0, -1]] if basta else z,
                    lambda u, v: (u, 0 * u, hacia * v)),
              _cara(x, z, lambda u, v: (u, 0 * u - fondo, hacia * v)),
              _cara(x, y, lambda u, v: (u, v, 0 * u))]
    return _junta(trozos)


def _junta(trozos: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    saltos = np.cumsum([0] + [len(V) for V, _ in trozos])
    return (np.concatenate([V for V, _ in trozos]),
            np.concatenate([F + s for (_, F), s in zip(trozos, saltos, strict=False)]))


def _boca(resalte: float = 2.5, solape: float = 2.0, basta: bool = False) -> Boca:
    """Las dos arcadas en mordida: x hacia la derecha, y hacia delante, z hacia arriba.

    `y` es la cara vestibular de cada diente. Las muelas muerden en z = 0 y encima hay encía.
    """
    arcadas = []
    for (der, izq), hacia in (((10, 20), 1), ((40, 30), -1)):
        encia = _cara(np.arange(-34.0, 35.0), np.arange(-44.0, 6.0),
                      lambda u, v: (u, v, 0 * u + hacia * ALTO))   # noqa: B023
        trozos, E = [encia], [0] * len(encia[0])
        for p, (x, y, ancho) in SITIO.items():
            delantero = p <= 3
            z = -hacia * solape / 2 if delantero else 0.0
            atras = resalte if hacia == -1 and delantero else 0.0
            for cuadrante, lado in ((der, 1), (izq, -1)):
                V, F = _corona(ancho, 2.0 if delantero else 6.0, hacia, basta and delantero)
                trozos.append((V + [lado * x, y - atras, z], F))
                E += [cuadrante + p] * len(V)
        arcadas.append(Arcada(*_junta(trozos), np.array(E)))
    return arcadas[0], arcadas[1]


def _mueve(a: Arcada, desplaza: np.ndarray | list[float], codigos: list[int] | None = None
           ) -> Arcada:
    """La arcada con sus vértices, o solo los de esos dientes, desplazados."""
    quien = np.ones(len(a.V), bool) if codigos is None else np.isin(a.etiquetas, codigos)
    return replace(a, V=a.V + np.where(quien[:, None], desplaza, 0.0))


def _borra(a: Arcada, quien: np.ndarray) -> Arcada:
    """La arcada con esos vértices sin etiqueta: como si fueran encía."""
    return replace(a, etiquetas=np.where(quien, 0, a.etiquetas))


def _otro_escaner(boca: Boca, semilla: int) -> Boca:
    """Un giro y una traslación cualesquiera, los mismos para las dos arcadas."""
    rng = np.random.default_rng(semilla)
    Q = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    Q *= np.sign(np.linalg.det(Q))
    t = rng.normal(0, 50, 3)
    return replace(boca[0], V=boca[0].V @ Q.T + t), replace(boca[1], V=boca[1].V @ Q.T + t)


@pytest.mark.parametrize(("resalte", "solape"), [
    (2.5, 2.0), (6.0, 5.0), (1.0, 0.5), (0.5, 3.0), (4.0, -1.5), (-2.0, 1.5), (3.0, ALTO + 1.5)],
    ids=["normal", "aumentados", "justo", "profunda y sin resalte", "mordida abierta",
         "cruzada anterior", "el de arriba tapa entero al de abajo"])
def test_mide_lo_que_hay_lo_escriba_como_lo_escriba_el_escaner(
        resalte: float, solape: float) -> None:
    for semilla in range(4):
        r = mide(*_otro_escaner(_boca(resalte, solape), semilla))
        assert r.resalte_mm == pytest.approx(resalte, abs=0.1)
        assert r.solapamiento_mm == pytest.approx(solape, abs=0.1)
        assert set(r.por_incisivo) == {11, 21}


@pytest.mark.parametrize("basta", [False, True], ids=["malla fina", "dos triángulos por cara"])
def test_el_resalte_se_mide_a_la_altura_del_borde_de_arriba(basta: bool) -> None:
    """La cara del inferior no es vertical: aquí avanza 0,5 mm por cada mm que baja.

    Con dos triángulos no tiene ningún vértice a esa altura: hay que mirar la superficie.
    """
    sup, inf = _boca(resalte=4.0, solape=3.0, basta=basta)
    baja = np.outer(0.5 * (1.5 - inf.V[:, 2]), [0.0, 1.0, 0.0])
    inf = _mueve(inf, baja, [31, 32, 33, 41, 42, 43])
    assert mide(sup, inf).resalte_mm == pytest.approx(4.0 - 0.5 * 3.0, abs=0.15)


def test_si_el_de_arriba_lo_tapa_entero_se_mide_en_el_cuello_de_delante() -> None:
    """Por detrás la corona del inferior suele bajar más: aquí, 2 mm."""
    sup, inf = _boca(resalte=3.0, solape=ALTO + 1.5)
    E, (_, y, z) = inf.etiquetas.copy(), inf.V.T
    for c in (31, 32, 33, 41, 42, 43):
        delante = (E == c) & (y > y[E == c].max() - 0.01)
        E[delante & (z < z[delante].min() + 2.0)] = 0
    assert mide(sup, replace(inf, etiquetas=E)).resalte_mm == pytest.approx(3.0, abs=0.1)


def test_si_la_mandibula_se_mueve_la_medida_se_mueve_lo_mismo() -> None:
    sup, inf = _boca()
    antes, despues = mide(sup, inf), mide(sup, _mueve(inf, [0.0, 0.7, -0.4]))
    assert despues.resalte_mm - antes.resalte_mm == pytest.approx(-0.7, abs=0.02)
    assert despues.solapamiento_mm - antes.solapamiento_mm == pytest.approx(-0.4, abs=0.02)


def test_el_incisivo_de_abajo_se_busca_por_donde_esta_y_no_por_su_numero() -> None:
    """Con la línea media corrida o un incisivo inferior mal numerado sale lo mismo."""
    sup, inf = _boca()
    E = inf.etiquetas
    r = mide(sup, replace(inf, etiquetas=np.where(E == 41, 42, np.where(E == 42, 43, E))))
    assert set(r.por_incisivo) == {11, 21}
    assert r.resalte_mm == pytest.approx(2.5, abs=0.05)
    assert r.solapamiento_mm == pytest.approx(2.0, abs=0.05)


def test_la_encia_pintada_con_el_numero_del_incisivo_no_cuenta() -> None:
    """Pasa en escaneos reales: un trozo de vestíbulo con la etiqueta 11, tan grande como el 11."""
    sup, inf = _boca()
    V, F = _corona(20.0, 1.0, 1, basta=False)
    con_encia = Arcada(*_junta([(sup.V, sup.F), (V + [12.0, 2.0, 3.0], F)]),
                       np.concatenate([sup.etiquetas, np.full(len(V), 11)]))
    assert mide(con_encia, inf).por_incisivo[11] == pytest.approx((2.5, 2.0), abs=0.1)


def test_cada_incisivo_cuenta_y_el_caso_es_su_media() -> None:
    sup, inf = _boca()
    r = mide(_mueve(sup, [0.0, 2.0, 0.0], [11]), inf)
    assert r.por_incisivo[11][0] == pytest.approx(4.5, abs=0.1)
    assert r.por_incisivo[21][0] == pytest.approx(2.5, abs=0.1)
    assert r.resalte_mm == pytest.approx(3.5, abs=0.1)


def test_con_un_solo_incisivo_mide_pero_no_declara_un_error() -> None:
    """Sin el otro no hay con qué comparar: saldría un error más pequeño que con los dos."""
    sup, inf = _boca()
    r = mide(_borra(sup, sup.etiquetas == 11), inf)
    assert set(r.por_incisivo) == {21} and r.resalte_mm == pytest.approx(2.5, abs=0.05)
    assert r.error_resalte_mm is None and r.error_solapamiento_mm is None
    [resalte] = como_medidas(r, escaneos=("a", "b"), modelo="c3", confianza=0.9)
    assert "±" not in resalte.texto and "no se sabe el error" in resalte.texto
    # Se intentó y no se conoce. Callarlo sería decir que nadie lo intentó, y un cero, mentir.
    assert resalte.error is not None and resalte.error.value is None
    assert (resalte.error.kind, resalte.error.method) == ("precision", mordida.SIN_ERROR)


def test_una_esquina_rota_no_cuenta() -> None:
    """A los dos incisivos les falta la cuarta parte del borde, 2 mm hacia arriba."""
    sup, inf = _boca()
    x, _, z = sup.V.T
    rota = np.isin(sup.etiquetas, [11, 21]) & (np.abs(x) < 2.7) & (z < z.min() + 2.0)
    r = mide(_borra(sup, rota), inf)
    assert (r.resalte_mm, r.solapamiento_mm) == pytest.approx((2.5, 2.0), abs=0.1)


def test_lo_que_no_es_un_diente_de_delante_no_cuenta_aunque_este_en_medio() -> None:
    """Un trozo con número de premolar detrás de los incisivos de abajo, 6 mm más alto."""
    sup, inf = _boca()
    V, F = _corona(3.0, 1.0, -1, basta=False)
    con_trozo = Arcada(*_junta([(inf.V, inf.F), (V + [4.4, -9.0, 6.0], F)]),
                       np.concatenate([inf.etiquetas, np.full(len(V), 45)]))
    assert mide(sup, con_trozo).solapamiento_mm == pytest.approx(2.0, abs=0.1)


def test_un_triangulo_a_medias_entre_dos_dientes_no_es_de_ninguno() -> None:
    V = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [5, 5, 5]])
    a = Arcada(V, np.array([[0, 1, 2], [0, 1, 3]]), np.array([11, 11, 11, 21]))
    assert mordida.superficie(a, [11]).max() == pytest.approx(1.0)


def test_las_coronas_cortas_de_atras_no_inclinan_el_plano() -> None:
    """El plano sale de las puntas que muerden; dónde empieza la encía da igual."""
    sup, inf = _boca()
    r = mide(_borra(sup, (sup.etiquetas % 10 > 3) & (sup.V[:, 2] > 3.0)), inf)
    assert (r.resalte_mm, r.solapamiento_mm) == pytest.approx((2.5, 2.0), abs=0.05)
    assert max(r.error_resalte_mm, r.error_solapamiento_mm) < 0.2


def test_una_muela_del_juicio_salida_no_inclina_el_plano() -> None:
    sup, inf = _boca()
    con_ochos = replace(sup, etiquetas=sup.etiquetas + (sup.etiquetas % 10 == 7))
    r = mide(_mueve(con_ochos, [0.0, 0.0, -6.0], [18, 28]), _borra(inf, inf.etiquetas % 10 == 7))
    assert r.solapamiento_mm == pytest.approx(2.0, abs=0.05) and r.error_solapamiento_mm < 0.2


def test_los_ejes_son_perpendiculares_aunque_un_lado_tenga_la_corona_mas_corta() -> None:
    sup, inf = (_borra(a, (a.etiquetas // 10 % 3 == 1) & (np.abs(a.V[:, 2]) > 3.0))
                for a in _boca())
    M = mordida.ejes(mordida.dientes(sup), mordida.dientes(inf))
    assert M @ M.T == pytest.approx(np.eye(3), abs=1e-9)


def test_el_error_sube_si_los_incisivos_o_las_arcadas_no_dicen_lo_mismo() -> None:
    sup, inf = _boca()
    igual = mide(sup, inf)
    assert igual.error_resalte_mm is not None and igual.error_solapamiento_mm is not None
    assert max(igual.error_resalte_mm, igual.error_solapamiento_mm) < 0.2
    # El 11, 2 mm más adelante que el 21: el valor es la media y queda a 1 mm de cada uno.
    uno = mide(_mueve(sup, [0.0, 2.0, 0.0], [11]), inf)
    assert uno.error_resalte_mm == pytest.approx(1.0, abs=0.1)
    # Los seis de delante de arriba, 4 mm más salidos: inclinan el plano de su arcada y no el otro.
    r = mide(_mueve(sup, [0.0, 0.0, -4.0], [11, 12, 13, 21, 22, 23]), inf)
    assert r.solapamiento_mm == pytest.approx(6.0, abs=0.1)
    assert 0.1 < r.error_solapamiento_mm < 0.5


def _lados_cambiados(a: Arcada) -> Arcada:
    otro = np.array([0, 20, 10, 40, 30])
    return replace(a, etiquetas=otro[a.etiquetas // 10] + a.etiquetas % 10)


def test_no_mide_si_la_numeracion_tiene_los_lados_cambiados() -> None:
    with pytest.raises(NoMedible, match="no quedan delante"):
        mide(*(_lados_cambiados(a) for a in _boca()))


@pytest.mark.parametrize("cual", [0, 1], ids=["la de arriba", "la de abajo"])
def test_no_mide_si_solo_una_arcada_tiene_los_lados_cambiados(cual: int) -> None:
    """La otra tiene una pareja más y pone ella la derecha: el frente queda bien y no se nota."""
    boca = list(_boca())
    boca[cual] = _lados_cambiados(_borra(boca[cual], boca[cual].etiquetas % 10 == 7))
    with pytest.raises(NoMedible, match="cada arcada pone la derecha en un lado"):
        mide(*boca)


@pytest.mark.parametrize("cual", [0, 1], ids=["la de arriba", "la de abajo"])
def test_si_a_una_arcada_le_falta_un_lado_la_derecha_sale_de_la_otra(cual: int) -> None:
    boca = list(_boca())
    boca[cual] = _borra(boca[cual], boca[cual].V[:, 0] > 0)
    r = mide(*boca)
    assert set(r.por_incisivo) == {21} and r.resalte_mm == pytest.approx(2.5, abs=0.05)


def test_no_mide_si_no_se_sabe_donde_esta_la_derecha() -> None:
    with pytest.raises(NoMedible, match="pareja"):
        mide(*(_borra(a, a.V[:, 0] > 0) for a in _boca()))


def test_no_mide_dos_arcadas_que_no_se_tocan() -> None:
    sup, inf = _boca(solape=-1.0)
    assert mide(sup, _mueve(inf, [0.0, 0.0, -1.0])).solapamiento_mm == pytest.approx(-2.0, abs=0.1)
    with pytest.raises(NoMedible, match="no se tocan"):
        mide(sup, _mueve(inf, [0.0, 0.0, -2.0]))


def test_no_mide_dos_arcadas_metidas_una_en_otra() -> None:
    sup, inf = _boca()
    assert mide(sup, _mueve(inf, [0.0, 0.0, 1.0])).solapamiento_mm == pytest.approx(3.0, abs=0.1)
    with pytest.raises(NoMedible, match="se meten 2.0 mm"):
        mide(sup, _mueve(inf, [0.0, 0.0, 2.0]))
    with pytest.raises(NoMedible, match="se meten"):       # dos muelas de un lado, y nada más
        mide(sup, _mueve(inf, [0.0, 0.0, 3.0], [36, 37]))


def test_una_muela_cruzada_no_es_atravesarse() -> None:
    """Queda detrás de la de arriba, 4 mm más alta: sus paredes van juntas y no se atraviesan."""
    sup, inf = _boca()
    assert mide(sup, _mueve(inf, [0.0, -6.1, 4.0], [47])).solapamiento_mm == pytest.approx(
        2.0, abs=0.1)


def test_no_mide_sin_incisivos_centrales() -> None:
    sup, inf = _boca()
    with pytest.raises(NoMedible, match="incisivo central"):
        mide(_borra(sup, sup.etiquetas % 10 == 1), inf)


def test_hacen_falta_seis_dientes_y_los_restos_de_etiqueta_no_son_dientes() -> None:
    sup, inf = _boca()
    E, seis = inf.etiquetas, [31, 41, 32, 42, 36, 46]
    con_seis = _borra(inf, ~np.isin(E, seis))
    assert mide(sup, con_seis).resalte_mm == pytest.approx(2.5, abs=0.1)
    resto = np.flatnonzero(E == 42)[mordida.MIN_VERTICES - 1:]
    with pytest.raises(NoMedible, match="y 5 abajo"):
        mide(sup, _borra(con_seis, np.isin(np.arange(len(E)), resto)))


def test_el_metodo_y_los_limites_son_los_que_se_congelaron() -> None:
    """El método, el 2026-12-31, y los límites del solapamiento, el 2027-01-01, antes de medir con
    ellos: cambiar uno invalida `docs/research/mordida.md`."""
    m = mordida
    assert m.NORMAL_MM == {"resalte": (1.0, 3.5), "solapamiento": (1.0, 3.5)}
    assert (m.SUPERIORES, m.CORONA_MM, m.BORDE_MM, m.ANCHO_UTIL) == ((11, 21), 3.0, 0.5, 0.7)
    assert (m.RODAJA_MM, m.MIN_RODAJAS, m.PASO_MM, m.CUADRO_MM) == (0.5, 5, 0.2, 0.25)
    assert (m.HUECO_MAXIMO_MM, m.ATRAVIESAN_MAXIMO_MM) == (1.5, 1.5)
    assert (m.MIN_DIENTES, m.MIN_VERTICES) == (6, 200)


def test_la_palabra_sale_de_los_limites_y_los_limites_son_normales() -> None:
    for medida, (minimo, maximo) in mordida.NORMAL_MM.items():
        assert nivel(medida, minimo) == nivel(medida, maximo) == "normal"
        assert nivel(medida, minimo - 0.01) == nivel(medida, -3.0) == "reducido"
        assert nivel(medida, maximo + 0.01) == "aumentado"


def test_solo_se_da_la_que_cumplio_su_criterio() -> None:
    """El solapamiento no coincidió con dos clínicos tanto como ellos entre sí."""
    assert mordida.ACTIVAS == ("resalte",)
    # Los dos incisivos solo difieren en el solapamiento: de lo que no se da, tampoco se avisa.
    m = mordida.Mordida(2.5, 1.0, 0.3, 2.0, {11: (2.5, -1.0), 21: (2.5, 3.0)})
    [unica] = como_medidas(m, escaneos=("a", "b"), modelo="c3", confianza=0.9)
    assert unica.nombre == "resalte (overjet)" and unica.valor == 2.5
    assert avisos(m, 0.9) == []


@pytest.fixture
def _las_dos(monkeypatch: pytest.MonkeyPatch) -> None:
    """Las frases del solapamiento siguen ahí, por si un día cumple y se activa."""
    monkeypatch.setattr(mordida, "ACTIVAS", tuple(mordida.NORMAL_MM))


@pytest.mark.usefixtures("_las_dos")
def test_en_el_contrato_van_como_inferidas_con_su_error_y_su_origen() -> None:
    m = mordida.Mordida(resalte_mm=2.514, solapamiento_mm=-1.0, error_resalte_mm=0.42,
                        error_solapamiento_mm=0.2, por_incisivo={21: (2.9, -1.2), 11: (2.1, -0.8)})
    resalte, solapamiento = como_medidas(m, escaneos=("aaa", "bbb"), modelo="c3", confianza=0.9)
    assert (resalte.valor, solapamiento.valor) == (2.51, -1.0)
    # El de cada una, y dice que es precisión: no hay milímetros de un clínico con que comparar.
    assert [x.error.model_dump() for x in (resalte, solapamiento) if x.error] == [
        {"kind": "precision", "value": e, "method": mordida.COMO_EL_ERROR} for e in (0.42, 0.2)]
    assert resalte.unidad == solapamiento.unidad == "mm"
    assert "2.5 ± 0.4 mm" in resalte.texto and "11: 2.1 mm; 21: 2.9 mm" in resalte.texto
    assert "-1.0 ± 0.2 mm" in solapamiento.texto and "11: -0.8 mm" in solapamiento.texto
    assert "Sería normal." in resalte.texto and "Sería reducido." in solapamiento.texto
    # «Reducido» a secas no dice que la relación está invertida.
    assert "negativo" not in resalte.texto and "está abierta por delante" in solapamiento.texto
    assert "de 1 a 3.5 mm" in resalte.texto and "en 80 casos" in resalte.texto
    assert "de 1 a 3.5 mm" in solapamiento.texto and "en 456 casos" in solapamiento.texto
    for x in (resalte, solapamiento):
        # Lo que quien lea el número no puede ver por su cuenta.
        assert all(aviso in x.texto for aviso in ("leche", "con calibre", "no se nota"))
    for x in (resalte, solapamiento):
        # En el contrato el rango lo pone el informe, y aquí no hay informe.
        assert x.normal_min is None and x.normal_max is None and x.fuera_de_rango is None
        # La geometría es una cuenta, pero qué diente es cada uno lo dijo un modelo.
        assert x.provenance.derivation is Derivation.INFERRED and x.provenance.model == "c3"
        assert x.provenance.confidence == 0.9
        assert "aaa" in x.provenance.source_file and "bbb" in x.provenance.source_file


@pytest.mark.usefixtures("_las_dos")
def test_avisa_de_lo_que_tiene_que_mirar_una_persona() -> None:
    bien = mordida.Mordida(2.5, 2.0, 0.3, 0.2, {11: (2.0, 2.0), 21: (3.0, 2.0)})
    assert avisos(bien, 0.7) == []
    [floja] = avisos(bien, 0.35)
    assert "confianza de 0.35" in floja
    [falta_uno] = avisos(replace(bien, por_incisivo={21: (3.0, 2.0)}), 0.9)
    assert "solo se ha podido medir el 21" in falta_uno
    # Uno muerde por detrás y el otro por delante: la media, −1, no describe a ninguno.
    cruzado = replace(bien, resalte_mm=-1.0, por_incisivo={11: (-3.0, 2.0), 21: (1.0, 2.0)})
    [desiguales] = avisos(cruzado, 0.9)
    assert "no dan el mismo resalte (-3.0 y 1.0 mm)" in desiguales
    resalte, solapamiento = como_medidas(cruzado, escaneos=("a", "b"), modelo="c3", confianza=0.9)
    assert "mira cada uno, no la media" in resalte.texto
    assert "los incisivos de abajo quedan por delante" in resalte.texto
    assert "mira cada uno" not in solapamiento.texto
