"""Qué casos se abren para preguntar y qué se contesta cuando el contenedor es raro.

Parte del banco sintético de `fixtures/`. Las preguntas sobre un caso con de todo, y la
comprobación de que ninguna cifra sale sin origen, están en `apps/uos-query-server/tests`: allí
se mira lo que sale de verdad por el protocolo.
"""

from __future__ import annotations

import hashlib
import json
import time
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from core_schemas import Hallazgo
from uos.clinico import OBSERVATIONS
from uos.consulta import LARGO_MAXIMO, Caso, CasoRechazado, nombradas

BANCO = Path(__file__).parents[3] / "fixtures" / "uos-0.4"
CASOS = json.loads((BANCO / "expected.json").read_text(encoding="utf-8"))["cases"]


def _variante(tmp_path: Path, *, manifiesto: Callable[[dict], Any] | None = None,
              informe: Callable[[dict], Any] | None = None) -> Path:
    """`valid.uos` con un cambio y las huellas al día: lo raro es solo lo que se cambia."""
    with zipfile.ZipFile(BANCO / "valid.uos") as z:
        entradas = {n: z.read(n) for n in z.namelist() if not n.startswith("provenance/")}
    m, clinico = json.loads(entradas["manifest.json"]), json.loads(entradas[OBSERVATIONS])
    m["provenance"] = {"chain": None, "prev_manifest_sha256": None}
    if informe:
        informe(clinico)
        entradas[OBSERVATIONS] = json.dumps(clinico).encode()
        [asset] = [a for a in m["assets"] if a["uri"] == OBSERVATIONS]
        asset["sha256"] = hashlib.sha256(entradas[OBSERVATIONS]).hexdigest()
        asset["bytes"] = len(entradas[OBSERVATIONS])
    if manifiesto:
        manifiesto(m)
    entradas["manifest.json"] = json.dumps(m).encode()
    destino = tmp_path / "variante.uos"
    with zipfile.ZipFile(destino, "w") as z:
        for nombre, crudo in entradas.items():
            z.writestr(nombre, crudo)
    return destino


# --- Qué se abre ------------------------------------------------------------------------------ #
@pytest.mark.parametrize("caso", CASOS, ids=lambda c: c["file"])
def test_solo_se_abre_lo_que_el_validador_da_por_bueno(caso: dict[str, str]) -> None:
    def abre() -> Caso:
        return Caso(BANCO / caso["file"], permitir_identificado=True)

    if caso["expects"] == "error":
        with pytest.raises(CasoRechazado):
            abre()
    else:
        assert abre().resumen().bloques["caso"].estado == "consta"


@pytest.mark.parametrize("estado", ["identified", "quarantined"])
def test_un_caso_que_puede_identificar_no_se_abre_sin_pedirlo(tmp_path: Path, estado: str) -> None:
    ruta = _variante(tmp_path, manifiesto=lambda m: m.update(phi_state=estado))
    with pytest.raises(CasoRechazado, match=estado):
        Caso(ruta)
    [dato] = [d for d in Caso(ruta, permitir_identificado=True).resumen().bloques["caso"].datos
              if d.campo == "phi_state"]
    assert dato.valor == estado


def test_un_zip_comprimido_se_rechaza_sin_descomprimirlo(monkeypatch: pytest.MonkeyPatch) -> None:
    """El validador lee cada entrada entera. Un fichero hostil puede ocupar mil veces más en
    memoria que en disco, así que no debe llegar a él."""
    monkeypatch.setattr("uos.consulta.validate", lambda _: pytest.fail("llegó al validador"))
    with pytest.raises(CasoRechazado, match="comprimido"):
        Caso(BANCO / "compressed.uos")


def test_lo_que_no_se_entiende_no_se_abre(tmp_path: Path) -> None:
    """En los tres casos el contenedor valida. Abrirlos contestaría «no consta» a cosas que sí
    constan, o daría por cifra lo que no lo es."""
    def exige(m: dict) -> None:
        m["extensions"]["otra_cosa"] = {"name": "otra_cosa", "version": "1.0"}
        m["extensions_used"].append("otra_cosa")
        m["extensions_required"].append("otra_cosa")

    with pytest.raises(CasoRechazado, match="exige extensiones .*otra_cosa"):
        Caso(_variante(tmp_path, manifiesto=exige))
    with pytest.raises(CasoRechazado, match="esquema que este lector no conoce"):
        Caso(_variante(tmp_path, informe=lambda c: c.update(schema="uos-clinical/3.0")))
    with pytest.raises(CasoRechazado, match="no es un número"):
        Caso(_variante(tmp_path, informe=lambda c: c["teeth"][0]["ph"].update(value="siete")))


# --- Qué se contesta --------------------------------------------------------------------------- #
def test_el_identificador_no_cambia_solo_y_si_cambia_el_fichero(tmp_path: Path) -> None:
    [ph] = Caso(BANCO / "valid.uos").pieza("16").bloques["informe"].datos
    assert Caso(BANCO / "valid.uos").valor(ph.id).bloques["informe"].datos == [ph]

    otro = Caso(_variante(tmp_path, informe=lambda c: c["teeth"][0]["ph"].update(value=7.2)))
    # La 16 no se tocó, pero su cita vieja ya no vale: antes «no consta» que otro valor.
    assert otro.valor(ph.id).bloques["valor"].estado == "no consta"
    assert otro.pieza("16").bloques["informe"].datos[0].valor == ph.valor


def test_null_es_no_declarado(tmp_path: Path) -> None:
    """Un valor sin marcas sale igual, y dice cuáles le faltan. Nada se da por determinista."""
    ruta = _variante(tmp_path, informe=lambda c: c["teeth"][1].update(ph={"value": 5.2}))
    [ph] = Caso(ruta).pieza("16").bloques["informe"].datos
    assert (ph.valor, ph.capa, ph.derivation) == (5.2, 1, None)
    assert ph.firmeza_de_la_atribucion is None
    assert ph.no_declarado == ["derivation", "firmeza_de_la_atribucion", "originales"]


def test_un_caso_sin_informe_ni_segmentacion_contesta_no_consta() -> None:
    bloques = Caso(BANCO / "series-complete.uos").pieza("16").bloques
    assert {b.estado for b in bloques.values()} == {"no consta"}


def test_un_hallazgo_escrito_con_otras_palabras_no_se_calla(tmp_path: Path) -> None:
    """Si solo se buscase la palabra exacta, «no consta» taparía un hallazgo que sí está."""
    def informe(c: dict) -> None:
        c["teeth"][1]["findings"] = {"value": [{"display": "lesión cariosa", "code": None}]}

    caso = Caso(_variante(tmp_path, informe=informe))
    respuesta = caso.busca(Hallazgo.CARIES)
    bloque = respuesta.bloques["informe"]
    assert bloque.estado == "no consta"
    [dato] = bloque.datos
    assert (dato.pieza, dato.valor) == ("16 primer molar superior derecho", None)
    assert "`texto_de_terceros`" in dato.avisos[0]
    assert respuesta.texto_de_terceros.textos[dato.textos["valor"]] == "lesión cariosa"

    resumen = caso.resumen()
    [id_] = resumen.bloques["informe"].piezas["hallazgo (lo dice el informe)"][
        "16 primer molar superior derecho"]
    assert resumen.texto_de_terceros.textos[id_] == "lesión cariosa"


def test_se_leen_los_hallazgos_de_los_primeros_contenedores(tmp_path: Path) -> None:
    """Eran palabras sueltas, y las marcas iban en el grupo. La especificación aún los enseña."""
    def informe(c: dict) -> None:
        c["teeth"][1]["findings"] = {"value": ["caries"], "regulatory": {"layer": 1},
                                     "derivation": "deterministic", "confidence": 0.7}

    [dato] = Caso(_variante(tmp_path, informe=informe)).busca(Hallazgo.CARIES, "16").bloques[
        "informe"].datos
    assert (dato.valor, dato.derivation) == ("caries", "deterministic")
    assert dato.firmeza_de_la_atribucion == 0.7


def test_del_color_de_un_contenedor_de_antes_se_dice_lo_mismo(tmp_path: Path) -> None:
    """Hasta el 2027-01-01 viajaba con lo transcrito, en capa 2. Qué diente es ya lo decía un
    modelo."""
    foto = "sha256:" + "a" * 64

    def informe(c: dict) -> None:
        c["teeth"][1]["color"] = {
            "value": {"space": "CIELAB", "cervical": [55.4, 9.6, 22.0], "middle": [58.1, 8.9, 21.0],
                      "incisal": [57.2, 9.0, 26.1], "from_photo": foto, "n_pixels": 10205},
            "regulatory": {"layer": 2}, "derivation": "deterministic", "derived_from": [foto]}

    [color] = Caso(_variante(tmp_path, informe=informe)).pieza("16").bloques["color"].datos
    assert (color.capa, color.valor["cervical"]) == (2, [55.4, 9.6, 22.0])
    assert color.quien_lo_dice == (
        "lo midió un programa en las fotos, y qué diente es lo dijo un modelo")
    assert color.fuente.originales == [foto]


def test_lo_que_no_se_interpreta_se_dice(tmp_path: Path) -> None:
    ruta = _variante(tmp_path, informe=lambda c: c["teeth"][1].update(recession={"value": 2}))
    caso = Caso(ruta)
    assert "campos que este lector no conoce" in caso.pieza("16").bloques["informe"].motivo
    assert "campos" not in caso.pieza("11").bloques["informe"].motivo

    resumen = caso.resumen()
    extensiones = resumen.bloques["sin_leer"].indice["extensiones"]
    assert {resumen.texto_de_terceros.textos[i] for i in extensiones} == {
        "uos_fidelity_provenance", "uos_reversible"}


def test_el_texto_ajeno_sale_sin_trucos_y_con_tope(tmp_path: Path) -> None:
    """Los caracteres invisibles sirven para esconder órdenes a quien lee por encima."""
    motivos = ["nor\u200bmal\u202e \U000e0041\nfin", "x" * (LARGO_MAXIMO + 1)]
    ruta = _variante(tmp_path, informe=lambda c: c["review"].update(reasons=motivos))
    resumen = Caso(ruta).resumen()
    escondido, largo = (resumen.texto_de_terceros.textos[i]
                        for ids in resumen.bloques["revision"].indice.values() for i in ids)
    assert escondido == "nor\ufffdmal\ufffd \ufffd fin"
    assert largo == "x" * LARGO_MAXIMO + " […]"


@pytest.mark.parametrize(("medida", "piezas"), [
    ("Altura de hueso en la zona de la 36", "36"),
    ("Hueso en 35, 36 y 46", "35 36 46"),
    ("Hueso disponible, zona 35-37", "35 36 37"),
    ("Zona edéntula 35 a 37", "35 36 37"),
    ("Altura de la 35 a la 37", "35 36 37"),
    ("Altura entre la 35 y la 37", "35 36 37"),
    ("Hueso en la 3.6, por vestibular", "36"),
    ("Pérdida ósea del implante 36 al año", "36"),
    ("Altura en posición 36", "36"),
    ("36: altura de hueso", "36"),
    ("Altura en el primer molar inferior izquierdo", "36"),
    ("Hueso sobre la muela del juicio inferior derecha", "48"),
    ("Raíz del segundo molar inferior izquierdo de leche", "75"),
    ("Raíz del segundo molar inferior izquierdo temporal", "75"),
    # De lado a lado se miden los dos extremos, no lo que hay en medio.
    ("Distancia de la 16 a la 26", "16 26"),
    ("Distancia entre la 33 y la 43", "33 43"),
    # Un número suelto no nombra ninguna pieza.
    ("Bolton 12", ""),
    ("Percentil 75", ""),
    ("Dientes: 28", ""),
    ("12. Curva de Spee", ""),
    ("11:45 h", ""),
    ("ISQ del implante 72", ""),
    ("Distancia al nervio en la 46 (corte 34)", "46"),
    # Tampoco si lo que sigue es lo que cuenta.
    ("ISQ a las 12 semanas en la 36", "36"),
    ("Estabilidad en la 12ª semana", ""),
    ("Altura media en 12 cortes", ""),
    ("Pérdida ósea en 12 y 24 meses", ""),
    ("Placa en 14 de 28 dientes", ""),
    ("Torque del implante 35 Ncm", ""),
    ("Hueso para un implante de 4.1 x 12 en la 36", "36"),
    ("Hueso en la 36, a 12 mm del reborde y a 12,5 del nervio", "36"),
    ("Hueso en la 36 el 12/11/2024", "36"),
    ("Hueso en la 36 el 12-11-24", "36"),
    ("Hueso en la 36, no en la 37", "36"),
    ("Sondaje medio salvo la 48", ""),
    # Con la numeración americana, la 14 es la 26.
    ("Altura de hueso #14", ""),
    ("Altura de hueso, diente 14 (sistema universal)", ""),
    # Estas se pierden: siguen en el resumen.
    ("Altura 36", ""),
    ("Distancia del 48 al nervio", ""),
    ("Distancia intercanina 13-23", ""),
    ("Grosor de la mucosa del seno derecho", ""),
    ("POC TA", ""),
])
def test_que_piezas_nombra_una_medida_general(medida: str, piezas: str) -> None:
    assert sorted(nombradas(medida)) == piezas.split()


def test_el_nombre_de_una_medida_no_cuelga_el_lector() -> None:
    """El caso viene de fuera, y sus medidas se leen al abrirlo."""
    empieza = time.perf_counter()
    for trozo in ("y. ", "36 a ", "11,", "1", " ", "1.1", "inter", "ene ", "12-", "("):
        nombradas(("en la 36 " + trozo * LARGO_MAXIMO)[:LARGO_MAXIMO] + "z 37")
    assert time.perf_counter() - empieza < 1
