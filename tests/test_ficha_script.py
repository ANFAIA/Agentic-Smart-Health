"""`scripts/ficha.py`: la plantilla pregunta lo justo y `falta` sale distinto de cero si bloquea."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "scripts"))

import ficha  # noqa: E402
from uos.ficha import read_record  # noqa: E402
from uos.ficha.catalogo import CATALOG, RULES  # noqa: E402
from uos.manifiesto import PurposeOfUse  # noqa: E402

LABORATORIO = PurposeOfUse.FABRICACION
TRABAJOS = list(CATALOG["work_type"].options)


def corre(monkeypatch: pytest.MonkeyPatch, *argumentos: str) -> int:
    monkeypatch.setattr(sys, "argv", ["ficha.py", *argumentos])
    return ficha.main()


def campos(doc: dict[str, Any]) -> set[str]:
    return {e["field"] for e in doc["entries"]}


@pytest.mark.parametrize(("destino", "trabajo"), [
    *((d, None) for d in PurposeOfUse), *((LABORATORIO, t) for t in TRABAJOS)])
def test_la_plantilla_en_blanco_se_lee_y_no_dice_nada(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, destino: PurposeOfUse,
        trabajo: str | None) -> None:
    ruta = tmp_path / "ficha.json"
    extra = ("--trabajo", trabajo) if trabajo else ()
    assert corre(monkeypatch, "plantilla", "--destino", destino, "--salida", str(ruta), *extra) == 0
    leida = read_record(ruta)
    assert [(e.field, e.value) for e in leida.entries] == (
        [("work_type", trabajo)] if trabajo else [])
    assert leida.purpose == destino
    doc = json.loads(ruta.read_text(encoding="utf-8"))
    # Está todo lo que alguna regla puede pedir para ese destino y ese trabajo.
    piden = {n for r in RULES if destino in r.purposes for f in r.fields for n in f.split("|")
             if CATALOG[n].type not in ("attribute", "manifest")
             and all(ficha._vale(c, trabajo) is not False for c in r.when)}
    assert piden <= campos(doc)
    assert all(e["_pregunta"] and e["_por_que"] for e in doc["entries"])


def test_la_plantilla_de_una_corona_solo_pregunta_lo_de_una_corona() -> None:
    corona = campos(ficha.plantilla(LABORATORIO, "crown"))
    assert {"shade", "finish_line", "metal_ceramic_margin", "signed_prescription"} <= corona
    assert not corona & {"bridge_role", "pontic_form", "implant_platform", "splint_arch",
                         "repair_request", "visit_reason"}
    assert "bridge_role" in campos(ficha.plantilla(LABORATORIO, "bridge"))
    [borde] = [e for e in ficha.plantilla(LABORATORIO, "crown")["entries"]
               if e["field"] == "metal_ceramic_margin"]
    assert "solo cuando Material del trabajo: metal-cerámica" in borde["_por_que"][0]


def test_la_plantilla_no_pisa_una_ficha_rellena(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ruta = tmp_path / "ficha.json"
    ruta.write_text("rellena", encoding="utf-8")
    with pytest.raises(SystemExit):
        corre(monkeypatch, "plantilla", "--destino", "treatment", "--salida", str(ruta))
    assert ruta.read_text(encoding="utf-8") == "rellena"


def test_la_fecha_de_la_plantilla_es_una_fecha(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Escrita como en España llenaba la plantilla de fechas que luego nadie podía leer."""
    ruta = tmp_path / "ficha.json"
    orden = ("plantilla", "--destino", "treatment", "--salida", str(ruta), "--fecha")
    with pytest.raises(SystemExit) as salida:
        corre(monkeypatch, *orden, "31/12/2026")
    assert salida.value.code == 2 and not ruta.exists()
    assert corre(monkeypatch, *orden, "2026-12-31") == 0
    doc = json.loads(ruta.read_text(encoding="utf-8"))
    assert {e["observed"] for e in doc["entries"]} == {"2026-12-31"}


def test_falta_dice_que_bloquea_con_su_fuente_y_sale_con_uno(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]) -> None:
    ruta = tmp_path / "ficha.json"
    corre(monkeypatch, "plantilla", "--destino", "lab_manufacturing", "--trabajo", "crown",
          "--salida", str(ruta))
    capsys.readouterr()
    assert corre(monkeypatch, "falta", str(ruta)) == 1
    dicho = capsys.readouterr().out
    bloquea, avisa = dicho.split("AVISA")
    assert "La prescripción firmada va aparte (`signed_prescription`)" in bloquea
    assert "Real Decreto 1594/1994, art. 1 (ley, España): https://www.boe.es/" in bloquea
    assert "Fecha de entrega (`delivery_date`)" in avisa


def test_falta_sale_con_cero_si_nada_bloquea(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]) -> None:
    """Un caso urgente sale, con todos los avisos puestos."""
    ruta = tmp_path / "ficha.json"
    ruta.write_text(json.dumps({"schema": "uos-record/1.0", "purpose": "treatment", "entries": [
        {"field": "priority", "value": "urgent", "observed": "2026-12-28", "author": "dentist"},
    ]}), encoding="utf-8")
    assert corre(monkeypatch, "falta", str(ruta)) == 0
    dicho = capsys.readouterr().out
    assert "BLOQUEA" not in dicho and "Alergia" in dicho
    # Y para otro destino, lo que pida ese.
    assert corre(monkeypatch, "falta", str(ruta), "--destino", "lab_manufacturing") == 1


def test_falta_en_una_ficha_que_no_encaja_sale_con_dos(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]) -> None:
    ruta = tmp_path / "ficha.json"
    ruta.write_text(json.dumps({"schema": "uos-record/1.0", "purpose": "treatment", "entries": [
        {"field": "mobility", "value": "2", "target": {"tooth": "16"}}]}), encoding="utf-8")
    assert corre(monkeypatch, "falta", str(ruta)) == 2
    assert "sin su escala" in capsys.readouterr().err


@pytest.mark.parametrize("doc", [
    [], {"schema": "uos-record/1.0", "entries": None},
    {"schema": "uos-record/1.0", "entries": ["16"]},
    # ⚠️ Salía con 1, que es lo mismo que «algo bloquea».
    {"schema": "uos-record/1.0", "purpose": "treatment", "entries": [
        {"field": "birth_year", "value": 1980.0}]},
])
def test_lo_que_no_se_puede_leer_no_se_confunde_con_que_falte_algo(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, doc: Any) -> None:
    ruta = tmp_path / "ficha.json"
    ruta.write_text(json.dumps(doc), encoding="utf-8")
    assert corre(monkeypatch, "falta", str(ruta)) == 2


def test_falta_en_un_uos(monkeypatch: pytest.MonkeyPatch,
                         capsys: pytest.CaptureFixture[str]) -> None:
    """Los tres casos del banco: completo, con huecos y sin ficha."""
    banco = RAIZ / "fixtures" / "uos-0.4"
    assert corre(monkeypatch, "falta", str(banco / "record-complete.uos")) == 0
    assert "No falta nada" in capsys.readouterr().out
    assert corre(monkeypatch, "falta", str(banco / "record-with-gaps.uos")) == 1
    assert "BLOQUEA" in capsys.readouterr().out
    # Sin ficha falta todo, y lo que ya dice el contenedor no se queda sin comprobar.
    assert corre(monkeypatch, "falta", str(banco / "valid.uos"), "--destino", "research") == 1
    dicho = capsys.readouterr().out
    assert "Permiso del paciente" in dicho and "SIN COMPROBAR" not in dicho
