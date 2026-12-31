"""El banco de conformidad hace lo que su índice dice (G-4).

⚠️ **Un banco que nadie comprueba es peor que no tenerlo.** Existe para que un segundo
implementador contraste su lector contra algo que no sea su propia salida; si un caso
dejara de producir el error que anuncia, ese implementador concluiría que su lector está
mal cuando el equivocado es el banco. Así que el banco se genera y se verifica aquí, con
nuestro propio validador, en cada ejecución de la suite.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

# Fixtures de módulo que se calculan una vez y comparten varios tests: en el CI sus
# consumidores van al mismo trozo para no recalcularlos en cada uno (`conftest.py` raíz).
CI_MISMO_TROZO = ("banco",)

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "scripts"))


@pytest.fixture(scope="module")
def banco(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, list[dict]]:
    """El banco regenerado y su índice, una vez por módulo.

    Tres tests llamaban a `genera` con un directorio vacío cada uno (ingesta sintética,
    exportación y los casos rotos). Compartirlo es seguro porque después de `genera` nadie
    escribe en el banco: los tests solo leen `expected.json`, validan (el validador no
    escribe) y abren `valid.uos` para leer, y el índice solo se recorre."""
    from genera_fixture import genera

    destino = tmp_path_factory.mktemp("conformidad") / "banco"
    return destino, genera(destino)


def test_cada_caso_del_banco_produce_lo_que_anuncia(banco) -> None:
    """Y cada uno falla por SU motivo, no por otro que arrastre.

    Los casos que parchean el manifiesto sueltan la cadena de procedencia a propósito: el
    §8 encadena el `sha256` de los bytes del manifiesto, así que tocarlo la invalida
    también. Un caso que quiere probar una regla y falla por dos no prueba ninguna — quien
    corra el banco no sabría cuál de las dos rechazó su lector.
    """
    from uos import validate

    destino, indice = banco
    assert len(indice) >= 13, "el banco tiene que cubrir algo más que el caso feliz"
    # Y en particular los tres desenlaces del check 7, que exigen un contenedor que
    # CUSTODIE la serie — algo que nuestro escritor no emite y un validador debe aceptar.
    por_corte = [c for c in indice if c["file"].startswith("series-slice-")]
    assert len(por_corte) == 4, "faltan casos de la verificación corte a corte"
    # Una limpieza con manifiesto sin actualizar falla por integridad; no implica
    # que sea otro paciente o que el contenido clinico haya cambiado.
    assert any(c["file"] == "series-slice-deidentified.uos" and c["expects"] == "error"
               for c in indice)

    esperado = json.loads((destino / "expected.json").read_text(encoding="utf-8"))
    assert [c["file"] for c in esperado["cases"]] == [c["file"] for c in indice]

    for caso in indice:
        inf = validate(destino / caso["file"])
        if caso["expects"] == "error":
            assert not inf.valid, f"{caso['file']} tendría que fallar y pasa"
        else:
            assert inf.valid, f"{caso['file']}: {inf.errors}"
        _dice_lo_que_anuncia(caso, inf)


def _dice_lo_que_anuncia(caso: dict, inf) -> None:
    """El hallazgo por el que existe el caso está, y el contenedor válido no lo da.

    `provisional-registration.uos` estuvo meses anunciando un registro sin revisar que no
    llevaba: era una copia de `valid.uos` y aquí solo se miraba si validaba.
    """
    codigos = {h.code for h in (*inf.errors, *inf.warnings)}
    assert ("code" in caso) == (caso["expects"] != "valid"), caso["file"]
    assert caso.get("code") is None or caso["code"] in codigos, (caso["file"], codigos)
    assert inf.distributable is caso.get("distributable", inf.distributable), (
        caso["file"], inf.not_distributable_because)


def test_un_contenedor_comprimido_se_rechaza_sin_leerlo(monkeypatch: pytest.MonkeyPatch) -> None:
    """Uno hecho a mala fe cabe en un correo y llena la memoria al descomprimirse."""
    import zipfile

    from uos import validate

    def lee(*_: object, **__: object) -> bytes:
        raise AssertionError("ha leído una entrada")

    monkeypatch.setattr(zipfile.ZipFile, "read", lee)
    informe = validate(RAIZ / "fixtures" / "uos-0.4" / "compressed.uos")
    assert [e.code for e in informe.errors] == ["UOS-E-002"]


def test_el_informe_VALIDA_contra_su_esquema_publicado(banco) -> None:
    """La §13.3 dice que el informe «is validated against it by the reference
    implementation on every case of the conformance fixture». No era verdad.

    ⚠️ El esquema publicado exigía `const: "0.2"` mientras `Report.as_dict()` emitía
    `"0.3"`, así que **ningún** informe que produjéramos validaba contra el esquema que
    publicamos — y nadie lo notaba porque el único `jsonschema.validate` de la suite
    comprueba el manifiesto. Un formato cuyo artefacto publicado rechaza la salida de su
    propia implementación de referencia le dice a un implementador ajeno que el
    equivocado es él.

    La versión va atada (`validador.REPORTE_VERSION`), y esto es lo que obliga a que el
    fichero de `schemas/` la siga.
    """
    import jsonschema
    from uos import validate

    esquema = json.loads(
        (RAIZ / "schemas" / "uos-validation-report-0.4.schema.json").read_text(encoding="utf-8")
    )
    destino, indice = banco
    for caso in indice:
        informe = validate(destino / caso["file"]).as_dict()
        jsonschema.validate(informe, esquema)


def test_el_caso_valido_del_banco_no_lleva_dato_de_paciente(banco) -> None:
    """La condición para que el banco se pueda publicar (B-3).

    Un banco hecho con un caso real sería útil una vez y no se podría distribuir, que es lo
    contrario de para lo que existe. El seudónimo declarado es el del generador, no uno
    derivado de ningún paciente.
    """
    import zipfile

    destino, _ = banco
    m = json.loads(zipfile.ZipFile(destino / "valid.uos").read("manifest.json"))

    assert m["subject"]["pseudonym"] == "FIXTURE-0001"
    assert m["subject"].get("fhir_patient") is None


def test_el_banco_publicado_cuadra_con_sus_expectativas() -> None:
    """Los binarios distribuidos deben concordar tambien, no solo los regenerados."""
    from uos import validate

    banco = RAIZ / "fixtures" / "uos-0.4"
    indice = json.loads((banco / "expected.json").read_text(encoding="utf-8"))
    for caso in indice["cases"]:
        informe = validate(banco / caso["file"])
        assert informe.valid == (caso["expects"] != "error"), caso["file"]
        _dice_lo_que_anuncia(caso, informe)
        if caso["file"] == "series-slice-deidentified.uos":
            assert any(e.code == "UOS-E-007" for e in informe.errors)
