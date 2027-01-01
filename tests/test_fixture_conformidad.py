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
PUBLICADO = RAIZ / "fixtures" / "uos-0.4"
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
    informe = validate(PUBLICADO / "compressed.uos")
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

    indice = json.loads((PUBLICADO / "expected.json").read_text(encoding="utf-8"))
    for caso in indice["cases"]:
        informe = validate(PUBLICADO / caso["file"])
        assert informe.valid == (caso["expects"] != "error"), caso["file"]
        _dice_lo_que_anuncia(caso, informe)
        if caso["file"] == "series-slice-deidentified.uos":
            assert any(e.code == "UOS-E-007" for e in informe.errors)


@pytest.mark.parametrize("cual", ["generado", "publicado"])
def test_las_gaussianas_del_banco_dan_lo_que_el_indice_dice(banco, tmp_path, cual) -> None:
    """`readings` es lo que tiene que sacar un lector ajeno. Aqui se saca siguiendo solo lo que
    dicen los ficheros de dentro: el manifiesto, los descriptores y los codigos de diente."""
    import zipfile

    import numpy as np
    from export_agents.field import lee_ply
    from gaussian_engine.tono_foto import rgb_de_lab
    from malla_mejorada import lee_apariencia_glb
    from uos.escena import C0
    from verifica_contenedor import verifica

    carpeta = {"generado": banco[0], "publicado": PUBLICADO}[cual]
    indice = json.loads((carpeta / "expected.json").read_text(encoding="utf-8"))
    caso = next(c for c in indice["cases"] if "readings" in c)
    punto, gris, color = (lectura["is"] for lectura in caso["readings"])
    ruta = carpeta / caso["file"]
    assert ruta.stat().st_size < 1_000_000
    assert verifica(ruta) == []

    with zipfile.ZipFile(ruta) as z:
        def doc(uri: str) -> dict:
            return json.loads(z.read(uri))

        def capa(uri: str) -> tuple[dict, dict]:
            (tmp_path / "capa.ply").write_bytes(z.read(uri))
            return lee_ply(tmp_path / "capa.ply"), doc(uri.replace(".ply", ".gs.json"))

        manifiesto = doc("manifest.json")
        medido, como_medido = capa("scene/field.ply")
        ajustado, como_ajustado = capa("derived/field_fit.ply")
        ap = doc("derived/appearance.meta.json")
        apariencia = lee_apariencia_glb(z.read("derived/appearance.glb"), ap)
        codigos = np.frombuffer(z.read("derived/seg_gaussians.appearance.bin"), "<i2")
        (uri,) = [a["uri"] for a in manifiesto["assets"]
                  if a["id"].startswith("asset.clinical_inferred_")]
        dientes = doc(uri)["teeth"]

    def centros(c: dict) -> np.ndarray:
        return np.stack([c[k] for k in "xyz"], axis=1).astype(float)

    def suma(c: dict) -> np.ndarray:
        """Lo que dan juntas las gaussianas de `c` en el centro de cada voxel."""
        d = np.linalg.norm(centros(medido)[:, None] - centros(c)[None], axis=2)
        return np.exp(-0.5 * (d / c["scale_0"]) ** 2) @ c["density"]

    # El registro lleva el campo al escaneo.
    (registro,) = [r for r in manifiesto["registrations"]
                   if r["source_frame"] == como_medido["frame"]]
    matriz = np.array(registro["transform_4x4_row_major"]).reshape(4, 4)
    en_el_escaneo = centros(medido) @ matriz[:3, :3].T + matriz[:3, 3]
    n = int(np.linalg.norm(en_el_escaneo - punto, axis=1).argmin())
    assert np.allclose(en_el_escaneo[n], punto, atol=1e-3)

    # La densidad medida es una muestra; la ajustada, una suma. Al reves no dan lo mismo.
    assert (como_medido["density"]["reading"], como_ajustado["density"]["reading"]) == (
        "sample", "sum")
    bajo, alto = como_medido["density"]["grey_range"]
    assert como_ajustado["density"]["grey_range"] == [bajo, alto]
    assert bajo + medido["density"][n] * (alto - bajo) == pytest.approx(gris, abs=0.1)
    assert np.allclose(suma(ajustado), medido["density"], atol=1e-5)
    assert suma(medido)[n] > 1.9 * medido["density"][n]
    assert ajustado["density"][n] < 0.6 * medido["density"][n]

    # El color declarado de cada diente es el de sus gaussianas, deshecho `color_gain`.
    rgb = 0.5 + C0 * np.stack([apariencia[f"f_dc_{i}"] for i in range(3)], axis=1)
    assert ap["color_gain"] > 1.3
    assert np.allclose(rgb[codigos == 11], color, atol=1e-3)
    assert {int(d["fdi"]) for d in dientes} == set(codigos.tolist()) - {0}
    for d in dientes:
        declarado = rgb_de_lab(np.array(d["color"]["value"]["middle"])) / 255
        assert np.allclose(rgb[codigos == int(d["fdi"])], declarado, atol=1e-3), d["fdi"]
