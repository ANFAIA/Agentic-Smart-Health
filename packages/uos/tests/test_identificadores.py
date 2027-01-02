"""§15.3, «Reading a 0.3 container»: los nombres 0.3 se leen, y solo en una 0.3.

La 0.4 renombra `histora_*` a `uos_*` sin cambiar ningun significado. Lo que estos tests
fijan es la frontera: la traduccion existe para los contenedores que ya se escribieron, va
atada a la version que declaran, se DICE cuando ocurre, y el escritor no la usa nunca.
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest
from uos import validate
from uos.identificadores import (
    LEGADO_0_3,
    canonico,
    nombres_legados,
    normaliza_perfil,
)
from uos.manifiesto import MEDIA_TYPE, UOS_VERSION

RAIZ = Path(__file__).resolve().parents[3]
BANCO = RAIZ / "fixtures" / f"uos-{UOS_VERSION}"


def _con_manifiesto(destino: Path, toca) -> Path:
    """`valid.uos` con el manifiesto tocado y sin cadena (la cadena hashea sus bytes)."""
    with zipfile.ZipFile(BANCO / "valid.uos") as z:
        entradas = [(i, z.read(i.filename)) for i in z.infolist()]
    with zipfile.ZipFile(destino, "w", zipfile.ZIP_STORED) as z:
        for info, crudo in entradas:
            if info.filename.startswith("provenance/"):
                continue
            if info.filename == "manifest.json":
                doc = json.loads(crudo)
                toca(doc)
                doc["provenance"] = {"chain": None, "prev_manifest_sha256": None}
                crudo = json.dumps(doc, indent=1, ensure_ascii=False).encode()
            z.writestr(info, crudo)
    return destino


def _a_nombres_03(doc: dict, version: str) -> None:
    """Lo que un escritor 0.3 habria puesto: las mismas extensiones con su nombre de entonces."""
    inverso = {v: k for k, v in LEGADO_0_3.items()}
    doc["uos_version"] = version
    doc["extensions"] = {
        inverso.get(k, k): {**e, "name": inverso.get(e["name"], e["name"]),
                            "schema_id": inverso.get(e.get("schema_id"), e.get("schema_id"))}
        for k, e in doc["extensions"].items()
    }
    doc["extensions_used"] = [inverso.get(k, k) for k in doc["extensions_used"]]


def test_la_traduccion_va_atada_a_la_0_3():
    assert canonico("histora_clinical", "0.3") == "uos_clinical"
    assert canonico("histora-twin/1.0", "0.3") == "uos-twin/1.0"
    assert canonico("histora_clinical", "0.4") == "histora_clinical", (
        "en una 0.4 un `histora_*` es la extension de otro, no un alias"
    )
    assert canonico("uos_clinical", "0.3") == "uos_clinical"
    assert canonico(None, "0.3") is None
    assert nombres_legados(["histora_clinical", "uos_x"], "0.4") == []


def test_la_tabla_es_cerrada_y_todo_lo_que_traduce_es_uos():
    """Cada nombre viejo es `histora`, cada nuevo `uos`, y no hay dos viejos para uno nuevo."""
    assert all(k.startswith("histora") for k in LEGADO_0_3)
    assert all(v.startswith("uos") for v in LEGADO_0_3.values())
    assert len(set(LEGADO_0_3.values())) == len(LEGADO_0_3)


def test_un_snapshot_persistido_antes_del_cambio_sale_con_el_perfil_nuevo():
    assert normaliza_perfil("histora-twin/1.0") == "uos-twin/1.0"
    assert normaliza_perfil("uos-twin-fitted/1.0") == "uos-twin-fitted/1.0"


def test_un_contenedor_0_3_con_sus_nombres_se_lee_y_se_DICE(tmp_path):
    caso = _con_manifiesto(tmp_path / "viejo.uos", lambda d: _a_nombres_03(d, "0.3"))
    with zipfile.ZipFile(caso) as z:
        usadas = json.loads(z.read("manifest.json"))["extensions_used"]
    assert any(n.startswith("histora_") for n in usadas), "el caso tiene que ejercitar algo"

    inf = validate(caso)

    assert inf.valid, inf.errors
    avisos = [w for w in inf.warnings if w.code == "UOS-W-004" and "0.3" in w]
    assert avisos, "la traduccion no puede ser callada"
    assert "histora_clinical -> uos_clinical" in avisos[0]


def test_en_una_0_4_los_nombres_viejos_no_se_traducen(tmp_path):
    caso = _con_manifiesto(tmp_path / "ajeno.uos", lambda d: _a_nombres_03(d, UOS_VERSION))

    inf = validate(caso)

    assert inf.valid, "una extension de un tercero bien declarada es legal"
    assert not [w for w in inf.warnings if "identificador(es) de la 0.3" in w]


@pytest.mark.parametrize("caso", sorted(BANCO.glob("*.uos")), ids=lambda p: p.name)
def test_el_escritor_no_emite_ningun_nombre_0_3(caso):
    """El banco sale del escritor real: si un nombre viejo se colara, estaria aqui."""
    crudo = caso.read_bytes()
    assert b"histora" not in crudo.lower()


def test_el_media_type_nombra_el_formato_y_no_a_una_empresa():
    assert MEDIA_TYPE == "application/vnd.uos+zip"


def test_el_escritor_normaliza_el_perfil_de_un_snapshot_anterior_a_la_0_4():
    """`perfil_campo` se persiste: un snapshot viejo no puede colar `histora-twin/1.0`."""
    from datetime import UTC, datetime

    from core_schemas import Modality, Provenance, TwinSnapshot
    from uos import UOSExportAgent

    viejo = TwinSnapshot(
        acquisition_id="acq-1", timestamp=datetime.now(UTC), gaussian_field_ref="sha256:0",
        provenance=Provenance(source_file="x", modality=Modality.MESH, agent="a@0"),
        perfil_campo="histora-twin/1.0",
    )
    d = UOSExportAgent(None)._descriptor_gs(
        viejo, papel="twin density field", medido=True, marco="frame.ios_master", nota="",
    )
    assert d["profile"] == "uos-twin/1.0"


def _stl_binario(triangulos: int = 4) -> bytes:
    import struct

    cuerpo = b"".join(
        struct.pack("<12fH", 0, 0, 1, i, 0, 0, i + 1, 0, 0, i, 1, 0, 0)
        for i in range(triangulos)
    )
    return b"\0" * 80 + struct.pack("<I", triangulos) + cuerpo


def _a_03_reescribiendo(origen: Path, destino: Path) -> Path:
    """Un `.uos` de este escritor, como lo habria escrito la 0.3: nombres viejos y sin cadena.

    Lo que se reescribe en `derived/` cambia de bytes, asi que su `sha256` y su tamano se
    vuelven a declarar: el caso tiene que fallar, si falla, por los nombres y no por un hash.
    """
    import hashlib

    from uos.procedencia import CHAIN, encadena

    inverso = {v: k for k, v in LEGADO_0_3.items()}
    with zipfile.ZipFile(origen) as z:
        entradas = [(i, z.read(i.filename)) for i in z.infolist()
                    if not i.filename.startswith("provenance/")]
    nuevos: dict[str, bytes] = {}
    for info, crudo in entradas:
        if info.filename.startswith("derived/") and info.filename.endswith(".json"):
            doc = json.loads(crudo)
            if isinstance(doc, dict) and doc.get("schema") in inverso:
                doc["schema"] = inverso[doc["schema"]]
                nuevos[info.filename] = json.dumps(doc, indent=1, ensure_ascii=False).encode()
    manifiesto = json.loads(dict((i.filename, c) for i, c in entradas)["manifest.json"])
    _a_nombres_03(manifiesto, "0.3")
    manifiesto["provenance"] = {"chain": CHAIN, "prev_manifest_sha256": None}
    for asset in manifiesto["assets"]:
        if asset["uri"] in nuevos:
            asset["sha256"] = hashlib.sha256(nuevos[asset["uri"]]).hexdigest()
            asset["bytes"] = len(nuevos[asset["uri"]])
    crudo_m = json.dumps(manifiesto, indent=1, ensure_ascii=False)
    nuevos["manifest.json"] = crudo_m.encode()
    # Primera version de su propia cadena, como la escribiria un emisor 0.3.
    cadena = encadena(case_id=manifiesto["case_id"], manifiesto_json=crudo_m, previo_sha256=None,
                      cadena_previa=None, generator=manifiesto["generator"],
                      assets=len(manifiesto["assets"]))
    with zipfile.ZipFile(destino, "w", zipfile.ZIP_STORED) as z:
        for info, crudo in entradas:
            z.writestr(info, nuevos.get(info.filename, crudo))
        z.writestr(CHAIN, cadena.model_dump_json())
    return destino


def test_una_inferencia_sin_fuente_en_una_0_3_sigue_siendo_aviso_y_se_puede_quitar(tmp_path):
    """Los dos sitios que COMPARAN el nombre: el check 17f y `remove_inference`.

    Sin la traduccion, el sidecar `histora-clinical-inference/1.0` con fuente no resuelta
    pasaba de aviso a ERROR, y un contenedor 0.3 valido salia invalido; y la extension de
    inferencia sobrevivia en el sucesor sin la inferencia que declaraba.
    """
    from datetime import UTC, datetime

    from core_schemas import (
        ClinicalAttributes,
        Derivation,
        Modality,
        Provenance,
        RegionalObservation,
        TwinSnapshot,
    )
    from uos import UOSExportAgent, read_manifest, remove_inference

    malla = tmp_path / "scan.stl"
    malla.write_bytes(_stl_binario())
    obs = RegionalObservation(
        region_id="26", attributes=ClinicalAttributes(ph=6.2), timestamp=datetime.now(UTC),
        provenance=Provenance(source_file="informe.txt", modality=Modality.REPORT,
                              agent="test@1", derivation=Derivation.INFERRED, model="test:uno"),
    )
    snapshot = TwinSnapshot(
        acquisition_id="sintetico", timestamp=datetime.now(UTC), gaussian_field_ref="sha256:0",
        provenance=Provenance(source_file="test", modality=Modality.MESH, agent="test@1"),
        regional=[obs],
    )
    salida = UOSExportAgent(None).export(snapshot, tmp_path / "caso", pseudonimo="P-1",
                                         malla=malla)
    assert salida.ok, salida.detail
    viejo = _a_03_reescribiendo(salida.path, tmp_path / "viejo.uos")
    with zipfile.ZipFile(viejo) as z:
        assert "histora_clinical_inference" in json.loads(z.read("manifest.json"))["extensions"]

    inf = validate(viejo)

    assert inf.valid, inf.errors
    assert any(w.code == "UOS-W-017f" for w in inf.warnings)
    assert any("histora_clinical_inference -> uos_clinical_inference" in w
               for w in inf.warnings)

    sucesor = remove_inference(viejo, tmp_path / "sin-inferencia.uos")
    m = read_manifest(sucesor)
    assert m.uos_version == "0.3", "un sucesor conserva la version que declara"
    assert "histora_clinical_inference" not in m.extensions
