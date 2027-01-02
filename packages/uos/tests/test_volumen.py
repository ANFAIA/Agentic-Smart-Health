"""UOS-Vol: la serie DICOM viaja ENTERA y sin tocar, con su sidecar (§6).

⚠️ **El exportador ya NO puede emitir una serie dentro, y estos tests siguen aquí a
propósito.** Ningún original adquirido viaja en nuestro `.uos` —sólo su dirección de
contenido—, así que la bandera que lo permitía se ha eliminado. Pero el VALIDADOR sí tiene
que saber verificar una serie que viaje: un validador corre sobre ficheros que escribió
otro, y el §6 admite que una serie viaje aunque nosotros no la emitamos así.

Por eso los tests que necesitan la serie dentro **construyen el contenedor ellos mismos**
con `write_uos`, en vez de pedirle al exportador que produzca algo que el producto no
produce. Los demás usan el exportador tal cual: un volumen referenciado sigue siendo un
asset declarado, con su frame, su sidecar, su registro y su nivel de conformidad.

Lo que se prueba no es que quepa en el ZIP, sino que **siga siendo la misma serie**: cada
corte byte-idéntico y verificable por separado, y el manifiesto declarando exactamente los
que hay. Un contenedor que dice llevar un CBCT y lleva 396 de 397 cortes es peor que uno
que no lo lleva, porque el hueco no se ve.
"""

from __future__ import annotations

import json
import zipfile
from datetime import UTC, date, datetime
from pathlib import Path

import pytest
from core_schemas import (
    ClinicalAttributes,
    Modality,
    Provenance,
    RegionalObservation,
    RigidTransform,
    TwinSnapshot,
)
from ingestion_agents import synthetic
from uos import UOSExportAgent, read_manifest, validate
from uos.contenedor import asset_de_directorio
from uos.manifiesto import AssetKind, Deidentification, digesto_de_partes
from uos.validador import Conformance
from uos.volumen import (
    SIDECAR,
    describe_series,
    fecha_del_estudio,
    marco_de_referencia,
)


@pytest.fixture(scope="module")
def serie(tmp_path_factory) -> Path:
    """Una serie DICOM pequeña pero de verdad: cabeceras completas y píxeles.

    ⚠️ Se **anonimiza** después de generarla, porque `write_dicom_series` escribe
    `PatientName = "SINTETICO^CASO"` y UOS-Vol rechaza —correctamente— una serie con el
    nombre poblado. La fixture representa lo que el nivel admite: un export ya anonimizado,
    con el identificador opaco que sobrevive a la seudonimización. Que el control saltara
    sobre esta fixture al escribirla es la razón de que exista `TAGS_IDENTIFICABLES`.
    """
    import pydicom

    raiz = tmp_path_factory.mktemp("cbct")
    volumen, sp = synthetic.build_volume(synthetic.upper_arch_codes(), spacing=3.0)
    cruda = synthetic.write_dicom_series(raiz / "ct", volumen, sp, patient_id="SYNTH-1")
    for f in sorted(cruda.glob("*.dcm")):
        ds = pydicom.dcmread(str(f))
        ds.PatientName = "Anonymized"
        ds.save_as(f)
    return cruda


@pytest.fixture
def malla(tmp_path) -> Path:
    p = tmp_path / "scan.stl"
    p.write_bytes(_stl_binario())
    return p


def _snapshot(con_registro: bool = True) -> TwinSnapshot:
    """Con transformada por defecto: sin ella el frame del CBCT no conecta con el canónico
    y el volumen NO puede viajar — que es lo que prueba su propio test."""
    t = RigidTransform(rotation=(1.0, 0.0, 0.0, 0.0), translation=(1.0, 2.0, 3.0))
    return TwinSnapshot(
        acquisition_id="acq-1", timestamp=datetime.now(UTC),
        gaussian_field_ref="sha256:0",
        provenance=Provenance(source_file="x", modality=Modality.CBCT, agent="a@0",
                              transform=t if con_registro else None),
    )


# --- el sidecar se LEE del DICOM que viaja ----------------------------------- #
def test_el_sidecar_describe_la_serie_sin_abrir_un_solo_pixel(serie):
    """Un visor web no debería necesitar un parser DICOM completo para saber qué le llega."""
    sidecar, avisos = describe_series(serie, frame="frame.ct_001")

    n = len(list(serie.glob("*.dcm")))
    assert sidecar["dimensions"][2] == n
    assert sidecar["frame"] == "frame.ct_001"
    assert all(s > 0 for s in sidecar["spacing_mm"])
    assert sidecar["modality"] == "CT"
    assert sidecar["origin_mm"] is not None
    assert "registrations" in sidecar["note"]
    assert isinstance(avisos, list)


def test_el_orden_de_los_bytes_es_el_de_la_sintaxis_de_transferencia():
    """Salía siempre `le`, también en una serie big endian."""
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.uid import ExplicitVRBigEndian, ExplicitVRLittleEndian
    from uos.volumen import _codificacion

    for sintaxis, orden in ((ExplicitVRLittleEndian, "le"), (ExplicitVRBigEndian, "be")):
        ds = Dataset()
        ds.BitsAllocated, ds.PixelRepresentation = 16, 0
        ds.file_meta = FileMetaDataset()
        ds.file_meta.TransferSyntaxUID = sintaxis
        assert _codificacion(ds) == f"uint16-{orden}"


def _declara_extremos(ds, bajo: int, alto: int) -> None:
    vr = "SS" if ds.PixelRepresentation else "US"
    ds.add_new("SmallestImagePixelValue", vr, bajo)
    ds.add_new("LargestImagePixelValue", vr, alto)


def test_el_rango_de_grises_es_el_de_TODA_la_serie(serie, tmp_path):
    """`Smallest/LargestImagePixelValue` son de una imagen. Con los del primer corte, el sidecar
    daba por rango de la serie el de un corte de aire."""
    import numpy as np
    import pydicom
    from uos.contenedor import partes_y_rango

    copia = tmp_path / "con-extremos"
    copia.mkdir()
    minimos, maximos = [], []
    for f in sorted(serie.glob("*.dcm")):
        ds = pydicom.dcmread(str(f))
        px = ds.pixel_array
        _declara_extremos(ds, int(px.min()), int(px.max()))
        minimos.append(int(px.min()))
        maximos.append(int(px.max()))
        pendiente, corte = float(ds.RescaleSlope), float(ds.RescaleIntercept)
        ds.save_as(copia / f.name)
    assert len(set(maximos)) > 1  # si no, el primer corte valdría por todos
    esperado = [min(minimos) * pendiente + corte, max(maximos) * pendiente + corte]

    solo, avisos = describe_series(copia, frame="frame.ct_001")
    np.testing.assert_allclose(solo["value_range"], esperado)
    assert not any("value_range" in a for a in avisos)
    # Y con el que ya midió quien calcula los hashes, lo mismo.
    con_partes, _ = describe_series(
        copia, frame="frame.ct_001", rango=partes_y_rango(copia)[1])
    np.testing.assert_allclose(con_partes["value_range"], esperado)


def test_el_rango_de_grises_usa_el_rescale_de_CADA_corte(serie, tmp_path):
    """Con el del corte más bajo para todos, un rango de −1000 a 200 salía de −1000 a −700."""
    import numpy as np
    import pydicom
    from uos.contenedor import partes_y_rango

    copia = tmp_path / "cada-uno-el-suyo"
    copia.mkdir()
    grises = []
    for i, f in enumerate(sorted(serie.glob("*.dcm"))[:4]):
        ds = pydicom.dcmread(str(f))
        ds.RescaleSlope, ds.RescaleIntercept = (1, -2)[i % 2], 100 * i - 1000
        px = ds.pixel_array.astype(float) * float(ds.RescaleSlope) + float(ds.RescaleIntercept)
        grises += [px.min(), px.max()]
        ds.save_as(copia / f.name)

    solo, _ = describe_series(copia, frame="frame.ct_001")
    con_partes, _ = describe_series(copia, frame="frame.ct_001", rango=partes_y_rango(copia)[1])
    for sidecar in (solo, con_partes):
        np.testing.assert_allclose(sidecar["value_range"], [min(grises), max(grises)])


def test_sin_pixeles_legibles_el_rango_queda_nulo_y_se_dice(serie, tmp_path):
    import pydicom

    copia = tmp_path / "sin-pixeles"
    copia.mkdir()
    for f in sorted(serie.glob("*.dcm"))[:3]:
        ds = pydicom.dcmread(str(f))
        _declara_extremos(ds, 0, 100)
        del ds.PixelData
        ds.save_as(copia / f.name)

    sidecar, avisos = describe_series(copia, frame="frame.ct_001")

    assert sidecar["value_range"] is None
    assert any("value_range" in a for a in avisos)


def test_la_fecha_del_estudio_se_LEE_y_la_del_escaneo_no_se_inventa(serie, malla, tmp_path):
    """Los dos salían tomados el día en que se exportaba el caso."""
    import shutil

    import pydicom

    serie = Path(shutil.copytree(serie, tmp_path / "serie"))

    def pon(fecha: str, cambiada: str = "UNMODIFIED") -> None:
        for f in serie.glob("*.dcm"):
            ds = pydicom.dcmread(str(f))
            ds.StudyDate, ds.LongitudinalTemporalInformationModified = fecha, cambiada
            ds.save_as(f)

    # La del 2000 es la que pone DicomCleaner, y la última la ha movido alguien que lo dice.
    for falsa in (("",), ("19000101",), ("29990101",), ("20000101",), ("20180722", "MODIFIED")):
        pon(*falsa)
        assert fecha_del_estudio(serie) is None
    pon("20250304")
    assert fecha_del_estudio(serie) == date(2025, 3, 4)

    hace_mucho = _snapshot().model_copy(update={"timestamp": datetime(2025, 3, 4, tzinfo=UTC)})
    salida = UOSExportAgent(None).export(
        hace_mucho, tmp_path / "caso", malla=malla, cbct=serie, pseudonimo="P-1")
    assert salida.ok, salida.detail
    with zipfile.ZipFile(salida.path) as z:
        m = json.loads(z.read("manifest.json"))
    tomado = {x["id"]: x["acquisition"]["time"] for x in m["assets"] if "acquisition" in x}
    assert tomado["asset.ct_001"].startswith("2025-03-04") and tomado["asset.ios"] is None
    assert m["visits"][0]["date"] == "2025-03-04"
    # El perfil que declara quita las fechas. Si van exactas, tiene que decirlo.
    assert "RetainLongitudinalTemporalInformationFullDates" in m["deidentification"]["options"]
    # El registro se ha calculado hoy, no el día de la visita.
    assert not m["registrations"][0]["computed"].startswith("2025")


def test_la_orientacion_se_LEE_y_suponerla_se_dice_DENTRO_del_caso(serie, malla, tmp_path):
    """Un volumen al que se le supone la orientación se renderiza igual de bien y espejado. Sin
    informe lo decía la consola, y quien recibía el caso leía que venía de las cabeceras."""
    import json

    import pydicom

    copia = tmp_path / "sin-iop"
    copia.mkdir()
    for f in sorted(serie.glob("*.dcm")):
        ds = pydicom.dcmread(str(f))
        del ds.ImageOrientationPatient
        ds.save_as(copia / f.name)

    for cbct, supuesta in ((serie, False), (copia, True)):
        salida = UOSExportAgent(None).export(
            _snapshot(), tmp_path / f"caso-{supuesta}", pseudonimo="P-1", malla=malla, cbct=cbct)
        assert salida.ok, salida.detail
        with zipfile.ZipFile(salida.path) as z:
            sidecar = json.loads(z.read(SIDECAR.format(id="ct_001")))
            # Sin nada que revisar y sin informe, ese fichero no va.
            hay = "clinical/observations.json" in z.namelist()
            motivos = json.loads(z.read("clinical/observations.json"))["review"]["reasons"] if (
                hay) else []
            m = json.loads(z.read("manifest.json"))
        assert hay == supuesta == any("SUPOSICION" in m for m in motivos)
        assert ("ASSUMED" in sidecar["note"]) == supuesta
        # Los motivos salen de mirar los originales, y no de «fuentes sin resolver».
        assert [a["derived_from"] for a in m["assets"] if a["id"] == "asset.clinical"] == [
            ["asset.ct_001", "asset.ios"]] * supuesta
        informe = validate(salida.path)
        assert informe.valid
        assert not [w for w in informe.warnings if "unresolved sources" in w]


def test_el_sidecar_NO_duplica_la_transformada_al_canonico(serie):
    """Dos sitios donde vive la misma transformada acaban siendo dos transformadas."""
    sidecar, _ = describe_series(serie, frame="frame.ct_001")

    assert "transform" not in sidecar
    assert "transform_4x4_row_major" not in sidecar


# --- el digesto de un directorio --------------------------------------------- #
def test_el_digesto_de_la_serie_no_depende_del_orden_de_lectura(serie):
    a = asset_de_directorio(serie, "volume/ct_001/", id_="asset.ct_001",
                            kind=AssetKind.VOLUME, visit="v1", frame="frame.ct_001",
                            media_type="application/dicom")

    assert a.sha256 == digesto_de_partes(list(reversed(a.parts)))
    assert a.bytes == sum(p.bytes for p in a.parts)
    assert len(a.parts) == len(list(serie.glob("*.dcm")))


def test_renombrar_un_corte_NO_cambia_la_identidad_de_la_serie(serie, tmp_path):
    """D-3: el digesto identifica la SERIE CLÍNICA, no una serialización suya.

    ⚠️ **Antes iba sobre el nombre y el hash del fichero, y los dos cambian al
    de-identificar.** Reescribir cabeceras —el paso que da todo flujo clínico, y que B-3
    además exige— cambiaba el hash de cada corte y con él el digesto, así que la
    trazabilidad que el §3.4.2 promete se rompía justo en el paso más común.

    Ahora va sobre el `SOPInstanceUID` y el hash de `PixelData`: lo que DICOM define como
    identidad y lo que la de-identificación no toca. Renombrar deja de mover el digesto —
    lo cual es correcto: es la misma serie— y el nombre sigue viajando en `parts[]` como
    dato de ordenación, donde la verificación byte a byte lo sigue viendo.
    """
    original = asset_de_directorio(serie, "volume/ct_001/", id_="asset.ct_001",
                                   kind=AssetKind.VOLUME, visit="v1", frame="frame.ct_001",
                                   media_type="application/dicom")
    copia = tmp_path / "renombrada"
    copia.mkdir()
    for i, f in enumerate(sorted(serie.glob("*.dcm"))):
        (copia / f"otro_{i:04d}.dcm").write_bytes(f.read_bytes())
    renombrada = asset_de_directorio(copia, "volume/ct_001/", id_="asset.ct_001",
                                     kind=AssetKind.VOLUME, visit="v1", frame="frame.ct_001",
                                     media_type="application/dicom")

    assert renombrada.bytes == original.bytes
    assert renombrada.sha256 == original.sha256, (
        "renombrar cambio la identidad de la serie, y es la misma serie"
    )
    # Pero el nombre NO se pierde: sigue en `parts[]`, que es donde vive el orden.
    assert [p.name for p in renombrada.parts] != [p.name for p in original.parts]
    # Y la identidad es la que DICOM define, no una invencion nuestra.
    assert all(p.sop_instance_uid and p.pixel_data_sha256 for p in original.parts)


def _uos_con_la_serie_dentro(destino: Path, serie: Path) -> Path:
    """Un contenedor que SÍ lleva la serie corte a corte. Lo escribe el test.

    ⚠️ No lo produce `UOSExportAgent` porque el exportador ya no sabe hacerlo, y esa es la
    decisión correcta: nuestro producto no custodia originales. Lo que se prueba aquí no es
    el exportador sino `_valida_serie`, y un validador tiene que funcionar sobre lo que
    escribió otro emisor —incluido uno que sí decida llevar el DICOM dentro—.
    """
    import json

    from uos.contenedor import write_uos
    from uos.manifiesto import Frame, Manifest, PHIState, Registration, Subject, Visit

    sidecar_uri = SIDECAR.format(id="ct_001")
    sidecar, _ = describe_series(serie, frame="frame.ct_001")
    volumen = asset_de_directorio(
        serie, "volume/ct_001/", id_="asset.ct_001", kind=AssetKind.VOLUME, visit="v1",
        frame="frame.ct_001", media_type="application/dicom", sidecar_uri=sidecar_uri,
    )
    m = Manifest(
        case_id="urn:uuid:0", generator={"name": "test", "version": "0"},
        phi_state=PHIState.PSEUDONYMIZED, subject=Subject(pseudonym="P-1"),
        # B-3: fuera de `identified`, el bloque es obligatorio.
        deidentification=Deidentification(
            profile="DICOM PS3.15 E.1 Basic Application Level Confidentiality Profile",
            # Con la serie dentro va la cara, y la regla (17e) pide decir que se limpio.
            options=[Deidentification.LIMPIA_RASGOS],
        ),
        canonical_frame=Frame(id="frame.ios_master"),
        # D-1/D-2 · el frame de un volumen se ancla al UID de DICOM y declara LPS. Los
        # dos se LEEN del sidecar, que a su vez los leyo de la serie: aqui no se inventan.
        frames=[Frame(
            id="frame.ct_001",
            dicom_frame_of_reference_uid=sidecar["dicom_frame_of_reference_uid"],
            anatomical=sidecar["anatomical"],
        )],
        visits=[Visit(id="v1", date="2026-08-28")],
        assets=[volumen],
        registrations=[Registration(
            id="reg.ct_to_ios", source_frame="frame.ct_001",
            target_frame="frame.ios_master", method="manual", operator="user:prueba",
            transform_4x4_row_major=[1.0, 0, 0, 0, 0, 1.0, 0, 0,
                                     0, 0, 1.0, 0, 0, 0, 0, 1.0],
        )],
    )
    return write_uos(
        destino, m, [], directorios={"volume/ct_001/": serie},
        extras={sidecar_uri: json.dumps(sidecar)},
    )


@pytest.fixture(scope="module")
def uos_con_serie(serie, tmp_path_factory) -> Path:
    """El contenedor con la serie dentro, construido una vez por módulo.

    Sus entradas son constantes y `serie` no la modifica nadie, así que cada llamada a
    `_uos_con_la_serie_dentro` daba el mismo contenedor. Compartirlo es seguro porque los
    tests sólo lo abren en lectura y escriben sus copias mutiladas en su propio `tmp_path`.
    """
    return _uos_con_la_serie_dentro(tmp_path_factory.mktemp("uos_serie") / "caso.uos", serie)


# --- el ciclo completo -------------------------------------------------------- #
def test_la_serie_sale_BYTE_IDENTICA_corte_a_corte(serie, uos_con_serie):
    caso = uos_con_serie

    assert validate(caso).valid
    with zipfile.ZipFile(caso) as z:
        for f in sorted(serie.glob("*.dcm")):
            assert z.read(f"volume/ct_001/{f.name}") == f.read_bytes(), f.name


def test_con_volumen_la_conformidad_sube_a_UOS_Vol(serie, malla, tmp_path):
    salida = UOSExportAgent(None).export(
        _snapshot(), tmp_path / "caso", pseudonimo="P-1", malla=malla, cbct=serie,
    )
    informe = validate(salida.path)

    assert informe.valid, informe.errors
    assert Conformance.VOL in informe.levels
    assert Conformance.CORE in informe.levels


def test_sin_volumen_se_queda_en_UOS_Core_y_no_finge(malla, tmp_path):
    salida = UOSExportAgent(None).export(
        _snapshot(), tmp_path / "caso", pseudonimo="P-1", malla=malla
    )
    informe = validate(salida.path)

    assert informe.levels == [Conformance.CORE]
    assert not any(a.kind is AssetKind.VOLUME for a in read_manifest(salida.path).assets)


def test_el_volumen_vive_en_el_frame_del_CBCT_y_conecta_por_la_registracion(
    serie, malla, tmp_path
):
    salida = UOSExportAgent(None).export(
        _snapshot(), tmp_path / "caso", pseudonimo="P-1", malla=malla, cbct=serie,
    )
    m = read_manifest(salida.path)

    volumen = next(a for a in m.assets if a.kind is AssetKind.VOLUME)
    assert volumen.frame == "frame.ct_001"
    assert volumen.sidecar_uri == SIDECAR.format(id="ct_001")
    assert [r.id for r in m.registrations] == ["reg.ct_to_ios"]
    assert validate(salida.path).valid


def test_sin_registro_el_volumen_NO_viaja_y_el_resto_del_caso_SI(serie, malla, tmp_path):
    """Un volumen que no conecta con el canónico lo colocaría un visor en el sitio
    equivocado sin poder detectarlo, que es peor que no llevarlo. Y tirar la exportación
    entera por eso sería desproporcionado: la malla y las vistas están bien."""
    salida = UOSExportAgent(None).export(
        _snapshot(con_registro=False), tmp_path / "caso",
        pseudonimo="P-1", malla=malla, cbct=serie,
    )

    assert salida.ok, salida.detail
    assert validate(salida.path).levels == [Conformance.CORE]
    assert not any(a.kind is AssetKind.VOLUME for a in read_manifest(salida.path).assets)
    assert any("el CBCT NO viaja" in m for m in salida.hitl_reasons)


def test_un_corte_que_falta_INVALIDA_aunque_el_resto_cuadre(uos_con_serie, tmp_path):
    """El fallo que este nivel existe para cazar: una serie a la que le falta un corte se
    abre, se renderiza y tiene un hueco que nadie ve."""
    caso = uos_con_serie
    mutilado = tmp_path / "mutilado.uos"
    with zipfile.ZipFile(caso) as z, zipfile.ZipFile(
        mutilado, "w", compression=zipfile.ZIP_STORED
    ) as s:
        quitado = None
        for n in z.namelist():
            if quitado is None and n.startswith("volume/ct_001/"):
                quitado = n
                continue
            s.writestr(n, z.read(n))

    informe = validate(mutilado)

    assert not informe.valid
    assert any("falta" in e and quitado.split("/")[-1] in e for e in informe.errors)


def test_un_corte_ALTERADO_invalida_y_se_dice_CUAL(uos_con_serie, tmp_path):
    """Un hash del conjunto diría «la serie no cuadra». Estos dicen qué corte."""
    caso = uos_con_serie
    tocado = tmp_path / "tocado.uos"
    victima = None
    with zipfile.ZipFile(caso) as z, zipfile.ZipFile(
        tocado, "w", compression=zipfile.ZIP_STORED
    ) as s:
        for n in z.namelist():
            crudo = z.read(n)
            if victima is None and n.startswith("volume/ct_001/"):
                victima = n
                crudo = crudo[:-1] + bytes([crudo[-1] ^ 0xFF])
            s.writestr(n, crudo)

    informe = validate(tocado)

    assert not informe.valid
    assert any(victima.split("/")[-1] in e and "sha256" in e for e in informe.errors)


def test_un_corte_de_MAS_tambien_invalida(uos_con_serie, tmp_path):
    """Que la serie que sale no sea la que se dice que entró es igual de grave por exceso."""
    caso = uos_con_serie
    colado = tmp_path / "colado.uos"
    with zipfile.ZipFile(caso) as z, zipfile.ZipFile(
        colado, "w", compression=zipfile.ZIP_STORED
    ) as s:
        for n in z.namelist():
            s.writestr(n, z.read(n))
        s.writestr("volume/ct_001/intruso.dcm", b"no es un corte")

    informe = validate(colado)

    assert not informe.valid
    assert any("no declara" in e for e in informe.errors)


def test_el_sidecar_del_volumen_viaja_y_el_manifiesto_lo_declara(serie, malla, tmp_path):
    import json

    salida = UOSExportAgent(None).export(
        _snapshot(), tmp_path / "caso", pseudonimo="P-1", malla=malla, cbct=serie,
    )

    with zipfile.ZipFile(salida.path) as z:
        sidecar = json.loads(z.read(SIDECAR.format(id="ct_001")))
    assert sidecar["dimensions"][2] == len(list(serie.glob("*.dcm")))
    assert sidecar["frame"] == "frame.ct_001"


def test_el_manifiesto_dice_los_UID_de_la_serie_y_que_son_los_originales(serie, malla, tmp_path):
    """Solo iban en su ficha. Y el perfil de anonimización que se declara los cambia por otros."""
    import pydicom

    corte = pydicom.dcmread(next(serie.glob("*.dcm")), stop_before_pixels=True)
    opciones = {}
    for nombre, cbct in (("con", serie), ("sin", None)):
        salida = UOSExportAgent(None).export(
            _snapshot(), tmp_path / nombre, malla=malla, cbct=cbct, pseudonimo="P-1")
        assert salida.ok, salida.detail
        m = read_manifest(salida.path)
        opciones[nombre] = m.deidentification.options
        if cbct is not None:
            suyo = next(a for a in m.assets if a.id == "asset.ct_001")
            with zipfile.ZipFile(salida.path) as z:
                ficha = json.loads(z.read(suyo.sidecar_uri))
            assert (suyo.series_instance_uid, suyo.study_instance_uid) == (
                corte.SeriesInstanceUID, corte.StudyInstanceUID) == (
                ficha["series_instance_uid"], ficha["study_instance_uid"])
    assert "RetainUIDs" in opciones["con"] and "RetainUIDs" not in opciones["sin"]


def test_el_volumen_esta_en_el_fhir_map_como_ImagingStudy(serie, malla, tmp_path):
    salida = UOSExportAgent(None).export(
        _snapshot(), tmp_path / "caso", pseudonimo="P-1", malla=malla, cbct=serie,
    )

    m = read_manifest(salida.path)
    assert m.fhir_map["asset.ct_001"].resource_type == "ImagingStudy"
    # Y sin referencia concreta: no hay servidor FHIR donde ese recurso exista.
    assert m.fhir_map["asset.ct_001"].resource is None


# --- y el DICOM no puede desmentir al `phi_state` ---------------------------- #
def test_una_serie_CON_nombre_de_paciente_no_viaja_y_se_dice_que_tag(serie, malla, tmp_path):
    """El fallo que este control existe para cazar.

    El DICOM viaja intacto —es el punto del formato— así que sus cabeceras viajan con él, y
    el manifiesto afirma `phi_state: pseudonymized`. Un contenedor que dice estar
    seudonimizado y lleva el nombre dentro es PEOR que uno que declara `identified`: quien
    lo reciba se fía del campo y no abre 397 cabeceras a comprobarlo.
    """
    import pydicom

    con_phi = tmp_path / "con-phi"
    con_phi.mkdir()
    for f in sorted(serie.glob("*.dcm")):
        ds = pydicom.dcmread(str(f))
        ds.PatientName = "APELLIDO^NOMBRE"
        ds.InstitutionName = "Clinica Ejemplo"
        ds.save_as(con_phi / f.name)

    del_informe = RegionalObservation(
        region_id="16", attributes=ClinicalAttributes(ph=5.2), timestamp=datetime.now(UTC),
        provenance=Provenance(source_file="sha256:0", modality=Modality.REPORT, agent="r@0"))
    salida = UOSExportAgent(None).export(
        _snapshot().model_copy(update={"regional": [del_informe]}), tmp_path / "caso",
        pseudonimo="P-1", malla=malla, cbct=con_phi,
    )

    assert salida.ok, salida.detail
    assert validate(salida.path).levels == [Conformance.CORE]
    assert not any(a.kind is AssetKind.VOLUME for a in read_manifest(salida.path).assets)
    motivo = next(m for m in salida.hitl_reasons if "el CBCT NO viaja" in m)
    assert "PatientName" in motivo and "InstitutionName" in motivo
    # Quien reciba el caso no ve la consola de quien lo hizo.
    with zipfile.ZipFile(salida.path) as z:
        assert motivo in json.loads(z.read("clinical/observations.json"))["review"]["reasons"]
        assert "identifying data" in z.read("provenance/chain.json").decode()
    # Y el motivo dice QUÉ tag, no el valor: repetir el nombre lo sacaría igualmente.
    assert "APELLIDO" not in motivo and "Ejemplo" not in motivo


@pytest.mark.parametrize("vacio", [True, False], ids=["vacio", "ausente"])
def test_una_serie_SIN_marco_de_referencia_no_tumba_el_caso(serie, malla, tmp_path, vacio):
    """⚠️ El manifiesto no validaba y no se escribía nada: por una etiqueta de la serie se
    perdían la malla, las fotos, el informe y el campo de densidad."""
    import pydicom

    (sin := tmp_path / "sin-marco").mkdir()
    for f in serie.glob("*.dcm"):
        ds = pydicom.dcmread(f)
        if vacio:
            ds.FrameOfReferenceUID = ""
        else:
            del ds.FrameOfReferenceUID
        ds.save_as(sin / f.name)
    salida = UOSExportAgent(None).export(
        _snapshot(), tmp_path / "caso", pseudonimo="P-1", malla=malla, cbct=sin,
        campo=_campo(tmp_path))

    assert salida.ok, salida.detail
    assert validate(salida.path).valid
    dentro = {a.id for a in read_manifest(salida.path).assets}
    assert "asset.ct_001" not in dentro and {"asset.scene", "asset.field"} <= dentro
    assert any("FrameOfReferenceUID" in m and "NO viaja" in m for m in salida.hitl_reasons)
    with zipfile.ZipFile(salida.path) as z:
        assert "FrameOfReferenceUID" in z.read("provenance/chain.json").decode()


def _campo(carpeta: Path) -> Path:
    """Un campo de densidad de una sola gaussiana."""
    (ply := carpeta / "campo.ply").write_bytes(
        b"ply\nformat binary_little_endian 1.0\nelement vertex 1\n"
        b"property double x\nend_header\n" + bytes(8))
    return ply


def _sin(serie: Path, destino: Path, etiqueta: str, cuales=None, valor=...) -> Path:
    """Una copia de la serie sin esa etiqueta, o con otro valor. `cuales`: en qué cortes."""
    import pydicom

    destino.mkdir()
    for i, f in enumerate(sorted(serie.glob("*.dcm"))):
        ds = pydicom.dcmread(f)
        if cuales is None or i in cuales:
            if valor is ...:
                delattr(ds, etiqueta)
            else:
                setattr(ds, etiqueta, valor)
        ds.save_as(destino / f.name)
    return destino


@pytest.mark.parametrize("etiqueta, cuales, valor, dice", [
    ("ImagePositionPatient", None, ..., "falta la posición de {n} de sus {n} cortes"),
    ("ImagePositionPatient", [3], ..., "falta la posición de 1 de sus {n} cortes"),
    ("ImagePositionPatient", None, None, "falta la posición de {n} de sus {n} cortes"),
    ("PixelSpacing", None, ..., "no dice cuánto mide un píxel"),
    ("PixelSpacing", None, None, "no dice cuánto mide un píxel"),
])
def test_sin_la_geometria_de_la_serie_no_viaja_ni_ella_ni_lo_que_sale_de_ella(
    serie, malla, tmp_path, etiqueta, cuales, valor, dice
):
    """Se daba por altura el número del corte. Con cortes cada 0,6 mm, un campo de 11 mm de alto
    salía de 19 y viajaba como medido, y el sidecar decía que lo había leído de las cabeceras.
    Con el tamaño del píxel pasaba lo mismo."""
    sin = _sin(serie, tmp_path / "sin-eso", etiqueta, cuales, valor)
    salida = UOSExportAgent(None).export(
        _snapshot(), tmp_path / "caso", pseudonimo="P-1", malla=malla, cbct=sin,
        campo=_campo(tmp_path))

    assert salida.ok, salida.detail
    assert validate(salida.path).levels == [Conformance.CORE]
    m = read_manifest(salida.path)
    dentro = {a.id for a in m.assets}
    assert "asset.scene" in dentro and not dentro & {"asset.ct_001", "asset.field"}
    # El registro se hizo con esa geometría.
    assert m.registrations == [] and m.frames == []
    [motivo] = [x for x in salida.hitl_reasons if "el CBCT NO viaja" in x]
    assert dice.format(n=len(list(serie.glob("*.dcm")))) in motivo
    with zipfile.ZipFile(salida.path) as z:
        assert motivo in json.loads(z.read("clinical/observations.json"))["review"]["reasons"]
        nota = json.loads(z.read("provenance/chain.json"))["links"][-1]["note"]
    assert nota.endswith(f"left out: the DICOM series (no `{etiqueta}`), "
                         f"the density field (no `{etiqueta}`)")
    with pytest.raises(ValueError, match=etiqueta):
        describe_series(sin, frame="x")


def test_el_tamano_del_pixel_vale_aunque_un_corte_no_lo_diga(serie, tmp_path):
    """Como en la ingesta: si el sidecar leyera otro, el volumen no casaría con el campo."""
    buena, _ = describe_series(serie, frame="x")
    sin, _ = describe_series(_sin(serie, tmp_path / "s", "PixelSpacing", [0]), frame="x")
    assert sin["spacing_mm"] == buena["spacing_mm"] and buena["spacing_mm"][0] != 1.0


def test_si_la_ingesta_no_ha_podido_cargar_el_cbct_se_dice_sin_repetir_el_motivo(
        serie, malla, tmp_path):
    """No es que falte registrarlo, que es lo que decía."""
    salida = UOSExportAgent(None).export(
        _snapshot(con_registro=False).model_copy(update={"gaussian_field_ref": None}),
        tmp_path / "caso", pseudonimo="P-1", malla=malla, cbct=serie)
    assert salida.ok and validate(salida.path).levels == [Conformance.CORE]
    [motivo] = [x for x in salida.hitl_reasons if "el CBCT NO viaja" in x]
    assert motivo.endswith("la ingesta no lo ha podido cargar.")
    with zipfile.ZipFile(salida.path) as z:
        nota = json.loads(z.read("provenance/chain.json"))["links"][-1]["note"]
    assert nota.endswith("left out: the DICOM series (it could not be read)")


def test_el_marco_de_referencia_vale_aunque_solo_lo_traiga_un_corte(serie, tmp_path):
    import pydicom

    (copia := tmp_path / "coja").mkdir()
    *otros, ultimo = sorted(serie.glob("*.dcm"))
    for f in otros:
        ds = pydicom.dcmread(f)
        del ds.FrameOfReferenceUID
        ds.save_as(copia / f.name)
    (copia / ultimo.name).write_bytes(ultimo.read_bytes())
    de_la_serie = str(pydicom.dcmread(ultimo).FrameOfReferenceUID)
    assert marco_de_referencia(copia) == de_la_serie
    assert describe_series(copia, frame="x")[0]["dicom_frame_of_reference_uid"] == de_la_serie


def test_un_DICOMDIR_en_la_carpeta_no_es_un_corte(serie, malla, tmp_path):
    """Es DICOM y no trae imagen: el caso se quedaba sin contenedor."""
    import shutil

    import pydicom

    copia = shutil.copytree(serie, tmp_path / "con-indice")
    ds = pydicom.dcmread(next(serie.glob("*.dcm")))
    for etiqueta in ("Rows", "Columns", "PixelData", "ImagePositionPatient"):
        delattr(ds, etiqueta)
    ds.save_as(copia / "DICOMDIR")
    salida = UOSExportAgent(None).export(
        _snapshot(), tmp_path / "caso", pseudonimo="P-1", malla=malla, cbct=copia)
    assert salida.ok and validate(salida.path).valid, salida.detail
    n = len(list(serie.glob("*.dcm")))
    assert describe_series(copia, frame="x")[0]["dimensions"][2] == n


@pytest.mark.parametrize(("nombre", "suelto", "avisa"), [
    ("3DSlice{}.dcm", None, False), ("I{}", None, False), ("IM-0001-{}.dcm", None, False),
    ("CBCT_axial_{}", None, False), ("anonymized-image{}.dcm", None, False),
    ("1.3.12.2.1107.{}.dcm", None, False), ("QUINTILIANA_{}.dcm", None, True),
    ("Ana {}.dcm", None, True), ("Núñez/IM{}.dcm", None, True),
    ("I{}", "LEEME Quintiliana.txt", True), ("I{}", "Quintiliana/visor.ini", True),
    ("CORTES_{}.dcm", None, True), ("LI_XU_{}.dcm", None, True), ("ZANONI_{}", None, True),
    ("SERRANO_{}.dcm", None, True), ("O\u0308z_{}.dcm", None, True),
    ("Nu\u0301n\u0303ez_{}.dcm", None, True), ("I{}.QUINTILIANA", None, True),
    ("SER01IMG{}.dcm", None, False), ("I{}", "DICOMDIR", False),
    ("12345678Z_{}.dcm", None, True), ("20240510T10101{}.dcm", None, False),
])
def test_los_nombres_de_la_serie_que_llevan_palabras_se_avisan(
    serie, malla, tmp_path, nombre, suelto, avisa
):
    """Viajan en el manifiesto, y borrar el nombre del paciente de las cabeceras no lo quita."""
    import shutil

    for i, f in enumerate(sorted(serie.glob("*.dcm"))):
        (d := tmp_path / "s" / nombre.format(i)).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(f, d)
    if suelto:
        (d := tmp_path / "s" / suelto).parent.mkdir(parents=True, exist_ok=True)
        d.write_text("no es un corte")
    salida = UOSExportAgent(None).export(
        _snapshot(), tmp_path / "caso", pseudonimo="P-1", malla=malla, cbct=tmp_path / "s")
    assert salida.ok, salida.detail
    dichos = [m for m in salida.hitl_reasons if "palabras en el nombre" in m]
    assert bool(dichos) is avisa
    assert not any(x in m for m in dichos for x in ("QUINTILIANA", "Quintiliana", "Ana ", "Núñez"))


def test_un_identificador_OPACO_no_cuenta_como_dato_identificable(serie, malla, tmp_path):
    """Un export anonimizado rellena `PatientID` con un UUID y `PatientName` con un
    marcador. Exigir que estén vacíos rechazaría series perfectamente anónimas."""
    import pydicom

    anonima = tmp_path / "anonima"
    anonima.mkdir()
    for f in sorted(serie.glob("*.dcm")):
        ds = pydicom.dcmread(str(f))
        ds.PatientName = "Anonymized3"
        ds.PatientID = "05a06426-d1e9-4d98-9a90-ff6841ad92b6"
        ds.save_as(anonima / f.name)

    salida = UOSExportAgent(None).export(
        _snapshot(), tmp_path / "caso", pseudonimo="P-1", malla=malla, cbct=anonima
    )

    assert Conformance.VOL in validate(salida.path).levels
    assert not any("el CBCT NO viaja" in m for m in salida.hitl_reasons)


def _stl_binario(triangulos: int = 4) -> bytes:
    """Un STL binario mínimo y VÁLIDO.

    Antes las fixtures escribían bytes sueltos y colaban porque el fichero sólo se hasheaba.
    Desde que la escena se construye convirtiéndolo (§5.1), tiene que ser un STL de verdad.
    """
    import struct

    import numpy as np

    rng = np.random.default_rng(0)
    crudo = b"ASH fixture" + bytes(69) + struct.pack("<I", triangulos)
    for _ in range(triangulos):
        v = rng.normal(0, 10, (3, 3)).astype("<f4")
        crudo += np.zeros(3, dtype="<f4").tobytes() + v.tobytes() + b"\x00\x00"
    return crudo


def test_modalidad_ct_y_rescale_no_acreditan_calibracion(serie):
    descriptor, _ = describe_series(serie, frame="frame.ct_001")
    assert descriptor["modality"] == "CT"
    assert descriptor["calibrated_hu"] is False
    assert descriptor["calibration_status"] == "unknown"


def test_procedencia_y_repeticion_con_ingestas_independientes(serie, malla, tmp_path):
    import shutil
    import sys

    import numpy as np
    from export_agents.field import FieldExportAgent
    from ingestion_agents import ArtifactStore, CBCTAgent

    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
    from verifica_complete_case import audita_fuente, compara

    outputs = []
    for i in range(2):
        store = ArtifactStore(tmp_path / f"artifacts-{i}")
        ingestion = CBCTAgent(store).ingest(serie)
        assert ingestion.artifact_ref is not None
        snapshot = _snapshot().model_copy(update={
            "gaussian_field_ref": ingestion.artifact_ref,
        })
        field = FieldExportAgent(store).export(snapshot, tmp_path / f"field-{i}.ply")
        assert field.path is not None
        output = UOSExportAgent(store).export(
            snapshot, tmp_path / f"case-{i}", pseudonimo="P-1", malla=malla, cbct=serie,
            campo=Path(field.path),
        )
        assert output.path is not None, output.detail
        outputs.append(Path(output.path))
        manifest = read_manifest(output.path)
        volume_asset = next(a for a in manifest.assets if a.id == "asset.ct_001")
        field_asset = next(a for a in manifest.assets if a.id == "asset.field")
        assert field_asset.frame != volume_asset.frame
        matrices = {r.source_frame: np.asarray(r.transform_4x4_row_major).reshape(4, 4)
                    for r in manifest.registrations}
        shift = np.eye(4)
        shift[:3, 3] = store.load(ingestion.artifact_ref)["origin"]
        np.testing.assert_allclose(matrices[field_asset.frame],
                                   matrices[volume_asset.frame] @ shift)
        audit = audita_fuente(outputs[-1], serie)
        assert audit["verified"]
        assert not audit["calibration"]["calibrated_hu"]
    comparison = compara(*outputs)
    assert comparison["verified"]
    assert not comparison["container_bytes_identical"]
    # Una fuente cambiada después de exportar debe invalidar la auditoría local.
    modified = tmp_path / "changed-source"
    shutil.copytree(serie, modified)
    file = next(modified.glob("*.dcm"))
    file.write_bytes(file.read_bytes() + b"changed")
    assert not audita_fuente(outputs[0], modified)["verified"]


@pytest.mark.parametrize("campo, valor", [
    ("ImagePositionPatient", [100, 0, 0]), ("RescaleSlope", 2), ("PatientName", "Anonymized2"),
])
def test_cabecera_modificada_no_pasa_como_identidad_clinica(
    uos_con_serie, tmp_path, campo, valor
):
    import io

    import pydicom

    caso = uos_con_serie
    alterado = tmp_path / "alterado.uos"
    with zipfile.ZipFile(caso) as entrada, zipfile.ZipFile(alterado, "w") as salida:
        cambiado = False
        for info in entrada.infolist():
            crudo = entrada.read(info.filename)
            if info.filename.endswith(".dcm") and not cambiado:
                ds = pydicom.dcmread(io.BytesIO(crudo))
                setattr(ds, campo, valor)
                buf = io.BytesIO()
                ds.save_as(buf)
                crudo = buf.getvalue()
                cambiado = True
            salida.writestr(info, crudo)
    resultado = validate(alterado)
    assert not resultado.valid
    assert any(e.code == "UOS-E-007" and "geometria, rescale" in e for e in resultado.errors)
