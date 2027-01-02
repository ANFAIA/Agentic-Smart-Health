#!/usr/bin/env python
"""genera_fixture.py — El banco de pruebas de conformidad del formato UOS (G-4).

    uv run python scripts/genera_fixture.py --destino fixtures/uos-0.4

**Por que existe.** Un formato cuya unica definicion ejecutable vive dentro de su
implementacion de referencia obliga a un segundo implementador a comprobar su lector
contra su propia salida, que es comprobar nada. Cada caso esta en la tabla del §16.

**Que produce.** Un contenedor VALIDO y varios rotos a proposito, cada uno con un solo
defecto y con la clase de error que debe producir escrita al lado, en `expected.json`. Un
lector ajeno corre su validador sobre el directorio y compara: si acepta uno de los rotos,
o rechaza el valido, sabe exactamente que le falta sin haber leido nuestro codigo.

⚠️ **Se construye sobre dato SINTETICO, y esa es la condicion para que pueda publicarse.**
Los `.uos` con dato clinico no se versionan y no salen de la clinica (ver B-3): un banco de
pruebas hecho con un caso real seria util una vez y no se podria distribuir, que es lo
contrario de lo que hace falta.

**Cada caso roto sale del valido**, parcheandolo. Fabricarlos por separado dejaria que
divergieran en cosas que no son el defecto que quieren probar, y entonces un lector que
rechace uno no sabria por cual de las dos razones.

**Los 20 de la segunda prueba del lector no se generan**: son ficheros fijos, y su huella se
publico antes de que nadie los leyera (`docs/research/lector-independiente.md`, §9). Aqui solo se
copian, con las respuestas que se sellaron entonces.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
import zipfile
from collections import Counter
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "packages" / "uos" / "src"))

RESUMEN_EN = (
    "Generates 30 of the 50 containers of the format's conformance fixture; the other 20 are fixed."
)

PUBLICADO = RAIZ / "fixtures" / "uos-0.4"
#: Las respuestas de los 20 que no se generan.
FIJOS = RAIZ / "docs" / "research" / "lector-independiente-2" / "respuestas.json"


def _reescribe(origen: Path, destino: Path, cambia, nombres: dict[str, str] | None = None) -> None:
    """Copia un `.uos` aplicando `cambia(nombre, bytes) -> bytes | None`, y con otro nombre las
    entradas que diga `nombres`.

    Devolver `None` borra la entrada. Se conserva STORE y el orden, que es lo que hace que
    `manifest.json` siga siendo la primera entrada fisica.
    """
    with zipfile.ZipFile(origen) as z:
        entradas = [(i, z.read(i.filename)) for i in z.infolist()]
    with zipfile.ZipFile(destino, "w", zipfile.ZIP_STORED) as z:
        for info, crudo in entradas:
            nuevo = cambia(info.filename, crudo)
            if nuevo is not None:
                info.filename = (nombres or {}).get(info.filename, info.filename)
                z.writestr(info, nuevo)


def _manifiesto(crudo: bytes, toca) -> bytes:
    """Aplica `toca(dict)` al manifiesto y lo vuelve a serializar.

    ⚠️ **Y suelta la cadena de procedencia.** El §11.1 encadena el `sha256` de los BYTES del
    manifiesto, asi que tocarlo —para lo que sea— invalida la cadena. Un caso que quiere
    probar UNA regla y falla por dos no prueba ninguna: quien corra el banco no sabria cual
    de las dos rechazo su lector. Un contenedor sin cadena es valido (es la primera version
    de un caso), asi que soltarla deja el defecto que se queria probar como el unico.
    """
    doc = json.loads(crudo)
    toca(doc)
    doc["provenance"] = {"chain": None, "prev_manifest_sha256": None}
    return json.dumps(doc, indent=1, ensure_ascii=False).encode()


def _sin_cadena(nombre: str, crudo: bytes, toca) -> bytes | None:
    """El parche del manifiesto y el borrado del fichero de cadena, que van juntos."""
    if nombre == "manifest.json":
        return _manifiesto(crudo, toca)
    return None if nombre.startswith("provenance/") else crudo


def _otro_json(origen: Path, uri: str, toca, del_manifiesto=lambda doc: None):
    """El parche que cambia un JSON de dentro, con su huella al dia en el manifiesto."""
    with zipfile.ZipFile(origen) as z:
        doc = json.loads(z.read(uri))
    toca(doc)
    return _otro_fichero(uri, json.dumps(doc, indent=1, ensure_ascii=False).encode(),
                         del_manifiesto)


def _otro_fichero(uri: str, crudo: bytes, del_manifiesto=lambda doc: None):
    """El parche que cambia un fichero de dentro, con su huella al dia en el manifiesto.

    Sin ponerla al dia, el caso fallaria ademas por el hash.
    """
    def huella(m: dict) -> None:
        asset = next(a for a in m["assets"] if a["uri"] == uri)
        asset.update(sha256=hashlib.sha256(crudo).hexdigest(), bytes=len(crudo))
        del_manifiesto(m)

    return lambda n, c: crudo if n == uri else _sin_cadena(n, c, huella)


def _en_metros(glb: bytes) -> bytes:
    """La misma escena en metros, que es lo que manda glTF, y diciendolo en sus `extras`."""
    import numpy as np

    largo = int.from_bytes(glb[12:16], "little")
    doc, binario = json.loads(glb[20:20 + largo]), bytearray(glb[28 + largo:])
    for indice in {p["attributes"]["POSITION"] for m in doc["meshes"] for p in m["primitives"]}:
        acc = doc["accessors"][indice]
        desde = doc["bufferViews"][acc["bufferView"]].get("byteOffset", 0) + acc.get(
            "byteOffset", 0)
        posiciones = np.frombuffer(binario, "<f4", acc["count"] * 3, desde).reshape(-1, 3)
        posiciones *= np.float32(0.001)
        acc["min"], acc["max"] = posiciones.min(0).tolist(), posiciones.max(0).tolist()
    doc["extras"]["uos_units"] = "m"
    texto = json.dumps(doc, ensure_ascii=False).encode()
    texto += b" " * (-len(texto) % 4)
    return (glb[:8] + (28 + len(texto) + len(binario)).to_bytes(4, "little")
            + len(texto).to_bytes(4, "little") + b"JSON" + texto
            + glb[20 + largo:28 + largo] + bytes(binario))


def _sin_nombre(serie: Path) -> Path:
    """La serie sintetica sin el nombre del paciente en sus cabeceras."""
    import pydicom

    for corte in serie.glob("*.dcm"):
        ds = pydicom.dcmread(corte)
        ds.PatientName = ""
        ds.save_as(corte)
    return serie


def _con_la_serie_dentro(destino: Path, serie: Path) -> Path:
    """Un contenedor que CUSTODIA la serie corte a corte.

    ⚠️ **Nuestro escritor no produce esto y no debe.** Referencia los originales y no los
    custodia (§3.4.3), asi que sin este contenedor el banco no puede ejercitar la
    verificacion por corte —el check 7— y se queda en UOS-Core: justo el nivel donde esa
    maquinaria no existe. Un validador tiene que funcionar sobre lo que escribio OTRO
    emisor, incluido uno que si decida llevar el DICOM dentro, y eso es lo que se prueba.
    """
    from uos.contenedor import asset_de_directorio, partes_y_rango, write_uos
    from uos.manifiesto import (
        UOS_VERSION,
        AssetKind,
        Deidentification,
        Frame,
        Manifest,
        PHIState,
        Registration,
        RegistrationFitness,
        Subject,
        Visit,
    )
    from uos.vistas import VIEWS, Camera, LayerState, Mpr, Plane, View, Window
    from uos.volumen import SIDECAR, describe_series

    sidecar_uri = SIDECAR.format(id="ct_001")
    partes, rango = partes_y_rango(_sin_nombre(serie))
    sidecar, _ = describe_series(serie, frame="frame.ct_001", rango=rango)
    # El registro es la identidad: el centro del volumen es el mismo en los dos marcos.
    centro = [n * paso / 2 for n, paso in
              zip(sidecar["dimensions"], sidecar["spacing_mm"], strict=True)]
    bajo, alto = sidecar["value_range"]
    corte = View(
        id="view.corte_axial", label="Corte axial", visit="v1",
        camera=Camera(position=[centro[0], centro[1], centro[2] + 150.0], target=centro,
                      up=[0.0, -1.0, 0.0]),
        layers={"volume": LayerState()},
        mpr=Mpr(enabled=True, plane=Plane(point=centro, normal=[0.0, 0.0, 1.0]),
                window=Window(center=(bajo + alto) / 2, width=alto - bajo)),
        clip_planes=[Plane(point=centro, normal=[0.0, 0.0, -1.0])],
    )
    m = Manifest(
        case_id="urn:uuid:0", generator={"name": "fixture", "version": UOS_VERSION},
        phi_state=PHIState.PSEUDONYMIZED, subject=Subject(pseudonym="FIXTURE-0001"),
        deidentification=Deidentification(
            profile="DICOM PS3.15 E.1 Basic Application Level Confidentiality Profile",
            options=[Deidentification.FECHAS_EXACTAS, Deidentification.LIMPIA_RASGOS],
            applied_to=["asset.ct_001"],
            note="the series is synthetic: there is no face in it and no patient behind it",
        ),
        canonical_frame=Frame(id="frame.ios_master"),
        frames=[Frame(
            id="frame.ct_001",
            dicom_frame_of_reference_uid=sidecar["dicom_frame_of_reference_uid"],
            anatomical=sidecar["anatomical"],
        )],
        visits=[Visit(id="v1", date="2026-09-03")],
        assets=[asset_de_directorio(
            serie, "volume/ct_001/", id_="asset.ct_001", kind=AssetKind.VOLUME,
            visit="v1", frame="frame.ct_001", media_type="application/dicom",
            sidecar_uri=sidecar_uri, partes=partes,
        )],
        registrations=[Registration(
            id="reg.ct_to_ios", source_frame="frame.ct_001",
            target_frame="frame.ios_master", method="manual", operator="user:fixture",
            fit_for=[RegistrationFitness.VISUALIZACION],
            transform_4x4_row_major=[1.0, 0, 0, 0, 0, 1.0, 0, 0,
                                     0, 0, 1.0, 0, 0, 0, 0, 1.0],
        )],
        occlusion="single_arch",
    )
    return write_uos(
        destino, m, [], directorios={"volume/ct_001/": serie},
        extras={sidecar_uri: json.dumps(sidecar),
                VIEWS: json.dumps({"views": [corte.model_dump(mode="json")]}, indent=1)},
    )


def _rompe_hash_interno(doc: dict) -> None:
    """Falsea el `sha256` del primer asset que viaja dentro del contenedor."""
    for a in doc["assets"]:
        if not a.get("external"):
            a["sha256"] = "0" * 64
            return
    raise SystemExit("el contenedor base no lleva ningun asset interno que romper")


def _registro_sin_revisar(doc: dict, operator: str | None = "auto:fixture") -> None:
    """El CBCT alineado al escaner por `operator`, sin que nadie lo haya comprobado."""
    from uos.manifiesto import (
        AnatomicalConvention,
        Frame,
        Registration,
        RegistrationFitness,
        Regulatory,
    )

    doc["frames"].append(
        Frame(id="frame.ct_001", anatomical=AnatomicalConvention.LPS).model_dump(mode="json"))
    doc["registrations"] = [Registration(
        id="reg.ct_to_ios", source_frame="frame.ct_001",
        target_frame=doc["canonical_frame"]["id"], method="icp_surface",
        operator=operator, rms_error_mm=0.45, regulatory=Regulatory(layer=2),
        fit_for=[RegistrationFitness.VISUALIZACION],
        transform_4x4_row_major=[1.0, 0, 0, 0, 0, 1.0, 0, 0, 0, 0, 1.0, 0, 0, 0, 0, 1.0],
    ).model_dump(mode="json")]


def _huella(fichero: Path) -> str:
    return hashlib.sha256(fichero.read_bytes()).hexdigest()


def _corona(*, con_huecos: bool):
    """El encargo de una corona de circonio: completo, o con lo que mas se olvida en blanco."""
    from core_schemas import RecordEntry, RecordTarget
    from uos.ficha import Record

    encargo = {"order": 1}
    pieza = {"order": 1, "tooth": "16"}
    guia = {"scale": "VITA classical"}
    datos = [
        ("work_type", "crown", encargo, {}), ("work_teeth", ["16"], encargo, {}),
        ("work_purpose", ["restore_shape"], encargo, {}),
        ("work_material", "zirconia", encargo, {}), ("work_design_standard", True, encargo, {}),
        ("shade", "A2", pieza, guia), ("shade_incisal", "A1", pieza, guia),
        ("shade_gingival", "A3", pieza, guia), ("finish_line", "chamfer", pieza, {}),
        ("contact_instructions", "Light occlusal contact.", {}, {"reviewed": True}),
        ("prescription_date", "2026-12-28", encargo, {}),
        ("birth_year", 1980, {}, {}), ("sex", "female", {}, {}),
        ("enclosure", ["upper_arch", "bite", "photos"] + ([] if con_huecos else ["lower_arch"]),
         {}, {}),
    ]
    if not con_huecos:
        datos += [("signed_prescription", True, encargo, {}),
                  ("delivery_date", "2027-01-15", encargo, {})]
    entradas = [RecordEntry(field=campo, value=valor, status="known", target=RecordTarget(**sitio),
                            observed="2026-12-28", author="dentist", **extra)
                for campo, valor, sitio, extra in datos]
    entradas.append(RecordEntry(field="allergy", status="unknown" if con_huecos else "absent",
                                observed="2026-12-28", author="dentist"))
    return Record(schema="uos-record/1.0", purpose="lab_manufacturing",
                  consent=["lab_manufacturing"], entries=entradas)


def _medidas(informe: Path, escaneos: tuple[Path, Path]) -> list:
    """Una medida con su error, otra en la que se intento y no se conoce, y otra que no lo dice.

    La del error la propone un programa sobre los dos escaneos; las otras dos, el informe.
    """
    from analysis_agents.mordida import Mordida, como_medidas
    from core_schemas import Derivation, MeasurementError, Medida, Modality, Provenance

    def del_informe(nombre: str, valor: float, error: MeasurementError | None) -> Medida:
        return Medida(
            nombre=nombre, valor=valor, unidad="%", normal_min=85, normal_max=100, error=error,
            provenance=Provenance(
                source_file=f"sha256:{_huella(informe)}", modality=Modality.REPORT,
                agent="fixture", confidence=0.9, derivation=Derivation.DETERMINISTIC))

    return [
        del_informe("POC TA", 91.0, MeasurementError(
            kind="accuracy", value=None, method="No reference measurement was available")),
        del_informe("TORS", 89.0, None),
        *como_medidas(
            Mordida(resalte_mm=2.5, solapamiento_mm=2.0, error_resalte_mm=0.42,
                    error_solapamiento_mm=0.3, por_incisivo={11: (2.1, 2.0), 21: (2.9, 2.0)}),
            escaneos=(_huella(escaneos[0]), _huella(escaneos[1])), modelo="fixture-model",
            confianza=0.9)]


def _diente_mas_cercano(puntos):
    """El codigo del diente de la arcada sintetica que tiene mas cerca cada punto."""
    import numpy as np
    from ingestion_agents import synthetic

    codigos = np.array(synthetic.upper_arch_codes(), dtype=np.int16)
    centros = synthetic._tooth_centers([str(c) for c in codigos])
    return codigos[np.linalg.norm(puntos[:, None] - centros[None], axis=2).argmin(1)]


def _etiquetas(vertices) -> tuple:
    """Las etiquetas de la arcada sintetica, y las mismas con el borde de dos dientes corregido."""
    import numpy as np

    del_modelo = np.where(vertices[:, 2] < -3.0, 0, _diente_mas_cercano(vertices)).astype(np.int16)
    borde = np.isin(del_modelo, (16, 26)) & (vertices[:, 2] < -2.0)
    return del_modelo, np.where(borde, 0, del_modelo).astype(np.int16)


def _campo_ajustado(campo: dict) -> tuple:
    """`(campo, descriptor)` de un ajuste al campo medido que no necesita torch.

    El del proyecto mueve, gira y estira cada gaussiana. Este las deja donde estan y busca los
    pesos que, SUMADOS, dan la densidad de la semilla.
    """
    import numpy as np
    from gaussian_engine import Ajuste, descriptor
    from scipy.optimize import nnls

    centros, densidad = campo["centers"].astype(float), campo["density"].astype(float)
    distancia = np.linalg.norm(centros[:, None] - centros[None], axis=2)
    campana = np.exp(-0.5 * (distancia / campo["scales"][:, 0]) ** 2)
    pesos, _ = nnls(campana, densidad)
    rmse = float(np.sqrt(np.mean((campana @ pesos - densidad) ** 2)))
    ajuste = Ajuste(
        centers=campo["centers"], scales=campo["scales"], rotations=campo["rotations"],
        density=pesos, rmse=rmse, rmse_hu=rmse * float(np.ptp(campo["hu_range"])), compresion=1.0,
        iteraciones=0, region_id=campo["region_id"])
    return (
        {**ajuste.como_artefacto(), "origin": campo["origin"], "hu_range": campo["hu_range"]},
        {**descriptor(ajuste, semilla=0, compresion=1, compresion_region=1), "processing": {
            "operation": "Gaussian-density-optimization", "agent": "fixture",
            "reproducibility": "deterministic",
            "parameters": {"solver": "non-negative least squares on the weights; centres and "
                                     "scales are those of the measured field"}}})


def _apariencia(malla: dict, codigos, tonos: dict, pesos: str) -> dict:
    """Una apariencia como la que deja el entrenamiento, con una gaussiana cada cuatro vertices."""
    import numpy as np
    from gaussian_engine.apariencia import _normales_de_malla, _relieve_sh1
    from gaussian_engine.tono_foto import rgb_de_lab
    from uos.fidelidad import Process

    vertices = malla["positions"].astype(float)
    color = np.tile([0.72, 0.46, 0.44], (len(vertices), 1))  # encia
    for diente, lab in tonos.items():
        color[codigos == diente] = rgb_de_lab(np.array(lab)) / 255
    puntos, color = vertices[::4], color[::4]
    normales, relieve = _relieve_sh1(
        puntos, vertices, _normales_de_malla(vertices, malla["faces"]), color,
        np.array([0.0, 0.0, 1.0]))
    escala, centro = 0.03, vertices.mean(0)
    return {
        "means": (puntos - centro) * escala, "colors": color, "sh1": relieve,
        "normales": normales, "ao": np.ones(len(puntos)),
        "quats": np.tile([1.0, 0, 0, 0], (len(puntos), 1)),
        "scales": np.full((len(puntos), 3), np.log(0.5 * escala)),
        "opacities": np.full(len(puntos), 3.0), "region_id": codigos[::4],
        "scan_scale": np.array(escala), "scan_offset": centro,
        "n_vertices_malla": np.array(len(vertices)), "n_piezas_con_tono": np.array(len(tonos)),
        "n_vertices_por_pieza": np.array(len(vertices)), "tonos_contra_escaneo": np.array(1),
        "uses_inferred_labels": np.array(1),
        "labels_weights_sha256": np.frombuffer(pesos.encode(), np.uint8),
        "labels_version": np.frombuffer(b"1.0", np.uint8),
        "processing_json": np.frombuffer(Process(
            operation="synthetic-appearance", agent="fixture", reproducibility="deterministic",
        ).model_dump_json().encode(), np.uint8),
    }


def _caso_con_gaussianas(trabajo: Path) -> tuple[Path, list[dict]]:
    """Un caso con una capa de gaussianas de cada clase, los numeros de diente, el registro y el
    color de sus dientes, y lo que tiene que leer en el quien lo abra.

    Ni la red que numera ni la grafica que entrena hacen falta: la arcada es inventada y se sabe de
    que diente, de que color y de que densidad es cada punto.
    """
    import numpy as np
    from agent_orchestrator import CaseInput, IngestionPipeline
    from core_schemas import (
        ClinicalAttributes,
        ColorCorona,
        Derivation,
        Modality,
        Provenance,
        RegionalObservation,
        RigidTransform,
    )
    from export_agents.field import FieldExportAgent
    from gaussian_engine.tono_foto import rgb_de_lab
    from ingestion_agents import ArtifactStore, synthetic
    from uos import UOSExportAgent
    from uos.auditoria import open_for_rewrite, write_successor
    from uos.control import comprueba_encaje

    synthetic.write_case(trabajo, patient_id="FIXTURE-0001", spacing=1.2)
    _sin_nombre(trabajo / "cbct")  # con un nombre dentro, la serie no viaja
    (foto := trabajo / "photo.jpg").write_bytes(b"synthetic photograph")
    almacen = ArtifactStore(trabajo / "artifacts")
    snapshot = IngestionPipeline(almacen).run(CaseInput.from_case_dir(trabajo)).snapshot
    if snapshot is None:
        raise SystemExit("la ingesta sintetica no produjo snapshot")
    malla = almacen.load(snapshot.surface_ref)
    codigos, _ = _etiquetas(malla["positions"])

    # El CBCT empieza en la esquina de la caja de la arcada y el escaneo no: esa es la registracion,
    # y aqui se sabe sin calcularla.
    esquina = np.min([c - np.array(r) for c, r, _ in synthetic._arch_parts(
        synthetic.upper_arch_codes())], axis=0) - 6.0
    campo = almacen.load(snapshot.gaussian_field_ref)
    en_el_escaneo = campo["centers"] + campo["origin"] + esquina
    campo["region_id"] = _diente_mas_cercano(en_el_escaneo)
    ajustado, descriptor = _campo_ajustado(campo)

    pesos = hashlib.sha256(b"fixture-model").hexdigest()
    dientes = [int(c) for c in synthetic.upper_arch_codes()]
    tonos = {c: (78.0 - 2 * (c % 10), 1.5, 12.0 + 1.5 * (c % 10)) for c in dientes}

    def color(diente: int) -> RegionalObservation:
        return RegionalObservation(
            region_id=str(diente), timestamp=None, attributes=ClinicalAttributes(color=ColorCorona(
                cervical=tonos[diente], medio=tonos[diente], incisal=tonos[diente],
                foto_sha256=_huella(foto), n_pixeles=900,
                correccion_iluminacion=(0.61, 0.58, 0.66))),
            provenance=Provenance(source_file=foto.name, modality=Modality.IMAGE, agent="fixture",
                                  derivation=Derivation.DETERMINISTIC))

    snapshot = snapshot.model_copy(update={
        "gaussian_field_ref": almacen.put(**campo),
        "apariencia_ref": almacen.put(**_apariencia(malla, codigos, tonos, pesos)),
        "regional": [*snapshot.regional, *map(color, dientes)],
        "provenance": snapshot.provenance.model_copy(update={"transform": RigidTransform(
            rotation=(1.0, 0.0, 0.0, 0.0), translation=tuple(-esquina), rms_mm=0.0)})})
    medido = FieldExportAgent(almacen).export(snapshot, trabajo / "field.ply")
    salida = UOSExportAgent(almacen).export(
        snapshot, trabajo / "caso", pseudonimo="FIXTURE-0001", malla=trabajo / "scan_upper.obj",
        campo=medido.path, campo_ajustado=almacen.put(**ajustado),
        campo_ajustado_descriptor=descriptor, cbct=trabajo / "cbct", imagenes=[foto],
        informes=[trabajo / "informe.txt"], etiquetas_ios=codigos, version_segmentador="1.0",
        pesos_segmentacion_sha256=pesos, registrador="user:fixture", metodo_registro="manual")
    if not salida.ok:
        raise SystemExit(f"no se pudo generar el caso con gaussianas: {salida.detail}")
    # Alguien mira que el escaneo encaja en el CBCT. Sin eso, la union del campo, que la compone
    # un programa, es provisional y se avisa.
    manifiesto, contenido = open_for_rewrite(salida.path)
    comprueba_encaje(manifiesto, "frame.ct_001", "user:fixture")
    escrito = write_successor(salida.path, trabajo / "revisado.uos", manifiesto, contenido,
                              note="a person checked that the scan fits the CBCT")

    # La que mas se aleja si se lee al reves: donde pesan mas sus vecinas.
    cual = int((campo["density"] / ajustado["density"]).argmax())
    bajo, alto = campo["hu_range"]
    return escrito, [
        {"of": f"centre of Gaussian {cual} of scene/field.ply, counting from 0, in "
               "frame.ios_master, in mm",
         "is": np.round(en_el_escaneo[cual].astype(float), 3).tolist()},
        {"of": "grey value of the CBCT at that point, from scene/field.ply or from "
               "derived/field_fit.ply",
         "is": round(float(bajo + campo["density"][cual] * (alto - bajo)), 1)},
        {"of": "colour of the Gaussians of tooth 11 in derived/appearance.glb, sRGB from 0 to 1",
         "is": np.round(rgb_de_lab(np.array(tonos[11])) / 255, 3).tolist()},
    ]


def genera(destino: Path) -> list[dict]:
    """Escribe el banco y devuelve su indice."""
    from agent_orchestrator import CaseInput, IngestionPipeline
    from ingestion_agents import ArtifactStore, synthetic
    from uos import UOSExportAgent
    from uos.manifiesto import UOS_VERSION, Part, digesto_de_partes

    destino.mkdir(parents=True, exist_ok=True)
    trabajo = destino / "_trabajo"
    trabajo.mkdir(exist_ok=True)

    # ⚠️ **Por el pipeline de verdad, no fabricando un manifiesto a mano.** Un banco
    # construido a mano prueba lo que su autor cree que emite el escritor; este prueba lo
    # que el escritor emite. Si los dos se separan, es el banco el que tiene que enterarse.
    synthetic.write_case(trabajo / "entrada", patient_id="FIXTURE-0001")
    almacen = ArtifactStore(trabajo / "artifacts")
    resultado = IngestionPipeline(almacen).run(
        CaseInput.from_case_dir(trabajo / "entrada")
    )
    if resultado.snapshot is None:
        raise SystemExit("la ingesta sintetica no produjo snapshot")
    escaneo = trabajo / "entrada" / "scan_upper.obj"
    informe = trabajo / "entrada" / "informe.txt"

    def exporta(nombre: str, snapshot=resultado.snapshot, **mas) -> Path:
        """Un caso con su escaneo y su informe, escrito por el escritor de verdad."""
        salida = UOSExportAgent(almacen).export(
            snapshot, trabajo / f"export-{nombre}", pseudonimo="FIXTURE-0001", malla=escaneo,
            informes=[informe, *mas.pop("otros", [])], **mas)
        if not salida.ok:
            raise SystemExit(f"no se pudo generar {nombre}: {salida.detail}")
        (destino / nombre).write_bytes(salida.path.read_bytes())
        return destino / nombre

    valido = exporta("valid.uos")
    indice = [{
        "file": "valid.uos", "expects": "valid", "section": "§C",
        "why": "the reference container. A conformant reader accepts it with no errors",
    }]

    def caso_roto(nombre: str, espera: str, codigo: str, seccion: str, porque: str, cambia,
                  origen: Path = valido, nombres: dict[str, str] | None = None) -> None:
        _reescribe(origen, destino / nombre, cambia, nombres)
        indice.append({"file": nombre, "expects": espera, "code": codigo, "section": seccion,
                       "why": porque})

    caso_roto(
        "undeclared-entry.uos", "error", "UOS-E-017g", "§4, §13.2",
        "carries a file the manifest does not name: no hash vouching for it and no regulatory "
        "layer. This is the shape a leak would have",
        lambda n, c: c,
    )
    with zipfile.ZipFile(destino / "undeclared-entry.uos", "a",
                         zipfile.ZIP_STORED) as z:
        z.writestr("colado.txt", "nadie declara esto")

    caso_roto(
        "hash-mismatch.uos", "error", "UOS-E-005", "§3.4.1",
        "an asset declares a sha256 that is not the one of its bytes",
        # El de un asset que VIAJA: el de uno externo lo caza el contrato antes de llegar
        # al algoritmo, y este caso existe para probar el check de hashes.
        lambda n, c: _sin_cadena(n, c, _rompe_hash_interno),
    )
    caso_roto(
        "manifest-not-first.uos", "error", "UOS-E-001", "§2",
        "`manifest.json` is not the first physical entry of the ZIP, so a reader cannot read "
        "it without walking the whole container",
        lambda n, c: None if n == "manifest.json" else c,
    )
    with zipfile.ZipFile(valido) as z:
        man = z.read("manifest.json")
    with zipfile.ZipFile(destino / "manifest-not-first.uos", "a",
                         zipfile.ZIP_STORED) as z:
        z.writestr("manifest.json", man)


    def _de_un_modelo(fidelidad: dict) -> None:
        suyo = fidelidad["assets"]["asset.clinical"]
        suyo["origin"], suyo["process"]["model"] = "inferred", "fixture-model"

    caso_roto(
        "layer-3-outside-derived.uos", "error", "UOS-E-017", "§9",
        "`clinical/observations.json` declares layer 3 and does not live under `derived/`, so "
        "deleting that directory would not remove the inference",
        # El registro de fidelidad dice lo mismo que el manifiesto: si no, habria dos defectos.
        _otro_json(valido, "metadata/fidelity-provenance.json", _de_un_modelo,
                   lambda d: next(a for a in d["assets"] if a["id"] == "asset.clinical").update(
                       regulatory={"layer": 3, "clearances": []})),
    )
    caso_roto(
        "provisional-registration.uos", "warning", "UOS-W-016", "§4.4",
        "an automatic registration with no `verified_by`: the container is VALID and the viewer "
        "must present it as provisional. A reader that does not warn hides it",
        lambda n, c: _sin_cadena(n, c, _registro_sin_revisar),
    )
    caso_roto(
        "higher-minor-new-field.uos", "valid-with-warning", "UOS-W-004", "§15.2",
        "declares a higher minor version and carries a field this reader does not know: it "
        "must be ignored and NAMED, not grounds for rejecting the container",
        lambda n, c: _sin_cadena(n, c, lambda d: d.update(
            {"uos_version": "0.99", "field_from_the_future": 1}
        )),
    )
    caso_roto(
        "compressed.uos", "error", "UOS-E-002", "§2",
        "the ZIP uses DEFLATE instead of STORE, so range access --- the whole point of the "
        "wrapper --- does not work",
        lambda n, c: c,
    )
    with zipfile.ZipFile(valido) as z:
        entradas = [(i.filename, z.read(i.filename)) for i in z.infolist()]
    with zipfile.ZipFile(destino / "compressed.uos", "w", zipfile.ZIP_DEFLATED) as z:
        for nombre, crudo in entradas:
            z.writestr(nombre, crudo)

    # ── check 7 · la verificacion CORTE A CORTE (§6) ──────────────────────────
    # Sin un contenedor que custodie la serie, el banco no ejercita nada de esto y se
    # queda en UOS-Core. Son los tres desenlaces que el §6 distingue, y distinguirlos es
    # la diferencia entre «esta serie no cuadra» y «el corte 3 esta corrupto».
    con_serie = _con_la_serie_dentro(destino / "series-complete.uos",
                                     trabajo / "entrada" / "cbct")
    indice.append({
        "file": "series-complete.uos", "expects": "valid", "section": "§3.4.2, §4.18, §6, §10",
        "why": "it holds the whole DICOM series and every slice matches its hash. "
               "Our writer does not emit this way --- it references the originals --- "
               "and a validator has to accept a writer that does. A CBCT inside gives away the "
               "face, so `deidentification.options` says that it was cleaned. Its one view cuts "
               "the volume, with `mpr` and `clip_planes`. Note it reaches NO conformance level, "
               "and that is correct: UOS-Core requires a renderable scene and this container "
               "carries only the volume",
    })

    def _de_la_serie(nombre: str, espera: str, porque: str, cambia) -> None:
        caso_roto(nombre, espera, "UOS-E-007", "§3.4.2, §6", porque, cambia, origen=con_serie)

    cortes = sorted(n for n in zipfile.ZipFile(con_serie).namelist()
                    if n.startswith("volume/ct_001/"))
    _de_la_serie(
        "series-slice-missing.uos", "error",
        f"slice {cortes[len(cortes) // 2]!r} is missing. A digest over the set would "
        "only say that something changed; the format requires saying WHICH",
        lambda n, c: None if n == cortes[len(cortes) // 2] else c,
    )
    _de_la_serie(
        "series-slice-altered.uos", "error",
        f"slice {cortes[0]!r} has one byte changed: same name, same size, different "
        "content",
        lambda n, c: (c[:-1] + bytes([c[-1] ^ 0xFF])) if n == cortes[0] else c,
    )
    _de_la_serie(
        "series-slice-extra.uos", "error",
        "there is one slice more than the manifest declares in `parts[]`. An extra is as "
        "serious as a missing one: nobody knows where it came from",
        lambda n, c: c,
    )
    with zipfile.ZipFile(destino / "series-slice-extra.uos", "a",
                         zipfile.ZIP_STORED) as z:
        z.writestr(cortes[0].rsplit("/", 1)[0] + "/colado.dcm",
                   zipfile.ZipFile(con_serie).read(cortes[0]))

    # UID y PixelData no acreditan que una cabecera reescrita conserve geometria o
    # rescale. Incluso una limpieza legitima exige actualizar los hashes declarados.
    def _deidentifica(nombre: str, crudo: bytes) -> bytes:
        if not nombre.startswith("volume/ct_001/") or nombre != cortes[0]:
            return crudo
        import io

        import pydicom

        ds = pydicom.dcmread(io.BytesIO(crudo))
        ds.StudyDate = ""
        salida = io.BytesIO()
        ds.save_as(salida)
        return salida.getvalue()

    _de_la_serie(
        "series-slice-deidentified.uos", "error",
        f"slice {cortes[0]!r} has had its study date removed: it keeps its SOP Instance UID and "
        "its pixels, but its whole-file hash and size no longer match. UID and stored "
        "PixelData do not establish semantic equivalence; regenerate the manifest",
        _deidentifica,
    )

    # ── check 17p · la ficha del caso, `clinical/record.json` (§8.1) ──────────
    def con_ficha(nombre: str, porque: str, *, con_huecos: bool) -> Path:
        indice.append({"file": nombre, "expects": "valid", "section": "§8.1, §D",
                       "distributable": not con_huecos, "why": porque})
        return exporta(nombre, ficha=_corona(con_huecos=con_huecos))

    completa = con_ficha(
        "record-complete.uos",
        "it carries a dental record, `clinical/record.json`, with everything its rules ask of "
        "an order for one crown, so `notices` is empty",
        con_huecos=False,
    )
    con_ficha(
        "record-with-gaps.uos",
        "the same order with the signature, the delivery date and the lower arch left blank and "
        "the allergies unknown. Gaps never make a container invalid: they travel in `notices`, "
        "and while one of them says `block` the container is not `UOS-Distributable`",
        con_huecos=True,
    )
    caso_roto(
        "record-grade-without-scale.uos", "error", "UOS-E-017p", "§8.1",
        "a shade in the record, `A2`, does not name its guide. A grade without its scale can be "
        "read as another one, so it is an error and not a gap",
        _otro_json(completa, "clinical/record.json", lambda ficha: next(
            e for e in ficha["entries"] if e["field"] == "shade").pop("scale")),
        origen=completa,
    )

    # ── checks 17r y 17s · el error de una medida y el borde que corrigio una persona ─────
    from analysis_agents.correccion import cambiados

    del_modelo, corregidas = _etiquetas(
        almacen.load(resultado.snapshot.surface_ref)["positions"])
    # La mordida se mide con las dos arcadas, asi que el caso declara tambien la de abajo.
    abajo = synthetic.write_mesh_obj(
        trabajo / "scan_lower.obj",
        [f"4{p}" for p in range(8, 0, -1)] + [f"3{p}" for p in range(1, 9)])
    con_error = exporta(
        "error-and-correction.uos",
        resultado.snapshot.model_copy(update={"medidas": _medidas(informe, (escaneo, abajo))}),
        otros=[abajo], etiquetas_ios=corregidas, estado_etiquetas="changed",
        correcciones={str(c): {"by": "dentist", "date": "2026-12-30", "vertices_changed": n,
                               "source": "Closed curves traced on the scan"}
                      for c, n in cambiados(del_modelo, corregidas).items()})
    indice.append({
        "file": con_error.name, "expects": "valid", "section": "§8, §9.1",
        "why": "three measurements: the overjet with its error, one whose error was tried and is "
               "not known (`value: null`) and one that declares none. And labels whose border a "
               "dentist corrected on teeth 16 and 26, which `derived/seg_teeth.meta.json` says. "
               "A reader that knows neither field still opens it",
    })

    def _con_otro_error(cambio: dict):
        """Cambia el `error` de la primera medida transcrita."""
        return _otro_json(con_error, "clinical/observations.json",
                          lambda doc: doc["measurements"][0]["error"].update(cambio))

    caso_roto(
        "measurement-error-negative.uos", "error", "UOS-E-017r", "§8",
        "the `error` of a measurement is -0.4. An error is a size, never below zero, and one that "
        "is not known is `null`",
        _con_otro_error({"value": -0.4}), origen=con_error,
    )
    caso_roto(
        "measurement-error-unknown-kind.uos", "error", "UOS-E-017r", "§8",
        "the `error` of a measurement says it is of kind `trueness`. Only `precision` and "
        "`accuracy` exist, because a reader has to be able to tell which one it is showing",
        _con_otro_error({"kind": "trueness"}), origen=con_error,
    )

    def _corrige_uno_que_no_esta(nombre: str, crudo: bytes) -> bytes:
        if nombre != "derived/seg_teeth.meta.json":
            return crudo
        meta = json.loads(crudo)
        meta["corrections"]["36"] = meta["corrections"].pop("26")
        return json.dumps(meta, indent=1, ensure_ascii=False).encode()

    caso_roto(
        "correction-of-missing-tooth.uos", "error", "UOS-E-017s", "§9.1",
        "it declares that a person corrected the border of tooth 36, which is not in the labels",
        _corrige_uno_que_no_esta, origen=con_error,
    )

    # ── check 17t · las capas de gaussianas y como se leen ────────────────────
    con_gaussianas = destino / "gaussian-layers.uos"
    escrito, lecturas = _caso_con_gaussianas(trabajo / "gaussian-layers")
    con_gaussianas.write_bytes(escrito.read_bytes())
    indice.append({
        "file": con_gaussianas.name, "expects": "valid", "section": "§5.4, §5.6, §9.2",
        "distributable": False,
        "why": "one Gaussian layer of each kind. The density measured by the CBCT, "
               "`scene/field.ply`, is read as a sample; the field fitted to it, "
               "`derived/field_fit.ply`, as a sum: both give the same density, and the other way "
               "round they do not. The appearance is a `KHR_gaussian_splatting` primitive whose "
               "colour is divided by `color_gain`. With them go the tooth codes of every layer, "
               "the registration that places the CBCT and, under `derived/`, the colour of each "
               "tooth. A CBCT density gives away the face, so the case is `identified` and not "
               "`UOS-Distributable`",
        "readings": lecturas,
    })

    def _suma_lo_medido(nombre: str, crudo: bytes) -> bytes:
        if nombre != "scene/field.gs.json":
            return crudo
        meta = json.loads(crudo)
        meta["density"]["reading"] = "sum"
        return json.dumps(meta, indent=1, ensure_ascii=False).encode()

    caso_roto(
        "density-read-as-sum.uos", "error", "UOS-E-017t", "§5.6",
        "the descriptor of the layer the CBCT measured says that its density is a `sum`, and its "
        "profile says it is a `sample`. Added up, its Gaussians give about twice the density",
        _suma_lo_medido, origen=con_gaussianas,
    )

    # ── lo que se puede callar, y lo que un lector se cree ────────────────────
    def _inferido_sin_decir_su_capa(doc: dict) -> None:
        valor = next(d["ph"] for d in doc["teeth"] if "ph" in d)
        valor.update(derivation="inferred", model="fixture-model")
        del valor["regulatory"]

    caso_roto(
        "inferred-value-with-no-layer.uos", "error", "UOS-E-017d", "§8",
        "a pH that a model proposed, in `clinical/`, and it does not say its layer. That of the "
        "file counts then, which is 1, so it would pass as transcribed from a signed report",
        _otro_json(valido, "clinical/observations.json", _inferido_sin_decir_su_capa),
    )
    caso_roto(
        "registration-without-operator.uos", "warning", "UOS-W-016", "§4.4",
        "a registration that does not say who computed it and that nobody checked. It is as "
        "provisional as one that says `auto:`: leaving `operator` out does not make it better",
        lambda n, c: _sin_cadena(n, c, lambda d: _registro_sin_revisar(d, operator=None)),
    )

    fuera = "../../../" + cortes[0].rsplit("/", 1)[1]

    def _sale_de_su_carpeta(doc: dict) -> None:
        serie = next(a for a in doc["assets"] if a["id"] == "asset.ct_001")
        parte = next(p for p in serie["parts"] if cortes[0].endswith("/" + p["name"]))
        parte["name"] = fuera
        serie["parts"].sort(key=lambda p: p["name"])
        serie["sha256"] = digesto_de_partes([Part(**p) for p in serie["parts"]])

    caso_roto(
        "entry-outside-the-folder.uos", "error", "UOS-E-017g", "§2.1",
        f"a slice is called `volume/ct_001/{fuera}`. Whoever extracts the ZIP by its names would "
        "write it outside the folder. The manifest declares it and its hash is right",
        lambda n, c: _sin_cadena(n, c, _sale_de_su_carpeta),
        origen=con_serie, nombres={cortes[0]: "volume/ct_001/" + fuera},
    )
    caso_roto(
        "manifest-first-in-index-only.uos", "error", "UOS-E-001", "§2.1",
        "the index at the end of the ZIP gives `manifest.json` first, and it is the last thing in "
        "the file. Whoever reads the first bytes to know what this is does not find it",
        lambda n, c: None,
    )
    with zipfile.ZipFile(valido) as z:
        (suyo, *resto) = [(i, z.read(i.filename)) for i in z.infolist()]
    with zipfile.ZipFile(destino / "manifest-first-in-index-only.uos", "w") as z:
        for info, crudo in (*resto, suyo):
            z.writestr(info, crudo)
        z.filelist.insert(0, z.filelist.pop())

    # ── lo que se ve con el manifiesto, o sin abrir nada grande ───────────────
    def _otro_corte(doc: dict) -> None:
        otra = hashlib.sha256(b"another slice").hexdigest()
        serie = next(a for a in doc["assets"] if a["id"] == "asset.ct_001")
        serie["parts"][3].update(sha256=otra, pixel_data_sha256=otra)

    caso_roto(
        "referenced-slice-altered.uos", "error", "UOS-E-007", "§3.4.2",
        "the CBCT does not travel, and one slice of its `parts[]` has the hashes of another. The "
        "hash of the whole series no longer comes out of its parts, and the manifest is enough to "
        "see it",
        lambda n, c: _sin_cadena(n, c, _otro_corte), origen=con_gaussianas,
    )
    with zipfile.ZipFile(con_error) as z:
        mordida = next(n for n in z.namelist()
                       if n.startswith("derived/clinical_") and not n.endswith(".meta.json"))
        suyos = Counter(c for (c,) in struct.iter_unpack("<h", z.read("derived/seg_teeth.bin"))
                        if c)
    caso_roto(
        "derived-value-as-layer-1.uos", "error", "UOS-E-017d", "§8",
        "the overjet, which depends on the tooth codes of a model, is under `derived/` and says "
        "that it is layer 1. The layer of the value is the one that counts, so a reader would "
        "take it for something a person signed",
        _otro_json(con_error, mordida, lambda doc: doc["measurements"][0]["provenance"].update(
            regulatory={"layer": 1})),
        origen=con_error,
    )
    with zipfile.ZipFile(valido) as z:
        en_metros = _en_metros(z.read("scene/scene.glb"))
    caso_roto(
        "scene-in-metres.uos", "error", "UOS-E-020", "§5.1, §5.2",
        "the scene is in metres, as glTF asks, and it says so in `uos_units`. Here everything is "
        "in millimetres, so whatever hangs from it comes out a thousand times larger",
        _otro_fichero("scene/scene.glb", en_metros),
    )
    medida = json.dumps({"vertices": {str(c): suyos[c] for c in sorted(suyos)}}).encode()

    def _sin_perdidas(doc: dict) -> None:
        suya = doc["extensions"].pop("uos_fidelity_provenance")
        doc["extensions_used"].remove("uos_fidelity_provenance")
        doc["assets"] = [a for a in doc["assets"] if a["uri"] != suya["uri"]]
        doc["fhir_map"] = {k: v for k, v in doc["fhir_map"].items()
                           if k in {"case", *(a["id"] for a in doc["assets"])}}
        escena = next(a for a in doc["assets"] if a["id"] == "asset.scene")
        doc["assets"].append({
            "id": "asset.tooth_sizes", "kind": "document", "visit": escena["visit"],
            "uri": "measures/tooth_sizes.json", "media_type": "application/json",
            "sha256": hashlib.sha256(medida).hexdigest(), "bytes": len(medida),
            "frame": escena["frame"], "regulatory": {"layer": 2, "clearances": []},
            "derived_from": ["asset.scene", "asset.seg_teeth"]})

    caso_roto(
        "layer-2-made-from-layer-3.uos", "error", "UOS-E-017c", "§3.1",
        "how many vertices each tooth has, counted with the codes a model gave, and it declares "
        "layer 2. What depends on a model is layer 3: outside `derived/` it would stay when the "
        "inference goes. The container has no record of losses, which would say it too",
        lambda n, c: None if n == "metadata/fidelity-provenance.json"
        else _sin_cadena(n, c, _sin_perdidas),
        origen=con_error,
    )
    with zipfile.ZipFile(destino / "layer-2-made-from-layer-3.uos", "a", zipfile.ZIP_STORED) as z:
        z.writestr("measures/tooth_sizes.json", medida)

    for caso in json.loads(FIJOS.read_text(encoding="utf-8"))["cases"]:
        if destino.resolve() != PUBLICADO:
            (destino / caso["file"]).write_bytes((PUBLICADO / caso["file"]).read_bytes())
        indice.append(caso)

    (destino / "expected.json").write_text(
        json.dumps({
            "format": "UOS",
            # ⚠️ Derivada, no escrita a mano. Estuvo en "0.2" mientras el directorio se
            # llamaba `uos-0.3` y los trece contenedores declaraban `uos_version: "0.3"`:
            # nadie lee este campo, asi que nada lo cazo. Va atada al contrato para que no
            # vuelva a pasar, y `scripts/docs_sync.py` lo comprueba.
            "version": UOS_VERSION,
            "note": (
                "Conformance bench. Run your validator over each file and compare with "
                "`expects`. `error` means the container is NOT valid; `warning` that it is "
                "valid and there is something to say; `valid-with-warning` that it is "
                "accepted while ignoring what it does not understand. `code` is the finding "
                "your validator must report. Apart from the warnings that say nothing about a "
                "case (§13.2), which are not listed, a case gives findings of that check only, "
                "and a `valid` one gives none. `section` is the section of the specification that "
                "says so; `distributable`, where given, whether the container reaches "
                "`UOS-Distributable`; and `readings`, where given, are values your reader must "
                "get from the files inside. Every byte is synthetic: there is no patient behind "
                "it."
            ),
            "cases": indice,
        }, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    for f in sorted((destino / "_trabajo").rglob("*"), reverse=True):
        f.unlink() if f.is_file() else f.rmdir()
    (destino / "_trabajo").rmdir()
    return indice


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--destino", type=Path, default=PUBLICADO)
    args = p.parse_args()
    indice = genera(args.destino)
    print(f"banco escrito en {args.destino}", file=sys.stderr)
    for c in indice:
        tam = (args.destino / c["file"]).stat().st_size
        print(f"  {c['expects']:18} {c['file']:34} {tam / 1024:7.1f} KB", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
