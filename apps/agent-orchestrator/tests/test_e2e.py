"""Integración extremo a extremo: **ingesta → fusión → segmentación → exportación**.

Lo que prueba este fichero no es ninguna etapa por separado —para eso están
`test_pipeline.py` y los tests de cada paquete— sino que **el recorrido completo existe**:
un caso entra como ficheros crudos, se convierte en `TwinSnapshot`, se enriquece, y vuelve
a salir como ficheros con el error de reconstrucción **medido**.

Es la prueba que cierra la promesa del brief («el proceso es reversible: el sistema puede
regenerar ficheros directamente desde el Digital Twin»), y la que habría destapado que el
campo gaussiano no era reversible mucho antes de que se notara: el `cbct-agent` restaba el
centroide y lo tiraba, y no había ningún recorrido que volviese a pedirlo.

**Dos cosas son de mentira aquí, y las dos a propósito.**

El *caso* es el sintético de `ingestion_agents.synthetic`, no dato clínico: una arcada
paramétrica con su serie DICOM y su informe. Sirve porque lo que se comprueba aquí es el
**recorrido**, no la anatomía.

El *modelo* de segmentación es `_segmentador`, un doble de test, porque el Point
Transformer necesita GPU y un checkpoint sin versionar. Eso no debilita lo que se prueba:
lo que la integración tiene que demostrar es que la etapa está **atada** —que sus
etiquetas llegan al fichero de salida—, y para eso el origen de las etiquetas da igual.
La calidad del modelo se mide en otro sitio, y no es un test.
"""

from __future__ import annotations

import json
import uuid
import zipfile
from pathlib import Path

import numpy as np
import pytest
from agent_orchestrator import CaseInput, IngestionPipeline
from agent_orchestrator.pipeline import PipelineResult
from core_schemas import ModalityStatus
from export_agents import (
    RENDER_PSNR_BUDGET_DB,
    RENDER_SSIM_BUDGET,
    REVERSIBILITY_BUDGET_MM,
    ExportOutput,
    lee_ply,
)
from ingestion_agents import ArtifactStore, synthetic
from ingestion_agents.mesh_agent import parse_obj, parse_stl
from ingestion_agents.ontology import all_fdi_codes
from uos import read_manifest
from uos.manifiesto import Regulatory

# Fixtures de módulo que se calculan una vez y comparten varios tests: en el CI sus
# consumidores van al mismo trozo para no recalcularlos en cada uno (`conftest.py` raíz).
CI_MISMO_TROZO = ("pipeline_del_recorrido", "con_modelo")


@pytest.fixture(scope="session")
def case_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    # Como se llama la carpeta de una clínica: nada de lo que se exporte puede llevarlo.
    root = tmp_path_factory.mktemp("caso-e2e") / "PEREZ_GOMEZ_MARIA"
    synthetic.write_case(root, spacing=1.2)
    return root


@pytest.fixture
def pipeline(tmp_path: Path) -> IngestionPipeline:
    return IngestionPipeline(
        ArtifactStore(tmp_path / "artifacts"), quarantine_dir=tmp_path / "quarantine"
    )


def _segmentador(fdis: list[str], *, prob: float = 0.99):
    """Doble de test del `Segmenter`: parte el campo en tantas zonas como FDI se pidan.

    Se corta por `x` ordenado para que cada zona salga **conexa**: la agregación por
    componentes descartaría los trozos pequeños y el agente tendría razón al quejarse. El
    índice de clase sale del convenio de `DEFAULT_CODES` (0 = encía, 1..32 = permanentes).
    """
    codigos = [all_fdi_codes().index(f) + 1 for f in fdis]
    n_clases = len(all_fdi_codes()) + 1

    def segmentar(points: np.ndarray) -> np.ndarray:
        clases = np.zeros(len(points), dtype=int)
        for codigo, zona in zip(
            codigos, np.array_split(np.argsort(points[:, 0]), len(codigos)), strict=True
        ):
            clases[zona] = codigo
        p = np.full((len(points), n_clases), (1.0 - prob) / (n_clases - 1))
        p[np.arange(len(points)), clases] = prob
        return np.log(p)

    return segmentar


def _nubes_del_twin(pipeline: IngestionPipeline, resultado) -> tuple[np.ndarray, np.ndarray]:
    """Las dos nubes que la fusión geométrica registra, sacadas del propio twin.

    No un blob sintético registrado contra sí mismo: la malla que ingirió el `mesh-agent`
    contra el campo que sembró el `cbct-agent`. Es el registro que el pipeline existe para
    hacer, y usar cualquier otra cosa dejaría la etapa probada pero no *integrada*.

    El campo vive centrado en el origen, así que se le suma `origin` para llevarlo al
    sistema en el que está la malla — que es exactamente para lo que se guarda.
    """
    snapshot = resultado.snapshot
    malla = pipeline.store.load(snapshot.surface_ref)["positions"].astype(np.float64)
    campo = pipeline.store.load(snapshot.gaussian_field_ref)
    centros = campo["centers"].astype(np.float64) + campo["origin"]
    paso = max(1, len(centros) // 4000)
    return malla[:: max(1, len(malla) // 4000)], centros[::paso]


@pytest.fixture(scope="module")
def pipeline_del_recorrido(tmp_path_factory: pytest.TempPathFactory) -> IngestionPipeline:
    """El `pipeline` sobre cuyo almacén corre `recorrido`, uno por módulo.

    Se comparte porque el recorrido entero —ingesta, fusión, segmentación y los siete
    canales de export— es la misma cuenta con las mismas entradas en cada test que lo pide.
    Es seguro porque nadie escribe en este almacén después del recorrido: los exportadores
    solo hacen `load`, y `ArtifactStore.load` devuelve arrays nuevos en cada llamada. Los
    tests que leen artefactos del recorrido tienen que pedir ESTE pipeline y no `pipeline`,
    que trae un almacén vacío.
    """
    raiz = tmp_path_factory.mktemp("e2e-recorrido")
    return IngestionPipeline(
        ArtifactStore(raiz / "artifacts"), quarantine_dir=raiz / "quarantine"
    )


@pytest.fixture(scope="module")
def con_modelo(pipeline_del_recorrido: IngestionPipeline, case_dir: Path):
    """El pipeline entero, con el modelo de segmentación puesto, y el caso ya ingerido.

    Hacen falta dos objetos `IngestionPipeline` porque el doble de test necesita saber qué
    dientes buscar y eso solo se sabe **después** de leer el informe. Comparten el almacén,
    así que es un único recorrido: el segundo continúa el snapshot del primero, no lo
    reingiere. Con el modelo de verdad la vuelta no haría falta —encuentra lo que hay sin
    que se lo digan—, y es la única costura que este doble introduce.

    Una vez por módulo: nadie muta lo que devuelve (`fuse` y `exportar` construyen
    resultados nuevos) y las entradas son las mismas en cada test.
    """
    pipeline = pipeline_del_recorrido
    ingerido = pipeline.run(CaseInput.from_case_dir(case_dir))
    fdis = sorted({o.region_id for o in ingerido.snapshot.regional})
    completo = IngestionPipeline(
        pipeline.store,
        quarantine_dir=pipeline.quarantine_dir,
        segmenter=_segmentador(fdis),
    )
    return completo, ingerido, fdis


@pytest.fixture(scope="module")
def recorrido(
    con_modelo,
    pipeline_del_recorrido: IngestionPipeline,
    case_dir: Path,
    tmp_path_factory: pytest.TempPathFactory,
):
    """El caso completo: **ingesta → fusión → segmentación → export**.

    Es el recorrido de la issue, con las cuatro fases encadenadas por sus datos y no por
    el orden de las llamadas: la fusión geométrica necesita el campo que sembró la
    ingesta, la segmentación necesita ese mismo campo, y el export necesita las dos.

    Devuelve `(resultado, directorio de salida)`.

    Una vez por módulo, y la salida es de sólo lectura para los tests: el escritor de UOS
    es append-only sobre su destino, así que volver a exportar aquí dejaría un contenedor
    sucesor que leería el test siguiente. Quien necesite escribir lo hace en su `tmp_path`.
    """
    completo, ingerido, _ = con_modelo
    salida = tmp_path_factory.mktemp("e2e-salida") / "export"
    fusionado = completo.fuse(
        ingerido, registration=_nubes_del_twin(pipeline_del_recorrido, ingerido)
    )
    # ⚠️ La malla se pasa por RUTA y no sale del snapshot: UOS referencia el fichero
    # ORIGINAL byte-idéntico, y el artefacto del `mesh-agent` guarda arrays parseados, no
    # los bytes que entraron. Sólo el llamante sabe dónde está el original.
    return completo.exportar(
        fusionado, salida, malla=case_dir / "scan_upper.obj"
    ), salida


# --- el recorrido completo -------------------------------------------------- #
def test_un_caso_entra_como_ficheros_y_sale_como_ficheros(recorrido) -> None:
    """El criterio de aceptación: entrada → export con las métricas en verde."""
    resultado, salida = recorrido

    assert resultado.snapshot is not None
    # Las CUATRO fases, en orden: la ingesta ensambló, la fusión registró, la segmentación
    # etiquetó y ancló el informe, y el export escribió.
    assert [o.modality for o in resultado.outcomes]
    assert any(o.agent.startswith("geometric-fusion-agent") for o in resultado.fusion)
    assert resultado.snapshot.provenance.transform is not None
    assert any(a.agent.startswith("segmentation-agent") for a in resultado.analysis)
    assert any(o.agent.startswith("semantic-fusion-agent") for o in resultado.fusion)
    assert len(resultado.exports) == 7, (
        "malla, campo, compuesto, malla del compuesto, visor, uos y render"
    )
    # ⚠️ El STL del compuesto sale MISSING sobre datos SINTÉTICOS, y es la respuesta
    # correcta: `synthetic.write_case` genera una malla y un campo que describen la
    # misma superficie, o sea una boca sin nada bajo la encía. Sin raíz que el escáner
    # no cubra ya, no hay compuesto que valga la pena imprimir — y el agente lo dice en
    # vez de escribir un STL que sería la malla del escáner con otro nombre. Que este
    # canal se ponga en verde aquí significaría que el sintético empezó a traer raíces,
    # no que el agente mejoró.
    compuesto_stl = next(
        e for e in resultado.exports if e.agent.startswith("composite-mesh-export-agent")
    )
    assert compuesto_stl.status is ModalityStatus.MISSING
    assert "raíz" in (compuesto_stl.detail or "")
    assert all(e.ok for e in resultado.exports if e is not compuesto_stl), [
        e.detail for e in resultado.exports
    ]
    assert resultado.reversible, [
        (e.agent, e.max_deviation_mm, e.psnr_db, e.ssim) for e in resultado.exports
    ]

    stl = resultado.export("export-agent")
    ply = resultado.export("field-export-agent")
    png = resultado.export("render-export-agent")
    assert stl.path.exists() and stl.path.suffix == ".stl"
    assert ply.path.exists() and ply.path.suffix == ".ply"
    assert png.paths and all(p.exists() for p in png.paths)
    # Todo cuelga del directorio que se pidió: un exportador no escribe fuera.
    for p in (stl.path, ply.path, *png.paths):
        assert salida in p.parents


def test_el_gate_humano_avisa_pero_no_bloquea_la_materializacion(recorrido) -> None:
    """Dos cosas distintas que es fácil confundir en un pipeline: **confianza** y
    **reversibilidad**.

    Registrar la malla del escáner contra los vóxeles de tejido duro del CBCT no es
    registrar dos medidas de la misma superficie: sale 0,605 mm sobre un 52,7 % solapado, y
    la fusión lo marca por debajo de su umbral de confianza. Eso es correcto y tiene que
    verse — pero **no impide exportar**, porque el error de reconstrucción es otra cosa: mide
    si el fichero que sale reproduce el twin, no si el twin está bien registrado.

    Si algún día el gate bloqueara la exportación, este test lo diría.
    """
    resultado, _ = recorrido
    assert resultado.hitl_required
    assert any("confianza" in m for m in resultado.hitl_reasons)
    assert resultado.reversible
    # Todo lo que llegó a escribirse está en verde. El STL del compuesto no cuenta
    # porque sobre el sintético no hay raíz que componer: ver el test del recorrido.
    assert all(e.ok for e in resultado.exports if e.status is not ModalityStatus.MISSING)


def test_las_metricas_de_reversibilidad_estan_en_verde(recorrido) -> None:
    """Cada canal con su presupuesto: milímetros para geometría, PSNR/SSIM para imagen."""
    resultado, _ = recorrido
    stl = resultado.export("export-agent")
    ply = resultado.export("field-export-agent")
    png = resultado.export("render-export-agent")

    assert stl.max_deviation_mm is not None and stl.max_deviation_mm < REVERSIBILITY_BUDGET_MM
    assert stl.mean_deviation_mm is not None and stl.mean_deviation_mm <= stl.max_deviation_mm
    # El PLY escribe posiciones en `double`: el ciclo es exacto, no «casi».
    assert ply.max_deviation_mm == 0.0
    assert png.psnr_db is not None and png.psnr_db >= RENDER_PSNR_BUDGET_DB
    assert png.ssim is not None and png.ssim >= RENDER_SSIM_BUDGET


def test_la_geometria_que_sale_es_la_que_entro(recorrido, case_dir: Path) -> None:
    """Sin esto, «reversible» sería una propiedad de los números y no de los ficheros.

    Se comparan las cotas del OBJ original con las del STL regenerado: si el recorrido
    perdiese un eje, lo espejase o lo escalase, las métricas internas podrían seguir en
    verde —cada agente mide contra lo que él mismo escribió— y esto no.
    """
    resultado, _ = recorrido
    original = np.asarray(parse_obj(case_dir / "scan_upper.obj")["positions"], dtype=np.float64)
    regenerado = np.asarray(
        parse_stl(resultado.export("export-agent").path)["positions"], dtype=np.float64
    )
    assert np.abs(np.ptp(regenerado, axis=0) - np.ptp(original, axis=0)).max() < 1e-3
    assert np.abs(regenerado.mean(0) - original.mean(0)).max() < 1e-3


def test_el_campo_exportado_vuelve_a_coordenadas_del_cbct(
    recorrido, pipeline_del_recorrido
) -> None:
    """El `origin` del artefacto tiene que sobrevivir al recorrido entero.

    Es lo que faltaba: el `cbct-agent` centraba el campo y **tiraba** el desplazamiento, así
    que ningún fichero exportado podía volver a las coordenadas del CBCT. Aquí se comprueba
    sobre el recorrido, no sobre el agente aislado.
    """
    resultado, _ = recorrido
    arrays = pipeline_del_recorrido.store.load(resultado.snapshot.gaussian_field_ref)
    assert "origin" in arrays and "hu_range" in arrays

    leido = lee_ply(resultado.export("field-export-agent").path)
    centrado = np.column_stack([leido["x"], leido["y"], leido["z"]])
    mundo = centrado + arrays["origin"]
    assert np.abs(centrado.mean(0)).max() < 1e-3, "el PLY sale en el marco del twin"
    assert np.abs(mundo.mean(0) - arrays["origin"]).max() < 1e-3


def test_las_etiquetas_de_diente_llegan_hasta_el_fichero(
    recorrido, con_modelo, pipeline_del_recorrido
) -> None:
    """La segmentación no es una etapa suelta: lo que infiere tiene que **salir**.

    Es el mismo fallo que el centroide tirado, en otra magnitud. Cada etapa por su cuenta
    pasaba: el `segmentation-agent` etiquetaba y guardaba `region_id` en el artefacto, y el
    `field-export-agent` escribía un PLY correcto —sin la columna—. Solo el recorrido
    entero enseña que el único conocimiento anatómico del pipeline se perdía al escribir, y
    que quien abriese el fichero tendría que volver a segmentar para recuperarlo.
    """
    resultado, _ = recorrido
    _, _, fdis = con_modelo

    # 1. La etapa corrió y encontró los dientes que cita el informe.
    seg = next(a for a in resultado.analysis if a.agent.startswith("segmentation-agent"))
    assert sorted(seg.detected) == fdis

    # 2. El campo del twin quedó etiquetado. Es el artefacto **nuevo** que emitió la
    #    segmentación, no el que sembró la ingesta: el almacén es el mismo.
    campo = pipeline_del_recorrido.store.load(resultado.snapshot.gaussian_field_ref)
    assert "region_id" in campo

    # 3. Y esas etiquetas están en el PLY, no solo en el almacén.
    leido = lee_ply(resultado.export("field-export-agent").path)
    assert "region_id" in leido
    assert np.array_equal(leido["region_id"], campo["region_id"])
    assert sorted(str(c) for c in np.unique(leido["region_id"]) if c > 0) == fdis


def test_la_segmentacion_no_rompe_la_reversibilidad(recorrido) -> None:
    """Etiquetar es aditivo: el campo que sale sigue siendo el que entró.

    La etapa reescribe `gaussian_field_ref` apuntando a un artefacto nuevo, así que lo que
    se exporta ya **no** es el blob que sembró la ingesta. Si por el camino se reordenaran
    las gaussianas o se perdiera `origin`, las métricas de geometría lo dirían aquí.
    """
    resultado, _ = recorrido
    ply = resultado.export("field-export-agent")
    assert ply.max_deviation_mm == 0.0
    assert resultado.reversible


# --- lo que el recorrido tiene que declarar en vez de esconder -------------- #
def test_sin_snapshot_no_se_exporta_y_se_dice(pipeline, case_dir: Path, tmp_path: Path) -> None:
    """Sin CBCT no hay twin, y sin twin no hay nada que materializar."""
    caso = CaseInput(acquisition_id="acq-sin-cbct", mesh=case_dir / "scan_upper.obj")
    resultado = pipeline.run(caso)
    assert resultado.snapshot is None

    fuera = pipeline.exportar(resultado, tmp_path / "export")
    assert fuera.exports == []
    assert not fuera.reversible, "no se puede afirmar reversible sin haber exportado"
    assert any("no hay snapshot" in m for m in fuera.hitl_reasons)


def test_sin_cbct_el_caso_sale_con_lo_demas_si_se_pide(tmp_path: Path, case_dir: Path) -> None:
    """Un CBCT que no se podía cargar se llevaba por delante el escaneo, las fotos y el informe, que
    estaban bien. Ningún canal se rompe por no tener campo, y la compuerta dice que falta."""
    tubo = IngestionPipeline(
        ArtifactStore(tmp_path / "artifacts"), admite_sin_cbct=True,
        segmenter_factory=lambda _: pytest.fail("no hay campo que segmentar"))
    malla = case_dir / "scan_upper.obj"
    (roto := tmp_path / "roto").mkdir()
    (roto / "corte.dcm").write_bytes(b"a medias")
    for cbct, porque in ((None, "no lo trae"), (roto, "no se ha podido cargar")):
        r = tubo.run(CaseInput(acquisition_id="acq-1", patient_id="P-1", mesh=malla, cbct=cbct,
                               reports=[case_dir / "informe.txt"]))
        assert r.snapshot.gaussian_field_ref is None and r.snapshot.regional
        assert f"El caso sale sin CBCT, porque {porque}: no lleva densidad ni raíces." in (
            r.hitl_reasons)
        fin = tubo.exportar(tubo.fuse(r, malla=malla), tmp_path / porque, malla=malla, cbct=cbct)
        salen = {e.agent.split("@")[0] for e in fin.exports if e.ok}
        assert salen == {"export-agent", "uos-export-agent"} and fin.reversible
        assert {e.status for e in fin.exports if not e.ok} == {ModalityStatus.MISSING}
        assert read_manifest(fin.export("uos-export-agent").path).frames == []
    # Sin escaneo tampoco hay caso que sacar.
    assert tubo.run(CaseInput(acquisition_id="acq-1")).snapshot is None


def test_un_caso_sin_malla_exporta_el_campo_igualmente(
    pipeline, case_dir: Path, tmp_path: Path
) -> None:
    """Los seis canales son independientes: que falte uno no tumba a los otros.

    Y la ausencia de malla es `MISSING`, no `FAILED`: una adquisición puede ser solo CBCT y
    eso no dice nada malo del fichero que sí se escribió.
    """
    resultado = pipeline.run(CaseInput(acquisition_id="acq-solo-cbct", cbct=case_dir / "cbct"))
    fuera = pipeline.exportar(resultado, tmp_path / "export")

    stl = fuera.export("export-agent")
    assert stl.status is ModalityStatus.MISSING and stl.path is None
    assert fuera.export("field-export-agent").ok
    assert fuera.export("render-export-agent").ok
    assert fuera.reversible, "los canales que sí corrieron cumplen su presupuesto"
    assert not any("export-agent" in m for m in fuera.hitl_reasons), (
        "que no haya malla no es motivo de revisión humana"
    )


def test_un_caso_SIN_REGISTRAR_escribe_su_uos_sin_nada_del_CBCT(
    pipeline, case_dir: Path, tmp_path: Path
) -> None:
    """Escáner y CBCT, y nadie los ha alineado: sale el caso, y el CBCT se queda fuera.

    ⚠️ La serie ya se quedaba fuera y el campo de densidad no. Su marco no conecta con el
    canónico, el manifiesto no validaba y se perdía el contenedor entero, con la malla, las
    fotos y la capa clínica dentro, que estaban bien.
    """
    from uos import read_manifest, validate

    resultado = pipeline.run(CaseInput(
        acquisition_id="acq-sin-registrar", reports=[case_dir / "informe.txt"],
        mesh=case_dir / "scan_upper.obj", cbct=case_dir / "cbct",
    ))
    fuera = pipeline.exportar(
        resultado, tmp_path / "export", render=False,
        malla=case_dir / "scan_upper.obj", cbct=case_dir / "cbct",
        informes=[case_dir / "informe.txt"],
        # El campo ajustado vive en el mismo marco que la semilla: tampoco cabe.
        campo_ajustado=resultado.snapshot.gaussian_field_ref,
        campo_ajustado_descriptor={"profile": "uos-twin-fitted/1.0"},
    )

    uos = fuera.export("uos-export-agent")
    assert uos.ok, uos.detail
    assert validate(uos.path).valid
    m = read_manifest(uos.path)
    assert {a.id for a in m.assets} >= {"asset.scene", "asset.ios"}
    assert all(a.frame == m.canonical_frame.id for a in m.assets), "nada del CBCT"
    assert m.registrations == [] and m.frames == [], "ni un marco que nadie usa"

    # Y quien lo reciba tiene que saberlo por el fichero, no por la consola de quien lo hizo.
    def lo_dice(textos: list[str]) -> bool:
        return any("el CBCT NO viaja" in x and "la serie DICOM" in x
                   and "el campo de densidad" in x for x in textos)

    assert lo_dice(fuera.hitl_reasons), fuera.hitl_reasons
    with zipfile.ZipFile(uos.path) as z:
        assert lo_dice(json.loads(z.read("clinical/observations.json"))["review"]["reasons"])
        cadena = json.loads(z.read("provenance/chain.json"))["links"]
    assert "the density field (not registered)" in cadena[-1]["note"], cadena


def test_solo_gaussianas_y_SIN_REGISTRAR_no_escribe_un_uos_vacio(
    pipeline, case_dir: Path, tmp_path: Path
) -> None:
    """La malla se queda fuera porque se pidió y el campo porque no se sabe dónde va. Lo que
    quedaba era un contenedor válido, en verde y sin nada que ver."""
    resultado = pipeline.run(CaseInput(
        acquisition_id="acq-vacio", mesh=case_dir / "scan_upper.obj", cbct=case_dir / "cbct",
    ))
    fuera = pipeline.exportar(
        resultado, tmp_path / "export", render=False, sin_malla=True,
        malla=case_dir / "scan_upper.obj", cbct=case_dir / "cbct",
    )

    uos = fuera.export("uos-export-agent")
    assert uos.status is ModalityStatus.MISSING, uos.detail
    assert "ni malla ni gaussianas" in uos.detail
    assert not list(tmp_path.rglob("*.uos*"))
    assert any("el CBCT NO viaja" in x for x in fuera.hitl_reasons)
    assert any("no se escribe el .uos" in x for x in fuera.hitl_reasons), "y se dice"


@pytest.mark.parametrize("relativa", [False, True], ids=["ruta_absoluta", "ruta_relativa"])
@pytest.mark.parametrize("nombre", ["Ana Ejemplo Prueba", "Núñez, Ana O'Ejemplo: \"2\"\xa0b"])
def test_el_nombre_del_paciente_no_esta_DENTRO_de_nada_de_lo_que_se_exporta(
    pipeline, case_dir: Path, tmp_path: Path, monkeypatch, nombre: str, relativa: bool
) -> None:
    """⚠️ Un motivo de revisión cita el fichero que falló, y la carpeta de una clínica se llama
    como el paciente. Una foto que no se podía abrir metía su nombre dentro de un `.uos` que se
    declaraba seudonimizado. Quien exporta sí ve la ruta: es quien tiene que arreglarlo.

    Como lo llama `caso_completo.py`: los ficheros de fuera se llaman como la carpeta.
    """
    import shutil

    shutil.copytree(case_dir, tmp_path / nombre)
    monkeypatch.chdir(tmp_path)
    carpeta = Path(nombre) if relativa else tmp_path / nombre
    foto = carpeta / f"{nombre} frontal.jpg"
    foto.write_bytes(b"no soy una foto")
    resultado = pipeline.run(CaseInput(
        acquisition_id="acq-nombre", reports=[carpeta / "informe.txt"],
        mesh=carpeta / "scan_upper.obj", cbct=carpeta / "cbct", images=[foto],
    ))
    # Sin pasar la foto: que el nombre no salga no puede depender de quien llama.
    fuera = pipeline.exportar(
        resultado, tmp_path / "export", nombre=nombre, render=False,
        malla=carpeta / "scan_upper.obj", cbct=carpeta / "cbct",
        informes=[carpeta / "informe.txt"],
    )

    uos = fuera.export("uos-export-agent")
    assert uos.ok, uos.detail
    assert any("frontal.jpg" in x for x in fuera.hitl_reasons), "quien exporta sí la ve"
    with zipfile.ZipFile(uos.path) as z:
        motivos = json.loads(z.read("clinical/observations.json"))["review"]["reasons"]
        dentro = {n: z.read(n) for n in z.namelist()}
    assert any("image file" in x and "(ruta omitida)" in x for x in motivos), motivos
    # Y lo demás que se escribe: el paquete del visor, los STL y los PLY se comparten igual.
    dentro |= {str(f): f.read_bytes() for f in (tmp_path / "export").rglob("*") if f.is_file()}
    trozos = {"Núñez", "N\\u00fa\\u00f1ez", "Ejemplo", "Ana "}
    assert not [(n, t) for n, crudo in dentro.items() for t in trozos if t.encode() in crudo]


def test_el_paquete_del_visor_no_dice_donde_estaba_el_almacen(
    case_dir: Path, tmp_path: Path, monkeypatch
) -> None:
    """Con la salida dentro de la carpeta del paciente, esa ruta lleva su nombre."""
    from dataclasses import replace

    monkeypatch.chdir(tmp_path)
    almacen = ArtifactStore(Path("Ana Ejemplo/sal/artifacts"))
    pipeline = IngestionPipeline(almacen, quarantine_dir=tmp_path / "quarantine")
    resultado = pipeline.run(CaseInput.from_case_dir(case_dir))
    aviso = f"Referencia colgante: sha256:0 no está en {almacen.root}"
    pipeline.exportar(replace(resultado, hitl_reasons=[aviso]), tmp_path / "export", render=False)
    escritos = [f.read_bytes() for f in (tmp_path / "export").rglob("*") if f.is_file()]
    assert any(b"Referencia colgante" in x for x in escritos)
    assert not any(b"Ejemplo" in x for x in escritos)


def test_un_twin_parcial_llega_marcado_hasta_los_ficheros(
    pipeline, case_dir: Path, tmp_path: Path
) -> None:
    """El invariante del ADR 001, comprobado de punta a punta y no por agente.

    La foto tiene que estar **corrupta**, no ausente: un fichero que no existe es `MISSING`
    y eso es normal —una adquisición puede no traer fotos—. Lo que hace parcial a un twin es
    que una modalidad se intentara y reventara.
    """
    rota = tmp_path / "foto-corrupta.png"
    rota.write_bytes(b"\x89PNG\r\n\x1a\n" + b"esto no es un PNG")
    caso = CaseInput(
        acquisition_id="acq-parcial",
        cbct=case_dir / "cbct",
        mesh=case_dir / "scan_upper.obj",
        images=[rota],
    )
    resultado = pipeline.run(caso)
    assert any(i.status is ModalityStatus.FAILED for i in resultado.snapshot.ingestion)

    fuera = pipeline.exportar(resultado, tmp_path / "export")
    assert fuera.hitl_required
    assert any("parcial" in m for m in fuera.hitl_reasons)
    # Y lo dice dentro del fichero, que es lo que sobrevive a sacarlo del sistema.
    assert b"PARCIAL" in fuera.export("export-agent").path.read_bytes()[:80]


def test_exportar_no_muta_el_resultado_de_entrada(
    recorrido, pipeline_del_recorrido, tmp_path: Path
) -> None:
    """Mismo contrato que `fuse`: devuelve uno nuevo."""
    resultado, _ = recorrido
    antes = len(resultado.exports)
    otro = pipeline_del_recorrido.exportar(resultado, tmp_path / "otra-salida")
    assert len(resultado.exports) == antes
    assert len(otro.exports) == antes + 7


def test_el_render_se_puede_desactivar(pipeline, case_dir: Path, tmp_path: Path) -> None:
    """Es el canal más caro; quien solo quiera geometría no debería pagarlo."""
    resultado = pipeline.run(CaseInput.from_case_dir(case_dir))
    fuera = pipeline.exportar(resultado, tmp_path / "export", render=False)
    assert len(fuera.exports) == 6
    assert fuera.export("render-export-agent") is None
    assert fuera.reversible


def test_el_marco_de_la_malla_se_puede_elegir(pipeline, case_dir: Path, tmp_path: Path) -> None:
    """`frame="twin"` sin fusión previa falla declarando, no escribe en el marco equivocado."""
    resultado = pipeline.run(CaseInput.from_case_dir(case_dir))
    fuera = pipeline.exportar(resultado, tmp_path / "export", marco_malla="twin")

    stl = fuera.export("export-agent")
    assert stl.status is ModalityStatus.FAILED
    assert not fuera.reversible
    assert any("falló al exportar" in m for m in fuera.hitl_reasons)
    # Y los otros dos canales siguen adelante.
    assert fuera.export("field-export-agent").ok


def test_la_fusion_desbloquea_el_marco_del_twin(pipeline, case_dir: Path, tmp_path: Path) -> None:
    """Las tres fases atadas por una dependencia real, no por el orden de las llamadas.

    Es el test que de verdad prueba la *integración*: exportar en el sistema del CBCT
    necesita la `RigidTransform` que **solo** escribe la fusión geométrica. Sin esa etapa el
    canal de malla falla declarando (test de arriba); con ella, sale. Si alguien
    desconectara la fusión del recorrido, esto se pondría rojo aunque cada etapa siguiera
    pasando sus propios tests.
    """
    ingerido = pipeline.run(CaseInput.from_case_dir(case_dir))
    fusionado = pipeline.fuse(ingerido, registration=_nubes_del_twin(pipeline, ingerido))
    assert fusionado.snapshot.provenance.transform is not None

    fuera = pipeline.exportar(fusionado, tmp_path / "export", marco_malla="twin")
    stl = fuera.export("export-agent")
    assert stl.ok, stl.detail
    assert stl.frame == "twin"
    assert stl.within_budget, stl.max_deviation_mm


def test_la_ficha_llega_al_contenedor(pipeline, case_dir: Path, tmp_path: Path) -> None:
    """La firma de `exportar` es una lista a mano: lo que no se añade ahí se pierde."""
    import json
    import zipfile

    from core_schemas import RecordEntry
    from uos import Record

    ficha = Record(schema="uos-record/1.0", purpose="treatment", consent=["treatment"],
                   entries=[RecordEntry(field="allergy", status="absent")])
    ingerido = pipeline.run(CaseInput.from_case_dir(case_dir))
    fuera = pipeline.exportar(
        pipeline.fuse(ingerido, registration=_nubes_del_twin(pipeline, ingerido)),
        tmp_path / "export", render=False, malla=case_dir / "scan_upper.obj", ficha=ficha)

    uos = fuera.export("uos-export-agent")
    assert uos.ok, uos.detail
    with zipfile.ZipFile(uos.path) as z:
        entradas = json.loads(z.read("clinical/record.json"))["entries"]
    assert ("allergy", "absent") in {(e["field"], e["status"]) for e in entradas}
    assert any("a la ficha le falta, para `treatment`" in x for x in fuera.hitl_reasons)


def test_la_malla_reconstruida_no_decide_si_el_recorrido_es_reversible() -> None:
    """Dos preguntas distintas que comparten unidad, y que juntarlas rompía el gate.

    Los canales que re-materializan lo que entró miden el viaje de ida y vuelta: su
    desviación responde «¿sale lo que metí?» y el presupuesto de 0,1 mm del brief va
    sobre eso. El `composite-mesh-export-agent` escribe geometría que **no entró** —la
    raíz, que ninguna otra medida cubre— y su número responde a otra cosa: cuánto se
    aleja el reconstructor de la superficie escaneada allí donde hay con qué comparar.

    Medidas en el mismo cajón, el recorrido entero salía en rojo por 0,37 mm de una
    superficie que nadie había medido antes, mientras los canales que sí prometen
    reversibilidad daban 0,000000 mm. Esto no es dejar pasar un número feo: es la misma
    razón por la que el visor tampoco cuenta.
    """
    reconstruida = ExportOutput(
        agent="composite-mesh-export-agent@0.1.0",
        status=ModalityStatus.OK,
        format="stl",
        max_deviation_mm=0.371742,  # el valor real medido sobre un caso clínico
    )
    medido = ExportOutput(
        agent="export-agent@0.1.0",
        status=ModalityStatus.OK,
        format="stl",
        max_deviation_mm=0.0,
    )

    assert not reconstruida.within_budget, "el presupuesto sigue siendo 0,1 mm"
    assert PipelineResult(snapshot=None, exports=[medido, reconstruida]).reversible
    # Y el canal que SÍ promete reversibilidad sigue pudiendo tumbarlo.
    fuera = ExportOutput(
        agent="export-agent@0.1.0", status=ModalityStatus.OK, format="stl",
        max_deviation_mm=0.5,
    )
    assert not PipelineResult(snapshot=None, exports=[fuera, reconstruida]).reversible


# --- el contenedor no se contradice a si mismo ------------------------------- #
def _verificador():
    """`scripts/verifica_contenedor.py`, que no es un paquete instalado."""
    import importlib.util
    from pathlib import Path as _P

    ruta = _P(__file__).resolve().parents[3] / "scripts" / "verifica_contenedor.py"
    spec = importlib.util.spec_from_file_location("verifica_contenedor", ruta)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_el_uos_del_caso_sintetico_no_se_CONTRADICE(recorrido) -> None:
    """El `.uos` de referencia del CI: cada afirmación del manifiesto, contra los bytes.

    ⚠️ **Por qué hace falta además del validador.** El validador comprueba el CONTRATO —ZIP
    bien formado, hashes, grafo de marcos, `derived/` en Layer 3— y todo eso puede estar
    perfecto mientras un descriptor afirma algo que su fichero no sostiene. Pasó ocho veces
    en un día sobre código que llevaba semanas escrito: `units: "mm"` sobre un PLY
    normalizado (la nube salía 32 veces más pequeña), `n_primitives` con el número de otro
    campo, la cabecera del PLY con bytes no-ASCII.

    Ninguna es una violación del contrato: son **afirmaciones falsas dentro de un
    contenedor válido**, y solo se ven comparando el manifiesto con los bytes.

    Corre sobre el caso SINTÉTICO a propósito: los `.uos` con dato clínico no se versionan,
    así que el CI no tendría ninguno contra el que ejecutarlo. Éste lo genera
    `synthetic.write_case` en cada ejecución.
    """
    resultado, salida = recorrido
    uos = next(salida.glob("*.uos"), None)
    if uos is None:  # pragma: no cover - el canal de UOS puede no estar disponible
        pytest.skip("el recorrido no produjo un .uos")
    fallos = _verificador().verifica(uos)
    assert fallos == [], "el contenedor se contradice:\n  · " + "\n  · ".join(fallos)


def test_el_campo_ajustado_declara_TODAS_las_columnas_que_trae(
    con_modelo, pipeline_del_recorrido, case_dir: Path, tmp_path: Path
) -> None:
    """⚠️ Pasaba en un contenedor real: el campo ajustado de un caso segmentado lleva
    `region_id` en sus bytes y su `.gs.json` no lo decía, porque las columnas las describía
    quien llama —que solo conoce las del ajuste— y no el fichero."""
    import json
    import zipfile

    completo, ingerido, _ = con_modelo
    fusionado = completo.fuse(
        ingerido, registration=_nubes_del_twin(pipeline_del_recorrido, ingerido)
    )
    conocidas = ("x", "y", "z", "scale_0", "scale_1", "scale_2",
                 "rot_0", "rot_1", "rot_2", "rot_3", "density")
    fuera = completo.exportar(
        fusionado, tmp_path / "export", render=False, malla=case_dir / "scan_upper.obj",
        campo_ajustado=fusionado.snapshot.gaussian_field_ref,
        campo_ajustado_descriptor={
            "profile": "uos-twin-fitted/1.0", "units": "mm",
            "n_primitives": 7,  # el de quien llama no vale: se cuentan las del fichero
            "columns": [{"name": c, "meaning": "FITTED"} for c in conocidas],
        },
    )

    uos = fuera.export("uos-export-agent")
    assert uos.ok, uos.detail
    assert _verificador().verifica(uos.path) == []
    with zipfile.ZipFile(uos.path) as z:
        descriptor = json.loads(z.read("derived/field_fit.gs.json"))
        # El compuesto se escribe al lado. Lo que lleva ya va dentro, en el campo y en la malla.
        assert not [n for n in z.namelist() if "composite" in n]
    assert (tmp_path / "export" / f"{fusionado.snapshot.acquisition_id}-compuesto.ply").exists()
    assert descriptor["n_primitives"] == fusionado.snapshot.n_primitives
    columnas = descriptor["columns"]
    assert [c["name"] for c in columnas] == [*conocidas, "region_id"]
    assert all(c["meaning"] == "FITTED" for c in columnas[:-1]), "lo que dijo quien llama"
    assert columnas[-1]["measured"] is False and columnas[-1]["vocabulary"] == "ISO-3950"
    assert descriptor["generated"] and descriptor["regulatory"]["layer"] == 3
    assert descriptor["model"]["version"] is None


def test_el_uos_del_recorrido_no_lleva_el_FDI_dentro_de_ninguna_capa(recorrido) -> None:
    """B-1: ninguna capa de `scene/` lleva el código FDI dentro. Sobre los bytes del ZIP.

    ⚠️ **La primera pasada de B-1 se quedó corta y esto es lo que lo destapó.** Se quitó
    la partición por diente de `scene/scene.glb` y su `_REGION_ID`, que son las dos formas
    que la revisión externa nombró — porque revisó la especificación, no un contenedor
    nuestro. Al abrir uno de verdad apareció `scene/field.ply` con una columna `region_id`: el
    mismo código FDI, la misma Layer 3, otro fichero declarado Layer 1.

    Este test mira **todas** las capas y no solo la que se arregló, que es la diferencia
    entre corregir un fallo y corregir su clase.
    """
    import zipfile

    _, salida = recorrido
    uos = next(salida.glob("*.uos"), None)
    if uos is None:  # pragma: no cover - el canal de UOS puede no estar disponible
        pytest.skip("el recorrido no produjo un .uos")

    z = zipfile.ZipFile(uos)
    con_fdi = []
    for n in z.namelist():
        if not n.startswith("scene/"):
            continue
        if n.endswith(".ply"):
            cab = z.read(n).split(b"end_header")[0].decode("ascii", "replace")
            if any(lin.startswith("property ") and lin.split()[-1] == "region_id"
                   for lin in cab.splitlines()):
                con_fdi.append(n)
        elif n.endswith(".glb"):
            if b"uos_fdi" in z.read(n) or b"_REGION_ID" in z.read(n):
                con_fdi.append(n)
    assert con_fdi == [], (
        "estas capas de scene/ llevan el codigo FDI dentro y son Layer 1: "
        + ", ".join(con_fdi)
    )

    # Y no se ha perdido: sigue viajando, en el plano que SI se puede quitar.
    assert any(n.startswith("derived/seg_") for n in z.namelist()), (
        "se quito el FDI de las capas y no quedo en derived/: eso no es relocalizar, "
        "es borrar"
    )


def test_el_uos_declara_PHI_por_lo_que_lleva_y_no_por_lo_que_hace(recorrido) -> None:
    """B-3: `phi_state` es una afirmación sobre el contenido, no sobre el pipeline.

    ⚠️ **Seudonimizar el identificador no seudonimiza el contenedor.** El pipeline
    sustituye el `patient_id` del DICOM por un HMAC, y eso es correcto para las
    ETIQUETAS. Pero si viaja una capa gaussiana `measured` del CBCT, lleva tejido blando
    y de ella se reconstruye una superficie facial — «imagen comparable» a una fotografía
    de cara completa bajo HIPAA Safe Harbor, dato biométrico bajo el RGPD. Declarar
    `pseudonymized` ahí sería afirmar algo que el propio contenido desmiente.

    Lo que este test fija es que el estado se **calcula** desde lo que se lleva dentro y
    que el motivo sube al gate, no que valga uno concreto: el día que se implemente el
    defacing, el mismo contenedor podrá declarar `pseudonymized` con verdad.
    """
    import json
    import zipfile

    _, salida = recorrido
    uos = next(salida.glob("*.uos"), None)
    if uos is None:  # pragma: no cover - el canal de UOS puede no estar disponible
        pytest.skip("el recorrido no produjo un .uos")

    m = json.loads(zipfile.ZipFile(uos).read("manifest.json"))
    assert m["deidentification"] is not None, (
        "declarar un phi_state sin decir qué medidas lo produjeron no se puede comprobar"
    )
    assert m["deidentification"]["profile"].startswith("DICOM PS3.15")
    # Y no se declara una opción que no se ejecuta: eso es lo que un auditor lee como
    # garantía. El defacing no está implementado, así que la lista va vacía.
    assert "CleanRecognizableVisualFeatures" not in m["deidentification"]["options"]
    assert m["phi_state"] == "identified", (
        "lleva densidad medida del CBCT sin limpiar rasgos y aun así dice estar "
        "seudonimizado"
    )


def test_el_campo_declara_su_UMBRAL_y_no_finge_unidades_Hounsfield(recorrido) -> None:
    """D-8 y D-7, sobre los bytes del contenedor.

    ⚠️ **D-8: «una primitiva por vóxel ocupado» esconde una decisión.** Ocupado implica un
    umbral de densidad, y ese umbral decide QUÉ TEJIDO aparece — subirlo borra dentina
    antes que esmalte. El descriptor declaraba `measured: true` y el submuestreo, y callaba
    el umbral: eso es aplicar al revés la regla del silencio, porque afirma que el campo es
    la medida cuando es la medida por encima de un corte que alguien eligió.

    ⚠️ **D-7: un CBCT no mide unidades Hounsfield.** Sus grises dependen del equipo, del
    campo de visión y de la posición dentro del volumen. El descriptor publicaba el error
    del ajuste como «±N HU», que le da al número una autoridad que no tiene.
    """
    import json
    import zipfile

    _, salida = recorrido
    uos = next(salida.glob("*.uos"), None)
    if uos is None:  # pragma: no cover - el canal de UOS puede no estar disponible
        pytest.skip("el recorrido no produjo un .uos")

    z = zipfile.ZipFile(uos)
    descriptores = [n for n in z.namelist() if n.endswith(".gs.json")]
    assert descriptores, "el contenedor no lleva ninguna capa gaussiana descrita"

    for n in descriptores:
        d = json.loads(z.read(n))
        sub = d.get("subsampling")
        if sub is not None:
            assert "method" in sub, f"{n}: submuestrea y no dice con qué método"
            if "occupancy" in sub:
                assert sub["occupancy"]["unit"] != "HU", (
                    f"{n}: llama HU a los grises de un CBCT sin calibrar"
                )
        # Y en ningún sitio se declara un error en HU.
        crudo = json.dumps(d, ensure_ascii=False)
        assert " HU)" not in crudo, f"{n}: publica un error en unidades Hounsfield"


def test_la_matriz_del_nodo_GS_es_la_REGISTRACION_traspuesta(recorrido, tmp_path: Path) -> None:
    """T-3 punto 12: glTF guarda las matrices por COLUMNAS y el manifiesto por FILAS.

    ⚠️ **Confundirlas no revienta nada.** Coloca la nube girada y espejada, con muy buen
    aspecto, en el visor de otro. El §5.2 declara normativo que la `matrix` de un nodo
    colgado del canónico codifique la registración que lleva su frame allí, y esa afirmación
    vivía sólo en el código del escritor: al leer no la comprobaba nadie.

    Vive aquí y no en los tests del paquete porque hace falta un contenedor con capas
    gaussianas en el frame del CBCT, y el del recorrido las tiene.
    """
    import json
    import struct
    import zipfile

    import numpy as np
    from uos import validate

    _, salida = recorrido
    uos = next(salida.glob("*.uos"), None)
    if uos is None:  # pragma: no cover - el canal de UOS puede no estar disponible
        pytest.skip("el recorrido no produjo un .uos")

    with zipfile.ZipFile(uos) as z:
        entradas = [(i, z.read(i.filename)) for i in z.infolist()]

    # En el `tmp_path` del test y no en `salida`, que es compartida: los demás buscan
    # el contenedor con `salida.glob("*.uos")` y podrían dar con éste.
    girada = tmp_path / "girada.uos"
    tocados = 0
    with zipfile.ZipFile(girada, "w", zipfile.ZIP_STORED) as z:
        for info, crudo in entradas:
            if info.filename == "scene/scene.glb":
                largo = struct.unpack_from("<I", crudo, 12)[0]
                doc = json.loads(crudo[20:20 + largo])
                for nodo in doc.get("nodes", []):
                    if "matrix" in nodo and (nodo.get("extras") or {}).get("uos_gs_uri"):
                        mm = np.asarray(nodo["matrix"], dtype=np.float64).reshape(4, 4)
                        nodo["matrix"] = [float(x) for x in mm.T.ravel()]
                        tocados += 1
                cab = json.dumps(doc).encode()
                cab += b" " * (-len(cab) % 4)
                binario = crudo[20 + largo:]
                crudo = (struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(cab) + len(binario))
                         + struct.pack("<II", len(cab), 0x4E4F534A) + cab + binario)
            z.writestr(info, crudo)

    assert tocados, "el contenedor del recorrido no trae nodos GS con matriz"
    inf = validate(girada)
    assert not inf.valid
    assert any("traspuesta" in e for e in inf.errors), inf.errors


def test_una_segmentacion_y_su_sidecar_dicen_el_mismo_regimen(recorrido) -> None:
    """El sidecar llevaba `status` y `jurisdictions`, que la norma sustituyó por `clearances`:
    un estado sin decir ante qué regulador no significa nada."""
    _, salida = recorrido
    contenedor = next(salida.glob("*.uos"))
    segmentaciones = [a for a in read_manifest(contenedor).assets if a.kind == "derived_seg"]
    assert segmentaciones
    with zipfile.ZipFile(contenedor) as z:
        for a in segmentaciones:
            dicho = json.loads(z.read(a.sidecar_uri))["regulatory"]
            assert Regulatory.model_validate(dicho) == a.regulatory
            assert dicho["clearances"][0]["jurisdiction"] == "EU"


def test_nada_de_lo_exportado_lleva_el_nombre_de_la_carpeta(recorrido, case_dir: Path) -> None:
    """Iba en claro en la cabecera de los PLY —también en los de dentro del `.uos`— y sin sal
    en el `case_id`, donde basta con probar nombres para saber de quién es el caso."""
    _, salida = recorrido
    escritos = [p for p in salida.rglob("*") if p.is_file()]
    contenedor = next(p for p in escritos if p.suffix == ".uos")
    for p in escritos:  # el `.uos` no comprime sus entradas: sus bytes son los de dentro
        assert case_dir.name not in p.name
        assert case_dir.name.encode() not in p.read_bytes(), p.name
    sin_sal = uuid.uuid5(uuid.NAMESPACE_URL, case_dir.name)
    assert read_manifest(contenedor).case_id != f"urn:uuid:{sin_sal}"


def test_el_uos_del_recorrido_no_lleva_NINGUN_original(recorrido) -> None:
    """Ningún fichero de proveedor viaja dentro del contenedor que emite el orquestador.

    ⚠️ **El agente de UOS ya lo tenía probado, y aun así salió mal.** `uos.agente` emite
    el perfil sin originales por defecto y tres tests suyos lo exigen; pero el
    orquestador reenviaba `sin_originales` con **su propio** `= False` en la firma, y ese
    defecto duplicado ganaba. El contenedor del caso clínico salió con el STL del
    escáner, nueve fotografías del paciente y tres informes dentro —216 MB— mientras
    cada test del agente seguía en verde.

    De ahí que este test viva AQUÍ y mire los bytes del ZIP: probar la pieza no prueba
    el montaje. Lo que se comprueba es la afirmación del formato, no la de una función.
    """
    import zipfile

    _, salida = recorrido
    uos = next(salida.glob("*.uos"), None)
    if uos is None:  # pragma: no cover - el canal de UOS puede no estar disponible
        pytest.skip("el recorrido no produjo un .uos")

    # Las extensiones de los ficheros tal y como los entrega un proveedor. `.ply` y
    # `.glb` NO están: son lo que producimos nosotros —el campo gaussiano y la escena
    # del gemelo— y son justamente lo que el contenedor existe para llevar.
    DE_PROVEEDOR = (".stl", ".dcm", ".jpg", ".jpeg", ".png", ".pdf", ".obj")
    dentro = [
        n.filename
        for n in zipfile.ZipFile(uos).infolist()
        if n.filename.lower().endswith(DE_PROVEEDOR)
    ]
    assert dentro == [], (
        "el contenedor lleva originales dentro y el formato afirma que no: "
        + ", ".join(dentro)
    )
