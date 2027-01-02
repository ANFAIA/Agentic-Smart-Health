"""Orquestación de la fase de **ingesta**: los agentes → un `TwinSnapshot`.

Este módulo es la Fase 1 del pipeline (`docs/architecture/multi-agent-pipeline.md`
§6): dispara los agentes de ingesta, recoge sus `IngestionOutput` y **ensambla el
contrato**. `fuse()` encadena después las etapas que enriquecen ese snapshot
—fusión geométrica → segmentación → fusión semántica—, cada una solo si se le da
su entrada. El análisis clínico (patología) sigue fuera.

**Sobre el framework de agentes.** El brief pide elegir y justificar uno
(LangGraph / CrewAI / MCP / …). Aquí la elección es deliberadamente **ninguno
todavía**, y el motivo es medible: en esta fase no hay nada que un framework de
agentes aporte. Sus ventajas —enrutado condicional, estado compartido, bucles de
replanificación, herramientas por agente— presuponen un grafo con decisiones.
La ingesta no tiene decisiones: son tres tareas **independientes** con esquema
fijo de entrada y salida. Meter un framework aquí añadiría una dependencia y una
capa de indirección a cambio de cero enrutado.

La decisión se toma donde sí empieza a haber grafo (fusión ↔ segmentación ↔
análisis, con gates de human-in-the-loop y reintentos), y se puede tomar **sin
tocar los agentes**: dependen del `Protocol` `IngestionAgent`, no de esta clase.

**Concurrencia.** Las tres modalidades son independientes, así que se ingieren en
paralelo con hilos: el trabajo real está en I/O de disco y en numpy, que sueltan
el GIL. Es lo que da margen al presupuesto de <60 s del brief.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from analysis_agents import AnalysisOutput, SegmentationAgent, Segmenter
from core_schemas import (
    ContratoEtapa,
    Derivation,
    Modality,
    ModalityStatus,
    PatientDigitalTwin,
    Provenance,
    TwinSnapshot,
    revisa_conservacion,
    revisa_requisitos,
)
from export_agents import (
    CompositeExportAgent,
    CompositeMeshExportAgent,
    ExportAgent,
    ExportOutput,
    FieldExportAgent,
    RenderExportAgent,
    ViewerExportAgent,
    esquema_del_campo,
    sin_rutas,
)
from fusion_agents import (
    EPSILON_IOS_CBCT_MM,
    FusionOutput,
    GeometricFusionAgent,
    SemanticFusionAgent,
    arcada_del_nombre,
    insert_snapshot,
)
from fusion_agents.semilla import motivos as motivos_semilla
from fusion_agents.semilla import prepara_clasico
from ingestion_agents import (
    ArtifactStore,
    CBCTAgent,
    ImageAgent,
    IngestionOutput,
    MeshAgent,
    ReportAgent,
    pseudonymize,
    sal_publica,
)
from ingestion_agents.base import BaseIngestionAgent
from uos import UOSExportAgent
from uos.contenedor import ruta_uos
from uos.fidelidad import Process
from uos.procedencia import de_otro_paciente

# Por debajo de esta confianza una modalidad no se da por buena sola: pasa por
# revisión humana. Es el gate de human-in-the-loop en su forma más simple —
# un umbral explícito y auditable, no un juicio del agente sobre sí mismo.
DEFAULT_HITL_THRESHOLD = 0.7

# Presupuesto de latencia de ingesta acordado con el partner (brief, Semana 3-4).
LATENCY_BUDGET_S = 60.0

# Los registros escáner↔CBCT que se pueden pedir, los que ya no y dónde está el código de estos.
REGISTROS = ("auto", "clasico")
REGISTROS_QUITADOS = ("cortes", "anatomico")
COMMIT_CON_LOS_QUITADOS = "0146eba08b5c95d280fb585d42d2269d148c507c"

# Cómo se llama en el contenedor cada registro. El de siempre es `icp_surface`. Los contenedores
# de antes pueden decir también `icp_slices` o `icp_anatomical`.
METODOS_DE_REGISTRO = {"fusion_agents.bordes": "crown_edge"}


def comprueba_registro(registro: str) -> None:
    """Lanza `ValueError`, diciendo por qué, si ese registro no se puede pedir."""
    if registro in REGISTROS_QUITADOS:
        raise ValueError(
            f"el registro {registro!r} se quitó el 1 de enero de 2027: usa `auto`, que va por el "
            f"borde de cada diente. Su código está en el commit {COMMIT_CON_LOS_QUITADOS}"
        )
    if registro not in REGISTROS:
        raise ValueError(f"registro desconocido: {registro!r} (se espera auto o clasico)")


# El contrato de cada etapa: qué necesita encontrar y qué no puede perder.
#
# Se declara aquí, junto a las llamadas que gobierna, y no dentro de cada agente: un
# agente no sabe quién viene detrás, y precisamente por eso los dos fallos que esto
# existe para cazar —el centroide y el `region_id`— se colaron entre dos agentes que
# cumplían su propio contrato. Ver `core_schemas.etapas`.
CONTRATOS: dict[str, ContratoEtapa] = {
    # Las dos etapas de fusión no leen el campo: la geométrica registra dos nubes que le
    # llegan por parámetro y escribe en la procedencia; la semántica trabaja sobre
    # `regional` y el mapa FDI. Por eso no exigen ningún array.
    #
    # Lo que sí declaran es que **no pueden perderlo**, y no es una comprobación vacía:
    # `GeometricFusionAgent.transfer_color` ya existe y su docstring dice que
    # materializar el color es de quien sea dueño del `ArtifactStore` — es decir, de este
    # orquestador. El día que se conecte, esta etapa pasará a emitir un artefacto nuevo,
    # y ese es exactamente el momento en que se pierden claves por el camino.
    "fusion-geometrica": ContratoEtapa(nombre="geometric-fusion-agent"),
    "fusion-semantica": ContratoEtapa(nombre="semantic-fusion-agent"),
    "segmentation": ContratoEtapa(
        nombre="segmentation-agent",
        requiere_arrays=frozenset({"centers"}),
    ),
    # ⚠️ `export-malla` NO declara `surface_ref` como requisito, y la distinción importa:
    # una adquisición puede ser solo CBCT, y eso es normal. El exportador ya devuelve
    # MISSING y el gate no lo cuenta como motivo de revisión. Declararlo aquí convertía
    # «esta visita no trajo escáner» en un aviso, que es ruido — y el ruido es como se
    # desactiva un gate. El contrato es para lo que saldría MAL EN SILENCIO, no para lo
    # que legítimamente falta.
    "export-malla": ContratoEtapa(
        nombre="export-agent",
        conserva_arrays=False,  # su salida es una malla, no el campo
    ),
    "export-campo": ContratoEtapa(
        nombre="field-export-agent",
        requiere_arrays=frozenset({"centers", "scales", "rotations", "density"}),
        conserva_arrays=False,  # su salida es un PLY; lo verifica `columnas_del_campo`
    ),
    # El compuesto exige `surface_ref` **y** la rígida: sin escáner no hay encía y sin
    # registro los dientes y la encía caerían en sistemas distintos dentro del mismo
    # fichero. Es lo contrario que `export-malla`, donde la ausencia de malla es normal —
    # aquí la malla ES la mitad del producto, así que su falta no es un detalle.
    "export-compuesto": ContratoEtapa(
        nombre="composite-export-agent",
        requiere_arrays=frozenset({"centers", "scales", "rotations", "density"}),
        conserva_arrays=False,  # su salida mezcla dos fuentes; no es el campo
    ),
    # La malla del compuesto exige lo mismo que el compuesto MENOS las covarianzas: el
    # reconstructor trabaja sobre los centros. Lo que sí necesita y los demás no es
    # `region_id`, porque reconstruye pieza a pieza — pero eso no se declara aquí: que
    # una adquisición no traiga segmentación es normal, y el agente ya sale MISSING
    # diciéndolo. El contrato es para lo que saldría mal EN SILENCIO.
    "export-malla-compuesta": ContratoEtapa(
        nombre="composite-mesh-export-agent",
        requiere_arrays=frozenset({"centers"}),
        conserva_arrays=False,  # su salida es una malla, no el campo
    ),
    # El visor solo exige el campo: sin escáner enseña el CBCT y lo dice, y sin
    # segmentación enseña geometría y lo dice. Su trabajo es ENSEÑAR lo que hay, incluido
    # el hecho de que falte algo — declararle requisitos duros lo dejaría mudo justo en
    # los casos donde más hace falta mirar.
    # UOS empaqueta el caso ENTERO con sus relaciones declaradas, asi que solo exige la
    # malla —el frame canonico del spec es el escaner— y no toca el campo: referencia los
    # ficheros tal cual y anota como se alinean.
    "export-uos": ContratoEtapa(
        nombre="uos-export-agent",
        requiere_arrays=frozenset(),
        conserva_arrays=False,  # su salida es un contenedor
    ),
    "export-visor": ContratoEtapa(
        nombre="viewer-export-agent",
        requiere_arrays=frozenset({"centers", "density"}),
        conserva_arrays=False,  # su salida es un HTML
    ),
    "export-render": ContratoEtapa(
        nombre="render-export-agent",
        requiere_arrays=frozenset({"centers", "scales", "density"}),
        conserva_arrays=False,  # su salida es una imagen: no conserva arrays por diseño
    ),
}


def codigo_de_carpeta(nombre: str) -> str:
    """Un identificador de adquisición a partir del nombre de la carpeta del caso.

    ⚠️ **El nombre no puede salir de aquí.** `acquisition_id` se escribe en las cabeceras de
    los PLY y los STL y de él sale el `case_id` del `.uos`, y la carpeta de una clínica se
    suele llamar como el paciente. Es estable: la misma carpeta da siempre el mismo código.
    """
    return f"acq-{pseudonymize(nombre)}"


@dataclass
class CaseInput:
    """Los ficheros crudos de una adquisición. Cualquier modalidad puede faltar."""

    acquisition_id: str
    # El identificador del paciente en la clínica. Sin él se usa el que traiga el CBCT.
    # ⚠️ **No tiene valor por defecto.** Lo tuvo, y como nadie lo pasaba, todos los casos
    # salían con el mismo seudónimo: dos pacientes distintos declarados el mismo.
    patient_id: str | None = None
    mesh: Path | None = None
    cbct: Path | None = None
    # **Varios informes por adquisición, 0..N.** Igual que las fotos, y por el mismo
    # motivo: una carpeta de clínica trae papeleo de clases distintas. Medido sobre un
    # caso real — tres PDF, y uno era un informe de oclusión/ATM con análisis de contacto
    # dental que **no tenía nada que ver** con el informe de CBCT. Con un solo hueco en el
    # contrato, el orquestador se quedaba con el más largo y el otro desaparecía sin que
    # nada lo dijera: dato clínico perdido en silencio, que es el fallo que este pipeline
    # existe para no cometer.
    reports: list[Path] = field(default_factory=list)
    # Varias fotos por adquisición (Bite2Text trae 5): 0..N, no exactamente una.
    images: list[Path] = field(default_factory=list)
    timestamp: datetime | None = None

    @classmethod
    def from_case_dir(cls, root: Path, **kwargs: object) -> CaseInput:
        """Descubre las modalidades en el layout que produce `synthetic.write_case`
        (y en el de Bite2Text: fotos en `intraoral-photo/`)."""
        root = Path(root)
        objs = sorted(root.glob("*.obj"))
        reports = sorted(root.glob("*.txt")) + sorted(root.glob("*.pdf"))
        cbct = root / "cbct"
        # JPG/PNG en la raíz o en un subdir de fotos. HEIC se omite: necesita el
        # extra `heic`, así que no se descubre por defecto.
        photos: list[Path] = []
        for pattern in ("*.jpg", "*.jpeg", "*.png", "intraoral-photo/*"):
            photos += [p for p in sorted(root.glob(pattern)) if p.suffix.lower() in
                       {".jpg", ".jpeg", ".png"}]
        return cls(
            acquisition_id=kwargs.pop(  # type: ignore[arg-type]
                "acquisition_id", codigo_de_carpeta(root.name)
            ),
            mesh=objs[0] if objs else None,
            cbct=cbct if cbct.is_dir() else None,
            reports=reports,
            images=photos,
            **kwargs,  # type: ignore[arg-type]
        )


@dataclass
class PipelineResult:
    """Resultado completo de la ingesta: el contrato + todo lo que hizo falta para juzgarlo."""

    snapshot: TwinSnapshot | None
    outcomes: list[IngestionOutput] = field(default_factory=list)
    fusion: list[FusionOutput] = field(default_factory=list)
    # La segmentación no es fusión: corre entre las dos etapas y devuelve además lo
    # que ha inferido (el mapa FDI → confianza). Lista aparte para que `fusion` siga
    # significando exactamente lo que dice.
    analysis: list[AnalysisOutput] = field(default_factory=list)
    # La exportación tampoco es fusión ni análisis: no enriquece el snapshot, lo
    # materializa. Lista aparte por lo mismo, y porque su salida —ficheros y errores
    # medidos— no cabe en un `FusionOutput`, que declara `extra="forbid"`.
    exports: list[ExportOutput] = field(default_factory=list)
    hitl_reasons: list[str] = field(default_factory=list)
    latency_s: float = 0.0
    # Vacío si no se sabe de qué paciente es el caso. Nunca uno por defecto.
    patient_pseudonym: str = ""
    # Los ficheros del caso. Los motivos los citan, y para quitarlos de lo que viaja hay que
    # saber cuáles son.
    entradas: tuple[Path, ...] = ()
    # Lo que la preparación del registro escáner↔CBCT midió y tuvo que dar por bueno, tal
    # cual (sin el registrador). Sirve para guardarlo junto a la ejecución: el registro por
    # bordes deja aquí lo que se iría cada diente y lo que estima que se equivoca.
    registration_report: dict | None = None

    def __post_init__(self) -> None:
        # ⚠️ **Los motivos se DEDUPLICAN aquí, en el único sitio por el que pasan todos.**
        # Se acumulan en cinco puntos distintos (`fuse`, cada etapa, `exportar`), y cada
        # uno concatena los del resultado anterior con los suyos: una etapa que vuelve a
        # emitir un motivo que ya estaba lo repetía. En el caso real salían «FDI 21» y
        # «FDI 24» dos veces cada uno.
        #
        # No es cosmético. Esta lista la lee UNA PERSONA en el gate, y un motivo repetido
        # se lee como dos problemas: infla la percepción de gravedad y esconde los demás
        # en el scroll. El ruido es como se desactiva un gate.
        #
        # Se conserva el ORDEN de primera aparición —no se ordena— porque el orden cuenta
        # en qué etapa se detectó cada cosa. Y va en `__post_init__` y no en cada punto de
        # acumulación porque `replace()` lo vuelve a ejecutar: un punto nuevo queda
        # cubierto sin que nadie se acuerde.
        self.hitl_reasons = list(dict.fromkeys(self.hitl_reasons))

    @property
    def hitl_required(self) -> bool:
        """¿Necesita revisión humana antes de persistirse?"""
        return bool(self.hitl_reasons)

    @property
    def within_budget(self) -> bool:
        return self.latency_s <= LATENCY_BUDGET_S

    def outcome(self, modality: Modality) -> IngestionOutput | None:
        return next((o for o in self.outcomes if o.modality is modality), None)

    @property
    def image_outcomes(self) -> list[IngestionOutput]:
        """Todas las fotos ingeridas (la imagen es 0..N, no una)."""
        return [o for o in self.outcomes if o.modality is Modality.IMAGE]

    @property
    def report_outcomes(self) -> list[IngestionOutput]:
        """Todos los informes ingeridos (el informe también es 0..N).

        `outcome(Modality.REPORT)` sigue funcionando pero devuelve **el primero**, que con
        varios informes ya no es «el informe»: por eso existe esta vista. Quien pregunte
        por uno cuando hay tres se estará quedando con el más largo sin saberlo, que es
        exactamente el fallo que costó perder un informe de oclusión entero.
        """
        return [o for o in self.outcomes if o.modality is Modality.REPORT]

    def export(self, agente: str) -> ExportOutput | None:
        """La salida de un exportador por nombre (`export-agent`, `field-export-agent`…)."""
        return next((e for e in self.exports if e.agent.split("@")[0] == agente), None)

    @property
    def reversible(self) -> bool:
        """¿El recorrido entrada → twin → fichero cumple los presupuestos del brief?

        Exige que **todos** los exportadores que corrieron con éxito estén dentro de su
        presupuesto, cada uno en el canal que le toca: milímetros para lo que es geometría,
        PSNR/SSIM para lo que es imagen. Un exportador que no verificó devuelve `False` en
        su propiedad, así que aquí también: sin medida no hay reversibilidad demostrada.

        Un canal en `FAILED` deja el recorrido en rojo aunque los demás cumplan: es un
        fichero que se pidió y no se pudo escribir. Uno en `MISSING`, no — que una
        adquisición no traiga malla es normal y no dice nada del recorrido.

        `False` si no se exportó nada — no se puede afirmar que un recorrido es reversible
        sin haberlo recorrido.
        """
        if any(e.status is ModalityStatus.FAILED for e in self.exports):
            return False
        # ⚠️ Dos canales **no cuentan**, y no es una excepción de conveniencia.
        #
        # `reversible` pregunta si el twin se puede reconstruir desde lo que se escribió.
        # El paquete del **visor** es una vista: está decimado a propósito, su opacidad es
        # una ganancia de visualización y su color es falso. Exigirle una desviación
        # obligaría a inventarse un número; darlo por reversible afirmaría que de él se
        # recupera el campo, que es falso — y lo dice él mismo en su sidecar. Un artefacto
        # que nunca prometió ser reversible no puede hacer fracasar la comprobación de que
        # los que sí lo prometieron la cumplen.
        #
        # La **malla del compuesto** queda fuera por lo contrario, y conviene no
        # confundirlo con dejar pasar un número feo. Los demás canales re-materializan lo
        # que entró y su desviación mide el viaje de ida y vuelta; ese exportador escribe
        # geometría que NO entró —la raíz, que ninguna otra medida cubre— así que su
        # `max_deviation_mm` no responde «¿sale lo que metí?» sino «¿cuánto se aleja el
        # reconstructor de la superficie escaneada, allí donde hay con qué comparar?».
        # Son preguntas distintas con la misma unidad, y medirlas en el mismo cajón hacía
        # que el recorrido entero saliera en rojo por 0,37 mm de una superficie que nadie
        # había medido antes, mientras los canales que sí prometen reversibilidad daban
        # 0,000000 mm. La mitad de ESE fichero que sí venía del twin —la corona del
        # escáner— se verifica dentro del propio agente releyendo el STL.
        hechos = [
            e
            for e in self.exports
            if e.ok
            and not e.agent.startswith(("viewer-export-agent", "composite-mesh-export-agent"))
        ]
        if not hechos:
            return False
        return all(
            e.image_within_budget if e.format == "png" else e.within_budget for e in hechos
        )


class IngestionPipeline:
    """Coordina los agentes de ingesta y ensambla el `TwinSnapshot`."""

    def __init__(
        self,
        store: ArtifactStore,
        *,
        quarantine_dir: str | Path | None = None,
        hitl_threshold: float = DEFAULT_HITL_THRESHOLD,
        report_backend: str = "rules",
        report_model: str | None = None,
        parallel: bool = True,
        segmenter: Segmenter | None = None,
        cbct_recorte_dental: bool = False,
        cbct_max_primitivas: int = 500_000,
        segmenter_factory: Callable[[TwinSnapshot], Segmenter | None] | None = None,
        admite_sin_cbct: bool = False,
    ) -> None:
        self.store = store
        self.hitl_threshold = hitl_threshold
        self.parallel = parallel
        self.quarantine_dir = quarantine_dir
        # Si un caso sin un CBCT que se pueda cargar sale igualmente, con lo demás. Lo decide quien
        # llama: por defecto, sin CBCT no hay snapshot.
        self.admite_sin_cbct = admite_sin_cbct
        # ⚠️ **La segmentación depende del registro, así que no se puede construir aquí.**
        #
        # Un `Segmenter` del campo necesita las coronas del escáner **ya movidas al marco
        # del CBCT**, y esa pose la calcula la fusión geométrica dentro de `fuse()` — es
        # decir, después de este constructor. Con `segmenter` a secas, quien lo construía
        # tenía que registrar por su cuenta: trabajo duplicado y, peor, **una pose distinta
        # de la que el resto del snapshot declara**, sin que nada lo dijera.
        #
        # La fábrica recibe el snapshot ya registrado y saca la transformación de
        # `provenance.transform`, que es la que se exportó y la que el twin afirma. Una
        # dependencia entre etapas se declara; no se resuelve por detrás.
        self.segmenter_factory = segmenter_factory
        self.agents: dict[Modality, BaseIngestionAgent] = {
            Modality.MESH: MeshAgent(store, quarantine_dir=quarantine_dir),
            Modality.CBCT: CBCTAgent(
                store,
                quarantine_dir=quarantine_dir,
                max_primitives=cbct_max_primitivas,
                recorte_dental=cbct_recorte_dental,
            ),
            Modality.REPORT: ReportAgent(
                backend=report_backend, model=report_model, quarantine_dir=quarantine_dir
            ),
            Modality.IMAGE: ImageAgent(store, quarantine_dir=quarantine_dir),
        }
        # La fusión no es una modalidad: son etapas posteriores que enriquecen el
        # snapshot ya ensamblado (ADR 004). Por eso viven aparte del dict de ingesta.
        self.geometric_fusion = GeometricFusionAgent(
            hitl_threshold=hitl_threshold, quarantine_dir=quarantine_dir
        )
        # ⚠️ **ε es por PAR DE MODALIDADES**, y por eso hay dos agentes y no uno.
        #
        # El de arriba lleva el ε por defecto (0,5 mm), que es el del caso fácil: una
        # malla derivada del propio volumen. Para intraoral↔CBCT ese valor exigiría
        # `rms ≤ 0,15 mm` para pasar el gate — **por debajo del vóxel de 0,30 mm del
        # CBCT**, así que ningún registro real podría aprobarlo nunca, y el gate se
        # convertiría en un sello de «revisar» permanente. Un aviso que salta siempre es
        # un aviso que alguien apaga.
        #
        # El agente lo documenta desde hace tiempo; lo que faltaba era que el orquestador
        # lo respetara. Salió a la luz al arreglar el objetivo del ICP: con el solape por
        # debajo del mínimo, el gate paraba antes de llegar a mirar el residuo.
        self.fusion_ios_cbct = GeometricFusionAgent(
            epsilon_mm=EPSILON_IOS_CBCT_MM,
            hitl_threshold=hitl_threshold,
            quarantine_dir=quarantine_dir,
        )
        self.semantic_fusion = SemanticFusionAgent(
            hitl_threshold=hitl_threshold, quarantine_dir=quarantine_dir
        )
        # La segmentación necesita un modelo, y no hay uno por defecto a propósito
        # (ver `SegmentationAgent`): sin `segmenter` la etapa sencillamente no corre
        # y el ancla FDI se pasa a mano, como hasta ahora.
        self.segmentation = (
            None
            if segmenter is None
            else SegmentationAgent(
                store,
                segmenter=segmenter,
                hitl_threshold=hitl_threshold,
                quarantine_dir=quarantine_dir,
            )
        )

    # --- ejecución ------------------------------------------------------- #
    def run(self, case: CaseInput) -> PipelineResult:
        started = time.perf_counter()
        single = {
            Modality.MESH: case.mesh,
            Modality.CBCT: case.cbct,
        }

        # Una tarea por modalidad *single* aportada + una por CADA foto: la imagen
        # es 0..N, no exactamente una, así que cada foto es su propia ingesta.
        tasks: list[tuple[Modality, Path]] = [
            (m, p) for m, p in single.items() if p is not None
        ]
        tasks += [(Modality.REPORT, p) for p in case.reports]
        tasks += [(Modality.IMAGE, p) for p in case.images]

        if self.parallel and len(tasks) > 1:
            with ThreadPoolExecutor(max_workers=len(tasks)) as pool:
                futures = [(m, pool.submit(self.agents[m].ingest, p)) for m, p in tasks]
                done = [(m, f.result()) for m, f in futures]
        else:
            done = [(m, self.agents[m].ingest(p)) for m, p in tasks]

        # Las single no aportadas se declaran MISSING (así `missing` = no había
        # fichero, y `failed` = lo había y no se pudo leer, nunca se confunden).
        multiples = {Modality.IMAGE, Modality.REPORT}
        by_mod = {m: o for m, o in done if m not in multiples}
        for m in (Modality.MESH, Modality.CBCT):
            by_mod.setdefault(m, self._missing(m))
        report_outcomes = [o for m, o in done if m is Modality.REPORT] or [
            self._missing(Modality.REPORT)
        ]
        image_outcomes = [o for m, o in done if m is Modality.IMAGE]

        ordered = [
            by_mod[Modality.CBCT], by_mod[Modality.MESH],
            *report_outcomes, *image_outcomes,
        ]
        # El que da quien ejecuta gana sobre el del CBCT: a veces el del CBCT está borrado.
        pseudonym = (
            pseudonymize(case.patient_id) if case.patient_id
            else by_mod[Modality.CBCT].patient_pseudonym or ""
        )
        snapshot = self._assemble(case, ordered, pseudonym)

        return PipelineResult(
            snapshot=snapshot,
            outcomes=ordered,
            hitl_reasons=self._hitl_reasons(ordered, snapshot),
            latency_s=time.perf_counter() - started,
            patient_pseudonym=pseudonym,
            entradas=tuple(p for _, p in tasks),
        )

    # --- preparación del registro ---------------------------------------- #
    def prepara_registro(
        self,
        result: PipelineResult,
        *,
        malla: Path | str | None = None,
        arcada: str | None = None,
        dos_arcadas: bool = False,
        corona_origen: Any | None = None,
        etiquetas_origen: Any | None = None,
        registro: str = "auto",
        mide_semilla: bool = True,
    ) -> tuple[Any, Any, dict] | None:
        """Las dos nubes que `fuse` va a registrar, elegidas **aquí** y no a mano.

        `None` si no hay snapshot, o le falta la malla o el campo: no hay nada que registrar, y
        eso es normal —una adquisición puede ser solo CBCT—, no un fallo.

        Antes esta elección vivía en un script: para pasar un caso clínico por el
        pipeline había que escribir a mano el aislamiento de la arcada, la selección de
        la corona y el submuestreo. Un orquestador que necesita que una persona escriba
        el pegamento no está terminado. El criterio de las tres decisiones —y lo que se
        midió para fijarlo— está en `fusion_agents.preparacion`.

        `arcada` se puede pasar a mano para el caso en que el nombre del fichero no lo
        diga o mienta; si no, sale del nombre de `malla`. Nunca del residuo del registro,
        que está medido que no discrimina (0,490 vs 0,509 mm entre lóbulo correcto e
        incorrecto).

        `registro` elige el registrador:

        - `"auto"` (por defecto): `fusion_agents.bordes`, que prueba todas las poses y ajusta la
          corona al borde de cada diente, con la serie completa o con huecos. Es el que ganó en
          los pacientes simulados: `docs/research/registro-por-bordes.md`. Necesita
          `etiquetas_origen`, el código FDI de cada vértice del escáner. Si no están o el registro
          no sale, se usa el de siempre y se dice por qué. El registrador va en
          `informe["registrador"]`, para que lo use `fuse`.
        - `"clasico"`: el de siempre, sin mirar las etiquetas. Es el único que usa el `registrar`
          que se le dé a `fusion_ios_cbct`.

        **En el camino de siempre se declara cuánto depende la pose de la semilla**
        (`fusion_agents.semilla`): con `mide_semilla` (por defecto) se registra 8 veces más
        con otras semillas y `informe["seed_spread_mm"]` dice cuánto se mueven las coronas
        (las de `etiquetas_origen`, o todo el escaneo si no las hay). Las nubes y la pose
        que se devuelven son las mismas con la medida y sin ella.
        """
        comprueba_registro(registro)
        import numpy as np
        from export_agents import densidad_a_hu
        from export_agents.anatomia import anatomical_frame
        from fusion_agents.bordes import prepara_bordes

        snapshot = result.snapshot
        if (snapshot is None or snapshot.surface_ref is None
                or snapshot.gaussian_field_ref is None):
            return None
        campo = self.store.load(snapshot.gaussian_field_ref)
        superficie = self.store.load(snapshot.surface_ref)
        vertices = superficie["positions"]

        # Sin `hu_range` el campo no viene de un CBCT y no hay HU que umbralizar; la
        # preparación lo admite y registra contra todo, que es lo correcto ahí.
        hu = (
            densidad_a_hu(campo["density"], campo["hu_range"])
            if "hu_range" in campo and "density" in campo
            else None
        )
        if arcada is None and malla is not None:
            arcada = arcada_del_nombre(malla)

        no_se_pudo: str | None = None
        if registro != "clasico":
            etq = np.asarray([] if etiquetas_origen is None else etiquetas_origen, dtype=np.int64)
            if etiquetas_origen is None:
                base, no_se_pudo = None, "faltan las etiquetas FDI del escáner"
            elif hu is None:
                base, no_se_pudo = None, "el campo no trae HU"
            elif "faces" not in superficie:
                base, no_se_pudo = None, "la superficie del escáner no trae caras"
            elif len(etq) != len(vertices):
                base, no_se_pudo = None, (f"las etiquetas del escáner ({len(etq)}) no corresponden "
                                          f"a sus {len(vertices)} vértices")
            else:
                base, no_se_pudo = anatomical_frame(np.asarray(vertices), etq)
            if base is not None and hu is not None:
                try:
                    origen, destino, registrador, informe = prepara_bordes(
                        campo, hu, np.asarray(vertices), np.asarray(superficie["faces"]), etq,
                        np.stack([base.derecha, base.anterior, base.superior]),
                    )
                except ValueError as exc:
                    no_se_pudo = str(exc)
                except Exception as exc:  # como en los agentes: un fallo no tira el caso entero
                    no_se_pudo = f"{type(exc).__name__}: {exc}"
                else:
                    informe["registrador"] = registrador
                    informe["arcada"] = arcada or (
                        "maxilar" if base.arcada == "upper" else "mandibular"
                    )
                    return origen, destino, informe

        # `nubes_para_registro(..., registrar=icp)`: el árbitro ELIGE el umbral del objetivo
        # midiendo, porque está medido que ninguno vale para las dos arcadas, que el barrido
        # no es monótono, y que el rms del ICP no distingue entre poses buenas y malas. Con
        # `mide_semilla` se declara además cuánto se mueve la pose con la semilla
        # (`fusion_agents.semilla`); la referencia es el registrador del agente que registra.
        origen, destino, informe = prepara_clasico(
            campo,
            np.asarray(vertices),
            arcada=arcada,
            hu=hu,
            dos_arcadas=dos_arcadas,
            corona_origen=corona_origen,
            etiquetas=etiquetas_origen,
            mide_semilla=mide_semilla,
            registrar=self.fusion_ios_cbct.registrar,
        )
        if no_se_pudo is not None:
            informe["sin_registro"] = (
                f"no se pudo registrar con `{registro}` ({no_se_pudo}): se usa el ICP de "
                "siempre, que varía con la semilla y puede acabar en una pose errónea sin que "
                "el residuo lo note"
            )
        if hu is not None and "n_corona" not in informe:
            informe["sin_corona"] = (
                "el campo no tiene bastantes gaussianas de corona: se registra contra "
                "todo el tejido duro, que incluye raíz y hueso — superficie que el "
                "escáner intraoral no puede ver"
            )
        return origen, destino, informe

    @staticmethod
    def _motivos_de_preparacion(informe: Mapping[str, Any]) -> list[str]:
        """Lo que la preparación tuvo que dar por bueno sin poder comprobarlo.

        Van al gate y no a un `print` porque son degradaciones **silenciosas**: el
        registro termina, informa un residuo razonable y aun así puede haber encajado la
        mandíbula contra el maxilar. El residuo no avisa; esto sí.
        """
        motivos = []
        if informe.get("arcada") is None:
            motivos.append(
                "el escaneo no declara arcada (el nombre del fichero no la lleva): se "
                "registra contra las dos, y el residuo del ICP no distingue una de otra"
            )
        if "registrador" in informe:
            from fusion_agents.bordes import motivos as motivos_bordes

            return motivos + motivos_bordes(informe)
        for clave in (
            "no_se_parte", "sin_corona", "sin_arbitro", "sin_registro", "sin_dispersion_semilla",
        ):
            if clave in informe:
                motivos.append(str(informe[clave]))
        return motivos + motivos_semilla(informe)

    # --- fusión (ADR 004) ------------------------------------------------ #
    def fuse(
        self,
        result: PipelineResult,
        *,
        registration: tuple[Any, Any] | None = None,
        malla: Path | str | None = None,
        arcada: str | None = None,
        dos_arcadas: bool = False,
        corona_origen: Any | None = None,
        etiquetas_origen: Any | None = None,
        detected: Mapping[str, float] | None = None,
        registro: str = "auto",
        mide_semilla: bool = True,
    ) -> PipelineResult:
        """Aplica las etapas de fusión sobre un resultado de ingesta.

        Cada etapa corre **solo si se le da su entrada**, y en el orden del pipeline:
        geométrica (registro malla↔CBCT) → **segmentación** (puebla `region_id`) →
        semántica (anclaje al FDI).

        Para la geométrica basta con la ruta de la malla (`malla=`): las dos nubes las
        elige `prepara_registro`, y lo que tuvo que dar por bueno entra en el gate. El
        par `registration=` explícito se sigue aceptando y tiene prioridad. `mide_semilla`
        se pasa a `prepara_registro`: apagado, el camino de siempre no paga los 8 registros
        que declaran cuánto depende su pose de la semilla.

        `detected` sigue siendo un parámetro y **manda sobre la segmentación**: es
        por donde entran las etiquetas revisadas por un clínico. Human-in-the-loop
        sin esta puerta sería un adorno — si la corrección humana no pudiera
        sustituir a la del modelo, no habría nada que revisar.

        Devuelve un `PipelineResult` **nuevo**: ni muta el de entrada ni el snapshot.

        Si una etapa falla, se registra su salida, se añade el motivo a
        `hitl_reasons` y **se conserva el último snapshot bueno**. Estas etapas
        enriquecen; que fallen no debe destruir lo que la ingesta sí consiguió.
        """
        snapshot = result.snapshot
        salidas: list[FusionOutput] = []
        analisis: list[AnalysisOutput] = []
        motivos: list[str] = []

        # Con `malla` y sin `registration`, el orquestador elige las nubes él mismo.
        # `registration` sigue mandando: es por donde entra un registro preparado fuera
        # —un experimento, un par corregido a mano— sin tener que pasar por aquí.
        agente_geo = self.geometric_fusion
        # Con las nubes dadas a mano la pose es otra, y el informe que hubiera ya no es el suyo.
        informe_registro = None if registration is not None else result.registration_report
        if snapshot is not None and registration is None and malla is not None:
            preparado = self.prepara_registro(
                result, malla=malla, arcada=arcada, dos_arcadas=dos_arcadas,
                corona_origen=corona_origen, etiquetas_origen=etiquetas_origen,
                registro=registro, mide_semilla=mide_semilla,
            )
            if preparado is not None:
                origen, destino, informe = preparado
                registration = (origen, destino)
                informe_registro = {k: v for k, v in informe.items() if k != "registrador"}
                motivos += self._motivos_de_preparacion(informe)
                # Este camino ES intraoral↔CBCT por construcción: la malla la trae un
                # escáner y el destino sale del campo del CBCT. Ahí manda el otro ε.
                agente_geo = self.fusion_ios_cbct
                if "registrador" in informe:
                    # Mismo ε y mismo gate; cambia solo cómo se busca la pose.
                    agente_geo = GeometricFusionAgent(
                        epsilon_mm=EPSILON_IOS_CBCT_MM,
                        registrar=informe["registrador"],
                        hitl_threshold=self.hitl_threshold,
                        quarantine_dir=self.quarantine_dir,
                    )

        if snapshot is not None and registration is not None:
            origen, destino = registration
            out = agente_geo.fuse(snapshot, source=origen, target=destino)
            salidas.append(out)
            motivos += self._stage_reasons(out)
            motivos += self._conservacion("fusion-geometrica", snapshot, out.snapshot)
            snapshot = out.snapshot or snapshot

        agente_seg = self.segmentation
        if (agente_seg is None and self.segmenter_factory is not None and snapshot is not None
                and snapshot.gaussian_field_ref is not None):
            fabricado = self.segmenter_factory(snapshot)
            if fabricado is not None:
                agente_seg = SegmentationAgent(
                    self.store,
                    segmenter=fabricado,
                    hitl_threshold=self.hitl_threshold,
                    quarantine_dir=self.quarantine_dir,
                )

        if (snapshot is not None and snapshot.gaussian_field_ref is not None
                and detected is None and agente_seg is not None):
            contrato = CONTRATOS["segmentation"]
            antes = self.store.load(snapshot.gaussian_field_ref)
            faltan = revisa_requisitos(contrato, snapshot, antes)
            if faltan:
                return replace(
                    result, snapshot=snapshot, registration_report=informe_registro,
                    fusion=[*result.fusion, *salidas],
                    analysis=[*result.analysis, *analisis],
                    hitl_reasons=[*result.hitl_reasons, *motivos, *faltan],
                )

            seg = agente_seg.analyze(snapshot)
            analisis.append(seg)
            motivos += self._stage_reasons(seg)
            # La otra mitad del contrato: lo que entró tiene que salir. Es lo que
            # habría cazado el `region_id`, donde la entrada era correcta y la pérdida
            # ocurría entre la entrada y la salida de la etapa.
            motivos += self._conservacion(
                "segmentation", snapshot, seg.snapshot, arrays=antes
            )
            snapshot = seg.snapshot or snapshot
            # Solo se ancla contra lo que la segmentación encontró de verdad: si
            # falló, `detected` sigue vacío y la fusión semántica se declarará
            # MISSING en vez de anclar el informe contra un ancla que no existe.
            detected = seg.detected or None

        if snapshot is not None and detected is not None:
            out = self.semantic_fusion.fuse(snapshot, detected=detected,
                                            arcada_aportada=arcada)
            salidas.append(out)
            motivos += self._stage_reasons(out)
            motivos += self._conservacion("fusion-semantica", snapshot, out.snapshot)
            snapshot = out.snapshot or snapshot

        return replace(
            result,
            snapshot=self._con_esquema(snapshot),
            fusion=[*result.fusion, *salidas],
            analysis=[*result.analysis, *analisis],
            hitl_reasons=[*result.hitl_reasons, *motivos],
            registration_report=informe_registro,
        )

    def exportar(
        self,
        result: PipelineResult,
        destino: str | Path,
        *,
        # Cómo se llaman los ficheros en `destino`, menos los del visor. Solo eso: dentro, y en el
        # paquete del visor, va el `acquisition_id`.
        nombre: str | None = None,
        marco_malla: str = "source",
        etiquetas_ios: Any | None = None,
        gs_apariencia: Any | None = None,
        malla: Any | None = None,
        escena_gs: Any | None = None,
        imagenes: Any | None = None,
        # Los PDF del caso, tal como llegaron. Van dentro incluso en el perfil ligero: un
        # papel escaneado en la carpeta de una clinica no lo custodia ningun otro sistema.
        informes: Any | None = None,
        # La serie DICOM, para que el `.uos` suba a UOS-Vol. Es OPCIONAL y por peso: son
        # cientos de megas que multiplican por diez el tamaño del contenedor, así que
        # llevarlos es una decisión de quien exporta y no un valor por defecto.
        cbct: Any | None = None,
        # Los pesos del segmentador, sólo para declarar su `sha256` en el `meta.json`
        # de `derived/` (§9.1). Sin ellos el campo va a `null`, que es la verdad.
        modelo_segmentacion: Any | None = None,
        # O directamente su sha256, cuando el llamante tiene el hash y no el fichero
        # (las etiquetas del escáner llegan ya hechas). Gana sobre `modelo_segmentacion`.
        pesos_segmentacion_sha256: str | None = None,
        # El de los pesos que dijeron qué puntos del CBCT son diente, y si su número sale de las
        # etiquetas del escáner. Para el sidecar de `derived/seg_gaussians.field`.
        pesos_campo_sha256: str | None = None,
        campo_con_numeros_del_escaner: bool = False,
        # Registro por pieza del anclaje del margen gingival, para el sidecar de
        # `derived/seg_teeth`. `None` = no se ejecutó.
        margen_gingival: dict[str, Any] | None = None,
        # La lista de piezas con la que se numeró el escáner, para el mismo sidecar.
        # `None` = se numeró sin lista.
        denticion: dict[str, Any] | None = None,
        # Si las etiquetas del escáner son las que escribió el modelo, y qué dientes corrigió una
        # persona, para el mismo sidecar. `None` = nadie lo ha comprobado.
        estado_etiquetas: str | None = None,
        correcciones: dict[str, Any] | None = None,
        render: bool = True,
        # El campo ajustado (gaussian-engine) y su informe de ajuste. Va APARTE en el
        # `.uos` como `asset.field_fit`, sin sustituir la semilla del snapshot. Ver
        # `packages/uos/src/uos/agente.py`.
        campo_ajustado: Any | None = None,
        ajuste: Any | None = None,
        # El descriptor del campo ajustado (dict plano, construido en `caso_completo.py`
        # para no acoplar UOS a gaussian_engine). Se vuelta tal cual en el sidecar.
        campo_ajustado_descriptor: dict | None = None,
        process_records: dict[str, Process] | None = None,
        # ⚠️ Esta firma es una lista EXPLICITA de argumentos que hay que acordarse de
        # ampliar cada vez que el agente de UOS gana uno, y ya ha costado: una ejecucion
        # entera —451 s de entrenamiento incluidos— murio en la ultima linea con
        # `unexpected keyword argument 'sin_malla'`. Si vuelve a pasar, la salida es
        # reenviar `**kwargs` al canal de UOS en vez de enumerarlos.
        sin_malla: bool = False,
        # Version declarada del segmentador. Sin dato va `None` y el sidecar dice `null`:
        # el hash de los pesos es lo que identifica el checkpoint de verdad.
        version_segmentador: str | None = None,
        # La ficha del caso (`uos.ficha.Record`), que rellena una persona: por qué viene el
        # paciente, su salud y lo que se pide. `None` = el `.uos` sale sin ella.
        ficha: Any | None = None,
    ) -> PipelineResult:
        """Materializa el snapshot en `destino`: STL + PLY + render, con su error medido.

        Es la **fase 6**, y va en un método aparte —no dentro de `run`— por una razón de
        contrato: exportar **escribe ficheros**. `run` y `fuse` son puras respecto al disco
        salvo por el almacén de artefactos, y meter escritura de salida ahí obligaría a
        todos sus llamantes a pasar una ruta que casi ninguno quiere.

        Los tres canales corren **independientes**: que no haya malla no impide exportar el
        campo, y que falle el render no borra el STL ya escrito. Cada uno declara su propio
        estado, y sus motivos de revisión se acumulan en el resultado como los de la fusión.

        `marco_malla` elige el sistema del STL (`"source"` como entró, `"twin"` aplicando la
        transformación de la fusión geométrica). El PLY se escribe siempre en el marco del
        twin: pedir `"cbct"` exigiría `origin` en el artefacto, y un snapshot ingerido con
        una versión antigua del `cbct-agent` no lo tiene — que falle la exportación entera
        por eso sería desproporcionado. Quien lo necesite llama al agente directamente.

        Devuelve un `PipelineResult` **nuevo**: ni muta el de entrada ni el snapshot.
        """
        if result.snapshot is None:
            return replace(
                result,
                hitl_reasons=[
                    *result.hitl_reasons,
                    "no hay snapshot que exportar: la ingesta no llegó a ensamblar el twin",
                ],
            )

        destino = Path(destino)
        snapshot = result.snapshot
        nombre = nombre or snapshot.acquisition_id
        # ⚠️ Antes de escribir nada. Los demás canales no miran de quién es la carpeta: dejaban los
        # STL y los PLY de un paciente junto al `.uos` de otro.
        if motivo := de_otro_paciente(ruta_uos(destino / nombre), result.patient_pseudonym):
            salida = ExportOutput(agent=UOSExportAgent(self.store).qualified, format="uos",
                                  status=ModalityStatus.FAILED, detail=motivo)
            return replace(result, exports=[*result.exports, salida],
                           hitl_reasons=[*result.hitl_reasons, *self._export_reasons(salida)])
        arrays = self._arrays(snapshot)

        # Cada canal declara qué necesita ANTES de correr. Sin esto, pedir el marco del
        # CBCT sobre un artefacto sin `origin` entregaba el campo centrado haciéndolo
        # pasar por coordenadas reales: todo lo que se midiese encima salía desplazado y
        # con buen aspecto.
        # Si el caso va sin campo no hay nada que revisar: cada canal que lo necesita lo dice.
        previos = [
            m
            for clave in ("export-malla", "export-campo", "export-compuesto",
                          "export-malla-compuesta", "export-visor", "export-uos",
                          "export-render")
            for m in revisa_requisitos(CONTRATOS[clave], snapshot, arrays)
        ] if arrays else []

        # ⚠️ El campo va a una VARIABLE y no dentro de la lista, porque el canal de UOS
        # **referencia lo que escribió**: entra en el contenedor como asset. El compuesto se
        # queda al lado del `.uos`: lo que lleva ya va dentro, en el campo y en la malla.
        malla_stl = ExportAgent(self.store, frame=marco_malla).export(  # type: ignore[arg-type]
            snapshot, destino / f"{nombre}.stl"
        )
        campo = FieldExportAgent(self.store).export(
            snapshot, destino / f"{nombre}.ply"
        )
        compuesto = CompositeExportAgent(self.store).export(
            snapshot, destino / f"{nombre}-compuesto.ply"
        )
        # La arcada imprimible (sin raíces) y un STL por pieza con corona medida + raíz
        # reconstruida: los únicos ficheros de esta lista que un clínico no podía tener ya
        # sin el twin.
        malla_compuesta = CompositeMeshExportAgent(self.store).export(
            snapshot,
            destino / f"{nombre}-compuesto.stl",
            # Las etiquetas del escáner son lo que permite recortar la corona MEDIDA por
            # pieza. Sin ellas cada diente sale con la raíz sola y el agente lo declara:
            # rellenar el hueco con la corona del CBCT haría pasar por medido algo que a
            # 0,4 mm de vóxel no lo está.
            etiquetas_ios=etiquetas_ios,
        )
        salidas: list[ExportOutput] = [
            malla_stl,
            campo,
            compuesto,
            malla_compuesta,
            # Al visor se le pasan los motivos del gate: es lo único que un clínico no
            # puede deducir mirando el modelo, y esconderlo detrás de la geometría sería
            # entregar un twin que parece más firme de lo que es.
            ViewerExportAgent(self.store).export(
                snapshot,
                destino / f"{snapshot.acquisition_id}-visor",
                # Sin rutas: el paquete se comparte, y la carpeta de un caso lleva el nombre
                # del paciente. El de UOS las quita él.
                motivos=[sin_rutas(m, [*result.entradas, malla, cbct, *(imagenes or []),
                                       *(informes or []), getattr(self.store, "root", None)])
                         for m in result.hitl_reasons],
                # Las etiquetas del escáner, si el llamante las tiene: son lo que permite
                # enseñar las coronas COMPLETAS y separadas en vez del compuesto parcial
                # del CBCT. Ver `viewer-export-agent`.
                etiquetas_ios=etiquetas_ios,
                # Las capas de APARIENCIA, si el llamante entrenó el escáner como 3DGS.
                # Van AÑADIDAS, nunca en sustitución: lo medido sigue en sus capas.
                gs_apariencia=gs_apariencia,
            ),
            # UOS: el caso entero como escena, con sus relaciones declaradas. Va DESPUES
            # del visor porque puede referenciar lo que aquel escribio.
            UOSExportAgent(self.store).export(
                snapshot,
                destino / nombre,
                pseudonimo=result.patient_pseudonym,
                sal_publica=sal_publica(),
                # Quién calculó la ICP, para su `operator` (§4.4). Sale de la salida de la
                # FUSIÓN GEOMÉTRICA y no del snapshot: la procedencia del snapshot nombra
                # al último agente que la tocó —la fusión semántica—, así que deducirlo de
                # ahí acreditaba la medida a quien no la hizo.
                registrador=next(
                    (
                        f"auto:{f.agent}"
                        for f in result.fusion
                        if f.agent.startswith("geometric-fusion-agent")
                    ),
                    None,
                ),
                metodo_registro=METODOS_DE_REGISTRO.get(
                    (result.registration_report or {}).get("method", ""), "icp_surface"),
                malla=malla,
                escena_gs=escena_gs,
                imagenes=list(imagenes or []),
                informes=list(informes or []),
                entradas=result.entradas,
                # La serie DICOM entera, si el llamante la pide: sube el contenedor a
                # UOS-Vol. Sin ella el `.uos` es UOS-Core y lo declara.
                cbct=cbct,
                # El gemelo: el campo gaussiano medido.
                campo=campo.path if campo.ok else None,
                modelo_segmentacion=modelo_segmentacion,
                pesos_segmentacion_sha256=pesos_segmentacion_sha256,
                pesos_campo_sha256=pesos_campo_sha256,
                campo_con_numeros_del_escaner=campo_con_numeros_del_escaner,
                margen_gingival=margen_gingival,
                denticion=denticion,
                estado_etiquetas=estado_etiquetas,
                correcciones=correcciones,
                ficha=ficha,
                motivos=list(result.hitl_reasons),
                # Las mismas etiquetas que el visor, y por otro motivo: aquí son lo único
                # con lo que se pueden MEDIR los ejes anatómicos de la malla —dónde queda
                # lo oclusal, cuál es la derecha del paciente— para nombrar las vistas.
                etiquetas_ios=etiquetas_ios,
                # El campo ajustado (gaussian-engine) y su informe: van APARTE en el
                # `.uos` como `asset.field_fit`, sin sustituir la semilla del snapshot.
                campo_ajustado=campo_ajustado,
                ajuste=ajuste,
            campo_ajustado_descriptor=campo_ajustado_descriptor,
            process_records=process_records,
                # ⚠️ **`sin_originales` NO se reenvia, y por eso no esta aqui.** Lo
                # estuvo, con su propio `= False` en esta firma, y ese valor por
                # defecto duplicado le gano al `= True` del agente: el contenedor
                # salio con el STL del escaner, las nueve fotos y los tres informes
                # dentro, 216 MB, mientras el agente creia estar emitiendo el perfil
                # sin originales. Que no viajen originales es una decision DEL
                # FORMATO, y vive en un solo sitio —`uos.agente`—, que es donde se
                # puede leer con su motivo al lado. Un defecto escrito dos veces
                # vuelve a divergir.
                sin_malla=sin_malla,
                version_segmentador=version_segmentador,
            ),
        ]
        if render:
            # El render se verifica contra el PLY que se acaba de escribir: así la métrica
            # de imagen mide el ciclo completo twin → fichero → render y no el render
            # contra sí mismo. Si el PLY no llegó a escribirse, se exporta sin verificar.
            ply = salidas[1].path if salidas[1].ok else None
            salidas.append(
                RenderExportAgent(self.store).export(
                    snapshot, destino / "render", ply=ply
                )
            )

        # `dict.fromkeys` y no un `set`: deduplica CONSERVANDO el orden, que es el de
        # descubrimiento y el que hace legible la lista. Sin esto los tres canales repiten
        # los motivos del snapshot —cada exportador vuelve a mirar si es parcial— y un
        # caso con una modalidad fallida sale con el mismo aviso tres veces.
        # `salida_ply` y no `ply`: ese nombre ya es la RUTA que se le pasa al render unas
        # líneas más arriba, y reutilizarlo daba un `ExportOutput` donde se esperaba un
        # `Path`. Lo cazó MyPy; en ejecución habría petado al pedirle `.path` a una ruta.
        salida_ply = next((s for s in salidas if s.format == "ply" and s.ok), None)
        columnas = (
            self._columnas_del_campo(arrays, salida_ply.path)
            if salida_ply is not None and salida_ply.path is not None
            else []
        )
        motivos = list(dict.fromkeys([
            *previos,
            *(m for s in salidas for m in self._export_reasons(s)),
            *columnas,
        ]))
        return replace(
            result,
            exports=[*result.exports, *salidas],
            hitl_reasons=[*result.hitl_reasons, *motivos],
        )

    def _con_esquema(self, snapshot: TwinSnapshot | None) -> TwinSnapshot | None:
        """Reescribe `esquema_campo` para el campo que el snapshot referencia AHORA.

        Hace falta porque las etapas cambian las columnas: la segmentación añade
        `region_id` y el refinado 3DGS reescribe el campo entero. Un esquema que se
        calculara solo en la ingesta describiría un artefacto que ya no es el que se
        referencia — y sería exactamente el tipo de mentira que este contrato existe para
        no publicar.
        """
        if snapshot is None or snapshot.gaussian_field_ref is None:
            return snapshot
        return snapshot.model_copy(
            update={
                "esquema_campo": esquema_del_campo(
                    self.store.load(snapshot.gaussian_field_ref)
                )
            }
        )

    def _conservacion(
        self,
        clave: str,
        antes: TwinSnapshot,
        despues: TwinSnapshot | None,
        *,
        arrays: dict | None = None,
    ) -> list[str]:
        """La mitad `conserva` del contrato, sin pagar por comprobar lo que es trivial.

        **Si la referencia al campo no cambió, no hay nada que comparar.** La referencia
        es el hash del artefacto: misma referencia son los mismos bytes, y por tanto las
        mismas claves. Sin este atajo, declarar el contrato en una etapa que solo escribe
        en la procedencia costaría dos descompresiones de medio millón de gaussianas por
        etapa para verificar algo que es cierto por construcción — y una comprobación que
        se paga cara es una comprobación que alguien acaba quitando.

        `arrays` es la entrada ya cargada, cuando la etapa tuvo que cargarla igualmente
        para mirar sus requisitos. Releerla sería la misma descompresión otra vez.
        """
        if despues is None or despues.gaussian_field_ref == antes.gaussian_field_ref:
            return []
        return revisa_conservacion(
            CONTRATOS[clave],
            self._arrays(antes) if arrays is None else arrays,
            self._arrays(despues),
        )

    def _arrays(self, snapshot: TwinSnapshot) -> dict[str, Any]:
        """Los arrays del campo, o ninguno si el caso va sin CBCT."""
        ref = snapshot.gaussian_field_ref
        return {} if ref is None else self.store.load(ref)

    def _columnas_del_campo(self, arrays: dict, ply: Path) -> list[str]:
        """Que el PLY lleve una columna por cada array **por gaussiana** del campo.

        Es el contrato que faltaba y el que costó el fallo: el `segmentation-agent`
        guardaba `region_id` en el artefacto, el `field-export-agent` escribía un PLY
        perfectamente válido sin esa columna, y los dos pasaban sus tests. El fichero
        salía con la geometría bien y mudo sobre lo único que el pipeline sabe de
        anatomía.

        Solo se exigen los arrays cuya primera dimensión es el número de gaussianas:
        `origin` (3,) y `hu_range` (2,) son metadatos del campo y viajan en la cabecera,
        no como columna por vértice.
        """
        from export_agents import COLUMNAS_DE_ARRAY, lee_ply

        n = len(arrays["centers"])
        por_gaussiana = {
            k for k, v in arrays.items() if getattr(v, "shape", (0,))[:1] == (n,)
        }
        try:
            columnas = set(lee_ply(ply))
        except (OSError, ValueError) as e:
            return [f"no se pudo releer {ply.name} para verificar sus columnas: {e}"]

        # Un array sin entrada en el mapa es uno que el exportador NO SABE escribir, y
        # cuenta como perdido: es el caso exacto de `region_id` antes del arreglo.
        perdidos = sorted(
            k for k in por_gaussiana
            if not set(COLUMNAS_DE_ARRAY.get(k, ())) or
            not set(COLUMNAS_DE_ARRAY[k]) <= columnas
        )
        if not perdidos:
            return []
        return [
            f"el PLY exportado no lleva {', '.join(f'`{k}`' for k in perdidos)}, que el "
            "campo del twin sí tiene. Quien abra el fichero no puede recuperarlo."
        ]

    def _stage_reasons(self, out: FusionOutput | AnalysisOutput) -> list[str]:
        """Los motivos del agente, más el de que la etapa no llegara a hacerse.

        Igual que en ingesta: el agente reporta, la decisión de parar vive aquí.
        """
        if out.status is ModalityStatus.FAILED:
            return [f"{out.agent} falló: {out.detail}"]
        if out.status is ModalityStatus.MISSING:
            return [f"{out.agent} no pudo fusionar: {out.detail}"]
        return list(out.hitl_reasons)

    def _export_reasons(self, out: ExportOutput) -> list[str]:
        """Como `_stage_reasons`, pero `MISSING` aquí no es un problema.

        Que un snapshot no traiga malla es normal —una adquisición puede ser solo CBCT— y no
        dice nada malo del fichero que sí se escribió. Un fallo sí, y se declara.
        """
        if out.status is ModalityStatus.FAILED:
            return [f"{out.agent} falló al exportar: {out.detail}"]
        return list(out.hitl_reasons)

    def run_into_twin(
        self,
        case: CaseInput,
        twin: PatientDigitalTwin | None = None,
        *,
        registration: tuple[Any, Any] | None = None,
        detected: Mapping[str, float] | None = None,
    ) -> tuple[PatientDigitalTwin, PipelineResult]:
        """Ingiere, fusiona/segmenta si hay con qué, y encaja el snapshot en la serie."""
        result = self.run(case)
        if not result.patient_pseudonym:
            raise ValueError("No se sabe de qué paciente es el caso: no entra en ninguna serie")
        if registration is not None or detected is not None or self.segmentation is not None:
            result = self.fuse(result, registration=registration, detected=detected)
        if twin is None:
            twin = PatientDigitalTwin(patient_id=result.patient_pseudonym)
        if twin.patient_id != result.patient_pseudonym:
            raise ValueError(
                "El snapshot es de otro paciente: "
                f"{result.patient_pseudonym} != {twin.patient_id}"
            )
        if result.snapshot is not None:
            # `insert_snapshot` y no `append`: la identidad de visita es el
            # `acquisition_id`, así que reprocesar la misma adquisición REEMPLAZA.
            # Con `append`, cada reejecución inflaba el historial clínico con una
            # visita que nunca ocurrió (ADR 004 §2.5 · issue #33).
            twin = insert_snapshot(twin, result.snapshot)
        return twin, result

    # --- ensamblado del contrato ----------------------------------------- #
    def _assemble(
        self, case: CaseInput, outcomes: list[IngestionOutput], pseudonym: str
    ) -> TwinSnapshot | None:
        cbct = next(o for o in outcomes if o.modality is Modality.CBCT)
        mesh = next(o for o in outcomes if o.modality is Modality.MESH)
        campo = cbct.artifact_ref if cbct.ok else None

        # Un twin *es* el campo más sus metadatos, así que sin CBCT no hay snapshot: la ingesta
        # devuelve `None` con los outcomes intactos. Si quien llama prefiere el caso sin él
        # (`admite_sin_cbct`), sale con el escaneo y lo demás, y `gaussian_field_ref` a `None`.
        if campo is None and not (self.admite_sin_cbct and mesh.ok):
            return None

        for outcome in outcomes:
            if outcome.artifact_ref and not self.store.exists(outcome.artifact_ref):
                raise RuntimeError(
                    f"Referencia colgante de {outcome.agent}: {outcome.artifact_ref}"
                )

        # Las observaciones se juntan de TODOS los informes que se leyeron bien: cada uno
        # aporta lo suyo y ninguno manda sobre otro. Si dos citan el mismo diente, las dos
        # entran — resolverlo aquí en silencio sería exactamente lo que el
        # `semantic-fusion-agent` se niega a hacer con el conflicto informe↔modelo.
        informes = [o for o in outcomes if o.modality is Modality.REPORT and o.ok]
        # Todas las fotos que se ingirieron bien → lista de referencias (apariencia
        # pre-fusión). La comprobación de referencia colgante de arriba ya las validó.
        image_refs = [
            o.artifact_ref
            for o in outcomes
            if o.modality is Modality.IMAGE and o.ok and o.artifact_ref
        ]

        return TwinSnapshot(
            acquisition_id=case.acquisition_id,
            timestamp=case.timestamp or datetime.now(UTC),
            # dedup: con N fotos, IMAGE aparecería N veces en la lista de outcomes.
            modalities=list(dict.fromkeys(o.modality for o in outcomes if o.ok)),
            ingestion=[o.ingestion for o in outcomes],
            gaussian_field_ref=campo,
            # El twin describe su propio campo. Sin esto, lo único que dice qué es
            # `scale_0` o `density` son líneas `comment` del PLY, que las personas leen y
            # los programas ignoran — y el PLY de 3DGS usa esos mismos nombres con otra
            # semántica, así que un lector no se queda sin entender: entiende MAL.
            esquema_campo=[] if campo is None else esquema_del_campo(self.store.load(campo)),
            surface_ref=mesh.artifact_ref if mesh.ok else None,
            image_refs=image_refs,
            n_primitives=cbct.n_primitives,
            regional=[obs for o in informes for obs in o.regional],
            medidas=[m for o in informes for m in o.medidas],
            provenance=Provenance(
                source_file=str(case.mesh if campo is None else case.cbct),
                modality=Modality.MESH if campo is None else Modality.CBCT,
                agent="agent-orchestrator@0.1.0",
                confidence=min(
                    (o.provenance.confidence for o in outcomes if o.provenance), default=0.0
                ),
                # Describe **el ensamblado**, que es código tipado sin modelo por medio —
                # no las observaciones que ensambla. Un informe ingerido con backend de
                # modelo entra aquí con sus `RegionalObservation` marcadas `inferred`, y
                # es ahí donde hay que mirarlo. Poner `inferred` en el snapshot porque
                # una de sus partes lo sea contagiaría la etiqueta a la malla y al CBCT,
                # que nadie infirió.
                derivation=Derivation.DETERMINISTIC,
            ),
        )

    # --- gate de human-in-the-loop --------------------------------------- #
    def _hitl_reasons(
        self, outcomes: list[IngestionOutput], snapshot: TwinSnapshot | None
    ) -> list[str]:
        """Motivos por los que este snapshot no debe persistirse sin revisión humana.

        El agente **no** decide: solo reporta estado y confianza. La decisión vive
        aquí, en una regla explícita y auditable, no dentro del agente.
        """
        reasons: list[str] = []
        if snapshot is None:
            reasons.append(
                "Sin campo gaussiano (CBCT ausente o fallido): no se pudo formar un TwinSnapshot."
            )
        elif snapshot.gaussian_field_ref is None:
            fallo = any(o.modality is Modality.CBCT and o.status is ModalityStatus.FAILED
                        for o in outcomes)
            reasons.append("El caso sale sin CBCT, porque "
                           + ("no se ha podido cargar" if fallo else "no lo trae")
                           + ": no lleva densidad ni raíces.")
        for outcome in outcomes:
            if outcome.status is ModalityStatus.FAILED:
                reasons.append(f"{outcome.agent} falló: {outcome.detail}")
            elif outcome.ok and outcome.provenance is not None:
                confidence = outcome.provenance.confidence
                if confidence < self.hitl_threshold:
                    reasons.append(
                        f"{outcome.agent} ingirió con confianza {confidence:.2f} "
                        f"(< {self.hitl_threshold:.2f}): revisar antes de persistir."
                    )
                reasons += outcome.hitl_reasons
                if any(o.timestamp is None for o in outcome.regional):
                    reasons.append(
                        f"{outcome.agent}: no se sabe de qué día es el informe "
                        f"{outcome.provenance.source_file[:23]}. O no lo dice, o trae varias "
                        "fechas y no está claro cuál es la suya. Sus datos van sin fecha."
                    )
        return reasons

    def _missing(self, modality: Modality) -> IngestionOutput:
        agent = self.agents[modality]
        return IngestionOutput(
            agent=f"{agent.name}@{agent.version}",
            modality=modality,
            support=agent.support,
            status=ModalityStatus.MISSING,
            detail="No se aportó esta modalidad en la adquisición.",
        )
