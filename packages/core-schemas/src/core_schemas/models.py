"""
Modelos base del Digital Twin dental — Agentic Smart Health.

Traducción a Pydantic v2 del diseño conceptual de la Semana 1:

  1. Cómo RGS (CBCT + 3DGS) guarda la densidad radiológica en la primitiva
     gaussiana  →  `GaussianPrimitive` (θₙ = {c, Σ, σ}).
  2. Extensión con metadatos clínicos de distinto soporte geométrico:
       · densidad  σ            → volumétrico  (por gaussiana)
       · color_superficie       → superficial  (malla intraoral, solo la cáscara)
       · pH                     → regional     (informe, capa dispersa por FDI)
  3. Soporte de series temporales para evaluar la evolución clínica:
       modelo híbrido = snapshots por adquisición (geometría/densidad,
       reversibilidad) + observaciones regionales timestamped (evolución de
       atributos como el pH a lo largo del tiempo).

Nota de arquitectura: los arrays masivos de gaussianas (potencialmente
millones) viven como tensores/nubes de puntos en `3dgs-engine`. Aquí se
define el *contrato* de datos y los metadatos clínicos; `GaussianPrimitive`
documenta la unidad canónica y sirve para (de)serialización de conjuntos
pequeños, no para almacenar el campo completo en memoria como objetos Pydantic.

Las decisiones de diseño que justifican esta estructura están registradas en
`docs/architecture/001-digital-twin-core-schemas.md` (ADR 001).

Ref.: Lin et al., "Residual Gaussian Splatting for Ultra Sparse-View CBCT
Reconstruction", arXiv:2604.27552v1 (2026).
"""

from __future__ import annotations

import math
from datetime import UTC, datetime
from enum import Enum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# Versión del contrato de datos (SemVer). Se serializa en cada `TwinSnapshot`
# para que un JSON persistido declare bajo qué esquema se escribió y no quede
# "huérfano" si el contrato (o el formato del campo gaussiano) evoluciona.
#
# 1.3.0 — `Provenance.transform` (ADR 004): los agentes de fusión registran la
#         transformación rígida que aplicaron, para que sea invertible. Aditivo y
#         opcional: un JSON 1.2.0 sigue validando.
# 1.4.0 — `ClinicalAttributes` gana `n_raices`, `n_conductos` y `hallazgos`. Lo pidió
#         un informe real: los de CBCT con IA no traen pH —que era lo único que la
#         capa regional sabía recoger— sino anatomía radicular y hallazgos por pieza.
#         Todo opcional y con defecto, así que un JSON 1.3.0 sigue validando.
# 1.5.0 — `Medida` y `TwinSnapshot.medidas`: lo que el informe trae y el contrato NO
#         interpreta. Lo pidió otro informe real —un estudio de oclusión/ATM— cuyos ocho
#         índices no son por diente (son por lado y de la mordida entera), así que
#         `RegionalObservation` no podía alojarlos: exige un `FDICode`. TRES de esos
#         ocho estaban fuera de su propio rango normal y se tiraban enteros.
#         Aditivo y con defecto: un JSON 1.4.0 sigue validando.
# 1.6.0 — `ColumnaCampo` y `TwinSnapshot.esquema_campo`: el twin describe las columnas del
#         campo gaussiano **en máquina**. Antes todo lo necesario para interpretarlas
#         —que `scale_*` va en mm lineales, que `density` es σ y NO opacidad, que
#         `region_id` es ISO-3950— vivía en líneas `comment` del PLY, que las personas
#         leen y los programas ignoran. Aditivo y con defecto: un JSON 1.5.0 sigue
#         validando.
# 1.7.0 — `EstadoPieza` y `Denticion`: qué piezas tiene el paciente y cuáles le faltan. Lo
#         pidió la numeración del escáner, que se equivoca donde falta un diente
#         (`docs/research/numeracion-con-huecos.md`). Es un tipo nuevo y no entra en
#         `TwinSnapshot`: un JSON 1.6.0 sigue validando.
# 1.8.0 — `RecordEntry` y su `RecordTarget`, en `ficha.py`: la ficha dental, con una sola
#         forma para todos los datos (ADR 007). Tipos nuevos que no entran en
#         `TwinSnapshot`: un JSON 1.7.0 sigue validando.
# 1.9.0 — `RegionalObservation.timestamp` puede ser `None`: su fuente no dice de qué día es.
#         Antes había que poner algo, y se ponía la fecha del fichero del informe, que suele
#         ser la del día en que alguien lo copió. Un JSON 1.8.0 sigue validando.
# 1.10.0 — `Medida.error` (`MeasurementError`): cuánto puede fallar el valor y de qué clase es
#         ese error. Lo pidió la mordida, que lo calculaba y lo perdía al exportar. Aditivo y
#         opcional: un JSON 1.9.0 sigue validando.
# 1.11.0 — `TwinSnapshot.gaussian_field_ref` puede ser `None`: el caso no trae un CBCT que se pueda
#         cargar. Antes, sin CBCT no había snapshot, y con él se perdían el escaneo, las fotos y los
#         informes, que estaban bien. Un JSON 1.10.0 sigue validando.
SCHEMA_VERSION = "1.11.0"


# --------------------------------------------------------------------------- #
# Vocabulario controlado
# --------------------------------------------------------------------------- #
class Modality(str, Enum):
    """Fuente de la que procede un dato ingerido."""

    CBCT = "cbct"      # DICOM        → densidad σ (volumétrico)
    MESH = "mesh"      # malla intraoral (OBJ/PLY, color por vértice) → color_superficie
    REPORT = "report"  # PDF          → pH y otros atributos regionales
    IMAGE = "image"    # foto 2D


class ModalityStatus(str, Enum):
    """Resultado de la ingesta de una modalidad en un snapshot.

    Hace explícito el fallo/ausencia: un snapshot parcial deja de ser
    indistinguible de uno completo. Sin esto, «falta la malla» y «el agente de
    malla falló» serían el mismo silencio (ver ADR 001, manejo de fallos de ingesta).
    """

    OK = "ok"            # ingerida y traducida al contrato
    MISSING = "missing"  # no se aportó el fichero de esta modalidad
    FAILED = "failed"    # se intentó pero falló (corrupto, no parseable…)


class Derivation(str, Enum):
    """Cómo se obtuvo un valor: **leyéndolo** o **infiriéndolo**.

    No es lo mismo un pH que un patrón encontró escrito en el informe que uno que un
    modelo dedujo de la frase. Los dos pueden ser correctos, pero solo el primero se
    puede volver a obtener exactamente, auditar leyendo el patrón y defender diciendo
    «lo pone aquí». El segundo hay que defenderlo diciendo «un modelo lo interpretó
    así», que es una afirmación distinta y más débil — y la diferencia importa cuando
    lo que cuelga del valor es una decisión clínica.

    **Por qué no basta con `confidence`.** La confianza dice *cuánto* fiarse; esto dice
    *de qué*. Un regex con confianza 0,9 y un modelo con confianza 0,9 no son la misma
    afirmación, y sin este campo el twin los guarda idénticos.
    """

    DETERMINISTIC = "deterministic"  # regla, patrón o cálculo: reproducible byte a byte
    INFERRED = "inferred"            # un modelo lo propuso a partir del texto o la imagen


class Support(str, Enum):
    """Soporte geométrico sobre el que está definido un atributo clínico.

    Es la distinción clave del diseño: los tres atributos NO comparten soporte.
    Vocabulario controlado; el soporte se codifica *estructuralmente* según en
    qué modelo vive cada atributo (ver ADR 001, §4.1).
    """

    VOLUMETRIC = "volumetric"  # todo el volumen, por gaussiana (σ)
    SURFACE = "surface"        # solo la cáscara 2-manifold (color_superficie)
    REGIONAL = "regional"      # un valor por zona/diente (pH)


# Código ISO-FDI de dos dígitos. Permanente: [1-4][1-8]; temporal: [5-8][1-5].
FDICode = Annotated[
    str,
    Field(
        pattern=r"^([1-4][1-8]|[5-8][1-5])$",
        description="Diente en numeración ISO-FDI, p. ej. '16'.",
    ),
]


# --------------------------------------------------------------------------- #
# Resultado de ingesta por modalidad (manejo explícito de fallos/ausencias)
# --------------------------------------------------------------------------- #
class ModalityIngestion(BaseModel):
    """Estado de la ingesta de una modalidad concreta en un snapshot.

    Es el registro *fail-loud* del borde de ingesta: el orquestador anota aquí
    el resultado de cada modalidad que intentó (o esperaba) ingerir, de modo
    que un snapshot parcial lo declare en vez de llegar callado a exportación.
    """

    model_config = ConfigDict(extra="forbid")

    modality: Modality
    status: ModalityStatus
    detail: str | None = Field(
        default=None, description="Motivo si status != ok (p. ej. 'DICOM corrupto')."
    )


# --------------------------------------------------------------------------- #
# Trazabilidad (requisito de transparencia del proyecto: RGPD/HIPAA)
# --------------------------------------------------------------------------- #
class RigidTransform(BaseModel):
    """Transformación **rígida** aplicada a un valor derivado (ADR 004 §2.2).

    Rígida a propósito. El registro malla↔CBCT alinea dos medidas del **mismo
    objeto físico**, ambas en milímetros reales, así que no hay escala ni cizalla
    que representar. Una matriz 4×4 general sí podría codificarlas, y una escala
    espuria metida por un ICP con un mal día rompería en silencio la garantía de
    reversibilidad. Esta forma la hace **imposible de expresar**.

    Además invertirla es exacto y barato —el conjugado del cuaternión más una
    rotación de la traslación— sin el mal condicionamiento de invertir una 4×4.
    """

    model_config = ConfigDict(extra="forbid")

    rotation: tuple[float, float, float, float] = Field(
        description="Cuaternión (w, x, y, z) normalizado; misma convención que GaussianPrimitive."
    )
    translation: tuple[float, float, float] = Field(description="Traslación en mm.")
    rms_mm: float | None = Field(
        None, ge=0.0, description="Residuo RMS del registro, en mm. Alimenta la confianza."
    )

    @field_validator("rotation")
    @classmethod
    def _cuaternion_normalizado(cls, v: tuple[float, float, float, float]):
        """Un cuaternión sin normalizar codifica una escala encubierta."""
        norma = math.sqrt(sum(c * c for c in v))
        if not math.isclose(norma, 1.0, abs_tol=1e-6):
            raise ValueError(f"el cuaternión debe estar normalizado (norma = {norma:.6f})")
        return v

    def inverse(self) -> RigidTransform:
        """La transformación que deshace esta. Hace la reversibilidad auditable.

        Para un cuaternión unitario la inversa es su conjugado, y la traslación
        inversa es `-R⁻¹·t`.
        """
        w, x, y, z = self.rotation
        conj = (w, -x, -y, -z)
        rx, ry, rz = _rotar(conj, self.translation)
        return RigidTransform(rotation=conj, translation=(-rx, -ry, -rz), rms_mm=self.rms_mm)


def _rotar(
    q: tuple[float, float, float, float], v: tuple[float, float, float]
) -> tuple[float, float, float]:
    """Rota el vector `v` por el cuaternión unitario `q` = (w, x, y, z).

    Fórmula estándar `v + 2w·(u×v) + 2·u×(u×v)` con `u` la parte vectorial: evita
    construir la matriz de rotación y no necesita numpy (este paquete solo depende
    de pydantic).
    """
    w, ux, uy, uz = q
    vx, vy, vz = v
    tx = 2 * (uy * vz - uz * vy)
    ty = 2 * (uz * vx - ux * vz)
    tz = 2 * (ux * vy - uy * vx)
    return (
        vx + w * tx + (uy * tz - uz * ty),
        vy + w * ty + (uz * tx - ux * tz),
        vz + w * tz + (ux * ty - uy * tx),
    )


class Provenance(BaseModel):
    """Provenance de un valor: qué fichero, qué agente, cómo lo obtuvo y con qué confianza.

    Se adjunta a cada observación para garantizar la explicabilidad exigida:
    "qué dato se ingirió, qué transformación se aplicó y por qué".

    **Describe el paso que produjo ESTE valor, no todo lo que hay aguas arriba.** Un
    `TwinSnapshot` cuya `provenance` dice `deterministic` afirma que el ensamblado fue
    determinista, no que lo fueran sus observaciones: cada una lleva la suya, y es ahí
    donde hay que mirar. Es la misma granularidad que el ADR 001 §4.5 fija para la
    trazabilidad, aplicada ahora también a *cómo* se obtuvo el dato.

    **`derivation` puede ser `None`, y eso significa algo.** Significa **no declarado**,
    no «determinista». Es la misma distinción que `ModalityStatus` hace entre `MISSING`
    y `FAILED`: el silencio no puede pasar por una afirmación. Un valor sin `derivation`
    es un valor del que nadie dijo cómo salió, y quien lo consuma no debe darlo por
    reproducible.
    """

    model_config = ConfigDict(extra="forbid")

    source_file: str = Field(description="Ruta o URI del fichero de origen.")
    modality: Modality
    agent: str = Field(description="Agente de ingesta que produjo el valor.")
    # `default=` y no el primer posicional, en los dos: MyPy reconoce el valor por
    # defecto de un campo solo cuando viene por palabra clave (así está definido
    # `dataclass_transform`). Con el posicional da los campos por **obligatorios** y
    # marca error en cada `Provenance(...)` que no los pase — que son casi todos.
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    ingested_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    transform: RigidTransform | None = Field(
        default=None,
        description=(
            "Transformación rígida que el agente aplicó a este valor. `None` en ingesta "
            "(no transforma nada); la pueblan los agentes de fusión para que el cambio "
            "sea reversible. ADR 004 §2.2."
        ),
    )
    derivation: Derivation | None = Field(
        default=None,
        description=(
            "Cómo obtuvo el agente este valor. `None` = **no declarado**, que NO es lo "
            "mismo que determinista: es un valor del que nadie afirmó nada."
        ),
    )
    model: str | None = Field(
        default=None,
        description=(
            "Identificador del modelo que infirió el valor, como `backend:modelo` "
            "(p. ej. `llm:claude-sonnet-5`). Obligatorio si `derivation` es "
            "`inferred`, prohibido en cualquier otro caso."
        ),
    )

    @model_validator(mode="after")
    def _el_modelo_y_la_derivacion_van_juntos(self) -> Provenance:
        """Una inferencia sin modelo no es auditable; un modelo sin inferencia, mentira.

        Se valida como par y no como dos campos sueltos porque por separado admiten
        estados que no significan nada: «inferido por no se sabe quién» no permite
        reproducir ni revisar, y «determinista, con modelo» es una contradicción que
        alguien acabaría creyéndose. *Fail-loud* del ADR 001 §4.7: si el contrato no
        puede ser cierto, no se construye.
        """
        if self.derivation is Derivation.INFERRED and not self.model:
            raise ValueError(
                "`derivation='inferred'` exige declarar `model`: una inferencia sin "
                "modelo identificado no se puede auditar ni reproducir."
            )
        if self.model and self.derivation is not Derivation.INFERRED:
            raise ValueError(
                f"`model={self.model!r}` solo tiene sentido con `derivation='inferred'` "
                f"(está a {self.derivation!r})."
            )
        return self


# --------------------------------------------------------------------------- #
# Atributos por-punto: la primitiva gaussiana extendida  (θₙ⁺)
# --------------------------------------------------------------------------- #
class Color(BaseModel):
    """Color RGB de superficie (canal de apariencia reintroducido desde la malla intraoral).

    El color lo aporta el escáner intraoral como color por vértice en la malla
    (OBJ/PLY en el dataset Teeth3DS+). Un STL «pelado» no lleva color: por eso la
    fuente es la malla, no el formato STL.
    """

    model_config = ConfigDict(extra="forbid")

    r: int = Field(ge=0, le=255)
    g: int = Field(ge=0, le=255)
    b: int = Field(ge=0, le=255)


class GaussianPrimitive(BaseModel):
    """Primitiva gaussiana extendida  θₙ⁺  del Digital Twin.

    Núcleo heredado de RGS (Eq. 2/3):
        center     cₙ ∈ ℝ³
        scale/rot  → covarianza Σₙ
        density    σₙ ≥ 0   ← la "densidad" radiológica (reemplaza la opacidad α;
                              los armónicos esféricos se descartan por isotropía).

    Extensión clínica:
        color_superficie  → RGB de la malla intraoral (soporte SUPERFICIAL; None si
                            la gaussiana no cae en la banda ε de la superficie).
        region_id         → etiqueta FDI del diente; ancla semántica que une esta
                            primitiva con la capa regional (pH) y con las demás
                            modalidades.
    """

    model_config = ConfigDict(extra="forbid")

    # --- geometría (heredada del 3DGS estándar) ---
    center: tuple[float, float, float]
    scale: tuple[float, float, float]
    rotation: tuple[float, float, float, float] = Field(description="Cuaternión (w, x, y, z).")

    # --- densidad radiológica: soporte VOLUMÉTRICO ---
    density: float = Field(ge=0.0, description="σₙ ≥ 0, contribución de atenuación (Beer-Lambert).")

    # --- color de superficie: soporte SUPERFICIAL ---
    color_superficie: Color | None = None

    # --- ancla semántica hacia la capa regional ---
    region_id: FDICode | None = None


# --------------------------------------------------------------------------- #
# Atributos regionales: la capa dispersa  (pH y demás)  — soporte REGIONAL
# --------------------------------------------------------------------------- #
class Hallazgo(str, Enum):
    """Vocabulario controlado de hallazgos clínicos por diente.

    **Controlado y no texto libre**, por la misma razón que `Modality` o `Support`: un
    hallazgo tiene que poder compararse entre visitas y entre proveedores. «Signos de
    caries», «caries» y «lesión cariosa» son la misma cosa para un clínico y tres cosas
    distintas para un `==`, y una serie temporal construida sobre cadenas libres no se
    puede consultar.

    Los seis de aquí son los que **están medidos** sobre informes reales de CBCT con IA.
    Añadir uno es aditivo y no rompe nada; inventarlos por adelantado, en cambio, llena
    el vocabulario de términos que ningún extractor produce.
    """

    AUSENTE = "ausente"
    CARIES = "caries"
    RESTAURACION = "restauracion"
    CALCULO_PULPAR = "calculo_pulpar"
    PERDIDA_OSEA_PERIODONTAL = "perdida_osea_periodontal"
    APARATO_ORTODONCICO = "aparato_ortodoncico"


class EstadoPieza(str, Enum):
    """Qué hay en una posición de la dentadura, según una persona o un informe.

    ⚠️ **«No examinada» no es «ausente».** Una lista que solo nombra las piezas que faltan no
    dice nada de las demás, y darlas por presentes sería inventarlo.
    """

    PRESENTE = "presente"
    AUSENTE = "ausente"
    # Con corona o sin ella: el escaneo puede enseñar un diente en ese sitio o no.
    IMPLANTE = "implante"
    NO_EXAMINADA = "no_examinada"


class Denticion(BaseModel):
    """El estado de cada pieza del paciente: la lista con la que se numera un escaneo.

    **Por qué existe.** El modelo que numera los dientes de un escaneo cuenta posiciones, así
    que donde falta una pieza se equivoca de número. El dentista ya sabe cuáles faltan. Esto
    es ese dato, en un fichero que una persona puede abrir, corregir y dar por bueno.

    Es capa 1: lo declara una persona o un informe, nunca un modelo. Lo que un modelo cree
    ver en el escaneo se compara CON esta lista, no se escribe EN ella.
    """

    model_config = ConfigDict(extra="forbid")

    origen: Literal["odontograma", "informe", "persona"] = Field(
        description="De dónde sale la lista.")
    fuentes: list[str] = Field(
        default_factory=list,
        description="Identidad de los ficheros de los que se leyó (`sha256:…`). Sin nombres "
        "de fichero, que suelen llevar datos del paciente.")
    revisada: bool = Field(
        default=False,
        description="Si una persona la ha dado por buena. Una lista leída de un informe por "
        "reglas nace en `false`, y numerar con ella lo manda a revisión.")
    piezas: dict[FDICode, EstadoPieza] = Field(
        description="Estado por código FDI, permanentes (11-48) y de leche (51-85). Lo que no "
        "está aquí es `no_examinada`.")

    def estado(self, fdi: int | str) -> EstadoPieza:
        """El estado de una pieza; `NO_EXAMINADA` si la lista no la nombra."""
        return self.piezas.get(str(fdi), EstadoPieza.NO_EXAMINADA)


class ColorCorona(BaseModel):
    """El color MEDIDO de una corona, por tercios, y de qué fotografía salió.

    **Por tercios y no un color por diente**, porque un diente no es de un color: se
    oscurece hacia el cuello y se vuelve translúcido hacia el borde. Es como se toma el
    tono en clínica —una guía VITA da un valor por tercio— y da un degradado natural
    *dentro* de la pieza sin interpolar entre piezas.

    **En CIELAB y no en RGB.** Lo que se declara es la medida; el RGB es una forma de
    pintarla y depende del espacio de color de quien la pinte. `L*` va de 0 a 100 y
    `a*`/`b*` caben de sobra en ±128.

    ⚠️ **Esto es color medido, NO un tono certificado.** Sin corregir, el `L*` de un caso
    real bajaba 22,7 puntos entre el 21 y el 27 —correlación −0,86 con la distancia a la
    línea media—: eso no es que los molares sean más oscuros, es el flash cayendo hacia el
    fondo de la boca. `correccion_iluminacion` dice si esa caída se descontó y con qué
    pendiente. Aun descontada, el NIVEL absoluto sigue sin calibrar: para afirmar un tono
    de guía haría falta una referencia gris dentro del encuadre, y una serie clínica no la
    lleva. Lo que se puede afirmar es la comparación entre piezas del mismo caso.
    """

    model_config = ConfigDict(extra="forbid")

    cervical: tuple[float, float, float]
    medio: tuple[float, float, float]
    incisal: tuple[float, float, float]
    foto_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    """De qué fotografía salió. El nombre del fichero NO viaja: lleva datos del paciente."""
    n_pixeles: int = Field(ge=1)
    """Sobre cuántos píxeles se tomó la mediana. Una medida sin su soporte no se puede pesar."""
    correccion_iluminacion: tuple[float, float, float] | None = None
    """Pendiente por canal con la que se descontó la caída del flash usando la encía del
    propio paciente como referencia, o `None` si la pieza NO se pudo corregir.

    ⚠️ **Ausente no es cero: es «no comparable».** Una pieza sin corregir lleva dentro lo
    lejos que le llegó el flash, así que su `L*` no se puede poner al lado del de una
    corregida. Por eso el campo es opcional y no un `0.0` por defecto."""


class ClinicalAttributes(BaseModel):
    """Metadatos clínicos definidos por zona/diente (no por punto).

    Un valor por región FDI. Extensible: hoy el pH, la anatomía radicular, los hallazgos y
    el color de la corona; mañana movilidad, sangrado, profundidad de sondaje.

    ⚠️ **El color entró aquí y antes estaba excluido a propósito.** Esta docstring decía
    «el color y la densidad viven en `GaussianPrimitive`», y para la densidad sigue siendo
    cierto. Para el color dejó de serlo al medirlo: proyectar una fotografía vértice a
    vértice exige resolver su pose, y de seis fotos aprovechables de un caso real **solo
    una** la resuelve — el 35 % de la superficie se queda sin medida y hay que rellenarla.
    Por pieza no hay nada que rellenar, la mediana de miles de píxeles aguanta un brillo, y
    un vértice mal segmentado recibe el color de un diente vecino en vez de una sombra. El
    color medido es REGIONAL; el per-primitiva que queda en el campo es presentación.

    **Por qué la anatomía radicular vive aquí y no en el campo gaussiano.** El número de
    raíces y de conductos es una propiedad *del diente*, no de un punto: no hay forma de
    repartir «3 conductos» entre las gaussianas de la pieza. Y tiene un uso que ningún
    otro atributo da — es **verificable contra la geometría**: un segmentador de CBCT que
    encuentre dos raíces donde el informe dice tres está fallando de una forma concreta y
    medible, sin necesidad de anotar el volumen.
    """

    model_config = ConfigDict(extra="forbid")

    ph: float | None = Field(default=None, ge=0.0, le=14.0)
    n_raices: int | None = Field(
        default=None, ge=1, le=5,
        description="Raíces de la pieza. El máximo anatómico es 4-5 en molares superiores.",
    )
    n_conductos: int | None = Field(
        default=None, ge=1, le=8,
        description="Conductos radiculares. Puede superar al número de raíces.",
    )
    hallazgos: list[Hallazgo] = Field(
        default_factory=list,
        description="Hallazgos del informe para esta pieza, en vocabulario controlado.",
    )
    color: ColorCorona | None = Field(
        default=None,
        description="Color medido de la corona por tercios. Ver `ColorCorona`.",
    )


class MeasurementError(BaseModel):
    """Cuánto puede fallar una medida, y qué clase de error es.

    Son tres casos: se conoce y vale tanto; se intentó y no se conoce (`value` vacío); nadie lo
    declaró, y entonces no hay error que escribir. Un cero no es ninguno de los dos últimos.

    ⚠️ Precisión y exactitud no son lo mismo. Un aparato mal calibrado repite siempre el mismo
    número: es preciso, y se equivoca.

    Las descripciones van en inglés porque de ellas sale la tabla de la especificación.
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    kind: Literal["precision", "accuracy"] = Field(
        description="`precision`: how much the value changes when the same thing is measured "
        "another way. `accuracy`: how far it is from an independent reference.")
    value: float | None = Field(
        ge=0, strict=True,
        description="Size of the error, in the unit of the measurement. `null` when it was tried "
        "and is not known, which is not the same as 0.")
    method: str = Field(
        pattern=r"\S",
        description="One sentence: how the error was worked out or, when `value` is `null`, why it "
        "is not known.")


class Medida(BaseModel):
    """Un valor del informe que el contrato **captura sin interpretar**.

    **Por qué existe.** `ClinicalAttributes` es cerrado a propósito: lo que entra ahí está
    tipado, acotado y verificable. Pero un informe clínico real trae más de lo que
    anticipamos, y lo que no cabía **desaparecía**. Medido: un estudio de oclusión con
    ocho índices —dos de ellos fuera de su propio rango normal— salía del `report-agent`
    con cero hallazgos y confianza 0,00.

    **Por qué no va en `ClinicalAttributes`.** Dos motivos, y los dos importan:

    1. **No es por diente.** Los índices de oclusión son por lado y de la mordida entera.
       `RegionalObservation` exige un `FDICode`, así que colgarlos de un diente sería
       inventarse la localización. Por eso `medidas` cuelga del snapshot, no de la región.
    2. **No está interpretado, y tiene que notarse.** Un `ph` del contrato viene validado
       contra un rango clínico; una `Medida` no. Mezclarlos borraría la frontera entre
       «esto lo entendemos» y «esto lo hemos guardado», y alguien acabaría diagnosticando
       sobre lo segundo creyendo que era lo primero.

    **El rango lo pone el informe, no nosotros.** Los informes de instrumentación traen su
    intervalo de referencia impreso al lado del valor. Eso permite decir «el informe dice
    90-100 y reporta 89,34» **sin saber qué es TORS**: se señala lo que el propio documento
    considera anómalo, que es captura honesta y no interpretación clínica.
    """

    model_config = ConfigDict(extra="forbid")

    nombre: str = Field(description="Como lo llama el informe: `POC TA`, `TORS`, `ASIM`.")
    valor: float
    unidad: str = Field(default="", description="Tal cual la escribe el informe (`%`, `mm`).")
    normal_min: float | None = Field(default=None)
    normal_max: float | None = Field(default=None)
    lado: str | None = Field(
        default=None,
        description="Lateralidad tal cual la marca el informe (`I`, `D`, `A`). No se "
        "traduce: cada fabricante usa su código y mapearlo sería suponer.",
    )
    texto: str = Field(
        default="",
        description="La línea literal de la que salió. Es lo que hace auditable una "
        "captura que nadie ha interpretado.",
    )
    error: MeasurementError | None = Field(
        default=None,
        description="Vacío: nadie lo declaró. No es un cero, ni que se intentara sin éxito.",
    )
    provenance: Provenance

    @property
    def fuera_de_rango(self) -> bool | None:
        """`None` si el informe no declaró rango — que es distinto de «está bien»."""
        if self.normal_min is None and self.normal_max is None:
            return None
        bajo = self.normal_min is not None and self.valor < self.normal_min
        alto = self.normal_max is not None and self.valor > self.normal_max
        return bajo or alto


class ColumnaCampo(BaseModel):
    """Qué es una columna del campo gaussiano, dicho **en máquina**.

    **Por qué existe.** El PLY que exporta el pipeline ya declara todo lo necesario para
    interpretarlo… en líneas `comment`:

        comment density es sigma_n normalizada en [0,1] (atenuacion Beer-Lambert), NO opacidad
        comment scale en mm; rot es cuaternion (w,x,y,z)
        comment region_id es el codigo FDI por gaussiana, 0 = sin asignar

    Las personas las leen; los programas, no. Y el riesgo no es que un lector no entienda
    el fichero: es que **lo entienda mal sin enterarse**. El PLY de facto de 3DGS usa los
    mismos nombres `scale_0..2` y `rot_0..3` con **semántica distinta** —guarda el
    logaritmo de la escala, no milímetros—, así que un visor estándar abriendo esto no
    fallaría: exponenciaría nuestros milímetros y renderizaría basura con muy buen aspecto.

    Esto es lo que convierte «un fichero que sabemos leer» en **un formato**: cualquiera
    puede interpretar el campo sin nuestro código fuente, y una columna nueva llega
    describiéndose sola.
    """

    model_config = ConfigDict(extra="forbid")

    nombre: str = Field(description="Nombre de la propiedad en el PLY: `scale_0`, `density`.")
    unidad: str = Field(
        default="",
        description="Unidad física. Vacío para lo adimensional (un cuaternión, un código).",
    )
    escala: str = Field(
        default="linear",
        description="`linear` o `log`. Es lo que separa nuestros milímetros del logaritmo "
        "que guarda el PLY de 3DGS bajo el mismo nombre. ⚠️ El VALOR va en inglés y no en "
        "castellano (D-5): un lector bifurca sobre esta cadena, así que es formato de "
        "cable y no una etiqueta para nosotros. `significado` y `role` sí pueden quedarse.",
    )
    significado: str = Field(default="", description="Qué es, en una línea.")
    vocabulario: str | None = Field(
        default=None,
        description="Estándar del que sale el valor, si sale de uno: `ISO-3950` para el "
        "código FDI. Sin esto, `region_id` es un entero sin más.",
    )
    medido: bool = Field(
        default=True,
        description="Si el valor procede de una medida física o lo derivó un agente. La "
        "frontera entre lo medido y lo inferido es la disciplina de este contrato, y "
        "borrarla es cómo alguien acaba diagnosticando sobre una suposición.",
    )
    derivado_de: str | None = Field(
        default=None,
        description="Agente que la produjo, cuando `medido` es falso: "
        "`segmentation-agent@0.1.0`.",
    )


class RegionalObservation(BaseModel):
    """Una medición regional en un instante concreto (unidad de la serie temporal).

    La evolución clínica de un atributo (p. ej. el pH del diente 16) se reconstruye
    reuniendo las observaciones de esa `region_id` a través de los snapshots.
    """

    model_config = ConfigDict(extra="forbid")

    region_id: FDICode
    attributes: ClinicalAttributes
    timestamp: datetime | None = Field(
        description="Cuándo se observó. `None` si su fuente no lo dice. No tiene valor por "
        "defecto: quien no lo sabe tiene que decirlo.")
    provenance: Provenance


# --------------------------------------------------------------------------- #
# Series temporales: snapshot por adquisición + envoltorio del paciente
# --------------------------------------------------------------------------- #
class TwinSnapshot(BaseModel):
    """Estado completo del Digital Twin en una adquisición (visita/escaneo).

    Snapshot-céntrico por reversibilidad: cada snapshot es autocontenido y basta
    para regenerar la malla/imágenes de esa fecha. El campo gaussiano masivo no se
    embebe: se referencia por hash/URI al almacén de `3dgs-engine`.
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: str = Field(
        default=SCHEMA_VERSION,
        description="Versión del contrato bajo el que se escribió este snapshot (SemVer).",
    )
    acquisition_id: str
    timestamp: datetime
    modalities: list[Modality] = Field(
        default_factory=list,
        description="Modalidades presentes (status OK). El resultado completo por "
        "modalidad —incluidas las que faltan o fallaron— vive en `ingestion`.",
    )
    ingestion: list[ModalityIngestion] = Field(
        default_factory=list,
        description="Log autoritativo del resultado de ingesta por modalidad (fail-loud).",
    )
    gaussian_field_ref: str | None = Field(
        description="Hash/URI del campo gaussiano en 3dgs-engine. Invariante fail-loud: "
        "al cargar/exportar hay que validar que el blob referenciado existe; una "
        "referencia colgante es un error, no un modelo vacío silencioso. `None` si el caso "
        "no trae un CBCT que se pueda cargar: `ingestion` dice por qué. No tiene valor por "
        "defecto: quien no lo tenga tiene que decirlo.",
    )
    perfil_campo: str = Field(
        default="uos-twin/1.0",
        description="Perfil del campo gaussiano. **No es el PLY de 3DGS de facto** y por "
        "eso se declara: comparte nombres de propiedad con él y no su semántica, así que "
        "un lector tiene que poder NEGARSE en vez de adivinar.",
    )
    esquema_campo: list[ColumnaCampo] = Field(
        default_factory=list,
        description="Qué es cada columna del campo referenciado. Ver `ColumnaCampo`.",
    )
    surface_ref: str | None = Field(
        default=None,
        description="Hash/URI de la malla intraoral ingerida (posiciones, normales, "
        "color por vértice). Existe porque el `mesh-agent` produce un artefacto "
        "propio ANTES de la fusión geométrica: hasta que el color se transfiera a "
        "las gaussianas de la banda ε, la superficie no tiene otro sitio donde "
        "vivir dentro del contrato. Mismo invariante fail-loud que "
        "`gaussian_field_ref`: una referencia colgante es un error.",
    )
    image_refs: list[str] = Field(
        default_factory=list,
        description="Hash/URI de las fotos intraorales ingeridas (píxeles RGB, sin EXIF). "
        "Es una **lista** porque una adquisición trae varias fotos (p. ej. 5 en "
        "Bite2Text). Como el `surface_ref`, es apariencia **pre-fusión**: la foto "
        "existe en el contrato antes de que la fusión geométrica proyecte su color "
        "sobre las gaussianas. Mismo invariante fail-loud: una referencia colgante "
        "es un error.",
    )
    apariencia_ref: str | None = Field(
        default=None,
        description="Hash/URI de la capa de apariencia entrenada con gsplat (perfil "
        "'uos-gs-appearance/1.0'). Es el PLY en formato INRIA con un degradado de "
        "dos tonos tomados de las fotos —NO color medido— del "
        "paciente optimizado contra fotos intraorales. No es el campo de densidad "
        "(medido en HU) ni el visor (decimado para pantalla): es una capa derivada "
        "que añade el color que el CBCT no puede medir. Null si no se entrenó "
        "apariencia. Mismo invariante fail-loud: referencia colgante = error.",
    )
    n_primitives: int | None = Field(default=None, ge=0)
    medidas: list[Medida] = Field(
        default_factory=list,
        description="Valores del informe que el contrato no interpreta y que **no son "
        "por diente**: índices de oclusión, cargas por lado, cualquier medida de "
        "instrumentación. Ver `Medida`.",
    )
    regional: list[RegionalObservation] = Field(default_factory=list)
    provenance: Provenance


class PatientDigitalTwin(BaseModel):
    """Gemelo digital del paciente: secuencia temporal de snapshots.

    `patient_id` es un seudónimo (nunca un identificador directo), acorde con la
    soberanía del dato y RGPD/HIPAA.
    """

    model_config = ConfigDict(extra="forbid")

    patient_id: str = Field(description="Identificador seudonimizado del paciente.")
    snapshots: list[TwinSnapshot] = Field(default_factory=list)

    def latest(self) -> TwinSnapshot | None:
        """Snapshot más reciente por timestamp."""
        return max(self.snapshots, key=lambda s: s.timestamp, default=None)

    def series(self, region_id: str, attribute: str = "ph") -> list[tuple[datetime, float]]:
        """Serie temporal ``(instante, valor)`` de un atributo regional.

        Recorre todos los snapshots y extrae, para la región FDI pedida, el valor
        del atributo indicado. Es la consulta que sostiene la Tarea 3: evaluar la
        evolución clínica del paciente a lo largo del tiempo. Las observaciones sin fecha no
        entran: no se sabe dónde van.
        """
        out: list[tuple[datetime, float]] = []
        for snap in self.snapshots:
            for obs in snap.regional:
                if obs.region_id == region_id and obs.timestamp is not None:
                    value = getattr(obs.attributes, attribute, None)
                    if value is not None:
                        out.append((obs.timestamp, value))
        return sorted(out, key=lambda tv: tv[0])
