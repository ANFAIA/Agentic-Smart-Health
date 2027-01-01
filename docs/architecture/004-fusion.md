# ADR 004 — Fusión: registro geométrico y anclaje semántico

| | |
|---|---|
| **Estado** | **Aceptado** |
| **Fecha** | 2026-08-04 |
| **Decisor** | Equipo de desarrollo — Agentic Smart Health |
| **Ámbito** | Semana 5 · La capa de fusión del pipeline: qué agentes son, qué deciden y qué NO deciden |
| **Relacionado** | Contrato: [ADR 001](001-digital-twin-core-schemas.md) · Pipeline: [multi-agent-pipeline](multi-agent-pipeline.md) · Fallos: [ADR 003](003-verification-fault-tolerance.md) · Evidencia medida: [`exercise-point-transformer-teeth3ds`](../../notebooks/exercise-point-transformer-teeth3ds.md) |

---

## 1. Contexto y problema

El [pipeline](multi-agent-pipeline.md) sitúa la fusión en **dos etapas separadas por la
segmentación**:

```
[FUSIÓN GEOMÉTRICA]  registro malla↔CBCT (banda ε) · asigna color · NO usa FDI
   ▼
[SEGMENTACIÓN]       puebla region_id (FDI) sobre las gaussianas
   ▼
[FUSIÓN SEMÁNTICA]   ancla pH/observaciones al FDI · NO usa geometría
```

La issue #32 las agrupa bajo un único `fusion-agent`, pero **no comparten nada**: ni
entrada, ni dependencias, ni criterio de validación. La geométrica exige CBCT e intraoral
**del mismo paciente** —hay un lote de pares disponible, que pasa a ser el material de
referencia para validarla—; la semántica solo necesita el FDI que produce el
`segmentation-agent`.

Además hay tres huecos que la issue da por resueltos y no lo están: `Provenance` **no
tiene dónde guardar la transformación** que la reversibilidad exige; no está definido
**de qué se calcula la confianza** que dispara el gate HITL a 0.7; y no está decidido
**qué hacer cuando el informe y la segmentación discrepan** sobre qué diente es cual —
un caso que, según el experimento del Point Transformer, es el **más frecuente**, no un
borde raro.

---

## 2. Decisiones

### 2.1 Dos agentes, no uno

| agente | entrada | qué hace | qué NO hace |
|---|---|---|---|
| `geometric-fusion-agent` | `TwinSnapshot` con `mesh` + `cbct` | registra malla↔CBCT, asigna `color_superficie` | no lee ni escribe `region_id` |
| `semantic-fusion-agent` | `TwinSnapshot` con `region_id` poblado | ancla `RegionalObservation` al FDI | no toca geometría ni transforma nada |

**Por qué separados.** La regla del repo es *1 responsabilidad = 1 agente*, y aquí la
separación no es estética: entre ambos se ejecuta la segmentación, así que un agente
único tendría que invocarse dos veces con banderas y guardar estado entre llamadas.
Separarlos también los desacopla en el tiempo: la semántica se valida con Teeth3DS+ y la
geométrica con el lote de pares, que son materiales y criterios de aceptación distintos.

Ambos heredan el contrato de los agentes de ingesta: **no lanzan excepciones**, devuelven
estado + confianza, y mandan a cuarentena lo que no pueden procesar.

### 2.2 `Provenance` gana la transformación (cambio aditivo en `core-schemas`)

La reversibilidad exige poder deshacer lo que la fusión aplicó. `Provenance` hoy tiene
`source_file`, `modality`, `agent`, `confidence`, `ingested_at` — **nada donde guardar
una transformación**.

Se añade **un campo opcional**, con su propio modelo:

```python
class RigidTransform(BaseModel):
    rotation: tuple[float, float, float, float]   # cuaternión (w, x, y, z), normalizado
    translation: tuple[float, float, float]       # mm
    rms_mm: float | None                          # residuo del registro

class Provenance(BaseModel):
    ...
    transform: RigidTransform | None = None
```

- **Rígida, no una matriz 4×4 general.** Una 4×4 puede codificar **escala y cizalla**;
  el registro alinea dos medidas del **mismo objeto físico**, ambas en milímetros reales,
  así que no hay ninguna que representar. Si un ICP devolviera una escala espuria, la 4×4
  la guardaría sin protestar y la reversibilidad se rompería **en silencio**. Esta forma
  la hace *imposible de expresar*, y un validador rechaza el cuaternión no unitario —
  que es como se colaría una escala encubierta.
- **Invertirla es exacto**: conjugado del cuaternión y `-R⁻¹·t`, sin el mal
  condicionamiento de invertir una 4×4 cualquiera. Importa porque la reversibilidad
  exigida es < 0.1 mm, y el `.inverse()` del modelo la hace auditable.
- **Cuaternión `(w, x, y, z)`**: misma convención que `GaussianPrimitive.rotation`, ya
  establecida en el ADR 001.
- **Opcional y aditivo** → los agentes de ingesta lo dejan a `None` y nada se rompe.
  `core-schemas` ya testea esta forma de evolución (`test_models.py`). Contrato en
  **1.3.0**.
- **Va en `Provenance` y no en un modelo colgado aparte** porque la transformación tiene
  que viajar **con el valor que transformó**: si vive en otra tabla, invertirla exige un
  join, y en un fallo es justo lo que no quieres tener que reconstruir.

### 2.3 La confianza se deriva, y cada rama tiene su fórmula

El gate HITL está en **0.7**. De qué sale ese número:

**Geométrica** — del residuo del registro contra la banda de tolerancia:

```
confidence = clamp(1 − rms_solapado / ε, 0, 1)     y  0.0  si el solapamiento < min_overlap
```

Con `rms = 0` da 1.0; con `rms = ε` da 0.0. El gate en 0.7 equivale a exigir
`rms ≤ 0.3·ε`.

> **Enmienda 2026-08-10 (medida sobre dato real).** La fórmula original usaba el rms de
> la nube **completa**, y eso es incorrecto cuando las dos superficies no cubren lo mismo.
> Medido con [`scripts/registro_ios_cbct.py`](../../scripts/registro_ios_cbct.py) sobre un
> paciente con CBCT y escáner intraoral: **4,98 mm** sobre la nube entera frente a
> **0,452 mm** sobre los puntos que sí tienen contrapartida, *para el mismo registro*. El
> primero no describe el registro — describe qué fracción del escaneo intraoral es
> paladar, que no tiene esmalte contra el que emparejarse.
>
> Y hace falta la segunda mitad de la regla: **un solapamiento ridículo invalida el
> registro por bajo que salga el rms**, porque con cuatro puntos emparejados siempre hay
> alguna pose que los acerca. Por debajo de `min_overlap` (20 % por defecto) la confianza
> es 0 y el motivo se declara.

**Semántica** — el **eslabón más débil** de la cadena:

```
confidence = min(confianza_observación, confianza_FDI)
```

Se usa `min` y no el producto: encadenando pasos, el producto decae tan rápido que todo
acabaría bajo 0.7 por acumulación aritmética y no por desconfianza real. Anclar un pH a
un diente no puede ser más fiable que saber qué diente es.

### 2.4 Ante un conflicto FDI, la fusión NO decide: marca

Si el informe dice «caries en el 46» y la segmentación dice que ahí hay un 45, el
`semantic-fusion-agent`:

1. **Ancla la observación al FDI del informe** — es la fuente clínica.
2. **Fija `confidence = 0.0`** en la `Provenance` de esa observación.
3. Con eso **cae por debajo del gate y va a HITL**. No hace falta ningún campo nuevo:
   *la propia confianza es la marca*.

**Por qué no se resuelve automáticamente.** El experimento del Point Transformer midió
que el error dominante del modelo es exactamente el **desplazamiento al diente vecino**
(62-83% de los fallos), agravado en arcadas con piezas ausentes. Es decir: en un
desacuerdo de este tipo, el modelo es la parte **menos** fiable — pero el informe
tampoco es infalible. Elegir un ganador en silencio produciría el patrón que el
[ADR 003](003-verification-fault-tolerance.md) señala como el peor: un fallo **silencioso
e irreversible** sobre un dato clínico.

Detectar y escalar es barato. Equivocarse callando, no.

### 2.5 La fusión emite snapshot nuevo; la identidad es `acquisition_id`

- La fusión **nunca muta** el snapshot de entrada: emite uno nuevo con los valores
  derivados y su `Provenance`.
- La identidad de visita es **`acquisition_id`**.
- Al insertar en `PatientDigitalTwin`: si el `acquisition_id` ya está, **se reemplaza**;
  si no, se **añade preservando el orden temporal**.

Así, reejecutar la fusión sobre el mismo material es **idempotente** — cumple el «1
snapshot = 1 visita» de la issue #33 sin inflar la serie con visitas ficticias, y deja
la cadena de derivaciones auditable.

### 2.6 Registro: etapa gruesa + ICP multiescala, con ε **por par de modalidades**

- **Grueso**: barrido de SO(3) con ICP de criba (`icp_global`). El ADR preveía RANSAC
  sobre descriptores **FPFH**; la fuerza bruta resultó suficiente y no arrastra Open3D,
  porque la traslación la resuelve el propio ICP alineando centroides y solo hay que
  acertar la rotación.
- **Fino**: **ICP multiescala**, con **recorte de atípicos** (`trim`).
- Es la receta de **DDMF** ([arXiv:2203.05784](https://arxiv.org/abs/2203.05784)), validada
  sobre **503 pacientes CBCT+IOS emparejados**, con 0.17 mm de ASSD.

> **⚠ ε NO es la métrica de 0.1 mm del brief.** Son cantidades distintas y confundirlas
> sería un error de bulto:
>
> - **< 0.1 mm (brief)** = error de **reconstrucción de malla**: exportar el STL desde el
>   twin y compararlo con el que entró. Mide **reversibilidad** de una sola modalidad.
> - **ε (aquí)** = error de **alineamiento entre dos modalidades distintas**,
>   limitado por la resolución del CBCT (vóxel de 0,15–0,4 mm) y sus artefactos.
>
> El estado del arte publicado (0.17 mm) está por encima del 0.1 mm del brief, lo que
> confirma que no pueden ser la misma métrica.

**Enmienda 2026-08-10: ε deja de ser una constante.** Lo obliga la aritmética del gate.
`clamp(1 − rms/ε) ≥ 0.7` equivale a `rms ≤ 0.3·ε`, o sea **0,15 mm** con ε = 0,5. Un CBCT <!--const:DEFAULT_EPSILON_MM-->
de vóxel 0,30 mm y PSF medida de 425 µm no puede alcanzar eso ni en teoría, así que con
ε = 0,5 la fusión **intraoral↔CBCT no podría pasar el gate nunca**.

La lectura correcta de ε no es «la precisión que quiero» sino **«el error a partir del
cual el resultado deja de servir»**. Para medir una recesión gingival de 1-3 mm, un
registro con 1,5 mm de error ya no sirve:

| par de modalidades | ε | de dónde sale |
|---|---|---|
| malla derivada del propio volumen | **0,5 mm** | alineadas por construcción; es el caso fácil | <!--const:DEFAULT_EPSILON_MM-->
| **intraoral ↔ CBCT** | **1,5 mm** | mejor registro alcanzable medido = 0,452 mm → confianza 0,70 |

### 2.6.1 Recortar atípicos tiene un coste que no es obvio

El recorte es imprescindible cuando las superficies no cubren lo mismo, pero **destruye la
capacidad de discriminar entre poses**: a una pose equivocada le basta con que la fracción
conservada caiga cerca. Medido: con `trim = 0.35` la búsqueda global no recupera ni una
transformación **conocida sobre la misma nube**; con `0.70` y `1.0` sí.

De ahí la regla: **cribar flojo y refinar fuerte**. Un único valor de recorte para todo el
registro es un error de diseño.

### 2.6.2 Enmienda 2026-11-20: un registro anatómico opcional, sin azar y sin vueltas

**Retirada el 2027-01-01 (§2.6.4).**

La medida 1 sobre el caso B
([`consistencia-registro-caso-b.md`](../research/consistencia-registro-caso-b.md)) mostró
dos fallos del camino de series densas:
- la pose cambia 1–3 mm con la semilla de la submuestra y con el orden de los vértices. Se midió con
  escaneos de antes de cambiar las coronas; con el que corresponde a ese CBCT, la semilla la mueve
  0,3–2,1 mm;
- en ~30 % de semillas da la vuelta, con el mismo rms que una pose buena.

Se añadió como opción un registro que orientaba con los ejes FDI del escáner y los LPS del CBCT,
ajustaba contornos del CBCT a una banda por diente desde arranques fijos y vetaba lo que contradecía la
anatomía. En pacientes simulados dejaba las coronas a 1 mm de mediana y la mitad de los escaneos fuera de
1,5 mm ([`registro-simulado.md`](../research/registro-simulado.md) §7). De él queda el veto:
`RegistrationResult.veto`, que pone la confianza a 0. Diseño y resultados:
[`registro-anatomico.md`](../research/registro-anatomico.md).

### 2.6.3 Enmienda 2026-12-31: se registra por el borde de cada diente

En pacientes simulados, donde se sabe la respuesta, el registro por defecto dejaba las coronas a 23 mm
de su sitio con la serie completa y a 3,7 mm con huecos
([`registro-simulado.md`](../research/registro-simulado.md)). Sus dos caminos emparejan puntos, y se
van de la pose correcta aunque arranquen en ella.

`fusion_agents.bordes` pasa a ser `auto`:
- busca la pose en la que más baja el gris al cruzar la superficie de la corona, y prueba todas las
  orientaciones y posiciones: no hay arranque, ni semilla, ni umbral de HU;
- se veta (confianza 0) si otra pose encaja casi igual o si uno de cada tres dientes no encaja;
- necesita las etiquetas FDI del escáner; sin ellas se usa el ICP de siempre, y el gate lo dice.

El cambio lo decidió una sola medida en 24 escaneos apartados, con los criterios fijados antes: 0,14 mm
de error mediano con la serie completa y con huecos, y el peor punto de corona a 0,76 mm.
Hasta entonces `auto` registraba por cortes si la serie tenía huecos, y con el ICP clásico si no.
Diseño y límites: [`registro-por-bordes.md`](../research/registro-por-bordes.md).

### 2.6.4 Enmienda 2027-01-01: se quitan el registro por cortes y el anatómico

El registro por bordes los gana en todo lo medido, y mantenerlos confunde a quien lee y cuesta en cada
cambio. Quedan dos:
- `auto`, por el borde de cada diente;
- `clasico`, el ICP de siempre, al que cae `auto` cuando el escaneo no trae etiquetas FDI.

El código quitado está en el commit `0146eba08b5c95d280fb585d42d2269d148c507c`, y lo que enseñó, en sus
notas: [`registro-por-cortes.md`](../research/registro-por-cortes.md) y
[`registro-anatomico.md`](../research/registro-anatomico.md). Un `.uos` que diga `icp_slices` o
`icp_anatomical` se lee y se valida como antes.

### 2.7 El registro se valida en dos niveles

Separar **corrección del algoritmo** de **calidad sobre dato clínico**, porque fallan por
motivos distintos y confundirlos deja agujeros:

| nivel | material | criterio |
|---|---|---|
| **unitario** | una malla y **una copia suya** a la que se aplica una transformación **conocida** | el algoritmo debe **recuperar esa transformación** dentro de ε |
| **integración** | el lote de pares CBCT+IOS reales | ASSD sobre puntos de control, contra la banda ε |

> **El nivel unitario destapó algo que el de integración no habría visto.** Con una
> transformación conocida, el ICP fino **no falla ruidosamente**: converge y se queda en un
> mínimo local a ~0,43 mm —una cifra que *parece* un buen registro— con una pose que no es
> la correcta, y lo hace en las cuatro rotaciones probadas. La etapa gruesa recupera la
> transformación exacta (< 0,01 mm). Un fallo ruidoso se ve solo; éste hay que ir a
> buscarlo, y por eso este nivel de validación no es opcional.

El nivel unitario es el que hace testeable el agente **sin datos clínicos y sin GPU**: la
verdad de referencia es exacta porque la fabricas tú, así que un fallo ahí es del
algoritmo, no del dato. El de integración es el que dice si el registro sirve en la
realidad, con la resolución y los artefactos del CBCT de por medio.

Un agente que solo pasa el segundo no es auditable; uno que solo pasa el primero no está
validado.

### 2.8 El color sale de la malla; la foto es otro problema

**Fuente canónica: el color por vértice de la malla intraoral.** No hay que registrarlo
contra nada — *está* en la malla. Lo único que hace falta es lo que la fusión geométrica
ya resuelve: llevar malla y campo al mismo sistema. Después, cada gaussiana **dentro de
la banda ε** toma el color de su vértice más cercano. Es literalmente lo que el
[ADR 001](001-digital-twin-core-schemas.md) describe: *«None si la gaussiana no cae en la
banda ε de la superficie»*.

**La ausencia es una respuesta válida.** Si la malla viene pelada (STL) o su color es un
*placeholder* —el gris plano y uniforme de Teeth3DS+—, `color_superficie = None`.
Declarado, no inventado. Hay precedente: el `mesh-agent` ya trata ese gris como
**ausencia**.

**El color desde fotos queda FUERA de este agente.** La razón está medida, no es una
preferencia: el notebook 07 proyectó la foto oclusal sobre las coronas y el **ICP no baja
de IoU ≈ 0,55**, porque el error residual es **no-rígido** —perspectiva de una foto
intraoral sin calibrar, con retractor— y una transformación rígida no lo corrige.

Es decir: **foto↔malla y CBCT↔malla no son el mismo problema.** Uno es rígido y el otro
no. Meterlos en el mismo agente sería juntar dos cosas distintas bajo un nombre. La Vía B
multi-vista del notebook 07 será el primer caso de quien lo aborde, con su propia decisión.

> **Consecuencia práctica que conviene declarar.** Con los datos de hoy el resultado será
> **`None` casi siempre**: Teeth3DS+ es gris plano y Bite2Text es STL pelado. La
> transferencia existirá y estará testeada, pero solo se ejercitará de verdad cuando entre
> un escáner que exporte color real por vértice. Ese `None` **no es un bug**.

> **Dónde se persiste, que la issue #32 daba por hecho.** «Poblar `color_superficie` en el
> snapshot» no es posible tal cual: ese campo vive en `GaussianPrimitive`, y el
> `TwinSnapshot` solo guarda una **referencia por hash** al campo gaussiano. El agente
> **calcula** los colores y quién sea dueño del `ArtifactStore` los materializa. Mantener
> esa frontera es lo que evita que un agente de fusión acabe reescribiendo blobs pesados.

---

## 3. Alternativas consideradas

| Alternativa | Por qué se descarta |
|---|---|
| Un solo `fusion-agent` con dos modos | Obliga a estado entre invocaciones y acopla dos ramas con viabilidad distinta |
| Transformación en un modelo `Registration` aparte | Semánticamente más limpio, pero invertir un valor exigiría un join justo cuando algo ha fallado |
| Confianza como producto de las etapas | Decae por aritmética, no por desconfianza: saturaría el gate de falsos positivos |
| Resolver el conflicto FDI por confianza | Es exactamente el fallo silencioso que el ADR 003 quiere evitar, sobre un dato clínico |
| Mutar el snapshot en sitio | Rompe reversibilidad y event sourcing |
| Validar el registro solo con mallas derivadas del propio volumen | Quedan alineadas por construcción: no hay nada que registrar, así que no validan el algoritmo |

---

## 4. Consecuencias

**A favor**

- Las dos ramas se pueden construir y testear en paralelo, cada una con su material y su
  criterio de aceptación.
- La reversibilidad deja de ser una intención: la transformación viaja con el dato.
- El desacuerdo FDI se convierte en el **primer caso de uso real de HITL**, con criterio
  medido detrás en vez de intuición.
- Idempotencia por `acquisition_id`: la fusión se puede reejecutar sin ensuciar la serie.

**En contra**

- **Toca `core-schemas`**, que es el contrato compartido. Aditivo y opcional, pero obliga
  a versionar y a repasar los tests del paquete.
- La rama geométrica queda **atada a un lote de pares concreto**: hasta validarla contra
  más de una fuente, ε y las cifras de calidad valen para ese material, no en general.
- La regla de conflicto **generará trabajo humano** proporcional al error del
  `segmentation-agent`. Es el precio consciente de no corromper datos en silencio.

---

## 5. Qué NO cambia respecto al ADR 001

- Los tres soportes geométricos, el campo gaussiano referenciado por hash y el enfoque
  snapshot-céntrico.
- `region_id` (FDI) sigue siendo el ancla semántica: la fusión semántica **la usa**, no
  la redefine.
- `Provenance` por observación: se **extiende**, no se sustituye.
- La validación *fail-loud* del contrato.

---

## 6. Referencias

- [ADR 001 — Contrato de datos](001-digital-twin-core-schemas.md)
- [ADR 003 — Verificación y tolerancia a fallos](003-verification-fault-tolerance.md)
- [Arquitectura del pipeline multiagente](multi-agent-pipeline.md)
- [Experimento Point Transformer — perfil de error de la numeración FDI](../../notebooks/exercise-point-transformer-teeth3ds.md)
- DDMF — Deep Dental Multimodal Fusion, [arXiv:2203.05784](https://arxiv.org/abs/2203.05784), *Patterns* 2023
