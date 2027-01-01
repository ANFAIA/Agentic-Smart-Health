# Arquitectura del pipeline multiagente dental

| | |
|---|---|
| **Estado** | Aceptado (diseño de alto nivel) |
| **Fecha** | 2026-07-15 |
| **Decisor** | Equipo de desarrollo — Agentic Smart Health |
| **Ámbito** | Semana 1-2 · Diseño de la arquitectura multiagente del pipeline |
| **Relacionado** | Contrato de datos: [ADR 001](001-digital-twin-core-schemas.md) · Física/formato: [`3dgs-clinical-extension`](../research/3dgs-clinical-extension.md) · Registro de agentes: [`AGENTS.md`](../../AGENTS.md) |

> Este documento fija la **arquitectura de alto nivel y los flujos de delegación**
> del ecosistema multiagente. Es un entregable de **diseño**: esboza los
> mecanismos y **nombra explícitamente** las decisiones cuyo detalle depende de un
> PoC (spike). No implementa nada — el *qué* de los datos vive en
> [`core-schemas`](../../packages/core-schemas/), el *cómo* de cada pieza llegará
> con los MVP escalonados.

## 0. Vista de conjunto (para quien llega nuevo)

Si es tu primer contacto con el sistema, lee **solo esta sección**: te da el mapa
antes del detalle. El resto del documento formaliza cada pieza.

**La idea en una frase:** varios **agentes** (trabajadores con una única
responsabilidad) traducen ficheros clínicos heterogéneos a un **documento común**
(el `TwinSnapshot`), lo enriquecen y lo materializan para que un **visor** lo
muestre. Un **orquestador** reparte el trabajo.

**Las 6 capas** (de fuera hacia dentro):

| Capa | Qué es | Componente en el repo |
|---|---|---|
| **Visualización** | Lo que ve el usuario | canal de visor del exportador (HTML autocontenido) · VTK / 3D Slicer leyendo los ficheros abiertos |
| **Orquestación** | Reparte y ordena las tareas | `apps/agent-orchestrator` |
| **Agentes** | Hacen el trabajo (ingesta + análisis) | `cbct/mesh/report/image-agent`, `segmentation/pathology-agent`… |
| **Cerebro (LLM)** | Razona **dentro** de un agente (no es una capa central; no todos lo usan) | Claude / Ollama — hoy en `research-agent` y, si se pide, en `report-agent` |
| **Contrato de datos** | El idioma común por el que se hablan los agentes | `packages/core-schemas` → `TwinSnapshot` |
| **Almacén pesado** | Guarda los millones de gaussianas (referenciadas por hash) | `packages/3dgs-engine` |

> **La confusión típica:** «el modelo» (el LLM) **no** es el sistema entero ni una
> capa aparte — es la *cabeza pensante* de un agente concreto. El agente es el
> empleado (rol + herramientas + permisos); el orquestador reparte y coordina el
> trabajo; el `TwinSnapshot` es el documento que se pasan entre sí.

**El recorrido de un dato:**

```
Ficheros crudos (DICOM / malla OBJ / PDF / foto)
   │  [Agentes de INGESTA]        1 modalidad = 1 soporte = 1 agente
   ▼
TwinSnapshot  ──────────────►  core-schemas (idioma común); lo pesado → 3dgs-engine (por hash)
   │  [FUSIÓN GEOMÉTRICA]         registro malla↔CBCT (banda ε) · asigna color · NO usa FDI
   ▼
   │  [SEGMENTACIÓN]              puebla region_id (FDI) sobre las gaussianas
   ▼
   │  [FUSIÓN SEMÁNTICA]          ancla pH/observaciones al FDI · NO usa geometría
   ▼
TwinSnapshot fusionado
   │  [Agentes de ANÁLISIS]       enriquecen (patología…) · Human-in-the-loop
   ▼
   │  [EXPORT]                     JSON del contrato + campo .ply/.splat
   ▼
Visores (web three.js / VTK)  ◄── lo que ve el usuario

  agent-orchestrator coordina todo el recorrido de principio a fin.
```

> **Nota:** el orden de las fases de **fusión geométrica / segmentación / fusión
> semántica** es **provisional** (ver §6): solo es firme que la fusión semántica va
> tras la segmentación (dependencia del ancla FDI). La rama geométrica —fuente de
> color y registro malla↔CBCT— sigue abierta.

> **Dónde encaja lo construido hasta ahora:** el
> [PoC MVP 1](../../notebooks/README.md) (`notebooks/01-vtk-3dgs-poc.ipynb`) es un
> adelanto **manual** del tramo `mesh-agent` → `3dgs-engine` → visor VTK — sin
> orquestador ni LLM todavía — para validar que las piezas encajan.

---

### Cobertura de la issue *Diseño de Arquitectura Multiagente (Semana 1-2)*

| # | Tarea | Dónde se resuelve | Estado |
|---|---|---|---|
| 1 | Contratos de datos de ingesta (DICOM, escaneos) | [ADR 001](001-digital-twin-core-schemas.md) + [§2](#2-tarea-1--contratos-de-ingesta) | ✅ (contrato cerrado; borde de ingesta definido) |
| 2 | Mecanismo de fusión (radiografía ↔ malla 3D/3DGS) | [§3](#3-tarea-2--mecanismo-de-fusión-espacial) | ✅ diseño esbozado · ⚠ algoritmo pendiente de spike |
| 3 | Roles de agentes de análisis + `AGENTS.md` | [§4](#4-tarea-3--agentes-de-análisis) + [`AGENTS.md`](../../AGENTS.md) | ✅ roles esbozados y registrados (stubs `planned`) |
| 4 | Formato y pipeline de exportación | [§5](#5-tarea-4--formato-y-pipeline-de-exportación) | ✅ diseño esbozado · ✅ **canal de malla implementado** (`export-agent`, STL) · ⚠ formato del campo gaussiano pendiente de spike |
| 5 | Diagrama de arquitectura | [§1](#1-arquitectura-de-alto-nivel) | ✅ este documento |

> **Tres niveles, para evitar malentendidos.** Este documento **esboza el diseño**
> (nivel 1). Las decisiones irreversibles de detalle — el algoritmo exacto de
> fusión y el formato exacto de export — se **fijan tras el spike** (nivel 2). La
> **implementación** de la fusión multimodal completa es trabajo posterior, fuera
> de esta issue (nivel 3).

---

## 1. Arquitectura de alto nivel

El sistema es un pipeline por **fases**, coordinado por `agent-orchestrator`, donde
cada agente tiene **responsabilidad única** y se comunica con los demás
**exclusivamente a través del contrato de datos** de `core-schemas` (principio de
AGENTS.md). El `TwinSnapshot` es el punto de encuentro: los agentes de ingesta lo
**producen**, los de análisis lo **consumen y enriquecen**, y la capa de export lo
**materializa** para la visualización.

```mermaid
flowchart LR
  subgraph ING["1 · Ingesta — 1 modalidad = 1 soporte = 1 agente"]
    direction TB
    A1["cbct-agent<br/>DICOM → σ (volumétrico)"]
    A2["mesh-agent<br/>malla → color (superficial)"]
    A3["report-agent<br/>PDF → pH (regional)"]
  end
  subgraph FG["2 · Fusión geométrica"]
    RG["registro malla ↔ CBCT (banda ε)<br/>asigna color · NO usa FDI"]
  end
  subgraph SEG["3 · Segmentación"]
    SG["segmentation-agent<br/>puebla region_id (FDI)"]
  end
  subgraph FS["4 · Fusión semántica"]
    RS["ancla FDI (region_id)<br/>cuelga pH/observaciones del diente"]
  end
  subgraph TW["Digital Twin · core-schemas (contrato)"]
    SN["TwinSnapshot fusionado<br/>gaussian_field_ref + RegionalObservation"]
  end
  subgraph AN["5 · Análisis (enriquecen el snapshot)"]
    P1["pathology-agent<br/>detección de patologías"]
  end
  subgraph EX["6 · Export"]
    E1["TwinSnapshot JSON<br/>+ campo .ply/.splat por hash"]
  end
  subgraph VIS["Visualización"]
    V1["visor HTML autocontenido<br/>(canal de exportación)"]
    V2["VTK / 3D Slicer<br/>(lee los ficheros abiertos)"]
  end

  A1 --> RG
  A2 --> RG
  RG --> SG
  SG --> RS
  A3 --> RS
  RS --> SN
  SN --> P1
  P1 -.->|"enriquece"| SN
  SN --> E1
  E1 --> V1
  E1 --> V2

  ORCH{{"agent-orchestrator<br/>coordina la delegación"}}
  ORCH -.-> ING
  ORCH -.-> AN

  classDef ing fill:#eef2f4,stroke:#6b7b83,color:#16232b;
  classDef fus fill:#f6e7d3,stroke:#b5701d,color:#8a5416;
  classDef seg fill:#e6dff5,stroke:#7b4fc0,color:#5b3a94;
  classDef twin fill:#ece3f7,stroke:#7b4fc0,color:#5b3a94;
  classDef an fill:#d7edf1,stroke:#0d7d94,color:#0a5c6d;
  classDef orch fill:#fff6d6,stroke:#b59b1d,color:#7a6710;
  class A1,A2,A3 ing;
  class RG,RS fus;
  class SG seg;
  class SN,E1 twin;
  class P1 an;
  class ORCH orch;
```

**Human-in-the-loop:** toda salida clínicamente sensible de la fase de análisis
requiere validación humana explícita antes de persistirse o exportarse (AGENTS.md).

---

## 2. Tarea 1 · Contratos de ingesta

El **contrato** de la ingesta ya está cerrado en el [ADR 001](001-digital-twin-core-schemas.md)
e implementado en [`core_schemas/models.py`](../../packages/core-schemas/src/core_schemas/models.py).
Lo que aquí se define es el **borde de ingesta**: quién produce qué, y bajo qué
regla de responsabilidad.

**Regla de diseño — «1 modalidad = 1 soporte = 1 agente».** Cada modalidad clínica
entra por un agente dedicado que la traduce al contrato, declarando su `Provenance`
(fichero, modalidad, agente, confianza). Esto mantiene la responsabilidad única y
hace la ingesta trazable extremo a extremo (RGPD/HIPAA).

| Agente de ingesta | Entrada (soporte físico) | `Modality` | Produce | Soporte geométrico |
|---|---|---|---|---|
| `cbct-agent` | DICOM (CBCT) | `cbct` | campo gaussiano σ → `gaussian_field_ref` | volumétrico |
| `mesh-agent` | malla intraoral (OBJ, STL o PLY) | `mesh` | `color_superficie` (tras fusión) | superficial |
| `report-agent` | PDF (informe clínico) | `report` | `RegionalObservation` (pH…) | regional |
| `image-agent` (PoC) | foto 2D | `image` | previsualización 3D básica | volumétrico |

> **Frontera raw → contrato.** Los agentes de ingesta son los **únicos** que tocan
> ficheros crudos. A partir del `TwinSnapshot`, ningún agente vuelve al fichero
> original: se opera solo sobre el contrato. El campo gaussiano masivo **no** se
> embebe — se referencia por hash/URI al almacén de [`3dgs-engine`](../../packages/3dgs-engine/)
> (ADR 001 §4.2).

---

## 3. Tarea 2 · Mecanismo de fusión espacial

**Problema.** El CBCT da un campo **volumétrico** (densidad σ) y el escáner
intraoral da una **malla superficial** (color). Están en **sistemas de coordenadas
distintos**: para que el color «pinte» las gaussianas correctas hay que **alinear
espacialmente** ambas geometrías. El informe (pH) no necesita alineación
geométrica: engancha por etiqueta de diente.

**Diseño esbozado (nivel 1):**

```mermaid
flowchart TB
  CBCT["Volumen CBCT<br/>campo gaussiano σ"] --> REG
  MESH["Malla intraoral<br/>color de superficie"] --> REG["Registro espacial<br/>(rígido / ICP)<br/>⚠ algoritmo pendiente de spike"]
  REG -->|"banda ε · gaussianas de la cáscara 2-manifold"| ASSIGN["asigna color_superficie<br/>a las gaussianas superficiales"]
  REPORT["Informe · pH por diente"] --> FDI
  ASSIGN --> FDI["ancla region_id (FDI)<br/>pegamento entre modalidades"]
  FDI --> OUT["TwinSnapshot fusionado"]

  classDef file fill:#eef2f4,stroke:#6b7b83,color:#16232b;
  classDef proc fill:#f6e7d3,stroke:#b5701d,color:#8a5416;
  classDef out fill:#ece3f7,stroke:#7b4fc0,color:#5b3a94;
  class CBCT,MESH,REPORT file;
  class REG,ASSIGN,FDI proc;
  class OUT out;
```

**Decisiones de diseño:**

1. **Doble mecanismo de fusión según naturaleza del dato.** *(La rama geométrica es
   provisional — ver §6: su fuente de color y su lugar en el orden están sin asentar.)*
   - *Geométrica* (CBCT ↔ malla intraoral): registro espacial. El color solo se
     transfiere a las gaussianas dentro de una **banda ε** de la superficie registrada
     → de ahí `color_superficie: Color | None`.
   - *Semántica* (informe ↔ resto): no hay alineación geométrica; el `region_id`
     **FDI** actúa de **ancla** que une densidad, color y pH del mismo diente
     (ADR 001 §4.6). Las etiquetas FDI son el «pegamento» entre modalidades.
2. **La fusión produce un `TwinSnapshot`, no un modelo nuevo.** El resultado es
   contract-valid: se serializa al contrato existente, sin formato paralelo.
3. **Matemática del espacio 3D.** La alineación opera sobre rotación
   (**cuaterniones**, `GaussianPrimitive.rotation` = `(w, x, y, z)`) y traslación;
   el contrato ya reserva esos campos.

**Decisiones pendientes (nivel 2 — requieren spike):**

| Decisión abierta | De qué depende | Se resuelve en |
|---|---|---|
| Algoritmo de registro concreto (ICP, rígido, feature-based) | naturaleza real del dataset | PoC MVP 1 (VTK) → futuro ADR de fusión |
| Grosor de la banda ε | densidad del campo gaussiano | mismo spike |
| ~~Origen de las etiquetas FDI (manual, segmentación, DentalGS)~~ **resuelto** | — | [`segmentation-agent`](#4-tarea-3--agentes-de-análisis): el modelo entra por el `Protocol` `Segmenter` y las etiquetas revisadas a mano entran por `detected`, que manda sobre él |

> **Alcance honesto.** El registro malla↔CBCT era un prerequisito «aún no diseñado»
> en el ADR 001 §6. Este documento lo **esboza** (mecanismo, entradas, salida,
> ancla). La **implementación** de la fusión multimodal completa queda fuera de
> esta issue: se aborda tras validar que las librerías (VTK) tiran con el dataset.

---

## 4. Tarea 3 · Agentes de análisis

Los agentes de análisis **consumen** un `TwinSnapshot` ya fusionado y lo
**enriquecen** (nuevas observaciones, etiquetas, métricas), siempre a través del
contrato y con `Provenance` propia.

| Agente | Estado | Rol | Entrada → salida | Human-in-the-loop |
|---|---|---|---|---|
| `segmentation-agent` | **implementado** (`packages/analysis-agents`, ficha completa en [`AGENTS.md`](../../AGENTS.md)) | Segmentación anatómica: asigna `region_id` (FDI) a las gaussianas | `TwinSnapshot` geométricamente fusionado (sin etiquetas FDI) → snapshot con `region_id` poblado + `detected: FDI → confianza` | revisión si afecta a diagnóstico |

Los dos que siguen son **stubs `planned`** en [`AGENTS.md`](../../AGENTS.md)
(fichas placeholder, sin implementación):

| Agente (stub) | Rol | Entrada → salida | Human-in-the-loop |
|---|---|---|---|
| `pathology-agent` | Señala posibles patologías (densidad/color/geometría) como hallazgos candidatos para revisión | `TwinSnapshot` → `RegionalObservation` con hallazgos candidatos (no diagnóstico) | **sí** (clínicamente sensible) |
| `clinical-poc-agent` (PoC) | Métrica visual básica: inflamación por color de encía y espacio encía-diente | `TwinSnapshot` → reporte de texto (log) | sí |

> **`segmentation-agent` produce el ancla FDI que la fusión semántica necesita.** Lo
> firme es esa **dependencia de datos**: sin `region_id`, la fusión semántica (§3) no
> tiene ancla, así que la segmentación va antes que ella. Su posición respecto a la
> **fusión geométrica** es en cambio **provisional** (§6): si esa rama sale del camino
> crítico —hoy sin asentar—, la segmentación podría correr directamente sobre el CBCT.
> El resto de agentes de análisis (p. ej. `pathology-agent`) operan sobre el snapshot
> ya fusionado.

> **Marco clínico/regulatorio.** El `pathology-agent` —y cualquier medida clínicamente
> sensible, p. ej. el **fenotipo periodontal** (distancia encía↔hueso) desde la fusión
> escáner+CBCT— produce **hallazgos/medidas candidatos para revisión del clínico**, no
> diagnósticos. Con Human-in-the-loop + `Provenance`, es **uso investigacional /
> demostrador** y queda **fuera de producto sanitario** (MDR / FDA). Declararlo
> "diagnóstico" o usarlo para la decisión clínica lo convertiría en dispositivo
> regulado, fuera del alcance de esta fase.

---

## 5. Tarea 4 · Formato y pipeline de exportación

**Objetivo.** Materializar un `TwinSnapshot` para que lo consuman los
visualizadores (web y escritorio) sin acoplarlos al motor de generación.

**Diseño esbozado (nivel 1) — separación en dos canales**, coherente con la
asimetría del contrato (ADR 001 §2):

| Canal | Qué exporta | Formato (propuesto) | Consumidor |
|---|---|---|---|
| **Metadatos / contrato** | `TwinSnapshot` (referencias, `RegionalObservation`, provenance) | **JSON** (`model_dump` de Pydantic) | ambos visualizadores + API |
| **Campo gaussiano** | los tensores masivos referidos por `gaussian_field_ref` | **`.ply` / `.splat`** (por hash) | el visor HTML y VTK/Slicer |

```mermaid
flowchart LR
  SN["TwinSnapshot"] --> J["JSON (contrato)<br/>model_dump()"]
  SN -->|"gaussian_field_ref → resuelve hash"| ENG[("3dgs-engine")]
  ENG --> PLY[".ply / .splat"]
  J --> WEB["visor HTML"]
  PLY --> WEB
  J --> VTK["VTK / 3D Slicer"]
  PLY --> VTK

  classDef c fill:#eef2f4,stroke:#6b7b83,color:#16232b;
  class SN,J,PLY,WEB,VTK c;
```

**Enmienda 2026-08-13: aparece un tercer canal, y es el que cierra la
reversibilidad.** El diseño de arriba pensaba la exportación como alimento del
**visor**, y por eso solo contemplaba metadatos + campo gaussiano. Pero la métrica
del brief —«regenerar el STL desde el twin con < 0,1 mm»— no la satisface ninguno de <!--const:REVERSIBILITY_BUDGET_MM-->
los dos: se satisface devolviendo la **malla** a un fichero. Ese canal es hoy el
`export-agent` (`packages/export-agents/`, [ficha](../../AGENTS.md)):

| Canal | Qué exporta | Formato | Estado |
|---|---|---|---|
| **Malla** | `surface_ref` → superficie de origen | **STL binario** | ✅ implementado, con el error de reconstrucción **medido** por relectura |
| Metadatos / contrato | `TwinSnapshot` | JSON (`model_dump`) | ✅ estable — no necesita agente: es una llamada de una línea |
| **Campo gaussiano** | `gaussian_field_ref` | **PLY binario** | ✅ implementado (`field-export-agent`), reversibilidad medida |
| **Imagen** | `gaussian_field_ref` → render | **PNG multivista** | ✅ implementado (`render-export-agent`), PSNR/SSIM del ciclo |

**Enmienda 2026-08-17: los dos canales que faltaban, y por qué NO esperaron a D1.**
La decisión pendiente era *el formato binario que espera el motor de render*, y sigue
pendiente. Pero eso solo bloquea **interoperar con un visor de splats**, no
**materializar el campo y medir el ciclo**, que es lo que pide la reversibilidad. Se
separaron las dos cosas:

- El PLY escribe **las propiedades que el campo tiene** (`density`, `scale`, `rot`) y
  no las de la convención de INRIA (`opacity`, armónicos esféricos `f_dc_*`). `density`
  es σₙ, atenuación Beer-Lambert, y un CBCT **no mide color**: ponerle esa cabecera lo
  haría abrible en cualquier visor, que pintaría un color inventado sobre una magnitud
  física. **De qué color se pinta un campo de densidad sigue siendo D1**, y es una
  decisión de producto, no una conversión de formato.
- El render compone por **Beer-Lambert** en vez de rasterizar splats, así que es una
  radiografía sintética, es independiente del orden de las primitivas y por eso sale
  **reproducible byte a byte** sin ordenar por profundidad.

⚠ **Hizo falta arreglar la ingesta primero.** El `cbct-agent` centraba el campo
(`centers -= mundo.mean(0)`) y **tiraba el desplazamiento**, que depende del dato y
ninguna versión del agente recomputa: el campo era irreversible y nadie lo había
notado, porque el canal que lo habría destapado era justo el que faltaba. Ahora el
artefacto guarda `origin` y `hu_range`.

La geometría sale de `surface_ref` y **no** del campo gaussiano, y no es un atajo:
mallar el volumen por *marching cubes* solo está bien definido donde el gradiente es
fuerte (esmalte, 364 HU/vóxel); sobre hueso trabecular el área de la isosuperficie
depende de la resolución con que se mida —dimensión fractal 2,45— y por tanto **no
existe** como magnitud ([`scripts/resolucion_modalidades.py`](../../scripts/resolucion_modalidades.py)).
Si esa ruta hace falta algún día será **otro agente**, con su propio criterio de
aceptación.

**Decisiones pendientes (nivel 2 — requieren spike):** qué espera el **motor de
render** que se adopte, que son dos cosas y no una. El *contenedor* ya está resuelto
(PLY binario). Lo que sigue abierto es **de dónde sale el color** para un visor de
splats: el campo no lo tiene y un CBCT no lo mide, así que hay que decidir si se
deriva de la densidad con un mapa declarado, si se toma de la malla del escáner por
proximidad, o si el visor renderiza atenuación en gris. Se decide con el PoC del visor
(three.js/GaussianSplats3D) y el de VTK, y se registrará en el **futuro ADR de motor de
render**. Mientras tanto no bloquea nada: los tres canales exportan y miden.

---

## 6. Flujo de delegación (resumen)

1. **Ingesta** — `agent-orchestrator` dispara los agentes de ingesta; cada uno
   traduce su modalidad al contrato con `Provenance`.
2. **Fusión geométrica** *(fase provisional — ver aviso abajo)* — registro espacial
   malla↔CBCT (banda ε): transferiría a las gaussianas de la cáscara el
   `color_superficie` (color por vértice nativo de la malla intraoral). **No usa FDI.**
3. **Segmentación** — `segmentation-agent` puebla `region_id` (FDI). Es el
   prerrequisito de datos del paso 4.
4. **Fusión semántica** — el `region_id` (FDI) actúa de ancla: cuelga pH e
   `RegionalObservation` del mismo diente → `TwinSnapshot` fusionado. **No usa
   geometría.**
5. **Análisis** — `pathology-agent` y demás enriquecen el snapshot; los hallazgos
   clínicos pasan por **human-in-the-loop**.
6. **Export** — el snapshot se materializa: el `export-agent` regenera la **malla**
   (STL, con el error medido) y, cuando D1 se cierre, el campo gaussiano
   (`.ply/.splat`); el contrato viaja como JSON.
7. **Visualización** — el canal de visor emite un **HTML autocontenido** (un fichero, sin
   servidor) y VTK/3D Slicer leen los mismos ficheros abiertos.

   ⚠️ **Sin servidor, y es una decisión.** Un visor con backend obligaría a mantener vivo
   un servicio con dato clínico —RGPD, autenticación, operación— para ver un caso, y
   duplicaría 3D Slicer, que es la herramienta que las clínicas ya tienen. Un twin que
   necesita infraestructura viva para poder mirarse no es reversible.

   Aquí hubo también un `slicer-mcp-server`, retirado: era un directorio vacío cuyo
   desbloqueo dependía de que el partner confirmase formato y sentido de la llamada.
   La interoperabilidad ya ocurre por los ficheros abiertos, que Slicer lee nativamente.

> **⚠ El orden de las fases 2–4 es provisional, no una decisión cerrada.** Lo único
> firme es la **dependencia de datos**: la fusión *semántica* (4) necesita el FDI, así
> que la segmentación (3) va antes que ella. En cambio, la **fusión geométrica (2)**
> —de dónde sale el color y si hace falta un registro malla↔CBCT en el camino
> crítico— está **sin asentar**: el color es nativo de la malla intraoral (no de un
> STL «pelado», ver `3dgs-clinical-extension.md`) y el algoritmo de registro es
> un **spike pendiente** (D2). Hasta resolver eso, no se fija que la fase 2 preceda a
> la 3 ni que sea siquiera necesaria como fase de contrato.

Cada paso deja `Provenance` (qué dato, qué agente, qué transformación): la
**trazabilidad** exigida por el proyecto es una propiedad del pipeline, no un
añadido.

---

## 7. Decisiones abiertas (nivel 2 · pendientes de spike o de ADR)

| # | Decisión | La informa | ADR destino |
|---|---|---|---|
| D1 | Motor de render (VTK-escritorio / three.js-web) | PoC MVP 1 (VTK) + PoC visor web | ADR 002 (render) |
| D2 | Algoritmo de registro espacial + banda ε | PoC MVP 1 sobre el dataset real | ADR de fusión |
| D3 | Formato binario del campo gaussiano (export) | depende de D1 | ADR de fusión/export |
| D4 | Validación cruzada del ancla FDI (segmentación ↔ informe) + casos borde (ausente / implante / supernumerario) | análisis de fallo clínico silencioso (swap OCR "36/46") | **cerrada**: [ADR 008](008-contradicciones.md) |
| D5 | Inmutabilidad vs. «enriquecimiento» del snapshot (mutar vs. evento append-only) | tensión reversibilidad ↔ análisis que enriquece | abierto (explora ADR 003) |

**D4 se cerró el 2026-12-30**: el [ADR 008](008-contradicciones.md) compara entre sí todas
las fuentes de un caso, y dice qué sigue sin verse. Las demás se dejan **nombradas y
acotadas** a propósito, y siguen **abiertas**. Son de dos naturalezas: **D1–D3** las
informará un **spike** (medir sobre el dataset real — escribir el ADR antes sería
adivinar); **D5** es una decisión de **diseño**. El borrador especulativo **ADR 003** la
*explora*, pero **no la cierra** —razona sobre fallos hipotéticos de un pipeline de fusión
que aún no está asentado—, así que aquí figura como abierta, no delegada a una solución ya
escrita.

---

## 8. Referencias

- [ADR 001 — Contrato de datos del Digital Twin](001-digital-twin-core-schemas.md).
- [ADR 003 — Verificación y tolerancia a fallos](003-verification-fault-tolerance.md) (borrador especulativo · explora D4–D5, no las cierra).
- [ADR 008 — Contradicciones entre las fuentes de un caso](008-contradicciones.md) (cierra D4).
- [Extensión clínica del formato 3DGS](../research/3dgs-clinical-extension.md).
- [`AGENTS.md`](../../AGENTS.md) — registro y principios de los agentes.
- Estándares: ISO 3950 (numeración dental FDI), DICOM; mallas 3D (OBJ/PLY).
