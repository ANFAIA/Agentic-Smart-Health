# Dataset — bite2text (malla intraoral + foto RGB + informe clínico)

> **Estado (2026-12-27):** **descargado**, 997 casos en local, fuera del repositorio. Las
> mallas vienen en STL, sin color ni etiquetas por diente, y los informes en texto plano. Lo
> que sigue se escribió el 2026-07-23 a partir de la **página oficial**, antes de bajarlo.
>
> **Licencia: CC BY-NC-SA 4.0**, la más restrictiva de las dos que declaran sus autores. Se
> publica solo código y resultados agregados. Ver §3 y su condición de reactivación.

Es el candidato más interesante para la fase actual porque es el **único que trae
informes clínicos reales**: hoy el
[`report-agent`](../../packages/ingestion-agents/) solo está validado contra el
informe sintético que genera `ingestion_agents/synthetic.py`.

---

## 1. Identidad

- **Nombre:** bite2text.
- **Origen:** grupo **DITTO**, Università di Modena e Reggio Emilia (UNIMORE) con
  la Universidad de Ferrara.
- **Publicación:** ECCV 2026.
- **Contenido:** **1.000 casos**, cada uno con escaneo intraoral, fotografía
  intraoral y el informe clínico correspondiente.
- **Aprobación ética** declarada por los autores.

## 2. Contenido y estructura (según la fuente, sin verificar en local)

Cada caso declara **tres modalidades del mismo paciente**:

| Modalidad | Qué es | Soporte en nuestro contrato |
|---|---|---|
| Escaneo intraoral (IOS) | malla 3D, **superior e inferior** | superficial (`mesh`) |
| Fotografía intraoral RGB | foto 2D **estandarizada** | — (hoy `image`, sin agente) |
| Informe clínico | texto redactado por el clínico, **italiano original + traducción al inglés** | regional (`report`) |

**Sin verificar todavía** — y es lo primero que habrá que mirar al descargar:

- Formato exacto de las mallas (¿OBJ/PLY/STL?) y si traen **color por vértice
  real** o vienen «peladas» como acaba pasando en Teeth3DS+.
- Si hay **etiquetas FDI** por vértice o por diente, o ninguna.
- Estructura de directorios y si las tres modalidades comparten identificador de
  caso.
- Si los informes están en texto plano o en PDF (el `report-agent` lee `.txt`,
  `.md` y `.pdf`, este último con el extra `pdf`).
- Si el pH —o cualquier atributo regional de nuestro `ClinicalAttributes`—
  aparece de verdad en los informes, o si hay que ampliar la ontología a los
  atributos que sí reporten.

## 3. Licencia — CC BY-NC-SA 4.0 (la más restrictiva de las dos que declara)

Las dos fuentes de los autores no dicen lo mismo (comprobado el 2026-12-27):

| Fuente | Licencia |
|---|---|
| [Web del dataset](https://ditto.ing.unimore.it/bite2text) | CC BY-NC-SA 4.0 |
| [Paper](https://federicobolelli.it/media/publications/pdfs/2026ECCV_bite2text.pdf), «Availability» y Tabla 1 | CC BY-SA 4.0 |

Se aplica la más restrictiva, **CC BY-NC-SA 4.0**, igual que con
[ToothFairy2](dataset-toothfairy2.md): no comercial, compartir igual y cita obligatoria.
Hasta esa fecha esta ficha decía solo CC BY-SA.

**Cómo se usa:**

- Los datos crudos van a `data/raw/` o fuera del repositorio, y los derivados a
  `data/processed/`. Todo está **gitignored**.
- El repositorio publica **solo código y resultados agregados** (métricas, cuadernos,
  documentación), con cita. Ese uso no distribuye material adaptado, así que el
  *share-alike* no llega a activarse, y el código sigue siendo Apache-2.0.
- **Sirve para medir, no para un producto:** el «NC» alcanza a cualquier uso comercial.

> ⚠ **Condición de reactivación.** Esto se sostiene **mientras no se publique nada
> derivado del dataset**. Si se distribuyen casos procesados, un `TwinSnapshot`, un campo
> `.ply` o los pesos de un modelo entrenado con él, esa parte tiene que ir bajo
> CC BY-NC-SA 4.0. Conviene revisarlo antes de cualquier publicación de artefactos, no
> después.

**Diferencia con Teeth3DS+:** aquel es [CC BY-NC-ND 4.0](dataset-teeth3ds.md#4-licencia--cc-by-nc-nd-40-corregida-el-2026-12-27)
y no permite compartir derivados. Bite2Text sí, sin fines comerciales y con su misma licencia.

## 4. Qué habilita (y qué no)

**Lo que habilita:**

1. **Validar el `report-agent` contra prosa real.** Es su aportación principal.
   Hoy el extractor determinista (`backend="rules"`, regex línea a línea) solo se
   ha medido contra un informe sintético con formato tabulado.
2. **Cerrar por medición el punto abierto del backend LLM.** La skill
   `add-ingestion-agent` §5 prohíbe lógica de LLM en la ingesta; el
   [README del paquete](../../packages/ingestion-agents/README.md) lo deja como
   decisión pendiente. Con 1.000 informes reales deja de ser una discusión: si el
   regex aguanta, se retira el LLM; si se hunde, hay dato para lo contrario.
3. **La primera apariencia real del sistema.** Teeth3DS+ deja
   `color_superficie = None` (su color es un gris *placeholder*, ver §2.1 de su
   ficha). Estas fotos son color medido.
4. **Ejercitar el orquestador de verdad.** Tres modalidades del **mismo paciente**
   con el FDI como ancla es exactamente el flujo del `IngestionPipeline`
   (`apps/agent-orchestrator/`), que hoy solo ha visto casos sintéticos.

**Lo que NO habilita:**

- **No trae CBCT.** Verificado en la página oficial (2026-07-23): no menciona
  CBCT, cone-beam, panorámica, radiografía ni DICOM. Es un dataset exclusivamente
  **óptico**. El `cbct-agent` sigue dependiendo del volumen sintético.
- **No cierra el hueco de fondo:** *CBCT + malla intraoral del mismo paciente*, que
  es lo que necesita la fusión geométrica (registro malla↔CBCT, banda ε). Las dos
  rutas siguen siendo el generador sintético o el partner clínico.
- La **foto 2D** no tiene agente de ingesta: el `image-agent` sigue `planned` y
  está fuera del hito de Semana 3-4.

## 5. Acceso

- Portal: [`ditto.ing.unimore.it/bite2text`](https://ditto.ing.unimore.it/bite2text).
- Requiere **crear cuenta** («You need to have an account to download the
  dataset»). No consta DUA ni firma adicional, a diferencia de MMDental.
- Tamaño total **sin confirmar**.

## 6. Referencias

- Portal oficial: [ditto.ing.unimore.it/bite2text](https://ditto.ing.unimore.it/bite2text)
- Grupo DITTO — UNIMORE / Universidad de Ferrara. Publicado en ECCV 2026.
- Dataset en uso: [`dataset-teeth3ds.md`](dataset-teeth3ds.md)
- Contraparte de código: [`packages/ingestion-agents/`](../../packages/ingestion-agents/)
  (`report_agent.py`, `ontology.py`) y [`AGENTS.md`](../../AGENTS.md).
