# Dataset — bite2text (malla intraoral + foto RGB + informe clínico)

> **Estado (2027-01-02):** **descargado y en uso**, 997 casos en local, fuera del repositorio.
> Lo usa la [medida de la mordida](mordida.md), solo para evaluar. Ahí se gastaron 456 casos, entre
> ellos todos los que tienen un informe de cada uno de los dos clínicos. Otros 282 están sorteados para
> el [segundo intento del solapamiento](mordida.md#9-segundo-intento-del-solapamiento): hasta que se
> midan, sus escaneos no se usan en nada más. Con 376 de los gastados y 52
> arcadas más, en las que el informe dice que falta un diente, se midió el [modelo
> abierto](modelo-fdi-abierto.md): tampoco se entrena ni se elige nada con ellos. Para el [lector de
> informes](informes-en-prosa-local.md) se han usado los textos de 380 casos: 60 para diseñarlo y 160
> en cada una de sus dos pruebas. Las dos están hechas, así que ya sirven para diseñar. Entre ellos hay
> un informe del `F4969`, un caso cuyas fotos, según la versión 4 del conjunto, eran de otra persona; el
> informe no lo discuten. §2 cuenta lo comprobado sobre los ficheros; el resto se escribió el 2026-07-23
> a partir de la página oficial.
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

## 2. Contenido y estructura (comprobado en local)

Un directorio por caso, así que todo lo que hay dentro es del mismo paciente:

| Modalidad | Qué hay | Soporte en nuestro contrato |
|---|---|---|
| Escaneo intraoral | `ios/ios_{upper,lower}.stl`: STL binario, **sin color y sin etiquetas** | superficial (`mesh`) |
| Fotografía | `intraoral-photo/`: unas 5 por caso, casi todas JPG | `image` |
| Informe del escaneo | `reports_ios_it/` en italiano, el original, y `reports_ios_en/` traducido. Texto plano | regional (`report`) |
| Informe de las fotos | `reports_intraoral-photo_{it,en}/` | regional (`report`) |

- **Las dos arcadas vienen en mordida** y en el mismo marco. Cada caso trae los ejes a su manera, y
  algunas mallas están cerradas con un zócalo (3 de 80 miradas).
- 997 casos. En 3, el nombre del fichero no dice qué arcada es, y 6 no tienen informe del escaneo.
- **1.496 informes del escaneo.** El prefijo del fichero dice quién lo firma: 1.037 el `12`, 452 el
  `18` y 7 el `1`. Muchos casos tienen uno de cada uno, y eso permite medir cuánto coinciden dos
  clínicos.
- **Los informes no traen milímetros.** El resalte y el solapamiento van con palabras: reducido,
  normal o aumentado.
- ⚠️ **La versión 4 (2026-12-25) corrige tres pacientes; aquí está la 3.** En F4748 y F5303,
  `ios_upper` y `ios_lower` están cambiados, y las fotos de F4969 son de otra persona.
  Aquí F4969 y F4942 llevan las mismas cinco fotos, y donde encajan los dientes es en el escaneo
  de F4969: las que están mal son las de F4942.
- Las mismas fotos, con cada diente dibujado y numerado, están en
  [IOP-Compass](dataset-iop-compass.md).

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
- **No sirve para comprobar milímetros**: los informes traen palabras (§2).

## 5. Acceso

- Portal: [`ditto.ing.unimore.it/bite2text`](https://ditto.ing.unimore.it/bite2text).
- Requiere **crear cuenta** («You need to have an account to download the
  dataset»). No consta DUA ni firma adicional, a diferencia de MMDental.
- 29 GB descomprimido.

## 6. Referencias

- Portal oficial: [ditto.ing.unimore.it/bite2text](https://ditto.ing.unimore.it/bite2text)
- Grupo DITTO — UNIMORE / Universidad de Ferrara. Publicado en ECCV 2026.
- Dataset en uso: [`dataset-teeth3ds.md`](dataset-teeth3ds.md)
- Contraparte de código: [`packages/ingestion-agents/`](../../packages/ingestion-agents/)
  (`report_agent.py`, `ontology.py`) y [`AGENTS.md`](../../AGENTS.md).
