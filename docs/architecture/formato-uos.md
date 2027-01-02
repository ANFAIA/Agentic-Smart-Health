# Qué lleva un `.uos`, y por qué eso le sirve a alguien

Documento de cierre del MVP. Explica el contenedor desde el lado del uso: qué hay dentro,
qué problema concreto resuelve cada parte, y qué habilita más adelante. La especificación
formal es `UOS-SPEC-v0.4` y el esquema publicado, `schemas/uos-manifest-0.4.schema.json`.

**Quién lo mantiene y cómo se llama.** La especificación la mantiene su editor y titular del
copyright, Luis Garbayo Fernández, y Apache 2.0 cubre por igual el documento y la implementación
de referencia. Los identificadores nombran el formato y no a quien lo mantiene: extensiones
`uos_*`, perfiles y esquemas `uos-*/x.y`, y el media type propuesto `application/vnd.uos+zip`, sin
registrar. La 0.3 los llamaba `histora_*`, y un contenedor 0.3 se sigue leyendo con sus nombres antiguos
(spec §15, «Reading a 0.3 container»).

## 0 · El problema que existe hoy en una clínica

Un caso completo son, ahora mismo, **tres cosas sueltas**:

- uno o dos STL del escáner intraoral,
- un directorio de cientos de DICOM del CBCT,
- un informe en PDF.

Cada uno en su sistema de coordenadas, sin ninguna relación explícita entre ellos, y
abiertos con un programa distinto cada uno. La relación —dónde cae este CBCT respecto a
este escaneo, a qué diente se refiere este hallazgo— vive en la cabeza de quien lo miró o
dentro de un software propietario, y **no viaja con los datos**. Cuando el caso pasa al
laboratorio, a otra clínica o a un revisor seis meses después, esa relación hay que
rehacerla.

Un `.uos` es esas tres cosas **más las relaciones entre ellas**, en un fichero.

## 1 · Qué lleva dentro

Un ZIP **sin comprimir** (STORE) con `manifest.json` como primera entrada. Sin comprimir
porque los payloads ya vienen comprimidos y porque así un cliente HTTP puede leer el
índice y bajarse **un asset suelto por rangos** sin traerse el caso entero — que en un
caso real con CBCT son 270 MB. Mismo precedente que `.usdz`.

Un caso medido de referencia: **12 entradas, 18 assets (13 externos), 397 cortes DICOM
declarados con hash propio, 0 errores.**

### 1.1 · Lo medido, tal y como se midió

⚠️ **Lo adquirido se DECLARA, no se transporta.** El escaneo intraoral, la serie CBCT,
las fotos y el informe entran como assets `external: true`, cuya `uri` es su dirección de
contenido (`sha256:<hex>`) y no una ruta dentro del ZIP. El contenedor medido de
referencia lleva **12 entradas y 18 assets, 13 de ellos externos**.

| Ruta | Qué es |
|---|---|
| `scene/scene.glb` | la malla del escaneo, convertida a glTF |
| `scene/field.ply` | el campo gaussiano del CBCT: una primitiva por vóxel ocupado, con la atenuación que el escáner midió |
| `derived/` | lo que salió de un modelo o depende de uno, separable de un tirón: el número de cada diente, la apariencia, el campo ajustado y el color |
| `clinical/observations.json` | lo que dicen los informes, colgado de sus códigos FDI |
| `volume/<id>.check.json` | si la serie CBCT está entera y se lee bien, y cuánto mide su campo ([`control-cbct.md`](../research/control-cbct.md)) |
| `clinical/volume_reading.json` | qué regiones del CBCT dice haber mirado una persona; nunca lo que vio |
| `clinical/record.json` | la ficha que rellena una persona, si la hay: motivo, salud, dientes, encía, encargo al laboratorio |

Cada asset lleva su `sha256`, y el volumen además **un hash por corte**. Eso no es un
adorno de integridad: es lo que permite que quien custodie el DICOM demuestre que el suyo
es el que se midió, sin que el contenedor lo transporte. Hay tests que lo comprueban
quitando un corte, añadiendo uno de más y alterando uno.

⚠️ El campo gaussiano **no es un render bonito, es una medida**. `density` es sigma
normalizada —atenuación Beer-Lambert— y no opacidad; las escalas van en milímetros
lineales y no en logaritmo. Se declara en un sidecar `.gs.json` al lado, columna por
columna, precisamente porque comparte nombres con el 3DGS de facto y significa otra cosa.

### 1.2 · Las relaciones, que es lo que no existía

**Marcos y registro.** El escáner es el marco canónico; el CBCT es otro marco; y
`registrations[]` lleva la matriz 4×4 que los une, **con su error**:

```json
{ "id": "reg.ct_to_ios", "method": "icp_surface",
  "rms_error_mm": 0.666, "operator": "auto:geometric-fusion-agent@0.2.0",
  "verified_by": null }
```

`verified_by: null` significa **nadie lo ha verificado todavía**, y el visor lo pinta como
«sin verificar». Un registro automático sin revisar y uno firmado por una persona no son
lo mismo, y el formato se niega a que parezcan lo mismo.

**Capa clínica.** `clinical/observations.json` cuelga los hallazgos del informe de
**códigos FDI**, no de páginas. Un hallazgo deja de ser una frase en un PDF y pasa a ser
un dato asociado a una pieza, que se puede contrastar contra la geometría — y de hecho se
contrasta: la fusión semántica marca el conflicto cuando el informe declara una pieza
ausente y el modelo la encuentra, o al revés.

Una medida puede llevar también **su error**, y dice de qué clase es. Precisión es cuánto cambia el número al
medirlo de otra forma. Exactitud es cuánto se aparta de una referencia independiente. Si se intentó calcular
y no se conoce, lo dice. Si no lleva nada, es que nadie lo declaró, y no que sea cero.

**La ficha.** `clinical/record.json` guarda lo que pone una persona: por qué viene el paciente, qué
salud tiene, cómo está cada diente y qué se le pide al laboratorio. Cada respuesta tiene un estado,
porque «no tiene alergias» y «nadie se lo preguntó» no son lo mismo. Antes de enviar el caso se
comprueba qué falta para quien lo va a recibir, y lo que falta viaja escrito dentro; si es algo que
bloquea, el caso deja de ser `UOS-Distributable`. Es opcional: sin ella el caso sale igual. El porqué,
en el [ADR 007](007-ficha-completa.md).

**Contradicciones.** El informe, la ficha, la lista de piezas, el escaneo y el CBCT hablan de los
mismos dientes y pueden no coincidir. Como todo va en el mismo fichero, se compara ahí, y lo puede
repetir quien lo recibe. Se dice lo que afirma cada fuente, dónde lo pone y con qué capa, y decide una
persona. No se guarda en el contenedor. El porqué, en el [ADR 008](008-contradicciones.md).

**Vistas.** `views.json` guarda puntos de vista con nombre —oclusal, frontal, vestibular,
y **una por pieza**— con sus planos de corte y sus capas. Abrir un caso deja la cámara
donde el clínico la pondría, y navegar diente a diente es una lista, no un ejercicio de
ratón. En el caso de referencia son **18 vistas**.

**Procedencia.** `provenance/chain.json` encadena el `sha256` del manifiesto versión a
versión. Se puede saber si un caso cambió y respecto a qué.

**PHI.** `phi_state: pseudonymized` y `subject.pseudonym` como hash. Ningún nombre viaja
dentro del contenedor.

### 1.3 · Lo que sale de un modelo, marcado y separable

Todo lo inferido vive **solo** bajo `derived/`, con `regulatory.layer: 3` y un sidecar que
declara qué modelo lo produjo, con qué versión y con qué hash de pesos:

```json
{ "model": {"name": "ash-seg-teeth", "version": "0.4.0", "weights_sha256": "ec455883…"},
  "regulatory": {"layer": 3, "clearances": []}, "generated": "…" }
```

Lo poco que depende de un modelo y no va ahí está escrito en la norma (§9). Al quitar la inferencia se borran la
confianza con que un dato del informe se pone en un diente y las vistas encuadradas con los números. Se quedan
algunos motivos para revisar, que son texto, y el registro del CBCT.

Y la regla dura: **un `.uos` sin `derived/` sigue siendo válido y completo.** Borrar el
directorio y sus entradas del manifiesto es una operación soportada.

Si después una persona corrige dónde acaba un diente, el sidecar dice en qué dientes, qué papel tiene quien lo
hizo, cuándo y de dónde salió, para no atribuírselo al modelo. Siguen siendo etiquetas de la capa 3: lo demás
lo dijo el modelo.

Esa regla es la que hace que la etapa que hoy no funciona —la segmentación FDI, ver
`docs/research/segmentacion-fdi-escaner.md`— sea *separable* y no *contaminante*. Y es
también la respuesta al escenario regulatorio: distribuir el mismo caso en una
jurisdicción donde el módulo de IA no está habilitado no requiere reexportar nada.

⚠️ Por eso las etiquetas FDI **no se hornean dentro de `scene.glb`**, aunque el spec
sugiera el picking por `extras`: metidas en la escena, quitar `derived/` dejaría de quitar
la inferencia y la regla se rompería en silencio.

## 1.4 · Lo adquirido nunca viaja dentro

**No hay dos perfiles.** Hubo un momento en que el formato admitía empaquetar el caso
«completo» —DICOM byte a byte dentro del ZIP— o «ligero». Ya no: el contenedor **NUNCA**
lleva los originales adquiridos. No es una variante ni una bandera de exportación, es el
formato.

Los originales siguen **declarados**: mismo `id`, mismo `kind`, mismo `sha256` y mismo
tamaño, con `external: true`. Lo que cambia es la `uri`, que pasa a ser la **dirección de
contenido** (`sha256:<hex>`) en vez de una ruta dentro del ZIP. Quien tenga el fichero
puede probar que es el mismo; el contenedor no lo custodia y no pretende hacerlo.

Por qué así: la custodia del dato clínico crudo es del centro, no de un fichero que se
pasa por correo. Y el contenedor sigue siendo verificable —cada asset externo se puede
contrastar contra su hash— sin convertirse en una copia más del historial del paciente.

⚠️ **El validador avisa una vez por contenedor**, no una por asset externo: con trece
externos, trece avisos idénticos entrenan a ignorarlos. Sobre el caso real: `valido True,
externos 13`, dos avisos.

⚠️ **Los niveles de conformidad no bajan por externalizar.** Se calculan sobre los `kind`
**declarados** en el manifiesto, no sobre los bytes que el ZIP transporta. Un contenedor
declara los mismos niveles lleve o no lleve el DICOM dentro.

⚠️ La `uri` de un asset externo sigue siendo la ruta **lógica** (`scene/scan.stl`), nunca
dónde está el fichero en un disco. No es estilo: la ruta local de un caso clínico lleva el
directorio del paciente, y meterla en el manifiesto sacaría justo lo que el pseudónimo
existe para no sacar.

## 2 · Qué le aporta esto a un profesional, hoy

**Un caso se entrega entero, y llega entero.** Escáner, CBCT, fotos, informe y la
transformación que los relaciona, en un fichero que se abre en un navegador sin instalar
nada y sin subir nada a ningún servidor.

**El STL no se pierde: se regenera.** El contenedor no transporta el escaneo original
—lo declara por su hash— pero la reversibilidad está **medida**: la malla se regenera
desde la escena con **4,59 × 10⁻⁶ mm** de error contra un presupuesto de 0,1 mm, y el
único error que queda es el `float32` del propio STL. Es decir: aceptar el formato **no
obliga a renunciar** al fichero con el que ya se trabaja, y el que sale está además ya
registrado contra el resto del caso.

**Y encima del STL, lo que el STL no puede dar.** El exportador de malla compuesta
entrega dos cosas que el escáner por sí solo no tiene:

- la **arcada cerrada como sólido imprimible**, con base plana orientada por el eje
  oclusal —no por el superior, que en un maxilar es el contrario— y estanqueidad
  comprobada: 12.025 caras de cierre, 11.936 mm³, en 3,2 s;
- **un fichero por pieza** con su corona medida por el escáner y su raíz reconstruida del
  CBCT, cada uno declarando en la cabecera del STL de dónde viene cada mitad.

Ahí está la respuesta a «¿para qué el gemelo si puedo coger el STL?»: el STL es la corona.
Lo que el gemelo añade es **la pieza entera y el sólido cerrado**, que es lo que se
imprime.

**Cada dato dice de dónde viene y cuánto vale.** El registro con su rms y su estado de
verificación; la inferencia con su modelo y su hash; el volumen con su hash por corte. Un
caso que se revisa seis meses después no obliga a fiarse de nadie.

## 3 · Qué habilita después

**Seguimiento longitudinal.** `visits[]` ya está en el manifiesto. El mismo caso con
línea base y control, en el mismo marco, convierte «cuánto hueso se ha perdido en seis
meses» en una resta y no en un estudio nuevo.

**Un corpus auditable.** Un conjunto de `.uos` es un dataset con procedencia y con las
capas etiquetadas: se sabe qué es medida y qué es inferencia sin abrir los ficheros. Eso
es exactamente lo que hoy no tiene ningún dataset dental público.

**Interoperabilidad.** `fhir_map` declara a qué recurso FHIR corresponde cada asset, con
la nota honesta de que **FHIR R4 no tiene recurso para geometría dental** y `Media` es
para foto, vídeo y audio; se usa `DocumentReference` y se dice que se está usando así.

**El flujo de laboratorio.** Un `.uos` es lo que se le manda al laboratorio: la pieza a
imprimir, la arcada de contexto, el informe y la trazabilidad de qué se midió y qué se
supuso, en una entrega.

## 4 · Lo que este formato no hace, y conviene decirlo

- **No valida clínicamente nada.** Todo lo inferido sale `investigational`, y sale así a
  propósito.
- **No arregla que la segmentación FDI esté mal.** La aísla y la etiqueta; ver §7 de
  `docs/research/segmentacion-fdi-escaner.md`.
- **No es un estándar**: es una propuesta de contenedor con su esquema publicado y su
  validador, y hasta que otro implementador lo lea y lo abra no es más que eso.

## Correcciones conservadoras de la revisión v0.3 — 2026-09-30

Se mantiene el contrato del manifiesto y su digest de series, pero se retiran garantías
que la implementación no podía demostrar. No se añade `fidelity`, identidad semántica
DICOM, resolución de originales ni firma clínica.

- **Observaciones inferidas:** el exportador UOS 0.15.0 crea un asset por observación
  bajo `derived/`, capa 3, con modelo y referencias a los informes suministrados. No
  mezcla modelos ni pisa dos inferencias del mismo diente. El color conserva su cadena
  determinista independiente. Cuando el informe no puede vincularse, el sidecar
  `uos-clinical-inference/1.0` declara `source_status: unresolved` y fuentes vacías;
  el escritor exige revisión humana y el validador emite `UOS-W-017f`. Esta excepción
  está limitada a esa extensión: valida el empaquetado, sin acreditar trazabilidad completa.
- **Calibración:** `calibrated_hu: false` más `calibration_status: unknown` significa
  calibración no acreditada por el escritor. No se deduce de `Modality=CT` ni de rescale.
- **DICOM:** UID y PixelData almacenado siguen siendo comprobaciones parciales. Cambiar
  cualquier byte o tamaño de un corte incluido invalida los hashes declarados, aunque
  coincidan UID y PixelData. Una desidentificación requiere regenerar el manifiesto.
  Se endurece deliberadamente una aceptación anterior que podía ocultar cambios de
  geometría o intensidad. No hay canonicalización ni identidad por frame multiframe.
- **Registros:** el umbral compara coeficientes de matrices, no distancias en mm.
  El camino corto es una convención determinista; no minimiza incertidumbre. Se conserva
  `TOLERANCIA_MM` como alias de compatibilidad de `TOLERANCIA_COEFICIENTES`.
- **Originales:** el formato y las funciones de bajo nivel admiten payloads incluidos
  y externos. La política de `UOSExportAgent` sigue externalizando los adquiridos. El
  validador verifica los incluidos y avisa de que no comprueba el contenido externo.
  Se corrige la prohibición documental que contradecía esta implementación; no se
  introduce un perfil de archivo ni una garantía de recuperación.
- **STL compuesto:** el exportador 0.4.0 conserva un mapa de intervalos de caras en
  `<nombre>.provenance.json`, con SHA-256 del STL, origen y referencia al artefacto fuente.
  Los intervalos son índices de triángulo desde cero, extremo final excluido. Identifican
  escáner, cierre sintético y raíz reconstruida. Una inversión global del bobinado no
  cambia esos índices; reordenar caras invalida el mapa. `ExportOutput.sidecars` permite
  conservar los acompañantes sin alterar la lista `paths` de piezas. No es certificación
  anatómica y la procedencia digital no acompaña por sí sola a una impresión física.

La corrección se comprueba con datos sintéticos: exportación/validación de inferencias
con y sin fuente, separación del color, rechazo de cambios en posición/rescale/cabecera,
calibración desconocida y cobertura/hash de los mapas STL. Las cifras históricas del
paper no se vuelven a medir ni se convierten en evidencia clínica por estas pruebas.


## 2026-10-02 — Fidelidad y procedencia versionadas antes del complete case

Se implementan los puntos 1 y 2 acordados tras revisar el executive summary: un
contrato por asset para pérdidas/evidencia y la separación trazable de salidas.
El alcance técnico y sus límites están en
[la extensión 1.0](../spec/uos-fidelity-provenance-v1.md).

La implementación es una extensión opcional sobre UOS 0.3, en lugar de presentar
como completa toda la propuesta v0.4. Su asset tiene hash y tamaño en el manifiesto;
el contrato se genera desde Pydantic y el validador comprueba contenido y linaje.
Sin extensión, los datos de fidelidad permanecen desconocidos. Las pérdidas y los
estados desconocidos se propagan; no se deduce aptitud clínica del resultado del
validador, de hashes, del muestreo ni del residual de ajuste.

La capa 2 declara cálculo sin modelo clínico preentrenado; no acredita
reproducibilidad. El modo del proceso y la repetibilidad comprobada se registran
por separado. La apariencia se mantiene en capa 3 y fuera de la escena base;
la geometría condicionada por segmentación también es removible. Quitar una
columna FDI no elimina las dependencias que ya influyeron en el resultado.

ReportAgent 0.2.0 identifica documentos por contenido y conserva OCR como
inferencia incluso en medidas no regionales. UOSExportAgent 0.16.0 conserva
procedencia por valor, alternativas contradictorias y fuentes no resueltas.
La revisión humana no reclasifica retroactivamente el origen. El sucesor sin
inferencia conserva la malla base, actualiza metadatos y cadena, y vacía las vistas
que podían depender de etiquetas.

Se corrige la selección aleatoria de vistas de apariencia para usar una semilla
local registrada. Configuración, semillas y versiones quedan en el artefacto y
se trasladan al UOS. No se declara equivalencia exacta entre plataformas o GPU.
La incertidumbre geométrica no acreditada permanece desconocida: no se calcula
TRE a partir de RMS ni se inventan covarianzas.

Permanecen fuera de esta entrega firmas confiables, resolvedores de originales,
huella canónica DICOM, propagación de covarianzas y validación clínica. El complete
case y la reproducción de métricas del paper se ejecutarán en la fase siguiente;
los checks de esta entrega usan datos sintéticos.

### Compatibilidad funcional de las etiquetas separadas (2026-10-02)

La apariencia GLB conserva sus gaussianas sin códigos FDI incrustados. El
exportador 0.17.0 publica `asset.seg_appearance`, con un código por gaussiana
y enlace explícito a `asset.appearance`. El visor incorpora esas etiquetas sólo
en memoria para selección e aislamiento; la regeneración de malla utiliza
`asset.seg_teeth`, verifica el hash y el orden de posiciones y conserva su
procedencia. Eliminar la inferencia retira ambos assets de etiquetas.

El ejecutor puede reutilizar una apariencia archivada mediante los dos argumentos
`--reusa-apariencia-uos` y `--reusa-apariencia-artefacto`. Comprueba el escaneo y
las fotos por contenido y las posiciones y el color del artefacto contra el GLB
anterior. Registra los hashes de origen y declara que no hubo entrenamiento nuevo.
La migración acepta campos de manifiestos legados que el contrato estricto actual
rechaza; esto no acredita la conformidad actual del archivo anterior.

## 2027-01-01 — Cada capa dice lo que es

Alguien de fuera leyó el artículo, abrió el contenedor del caso de ejemplo y encontró capas que decían de sí
mismas lo que no eran. Lo que se decidió:

- **El color de cada diente pasa a `derived/`.** Lo mide un programa en la foto, pero de qué diente es cada
  píxel lo dicen los números que puso un modelo. Iba en `clinical/observations.json`, como capa 2, y al quitar
  la inferencia se quedaba.
- **La densidad dice cómo se lee.** En el campo medido, el valor de un vóxel es el de su gaussiana; en el
  ajustado, la suma de todas. Las dos usan la misma columna, y leída al revés sale casi el doble o la mitad.
  El campo ajustado, además, deja de dar sus columnas por medidas.
- **El compuesto se queda al lado del `.uos`.** Era casi la mitad del peso, y todo lo que lleva está en el
  campo y en la malla.
- **El tono se arregla en el fichero.** El relieve de la apariencia aclaraba los dientes un 37 % en cualquier
  programa que la dibujara tal cual. El escritor lo descuenta y lo declara en `color_gain`, y quien lee el
  color lo deshace.
- **El registro por el borde de los dientes se conserva al quitar la inferencia**, aunque usa sus números: sin
  él, el CBCT no tiene sitio. Lo dice la nota de la cadena.

Los contenedores de antes se leen igual, y la versión del formato no cambia. Los detalles, en la especificación.
