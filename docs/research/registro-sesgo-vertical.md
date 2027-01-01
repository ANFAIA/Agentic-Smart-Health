# Registro por cortes: predecir desde el fantasma la componente vertical del TRE de R1

> **El código se quitó el 1 de enero de 2027** y está en el commit
> `0146eba08b5c95d280fb585d42d2269d148c507c`.
>
> ⚠️ **2026-12-31: el caso A no vale para esto.** El escaneo con el que se hizo
> [no encaja en ese CBCT](dataset-noviembre.md#6--el-escaneo-de-arriba-no-era-el-de-ese-cbct).
> Lo que esta nota dice del caso A no mide el registro, ni a favor ni en contra.
>
> **Estado (2026-11-28): ejecutado; resultado en §9.** Predicción: +0,64 mm, intervalo
> [+0,22 ; +0,75] mm, hacia la raíz. El pre-registro se fijó en `ca23e30`. Fija, **antes de que llegue ningún punto
> anatómico** (la carpeta de entregas tiene solo subcarpetas vacías, sin ningún fichero), una
> predicción falsable de la componente vertical del TRE de R1, el registro por cortes del caso A:
> un intervalo que sale del sesgo vertical del mismo registro en el fantasma, reconstruido con el
> muestreo del caso A. La predicción se ejecuta **una sola vez**, desde el commit de este
> documento, con el árbol limpio, y antes de abrir ninguna entrega. Su lectura frente al TRE es la
> enmienda §11 del pre-registro del TRE
> ([`registro-caso-a-puntos-preregistro.md`](registro-caso-a-puntos-preregistro.md)), hecha en el
> mismo commit. **No se corrige nada**: la predicción no se resta de R1 ni de ningún registro.
> **No es independiente** de lo ya visto: el desfase residual del caso real, en el mismo sentido,
> se conoce desde la nota del registro por cortes (§5, «Lo que ya se ha visto»). Nada de esto es
> exactitud ni validación clínica.

## 1 · La pregunta

El registro por cortes (`fusion_agents.por_cortes`) tiene en el fantasma un sesgo vertical
sistemático hacia la raíz que ninguna dispersión ve: 0,37 mm con rejilla de 0,3 mm y 0,2 con
rejilla de 0,15 (docstring de `por_cortes`), y unos 0,61 mm con la rejilla de 0,4 mm de la batería
de la incertidumbre ([`registro-incertidumbre-arranque.md`](registro-incertidumbre-arranque.md)
§9.2), donde el error de las coronas era casi todo ese desplazamiento. Con cortes horizontales la
altura solo se ve en cuánto se estrecha la sección hacia la cúspide, y el borde discreto del campo
la sesga. Su tamaño depende del muestreo: del paso en planta y de dónde caen los cortes respecto a
la corona.

**Pregunta.** Con el muestreo de R1 (su paso en planta y la altura de sus cortes respecto a su
plano oclusal), ¿cuánto sesgo vertical tiene el registro en el fantasma? Ese número, con su
variación entre variantes anatómicas fijas, se escribe **antes** de los puntos como predicción de
la componente vertical del TRE de R1. Cuando lleguen, la componente vertical media de R1 cae dentro
o fuera de lo predicho, y eso es todo lo que se lee (§11 del pre-registro del TRE).

## 2 · Los datos

### 2.1 · R1

R1 es `run-6` del caso A, el registro que puntuarán los puntos anatómicos: commit `57eb021`,
árbol limpio, contenedor con SHA-256
`239e258e077d7b53a561740d67d8188705992dd00a3e992f38b5d05819f8034a`. Se carga **sin reingerir**,
con los cargadores de `scripts/registro_navaja_arranques.py` (importados, no copiados), como la
medida 3 y la nota de la incertidumbre: el campo semilla y la superficie del escáner del almacén de
artefactos, las etiquetas de `derived/seg_teeth` y `reg.ct_to_ios` del contenedor. El script se
niega si la nota de la incertidumbre deja de apuntar a este contenedor y a este commit.

### 2.2 · Lo que se toma del caso A: el muestreo, y nada más

Se toma **entrada**, no resultado: lo que el registro recibe, no lo que devuelve.

- **El plano oclusal de R1**, el que calcula `prepara_por_cortes` (el modo de la altura del
  esmalte), sin redondear.
- **La altura de cada corte del campo de R1 respecto a ese plano.** Los cortes son los de
  `por_cortes.cortes` (las z distintas del campo, a la milésima), y de cada uno se toma la
  mediana de sus z sin redondear. Se pasan **todos**, no solo los de la banda: el paso mediano de
  toda la serie es lo que decide si la banda es dispersa.
- **El paso en planta**, medido como lo mide `por_cortes` en cada corte (la mediana de la
  distancia al vecino más cercano), sobre los cortes de la banda, con la mediana entre cortes, y
  redondeado a la milésima de mm.
- **La rejilla en z**: los cortes del campo de R1 caen en la rejilla de 0,15 mm de su serie DICOM
  (el campo guarda uno de cada dos cortes). Las alturas relativas se llevan a esa rejilla, anclada
  en la primera; el script comprueba que ninguna se mueve más de 0,001 mm, y si no, se detiene sin
  predecir. La rejilla hace falta para desenfocar el fantasma antes de quedarse con los cortes.

**En el fantasma el plano está en 0**, como en F2–F12 de la batería: los cortes del fantasma son
las alturas relativas de R1, y se le pasa `plano=0.0`. **Es una decisión de diseño, no una
medida**: supone que el plano del modo del esmalte de R1 corresponde a donde se encuentran las
cúspides del fantasma (las puntas quedan a ±0,5 mm de z = 0). Con `plano=None` el modo del esmalte
del fantasma cae dentro de la arcada inferior (§2.1 de la nota de la incertidumbre), así que no es
una alternativa.

**Lo que no se toma.** La anatomía, las intensidades (el campo de R1 satura a 2000 HU, el fantasma
pone 2200 al esmalte; todos los umbrales que usa el registro están por debajo), el ruido, los
artefactos, las etiquetas del escáner, la fase de la rejilla en planta respecto a la anatomía
(arbitraria en los dos) y la precisión de los `centers` (float32 en R1, float64 en el fantasma).
Con desenfoque, el fantasma se desenfoca en planta sobre su propia rejilla (la de R1, 0,3 mm), no
sobre la de 0,15 mm de la serie antes de diezmar, y en z sobre la rejilla de 0,15 mm, mientras que
la batería lo hacía sobre la de 0,45: la misma σ, discretizada de otra manera.

### 2.3 · La familia de variantes, fija

Las configuraciones de `BATERIA` en [`incertidumbre_arranque.py`](https://github.com/ANFAIA/Agentic-Smart-Health/blob/0146eba08b5c95d280fb585d42d2269d148c507c/scripts/incertidumbre_arranque.py), copiadas tal cual (el
script las toma de allí por su identificador y entran en su huella), **cambiando solo el
muestreo**: a cada una se le quitan `paso`, `paso_z` y `quita`, y se le dan el paso en planta de
R1, la rejilla de 0,15 mm y los cortes de R1 (`cortes_z`, el parámetro nuevo de
`fantasma_arcada.campo_cbct`, §3.1). El escaneo, la verdad y el movimiento conocido del escáner
(97° alrededor de (0,3, 1,0, 0,2) y t = (40, −12, 80) mm) son los de la batería
(`incertidumbre_arranque.construye`). Con `plano=0.0` en todas.

| | Anatomía (de `BATERIA`) | Escaneo |
|---|---|---|
| F2 | raíces cónicas, esmalte macizo | `escaneo_superior()` |
| F3 | raíces realistas, esmalte macizo | `escaneo_superior()` |
| F4 | F3 + esmalte en capa, desenfoque σ = 0,18 mm | `escaneo_superior()` |
| F5 | F4 + sobremordida | `escaneo_superior()` |
| F6 | F4 | encía en el cuello, corona corta, desborde 0 mm |
| F7 | F4 | encía en el cuello, corona corta, desborde 1 mm |
| F8 | F4 | encía en el cuello, corona corta, desborde 3 mm |
| F9 | F3 | encía en el cuello, corona corta, desborde 3 mm |
| F10 | F4 | encía en el cuello, corona normal, desborde 3 mm |
| F12 | F3 + cáscara de esmalte, dentina 1200 | `escaneo_superior()` |

Diez variantes. **Fuera F1 y F11**, por razones que no miran ningún resultado con este muestreo:
F1 es la losa, con su propia rejilla en `_campo_losa` y el plano del modo; F11 inclina la boca 10°
con el plano dado antes de inclinarla, así que mete el error del plano dado en el sesgo (§2.1 de la
nota de la incertidumbre). Su resultado de la batería, 1,37 mm de componente vertical frente a
0,45–0,69 en el resto, ya se había visto, y se dice.

## 3 · Procedimiento, fijado antes de ejecutar

### 3.1 · El fantasma con cortes dados

`fantasma_arcada.campo_cbct` gana un parámetro, `cortes_z`, con las alturas exactas de los
cortes. Sin él nada cambia. Sin desenfoque, los cortes son esos. Con desenfoque, el volumen se
desenfoca en una rejilla de paso `paso_z` (0,15 mm aquí) anclada en el primer corte pedido, que
tiene que contenerlos a todos, ampliada por cada lado con el radio del filtro, y después se queda
con los pedidos: el mismo orden que con `quita` (desenfocar, luego quitar). Los tests comprueban
que, con los cortes de una rejilla regular menos un hueco, el campo es el de `quita`: sin
desenfoque bit a bit, y con él a 10⁻⁹ lejos de los bordes del volumen.

### 3.2 · V0

Antes de cargar nada, el script se niega con el árbol de código sucio, con este documento o el
pre-registro del TRE sin versionar o con cambios, con **cualquier fichero** bajo
`data/processed/puntos-anatomicos/anotaciones/`, con cualquier salida previa y con otra ejecución
de referencia. Después prepara R1 con la llamada del pipeline tal cual (`rn.prepara_a`) y registra.
Si las coronas quedan a más de 0,01 mm de `reg.ct_to_ios` de R1, escribe `V0.json` y se detiene.
La guarda de la carpeta de entregas se repite **justo antes de escribir `prediccion.json`**: si ha
llegado algún fichero durante la ejecución, se detiene sin predecir (`aborted: "anotaciones"`).

### 3.3 · El muestreo

De la misma preparación de V0, el plano exacto; del campo, los cortes y el paso en planta (§2.2).
Se escribe `muestreo.json` y se detiene sin predecir si alguna altura se mueve más de 0,001 mm al
llevarla a la rejilla, o si, llevadas a la rejilla, no caen en la banda **los mismos** cortes que
en R1 (cuántos y cuáles, cada uno a menos de 0,001 mm de su altura sin llevar). Se escribe también
si la descripción de la serie (`describe_cortes`) es la del informe de V0, pero solo como registro
de coherencia: sale de las mismas entradas, así que coincide por construcción y no guarda nada.

### 3.4 · Por variante

1. Se construye con el muestreo de R1 (§2.3). Antes de registrar, sus cortes de la banda tienen que
   ser los de R1 (a la milésima), y la descripción de su serie en el informe de preparación tiene
   que dar lo mismo que la de R1 en cortes en la banda, hueco máximo y si es dispersa; si no, la
   variante cuenta como fallida. El paso mediano de toda la serie se escribe al lado pero no se
   exige: el fantasma no tiene tejido en todas las alturas de R1, y un corte vacío no es un corte.
2. Se prepara como el pipeline (`incertidumbre_arranque.prepara`: las etiquetas del escáner, su
   base anatómica, `plano=0.0`), **sin la medida de arranque**, que no cambia la pose (P1 de la
   nota de la incertidumbre: 0,0 mm en las doce configuraciones y en R1), y se registra.
3. **Sesgo b**: con la pose devuelta P, que lleva el escáner al marco del CBCT,
   `dif = P·(vértices de corona verdaderos) − (su posición verdadera)`, y
   **b = media de la componente z de `dif`** sobre esos vértices. Se escriben también la mediana de
   la componente z, la mediana de la componente en planta, y la mediana, el p95 y el máximo de la
   norma. Las coronas verdaderas son las de la batería: los vértices con FDI > 0 del mismo escaneo
   sin desborde.
4. **Descriptivo, no entra en la predicción**: la componente z de `dif` en la punta de cada diente
   de los puntos anatómicos (11, 13, 14, 16, 21, 23, 24 y 26; su vértice de corona verdadero de menor
   z, la cúspide de un elipsoide) y su media. Dice cuánto cambiaría b si el error no fuera una
   traslación pura, porque los puntos son puntas y b es una media sobre coronas enteras.

Una variante que lanza **cualquier excepción** se escribe con su tipo, su mensaje y su traza, y se
sigue con las demás.

### 3.5 · La predicción

**Solo si registran las diez variantes:**

- **Punto: la mediana de b entre las diez.**
- **Intervalo: [mín b, máx b] entre las diez**, extremos incluidos; su anchura, máx − mín.

Si alguna variante falla no hay predicción, y la lectura de §11 del pre-registro del TRE no se
hace, y se dice. Quitar una variante encogería el intervalo sin decirlo. Repetir la ejecución
exigiría una enmienda con la causa, antes de que llegue ningún punto.

## 4 · El convenio de signo, el mismo que el TRE vertical

**En el fantasma:** `dif` = posición registrada − posición verdadera, en el marco del CBCT, con z
positiva hacia +S. En el fantasma las raíces superiores crecen hacia +z, así que **b > 0 es hacia la
raíz** en la arcada superior.

**En R1:** el vector del TRE de cada punto común *k* es
**v_k = T⁻¹·s_k − c_k**, el punto del escáner s_k llevado al marco del CBCT con el registro (T =
`reg.ct_to_ios`, que va del CBCT al escáner, así que T⁻¹ va del escáner al CBCT) menos el punto del
CBCT c_k, los dos en LPS del DICOM. Su componente vertical es la z de v_k, positiva hacia +S, que en
la arcada superior es hacia la raíz: la misma que pide el §6 del pre-registro del TRE. La
herramienta de §5 de ese pre-registro mide `T·c_k − s_k` en el marco del escáner; para un T rígido
(R, t), v_k = −Rᵀ(T·c_k − s_k): misma norma, otro marco y otro signo. **Un registro que deja el
escáner demasiado hacia la raíz da v_k,z > 0 y b > 0.**

La comparación de §11 usa **la media, entre los puntos comunes, de v_k,z**, con s_k y c_k los
puntos medios de las dos observadoras (el consenso de `fusion_agents.tre`, el mismo sobre el que se
calcula el TRE por punto del §6), después de las exclusiones del §6 de aquel pre-registro.

## 5 · Qué se dirá en cada caso

La predicción se escribe tal cual sale, con el punto, el intervalo y los diez valores, y se compara
con R1 solo como dice el §11 del pre-registro del TRE:

- **dentro** del intervalo: «compatible con el sesgo vertical del fantasma»;
- **fuera**: «el sesgo vertical del fantasma no explica la componente vertical de R1»;
- **no legible**, si el desacuerdo vertical medio entre observadoras en el CBCT supera la anchura
  del intervalo.

**Lo que se espera, dicho antes.** Solo lo que se sigue de lo ya visto:

- **b positiva (hacia la raíz) en las diez.** Todo sesgo de altura medido hasta ahora con este
  registro en el fantasma lo es: 0,2 a 1,37 mm.
- **El tamaño no se predice.** Con rejilla de 0,4 mm la batería dio 0,45–0,69 mm en estas diez; con
  0,3 mm el docstring dice 0,37 en otra configuración. Aquí la rejilla es la de R1 y la banda tiene
  solo cuatro cortes, con un hueco grande; cómo pesa eso no se sigue del código.
- **Un intervalo estrecho**, del orden de las décimas de mm: en la batería las diez variaban en
  0,24 mm. Por eso **es probable que la lectura salga no legible**: si el desacuerdo vertical medio
  entre observadoras en el CBCT supera unas décimas, el intervalo no se puede leer, y se dirá así.

**Lo que ya se ha visto.**

- **El desfase residual del caso real, en el mismo sentido.** Un barrido independiente diente a
  diente sobre el DICOM pedía bajar el escáner 0,25 mm con las etiquetas del `.uos` y 0,62 mm con
  las votadas sin limpiar ([`registro-por-cortes.md`](registro-por-cortes.md) §3 y §5; docstring de
  `por_cortes`): el escáner queda hacia la raíz, b > 0 con este convenio. Ese barrido usa el mismo
  DICOM que el registro, no puntos anatómicos, y no es un TRE, pero **la predicción no es
  independiente de él**: se sabe ya que el caso real tiene un desfase de unas décimas en el
  sentido que predice el fantasma.
- **La batería de la incertidumbre** (§9.2 de su nota): la componente vertical de las doce
  configuraciones con el muestreo sintético, entre ellas las diez de esta familia.
- **El muestreo de R1**, leído para diseñar esto (es entrada, no resultado): paso en planta
  0,30 mm, 65 cortes en el campo con paso mediano 0,45 mm, cuatro en la banda, a +1,87, +2,62,
  +4,57 y +5,32 mm del plano, con huecos de 0,75, 1,95 y 0,75 mm. La banda y el hueco máximo
  coinciden con los del informe de preparación de R1 que ya se habían visto (paso 0,45 mm, hueco
  1,95 mm).
- **El informe de preparación y la U de R1** (§9.3 de la nota de la incertidumbre).
- **Ningún punto anatómico**: a la fecha de este commit la carpeta de entregas tiene solo
  subcarpetas vacías.
- **Ninguna variante de la familia se ha registrado con el muestreo de R1.** Al implementar se
  construyeron, sin escaneo ni registro, los campos de F3 y F4 con un muestreo inventado del mismo
  tamaño, para medir el coste (como mucho 13 s y 230 MB); los tests registran una losa y una
  variante que no está en la familia, con muestreos inventados.

## 6 · Lo que no se hará

- **No se corrige R1 ni ningún registro restando la predicción**, como ya dice `por_cortes`:
  sería ajustar a un sintético. Ni la pose, ni una constante, ni la confianza cambian.
- **No se ajusta la familia ni el muestreo** después de ver nada de esta ejecución: ni se quitan
  variantes, ni se cambia la regla del intervalo, ni el plano del fantasma.
- **No se usa el caso B** ni ningún resultado del caso A para elegir nada de esto.
- **Una sola ejecución**, desde este commit, con el árbol limpio y los dos documentos sin cambios.
  El script se niega si ya existe **cualquier** salida bajo `data/processed/sesgo-vertical/`,
  venga del commit que venga. Un intento fallido queda en disco y también bloquea.
- **No se ejecuta si hay cualquier fichero en la carpeta de entregas**, ni al empezar ni justo
  antes de escribir la predicción. Si para entonces ha llegado alguna entrega, la predicción no se
  hace y la lectura de §11 tampoco.
- **La predicción se anota en el pre-registro del TRE antes de abrir ninguna entrega** (su §11): el
  SHA-256 de `prediccion.json`, el punto, el intervalo y la hora de fin, en un commit anterior al
  que anote la primera entrega. Sin eso, la puntuación no hace la lectura.

## 7 · Lo que no se podrá afirmar

- **Que el sesgo de R1 sea el del fantasma**, ni siquiera si cae dentro: es un solo caso, la
  anatomía, las intensidades y el ruido del fantasma no son los de un CBCT real, y el desfase real
  ya se conocía en el mismo sentido (§5).
- **Que el sesgo explique el TRE de R1.** La componente vertical media de, como mucho, ocho puntos
  lleva además el error de marcado de las observadoras en las dos modalidades, que la rotación del
  registro reparte entre ejes, y el suelo de altura de la serie dispersa: la mitad del mayor hueco
  con los cortes vecinos, que en los cortes de la zona de las coronas llega a 1,05 mm (el corte
  24,94, con un hueco de 2,1 mm por debajo) y a 0,75 en el extremo superior. Cualquiera de los dos
  puede ser varias veces la anchura del intervalo.
- **Que un valor fuera venga del registro y no del plano.** El fantasma recibe su plano exacto y
  F11, la única variante con error del plano dado, queda fuera por diseño (§2.3): el intervalo no
  lleva error del plano y el de R1 sí puede llevarlo.
- **Nada sobre la exactitud de R1 ni sobre A1.** La lectura es descriptiva y no entra en el
  veredicto de §7 del pre-registro del TRE.
- **Validación clínica.** Nada de esto lo es.

## 8 · Huellas y salidas

- [`sesgo_vertical.py`](https://github.com/ANFAIA/Agentic-Smart-Health/blob/0146eba08b5c95d280fb585d42d2269d148c507c/scripts/sesgo_vertical.py), subcomando único `prediccion
  --referencia <ejecución R1>`. El analizador no acepta abreviaturas.
- El `run-record.json` se escribe al empezar (`status: "running"`) y se reescribe al terminar,
  también si algo falla (`ok`, `aborted` o `error`, con el tipo en `error_type`). Guarda:
  `git_head`, `git_dirty`, los blobs de los dos documentos; la sha256 de los valores resueltos de
  las constantes en mayúsculas de `por_cortes`, `preparacion`, `registration`, `geometric`,
  `export_agents.anatomia`, `fantasma_arcada`, `incertidumbre_arranque` (la batería y el
  movimiento del escáner) y del propio script (la familia incluida); la sha256 del fichero del
  fantasma y las de las entradas de R1; la versión de `geometric-fusion-agent`; la guarda de
  entregas, con la hora y el resultado de sus dos comprobaciones (al empezar y antes de escribir la
  predicción), y los argumentos ya interpretados con las rutas sustituidas por su papel.
- Salidas en `data/processed/sesgo-vertical/<commit[:12]>/`: `V0.json`, `muestreo.json`, un JSON por
  variante (`F2-A.json` … `F12-A.json`) y `prediccion.json`. Cada JSON se escribe antes de imprimir
  nada de él.
- **`prediccion.json`** (`schema: "histora-sesgo-vertical/1.0"`): `prediction` con `point_mm`,
  `interval_mm` ([mín, máx]) y `width_mm`, o `null` con `reason` y `failed`; `per_variant_mm` (b) y
  `per_variant_median_mm`; `statistic`, `sign_convention`, `reading_rule` y
  `correction_applied: false`. La función `lectura` del script escribe la frase fijada de §11 a
  partir de la media vertical de R1, este bloque y el desacuerdo vertical de las observadoras.

## 9 · Resultados

Ejecutado una sola vez el 2026-11-28 desde `ca23e30`, con el árbol limpio (18:11:09–18:12:51 UTC,
`status: ok`). La carpeta de entregas no tenía ningún fichero en las dos comprobaciones. Salida en
`data/processed/sesgo-vertical/ca23e3026f24/` (sin versionar); `prediccion.json` tiene SHA-256
`11ebec5b9aefe57242fb040ede3f78ccc8bf11ffc0a238b0af3824319e0510f6`.

- **V0:** R1 reproducido a 2·10⁻¹⁴ mm. **Muestreo:** 65 cortes, 4 en la banda, como R1.
- **Las diez variantes registran.**

| Variante | b, media (mm) | b, mediana (mm) |
|---|---:|---:|
| F2-A | +0,64 | +0,70 |
| F3-A | +0,64 | +0,70 |
| F4-A | +0,65 | +0,71 |
| F5-A | +0,65 | +0,70 |
| F6-A | +0,38 | +0,38 |
| F7-A | +0,37 | +0,38 |
| F8-A | +0,37 | +0,38 |
| F9-A | +0,22 | +0,22 |
| F10-A | +0,66 | +0,71 |
| F12-A | +0,75 | +0,80 |

**Predicción: punto +0,64 mm, intervalo [+0,22 ; +0,75] mm (ancho 0,53 mm), positivo hacia la
raíz.** Está anotada, con su SHA-256, en §11 del pre-registro del TRE, en un commit anterior a
cualquier entrega.

- Las variantes con encía en el cuello y corona corta (F6-A a F9-A) dan el sesgo más pequeño
  (+0,22 a +0,38 mm); las de corona entera, alrededor de +0,65 mm. Es descriptivo: ni la anatomía
  del fantasma ni su encía son las del caso A.
- Va en el mismo sentido que el desfase residual que ya se había visto en el caso real (−0,25 a
  −0,62 mm con el signo de aquella medida, escáner hacia la raíz), y es del mismo orden. No es
  independiente de él (§7).
- Nada de esto se resta de R1. La lectura frente al TRE es la de §11 del pre-registro del TRE, y
  solo cuando lleguen los puntos.
