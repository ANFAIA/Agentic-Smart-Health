# Numerar los dientes de un escaneo cuando falta alguno

> **Estado (2026-12-28): medido y activado.** En 106 arcadas que no se usaron para diseñarlo, los
> cuadrantes con hueco en los que cada diente lleva su número pasan de 33 a 56 de 68, y no se
> estropea ninguno de los 157 que ya estaban bien. Cumple los cuatro criterios fijados antes (§7).
> `segmentar_fdi.py --denticion` numera con la lista; sin ella, todo sigue como estaba.

## 1. El problema

C3 acierta el número del 96 % de los dientes, y esa cifra esconde dónde falla. Medido por
cuadrante en las 240 arcadas de `reserva-4` y `reserva-5` de Teeth3DS+, con etiqueta de experto.
«Entero bien» es que cada diente lleve su número y no haya ninguno inventado:

| Cuadrante | Cuántos | Enteros bien | Dientes bien |
|---|---:|---:|---:|
| Completo (de la 1 a la 7) | 383 | 368 (96 %, IC 94–98) | 98,9 % |
| Con un hueco: falta una pieza y hay otra detrás | 52 | 24 (46 %, IC 33–59) | 84,0 % |
| Corto: faltan las del fondo | 45 | — | 84,3 % |

El modelo cuenta posiciones. Donde falta un diente corre el número de los de detrás, o inventa
el que falta. Un hallazgo del informe acaba colgado del diente de al lado sin que nada avise.
Los huecos son frecuentes: 31 de esos 120 pacientes tienen alguno.

## 2. La idea

El dentista ya sabe qué piezas faltan. Con esa lista (`core_schemas.Denticion`) se hacen dos
cosas, y hacen falta las dos:

1. **Numerar** (`analysis_agents.colocacion`). Lo primero que se probó fue prohibir al modelo los
   números que faltan, como ya se le prohíben los de la arcada contraria (§3). Se queda a medias
   (§5.1). El método elegido coloca los dientes de la lista en orden y con su anchura (§6).
   Ninguno de los dos entrena nada.
2. **Avisar** (`analysis_agents.denticion`) cuando lo que el modelo ve sin la lista no cuadra con
   ella: una pieza ausente con al menos medio diente encima, o una presente sin medio diente. Se
   mira la salida **sin** la lista. Con ella puesta no se puede contradecir y el fallo se queda
   callado: en la exploración, 9 cuadrantes mal numerados no daban ninguna señal.

La lista es la fuente clínica y se sigue, salvo donde el escaneo la contradice (§6). En los dos
casos el aviso va a revisión humana. Un implante no se prohíbe, porque puede llevar corona. Un
diente de leche presente en el sitio de una pieza ausente tampoco: el modelo no los conoce y le
pone el número del que le sucede.

## 3. Exploración, en datos ya gastados

Sirvió para diseñar, así que **no cuenta como prueba**. La lista es la del experto, es decir,
perfecta.

- **Prohibir**, con la lista completa, terceros molares incluidos. Hay dos formas de contarlo, y
  la primera engaña:

| De los 52 cuadrantes con hueco | Sin lista | Con lista | Ganan | Pierden |
|---|---:|---:|---:|---:|
| Cada diente con su número y ninguno inventado | 24 | 37 | 13 | 0 |
| **Cada diente presente con su número** | **31** | **37** | **7** | **1** |

  ⚠️ Un diente inventado en el hueco lleva el número ausente, y ese número está prohibido: la
  primera fila mejora **por definición**. La que dice si la numeración mejora es la segunda. Por
  arcadas, 22 → 26 de 36, con 5 que ganan y 1 que pierde: no llega a ser concluyente (p = 0,11).
  En los cuadrantes completos no cambia nada, 29 de 31 en las dos.
- En las 64 arcadas afectadas, los dientes que se quedan sin etiqueta propia suben de 3 a 22, y el
  diente marcado como encía de 0,24 % a 0,68 % del área.
- **Avisar**, con el corte en medio diente. «Mal» es que algún diente presente no lleve su
  número, sin usar ese corte:

| Cuadrante | Avisa si está mal | Avisa si está bien |
|---|---:|---:|
| Con hueco | 20 de 21 | 7 de 31 |
| Corto | 13 de 13 | 2 de 32 |
| Completo | 3 de 15 | 6 de 368 |

Los 7 avisos «de más» son dientes enteros inventados en el hueco, con los presentes bien: algo
que una persona también tiene que ver. Con el corte en un cuarto de diente eran 18 de 31.

- **De punta a punta** en una arcada (`4W9X0QQI_lower`), con `segmentar_fdi.py`: 9 de 11 dientes
  bien y 3 inventados sin la lista; 11 de 11 y ninguno inventado con ella. Sin `--denticion` las
  etiquetas salen idénticas a las de la versión anterior.

⚠️ Por la misma razón, contar «contradicciones con el informe» no sirve para medir esto: bajarían
aunque la numeración fuera peor.

## 4. Un error del marco, encontrado al preparar los datos

`fusion_agents.marco.marco_canonico` decide dónde está el frente con el signo de `coef[0]`, pero
el ajuste es de grado 4: ese término es el de x⁴ y no la apertura de la parábola que describe su
documentación. Medido con etiqueta de experto, 55 de 240 arcadas de Teeth3DS+ salen giradas 180°
respecto a las demás. Una parábola de grado 2 sobre toda la malla acierta en 396 de 396 arcadas
(240 de Teeth3DS+ y 156 de Poseidon3D). El registro anatómico ya lo esquivaba.

**Hoy no cuesta aciertos.** Las referencias tienen los dos sentidos (7 y 11 de 18 en la
mandíbula) y el voto elige las que encajan. Corregido en escaneo y referencias, las 10
mandíbulas que más fallan suman 63 dientes bien, los mismos que antes. La hipótesis de que las
explicaba era falsa.

Lo que sí parece abrir es velocidad: con el sentido corregido, 3 referencias dieron 65 en esas
10 y 5 de 5 controles perfectos, con la sexta parte del cálculo. Son 15 arcadas elegidas por su
fallo; hay que medirlo en las 240 antes de cambiar nada.

## 5. La medida en Poseidon3D: reparto y criterios

Fijado el 27 de diciembre de 2026, **antes de ejecutar ningún modelo sobre Poseidon3D**. Los
límites están también en `scripts/benchmark_huecos.py`, con una prueba que falla si alguien los
cambia.

### 5.1 Prohibir se queda a medias, y por eso hay una fase de diseño

Al cerrar los criterios se miraron otra vez las salidas guardadas de §3, sin ejecutar nada. De los
15 cuadrantes con hueco que siguen mal con la lista, en 11 el corrimiento se arregla **a medias**:
prohibir el 34 mueve el diente que lo llevaba, pero el 36 que se llama 35 y el 37 que se llama 36
se quedan como estaban, porque sus números no están prohibidos.

La lista dice algo más que qué números sobran: dice **cuántos dientes hay**. Si el modelo ve los
mismos, basta con nombrarlos en orden. Sobre las mismas salidas:

| Cuadrantes con cada diente presente con su número | Con hueco (52) | Cortos (45) | Completos (31) |
|---|---:|---:|---:|
| Sin lista | 31 | 32 | 29 |
| Prohibir | 37 | 36 | 29 |
| En orden si el modelo ve tantos dientes como la lista, y si no, prohibir | 44 | 39 | 29 |

En los que siguen mal el modelo suele poner un número de más, sobre encía o sobre medio diente.
Eso apunta a una regla mejor: quedarse con los *n* números que mejor explican el escaneo, donde
*n* son los dientes de la lista, y nombrarlos en orden. Hay que diseñarla con datos que no sean
los de la medida.

### 5.2 El reparto

Las 159 arcadas abiertas de [Poseidon3D](dataset-poseidon3d.md) se parten en dos, con la misma
proporción de arcadas con hueco y de cada maxilar. El orden sale de un sha256 del nombre.

| Parte | Arcadas | Con hueco | Cuadrantes: con hueco · cortos · completos | Para qué |
|---|---:|---:|---|---|
| `diseno` | 53 | 23 | 32 · 18 · 56 | Elegir el método y sus constantes. Lo que salga ahí **no es prueba** |
| `medida` | 106 | 46 | 68 · 30 · 114 | Una sola ejecución, desde el commit que fija el método |

Con 46 arcadas con hueco y el efecto de la tabla de arriba, la prueba de C1 saldría bien 98 veces
de cada 100. Solo prohibiendo, 64.

### 5.3 Los criterios

Se leen en `medida`, con la configuración por defecto, sin el zócalo y con la lista completa del
experto, terceros molares incluidos. «Bien» es que cada diente **presente** del cuadrante lleve su
número; un diente inventado no cuenta, porque la lista lo quita por definición.

| | Criterio | Límite |
|---|---|---|
| C1 | Los cuadrantes con hueco que están bien son más con la lista que sin ella | Prueba de signos exacta por arcada, de una cola, p < 0,05 |
| C2 | De los cuadrantes que sin la lista estaban bien, de cualquier tipo, los que se estropean | ≤ 2 % |
| C3 | El aviso salta en los cuadrantes con hueco que sin la lista están mal | ≥ 85 % |
| C4 | El aviso salta en los cuadrantes que sin la lista están bien y sin nada inventado | ≤ 10 % |

- La **arcada** es la unidad de C1 porque los dos cuadrantes de una boca no son independientes. Se
  suma cuántos cuadrantes con hueco gana o pierde cada una, y se compara con lo que saldría si
  ganar o perder fuera a cara o cruz.
- La lista pasa a **aplicarse** cuando se da solo con C1 y C2. El **aviso** se queda solo con C3 y
  C4.
- Se mide un método, el que se elija en `diseno`. Si falla, no se prueba otro sobre `medida`.
- Se informa además, sin criterio: solo prohibir; dientes sueltos; cuadrantes que acaban mal sin
  ningún aviso; y si el aviso salta cuando la lista se equivoca y confunde la pieza que falta con
  la primera de detrás.

### 5.4 Lo que se cambió en `diseno`, antes de tocar `medida`

El reparto y los límites de §5.3 son los mismos. Cambió esto:

- **La derecha y la izquierda venían cambiadas.** Con los números que trae Poseidon3D, 158 de las
  159 arcadas abiertas son la imagen en el espejo de una boca
  ([la ficha](dataset-poseidon3d.md) lo explica). Se vio en las primeras arcadas: el modelo
  acertaba la posición y fallaba el lado. `fetch_poseidon3d.py` cambia de lado el número.
- **Qué es que un diente lleve su número:** que lo lleve al menos la mitad de su área. La función
  que se usaba mira la etiqueta y no el diente, y da por inventada la que se desborda sobre la
  encía. Eso es un problema de margen. Se decidió mirando solo la salida sin lista.
- **El método** es el de §6, y no el de nombrar en orden que se apunta en §5.1.
- **El aviso** salta también donde no se siguió la lista y donde un diente de la lista se queda sin
  sitio: es todo lo que le llega a una persona sobre un cuadrante.
- **Se informa de más cosas, sin criterio:** el método sin decirle nada de los terceros molares, y
  con dos errores de una lista real, de uno en uno. Lista *desfasada*: da por presente el diente
  del hueco, porque se extrajo después. Lista *con errata*: da por ausente uno que está.

## 6. El método: colocar los dientes de la lista

No se adivina el número de cada diente. Se cogen los dientes que dice la lista y se colocan a lo
largo del arco, en orden y con la anchura que da a cada pieza la tabla anatómica, a la talla del
paciente. No se vuelve a ejecutar el modelo.

1. Un cuadrante que ya cuadra con la lista no se toca, y sirve de referencia para el otro.
2. Si el modelo pinta sobre el reborde un número que falta, se borra. El reborde se distingue por
   la altura: un diente llega al plano de mordida y un hueco no. En `diseno`, el 99 % de los
   tramos de diente están por encima de −3,8 mm y el 99 % de los de reborde, por debajo de −4,6.
3. Si con eso no basta, se busca el reparto que menos cuesta. Cuesta que un diente no mida lo que
   le toca, que caiga donde nada llega a la mordida, que junte trozos de varias etiquetas del
   modelo, que el número del modelo se corra (una vez, donde empieza) y que un diente de la lista
   no aparezca.
4. Si al seguir la lista se queda sin nombre algo del tamaño de un premolar que llega a la mordida,
   sobra un diente: **el escaneo contradice a la lista**. Ese cuadrante se deja como lo ve el
   modelo y decide una persona.

No se recoloca donde la lista no dice qué pasa con alguna pieza de la 1 a la 7, ni donde hay
dientes de leche. También se declara.

**Si el modelo dice lo seguro que está** (desde el 2027-01-01), eso también cuenta: lo que él cree que
es encía no es un diente por alto que esté, y cambiarle el número a un diente cuesta más cuanto más
seguro está el modelo del que le puso. C3 no lo dice, y con él todo va como se midió en la §7. El modelo
abierto sí, desde su segunda versión: [su nota](modelo-fdi-abierto.md), §10.

![Una arcada con los números corridos sin la lista y bien con ella](numeracion-con-huecos-ejemplo.png)

*En naranja, los dientes con el número de otro. Arcada 000096 de Poseidon3D (T. Kubík y M. Španěl,
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), del grupo `diseno`; se ha quitado el
zócalo y cambiado de lado la numeración. Antes el ejemplo era la 000009, que el experto numeró mal (§9).*

Cuadrantes de `diseno` con cada diente presente con su número. Sirvió para elegir, así que **no
cuenta como prueba**:

| Método | Con hueco (32) | Cortos (18) | Completos (56) | Estropea |
|---|---:|---:|---:|---:|
| Sin lista | 11 | 8 | 48 | |
| Prohibir | 15 | 11 | 49 | 2 |
| En orden si salen las cuentas, y si no, prohibir | 18 | 11 | 49 | 2 |
| **Colocar** | **30** | **13** | **52** | **0** |
| Colocar, sin saber de los terceros molares | 27 | 11 | 50 | 0 |

- **Una lista con errores.** Se probó una errata en 268 dientes, de uno en uno. Sin la lista, en 189
  de esos cuadrantes están bien los demás dientes. Con la lista errada y sin el paso 4 bajaban a 85,
  porque se corrían todos los de detrás; con él se quedan en 188. Con la lista desfasada, 39 huecos,
  suben de 12 a 18.
- **No hace falta afinar los pesos.** Con cualquiera a la mitad o al doble quedan bien entre 90 y
  95 cuadrantes de 106 y se estropean dos como mucho.
- **Lo que sigue mal** en `diseno`: dientes apiñados que el modelo junta, un cuadrante que cuadra
  con la lista por casualidad, y una arcada con seis dientes de los que el modelo no ve casi nada.

## 7. El resultado

Una sola ejecución sobre las 106 arcadas de `medida`, el 28 de diciembre de 2026 y desde el commit
`8a2c244`. **Cumple los cuatro criterios**: la lista se aplica y el aviso se queda.

| | Criterio | Límite | Medido |
|---|---|---|---|
| C1 | Con hueco, bien | p < 0,05 | 33 → 56 de 68; suben 18 arcadas y no baja ninguna, p = 0,000004 |
| C2 | Se estropean | ≤ 2 % | 0 de 157 |
| C3 | Avisa si está mal | ≥ 85 % | 34 de 35 (97 %) |
| C4 | Avisa si está bien | ≤ 10 % | 8 de 145 (5,5 %) |

Cuadrantes con cada diente presente con su número:

| Cuadrantes | Sin lista | Prohibir | **Colocar** | Colocar, sin saber de los terceros molares |
|---|---:|---:|---:|---:|
| Con hueco (68) | 33 (49 %) | 45 | **56 (82 %, IC 72–90)** | 51 |
| Cortos (30) | 22 (73 %) | 24 | **26 (87 %)** | 25 |
| Completos (114) | 102 (89 %) | 103 | **107 (94 %)** | 106 |

Por dientes, 1.287 de 1.399 llevan su número sin la lista (92,0 %) y 1.347 con ella (96,3 %).

- **Prohibir también habría pasado los cuatro criterios**, pero arregla la mitad: 12 cuadrantes con
  hueco frente a 23.
- **Lo que sigue mal avisa casi siempre.** Los 12 cuadrantes con hueco que siguen mal avisan todos.
  De los 212 cuadrantes, 6 acaban mal sin aviso; sin la lista eran 8.
- **Los 8 avisos de más tienen la misma causa:** el modelo pinta un tercer molar donde la encía de
  detrás sube hasta la mordida. Parece un diente que la lista no explica, así que se deja y se
  avisa.
- **También quita muelas del juicio inventadas:** de 151 que no existen, el modelo pone 47 sin la
  lista y 12 con ella. De las 61 que sí están, pone 53 y 60.
- **Una lista con errores ayuda poco, estropea poco y siempre avisa.** Con la desfasada, los demás
  dientes del cuadrante están bien en 33 → 34 de 68, y estropea 6. Con la errata, en 160 → 157 de
  212, y estropea 16. En los 22 salta el aviso. Si la lista confunde la pieza que falta con la de
  detrás, avisa en 64 de 68.
- **El precio:** el diente que queda marcado como encía sube del 1,4 % al 1,8 % del área.

`medida` queda gastada: no puede volver a servir ni para elegir ni para probar.

En el escáner del caso clínico B, con la lista que sale sola de su informe, los números del modelo ya
cuadran y no se cambia ninguno.

## 8. Cómo se usa

```bash
# 1. La lista, a partir de los informes del caso. La repasa una persona.
uv run python scripts/denticion.py CASO/*.pdf --salida CASO/denticion.json

# 2. Numerar el escaneo con ella.
~/.venvs/dental-gpu/bin/python scripts/segmentar_fdi.py --escaneo CASO/escaneo.stl --arcada upper \
    --referencias-entrenamiento 18 --denticion CASO/denticion.json --salida SALIDA
```

Con `--solo-avisa` la numeración según la lista se deja aparte y las etiquetas no cambian.

De un informe se saca lo que dice y nada más: que una pieza no se nombre no quiere decir que esté.
Si faltan datos para recolocar, el script dice de qué piezas. En el caso clínico que trae el
informe en PDF, la lista de las 32 piezas sale completa sin añadir nada a mano.

## 9. Límites

- Se ha medido en un solo conjunto, de ortodoncia, y con la lista del experto. Una lista real puede
  tener errores; por eso `segmentar_fdi.py` avisa si nadie la ha revisado.
- Si la lista confunde qué pieza falta y las cuentas salen, el número saldrá mal. Lo único que
  queda es el aviso.
- No arregla los dientes de leche ni los fallos que no vienen de un hueco.
- En cuatro de las 106 arcadas el experto corrió los números ([ficha](dataset-poseidon3d.md), §4). Se vio después, el
  2027-01-01, así que la medida no se rehace. Sin ellas sería lo mismo: 33 → 56 de 66, y ninguno de los 155 que
  estaban bien se estropea.
- No es validación clínica.
