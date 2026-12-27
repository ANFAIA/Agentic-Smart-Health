# Numerar los dientes de un escaneo cuando falta alguno

> **Estado (2026-12-27): sin medir en datos nuevos, y por eso desactivado.** La idea funciona en
> datos ya usados. El reparto de Poseidon3D y los criterios de §5 están fijados, y ningún modelo
> se ha ejecutado todavía sobre él.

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
cosas, y hacen falta las dos (`analysis_agents.denticion`):

1. **Prohibir** al modelo los números que faltan, como ya se le prohíben los de la arcada
   contraria. No se entrena nada.
2. **Avisar** cuando lo que el modelo ve sin la lista no cuadra con ella: una pieza ausente con
   al menos medio diente encima, o una presente sin medio diente. Se mira la salida **sin** la
   prohibición. Con ella puesta el número prohibido no puede salir y el fallo se queda callado:
   en la exploración, 9 cuadrantes mal numerados no daban ninguna señal.

La lista no elige ganador. Es la fuente clínica y se sigue, pero puede estar mal, y por eso el
aviso va a revisión humana. Un implante no se prohíbe, porque puede llevar corona. Un diente de
leche presente en el sitio de una pieza ausente tampoco: el modelo no los conoce y le pone el
número del que le sucede.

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

## 6. Límites

- La exploración usa la lista del experto. Una lista real, sacada de un informe o de un
  odontograma, puede tener errores; por eso `segmentar_fdi.py` avisa si nadie la ha revisado.
- No arregla los dientes de leche ni los fallos que no vienen de un hueco.
- No es validación clínica.
