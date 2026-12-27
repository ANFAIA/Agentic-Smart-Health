# Numerar los dientes de un escaneo cuando falta alguno

> **Estado (2026-12-27): sin medir en datos nuevos, y por eso desactivado.** La idea funciona en
> datos ya usados. Falta medirla en Poseidon3D con criterios fijados antes de ejecutar nada. Los
> de §5 son un **borrador**: se cierran en un commit propio antes de la medida.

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

## 5. Lo que falta por medir (borrador de criterios)

Sobre las 159 arcadas abiertas de [Poseidon3D](dataset-poseidon3d.md), sin el zócalo y con la
configuración por defecto. La lista es la completa del experto, terceros molares incluidos.

| | Criterio | Límite |
|---|---|---|
| C1 | Los cuadrantes con hueco en los que cada diente **presente** lleva su número suben con la lista. Un diente inventado no cuenta: la lista lo quita por definición | McNemar exacto de una cola, p < 0,05 |
| C2 | Los cuadrantes bien sin la lista que pasan a estar mal | ≤ 2 % |
| C3 | El aviso salta en los cuadrantes con hueco que tienen un diente mal numerado | ≥ 85 % |
| C4 | El aviso salta en cuadrantes con todo bien y nada inventado | ≤ 10 % |

- La lista pasa a **aplicarse** solo con C1 y C2. El **aviso** se queda solo con C3 y C4.
- Una segunda medida, sin criterio: qué pasa si la lista se equivoca y da por ausente al vecino.
- Por decidir antes de cerrarlos: si la unidad de C1 es el cuadrante o la arcada. Los dos
  cuadrantes de una boca no son independientes, así que la arcada es lo honesto, pero con menos
  casos: si el efecto es el de la exploración, en 69 arcadas con hueco ganarían unas 10 y
  perderían 2 (p ≈ 0,02). Queda justo.
- Tiempo: unos 80 s por arcada con tres procesos en la GPU, entre una y dos horas en total.
  Tiene que guardar por arcada para poder reanudarse.

## 6. Límites

- La exploración usa la lista del experto. Una lista real, sacada de un informe o de un
  odontograma, puede tener errores; por eso `segmentar_fdi.py` avisa si nadie la ha revisado.
- No arregla los dientes de leche ni los fallos que no vienen de un hueco.
- No es validación clínica.
