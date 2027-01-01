# De qué diente es el color que sale de una foto

> **Estado (2026-12-31):** el primer intento se midió una vez, desde `ffeb1fd`, y no cumplió ninguno de
> sus cuatro criterios (apartado 2). El segundo, que es el que hay, se midió una vez con otras bocas, desde
> `ba7c140`, y **cumple los tres suyos** (apartado 5). Los apartados 3 y 4 se escribieron antes de medir.

El modelo del paciente se pinta con el color de sus fotos, y el de cada corona se guarda además en el
`.uos`, en `derived/`: qué píxeles son de ese diente lo dicen los números que puso un modelo, y se va con
ellos. Ese dato solo vale si es de ese diente. Cómo se mide el tono está en
[`color-por-pieza-desde-foto.md`](color-por-pieza-desde-foto.md); aquí, a quién se le da.

El código está en `gaussian_engine.tira_foto`, `tono_foto` y `mascara_foto`. Se comprueba con
[`scripts/benchmark_color_fotos.py`](../../scripts/benchmark_color_fotos.py).

## 1 · Lo que fallaba

Se vio al recorrer el programa entero con un paciente simulado, y se midió con otras seis bocas
simuladas: 18 fotos, de frente y de los dos lados.

- **La postura de la cámara.** Lo que no tenía tono propio se pintaba con el píxel que le tocaba a cada
  vértice desde una postura calculada con la misma foto. Se daba por buena en 6 de las 18 fotos, en 4
  de las 18 en espejo y en 6 de las 18 del revés. Y en las 6 primeras, solo entre el 3 y el 7 % de los
  vértices de corona llevaban un píxel de su diente. Si nadie decía de qué lado era cada foto, toda la
  malla se pintaba así, y la cabecera del fichero lo llamaba «colour MEASURED».
- **Los dientes que faltan.** El tono se repartía contando sobre una lista de catorce dientes, los
  tuviera el paciente o no. Donde falta uno, o la fila no cuadraba y se perdía, o el color del de
  detrás se guardaba con el número del que falta.

## 2 · El primer intento

Se quitó la postura de la cámara, y así sigue. Para saber de qué diente es cada corona, la fila de la foto
se partía en coronas y sus bordes y sus altos se casaban con los dientes del escaneo, empezando por el que
decía una persona. Con las seis bocas del apartado 1 salía bien. Con 18 que no se habían mirado, no:

| Qué tenía que cumplirse | Lo que salió | Límite |
|---|---|---|
| Con la foto tal cual, ninguna corona con el color de otro diente | 1 de 834 | 0 |
| Con la foto en espejo o del revés, ningún color | 5 de 1.512 lecturas | 0 |
| Si la persona dice otro diente, ninguna corona mal | 3 de 202 | 0 |
| Dan color al menos la mitad de las 36 fotos de lado | 14 | 18 |

El código de antes, con las mismas 54 fotos, daba color a 163 coronas y 30 estaban mal. Daba por buena la
postura de la cámara en 11 fotos tal cual, en 9 en espejo y en 16 del revés, y nunca más del 10 % de los
vértices que pintaba llevaban un píxel de su diente.

Casi todo el fallo venía de partir la fila en coronas: la foto se corta mal a menudo, y por eso se perdían
fotos buenas y se colaba alguna mala. El método, los criterios y el resultado, tal como se escribieron,
están en `ffeb1fd` y `fb8fac4`.

## 3 · Lo que se hace ahora

- **La fila ya no se parte.** De la foto se lee el contorno de los dientes de arriba: por dónde va la encía
  y por dónde acaban. El programa mira el escaneo desde todas partes y busca desde dónde se ve ese mismo
  contorno. Qué diente es cada trozo de la foto lo dice entonces el escaneo, y un hueco es un hueco. Las
  etiquetas del escaneo llaman diente a parte de la encía; para leer el contorno, y solo para eso, el cuello
  se lleva al surco donde se ve.
- **Hacen falta dos que digan lo mismo.** Una persona dice qué diente es el primero que se ve entero
  (`--lado-foto`), y tiene que coincidir con lo que sale del contorno.
- **La fila vale si cumple todo esto.** Si no, esa foto no da color y se dice.
  - Se ven al menos 6 dientes. <!--const:MINIMO_CORONAS-->
  - Leída de cualquier otra forma, o en espejo, se aparta del escaneo al menos 1,5 veces más. <!--const:VENTAJA-->
  - El diente que dijo la persona está al principio de la fila, con uno de margen.
- **Un diente da color si está claro.** Se ve al menos 0,6 de su ancho; <!--const:VISTO_MINIMO-->
  su trozo de contorno no se aparta más de 1 mm; <!--const:FUERA_MAXIMO_MM-->
  y donde acaba, la fila se estrecha en la foto hasta 0,8 de lo alto <!--const:MUESCA-->
  del más bajo de los dos vecinos. Si no se estrecha, esa raya cae en mitad de un diente.
- **Pintar y guardar son dos cosas.** El modelo se pinta con los colores que pasan todo eso: la foto casa
  con la forma del escaneo, y el color queda en su diente aunque el número esté mal. En el dato que se
  guarda solo queda el número, así que se guarda si está comprobado: el escaneo
  se numeró con la [lista de dientes](numeracion-con-huecos.md) del paciente y los dos dicen lo mismo en
  ese lado. Sin lista no se guarda ninguno, y se dice. El modelo que numera corre a veces un lado entero
  sin que nada lo note: en una de las 24 bocas del diseño, el color del 16 iba a parar al 15. Tampoco se
  guarda en un lado donde la compuerta pide comprobar los números: un escaneo numerado con la lista acaba
  diciendo lo mismo que ella, también si la lista está mal.
- **Un diente sin color medido se pinta con la mediana de los que sí lo tienen** (desde el 1 de enero de
  2027). No es su color, y el fichero y la compuerta lo dicen: ese no se guarda. Antes
  llevaba el tono general de las fotos, que salía más blanco que los de al lado. Tapando de uno en uno los
  dientes medidos, lo que se aparta de su color baja de 6,5 a 3,4 (ΔE, mediana de 12 dientes del paciente
  simulado). En un caso real, con 13 dientes, son 3,2. Coger el del diente medido más cercano queda peor:
  3,9 y 4,2.
- **Al reutilizar una apariencia ya exportada**, el color de un diente solo se mantiene si en su día se
  comprobó contra el escaneo y si no ha cambiado de número.

## 4 · Lo que se va a medir

La medida se ejecuta **una sola vez**, desde el commit que trae esta nota y con el árbol limpio.

**Las bocas.** 24 pacientes simulados, sorteados antes de hacerles ninguna foto. Ninguno se ha usado para el
color. Las coronas y la encía son de [Poseidon3D](dataset-poseidon3d.md) (T. Kubík y M. Španěl, 2024, CC BY
4.0): 12 arcadas de arriba completas y 12 a las que les falta algún diente con otro detrás. Cada diente va
pintado de un tono normal, algo distinto en cada uno, y el escaneo lleva el ruido de un escáner. Las tres
fotos de cada boca, de frente y de los dos lados, se hacen con Blender, con dos flashes y la cámara un poco
movida. Trazando rayos contra las caras se sabe qué diente hay en cada píxel.

El método y los umbrales se eligieron con las 24 bocas de los apartados 1 y 2, que ya no valen para
medirlo. En ellas cumple los tres criterios de abajo: ninguna de 851 coronas mal, ningún color en 1.296
lecturas de fotos que no deben darlo, y 33 de las 48 fotos de lado con color. Esto último es con los números
del experto. Con los del modelo y la lista, que es lo que tiene un caso de verdad, son 12 de 48.

**Los números del escaneo**, de cuatro maneras: los del experto; los del experto desbordados sobre la
encía, como los deja un modelo, tres veces; los del modelo del proyecto sin saber qué dientes faltan; y los
del modelo con la lista. Los del modelo son los que ya se calcularon para
[numerar con huecos](numeracion-con-huecos.md), y con algunas de estas bocas se eligió allí el método de la
lista: puede salir algo mejor que con bocas nuevas.

**Lo que dice la persona.** Se cuenta el peor caso: que diga justo el diente con el que esa lectura se da
por buena. Para saber cuántas fotos sirven, que diga el primero que se ve entero.

Una corona está **mal pintada** si menos de la mitad de los píxeles de los que sale su color son del diente
que hay en ese sitio del escaneo (o de los dos, si el modelo los juntó en un número), y **mal guardada** si
menos de la mitad son del diente cuyo número lleva.

| | Qué tiene que cumplirse |
|---|---|
| **C1** | Con la foto tal cual, ninguna corona mal pintada ni mal guardada, diga lo que diga la persona: con las cuatro maneras de numerar, con diente de menos y sin él, de frente y de lado |
| **C2** | Con la foto en espejo, del revés o de otra de las 24 personas, ningún color, diga lo que diga quien la mira |
| **C3** | Que sirva para algo: con los números del experto y diciendo el primero entero, dan color al menos la mitad de las 48 fotos de lado |

Se dan también, sin criterio, cuántas fotos dan color en cada caso y qué parte de sus píxeles tiene la
corona que menos tiene.

## 5 · Resultado

| | Lo que ha salido | Límite | |
|---|---|---|---|
| **C1** | 0 coronas mal pintadas de 1.016, y 0 mal guardadas de 893 | 0 | Cumple |
| **C2** | 0 lecturas con color de 1.296 | 0 | Cumple |
| **C3** | 33 de 48 fotos de lado dan color | 24 | Cumple |

Cada foto se lee seis veces, una por numeración: con los números del experto son 230 coronas. La que menos
píxeles suyos tiene llega al 74,5 %.

**Guardar solo con la lista hace falta.** Con los números del modelo y sin ella no se ha guardado ninguno. De
haberlos guardado, 4 de 123 llevarían el número de otro diente, en 2 de las 24 bocas. Con la lista, ninguno
de 133. Esta cuenta no estaba prevista: se hizo después, con las mismas lecturas. Los dientes sin color
guardado salen en gris en la malla con color que se saca de un `.uos` (`scripts/malla_mejorada.py`).

**Y que el escaneo siga la lista no basta.** Lo de no guardar donde la compuerta pide comprobar los números
se añadió después de medir. Con una lista en la que sigue puesto un diente que ya se sacó, los de detrás se
corren un número y el escaneo dice lo mismo que ella. Se vio con las arcadas de arriba, ya abiertas, de
[numerar con huecos](numeracion-con-huecos.md) y sus listas viejas: en 26 bocas, 22 números que se daban por
comprobados eran del diente de al lado, en 10 de ellas. Ahora queda 1. Con la lista buena pero sin seguirla
(`--solo-avisa`) pasaban 10 en 67 bocas, y ahora 2.

A cambio, con la lista buena se guardan menos: en la medida de arriba, 104 colores en vez de 133, y 9 de las
24 bocas se quedan sin ninguno guardado en vez de 6. Sigue sin haber ninguno mal, de 864 en vez de 893.

Cuántas fotos dan color si la persona dice el primer diente entero:

| Números del escaneo | De lado | De frente | Dientes con color en una boca (mediana) | Bocas sin ninguno |
|---|---:|---:|---:|---:|
| Del experto | 33 de 48 | 13 de 24 | 9 | 2 de 24 |
| Del experto, desbordados (tres veces) | 81 de 144 | 29 de 72 | | |
| Del modelo, con la lista | 21 de 48 | 7 de 24 | 5 | 6 de 24 |
| Del modelo, sin ella | 19 de 48 | 6 de 24 | 5 | 7 de 24 |

**Un caso de verdad es la fila «del modelo, con la lista».** Ahí menos de la mitad de las fotos sirven, y en
una boca de cada cuatro no hay color de ningún diente. El modelo llama diente a parte de la encía, el
contorno del escaneo sale peor, y una foto que no se distingue bien no da color. Con fotos de pacientes son
menos todavía: ver el apartado 6.

Después de medir ha cambiado una cosa: si el fichero de la foto dice que está girada, como hacen los
móviles, se endereza antes de leerla. Ninguna de las fotos de la medida lo dice, así que no les afecta.

## 6 · Con fotos de pacientes

Se probó después de medir, el 2026-12-31, al revisar el cambio, y sin fijar antes ningún criterio. Son 153
bocas al azar de las 456 de [Bite2Text](dataset-bite2text.md) (CC BY-NC-SA 4.0) que ya estaban numeradas, con
todas sus fotos, los números del modelo y sin lista de dientes. Se cuenta el peor caso: que la persona diga
justo el diente con el que la foto se da por buena.

| La foto | Dan color | De |
|---|---:|---:|
| Tal cual | 94 | 830 |
| En espejo | 1 | 830 |
| Del revés, y del revés y en espejo | 0 | 1.660 |
| Con el escaneo de otra persona, tal cual y en espejo | 0 | 1.600 |

- **Las 94 están bien.** Las miró una a una el agente que revisó el cambio, no un dentista, con los dientes
  marcados encima y el escaneo al lado: los 393 colores caen en su diente. Que el número sea ese no se ha
  podido comprobar, porque no hay quien lo diga.
- **Son pocas.** 48 son de frente y 46 de lado. Cada boca suele traer una de frente y dos de lado, así que
  sirven más o menos una de cada tres de frente y una de cada siete de lado. En 81 de las 153 bocas no hay
  color de ningún diente. Ninguna foto de la arcada vista desde arriba o desde abajo da color.
- **La que entra en espejo** es de frente, de un niño con dientes de leche. Tal cual casa peor y no entra. El
  color del 12 acabaría en el 22. Ningún umbral la separa de las buenas: hay una con casi los mismos números.

## 7 · Lo que esto no dice

- **Las fotos de la medida son simuladas.** No tienen saliva, ni brackets, ni un labio delante, ni un espejo
  sucio. Con fotos de pacientes solo está la prueba de arriba, que no comprueba los números.
- **Una foto de frente en espejo puede colar**, y quien la mira no lo nota: los dos lados se parecen.
- **Que no falle en 24 bocas no quiere decir que no falle nunca.** Con ese número todavía podría fallar en
  una de cada ocho (límite del 95 %).
- **Si los dos lados de la boca son iguales, no hay color.** Una foto en espejo cuadraría tan bien como la
  buena.
- **El número que se guarda es tan bueno como la lista de dientes.** Si la lista está mal y el escaneo no la
  contradice, el color irá con un número equivocado, como todo lo demás del caso.
- **Solo se lee la arcada de arriba.**
- **El color no es un tono de guía**, ni se da como dato clínico acreditado.
