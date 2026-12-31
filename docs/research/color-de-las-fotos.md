# De qué diente es el color que sale de una foto

> **Estado (2026-12-31):** medido una vez, desde `ffeb1fd`. **No cumple ninguno de los cuatro
> criterios.** Los apartados 1 a 3 se escribieron antes de medir.

El modelo del paciente se pinta con el color de sus fotos, y el de cada corona va además a
`clinical/observations.json`. Ese dato solo vale si es de ese diente. Cómo se mide el tono está en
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

## 2 · Lo que se hace ahora

- **La postura de la cámara se ha quitado.** Cada vértice lleva el color de su diente, el de la encía o
  un tono de respaldo, que se declara como lo que es: de nadie.
- **Hacen falta dos que digan lo mismo.** Una persona dice qué diente es la primera corona que se ve
  entera (`--lado-foto`), y el programa lo comprueba mirando el escaneo desde todas partes: busca un
  sitio desde el que se vea esa misma fila, con los mismos bordes y los mismos altos. Las piezas son
  las que hay en el escaneo, así que un hueco es un hueco.
- **La fila vale si cumple todo esto.** Si no, esa foto no da color y se dice por qué.
  - Tiene al menos 6 coronas. <!--const:MINIMO_CORONAS-->
  - Empieza como mucho un diente antes, o dos después, del que dijo la persona.
  - Sus coronas se apartan de media menos de 1,2 mm de donde las pone el escaneo, <!--const:ERROR_MAXIMO_MM-->
    sumando bordes y alto y sin contar la peor.
  - Leerla de otra forma cuadra al menos 2 veces peor: empezando en otro diente, <!--const:VENTAJA-->
    o en espejo y empezando cerca del mismo. Y en espejo no cuadra mejor en ningún sitio.
- **La encía que llevan de más las etiquetas del escaneo se descuenta**, si les sobra a todas las coronas
  por igual y no pasa de 1,5 mm. <!--const:SOBRA_MM-->
- **Una corona de canto no da color.** Hay que ver al menos 0,6 de su ancho. <!--const:VISTO_MINIMO-->
- **Un número que no es seguro tampoco.** Donde el escaneo y la lista de dientes no dicen lo mismo —o
  el informe, si no hay lista—, ese lado se queda sin color.
- **Al reutilizar una apariencia ya exportada**, el color de una pieza solo se mantiene si en su día se
  comprobó contra el escaneo y si esa pieza no ha cambiado de número.

## 3 · Lo que se va a medir

La medida se ejecuta **una sola vez**, desde el commit que trae esta nota y con el árbol limpio.

**Las bocas.** 18 pacientes simulados que no se han mirado, sorteados antes de hacerles ninguna foto. Las
coronas y la encía son de [Poseidon3D](dataset-poseidon3d.md) (T. Kubík y M. Španěl, 2024, CC BY 4.0): 9
arcadas de arriba completas y 9 a las que les falta alguna pieza con otra detrás. Cada diente va pintado de
un tono normal, algo distinto en cada uno, y el escaneo lleva el ruido de un escáner. Las tres fotos de
cada boca, de frente y de los dos lados, se hacen con Blender, con dos flashes y la cámara un poco movida.
Trazando rayos contra las caras se sabe qué diente hay en cada píxel. El método y los umbrales se
eligieron con las seis bocas del apartado 1, y en ellas cumple los cuatro criterios.

**Los números del escaneo**, de cuatro maneras: los del experto; los del experto desbordados sobre la
encía, como los deja un modelo, tres veces; los del modelo del proyecto cuando el informe dice qué
piezas faltan; y los del modelo con la [lista de dientes](numeracion-con-huecos.md). Los del modelo son
los que ya se calcularon para esa nota, y con algunas de estas bocas se eligió allí el método de la
lista: puede salir algo mejor que con bocas nuevas.

**Lo que dice la persona**: el diente de la primera corona que se ve entera y, aparte, el de la primera
que asoma.

Una corona está **mal** si menos de la mitad de los píxeles de los que sale su color son del diente cuyo
número lleva.

| | Qué tiene que cumplirse |
|---|---|
| **C1** | Con la foto tal cual, ninguna corona mal: con las cuatro maneras de numerar y las dos de decirlo, con pieza de menos y sin ella, de frente y de lado |
| **C2** | Con la foto en espejo o del revés, y diciendo lo mismo que de la buena, ningún color |
| **C3** | Si la persona dice cualquier otro diente del escaneo, ninguna corona mal (con los números del experto) |
| **C4** | Que sirva para algo: con los números del experto y diciendo la primera entera, dan color al menos la mitad de las 36 fotos de lado |

Se dan también, sin criterio: cuántas fotos dan color en cada caso, qué pasa con los números del modelo
cuando nadie ha dicho qué piezas faltan, qué pasa con una foto en espejo si la persona dice el diente que
parece, y qué hacía el código de antes con las mismas fotos.

## 4 · Resultado

| | Lo que ha salido | Límite | |
|---|---|---|---|
| **C1** | 1 corona mal de 834 | 0 | No cumple |
| **C2** | 24 coronas con color, en 5 de 1.512 lecturas | 0 | No cumple |
| **C3** | 3 coronas mal de 202 | 0 | No cumple |
| **C4** | 14 de 36 fotos de lado dan color | 18 | No cumple |

- La corona mal de C1 y las tres de C3 son la misma, en la misma foto de frente: el resto de la fila está
  bien leído y una corona se cortó donde no era.
- C2 falla siempre con los números desbordados sobre la encía. En una foto del revés, la fila que se leyó
  era la de abajo.
- Si la persona dice el diente que parece en una foto en espejo, 33 de 756 lecturas la dan por buena.
- Con los números del modelo dan color 5 de 36 fotos de lado (con informe) y 8 de 36 (con lista).

El código de antes, con las mismas 54 fotos, daba color a 163 coronas y 30 estaban mal. Daba por buena la
postura de la cámara en 11 fotos tal cual, en 9 en espejo y en 16 del revés, y nunca más del 10 % de los
vértices que pintaba llevaban un píxel de su diente.

Es mejor que lo que había, pero no es lo que se pedía. Casi todo el fallo viene de partir la fila en
coronas: la foto se corta mal a menudo, y por eso se pierden fotos buenas y se cuela alguna mala.

## 5 · Lo que esto no dice

- **Las fotos son simuladas.** No tienen saliva, ni brackets, ni un labio delante, ni un espejo sucio. No
  se ha probado con fotos de pacientes.
- **Una foto en espejo no siempre se nota.** Si la persona dice el diente que parece ser, solo se puede
  descubrir cuando los dos lados de la boca no miden lo mismo. Hay que darle la vuelta a la foto antes.
- **El número es el del escaneo.** Si el modelo que lo numeró se equivocó y ni la lista ni el informe lo
  contradicen, el color irá con ese número equivocado, como todo lo demás del caso.
- **Solo se lee la arcada de arriba.**
- **El color no es un tono de guía**, ni se da como dato clínico acreditado.
