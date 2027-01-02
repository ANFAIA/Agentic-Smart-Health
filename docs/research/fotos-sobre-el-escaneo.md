# Las fotos del paciente, sobre los dientes de su escaneo

> **En una frase:** cada foto se coloca sobre el escaneo por la forma de los dientes, y el modelo lleva sus píxeles en vez
> de tres tonos por diente.
>
> **Estado (2027-01-02):** hecho y probado con 192 pacientes, y con los criterios fijados (§6). Falta medirlo con los 120 del
> examen, cuyas fotos no ha abierto nadie.
>
> **Qué es esto y qué no.** Se mide si cada color cae en su diente y si lo pintado se parece a la foto. No sirve para decidir
> un tono en la clínica: ninguna foto trae con qué comparar la luz. No es ninguna validación clínica.

## 1 · Qué cambia

Hasta ahora ([nota](color-de-las-fotos.md)), con fotos de pacientes:

- **Casi ninguna servía.** Daban color 94 de 830, y 81 de 153 bocas se quedaban sin ninguno. De las caras de masticar y de la
  arcada de abajo, nada.
- **Lo que llegaba al modelo no era la foto**, sino un tono por cada tercio del diente. Ni manchas, ni empastes, ni encía.

Ahora el programa busca desde dónde se hizo cada foto. Cada punto del escaneo lleva el color del píxel que se ve desde él.

## 2 · Cómo se hace

El código está en `gaussian_engine`: `dientes_foto`, `camara_foto`, `foto_real` y `apariencia_foto`.

1. **Leer la foto.** Una red dibuja cada diente y le pone un número. Ha aprendido con las fotos que marcó un ortodoncista
   ([IOP-Compass](dataset-iop-compass.md)). En una foto hecha con un espejo no puede saber de qué lado es cada diente, y por
   eso de qué lado es lo decide después el escaneo.
2. **Buscar la cámara.** El programa prueba a mirar el escaneo desde todas partes, hasta que el borde de cada diente cae
   sobre el contorno que dibujó la red. Los números solo dicen por dónde empezar. Cada arcada se busca por su lado y, si están
   las dos, también juntas. El borde con la encía manda poco, y nada en los dientes en los que el escaneo no enseña el surco:
   ahí por dónde va es una suposición.
3. **Decidir si la foto vale.** Vale si cumple todo esto. Si no, no da color y se dice por qué.
   - Los dientes caen en su sitio. De cada uno se mira cuánto se aparta su borde, en milímetros, y qué parte no se tapa con el de
     la foto. De cada cosa se hace la media de la mitad que mejor sale, y la nota de la foto es la raíz de su producto: 0 es
     perfecto. Tiene que quedar por debajo de 0,15 <!--const:NOTA_MAXIMA--> con las dos arcadas juntas, y de
     0,10 <!--const:NOTA_MAXIMA_DE_UNA--> con una sola, que se confunde más. En la boca de otra persona los bordes pueden caer
     cerca, o los contornos taparse, pero casi nunca las dos cosas a la vez. Aquí el borde con la encía sí cuenta: es lo que
     menos se parece a otra boca.
   - En espejo, la nota es al menos 1,2 veces peor. <!--const:VENTAJA_ESPEJO-->
   - Hay al menos 5 dientes <!--const:MINIMO_FIRMES--> en su sitio y con el mismo número en la foto y en el escaneo.
   - No está girada más de 45 grados.
4. **Decidir qué dientes se pintan.** Solo los que llevan el mismo número en la foto y en el escaneo y cuyo borde no se aparta
   más de 0,5 mm. <!--const:DIENTE_MAXIMO_MM--> Tampoco cuando la cámara se calcula sin ese diente: así nadie se da la razón a
   sí mismo.
5. **Coger el píxel.** No se coge si otra parte de la boca está delante, si la superficie se ve de canto, si está a menos de un
   cuarto de milímetro de otro diente o si brilla por el flash. Tampoco la sombra de la mejilla sobre las últimas muelas, que
   parecería una caries. De la encía se coge la que rodea a los dientes.
6. **Igualar la luz.** Al fondo de la boca llega menos flash. Se busca una luz que cambie despacio a lo ancho de cada foto y que
   explique por qué el mismo trozo de diente sale distinto en dos fotos. Un diente más oscuro que los de al lado sigue saliendo
   más oscuro.
7. **Juntar.** Manda la foto que ve cada punto más de frente. Lo que no se ve en ninguna lleva el color de lo más cercano de su
   diente, y un diente que no sale en ninguna, la mediana de los demás. No es su color, y se dice.
8. **Pintar.** Cada punto es una gaussiana plana, tumbada en la superficie y separada de la siguiente
   0,17 mm <!--const:PASO_DIENTE_MM--> en los dientes. No se entrena nada.

Los pesos de la red no se publican: los datos con los que aprendió no dejan usarlos para vender. Sin ellos el programa hace lo
de antes y lo dice.

## 3 · Con quién

Con [Bite2Text](dataset-bite2text.md): de cada paciente, sus dos escaneos en mordida y cinco fotos tal como las entregó la
clínica, a veces en espejo. Los dientes de los escaneos los numeró el modelo del programa, sin decirle cuáles faltan. La
respuesta es lo que marcó el ortodoncista en esas mismas fotos: qué diente es cada píxel.

| | Pacientes | Para qué |
|---|---:|---|
| Entrenar | 618 | Que la red aprenda. Solo las fotos |
| Diseño | 192 | Elegir todo lo demás. La red no los ha visto |
| Examen | 120 | Medir una sola vez |
| Reserva | 60 | Nada. Queda cerrada |

El examen y la reserva se sortearon el 1 de enero de 2027, antes de entrenar nada, entre los que no tenían ninguna foto
abierta. Las huellas están en [`scripts/fotos_iop.py`](../../scripts/fotos_iop.py). El ortodoncista marcó 300 pacientes desde
cero y los demás corrigiendo a un modelo, pero los autores no dicen cuáles. Por eso el examen es al azar.

## 4 · Cómo se mide

**En qué diente cae cada color.** De cada diente pintado se mira de dónde se cogió cada uno de sus píxeles y qué diente puso ahí
el ortodoncista. Está mal si menos de la mitad son de un mismo diente, o si ese diente es otro. Una foto está mal puesta si más
de la mitad de sus dientes caen en uno con otro número.

**El mismo diente con otro número.** Donde falta una muela, el escaneo puede llamar 16 a la que el ortodoncista llama 17. Si la
foto está bien puesta y el contorno de la muela del escaneo cae sobre el de la suya, a menos de 0,5 mm, son la misma muela. El
color está en su sitio y lo que está mal es el número del escaneo, que no lo pone la foto. No cuenta como color en otro diente,
pero se dice cuántos hay.

**Las que no deben dar color.** Cada foto se lee además en espejo, del revés y con el escaneo de otro paciente. Y todo ello
tres veces: con las dos arcadas y con una sola, que es lo normal en un caso.

**Si cae en su sitio.** Lo que se aparta el borde del diente del escaneo del que dibujó el ortodoncista. Dentro va también lo
que se equivoca él.

**Cuando quien se equivoca es la respuesta.** Los autores voltearon algunas fotos que creyeron en espejo, y tres de las del
diseño estaban bien. En esas, los números del ortodoncista son los del otro lado. Lo decide una regla: la voltearon ellos y, con
los contornos del ortodoncista, la foto encaja en el escaneo como la entregó la clínica, y volteada encaja al menos una vez y
media peor. En el diseño voltearon 14, y en 13 no hay duda: una de las dos maneras encaja entre 1,8 y 3,0 veces mejor que la
otra. En la que falta no encaja ninguna. De las mal volteadas no se cuenta en qué diente cae cada color. Se dirá cuáles son y qué
sale si se cuentan.

**Si se parece a la foto.** Se pinta la arcada con todas las fotos menos una, y se mira desde la cámara de la que falta. Se
compara con esa foto, píxel a píxel, y se hace lo mismo con tres tonos por diente sacados de las mismas fotos, que es lo que
salía antes. A los dos se les da la misma luz que a la foto, suave, para que no gane el que mejor la imite.

## 5 · Lo visto en el diseño

Nada de esto decide: son pacientes con los que se ha elegido todo. Son 97 de los 192. Los
demás se siguen midiendo y no cambian nada de lo que aquí se fija.

| | |
|---|---:|
| Fotos que dan color | 443 de 484 (92 %) |
| Pacientes que se quedan sin ninguna | 4 de 97 |
| Fotos enteras mal puestas | 0 de 440 |
| Dientes pintados con píxeles de otro | 6 de 6840 |
| Dientes bien puestos, pero con otro número en el escaneo | 55 de 6840 |
| Lecturas con color de las que no deben darlo | 0 de 4356 |
| Lo que se aparta el borde de cada diente: la mitad, 99 de cada 100 y el peor | 0,10, 0,43 y 1,98 mm |
| Comparaciones en que se parece más a la foto que tres tonos | 583 de 687 (85 %) |
| Error de color, frente al de tres tonos | 0,84 veces |
| Superficie de los dientes con su propio píxel (mediana) | 58 % |

**La red** dibuja casi todos los dientes: su acierto (F1) es de 0,98. Si además tiene que poner el número del ortodoncista, de
0,94. Donde más se equivoca de número es de frente y de lado, 0,92 y 0,93; en la cara de masticar, 0,97.

**Por vistas.** De frente dan color 90 de 97; de lado, 180 de 194; las caras de masticar, 173 de 193.

**Con una sola arcada**, 325 de 385 fotos con la de arriba y 318 de 384 con la de abajo.

**Lo que no entra.** De 41 fotos, 8 las entregó la clínica en espejo, y el programa lo dice. Otras 5 son de otra
persona: los autores se las pusieron a quien no era. En las demás casi siempre es por el escaneo: dientes que el modelo numeró o
recortó mal, o que no estaban igual el día del escaneo y el de la foto.

**En bocas simuladas** la cámara se sabe. Con los contornos exactos, el programa deja cada diente a 0,05 mm de su sitio de
mediana, en 72 fotos de 24 bocas. El diente peor puesto de cada foto queda a 0,08 mm de mediana, y el peor de todos, a 0,91.

**Lo que se probó y no ayuda.** Corregir la deformación de la lente no mejora el encaje de las fotos que no entran: los dientes
no están igual en la foto y en el escaneo, o el escaneo está mal numerado.

## 6 · Qué tiene que cumplirse

Los 120 pacientes de `examen`, una sola vez, desde un commit limpio y con los pesos que dice el programa
(`benchmark_color_real.PESOS_SHA256`).

| | Criterio | De dónde sale |
|---|---|---|
| **C1** | Ninguna foto entera mal puesta. Dientes pintados con píxeles de otro (§4), como mucho 1 de cada 200 | Lo pidió quien encargó el trabajo. Un color en el diente de al lado es peor que ninguno |
| **C2** | Ninguna foto en espejo, del revés o de otra persona da color: ni con las dos arcadas ni con una sola | Igual |
| **C3** | Dan color al menos 8 de cada 10 fotos, y como mucho 1 de cada 10 pacientes se queda sin ninguna | Se pidieron 6 de cada 10, y en el diseño sobran. Antes eran 1 de cada 9 fotos, y 1 de cada 2 pacientes sin ninguna |
| **C4** | El borde de la mitad de los dientes no se aparta más de 0,15 mm del que dibujó el ortodoncista, y el de 99 de cada 100, no más de 0,60 | Lo del diseño, con algo de margen: los contornos los dibuja una persona |
| **C5** | En 8 de cada 10 comparaciones lo pintado se parece más a la foto que tres tonos por diente, y el error de color baja al menos un 10 % | Lo del diseño, con algo de margen |

**Los fallos se miran uno a uno**, con las fotos y el escaneo delante, y se dice qué ha pasado. Mirarlos no cambia la cuenta. De
los dientes, el peor también se dirá, pero uno solo entre miles no decide: por eso C4 mira 99 de cada 100.

**A nadie se le quita por lo que salga.** Un escaneo mal numerado, unas fotos de otro día o una boca que ha cambiado cuentan en
contra en C3.

**Qué se espera.** Que se cumplan los cinco, con cifras como las del diseño. El que más puede fallar es C2: basta con que se
cuele una de unas 5.400 lecturas. Por lo cerca que se han quedado las peores del diseño, pasaría más o menos una de cada doce veces.

| Si… | Se dirá |
|---|---|
| se cumplen los cinco | Con fotos de este conjunto, lo que se pinta es del diente que toca y se parece a la foto. Con las cifras |
| falla C1 | Cuántos colores acaban en otro diente, y el programa no pinta con las fotos mientras no se sepa por qué |
| falla C2 | Qué fotos se cuelan. Lo mismo: no se pinta con ellas |
| falla C3 | Sirve para menos fotos de las pedidas. Cuántas |
| falla C4 | Los bordes no caen como en el diseño. Cuánto |
| falla C5 | Llegan los píxeles, pero no se nota frente a tres tonos |

## 7 · Lo que no se podrá afirmar

- **Que valga para otras fotos.** Son de un solo conjunto, todas hechas con las mismas cinco vistas.
- **Que el color sea el del diente.** Es el de la foto, con la luz igualada entre fotos y sin referencia de blanco.
- **Que la respuesta esté siempre bien.** La dio una sola persona, y en parte corrigiendo a un modelo.
- **Que a un dentista le sirva.** Nadie lo ha mirado.

## 8 · Lo que se propone

Nada de esto está hecho.

- **Que la foto compruebe el número del diente.** El color de un diente se guarda en el caso solo si su número está comprobado, y
  hoy eso lo hace la lista de dientes que da una persona. En el diseño, el escaneo acierta el número de 96,8 de cada 100
  dientes. Cuando la foto lee el mismo, aciertan en 99,1. Ayuda, pero no basta: en 23 de 97 pacientes
  se equivocan los dos igual en algún diente, casi siempre donde falta otro.
- **Que la lista de dientes salga de las fotos.** Los dientes que la red ve en dos fotos o más son los mismos que vio el
  ortodoncista en 96 de los 192 pacientes del diseño. De 5.145 le faltan 137, y pone 96 de más. No basta sola, pero puede
  proponer la lista para que una persona la repase.
- **Que una foto en espejo se voltee sola.** El programa ya sabe que lo está. Hoy la rechaza y lo dice.

## 9 · Cómo se repite

Hacen falta Bite2Text y IOP-Compass, que se piden a sus autores, y los pesos de la red, que se entrenan en algo más de una hora
con una RTX 5070:

```bash
~/.venvs/dental-gpu/bin/python scripts/entrena_dientes_foto.py prepara
~/.venvs/dental-gpu/bin/python scripts/entrena_dientes_foto.py entrena --reanuda
~/.venvs/dental-gpu/bin/python scripts/benchmark_color_real.py lee examen
uv run python scripts/benchmark_color_real.py mide examen --procesos 2
uv run python scripts/benchmark_color_real.py resume examen
```

Leer las fotos son unos minutos de tarjeta. Medir, entre una y tres horas de procesador, según lo ocupado que esté. Se salta lo
que ya está hecho: si se corta, se vuelve a lanzar igual. Sin tarjeta la red también lee, más despacio, y dibuja casi lo mismo,
pero no idéntico.
