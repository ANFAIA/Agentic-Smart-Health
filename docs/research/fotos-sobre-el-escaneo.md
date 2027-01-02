# Las fotos del paciente, sobre los dientes de su escaneo

> **En una frase:** cada foto se coloca sobre el escaneo por la forma de los dientes, y el modelo lleva sus píxeles en vez
> de tres tonos por diente. Casi siempre acierta, pero no siempre, y por eso viene apagado.
>
> **Estado (2027-01-02):** medido una sola vez con 120 pacientes (§7). Cumple tres de los cinco criterios. Da color al 90 % de las
> fotos, pero dos de 539 acaban en dientes que no son, y se pedía ninguna. Solo se enciende con `--red-fotos`.
>
> **Qué es esto y qué no.** Se mide si cada color cae en su diente y si lo pintado se parece a la foto. No sirve para decidir
> un tono en la clínica: ninguna foto trae con qué comparar la luz. No es ninguna validación clínica.

## 1 · Qué cambia

Hasta ahora ([nota](color-de-las-fotos.md)), con fotos de pacientes:

- **Casi ninguna servía.** Daban color 94 de 830, y 81 de 153 bocas se quedaban sin ninguno. De las caras de masticar y de la
  arcada de abajo, nada.
- **Lo que llegaba al modelo no era la foto**, sino un tono por cada tercio del diente. Ni manchas, ni empastes, ni encía.

Con `--red-fotos`, el programa busca desde dónde se hizo cada foto. Cada punto del escaneo lleva el color del píxel que se ve desde él.

![La arcada de arriba del paciente de ejemplo, con tres tonos por diente y con los píxeles de sus fotos](../assets/fotos-sobre-el-escaneo.jpg)

*El [paciente de ejemplo](paciente-de-ejemplo.md), que no existe, en el visor. Sus coronas salen de
[Poseidon3D](dataset-poseidon3d.md) (CC BY 4.0) y sus fotos son dibujos hechos por ordenador. La de la cara de masticar estaba en
espejo: el programa lo dice y no la usa, y aquí se volteó a mano. Los cercos de los dientes de delante son de los brillos de la
foto: el brillo no se coge, pero su borde sí se nota.*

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

**El mismo diente con otro número.** El escaneo y el ortodoncista no siempre llaman igual a un diente: donde falta una muela,
uno dice 16 y el otro 17. Si la foto está bien puesta y el contorno de la muela del escaneo cae sobre el de la suya, a menos de
0,5 mm, son la misma muela y el color está en su sitio. No cuenta como color en otro diente, pero se dice cuántos hay. Tampoco
se equivoca siempre el escaneo: a 39 de los 75 del diseño el mismo ortodoncista les da, en otra foto del paciente, el
número del escaneo.

**De quién es cada diente.** Cada uno de los que marcó el ortodoncista es de uno solo del escaneo: del que lleva su número, si
está. Si otro cae también en él, cuenta como mal.

**Las que no deben dar color.** Cada foto se lee además en espejo, del revés y con el escaneo de otro paciente. Y todo ello
tres veces: con las dos arcadas y con una sola, que es lo normal en un caso. Se dice cuántas son de cada clase. Darle la vuelta a
una foto que ya vale no es ninguna prueba, porque para valer tiene que encajar mejor que en espejo: también se dice cuántas son.

**Si cae en su sitio.** Lo que se aparta el borde del diente del escaneo del que dibujó el ortodoncista. Dentro va también lo
que se equivoca él.

**Cuando quien se equivoca es la respuesta.** Los autores voltearon las fotos que creyeron en espejo. Pudieron voltear alguna
que estaba bien, o dejar en espejo alguna que lo estaba: en las dos, los números del ortodoncista son los del otro lado. Lo
decide una regla: con los contornos del ortodoncista, la foto encaja en el escaneo por el otro lado, y como la dejaron ellos
encaja al menos una vez y media peor. Se mira en las que voltearon y en las que el programa da por buenas al voltearlas. En el
diseño voltearon 14, y tres estaban bien. En 13 no hay duda: una de las dos maneras encaja entre 1,8 y 3,0 veces mejor que la
otra. En la que falta no encaja ninguna. Al revés, entre las medidas no hay ninguna que dejaran en espejo y que el programa dé por
buena al voltearla. De las que tienen los números del otro lado no se cuenta en qué diente cae cada color. Se dirá cuáles son y
qué sale si se cuentan.

**Si se parece a la foto.** Se pinta la arcada con todas las fotos menos una, y se mira desde la cámara de la que falta. Se
compara con esa foto, píxel a píxel, y se hace lo mismo con tres tonos por diente sacados de las mismas fotos, que es lo que
salía antes. A los dos se les da la misma luz que a la foto, suave, para que no gane el que mejor la imite. Cuenta solo lo que
lleva su propio píxel, que en el diseño es el 49 % de lo que se ve de los dientes: lo demás va relleno y no dice ser su
color. Al lado se da la misma cuenta con todo lo que se ve, que no decide.

**Si algo falla.** Una foto que no se puede leer, o un paciente con el que falla el programa, cuentan como fotos sin color, y se
dice cuáles son y por qué. El ortodoncista marcó cinco fotos por paciente, y alguna no se ha podido casar con ninguna de las que
entregó la clínica: esas no cuentan, y se dice cuántas son. En el diseño, 5 de 960.

## 5 · Lo visto en el diseño

Nada de esto decide: son pacientes con los que se ha elegido todo.

Hay dos columnas porque el programa cambió mientras se medía. La primera son 120 de los 192, con el commit `59115a17`. La segunda,
59 de esos 120, con el de ahora, `441f6e3c`. Cómo se coloca cada foto y cómo se pinta es igual en los dos. Ha cambiado la cuenta:

- Si dos dientes del escaneo caen en el mismo del ortodoncista, ahora es del que lleva su número; antes, del que más encima le
  caía. Es lo único que mueve un criterio: tres dientes más cuentan como mal. En los 120 serían 13, y no 10.
- Se mira también lo que va relleno, y se dice cuántas de las que no deben dar color son de cada clase.
- Las marcas que son del otro lado se buscan en los dos sentidos.
- Un fallo se apunta, y no deja la medida a medias.

| | 120 pacientes, antes | 59 de ellos, ahora |
|---|---:|---:|
| Fotos que dan color | 552 de 599 (92 %) | 267 de 295 (91 %) |
| Pacientes que se quedan sin ninguna | 4 de 120 | 3 de 59 |
| Fotos enteras mal puestas | 0 de 549 | 0 de 264 |
| Dientes pintados con píxeles de otro | 10 de 8.509 | 9 de 4.142 |
| Dientes bien puestos, pero con otro número en el escaneo | 75 de 8.509 | 35 de 4.142 |
| Lecturas con color de las que no deben darlo | 0 de 5.391 | 0 de 2.652 |
| · en espejo, sin contar las que no podían (1.352 y 654) | 0 de 445 | 0 de 231 |
| · del revés | 0 de 1.797 | 0 de 885 |
| · de otra persona | 0 de 1.797 | 0 de 882 |
| Lo que se aparta el borde de un diente, en mm: la mitad, 99 de cada 100 y el peor | 0,105 · 0,435 · 4,619 | 0,104 · 0,411 · 1,938 |
| Comparaciones en que se parece más a la foto que tres tonos | 723 de 852 (85 %) | 349 de 412 (85 %) |
| Error de color, frente al de tres tonos | 0,84 veces | 0,85 veces |
| Lo mismo contando lo relleno, que no decide: comparaciones | no se miró | 296 de 412 (72 %) |
| Lo mismo contando lo relleno, que no decide: error | no se miró | 0,93 veces |
| Superficie de los dientes con su propio píxel (mediana) | 58 % | 59 % |

Lo que sigue es de los 120, salvo donde se dice otra cosa.

**De los 10 dientes que cuentan como mal**, 7 caen donde el ortodoncista no marcó ninguno, y casi todos apenas asoman en la foto.
El borde que más se aparta, a 4,6 mm, es de otro que apenas asoma: el 94 % de sus píxeles son suyos.

**Lo relleno no gana.** En los 59, al quitar una foto, las otras cuatro cubren con su píxel el 49 % de lo que se ve en ella.
Contándolo todo, C5 (§6) no se cumpliría: los píxeles ganan donde los hay, y lo relleno queda más o menos como los tres tonos.

**La red**, en las fotos de los 192, dibuja casi todos los dientes: su acierto (F1) es de 0,98. Si además tiene que poner el
número del ortodoncista, de 0,94. Donde más se equivoca de número es de frente y de lado, 0,92 y 0,93; en la cara de masticar,
0,97.

**Por vistas.** De frente dan color 112 de 120; de lado, 225 de 240; las caras de masticar, 215 de 239.

**Con una sola arcada**, 406 de 477 fotos con la de arriba y 390 de 476 con la de abajo.

**Lo que no entra.** De 47 fotos, 8 las entregó la clínica en espejo, y el programa lo dice. Otras 5 son de otra persona: los
autores se las pusieron a quien no era. En las demás casi siempre es por el escaneo: dientes que el modelo numeró o recortó mal,
o que no estaban igual el día del escaneo y el de la foto.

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
| **C5** | En 8 de cada 10 comparaciones lo pintado se parece más a la foto que tres tonos por diente, y el error de color baja al menos un 10 %. Solo con lo que lleva su propio píxel (§4) | Lo del diseño, con algo de margen |

**Los fallos se miran uno a uno**, con las fotos y el escaneo delante, y se dice qué ha pasado. Mirarlos no cambia la cuenta. De
los dientes, el peor también se dirá, pero uno solo entre miles no decide: por eso C4 mira 99 de cada 100.

**A nadie se le quita por lo que salga.** Un escaneo mal numerado, unas fotos de otro día o una boca que ha cambiado cuentan en
contra en C3.

**Qué se espera.** Que se cumplan los cinco, con cifras como las del diseño. El que más puede fallar es C2: basta con que se
cuele una de las unas 4.000 lecturas que podrían. Por lo cerca que se han quedado las peores del diseño, pasaría más o menos una
de cada doce veces.

| Si… | Se dirá |
|---|---|
| se cumplen los cinco | Con fotos de este conjunto, lo que se pinta es del diente que toca y se parece a la foto. Con las cifras |
| falla C1 | Cuántos colores acaban en otro diente, y el programa no pinta con las fotos mientras no se sepa por qué |
| falla C2 | Qué fotos se cuelan. Lo mismo: no se pinta con ellas |
| falla C3 | Sirve para menos fotos de las pedidas. Cuántas |
| falla C4 | Los bordes no caen como en el diseño. Cuánto |
| falla C5 | Llegan los píxeles, pero no se nota frente a tres tonos |

## 7 · Resultado

Una sola vez, desde `78ddaf75`, con los 120 pacientes de `examen` y 599 fotos.

| | Se pedía | Ha salido | ¿Cumple? |
|---|---|---:|---|
| **C1** | ninguna foto entera mal puesta | 2 de 539 | **No** |
| | dientes con píxeles de otro: como mucho 1 de cada 200 | 47 de 7.678 (1 de cada 163) | **No** |
| **C2** | ninguna foto en espejo, del revés o de otra persona da color | 2 de 5.391 | **No** |
| **C3** | dan color 8 de cada 10 fotos | 539 de 599 (90 %) | Sí |
| | como mucho 1 de cada 10 pacientes, sin ninguna | 1 de 120 | Sí |
| **C4** | el borde de la mitad de los dientes, a 0,15 mm o menos | 0,105 mm | Sí |
| | el de 99 de cada 100, a 0,60 mm o menos | 0,430 mm | Sí |
| **C5** | mejor que tres tonos en 8 de cada 10 comparaciones | 683 de 808 (85 %) | Sí |
| | error de color, 0,90 veces el de tres tonos o menos | 0,82 veces | Sí |

**Qué se hace.** Lo que estaba escrito en §6: el programa no pinta con las fotos mientras esto no se arregle. Sin `--red-fotos`, cada
diente lleva un tono por tercio, como antes. Con ella, la compuerta pide que alguien mire que cada foto esté en su sitio.

**Las dos fotos mal puestas**, miradas después:

- **La de abajo de F5496.** La clínica la entregó en espejo, según los autores del conjunto, y el programa la dio por buena como
  venía. La arcada es casi igual por los dos lados: encaja con 0,061 tal como vino y con 0,085 volteada. Es también la de los dos
  fallos de C2, con las dos arcadas y con una sola. No sabemos si se equivoca el programa o quien la volteó: cuenta en contra.
- **La de arriba de F4915.** La foto cae sobre los dientes que tocan, y lo que no cuadra es el número. Faltan dientes, el modelo
  numeró el escaneo de una manera y el ortodoncista de otra, y donde el ortodoncista ve el 22 y el 23 el escaneo trae un solo diente.

**De los 47 dientes**, 12 son de esas dos fotos. Los otros 35 están repartidos en 28 fotos, y en 21 el ortodoncista no marcó ningún
diente donde se pintó.

**Lo demás:**

- Por vistas: de frente dan color 109 de 120; de lado, 225 de 240; las caras de masticar, 205 de 239.
- Con una sola arcada, 384 de 478 fotos con la de arriba y 344 de 477 con la de abajo.
- Otras 13 fotos venían en espejo y el programa lo dice. Ninguna foto del revés o de otra persona da color, en 1.797 intentos cada una.
- Contando todas las marcas como vienen, sin la regla de las volteadas por error (§4), C2 serían 7.

Para volver a medirlo queda sin abrir la parte `reserva`.

## 8 · Lo que no se puede afirmar

- **Que valga para otras fotos.** Son de un solo conjunto, todas hechas con las mismas cinco vistas.
- **Que el color sea el del diente.** Es el de la foto, con la luz igualada entre fotos y sin referencia de blanco.
- **Que la respuesta esté siempre bien.** La dio una sola persona, y en parte corrigiendo a un modelo.
- **Que a un dentista le sirva.** Nadie lo ha mirado.

## 9 · Lo que se propone

Nada de esto está hecho.

- **Que la foto compruebe el número del diente.** El color de un diente se guarda en el caso solo si su número está comprobado, y
  hoy eso lo hace la lista de dientes que da una persona. En el diseño, el escaneo lleva el número que da el ortodoncista en
  96,6 de cada 100 dientes. Cuando la foto lee el mismo, son 99,0. Ayuda, pero no basta: en 11 de 120 pacientes hay
  algún diente que los dos numeran igual y el ortodoncista de otra manera en todas sus fotos, a menudo donde falta otro.
- **Que la lista de dientes salga de las fotos.** Los dientes que la red ve en dos fotos o más son los mismos que vio el
  ortodoncista en 96 de los 192 pacientes del diseño. De 5.145 le faltan 137, y pone 96 de más. No basta sola, pero puede
  proponer la lista para que una persona la repase.
- **Que una arcada casi simétrica no dé color.** Es lo que falló en F5496: si volteada encaja casi igual, no se sabe de qué lado es cada
  diente. El programa ya lo mira, pero ahí no saltó.
- **Que una foto en espejo se voltee sola.** El programa ya sabe que lo está. Hoy la rechaza y lo dice.

## 10 · Cómo se repite

Hacen falta Bite2Text y IOP-Compass, que se piden a sus autores, y los pesos de la red, que se entrenan en algo más de una hora
con una RTX 5070:

```bash
~/.venvs/dental-gpu/bin/python scripts/entrena_dientes_foto.py prepara
~/.venvs/dental-gpu/bin/python scripts/entrena_dientes_foto.py entrena --reanuda
~/.venvs/dental-gpu/bin/python scripts/benchmark_color_real.py lee examen
uv run python scripts/benchmark_color_real.py mide examen --procesos 4
uv run python scripts/benchmark_color_real.py resume examen
```

Leer las fotos son unos minutos de tarjeta. Medir, entre una y tres horas de procesador, según lo ocupado que esté. Se salta lo
que ya está hecho: si se corta, se vuelve a lanzar igual. Sin tarjeta la red también lee, más despacio, y dibuja casi lo mismo,
pero no idéntico.
