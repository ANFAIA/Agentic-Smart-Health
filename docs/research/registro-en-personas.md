# ¿Cuánto se equivoca el registro en personas?

> **En una frase:** sigue sin saberse, pero en 100 personas se ha mirado si el registro se contradice, y se cumplen dos de los
> cuatro criterios. En las 21 que mordían, las dos arcadas, registradas cada una por su lado, no cuadran por 0,27 mm de
> mediana. En el simulador eran 0,13.
>
> **Estado (2027-01-01):** medido una sola vez (§7). Esas cien personas ya no sirven para medirlo otra vez. [El segundo
> intento](registro-en-personas-2.md), con otras 139 y otra medida, cumple sus cinco criterios.
>
> **Qué es esto y qué no.** Nadie sabe dónde va de verdad cada escaneo en estos CBCT. Lo que se mide no es el
> error: es cuánto se contradicen dos registros hechos por separado. No es ninguna validación clínica.

## 1 · La pregunta

[El registro](registro-por-bordes.md) deja las coronas a 0,14 mm de su sitio, pero en pacientes simulados. Falta
saber si en personas se parece.

## 2 · Con quién

Con un [conjunto público](dataset-cbct-ios-289.md) de personas de 19 a 28 años. De cada una trae un CBCT y los
escaneos de arriba y de abajo, colocados como muerden. No dice dónde va cada escaneo en el CBCT.

Antes de abrir nada se sortearon 12 personas para diseñar, 100 para medir y 139 de reserva
([el sorteo](registro-en-personas-sorteo.json)). Quedaron fuera los casos repetidos o con el escaneo de otro, que se
ven en el índice. La 265 ya se había abierto, y por eso está en las 12.

Los dientes de los escaneos los numera el [modelo abierto](modelo-fdi-abierto.md), que no es el que el programa usa
por defecto.

## 3 · Cómo se mide sin saber la respuesta

**Con la mordida.** Cada arcada se registra por su lado, con el programa tal como está. El escáner sabe cómo muerden
las dos. Si los dos registros aciertan, en el CBCT tienen que morder igual. Lo que no cuadre es `D`: la distancia entre
dónde deja un punto de las coronas el registro de arriba y dónde deja ese mismo punto el de abajo. De cada persona se
da la mediana.

| `D`… | |
|---|---|
| **ve** | que una arcada se vaya a cualquier lado. También que las dos se hundan hacia su raíz, que es lo que hacían los registros de antes: una sube y la otra baja |
| **no ve** | un error igual en las dos |
| **suma de más** | lo que haya cambiado la mordida entre una prueba y la otra |

Solo sirve si en el CBCT la persona mordía. Es corriente hacerlo con una pieza entre los dientes, y entonces `D` mide
esa separación.

**Con el escaneo de otra persona.** A cada CBCT se le da también el de la siguiente del sorteo. El programa tendría que
rechazarlo: confianza cero, y decir por qué.

## 4 · ¿Sirve `D`?

En el simulador se sabe el error de verdad, y cada paciente tiene sus dos arcadas. Con el registro de ahora y con los que
fallaban:

| Registro | Error mediano (mm) | `D` mediana (mm) |
|---|---|---|
| El de ahora, en 24 pacientes | 0,11 y 0,14 | 0,13 y 0,14 |
| … con huecos en la serie | 0,12 y 0,15 | 0,11 y 0,16 |
| El anatómico, que se quitó | 0,95 | 1,83 |
| … con huecos | 1,06 | 2,07 |
| El de antes, en 24 pacientes | 17,8 y 14,7 | 27,6 y 28,3 |
| … con huecos | 3,3 y 2,2 | 4,6 y 3,6 |

Son dos cifras donde hay dos grupos de doce pacientes.

- **Ve los fallos.** Las 66 veces que algún punto de las coronas está a más de 1,5 mm de su sitio, `D` también pasa de
  1,5 mm en alguno.
- **No da por bueno lo que está mal.** En las 47 veces que `D` no pasa de 0,30 mm, el error no pasa de 0,23.
- **De una persona sola dice poco:** dos errores pequeños se suman o se compensan. Lo que vale es la mediana de un grupo.

## 5 · Lo visto en las doce de diseño

Nada de esto decide. Son las personas con las que se ha preparado la medida. Las cifras de los registros son las de la
última pasada, con el código de `3558f5cb80`.

**Mordía una de cada cuatro.** A las demás se les ven los dientes separados, hasta seis milímetros. Quién mordía lo dice un
programa que solo mira el CBCT. Busca la superficie que pasa entre las dos arcadas y mide el hueco entre las muelas. Mordía
si, en los dos lados, el 5 % que más cerca está no se separa más de 0,25 mm.

Para saber qué ve, se hicieron CBCT de mentira con las coronas de los doce, mordiendo como en el escáner, y se abrieron a
propósito:

| Abierta a propósito | 0 | 0,25 mm | 0,5 | 0,75 | 1 |
|---|---|---|---|---|---|
| Dice que mordía | 12 de 12 | 10 | 3 | 0 | 0 |

Así que se puede colar alguien con la boca abierta hasta medio milímetro, y eso suma en `D`. Claude había mirado antes unos
cortes a ojo y vio cuatro cerradas. El programa da tres. En la que no, `D` es de 0,78 mm, casi todo en vertical: estaba
abierta tres cuartos de milímetro, y a ojo no se notaba.

**El milímetro no es el mismo en las dos pruebas.** El CBCT mide un 2,76 % más que el escaneo, y lo mismo en las 24 arcadas
(desviación, 0,25). En el simulador, donde tendría que salir cero, esa medida da +0,08 con la misma desviación. Así que es
del conjunto, y no de cada boca. No se sabe cuál de las dos pruebas lo lleva mal.

Un registro que no deforma no puede arreglar eso: los segundos molares quedan a un milímetro de su sitio. Y `D` casi no lo
ve, porque a las dos arcadas les pasa lo mismo. Por eso **el CBCT se corrige, con una sola cifra para todos: 1,0275**. Se
ha elegido con estas doce, en una pasada anterior, y no se toca más. Al lado se dará todo sin corregir.

| | Con la escala corregida | Sin corregir |
|---|---|---|
| `D` en las tres que mordían (mm) | 0,15, 0,15 y 0,16 | 0,22, 0,29 y 0,26 |
| Lo que se iría cada diente si se le soltara, de mediana (mm) | 0,21 | 0,53 |
| Escaneos suyos que el programa acepta | 24 de 24 | 23 de 24 |
| … de los que pide que los mire alguien, porque se fía poco | 0 | 20 |
| Escaneos de otra persona que rechaza | 24 de 24 | |

El programa rechaza un escaneo si un tercio de los dientes no encajan, o si en otro sitio encajaría casi igual. En los de
otra persona no encajan entre el 43 % y el 86 %. En los suyos, con la escala corregida, el 7 % como mucho.

**`D` ve lo que se cambia a propósito.** En las tres que mordían se movió el escaneo de abajo un cuarto de milímetro, medio y
uno, en los seis sentidos, y se registró otra vez. Las 54 veces, `D` cambió justo lo que se había movido.

**El CBCT no está en el espejo.** Dado la vuelta a propósito, los 24 escaneos encajan peor. Pero el programa, él solo, no lo
habría notado en 16.

**Un límite del programa.** El recorte que busca los dientes no funciona en estos CBCT, porque su hueso es tan claro como el
esmalte de otros. El registro trabaja entonces con la cabeza entera y a medio milímetro, en vez de a un cuarto. Se deja así.
Mirado aparte en las tres que mordían, con la resolución entera `D` cambia 0,04 mm como mucho.

## 6 · Qué se mide y cómo se leerá

*Escrito antes de ver ningún resultado. No se ha tocado después.*

Las 100 personas de `examen`, una sola vez, desde un commit limpio. Los límites salen del simulador y de diseño.

| | Criterio | De dónde sale |
|---|---|---|
| **P1** | En quien mordía, la mediana de `D` no pasa de **0,30 mm** | Con esa `D`, en el simulador el error no pasa de 0,23 |
| **P2** | En 95 de cada 100 de ellos (de 25, en todos menos uno), `D` no pasa de **1,5 mm** <!--const:EPSILON_IOS_CBCT_MM--> en ningún punto | Es el límite con el que se juzgó en el simulador, y allí `D` vio las 66 veces que se pasaba |
| **P3** | El programa acepta 95 de cada 100 escaneos suyos | En el simulador y en diseño, todos: 48 de 48 |
| **P4** | Y rechaza 95 de cada 100 de otra persona | También 48 de 48 |

**A quién se mira.** En P1 y P2, a quien mordía en el CBCT, trae los dos escaneos en mordida y tiene los dos registros
aceptados. En P3 y P4, a los cien.

**A nadie se le quita por lo que salga:**

- Si el programa rechaza el escaneo de alguien, su `D` no cuenta, pero cuenta en contra en P3 y se dice quién es.
- Puede haber parejas mal hechas, con un escaneo que no es de ese CBCT. Desde fuera no se distinguen de un fallo nuestro,
  así que cuentan como fallo.
- Un fichero que no se puede leer, un escaneo que no se puede numerar o un registro que se rompe también cuentan en contra.
- Con menos de diez personas que mordieran, P1 y P2 no se juzgan.

**La 244 cuenta como fallo.** Decidido el 1 de enero de 2027 a las 19:10, con el examen recién lanzado y ningún resultado. Trae
sus dos escaneos en PLY, y el programa solo abre STL y OBJ. Se vio por el nombre de los ficheros, antes de empezar. Con esa
persona el programa no daría nada, así que es un fallo donde entren sus escaneos: los dos suyos, en P3, y los dos que se le dan a
la anterior del sorteo, la 150, en P4. Su `D` no cuenta. Al lado, sin decidir nada, irá la cuenta con sus mallas pasadas a STL,
con los mismos vértices y caras.

**Cuántas hacen falta.** Si mordía una de cada cuatro, saldrán unas 25, y con eso la mediana se sabe a ±0,05 mm. Las cien
hacen falta para P3 y P4: si en 200 escaneos no falla ninguno, la tasa de fallo está por debajo del 2 %.

**Qué se espera.** Si el error fuera el del simulador y la mordida no cambiara, la mediana de `D` en 25 personas saldría entre
0,07 y 0,19 mm. Espero algo más, entre 0,13 y 0,20, porque alguna boca estará un poco abierta. Y que se cumplan los cuatro.

| Si… | Se dirá |
|---|---|
| se cumplen P1 y P2, y la mediana cae entre 0,07 y 0,19 mm | En personas que mordían, los dos registros se contradicen lo mismo que en el simulador, donde el error es de 0,14 mm. Con las cifras, y que no es el error. |
| se cumplen, y la mediana queda por encima | Se contradicen algo más que en el simulador, y no se sabe si es por el registro o por la mordida. |
| falla P1 | En personas no va como en el simulador, o la mordida cambia más de lo pensado. El 0,14 es del simulador y de nada más. |
| falla P2 | A veces se va y no avisa, o mordían de otra manera. Cuántas y cuánto. |
| falla P3 | Rechaza escaneos buenos, o hay parejas mal hechas. No se sabe cuál. |
| falla P4 | El aviso de que el escaneo es de otra persona no vale tanto como en el simulador. |

**Al lado, sin que decida nada:** `D` sin corregir la escala; cuánto es en horizontal, donde la boca abierta casi no cuenta, y
cuánto en vertical; si la escala de los cien es la de los doce; de cuántos escaneos aceptados pide el programa que los mire
alguien, y en cuántas personas lo que declara cubre `D`.

**Añadido con los criterios ya fijados, antes de ver nada del examen: el hueco entre las muelas.** `D` no sirve con la boca
abierta, y lo está en tres de cada cuatro. Pero ese hueco se ve en el CBCT, y tiene que ser el que dejan los dos escaneos, cada
uno donde lo pone su registro. Se hace con ellos un CBCT de mentira y se mide con la misma regla. Si las dos arcadas se
hundieran hacia su raíz, saldría de más. En diseño hay 15 lados donde se ve bien, de 1,1 a 6,4 mm: entre los escaneos sale
0,19 mm menos, de mediana, y solo uno se aparta más de medio milímetro. No tiene criterio, así que no decide nada.

Un fallo de la máquina no cuenta: se sigue donde se quedó, y se dice. Si se cumple cada criterio lo dice el programa
(`registro_en_personas.py resume`), no una cuenta a mano.

## 7 · Lo que ha salido

Una sola ejecución, el 1 de enero de 2027, de 19:07 a 22:19, desde `de6297f16b` y con el árbol limpio. No se paró ni se
repitió nada. Según la regla, de las cien personas mordían 22, 69 tenían la boca abierta y de 9 no se sabe. De las 22, una no
cuenta en `D`: el programa rechaza sus escaneos.

| | Criterio | Ha salido | ¿Se cumple? |
|---|---|---|---|
| **P1** | En quien mordía, `D` mediana de 0,30 mm como mucho | **0,27 mm**, en 21 personas (al 95 %, entre 0,25 y 0,52) | sí |
| **P2** | En 95 de cada 100, ningún punto a más de 1,5 mm | **18 de 21**. Hacían falta 20 | **no** |
| **P3** | Acepta 95 de cada 100 escaneos suyos | **188 de 200**. Hacían falta 190 | **no** |
| **P4** | Rechaza 95 de cada 100 de otra persona | **196 de 200** | sí |

Con los escaneos de la 244 pasados a STL, la cuenta que no decide, P3 se cumpliría justo, con 190, y P4 daría 198.

**P1 se cumple por poco.** Once personas se contradicen entre 0,06 y 0,27 mm, lo mismo que en el simulador. Las otras diez,
entre 0,44 y 8,46. Con una más en ese segundo grupo, no se habría cumplido.

![Lo que no cuadran las dos arcadas, el hueco entre las muelas y los dientes que no encajan](registro-en-personas.png)

*(a) Un punto por persona: lleno, su `D`; hueco, su peor punto, que no podía pasar de la raya (1,5 mm). (b) Un punto por cada lado
de la boca. En los que están arriba y pegados al eje, la regla no vio el hueco en el CBCT. (c) Los escaneos que el programa abre,
198 suyos y 198 de otra persona. Si no encaja un tercio de los dientes, la raya, los rechaza.*

Lo que quedó escrito que se diría (§6):

- Por P2, **a veces se va y no avisa, o mordían de otra manera**. Son 3 de 21, con el peor punto a 1,51, 1,68 y 10,72 mm.
- Por P3, **rechaza escaneos buenos, o hay parejas mal hechas**. No se sabe cuál.

La mediana queda por encima de lo que daría el simulador, de 0,07 a 0,19 mm: **se contradicen algo más**, y no se sabe si es por
el registro o por la mordida. Se esperaba entre 0,13 y 0,20 y que se cumplieran los cuatro. No ha sido así.

**Al lado, sin que decida nada:**

| | Con la escala corregida | Sin corregir |
|---|---|---|
| `D`, mediana de las 21 (mm) | 0,27 | 0,58 |
| … su peor punto | 0,41 | 0,85 |
| … solo en horizontal | 0,25 | 0,40 |
| … en vertical | +0,07 | +0,27 |
| Escaneos suyos que acepta, de 200 | 188 | 182 |
| … de los que pide que los mire alguien | 1 | 145 |

- **La escala es la misma que en las doce:** el CBCT mide un 2,83 % más que el escaneo. Con ellas salía un 2,76.
- **El error que declara el programa se queda corto:** cubre `D` en 13 de las 21.
- **El hueco entre las muelas cuadra, también con la boca abierta.** Hay 127 lados donde se ve bien en el CBCT, de 0,9 a 6 mm.
  Entre los escaneos colocados sale 0,21 mm menos, de mediana, y 116 no se apartan más de medio milímetro. Si se hundieran
  hacia la raíz, saldría de más.

## 8 · Mirado después

Todo esto se ha mirado sabiendo ya el resultado, así que no decide nada. Las imágenes las ha mirado Claude, y ningún dentista.

**Las tres que se pasan de 1,5 mm.** En la 206 falló la regla de quién mordía, y no el registro: tenía la boca abierta unos siete
milímetros, con una pieza entre los dientes, y la dio por cerrada. Sin ella serían 18 de 20, y tampoco llegaría. La 143 y la 269 sí
mordían, pero parece que no como en el escáner.

**En quien se contradice más, parece que es la mordida.** Son nueve, con una `D` de 0,44 a 1,12 mm. Si uno de los dos registros se
hubiera ido, su arcada se vería igual de bien en el CBCT, o mejor, donde la pone la otra. No pasa en ninguna: puestas ahí, el borde
de los dientes se marca entre un 23 y un 80 % menos, y en las dos arcadas. En las once que se contradicen poco, un 12 % menos como
mucho. O mordieron de otra manera, o el escáner guardó mal cómo mordían.

**Los doce escaneos suyos que no acepta:**

| Cuántos | Qué les pasa | ¿De quién es el fallo? |
|---|---|---|
| 2, de la 244 | Vienen en PLY, y el programa no los abre | Nuestro |
| 2, de la 024 | Lleva un protector de plomo en el cuello, y el recorte que busca los dientes se va a él. Al menos otras diez lo llevan, y no les pasa | Nuestro. Borrado el plomo a mano, los dos encajan |
| 4, de la 083 y la 088 | El CBCT está cortado. En uno solo asoman las coronas de arriba, y en el otro no hay dientes | Del fichero: ahí rechazarlos es lo que toca |
| 4, de la 049 y la 196 | Los dientes del escaneo no están colocados como en el CBCT | No se sabe: pueden ser de otra boca, o de la misma en otra época |

**Los dos de otra persona que acepta** encajan en 10 de 14 dientes. En los dos se fía poco, 0,55 y 0,62, y pide que los mire
alguien. Ninguno de los 198 que abrió pasa sin aviso.

**Diente a diente, encajan algo peor que en el simulador.** Si se suelta cada uno, se va 0,22 mm de mediana. En el simulador, 0,1.
Esto no depende de la mordida. Casi todo era un fallo nuestro, y está arreglado (abajo).

**Registrados otra vez, el 2 de enero, con el vóxel exacto.** El programa redondeaba su tamaño a la centésima. Aquí es de 0,249 mm,
pasaba por 0,25, y la imagen quedaba corrida hasta medio vóxel. En las 112 personas abiertas:

| | Como se midió | Con el vóxel exacto |
|---|---|---|
| Lo que se iría cada diente si se le soltara, de mediana (mm) | 0,22 | **0,12** |
| Escaneos suyos que acepta, con la escala corregida, de 224 | 214 | 216 |
| … con el CBCT como viene | 207 | 165 |
| De otra persona que rechaza | 222 de 224 | 223 de 224 |

- **Las poses se mueven poco:** 0,06 mm de mediana, y 0,19 el punto que más.
- **Con el CBCT como viene rechaza más, y es por el tamaño.** El redondeo tapaba parte de ese 2,8 %. De los 59 que rechaza, 51 son
  por eso, y lo dice: con el escaneo más grande, los dientes sí encajan. Antes eran 7 de 17, y no lo decía. En los que acepta avisa
  de que las dos pruebas no miden lo mismo y de dónde deja eso el último molar: a 0,95 mm de su sitio, de mediana.
- **Con la escala corregida no rechaza ninguno que antes aceptara.** Los dos de más son los de la 024, que ya encajan.
- **La 083 enseñó otro fallo.** Su CBCT está cortado y solo asoman cinco dientes, pero uno de sus escaneos llegaba a 0,7 de
  confianza. Ahora se rechaza si dentro del CBCT cae menos de un 20 % de las coronas.
- **Acepta uno de otra persona**, con confianza de 0,60 y pidiendo que lo mire alguien. No es ninguno de los dos de antes.

Nada de esto cambia lo medido en §7, que se hizo con el programa de entonces.

**[El segundo intento](registro-en-personas-2.md)**, con las 139 de reserva, ya está medido y cumple sus cinco criterios. El 2 de enero se arreglaron también los otros dos
fallos nuestros: el programa abre los PLY y el recorte ya no se va al plomo. Y la regla de quién mordía, que tampoco se va al
plomo y ya no toma por cerrada la boca de la 206. En las 112 dice que mordían 24, que 86 no, y que en la 083 y en la 088, las que
traen el CBCT cortado, no se sabe.

## 9 · Lo que no se puede afirmar

- **Cuál es el error en una persona.** Lo que se vaya igual en las dos arcadas no se ve.
- **Que las nueve se contradigan por la mordida.** Es lo que parece, mirado después.
- **Que en vertical se acierte porque `D` salga cero.** Una boca algo abierta y dos arcadas que se quedan cortas se compensan.
- **Que la escala sea esa también en altura.** Las coronas son bajas y ahí no se ve. Si fuera otra, `D` cambiaría una o dos
  décimas en vertical.
- **Que valga sin corregir la escala.** Sin corregirla, `D` es el doble y el programa pide que se miren ocho de cada diez. No se
  sabe si otros CBCT la necesitan.
- **Que valga para otros.** Son personas de 19 a 28 años de un solo conjunto, todas con el mismo tipo de CBCT y casi todas con la
  serie entera.

## 10 · Cómo se repite

```bash
uv run python scripts/fetch_cbct_ios.py examen
scripts/mide_personas.sh examen
P=data/processed/registro-en-personas/examen
uv run python scripts/registro_en_personas.py resume $P --ilegibles 244
uv run python scripts/registro_en_personas.py huecos $P --ilegibles 244
uv run python scripts/registro_en_personas.py despues $P --ilegibles 244
```

`mide_personas.sh` numera los 200 escaneos y mide. Son tres horas y cuarto, con seis núcleos, sin tarjeta gráfica y con 8 GB de
memoria. Se salta lo que ya está hecho: si se corta, se vuelve a lanzar igual. Antes hay que pasar a STL los dos escaneos de la
244, o no empieza. `resume` da los criterios, `huecos` el hueco entre las muelas, y `despues` lo que se ha mirado del borde y de
cada diente suelto. Las pruebas del §4 y del §5 las repite `comprueba`. Lo del plomo de la 024 se hizo a mano y no está en el
programa.
