# ¿Ponen el escaneo en el mismo sitio dos registros muy distintos?

> **En una frase:** sí. En 139 personas, el registro del programa y un ICP corriente, cada uno con dientes distintos, ponen el
> escaneo en el mismo sitio: los separan 0,07 mm de mediana. Se cumplen los cinco criterios. No es el error, que en personas sigue
> sin saberse.
>
> **Estado (2027-01-02):** medido una sola vez (§7). Esas personas ya no sirven para medirlo otra vez.
>
> **Qué es esto y qué no.** Nadie sabe dónde va de verdad cada escaneo en estos CBCT. Lo que se mide no es el error: es si
> dos registros hechos por separado dicen lo mismo. No es ninguna validación clínica.

## 1 · Por qué otra vez

[La primera](registro-en-personas.md) comparaba las dos arcadas: si los dos registros aciertan, en el CBCT muerden como en
el escáner. Pero eso solo sirve con quien mordía durante el CBCT. De cien personas quedaron 21, y en las que no
cuadraban parecía que era la mordida. De las otras 79 no se supo nada.

Hace falta una medida que no dependa de cómo mordía la persona.

## 2 · Con quién

Con las 139 personas de reserva del mismo [conjunto público](dataset-cbct-ios-289.md), las que quedaron en
[el sorteo](registro-en-personas-sorteo.json). Las 112 ya abiertas son ahora de diseño: con ellas y con el simulador se
ha elegido todo lo que sigue. Los dientes los numera el mismo modelo que la otra vez.

**El programa.** Las cifras de las 112 son del que hay en `develop` al escribir esto, con
[el vóxel exacto y el aviso del tamaño](registro-en-personas.md#8--mirado-después). Después de registrarlas solo se le añadió el
veto de los CBCT con menos de un 20 % de las coronas. De esos 672 registros solo puede tocar a dos, de la 083, y la 083 se ha
registrado otra vez. Además, diez personas registradas de nuevo con el programa ya fusionado dan lo mismo, bit a bit.

Antes de medir entra un arreglo más, el de los CBCT que se acaban a media corona. Solo actúa si queda fuera del CBCT más de un 10 %
de las coronas. En lo demás la pose es la misma, así que las cifras de las 112 valen: ahí solo les pasa a la 083 y la 088.

## 3 · Qué se mide

Cada escaneo se coloca dos veces, y ninguna sabe nada de la otra:

| | El registro del programa | Un ICP corriente |
|---|---|---|
| Qué dientes ve | solo los impares: 1, 3, 5 y 7 | solo los pares: 2, 4, 6 y 8 |
| Qué busca | dónde cae más deprisa el gris al salir de la corona | el punto más cercano de un contorno, sacado a un gris fijo |
| De dónde sale | prueba todos los sitios en el gris emborronado | prueba todos los sitios contra ese contorno |

Lo único que comparten es la imagen, el propio escaneo y sus números, que dicen qué es corona y hacia dónde mira la boca.

**`E`** es la distancia entre dónde deja cada punto de las coronas el uno y dónde lo deja el otro. Se mira en todas las coronas,
también en las que uno de los dos no ha visto. De cada escaneo se da la mediana y el peor punto.

| `E`… | |
|---|---|
| **ve** | que uno de los dos se vaya, y que el resultado dependa del método o de qué dientes se miren |
| **no ve** | un error igual en los dos: que la imagen esté corrida, porque la persona se movió, o que mida mal |
| **no mide** | el registro que se usa, que ve todos los dientes, sino uno con la mitad. Entre los dos hay 0,02 mm |

**El hueco entre las muelas** cubre parte de lo que `E` no ve. Con la boca abierta, el hueco se ve en el CBCT, y tiene que ser el
que dejan los dos escaneos, cada uno donde lo pone el programa. Si las dos arcadas se hundieran hacia su raíz, saldría de
más, aunque los dos métodos estuvieran de acuerdo.

**Lo suyo y lo de otro.** Como la otra vez: a cada CBCT se le dan los escaneos de su persona, que tendría que aceptar, y los de la
siguiente del sorteo, que tendría que rechazar.

### Con qué tamaño

En este conjunto el CBCT mide un 2,8 % más que los escaneos. Se corrige con la misma cifra que la otra vez, 1,0275. **Todos los
criterios se miden y se deciden con el CBCT corregido.** Aceptar lo suyo (C4) se cuenta además tal como viene, al lado y sin que
decida nada.

| CBCT | Para qué | Acepta, en las 112 abiertas |
|---|---|---|
| Corregido | decide C1, C2, C3, C4 y C5 | 216 de 224 |
| Tal como viene | se cuenta al lado | 165 de 224 |

Tal como viene no se le puede pedir que acepte 95 de cada 100. Con ese tamaño los dientes de los lados no encajan, y rechazar el
escaneo diciendo que las dos pruebas no miden lo mismo es lo que tiene que hacer. De los 59 que rechaza, lo dice en 51, y
también lo dice en los 165 que acepta. De la reserva se darán las mismas cuentas.

### Si el CBCT viene cortado

Si el CBCT no trae la arcada, rechazar el escaneo es lo que toca. Y si se acaba por medio de las coronas, es un fallo conocido: el
registro puede irse y [no decirlo](registro-por-bordes.md#4--dónde-se-rompe-y-si-avisa).

- **La regla** mira solo el CBCT, y se aplica antes de registrar nada. Tienen que verse dos arcadas enfrentadas, y desde donde se
  juntan el CBCT tiene que seguir al menos 15 mm hacia arriba y hacia abajo: una corona larga y media boca abierta.
- **A quién aparta:** en las 112, a la 083 y la 088, que son las que se sabía. En las otras 110 sigue 27 mm como poco. En el
  simulador, a los 240 CBCT cortados a propósito por las coronas, y también a dos de los 30 enteros.
- **Cuántas espero en la reserva: ninguna.** El índice del conjunto dice cuánto ocupa cada fichero sin bajarlo. Esos dos CBCT
  ocupan 102 y 31 MB. Los otros 110, de 179 a 193, y los 139 de la reserva, de 179 a 191.
- **Qué se hace si hay alguna:** C1, C2, C3 y C4 se deciden sin ella, y se dice quién es. Al lado va la cuenta con todas. En C5
  cuenta como las demás, porque rechazar lo de otro sigue siendo lo que toca.

**Aparte, lo que dice la pose.** El programa da qué parte de las coronas le queda fuera del CBCT. Se dirá en cuántas personas pasa de
un 10 % y qué salió en cada una. Por eso no se quita a nadie de ninguna cuenta: sale del resultado, y no solo del CBCT. También
espero cero.

## 4 · ¿Sirve `E`?

En el simulador sí se sabe dónde va cada escaneo. Se ha medido lo mismo que en personas en los treinta pacientes de
[las otras notas](registro-por-bordes.md), que ya estaban gastados. Doce de ellos, además, con el CBCT acabado por la mitad de las
coronas de la arcada que se registra, para ver si `E` nota los fallos gordos. Es el programa de antes del arreglo de §2. En
milímetros, la mediana y, entre paréntesis, de dónde a dónde va, solo en los escaneos que el programa acepta:

| CBCT | Acepta | Lo que se equivoca, de mediana | En el peor punto | `E`, en el peor punto |
|---|---|---|---|---|
| Entero | 60 de 60 | 0,13 (0,04–0,28) | 0,34 (0,17–0,68) | 0,17 (0,04–0,95) |
| Hasta media corona, sin las cúspides | 23 de 24 | 0,21 (0,06–0,41) | 0,48 (0,24–1,55) | 0,56 (0,14–64,32) |
| Hasta media corona, sin las raíces | 6 de 24 | 0,13 (0,08–0,24) | 0,35 (0,20–0,83) | 0,14 (0,09–0,19) |

Y contándolos todos, los acepte o no:

- **Si los dos cuadran, el registro está bien.** Con el CBCT entero, `E` no pasa de 0,5 mm en ningún punto en 56 de los 59
  escaneos que tienen `E`. El que más se equivoca de ellos, 0,27 mm de mediana y 0,68 en el peor punto. Con el CBCT cortado
  cuadran 9, y no pasan de 0,41 y 1,09.
- **Si el registro se va, no cuadran.** En 18 escaneos, todos con el CBCT cortado, algún punto queda a más de 1,5 mm de su sitio. `E`
  pasa de 0,5 en 10. En los otros 8 no hay `E`, porque uno de los dos registros no ha podido. Ninguno se cuela.
- **Con el escaneo de otro paciente,** `E` va de 1,5 a 32 mm, y nunca baja de 0,5 en los 59.
- **Que no cuadren no quiere decir que el registro esté mal.** `E` compara dos que solo ven la mitad de los dientes. Puede fallar
  uno y estar bien el que se usa, que los ve todos: pasa en 3 de los enteros y en 9 de los cortados.
- **Por debajo de medio milímetro `E` no dice nada más.** Es menor que el error: 0,07 mm de mediana, y el error, 0,13. Casi todo
  lo que se equivoca el registro le pasa igual al ICP, como lo que se mueve la persona durante la toma.

## 5 · Lo visto en las 112 abiertas

Solo sirven para elegir. Lo que salga aquí no es prueba de nada. Sin la 083 y la 088:

| | |
|---|---|
| Escaneos suyos que acepta el programa | 216 de 220. Los otros cuatro son los de la 049 y la 196, que ya se sabía que no encajan |
| `E`, de mediana | 0,07 mm (intervalo del 95 %, 0,06–0,08). El escaneo que más, 0,36 |
| `E`, en el peor punto | 0,14 mm de mediana. Pasa de 0,5 en 3 de 216: 0,53, 0,76 y 0,80 |
| Hueco entre las muelas | En 147 de 160 lados no se aparta más de 0,5 mm. Entre los escaneos hay 0,20 mm menos, de mediana |
| Escaneos de otra persona que rechaza | 223 de 224 |
| `D`, en los 23 que mordían | 0,24 mm de mediana, y 22 sin ningún punto a más de 1,5 |

- **`E` ya ha visto un fallo de verdad.** Antes de que se vetaran los CBCT con menos de un 20 % de las coronas, el programa aceptaba
  un escaneo de la 083. El ICP lo ponía a 9 mm de allí.
- **El hueco sale 0,20 mm menor entre los escaneos,** y no se sabe de quién es la culpa: del registro o de cómo se ve un hueco en el
  CBCT. Por eso el límite de C3 es de medio milímetro.
- **El gris del contorno del ICP** es la mitad del que separa los dientes del hueso en ese CBCT. La primera regla, la mitad del gris
  del esmalte, se iba en uno de 60 escaneos simulados, con mucho metal, y se cambió por eso. En personas dan casi lo mismo: 0,08 mm
  de mediana las dos, en los 132 escaneos en los que se probaron. No se ha tocado para que cuadre.

## 6 · Qué se mide y cómo se leerá

*Escrito antes de bajar a nadie de la reserva.*

Las 139 personas, una sola vez, desde un commit limpio. Los límites salen de las 112 abiertas y del simulador.

| | Criterio | De dónde sale | Qué espero | Probabilidad de que se cumpla |
|---|---|---|---|---|
| **C1** | La mediana de `E` no pasa de **0,10 mm** | En las abiertas, 0,07 | 0,07 o 0,08 | 95 % |
| **C2** | En 95 de cada 100 escaneos que el programa acepta, `E` no pasa de **0,5 mm** en ningún punto | En las abiertas, 213 de 216. En el simulador, con eso el error no pasa de 0,68 mm | 98 de cada 100 | 93 % |
| **C3** | En 85 de cada 100 lados, el hueco entre las muelas no se aparta más de **0,5 mm** del que se ve | En las abiertas, 147 de 160 | 92 de cada 100 | 90 % |
| **C4** | El programa acepta 95 de cada 100 escaneos suyos | Es el límite de la otra vez. En las abiertas, 216 de 220 | 98 de cada 100 | 90 % |
| **C5** | Y rechaza 95 de cada 100 de otra persona | También. En las abiertas, 223 de 224 | 99 de cada 100 | 97 % |

Los cinco a la vez, 70 %.

**A nadie se le quita por lo que salga:**

- Un escaneo suyo que el programa rechaza cuenta en contra en C4, sea por lo que sea. Puede haber parejas mal hechas, con el
  escaneo de otra boca: desde fuera no se distinguen de un fallo nuestro. En las abiertas parece que son dos personas.
- Si el programa lo acepta y uno de los otros dos registros no da ninguna pose, no se sabe si cuadran: cuenta en contra en C2.
- Un fichero que no se puede leer, un escaneo que no se puede numerar o un registro que se rompe cuentan en contra en C4 y en C5.
- Rechazar es dar confianza cero, con veto o porque casi nada encaja.
- El hueco solo cuenta donde en el CBCT se ve bien, de 0,75 mm o más, y con los dos escaneos aceptados.
- Un fallo de la máquina no cuenta: se sigue donde se quedó, y se dice.

| Si… | Se dirá |
|---|---|
| se cumplen C1, C2 y C3 | En personas, dos registros muy distintos, con dientes distintos, ponen el escaneo en el mismo sitio. Con las cifras, y que no es el error: en el simulador, donde cuadran lo mismo, es de 0,13 mm de mediana. |
| falla C1 | No cuadran como en las abiertas, y lo que allí se vio no vale para otros. |
| falla C2 | A veces uno de los dos se va. De cada uno se dirá cuál y si el programa avisaba, mirado después. |
| falla C3 | En altura los escaneos no están donde dice el CBCT, aunque los dos registros cuadren. |
| falla C4 | Rechaza escaneos buenos, o hay parejas mal hechas. No se sabe cuál. |
| falla C5 | El aviso de que el escaneo es de otra persona no basta. |

**Al lado, sin que decida nada:** `D`, la medida de la otra vez, en quien mordía, con la regla arreglada; lo que va del registro que
se usa, con todos los dientes, al ICP; y las cuentas con el CBCT tal como viene, con los cortados y de las coronas que quedan fuera.

Si se cumple cada criterio lo dice el programa (`registro_dos_metodos.py resume`), no una cuenta a mano.

## 7 · Resultado

Una sola vez, desde `442ff4e2`, con las 139 personas. No se ha roto nada con ninguna.

| | Lo que se pedía | Ha salido | ¿Se cumple? |
|---|---|---:|---|
| **C1** | La mediana de `E`, 0,10 mm o menos | 0,07 mm | Sí |
| **C2** | `E`, 0,5 mm o menos en todos los puntos, en 95 de cada 100 escaneos aceptados | 261 de 267 (98 %) | Sí |
| **C3** | El hueco entre las muelas, a 0,5 mm o menos del que se ve, en 85 de cada 100 lados | 155 de 167 (93 %) | Sí |
| **C4** | Acepta 95 de cada 100 escaneos suyos | 267 de 274 (97 %) | Sí |
| **C5** | Rechaza 95 de cada 100 de otra persona | 272 de 278 (98 %) | Sí |

El intervalo del 95 % de la mediana de `E` va de 0,070 a 0,079 mm. El escaneo que más, 0,93 de mediana y 1,29 en el peor punto.

**Apartadas por la regla del CBCT cortado, dos: la 001 y la 027.** Esperaba ninguna. De la 001 acepta los dos escaneos y de la 027
rechaza los dos. Contándolas, C2 sería 263 de 269 y C4, 269 de 278: se cumplen igual. Con más de un 10 % de las coronas fuera del
CBCT no hay nadie.

**Al lado, sin que decida nada:**

- **El registro que se usa**, con todos los dientes, queda a 0,06 mm del ICP, de mediana. El escaneo que más, a 1,76.
- **`D`**, en las 36 personas que mordían: 0,29 mm de mediana, y una, la 252, con algún punto a más de 1,5 mm.
- **El hueco** sale otra vez 0,20 mm menor entre los escaneos. Sigue sin saberse por qué.
- **Con el CBCT tal como viene** acepta 192 de 274. En los 192 dice que las dos pruebas no miden lo mismo, y en 74 de los 82 que
  rechaza también. Según los escaneos, el CBCT mide un 2,7 % más.

### Mirado después

Esto no cambia ninguna cuenta.

- **Los siete suyos que rechaza en C4** son de cuatro personas: los dos de la 136, la 153 y la 284, y el de arriba de la 220. En los
  siete hay entre cinco y once dientes que no encajan, y por su cuenta se irían a entre 1 y 2,4 mm. Puede que esas bocas hayan cambiado
  entre las dos pruebas, o que los escaneos no sean suyos: no se sabe.
- **De los seis escaneos con `E` de más de 0,5**, tres quedan por debajo de 0,7 de confianza y piden que lo mire alguien: los dos de la
  154, que son los peores, y el de la 186. Los otros tres no lo piden: 0,89 mm en la 033, 0,95 en la 073 y 0,54 en la 141, en el peor
  punto. `E` compara dos registros con la mitad de los dientes, así que tampoco quiere decir que el que se usa esté mal.
- **Los seis de otra persona que acepta** se quedan entre 0,59 y 0,62 de confianza, y en todos dice qué dientes no encajan. Ninguno de
  los 278 llega a 0,7.
- **El programa ha cambiado después de medir.** Ahora, si hay dientes movidos, puede
  [apoyarse en los que siguen en su sitio](registro-por-bordes.md), pero solo si son la mitad o más. De los 272 de otra persona que
  rechaza, el que más tiene 5 de 14: por ahí no entraría ninguno.

## 8 · Lo que no se puede afirmar

- **Cuál es el error en una persona.** Lo que les pase igual a los dos registros no se ve: en el simulador es casi todo lo que
  queda.
- **Que la imagen esté bien.** Si el CBCT está corrido o deformado, los dos registros van detrás.
- **Que valga sin corregir el tamaño.** Se corrige con una cifra que se eligió en este conjunto.
- **Que valga con un CBCT cortado.** En este conjunto casi no hay, y los que hay se han apartado.
- **Que valga para otros.** Son personas de 19 a 28 años de un solo conjunto, todas con el mismo tipo de CBCT.

## 9 · Cómo se repite

```bash
P=data/processed/registro-en-personas S=data/processed/registro-simulado
simula="uv run python scripts/registro_dos_metodos.py simulados --salida $P/simulados"
$simula $S/diseno/? $S/apartados-1/{0..11} $S/apartados-2/{0..11}  # §4
for falta in cuspides raices; do $simula $S/diseno/? $S/apartados-1/{0..5} --falta $falta; done
uv run python scripts/fetch_cbct_ios.py reserva &  # 25 GB, unas dos horas y media
scripts/mide_personas.sh reserva  # numera y mide según llegan
uv run python scripts/registro_dos_metodos.py resume $P/reserva
```
