# ¿De qué diente es cada punto del CBCT? Medido en pacientes simulados

> **Estado (2026-12-31):** medido una vez, en 24 escaneos simulados. **Se cumplen los cuatro criterios** (§5).
> Antes hubo otra versión de la regla, que cumplió tres (§6).
>
> **Qué es esto y qué no.** Es el mismo simulador con el que se midió el registro
> ([`registro-simulado.md`](registro-simulado.md)): las coronas son de escaneos reales, y las raíces, el
> hueso y la imagen los ponemos nosotros. Por eso se sabe de qué diente es cada punto. No es una
> validación clínica, y no dice si la raíz de una persona acaba donde decimos.

## 1 · Los dos fallos

Salieron el 2026-12-31 al recorrer el programa entero con un paciente simulado: la capa «Raíces» de una
arcada de arriba enseñaba coronas de abajo.

**El número.** El CBCT no sabe qué diente es cada cosa. El número lo pone la corona escaneada más cercana,
y el escaneo es de una sola arcada. Con la boca cerrada, los dientes de enfrente quedan pegados a los
escaneados: sus cúspides entran en los surcos, y los incisivos de abajo suben por detrás de los de arriba.
Ya había una cota de 3 mm hacia la boca, y no basta. Cada fichero de diente arrastraba un trozo del de
enfrente, y el aviso de «raíz más larga de lo que su tipo admite» saltaba sin que la raíz fuera larga.

**Las puntas.** El programa se queda con la zona de los dientes: busca el esmalte y deja 12 mm alrededor.
La raíz de un canino mide unos 17.

## 2 · El arreglo

- **Visto desde la boca, el escaneo tapa todo lo que es de su arcada.** Un punto que queda más de 0,4 mm por
  delante del escaneo, encía incluida, no lleva número: ahí está el diente que muerde. Es algo más que un
  vóxel de CBCT dental (0,3) y bastante más de lo que falla el registro (0,14 de mediana). Lo que se queda
  sin número sigue en el CBCT, sin nombre.
- **Donde el escáner no midió nada, lo lleva si queda más hondo que la mitad de la corona de su diente.** Un
  agujero del escaneo se da por tapado a la altura de su borde.
- **Hacia dónde va la raíz se mide mejor.** Se tomaba del centro de las coronas al de la encía. Como la
  encía escaneada no rodea los dientes por igual (arriba, entra el paladar), se desviaba entre 22 y 58
  grados. Ahora es el eje con el que muerden los dientes, el mismo que usan las vistas.
- **El recorte deja 20 mm por arriba y por abajo**, 12 por delante y por detrás, y 8 a los lados. Por detrás no
  se ha bajado de 12 por las muelas del juicio tumbadas, que en el simulador no hay. Con eso entran más
  puntos, así que el tope sube de 1,5 a 2,5 millones. A 0,3 mm de vóxel caben enteras las dos arcadas.
- **De paso:** la probabilidad de cada punto se leía en el corte de arriba la mitad de las veces, por un
  redondeo. Ahora se lee en el suyo.

## 3 · Qué se mide

[`scripts/numero_simulado.py`](../../scripts/numero_simulado.py) pasa los dos escaneos de cada paciente por
la ingesta, el registro y la segmentación de `caso_completo.py`, sin cambiar nada. Después mira en qué
diente cae de verdad cada punto con número, corona y raíz. Un punto es de un diente si está dentro, o a
menos de 0,2 mm. Se numera tres veces sobre los mismos puntos: como ahora, como antes, y como ahora pero sin
mirar el escaneo. La diferencia entre la primera y la última es lo que esta regla le quita a cada diente.

Tres aclaraciones:

- **El número bueno es el que el escaneo le puso a ese diente.** Donde falta una pieza, el modelo que numera
  el escaneo puede correr los números, y eso ya tiene [su medida](numeracion-con-huecos.md).
- **El simulador deja asomar un poco de diente por fuera del escaneo**, donde en una boca habría aire. No se
  descuenta: lo que la regla quite de ahí cuenta como diente perdido.
- **Las dos arcadas del simulador son de personas distintas, y se clavan un poco una en otra.** Un punto que
  está a la vez en un diente de cada una es del que tenga más cerca. Si es el de enfrente, N1 lo cuenta como
  colado, igual que en la primera medida, y se da aparte cuánto sale sin esos.

**Los criterios, fijados antes de medir.** Se mide una vez, en los doce pacientes de `apartados-1`, que son
24 escaneos. Ese grupo ya se usó para medir el registro, y nunca para esto. `apartados-2` se gastó con la
primera versión de la regla (§6).

| | Qué | Se cumple si |
|---|---|---|
| **N1** | El diente de enfrente no se cuela | en el peor escaneo, como mucho el 3 % de los puntos con número son de la otra arcada |
| **N2** | Al diente propio no se le quita casi nada | en el peor escaneo, la regla le quita su número a un 0,5 % de los puntos de sus dientes, como mucho; en el peor diente, a un 10 % |
| **N3** | Las raíces entran enteras | la punta de todas las raíces de los doce pacientes, las dos arcadas, queda dentro del recorte: por arriba, por abajo y por los lados |
| **N4** | El registro sigue en su sitio con el recorte nuevo | en los 24 escaneos, el peor punto de corona queda a 1,5 mm o menos |

El 3 % separa dos cosas distintas. La holgura de 0,4 mm deja una película donde los dientes se tocan, que
en los pacientes de diseño no pasa del 1,2 %. Un trozo de diente de enfrente, como los que se
veían, suma por lo menos otro 2 %.

Se da también, sin que decida nada: cuántos dientes salen más largos de lo que su tipo admite, que es lo que
hace saltar el aviso, y qué puntas cortaba el recorte de antes.

## 4 · Con qué se ha construido

Los seis pacientes de diseño, doce escaneos. Con ellos se eligió todo lo de arriba, así que esta tabla no
prueba nada: dice de dónde se partía. En esa pasada el recorte dejaba 8 mm por delante y por detrás, no 12.

| | Antes | Ahora |
|---|---:|---:|
| Puntos con número que son de la otra arcada, mediana | 24,2 % | 0,6 % |
| Lo mismo, en el peor escaneo | 27,8 % | 1,2 % |
| Puntos con número que son del diente que dicen, mediana | 61,1 % | 82,5 % |
| Dientes que salen demasiado largos | 119 | 21 |
| Pacientes con alguna punta de raíz cortada | 6 de 6, hasta 5,2 mm | ninguno |

**Lo que se probó y se dejó:**

- **Mirar la normal del vértice más cercano**, en vez de mirar desde la boca. Fue la primera versión, la que
  se midió en `apartados-2` (§6). Junto al borde del escaneo decide un vértice que puede estar a varios
  milímetros, y un diente llega a perder la cuarta parte de sus puntos. Si el STL trae parte de los
  triángulos al revés, se pierden dientes enteros y nada avisa. Y si trae pocos triángulos, o la encía
  recortada a 3 mm de las coronas, en algún escaneo se cuela más de un 5 %.
- **Medio milímetro de holgura**, en vez de 0,4: se cuela un 20 % más y no se conserva más diente.
- **Pedir más de media corona donde el escáner no midió.** Con el 90 %, si al escaneo le faltan los últimos
  4 mm, la última muela puede perder la mitad de sus puntos.

## 5 · Resultado

Medido una vez, el 2026-12-31, desde el commit `c90e367`, en los 24 escaneos de `apartados-1`.

| | Qué | Resultado | ¿Se cumple? |
|---|---|---|---|
| **N1** | El diente de enfrente no se cuela | 0,9 % en el peor escaneo; 0,8 % sin los puntos que están a la vez en un diente de cada arcada | Sí |
| **N2** | Al diente propio no se le quita casi nada | 0,08 % en el peor escaneo; 0,6 % en el peor diente | Sí |
| **N3** | Las raíces entran enteras | ninguna cortada | Sí |
| **N4** | El registro sigue en su sitio | peor punto de corona, 0,65 mm; mediana, 0,12 mm | Sí |

| | Antes | Ahora |
|---|---:|---:|
| Puntos con número que son de la otra arcada, mediana | 21,2 % | 0,6 % |
| Lo mismo, del mejor escaneo al peor | 12,2–46,7 % | 0,4–0,9 % |
| Puntos con número que son del diente que dicen, mediana | 62,3 % | 84,1 % |
| Dientes que salen demasiado largos, de 320 | 266 | 51 |
| Raíces con la punta cortada | 99, en los doce pacientes; hasta 7,0 mm | ninguna |

Con el recorte y el tope nuevos entran todos los vóxeles de la zona de los dientes, sin saltarse ninguno: entre
1,4 y 1,8 millones de puntos por caso.

## 6 · La primera versión

Se midió una vez, desde el commit `dbc560b`, en los 24 escaneos de `apartados-2`, con los mismos cuatro
criterios. Miraba la normal del vértice más cercano (§4), y su N2 descontaba lo que el simulador deja por
fuera del escaneo con esa misma regla.

- **N1 no se cumplió:** 3,7 % en el peor escaneo, contra un límite de 3. En los otros 23, 2,4 % o menos.
- **Los otros tres, sí:** se perdían 0,4 puntos de diente propio en el peor escaneo, no se cortaba ninguna
  raíz y el peor punto de corona quedaba a 0,68 mm.

Ese escaneo es el de abajo del paciente 2, y no había ningún trozo suelto: era la película de los contactos,
más gruesa que en los demás porque sus dos arcadas se clavan una en otra. Son de dos personas distintas, y el
28 % de los puntos que se colaban estaba a la vez dentro de un diente de arriba y de uno de abajo, cosa que en
una boca no pasa.

**La regla no se cambió por ese escaneo, y la de ahora tampoco lo arregla:** da un 3,5 %, y 1,9 puntos son de
los que están en un diente de cada arcada. Se miró después de medir, por saberlo, y no cuenta para §5. Lo que
dice es que la película depende de lo que se claven las dos arcadas. Se cambió porque quien la revisó
encontró escaneos que rompían la primera: triángulos al revés, pocos triángulos o la encía recortada.

## 7 · Lo que esto no arregla

- **El diente de al lado.** De cada cien puntos con número, 8 llevan el del vecino (entre 3 y 20, según el
  escaneo). Cuanta más corona numera mal el modelo del escaneo, más hay: el CBCT lo hereda. Los seis
  escaneos sin ninguna corona repartida entre dos números se quedan en 6 de cada cien, y el peor de ellos
  en 11. Ahí quedan los bordes entre dientes que se tocan y las raíces que se inclinan hacia la de al lado.
  Que el escaneo no reparta coronas es [otra medida](dientes-partidos.md), y estas cifras son de antes de ella.
- **Lo que no es diente.** Otros 7 de cada cien no son de ninguno: es hueso pegado a la raíz. Eso lo decide
  el modelo que separa diente de hueso, y aquí no se ha tocado.
- **El aviso de raíz demasiado larga sigue saltando de más.** Lo hace en 51 de 320 dientes, y en el simulador
  solo 22 pasan de verdad de ese largo. Mide de punta a punta, así que le bastan unos pocos puntos del
  vecino o de hueso.
- **Un registro malo.** La regla se fía de que el escaneo está en su sitio.
- **Una persona.** En un paciente de verdad no se sabe de qué diente es cada punto, así que esto no dice
  cuánto falla ahí.
