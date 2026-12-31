# ¿De qué diente es cada punto del CBCT? Medido en pacientes simulados

> **Estado (2026-12-31):** la primera versión de la regla cumplió tres de los cuatro criterios (§5). La de ahora
> está sin medir: criterios en §3.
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
primera versión de la regla (§5).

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
prueba nada: dice de dónde se partía.

| | Antes | Ahora |
|---|---:|---:|
| Puntos con número que son de la otra arcada, mediana | 24,2 % | 0,6 % |
| Lo mismo, en el peor escaneo | 27,8 % | 1,2 % |
| Puntos con número que son del diente que dicen, mediana | 61,1 % | 82,5 % |
| Dientes que salen demasiado largos | 119 | 21 |
| Pacientes con alguna punta de raíz cortada | 6 de 6, hasta 5,2 mm | ninguno |

**Lo que se probó y se dejó:**

- **Mirar la normal del vértice más cercano**, en vez de mirar desde la boca. Fue la primera versión, la que
  se midió en `apartados-2` (§5). Junto al borde del escaneo decide un vértice que puede estar a varios
  milímetros, y un diente llega a perder la cuarta parte de sus puntos. Si el STL trae parte de los
  triángulos al revés, se pierden dientes enteros y nada avisa. Y si trae pocos triángulos, o la encía
  recortada a 3 mm de las coronas, en algún escaneo se cuela más de un 5 %.
- **Medio milímetro de holgura**, en vez de 0,4: se cuela un 20 % más y no se conserva más diente.
- **Pedir más de media corona donde el escáner no midió.** Con el 90 %, si al escaneo le faltan los últimos
  4 mm, la última muela puede perder la mitad de sus puntos.

## 5 · Resultado de la primera versión

Medido una vez, el 2026-12-31, desde el commit `dbc560b`, en los 24 escaneos de `apartados-2`. Esa versión
miraba la normal del vértice más cercano, y su N2 descontaba lo que el simulador deja por fuera del escaneo
con esa misma regla. La de ahora (§2) está por medir en `apartados-1`.

| | Qué | Resultado | ¿Se cumple? |
|---|---|---|---|
| **N1** | El diente de enfrente no se cuela | 3,7 % en el peor escaneo; en los otros 23, 2,4 % o menos | **No** |
| **N2** | No se pierde nada del diente propio | baja 0,4 puntos en el peor (0,6 sin descontar nada) | Sí |
| **N3** | Las raíces entran enteras | ninguna cortada | Sí |
| **N4** | El registro sigue en su sitio | peor punto de corona, 0,68 mm; mediana, 0,14 mm | Sí |

| | Antes | Ahora |
|---|---:|---:|
| Puntos con número que son de la otra arcada, mediana | 21,6 % | 0,8 % |
| Lo mismo, del mejor escaneo al peor | 11,2–35,0 % | 0,3–3,7 % |
| Puntos con número que son del diente que dicen, mediana | 64,8 % | 85,0 % |
| Dientes que salen demasiado largos | 257 | 42 |
| Raíces con la punta cortada | 105, en los doce pacientes; hasta 7,1 mm | ninguna |

**Por qué falla N1.** Es el escaneo de abajo del paciente 2, y no hay ningún trozo suelto: el 93 % de los
puntos que se cuelan está a menos de medio milímetro de un diente de la arcada que les pone el número. Es la
película de los contactos, más gruesa que en los demás porque en ese paciente las dos arcadas se clavan una
en otra. Son de dos personas distintas, y el 28 % de esos puntos está a la vez dentro de un diente de arriba
y de uno de abajo, cosa que en una boca no pasa.

**No se ha cambiado nada por ello.** Con menos holgura la película sería más fina, y se perdería diente
propio en cuanto el registro fallara un poco. Lo que se cuela apenas se nota: es una película pegada a la
corona del escáner, que es la que se enseña y la que va en cada fichero de diente.

## 6 · Lo que esto no arregla

- **El diente de al lado.** De cada cien puntos con número, 7 llevan el del vecino (entre 3 y 28, según el
  escaneo). Lo que pasa de ahí viene del escaneo: donde el modelo reparte una corona entre dos números, el
  CBCT lo hereda. En los nueve escaneos sin ninguna corona repartida, el peor se queda en 7. Esos son sobre
  todo raíces que se inclinan hacia la de al lado.
- **Lo que no es diente.** Otros 7 de cada cien no son de ninguno: es hueso pegado a la raíz. Eso lo decide
  el modelo que separa diente de hueso, y aquí no se ha tocado.
- **Un registro malo.** La regla se fía de que el escaneo está en su sitio.
- **Una persona.** En un paciente de verdad no se sabe de qué diente es cada punto, así que esto no dice
  cuánto falla ahí.
