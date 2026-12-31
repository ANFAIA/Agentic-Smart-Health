# Dientes partidos: cuando una corona del escaneo lleva dos números

> **Estado (2026-12-31): se aplica en cada caso.** La primera versión no pasó la medida (§5). La corregida
> cumple todo, pero sobre arcadas que ya se habían visto (§6), así que falta confirmarlo en otras.

## 1 · El fallo

El modelo que numera el escaneo le pone un número a cada punto, y no sabe dónde acaba un diente. A veces la
frontera entre dos le cae en mitad de una corona: media muela lleva su número y la otra media, el de la
vecina.

![El mismo escaneo antes y ahora: un incisivo repartido entre dos números, y entero](../assets/dientes-partidos.jpg)

*Cada color es un número. Antes, el incisivo lateral era casi todo del color del canino. Arcada `000013` de
[Poseidon3D](dataset-poseidon3d.md), de T. Kubík y M. Španěl
([2024](https://doi.org/10.3390/bioengineering11101014), CC BY 4.0), coloreada aquí.*

No es raro. En las 61 arcadas de diseño pasa en 75 coronas de 807, y 40 arcadas tienen alguna. Lo que viene
detrás lo hereda:

- **El fichero de ese diente** sale partido, con un trozo del de al lado.
- **El CBCT** reparte la raíz entre los dos números. Medido en pacientes simulados, de ahí sale casi todo
  lo que lleva el número del vecino.

El programa ya repasaba esa frontera, pero solo por votación entre puntos cercanos: la alisa y no la mueve.

## 2 · El arreglo

`analysis_agents.separacion`, que corre en cada caso después de las limpiezas de siempre. No usa tarjeta
gráfica y tarda unos segundos por arcada.

- **La frontera va al surco.** Entre dos coronas hay un surco que da la vuelta al contacto. De cada diente se
  deja fija la punta de fuera (el 40 %), y lo de en medio se reparte por el corte más barato, con el surco
  casi gratis. Si el corte no cae en un surco, no se mueve nada.
- **Entre dos surcos, el de cerca.** Cada mm² que cambia de diente cuesta 0,05 mm de frontera. Sin eso, el
  corte se iba a veces a un surco más allá y le regalaba al vecino una corona entera.
- **Y el recto.** La fisura de una muela también es un surco, pero corre a lo largo de la arcada, y la
  frontera entre dos dientes la cruza. Si el corte corre más de 2 mm, se prueba el surco más barato esté donde
  esté, y se coge si es recto y el que crece sigue siendo un solo diente.
- **Si solo cabe un diente, es uno.** Donde falta una pieza, el modelo le pone su número a un trozo de la de al
  lado. Si los dos trozos juntos no pasan de 1,35 veces el ancho medio de tabla de sus dos números, se quedan
  con el número del mayor, y se avisa a una persona. En muelas y premolares da igual que haya un surco entre
  ellos, porque es la fisura. Delante no hay fisuras, y un surco sí separa dos dientes. Si uno de los dos es
  una muela del juicio y no hay surco, manda la de delante.
- **Lo que queda raro, se avisa.** Si la frontera mide más de 30 mm, o corre más de 5 a lo largo de la arcada,
  va por encima de una corona. De las buenas, el 99 % mide menos de 28 y corre menos de 4. También si no hay
  sitio para dos dientes: los dos juntos no llegan a 1,5 veces ese ancho medio, o uno no llega a 0,6 del suyo.
  No lo ve todo: §6 cuenta las que se le escapan.

No corrige números. Si el modelo se salta una pieza y corre los demás, eso lo arregla
[la lista de piezas del paciente](numeracion-con-huecos.md).

## 3 · Qué se mide

[`scripts/benchmark_dientes_partidos.py`](../../scripts/benchmark_dientes_partidos.py) coge las arcadas de
[Poseidon3D](dataset-poseidon3d.md) con el número que les puso el modelo sin ayuda, les pasa las limpiezas
de siempre, y las compara con la etiqueta del experto antes y después del paso nuevo.

- **Diseño, 61 arcadas.** Con ellas se eligió todo lo de arriba. Que un surco no cuente cuando solo cabe un
  diente, y el aviso de que no hay sitio, salen además de mirar 912 escaneos de
  [Bite2Text](dataset-bite2text.md), que no llevan etiqueta de experto.
- **Medida, las otras 98.** Se miran una sola vez, desde un commit limpio. Se habían usado para medir la
  numeración con huecos, y nunca para esto.

Una corona está **partida** si más del 10 % de su superficie lleva el número de otro diente.

| | Qué | Se cumple si |
|---|---|---|
| **P1** | Se arregla | las coronas partidas quedan en la mitad o menos |
| **P2** | No se estropea lo que estaba bien | como mucho un 0,5 % de las coronas pierde más de 5 puntos de la superficie que lleva su número |
| **P3** | La numeración no empeora | no baja el recuento de coronas cuyo número principal es el del experto |
| **P4** | No se pierde ningún diente | no sube el recuento de dientes que comparten número con otro |

Se da también, sin que decida nada, en cuántas de las arcadas que siguen con alguna corona partida se avisa a
una persona.

## 4 · Con qué se ha construido

| En las 61 de diseño | Antes | 1.ª versión | 2.ª | La de ahora |
|---|---:|---:|---:|---:|
| Coronas partidas, de 807 | 75 | 16 | 20 | 17 |
| Arcadas con alguna | 40 | 16 | 17 | 14 |
| Coronas con su número | 724 | 725 | 729 | 729 |
| Coronas que pierden el número que tenían bien | – | 6 | 1 | 1 |
| Coronas que pierden más de 5 puntos | – | 3 | 0 | 0 |
| Dientes que comparten número con otro | 16 | 13 | 12 | 12 |
| De las arcadas que siguen con alguna, se avisa en | – | 10 | 10 | 13 |

La segunda versión añade lo de «el de cerca» y la regla de la muela del juicio; la de ahora, lo de «el recto» y
el aviso. Avisa en 27 de las 61 arcadas, que son difíciles a propósito. En un escaneo de la clínica no
avisa de nada, lleva las doce fronteras a su surco y cambia el 3 % de la superficie de los dientes.

**Lo que se probó y se dejó:**

- **Dejar fijo el 30 o el 50 %** de cada diente en vez del 40: arregla menos.
- **Una sola pasada.** Mover una frontera cambia dónde empieza la siguiente: con dos se arreglan seis coronas
  más.
- **Medir la distancia sobre la superficie** para saber qué punta dejar fija. Donde la frontera va a
  trompicones se equivoca más que la línea que une los dos centros.
- **Juntar dos trozos hasta 1,5 veces el ancho de un diente**, y no 1,35. Arregla tres coronas más, pero deja
  poco sitio: dos dientes de verdad, muy estrechos, bajan hasta 1,4.
- **Otros precios por mm²** (0,02, 0,03, 0,1 y 0,2). Por debajo de 0,05 se arreglan más coronas y se pierden
  más números; por encima no se salva ninguno más.

## 5 · Primera medida: no pasa

Una vez, desde el commit `8ec4bce`, en las 98 arcadas de medida (1.293 coronas).

| | Antes | Después | ¿Se cumple? |
|---|---:|---:|---|
| **P1** Coronas partidas | 105 | 27 | Sí |
| **P2** Coronas que pierden más de 5 puntos | – | 6 (0,46 %) | Sí |
| **P3** Coronas con su número | 1.197 | 1.194 | **No** |
| **P4** Dientes que comparten número con otro | 30 | 27 | Sí |

Parte cuatro veces menos coronas, pero **doce que llevaban su número lo pierden** y solo nueve lo ganan. Un
número equivocado manda lo que dice el informe al diente de al lado, y eso es peor que una frontera torcida.

Se ha mirado qué pasa en esas doce:

- **Diez, porque el corte le da al vecino una corona entera.** Pasa sobre todo donde el modelo ha puesto un
  número encima de dos dientes: hay dos surcos posibles, y el más barato era el de más allá.
- **Dos, por juntar una muela del juicio con la de delante.** El modelo había visto un 8 en la encía de detrás
  del 7, más grande que el propio 7, y al juntarlos quedaba el 8.

Las dos cosas estaban ya en las arcadas de diseño: seis coronas perdían su número, y dos de las seis veces que
se juntaron un 7 y un 8 quedó el 8. No se vieron porque se miraba el saldo.

## 6 · Repaso con las versiones corregidas

Los cambios de §2 salen de mirar lo que falló en §5. Los valores se han elegido **solo con las 61 de diseño**. En
ellas se juntan un 7 y un 8 cinco veces, y en las cinco el experto dice que los dos trozos son el 7. Lo de «el
recto» vino de ver, en una de las 98, una muela cortada por su fisura.

⚠️ **Esto no confirma nada.** Las 98 arcadas ya se habían visto. Quedan 40 sin abrir, pero están
[guardadas](dataset-poseidon3d.md) para otra cosa. Por eso se piden los cuatro criterios de antes y uno más,
fijado antes del primer repaso:

| | Qué | Se cumple si |
|---|---|---|
| **P5** | No se pierde un número que estaba bien | como mucho el 0,5 % de las coronas deja de llevar su número |

**Si los cumple todos, se aplica en cada caso.** Si falla uno, se queda como opción apagada.

Una vez por versión, desde un commit limpio (`e49c42c` y `95763c7`):

| | Antes | 1.ª versión (§5) | 2.ª | La de ahora | ¿Se cumple? |
|---|---:|---:|---:|---:|---|
| **P1** Coronas partidas, de 1.293 | 105 | 27 | 29 | 28 | Sí |
| **P2** Coronas que pierden más de 5 puntos | – | 6 | 5 | 5 (0,39 %) | Sí |
| **P3** Coronas con su número | 1.197 | 1.194 | 1.205 | 1.205 | Sí |
| **P4** Dientes que comparten número con otro | 30 | 27 | 25 | 25 | Sí |
| **P5** Coronas que pierden el número que tenían bien | – | 12 | 2 | 2 (0,15 %) | Sí |

Las arcadas con alguna corona partida pasan de 51 a 24. En 14 de esas 24 se avisa a una persona; en las otras 10
la corona sigue partida y **nadie lo dice**. Avisa en 30 de las 98, así que más de la mitad de las veces no hay
ninguna corona partida que mirar.

Lo de «el recto» arregla aquí una corona, y en diseño eran tres. Se queda porque no estropea nada y porque
avisa de más arcadas partidas (14 en vez de 12).

## 7 · Lo que no arregla

- **No numera.** Un diente con el número del vecino, pero entero, se queda igual.
- **No toca la encía.** Si la etiqueta se desborda por debajo del margen, sigue desbordada.
- **Medido con arcadas difíciles.** Poseidon3D se eligió por tener piezas ausentes y dientes apiñados. En una
  boca completa cabe esperar menos coronas partidas, pero no se ha medido.
- **Las mallas de Poseidon3D no son las de un escáner de la clínica.** No hay ninguna de esas con etiqueta de un
  experto.
