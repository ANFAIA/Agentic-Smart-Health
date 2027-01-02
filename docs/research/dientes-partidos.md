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
  diente, y el aviso de que no hay sitio, salen además de mirar escaneos de verdad (§7).
- **Medida, las otras 98.** Se miran una sola vez, desde un commit limpio. Se habían usado para medir la
  numeración con huecos, y nunca para esto.

Una corona está **partida** si más del 10 % de su superficie lleva el número de otro diente.

| | Qué | Se cumple si |
|---|---|---|
| **P1** | Se arregla | las coronas partidas quedan en la mitad o menos |
| **P2** | No se estropea lo que estaba bien | como mucho un 0,5 % de las coronas pierde más de 5 puntos de la superficie que lleva su número |
| **P3** | La numeración no empeora | no baja el recuento de coronas cuyo número principal es el del experto |
| **P4** | No se pierde ningún diente | no sube el recuento de dientes que comparten número con otro |

Se da también, sin que decida nada, cuántas de las coronas que siguen partidas señala un aviso: el que nombra
sus dos números.

## 4 · Con qué se ha construido

| En las 61 de diseño | Antes | 1.ª versión | La de ahora |
|---|---:|---:|---:|
| Coronas partidas, de 807 | 75 | 16 | 16 |
| Arcadas con alguna | 40 | 16 | 13 |
| Coronas con su número | 724 | 725 | 729 |
| Coronas que pierden el número que tenían bien | – | 6 | 0 |
| Coronas que pierden más de 5 puntos | – | 3 | 0 |
| Dientes que comparten número con otro | 16 | 13 | 12 |

De las 16 que siguen partidas, un aviso señala 13. Avisa en 34 de las 61 arcadas, que son difíciles a propósito.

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

Se ha corregido tres veces. Las ideas salen en parte de mirar lo que fallaba aquí; los valores, de las 61 de
diseño y, los últimos, de escaneos de verdad (§7).

- **La 2.ª** añade el precio de cada mm² y la regla de la muela del juicio.
- **La 3.ª**, que la frontera sea recta, y el aviso.
- **La de ahora**, que si solo cabe un diente es uno. La 3.ª todavía partía muelas enteras por la fisura: el trozo
  con el número equivocado crecía hasta media muela, y nadie avisaba. Tres de las cinco coronas que perdían
  superficie eran eso.

⚠️ **Esto no confirma nada.** Las 98 arcadas ya se habían visto. Quedan 40 sin abrir, pero están
[guardadas](dataset-poseidon3d.md) para otra cosa. Por eso se piden los cuatro criterios de antes y uno más,
fijado antes del primer repaso:

| | Qué | Se cumple si |
|---|---|---|
| **P5** | No se pierde un número que estaba bien | como mucho el 0,5 % de las coronas deja de llevar su número |

**Si los cumple todos, se aplica en cada caso.** Si falla uno, se queda como opción apagada.

Una vez por versión, desde un commit limpio (`e49c42c`, `95763c7` y `7d88dc4`):

| | Antes | 1.ª (§5) | 2.ª | 3.ª | La de ahora | ¿Se cumple? |
|---|---:|---:|---:|---:|---:|---|
| **P1** Coronas partidas, de 1.293 | 105 | 27 | 29 | 28 | 25 | Sí |
| **P2** Coronas que pierden más de 5 puntos | – | 6 | 5 | 5 | 2 (0,15 %) | Sí |
| **P3** Coronas con su número | 1.197 | 1.194 | 1.205 | 1.205 | 1.205 | Sí |
| **P4** Dientes que comparten número con otro | 30 | 27 | 25 | 25 | 25 | Sí |
| **P5** Coronas que pierden el número que tenían bien | – | 12 | 2 | 2 | 1 (0,08 %) | Sí |

Ninguna de las 20 parejas que junta son dos dientes del experto.

**El aviso no lo ve todo, y a veces sobra.** De las 25 coronas que siguen partidas señala 18; las otras 7 siguen
partidas y **nadie lo dice** (§8 intenta arreglarlo). Y avisa en 46 de las 98 arcadas, cuando solo 20 tienen
alguna partida.

## 7 · En escaneos de verdad

[Bite2Text](dataset-bite2text.md) son escaneos de pacientes, sin etiqueta de experto. No se puede contar lo que
acierta, pero sí mirar qué hace. Lo miró el agente que revisó este cambio, no un dentista, en los 912 que ya
tenían los números del modelo:

| | 3.ª versión | La de ahora |
|---|---:|---:|
| Trozos que crecen a costa del vecino sin aviso, donde apenas caben dos dientes | 83 | 13 |
| Escaneos con algún aviso | 104 | 325 |

- De los 13 que quedan, casi todos son arreglos buenos.
- **En 205 escaneos desaparece un número**, porque sus dos trozos pasan a ser un diente. De 48 mirados al azar,
  los 48 son una sola muela. En dos hay detrás un bulto que puede ser otra saliendo, y se avisa.
- Avisa en uno de cada tres. Es mucho, pero quitar un número es de lo que alguien tiene que enterarse.
- Quedan al menos tres con un diente mal repartido y sin aviso.

En el escaneo de la clínica que se ha probado no avisa de nada, lleva las doce fronteras a su surco y cambia el
3 % de la superficie de los dientes.

## 8 · Las que seguían partidas sin aviso

En casi todas, la frontera se ha ido a la fisura de una muela. Los dos trozos quedan separados por un surco, así que
parecen dos dientes enteros, y mirando la frontera no se nota.

**Lo que las delata es el ancho.** Un trozo mide de menos y el otro de más para el diente que dice ser. `desiguales`,
en `analysis_agents.separacion`, mide cada corona a lo largo de la arcada, la compara con el ancho de tabla de su número
y avisa si dos vecinas se llevan más de 1,57 veces. Solo mira los 3,5 mm de la punta: más abajo la etiqueta se desborda
por la encía. No cambia ningún número.

También salta si un número abarca dos dientes, si está puesto sobre la encía o si va corrido. Eso hay que mirarlo igual.

**Con qué se ha construido.** Con las 159 arcadas de antes, diseño y medida juntas, así que no prueba nada. 113 tienen
algo mal: una corona partida, un diente sin número o con el de otro, o un número que abarca dos o que está sobre la encía.

| En las 159 de diseño | Los avisos de antes | Con este |
|---|---:|---:|
| Coronas partidas de las que se avisa, de 41 | 31 | 36 |
| Arcadas con algún aviso | 80 | 108 |
| De las 28 que avisan solo por este, las que tienen algo mal | – | 26 |
| Arcadas sin nada mal en las que avisa, de 46 | 10 | 2, contando solo este |

**Lo que se probó y se dejó:**

- **Buscar otro surco dentro de cada número.** Casi no da falsas alarmas: con las etiquetas del experto salta en uno de
  2.100 dientes. Pero de las calladas solo ve tres, y esas ya las ve el ancho.
- **Avisar de las fronteras que se han movido mucho.** Se mueven igual las buenas que las malas.
- **El ancho de la corona entera**, sin quitar lo de abajo. La encía que se lleva la etiqueta lo tapa todo.

**Qué lo decide**, y se fija antes de medir. Las 201 arcadas de [IOSLandmarks-1k](dataset-ioslandmarks.md) con las que se
examina [el modelo abierto](modelo-fdi-abierto.md): nadie las ha mirado para esto. Se usan los números que pone allí el
modelo que quede por defecto, y se miden una sola vez, desde el commit que trae estos criterios.

| | Qué | Se cumple si |
|---|---|---|
| **V1** | Ya no se callan | de las coronas que siguen partidas, un aviso nombra los dos números de 4 de cada 5 o más |
| **V2** | Acierta | de las arcadas en las que solo avisa este, 3 de cada 4 o más tienen algo mal |
| **V3** | No molesta | de las arcadas sin nada mal, avisa en 1 de cada 10 como mucho |

**El aviso entra si se cumplen V2 y V3.** V1 dice si se puede dar por arreglado. Con el otro modelo se cuenta lo mismo y no
decide.

## 9 · Lo que no arregla

- **No numera.** Un diente con el número del vecino, pero entero, se queda igual.
- **No toca la encía.** Si la etiqueta se desborda por debajo del margen, sigue desbordada.
- **Medido con arcadas difíciles.** Poseidon3D se eligió por tener piezas ausentes y dientes apiñados. En una
  boca completa cabe esperar menos coronas partidas, pero no se ha medido.
- **Las mallas de Poseidon3D no son las de un escáner de la clínica.** No hay ninguna de esas con etiqueta de un
  experto.
