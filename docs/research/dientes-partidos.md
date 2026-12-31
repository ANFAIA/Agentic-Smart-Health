# Dientes partidos: cuando una corona del escaneo lleva dos números

> **Estado (2026-12-31): criterios fijados, sin medir.** Lo que hay hasta aquí sale de las arcadas de
> diseño, así que no prueba nada. La medida va en §5, salga como salga.

## 1 · El fallo

El modelo que numera el escaneo le pone un número a cada punto, y no sabe dónde acaba un diente. A veces la
frontera entre dos le cae en mitad de una corona: media muela lleva su número y la otra media, el de la
vecina.

No es raro. En las 61 arcadas de diseño pasa en 75 coronas de 807, y 40 arcadas tienen alguna. Lo que viene
detrás lo hereda:

- **El fichero de ese diente** sale partido, con un trozo del de al lado.
- **El CBCT** reparte la raíz entre los dos números. Medido en pacientes simulados, de ahí sale casi todo
  lo que lleva el número del vecino.

El programa ya repasaba esa frontera, pero solo por votación entre puntos cercanos: la alisa y no la mueve.

## 2 · El arreglo

`analysis_agents.separacion`, que corre en cada caso después de las limpiezas de siempre. No usa tarjeta
gráfica y tarda un segundo por arcada.

- **La frontera va al surco.** Entre dos coronas hay un surco que da la vuelta al contacto. De cada diente se
  deja fija la punta de fuera (el 40 %), y lo de en medio se reparte por el corte más barato, con el surco
  casi gratis. Si el corte no cae en un surco, no se mueve nada.
- **Si no hay surco, quizá no hay dos dientes.** Donde falta una pieza, el modelo le pone su número a un trozo
  de la de al lado. Si los dos trozos juntos caben en un diente, se quedan con el número del mayor, y se
  avisa a una persona.
- **Lo que no se arregla, se avisa.** Una frontera de más de 35 mm va a trompicones por encima de una corona.
  Entre dos dientes mide de 8 a 25.

No corrige números. Si el modelo se salta una pieza y corre los demás, eso lo arregla
[la lista de piezas del paciente](numeracion-con-huecos.md).

## 3 · Qué se mide

[`scripts/benchmark_dientes_partidos.py`](../../scripts/benchmark_dientes_partidos.py) coge las arcadas de
[Poseidon3D](dataset-poseidon3d.md) con el número que les puso el modelo sin ayuda, les pasa las limpiezas
de siempre, y las compara con la etiqueta del experto antes y después del paso nuevo.

- **Diseño, 61 arcadas.** Con ellas se eligió todo lo de arriba.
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

| En las 61 de diseño | Antes | Ahora |
|---|---:|---:|
| Coronas partidas, de 807 | 75 | 16 |
| Arcadas con alguna | 40 | 16 |
| Coronas con su número | 724 | 725 |
| Dientes que comparten número con otro | 16 | 13 |

Tres coronas pierden más de 5 puntos. En la peor, una muela del juicio, el corte toma una fisura de la propia
muela por el contacto con la de al lado.

**Lo que se probó y se dejó:**

- **Dejar fijo el 30 o el 50 %** de cada diente en vez del 40: arregla menos.
- **Una sola pasada.** Mover una frontera cambia dónde empieza la siguiente: con dos se arreglan seis coronas
  más.
- **Medir la distancia sobre la superficie** para saber qué punta dejar fija. Donde la frontera va a
  trompicones se equivoca más que la línea que une los dos centros.
- **Juntar dos trozos hasta 1,5 veces el ancho de un diente**, y no 1,35. Arregla tres coronas más, pero deja
  poco sitio: dos vecinos de verdad suman 1,6.
