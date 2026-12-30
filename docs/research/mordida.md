# La mordida: resalte y solapamiento en milímetros

> **Estado (2026-12-31): criterios y método fijados, sin medir.** El método se volvió a congelar
> ese día, tras una revisión y antes de ver ningún número (§4.4).

## 1. Qué se mide y para qué

Con las dos arcadas de un paciente escaneadas en mordida, dos distancias:

- **Resalte** (overjet): cuánto sobresalen hacia delante los incisivos de arriba respecto a los de
  abajo.
- **Solapamiento** (overbite): cuánto los tapan en vertical.

![El resalte es la distancia horizontal entre los incisivos y el solapamiento, la vertical](mordida-esquema.svg)

Hoy el caso trae la mordida solo si alguien la escribió, y con una palabra: reducida, normal o
aumentada. Aquí sale un número, con su error y diciendo de dónde viene. Quedan fuera la clase molar,
la mordida cruzada, la línea media, la curva de Spee y el análisis de Bolton.

El código es `analysis_agents.mordida`. [`scripts/mordida.py`](../../scripts/mordida.py) lo pasa por
un caso y [`scripts/benchmark_mordida.py`](../../scripts/benchmark_mordida.py) lo juzga.

## 2. Cómo se mide

Todo sale de los dientes ya numerados, no de los ejes del fichero, que cada escáner escribe a su
manera.

1. **El plano de mordida** es el que mejor pasa por las puntas de los dientes de las dos arcadas a la
   vez. Con una sola, un incisivo salido lo inclina.
2. **La derecha** sale de las parejas: 16 con 26, 46 con 36. Si con ella el frente no queda donde
   están los incisivos, o cada arcada la pone en un lado, la numeración tiene los lados cambiados y
   no se mide.
3. **El 11 y el 21 se cortan en rodajas de medio milímetro.** En cada una se mira el diente de abajo
   que haya enfrente, lleve el número que lleve. El resalte va del borde de arriba a la cara de
   delante del de abajo, a la altura de ese borde o, si el diente no llega ahí, donde más cerca
   quede. El solapamiento va de un borde al otro. Un incisivo vale la mediana de sus rodajas, y el
   caso, la media de los dos.
4. **El error** que se declara es lo más lejos que queda ese valor de lo que daría un solo incisivo o
   el plano de una sola arcada. Dice cuánto se puede mover el número, no si es el verdadero. Si solo
   se ha podido medir un incisivo, no se conoce, y se dice.
5. **No mide, y dice por qué**, si faltan los dos incisivos centrales, si hay menos de seis dientes en
   una arcada, si los lados están cambiados, si las arcadas no se tocan o si las muelas de una se
   meten más de 1,5 mm en las de la otra.

Los dos números salen negativos cuando la relación se invierte: los de abajo muerden por delante, o
la mordida está abierta.

**De milímetros a palabra:**

| | Reducido | Normal | Aumentado |
|---|---|---|---|
| Resalte | menos de 1 mm | de 1 a 3,5 mm | más de 3,5 mm |
| Solapamiento | menos de 0,5 mm | de 0,5 a 3 mm | más de 3 mm |

Los límites salen de los 80 casos de diseño: donde «normal» deja de ser la palabra más probable, con
los dos clínicos pesando igual y redondeado a medio milímetro. Sin redondear, 1,04 y 3,46; 0,61 y
3,07. El menos firme es el de abajo del solapamiento: el `12` escribe «reducido» por debajo de 1 mm y
el `18` solo cerca de cero.

## 3. Contra qué se compara

[Bite2Text](dataset-bite2text.md) trae las dos arcadas en mordida y lo que escribió el clínico al
verlas. Casi todos los informes son de dos clínicos, el `12` y el `18`, y hay casos que miraron los
dos. Eso da la vara de medir: **cuánto coinciden dos clínicos entre sí**.

- **No hay milímetros en ningún informe.** Se compara la palabra del sistema con la del clínico. De
  la exactitud en milímetros esta medida no dice nada.
- La palabra se lee del informe en italiano, que es el original, con reglas fijas (`lee_palabras`).
  Manda la primera: «nella norma o di poco ridotto» es normal. Si el informe no se pronuncia, no
  cuenta.
- Las reglas se repasaron a ojo en los 126 informes de los casos ya gastados y en los otros 618 que
  no entran en la medida, por sus 288 formas distintas de decirlo. Leen mal una, de un informe que se
  contradice a sí mismo, y en otro no encuentran la palabra que sí está. De esos 618 solo se leyó el
  texto; sus escaneos no se han tocado.

En los casos gastados, los dos clínicos dicen la misma palabra en el 74 % para el resalte (κ 0,55, 39
casos) y en el 84 % para el solapamiento (κ 0,73, 37 casos). κ es el acuerdo que queda al descontar
el que saldría por azar: 0 es azar y 1, siempre iguales.

## 4. El reparto y los criterios

Fijado el 28 de diciembre de 2026, **antes de numerar ni medir ningún caso de `medida`**. Está también
en `scripts/benchmark_mordida.py`, con una prueba que falla si alguien lo cambia. El 31 se cambió el
método, no esto (§4.4).

### 4.1 El reparto

| Parte | Casos | Para qué |
|---|---:|---|
| `diseno` | 80 | Los que ya se habían mirado en la exploración. Elegir cómo se mide y los límites. Lo que salga ahí **no es prueba** |
| `medida` | 376 | Todos los demás que tienen un informe de cada uno de los dos clínicos. Una sola ejecución, desde el commit que fija el método |

**Qué quiere decir «sin mirar».** De los casos de `medida` nadie ha visto el escaneo ni lo que los
informes dicen de la mordida. Pero en 83 de ellos un informe (46 del escaneo, 37 de las fotos) entró en
otro banco del proyecto, el de informes en prosa, donde se leía qué piezas nombra. Nada de la mordida
sale de ahí. Además, dos de los casos son el mismo escaneo: son 375 bocas.

### 4.2 El criterio

Para cada medida, en los casos de `medida` en que se pronuncian los dos clínicos:

> **Δ** = media de κ(sistema, `12`) y κ(sistema, `18`) − κ(`12`, `18`)

**Se da por buena si el límite inferior de Δ queda por encima de −0,10.** El límite es el percentil 5
de 10.000 remuestreos por casos: si el sistema coincidiera con los clínicos 0,10 menos de lo que
coinciden ellos, lo daría por bueno 5 veces de cada 100.

- **0,10** es medio escalón de la escala con la que se suele leer κ (0,41–0,60 moderado, 0,61–0,80
  bueno).
- **El resalte y el solapamiento se deciden por separado.** El que no cumpla se queda desactivado.
- **Un caso que el sistema no mide cuenta como desacuerdo con los dos.** Así no gana quien solo mide
  los fáciles.
- La numeración es la de `segmentar_fdi.py` por defecto, con 18 referencias y **sin** lista de
  piezas. Una arcada que no se pueda numerar se intenta otra vez; si vuelve a fallar, el caso cuenta
  como no medido.
- Si no cumple, no se retoca el método para volver a probarlo sobre `medida`.
- Se informa además, sin criterio: en cuántos coinciden, qué confunde con qué, cuántas veces dice lo
  contrario de lo que dicen los dos, cuántos no mide y por qué, los milímetros que hay detrás de cada
  palabra y el error que declara.

### 4.3 Cuántos casos hacen falta

La probabilidad de que cumpla, simulada con los milímetros y el acuerdo de `diseno`:

| Casos | Si coincide justo como un tercer clínico: resalte · solapamiento | Si coincide como en `diseno` |
|---:|:---:|:---:|
| 200 | 62 % · 78 % | > 99 % |
| 300 | 74 % · 88 % | > 99 % |
| **376** | **82 % · 95 %** | > 99 % |

Se usan los 376 pares que hay para pasar del 80 % en el supuesto exigente. Del otro no hay que fiarse:
los límites se eligen en esos mismos casos. Después de esta prueba no quedan pares para repetirla;
sí casos sin mirar con el informe de un solo clínico.

### 4.4 Lo que cambió el 31 de diciembre, antes de evaluar

El método se congeló el 28 en `a488f91`. Mientras se numeraban las arcadas de `medida`, una revisión
independiente del código pidió estos cambios y se volvió a congelar. **Nadie había visto ningún número
de `medida`.** En los 80 casos de diseño sale exactamente lo mismo que antes, y no cambian ni el
reparto, ni el criterio, ni los límites de cada palabra.

| Qué cambia | Por qué |
|---|---|
| Con un solo incisivo no se declara error | Salía más pequeño que con los dos. Quitando el 11, el del resalte bajaba de 0,26 a 0,02 mm, y el valor se movía 0,21 |
| No se mide si las muelas de una arcada se meten más de 1,5 mm en las de la otra | Subiendo la de abajo 3 mm, medía en 67 de 78 bocas y daba 3 mm de más. Se mira la décima parte de la superficie donde más se meten: en las 78 buenas, 0,05 mm en el percentil 95 y 0,63 como mucho; subidas 3 mm, 1,74 como poco |
| No se mide si cada arcada pone la derecha en un lado | Con los lados cambiados solo en la de abajo, medía en 61 de 78. Las dos derechas difieren 9° como mucho en las buenas, hasta 32° si un lado está corrido uno o dos dientes y más de 170° con los lados cambiados |
| El lector no da por buena una palabra negada, ni toma la de la otra medida cuando la suya no se entiende | «Non è nella norma» salía normal. No cambia ninguno de los 744 informes repasados |
| Si una arcada falla por la máquina y no por el escaneo, no se evalúa | Contaba como sin medir, y sin decirlo |
| Se puede evaluar desde otro commit si lo que numera es idéntico byte a byte | Las arcadas se numeraron desde `a488f91`. Se comprueba solo, y los dos commits quedan en el registro |

Se añadieron también pruebas que ejecutan la evaluación entera con datos inventados: hasta entonces
ninguna lo hacía.

## 5. Lo que se vio en `diseno`

Sirvió para elegir, así que **no cuenta como prueba**.

- **Mide 78 de 80.** En los otros dos falla la numeración de la arcada de arriba; una lleva zócalo.
- **La palabra coincide** con la del `12` en 67 de 79 informes para el resalte y 66 de 77 para el
  solapamiento; con la del `18`, en 38 de 42 y 37 de 41.
- **El número se repite.** Da igual cómo escriba los ejes el fichero. Con la misma boca en una malla
  más gruesa (0,3 mm) cambia 0,01 y 0,03 mm de mediana, y 0,05 y 0,08 en el percentil 95. Con un
  temblor de 0,05 mm en cada vértice, 0,03 y 0,11.
- **El error declarado** es de 0,26 y 0,24 mm de mediana, y de 0,6 en el percentil 90. Pasa de 1 mm
  cuando el 11 y el 21 no están igual. El mayor, 2,7 mm, es de un paciente con uno mordiendo por
  delante y el otro por detrás: ahí hay que mirar lo que da cada incisivo.
- **Tres fallos que se arreglaron ahí:** encía pintada con el número del incisivo, por eso solo se
  miran los 3 mm que muerden; mordidas tan profundas que el de arriba tapa entero al de abajo; y
  mallas con triángulos grandes, por eso se mide sobre la superficie y no sobre los vértices.
