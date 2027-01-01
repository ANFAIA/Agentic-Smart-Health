# La mordida: resalte y solapamiento en milímetros

> **Estado (2026-12-31): medido. El resalte cumple su criterio y se da; el solapamiento no lo cumple y se
> queda desactivado.** En 376 casos que no se usaron para diseñarlo, al decir si el resalte es reducido,
> normal o aumentado el programa coincide con dos clínicos tanto como ellos entre sí (κ 0,72 y 0,74;
> entre ellos, 0,71). En el solapamiento coincide menos (0,63 y 0,67; entre ellos, 0,75). Se comparan
> palabras: de la exactitud en milímetros no dice nada (§6).
>
> **2027-01-01:** el solapamiento tiene límites nuevos y un segundo intento preparado, con casos que nadie
> ha mirado y el criterio ya fijado. Falta medirlo (§9).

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
   meten más de 1,5 mm en las de la otra. <!--const:ATRAVIESAN_MAXIMO_MM-->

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
el `18` solo cerca de cero. Son los de la primera prueba. Desde el 1 de enero de 2027, el solapamiento
normal va de 1 a 3,5 mm (§9.1).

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

**Qué quiere decir «sin mirar».** De los casos de `medida` nadie había visto el escaneo ni lo que los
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
independiente dijo que ya se podía evaluar y que los cambios de geometría de esta tabla hacían falta
antes de fusionar. **Hacerlos ya y volver a congelar en `b2972a7` fue decisión nuestra**: así se evalúa
lo mismo que se entrega. Una segunda revisión, de ese commit, no encontró nada que lo impidiera.

**Nadie había visto ningún número de `medida`.** En los 80 casos de diseño sale exactamente lo mismo
que antes, y no cambian ni el reparto, ni el criterio, ni los límites de cada palabra.

| Qué cambia | Por qué |
|---|---|
| Con un solo incisivo no se declara error | Salía más pequeño que con los dos. Quitando el 11, el del resalte bajaba de 0,26 a 0,02 mm, y el valor se movía 0,21 |
| No se mide si las muelas de una arcada se meten más de 1,5 mm en las de la otra | Subiendo la de abajo 3 mm, medía en 67 de 78 bocas y daba 3 mm de más. Se mira la décima parte de la superficie donde más se meten: en las 78 buenas, 0,05 mm en el percentil 95 y 0,63 como mucho; subidas 3 mm, 1,74 como poco |
| No se mide si cada arcada pone la derecha en un lado | Con los lados cambiados solo en la de abajo, medía en 61 de 78. Las dos derechas difieren 9° como mucho en las buenas, hasta 32° si un lado está corrido uno o dos dientes y más de 170° con los lados cambiados |
| El lector no da por buena una palabra negada, ni toma la de la otra medida cuando la suya no se entiende | «Non è nella norma» salía normal. No cambia ninguno de los 744 informes repasados |
| Si una arcada falla por la máquina y no por el escaneo, no se evalúa | Contaba como sin medir. Se veía en la lista de motivos, pero la evaluación seguía |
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

## 6. El resultado

Una sola ejecución, el 31 de diciembre de 2026, desde `b2972a7` y con el criterio de §4.2. Las 752
arcadas se numeraron desde `a488f91` y ninguna acabó en error.

| | Casos | κ con el `12` | κ con el `18` | κ entre ellos | Δ | Límite inferior | Tenía que pasar de −0,10 |
|---|---:|---:|---:|---:|---:|---:|---|
| Resalte | 374 | 0,72 | 0,74 | 0,71 | +0,021 | −0,027 | **Cumple** |
| Solapamiento | 369 | 0,63 | 0,67 | 0,75 | −0,098 | −0,155 | **No cumple** |

**El resalte se da por bueno. El solapamiento no, y queda desactivado** (`ACTIVAS`, en
`analysis_agents.mordida`): se calcula, porque el banco lo necesita, pero no sale en las medidas.

### 6.1 Lo que se informa sin criterio

| | Resalte | Solapamiento |
|---|---:|---:|
| Misma palabra que el `12` | 314 de 374 (84 %) | 286 de 369 (78 %) |
| Misma palabra que el `18` | 321 (86 %) | 296 (80 %) |
| Los dos clínicos entre sí | 312 (83 %) | 311 (84 %) |
| Donde los dos dicen lo mismo, el programa también | 288 de 312 (92 %) | 263 de 311 (85 %) |
| Dice lo contrario que los dos: reducido por aumentado, o al revés | 0 | 0 |
| Error declarado, mediana y percentil 90 | 0,24 y 0,79 mm | 0,26 y 0,69 mm |

- **No mide 3 de 376**, los tres porque la numeración deja menos de seis dientes en alguna arcada. En
  otros dos solo pudo medir un incisivo.
- **Qué confunde con qué.** Cada caso cuenta dos veces, una por clínico:

| El programa dice | Resalte: el clínico dice reducido | normal | aumentado | Solapamiento: reducido | normal | aumentado |
|---|---:|---:|---:|---:|---:|---:|
| Reducido | 35 | 1 | 0 | 63 | 6 | 1 |
| Normal | 20 | 324 | 64 | 41 | 216 | 15 |
| Aumentado | 0 | 22 | 276 | 1 | 86 | 303 |
| Sin medida | 0 | 2 | 4 | 0 | 2 | 4 |

- **Los milímetros que hay detrás de cada palabra del clínico**, en los percentiles 10, 50 y 90:

| | Reducido | Normal | Aumentado |
|---|---|---|---|
| Resalte | −2,8 · 0,5 · 1,7 | 1,7 · 2,5 · 3,3 | 3,1 · 4,4 · 7,0 |
| Solapamiento | −2,3 · 0,4 · 1,2 | 1,2 · 2,5 · 3,4 | 3,4 · 4,4 · 5,8 |

### 6.2 Por qué no cumple el solapamiento

Falla casi siempre hacia el mismo lado: de las 150 veces en que lo mide y no coincide con un clínico, en
128 dice de más. Apunta a los límites, que salieron de solo 80 casos. En aquellos, el 5 % de los «normal»
pasaba de 3 mm; en estos, el 28 %.

Con los límites medio milímetro más arriba, de 1 a 3,5 mm, habría cumplido (Δ +0,015, límite −0,030).
**Eso no vale como prueba:** es elegirlos después de ver el resultado. El solapamiento sigue
desactivado mientras no lo cumpla con casos nuevos (§9).

## 7. Qué se da y cuándo lo mira una persona

`scripts/mordida.py` da el resalte con su error, lo que mide cada incisivo, la confianza de la
numeración, los pesos que la hicieron y la huella de los dos escaneos. Va marcado como inferido, porque
cuelga de qué diente es cada uno y eso lo dijo un modelo. `caso_completo.py --mordida` lo añade al caso
y en el `.uos` queda en `derived/`, con el error en su propio campo, que dice que es precisión. Con un
solo incisivo, dice que no se conoce. En el paquete del visor no va: enseña el número sin decir de dónde
sale, y se leería como si lo hubiera escrito un clínico.

Pide que lo mire una persona si la confianza baja de 0,7, si solo pudo medir un incisivo o si el 11 y el <!--const:DEFAULT_HITL_THRESHOLD-->
21 difieren en más de 1,5 mm. Aquí habrían sido 56 de los 373 que mide. ⚠️ Esos avisos no señalan los <!--const:DISTINTOS_MM-->
casos en que falla: discrepa de un clínico igual con aviso que sin él, el 15 % de las veces.

## 8. Límites

- **Son palabras, no milímetros.** Nadie ha medido estas bocas con calibre. Que el error declarado sea de
  0,24 mm dice cuánto se mueve el número, no cuánto se equivoca.
- **Si las arcadas no están bien colocadas, puede salir un número sin que nada avise.** Cambiándolas a
  propósito en las 78 bocas de diseño:

| Qué se cambió | Da un número en | Cuánto se equivoca |
|---|---:|---|
| La de abajo, 1,5 mm hacia arriba | 71 de 78 | 1,5 mm en el solapamiento |
| La de abajo, 2 mm hacia arriba | 17 de 78 | 2 mm en el solapamiento |
| La de abajo, 2 mm hacia delante o hacia atrás | 78 de 78 | 2 mm en el resalte |
| Los números de los dientes de arriba, corridos un puesto | 78 de 78 | Resalte: 0,5 mm de mediana y 1,8 en el percentil 95. Solapamiento: 0,7 y 2,3 |

  El error declarado no cubre los tres primeros (en 1 boca de 78, como mucho). El último, en el resalte,
  lo cubre en menos de la mitad. Y mirando las mallas no se puede saber: una mandíbula 2 mm más adelante
  también es una mordida posible.
- **Las mallas cerradas con un zócalo se numeran peor.** De las 22 arcadas así, 2 acaban con menos de
  seis dientes; de las otras 730, también 2.
- **No distingue los incisivos de leche**, que el modelo que numera no conoce.
- **No se sabe cuánto cambia al volver a escanear** al mismo paciente.
- **Es un solo conjunto de datos y dos clínicos.** No es una validación clínica.
- **Estos 376 casos ya están gastados**, y con ellos todos los que tenían un informe de cada clínico.
  Quedan 533 con el escaneo sin mirar, casi todos con informes de uno solo. De ellos salen los del
  segundo intento (§9.2).

## 9. Segundo intento del solapamiento

Escrito el 1 de enero de 2027, **antes de numerar ni medir ningún caso nuevo**. No cambia cómo se mide
ni nada del resalte: solo los dos límites que separan «reducido», «normal» y «aumentado» en el
solapamiento. El resultado, cuando lo haya, irá en su propia sección.

### 9.1 Cómo se eligen los límites

Con la misma regla de la primera vez (§2): donde «normal» deja de ser la palabra más probable, con los
dos clínicos pesando igual y redondeado a medio milímetro. Cambian los casos: entonces eran 80 y ahora
son los 456 gastados, que para diseñar sí valen. Lo calcula `benchmark_mordida.py limites`, que con los
80 de entonces da los mismos 0,61 y 3,07 que están publicados.

Escrita la regla (`d04ce0c`), se aplicó: salen 0,83 y 3,41 mm, que redondeados son **1 y 3,5 mm**.

| Solapamiento | Reducido | Normal | Aumentado |
|---|---|---|---|
| La primera vez | menos de 0,5 mm | de 0,5 a 3 mm | más de 3 mm |
| **Ahora** | menos de 1 mm | de 1 a 3,5 mm | más de 3,5 mm |

Remuestreando los casos, 90 de cada 100 veces el de abajo queda entre 0,73 y 0,93, y el de arriba, entre
3,30 y 3,50. Son los mismos límites que habrían cumplido la primera vez (§6.2). No prueba nada, porque
salen en gran parte de aquellos casos: por eso hacen falta otros.

### 9.2 Los casos

Quedan 533 con la mordida sin mirar, y casi todos tienen informes de un solo clínico, el `12`. Ya no hay
pares, así que se comparan con los 376 de la primera vez. Para eso tienen que parecerse. Mirando solo los
textos y el código de cada caso, hay dos diferencias:

- **190 son de otra serie de escaneos**, del F1979 al F2189. Los pares son todos de la que va del F4647 al
  F5535. En la otra el `18` no leyó ninguno, así que no se sabe cuánto coinciden allí dos clínicos. **Se
  dejan fuera.**
- **El `12` escribe más «reducido»** que en los pares, y κ depende de cuántos casos hay de cada palabra.
  **Se sortean con las palabras en la misma proporción.** Son 282, todos los que caben: solo quedan 98
  «normal».

| | Casos |
|---|---:|
| Con la mordida sin mirar | 533 |
| De la otra serie | −190 |
| Ya les midió la mordida el [banco del modelo abierto](modelo-fdi-abierto.md), aunque nadie mirase lo que salió | −6 |
| Sin informe del `12` | −31 |
| El `12` no dice nada del solapamiento | −5 |
| **Valen** | **301** |

| El `12` escribe | Reducido | Normal | Aumentado |
|---|---:|---:|---:|
| En los 369 pares en que los dos dicen la palabra | 64 (17 %) | 128 (35 %) | 177 (48 %) |
| En los 301 que valen | 65 (22 %) | 98 (33 %) | 138 (46 %) |
| **En los 282 que se sortean** | **49 (17 %)** | **98 (35 %)** | **135 (48 %)** |

El sorteo lleva una semilla fija y está en el código, con una prueba que falla si alguien lo cambia.

Con estos 282 escaneos sí se han hecho otras cosas. En todos se comprobó que la arcada para imprimir sale
cerrada. En 15, el banco del modelo abierto numeró una de las dos arcadas. Y 8 están entre las 40 bocas al
azar de las que se sacaron cifras de conjunto para hacer los pacientes simulados. La mordida de cada uno no
la ha visto nadie.

### 9.3 El criterio

La pregunta es si el programa coincide con el `12` tanto como coincide el otro clínico:

> **Δ** = κ(programa, `12`) en los 282 casos nuevos − κ(`18`, `12`) en los 369 pares

**Se da por bueno si el límite inferior de Δ queda por encima de −0,10**, igual que la primera vez. El
límite es el percentil 5 de 10.000 remuestreos, y como son casos distintos cada grupo se remuestrea por
su lado. κ(`18`, `12`) ya se conoce, 0,75, así que el programa tendrá que llegar a 0,72 más o menos.

- Un caso que no se mide cuenta como desacuerdo.
- Se numera como la primera vez: `segmentar_fdi.py` por defecto, con 18 referencias y sin lista de
  piezas. Una arcada que falle se intenta otra vez.
- El resalte se vuelve a medir y se informa. No decide nada.
- **Una sola evaluación.** Si no cumple, el solapamiento sigue desactivado y los límites no se mueven.

### 9.4 Cuántos casos hacen falta

La probabilidad de que cumpla un programa que coincidiera con el `12` justo como el `18`
(`benchmark_mordida.py cuantos`):

| Casos | 200 | 250 | **282** | 320 | 369 |
|---|---:|---:|---:|---:|---:|
| Cumple | 67 % | 74 % | **77 %** | 80 % | 84 % |

Para llegar al 80 % harían falta 320, y en esa serie no los hay. Con las dos series saldrían 369, pero no se
sabría con qué compararlos. Así que esta prueba puede dejar fuera un programa bueno: a uno como el `18` le
pasaría casi 1 vez de cada 4. Lo contrario es raro: a uno que coincidiera 0,10 menos lo daría por bueno 2 de
cada 100.

**Lo que esperamos.** En los casos gastados de la misma serie, con los límites nuevos, κ con el `12` es
0,75; eligiendo los límites en una mitad y midiendo en la otra, 0,74. Si de verdad coincide tanto, cumplirá
8 de cada 10 veces.

### 9.5 Lo que no dirá

- **Que mida bien los milímetros.** Siguen siendo palabras.
- **Que coincida con cualquier clínico.** Aquí solo se compara con el `12`. Del `18` quedan unos 30 casos,
  muy pocos para decir algo.
- **Que valga para otros escaneos.** Son de la misma serie que los pares. De la otra quedan 184 casos que
  valdrían, por si se quiere comprobar ahí.

### 9.6 Cómo se repite

```
uv run python scripts/benchmark_mordida.py limites
uv run python scripts/benchmark_mordida.py cuantos --veces 4000
~/.venvs/dental-gpu/bin/python scripts/benchmark_mordida.py numera --parte nuevos
uv run python scripts/benchmark_mordida.py evalua --parte nuevos
```

### 9.7 Lo que supimos con la prueba ya en marcha

Escrito el 1 de enero de 2027 a las 18:30, con 25 de las 564 arcadas numeradas y **sin haber medido
ninguna**. Los autores publicaron el 25 de diciembre la versión 4 de Bite2Text, con correcciones, y aquí se
usa la 3. De los 282 casos toca a uno: el F5303 tiene intercambiados los ficheros de arriba y de abajo. Los
informes de los 282 son idénticos en las dos versiones.

- **Decide la cuenta que estaba fijada**, con los 282 casos tal como están en la versión 3.
- Al lado se dará la misma cuenta con el F5303 puesto del derecho: se numera otra vez con cada fichero en su
  sitio y se repite el criterio, sin tocar nada más. **No decide nada.**
