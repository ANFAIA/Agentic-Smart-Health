# La mordida: resalte y solapamiento en milímetros

> **Estado (2026-12-28): criterios fijados, sin medir.** Lo que hay en §3 y §4 se escribió antes de
> ejecutar nada sobre los casos de la medida.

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
   están los incisivos, la numeración tiene los lados cambiados y no se mide.
3. **El 11 y el 21 se cortan en rodajas de medio milímetro.** En cada una se mira el diente de abajo
   que haya enfrente, lleve el número que lleve. El resalte va del borde de arriba a la cara de
   delante del de abajo, a la altura de ese borde; el solapamiento, de un borde al otro. Un incisivo
   vale la mediana de sus rodajas, y el caso, la media de los dos.
4. **El error** que se declara es lo más lejos que queda ese valor de lo que daría un solo incisivo o
   el plano de una sola arcada. Dice cuánto se puede mover el número, no si es el verdadero.
5. **No mide, y dice por qué**, si faltan los dos incisivos centrales, si hay menos de seis dientes en
   una arcada, si los lados están cambiados o si las arcadas no se tocan.

Los dos números salen negativos cuando la relación se invierte: los de abajo muerden por delante, o
la mordida está abierta.

## 3. Contra qué se compara

[Bite2Text](dataset-bite2text.md) trae las dos arcadas en mordida y lo que escribió el clínico al
verlas. Casi todos los informes son de dos clínicos, el `12` y el `18`, y hay casos que miraron los
dos. Eso da la vara de medir: **cuánto coinciden dos clínicos entre sí**.

- **No hay milímetros en ningún informe.** Se compara la palabra del sistema con la del clínico. De
  la exactitud en milímetros esta medida no dice nada.
- La palabra se lee del informe en italiano, que es el original, con reglas fijas (`lee_palabras`).
  Manda la primera: «nella norma o di poco ridotto» es normal. Si el informe no se pronuncia, no
  cuenta.
- Las reglas se repasaron a ojo en los informes de los casos ya gastados. De los otros 618 que no
  entran en la medida se miraron los que se quedaban sin palabra: no la dicen, salvo uno. Solo se
  leyó el texto; sus escaneos no se han tocado.

En los casos gastados, los dos clínicos dicen la misma palabra en el 74 % para el resalte (κ 0,55, 39
casos) y en el 84 % para el solapamiento (κ 0,73, 37 casos). κ es el acuerdo que queda al descontar
el que saldría por azar: 0 es azar y 1, siempre iguales.

## 4. El reparto y los criterios

Fijado el 28 de diciembre de 2026, **antes de numerar ni medir ningún caso de `medida`**. Está también
en `scripts/benchmark_mordida.py`, con una prueba que falla si alguien lo cambia.

### 4.1 El reparto

| Parte | Casos | Para qué |
|---|---:|---|
| `diseno` | 80 | Los que ya se habían mirado en la exploración. Elegir cómo se mide y los límites. Lo que salga ahí **no es prueba** |
| `medida` | 376 | Todos los que tienen un informe de cada uno de los dos clínicos y nadie ha mirado. Una sola ejecución, desde el commit que fija el método |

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
