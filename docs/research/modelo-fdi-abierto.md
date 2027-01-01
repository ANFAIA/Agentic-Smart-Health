# Un modelo que numera dientes y cuyos pesos se pueden publicar

> **En una frase:** un modelo con la misma red que C3, entrenado desde cero y solo con
> [Poseidon3D](dataset-poseidon3d.md), que es CC BY 4.0.
>
> **Estado (2027-01-01):** receta elegida, modelo entrenado y criterios fijados. **Falta medirlo** en lo que
> está cerrado (§6). Las cifras de §3 a §5 son de diseño: sirvieron para elegir y no prueban nada.

## 1 · Por qué

[C3](modelo-fdi-escaner-c3.md), el modelo de hoy, aprendió de Teeth3DS+, que es CC BY-NC-ND. Sus pesos no se
pueden publicar ni usar en un producto, y por eso tampoco se puede ofrecer para descargar el caso de ejemplo.
Poseidon3D permite las dos cosas si se cita a sus autores. El precio son los datos: 157 arcadas en vez de
1.440.

## 2 · Con qué se entrena

Las 159 arcadas abiertas y numeradas de Poseidon3D, con el lado de los números corregido
([ficha](dataset-poseidon3d.md) §4), menos las dos del caso de ejemplo, `000101` y `000128`: el modelo las
tiene que numerar sin conocerlas.

| Parte | Arcadas | Para qué | sha256 de la lista |
|---|---:|---|---|
| `entrenar` | 119 | Probar recetas | `e31be3ca…` |
| `elegir` | 38 | Compararlas | `8b0f1354…` |
| `todas` | 157 | El modelo final | `79ce9d49…` |

El reparto sale de un sha256 del nombre, con la misma proporción de arcadas con hueco y de cada maxilar.
Nada de Teeth3DS+ entra en el entrenamiento: ni pesos de partida, ni poses, ni constantes. Lo que queda de él
en el programa está en §5.

## 3 · La receta

La red es la de C3: la entrada son las normales de la superficie y mira trozos de 8.192 puntos. Lo que cambia es
lo que se le enseña. Hay nueve veces menos arcadas, así que cada vez que ve una es distinta
([`scripts/entrena_fdi_abierto.py`](../../scripts/entrena_fdi_abierto.py)):

| Receta | Qué cambia en cada muestra |
|---|---|
| `c2` | Lo mismo que se hizo con C2 y C3: un giro de hasta 15° y un 5 % de tamaño |
| `todo` | Además, la boca en el espejo **con los números cambiados de lado**; huecos fabricados, con la encía cerrada y los dientes de detrás más o menos corridos; arcadas sin los del fondo; cada diente un poco movido y torcido; menos encía, otra densidad de malla y una superficie más lisa o con ruido. Trabaja en milímetros y solo con los 16 números de su maxilar |
| `firme` | Además, hasta 25° más de giro en planta, y una de cada siete veces la malla cerrada con su base, como un modelo de imprimir |

**La regla para elegir**, escrita antes de ver ninguna cifra de `firme`: se queda la receta más simple salvo que
la otra mejore con claridad.

- `firme` sustituye a `todo` si pierde como mucho 5 dientes en las arcadas tal cual y un 1 % en las que imitan otro
  escáner, y gana 30 o más (2 %) donde `todo` falla: con la base puesta y con la arcada girada 20°.
- 600 épocas sustituyen a 300 si pierden como mucho 2 dientes tal cual y ganan 30 o más (1 %) entre esas
  arcadas y las que imitan otro escáner.

**Lo que salió en `elegir`** (38 arcadas, 503 dientes), con la cadena entera: el filtro de terceros molares, las
limpiezas de `caso_completo.py` y la frontera al surco. «Bien» es que al menos media corona lleve su número.

| | C3 | `c2` | `todo` | `firme` | `firme`, 600 épocas |
|---|---:|---:|---:|---:|---:|
| Dientes con su número | 478 (95,0 %) | 483 (96,0 %) | 488 (97,0 %) | 486 (96,6 %) | 495 (98,4 %) |
| Cuadrantes enteros bien: 43 completos · 23 con hueco · 10 cortos | 39 · 14 · 8 | 40 · 16 · 8 | 39 · 21 · 6 | 37 · 19 · 7 | 42 · 20 · 8 |
| Dientes inventados | 31 | 15 | 14 | 21 | 10 |
| Dientes perdidos | 0 | 0 | 1 | 0 | 0 |
| Coronas dañadas | 1 | 3 | 4 | 5 | 2 |
| Borde entre vecinos, mediana | 0,08 mm | 0,10 mm | 0,10 mm | 0,11 mm | 0,09 mm |
| **Con la lista de dientes:** dientes con su número | 494 (98,2 %) | 502 (99,8 %) | 501 (99,6 %) | 501 (99,6 %) | 503 (100,0 %) |
| … con hueco, enteros bien | 20 | 23 | 22 | 23 | 23 |
| … inventados | 4 | 0 | 0 | 0 | 0 |
| … coronas dañadas | 4 | 5 | 5 | 7 | 5 |

Las mismas 38 arcadas, estropeadas a propósito. Aquí, dientes con su número nada más salir del modelo, sin limpiezas:

| | De | `c2` | `todo` | `firme` | `firme`, 600 épocas |
|---|---:|---:|---:|---:|---:|
| Tal cual | 503 | 480 | 484 | 482 | 495 |
| Con poca encía, a veces solo parte de la arcada | 478 | 365 | 387 | 413 | 429 |
| Otra malla, con menos triángulos | 503 | 476 | 488 | 484 | 492 |
| Superficie alisada | 503 | 477 | 486 | 480 | 494 |
| Ruido de 0,05 mm | 503 | 454 | 460 | 460 | 451 |
| Un 10 % más grande | 503 | 479 | 485 | 476 | 491 |
| Cerrada con su base | 503 | — | 470 | 471 | 486 |
| Girada 20° en planta, a un lado | 503 | — | 462 | 482 | 493 |
| … y al otro | 503 | — | 443 | 471 | 484 |

Estas variantes se hicieron con guiones de prueba que no están en el repositorio.

**La elegida es `firme` a 600 épocas.** Cumple las dos reglas: a 300 pierde 2 dientes tal cual, gana 7 en las que
imitan otro escáner y 49 con la base puesta o girada; y las 600 épocas ganan 53 más. Solo empeora con ruido: 451
dientes en vez de 460.

**Lo que no se ha probado:** la misma receta con otra semilla, así que unos pocos dientes de diferencia no quieren
decir nada; ni cada cambio de `todo` por separado, así que no se sabe cuál ayuda. Y estas 38 arcadas no eran nuevas
para el resto del programa: 11 sirvieron para diseñar la lista de dientes o la frontera entre ellos, y las demás para
medirlas.

## 4 · Sin arcadas de referencia

C3 necesita 18 arcadas de Teeth3DS+ en el disco para saber en qué postura poner un escaneo. El modelo abierto no
necesita ninguna:

1. **El escaneo se pone de frente solo** (`orientacion.marco_de_frente`): hacia dónde muerden los dientes sale
   del borde abierto de la malla, y el delante, de la simetría de la arcada. Así entran también al entrenar.
2. **Se mira dos veces**, tal cual y en el espejo, y se promedia. Con `c2`, una mirada acierta 467 de 503
   dientes; las dos, 480; diez posturas distintas, 479.
3. **Si la malla viene cerrada** no hay borde que diga dónde está la encía. Se mira por los dos lados y se
   queda aquel en el que el modelo está más seguro: acierta el lado en 38 de 38.

Las posturas, el tamaño de los dientes, la licencia y la cita viajan dentro del fichero de pesos. C3 sigue
funcionando igual que antes: con el código nuevo da las mismas etiquetas, vértice a vértice, en las tres arcadas
en las que se ha comprobado.

## 5 · Lo que queda de Teeth3DS+

Ni un dato ni una constante dentro de los pesos. Lo que se decidió mirando a Teeth3DS+ y sigue en el programa:

| Qué | Importa |
|---|---|
| La red y sus ajustes: capas, trozos de 8.192 puntos, tres pasadas, peso de cada clase | Son decisiones, no datos. No se han vuelto a buscar |
| Cómo se juntan los puntos en dientes: tres constantes de `tooth_aggregation` | Cambiarlas no cambia nada en Poseidon3D: 480 de 503 con todas las probadas |
| Cuándo lo que se ve es un diente entero: media corona | La media corona se confirmó en Poseidon3D ([numeración con huecos](numeracion-con-huecos.md)). El tamaño de cada corona sí se ha sacado de Poseidon3D |
| El tercer molar más pequeño que se admite | Sacado de Poseidon3D: 82,6 mm², y no los 69 de Teeth3DS+ |
| El margen con la encía (`--margen-gingival`) | Sus constantes son de Teeth3DS+. Está apagado por defecto |

Al medir, el tamaño con el que se cuenta un diente inventado es el mismo para los dos modelos, el de los bancos
anteriores. Lo que cada uno usa por dentro es suyo.

## 6 · Lo que está cerrado y los criterios

| Parte | Qué es | Qué se sabe de cada arcada |
|---|---|---|
| `cerradas` | Las 39 arcadas numeradas de `test-simple` y `test-complex`, de Poseidon3D. Solo se ha contado qué dientes tienen: nadie las ha convertido ni mirado | El número de cada diente, puesto por un experto |
| `clinica` | 804 arcadas de [Bite2Text](dataset-bite2text.md): pacientes de una clínica italiana, con otro escáner. Son los 376 casos con los que se midió la [mordida](mordida.md) y las 52 arcadas más en las que el informe dice que falta un diente con otro detrás | Qué dientes da por ausentes el informe. Con eso se mira si los números de cada cuadrante **pueden ser**: seguidos desde el incisivo y sin los que faltan |

`clinica` no dice si cada diente está bien, y C3 ya ha pasado por casi toda. Sirve para saber si el modelo aguanta
fuera de Poseidon3D. Su licencia, CC BY-NC-SA, no deja usarla para entrenar algo que se pueda vender, y por eso no
ha servido para elegir nada.

C3 se mide como se usa hoy: sus 18 referencias, el voto de tres y su filtro de terceros molares. Los dos pasan por
la misma cadena, **con la lista de dientes del paciente y sin ella** (`--denticion`).

**¿Es bastante bueno para publicarlo?** Tiene que cumplir los seis:

| | Criterio | Límite |
|---|---|---|
| P1 | Dientes con su número, sin lista | ≥ 90 % |
| P2 | Dientes con su número, con lista | ≥ 95 % |
| P3 | Arcadas con menos de la mitad de los dientes bien, sin lista | ≤ 1 de 39 |
| P4 | Coronas que pierden más del 15 % de su área | ≤ 2 % |
| P5 | Distancia del borde entre vecinos al del experto, mediana | ≤ 0,25 mm |
| P6 | `clinica`, cuadrantes sin nada ausente: números posibles | ≥ 85 % |

Los límites no salen de C3. Son lo mínimo para que alguien de fuera pueda usarlo sin llevarse un disgusto: nueve de
cada diez dientes bien sin ayuda, casi todos con ella, y que no se hunda con otro escáner.

**¿Puede sustituir a C3 por defecto?** Tiene que cumplir los seis de arriba y estos once. No se pide que sea mejor,
sino que no se pierda nada por el cambio:

| | Criterio | Límite |
|---|---|---|
| S1 | Dientes con su número, sin lista | no menos que C3 − 1 % |
| S2 | Dientes con su número, con lista | no menos que C3 − 1 % |
| S3 | Cuadrantes completos enteros bien, sin lista | no menos que C3 − 1 |
| S4 | Cuadrantes con hueco enteros bien, sin lista | no menos que C3 |
| S5 | Dientes inventados, sin lista | no más que C3 |
| S6 | Coronas dañadas, sin lista | no más que C3 + 1 % |
| S7 | Borde entre vecinos, mediana | no más que C3 + 0,05 mm |
| S8 | `clinica`, cuadrantes sin nada ausente: posibles | no menos que C3 − 1 % |
| S9 | `clinica`, cuadrantes con hueco: posibles | no menos que C3 |
| S10 | `clinica`, el resalte coincide con lo que escribieron los clínicos | el límite de [la mordida](mordida.md): más de −0,10 |
| S11 | El escaneo clínico con 14 dientes marcados a ciegas | los 14 con su número y ninguno con menos del 85 % de su corona, como se le pidió a C3 ([§6.22](segmentacion-fdi-escaner.md)) |

Si cumple los P y falla algún S, se publica y C3 sigue por defecto. Si falla un P, no se propone publicarlo. Salga lo
que salga, se escribe.

Se informa, sin que decida: los cuadrantes cortos, los dientes perdidos y partidos, el margen con la encía y si la
lista avisa donde el modelo se equivoca. De esto último hay muy pocos casos para ponerle un límite.

**S11** se mide como lo que usaría cualquiera: se numera el escaneo con `segmentar_fdi.py` y los pesos abiertos, y
`medida` lee de esa carpeta las etiquetas, comprueba que son de los pesos fijados, les pasa las limpiezas y la
frontera al surco, y las compara con la anotación a ciegas con las funciones de `puntua_margen.py`. Sale en la misma
tabla que los otros diez y con la misma regla: si falla, C3 sigue por defecto. Todo se ejecuta desde el mismo commit
(§8).

**Una sola vez.** [`scripts/benchmark_modelo_abierto.py`](../../scripts/benchmark_modelo_abierto.py) no abre estas dos
partes si los pesos no son los de la huella escrita en él, si hay código sin confirmar o si ya se midió.

## 7 · Lo que espero que salga

Escrito antes de abrir nada. Lo que se sabe de estos pesos es poco: numeran enteras las dos arcadas del caso de
ejemplo, 28 de 28 dientes sin lista (C3, 27), y en 20 casos ya vistos de la clínica dan números posibles en 58 de 60
cuadrantes (C3, 59).

| | Modelo abierto | C3 |
|---|---:|---:|
| Dientes con su número, sin lista | 97 % | 95 % |
| Dientes con su número, con lista | 99 % | 98 % |
| Cuadrantes con hueco enteros bien, sin lista | 11 de 14 | 8 de 14 |
| `clinica`, cuadrantes sin nada ausente, posibles | 95-97 % | 97 % |

- **¿Se puede publicar?** Casi seguro que sí.
- **¿Puede sustituir a C3?** Más bien no: le doy una posibilidad entre cuatro. En Poseidon3D debería ganar, pero las
  arcadas con las que aprendió vienen todas del mismo sitio. Lo más fácil es que falle fuera: en S8, S9 o S11.

## 8 · Cómo repetirlo

**El modelo:**

```
uv run python scripts/fetch_poseidon3d.py
~/.venvs/dental-gpu/bin/python scripts/entrena_fdi_abierto.py prepara
~/.venvs/dental-gpu/bin/python scripts/entrena_fdi_abierto.py entrena --receta firme --parte todas \
    --semilla 0 --epocas 600 --version abierto-1 --minutos 28 --reanuda \
    --salida data/processed/a3-checkpoints/fdi-abierto-1.pt
```

| | |
|---|---|
| Pesos | `fdi-abierto-1.pt`, 20.079.679 bytes. No están en el repositorio |
| sha256 | `ccc68919dd70fb38f7e77102a7487ee7dfbd88a478494012a81771108aad920c` |
| Código | `d43f08c`, sin nada por confirmar |
| Arcadas | 157; el sha256 de la lista es `79ce9d49c199f8d90e3031be384a305f3190cde4d4da8a8d2e5971766057ab31` |
| Entrenamiento | Algo más de una hora en una RTX 5070, en tres tandas |
| Entorno | Python 3.13.9, torch 2.11.0+cu128, numpy 2.5.1 |

Repetir la orden da un modelo equivalente, no los mismos pesos: la tarjeta gráfica redondea distinto cada vez.

**La medida,** desde un commit limpio. `ESCANEO.stl` y `LINEA` son el escaneo clínico y su anotación a ciegas, que no
salen de la clínica:

```
uv run python scripts/fetch_poseidon3d.py --evaluacion-final
# con cada modelo: primero --parte cerradas y después --parte clinica
~/.venvs/dental-gpu/bin/python scripts/benchmark_modelo_abierto.py predice --parte cerradas --checkpoint PESOS.pt
~/.venvs/dental-gpu/bin/python scripts/segmentar_fdi.py --escaneo ESCANEO.stl --arcada upper --salida CASO \
    --checkpoint data/processed/a3-checkpoints/fdi-abierto-1.pt
uv run python scripts/benchmark_modelo_abierto.py medida --caso CASO --linea LINEA
```

`--reparte 1/3` hace una arcada de cada tres, para pasar varias a la vez por la tarjeta. Lo que sale de cada una no
depende de las demás.
