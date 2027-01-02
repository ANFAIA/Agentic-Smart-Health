# Un modelo que numera dientes y cuyos pesos se pueden publicar

> **En una frase:** un modelo con la misma red que C3, entrenado desde cero y solo con
> [Poseidon3D](dataset-poseidon3d.md), que es CC BY 4.0.
>
> **Estado (2027-01-02):** la segunda versión, `abierto-2`, **cumple los seis criterios para publicarla y los doce para
> sustituir a C3** (§13), fijados antes y medidos una vez en 201 arcadas que no había visto ningún modelo. Con la lista de
> dientes del paciente acierta 2.683 de 2.698 (99,4 %), y sin ella, 2.623 (97,2 %). Sin la lista se sigue equivocando a menudo
> donde falta un diente, y casi nunca avisa. Con ese resultado, el responsable del proyecto decidió el mismo día publicarlo y
> ponerlo por defecto. **Ya es el de por defecto, y los pesos están publicados** en
> [Hugging Face](https://huggingface.co/lgarbayo/fdi-abierto-2), con licencia CC BY 4.0.
>
> La primera, `abierto-1`, se quedó a un diente del criterio para publicarla (§9). La segunda no aprende de quince arcadas que el
> experto había numerado mal, usa mejor la lista y avisa cuando duda (§10).

De la §2 a la §9, todo es de `abierto-1`.

## 1 · Por qué

[C3](modelo-fdi-escaner-c3.md), el modelo que había por defecto, aprendió de Teeth3DS+, que es CC BY-NC-ND. Sus pesos no se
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
limpiezas de `caso_completo.py` y la frontera al surco. «Bien» es que al menos media corona lleve su número. Estas
cifras sirvieron para elegir y no prueban nada; las buenas están en §9.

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

Esta sección y la siguiente se escribieron antes de abrir nada, y no se han tocado.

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

## 9 · El resultado

Una ejecución, el 2027-01-01, desde `849995d`, con los criterios ya en `develop`. Las arcadas se numeraron en varias
tandas, porque la tarjeta gráfica era compartida; se puntuaron todas a la vez, al final y sin mirar nada antes.

**¿Es bastante bueno para publicarlo? No, por un diente.** Cumple cinco de los seis:

| | Criterio | Límite | Sale | |
|---|---|---|---|---|
| P1 | Dientes con su número, sin lista | ≥ 90 % | 471 de 506 (93,1 %) | cumple |
| P2 | Dientes con su número, con lista | ≥ 95 % | 480 de 506 (94,9 %) | **no cumple** |
| P3 | Arcadas con menos de la mitad bien | ≤ 1 | 1 | cumple |
| P4 | Coronas dañadas | ≤ 2 % | 3 de 506 | cumple |
| P5 | Borde entre vecinos, mediana | ≤ 0,25 mm | 0,10 mm | cumple |
| P6 | `clinica`, sin nada ausente: posibles | ≥ 85 % | 904 de 911 (99,2 %) | cumple |

**¿Puede sustituir a C3? Tampoco, y solo por lo de arriba.** Los once criterios que lo comparan con él los cumple:

| | Criterio | Modelo abierto | C3 | Límite |
|---|---|---:|---:|---:|
| S1 | Dientes con su número, sin lista, de 506 | 471 | 454 | ≥ 449 |
| S2 | … con lista | 480 | 459 | ≥ 454 |
| S3 | Cuadrantes completos bien, de 51 | 48 | 48 | ≥ 47 |
| S4 | Cuadrantes con hueco bien, de 14 | 7 | 4 | ≥ 4 |
| S5 | Dientes inventados | 21 | 46 | ≤ 46 |
| S6 | Coronas dañadas | 3 | 14 | ≤ 19 |
| S7 | Borde entre vecinos, mediana | 0,10 mm | 0,09 mm | ≤ 0,14 mm |
| S8 | `clinica`, sin nada ausente: posibles, de 911 | 904 | 895 | ≥ 886 |
| S9 | `clinica`, con hueco: posibles, de 105 | 61 | 47 | ≥ 47 |
| S10 | `clinica`, el resalte: límite inferior | −0,035 | −0,027 | > −0,10 |
| S11 | Escaneo clínico, dientes marcados a ciegas | 14 de 14 | — | los 14 |

Lo que solo se informa:

| | Modelo abierto | C3 |
|---|---:|---:|
| Con lista: cuadrantes con hueco bien, de 14 | 11 | 8 |
| Cuadrantes cortos bien, sin y con lista, de 13 | 7 y 11 | 6 y 9 |
| Dientes inventados con lista | 8 | 16 |
| Dientes perdidos, sin lista | 1 | 10 |
| Margen con la encía, mediana | 0,98 mm | 1,05 mm |
| La lista avisa donde el modelo se equivoca | 11 de 16 cuadrantes | 20 de 20 |

### Dónde falla

- **En las bocas difíciles.** En las 20 arcadas de `test-simple` acierta 277 de 279 dientes, y todos con la lista. En
  las 19 que los autores eligieron por difíciles, 194 de 227 y 201 con ella (C3, 176 y 180).
- **La lista también estropea.** Arregla 18 dientes y cambia 9 que estaban bien. Cinco, en una arcada en la que el
  modelo había visto un 48 donde solo hay encía; cuatro, en otra con un premolar fuera de la fila. En los dos
  cuadrantes salta el aviso. Sin esos dos fallos P2 se habría cumplido, así que el problema no es solo de los pesos.
- **Se equivoca más callado que C3.** De los 16 cuadrantes que deja mal, 5 no levantan ningún aviso.
- **Una arcada, `000127`, se les cae a los dos.** A los cinco dientes de un lado los dos les dan un número más que el
  experto. Lo que él llama 35 mide 304 mm², casi como el 46 de la misma boca (316), y 99 de cada 100 segundos
  premolares de abajo de Poseidon3D miden menos de 242: parece un molar. Si el experto se equivocó, lo más probable
  es que P2 se cumpliera. Pero eso lo tiene que decir un dentista que no sepa lo que está en juego, y **no cambia el
  resultado**. (Después se ha visto que no es la única: §10.)

### Frente a C3

- **Donde C3 no se hunde, aciertan lo mismo:** 450 y 449 de 473 dientes. La ventaja en Poseidon3D sale de tres
  arcadas en las que C3 acierta 5 dientes de 33 y el modelo abierto 21.
- **Fuera gana en los huecos.** Ninguno de los dos aprendió de escaneos de esa clínica. En 23 de los 105 cuadrantes
  con hueco solo el abierto da números posibles, y en 9 solo C3.
- **Poseidon3D juega en casa:** de ahí aprendió el abierto, y no C3.

### Lo que dicen las fotos

Esto no estaba previsto y no decide nada. El mismo día de la medida llegó [IOP-Compass](https://ditto.ing.unimore.it/iop-compass/)
(CC BY-NC-SA 4.0): las fotos de esos pacientes, con cada diente numerado por un ortodoncista. Donde el informe es claro, coincide con
ellas en 967 de 985 cuadrantes. Y donde no lo es, dicen lo que faltaba por saber. Hay de 399 pacientes, y a 168 les falta algún
diente con otros detrás.

| Cuadrantes con sus números, sin la lista | Modelo abierto | C3 |
|---|---:|---:|
| Completos | 1.069 de 1.097 | 1.077 |
| Con un hueco | **109 de 448** | 74 |

**Donde falta un diente, los dos se equivocan al menos tres veces de cada cuatro.** Son pacientes de ortodoncia: falta un premolar, el
hueco está cerrado, y el modelo cuenta. Donde hay 1 2 3 5 6 7 pone 1 2 3 4 5 6. P6 no lo veía, porque solo mira los cuadrantes a los que
no les falta nada, y S9 solo 105: de los demás, el informe no deja claro qué falta. Por eso hace falta la lista de dientes.

### Lo que esperaba y lo que salió

Me equivoqué en lo importante. Esperaba un 97 % sin lista y un 99 % con ella, y que fallara fuera, en la clínica. Ha ido
al revés: fuera es donde mejor va, y falla en las bocas difíciles de su propio conjunto. Las 38 arcadas con las que se
eligió la receta lo eran menos: C3 acierta en ellas el 95 % y en estas el 90 %. Por eso la cifra de diseño, 503 de 503
con la lista, engañaba.

### Qué queda por decidir

- **Publicarlo a pesar de P2** sería una desviación declarada, como lo fueron C2 y C3. La decide una persona, no esta
  nota.
- **Arreglar la lista** es lo que más daría, pero **ya no hay con qué medirlo**: las 198 arcadas numeradas de
  Poseidon3D están usadas.

## 10 · La segunda versión

`abierto-1` falló por tres cosas que se podían arreglar: aprendió de arcadas mal numeradas, la lista le estropeaba dientes, y
a veces se equivocaba sin avisar. Todo lo de esta sección se ha decidido con arcadas ya usadas, así que sus cifras **no prueban
nada**. Las buenas saldrán del examen de la §11.

### El experto numeró mal quince arcadas

Buscando por qué el modelo cuenta dientes en vez de reconocerlos salió esto: en 15 de las 198 arcadas de Poseidon3D los números
están corridos ([su ficha](dataset-poseidon3d.md), §4). Casi siempre falta un premolar, los demás dientes cerraron el hueco, y el
primer molar se quedó con el 5. Se ve en su tamaño. `abierto-1` aprendió de nueve, y otras seis estaban entre las 39 de su examen.

![La mandíbula 000141 con sus números: 35, 36 y 37 a un lado; 44, 45 y 46 al otro, con los mismos dientes](poseidon3d-mal-numerada.png)

- **Ya no enseñan.** Le decían al modelo que un molar detrás de un solo premolar es un 5: que cuente.
- **El propio modelo lo delata.** En las seis de su examen hay 14 dientes con el número corrido. `abierto-1` no las había visto, y
  a 13 les pone el que les toca por su tamaño. Contaban como fallos suyos.
- **Explican el primer resultado, pero no lo cambian.** En las otras 33 arcadas, `abierto-1` acierta con la lista 424 dientes de
  436 (97,2 %); en estas seis, 56 de 70. Pero esto se ha mirado después de ver la nota, y quitar entonces lo que salió mal no
  vale. Por eso hay otro examen.
- **En el examen nuevo se ha mirado antes**, con la misma regla y sin pasar ningún modelo.

### La lista ya no estropea lo que estaba bien

De los nueve dientes que estropeó la lista, cuatro eran de una de esas arcadas. Los otros cinco, culpa de un 48 que el modelo veía
en la encía. Detrás del último molar la encía sube casi hasta la mordida, y por la altura parecía un diente más; para que
salieran las cuentas, el programa corría a los otros. El modelo ya dudaba de ese 48, pero nadie se lo preguntaba.

Ahora se le pregunta, en dos sitios de `analysis_agents.colocacion`:

- **Lo que el modelo cree que es encía no cuenta como diente**, por alto que esté: cuando de media le da a esa zona más de
  un 12 % de probabilidad de ser encía. A los dientes de verdad les da un 3 %, y solo a uno de cada cien más de un 10 %.
- **Cambiarle el número a un diente cuesta más cuanto más cree el modelo en otro.** Antes que correr cinco dientes de los
  que está seguro, quita el trozo del que dudaba.

Las mismas etiquetas de `abierto-1` en las 39 arcadas con las que se midió, con la lista de antes y con la de ahora:

| | Antes | Ahora | Solo las 33 bien numeradas |
|---|---:|---:|---:|
| Dientes con su número, sin lista | 471 de 506 | igual | 425 de 436 |
| Dientes con su número, con lista | 480 | **492** | 424 → 431 |
| … en las arcadas a las que les falta alguno | 172 de 198 | 184 | 116 → 123 de 128 |
| Dientes que estaban bien y la lista estropea | 9 | 1 | 5 → 0 |
| Dientes inventados, con lista | 8 | 1 | 5 → 0 |

**Una lista con un error hace menos daño que antes.** Si da por ausente un diente que está, los demás quedan bien en 255 de 306
cuadrantes, los mismos que sin lista; antes, en 230. Si le sobra uno que ya no está, en 70 de 83; antes, en 68. Avisa siempre. Se
ha probado con las etiquetas de cuatro modelos de diseño, en arcadas que no habían visto.

Para C3 no cambia nada: no dice lo seguro que está, y con él la lista hace lo mismo que cuando se
[midió](numeracion-con-huecos.md). Con sus etiquetas de las 198 arcadas sale lo mismo, vértice a vértice.

### Avisa cuando duda

Un cuadrante puede estar mal y cuadrar con la lista. Ahora salta además un aviso, con lista o sin ella, en dos casos
(`denticion.dudas`): si el modelo le da a un diente menos de un 60 % de probabilidad de llevar el número que le ha puesto, o si
un diente mide más de 1,8 veces lo normal en esa boca, porque serán dos.

| Cuadrantes de las 39 arcadas, sin lista al numerar | Antes | Ahora, con los mismos pesos | Ahora, con dos entrenamientos |
|---|---:|---:|---:|
| Está mal, y avisa | 11 de 16 | 15 de 16 | 14 de 16 |
| Está bien, y avisa | 1 de 54 | 2 de 54 | 3 de 54 |

El 60 % es el límite más alto con el que no avisa de más de uno de cada veinte cuadrantes que están bien del todo.

Estos límites y los de la lista viajan dentro del fichero de pesos, porque dependen del modelo.

### Los pesos

- **Aprende de 181 arcadas.** De las 157 de antes, las 148 bien numeradas; y las 33 de las difíciles, que ya no sirven para medir.
  Siguen fuera las dos del caso de ejemplo.
- **La receta es la misma**, `firme` con 600 épocas.
- **Son dos entrenamientos que opinan juntos**, con las semillas 0 y 1: se hace la media de lo que cree cada uno. Ayuda un poco,
  lo que pedía la regla. Se probó con las 157 de antes: en las 39 difíciles, sumando sin lista y con ella, sueltos aciertan 963 y
  969 dientes de 1.012, y juntos 973. En las mismas mallas estropeadas a propósito (con poca encía, con ruido, con otros
  triángulos), 2.270 y 2.235 de 2.513, y juntos 2.280. Para que numerar no tarde el doble, cada uno mira el escaneo dos veces en vez
  de tres, y entonces son 969.

Con esa pareja de prueba y todo lo de esta sección, en las 33 arcadas bien numeradas del primer examen:

| | Dientes con su número |
|---|---:|
| Sin lista | 426 de 436 |
| Con lista | 434 |
| … en las once arcadas a las que les falta alguno | 126 de 128 |

**De los pesos que se congelan no hay una cifra así.** Han aprendido de todas las arcadas bien numeradas que había. Lo único que se
puede mirar son las quince mal numeradas, que no han visto:

| Dientes a los que le ponen el número que les toca por su tamaño, sin lista | Los pesos congelados | C3 |
|---|---:|---:|
| Los de detrás de un premolar que falta, que el experto corrió | **38 de 39** | 23 |
| Los de detrás de una muela de leche, que el experto corrió al revés | 9 de 15 | 14 |

Es lo que se buscaba: que reconozca un molar en vez de contar. Pero son arcadas elegidas por lo claro que se ve ahí el tamaño, del
mismo conjunto, así que tampoco prueba nada. Y numeran enteras las dos del caso de ejemplo, 28 dientes de 28.

### Lo que se ha probado y no entra

- **Otro modelo que mire cada diente por separado**, como el de la
  [§6.11 a §6.13 de la nota de C3](segmentacion-fdi-escaner.md). Allí quitaba dientes inventados y también alguno bueno. Aquí, con la
  lista, queda un diente inventado en 39 arcadas, y se equivocaba de número en los mismos dientes que el grande. No se ha
  entrenado.
- **Corregir el número por la anchura y el área de los dientes, sin lista.** De unos 4.300 dientes arregla y estropea casi los
  mismos: tres más o tres menos, según los pesos que se le den.
- **Llamar molar al «5» tan grande como su 6.** Es la regla que encuentra las arcadas mal numeradas. En lo que pone C3 arregla 21
  dientes y estropea 9; en lo que pone el abierto no arregla ninguno.
- **Quitar sin lista lo que el modelo cree que es encía.** Se lleva 21 de 77 dientes inventados y 14 buenos.

## 11 · El examen nuevo y los criterios

Esta sección y la siguiente se han escrito antes de pasar ningún modelo por el examen.

| Parte | Qué es | Qué se sabe de cada arcada |
|---|---|---|
| `examen` | 201 arcadas de [IOSLandmarks-1k](dataset-ioslandmarks.md), de la Universidad de Granada, con 2.698 dientes. A 107 les falta alguno; en el primer examen, a 17 de 39 | El número de cada diente. No dicen quién lo puso |
| `clinica` | 802 arcadas de Bite2Text: las mismas que la primera vez (§6), menos dos. C3 no se vuelve a pasar: valen sus números de entonces | Qué dientes da por ausentes el informe |

**El examen no es fácil a propósito.** Otra boca, otro país y otro escáner que no se dice, y más de la mitad de las arcadas
con dientes que faltan. Su licencia no deja usarlo para hacer el modelo, y no se ha usado: no ha entrenado, no ha elegido
nada y no ha fijado ninguna constante.

⚠️ **`clinica` ya no es nueva.** Con ella se midió `abierto-1`. No se ha elegido nada mirándola, pero lo que se sabe de ella
es que iba bien. Faltan las dos de `F4748`: sus dos ficheros están cambiados, el de arriba es el de abajo, y lo dicen sus autores
en la cuarta versión. Quince de las 802 son de pacientes reservados para medir el solapamiento de la
[mordida](mordida.md). Aquí solo se numeran, y son una sola arcada de cada uno, de la que no sale ninguna mordida.

**¿Es bastante bueno para publicarlo?** Los mismos seis criterios que la primera vez, con los mismos límites:

| | Criterio | Límite |
|---|---|---|
| P1 | Dientes con su número, sin lista | ≥ 90 %: 2.429 de 2.698 |
| P2 | Dientes con su número, con lista | ≥ 95 %: 2.564 |
| P3 | Arcadas con menos de la mitad de los dientes bien, sin lista | ≤ 2,5 %: 5 de 201 |
| P4 | Coronas que pierden más del 15 % de su área | ≤ 2 % |
| P5 | Distancia del borde entre vecinos al del experto, mediana | ≤ 0,25 mm |
| P6 | `clinica`, cuadrantes sin nada ausente: números posibles | ≥ 85 % |

**¿Puede sustituir a C3 por defecto?** Tiene que cumplir los seis de arriba, los mismos once de la §6, con C3 medido en el mismo
examen, y uno nuevo, para que las arcadas fáciles no tapen a las difíciles:

| | Criterio | Límite |
|---|---|---|
| **P7** | Dientes con su número, con lista, solo en las arcadas a las que les falta alguno | ≥ 95 %: 1.281 de 1.348 |

`abierto-1` no habría pasado P7: 172 de 198, un 87 %. De los once cambia uno, S3, que pedía «no menos que C3 − 1» de 51
cuadrantes completos: ahora son 227, y se pide no menos que C3 − 1 %.

**P7 se propuso como requisito para publicar, y antes de abrir el examen se dejó solo para sustituir a C3.** Los dos intentos se
tienen que medir con la misma vara: pedir más al segundo sería cambiarla. Y donde hace falta más seguridad es al ponerlo a numerar
los casos en lugar de C3. Publicarlo queda así más fácil de lo que se había propuesto, e igual de difícil que la primera vez. A
cambio, si P7 no llega al 95 %, la ficha del modelo lo dirá en lo primero: cuánto acierta en bocas a las que les falta algún
diente.

Si cumple los seis primeros y falla algo de lo demás, se propone publicarlo y C3 sigue por defecto. Si falla uno de los seis, no se
propone. Salga lo que salga, se escribe. Y **si falla, no hay tercer intento** sin que lo decida antes el responsable del
proyecto.

**Se informa sin que decida** lo mismo que la primera vez, y dos cosas más de `clinica`. En cuántos cuadrantes salta el aviso. Y
si los números son los que puso un ortodoncista sobre las fotos de esos mismos pacientes (§9). Tampoco ellas se usan más que para
medir. Los dientes de leche y los implantes llevan ahí el número del permanente.

**Una sola vez.** [`scripts/benchmark_modelo_abierto.py`](../../scripts/benchmark_modelo_abierto.py) no abre el examen si los
pesos no son los de la huella escrita en él, si las arcadas no son las fijadas, si hay código sin confirmar o si ya se
midió.

## 12 · Lo que espero que salga

Escrito sin haber pasado ningún modelo por el examen. La otra vez fui demasiado optimista (§9). Ahora las cifras de diseño son
mejores, pero salen otra vez de arcadas ya usadas, del mismo conjunto del que aprendió el modelo.

| | Espero | Límite |
|---|---|---|
| P1 · sin lista | 93 %, entre 90 y 96 | 90 % |
| P2 · con lista | 97 %, entre 95 y 98,5 | 95 % |
| P3 · arcadas con menos de la mitad bien | 3, entre 1 y 7 | 5 |
| P7 · con lista, donde falta algún diente; solo para sustituir a C3 | 95,5 %, entre 92 y 98 | 95 % |

- **Publicarlo se juega sin la lista, en P1 y en P3.** Uno de cada tres cuadrantes tiene un hueco, casi el doble que entonces, y sin
  la lista es donde el modelo cuenta en vez de reconocer.
- **Con la lista, P2 tendría que pasar,** aunque es el que falló la otra vez, y por un diente.
- **P4, P5 y P6, sin sustos:** a `abierto-1` le sobraba margen en los tres.
- **Sustituir a C3 se juega en P7.** En las 33 arcadas bien numeradas del primer examen sale un 98 %, pero ahí solo son once bocas
  con dientes que faltan. Ahora son 107, de otro escáner.
- **¿Se podrá publicar?** Dos posibilidades de cada tres, más o menos. Cuando P7 también contaba para eso, puse la mitad.
  **¿Y sustituir a C3?** Una de cada tres, como antes.

## 13 · El resultado de la segunda

Una ejecución, el 2027-01-02, desde `c961e4f`, con los criterios ya en `develop`. Las arcadas se numeraron en varias tandas y se
puntuaron todas a la vez, al final y sin mirar nada antes.

**¿Es bastante bueno para publicarlo? Sí.** Cumple los seis:

| | Criterio | Límite | Sale | |
|---|---|---|---|---|
| P1 | Dientes con su número, sin lista | ≥ 90 % | 2.623 de 2.698 (97,2 %) | cumple |
| P2 | Dientes con su número, con lista | ≥ 95 % | 2.683 de 2.698 (99,4 %) | cumple |
| P3 | Arcadas con menos de la mitad bien, sin lista | ≤ 5 | 1 | cumple |
| P4 | Coronas dañadas, sin lista | ≤ 2 % | 8 de 2.698 | cumple |
| P5 | Borde entre vecinos, mediana | ≤ 0,25 mm | 0,07 mm | cumple |
| P6 | `clinica`, sin nada ausente: posibles | ≥ 85 % | 900 de 907 (99,2 %) | cumple |

**¿Puede sustituir a C3? También.** Cumple los otros doce:

| | Criterio | `abierto-2` | C3 | Límite |
|---|---|---:|---:|---:|
| **P7** | Con lista, donde falta algún diente, de 1.348 | 1.335 (99,0 %) | 1.308 | ≥ 95 % |
| S1 | Dientes con su número, sin lista, de 2.698 | 2.623 | 2.504 | ≥ 2.477 |
| S2 | … con lista | 2.683 | 2.652 | ≥ 2.625 |
| S3 | Cuadrantes completos bien, de 227 | 219 | 219 | ≥ 217 |
| S4 | Cuadrantes con hueco bien, de 138 | 88 | 48 | ≥ 48 |
| S5 | Dientes inventados | 62 | 106 | ≤ 106 |
| S6 | Coronas dañadas | 8 | 49 | ≤ 76 |
| S7 | Borde entre vecinos, mediana | 0,07 mm | 0,06 mm | ≤ 0,11 mm |
| S8 | `clinica`, sin nada ausente: posibles, de 907 | 900 | 895 | ≥ 886 |
| S9 | `clinica`, con hueco: posibles, de 105 | 64 | 47 | ≥ 47 |
| S10 | `clinica`, el resalte: límite inferior | −0,047 | −0,028 | > −0,10 |
| S11 | Escaneo clínico, dientes marcados a ciegas | 14 de 14 | — | los 14 |

**La medida no cambiaba nada por sí sola.** Lo decidió el responsable del proyecto ese mismo día, con las dos cosas: se publica y
pasa a ser el de por defecto de `segmentar_fdi.py`. Lo que se midió antes con C3 se queda como está, y los programas que lo
midieron lo nombran a él.

### Dónde falla

- **⚠️ Sin la lista, en pacientes de ortodoncia se sigue equivocando donde falta un diente, y casi nunca avisa.** En la clínica, con
  los números que un ortodoncista puso sobre las fotos, acierta 170 de 448 cuadrantes con hueco (`abierto-1`, 109; C3, 74). De los 305
  cuadrantes que deja mal, avisa en 26. En el examen avisaba en 58 de 62, pero allí el aviso contaba con la lista. **Con huecos hay que
  darle la lista.**
- **Con la lista quedan 15 dientes mal**, en siete arcadas. Siete son de una sola, `01_8ed402361a57_lower`. En las siete salta el aviso.
- **La lista ya no estropea ninguno.** Arregla 60. A `abierto-1` le estropeaba 9.
- **Con la lista daña más coronas que sin ella:** 24 en vez de 8 pierden más del 15 % de su área. C3, 54 y 49.
- **El borde con la encía es peor que el de C3:** se separa del experto 0,91 mm, mediana, y 0,65 el de C3. Marca como diente el 32 % de
  la encía; C3, el 24 %. No había criterio para esto. El programa tiene un [paso aparte](segmentacion-fdi-escaner.md) para el margen,
  apagado por defecto.
- **En los cuadrantes completos no gana:** 219 y 219 en el examen, y 1.071 y 1.077 de 1.097 en la clínica.

### Frente a C3

Sin la lista, `abierto-2` acierta 140 dientes que C3 falla, y C3, 21 que falla él. Con la lista, 36 y 5. Ninguno de los dos había visto
escaneos de ese conjunto ni de esa clínica.

### Lo que esperaba y lo que salió

Esta vez me quedé corto: las cuatro cifras que escribí en la §12 salieron mejor que lo más optimista del margen, o en su borde.

| | Esperaba | Sale |
|---|---|---:|
| P1 | 93 %, entre 90 y 96 | 97,2 % |
| P2 | 97 %, entre 95 y 98,5 | 99,4 % |
| P3 | 3, entre 1 y 7 | 1 |
| P7 | 95,5 %, entre 92 y 98 | 99,0 % |

### Lo que no dice

- **La lista del examen es la del experto, entera y sin errores.** La de un paciente sale de sus informes, y puede traerlos (§10).
- **Nadie dice quién numeró el examen** ([su ficha](dataset-ioslandmarks.md)).
- **No es una validación clínica.** Son escaneos de dos conjuntos públicos y uno de una clínica.
- **El examen está gastado.** Para otra versión quedan sin abrir las reservas de IOSLandmarks-1k.

## 14 · Cómo repetirlo

**El modelo:**

```
uv run python scripts/fetch_poseidon3d.py
uv run python scripts/fetch_poseidon3d.py --evaluacion-final
~/.venvs/dental-gpu/bin/python scripts/entrena_fdi_abierto.py prepara
# dos veces, con las semillas 0 y 1
~/.venvs/dental-gpu/bin/python scripts/entrena_fdi_abierto.py entrena --receta firme --parte con-test \
    --semilla 0 --epocas 600 --minutos 28 --reanuda --salida SEMILLA-0.pt
~/.venvs/dental-gpu/bin/python scripts/entrena_fdi_abierto.py cierra SEMILLA-*.pt --version abierto-2 \
    --salida data/processed/a3-checkpoints/fdi-abierto-2.pt
```

| | |
|---|---|
| Pesos | `fdi-abierto-2.pt`, 40.163.483 bytes. No están en el repositorio: se descargan de [Hugging Face](https://huggingface.co/lgarbayo/fdi-abierto-2) |
| sha256 | `278b3fd95518e30db1ca6ba2bcfaddc58a8d7c4fdb4562b0ed316c1afe1161b8` |
| Código | `a3fb6f6`, sin nada por confirmar |
| Arcadas | 181; el sha256 de la lista es `a041471b863afc476e231cbad527098d3289b7099a703728064300630bb184ee` |
| Entrenamiento | Dos de algo más de una hora en una RTX 5070, en tandas de media |
| Entorno | Python 3.13.9, torch 2.11.0+cu128, numpy 2.5.1 |

**La medida,** desde un commit limpio. `ESCANEO.stl` y `LINEA` son los de la §8:

```
uv run python scripts/fetch_ioslandmarks.py --parte examen
# `examen`, con los dos modelos; `clinica`, solo con el abierto
~/.venvs/dental-gpu/bin/python scripts/benchmark_modelo_abierto.py predice --parte examen --checkpoint PESOS.pt
~/.venvs/dental-gpu/bin/python scripts/segmentar_fdi.py --escaneo ESCANEO.stl --arcada upper --salida CASO \
    --checkpoint data/processed/a3-checkpoints/fdi-abierto-2.pt
uv run python scripts/benchmark_modelo_abierto.py medida --caso CASO --linea LINEA
```

La medida entera son unas tres horas de tarjeta, que se pueden repartir en tandas, y unos 40 minutos de procesador.
