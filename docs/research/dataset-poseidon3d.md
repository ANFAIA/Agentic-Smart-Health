# Dataset — Poseidon3D (arcadas con dientes que faltan, numeradas)

> **Estado (2027-01-01):** descargado de Zenodo y convertido, con el lado de las etiquetas
> corregido (§4). **Ya no queda ninguna arcada sin usar**: las 159 abiertas sirvieron para la
> numeración con huecos y para entrenar el [modelo abierto](modelo-fdi-abierto.md), y las 40 de los
> dos `test` de los autores, para medirlo una vez. La segunda versión del modelo aprende también de
> ellas. Nada de él está versionado.

## 1. Identidad

- **Nombre:** Poseidon3D, de Tibor Kubík y Michal Španěl (Universidad Técnica de Brno y TESCAN
  3DIM).
- **Fuente:** <https://zenodo.org/records/15608906>. La ficha usa como DOI el del artículo.
- **Contenido:** 200 arcadas en STL de texto, una por caso: 88 maxilares y 112 mandíbulas. El
  artículo dice 122 mandíbulas, que no suma 200; contadas en el fichero son 112.
- **Etiquetas:** una región por cara, y qué posición de la arcada ocupa cada región. Las hizo
  un clínico y se refinaron después.
- **Por qué interesa:** los autores eligieron las arcadas por tener piezas ausentes,
  apiñamiento o terceros molares. Es justo donde falla nuestra numeración
  ([`numeracion-con-huecos.md`](numeracion-con-huecos.md)).

## 2. Licencia

**CC BY 4.0** en la ficha de Zenodo. Permite entrenar, publicar los pesos y usarlos
comercialmente, citando la fuente. Es la diferencia con Teeth3DS+ (CC BY-NC-ND) y con
Bite2Text (CC BY-NC-SA).

**Cita obligatoria:** T. Kubík y M. Španěl, *LMVSegRNN and Poseidon3D: Addressing Challenging
Teeth Segmentation Cases in 3D Dental Surface Orthodontic Scans*, Bioengineering 11(10), 1014,
2024. doi:10.3390/bioengineering11101014

## 3. Copia local (fuera del repositorio)

`scripts/fetch_poseidon3d.py` lo baja a `data/raw/poseidon3d/`, comprueba la huella y convierte
cada arcada a npz en `data/processed/poseidon3d-npz/`, sin extraer los 9 GB de texto.

| Fichero | Tamaño | SHA-256 |
|---|---:|---|
| `poseidon3d.zip` | 1,03 GB | `9b53515f841c63faf0a910066600094b7b7be387cea4cfd09a8786c28333440f` |

⚠️ **Las etiquetas vienen en `pickle`.** Abrir un pickle ajeno puede ejecutar código. Los 1.362
se revisaron sin abrirlos y no piden importar nada; aun así el script usa un cargador que
rechaza cualquier clase.

## 4. Lo que se ha medido sobre él, sin ningún modelo

- **Numeración.** La posición 1 es el 18 (o 48) y la 16 el 28 (o 38). Coincide cara a cara con
  el código FDI en todos los casos que traen los dos.
- ⚠️ **La derecha y la izquierda están cambiadas.** Con el número que traen, 158 de las 159
  arcadas abiertas y numeradas son la imagen en el espejo de una boca; solo `000117` está bien. El
  código FDI y la posición coinciden entre sí, así que comparándolos no se ve: hay que mirar hacia
  dónde gira el arco. Se comprueba con el área con signo que encierra (`giro` en el script): la más
  dudosa mide 60 mm² y la mediana, 1.001. No se puede saber si lo que está al revés es la malla o el
  número. Para usarlas da igual, porque el espejo de una boca es otra boca posible, y el script
  cambia de lado el número. **Entrenar con las etiquetas originales enseñaría a un modelo a
  confundir los lados.**
- ⚠️ **En 15 arcadas el experto corrió los números.** Casi siempre falta un premolar, los demás dientes han cerrado el
  hueco y quien numeró siguió contando: llama 5 al primer molar y 6 al segundo. En la mandíbula `000141` se ve en la
  misma boca: un lado lleva 35, 36 y 37, y el otro, con los mismos tres dientes, 44, 45 y 46. En tres pasa al revés:
  una muela de leche en el sitio del 5 lleva el 6, y el primer molar, el 7.
  - **Las señala su tamaño** (`numeros_imposibles`). Visto desde la mordida, un premolar ocupa algo más de la mitad que
    el 6 de su boca; una muela de leche, hasta 0,87, y estos molares, 0,9 o más. Y un 6 ocupa lo mismo que su 7, no
    menos de 0,75.
  - **Son** `000011`, `000021`, `000124`, `000136`, `000144`, `000155` y `999988` de arriba, y `000009`, `000049`,
    `000125`, `000127`, `000141`, `000142`, `000160` y `000168` de abajo. Se ven claras al dibujarlas, pero no las ha
    visto ningún dentista.
  - **Entrenar con ellas enseña a contar dientes**, así que el modelo abierto ya no aprende de ellas. Seis estaban entre
    las 39 de su [primer examen](modelo-fdi-abierto.md).

  ![La mandíbula 000141 con sus números: 35, 36 y 37 a un lado; 44, 45 y 46 al otro, con los mismos dientes](poseidon3d-mal-numerada.png)

- **Dos arcadas no traen número de pieza** (000017 y 000023): sus dientes están separados pero
  no numerados. Quedan fuera de cualquier medida de numeración.
- **Todas las mallas vienen cerradas con un zócalo**: el escaneo prolongado en una falda
  vertical hasta una base plana, como un modelo de ortodoncia. Nuestro pipeline espera el
  escaneo abierto por la encía y saca de ese borde hacia dónde muerden los dientes. Con el
  zócalo puesto, el eje oclusal salía al revés en 10 de 159 arcadas; al quitarlo, en ninguna.
  `carga` devuelve el escaneo sin él. Se detecta solo por geometría.
- **Cuadrantes**, contando como hueco una pieza de la 1 a la 7 que falta con otra detrás:

| Partición de los autores | Arcadas numeradas | Completos | Con hueco | Cortos por detrás |
|---|---:|---:|---:|---:|
| `train` | 149 | 161 | 94 | 43 |
| `validation` | 10 | 9 | 6 | 5 |
| `test-simple` y `test-complex` (abiertas el 2027-01-01) | 39 | 51 | 14 | 13 |
| **Total** | **198** | **221** | **114** | **61** |

## 5. Reglas de uso

- Las 40 arcadas de `test-simple` y `test-complex` se abrieron el 2027-01-01 para medir **una sola
  vez** el [modelo abierto](modelo-fdi-abierto.md). Ya no prueban nada nuevo sobre numerar o separar
  dientes, y su segunda versión se entrena también con las 33 que están bien numeradas. El script sigue sin
  convertirlas si no se le pide con `--evaluacion-final`.
- Las 159 restantes ya se usaron para la numeración con huecos: 53 para diseñar el método y 106 para
  medirlo una vez ([`numeracion-con-huecos.md`](numeracion-con-huecos.md) §7). También están gastadas para la
  frontera entre dientes ([`dientes-partidos.md`](dientes-partidos.md)). Con 157 de ellas, y el
  lado corregido, se ha entrenado el modelo abierto; las otras dos, `000101` y `000128`, son las del caso de
  ejemplo.
- No hay datos que identifiquen a nadie: solo mallas y números de caso.
- Las imágenes `ejemplo-*` del README ([`docs/assets/visor/`](../assets/visor/)) y las de `uos-viewer` son de un paciente simulado hecho con las arcadas `000128` y `000101` ([`registro-simulado.md`](registro-simulado.md) §2). Llevan la cita de §2 y dicen que están modificadas. También sale de aquí, de la `000013`, la de [`dientes-partidos.md`](dientes-partidos.md).
