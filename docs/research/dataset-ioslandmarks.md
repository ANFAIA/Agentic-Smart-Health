# Dataset — IOSLandmarks-1k (1.214 arcadas numeradas, solo para examinar)

> **Estado (2027-01-02):** descargado de Zenodo, revisado y repartido. Sirve para **medir** modelos que
> numeran dientes, nunca para hacerlos (§2). El `examen` ya está usado, con [el segundo modelo
> abierto](modelo-fdi-abierto.md) y con C3; las reservas siguen cerradas. Nada de él está versionado.

## 1. Identidad

- **Nombre:** IOSLandmarks-1k, de José Rodríguez-Ortega, Francisco Pérez-Hernández y Siham Tabik
  (Universidad de Granada), con el apoyo de la empresa Nemotec.
- **Fuente:** <https://zenodo.org/records/17281325>, doi:10.5281/zenodo.17281325.
- **Contenido:** 1.214 arcadas, 604 de arriba y 610 de abajo, de 783 pacientes. A 335 les falta algún diente
  sin contar los terceros molares, y 331 traen terceros molares. Los autores dicen que esos dientes faltan en
  la boca, no que los hayan borrado.
- **Etiquetas:** el número de cada diente, triángulo a triángulo, y cinco puntos por diente.
- **Quién puso los números: no lo dicen.** Ni la ficha de Zenodo ni la versión del artículo en arXiv
  ([2501.13073](https://arxiv.org/abs/2501.13073)) cuentan quién los puso, cuántas personas ni si alguien los
  revisó. La versión de la revista no se ha podido leer. Tampoco dicen con qué escáner se hicieron, y del
  tratamiento de las mallas, solo que se les quitaron los defectos corrientes.

## 2. Licencia, y por qué solo sirve para examinar

**CC BY-NC 4.0.** Se puede usar en investigación citando a los autores, y no se puede vender. Ellos llaman «no
comercial» al uso sin ventaja comercial directa ni indirecta.

El [modelo abierto](modelo-fdi-abierto.md) tiene que poder usarlo cualquiera, también para vender. Por eso de aquí no
sale nada que acabe dentro de él: **no entrena, no elige la receta y no fija ninguna constante.** Solo dice cuánto
acierta. Quien quiera usarlo para otra cosa, que hable con los autores.

**Cita obligatoria:** J. Rodríguez-Ortega, F. Pérez-Hernández y S. Tabik, *CHaRM: Segmentation-Free Deep Learning
Methodology for Accurate 3D Landmark Detection on Complex Intraoral Scans*, Expert Systems with Applications, 134592,
2026.

## 3. Copia local (fuera del repositorio)

Los ficheros están en `data/raw/ioslandmarks-1k/`.
[`scripts/fetch_ioslandmarks.py`](../../scripts/fetch_ioslandmarks.py) comprueba su huella, lee cada malla del zip
sin extraerlo y deja en `data/processed/ioslandmarks-npz/` la revisión de los números y las arcadas de la parte que
se le pida, en el mismo formato que las de [Poseidon3D](dataset-poseidon3d.md).

| Fichero | Tamaño | SHA-256 |
|---|---:|---|
| `meshes.zip` | 2,40 GB | `017f81b22dd76bc1ebf5b41087fc43642ca20a620bba31e3c403476d696934e7` |
| `annotations.zip` | 5,4 MB | `85a19dacb7cb13fc348af3f2608950c5ad4eaf6dbf753d77df50ae5ba3c762ec` |

⚠️ **Los ficheros no son de fiar**, como cualquier descarga. El conjunto trae un programa en Python, que no se ejecuta.
Las mallas son XML, y un XML puede traer trampas: se rechaza el que declare entidades, y cada bloque comprimido se
abre con su tamaño máximo por delante.

## 4. ¿Son de fiar los números? Solo con geometría

Antes de pasar ningún modelo se han revisado las 1.214 (`revisa`, en el mismo script). Una arcada se descarta si
cumple una de estas reglas:

| Regla | Descartadas |
|---|---:|
| El fichero no se puede leer: guarda los datos de otra manera que los demás | 1 |
| Los dientes de la malla, los de los puntos y los del nombre del fichero no son los mismos | 3 |
| Los puntos de un diente caen a más de 1,5 mm de él, de media | las 3 de antes |
| Un número está en dos sitios: el segundo trozo mide más del 10 % del primero y más de 5 mm² | 0 |
| Los números no van en orden a lo largo del arco: uno queda más de 5 mm por detrás del que le sigue | 0 |
| La derecha y la izquierda están cambiadas, como en Poseidon3D | 0 |
| No se encuentra el arco, o no mide lo que una boca en milímetros | 0 |
| Al quitar la base se pierde más del 1 % de la corona | 2 |
| El tamaño no es el del número: un 5 tan grande como su 6, por ejemplo | 21, una de ellas de las de antes |
| **En total** | **26 de 1.214** |

Salvo por el tamaño, los números están más limpios que los de Poseidon3D: ningún diente tiene un segundo trozo de más de
0,6 mm², y cada uno queda por delante del siguiente en todas las arcadas. Los 10 %, 5 mm² y 5 mm salieron de allí, donde un
canino fuera de la fila queda 4,5 mm por detrás.

**La regla del tamaño** se añadió el mismo día, al ver que en Poseidon3D hay arcadas con el número corrido
([su ficha](dataset-poseidon3d.md), §4). Visto desde la mordida, un premolar ocupa algo más de la mitad que el 6 de su boca.
Se descarta la arcada si un 4 o un 5 ocupa 0,9 veces lo que el 6 o más, y si un 6, donde falta el 5, ocupa menos de 0,75 de lo que
ocupa su 7. Los límites salen de Poseidon3D. Al dibujar las 21 se ve lo que pasa: en unas el primer molar lleva el 5, en
otras hay tres premolares seguidos y el tercero lleva el 6, y en otras el 6 es una muela de leche.

Las reglas se escribieron antes de mirar las arcadas, y dos se cambiaron después, sin pasar ningún modelo. La del tamaño
comparaba solo con el 6 de la boca entera; al ver las diez primeras se añadió el de su mismo lado. Y el ancho máximo de una boca
estaba en 90 mm y dejaba fuera 27 mandíbulas y maxilares grandes, casi todos con terceros molares. Solo tenía que detectar un
fichero en otra unidad, así que se subió a 150: quitar las bocas grandes haría el examen más fácil.

⚠️ **Esto no dice que los números sean los buenos.** Dice que están en orden, en su lado, cada uno en un sitio, y que no hay
un molar entre los premolares. Si alguien confundió el 4 con el 5, aquí no se ve.

**Las mallas vienen cerradas con una base**, como las de Poseidon3D. Es la mitad de la superficie, y se quita igual que
allí: solo por geometría, sin mirar los números. Se encuentra en todas. Lo que queda es el escaneo, con una banda estrecha de
encía; de las 16 que se han mirado, solo una trae paladar.

## 5. El reparto

Por paciente, para que las dos arcadas de una boca no acaben en partes distintas. El orden sale de un sha256 del
identificador del paciente. Los pacientes con alguna arcada a la que le falta un diente se reparten por igual entre el
examen y las dos reservas, y cada parte se completa con pacientes sin nada ausente hasta unas 200 arcadas (`reparto`).

| Parte | Arcadas | Con dientes que faltan | Dientes | Para qué | sha256 de la lista |
|---|---:|---:|---:|---|---|
| `lectura` | 16 | 6 | 221 | Comprobar que se leen bien | `f0406a4a…` |
| `examen` | 201 | 107 | 2.698 | Medir una vez la segunda versión del modelo abierto | `ecedb652…` |
| `reserva-1` | 201 | 99 | 2.725 | Cerrada | `927011f4…` |
| `reserva-2` | 201 | 104 | 2.730 | Cerrada | `7e746274…` |
| `resto` | 569 | 0 | 8.189 | Cerrada. Solo bocas a las que no les falta nada | `16652687…` |

En el examen hay 128 pacientes. De sus 402 cuadrantes, 227 están completos, 138 tienen un hueco con dientes detrás y a 37 les
faltan los del fondo. Solo se han mirado las 16 de `lectura` y las 21 que descarta el tamaño.

**Por qué 200.** Los fallos van por bocas: una arcada que sale mal se lleva varios dientes. Con lo que varían las 39 del primer
examen, 200 arcadas dan el acierto con la lista con un error típico de 0,8 puntos, y de 1,6 en las que tienen dientes que
faltan. Con 39 eran 1,7 y 4. Y el modelo de hoy tarda un minuto por arcada: 200 es lo que cabe en una tarde compartiendo la
tarjeta.

## 6. Reglas de uso

- **Solo para medir** (§2), y una vez cada parte. Antes de abrir una, el modelo y los criterios tienen que estar fijados.
- `reserva-1` y `reserva-2` son para los modelos que vengan. El script no las convierte: hay que añadirlas a mano, y
  eso se ve en el diff.
- No trae nada que identifique a nadie: mallas y un código al azar por paciente.
- Ninguna malla ni imagen de ellas se sube a ningún sitio.
