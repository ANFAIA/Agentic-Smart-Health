# Dataset — CBCT y escaneos de la misma boca (figshare 26965903)

> **Estado (2027-01-01):** doce personas abiertas, las de diseño de
> [`registro-en-personas.md`](registro-en-personas.md). Otras cien están sorteadas para medir una vez, y
> las 139 que quedan, en reserva. Nada de él está versionado.

## 1. Identidad

- **Nombre:** *3D multimodal dental dataset based on CBCT and oral scan*, de Xiang Li.
- **Fuente:** <https://doi.org/10.6084/m9.figshare.26965903.v3> (figshare, versión 3, septiembre de
  2024). Son 15 zip, 58,7 GB.
- **Contenido:** de cada persona, un CBCT en NIfTI y cuatro STL: la arcada de arriba, la de abajo y los
  dos trozos de mordida con los que el escáner las colocó. Las dos arcadas vienen ya como muerden.
- **Quiénes son:** según la página, personas de 19 a 28 años. Habla de 300, y de 289 parejas que quedaron
  tras revisarlas y quitarles los datos personales. No dice de dónde salen ni con qué aparatos.
- **Por qué interesa:** es el único conjunto abierto que hemos encontrado con las dos pruebas de la misma
  boca. ⚠️ **No dice dónde va cada escaneo en el CBCT.**

## 2. Licencia

⚠️ **No declara ninguna**: el campo está vacío en la ficha de figshare, mirada el 1 de enero de 2027. Que se
pueda descargar no da permiso para repartirlo. Por eso **solo se usa para medir**: no se reparte nada, ni un
recorte ni una imagen, no se entrena nada con él y se cita.

**Cita:** X. Li, *3D multimodal dental dataset based on CBCT and oral scan*, figshare, 2024.
doi:10.6084/m9.figshare.26965903.v3

## 3. Copia local (fuera del repositorio)

`scripts/fetch_cbct_ios.py` lee el índice de cada zip por rangos y trae solo a las personas pedidas, unos 200
MB cada una, a `data/raw/cbct-ios-289/`. Comprueba el CRC de cada fichero. La huella del índice está fijada en
el script: si lo publicado cambia, se para.

| Grupo | Personas | Para qué |
|---|---:|---|
| `diseno` | 12 | Diseñar la medida. Lo que salga ahí **no es prueba** |
| `examen` | 100 | Medir una sola vez |
| `reserva` | 139 | Sin usar |

El reparto está en [`registro-en-personas-sorteo.json`](registro-en-personas-sorteo.json). Se hizo por sorteo,
mirando solo el índice, cuando no se había abierto más que a la 265.

## 4. Lo que se sabe de él

**Del índice**, de los 288 casos que trae:

- 34 tienen un CBCT que está dos veces, con dos números. En 15 de esas 17 parejas los escaneos también
  son los mismos.
- 2 llevan un escaneo que también lleva otro caso.
- 1 mezcla los ficheros de dos.
- Ninguno de esos entra en el sorteo. Quedan 251.

**De las doce abiertas:**

- El CBCT es siempre igual: 604 × 604 × 412 vóxeles de 0,249 × 0,249 × 0,25 mm, en enteros de 16 bits. El
  primer eje va al revés que en un NIfTI corriente, y hay que leer la matriz para no poner la boca en el
  espejo.
- Las cabeceras no llevan ningún texto, así que tampoco datos de nadie.
- ⚠️ **El CBCT mide un 2,7 % más que los escaneos**, igual en las doce personas y en las dos arcadas. Es del
  conjunto, y no se sabe cuál de los dos lleva mal el milímetro.
- Los grises son más altos que en los otros CBCT del proyecto: el esmalte pasa de 2600 y el hueso cortical,
  de 1800.
- **En nueve de las doce el CBCT se hizo con los dientes separados**, entre medio milímetro y seis.

## 5. Reglas de uso

- No se publica ninguna imagen de una cabeza, una cara o una boca de este conjunto.
- Los ficheros son de terceros: se leen como datos y no se ejecuta nada desde su carpeta.
- Las doce de diseño no sirven para medir el registro, y cuando se midan las cien, tampoco.
