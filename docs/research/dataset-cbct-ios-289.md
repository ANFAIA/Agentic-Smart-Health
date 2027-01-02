# Dataset — CBCT y escaneos de la misma boca (figshare 26965903)

> **Estado (2027-01-01):** 112 personas abiertas: doce para diseñar y cien para medir una vez, ya medidas
> ([`registro-en-personas.md`](registro-en-personas.md)). Las 139 que quedan, en reserva para
> [el segundo intento](registro-en-personas-2.md). Nada de él está versionado.

## 1. Identidad

- **Nombre:** *3D multimodal dental dataset based on CBCT and oral scan*, de Xiang Li.
- **Fuente:** <https://doi.org/10.6084/m9.figshare.26965903.v3> (figshare, versión 3, septiembre de
  2024). Son 15 zip, 58,7 GB.
- **Contenido:** de cada persona, un CBCT en NIfTI y cuatro STL: la arcada de arriba, la de abajo y los
  dos trozos de mordida con los que el escáner las colocó. Las dos arcadas vienen ya como muerden.
- **Quiénes son:** según la página, personas de 19 a 28 años. Habla de 300, y de 289 parejas que quedaron
  tras revisarlas y quitarles los datos personales. No dice de dónde salen ni con qué aparatos. La
  cabecera de los STL dice 3Shape, la marca del escáner.
- **Por qué interesa:** es el único conjunto abierto que hemos encontrado con las dos pruebas de la misma
  boca. ⚠️ **No dice dónde va cada escaneo en el CBCT.**

## 2. Licencia

Hay dos sitios donde mirarla, y no dicen lo mismo. Comprobado el 2 de enero de 2027:

- **El registro del DOI dice CC BY 4.0:** en DataCite, `10.6084/m9.figshare.26965903.v3` lleva
  `rightsIdentifier: cc-by-4.0`.
- **La ficha de figshare no dice ninguna:** su API devuelve la licencia vacía.

Con CC BY 4.0 se podría repartir, citándolo. Aquí se sigue usando **solo para medir**: no se reparte nada, no se
entrena nada con él y se cita. Para otra cosa habría que decidirlo antes.

⚠️ **No se publica ninguna imagen de una cabeza, una cara o una boca de este conjunto.** Es por las personas, no por
la licencia: con cualquiera de las dos sería igual.

**Cita:** X. Li, *3D multimodal dental dataset based on CBCT and oral scan*, figshare, 2024.
doi:10.6084/m9.figshare.26965903.v3

## 3. Copia local (fuera del repositorio)

`scripts/fetch_cbct_ios.py` lee el índice de cada zip por rangos y trae solo a las personas pedidas, unos 200
MB cada una, a `data/raw/cbct-ios-289/`. Comprueba el CRC de cada fichero. La huella del índice está fijada en
el script: si lo publicado cambia, se para.

| Grupo | Personas | Para qué |
|---|---:|---|
| `diseno` | 12 | Diseñar la medida. Lo que salga ahí **no es prueba** |
| `examen` | 100 | Medir una sola vez. **Gastado** el 2027-01-01 |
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
- Los dos CBCT que vienen cortados ocupan 31 y 102 MB. Los demás de los 251, de 179 a 193, así que entre los de reserva no se
  espera ninguno.

**De las 112 abiertas:**

- El CBCT tiene 604 × 604 × 412 vóxeles de 0,249 × 0,249 × 0,25 mm, en enteros de 16 bits. El primer eje va al
  revés que en un NIfTI corriente, y hay que leer la matriz para no poner la boca en el espejo.
- ⚠️ **Dos vienen cortados:** la 083 trae 229 cortes y se acaba en las coronas de arriba. La 088 trae 68, sin
  dientes y con valores rotos.
- Ninguna cabecera lleva datos de nadie.
- ⚠️ **El CBCT mide un 2,8 % más que los escaneos**, en las dos arcadas y en todas las personas en las que se ha podido
  medir (de 1,35 a 3,69 %). Es del conjunto, y no se sabe cuál de los dos lleva mal el milímetro.
- Los grises son más altos que en los otros CBCT del proyecto: el esmalte pasa de 2600 y el hueso cortical,
  de 1800.
- **En tres de cada cuatro el CBCT se hizo con los dientes separados**, hasta seis milímetros.
- Al menos once de las cien llevan un protector de plomo en el cuello, mucho más claro que los dientes.
- ⚠️ **La 049 y la 196 traen escaneos que no encajan en su CBCT.** Pueden ser de otra boca, o de la misma en otra
  época. No se sabe.
- La 244 trae los escaneos en PLY, no en STL. En la carpeta de la 234 hay además dos ficheros de un visor de CD,
  uno de ellos un programa (`.bat`): no se abren.

## 5. Reglas de uso

- No se publica ninguna imagen de una cabeza, una cara o una boca de este conjunto, diga lo que diga la licencia (§2).
- Los ficheros son de terceros: se leen como datos y no se ejecuta nada desde su carpeta.
- Las 112 ya abiertas no sirven para medir el registro otra vez.
