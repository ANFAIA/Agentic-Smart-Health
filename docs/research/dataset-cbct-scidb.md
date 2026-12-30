# Dataset — CBCT de adultos con dientes ausentes (ScienceDB)

> **Estado (2026-12-31):** trece series de las 158, bajadas por partes. Tres se usaron para diseñar
> el control de la serie y diez para medirlo una vez ([`control-cbct.md`](control-cbct.md)): las
> trece están gastadas para eso. Nada de él está versionado.

## 1. Identidad

- **Nombre:** *Adults' dental cone beam computed tomography images dataset for detecting and
  classifying missing teeth*, de L. Feng, Z. Li, Q. Gu y colaboradores.
- **Fuente:** <https://doi.org/10.57760/sciencedb.26465> (ScienceDB), fichero
  `Dataset_repaired.zip`: 23,5 GB, MD5 `e7dd6e6372aa6b966730bea8a01c2c99` según la página.
- **Contenido:** 158 volúmenes en DICOM, un fichero por corte, de equipos de tres marcas, y las
  regiones sin diente marcadas por los autores. Aquí solo se usan las imágenes.
- **Por qué interesa:** para saber si un control avisa cuando no debe hacen falta series de equipos
  de verdad, y casi todos los conjuntos públicos de CBCT vienen ya convertidos a otro formato, sin
  las cabeceras.

## 2. Licencia

Los **datos** son **CC BY 4.0**: lo dicen el artículo y la página de ScienceDB, comprobadas el 30
de diciembre de 2026. Permite usarlos, modificarlos y publicar derivados citando la fuente. El
**artículo** es otra cosa, CC BY-NC-ND: no se puede copiar su texto ni sus figuras.

**Cita obligatoria:** L. Feng, Z. Li, Q. Gu *et al.*, *Adults' dental cone beam computed tomography
images dataset for detecting and classifying missing teeth*, Scientific Data 13, 828, 2026.
doi:10.1038/s41597-026-07156-9

## 3. Copia local (fuera del repositorio)

`scripts/fetch_cbct_scidb.py` no baja el zip entero. Lee su índice, que ocupa 8 MB al final del
fichero, y trae por partes solo las carpetas elegidas, a `data/raw/cbct-scidb/`. Comprueba el CRC de
cada corte. La huella del índice está fijada en el script: si el fichero publicado cambia, se para.

| Parte | Series | Descarga | Para qué |
|---|---|---:|---|
| `diseno` | K27, K16, N29 | 0,48 GB | Ajustar los umbrales. Lo que salga ahí **no es prueba** |
| `medida` | K23, K05, K20, K34, K02, K18, K26, N03, N13, N09 | 1,85 GB | Una sola ejecución, ya hecha |

El sorteo se hizo con semilla fija, por equipo, número de cortes y diámetro del campo, antes de abrir
ningún píxel.

## 4. Lo que se sabe de él

| Marca | Volúmenes | Campo | Vóxel |
|---|---:|---|---|
| Kavo (K) | 35 | 16 cm de ancho; 10, 11,2 o 13,2 de alto | 0,25 mm |
| NewTom (N) | 25 | 12,3 cm de ancho y 7,6 de alto | 0,15 mm |
| NewTom (N) | 4 | 15,4 cm de ancho y 15,3 de alto | 0,3 mm |

Solo se usan esas dos marcas. La tercera se descartó antes de abrir ningún píxel, por un motivo que
no tiene que ver con la imagen ni con esta prueba.

- El campo es un cilindro dentro de una matriz cuadrada, y las esquinas son relleno.
- ⚠️ **El diámetro que declara la cabecera de Kavo no es el de la imagen.** Dice 100, 110 o 160 mm,
  y en las dos series de diseño, que declaran 100 y 110, hay imagen buena hasta los 160. Por eso el
  control mide el campo en los píxeles.
- Los grises no están limitados a 12 bits: llegan a 12.000-31.000 en las series de diseño, así que
  el metal no se queda en un tope.
- Los tejidos blandos no están donde estarían en un TAC calibrado: su pico cae entre −200 y +25.
- En K02 y K18, los tres cortes de arriba están vacíos: un solo valor en toda la imagen. Los dos son
  Kavo de 448 cortes con 160 mm declarados. En las otras once no pasa.

## 5. Reglas de uso

- Los ficheros son de terceros: cada serie en su carpeta y Python con `-I` para leerla.
- Las trece bajadas ya no sirven para volver a probar este control. Quedan 51 de esas dos marcas sin
  bajar.
- No se redistribuye ninguna copia, tampoco un recorte.
