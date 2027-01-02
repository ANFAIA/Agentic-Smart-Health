# Dataset — IOP-Compass (fotos intraorales con cada diente dibujado y numerado)

> **Estado (2027-01-01):** descargadas las marcas, no las fotos: son las mismas que las de
> [Bite2Text](dataset-bite2text.md), que ya estaban en local. Con ellas se entrena la red que lee
> los dientes de una foto y se mide si sus píxeles caen en el diente que toca del escaneo
> ([nota](fotos-sobre-el-escaneo.md)).
>
> **Licencia: CC BY-NC-SA 4.0.** Del conjunto se publica solo código y cifras. Los pesos de la red
> heredan la licencia y no se han publicado.

## 1. Identidad

- **Nombre:** IOP-Compass, de la Universidad de Módena y Reggio Emilia (grupo DITTO), los autores de
  Bite2Text.
- **Fuente:** <https://ditto.ing.unimore.it/iop-compass/>, con la misma cuenta que Bite2Text. Se ha
  usado la versión 5.
- **Contenido:** 5.000 fotos de 1.000 pacientes, cinco por paciente: de frente, de cada lado y las
  caras de masticar de arriba y de abajo.
- **Etiquetas:** el contorno de cada diente que se ve y su número FDI. Un diente de leche, un implante
  o un póntico llevan el número del permanente que estaría en su sitio.
- **Quién las hizo:** un solo ortodoncista. Las de 300 pacientes, desde cero; las de los otros 700,
  corrigiendo lo que proponía un modelo. No dicen qué pacientes son unos y otros, y no se ha podido
  averiguar.
- **Por qué interesa:** de esos pacientes tenemos también los dos escaneos. Es la primera vez que se
  sabe, en pacientes reales, qué píxel de una foto es de qué diente.

## 2. Licencia

**CC BY-NC-SA 4.0**, como Bite2Text: sin uso comercial, con la misma licencia para lo que se derive y
citando la fuente. Las fotos son de boca y cada una lleva el código de un paciente: no se publica
ninguna, ni entera ni en parte, ni lo que se pinte con ellas.

**Cita obligatoria:** Y. A. Zelelew, L. Borghi, K. Marchesini, M. Lugli, C. Grana y F. Bolelli, *A
Public Dataset for Tooth Segmentation in Multi-View Intraoral Photographs*, taller ODIN de MICCAI,
2026. Los autores piden mirar en su web la cita y la licencia vigentes antes de publicar nada.

## 3. Copia local (fuera del repositorio)

En `data/raw/iop-compass/`: 4.965 ficheros de marcas, la tabla que pasa de su paciente al de
Bite2Text, los pacientes que están dos veces y 20 fotos para comprobar. El conjunto entero son 38 GB, casi
todo fotos que ya estaban.

## 4. Lo que se ha comprobado sobre él

- **88.511 dientes en 4.965 fotos**: unos 26 en la de frente, 18 en las de lado y 13,5 en las de
  masticar. Ningún número sale dos veces en la misma foto.
- **990 de los 1.000 pacientes están en nuestra copia de Bite2Text** con sus cinco fotos o casi.
- **Cada marca tiene su foto.** De 4.950, 4.409 salen idénticas byte a byte al quitar los metadatos,
  otras 525 se casan mirando en qué postura caen las marcas encima de los dientes, y 16 no se sabe
  ([`scripts/fotos_iop.py`](../../scripts/fotos_iop.py)).
- ⚠️ **Las marcas son de la foto corregida por los autores, no de la que entregó la clínica.** Giraron
  o voltearon unas 240. Así que en la práctica una de cada veinte fotos llega en espejo, casi siempre
  las de masticar, que se hacen con un espejo. El programa tiene que darse cuenta solo.
- ⚠️ **También se equivocaron al voltear.** De los 192 pacientes de `diseno`, tres fotos de dos de ellos
  estaban bien y las dejaron en espejo: el escaneo dice lo contrario. Ahí los números son los del otro
  lado de la boca.

## 5. Cómo se reparten los pacientes

La regla y las huellas están en `fotos_iop.reparto()`, fijadas antes de entrenar. Una persona que está
dos veces cae siempre en la misma parte.

| Parte | Pacientes | Para qué |
|---|---:|---|
| `entrenar` | 618 | Enseñar a la red. Solo sus fotos y sus marcas |
| `diseno` | 192 | Elegir el método. Son los 153 cuyas fotos ya se habían mirado y los 39 siguientes |
| `examen` | 120 | Medir una sola vez. Ni la red ni nadie ve antes sus fotos |
| `reserva` | 60 | Cerrada |

De los 282 pacientes sorteados para la [segunda medida de la
mordida](mordida.md#9-segundo-intento-del-solapamiento) se usan las fotos para entrenar. Sus escaneos
no se han tocado.
