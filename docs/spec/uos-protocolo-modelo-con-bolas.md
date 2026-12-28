# Cómo escanear un modelo dental con bolas

**Fecha:** 28 de diciembre de 2026. **Estado:** borrador; nadie lo ha seguido todavía.

> ## ⛔ Solo con un modelo. Nunca con una persona.
>
> Un CBCT irradia, y irradiar a alguien sin un motivo clínico no está permitido. Medir un
> programa no es un motivo clínico: ni pacientes, ni voluntarios, ni tú.

## Para qué

Un programa junta dos imágenes de la misma boca: la del CBCT y la del escáner intraoral. Queremos
saber cuánto se equivoca. Las bolas lo dicen: su centro sale con mucha exactitud en las dos
imágenes y marca dónde tendría que quedar cada diente. El programa las borra antes de juntar las
imágenes, así que no se ayuda de ellas.

## Dos modelos

| | 1 · Fácil, esta semana | 2 · Con dientes de verdad |
|---|---|---|
| Qué es | Un modelo de escayola o de resina | Dientes extraídos, montados en arcada con cera rosa. O una mandíbula seca de anatomía |
| Qué demuestra | Que las bolas se ven, que los dos aparatos miden igual y que el programa las encuentra | Cuánto se equivoca el programa. **Es la cifra que se puede publicar** |
| Qué no demuestra | Nada sobre ese error: el programa se guía por el esmalte y aquí no hay | Qué pasa en una boca viva, con saliva, mejillas, movimiento y empastes. Ni con otros aparatos |

## La compra

Precios aproximados, de diciembre de 2026.

| Qué | Precio | Si no hay |
|---|---|---|
| Bolas de airsoft **blancas, de 6 mm y de 0,25 g o más** | 10–15 € el bote | Bolas blancas de teflón (PTFE) o de poliacetal (POM) de 6 mm, unos 5 € cada una |
| Calibre digital | 15–25 € | — |
| Pegamento instantáneo en gel | 5 € | Cera pegajosa |
| Cera rosa, solo para montar dientes | 10 € | Resina acrílica. **Escayola no**: en el CBCT es tan densa como el esmalte |
| Espray mate de escaneo, solo si las bolas brillan | 15–70 € | Muy poco polvo de talco |

No valen las bolas de acero (dejan rayas en el CBCT y brillan) ni las de cristal o transparentes
(el escáner intraoral las lee mal).

## Preparar el modelo

1. Mide diez bolas con el calibre y apunta la media. Suelen dar 5,95 mm.
2. Pasa el escáner intraoral por una bola suelta. Si no la lee bien, dales espray mate a todas.
3. Pega **diez bolas** (ocho como mínimo) en la arcada que vas a escanear, y solo en esa:
   - Cinco por fuera, del lado de las mejillas, y cinco por dentro, del lado del paladar o la
     lengua. Repartidas de un extremo al otro.
   - A tres alturas: tres junto al borde de los dientes, subidas en un trozo de palillo; cuatro a
     la altura de la encía; tres lo más lejos que puedas de ese borde.
   - Que un lado **no** sea igual que el otro: si lo son, no se nota si un archivo está en espejo.
   - A 3 mm o más de cualquier diente y de otra bola, y sin tapar ninguna cara de un diente.
   - Con poco pegamento: se tiene que ver casi toda la bola.
4. Déjalo secar y hazle una foto.

Los dientes extraídos, con permiso, sin datos de nadie, desinfectados y sin metal. Imita la encía
con la cera. Mejor las dos arcadas, mordiendo; si solo hay una, también sirve.

Desde aquí las bolas no se tocan. **Si se cae una, no la vuelvas a pegar**: apúntalo y sigue. Si se
caen más de dos, empieza de nuevo.

## Escanear, los dos aparatos el mismo día

**Escáner intraoral**

- Calíbralo y escanea como a un paciente. Al final rodea cada bola: tiene que verse más de la mitad.
- Apaga el recorte automático, el suavizado y el relleno de huecos. No añadas base.
- Haz **tres escaneos enteros, cada uno desde cero**. Duplicar el archivo no cuenta.
- Exporta en STL, abre cada archivo y cuenta las bolas.
- Ponle de nombre la arcada y el número: `superior-1.stl`, `superior-2.stl`, `inferior-1.stl`.

**CBCT**

- Crea una ficha inventada, `MODELO BOLAS`. Nunca uses la de una persona.
- Pon el modelo sobre una esponja, colocado como la boca de un paciente: incisivos hacia delante,
  mordida horizontal, la arcada superior con los dientes hacia abajo y la inferior hacia arriba.
- Usa el mismo programa que con un adulto: mismos kV, mA y tamaño de vóxel.
- Todas las bolas tienen que caber enteras en la imagen.
- Exporta en DICOM la serie completa, sin comprimir y sin saltar cortes, en una carpeta vacía.

## Cuántas veces

| | Mínimo útil | Ideal |
|---|---|---|
| Modelos | 1 | 2: una arcada superior y una inferior |
| Colocaciones: despegar las bolas y pegarlas en otro sitio | 1 | 2 |
| Escaneos intraorales de cada colocación | 3 | 5 |
| CBCT de cada colocación | 1 | 2, sacando el modelo y volviéndolo a poner |

Con el mínimo se ve si el programa falla con claridad. Para decir que funciona hacen falta al menos
veinte parejas de escaneo y CBCT, de dos modelos.

## Qué apuntar, una fila por archivo

| Fecha | Modelo y arcada | Colocación | Bolas pegadas | Diámetro medido | Dientes que faltan | Aparato y versión | kV, mA y vóxel | Archivo | Incidencias |
|---|---|---|---|---|---|---|---|---|---|
| | | | | | | | | | |

## Cuándo hay que repetir

- Falta una bola en el STL, o se ve menos de la mitad.
- Una bola sale cortada o fuera de la imagen del CBCT.
- El modelo se movió en el CBCT: los bordes salen dobles.
- El STL salió recortado, suavizado o con base. O faltan cortes en la carpeta DICOM.
- El programa dice que **la referencia no vale**. También dice por qué.

**No repitas porque el error salga grande.** Ese error es lo que buscamos.

## Por qué así

- **Diez bolas.** El programa necesita seis. Las demás sirven para notar si una se movió.
- **Airsoft.** Son muy redondas (los fabricantes dan ±0,01 mm), blancas y baratas. Son de plástico,
  así que no deberían dejar rayas, y en el aire se ven bien. Dentro de agua o de gel no es seguro:
  por eso se escanea en seco. No hemos encontrado ningún estudio que las use en un CBCT dental, y
  por eso se empieza por el modelo fácil.
- **Lo que han usado otros.** Bolas de zirconia con un escáner intraoral
  ([Kim, 2020](https://doi.org/10.3390/app10082741)), marcas de titanio sobre escayola en CBCT, con
  errores de menos de 0,2 mm ([Rangel, 2013](https://doi.org/10.1371/journal.pone.0059130)), y bolas
  de acero de 5 mm como patrón de un escáner intraoral
  ([Schmidt, 2021](https://doi.org/10.1007/s00784-021-03777-z)).
- **Lo que no se imita.** Un modelo en el aire no da los mismos grises que una cabeza, y el programa
  se guía por ellos.

Para procesar los datos: `scripts/tre_bolas.py` explica los pasos en su cabecera. Los límites y lo
que se hará con el resultado se fijaron antes de escanear nada, en
[`registro-modelo-con-bolas.md`](../research/registro-modelo-con-bolas.md).
