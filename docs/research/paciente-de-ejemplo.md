# El paciente de ejemplo

> **Estado (2027-01-01):** de aquí salen las cifras del ejemplo que citan el
> [artículo](../spec/uos-white-paper.tex), la [especificación](../spec/uos-format-spec-v0.4.tex) y el
> [README](../../README.md). Describen **un** contenedor y no prueban nada: es un paciente de diseño, de los que
> sirvieron para construir el registro. Lo que se ha medido con un criterio puesto antes está en
> [medidas-con-criterio](medidas-con-criterio.md).

En el README está qué es real y qué inventado. Las coronas y la encía son de
[Poseidon3D](dataset-poseidon3d.md), modificadas; lo demás lo ponen el [simulador](registro-simulado.md) y quien
escribió el informe y la ficha.

| | |
|---|---|
| Fichero | `example-patient.uos`, fuera del repositorio: pesa 126 MB |
| SHA-256 | `db042fc454c27f28b52598a15b93e2e848044b33fa79fa2058d1ef5e5821a77c` |
| Lo escribió | `caso_completo.py` desde `fb3c180`, con semilla 0. Tarda 16 minutos con una RTX 5070, 441 segundos de ellos en entrenar la apariencia, medidos en otra pasada con el ordenador libre ([paso a paso](#cuánto-tarda-cada-paso)). Numerar el escaneo va antes y aparte: minuto y medio sin tarjeta gráfica |
| Entradas | Un escaneo, un CBCT de 240 cortes, cinco fotos, un informe y una ficha |
| Cómo se repiten las cifras | `uv run python scripts/figuras_articulo.py cifras --uos CASO.uos --paciente CARPETA` |
| Las imágenes | Las del README, el visor y la figura 1 del artículo son de la exportación anterior (`849995d`). Desde entonces solo cambian el campo ajustado, que el visor no dibuja, y la apariencia, que se entrenó otra vez. Las figuras 3 y 5 del artículo son de esta |

## Qué lleva

Formato 0.4, escritor 0.23.0. 24 ficheros dentro del ZIP y 21 *assets*, de los que 8 son originales que se
citan por su huella y no viajan. 19 vistas, 2 versiones en la cadena y 8 extensiones, ninguna obligatoria.

| Capa | Gaussianas | ¿Medida? | Capa del formato |
|---|---:|---|---|
| `scene/field.ply`: una por vóxel del CBCT de más de 300 | 1.659.904 | sí | 2 |
| `derived/field_fit.ply`: ajustadas para dar la misma densidad | 265.319 | no | 3 |
| `derived/appearance.glb`: entrenadas con renders del escaneo pintado | 88.400 | no | 3 |

- **La ajustada** tiene 6,3 veces menos y, sumándolas todas, se aparta 0,012 de la densidad, que va de 0 a 1. Es un error
  cuadrático medio en los mismos puntos con que se ajustó. Sirve para repetir lo que se midió, no para adivinar lo que hay en
  medio: quitando del ajuste uno de cada cinco puntos, en esos se aparta 0,140, y la media de sus cuatro vecinos más cercanos,
  0,055.
- **La de apariencia** da 34,79 dB y SSIM 0,977 en las vistas apartadas. Su gaussiana mediana mide 843 µm
  en el eje más largo, con una sigma: no llega a lo nítido que se pedía
  ([563 µm](resolucion-apariencia.md)).
- **Pesa** 125,9 MB, y comprimido serían 34,7. Casi todo es la densidad del CBCT, 93,0 MB, que bajaría al 12 %.
  Para enseñar los dientes en color y leer sus datos bastan 10 MB; las raíces y el hueso son otros 96.
- **Como rejilla pesaría menos.** Los mismos vóxeles, 270 × 242 × 193 a 16 bits, son 25,2 MB. Las gaussianas no están
  para ahorrar.
- **Sin lo que puso un modelo** (`uos.remove_inference`) queda un contenedor válido de 97,2 MB. La malla, la densidad, los
  datos y la ficha siguen igual, byte a byte. Se van los números de diente, los dientes en color, el color de cada uno, la capa
  ajustada y las vistas. El registro se queda, y la nota de la cadena lo dice.

## Qué hizo el programa con el escaneo

- **Numerarlo.** El [modelo abierto](modelo-fdi-abierto.md) pintó una muela del juicio que no existe, la 18, y el
  filtro de las que son demasiado pequeñas la quitó. Las 15 que quedan llevan su número.
- **El borde de la encía.** Se pidió el paso que lo lleva al cuello del diente, en su versión que mueve más
  (`--margen-gingival aplica-experto`), y lo movió en 13 dientes. Si no se pide, no se hace.
- **Dos bordes corregidos por una persona.** En la 17 y la 28 el programa no veía claro el surco. Se pusieron los que
  trae el conjunto de datos, dibujados por un clínico. El contenedor lo dice: qué dientes, cuántos puntos cambian y
  de dónde sale el borde.

## Cuánto tarda cada paso

En la pasada del cronómetro, por la hora de los ficheros que deja cada uno. Es lo que enseña la figura 4 del artículo.

| Paso | Tiempo |
|---|---:|
| Arrancar, mirar si el CBCT sirve y leer los ficheros | 8 s |
| Separar diente y hueso en el CBCT, colocarlo con el escaneo y poner número a sus puntos | 37 s |
| Ajustar la densidad con menos gaussianas | 4 min 28 s |
| Medir el color de cada diente | 10 s |
| Pintar el escaneo y entrenar su apariencia | 9 min 49 s |
| Escribir el contenedor y los demás ficheros, comparar las fuentes y validar | 52 s |
| **Todo** | **16 min 6 s** |

## Qué dice el validador

Válido, UOS-Core y UOS-Vol, sin errores y con 34 avisos: 20 porque no se sabe qué se perdió antes, 8 porque
no consta que se repita igual o con qué pesos, 3 por las capas de un modelo sin autorización, 2 por los registros
que nadie ha comprobado y 1 por los 8 originales que no puede mirar.

**No es distribuible, y dice por qué:** declara datos identificables, lleva un texto que nadie ha revisado, y a
la ficha le falta lo que hace falta para una segunda opinión. Son cuatro cosas: cómo están 13 dientes de abajo,
cuándo empezó el problema, el sondaje y qué se piensa hacer. La ficha trae 79 apuntes: 72 con valor, 4 que
dicen que no lo tiene, 2 que no se preguntaron y 1 que no se sabe.

Lo de los datos identificables es una regla que no mira de quién es el caso: la densidad de un CBCT lleva la piel, y
de ella se saca la cara. Aquí no hay nadie detrás.

## Cuánto se equivoca

Aquí se sabe, porque el paciente es inventado: las coronas quedan a **0,200 mm** de su sitio de mediana, 0,347
en el percentil 95 y 0,472 en el peor punto. El contenedor declara 0,27 y un residuo de 0,213. En una persona
solo habría eso último.

## Lo que no está bien

- **El color de 6 de los 15 dientes no es el suyo:** la 17 y de la 24 a la 28. El programa rechazó la foto del lado
  izquierdo porque, puesta del revés, encajaba con el escaneo solo 1,47 veces peor, y pide 1,5
  ([por qué](color-de-las-fotos.md)). Con los números que ponía el modelo anterior daba 1,54 y pasaba por poco. Esos
  dientes llevan la mediana de los otros nueve, y el contenedor lo dice.
- **Hay trozos de un diente con el número del de al lado.** Al aislar la 23 se ve al lado un poco de la raíz de la 24.
- **De la arcada de abajo no hay escaneo.** El informe habla de ella, y esos datos viajan sin diente en el que
  ponerlos.

## En otros programas

Hecho el 1 de enero de 2027 con `derived/appearance.glb`, sin escribir nada a medida. Cada programa lo abre con su
propio lector de `KHR_gaussian_splatting`:

| Programa | Qué enseña |
|---|---|
| PlayCanvas 2.25.0 | Las coronas y la encía, en su sitio y con su forma |
| three.js r188, con `GLTFGaussianSplatLoaderExtension` | Lo mismo. Sale lavado hasta que se pone `outputColorSpace = LinearSRGBColorSpace`; entonces los colores son casi los de PlayCanvas |

**Se pierde** lo que esa extensión no sabe guardar: los números, así que no se puede elegir un diente; las raíces y
el hueso, que son densidad; y de dónde sale cada valor. Está comprobado a ojo, sin criterio puesto antes.

## Con qué licencia se podría compartir

**CC BY-NC-SA 4.0**, citando a los autores de Poseidon3D (CC BY 4.0) y de ToothFairy2 (CC BY-NC-SA 4.0). El escaneo es
del primero. Del segundo no lleva ningún dato, pero con él aprendió la red que marca los dientes en el CBCT, y en la
duda se sigue la licencia más estricta.

## La segunda visita

Es la misma boca seis meses después, con la 26 quitada. Se exporta igual y sirve para enseñar dos visitas en un
solo contenedor.

El programa acierta el número de los catorce dientes que quedan y coloca el CBCT a **0,109 mm** de su sitio, de mediana, y a
0,319 en el peor punto. El borde de la 28 lo puso otra vez el clínico del conjunto. Seis dientes se quedan sin color propio:
los mismos que antes, menos la 26, y la 23.

Los dos escaneos se colocan uno sobre otro con los dientes que tienen en común: 0,069 mm de mediana y 0,254 en el peor
punto. Juntarlos es un apaño hecho para el ejemplo. El programa escribe una visita por fichero.
