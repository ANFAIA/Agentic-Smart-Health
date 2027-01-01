# El paciente de ejemplo del artículo

> **Estado (2027-01-01):** de aquí salen las cifras del ejemplo de
> [`uos-white-paper.tex`](../spec/uos-white-paper.tex). Describen **un** contenedor y no prueban nada: es un
> paciente de diseño, de los que sirvieron para construir el registro. Lo que se ha medido de verdad está en
> [`medidas-con-criterio.md`](medidas-con-criterio.md).
>
> **Hay que exportarlo otra vez**, porque el formato ha cambiado después. Lo que dependa de eso está marcado en
> rojo en el artículo.

Es el mismo paciente que enseña el [README](../../README.md), donde está qué es real y qué inventado. Las
coronas y la encía son de [Poseidon3D](dataset-poseidon3d.md), modificadas; lo demás lo ponen el
[simulador](registro-simulado.md) y quien escribió el informe y la ficha.

| | |
|---|---|
| Fichero | `caso-ejemplo.uos`, fuera del repositorio: pesa 231 MB |
| SHA-256 | `2000338bde6162475fe1f2bf4188a511e0e6f88919aaa3784c1ee600daa4f984` |
| Lo escribió | `caso_completo.py` desde `38390ea`, con semilla 0: 15 minutos con una RTX 5070, 437 segundos de ellos en entrenar la apariencia. Numerar el escaneo va antes y aparte |
| Entradas | Un escaneo, un CBCT de 240 cortes, cinco fotos, un informe y una ficha |
| Cómo se repiten las cifras | `uv run python scripts/figuras_articulo.py cifras --uos CASO.uos --paciente CARPETA`, con el validador de `0146eba` |

## Qué lleva

Formato 0.4, escritor 0.21.0. 26 ficheros dentro del ZIP y 22 *assets*, de los que 8 son originales que se
citan por su huella y no viajan. 19 vistas, 2 versiones en la cadena y 7 extensiones, ninguna obligatoria.

| Capa | Gaussianas | ¿Medida? | Capa del formato |
|---|---:|---|---|
| `scene/field.ply`: una por vóxel del CBCT de más de 300 | 1.659.904 | sí | 2 |
| `scene/composite.ply`: las mismas y los vértices del escaneo | 1.745.635 | sí | 2 |
| `derived/field_fit.ply`: ajustadas para dar la misma densidad | 265.348 | no | 3 |
| `derived/appearance.glb`: entrenadas con renders del escaneo pintado | 88.088 | no | 3 |

- **La ajustada** tiene 6,3 veces menos y se aparta 0,0117 de la densidad, que va de 0 a 1. Es un error
  cuadrático medio en los mismos puntos con que se ajustó.
- **La de apariencia** da 34,88 dB y SSIM 0,977 en las vistas apartadas. Su gaussiana mediana mide 849 µm
  en el eje más largo, con una sigma: no llega a lo nítido que se pedía
  ([563 µm](resolucion-apariencia.md)).
- **Pesa** 230,6 MB, y comprimido serían 48,4. Casi todo son los PLY, que bajan de 209,6 a 37,0.

El compuesto va a dejar de viajar, así que el artículo ya da las cuentas sin él: 125,8 MB, 34,6 comprimido y 97,2
si además se quita la inferencia. Para enseñar los dientes en color y leer sus datos bastan 10 MB, y las raíces y
el hueso son otros 96. Los vóxeles de la capa de densidad caben en una rejilla de 270 × 242 × 193, que con 16 bits
por vóxel son 25,2 MB. La capa pesa 93,0.

## Qué hizo el programa con el escaneo

- **Numerarlo.** El modelo pintó una muela del juicio que no existe, la 18, y el filtro de las muelas del juicio
  demasiado pequeñas la quitó. Las 15 que quedan llevan su número.
- **El borde de la encía.** Se pidió el paso que lo lleva al cuello del diente, en su versión que mueve más
  (`--margen-gingival aplica-experto`), y lo movió en 12 dientes. Si no se pide, no se hace.

## Qué dice el validador

Válido, UOS-Core y UOS-Vol, sin errores y con 37 avisos: 21 porque no se sabe qué se perdió antes, 11 porque
no consta que se repita igual o con qué pesos, 2 por los registros que nadie ha comprobado, 2 por las capas de
un modelo sin autorización y 1 por los 8 originales que no puede mirar.

**No es distribuible, y dice por qué:** declara datos identificables, lleva un texto que nadie ha revisado, y a
la ficha le falta lo que hace falta para una segunda opinión. Son cuatro cosas: cómo están 13 dientes de abajo,
cuándo empezó el problema, el sondaje y qué se piensa hacer. La ficha trae 79 apuntes: 72 con valor, 4 que
dicen que no lo tiene, 2 que no se preguntaron y 1 que no se sabe.

## Cuánto se equivoca

Aquí se sabe, porque el paciente es inventado: las coronas quedan a **0,200 mm** de su sitio de mediana, 0,348
en el percentil 95 y 0,473 en el peor punto. El contenedor declara 0,27 y un residuo de 0,212. En una persona
solo habría eso último.

## Lo que no está bien

- **El color de 3 de los 15 dientes no es el suyo.** En la 17, la 27 y la 28 ninguna foto lo daba. El
  contenedor lo dice y los pinta con un tono general. Desde el 1 de enero de 2027 el programa les pondría
  la mediana de los demás ([nota](color-de-las-fotos.md)); este contenedor es de la víspera.
- **El borde de la encía de esos tres no es el del programa.** Se cambió por el que trae el conjunto de datos,
  dibujado por una persona, y este contenedor no lo dice. Desde el 1 de enero de 2027 el programa se da cuenta y lo
  escribe ([`declara_correccion.py`](../../scripts/declara_correccion.py)).

## En otros programas

Hecho el 1 de enero de 2027 con `derived/appearance.glb`, sin escribir nada a medida. Cada programa lo abre con su
propio lector de `KHR_gaussian_splatting`:

| Programa | Qué enseña |
|---|---|
| PlayCanvas 2.25.0 | Las coronas y la encía, en su sitio y con su forma |
| three.js r188, con `GLTFGaussianSplatLoaderExtension` | Lo mismo. Sale lavado hasta que se pone `outputColorSpace = LinearSRGBColorSpace`; entonces los colores son los de PlayCanvas |

**Se pierde** lo que esa extensión no sabe guardar: los números, así que no se puede elegir un diente; las raíces y
el hueso, que son densidad; y de dónde sale cada valor. Está comprobado a ojo, sin criterio puesto antes, y hay que
repetirlo con el fichero definitivo.
