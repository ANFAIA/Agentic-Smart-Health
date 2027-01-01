# El paciente de ejemplo del artículo

> **Estado (2027-01-01):** de aquí salen las cifras del ejemplo de
> [`uos-white-paper.tex`](../spec/uos-white-paper.tex). Describen **un** contenedor y no prueban nada: es un
> paciente de diseño, de los que sirvieron para construir el registro. Lo que se ha medido de verdad está en
> las notas que cita el artículo.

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
- **El borde de la encía de esos tres lo corrigió una persona** con la etiqueta del conjunto de datos, y el
  formato 0.4 no tiene dónde decirlo.
