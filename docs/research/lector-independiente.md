# ¿Basta la norma para escribir otro lector?

> **Estado (2027-01-01):** criterios fijados, sin ejecutar todavía.

## 1 · La pregunta

El escritor, el validador y el visor de UOS los ha hecho la misma gente. Así no se sabe si
[la norma](../spec/uos-format-spec-v0.4.tex) se basta sola, o si hay que mirar nuestro código para entenderla.

## 2 · Cómo se hace

Un modelo de lenguaje, Claude, escribe un lector en Go con la biblioteca estándar. Empieza sin nada de este
proyecto delante, en una carpeta con:

- la norma, sin la sección que dice qué tiene que salir en cada contenedor de prueba;
- los tres esquemas que publica;
- los 22 contenedores de [`fixtures/uos-0.4/`](../../fixtures/uos-0.4/), con otro nombre y en otro orden.

No puede mirar fuera de esa carpeta ni buscar en internet. Al acabar se repasa todo lo que hizo: si lo ha hecho, la
prueba no vale. No se le dice cuáles están rotos ni cuántos.

## 3 · Los criterios

| | Criterio | Límite |
|---|---|---|
| L1 | Contenedores rotos que rechaza | los 14 |
| L2 | Contenedores válidos que acepta | los 8 |
| L3 | Los dos que son válidos pero hay algo que avisar: avisa | los 2 |
| L4 | Lee el centro de una gaussiana del CBCT, el gris en ese punto por las dos capas y el color de un diente | a menos de 0,01 mm, 1 gris y 0,01 |

Si cumple los cuatro, la norma basta **para lo que prueban esos contenedores**. Se ejecuta una vez.

Cada fallo se mira y se dice de quién es: de la norma, que no lo cuenta o lo cuenta de dos formas; del lector; o de
nuestro validador, si pide algo que la norma no dice. Lo que falte en la norma se arregla después, y eso ya no vuelve a
estar probado.

## 4 · Lo que no dirá

- **Que UOS tenga una segunda implementación.** No la hace otra persona ni otro equipo, y Claude también ha ayudado a
  escribir la norma y el código.
- Que un lector escrito con ella sirva para una clínica.
