# ¿Basta la norma para escribir otro lector?

> **Estado (2027-01-01):** ejecutado una vez, con los criterios fijados en `cac94fe`. **Cumple dos de los cuatro.** Los otros dos
> fallan por el mismo contenedor, y el error era nuestro.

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

## 5 · Lo que ha salido

En 23 minutos escribió un lector de 4.400 líneas que abre los 22 contenedores y da sus veredictos.

| | Límite | Resultado | |
|---|---|---|---|
| L1 · Rotos que rechaza | 14 | **14**, y cada uno por el defecto que tiene | cumple |
| L2 · Válidos que acepta | 8 | **7** | no cumple |
| L3 · Avisa en los dos que tocan | 2 | **1** | no cumple |
| L4 · Lee los valores | 0,01 mm, 1 gris y 0,01 | los cuatro valores, exactos | cumple |

Para saber que no hizo trampa se ha repasado todo lo que hizo, orden por orden: no abrió nada fuera de su carpeta, no usó
internet y no lanzó otros agentes.

**Las reglas las escribió antes de abrir ningún contenedor, y una estaba mal.** La norma dice que las etiquetas de los dientes son
códigos ISO 3950, pero no dónde van escritos. Lo supuso de una forma, vio que era otra y lo corrigió. Antes de corregirlo
aceptaba 5 de los 8 válidos; en los otros tres criterios no cambió nada.

## 6 · De quién era el fallo

L2 y L3 fallan por `provisional-registration.uos`. Tenía que salir válido, con un aviso: trae un registro que nadie ha revisado. El
lector lo rechazó porque ese registro parte de un marco que el contenedor no declara, y la norma dice que los declara todos
(§4.1).

**Tenía razón.** El defecto estaba en nuestro contenedor de prueba, y nuestro validador no lo mira. Con
ese hueco, además, un CBCT cuyo marco no está declarado se salta otra comprobación, la que pide su orientación.

## 7 · Lo que la norma no dejaba claro

Apuntó [40 dudas](lector-independiente/dudas.md). Las que más pesan:

- **Dos reglas, leídas al pie de la letra, rechazan nuestro contenedor válido.** Una pide que todo fichero esté declarado, y no
  dice que hay excepciones. La otra pide declarar de qué sale un dato, y no dice cuándo puede faltar.
- **No distingue los avisos que salen siempre** de los que dicen algo de ese caso.
- **No daba la fórmula para sumar gaussianas.** La dedujo de un ejemplo. Si las hubiera cortado a tres desviaciones, el gris
  habría salido 1386,6 en vez de 1400.
- **Ninguna huella cubre los descriptores.** Se puede cambiar el que dice cómo se lee el gris, y ninguna comprobación lo nota. Eso
  no es falta de explicación: es un límite del formato, y arreglarlo pide un campo nuevo.

Las demás son frases que faltan, referencias mal puestas y valores que solo estaban en los esquemas. Se corrigen aparte, y con la
norma corregida **no se repite la prueba**: otro lector escrito por el mismo modelo ya no diría nada nuevo.

## 8 · Lo que se puede decir

Que un programa escrito solo con la norma distingue los 14 contenedores rotos y lee bien los valores. Que con la norma
tal como estaba no bastaba para dar los mismos veredictos. Y que lo dicho en §4 sigue igual: **nadie de fuera ha escrito
todavía un lector.**

En la [carpeta](lector-independiente/) está lo que dejó, sin tocar: [lo que se le pidió](lector-independiente/TAREA.md), su
programa, sus [resultados](lector-independiente/resultados.json) y sus dudas. El programa no se mantiene ni lo usa nada.

| Contenedor | Su nombre en la prueba | Tenía que salir | Salió |
|---|---|---|---|
| `valid.uos` | c19 | válido | válido |
| `record-complete.uos` | c13 | válido | válido |
| `record-with-gaps.uos` | c02 | válido | válido |
| `series-complete.uos` | c03 | válido | válido, con aviso |
| `error-and-correction.uos` | c08 | válido | válido, con aviso |
| `gaussian-layers.uos` | c18 | válido | válido, con aviso |
| `higher-minor-new-field.uos` | c06 | válido, con aviso | válido, con aviso |
| `provisional-registration.uos` | c01 | válido, con aviso | **rechazado** |
| `compressed.uos` | c21 | rechazado | rechazado |
| `correction-of-missing-tooth.uos` | c12 | rechazado | rechazado |
| `density-read-as-sum.uos` | c14 | rechazado | rechazado |
| `hash-mismatch.uos` | c04 | rechazado | rechazado |
| `layer-3-outside-derived.uos` | c15 | rechazado | rechazado |
| `manifest-not-first.uos` | c16 | rechazado | rechazado |
| `measurement-error-negative.uos` | c22 | rechazado | rechazado |
| `measurement-error-unknown-kind.uos` | c05 | rechazado | rechazado |
| `record-grade-without-scale.uos` | c20 | rechazado | rechazado |
| `series-slice-altered.uos` | c09 | rechazado | rechazado |
| `series-slice-deidentified.uos` | c11 | rechazado | rechazado |
| `series-slice-extra.uos` | c17 | rechazado | rechazado |
| `series-slice-missing.uos` | c10 | rechazado | rechazado |
| `undeclared-entry.uos` | c07 | rechazado | rechazado |

Los seis primeros son válidos sin más. Que tres salgan «con aviso» no es un fallo: nuestro validador también avisa en ellos, y el
criterio solo pedía aceptarlos.
