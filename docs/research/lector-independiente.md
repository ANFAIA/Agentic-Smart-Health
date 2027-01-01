# ¿Basta la norma para escribir otro lector?

> **Estado (2027-01-01):** ejecutado una vez, con los criterios fijados en `cac94fe`. **Cumple dos de los cuatro.** Los otros dos
> fallan por el mismo contenedor, y el error era nuestro. La [segunda prueba](#9--la-segunda-prueba), con la norma corregida,
> está preparada y sin ejecutar.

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
norma corregida **no se repite la prueba**: otro lector escrito por el mismo modelo ya no diría nada nuevo. Se hace otra, con
otros contenedores y otro modelo (§9).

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

## 9 · La segunda prueba

> **Estado (2027-01-01):** sin ejecutar. Los contenedores y los criterios quedan fijados aquí, antes de empezar.

En §7 se dijo que no se repetía. Esta sí dice algo nuevo: los contenedores son otros, que no han servido para corregir la norma, y
el lector lo escribe un modelo que no ha ayudado a escribirla.

### Los contenedores

Son 20, todos de bocas inventadas:

- **12 rotos, cada uno con un solo defecto.** No los ha elegido nadie. De la norma salen 157 formas de invalidar un contenedor; 14 ya
  las prueban los de antes, y de las otras 143 se han sorteado 12.
- **2 válidos con algo que avisar**, también por sorteo.
- **6 válidos**, distintos de los de antes en lo que traen. En uno se hacen las lecturas.

Lo que tiene que salir en cada uno se ha escrito a partir de la norma, con la sección que lo dice. Después se ha comprobado con
nuestro validador y con otro programa que aplica la norma sin usar nuestro código: los dos dan el mismo veredicto en los 20.

Los contenedores y las respuestas no están en el repositorio. Irán a [`fixtures/uos-0.4/`](../../fixtures/uos-0.4/) cuando acabe la
prueba.

### Quién escribe el lector

**Codex, de OpenAI, con `gpt-6-luna`**, el modelo que da su cuenta gratis. No ha ayudado a escribir la norma ni el código, y por eso
esta prueba dice más que la primera. Si se queda sin cuota antes de entregar, ese intento no cuenta y lo escribe Claude desde
cero, sin ver lo que dejó. Entonces solo serían nuevos los contenedores, y se dirá.

Es un modelo más pequeño que el de la primera vez. Cada fallo se mira igual, y se dice si es de la norma, del lector o nuestro.

Las condiciones son las de §2. En su carpeta hay una cosa más, el
[documento de la extensión de fidelidad](../spec/uos-fidelity-provenance-v1.md), porque la norma corregida dice que forma parte de ella.

### Los criterios

Los mismos cuatro. Se ejecuta una vez y se escribe lo que salga.

| | Criterio | Límite |
|---|---|---|
| L1 | Contenedores rotos que rechaza | los 12 |
| L2 | Contenedores válidos que acepta | los 8 |
| L3 | Los dos que son válidos pero hay algo que avisar: avisa | los 2 |
| L4 | Lee el centro de una gaussiana del CBCT, el gris en ese punto por las dos capas y el color de un diente | a menos de 0,01 mm, 1 gris y 0,01 |

### Lo que no dirá

- Lo de §4 sigue igual: tampoco la hace otra persona ni otro equipo.
- Los contenedores los ha hecho Claude, que también corrigió la norma. Los defectos salen por sorteo, pero de una lista que hizo
  leyéndola.
- Al hacerlos han aparecido 15 cosas por arreglar en la norma o en nuestro validador. Están apuntadas y se arreglan después de la
  prueba: arreglarlas ahora sería corregir la norma con estos contenedores delante.

### Las huellas

| Qué | SHA-256 |
|---|---|
| Los 20 contenedores | `c6c79bee33ed142cae5e08b2f548f9637fd5cc7c4cf9ba03671bb900fc65b397` |
| Las respuestas | `fcc8df9252d483127a39d48422f872761701de64c9609f47805377c7432bec76` |
| La lista de la que se sortearon los defectos | `f310f8cd113599920fcb5435e33b7b322b5fdc4dbe830099eee8a9114cfe8806` |
| El programa del sorteo, con su semilla | `818374471a7b0f3fbcd87024d2016f7a78e26a38550f5d078e8e575c2aa6c2c7` |
| La norma que se le da: la de `f27c9dc`, sin la sección que dice qué sale en cada contenedor | `d86326ea57b6c6658c2bb2737443c3b801a248a67419f00c166d8b8d4fbc797a` |
| El documento de la extensión de fidelidad | `de94b44b408ea4418c033f59896b8574ed4b5a82233e614bd81414801f055eac` |

La de los contenedores es la huella de la lista ordenada de las suyas, así que no cambia si se les cambia el nombre:
`sha256sum *.uos | cut -c1-64 | sort | sha256sum`. Los esquemas son los mismos que la primera vez.
