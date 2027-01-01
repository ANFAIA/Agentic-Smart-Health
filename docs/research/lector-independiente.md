# ¿Basta la norma para escribir otro lector?

> **Estado (2027-01-01):** dos pruebas, cada una ejecutada una vez y con los criterios fijados antes. **Ninguna cumple los cuatro.**
> La primera (`cac94fe`) cumple dos: los otros fallan por el mismo contenedor, y el error era nuestro. La
> [segunda](#9--la-segunda-prueba), con la norma corregida, otros 20 contenedores y un modelo de otra empresa, **cumple tres**: el
> que falta es un fallo del lector, no de la norma. Lo que han encontrado está
> [arreglado](#lo-que-se-ha-arreglado-después), y con los arreglos no se ha hecho otra prueba.

## 1 · La pregunta

El escritor, el validador y el visor de UOS los ha hecho la misma gente. Así no se sabe si
[la norma](../spec/uos-format-spec-v0.4.tex) se basta sola, o si hay que mirar nuestro código para entenderla.

## 2 · Cómo se hace

Un modelo de lenguaje, Claude, escribe un lector en Go con la biblioteca estándar. Empieza sin nada de este
proyecto delante, en una carpeta con:

- la norma, sin la sección que dice qué tiene que salir en cada contenedor de prueba;
- los tres esquemas que publica;
- los 22 contenedores que había entonces en [`fixtures/uos-0.4/`](../../fixtures/uos-0.4/), con otro nombre y en otro orden.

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

> **Estado (2027-01-01):** ejecutada una vez, con los criterios fijados en `c275115`. **Cumple tres de los cuatro.** Hasta «Las huellas»
> está lo que se fijó antes de empezar, salvo dónde están ahora los ficheros. Lo que salió va después.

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

Hasta que acabó la prueba, los contenedores y las respuestas no estuvieron en el repositorio. Ahora están en
[`fixtures/uos-0.4/`](../../fixtures/uos-0.4/).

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
| El documento de la extensión de fidelidad, el de `f27c9dc` | `de94b44b408ea4418c033f59896b8574ed4b5a82233e614bd81414801f055eac` |

La de los contenedores es la huella de la lista ordenada de las suyas, así que no cambia si se les cambia el nombre:
`sha256sum *.uos | cut -c1-64 | sort | sha256sum`. Los esquemas son los mismos que la primera vez.

### Lo que ha salido

| | Límite | Resultado | |
|---|---|---|---|
| L1 · Rotos que rechaza | 12 | **12**, y cada uno por el defecto que tiene | cumple |
| L2 · Válidos que acepta | 8 | **8** | cumple |
| L3 · Avisa en los dos que tocan | 2 | **1** | no cumple |
| L4 · Lee los valores | 0,01 mm, 1 gris y 0,01 | los cuatro valores, exactos | cumple |

Sin ser un criterio, también acierta en los 20 si el contenedor se puede enviar.

**El fallo es del lector.** En `left-handed-frame.uos` ve que un marco es de mano izquierda y lo apunta, pero como aviso de rutina, y
el veredicto se queda en «válido» a secas. La norma dice cuáles son de rutina (§13.2), y ese no lo es. En tres válidos le pasa al
revés: da por aviso del caso que no se diga para qué se emiten, que sí es de rutina. No cuenta, porque L2 solo pide aceptarlos.

### Cómo fue

**No fue del todo como estaba previsto.** A los dos minutos Codex entregó un programa de 12 líneas, sin haber leído la norma entera y
con las lecturas vacías. Le quedaba casi toda la cuota, y lo escrito antes solo preveía que se le acabara. Se le pidió una vez que
siguiera hasta el final: que leyera toda la norma, que apuntara las reglas antes de programar y que no parara a medias. También se le
subió el esfuerzo de razonamiento, de alto a máximo. No se le dijo nada de sus resultados, porque nadie los había mirado.

Acabó en una hora y 37 minutos, con 4.236 líneas de Go. Se ha repasado todo lo que hizo, orden por orden: no usó internet ni lanzó
otros agentes. Fuera de su carpeta solo escribió tres ficheros suyos en `/tmp`, al principio, y releyó el mensaje en el que se le pedía
seguir. Compilado otra vez, da lo mismo que entregó.

**No acertó a la primera.** El primer lector escribió las reglas antes de abrir ningún contenedor. Este los abrió al empezar y los fue
pasando mientras programaba, sin saber qué tenía que salir. El primer programa que hizo con la norma leída rechazaba 9 de los 12
rotos y aceptaba 3 de los 8 válidos. Al ver lo que salía cambió cuatro reglas, y en sus dudas no lo cuenta:

| Regla | Qué hacía mal | Qué dice la norma |
|---|---|---|
| La cadena de versiones | comparaba dos huellas que no se corresponden, y rechazaba cuatro válidos | está claro (§11.1) |
| `mpr` y `clip_planes` en una vista | pedía los dos, y rechazaba un válido | basta con uno (§10) |
| La tabla de campos de la ficha | la leía mal, y rechazaba tres válidos | está, menos que «any of» es una lista (§D.8) |
| Que no se diga para qué se emite | lo tenía de rutina, que es lo correcto, y lo cambió | es de rutina (§13.2) |

### Fuera de los criterios

- **El segundo lector, en los 22 contenedores de la primera prueba**, que no había visto: acepta los 8 válidos y rechaza 13 de los 14
  rotos. Se le escapa `density-read-as-sum.uos`, porque no mira si la densidad se lee como dice su perfil. La norma lo pide (§5.6).
- **El primer lector, en los 20 nuevos:** falla en tres, y los tres son cosas que la norma no decía cuando se escribió y ahora sí.
- **Sus dudas** son [3](lector-independiente-2/dudas.md), y las del primero eran 40. Una es de la tarea: cómo resumir en un número el
  color de un diente. Las otras dos son huecos de la norma: qué hacer con una gaussiana de escala cero, que está permitida y por la
  que su fórmula divide, y qué forma tiene `alternatives`. Están [arreglados](#lo-que-se-ha-arreglado-después), con las 15 cosas
  de arriba.

### Lo que se puede decir ahora

- Que con la norma corregida, y sin ver nuestro código, se puede escribir un programa que distingue los 12 rotos de los 8 válidos y
  lee bien los valores. Costó hora y media y varias vueltas sobre los mismos contenedores.
- Que no cumple los cuatro criterios.
- Que lo de §4 sigue igual: **nadie de fuera ha escrito todavía un lector.** Los dos son de modelos de lenguaje, con una tarea que
  escribimos nosotros.

### Lo que dejó

En su [carpeta](lector-independiente-2/), sin tocar: [lo que se le pidió](lector-independiente-2/TAREA.md), las
[reglas](lector-independiente-2/reglas.md) que apuntó, su programa, sus [resultados](lector-independiente-2/resultados.json) y sus
dudas. Con ello van [las respuestas](lector-independiente-2/respuestas.json), [la lista de defectos](lector-independiente-2/defectos.py) y
[el sorteo](lector-independiente-2/sorteo.py), para que cualquiera compruebe las huellas.

El programa lee una tabla de la norma mientras se ejecuta. Para que funcione hay que dejar en `norma/norma.tex` la misma copia que
tuvo, que sale así:

```sh
git show f27c9dc:docs/spec/uos-format-spec-v0.4.tex |
  sed '3490,3581cRemoved from this copy: it says what every test container should give.'
```

| Contenedor | Su nombre en la prueba | Tenía que salir | Salió |
|---|---|---|---|
| `three-layers-oblique.uos` | c09 | válido | válido, con aviso |
| `record-mixed-dentition.uos` | c19 | válido | válido |
| `series-inside-with-scene.uos` | c06 | válido | válido |
| `registration-in-two-steps.uos` | c17 | válido | válido, con aviso |
| `another-writers-extension.uos` | c18 | válido | válido |
| `two-visits-four-frames.uos` | c10 | válido | válido, con aviso |
| `photo-not-deidentified.uos` | c05 | válido, con aviso | válido, con aviso |
| `left-handed-frame.uos` | c20 | válido, con aviso | **válido** |
| `uppercase-hash.uos` | c15 | rechazado | rechazado |
| `repeated-key.uos` | c14 | rechazado | rechazado |
| `record-without-extension.uos` | c01 | rechazado | rechazado |
| `inference-without-encoding.uos` | c16 | rechazado | rechazado |
| `chain-skips-a-version.uos` | c13 | rechazado | rechazado |
| `tooth-codes-in-a-layer-2-splat.uos` | c02 | rechazado | rechazado |
| `measurement-error-null.uos` | c04 | rechazado | rechazado |
| `volume-with-another-frame-uid.uos` | c08 | rechazado | rechazado |
| `identifying-locator.uos` | c07 | rechazado | rechazado |
| `encrypted-entry.uos` | c11 | rechazado | rechazado |
| `external-with-a-path.uos` | c03 | rechazado | rechazado |
| `inferred-value-as-layer-1.uos` | c12 | rechazado | rechazado |

### Lo que se ha arreglado después

Son las 15 cosas que salieron al hacer los contenedores y los dos huecos del lector. **Ningún otro lector ha probado los arreglos:**
estos 20 contenedores ya no son nuevos para nadie, y para volver a medir harían falta otros.

| Qué pasaba | Ahora |
|---|---|
| Un CBCT que viaja dentro también da la cara, y solo se miraban las gaussianas | Si no dice que se limpió, es un error (17e) y el caso no se puede enviar |
| No se decía hacia dónde gira una gaussiana | Se dice, con un ejemplo en números (§5.6) |
| Seis contenedores «válidos» del banco daban avisos que el índice callaba | Se han vuelto a generar. Los 42 pasan la misma prueba: cada uno da lo que anuncia, los avisos de rutina y nada más |
| Se rechazaba una vista con `time_cursor_s`, que el formato define | Se acepta, y una clave que no se conoce se pasa por alto (§10) |
| A unas gaussianas les podía faltar la opacidad, u otro dato obligatorio | Es un error (17i) |
| Una cadena mal numerada daba dos errores | Da uno, el que dice la norma (17l) |
| Había errores 20 y 21 que la norma no contaba, y uno rechazaba un caso bueno porque sus fuentes iban en otro orden | Están en la norma (§3.1), y el orden no importa |
| No quedaba claro quién avisa de una extensión que no se conoce | El programa que abre el caso, no el validador (§12) |
| No se decía dónde va un segundo escaneo | En su marco, y lo coloca el manifiesto (§5.2) |
| No se decía qué forma tienen `mpr` y `clip_planes` | Se dice (§10) |
| Los dos ficheros sobre el CBCT no tenían esquema ni tabla | Tienen tabla (§12.1). El esquema espera a la próxima versión |
| Dos descripciones de la §4 confunden | Son las del esquema publicado, y no se pueden cambiar. Lo aclara el texto de al lado |
| Una capa de gaussianas en su propio `.glb` podía no colgar de la escena | Avisa (17w) |
| Se podía decir que se limpió algo que no está en el caso | Avisa (17e) |
| La norma pedía seis cosas que nadie comprobaba, y no lo decía | Tres se comprueban: que la escena empiece en un solo nodo, que el código de un diente sea un texto y que se diga cómo se eligieron los vóxeles. Las otras tres están en la lista de lo que no se mira (§13.2) |
| No se decía qué hacer con una gaussiana de escala cero | Vale, y no suma nada (§5.6) |
| No se decía qué forma tiene `alternatives` | Se dice. Mientras esté, nadie ha elegido (§8) |
