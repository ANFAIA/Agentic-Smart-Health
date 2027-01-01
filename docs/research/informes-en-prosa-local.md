# Leer informes en prosa con un modelo que no sale de la máquina

> **Estado (2027-01-01): probado una vez. Cumplió cinco de los siete criterios, así que se queda como
> opción y no se recomienda.** En informes de verdad, traducidos al español, leyó entre el 95 y el
> 100 % de lo que dicen y acertó el 98 % de las veces. Falló en las frases escritas con trampa y en
> las tablas largas (§7). Eso está arreglado, y hay una segunda prueba preparada y sin hacer, con
> textos nuevos y los mismos criterios (§10).

## 1. El problema

Las reglas del `report-agent` leen casi todo lo que viene en tabla y poco más de la mitad de lo que
viene en prosa. Sobre el corpus sintético en español, cuando se fijaron los criterios (lo de ahora
está en el §9):

| Informes | Lo que dicen y se lee | Valores falsos |
|---|---:|---:|
| En tabla (8) | 97,8 % | 0 |
| En prosa (7) | 60,9 % | 2 |
| Donde no hay nada que leer (7) | — | 1 |

Un modelo de lenguaje lee prosa, pero un informe es el único dato donde el nombre del paciente puede
estar en cualquier frase. Por eso el modelo corre en la propia máquina.

## 2. La idea

**El código busca las piezas y el modelo contesta de cada una.** El código parte el informe en
trozos: cada frase que nombra piezas, con lo que la sigue sin nombrar otras. Encuentra qué piezas hay
en cada uno, con sus listas y sus tramos («del 33 al 43»), y hace una casilla por grupo. El modelo
rellena todas las casillas eligiendo de una lista cerrada: falta, restaurada, caries, calcificación
pulpar, hueso perdido, ortodoncia fija, o nada; y cada una puede llevar «posible» delante
(`ingestion_agents.lector_local`).

- El modelo no puede hablar de una pieza que el informe no nombra, ni saltarse una que sí.
- La frase de la que sale cada valor la pone el código, así que no puede ser inventada.
- Se le preguntan diez casillas de una vez. Con las 32 piezas juntas se cruzaba de línea: le ponía a
  una pieza lo de la de al lado.
- Se probó antes a que el modelo buscara, citara y clasificara él solo, y perdía la mitad.

**Qué entra y qué no:**

- **Los números los leen las reglas** (pH, raíces, conductos), y solo en su sitio: «3 raíces» en la
  fila que empieza por «Diente 16», o un pH en el renglón de su pieza. Dichos de otra manera («tres
  raíces», «lesión en dos raíces») no entran y se avisa.
- **Lo que leen las reglas tiene que salir de dos lecturas.** Una sencilla, un patrón por fila, que
  solo conoce esas dos formas. Y otra estricta, que pide además que se entienda todo lo que rodea al
  dato. Lo que cambia un dato no se acaba nunca, así que mira al revés: conoce una lista corta de
  palabras que no cambian nada («diente», «presenta», «oclusal», otros datos), y con una sola que no
  esté, decide una persona. La estricta solo puede quitar (§9).
- **Un hallazgo es una transcripción (capa 1)** si lo leen el modelo y las reglas, con sus dos
  lecturas: «Diente 16 Signos de caries». Lo que el modelo entiende de una frase es una inferencia
  (capa 3) y va a revisión humana.
- **Lo que solo leen las reglas no entra** y se avisa.
- **Lo que el informe solo sospecha no entra** y se avisa. El contrato no tiene dónde guardar la
  duda, y quien leyera «caries» la tomaría por un hecho. Si el modelo contesta dos cosas que se
  contradicen, tampoco.
- **La frase se enseña y no se guarda.** Quien revisa ve en la terminal, con su frase, lo inferido y
  lo descartado. En el caso quedan la pieza, el valor y el motivo, porque la frase puede llevar un
  nombre.
- **El informe no sale de la máquina.** Con un servidor en otra, o con un modelo que Ollama corre en
  su nube, falla antes de mandar nada; y no pasa por el proxy del sistema.
- Un informe con numeración americana («#14») no se lee y se dice: la 14 de FDI también existe, y el
  error no se vería.

Nada de esto protege de que el modelo entienda mal una frase. Eso es lo que hay que medir.

Así era el lector de la primera prueba. Ahora las casillas son de una pieza y se pregunta de tres
maneras: está en el §10.

## 3. Los datos

No hay informes dentales públicos en español con respuesta conocida. Se usan dos colecciones en
italiano que nadie escribió pensando en este programa, y sus traducciones:

| Conjunto | Qué son | Licencia |
|---|---|---|
| `escaneos` | [Bite2Text](dataset-bite2text.md): ortodoncistas describiendo un escaneo o unas fotos | CC BY-NC-SA |
| `cbct` | [CBCT-Report](https://github.com/AImageLab-zip/CBCT-Report) (e809ec3): el informe de un CBCT | Ninguna escrita: solo para medir aquí |
| `frases` | Informes de una a cuatro frases en español, escritos aquí, cada uno con una trampa | La del repositorio |
| `tablas` | Informes de 32 piezas en español, sacados al azar por código en cinco maquetaciones | La del repositorio |

Los textos, las anotaciones y las lecturas de los dos primeros no están en el repositorio
([ficha de Bite2Text](dataset-bite2text.md), [ficha de CBCT-Report](dataset-cbct-report.md)).

**Reparto.** Por paciente, según una huella de su nombre: uno de cada cinco es de `diseno` y los
demás de `prueba`. De cada paciente se toma un informe. En `cbct` entran todos los pacientes con un
solo informe. En `escaneos` la muestra se compone a propósito:

| Parte | `escaneos`: con hallazgo · piezas por otra cosa · sin piezas | `cbct` | `frases` | `tablas` | Para qué |
|---|---:|---:|---:|---:|---|
| `diseno` | 40 · 14 · 6 | 32 | 48 | 10 | Elegir el modelo y las instrucciones |
| `prueba` | 110 · 35 · 15 | 136 | 60 | 20 | **Una sola ejecución, con todo fijado** |

**En español.** Los mismos informes, traducidos por un modelo de lenguaje que no ve las anotaciones,
con la orden de conservar dudas, negaciones y descuidos. Se comprueba que los números de pieza son
los mismos. Lo que un informe dice de cada pieza no cambia al traducirlo, así que la anotación vale
igual.

**Las frases de prueba** las escribe un modelo de lenguaje que no ve ni las instrucciones del lector
ni las frases de diseño, y otro las contesta sin ver las respuestas. **Las tablas de prueba** usan
otras palabras que las de diseño.

## 4. Cómo se anota

Se anota **lo que dice el texto**, no lo que tiene el paciente. Dos anotadores trabajan por separado
y sin ver ninguna lectura del modelo. Son dos modelos de lenguaje más capaces que el que se mide, no
personas. Lo que uno de los dos ve discutible no puntúa; si uno afirma y el otro duda o calla, decide
un tercero con el texto delante. Cada `[pieza, hallazgo]` va a una de tres listas:

- **`afirmado`**: el informe lo da por hecho.
- **`dudoso`**: lo menciona con duda («posible», «parece», «quizá», «verosimile», «a valorar»).
- **`no_puntua`**: dos personas razonables anotarían cosas distintas. No cuenta ni a favor ni en
  contra.

| Hallazgo | Sí | No |
|---|---|---|
| `ausente` | Falta, extraída, perdida, agenesia | Sin erupcionar o incluida |
| `restauracion` | Empaste, obturación, reconstrucción, perno, incrustación, corona, puente apoyado en la pieza, «cura conservadora» | Sellado de fisuras, blanqueamiento, endodoncia sola |
| `caries` | Lesión de caries actual | Pigmentación, desmineralización, caries ya tratada |
| `perdida_osea_periodontal` | Pérdida del hueso que sujeta esa pieza: reabsorción, bolsa o defecto óseo, raíz fuera del hueso, periodontopatía «expulsiva» | Recesión, sarro, inflamación; lesión del ápice, quiste |
| `calculo_pulpar` | Calcificación dentro de la pulpa | Sarro |
| `aparato_ortodoncico` | Bracket, banda, botón, *attachment*, férula o retenedor pegado a esa pieza | Alineador o placa que se quita |

Reglas:

1. Solo piezas con su **número escrito**, o dentro de un tramo escrito («del 33 al 43» son seis). Una
   pieza dicha con palabras («los cordales») va a `no_puntua`.
2. Una negación no se anota. Un plan tampoco. De lo pasado cuenta lo que hay hoy.
3. **Puentes.** Los pilares llevan `restauracion`. Si se dice como un tramo («del 34 al 36»), la
   llevan los dos extremos, salvo que el informe diga que faltan. Las de en medio y los pónticos,
   `restauracion` en `no_puntua`; y `ausente` solo si el informe dice que faltan.
4. **Implantes.** Un implante en la posición 36 no dice que falte el diente: `ausente` va a
   `no_puntua`, salvo que el informe también lo diga. Lo que se cuente de su corona o de su hueso, a
   `no_puntua`.
5. **«Parodontosico», «parodontopatico» o «bolsa periodontal» sin nombrar el hueso**:
   `perdida_osea_periodontal` en `no_puntua`. Lo mismo con la reabsorción alrededor de la corona de
   una pieza incluida.
6. Una zona sin dientes, atrofiada o con una lesión («regione 35-36») no dice que falte la pieza:
   `ausente` en `no_puntua`, salvo que hable de su ausencia o de su extracción. Un resto radicular,
   igual.
7. Si una frase mezcla sellados y empastes sin decir cuál es de cada pieza, `no_puntua`.

**Cuánto coincidieron en la prueba:**

| Conjunto | Los dos lo afirman | Los dos lo dudan | Uno lo afirma y otro lo ve discutible | Uno lo afirma y otro duda o calla |
|---|---:|---:|---:|---:|
| `escaneos` (160 informes) | 315 | 44 | 12 | 0 |
| `cbct` (136) | 492 | 10 | 20 | 0 |
| `frases` (60) | 127 | 8 | 0 | 0 |

No hizo falta un tercero. Los dos anotadores son de la misma familia de modelos, así que pueden
compartir algún error, y ninguno es dentista.

Huellas de lo que se mide (sha256): textos en español `b2944e6c6b9c` y `7e669a132e4f`, en italiano
`24918d3a1165` y `73b2f6e7bf49`; anotación `73c7e75e8168` y `9de85e466159`, de `escaneos` y `cbct`;
frases `f273663f5091`.

## 5. Con qué modelo

Se decidió solo con los conjuntos de `diseno`. Regla: el que tenga la media más alta de precisión y
cobertura entre `frases`, `escaneos` en italiano y en español, y `cbct`, siempre que no meta ningún
valor falso en el corpus sintético. Los tres tienen licencia Apache 2.0 y caben, comprimidos a 4 bits,
en una tarjeta de 12 GB o casi. En cada casilla, precisión y cobertura:

| Modelo | Ocupa | `frases` | `escaneos` it | `escaneos` es | `cbct` | `tablas` | Media de las cuatro primeras |
|---|---:|---|---|---|---|---|---:|
| **`gemma4:12b`** | 8,0 GB | 96,1 · 98,7 | 100 · 100 | 99,4 · 99,4 | 100 · 98,4 | 100 · 100 | **99,0 %** |
| `ministral-3:14b` | 9,1 GB | 96,1 · 98,7 | 100 · 98,8 | 98,8 · 100 | 94,2 · 93,4 | sin acabar | 97,5 % |
| `qwen3.5:9b` | 6,6 GB | 96,1 · 97,3 | 94,6 · 92,9 | 99,4 · 92,9 | 96,7 · 97,5 | sin acabar | 95,9 % |

**Queda fijado `gemma4:12b`** (pesos `6114515d63c1`, instrucciones `e443816105fb`, Ollama 0.40.26,
temperatura 0). En `diseno` tarda medio segundo por informe; en `prueba`, alrededor de uno, y ocho en
una tabla de 32 piezas. En el corpus sintético no mete ningún valor falso y lee el 97,2 %.

## 6. Qué tiene que salir en la prueba

L1 a L6 se escribieron antes de repartir los textos de `prueba`. L7, después, al ver en diseño que el
modelo se cruzaba de línea en las tablas, y antes de que leyera nada de `prueba`.

- **Precisión**: de lo que el lector da por hecho, cuánto afirma el informe.
- **Cobertura**: de lo que el informe afirma, cuánto lee.

| | Criterio | Dónde |
|---|---|---|
| **L1** | Cobertura ≥ 95 %, que es el objetivo del proyecto para leer informes | `escaneos` y `cbct` en español, cada uno |
| **L2** | Precisión ≥ 95 % | Los mismos |
| **L3** | Dudas dadas por hechos ≤ 10 % | Los dos juntos |
| **L4** | Informes sin nada que leer donde lee algo ≤ 5 % | Los dos juntos |
| **L5** | Ningún valor falso, y la parte en tabla no peor que con las reglas (97,8 %) | El corpus sintético |
| **L6** | Precisión y cobertura ≥ 90 %. El listón es menor porque cada frase lleva una trampa | `frases-prueba` |
| **L7** | Precisión ≥ 99 % y cobertura ≥ 97 %: en una tabla no hay nada que interpretar | `tablas-prueba` |

Los originales en italiano se puntúan igual y se publican, para saber si un fallo es del modelo o de
la traducción. No deciden. Tampoco decide la repetición: después de puntuar, se vuelve a preguntar
todo en el orden contrario y se cuenta cuántas casillas cambian.

**Si pasan los siete**, `--informes-en-prosa` se recomienda para informes que no vengan en tabla. **Si
falla alguno**, se queda como opción y se dice cuál falla. En los dos casos las reglas siguen siendo
lo que se usa si no se pide otra cosa, y lo que solo lee el modelo va a revisión humana.

## 7. Qué ha salido

Una sola ejecución, el 28 de diciembre de 2026, desde el commit `304cc7c` y sin cambios sin guardar.

| | Criterio | Resultado | |
|---|---|---|---|
| **L1** | Cobertura ≥ 95 %, en cada uno | `escaneos` 100 % (315 de 315) · `cbct` 95,3 % (469 de 492) | cumple |
| **L2** | Precisión ≥ 95 %, en cada uno | 98,1 % (315 de 321) · 98,1 % (469 de 478) | cumple |
| **L3** | Dudas dadas por hechos ≤ 10 % | 3,7 % (2 de 54) | cumple |
| **L4** | Lee algo donde no hay nada ≤ 5 % | 4,8 % (5 de 105) | cumple |
| **L5** | Corpus sintético: ningún valor falso, y en tabla ≥ 97,8 % | 0 falsos y 97,8 % | cumple |
| **L6** | `frases`: precisión y cobertura ≥ 90 % | 88,1 % y 87,4 % | **no cumple** |
| **L7** | `tablas`: precisión ≥ 99 % y cobertura ≥ 97 % | 99,8 % y 93,1 % | **no cumple** |

Como fallan dos, `--informes-en-prosa` **se queda como opción**. No se han tocado ni el modelo ni las
instrucciones después de ver esto.

`cbct` pasa L1 por los pelos: remuestreando los informes, su cobertura va del 92,3 al 98,0 %. En los
originales en italiano, sin traducir, salen 98,1 y 98,4 % en `escaneos` y 97,0 y 97,6 % en `cbct`: la
traducción no explica los fallos.

**En qué falla:**

- **Una palabra que no conoce.** En las tablas, 37 de los 38 hallazgos perdidos son la misma: «tubo
  adherido», que es un aparato de ortodoncia.
- **El hueso perdido dicho de otra manera.** Son 20 de los 23 perdidos en `cbct`: «bolsa ósea»,
  «bolsa infraósea», «grave afectación periodontal».
- **Lo que hay al lado de un hueco.** Con «edéntulo por detrás de la 45», da por ausente la 45.
- **Lo que se aclara en otra frase.** Una corrección («perdón, la caries está en el 36»), o «esos
  cuatro incisivos» una frase después. El código le da al modelo cada frase con las piezas que nombra,
  y ahí se pierde lo que las une.
- **Un número que no es una pieza.** «De los 13 a los 15 años» lo tomó por dientes. Este fallo es del
  código, no del modelo.

Las dos primeras se arreglarían explicándole al modelo esas palabras. **No se ha hecho**: después de
ver los fallos haría falta otra prueba con textos nuevos.

## 8. Lo que esto no dice

- **No son informes españoles.** Son italianos traducidos por un modelo, con la redacción de unas
  pocas personas. Cómo escribe cada clínica puede cambiar el resultado.
- **La respuesta correcta la pusieron dos modelos de lenguaje**, no dos dentistas.
- **Se mide lo que dice el informe**, no lo que tiene el paciente.
- **No responde siempre igual.** Al preguntar todo otra vez en el orden contrario cambiaron 6 de 1.706
  casillas: 1 en `escaneos`, 4 en `cbct`, 1 en `frases` y ninguna en `tablas`.
- **Solo lee seis hallazgos.** Endodoncias, implantes, fracturas o lesiones del ápice no los busca.
- **No prueba lo que entra sin revisión.** En los 296 informes y las 60 frases no hubo ni un número ni
  una transcripción: todo lo leído era inferido. Eso solo lo prueban las tablas y el corpus sintético,
  que están escritos aquí.

## 9. Qué ha cambiado después de la prueba

El 30 y el 31 de diciembre, antes de juntar esto con el programa, otros agentes revisaron el código
seis veces con frases e informes inventados para hacerlo fallar. Encontraron esto, que está
corregido:

- **Un número dentro de una frase entraba sin revisión**, también con las reglas solas: «el diente 14
  no tiene dos raíces» daba dos raíces. El primer arreglo miraba solo hasta la coma o el punto más
  cercano, y seguía entrando «Mancha blanca en la 36. Saliva: pH 6,8». Ahora se mira todo.
- **Un hallazgo entraba con las reglas solas si aparecía su palabra**, aunque fuera en «sin caries» o
  en la casilla vacía de un formulario.
- **Lo que va bajo «Plan de tratamiento», «Antecedentes» o «Visita anterior»** entraba como lo que
  hay hoy. El primer arreglo tenía una lista de esos títulos, y no se acaba nunca: «Plan de
  tratamiento.», con punto, ya no estaba. Ahora es al revés: hay que entender el título entero.
- **Un subtítulo borraba el título de encima.** Bajo «Plan de tratamiento», bastaba con un «Cuadrante
  1», la cabecera de la tabla o el número de página para que lo de debajo entrara como hecho. Ahora
  solo quita la duda un título que empiece otro apartado, como «Exploración», y no si ya había
  salido, porque entonces es la cabecera de la hoja. Lo de una visita anterior solo acaba en uno que
  diga «actual»: ese día también se exploró.
- **«3.2 Plan de tratamiento» se tomaba por una fila de la 32**, y dos visitas pasaban por una sola si
  la última llevaba la fecha del informe.
- **Otra parte del informe lo negaba**: «En la 36 no se confirma la caries», «No hay caries», o la
  columna del estado con «Pendiente» o «Resuelta».
- **Un dato era de otra cosa o de otra pieza**: «bracket ausente», «Tercer molar: caries» debajo del
  17, una tabla con los dientes en la cabecera, el pH de la boca en un renglón suelto, el «12.» de una
  lista.
- **Si una pieza salía dos veces, el segundo sitio borraba el primero** sin avisar.
- **Que coincidieran el modelo y las reglas bastaba para transcribir**, y dentro de una frase se
  equivocan en lo mismo: en «ausente en el informe anterior» los dos pueden ver un diente que falta.
- **Una respuesta contradictoria del modelo entraba** como si fuera segura.
- **El informe podía salir de la máquina** por el proxy del sistema o con un modelo en la nube.
- **La frase, con el nombre del paciente, podía quedar guardada** con el caso.
- **Cada forma nueva que se aprendía a leer traía su propio fallo.** Con las reglas de la cuarta
  revisión entraba un dato falso en los 38 informes de la quinta y en ninguno con las de antes de
  empezar: casi todos eran listas con comas, como «Diente 16, restauración.», que ellas no leen. Por
  eso ahora hacen falta dos lecturas, y la estricta solo puede quitar. Una prueba lo comprueba con
  textos al azar.
- **`denticion.py` apuntaba lo leído por el modelo** como dicho por una persona, y al proponerlo sin
  apuntarlo daba por presentes, con `--resto-presentes`, las piezas que el informe da por perdidas.
  Ahora no escribe la lista hasta que una persona decide. Tampoco si un informe no se ha podido leer
  o dice de otra manera que falta algo: «Dientes 14 y 15 ausentes».
- **Lo que se descartaba dejaba de contar para esa lista.** Si un informe da la 14 por ausente y otro
  le apunta una caries que va a revisión, salía ausente sin decir que se contradicen. Y con un diente
  de leche descartado, `--resto-presentes` daba por presente al que le sucede. Ahora también pregunta.
- **Un título pegado a la primera fila se la llevaba sin avisar.** Algunos PDF dan «HallazgosDiente
  16 Diente, 3 raíces». Ahora el título va en su renglón.

**La prueba del §7 sigue valiendo**, porque lo que se le pregunta al modelo es lo mismo: las
instrucciones tienen la misma huella (`e443816105fb`), los 672 textos dan las mismas preguntas y, con
las respuestas guardadas, salen las mismas cifras. L5 no tenía respuestas guardadas y se ha vuelto a
leer con el modelo: ningún valor falso, y el 97,8 % de lo que viene en tabla.

**Las reglas solas leen lo mismo que antes de empezar, sin lo falso.** Sobre el corpus sintético, los
mismos 57 valores de 71 (97,8 % en tabla y 43,5 % en prosa) y ninguno de los tres falsos que metían.
El único informe real en tabla que hay aquí se lee igual, valor por valor.

**Informes en los que entra algún dato falso con las reglas.** Son inventados, y escritos para hacer
fallar a la versión que había delante. No dicen cuánto falla con informes de verdad. `develop` es el
programa antes de este cambio. «En filas» son los mismos informes con cada dato en la fila de su
pieza, que es lo que `develop` sabe leer:

| Textos | Como se escribieron: `develop` | ahora | En filas: `develop` | ahora |
|---|---:|---:|---:|---:|
| 85 de la tercera revisión | 39 | 0 | 71 | 0 |
| 129 más, escritos para probar su arreglo | 65 | 1 | 110 | 3 |
| 70 de la cuarta | 31 | 0 | 63 | 0 |
| 333 más, escritos para probar el suyo | 35 | 0 | 333 | 0 |
| 38 de la quinta | 0 | 0 | 23 | 0 |
| **655** | **170** | **1** | **600** | **3** |

Cada arreglo intermedio dejaba pasar casi todo lo que traía la revisión siguiente: 82 de los 85, 69 de
los 70 y los 38. Con las dos lecturas, la sexta probó 2.263 informes más y otros miles al azar, y no
entró nada que `develop` no leyera.

De las 84 frases de la segunda revisión entra mal una, la de una fe de erratas, y ese informe va a
revisión.

**Lo que se sigue colando**, igual que en `develop`:

- Un título con dos puntos y algo detrás («Informe de seguimiento: qué hacer»), o largo y con punto
  («Antecedentes odontológicos del paciente.»).
- «Odontograma» debajo de «Presupuesto» o de «Plan de tratamiento»: se toma por un apartado nuevo.
- «Antecedentes Diente 16 …» en el mismo renglón: esa fila va a revisión, pero las de debajo entran.
- Lo que cambia los datos en una frase encima o debajo de la tabla: «Lo que sigue es de su hermano»,
  «Pendiente de realizar.».
- «Caries (restauración)» da las dos cosas.
- Con dos pH distintos de la misma pieza queda el primero, y el informe va a revisión.

**Lo que cuesta.** En las 20 tablas generadas, 7 de 29 hallazgos dejan de entrar sin revisión, porque
detrás de un hallazgo hay que entender también la casilla de al lado. Detrás de un número solo se
busca lo que lo anula: exigir que se entienda mandaría a revisión 47 de 115. Hay cosas que antes
entraban y ahora mira una persona, con su aviso:

- un hallazgo con un porcentaje al lado, un implante, una fila que acaba en «fracturado», dos pH en
  la misma línea o renglones vacíos entre las casillas de una fila;
- el informe entero, si lo de encima no se entiende o suena a otro día: «Primera visita»,
  «Tratamientos previos», «Estudio previo a implantes», o el nombre del paciente suelto justo encima
  de los dientes, que no se distingue de un título.

Los 103 títulos y las 25 cabeceras de tabla corrientes que trajo la cuarta revisión se leen todos.

**De «Extracciones: 14, 24» solo avisan las reglas.** Con el modelo decide él, y si dice que no falta
ninguna no hay aviso. Avisar también entonces daría 115 avisos más en los 494 textos usados hasta
aquí, y ninguna de esas piezas constaba como ausente en la respuesta correcta (12 se podían discutir).

**Queda sin corregir**, porque cambiaría las preguntas y haría falta otra prueba con textos nuevos:

- Se pregunta por números que no son piezas: fechas («12/11/24»), teléfonos, edades. Si el modelo
  contesta algo, va a revisión.
- «Del 13 al 23, excepto el 12» incluye la 12. Va a revisión.
- «Cuadrante 1: 6 con caries», «faltan los cordales» e «implante en posición 14» no se leen, y no se
  avisa. Con las reglas solas, tampoco un hallazgo fuera de las filas «Diente NN», salvo que diga que
  falta una pieza.
- Una línea con muchas piezas y cosas distintas junta más de diez casillas en una pregunta.
- Un «#12» que no es una pieza («Informe #12») hace que no se lea nada. Se avisa.

Lo de las fechas y las edades, lo de «excepto el 12» y lo de las líneas con muchas piezas se corrige
en el §10.
