# Leer informes en prosa con un modelo que no sale de la máquina

> **Estado (2027-01-02): probado dos veces. Se queda como opción y no se recomienda.** La primera cumplió
> cinco de los siete criterios (§7). Se arregló lo que falló y se repitió con textos nuevos: cumple seis
> (§11). De los informes de verdad, traducidos al español, lee entre el 95 y el 99 % de lo que dicen, y
> las tablas, enteras. Falla en los de CBCT: acierta el 92,9 % de lo que da por hecho, y se pedía el 95.
> Casi todo viene de una abreviatura, «e.d.» («elemento dentale», un diente): si el informe dice que
> están, los da por ausentes.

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

## 10. La segunda prueba

El 1 de enero de 2027 se arregló lo que falló en el §7 y se preparó otra prueba, con textos nuevos y
los mismos siete criterios. **Todo esto se fijó antes de que el modelo leyera ninguno de esos textos.**
La ejecución es una sola y sale del commit en que esto se fusiona.

### Qué ha cambiado en el lector

El modelo es el mismo, `gemma4:12b`. Cambia lo que se le da y cómo se le pregunta:

| Fallaba en | Ahora |
|---|---|
| Una palabra que no conoce, o el hueso perdido dicho de otra manera | Las instrucciones dicen qué es cada cosa, y no solo cómo se suele llamar: ortodoncia fija es «una parte fija de un aparato de ortodoncia, o algo pegado que lo une a los de al lado» |
| Lo que hay al lado de un hueco, y las listas donde no todas las piezas tienen lo mismo | Una casilla por pieza. Antes, una por lista |
| Lo que se aclara en otra frase | Si el informe no cabe en una sola pregunta, va entero en todas |
| Un número que no es una pieza | Se le dice que una edad, una fecha o una medida no cuentan |

No se han puesto en las instrucciones las frases que fallaron. Dos de las palabras sí, como ejemplo:
«tubo» y «bolsa ósea».

Además, **se le pregunta lo mismo de tres maneras y entra lo que dicen al menos dos**: elegir de la
lista, decirlo antes con sus palabras, y contestar sí o no a cada cosa. Cada una se equivoca en frases
distintas. Lo que solo ve una no entra, pero sale a revisión con su frase. Tarda unas tres veces más:
unos 3 segundos en un informe corto y medio minuto en una tabla de 32 piezas.

También cambia cómo parte el código el informe, que es lo que le pone cada frase delante al modelo.
Fallaba en maquetaciones que no se habían probado:

- la pieza como título y lo que tiene, debajo de una línea en blanco: la frase llegaba sin su pieza;
- una tabla con un guion en las filas vacías, o toda en minúsculas: juntaba dos filas;
- una tabla con las filas numeradas: la fila 11 se tomaba por la pieza 11;
- «n.16», sin espacio: no se preguntaba.

Y si algo no cabe en la memoria del modelo, ahora falla y se dice. Antes el servidor quitaba una parte
y contestaba como si nada.

### En los textos ya usados, antes y después

Con ellos se ha diseñado, así que esto no prueba nada: solo dice si va en la buena dirección.

| Lo que se usó en la primera prueba | Entonces: precisión · cobertura | Ahora |
|---|---|---|
| `escaneos` en español (160 informes) | 98,1 · 100 % | 97,8 · 100 % |
| `cbct` en español (136) | 98,1 · 95,3 % | 98,2 · 98,2 % |
| `frases` (60) | 88,1 · 87,4 % | 96,9 · 100 % |
| `tablas` (20) | 99,8 · 93,1 % | 99,8 · 99,6 % ¹ |
| Dudas dadas por hechos | 2 de 54 | 0 de 54 |
| Informes sin nada que leer donde lee algo | 5 de 105 | 3 de 105 |
| Corpus sintético: falsos · en tabla · en prosa | 0 · 97,8 · 78,3 % | 0 · 97,8 · 82,6 % ¹ |

¹ Medidas las últimas, el 2027-01-01 a las 22:31, con las instrucciones ya cerradas (`9e352f7d395a`). Son
de lo ya gastado, como las demás, y no deciden nada. Con la versión anterior, las tablas daban 100 · 99,8 %.

**También con textos de diseño nuevos.** Para no mirar siempre las mismas frases, otros dos modelos
escribieron, sin saber nada del lector y con [otros
encargos](informes-en-prosa-local/encargos.md#solo-para-diseñar), 60 informes cortos con trampa y una
lista larga de expresiones. Son `diseno2`. Con ellos se ensancharon algunas definiciones: la furca, el
arco y la ligadura, el perno. En los 60 informes acierta el 99,0 % y lee el 97,9 %. De las 351
expresiones, 275 dicen uno de los seis hallazgos y lee 266, el 96,7 %; en las otras 76 no inventa nada.
Las que no entiende son raras, como «hipodoncia» o «icdas 5».

Cambiar dos palabras de las instrucciones mueve tres o cuatro frases, unas a mejor y otras a peor. Las
cinco últimas versiones aciertan entre el 96,8 y el 98,3 % en las 168 frases de diseño. Esa diferencia
es ruido, y no se ha seguido buscando.

### Los textos nuevos

Tantos como en la primera prueba, y ninguno usado antes para el lector:

| Conjunto | Qué son |
|---|---|
| `escaneos` | 160 casos de Bite2Text que no estaban en `diseno` ni en `prueba`, con la misma composición: 110 · 35 · 15 |
| `cbct` | 136 pacientes de CBCT-Report. Los que tienen un solo informe se gastaron todos, así que salen de los 361 que tienen dos o tres, un informe al azar de cada uno. Quedan 225 |
| `frases` | 60, con 106 hallazgos afirmados y 22 informes sin ninguno |
| `tablas` | 20 de 32 piezas, con 579 hallazgos, en cinco maquetaciones y con 29 expresiones que tampoco eligió quien cambia el lector |

**Quién los ha hecho.** Escribir, anotar, decidir, traducir y proponer las tablas, lo han hecho otros
modelos de Claude en llamadas sueltas, sin más información que [su
encargo](informes-en-prosa-local/encargos.md). **Quien ha cambiado el lector no los ha leído**: ha
visto cuentas.

- **`escaneos` y `cbct`** los anotan dos por separado y los traduce un tercero, como en el §4. En la
  traducción, los números son los mismos y van en el mismo orden.
- **`frases`**: uno las escribe con su respuesta y otro las contesta sin verla. Cinco se rehicieron
  antes de eso, porque se parecían demasiado a una de la primera prueba.
- **`tablas`**: uno propone las palabras y las maquetaciones, y un programa saca las piezas al azar.
  Dos dijeron por separado qué es cada expresión y leyeron una tabla de cada maquetación. De las 30
  expresiones se quitó una, que con las reglas del §4 no basta para dar un diente por ausente. Se quitó
  sin mirar cuál era.

| Conjunto | Los dos lo afirman | Los dos lo dudan | Uno lo afirma y otro lo ve discutible | Uno afirma o duda y otro dice otra cosa |
|---|---:|---:|---:|---:|
| `escaneos` | 367 | 53 | 5 | 2 |
| `cbct` | 490 | 11 | 13 | 3 |
| `frases` | 106 | 7 | 1 | 0 |

Esos cinco valores los decidió un tercero.

⚠️ **Las palabras de las tablas son corrientes, y casi todas han salido ya en el diseño.** De las 30
que se propusieron, 26 están también en alguna de las listas usadas para diseñar, 25 de ellas en la de
351. Se ha contado sin mirar cuáles son. Lo nuevo en `tablas` son las maquetaciones y las
combinaciones. Con el resultado se dará aparte el de las expresiones que no habían salido.

### Qué tiene que salir

Lo mismo que en el §6, con los mismos límites:

| | Criterio | Dónde |
|---|---|---|
| **L1** | Cobertura ≥ 95 % | `escaneos` y `cbct` en español, cada uno |
| **L2** | Precisión ≥ 95 % | Los mismos |
| **L3** | Dudas dadas por hechos ≤ 10 % | Los dos juntos |
| **L4** | Informes sin nada que leer donde lee algo ≤ 5 % | Los dos juntos |
| **L5** | Ningún valor falso, y la parte en tabla no peor que con las reglas (97,8 %) | El corpus sintético |
| **L6** | Precisión y cobertura ≥ 90 % | `frases` |
| **L7** | Precisión ≥ 99 % y cobertura ≥ 97 % | `tablas` |

Los originales en italiano y la repetición en el orden contrario se publican y no deciden. **Si pasan
los siete**, `--informes-en-prosa` se recomienda para informes que no vengan en tabla. **Si falla
alguno**, se queda como opción y se dice cuál. En los dos casos las reglas siguen siendo lo que se usa
si no se pide otra cosa, y lo que solo lee el modelo va a una persona.

### Qué queda fijado

`gemma4:12b` (pesos `6114515d63c1`), Ollama 0.40.26, temperatura 0, semilla 0 y 8.192 *tokens* de
contexto. Y estas huellas (principio del sha256):

| Qué | Huella |
|---|---|
| Lo que se le dice al modelo | `9e352f7d395a` |
| `lector_local.py` | `38a2004e0371` |
| `escaneos`: en español · en italiano · respuesta | `cc8f21e022e4` · `d0b9874a8261` · `17fe2fe69806` |
| `cbct`: en español · en italiano · respuesta | `36cd928bc0d1` · `9f666e7c7a56` · `41aae7b1f251` |
| `frases-prueba2.json` | `0e67fccfa7c8` |
| `tablas-prueba2.json` | `91e74ef1cc4d` |

Las órdenes, una sola vez y sin cambios sin guardar. Van en turnos de 25 minutos, porque la tarjeta se
comparte. `lee` guarda cada informe, y repetirla solo pregunta lo que falte o haya fallado por una
causa técnica:

~~~bash
B="uv run python scripts/benchmark_informes.py"
$B lee escaneos-prueba2 cbct-prueba2 --idioma es
$B lee frases-prueba2 tablas-prueba2
$B lee escaneos-prueba2 cbct-prueba2
$B puntua escaneos-prueba2 cbct-prueba2 --idioma es
$B puntua frases-prueba2 tablas-prueba2
$B puntua escaneos-prueba2 cbct-prueba2
uv run python scripts/eval_informes.py --backend local
$B repite escaneos-prueba2 cbct-prueba2 --idioma es
$B repite frases-prueba2 tablas-prueba2
~~~

## 11. Qué ha salido en la segunda prueba

Una sola ejecución, la noche del 1 al 2 de enero de 2027, desde el commit `3aeb179`, sin cambios sin
guardar y con las huellas del §10. Ningún informe falló por una causa técnica.

| | Criterio | La primera vez | Ahora | |
|---|---|---|---|---|
| **L1** | Cobertura ≥ 95 %, en cada uno | 100 · 95,3 % | `escaneos` 99,5 % (366 de 368) · `cbct` 95,5 % (471 de 493) | cumple |
| **L2** | Precisión ≥ 95 %, en cada uno | 98,1 · 98,1 % | `escaneos` 98,1 % (366 de 373) · `cbct` **92,9 %** (471 de 507) | **no cumple** |
| **L3** | Dudas dadas por hechos ≤ 10 % | 3,7 % | 3,1 % (2 de 65) | cumple |
| **L4** | Lee algo donde no hay nada ≤ 5 % | 4,8 % | 4,4 % (5 de 113) | cumple |
| **L5** | Corpus sintético: ningún valor falso, y en tabla ≥ 97,8 % | 0 · 97,8 % | 0 falsos y 97,8 % | cumple |
| **L6** | `frases`: precisión y cobertura ≥ 90 % | 88,1 · 87,4 % | 93,3 % (97 de 104) y 91,5 % (97 de 106) | cumple |
| **L7** | `tablas`: precisión ≥ 99 % y cobertura ≥ 97 % | 99,8 · 93,1 % | 100 y 100 % (579 de 579) | cumple |

Como falla uno, `--informes-en-prosa` **se queda como opción**, que es lo que estaba escrito. No se ha
tocado el lector después de ver esto.

Lo que se arregló funciona con textos nuevos: pasan las frases con trampa y las tablas, que son los dos
criterios que fallaron la primera vez. L1 y L6 pasan por poco. Remuestreando los informes, la cobertura
de `cbct` va del 92,0 al 98,2 % y la de `frases`, del 75 al 100 %. La precisión de `cbct` va del 85,4 al
98,0 %, porque los fallos están en muy pocos informes: 117 de los 136 se leen sin ningún fallo.

### En qué falla

**Casi todo son abreviaturas.**

- **«e.d.»** es «elemento dentale», un diente. El modelo lo toma por una ausencia y entiende lo contrario de lo que
  pone: si el informe dice que están los e.d. del 38 al 48, da por ausentes los dieciséis. Son 24 de los
  36 valores falsos de `cbct`, en tres informes.
- **«p.d.»**, «pieza dental», es como la pasó a veces al español quien tradujo. El código no conoce esa
  abreviatura, toma su punto por el final de la frase, y el número se queda sin lo que se decía de él.
  Así se pierden 11 de los 22 hallazgos que faltan y salen 3 de los falsos.
- Lo mismo pasa en una de las `frases`: «Aus. 16, 26. Obt. 36 OD, 46 MOD. Car. 37 D.». A cada pieza le
  toca lo de la siguiente. Ella sola da 5 de los 7 falsos y los 9 perdidos.

En los 168 informes de `cbct` con los que se diseñó, «e.d.» sale en 2. En los 136 nuevos, en 37. Al
traducirlos se quedó así en 18, y en 19 es «p.d.»:

| `cbct` en español | Informes | Precisión | Cobertura |
|---|---:|---:|---:|
| Con «e.d.» | 18 | 69,1 % (56 de 81) | 90,3 % (56 de 62) |
| Con «p.d.» | 19 | 96,2 % (76 de 79) | 85,4 % (76 de 89) |
| Sin ninguna de las dos | 99 | 97,7 % (339 de 347) | 99,1 % (339 de 342) |

Esta tabla se ha hecho después de ver los fallos: explica el resultado y no lo cambia. Cada clínica
abrevia a su manera, y los informes de otra traerán otras.

**No es cosa de la traducción.** En los originales en italiano salen 98,7 y 99,5 % en `escaneos`, y 88,2 y
98,4 % en `cbct`. Ahí todo son «e.d.», y 53 de los 65 valores falsos son dientes que están y da por
ausentes.

**La culpa es, al menos en parte, de un ejemplo de las instrucciones.** Dice «Assenza di e.d. 46-47», y es
la primera vez que el modelo ve la abreviatura. Se ha comprobado después de puntuar, volviendo a leer los
ocho informes en los que más falla por esto, tres en español y cinco en italiano:

| | Valores falsos | Aciertos, de 12 |
|---|---:|---:|
| Como está | 77 | 5 |
| Sin «e.d.» en el ejemplo | 24 | 8 |
| Con «elemento» en vez de «e.d.» en el informe | **0** | **12** |

Son informes elegidos porque fallaban: la tabla dice de dónde viene el fallo, no cuánto acertaría.

**Lo demás** son casos sueltos. Los que más se repiten:

- Un diente que aún no ha salido, dado por ausente: 3 valores en `escaneos`.
- Hueso perdido en la punta de la raíz, que no es el que sujeta el diente: 3 en `cbct`.
- «52-62», que eran dos dientes, leído como un tramo: 2 en `escaneos`. Desmineralizaciones leídas como
  caries: otros 2.
- Tres piezas que el código no ve, por un número pegado a la coma de antes («oclusal,35») o escrito
  «3-6».

**Las palabras de las tablas que no habían salido en el diseño** son cuatro: «aparatología fija de
ortodoncia», «bracket de autoligado», «incrustación de cerámica» y «reconstrucción con resina
compuesta». Lee los 69 hallazgos que se dicen con ellas.

**Al preguntar todo otra vez**, en el orden contrario, cambian 46 de 8.427
casillas, todas en `cbct`. En los otros tres, ninguna.

### Qué haría falta

- **Que el código escriba entera la abreviatura antes de preguntar**, «e.d.» y «p.d.», y que no tome su
  punto por el final de la frase. Cambiar solo el ejemplo no basta.
- **Una tercera prueba, con textos nuevos**, porque estos ya se han visto. Hasta entonces sigue como
  opción. No está hecho ni empezado.
