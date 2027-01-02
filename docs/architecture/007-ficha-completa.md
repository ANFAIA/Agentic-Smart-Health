# ADR 007 — La ficha del caso y lo que le falta

| | |
|---|---|
| **Estado** | **Propuesto** |
| **Fecha** | 2026-12-28 |
| **Ámbito** | Qué guarda un `.uos` de un caso además de la imagen, y cómo se sabe qué falta antes de enviarlo |
| **Código** | [`core_schemas.ficha`](../../packages/core-schemas/src/core_schemas/ficha.py), la forma de un dato · [`uos.ficha`](../../packages/uos/src/uos/ficha/__init__.py), las tablas y la comprobación · [`scripts/ficha.py`](../../scripts/ficha.py) |

## 1. El problema

El formato guarda bien la boca y mal el caso. No sabe por qué viene el paciente, qué alergias
tiene ni de qué material es la corona que se encarga, y nadie avisa de lo que falta antes de
enviarlo. Es un fallo corriente: de
[1.891 derivaciones suecas](https://pmc.ncbi.nlm.nih.gov/articles/PMC5695263/), el 72 % no decía
nada de las alergias y el 60 % nada de la medicación.

Y un hueco engaña. «No tiene alergias» y «nadie se lo preguntó» se ven igual en blanco, y para
quien trata al paciente son lo contrario.

## 2. Qué se decide

**Un solo tipo de dato, y todo lo demás en tablas.**

- **Todas las entradas tienen la misma forma:** el campo, a qué se refiere, el estado, el valor, la
  unidad, la escala si es una nota, la fecha, quién lo puso por su función y de dónde sale.
- **Lo que cambia son filas de un CSV.** `campos.csv` dice qué campos hay y qué admite cada uno;
  `reglas.csv`, qué bloquea y qué avisa para cada destino; `codigos.csv`, los códigos, y
  `fuentes.csv`, de dónde sale cada cosa. Añadir un campo es añadir una fila.
- **Hay cuatro estados, y el blanco es que no hay entrada:**

  | Estado | Qué quiere decir | Si la regla bloquea |
  |---|---|---|
  | `known` | se conoce el valor | sale |
  | `absent` | se preguntó o se miró, y no lo tiene | sale |
  | `unknown` | se preguntó y nadie supo contestar | sale con aviso |
  | `not_asked` | nadie preguntó ni miró | sale con aviso |
  | en blanco | nadie ha dicho nada | no sale |

  En el laboratorio, `unknown` y `not_asked` también bloquean: sin el dato no se puede fabricar.
- **Que falte algo no invalida el caso.** El validador dice si la ficha está bien escrita. La
  comprobación dice si está completa para quien la recibe, según el `purpose_of_use` del
  manifiesto. Un caso urgente no se bloquea ni en tratamiento ni en segunda opinión.
- **Lo que falta viaja con el caso, también lo que bloquea.** El `.uos` se escribe siempre, porque es
  además el registro de la clínica. En `notices` va cada hueco con su `action`, `block` o `warn`, y
  mientras haya uno que bloquee el caso no es `UOS-Distributable`. Sale también por la compuerta, y
  enviar o no lo decide una persona.
- **Lo que nadie preguntó también se dice.** Si una regla depende de una pregunta en blanco, no se
  sabe si falta algo: va como `unchecked`, con lo que depende de ella. Una regla que es solo una frase
  no pide nada, y no deja nada sin comprobar. Y la pregunta que enciende una regla la pide otra; si no,
  esa regla no saltaría nunca y nadie se enteraría. Las que solo la apagan no se piden, como si hay
  dientes enfrente (`opposing_teeth`) o si el implante lo puso otro (`implant_placed_elsewhere`): en
  blanco, la regla sigue puesta.
- **Una regla que solo se apoya en este documento avisa, y no bloquea.** Son dos: una imagen anterior
  al último tratamiento, y el estado de cada pieza en investigación y entrenamiento, porque un diente
  que falta sin decirlo se aprende como si estuviera.
- **De lo que se repite, la que no lleva número es la primera.** El resultado del primer tratamiento
  no contesta por el segundo.
- **Va en un fichero nuevo,** `clinical/record.json`, con su extensión `uos_record`, que nadie está
  obligado a leer. `clinical/observations.json` no cambia: es la transcripción de los informes, y un
  lector de hoy tiene que seguir abriendo el caso.
- **Cada entrada tiene un identificador** que se conserva en las versiones siguientes del caso, como
  pedía el [ADR 006](006-preguntar-al-caso.md), §4.
- **El programa guarda y no calcula:** ni estadio, ni grado, ni riesgos. Una nota sin su escala se
  rechaza, porque un «grado 2» de movilidad es hasta 1 mm en una escala y más de 1 mm en otra.
- **El signo se escribe en cada fichero, letra por letra.** El margen de la encía es positivo cuando
  está retirada. Con el mismo código LOINC, la
  [encuesta de salud de EE. UU.](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2013/DataFiles/OHXPER_H.htm)
  lo escribe en negativo y la
  [guía dental alemana](https://fhir.cognovis.de/dental/0.68.0/periodontal-measurements.html), en
  positivo. Por eso va sin código, y un fichero con otro texto se rechaza.
- **Nada que identifique.** Ni nombres, ni número de colegiado, ni fecha de nacimiento. Los ficheros
  se nombran por la `uri` de su asset, porque el nombre que les puso la clínica lleva a menudo el del
  paciente, y ningún error repite un valor ni un nombre: los errores se guardan. Con el número de
  serie o el UDI de un implante, el caso se declara `identified`. Lo escrito a mano dice si alguien lo
  ha revisado, y sin revisar el caso no es `UOS-Distributable`.
- **Los códigos SNOMED CT y LOINC van como propuestos,** con su nombre en inglés y la atribución que
  pide cada licencia. Nadie de terminología ha revisado la equivalencia. Ante la duda no va ninguno:
  un código equivocado no se distingue de uno bueno.

## 3. Lo que el caso ya sabía

Al escribir el `.uos`, la ficha se completa con lo que ya consta: qué piezas hay, cuáles faltan y
cuáles son implantes, de la lista de piezas; las caries y las piezas ausentes que un patrón leyó en
los informes, y que el CBCT es un CBCT. Una caries no se apunta donde consta que no hay diente: el
informe que la vio puede ser de antes de perderlo. De un JPG no dice nada, porque puede ser una foto o una
radiografía: lo tiene que decir una persona, y mientras no lo diga falta. Lo que propuso un modelo se
queda en `derived/`.

Esas entradas llevan `author: software` y no llevan fecha: la del informe viaja con su dato, en
`observations.json`. Si no coinciden con lo que puso la persona, viaja lo de la persona y la
diferencia sale por la compuerta. También si lo dijo de toda la boca: «sin caries» choca con la caries
que un informe da en la 16.
De si una pieza está se ocupa el [ADR 008](008-contradicciones.md), que sabe cuándo no chocan.

## 4. Lo que se descartó

- **Una clase por campo.** Son más de cien, y cambiarán en cuanto los mire un dentista.
- **Ampliar `observations.json`.** Mezclaría lo que dice un informe con lo que rellena una persona, y
  obligaría a cambiar su versión: un lector de hoy rechazaría el caso.
- **Publicar ya el esquema JSON de la ficha.** La etiqueta que sirve los publicados no se mueve para
  añadir otro. Este lo genera `uos.esquema.esquema_de_la_ficha()`, y mientras tanto la norma define la
  ficha con sus tablas (apéndice D).

## 5. Lo que esto no resuelve

- **Nadie ha revisado las listas.** Son una propuesta, con la fuente de cada fila. Faltan un
  dentista, un técnico de laboratorio y alguien de protección de datos.
- **Encuentra huecos, no errores.** Lo que está escrito puede estar mal.
- **La ficha no vale como prescripción.** La ley pide el nombre, el número de colegiado y la firma, y
  eso va en un documento aparte con el mismo código de caso. Queda por saber qué firma electrónica
  sirve.
- **El identificador sale del caso, el campo y el sitio.** Quien renumere dos medicinas cambia de cuál
  habla cada uno, salvo que copie los `id` de la versión anterior.
- **Hay trabajos a medias.** Las prótesis removibles, la ortodoncia y las guías quirúrgicas se pueden
  encargar, pero sus campos propios no están: solo sale un recordatorio.
- **Movilidad y furca no tienen escala por defecto.** La tiene que elegir un clínico.
- **No pregunta por el embarazo ni la lactancia,** que cambian qué se puede recetar. Mientras no haya un
  campo, el [servidor de consulta](006-preguntar-al-caso.md) lo dice en cada resumen.

Y esto está visto y sin hacer:

- **El validador se fía de `notices`.** No vuelve a calcular lo que falta, así que un programa que lo
  escriba vacío pasa por completo. Solo si no lo escribe se sabe que nadie lo ha mirado, y entonces el caso no
  es `UOS-Distributable`. Tampoco comprueba que estén los avisos de las licencias.
- **Nadie compara lo que dice `enclosure` con las mallas que van en el caso.**
- **Sin saber qué piezas hay, un solo punto de sondaje contesta por todo el sextante.** Los seis puntos
  se piden por pieza presente.
- **Un resultado dicho para todo el caso contesta por los tratamientos de varias piezas.**
- **Un guion o una interrogación valen como texto,** y una fecha futura vale como fecha.
- **La hemoglobina glicosilada no caduca.** El INR sí, a los tres días: su guía da un plazo.
- **De una prótesis completa, un aparato de ortodoncia o unos alineadores no se pregunta de qué arcada
  son.** Solo se comprueba que se adjunte una.
- **A quien pide elegir entre opciones no se le piden las opciones.**
- **Las fechas van exactas.** Lo dice la nota de `deidentification`, pero no se desplazan.
