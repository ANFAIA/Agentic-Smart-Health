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
  manifiesto. Los avisos viajan en el fichero; lo que bloquea sale por la compuerta, y enviar o no
  lo decide una persona. Un caso urgente no se bloquea ni en tratamiento ni en segunda opinión.
- **Va en un fichero nuevo,** `clinical/record.json`, con su extensión `uos_record`, que nadie está
  obligado a leer. `clinical/observations.json` no cambia: es la transcripción de los informes, y un
  lector de hoy tiene que seguir abriendo el caso.
- **Cada entrada tiene un identificador** que se conserva en las versiones siguientes del caso, como
  pedía el [ADR 006](006-preguntar-al-caso.md), §4.
- **El programa guarda y no calcula:** ni estadio, ni grado, ni riesgos. Una nota sin su escala se
  rechaza, porque un «grado 2» de movilidad es hasta 1 mm en una escala y más de 1 mm en otra.
- **El signo se escribe en cada fichero.** El margen de la encía es positivo cuando está retirada. Con
  el mismo código LOINC, la
  [encuesta de salud de EE. UU.](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2013/DataFiles/OHXPER_H.htm)
  lo escribe en negativo y la
  [guía dental alemana](https://fhir.cognovis.de/dental/0.68.0/periodontal-measurements.html), en
  positivo.
- **Nada que identifique.** Ni nombres, ni número de colegiado, ni fecha de nacimiento. Los ficheros
  se nombran por su contenido, porque el nombre que les puso la clínica lleva a menudo el del
  paciente. El texto libre dice si alguien lo ha revisado.
- **Los códigos SNOMED CT y LOINC van como propuestos,** con su nombre en inglés y la atribución que
  pide cada licencia. Nadie de terminología ha revisado la equivalencia.

## 3. Lo que el caso ya sabía

Al escribir el `.uos`, la ficha se completa con lo que ya consta: qué piezas hay, cuáles faltan y
cuáles son implantes, de la lista de piezas; las caries y las piezas ausentes que un patrón leyó en
los informes, y qué imágenes viajan. Lo que propuso un modelo se queda en `derived/`.

Esas entradas llevan `author: software` y no llevan fecha, porque nadie ha leído la del documento. Si
no coinciden con lo que puso la persona, viaja lo de la persona y la diferencia sale por la compuerta.
De si una pieza está se ocupa el [ADR 008](008-contradicciones.md), que sabe cuándo no chocan.

## 4. Lo que se descartó

- **Una clase por campo.** Son más de cien, y cambiarán en cuanto los mire un dentista.
- **Ampliar `observations.json`.** Mezclaría lo que dice un informe con lo que rellena una persona, y
  obligaría a cambiar su versión: un lector de hoy rechazaría el caso.
- **Publicar ya el esquema JSON de la ficha.** El tag `uos-spec-v0.4-draft` sirve los publicados y no
  se puede mover. Este lo genera `uos.esquema.esquema_de_la_ficha()` y saldrá con la próxima versión
  del formato.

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
- **`uos.consulta` todavía no lee la ficha.** Dice que el caso la trae y que no la lee.
