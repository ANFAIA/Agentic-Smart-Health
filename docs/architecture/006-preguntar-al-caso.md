# ADR 006 — Preguntar al caso

| | |
|---|---|
| **Estado** | **Propuesto** |
| **Fecha** | 2026-12-28 |
| **Ámbito** | Consultar un `.uos` desde un asistente: quién pone las cifras y cómo se sabe de dónde salen |
| **Código** | [`uos.consulta`](../../packages/uos/src/uos/consulta.py), qué consta · [`uos-query-server`](../../apps/uos-query-server/README.md), el protocolo MCP |

## 1. El problema

Un asistente entiende la pregunta y redacta bien, pero a veces escribe cifras que no están en
ninguna parte. Quien lee no distingue la copiada de la inventada. Y el silencio también engaña: que
un informe no nombre una caries no quiere decir que no la haya.

## 2. Qué se decide

**El modelo elige qué consultar y redacta. El código pone las cifras y dice de dónde salen.**

- **Un solo sitio añade valores.** `Caso._anota` no recibe el valor: recibe el fichero y la ruta, y
  lo copia de ahí. Las consultas solo filtran esa lista. Una prueba hace todas las preguntas
  posibles a un caso sintético y sigue cada cifra hasta el contenedor con un lector aparte.
- **Lo que el caso no declara sale `null`** y se nombra en `no_declarado`. No se rellena.
- **Hay cuatro respuestas, no dos.** `no consta` es la de por defecto. `ausente` y `no examinado`
  solo salen si el caso lo declara:

  | Estado | Cuándo |
  |---|---|
  | `consta` | la fuente trae el valor |
  | `ausente` | el informe da la pieza por ausente, o lo dice la lista de piezas |
  | `no examinado` | lo dice la lista de piezas; o el caso declara una sola arcada, las etiquetas lo confirman y la pieza es de la otra |
  | `no consta` | todo lo demás |

- **Cada fuente contesta en su bloque.** Lo que propuso un modelo no se junta con lo transcrito. La
  lista de piezas tiene el suyo: la dio una persona o un informe, aunque viaje con la segmentación.
  Por eso sale sin capa. Con la del fichero, que es 3, los asistentes contaban que una pieza falta
  «según un modelo».
- **Cada dato dice a su lado quién lo dice,** en una frase para copiarla: «lo dice el informe del 11 de marzo
  de 2024», «lo dice la lista de piezas de la arcada superior, sacada de un informe», «lo vio un modelo en el
  escaneo», «lo propone un modelo». Solo en el nombre del bloque no bastaba: en la segunda prueba, tres de las
  cinco respuestas falsas de `gemma4` daban bien el dato y mal de quién es. La lista dice de qué arcada es,
  porque le atribuyeron que faltan piezas de la otra, y eso lo decía el informe. Y un color, que lo midió un
  programa y que qué diente es lo dijo un modelo, viaje donde viaje: hasta el 2027-01-01, con lo transcrito, y
  desde entonces en `derived/`.
- **Con una pieza salen también las medidas generales que la nombran.** El formato las guarda sin pieza, y
  solo su nombre dice dónde se tomaron: «Altura de hueso en la zona de la 36». Preguntados por ese hueso, dos
  modelos leyeron la 36 y contestaron que no constaba. Ahora van en el bloque de su fuente, con el mismo `id`
  que en el resumen y un aviso de que no son del diente. Vale el nombre de la pieza, su código o un tramo que
  la incluya («zona 35-37»). El código solo cuenta detrás de «la», «el», «en», «posición», «pieza», «diente»,
  «zona», «región», «tramo» o «implante», o si el nombre de la medida empieza por él, y si lo que sigue no dice
  que es otra cosa («en 12 cortes»). Suelto puede no ser una pieza: «Bolton 12», «ISQ 72». La regla es corta a
  propósito. En la duda la medida se queda solo en el resumen, porque darla de otro diente es peor. No se mira
  la línea del informe de la que salió, porque ahí van también el valor y el rango: el 83 de «83≤(%)≤100» sería
  un canino de leche.
- **La pieza se copia de una lista, con su código y su nombre.** Un modelo pequeño, al pasar «segundo
  molar superior derecho» a código FDI, consultaba otra pieza en 8 de 32 casos, y quien lee no lo
  nota. Explicarle los códigos no lo arregló, y admitir solo las palabras, tampoco: seguía
  traduciendo. Si el código y el nombre que da no son de la misma pieza, la herramienta lo rechaza. En
  la respuesta van también los dos: con solo el código, un modelo le puso a la 16 el nombre de la 26.
- **Lo que no puede faltar va en la respuesta.** El protocolo no obliga a que el programa le pase al
  modelo las instrucciones del servidor. Por eso cada respuesta acaba pidiéndole que cite y que no
  decida.
- **Cada campo se llama por lo que es.** Con los nombres del formato, los modelos contaron un `ph` como
  milímetros de pulpa, `occlusion` como la mordida del paciente y `confidence` como lo segura que es
  una caries. Un aviso al lado no lo arregló, y el nombre sí: en ocho preguntas, `gemma4` lo contó mal en
  tres con `confidence` y en ninguna con `firmeza_de_la_atribucion`.
- **Una medida sale con su error y de qué clase es.** Con la cifra sola se entiende que el valor acierta.
  Por eso un aviso dice si es precisión (lo que cambia al medirlo de otra forma) o exactitud (lo que se
  aparta de una referencia independiente), o que se intentó calcular y no se conoce. La respuesta acaba
  pidiendo que se copie ese aviso: sin eso, `gemma4` decía «un error de precisión de 0.3 mm» y se callaba que
  eso no dice si el valor es correcto. Cómo se calculó está en `leer_valor`. Si el caso no lo declara, lo dice
  `no_declarado`.
- **De una pieza se dice si una persona corrigió su borde en el escaneo.** Es un dato más, `borde
  corregido`, con su `id`: el papel de quien lo hizo, el día y cuántos vértices cambió. El resumen dice en qué
  piezas y quién corrigió cada una: con la lista sola, `gemma4` contestó que los corrigió un modelo. De la que
  no tiene corrección se dice «lo vio un modelo en el escaneo, y no consta que nadie lo revisara»: preguntado
  si alguien había revisado el borde de una, contestó que un modelo. Si alguien cambió las etiquetas y nadie
  lo ha declarado, o no se puede comprobar, lo avisa cada etiqueta, y el resumen una vez.
- **El texto que escribió otro va aparte.** Junto a un valor solo salen cifras, fechas, huellas y
  palabras de una lista cerrada. Lo demás va a `texto_de_terceros`, marcado como dato no fiable.
- **Si no se entiende, no se abre.** Se rechaza el contenedor inválido, el que exige una extensión
  desconocida y el que trae otra versión de la capa clínica: abrir este último contestaría «no
  consta» a cosas que sí constan. El que puede identificar al paciente se abre solo si lo pide
  quien arranca el servidor.
- **Un proceso, un caso, por `stdio`.** La ruta se da al arrancar y ninguna herramienta acepta otra.
  Sin red y sin escribir en disco. Es lo que limita el daño si un informe trae órdenes y el
  asistente les hace caso: aquí no hay nada que enviar ni que cambiar.

### La ficha del caso

La [ficha](007-ficha-completa.md) es lo que la clínica apunta: el motivo de la visita, la salud, la
medicación, el sondaje. Se rige por lo mismo que lo demás, y además:

- **Distingue ocho respuestas.** No caben en los cuatro estados de arriba, que son de una fuente entera
  y donde «ausente» es que falta la pieza. Por eso cada entrada lleva el suyo:

  | Respuesta | «¿Toma algún medicamento?» |
  |---|---|
  | `consta` | sí, Sintrom |
  | `hasta 2026-12-04` | clindamicina; se apuntó antes de ese día |
  | `ya no es así` | tomó ibuprofeno, y lo dejó |
  | `lo dejó en 2024-05` | alendronato, que puede dañar el hueso: cuenta aunque ya no lo tome |
  | `no tiene` | se le preguntó, y no toma ninguno |
  | `se preguntó y no se sabe` | se le preguntó, y no supo decirlo |
  | `no se preguntó ni miró` | no se le preguntó, y está apuntado así |
  | en blanco (sale en `sin_dato`) | la ficha no dice nada, ni si se preguntó |

- **Hay un bloque por cada quién y cada cuándo,** y su nombre lo dice: `ficha, dentista, 2026-11-28`.
  Lo que rellenó un programa va en el suyo, y avisa de que puede haberlo copiado del informe: no son dos
  fuentes. Lo que está en la ficha y en el informe sale en los dos sitios, coincida o no. Lo repite además
  cada entrada, cada frase y cada tabla del sondaje: «lo apuntó la higienista el 5 de junio de 2026». Solo en
  el nombre, `gemma4` le puso a una pieza que falta la fecha del bloque de al lado. Y un INR o una HbA1c
  llevan la suya en el nombre, `INR (medido el 2026-11-24)`: para `reglas.csv`, un INR de hace más de tres
  días ya es antiguo.
- **El resumen trae lo que no se puede callar:** la visita, la salud y todo lo que `reglas.csv` pide siempre
  para tratar a alguien. Si algo de lo que se pide siempre está en blanco, también lo dice. De cada pieza
  va lo que consta. Lo que no tiene o no se sabe no cabe, y avisa de que no sale. El resto, que pueden ser
  cientos de entradas, sale con cada pieza o por apartados, con `leer_ficha`. Esa herramienta solo aparece
  si hay ficha.
- **Con cada pieza va lo principal de la salud del paciente,** en un bloque aparte que se llama así:
  `ficha, salud del paciente`. Trae enfermedades, alergias, medicación y lo que frena la coagulación, y también
  lo que no tiene, lo que no se sabe y lo que no se preguntó, cada cosa con quién lo dice y su `id`. A «¿le
  puedo sacar la 16?», `gemma4` leyó la pieza y contestó sin decir que toma anticoagulantes. Avisar de qué hay
  algo apuntado y de dónde leerlo no bastó: en 2 de 23 respuestas sobre un tratamiento no lo leyó, y contestó
  que no consta ninguna alergia ni medicación de alguien que tiene las dos cosas. Los detalles, lo que ya no es
  así y lo que está en blanco siguen en `leer_ficha`, y la respuesta lo dice. Va igual con `buscar` y con los
  demás apartados de la ficha; con `leer_valor`, que solo comprueba una cita, no.
- **Lo que ya no es así lo dicen su nombre y su estado, y va en un bloque aparte.** Lo que dejó de tomar
  sale como `Medicamento (lo dejó en 2026-10)`, con el estado `ya no es así`, y en otro bloque:
  `ficha, dentista, 2026-11-28, ya no es así`. Va entero, con su dosis y la fecha en que lo dejó. Lo mismo un
  diagnóstico que se descartó, un tratamiento cancelado o un implante que se quitó. En la ficha eso está en
  otra entrada, y ponerla al lado no bastó: `gemma4` contó que el paciente toma algo que ya dejó. Solo en el
  nombre, contestó que «consta» una filtración descartada. Y en la misma lista que lo que toma, volvió a
  pasar una vez. Si lo apuntó otra persona u otro día, se dice:
  `Diagnóstico (descartado · higienista, 2026-12-15)`.
- **Un fármaco que puede dañar el hueso no se aparta aunque lo dejara.** La ficha apunta si lo toma o si lo
  tomó. Se queda con lo demás, y su nombre y su estado dicen `lo dejó en 2024-05`. También la frase que se copia:
  «lo dejó en 2024-05, lo apuntó el dentista el 20 de noviembre de 2026». Sin eso en la frase, `gemma4` se callaba
  que lo dejó en 3 de 17 respuestas. El campo se llamaba «fármaco que afecta al hueso», y contó que se toma para
  el hueso: por eso ahora dice que puede dañarlo.
- **Con una pieza sale también el encargo al laboratorio que la nombra.** El color y el material son del
  encargo, no de la pieza, y quien leía la 36 contestaba que el color de su corona no consta.
- **Un apartado recuerda que es solo la ficha.** Preguntado por la placa, un modelo leyó «encía y hueso» y
  contestó que no consta. La daba el informe.
- **Una fecha de fin que no había pasado al apuntarla no es que lo dejara.** Se queda con lo que toma, y su
  nombre, su estado y la frase que se copia dicen `hasta 2027-01-15`.
- **Una nota de antes no da por acabado lo que se apuntó después.** La ficha de una visita parte de la
  anterior, y el implante que lleva hoy salía como `ya no es así` por la fecha del que se quitó. Lo de hoy
  sale sin nada en su nombre, y la nota va con lo que ya no es así, como `(lo de antes)`. Lo mismo si volvió a
  empezar después de dejarlo. Con «lo dejó en 2025-02» en el nombre, `gemma4` contaba como dejado el
  anticoagulante que toma hoy, aunque el estado dijera `consta`.
- **Lo escrito a mano sale en `texto_de_terceros` debajo de ese nombre:** dentro de
  `Medicamento (lo dejó en 2026-10)`, `Ibuprofeno`. Sueltos, los textos eran una lista de nombres sin nada al
  lado, y de ahí la copiaba `gemma4`.
- **Los avisos que la ficha lleva dentro salen tal cual,** y los que bloquean, aparte. El servidor no
  calcula ninguno ni compara unas fuentes con otras.
- **O se entiende entera o no se lee.** Si es de otra versión, cada respuesta dice que la ficha está y no
  se ha leído. A medias, lo que se quedase fuera se contaría como que no consta. Si es de esta y está mal
  escrita, el contenedor no es válido y no se abre.
- **Un caso sin ficha no nota nada de esto:** ni una herramienta ni una letra de más en las respuestas.

## 3. El identificador se deriva

El formato no identifica cada valor. Aquí se forma con los 12 primeros caracteres del sha256 del fichero
y la ruta dentro de su JSON ([RFC 6901](https://www.rfc-editor.org/rfc/rfc6901)):

```
750008fe488b#/teeth/1/ph/value
```

Sale igual en cualquier máquina y se comprueba abriendo el ZIP. Tiene un límite serio: **cambia en
cuanto cambia un byte del fichero**, aunque el valor sea el mismo. Una cita vale para esa versión
del caso y no para la siguiente. Con la versión nueva, `leer_valor` contesta que no consta, y no
otro valor.

Las entradas de la ficha sí traen un identificador propio, que se conserva de una versión a otra. Aquí se
citan como todo lo demás, para que haya una sola forma de comprobar una cita.

## 4. Qué debería añadir el formato

Para después de la 0.4. Aquí no se ha tocado nada.

1. **Un identificador por valor**, puesto al escribirlo y conservado en las versiones siguientes.
   Es lo que haría falta para seguir un valor entre visitas o citarlo desde fuera.
2. **La huella de los sidecars y de `views.json`.** El manifiesto no la lleva. Comprobado: si se
   quita una pieza de la segmentación o una vista, el contenedor sigue siendo válido. Aquí se avisa
   con `huella_declarada: false`.
3. **«No examinada» en la capa clínica.** Solo lo dice la lista de piezas, que viaja con la
   segmentación y es opcional.
4. **Contar en la especificación lo que ya escribe el exportador** en el sidecar de la segmentación:
   qué piezas hay (`labels.present`), el recorte de cada una y la lista de piezas (`dentition`). Sin
   lo primero no se puede decir si una pieza se encontró.
5. **`confidence` y `derivation` en cada pieza segmentada**, y otro nombre para `confidence`: se lee
   como lo seguro que es el hallazgo, y es lo firme que es atribuirlo a esa pieza.
6. **Una marca para el texto que escribió otro.** Aquí se trata así todo lo que no es de una lista
   cerrada.
7. **En qué pieza o zona se tomó una medida general.** Hoy hay que buscarlo en su nombre, que es texto libre.

## 5. Lo que esto no resuelve

- **El asistente puede redactar mal lo que recibe bien.** Las pruebas automáticas llegan hasta el
  protocolo y no usan ningún modelo. Aparte se midieron dos modelos locales, dos veces
  ([la nota](../research/asistente-local.md)), y ninguno cumple lo que se pidió para recomendarlo: el
  mejor, `gemma4:12b`, dijo algo falso en 3 de 55 respuestas y, con el servidor corregido y otras preguntas,
  en 5 de 55. Las dos son de antes de que cada dato llevara al lado quién lo dice, y de que con una pieza
  salieran sus medidas generales, la salud del paciente, el error de una medida y los bordes corregidos. Falta
  medirlo con preguntas nuevas. Y con poco contexto contesta sobre otra pieza, cosa que el servidor no puede ver
  ni impedir.
- **Una medida general que dice la zona de otra forma no sale con la pieza.** «Grosor de la mucosa del seno
  derecho» solo está en el resumen, y «altura 36» o «distancia del 48 al nervio», también. La descripción de
  `leer_pieza` manda mirarlo ahí, y un modelo puede no hacerlo. Con 564 nombres inventados, con los que también
  se ajustó la regla, tres salen con un diente que no es («media en 12»), y 171 de los 333 que sí nombran
  alguno se quedan solo en el resumen, enteros o en parte.
- **La ficha no pregunta por el embarazo ni la lactancia,** así que el servidor tampoco puede saberlo. Lo
  dice en el resumen y en el apartado de salud.
- **El sondaje de toda la boca sale en una tabla sin identificadores.** Son seis puntos por pieza, y con
  ellos no cabría. Para citar uno hay que leer la pieza.
- **Marcar un texto como no fiable ayuda, pero no garantiza** que el modelo no le haga caso.
- **Los datos salen de la máquina si el asistente está en la nube.** Se avisa en el README; el
  servidor no puede saberlo ni impedirlo.
- **No es una validación clínica.** Dice lo que hay en el caso, no si es correcto.
