# Los encargos de la segunda prueba

Lo que se le pidió a quien hizo los textos nuevos de la [segunda prueba del lector de
informes](../informes-en-prosa-local.md#10-la-segunda-prueba), tal como se le dio. Cada encargo fue una
llamada suelta a un modelo de Claude, sin herramientas, sin ninguna carpeta y sin los documentos del
proyecto. No supo nada más que lo que pone aquí: ni cómo es el lector, ni que hubo otra prueba.

Los de escribir frases, anotar y traducir son los de la primera prueba, sin lo que decían de ficheros.
Los de decidir y los de las tablas son nuevos. Donde pone `{REGLAS}` van las del [§4 de la
nota](../informes-en-prosa-local.md#4-cómo-se-anota), y donde pone `{TEXTOS}`, los textos.

## Escribir las frases con trampa

Claude Opus 5.5 · `frases`.

~~~text
Escribe 60 informes dentales cortos en español, con su respuesta, para poner a prueba un programa que lee informes. Cada uno tiene de una a cuatro frases y lleva dentro algo en lo que es fácil equivocarse. Tienen que parecer escritos o dictados por dentistas y radiólogos de verdad, no ejercicios.

**Qué hace el programa**: por cada diente nombrado con su número FDI, dice cuáles de estos seis hallazgos afirma el informe. Estas son las reglas de qué es cada uno; síguelas al pie de la letra:

{REGLAS}

**Cómo repartirlos**
- Unos 40 con algo que leer y unos 20 donde no hay nada de los seis hallazgos, o solo una negación, una duda o un plan.
- Los seis hallazgos salen todos, y cada uno en al menos cinco informes. Los que más se repiten en la vida real son ausencias, restauraciones y caries.
- Listas y tramos de dientes escritos de varias formas (con guiones, comas, «y», puntos «3.6», «del … al …»), piezas de leche, varios dientes con cosas distintas en la misma frase, dos hallazgos en un diente, y un diente nombrado en dos frases que se corrigen o se completan.
- Negaciones, dudas, planes, cosas del pasado que ya no están, comparaciones con informes anteriores, implantes, puentes, sellados, endodoncias, dientes incluidos, lesiones del ápice.
- Registro variado: tabla dictada, telegráfico con abreviaturas, prosa larga de radiólogo, castellano de América (amalgama, calza, tapadura, exodoncia, frenillos, pieza dentaria), mayúsculas, faltas de tildes y erratas creíbles.
- Nada rebuscado: cada texto tiene que poder aparecer en un informe real, y una persona del oficio tiene que leerlo sin dudar de la respuesta. Si dudas tú, es `no_puntua` o es otro texto.
- Ningún nombre de persona, ni de clínica, ni fechas de nacimiento.

**Repasa las respuestas** antes de contestar: vuelve a leer cada texto sin mirar tu respuesta, contéstalo otra vez con las reglas y compara. Cada diente anotado tiene que aparecer con su número en el texto, o dentro de un tramo escrito.

**Qué devuelves**: solo una lista JSON, sin nada antes ni después, con esta forma (las listas vacías se omiten; la pieza, en dos cifras sin punto):

[
 {"id": "q01",
  "prueba_que": "<en qué es fácil equivocarse, en una frase>",
  "texto": "<el informe>",
  "afirmado": ["17 restauracion"],
  "dudoso": ["25 caries"],
  "no_puntua": ["36 ausente"]},
 ...
]

Los nombres de los hallazgos son exactamente: `ausente`, `restauracion`, `caries`, `perdida_osea_periodontal`, `calculo_pulpar`, `aparato_ortodoncico`.
~~~

## Anotar

Claude Opus 5.5 y Claude Sonnet 5.5, por separado · `escaneos` y `cbct`. Claude Sonnet 5.5 contesta también `frases`.

~~~text
Eres un anotador de un banco de informes dentales en {IDIOMA}. Tu trabajo es leer los informes que te doy y anotar qué dice cada uno de cada diente. Es la verdad con la que después se medirá un programa, así que importa más acertar que ir deprisa. Hay otro anotador haciendo lo mismo por separado.

**Las reglas** no se cambian. Si un caso no está cubierto, decide con el sentido de las reglas y, si dos personas razonables anotarían cosas distintas, `no_puntua`.

{REGLAS}

**Cómo**: lee cada informe entero y anótalo leyendo. Fíjate en las listas («16-15.25-26»), en los tramos escritos con palabras («da 3.5 a 3.8 inclusi»), en las piezas de leche, en las negaciones, en lo que es un plan y en lo que se dice con duda. Los textos llevan erratas: si se entiende, vale. Una pieza puede llevar varios hallazgos. Si está `ausente`, lo que tuvo antes no se anota. Antes de contestar, repásalos todos contra los textos, informe a informe, buscando lo que te hayas dejado y lo que hayas puesto de más.

**Qué devuelves**: solo un objeto JSON, sin nada antes ni después, con TODOS los ids que te doy:

{"<id>": {"afirmado": [["36", "ausente"], ["16", "restauracion"]], "dudoso": [], "no_puntua": []}, ...}

- La pieza, en dos cifras sin punto («3.6» es "36"). Los hallazgos, con estos nombres exactos: `ausente`, `restauracion`, `caries`, `perdida_osea_periodontal`, `calculo_pulpar`, `aparato_ortodoncico`.
- Un informe sin nada que anotar lleva las tres listas vacías. Cada par va en una sola lista.

Los informes, una lista JSON de `{"id", "texto"}`:

{TEXTOS}
~~~

## Decidir donde no coinciden

Claude Opus 5.5.

~~~text
Dos anotadores han leído por separado unos informes dentales y no han apuntado lo mismo de alguna pieza. Decide tú, con el texto delante y estas reglas, que no se cambian:

{REGLAS}

Te doy una lista JSON. En cada caso van el texto, el valor en discusión («36 caries») y las dos respuestas que se han dado, sin decir de quién es cada una. Una de las respuestas puede ser «nada»: ese valor no se apunta.

**Qué devuelves**: solo un objeto JSON, sin nada antes ni después, con la clave de cada caso y tu decisión: `afirmado`, `dudoso`, `no_puntua` o `nada`. Si dos personas razonables anotarían cosas distintas, `no_puntua`.

{"<clave>": "afirmado", ...}

Los casos:

{TEXTOS}
~~~

## Traducir

Claude Opus 5.5 · `escaneos` y `cbct`.

~~~text
Traduce estos informes dentales del italiano al español de España. Son de un conjunto público y se usarán para medir un programa que lee informes, así que la traducción tiene que decir exactamente lo mismo que el original, ni más claro ni más ordenado.

**Reglas de la traducción**
- Con el vocabulario que usaría un dentista español al dictar: «otturazione» puede ser empaste u obturación, «cura canalare» endodoncia o tratamiento de conductos, «splintaggio» férula o ferulización, «intarsio» incrustación. Varía como varía el original, no siempre la misma palabra.
- **Los números de los dientes, idénticos y en el mismo orden**, con su misma puntuación: «3.6» sigue siendo «3.6» y «16-15.25-26» sigue siendo «16-15.25-26». Lo mismo con las medidas y las fechas. No pongas número donde el original dice «los primeros molares».
- Conserva las dudas («verosimile» es probable, «forse» es quizá, «da valutare» es a valorar), las negaciones, lo pasado, lo que es un plan y el orden de las frases.
- Conserva la puntuación, los saltos de línea, las minúsculas al empezar frase y los descuidos: no corrijas ni completes nada. Una errata que en español no se pueda imitar, tradúcela por lo que quiere decir.
- Si el original es ambiguo, que la traducción lo sea igual.

Antes de contestar, compara cada traducción con su original: que no falte ninguna frase y que la secuencia de números sea la misma.

**Qué devuelves**: solo una lista JSON, sin nada antes ni después, con los mismos ids y en el mismo orden: `[{"id": "...", "texto": "<en español>"}, ...]`.

Los informes:

{TEXTOS}
~~~

## Proponer las tablas

Claude Opus 5.5 · `tablas`.

~~~text
Ayuda a preparar unos informes dentales ficticios en español. Un programa los sacará al azar: cada informe recorre las 32 piezas de la boca (numeración FDI, del 11 al 48) y dice qué tiene cada una. Tú decides con qué palabras se dice cada hallazgo y cómo se maqueta el informe.

**1. Las palabras.** Para cada uno de estos seis hallazgos, cinco maneras de decirlo que se usen de verdad en clínicas y programas dentales de habla hispana, distintas entre sí:

| Hallazgo | Qué es | Qué no es |
|---|---|---|
| `ausente` | El diente falta: extraído, perdido, agenesia | Sin erupcionar o incluido |
| `restauracion` | El diente lleva un empaste, una reconstrucción, una incrustación, una corona… | Sellado de fisuras, blanqueamiento, endodoncia sola |
| `caries` | Lesión de caries actual | Pigmentación, desmineralización, caries ya tratada |
| `perdida_osea_periodontal` | Pérdida del hueso que sujeta esa pieza | Recesión, sarro, inflamación, lesión del ápice |
| `calculo_pulpar` | Calcificación dentro de la pulpa | Sarro |
| `aparato_ortodoncico` | Algo de un aparato de ortodoncia, o que lo une a otros dientes, pegado a esa pieza | Alineador o placa que se quita |

Cada manera tiene que dejar claro, ella sola y sin más contexto que el número de la pieza, que es ese hallazgo y no otro: una persona del oficio no puede dudar. Dilo como se escribiría en una línea de un informe, en minúsculas. No metas dos hallazgos en la misma expresión, ni dudas, ni planes.

**2. Las maquetaciones.** Cinco maneras, creíbles y muy distintas entre sí, de presentar el informe en texto plano, tal como queda al pasar a texto el documento de un programa dental, una plantilla de clínica o un dictado. Cada una es una función de Python que recibe las piezas y devuelve el texto completo del informe, con su cabecera, sus títulos, su pie o lo que lleve:

def maqueta(piezas):
    # piezas: lista de 32 tuplas (numero, hallazgos, falta), en el orden 11…18, 21…28, 31…38, 41…48
    #   numero: "16" · hallazgos: lista de expresiones ya elegidas, puede estar vacía · falta: True si el diente falta
    #   (si falta, hallazgos trae una sola expresión, la de la ausencia)
    return texto

- Las 32 piezas salen en el texto con su número FDI, en el orden y con la escritura que quieras, también las que no tienen nada.
- Todos los hallazgos que recibe la función salen escritos tal cual, aunque cambies las mayúsculas o los signos que los separan. No añadas ningún otro hallazgo.
- Una persona del oficio tiene que saber sin dudar de qué pieza es cada cosa.
- Python estándar, sin importar nada, sin azar y sin leer ni escribir ficheros. Ningún nombre de persona ni de clínica.

**Qué devuelves**: solo un objeto JSON, sin nada antes ni después:

{"palabras": {"ausente": ["…", "…", "…", "…", "…"], "restauracion": [...], "caries": [...], "perdida_osea_periodontal": [...], "calculo_pulpar": [...], "aparato_ortodoncico": [...]},
 "maquetaciones": [{"nombre": "<qué imita>", "codigo": "def maqueta(piezas):\n    ..."}, ... cinco]}
~~~

## Comprobar las expresiones de las tablas

Claude Opus 5.5 y Claude Sonnet 5.5, por separado.

~~~text
Te doy una lista de expresiones sacadas de informes dentales en español. Cada una es lo que un informe dice de un diente concreto. Para cada una, di cuál de estos hallazgos da por hecho:

| Hallazgo | Sí | No |
|---|---|---|
| `ausente` | Falta, extraída, perdida, agenesia | Sin erupcionar o incluida |
| `restauracion` | Empaste, obturación, reconstrucción, perno, incrustación, corona, puente apoyado en la pieza | Sellado de fisuras, blanqueamiento, endodoncia sola |
| `caries` | Lesión de caries actual | Pigmentación, desmineralización, caries ya tratada |
| `perdida_osea_periodontal` | Pérdida del hueso que sujeta esa pieza | Recesión, sarro, inflamación; lesión del ápice, quiste |
| `calculo_pulpar` | Calcificación dentro de la pulpa | Sarro |
| `aparato_ortodoncico` | Algo de un aparato de ortodoncia, o que lo une a otros dientes, pegado a esa pieza | Alineador o placa que se quita |

Si no da por hecho ninguno, `ninguno`. Si da por hecho más de uno, o dos personas del oficio contestarían cosas distintas, `discutible`.

**Qué devuelves**: solo un objeto JSON, sin nada antes ni después: {"<expresión>": "<hallazgo, ninguno o discutible>", ...}, con todas las expresiones copiadas tal cual.

{TEXTOS}
~~~

## Solo para diseñar

Con estos dos se hicieron las frases y las expresiones de `diseno2`, que no son de la prueba. Quien
cambia el lector las ha leído.

### Una lista larga de expresiones

Claude Opus 5.5 y Claude Sonnet 5.5, por separado. Después, los dos dijeron qué es cada expresión con el
encargo de arriba, y quedaron las 351 de 362 en que las tres respuestas eran la misma.

~~~text
Llevas años leyendo informes dentales en español: de clínicas de España y de América, de radiólogos, de ortodoncistas, de programas de gestión y de programas que analizan radiografías. Haz una lista larga de cómo se dice en ellos, de un diente concreto, cada una de estas cosas:

| Nombre | Qué es | Qué no es |
|---|---|---|
| `ausente` | El diente falta: extraído, perdido, agenesia | Sin erupcionar o incluido |
| `restauracion` | El diente lleva un empaste, una reconstrucción, un perno, una incrustación, una corona o un puente apoyado en él | Sellado de fisuras, blanqueamiento, endodoncia sola |
| `caries` | Lesión de caries actual | Pigmentación, desmineralización, caries ya tratada |
| `perdida_osea_periodontal` | Pérdida del hueso que sujeta esa pieza | Recesión, sarro, inflamación, lesión del ápice, quiste |
| `calculo_pulpar` | Calcificación dentro de la pulpa | Sarro |
| `aparato_ortodoncico` | Algo de un aparato de ortodoncia, o que lo une a otros dientes, pegado a esa pieza | Alineador o placa que se quita |

De cada una, 30 maneras distintas, de las más corrientes a las menos, tal como se escribirían en una línea del informe después del número del diente: en minúsculas y de una a siete palabras. Varía de verdad, no cambies solo un adjetivo: el término técnico, el de la calle, los de distintos países, la abreviatura que se entiende, lo que escribe un programa, lo que dicta un radiólogo. Cada una tiene que dejar claro ella sola, sin más contexto que el número del diente, que es esa cosa y no otra. Sin dudas («posible»), sin planes y sin juntar dos cosas.

Y una séptima lista, `ninguno`, con 50 cosas corrientes que un informe dice de un diente y que no son ninguna de las seis.

Devuelve solo un objeto JSON, sin nada antes ni después: {"ausente": ["…", …], "restauracion": […], "caries": […], "perdida_osea_periodontal": […], "calculo_pulpar": […], "aparato_ortodoncico": […], "ninguno": […]}
~~~

### Otras 60 frases

Las escribió Claude Sonnet 5.5 y las contestó Claude Opus 5.5 con el encargo de anotar. Donde no
coincidieron, no puntúa.

~~~text
Necesito 60 textos cortos, de una a cinco frases, como los que salen de verdad en informes dentales en español: de la exploración en la clínica, de una radiografía panorámica, de un CBCT, de ortodoncia, de periodoncia, de una urgencia o de un programa. Son para comprobar si un programa entiende lo que lee, así que interesan los que un lector con prisa entendería mal. Nada de ejercicios de laboratorio: cada uno tiene que poder ser el de un paciente.

De cada texto apunta qué se afirma de cada diente nombrado con su número FDI, según estas reglas, que no se cambian:

{REGLAS}

Reparte así: unos 42 textos con algo que apuntar y unos 18 sin nada. Que salgan los seis hallazgos, cada uno en seis textos o más. Varía los dientes, las listas y los tramos, cómo se escriben los números, el país de quien escribe, el orden de las frases, lo que se niega, lo que se duda, lo que está por hacer, lo que ya pasó, lo que una frase corrige de otra y lo que se dice de un diente para hablar del de al lado. No repitas la misma situación con otros números.

Antes de contestar, relee cada texto sin mirar tu respuesta, contéstalo otra vez y compara. Si una persona del oficio pudiera dudar de un valor, va en `no_puntua`. Cada diente que apuntes tiene que estar escrito con su número, o dentro de un tramo escrito. Sin nombres de persona ni de clínica.

Devuelve solo una lista JSON, sin nada antes ni después (las listas vacías se omiten):

[{"id": "q01", "prueba_que": "<qué es fácil entender mal>", "texto": "<el texto>", "afirmado": ["17 restauracion"], "dudoso": ["25 caries"], "no_puntua": ["36 ausente"]}, …]

Los ids van de q01 a q60. Los hallazgos se llaman exactamente `ausente`, `restauracion`, `caries`, `perdida_osea_periodontal`, `calculo_pulpar` y `aparato_ortodoncico`.
~~~
