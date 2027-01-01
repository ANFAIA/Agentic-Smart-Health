# ADR 008 — Contradicciones entre las fuentes de un caso

| | |
|---|---|
| **Estado** | **Aceptado** el 2027-01-01 por el responsable del proyecto: una contradicción entre dos cosas escritas bloquea. Las tablas de reglas siguen sin que las revise un dentista (§5) |
| **Fecha** | 2026-12-30 |
| **Ámbito** | Qué se hace cuando dos fuentes de un mismo `.uos` no dicen lo mismo. Cierra la decisión D4 del [pipeline](multi-agent-pipeline.md#7-decisiones-abiertas-nivel-2--pendientes-de-spike-o-de-adr) |
| **Código** | [`uos.contradicciones`](../../packages/uos/src/uos/contradicciones/__init__.py), las tablas y la comparación · [`scripts/contradicciones.py`](../../scripts/contradicciones.py) |

## 1. El problema

El informe da la 36 por ausente, la ficha le apunta una endodoncia y el escaneo la enseña. Las tres
cosas viajan en el mismo caso, y quien lo recibe no se entera. Había tres avisos sueltos: uno compara
el informe con la segmentación; otro, la lista de piezas con el escaneo; y otro, la ficha con el
informe y con la lista, aunque hubiera explicación. Solo salen al escribir el caso, y ninguno compara
la ficha con el escaneo ni el escaneo con el CBCT.

## 2. Qué se decide

- **Se mira en el `.uos` ya escrito.** El escritor lo hace al acabar, y quien lo recibe lo puede
  repetir sin nuestro pipeline.
- **Las reglas son una tabla cerrada.** `reglas.csv` dice qué se compara, entre qué fuentes, si
  bloquea o avisa y con qué texto. `dice.csv`, qué da a entender cada cosa apuntada: una caries pide
  un diente, un sondaje pide un diente o un implante, y una corona también puede ser un póntico.
- **Es una contradicción** que dos fuentes distintas digan dos cosas que no pueden ser verdad a la
  vez, o que solo lo serían con algo que nadie ha apuntado: un implante, una prótesis, una extracción
  con su fecha. Apuntarlo en la ficha apaga el aviso.
- **No se elige ganador.** El aviso dice lo que afirma cada fuente, en qué sitio del contenedor lo
  pone y con qué capa. Lo decide una persona.
- **Bloquea que choquen dos cosas escritas sobre si la pieza está o qué es.** Con una salvedad: los
  dientes se pierden. Si lo que habla del diente es más antiguo, avisa y pide que se apunte. Lo que
  ve o lee un modelo también avisa y no bloquea.
- **Sin alguna fecha, se toma el orden normal:** primero los informes, después el escaneo con su lista,
  y al final la ficha. El día del escaneo solo lo dice la ficha, así que casi siempre falta. De un
  informe solo vale la fecha que trae escrita: la del fichero suele ser la del día en que se copió.
- **Crecer no es contradecirse.** Los dientes de leche se caen solos. Y si consta el año de nacimiento,
  a un niño le puede haber salido la pieza que faltaba en el informe. Un canino o una muela del juicio
  puede salir tarde, y no hay dónde apuntarlo: si un informe anterior lo daba por ausente, avisa a
  cualquier edad y no bloquea.
- **Si algo apuntado necesita la pieza y otra fuente la da por ausente, bloquea, y el aviso dice cómo se
  aclara.** Una extracción prevista puede ser de una raíz que queda o de una muela incluida: basta con
  apuntar en la ficha el estado de la pieza.
- **Bloquea también un encargo para una zona sin escanear,** porque no se puede fabricar. La arcada la
  dice quien segmenta, no el modelo. Si la ficha dice que esa arcada va adjunta, solo avisa: puede ir
  en otro fichero o en escayola.
- **Bloquear es decirlo, no impedirlo.** La orden sale con un código distinto de cero y la compuerta
  lo dice; el contenedor se escribe y es válido. Un caso urgente no se bloquea ni en tratamiento ni
  en segunda opinión, igual que con [lo que le falta](007-ficha-completa.md). Y si falla la
  comparación misma, la compuerta dice que nadie lo ha mirado, y el contenedor se queda.
- **No quita el perfil `UOS-Distributable`,** a diferencia de lo que le falta a la ficha. Ese perfil lo
  define la norma y lo calcula el validador, y esto no está en la norma: son reglas nuestras.
- **No se repite lo ya dicho.** Si `semantic-fusion-agent` o la numeración ya han avisado de todo lo
  que choca, el escritor calla. La orden de consola lo enseña siempre, porque quien recibe el caso no
  vio esos avisos.
- **Se junta lo que es lo mismo.** Todo lo que choca en una pieza es un solo aviso. Y si una fuente
  dice de la 36 lo que otra dice de la 46, se dice que puede estar cambiado el lado. Bloquea si las
  dos hablan de las dos piezas. Si una calla de la otra pieza, la duda del lado solo avisa.

Lo que parece una contradicción y no lo es está en
[la nota de la medida](../research/contradicciones-entre-fuentes.md), §3, con el resultado.

## 3. Cómo queda D4

| Caso | Qué pasa ahora |
|---|---|
| Una fuente da la pieza por ausente y otra no | Se compara entre todas las fuentes |
| Implante | Es una respuesta distinta de «ausente» y de «presente», y choca con lo que pide un diente natural |
| Supernumerario | Solo lo puede decir la ficha. Se deja aparte y no se compara con la pieza de su número |
| 36 y 46 cambiadas | Se avisa si con el cambio algo no cuadra: una de las dos falta, es un implante o no tiene esas raíces |

⚠️ **Lo último no lo cubre todo.** Si las dos piezas están, un pH apuntado en la 46 y no en la 36 no
choca con nada. Eso solo se ve comparando el dato con el informe original. Tampoco choca que el
informe solo diga que falta la 36 y la ficha solo que falta la 46: a mucha gente le faltan las dos.

## 4. Lo que se descartó

- **Un agente verificador,** como proponía el [ADR 003](003-verification-fault-tolerance.md). Son
  listas que se comparan: no hay nada que razonar, y un modelo de lenguaje añadiría errores.
- **Dar la razón a la fuente más fiable.** Ninguna lo es siempre: el segmentador confunde vecinos, el
  informe puede ser antiguo y en la ficha también hay erratas.
- **Guardar el resultado en el contenedor.** Se calcula en un momento, y en la versión siguiente del
  caso ya sería viejo.

## 5. Lo que esto no resuelve

- **Que no salga nada no quiere decir que el caso esté bien.** Solo que las fuentes no chocan en lo
  que miran las reglas.
- **No se mira lo que una fuente se contradice a sí misma.** Para la ficha están las reglas del
  ADR 007.
- **De los hallazgos solo cuenta si piden un diente.** Que un informe vea una caries y la ficha diga
  que no la hay lo avisa el escritor al completar la ficha. Quien recibe el caso no lo ve aquí.
- **Lo que no es de una pieza no se compara.** El resalte que apunta la ficha y el que mide el programa
  pueden viajar los dos, y nadie los cruza.
- **Los terceros molares no se comparan con lo que un modelo ve en el escaneo ni en el CBCT:** pone a
  menudo uno sobre la encía. Tampoco se avisa de una pieza que no se ve en un extremo de lo
  escaneado, porque puede que el escaneo no llegue. Y si llega a la 14 y el encargo es para la 17, no
  se dice que falte.
- **De un texto libre solo se busca una lista corta de palabras.** «Endodoncia» se entiende y un
  código de tratamiento, no.
- **La fecha del escaneo solo se sabe si la ficha la da.** Sin ella avisa una extracción posterior.
- **Si hay otro escaneo sin numerar, no se mira la zona de los encargos,** y se dice: no se sabe de qué
  arcada es. Y si están las dos arcadas, no se mira si sus ficheros están cambiados.
- **Un informe viejo avisa** de cada diente que se perdió después, hasta que alguien apunta cuándo. Y
  avisa aunque esté apuntado si es del mismo día que la extracción, o si no se sabe de qué día es el
  informe: no se sabe qué fue antes.
- **De qué día es un informe lo decide `report-agent`,** y la compuerta dice cuándo no lo sabe. Antes de
  la 0.3.1 tomaba la primera fecha escrita como `2024-03-11`, que puede ser la de nacimiento o la de otra
  prueba, y si no había, la del fichero. En un caso de entonces la del fichero se reconoce, porque lleva
  hora; la otra, no. El aviso enseña cuál se ha tomado.
- **En un niño se puede callar un error.** Si una fuente anterior da por ausente una pieza que está,
  se entiende que ha salido después, aunque solo hayan pasado unos días.
- **Un reimplante o un trasplante no se pueden apuntar.** Si un informe anterior daba la pieza por
  ausente, bloquea aunque todo sea verdad.
- **Una guía quirúrgica para un lado entero sin dientes bloquea,** como si faltara escanearlo, si nadie
  dice que esas piezas faltan. Se quita apuntándolo en la ficha.
- **De una visita con fecha futura no se dice nada,** aunque sí de un informe o de algo de la ficha.
- **Un informe que no dice de qué fichero sale (`source_ref`) no se distingue de otro,** y no se
  comparan entre sí. Nuestro escritor lo pone siempre que tiene el fichero.
- **Ningún dentista ha revisado las tablas,** ni qué bloquea y qué avisa.
