# Contradicciones entre las fuentes de un caso

> **Estado (2026-12-31): medido dos veces, y las dos se cumplen los siete criterios.** Entre una y otra
> se corrigió el programa y se endureció el banco (§9). Lo que vale para el programa de ahora es la
> segunda (§10). Los límites de §5 entraron en el historial el 30-12, antes de medir nada, y no se han
> tocado. Las bocas son inventadas: no se ha usado ningún caso real.

## 1. El problema

El informe da la 36 por ausente, la ficha le apunta una endodoncia y el escaneo la enseña. Las tres
cosas viajan en el mismo `.uos`. Hasta ahora cada pareja de fuentes se miraba en un sitio distinto, o
no se miraba:

| Pareja | Quién la miraba |
|---|---|
| Informe y segmentación | `semantic-fusion-agent`, pieza a pieza |
| Lista de piezas y escaneo | `analysis_agents.denticion`, por cuadrante |
| Ficha e informe o lista | Una línea al completar la ficha, aunque hubiera explicación |
| Las demás parejas, y todo lo que no sea si la pieza está | Nadie |

Además, esos avisos salen al escribir el caso, y quien lo recibe no los puede repetir.

`uos.contradicciones` lo mira todo junto y parte del `.uos`. Por qué es así está en el
[ADR 008](../architecture/008-contradicciones.md). Este documento dice cómo se comprueba que hace lo
que se pensó.

## 2. Qué es una contradicción

Que dos fuentes distintas digan dos cosas que no pueden ser verdad a la vez, o que solo lo serían con
algo que nadie ha apuntado: un implante, una prótesis, una extracción con su fecha, el año en que nació
un niño. Apuntarlo en la ficha apaga el aviso.

Las fuentes son seis: los informes, lo que un modelo leyó en ellos, la ficha, la lista de piezas con
la que se numeró el escaneo, y lo que un modelo ve en el escaneo y en el CBCT. Se cruzan con las 22
reglas de [`reglas.csv`](../../packages/uos/src/uos/contradicciones/reglas.csv): si la pieza está, si
es un implante, si algo apuntado la necesita, si hay un lado cambiado, las raíces y los conductos, la
zona y las fechas. Siete bloquean y quince avisan. De si una pieza está, lo que dice un modelo avisa y
no bloquea.

## 3. Lo que parece una contradicción y no lo es

| Parece que chocan | Por qué no se avisa |
|---|---|
| El informe da la pieza por ausente, el escaneo la enseña, y consta un implante | Donde va un implante falta el diente, y su corona se escanea |
| Lo mismo, y consta un puente o una prótesis | Se ve el póntico. Una prótesis se quita para escanear |
| Lo mismo, y consta un resto de raíz | Unos dicen que la pieza falta y otros la ven |
| El informe da por ausente una pieza que la ficha dice sin salir | En la boca parece que falta. Solo se ve en el CBCT |
| El informe habla de la 36 y la ficha dice que ya no está | Había diente y luego no. Tiene que constar: dos visitas, o la extracción con su fecha |
| El informe la da por ausente y la ficha apunta una endodoncia de hace años | Lo mismo |
| El informe da la 35 por ausente, el escaneo enseña algo ahí, y consta la 75 | Sigue el de leche. El modelo no los conoce y le pone el número del que lo sustituye |
| El informe habla de la 75 y la ficha, después, dice que ya no está | Los de leche se caen solos |
| El informe da la 35 por ausente y la ficha, después, por presente, y el paciente es un niño | Le ha salido. Tiene que constar el año de nacimiento |
| El escaneo trae unos pocos vértices con el número de una pieza que falta | Son motas: menos de la décima parte de lo que ocupa el diente mayor |
| El escaneo enseña un 8 que nadie da por presente | El modelo pone a menudo uno sobre la encía. Los terceros molares no se comparan con lo que ve un modelo |
| La lista da por presente una pieza que el escaneo no enseña | Solo cuenta si hay dientes a los dos lados: si no, puede que el escaneo no llegue |
| Falta la pieza y la ficha apunta un supernumerario con su número | Es otro diente, y la ficha lo marca |
| El informe da el pH de una pieza que falta | Para medirlo no hace falta que haya diente |
| La ficha apunta una endodoncia prevista y cancelada en una pieza que falta | Ya no se va a hacer |
| El encargo es una prótesis para un lado donde el escaneo no enseña ningún diente | Va donde no los hay |

Y dos que se quedan a medias: **avisan y no bloquean**.

- Lo que habla del diente es más antiguo que lo que dice que ya no está, y nadie apuntó que se quitara.
  Pudo pasar, pero no consta: lo que falta es apuntarlo.
- Un informe anterior da por ausente un canino o una muela del juicio, y ahora está. Pueden salir
  tarde, y no hay dónde apuntarlo.

Cuando no se sabe alguna de las dos fechas, se toma el orden normal: primero los informes, después el
escaneo con su lista, y al final la ficha. De un informe solo vale la fecha que trae escrita: la del
fichero suele ser la del día en que se copió.

## 4. El banco

Así era en la primera medida. Lo que cambia en la segunda está en §9.

[`scripts/benchmark_contradicciones.py`](../../scripts/benchmark_contradicciones.py) inventa bocas y
hace que las seis fuentes hablen de cada una. El `.uos` lo escribe `UOSExportAgent`, y los avisos que
ya existían los dan `SemanticFusionAgent` y `analysis_agents.denticion`, los de verdad.

- **Casos limpios: 2.000.** Todo lo que dicen las fuentes es verdad a la vez. A una de cada cinco
  piezas, y a la mitad de las muelas del juicio, les pasa algo de §3: falta, es un implante, queda la
  raíz. Lo que hace falta para entenderlo está apuntado en alguna fuente. Algunos pacientes son niños,
  y hay piezas que les han salido después del informe.
- **Casos sembrados: 1.975.** A un caso limpio se le cambia lo que dice una fuente. Son 79 variantes
  con 25 casos cada una, y cada variante dice qué regla, qué pieza y qué dos fuentes tienen que
  salir. Todas las reglas tienen al menos una.
- **El banco del formato: 16 contenedores**, los de `fixtures/uos-0.4/`. Seis son válidos y diez
  están rotos a propósito.

## 5. Los criterios

| | Criterio | Límite |
|---|---|---|
| C1 | Contradicciones sembradas que salen una vez, con su regla, su pieza, sus dos fuentes y la gravedad que les da la tabla | 1.975 de 1.975 |
| C2 | Casos limpios con algún aviso | 0 de 2.000 |
| C3 | Casos sembrados con algún aviso que no es el sembrado | 0 de 1.975 |
| C4 | Afirmaciones cuya ruta no lleva a lo que se dice, o con otra capa. Lo mira un lector del ZIP escrito aparte | 0 |
| C5 | Contradicciones que en la compuerta del escritor no salen una vez, o que salen aunque otro agente ya las hubiera dicho enteras | 0 |
| C6 | Contenedores de `fixtures/` que la orden trata mal: los válidos salen con 0 y sin avisos, y los rotos, con 2 | 0 de 16 |
| C7 | Casos limpios que avisarían si se apagara cada una de las cuatro excepciones: qué explica un implante o una prótesis, las fechas y visitas, los dientes de leche y las motas | Al menos 100 con cada una |

C7 no mide el programa: mide que los casos limpios ponen a prueba lo que tienen que poner. Sin él,
C2 podría salir bien porque en las bocas no había nada raro. C5 no se mira en los casos de dos
visitas: nuestro escritor solo escribe una, y el banco rehace el contenedor después.

- **Una sola ejecución** de `benchmark_contradicciones.py medida`, desde un commit limpio y con
  semillas a partir de 9.000.000, que no se han usado para nada. El script se niega si hay código sin
  confirmar o si el resultado ya existe.
- **Un solo caso basta para no cumplir** un criterio de los que piden 0 o todos. Se escribe así. Si
  luego se corrige algo y se repite, será con otras semillas y se dirá.
- **Se da por bueno si se cumplen los siete.**

## 6. Lo que ya se sabe antes de ejecutar

El mismo banco se ha ejecutado muchas veces durante el desarrollo con otras semillas, a partir de
1.000.000. Ahí se corrigieron fallos del programa y del propio banco. La última vez, con este mismo
código, se cumplían los siete criterios: salieron las 1.975 contradicciones y ninguno de los 2.000
casos limpios avisó.

**Así que lo esperable es que pase.** Lo que añade la ejecución que decide es que nada dependía de
las semillas con las que se trabajó. No es una prueba independiente de las reglas.

De lo que el desarrollo destapó, esto cambió el programa:

- Un resto de raíz y un diente sin salir hacían saltar el aviso contra un informe que da la pieza por
  ausente.
- Una pieza que la lista da por presente y queda fuera de lo escaneado parecía faltar.
- Una extracción apuntada sin fecha bloqueaba el caso. Ahora avisa y pide la fecha: la de un informe
  puede ser la del fichero y no la del día en que se hizo.
- Un informe viejo que habla de un diente perdido después también lo bloqueaba. Ahora avisa.
- «Limpieza, sin extracciones» contaba como una extracción.

**Hubo un primer intento, y no cuenta.** La parte que decide se arrancó el 30-12 desde `dbe87b7` y se
paró a los 21 segundos, sin escribir ni enseñar nada: había que arreglar antes la ficha, que se
estaba revisando. Esos arreglos cambiaron tres cosas de aquí: la férula de las dos arcadas, la fecha
de un tratamiento numerado y, en el banco, el fichero de la otra arcada, que ya no puede ser el CBCT.
Después se volvió a pasar la parte de diseño y se cumplen los siete criterios. Ni los límites ni las
semillas cambian.

**Y antes de medir se repasó otra vez, el 31-12.** Traer `develop`, que ya lleva la ficha, no cambia
ningún fichero. Pero al probar el programa con casos pensados desde la consulta, y con contenedores que
la norma permite y nuestro escritor no hace, salieron fallos que el banco no podía ver:

- Bloqueaba el caso de un niño al que le había salido un diente después del informe, y avisaba de cada
  diente de leche que se cae.
- Bloqueaba por un informe viejo si no se sabía el día del escaneo, que es lo normal.
- Un puente apuntado en una pieza presente callaba a quien la daba por ausente.
- «Extracción de puntos» contaba como quitar el diente, y «reimplante», como un implante.
- Si la lista quitaba una pieza de las etiquetas, decía que el escaneo no la enseña, y el modelo sí la
  veía.
- En un contenedor con las dos arcadas o con dos visitas, tomaba el segundo escaneo por el CBCT, y podía
  bloquear un encargo de una arcada que sí estaba. Tampoco entendía las etiquetas de dientes de leche.

Todo eso está corregido y cada cosa tiene su prueba. El banco cambió en dos puntos: hay niños entre los
casos limpios, y los sembrados son de adultos; y cuando choca la lista, consta el día del escaneo, para
que se sepa qué fue antes. **Las 79 variantes, los límites y las semillas son los mismos.** La parte de
diseño vuelve a cumplir los siete criterios, y repetida con cinco juegos de semillas de trabajo, 19.875
casos, no falla ninguno.

**Lo que a esa medida le faltaba** se vio después, en la revisión. Se deja escrito porque prueba menos
de lo que parece:

- En los niños limpios siempre constaba el día del escaneo, y un informe siempre traía su fecha. En la
  consulta, lo normal es que no.
- La otra arcada siempre era un fichero del caso, nunca algo que la ficha dice que va aparte.
- La gravedad de C1 se comparaba con la de las reglas que salían, y no con la de la que se sembró: si
  además saltaba por error una regla que bloquea, se daba por bueno.

## 7. Lo que esto no dice

- **Las bocas las inventa quien escribió las reglas.** Se comprueba que el programa hace lo que se
  pensó, no que lo pensado sirva en una clínica. No se ha usado ningún caso real.
- **Ningún dentista ha revisado las dos tablas**, ni qué bloquea y qué avisa.
- **No se sabe cuántas contradicciones hay en los casos de verdad**, ni cuántos avisos serían falsos.
  Los errores de la segmentación también salen como contradicciones, y con razón: son dos fuentes que
  no coinciden.

## 8. Resultado de la primera medida

**Se cumplen los siete.** Se ejecutó una sola vez, el 31-12-2026, desde el commit `80e8e11` y con el
árbol limpio: `uv run python scripts/benchmark_contradicciones.py medida`.

| | Qué se mira | Resultado | Límite |
|---|---|---|---|
| C1 | Sembradas que salen como deben | **1.975 de 1.975**, 25 de 25 en cada una de las 79 variantes | 1.975 |
| C2 | Casos limpios con algún aviso | **0 de 2.000** | 0 |
| C3 | Sembrados con un aviso de más | **0 de 1.975** | 0 |
| C4 | Afirmaciones con mala ruta o mala capa | **0 de 7.198** | 0 |
| C5 | Repetidas o perdidas en la compuerta | **0**. Otras 160 se callaron porque otro agente ya las había dicho enteras | 0 |
| C6 | Contenedores de `fixtures/` mal tratados | **0 de 16** | 0 |
| C7 | Casos limpios que avisarían sin cada excepción | Implantes, prótesis y demás: **912**. Fechas y visitas: **1.228**. Dientes de leche: **255**. Motas: **469** | 100 con cada una |

En los casos limpios había de todo lo que se presta a confusión: un implante en 1.046, un puente en 911,
un diente de leche en su sitio en 635, una pieza que le acaba de salir a un niño en 127 y una que se
quitó entre dos visitas en 100.

**Lo que se puede decir con esto** es que el programa hace lo que se pensó en las bocas que inventa este
banco, y que no dependía de las semillas con las que se trabajó. Lo de §7 sigue igual: falta que un
dentista mire las tablas y probarlo con casos de verdad.

Después de medir se trajo `develop` con la medida de la mordida. No toca este código, y una tanda de
diseño repetida da lo mismo, cifra por cifra.

## 9. La segunda medida

Una revisión independiente, con casos pensados aparte, encontró fallos que este banco no podía ver. El
programa ha cambiado, así que la medida se repite.

**Qué se corrigió:**

- Un informe sin fecha escrita bloqueaba el caso como si fuera de hoy: valía la del fichero, que suele
  ser la del día en que se copió.
- Bloqueaba a un niño al que le había salido un diente, si no constaba el día del escaneo o el de la
  ficha. Y a cualquiera con un canino o una muela del juicio que había salido tarde: ahora avisa.
- Bloqueaba un encargo aunque la ficha dijera que esa arcada va adjunta, una prótesis para un lado sin
  dientes, y un tratamiento cancelado.
- Con el lado cambiado, si la ficha solo hablaba de una de las dos piezas, pedía que se apuntara una
  extracción que nunca hubo. Ahora dice que puede ser el lado.
- No decía nada de un informe con fecha posterior al caso. Si la primera fecha del informe era la de
  nacimiento, tomaba al adulto por un niño y callaba. Y a un niño le callaba una pieza que se quitó y de
  la que un informe posterior habla.
- Si la comparación fallaba o la lista de piezas no viajaba, se perdía el aviso que ya daba la ficha.
- Un informe de antes de la primera visita contaba como de la visita de su fichero.
- Se veía el nombre del fichero, que suele ser el del caso. Y en un caso escrito por otro programa,
  también un texto puesto donde va la capa.

Cada cosa tiene su prueba, que falla con el programa de antes.

**Qué prueba ahora el banco, y antes no:**

- **No consta de cuándo es nada,** en cuatro de cada diez casos limpios: ni el escaneo, ni el informe, ni
  lo que apunta la ficha. Es lo corriente. Los tratamientos de hace años sí llevan la suya. Algunos son
  niños a los que les acaba de salir una pieza.
- **La ficha dice que la otra arcada va adjunta y no hay fichero.** Si hay un encargo para ella, tiene
  que avisar y no bloquear.
- **La gravedad se compara con la de la regla que se sembró,** y no con la de las reglas que salen.
- También hay niños entre los sembrados, tratamientos cancelados, e informes que van en el fichero de la
  segunda visita. Y las tres reglas nuevas: `side-half`, `area-enclosed` y `presence-late`.

⚠️ **Lo que sigue sin probar:** en los casos sin fechas no hay ninguna pieza recién quitada ni ningún
implante recién puesto. Con un informe sin fecha, el programa avisa de ellos aunque estén apuntados,
porque no sabe qué fue antes ([ADR 008](../architecture/008-contradicciones.md), §5). No bloquea, pero
era frecuente: `report-agent` no entiende una fecha escrita como `12/03/2019` hasta la 0.3.1. Desde
entonces la entiende, pero un informe que diga «Volver el 15/05/2024», o que lleve al pie el día de una
reimpresión, puede quedarse sin fecha.

**Los criterios son los de §5, con los mismos límites:** todas las sembradas, y ningún fallo en lo demás.
Cambia cuántos casos hay.

| | Límite |
|---|---|
| C1 y C3 | 89 variantes con 25 casos cada una: **2.225 de 2.225**, y ninguno con un aviso de más |
| C2 | **0 de 2.000** |
| C4, C5 y C6 | **0** |
| C7 | **Al menos 100** con cada excepción. Ahora son cinco: se añade lo que pasa al crecer |

Las semillas empiezan en 11.000.000 y no se han usado para nada. Se ejecuta una sola vez y desde un
commit limpio, y se escribe lo que salga.

**Lo que ya se sabe antes de ejecutarla.** La parte de diseño, con este mismo código y cinco juegos de
semillas de trabajo, cumple los siete: 21.125 casos sin un fallo. En esos mismos casos limpios, el
programa de antes de la revisión avisa en 126 de 2.000, así que el banco ve ahora lo que se le escapaba.
Lo esperable es que pase, igual que la otra vez. No es una prueba independiente: las bocas y las reglas
son de la misma mano.

## 10. Resultado de la segunda medida

**Se cumplen los siete.** Se ejecutó una sola vez con estas semillas, el 31-12-2026, desde el commit
`2027322` y con el árbol limpio: `uv run python scripts/benchmark_contradicciones.py medida`.

| | Qué se mira | Resultado | Límite |
|---|---|---|---|
| C1 | Sembradas que salen como deben | **2.225 de 2.225**, 25 de 25 en cada una de las 89 variantes | 2.225 |
| C2 | Casos limpios con algún aviso | **0 de 2.000** | 0 |
| C3 | Sembrados con un aviso de más | **0 de 2.225** | 0 |
| C4 | Afirmaciones con mala ruta o mala capa | **0 de 7.373** | 0 |
| C5 | Repetidas o perdidas en la compuerta | **0**. Otras 232 se callaron porque otro agente ya las había dicho enteras | 0 |
| C6 | Contenedores de `fixtures/` mal tratados | **0 de 16** | 0 |
| C7 | Casos limpios que avisarían sin cada excepción | Implantes, prótesis y demás: **934**. Fechas y visitas: **1.061**. Lo que pasa al crecer: **191**. Dientes de leche: **266**. Motas: **432** | 100 con cada una |

De los 2.000 casos limpios, en 790 no constaba de cuándo era nada, y 204 de esos eran niños. En 346 la
ficha decía que las arcadas iban adjuntas, a 279 niños les había salido una pieza después del informe y
en 149 había un tratamiento cancelado.

**Lo que se puede decir** es lo mismo que en §8: que el programa hace lo que se pensó en las bocas que
inventa este banco. La revisión enseñó que pasar esta prueba no basta para saber que lo pensado está bien.
Sigue faltando que un dentista mire las tablas y probarlo con casos de verdad.
