# Revisar un CBCT antes de trabajar con él

> **Estado (2026-12-31): medido dos veces, y no cumple uno de los criterios.**
> `scripts/control_cbct.py` dice si la serie sirve, qué cubre y qué regiones hay que mirar. En la
> primera medida encontró los 735 fallos sembrados y no anunció ninguna consecuencia falsa. **No
> cumple C2:** en 2 de las 10 series públicas buenas da un aviso. Es cierto y no cambia el
> veredicto, pero la regla fijada antes lo cuenta como de más (§7). Después, una revisión
> independiente encontró fallos que esa prueba no podía ver. Se arreglaron y se volvió a medir la
> parte sintética, con más fallos y con huecos: ahí cumple los seis criterios (§8). La pública no se
> ha vuelto a medir, así que C2 sigue sin cumplirse.
>
> Los commits que se citan no salen en el historial de `develop`: allí entró todo junto, como `71875fb`.

## 1. El problema

Quien hace un CBCT responde del volumen entero, no solo de la pieza por la que lo pidió. Lo piden las
guías de la §3: la europea, un informe «of the entire image dataset» (principio 7). En España, el
[Real Decreto 601/2019](https://www.boe.es/buscar/act.php?id=BOE-A-2019-15604), art. 11.2, obliga al
odontólogo, en el ámbito de sus competencias, a emitir «el informe radiológico final, en el que se
indiquen los hallazgos patológicos y los posibles diagnósticos». No dice qué parte del volumen tiene
que cubrir.

Y el proyecto se enteraba tarde de lo que le pasaba a la serie. En un caso real faltaban cortes y no
se supo hasta que falló la segmentación. Casi todo el cálculo existía, repartido entre el
`cbct-agent` y `uos.inventario`; faltaba enseñárselo a una persona a tiempo.

## 2. Qué hace

```
uv run python scripts/control_cbct.py CARPETA --caso caso.uos
```

Sobre una serie sintética a la que se le han quitado tres cortes, con su escaneo encajado y después
de que una persona compruebe que encaja:

```
1. ¿SIRVE LA SERIE?  Solo en parte

   • Faltan 3 cortes entre 29,1 y 30,3 mm de altura.
     Lo que haya ahí no sale en ninguna imagen. El tramo más largo sin huecos va de 30,3 a 59,7
     mm. Pide la exportación completa.
     Irá peor: encajar el escaneo de la boca con el CBCT; separar los dientes en el CBCT.

2. ¿QUÉ CUBRE?

   Un cilindro de 7,2 cm de ancho y 6,0 cm de alto. Si el que pediste era más alto, puede que
   falten cortes arriba o abajo: eso, desde aquí, no siempre se ve.
   De los 16 dientes del escaneo, no tienen la corona entera dentro: 18, 28.
   Faltan cortes a la altura de estas coronas: 11, 12, 13, 21, 22, 23. Ahí el volumen no se ve.

   Diente   Corona     Ápice (estimado)   Hasta el borde   Corona sin cortes
   13       dentro     no se sabe         20,2 mm          0,9 mm
   16       dentro     dentro             9,4 mm           —
   18       a medias   no se sabe         0,5 mm fuera     —
   …

3. ¿QUÉ HAY QUE MIRAR?  Hechas 1 de 11

   [x] Dientes: mirada (dentista, 31/12/2026)
   [ ] Mandíbula: sin mirar
   …
   [ ] Vía aérea *: sin mirar
   …

   * La norma pide formación de especialista para informar de estas regiones. Si no la tienes,
   que las informe un radiólogo. El programa deja que las marques, pero no comprueba tu
   formación.
```

1. **¿Sirve la serie?** (`uos.serie`). Lee los cortes de uno en uno y no escribe en la carpeta. Cada
   problema dice a qué altura está, qué supone y qué parte del proyecto deja de funcionar. Los
   umbrales están en el código, con su motivo. Si la serie está repartida en varias carpetas pide
   juntarla, y si hay más cortes en una carpeta de dentro avisa de que no los ha mirado. El
   recorrido completo no se para: usa la primera carpeta `*_files` del caso y dice cuáles son las otras.
2. **¿Qué cubre?** (`uos.cobertura`). El tamaño del campo, medido en la imagen. Con el caso ya
   registrado (`--caso`), además, por cada diente: si la corona cabe, a cuánto queda del borde y si
   el ápice puede caber. El ápice **no se ha medido**: se prueban las posiciones posibles de un
   diente de ese tipo. Si unas caben y otras no, o si a esas alturas faltan cortes, dice «no se
   sabe». Los largos son los extremos de las tablas de G. V. Black (*Descriptive Anatomy of the Human
   Teeth*, 2.ª ed., pp. 10-11, dominio público) y la inclinación, hasta 30°, es una holgura nuestra.
3. **¿Qué hay que mirar?** (`uos.lectura`). La lista de la §3. Cada región empieza «sin mirar» y
   solo una persona la marca (`--marcar --soy dentista`). Queda su función y cuándo, no su nombre.

**De los dientes solo habla si alguien ha comprobado que el escaneo encaja en el CBCT**, o si el caso
trae un error medido con puntos, de 1,5 mm <!--const:EPSILON_IOS_CBCT_MM--> como mucho. Si no, dice
que no se sabe, y por qué. Se comprueba en un visor y se apunta una vez, con `--encaja si --soy
dentista`: queda en el campo `verified_by` del caso, que ya existía para eso. Vale solo para el
escaneo de la boca: si el caso lleva además uno de la cara, hay que mirarlo aparte. El error que
guarda el propio registro no sirve de aviso. Solo cuenta los puntos que casan a menos de 1 mm, así
que sale pequeño aunque el escaneo haya acabado a 33 mm de su sitio, como pasó en la revisión (§8).

**Una marca vale para las imágenes que se miraron.** Se guarda con su huella. Si llega la exportación
completa de una serie recortada, se empieza de cero y se dice por qué. Si la serie no trae
identificador, se empieza de cero cada vez, aunque las imágenes sean las mismas. Entre dos marcas
manda la más reciente, y desmarcar también cuenta.

Con `--json FICHERO` guarda lo mismo para los demás programas, y retoma las marcas del día anterior.
En el caso (`.uos`, con `--escribe-caso`) quedan dos ficheros que ningún lector está obligado a
entender: `volume/<id>.check.json`, calculado del DICOM sin ningún modelo (capa 2), y
`clinical/volume_reading.json`, lo que marcó una persona (capa 1). Qué dientes caben **no** entra:
sale de los números que puso un modelo. Si ahí ya hay una versión posterior del caso, se sigue desde
ella, para no perder lo que se marcó otro día. Si en esa versión el escaneo está en otro sitio que en
la que has mirado, `--encaja` no se apunta: hay que mirarlo ahí. Si hay cualquier otra cosa, no se pisa.

`scripts/caso_completo.py` pasa el control antes de empezar, y enseña también el tamaño del campo. Si
la serie no se puede cargar, si daría medidas falsas o si hay un fichero que no se deja abrir, se
para; con `--seguir-igual` sigue, y queda escrito en la revisión humana. Si no se puede cargar, el
caso sale sin CBCT. Al acabar mete el control en el `.uos` de ese caso y conserva lo que alguien
hubiera marcado en el anterior. Si esta vez el CBCT no entra en el caso, lo marcado queda al lado, en
un JSON.

Desde el 2 de enero de 2027 tampoco se carga una serie a la que le falta la altura de algún corte o el
tamaño del píxel. Antes se suponía 1 mm y el control avisaba de que las medidas saldrían falsas.

**Dónde para.** Describe el fichero y lleva la cuenta de lo que alguien ha mirado. No dice si hay o
no un hallazgo, ni si la imagen basta para diagnosticar, y no hay dónde escribirlo. Señalar un
hallazgo ya sería producto sanitario.

## 3. De dónde sale la lista

De una norma publicada y comprobada en la fuente: **Royal College of Dental Surgeons of Ontario,
[*Standard of Practice: Dental CT Scanners*](https://cdn.agilitycms.com/rcdso/pdf/standards-of-practice/RCDSO_Standard_of_Practice__Dental_CT_Scanners.pdf)**,
aprobada el 18 de abril de 2011, pp. 2 y 3. Reparte las regiones por el tamaño del campo, que mide por
su diámetro si es una esfera y por su altura si es un cilindro. Aquí se usa la altura:

- *«Small field of view – 8 centimetres or less»*: *«the teeth, their supporting structures, the
  mandible and the maxilla up to the floor of the nose»*.
- *«Large field of view – over 8 centimetres»*: además, *«intracranial structures, the base of the
  skull, the temporomandibular joint, the paranasal sinuses, the cervical spine, the neck and the
  airway spaces»*.
- *«No matter the size, it is imperative that the entire field of view generated is examined and
  systematically reviewed»*.

Se eligió porque es de un regulador y porque da una lista cerrada con una regla para usarla. Otras
dos fuentes piden también mirarlo todo: la Comisión Europea
([*Radiation Protection* 172, SEDENTEXCT](https://web.archive.org/web/2016/https://ec.europa.eu/energy/sites/ener/files/documents/172.pdf),
principio 7) y la academia americana de radiología oral
([AAOMR, 2008](https://doi.org/10.1016/j.tripleo.2008.07.007)). La europea corta también en 8 cm, pero
su reparto no es idéntico: pone la articulación temporomandibular con la mandíbula.

**Las siete regiones de campo grande piden un especialista.** La norma de Ontario exige para ellas
(p. 4) un posgrado en radiología oral y maxilofacial, o uno en cirugía más un programa tutelado de al
menos 50 estudios. La europea las deja (principio 20) a *«a specially trained DMF Radiologist or
[…] a Clinical Radiologist»*. El programa permite que las marque un dentista, porque no puede
comprobar su formación, pero las señala con un asterisco y lo dice en la pantalla y en los ficheros.

En un campo de 8 cm o menos, las siete regiones de campo grande siguen en la lista, al final: si un
seno asoma, hay que mirarlo. **El programa nunca da una región por fuera del campo**; eso lo dice
quien mira.

## 4. Con qué se prueba

Los fallos se siembran siempre en copias. Los originales no se escriben.

**Series sintéticas.** Once, con aire, tejidos, hueso, dientes y ruido, escritas como lo hacen once
equipos: numeración, origen, redondeo de la altura, relleno, compresión y metal. Tres copian los
rasgos de cabeceras reales.

**Series públicas.** Trece de un conjunto con licencia CC BY 4.0
([ficha](dataset-cbct-scidb.md)): 2,3 GB en vez de los 23,5 del total. Se eligieron por sorteo con
semilla fija, por equipo y tamaño de campo, antes de abrir un solo píxel. Tres son de diseño y
sirvieron para ajustar los umbrales. Las otras **diez son de medida** y se abren una vez. De ellas
solo se conocen cuatro cabeceras por serie, que hicieron falta para sortear.

**35 fallos en cada serie:**

| | Fallos sembrados |
|---|---|
| Faltan cortes | Uno. Tres seguidos. Dos, con el resto vuelto a numerar. Uno de cada diez, sueltos. Uno de cada dos. Dos de cada tres, vueltos a numerar. Los doce primeros. |
| Sobran o se repiten | Un fichero dos veces. Dos imágenes para una altura. La imagen de un corte puesta en otro. |
| Separación | Un corte fuera de su sitio. Todos bailando. |
| Mezcla | Dos series. Dos sistemas de coordenadas. Un localizador entre los cortes. El píxel cambia a mitad. |
| Orientación | Sagital. Girada en su plano. Cada corte un poco más al lado. No consta. |
| Grises | Recortados por arriba, con entre 3 y 12 cm³ en el blanco máximo. Recortados por abajo, dentro de los tejidos blandos. Pasados a 256 tonos. Capturas en color. |
| Vacío | Un solo tono. Aire y ruido. Cinco cortes en blanco en medio. |
| Ficheros | Un corte a medio copiar. Uno que no es un corte. Todo el volumen en un fichero. |
| Faltan datos | La altura. El tamaño del píxel. El sistema de coordenadas. |
| Otros | Es una resonancia. Lleva el nombre del paciente. |

**Dientes.** 300 arcadas sintéticas giradas y movidas al azar, con campos también al azar alrededor.
El ápice verdadero se sortea dentro de los largos y las inclinaciones que admite el programa, así que
esto prueba la geometría, no si esa anatomía es la buena.

## 5. Criterios

Fijados el 31 de diciembre de 2026, **antes de ejecutar la medida**. Están también en
`scripts/benchmark_control_cbct.py`, con una prueba que falla si alguien los cambia.

| | Criterio | Límite |
|---|---|---|
| C1 | Fallos que no se encuentran. Encontrar es decir **cuál** es y, si está en un sitio, **cuántos** cortes son y **dónde**, a menos de un corte (`MARGEN_CORTES` = 1) | `MAXIMO_SIN_ENCONTRAR` = 0 |
| C2 | Avisos de más: en las series buenas y al lado de cada fallo | `MAXIMO_AVISOS_FALSOS` = 0 |
| C3 | Consecuencias falsas: dice que la serie no se podrá cargar o medir y el `cbct-agent` de verdad puede, o al revés | `MAXIMO_CONSECUENCIAS_FALSAS` = 0 |
| C4 | El campo y los dientes. Error del tamaño del campo y de la distancia de una corona al borde, en milímetros | `MAXIMO_ERROR_BORDE_MM` = 0,5 |
| | Coronas mal clasificadas, y ápices de los que se afirma algo falso | 0 |
| C5 | Segundos por serie, con un núcleo | `MAXIMO_SEGUNDOS` = 60 |

- C1, C2 y C5 se leen en las series sintéticas y en las públicas de medida; C3, en las sintéticas,
  donde se sabe la verdad de cada corte; C4, en las sintéticas buenas y en las arcadas.
- **Un aviso en una serie pública cuenta como falso aunque al mirarla resulte cierto.** Si pasa, se
  dice, pero el criterio no se da por cumplido.
- Tres fallos arrastran otro aviso que es verdad y no cuenta como de más: al exportar uno de cada
  dos cortes la numeración puede empezar en 2, el localizador además no es axial, y el corte a medio
  copiar es también un corte que falta.
- Que algo «irá peor» no se mide aquí. Es lo que ya sabe el proyecto de cada parte: con huecos el
  registro es menos preciso ([nota](registro-por-cortes.md)) y la segmentación usa solo el tramo sin
  huecos.

## 6. Cómo se ejecuta

Una sola vez, con el árbol limpio y desde el commit que fija esto. La semilla no se ha usado antes.

```
uv run python -I scripts/benchmark_control_cbct.py sinteticas --semilla 20261231
uv run python -I scripts/benchmark_control_cbct.py publicas --parte medida --semilla 20261231
uv run python -I scripts/benchmark_control_cbct.py dientes --casos 300 --semilla 20261231
```

**Lo que cambió durante el diseño.** El primer umbral de grises recortados por abajo dejaba un hueco:
con el corte justo en medio de los tejidos blandos no saltaba. Se cambió por una sola regla, que
compara solo con lo que hay por debajo del hueso. También se redefinieron los dos recortes de grises
por su efecto y no por un nivel fijo, porque en una serie fina el recorte por arriba apenas tocaba
nada. Con lo que se fija aquí, cuatro semillas en las sintéticas y dos en las públicas de diseño
salen limpias; eso no es prueba, porque con ellas se ajustó.

## 7. Resultado

Ejecutado una vez, el 31 de diciembre de 2026, desde `65924cc` y con el árbol limpio.

| | Límite | Sintéticas | Públicas de medida | |
|---|---:|---:|---:|---|
| C1 · Fallos sin encontrar | 0 | 0 de 385 | 0 de 350 | cumple |
| C2 · Series buenas con algún aviso | 0 | 0 de 11 | **2 de 10** | **no cumple** |
| C2 · Fallos con otro aviso de más al lado | 0 | 0 de 385 | **40 de 350** | **no cumple** |
| C3 · Consecuencias falsas | 0 | 0 de 396 | — | cumple |
| C4 · Error del tamaño del campo | 0,5 mm | 0,01 mm | — | cumple |
| C4 · Error de la distancia al borde | 0,5 mm | 0,1 mm | — | cumple |
| C4 · Coronas mal clasificadas | 0 | 0 de 4.800 | — | cumple |
| C4 · Ápices de los que afirma algo falso | 0 | 0 de 3.079 | — | cumple |
| C5 · Segundos por serie | 60 | 0,3 | 3,6 | cumple |

**Por qué no se cumple C2.** Es siempre el mismo aviso: «3 cortes del borde están en blanco. El campo
de verdad es más corto de lo que parece». Sale en K02 y K18, y por eso acompaña también a los fallos
sembrados en ellas. Mirados aparte, sin el control, esos tres cortes están vacíos de verdad: un solo
valor en toda la imagen. Los dos son del mismo grupo (Kavo, 448 cortes, 160 mm declarados), que no
tenía ninguna serie en el diseño.

El aviso es cierto y la serie sigue saliendo como «Sí, sirve». Pero la regla de la §5 lo cuenta como
falso, y así queda. Callarlo sería ajustarlo con los datos de la medida. Si se decide hacerlo, quedan
51 series de esas dos marcas sin bajar para comprobarlo.

**Estos números son del código de `65924cc`, no del de ahora.** `uos.serie` y `uos.cobertura`
cambiaron después de la revisión (§8).

**Lo que se calla.** De 4.800 dientes, en 1.721 (36 %) no dice si el ápice cabe: hay posiciones
posibles dentro y fuera del campo. Es el precio de no afirmar nada falso.

**Fuera de la prueba**, en las series reales locales, encuentra lo que antes no se vio a tiempo: en
una faltan 89 cortes en 2 sitios; en otra, 347 en 128 sitios; y una carpeta tiene dos series
mezcladas. En la primera, el código de ahora avisa además de que puede que falten otros 462 por un
extremo: la propia serie dice cuántas imágenes tenía.

## 8. Segunda medida, después de la revisión

Una revisión independiente de `5944898` encontró dos fallos en lo que mide la §7, y esa prueba no
los podía ver:

- **Todos los cortes a la misma altura.** Decía «Sí, sirve». Ahora dice «No».
- **Ápices donde faltan cortes.** Decía que estaban dentro. Los campos de la §4 nunca tenían huecos.
  Ahora dice «no se sabe».

Al arreglarlos cambió también lo que dice de otras series:

- Si los números de las imágenes delatan que falta el principio o el final, sirve «solo en parte».
  Antes era una nota que no llegaba a la revisión humana.
- Un corte suelto que no dice cuánto mide un píxel, o que dice no ser de un CBCT, ya no es un «No»:
  el `cbct-agent` carga esa serie, y bien.
- La altura, la orientación o la escala de grises en blanco son un «No»: con ellas no carga.
- Con más de uno de cada veinte cortes en blanco en los extremos sirve «solo en parte». Unos pocos
  siguen siendo una nota, como en las dos series de la §7.

Por eso se repite la parte sintética. La pública no: esas diez series ya se abrieron.

**Qué cambia en la prueba.** Siete fallos más, hasta 42: todos los cortes a la misma altura, faltan los
doce últimos, un extremo del volumen en blanco, un corte sin el tamaño del píxel, un corte de otra
modalidad, la orientación en blanco y la escala de grises en blanco. Dos de los once equipos escriben
cuántas imágenes tenía la serie. Y en las arcadas, cada campo lleva de cero a tres zonas sin cortes,
de 0,1 a 20 mm.

**Criterios.** Los de la §5, con tres añadidos:

- C2: al exportar uno de cada dos cortes puede faltar también el del final. Ese aviso es verdad.
- C4: el error de cuánta corona se queda sin cortes, también de 0,5 mm como mucho. Y un ápice solo
  está «dentro» si está en el campo y a una altura con cortes.
- C6, nuevo: veredictos falsos, `MAXIMO_VEREDICTOS_FALSOS` = 0. Es falso decir «Sí, sirve» con
  cualquiera de los 42 fallos menos dos, que no estropean la imagen ni las medidas: no consta el
  sistema de coordenadas, y lleva el nombre del paciente. Y es falso no decirlo con esos dos o sin
  ningún fallo.

Una sola vez, con el árbol limpio, desde el commit que fija esto y con una semilla sin usar:

```
uv run python -I scripts/benchmark_control_cbct.py sinteticas --semilla 20270101
uv run python -I scripts/benchmark_control_cbct.py dientes --casos 300 --semilla 20270101
```

Antes se probó con las semillas 101, 102 y 103. Así se vio que, si faltaban cortes en medio y alguien
los había vuelto a numerar, el control culpaba también al final; se corrigió antes de fijar esto. Con
la semilla 101, el código de la primera medida deja 44 fallos sin encontrar y da 66 veredictos falsos,
55 consecuencias falsas y, en 60 arcadas, 32 ápices falsos. Esta prueba sí los ve.

**Resultado.** Ejecutado una vez, el 31 de diciembre de 2026, desde `ca3c3ba` y con el árbol limpio.
En lo sintético cumple los seis:

| | Límite | Sintéticas | |
|---|---:|---:|---|
| C1 · Fallos sin encontrar | 0 | 0 de 462 | cumple |
| C2 · Series buenas con algún aviso | 0 | 0 de 11 | cumple |
| C2 · Fallos con otro aviso de más al lado | 0 | 0 de 462 | cumple |
| C3 · Consecuencias falsas | 0 | 0 de 473 | cumple |
| C4 · Error del tamaño del campo | 0,5 mm | 0,01 mm | cumple |
| C4 · Error de la distancia al borde | 0,5 mm | 0,1 mm | cumple |
| C4 · Error de la corona sin cortes | 0,5 mm | 0,01 mm | cumple |
| C4 · Coronas mal clasificadas | 0 | 0 de 4.800 | cumple |
| C4 · Ápices de los que afirma algo falso | 0 | 0 de 2.513 | cumple |
| C5 · Segundos por serie | 60 | 0,6 | cumple |
| C6 · Veredictos falsos | 0 | 0 de 473 | cumple |

De los 252 ápices que caían donde faltan cortes, siempre dice «no se sabe». A cambio calla más: en
2.287 de los 4.800 dientes (48 %) no dice si el ápice cabe.

**Qué no dice este resultado.** Son las mismas once series con las que se corrigió, con otra semilla.
Prueba que los arreglos hacen lo que dicen, no que no quede otro fallo como los que encontró la
revisión. Y no arregla C2 en las series públicas: sin fallos sembrados, el código de ahora dice de
las trece lo mismo que entonces, incluidos los tres cortes vacíos de K02 y K18. Eso es una
comprobación y no una medida, porque ya se habían abierto.

**Después se arreglaron otros fallos de la misma revisión** (§2): ficheros que no se dejan abrir,
cortes en otra carpeta, y marcas y comprobaciones que se perdían o acababan donde no debían. Esta
prueba no los mira. Repetida con la misma semilla, los 473 casos salen igual y las cifras de los
dientes también. Es una comprobación, no otra medida.

## 9. Lo que no puede ver

- **Cortes recortados en un extremo** si el programa que exporta los vuelve a numerar, o si faltan los
  últimos y la serie no dice cuántas imágenes tenía. Ninguna de las trece públicas lo dice. Por eso
  da el tamaño del campo y pide compararlo con el que se pidió. Una copia a medias, con las imágenes
  1 a 10 de 90, sale como «Sí»: solo la delatan sus 0,2 cm de alto.
- **Uno de cada dos cortes**, si no consta el grosor o el programa que exporta lo cambió.
- **Alturas que no siguen la numeración de las imágenes**: no lo comprueba.
- **Cortes del medio con solo ruido.** Solo encuentra los que tienen un único tono.
- **Grises recortados por abajo** si alrededor hay un relleno todavía más oscuro.
- **Un ápice a la altura de un corte con la imagen de otro.** Avisa de ese corte, pero no lo cuenta
  como un hueco, y el ápice puede salir «dentro».
- **Un campo que no sea un cilindro ni una caja.** En uno de extremos redondeados dio por dentro dos
  coronas con imagen en una cuarta parte.
- **Poco metal quemado.** Por debajo de 2 cm³ <!--const:QUEMADO_CM3--> en el blanco máximo no avisa:
  eso ya lo hace el metal en series buenas.
- **Una compresión que no sabe leer.** Dice «No», y es verdad, pero aconseja copiar otra vez la
  carpeta, y eso no lo arregla.
- **Una serie mal medida entera.** Si todos los cortes declaran una separación falsa, o la imagen
  está en el espejo con cabeceras coherentes, no hay nada con qué compararlo.
- **Grises que no empiezan en el aire.** Espera el aire cerca de −1000. Con una serie que empiece en 0
  y no lo diga, avisa, pero se equivoca de motivo: dice que los tejidos blandos están recortados.
- **Otros fallos que no están en las listas de la §4 y la §8.**
- **La calidad de la imagen**: movimiento, artefactos de metal o ruido.
- **Si los dientes están bien puestos.** Lo que dice de ellos es tan bueno como sus números, que
  pone un modelo, y como el encaje, que una persona da por bueno a ojo. Su error en un caso real no
  está medido y no se descuenta: un diente a uno o dos milímetros del borde puede estar al otro lado.

Y dos cosas que conviene saber antes de enseñar lo que escribe. La pantalla nombra los ficheros
sueltos y pone la ruta entera de lo que guarda, que puede llevar el nombre del paciente; en el JSON y
en el caso no entran. Y cada marca lleva el día y la hora.

Lo que estas pruebas no dicen: las series son sintéticas o de dos fabricantes, y diez son pocas para
saber cada cuánto dará un aviso de más. Con 2 de 10, la proporción real puede estar entre el 3 y el
56 % (IC 95 %). Ningún dentista ni radiólogo ha revisado los textos ni la lista. No es una validación
clínica.
