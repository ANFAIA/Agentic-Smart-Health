# Revisar un CBCT antes de trabajar con él

> **Estado (2026-12-31): medido, cumple cuatro de cinco criterios.** `scripts/control_cbct.py` dice
> si la serie sirve, qué cubre y qué regiones hay que mirar. Encuentra los 735 fallos sembrados y no
> anuncia ninguna consecuencia falsa. **No cumple C2:** en 2 de las 10 series públicas buenas da un
> aviso. Es cierto y no cambia el veredicto, pero la regla fijada antes lo cuenta como de más (§7).

## 1. El problema

Quien hace un CBCT responde del informe del volumen entero, no solo de la pieza por la que lo
pidió. En España lo dice el
[Real Decreto 601/2019](https://www.boe.es/buscar/act.php?id=BOE-A-2019-15604), art. 11.2: el
odontólogo, en el ámbito de sus competencias, emite «el informe radiológico final, en el que se
indiquen los hallazgos patológicos y los posibles diagnósticos».

Y el proyecto se enteraba tarde de lo que le pasaba a la serie. En un caso real faltaban cortes y no
se supo hasta que falló la segmentación. Casi todo el cálculo existía, repartido entre el
`cbct-agent` y `uos.inventario`; faltaba enseñárselo a una persona a tiempo.

## 2. Qué hace

```
uv run python scripts/control_cbct.py CARPETA --caso caso.uos
```

Sobre una serie sintética a la que se le han quitado tres cortes, con su escaneo encajado:

```
1. ¿SIRVE LA SERIE?  Solo en parte

   • Faltan 3 cortes entre 29,1 y 30,3 mm de altura.
     Lo que haya ahí no sale en ninguna imagen. El tramo más largo sin huecos va de 30,3 a 59,7
     mm. Pide la exportación completa.
     Irá peor: encajar el escaneo de la boca con el CBCT; separar los dientes en el CBCT.

2. ¿QUÉ CUBRE?

   Un cilindro de 7,2 cm de ancho y 6,0 cm de alto. Si el que pediste era más alto, puede que
   falten cortes arriba o abajo: eso, desde aquí, no se ve.
   De los 16 dientes del escaneo, no tienen la corona entera dentro: 18, 28.
   Faltan cortes a la altura de estas coronas: 11, 12, 13, 21, 22, 23. Ahí el volumen no se ve.

   Diente   Corona     Ápice (estimado)   Hasta el borde   Corona sin cortes
   13       dentro     no se sabe         20,2 mm          0,9 mm
   16       dentro     dentro             9,4 mm           —
   18       a medias   no se sabe         0,5 mm fuera     —
   …

3. ¿QUÉ HAY QUE MIRAR?  Hechas 1 de 11

   [x] Dientes: mirada (dentista, 30/12/2026)
   [ ] Mandíbula: sin mirar
   …
```

1. **¿Sirve la serie?** (`uos.serie`). Lee los cortes de uno en uno y no escribe en la carpeta. Cada
   problema dice a qué altura está, qué supone y qué parte del proyecto deja de funcionar. Los
   umbrales están en el código, con su motivo.
2. **¿Qué cubre?** (`uos.cobertura`). El tamaño del campo, medido en la imagen. Con el caso ya
   registrado (`--caso`), además, por cada diente: si la corona cabe, a cuánto queda del borde y si
   el ápice puede caber. El ápice **no se ha medido**: se prueban las posiciones posibles de un
   diente de ese tipo y, si unas caben y otras no, dice «no se sabe». Los largos son los extremos de
   las tablas de G. V. Black (*Descriptive Anatomy of the Human Teeth*, 2.ª ed., pp. 10-11, dominio
   público) y la inclinación, hasta 30°, es una holgura nuestra. Si el escaneo está encajado con más
   error del que el proyecto da por útil (1,5 mm <!--const:EPSILON_IOS_CBCT_MM-->), de los dientes no
   dice nada.
3. **¿Qué hay que mirar?** (`uos.lectura`). La lista de la §3. Cada región empieza «sin mirar» y
   solo una persona la marca (`--marcar --soy dentista`). Queda su función y la fecha, no su nombre.

Con `--json FICHERO` guarda lo mismo para los demás programas, y retoma las marcas del día anterior.
`scripts/caso_completo.py` pasa el control antes de empezar y se para si la serie no sirve. En el
caso (`.uos`, con `--escribe-caso`) quedan dos ficheros que ningún lector está obligado a entender:
`volume/<id>.check.json`, calculado del DICOM sin ningún modelo (capa 2), y
`clinical/volume_reading.json`, lo que marcó una persona (capa 1). Qué dientes caben **no** entra:
sale de los números que puso un modelo.

**Dónde para.** Describe el fichero y lleva la cuenta de lo que alguien ha mirado. No dice si hay o
no un hallazgo, ni si la imagen basta para diagnosticar, y no hay dónde escribirlo. Señalar un
hallazgo ya sería producto sanitario.

## 3. De dónde sale la lista

De una norma publicada y comprobada en la fuente: **Royal College of Dental Surgeons of Ontario,
[*Standard of Practice: Dental CT Scanners*](https://cdn.agilitycms.com/rcdso/pdf/standards-of-practice/RCDSO_Standard_of_Practice__Dental_CT_Scanners.pdf)**,
aprobada el 18 de abril de 2011, pp. 2 y 3. Reparte las regiones por el tamaño del campo:

- *«Small field of view – 8 centimetres or less»*: *«the teeth, their supporting structures, the
  mandible and the maxilla up to the floor of the nose»*.
- *«Large field of view – over 8 centimetres»*: además, *«intracranial structures, the base of the
  skull, the temporomandibular joint, the paranasal sinuses, the cervical spine, the neck and the
  airway spaces»*.
- *«No matter the size, it is imperative that the entire field of view generated is examined and
  systematically reviewed»*.

Se eligió porque es de un regulador y porque da una lista cerrada con una regla para usarla. Otras
dos fuentes piden lo mismo: la Comisión Europea
([*Radiation Protection* 172, SEDENTEXCT](https://web.archive.org/web/2016/https://ec.europa.eu/energy/sites/ener/files/documents/172.pdf),
principios 7, 19 y 20, con el mismo corte de 8 cm) y la academia americana de radiología oral
([AAOMR, 2008](https://doi.org/10.1016/j.tripleo.2008.07.007)).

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
falso, y así queda. **Lo que se midió (`uos.serie` y `uos.cobertura`) no se ha tocado después.**
Callar el aviso sería ajustarlo con los datos de la medida. Si se decide hacerlo, quedan 51 series
de esas dos marcas sin bajar para comprobarlo.

**Lo que se calla.** De 4.800 dientes, en 1.721 (36 %) no dice si el ápice cabe: hay posiciones
posibles dentro y fuera del campo. Es el precio de no afirmar nada falso.

**Fuera de la prueba**, en las series reales locales, encuentra lo que antes no se vio a tiempo: en
una faltan 89 cortes en 2 sitios; en otra, 347 en 128 sitios; y una carpeta tiene dos series
mezcladas. En las dos primeras tarda 5 y 13 segundos. Probarlo con sus casos destapó un fallo: en uno
el escaneo estaba encajado a 16,8 mm y la tabla de dientes salía igual. Ahora no sale (§2).

## 8. Lo que no puede ver

- **Cortes recortados en un extremo** si el programa que exporta los vuelve a numerar. Nada en los
  ficheros lo delata. Por eso dice el tamaño del campo y pide compararlo con el que se pidió.
- **Poco metal quemado.** Por debajo de 2 cm³ <!--const:QUEMADO_CM3--> en el blanco máximo no avisa:
  eso ya lo hace el metal en series buenas.
- **Una serie mal medida entera.** Si todos los cortes declaran una separación falsa, o la imagen
  está en el espejo con cabeceras coherentes, no hay nada con qué compararlo.
- **Grises que no empiezan en el aire.** Espera el aire cerca de −1000. Con una serie que empiece en 0
  y no lo diga, avisa, pero se equivoca de motivo: dice que los tejidos blandos están recortados.
- **Fallos que no están en la lista de la §4.** Se probaron a mano doce casos raros más, el anterior
  entre ellos. En otro, con el campo de la escala de grises vacío en la cabecera, dice que la serie
  sirve y el proyecto no puede cargarla.
- **La calidad de la imagen**: movimiento, artefactos de metal o ruido.
- **Si los dientes están bien puestos.** Lo que dice de ellos es tan bueno como sus números, que
  pone un modelo, y como el encaje, cuyo error en un caso real no está medido. Ese error no se
  descuenta: un diente a uno o dos milímetros del borde puede estar al otro lado.

Lo que esta prueba no dice: las series son sintéticas o de dos fabricantes, y diez son pocas para
saber cada cuánto dará un aviso de más. Con 2 de 10, la proporción real puede estar entre el 3 y el
56 % (IC 95 %). Ningún dentista ni radiólogo ha revisado los textos ni la lista. No es una validación
clínica.
