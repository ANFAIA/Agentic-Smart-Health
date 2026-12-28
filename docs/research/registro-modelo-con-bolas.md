# El registro contra un modelo con bolas: qué se mide y qué lo daría por bueno

> **Estado (2026-12-28): fijado antes de tener ningún escaneo.** Nadie ha preparado ni escaneado
> todavía ningún modelo. El programa está escrito y probado solo con un maniquí sintético; lo que
> se vio en él está en §3.4. Los límites y los criterios quedan fijados en este commit: aquí y en
> las constantes de `fusion_agents.bolas`. Si alguno cambia después de ver un error, se dice, y lo
> medido hasta entonces deja de contar: hay que escanear de nuevo.

Cómo se prepara y se escanea el modelo:
[`uos-protocolo-modelo-con-bolas.md`](../spec/uos-protocolo-modelo-con-bolas.md).

## 1 · Las preguntas

El pipeline declara cuánto se mueve su pose con el umbral, el arranque o la semilla. Eso es
precisión: no ve un error que compartan todas las poses. En el maniquí ese error existe y lo
declarado no lo cubre ([umbral y arranque](registro-incertidumbre-arranque.md) §9,
[semilla](registro-dispersion-semilla.md) §9). Los puntos anatómicos que iban a medirlo en un caso
real no van a llegar.

- **Principal.** ¿A qué distancia de su sitio deja el registro las coronas?
- ¿Cubre ese error lo que el pipeline declara?
- ¿Cambia cuando a la serie le faltan cortes, como en uno de los dos casos clínicos?

## 2 · Los datos

- **Nivel 1**, un modelo de escayola o resina. Comprueba los aparatos y la referencia. No contesta
  a ninguna pregunta: no tiene esmalte, que es por donde se guía el registro.
- **Nivel 2**, dientes de verdad montados en arcada, o una mandíbula seca. Es el que contesta.

Un **par** es un escaneo intraoral y un CBCT de la misma colocación de las bolas. El mínimo son 3
pares (un modelo, una colocación, tres escaneos y un CBCT) y el ideal, 40 (dos modelos, dos
colocaciones, cinco escaneos y dos CBCT de cada una).

Entran todos los pares cuya referencia vale. **Se decide antes de registrar**, con `tre_bolas.py`
sin `--registro`, que no calcula ningún error. Los que no entran se cuentan y se dice por qué.

## 3 · Procedimiento

### 3.1 · La referencia

1. **Bolas en el escaneo.** Cada vértice, llevado un radio hacia dentro por su normal, vota un
   centro. Donde se juntan los votos se ajusta una esfera de radio libre.
2. **Bolas en el CBCT.** Lo mismo con el gradiente. Después se busca el borde en
   600 direcciones <!--const:DIRECCIONES-->, a media altura entre el gris de dentro y el de fuera, y
   se ajusta la esfera a esos puntos. No hay ningún umbral de gris: si el volumen está mal calibrado,
   el centro no se mueve.
3. **Emparejar** por las distancias entre bolas, sin orden ni etiquetas. Se prueba también con el
   escaneo en espejo.
4. **Transformación** rígida por mínimos cuadrados.

No interviene ningún diente ni nadie marca nada.

### 3.2 · Las bolas se tapan

Es lo más importante del diseño. Si el registro ve las bolas, las usa, y su error deja de ser el que
tendría en una boca. Se quitan los vértices y los vóxeles que están a menos de un radio y
1 mm <!--const:MARGEN_TAPADO_MM--> más de cada centro. Las que un aparato no vio se tapan también,
donde las pone la referencia. Se hace en memoria: los DICOM no se tocan.

### 3.3 · El registro

El de `caso_completo.py`, sin cambiar nada: `IngestionPipeline.run` y `fuse`. Las etiquetas FDI
salen de `segmentar_fdi.py` sobre el escaneo ya sin bolas y no se corrigen a mano. Si al modelo le
faltan dientes, se le pasa la lista de piezas, como en un caso real.

Cada par se registra en **cuatro condiciones**: `auto` y `anatomico`, cada uno con la serie completa
y con huecos. Los huecos se hacen quitando cortes en memoria, 2 mm de cada 3. En el caso clínico
incompleto quedan 20 de 60 cortes en las coronas superiores
([`registro-por-cortes.md`](registro-por-cortes.md) §1). La referencia sale siempre de la serie
completa.

**El error** de un vértice de corona es la distancia entre dónde lo deja el pipeline y dónde lo
ponen las bolas. Se dan la mediana, el p95, el máximo, la componente vertical (positiva hacia la
raíz) y el giro, y lo mismo por pieza.

### 3.4 · Lo que ya se ha visto en el maniquí

Dos arcadas sintéticas en oclusión y diez bolas de 6 mm, con ruido y desenfoque en el CBCT (vóxel de
0,4 mm) y ruido en la malla. Medido el 2026-12-28 con el código de `da0c08e`; lo vigilan
`test_bolas.py` y `test_tre_bolas.py`.

- **Encuentra las diez y ninguna de más**, también si se le piden trece, en 20 escaneos. Para eso se
  subió a 0,5 <!--const:COBERTURA_MINIMA--> la parte de la esfera que hay que ver (`8c21a11`): con
  0,4, en uno de cinco escaneos una corona pasaba por bola.
- **Centros:** error máximo de 0,01 mm en el escaneo y de 0,02 mm en el CBCT, 0,06 vóxeles.
- **Transformación:** deja las coronas a 0,01 mm de su sitio como mucho. U da 0,03 mm.
- **El error medido contra las bolas es el verdadero**, con 0,01 mm de diferencia como mucho:

  | Bolas de 900 HU | Medido, mediana / máximo | Verdadero | Con las bolas a la vista |
  |---|---|---|---|
  | `auto`, serie completa (ICP clásico) | 2,66 / 2,74 mm | 2,66 / 2,74 mm | 7,01 mm |
  | `auto`, con huecos (por cortes) | 6,71 / 10,03 mm | 6,71 / 10,02 mm | 6,11 mm |
  | `anatomico`, serie completa | 0,74 / 0,94 mm | 0,74 / 0,94 mm | sin medir |

- **Tapar las bolas importa, y no siempre en el mismo sentido.** Si son más densas que el esmalte,
  el ICP clásico las encaja y el error baja: de 4,2 a 3,0 mm con huecos y sin etiquetas. Si lo son
  menos, estorban, y sube de 2,7 a 7,0. Ninguno de los dos es el error que habría sin bolas.
- **En `auto` el registro se equivoca mucho en el maniquí**, y las dos veces lo avisa: confianza de
  0,00 y 0,67. Ya se sabía de las notas citadas en §1. No dice nada de un caso real.

## 4 · Límites para dar por buena la referencia

| Qué | Límite | Por qué |
|---|---|---|
| Bolas que casan | 6 o más <!--const:MINIMO_BOLAS--> | Bastan tres. Con seis, si una falla, las otras cinco lo notan |
| Radio ajustado, en cada aparato | a 0,2 mm o menos del real <!--const:TOLERANCIA_RADIO_MM--> | Es medio vóxel de 0,4 mm. Más, y el borde no está donde se cree |
| Peor bola al predecirla con las demás | 0,5 mm o menos <!--const:PREDICCION_MAXIMA_MM--> | Un tercio del criterio A1: la referencia no puede decidir sola el resultado |
| Escala entre los dos aparatos | 1 ± 0,005 <!--const:ESCALA_MAXIMA--> | Son 0,25 mm en una arcada de 50 mm |
| Espejo | ninguno | Un archivo reflejado no tiene transformación posible |
| Colocación | sin otra que case con las mismas bolas, o todas menos una | Si es simétrica o plana, un espejo no se notaría |
| Bolas sin encontrar en ningún aparato | ninguna | Quedarían a la vista del registro |

Si falla uno, no se mide nada contra esa referencia y el programa dice cuál.

**La incertidumbre de la referencia, U**, es la peor bola predicha con las demás. Un error menor
que U no se distingue de cero.

## 5 · Qué decidiría que el registro es aceptable

Se usa el criterio A1 de la [ficha de uso previsto](../spec/uos-uso-previsto-v0.1.md): el error
máximo no pasa de 1,5 mm. <!--const:EPSILON_IOS_CBCT_MM--> Con *E* el máximo sobre las coronas, un
par **cumple** si E + U ≤ 1,5 mm, **falla** si E − U > 1,5 mm y, si no, es **indeterminado**. El
máximo no es un vértice suelto: con una pose rígida es siempre un extremo de la arcada.

| | Criterio, en cada una de las cuatro condiciones |
|---|---|
| **B1**, decide | El registro es **aceptable** si cumplen todos los pares del nivel 2 y hay al menos 20, de dos modelos. **No lo es** si falla uno. En otro caso no se puede decir |
| **B2** | Lo declarado cubre el error si la mediana del error no pasa de la dispersión declarada en el 80 % de los pares o más |
| **B3** | De los pares que fallan, cuántos avisa el pipeline: confianza por debajo de 0,7 <!--const:DEFAULT_HITL_THRESHOLD-->. Un fallo sin aviso es el peor resultado posible |

**Por qué 20 pares.** Que no falle ninguno de *n* deja abierta una tasa de fallo de hasta el 63 %
con 3 pares, el 14 % con 20 y el 7 % con 40 (al 95 %). Y es optimista, porque los pares de un mismo
modelo se parecen entre sí. Con 3 pares se puede decir que el registro falla, no que es aceptable.

## 6 · Qué se dirá en cada caso

- **Cumplen todos, con 20 pares o más de dos modelos:** «en N pares de M modelos el registro dejó
  todas las coronas a menos de 1,5 mm de su sitio» <!--const:EPSILON_IOS_CBCT_MM-->, con la tabla
  entera.
- **Cumplen todos, con menos:** «no falló en N pares; no basta para decir que es aceptable».
- **Falla alguno:** «el registro no es aceptable en esa condición», con el error y si avisó.
- **Indeterminado:** se dice así. No se redondea.
- **B2 no se cumple:** lo declarado no acota el error tampoco en un modelo real.

## 7 · Lo que no se hará

- No se cambia el registro ni ningún umbral a la vista de estos errores. Si se cambia, estos pares
  ya no sirven para medirlo: hace falta otra colocación u otro modelo.
- No se quita un par porque su error sea grande, ni se repite por eso.
- No se corrige a mano una etiqueta, una pose ni una bola, y no se resta ningún sesgo.
- No se irradia a nadie.

## 8 · Lo que no se podrá afirmar

- **Nada sobre una boca viva.** No hay saliva, mejillas, movimiento ni metal. Con 40 pares de dos
  modelos siguen siendo dos modelos, un escáner y un CBCT.
- **Los grises no son los de una cabeza.** En el aire hay menos dispersión y el registro trabaja con
  umbrales de gris.
- **La deformación del escaneo no se corrige.** La referencia es una sola pose rígida; lo que el
  escáner tuerza la arcada va a U.
- **El camino clásico arranca de la orientación del STL.** Si el escáner exporta girado, el error
  puede ser enorme. Es un resultado válido: es lo que haría en un caso real.
- **Validación clínica.** Esto no lo es.

## 9 · Huellas y salidas

[`scripts/tre_bolas.py`](../../scripts/tre_bolas.py) escribe `tre-bolas.json`, `tre-bolas.md`, el STL
sin bolas y `run-record.json`, con la orden, el commit y las versiones. El STL y la serie van por su
SHA-256. Todo queda en `data/processed/`, sin versionar. Las medidas que cuenten se harán con el
árbol limpio.

## 10 · Resultados

Ninguno todavía.
