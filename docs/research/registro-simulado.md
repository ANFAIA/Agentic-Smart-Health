# ¿A qué distancia de su sitio deja nuestro registro las coronas? Medido en un simulador

> **El registro por cortes y el anatómico se quitaron el 1 de enero de 2027.** Su código está en el commit
> `0146eba08b5c95d280fb585d42d2269d148c507c`.
>
> **En una frase:** en pacientes simulados, el encaje automático que se hacía hasta el 31-12-2026 entre
> el CBCT y el escaneo **no vale para medir**. Deja los dientes a varios milímetros de su sitio, y a más
> de dos centímetros cuando los pone del revés. En casi todos los casos avisa de que hay que mirarlo.
> El que lo sustituye está en [`registro-por-bordes.md`](registro-por-bordes.md); aquí, `auto` es el de antes.
>
> **Estado (2026-12-31):** medido una vez en doce pacientes apartados, con los criterios fijados antes
> (§7). Con la serie completa, 23 mm de error mediano y ninguno de 24 escaneos dentro de 1,5 mm; con
> huecos, 3,7 mm y 2 de 24. El registro anatómico, medido para comparar, queda a 1 mm, pero la mitad de
> los escaneos se sale de 1,5 mm y no siempre avisa. La causa y el arreglo, en
> [`registro-por-bordes.md`](registro-por-bordes.md).
>
> **Qué es esto y qué no.** Es un simulador. Se fabrica un paciente con dientes y encía de
> escaneos reales, se le hace un CBCT y un escaneo intraoral en el ordenador, y se le pasan al
> registro como si fueran de un caso. Como el paciente lo hemos puesto nosotros, se sabe
> exactamente dónde está cada corona y el error se mide sin nadie que marque puntos. Da el error
> **exacto** con anatomía real e imágenes **simuladas**: no es el error en un paciente vivo ni
> ninguna validación clínica.
>
> | Es de verdad | Lo hemos puesto nosotros | No se sabe |
> |---|---|---|
> | La forma de las coronas y la encía, y su número, puesto por un clínico | Raíces, hueso, tejido blando y la mordida entre dos arcadas de personas distintas | Cuánto se equivoca en una persona |
> | El programa que registra: es el del producto, sin tocarlo | La imagen del CBCT, ajustada para que se parezca a la de los dos casos reales en ocho cifras | Si falla con la misma frecuencia en CBCT de otros aparatos |
> | | El ruido y la deformación del escaneo, sacados de la bibliografía | Qué pasa con ortodoncia, implantes o sin dientes |

Sustituye al modelo con bolas (PR #136): la pregunta es la misma y no hace falta comprar ni
escanear nada.

## 1 · La pregunta

El registro CBCT↔escáner tiene medidas de precisión (cuánto se mueve la pose al cambiar el umbral,
el arranque o la semilla) y ninguna de exactitud. Las que hay con verdad conocida son de un maniquí
de elipsoides, sin inclinación de la cabeza, sin metal y sin los fallos propios de un CBCT. La
pregunta es cuánto se aparta cada corona de su sitio con anatomía real, y si lo que el programa
declara como incertidumbre cubre ese error.

## 2 · El paciente

**Coronas y encía de Poseidon3D** ([ficha](dataset-poseidon3d.md)), no de Bite2Text:

- Trae el número de cada pieza y su límite con la encía puestos por un clínico. En Bite2Text habría
  que ponerlos con nuestro propio modelo, y entonces los errores de ese modelo quedarían escondidos:
  la encía que confundiera con diente sería diente también en el CBCT simulado.
- Es CC BY 4.0: lo derivado se puede publicar.
- Lo que le falta es la arcada de enfrente, porque cada caso es de una sola. Se empareja una
  superior con una inferior de otro paciente, por la forma del arco, y se cierran buscando el máximo
  contacto. Bite2Text, que sí trae las dos arcadas mordiendo, solo se usa para comprobar que la mordida
  que sale se parece a una real:

  | | Seis de diseño | 18 bocas de Bite2Text (percentiles 10, 50 y 90) |
  |---|---|---|
  | Zona a menos de 0,3 mm | 55–105 mm² | 47 · 90 · 186 |
  | Zona a menos de 1 mm | 99–228 mm² | 151 · 235 · 357 |
  | Sobremordida | 2,2–3,9 mm | 2,2 · 3,1 · 5,8 |

  Es una mordida posible, algo más abierta que la típica. Las dos más abiertas son las que tienen
  huecos.

**Debajo de cada corona** se pone lo que el escáner no ve
([`scripts/paciente_simulado.py`](../../scripts/paciente_simulado.py)): una, dos o tres raíces según
la pieza, con la longitud y la anchura del cuello de los libros de anatomía dental; esmalte que se
adelgaza hasta desaparecer en el cuello, dentina, pulpa y ligamento; hueso con cortical y trabécula; y
la rama de la mandíbula, las vértebras, los senos y la faringe. La mitad de los pacientes lleva
empastes de amalgama o coronas de metal o de circonio; los dos casos reales también tienen metal.

**La cabeza va como en los dos casos reales**, medida en su esmalte. El plano oclusal cae hacia delante
entre −2 y 10 grados (en ellos, 2 y 4). La boca está unos 43 mm por delante del eje de giro (40 y 46) y
entre 8 y 36 por debajo del centro del campo (8 y 37). El cero de z de la serie también está donde en
ellos: el registro clásico arranca sin centrar las dos nubes, y dónde esté ese cero cambia lo que sale.

## 3 · Cuánto se tiene que parecer el CBCT simulado a los de verdad

Fijado **antes de medir los dos CBCT del proyecto** y antes de simular nada.
[`scripts/parecido_cbct.py`](../../scripts/parecido_cbct.py) mide lo mismo, con el mismo código, en
las series reales y en las simuladas. La regla se probó antes con CBCT públicos (ToothFairy2) para
ver que mide lo que dice. Todo se compara a 0,3 mm de vóxel.

| Cifra | Cómo se mide | Cuánto se puede salir la mediana de los simulados del intervalo de los reales |
|---|---|---|
| Anchura del borde esmalte–aire | del 10 al 90 % del salto, sobre el perfil mediano | un 25 % |
| Sitio del borde a 1100, 1400 y 1900 | distancia de cada umbral a la mitad del salto | 0,1 mm |
| Ruido | desviación típica en tejido blando | 1,5 veces |
| Gris del esmalte | el máximo del perfil | 200 |
| Gris de la dentina | el perfil a 3 mm del borde | 200 |
| Gris del hueso cortical | el pico de los bordes de hueso, lejos del esmalte | 200 |

- **Por qué esas cifras.** Lo que mueve el registro es dónde cae el contorno del diente. En un borde
  que sube 3000 grises o más en 0,7 mm, un esmalte 200 grises más claro mueve el contorno menos de
  0,05 mm. El ruido pesa menos: el contorno se promedia entre miles de puntos.
- **0,1 mm de contorno es poco en horizontal, pero no en altura.** En el registro por cortes, con el
  plano oclusal verdadero, mueve la arcada hasta 1,1 mm hacia arriba o hacia abajo (medido en los de
  diseño). Que el simulador se parezca dentro de lo admitido no basta para fiarse de la altura al
  milímetro.
- **1100, 1400 y 1900 son los umbrales del producto** (`fusion_agents.por_cortes`), no unos
  elegidos aquí.
- **Los parámetros del aparato que no se saben** (desenfoque, ruido, dispersión que queda después de
  corregirla, escala de grises) se ajustan a los dos CBCT reales **solo con los pacientes de
  diseño**, y se congelan. Después se comprueba con los pacientes apartados, sin volver a tocarlos.
- **Si alguna cifra se sale en los apartados, el resultado no vale** y se dice así.
- De los CBCT reales solo salen estas cifras. Ni imágenes, ni rutas, ni nombres.

**Enmienda 1, al medir los dos CBCT reales y antes de simular nada.** Las tolerancias no cambian;
cambia qué bordes se miden, porque la regla suponía dos cosas que en ellos no son verdad:

- **Casi no hay esmalte contra aire.** Son dos bocas cerradas, con los labios, las mejillas y la
  lengua contra los dientes: 3 bordes limpios en uno y 30 en el otro. Se miden los bordes de corona
  contra lo que tengan fuera, que casi siempre es tejido blando.
- **El esmalte no llega a 1800 en buena parte de la corona**, así que no se puede reconocer por el
  gris. Los bordes de corona se buscan ahora donde los pone el escaneo ya registrado, a 2 mm como
  mucho. En los simulados, donde los pone la verdad. El borde se centra en la imagen, así que un
  escaneo mal puesto no cambia la cifra.

**Enmienda 2, antes de abrir ningún paciente apartado.** Con los pacientes de diseño se vio que el
registro del producto deja las coronas a varios milímetros. La referencia de los dos casos reales se
había sacado con ese registro, así que no valía. Ahora el parecido se mide **solo en el CBCT**: los
bordes de corona son los que hay a 5 mm o menos del plano oclusal y pegados al esmalte, y el plano sale
del propio esmalte. Las tolerancias no cambian. Con la referencia nueva se volvió a ajustar el aparato y
se corrigieron cuatro cosas del simulador que venían del mismo error o de haber mirado mal los casos:

| | Antes | Ahora | En los dos casos reales |
|---|---|---|---|
| Inclinación del plano oclusal | 4 a 20 grados | −2 a 10 | 2 y 4 |
| Marco del escáner respecto a ese plano | nivelado | caído de 5 a 22 grados | 9 y 20 |
| Pacientes con metal | un tercio | la mitad, y en más piezas | los dos |
| Cortes que faltan en la serie con huecos | en tandas de 2 mm | dos de cada tres, al azar | al azar |

La enmienda favorece al registro en dos cosas: la cabeza va menos inclinada y el contorno a 1400 cae
menos hacia dentro del diente (−0,14 mm en vez de −0,28). El metal va en contra. Los tres pacientes
apartados que ya estaban fabricados con la versión anterior se descartaron sin medir nada en ellos.

Lo que dan los dos casos reales, lo que se admite y la mediana de los seis pacientes de diseño. Las
tolerancias son las mismas, pero lo admitido se movió al cambiar la referencia, y por eso van las dos.
Con las ocho dentro, el simulador queda congelado:

| Cifra | Reales, con la referencia mala | Se admitía | Reales | Se admite | Seis de diseño |
|---|---|---|---|---|---|
| Anchura del borde | 0,77 y 1,05 mm | 0,62–1,31 | 0,63 y 0,82 mm | 0,50–1,02 | 0,79 |
| Sitio del borde a 1100 | −0,17 y −0,08 mm | −0,27 a 0,02 | −0,12 y 0,01 mm | −0,22 a 0,11 | −0,03 |
| Sitio del borde a 1400 | −0,33 y −0,24 mm | −0,43 a −0,14 | −0,22 y −0,07 mm | −0,32 a 0,03 | −0,14 |
| Sitio del borde a 1900 | −0,47 y −0,23 mm | −0,57 a −0,13 | −0,29 y −0,22 mm | −0,39 a −0,12 | −0,32 |
| Ruido | 17 y 22 | 12–33 | 17 y 17 | 11–25 | 18 |
| Esmalte | 1422 y 1803 | 1222–2003 | 1561 y 2249 | 1361–2449 | 2042 |
| Dentina | 1275 y 1479 | 1075–1679 | 1330 y 1401 | 1130–1601 | 1284 |
| Hueso cortical | 994 y 1109 | 794–1309 | 983 y 1134 | 783–1334 | 1072 |

El signo menos dice que el contorno cae hacia dentro del diente: a 1400, el umbral con el que
registra el producto, el diente se dibuja entre 0,1 y 0,2 mm más estrecho de lo que es por cada lado.

## 4 · El aparato y el escáner

**CBCT** ([`scripts/cbct_simulado.py`](../../scripts/cbct_simulado.py)). No se desenfoca un volumen: se
hacen las radiografías y se reconstruyen, para que el borde del diente se mueva por lo mismo que en
un equipo. Haz cónico de 120 kV con todas sus energías, 480 radiografías en una vuelta, desenfoque del
foco y del detector, dispersión que queda tras corregirla, ruido, un vaivén lento del paciente (hasta
0,3 mm de desviación típica) y campo de 16 cm de diámetro, más pequeño que la cabeza. Reconstrucción
FDK a 0,3 mm. Los valores que no se saben del aparato están juntos en `APARATO`.

Proyecta y reconstruye RTK (Apache 2.0), que hace las dos cosas sin tarjeta gráfica, en un entorno que
`uv` crea aparte del proyecto. ASTRA (GPLv3) y TIGRE (BSD) solo hacen el haz cónico con CUDA, y
gVirtualXRay (BSD) necesita OpenGL.

*Comprobación de la geometría.* Con bolas de esmalte de centro conocido en un cilindro de agua, el
centro sale a menos de 0,01 mm de su sitio, y si el paciente se mueve 0,5 mm la imagen se mueve
0,5 mm. El vaivén del paciente sí desplaza la imagen entera, solo en horizontal: entre 0,07 y 0,18 mm
en los de diseño, y podría llegar a 0,3. Aquí cuenta como error del registro, aunque ningún registro lo
pueda ver.

**Escáner.** La superficie de las dos arcadas con ruido de 12 µm y una deformación suave a lo largo
del arco. Su tamaño se escala para dar el error publicado en bocas de verdad: 76,6 µm de media en las
distancias entre caninos y molares, con cinco escáneres en nueve personas
([Kwon et al. 2021](https://doi.org/10.4041/kjod.2021.51.2.95)). Con eso, el mejor movimiento rígido
posible deja una mediana de 0,03 a 0,22 mm y un máximo de 0,16 a 0,72, según el escaneo (los doce de
diseño): es lo mínimo que se le puede pedir a cualquier registro. El STL sale en el marco del escáner de
los dos casos reales, girado unos 100 grados respecto al CBCT.

## 5 · Qué se mide y qué lo decide

**Lo que se mide.** Cada escaneo pasa por la ingesta y la fusión de `caso_completo.py` sin tocarlas,
con las etiquetas que `segmentar_fdi.py` pone sobre el escaneo simulado, como en un caso real
([`scripts/registro_simulado.py`](../../scripts/registro_simulado.py)). El error de un vértice de corona
es la distancia entre dónde lo deja el registro y dónde está de verdad en el paciente. Qué vértices
son corona lo dice el clínico que etiquetó la arcada, no nuestro modelo. Cuatro condiciones: el
registro por defecto (`auto`) y el anatómico, con la serie completa y con huecos. **La respuesta es la
de `auto`**, que es lo que hace el producto; el anatómico va de comparación.

**Los huecos.** A la serie del caso clínico le falta más de la mitad de los cortes, y en las coronas
conserva uno de cada tres, sueltos. En los simulados solo se quitan ahí: en los 24 mm del centro queda uno
de cada tres seguidos, al azar, y cada paciente pierde los suyos. El hueco mayor es de 1,5 mm; en el
caso clínico, 1,95.

**Los pacientes.** Seis de diseño, para construir el simulador y buscar causas, y dos grupos apartados
de doce. El reparto lo hace una semilla (`reparto` en `paciente_simulado.py`), cada arcada se usa una
vez y ningún grupo ve a otro. Doce pacientes son 24 escaneos: 12 superiores y 12 inferiores.

**Los criterios**, fijados antes de abrir el primer grupo y para cada condición por separado:

| | Criterio | Se cumple si |
|---|---|---|
| **S1** | El registro es aceptable | el peor punto de corona queda a 1,5 mm o menos en **los 24** escaneos |
| **S2** | Lo que declara es honesto | lo declarado cubre el error mediano en 20 de 24 o más |
| **S3** | Avisa cuando falla | de los que fallan S1, al menos 9 de cada 10 salen con confianza por debajo de 0,7 |

- **1,5 mm** es el criterio A1 del [uso previsto](../spec/uos-uso-previsto-v0.1.md), en el peor punto y
  no en la mediana. Es el mismo que se fijó para el modelo con bolas.
- **S1.** Un escaneo sin pose cuenta como fallo, también si el programa se rompe con él. Un fallo de la
  máquina (sin disco, sin memoria) no: ese resultado se borra, se repite y se dice aquí. Uno que el
  registro veta cuenta por su error, como los demás. Con 24 de 24 la tasa de fallo real todavía podría
  llegar al 22 %: son doce pacientes, no 24 escaneos independientes.
- **S2.** Lo declarado es, con el ICP clásico, cuánto se mueven las coronas al cambiar la semilla; por
  cortes, al cambiar el umbral y el arranque; y con el anatómico, su incertidumbre por diente. Siempre la
  mediana. Quien no declara nada no cubre. Junto al criterio va la mediana de lo declarado, porque se
  puede cubrir cualquier error declarando mucho.
- **S3.** 0,7 es el umbral de confianza del producto. No es lo único que manda un caso a revisión: el
  producto la pide por cualquier motivo, y siempre hay alguno. Los que no dan pose van aparte. Si no
  falla ninguno, no hay nada que mirar y es «no evaluable», no «sí». Se dice también cuántos llegan a 0,7.
- **S4, sobre una predicción.** [`registro-sesgo-vertical.md`](registro-sesgo-vertical.md) dice que el
  registro por cortes deja las coronas superiores +0,64 mm hacia la raíz, entre +0,22 y +0,75. Lo
  predijo sabiendo dónde está el plano oclusal, así que en eso se pone a prueba igual: los 12 superiores
  con huecos, por cortes y con el plano verdadero. En lo demás no es igual: aquel maniquí tenía 4 cortes
  en la banda y un hueco de 1,95 mm, y aquí hay de 4 a 6 y un hueco de 1,5 como mucho. Se sostiene si su
  media cae en ese intervalo. Solo cuentan los que de verdad van por cortes, y hacen falta al menos 10;
  con menos es «no evaluable». Al lado, sin decidir nada, va el mismo número con el plano que busca el
  producto y cuánto se equivoca al buscarlo. **En los seis de diseño ya sale +0,90 mm de media (de +0,67
  a +1,51), fuera del intervalo**: un «no» en los apartados no sería una sorpresa.
- **Validez.** Nada de esto vale si las cifras de §3 se salen en los pacientes apartados. Se comprueba
  **antes** de medir, para no decidirlo con los errores a la vista.

Si se cumple cada uno lo dice el programa (`registro_simulado.py resume`), no una cuenta a mano. Se mide
desde una copia aparte en el commit congelado, y cada resultado guarda ese commit.

**Enmienda 3, antes de medir ningún apartado.** La motiva una revisión de otro agente, no de una
persona, que solo ha mirado los pacientes de diseño. Los límites no cambian. Cambia esto:

| | Antes | Ahora | Por qué |
|---|---|---|---|
| Cortes que quedan en la serie con huecos | un tercio, al azar en toda la serie | uno de cada tres en las coronas, y fuera de ellas todos | con lo de antes, `auto` iba por cortes en el 46 % de los sorteos; en el caso clínico sí va |
| Qué cortes pierde cada uno | los mismos en el paciente 3 de cada grupo | distintos en cada paciente | los grupos no eran independientes |
| S4 | `auto` con huecos | con el plano oclusal verdadero, y solo los que van por cortes | el producto se equivoca al buscar el plano (de +0,9 a +4,6 mm en los de diseño), y eso no estaba en la predicción |
| S3 sin fallos | «sí» | «no evaluable» | no hay nada que mirar |
| Parecido | después de medir | antes | ver «Validez» |

**Una sola ejecución por grupo**, desde un commit limpio, y el resultado se escribe salga como salga.
El segundo grupo solo se abre si hay que confirmar un arreglo, con estos mismos criterios.

## 6 · Lo que no se podrá afirmar

- **Que ese sea el error en una persona.** Aquí no hay dientes que se muevan entre el CBCT y el
  escaneo, artefactos que no se hayan simulado ni la variedad de equipos que hay. La corona del CBCT y
  la del escaneo salen además de la misma malla.
- **Con qué frecuencia da la vuelta el registro clásico.** Con la serie completa, los superiores de
  diseño salen girados en 53 de 54 pruebas, y el caso real en 7 de 20. El simulador es en eso más duro
  que el único caso real con la serie completa, y no se sabe por qué. A los escaneos superiores les falta
  el centro del paladar, pero añadirlo no lo cambia.
- **Nada sobre pacientes sin dientes, con ortodoncia o con implantes**: no los hay en la muestra. Las
  arcadas tienen 12 piezas o más de la 1 a la 7, y Poseidon3D se reunió buscando apiñamiento y dientes
  ausentes.
- **Validación clínica.** No lo es.

## 7 · Resultados

Una sola ejecución con los doce pacientes de `apartados-1`, desde el commit congelado, `afb21fe`. No hubo
excepciones ni escaneos sin pose. Se lanzó en dos tandas con el mismo código: primero `auto`, que es la
respuesta, y después el anatómico, que es de comparación y tarda mucho más. La segunda se paró varias veces
porque la máquina se quedaba sin memoria. Cada registro que quedó a medias se volvió a hacer entero, y los
ya acabados se conservaron. Al final se repitieron cuatro de esos, dos escaneos con las dos series, y dan
exactamente la misma pose, la misma confianza y lo mismo declarado.

**El simulador vale.** Se comprobó antes de medir: las ocho cifras del §3 caen dentro también en estos
doce.

| Cifra | Se admite | Doce apartados |
|---|---|---|
| Anchura del borde | 0,50–1,02 mm | 0,80 |
| Sitio del borde a 1100 | −0,22 a 0,11 mm | −0,01 |
| Sitio del borde a 1400 | −0,32 a 0,03 mm | −0,12 |
| Sitio del borde a 1900 | −0,39 a −0,12 mm | −0,31 |
| Ruido | 11–25 | 17 |
| Esmalte | 1361–2449 | 2096 |
| Dentina | 1130–1601 | 1287 |
| Hueso cortical | 783–1334 | 1085 |

**El registro del producto no deja las coronas en su sitio.** Ni con la serie completa ni con huecos:

| Registro y serie | Con qué método | Error mediano (mm) | Peor punto, mediana | Peor punto, peor caso | Hacia la raíz (+) |
|---|---|---|---|---|---|
| `auto`, completa | los 24, ICP clásico | 23,09 (2,05–32,48) | 52,44 | 67,59 | +3,04 |
| `auto`, con huecos | los 24, por cortes | 3,72 (0,25–20,41) | 5,89 | 23,54 | +1,23 |

- **Con la serie completa**, 18 de los 24 salen dados la vuelta: girados entre 128 y 180 grados. Los
  otros seis se quedan entre 2 y 7 mm de su sitio.
- **Con huecos** no se da la vuelta ninguno, porque ese camino arranca con los ejes de la boca. Pero la
  mitad se queda a más de 3,7 mm.

| | `auto`, completa | `auto`, con huecos |
|---|---|---|
| **S1** · El registro es aceptable | **no**: 0 de 24 dentro de 1,5 mm en toda la corona | **no**: 2 de 24 |
| **S2** · Lo que declara es honesto | **no**: cubre el error en 2 de 24; declara 2,69 mm de mediana | **no**: en 5 de 24; declara 1,51 mm |
| **S3** · Avisa cuando falla | sí: los 24 que fallan salen por debajo de 0,7 | sí: los 22 que fallan |

S3 se cumple, pero avisa de todo: de los 48 registros solo uno llega a 0,7. Un aviso que sale siempre no
le dice a nadie cuál mirar.

**El registro anatómico queda mucho más cerca, y tampoco llega.** Es de comparación: los mismos escaneos y
los mismos criterios.

| | `anatomico`, completa | `anatomico`, con huecos |
|---|---|---|
| Error mediano (mm) | 1,03 (0,29–9,25) | 0,97 (0,35–9,01) |
| Peor punto, mediana y peor caso | 1,57 y 11,72 | 1,49 y 11,39 |
| Hacia la raíz (+) | +0,47 | +0,53 |
| **S1** · El registro es aceptable | **no**: 12 de 24 | **no**: 12 de 24 |
| **S2** · Lo que declara es honesto | sí: 20 de 24; declara 1,18 mm de mediana | sí: 20 de 24; declara 1,20 mm |
| **S3** · Avisa cuando falla | **no**: 7 de los 12 que fallan | **no**: 7 de los 12 que fallan |

- No da la vuelta a ninguno.
- Dos escaneos, los mismos en las dos series, se van 8 o 9 mm, y de esos sí avisa.
- En los demás el aviso no separa los malos de los buenos. Con la serie completa sale en 5 de los 10 que
  fallan y en 6 de los 12 buenos; con huecos, en 5 de 10 y en 4 de 12. Los que fallan sin aviso se pasan
  por poco: su peor punto queda entre 1,5 y 2,8 mm.
- Esos demás se van casi todos hacia la raíz, 0,9 mm de media.
- Tarda unos 18 minutos por escaneo, de 4 a 58, en una máquina compartida.

En estos mismos 24 escaneos, el registro que se usa ahora dejó 0,11 mm con la serie completa y 0,12 con
huecos ([`registro-por-bordes.md`](registro-por-bordes.md) §3). Ahí no contaba como prueba, porque ya
estaban gastados.

**S4 no se sostiene.** Con el plano oclusal verdadero, los 12 superiores van por cortes y quedan de media
a **+1,01 mm** hacia la raíz. Se predijo entre +0,22 y +0,75. La predicción acertó el sentido y se quedó
corta. Con el plano que busca el producto quedan a +2,70 mm, porque al buscarlo se equivoca entre −3,7 y
+5,5 mm.

## 8 · Cómo se repite

Desde `afb21fe`, que todavía tiene el `auto` de antes:

```bash
scripts/fabrica_simulados.sh apartados-1   # o diseno; unos 7 minutos por paciente
D=data/processed/registro-simulado
uv run python scripts/parecido_cbct.py --reales SERIE_A SERIE_B --simulados $D/apartados-1/*/serie \
    --salida $D/parecido-1.json
uv run python scripts/registro_simulado.py mide $D/apartados-1/* --salida $D/medida-1 \
    --parecido $D/parecido-1.json
```

Todo es reanudable: si se corta, se vuelve a lanzar igual. Hace falta Poseidon3D en disco
([`scripts/fetch_poseidon3d.py`](../../scripts/fetch_poseidon3d.py)). Las mallas y los volúmenes no van
al repositorio; [`scripts/fabrica_simulados.sh`](../../scripts/fabrica_simulados.sh) los vuelve a hacer
iguales, con semilla fija.
