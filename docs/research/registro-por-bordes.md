# Registrar el escáner por el borde de cada diente

> **En una frase:** en pacientes simulados, este registro deja los dientes a décimas de milímetro de su
> sitio y no los pone nunca del revés. El de antes se iba varios milímetros. En una persona no se sabe cuánto
> se equivoca: [en cien](registro-en-personas.md) se ha mirado si las dos arcadas cuadran, y cumple dos de
> los cuatro criterios. En [otras 139](registro-en-personas-2.md), dos registros muy distintos ponen el escaneo en el mismo
> sitio, y cumple los cinco.
>
> **Estado (2026-12-31):** medido una vez en doce pacientes apartados, con los criterios fijados antes
> (§6). Cumple todos los que se podían evaluar, y `auto` pasa a usarlo: 0,14 mm de error mediano, y 0,76
> en el peor punto de los 24 escaneos. `auto` dejaba 12,4 mm con la serie completa y 2,3 con huecos.
> En el resto de la nota `auto` es el de antes. Su registro por cortes se quitó el 1 de enero de 2027 y está
> en el commit `0146eba08b5c95d280fb585d42d2269d148c507c`.
>
> **2027-01-02:** un CBCT que se acaba a media corona ya no lo engaña. Medido aparte, una vez, con cinco criterios, y
> los cumple ([§7](#7--si-el-cbct-se-acaba-a-media-corona)). Y dice si el paciente se movió a media toma: lo nota en los 24
> escaneos movidos, y no avisa en ninguno de los 24 quietos ([§8](#8--si-el-paciente-se-mueve-a-media-toma)). Y si entre las dos pruebas se han
> movido dientes, se apoya en los que siguen en su sitio y dice cuáles ([§9](#9--si-se-han-movido-dientes-entre-las-dos-pruebas)).
>
> **No es más exacto que otros.** En los mismos 24 escaneos, un ICP corriente bien hecho queda igual de cerca. Este
> no necesita que nadie le dé el arranque ni un umbral de gris ([la comparación](registro-comparado.md)).
>
> **Qué es esto y qué no.** Las cifras salen del simulador de
> [`registro-simulado.md`](registro-simulado.md): error exacto, con anatomía real e imágenes
> simuladas. No es el error en un paciente vivo ni ninguna validación clínica.

## 1 · Por qué fallaban los registros de antes

En el simulador, no es solo el arranque. A los doce escaneos de diseño se les dio la respuesta: el escaneo
puesto en su sitio exacto, y a registrar desde ahí. Los dos se van de él.

**El ICP clásico**, que era `auto` con la serie completa:

| | Error mediano en la corona (mm) | Peor punto |
|---|---|---|
| Tal cual | 25,6 (1,7–31,5) | 71 |
| Desde la pose correcta | 5,3 (2,6–7,3) | 11 |
| Desde la pose correcta y solo con la corona | 1,9 (0,8–4,6) | 8 |

Registra todo el escaneo, y la encía y el paladar no tienen pareja en el CBCT, que solo guarda tejido duro.
Cada uno de esos vértices tira de la arcada hacia el hueso o el diente más cercano. Tal cual, además, casi
siempre da la vuelta.

**El registro por cortes**, que era `auto` con huecos:

| | Error mediano en la corona (mm) | Peor punto |
|---|---|---|
| Tal cual | 4,2 (0,4–7,6) | 10 |
| Desde la pose correcta | 3,6 (0,4–6,2) | 10 |
| Y además con el plano oclusal verdadero | 0,9 (0,7–2,8) | 5 |
| Y además con la banda inclinada como la boca | 0,9 (0,5–2,7) | 4 |
| Y además con el contorno a 1000 en vez de a 1400 | 0,5 (0,1–2,7) | 4 |

**La causa principal es que coloca mal el plano oclusal**: en estos seis pacientes, entre 0,9 y 4,6 mm
fuera de sitio. De ahí sale la banda de cortes que usa, así que la arcada se va en altura. Que la banda sea
horizontal aunque la cabeza esté inclinada cuenta poco. El umbral fijo, que dibuja el contorno dentro del
diente, algo más. En cuatro de los seis inferiores, en cambio, con el plano verdadero queda peor (de 0,4–1,4 a
0,8–2,8 mm): ahí el fallo del plano tapaba otro.

**Los dos emparejan puntos.** Con pocos cortes, o con un contorno que no está donde debe, el error de cada
punto se vuelve un desplazamiento de toda la arcada.

## 2 · Cómo registra este

[`fusion_agents.bordes`](../../packages/fusion-agents/src/fusion_agents/bordes.py) usa una sola medida:
cuánto baja el gris al cruzar la superficie de la corona de dentro afuera, de media en toda ella. Donde
la corona está en su sitio, su superficie es el borde de los dientes y el gris cae de golpe.

1. **Prueba todas las poses.** Gira la arcada alrededor de la orientación que dan sus códigos FDI
   (hasta 30 grados de cabeceo y 10 de ladeo y de giro) y, para cada giro, puntúa de una vez todos los
   sitios del volumen. No arranca de ninguno y no hay semilla.
2. **Afina las ocho mejores**, mirando cada vez más de cerca. No hay ningún umbral. Este ajuste sí es
   local: si ninguna de las ocho anda cerca, no llega.
3. **Busca otro sitio** a menos de 8 mm del mejor, con el mismo giro. Si lo encuentra y es mejor, se queda
   con ese y repite.
4. **Gana la pose en que más baja.**

Solo usa la corona. Con una serie incompleta es lo mismo: al final solo cuenta lo que cae en un corte. Si el
CBCT se acaba a media corona, hay un paso más (§7).

**Cuándo no se fía de sí mismo.** Pone la confianza a cero, y el caso va a revisión, en estos casos:

- Otra pose a más de 2 mm encaja casi igual: los datos no dicen cuál es la buena.
- Menos de un 20 % de las coronas cae dentro del CBCT, porque está cortado (desde el 2 de enero de 2027).
- El CBCT se acaba a media corona y deja fuera más de un 60 % de las coronas (§7).
- La boca sale dos veces en el CBCT, porque el paciente se movió (§8).
- Uno de cada tres dientes no encaja donde lo pone el registro, o no encuentra su sitio a menos de 2 mm.
  Es lo que pasa casi siempre cuando el escaneo es de otra persona. **También pasa si a esa persona le han
  movido los dientes**, aunque el registro esté bien.

**Lo que declara.** Suelta cada diente y mira cuánto se movería él solo. A eso le suma 0,25 mm, que es
lo que en los pacientes de diseño se desplaza la boca entera sin que se pueda ver en la imagen: sobre
todo, lo que se mueve el paciente durante la toma. Casi todo lo que declara es esa constante: 0,25 de unos
0,27 mm. Sin ella cubriría el error en 7 de 22 registros buenos. Y cuando algo va mal se queda corta (§4).
Un diente que se iría a más de 1 mm sale con su número, y uno que el CBCT no tiene, también.

**Si las dos pruebas no miden lo mismo, lo dice** (desde el 2 de enero de 2027). Con el escaneo ya puesto, mira
con qué tamaño encajaría mejor. Si se aparta más de un 1 %, el aviso dice cuánto, y a qué distancia de su sitio
deja eso el último molar. No corrige nada ni cambia la pose: cuál de las dos está mal no se puede saber desde
aquí. Si los dientes no encajan solo por el tamaño, el veto también lo dice. El límite sale del simulador, donde
las dos miden lo mismo: de 120 medidas, la que más se aparta es un 0,8 %.

**Lo que supone.** Que hay etiquetas FDI del escáner y que la cabeza está más o menos derecha. Sin
etiquetas se usa el registro de siempre, y se dice.

## 3 · Lo que ya se ha visto

Nada de esto decide: son pacientes con los que se ha construido o que ya estaban gastados, y los dos casos
reales.

**Los simulados**, con el método y los criterios de esta nota. Los de diseño son 12 escaneos, y los
apartados ya gastados, los 24 con los que se midió `auto`:

| | Diseño, completa | Diseño, con huecos | Gastados, completa | Gastados, con huecos |
|---|---|---|---|---|
| Dentro de 1,5 mm en toda la corona | 12 | 12 | 24 | 24 |
| Error mediano en la corona (mm) | 0,15 (0,09–0,28) | 0,14 (0,08–0,29) | 0,11 (0,04–0,21) | 0,12 (0,07–0,21) |
| Peor punto de todos (mm) | 0,66 | 0,63 | 0,65 | 0,67 |
| Lo que declara, mediana (mm) | 0,27 | 0,28 | 0,27 | 0,28 |
| Lo que declara cubre el error mediano | 12 | 12 | 24 | 24 |
| Llegan a 0,7 de confianza | 12 | 11 | 24 | 24 |
| Buenos que veta | 0 | 0 | 0 | 0 |
| Escaneos de otra persona que veta | 12 | 12 | 24 | 24 |

Con un reparto de huecos peor, en el que solo queda un tercio de los cortes de toda la serie y faltan
hasta 4,8 mm seguidos junto a las coronas, los doce de diseño quedan también dentro: 0,16 mm
(0,07–0,32), y 0,68 el peor punto.

La primera versión emparejaba cada vértice con su borde, como un ICP. Con huecos grandes fallaba dos
de doce, una de ellas 4 mm hacia la raíz. De ahí salió buscar directamente dónde baja más el gris.

**Un caso real, el B**, solo cifras. No hay verdad con la que comparar, así que esto no dice el error:

| | La pose que se entregó | Esta |
|---|---|---|
| Lo que baja el gris al cruzar la corona, por mm | 78 | 748 |
| De la corona al esmalte (≥ 1800), mediana | 1,21 mm | 0,69 |
| De la corona al diente (≥ 1400), mediana | 0,78 mm | 0,46 |
| Dientes que no encajan | | 1 de 13 |

Entre las dos hay 3,0 mm. En el otro caso real, el A, el registro se veta a sí mismo con el escaneo que se
venía usando, y hace bien: ese escaneo
[no encaja en ese CBCT](dataset-noviembre.md#6--el-escaneo-de-arriba-no-era-el-de-ese-cbct).

## 4 · Dónde se rompe, y si avisa

**Los seis pacientes de diseño, estropeados de catorce maneras**, los doce escaneos cada vez. Repetido con el
método ya congelado para la medida:

| Qué se ha estropeado | Dentro de 1,5 mm | De los que fallan, avisa |
|---|---|---|
| Superficie con bultos de 0,1 mm, o de 0,3: el escaneo ya no es la misma malla que el CBCT | 12 · 12 | |
| Tres coronas un 10 % más grandes | 12 | |
| 3 mm de encía etiquetada como diente | 12 | |
| CBCT con 0,4 mm más de desenfoque, con ruido de 150 o con vóxel de 0,6 mm | 12 · 12 · 12 | |
| Solo media arcada etiquetada, o solo los seis de delante | 12 · 12 | |
| Solo tres dientes de atrás | 10 | 2 de 2 |
| Cabeza 50° hacia delante | 11 | 1 de 1 |
| Cabeza girada 40° | 1 | 11 de 11 |
| Derecha e izquierda cambiadas en las etiquetas | 0 | 12 de 12 |
| El CBCT no trae esa arcada | 0 | 12 de 12 |

Ninguno falla sin avisar. También avisa de alguno bueno: de 2 con media arcada, de 4 con tres dientes, de 3
con encía etiquetada y de 3 con bultos de 0,3 mm. Lo que declara sí se queda corto con pocos dientes: cubre
el error en 9 de 12 con media arcada y en 3 de 12 con tres dientes.

**Otro agente, que no ha visto los apartados, lo estropeó de unas cincuenta maneras más.** Casi siempre
acierta o avisa. Encontró dos agujeros en el aviso, que se han arreglado (enmienda de §5), y esto, que
**no nota**:

- **Un CBCT de 4 × 4 cm.** Uno de tres queda a 0,42 mm, con el peor punto a 1,53, y confianza 0,82.
- **Los códigos FDI corridos una pieza.** No cambian la pose, y el registro no dice nada.
- **Que lo que declara se queda corto.** No cubre el error en 3 de 3 con mucho metal, ni en 3 de 4 con la
  superficie 0,3 mm distinta.

Tampoco notaba un CBCT que se acaba a media corona, y se ha arreglado (§7), ni que el paciente se mueva a media toma: con
2 mm de salto, el error era de 0,11 mm en un escaneo y de 1,99 en otro, y los dos salían con confianza de 0,70 o más. Ahora lo
dice (§8).

Y al revés: **con ortodoncia vetaba aunque estuviera bien.** Con los seis dientes de delante movidos 1,5 mm vetaba 4
de 4, y la pose está a 0,14–0,38 mm de su sitio. Desde el §9 acepta más de la mitad. Con dientes de menos o coronas nuevas no veta.

## 5 · Qué lo decide

Doce pacientes apartados que nadie ha abierto (`apartados-2`, 24 escaneos), con la serie completa y con
huecos. Cada escaneo se registra con `auto`, tal como está hoy, y con `bordes`. **Una sola ejecución**,
desde un commit limpio, y el resultado se escribe salga como salga.

| | Criterio | Se cumple si, con la serie completa y también con huecos |
|---|---|---|
| **S1** | El registro es aceptable | el peor punto de corona queda a 1,5 mm o menos en los 24 |
| **S2** | Lo que declara es honesto | lo declarado cubre el error mediano en 20 de 24 o más |
| **S3** | Avisa cuando falla | de los que fallan S1, al menos 9 de cada 10 salen con confianza por debajo de 0,7 |
| **S5** | Gana a `auto` | su error mediano es menor en 20 de 24 o más, y no saca del límite ningún escaneo que `auto` dejara dentro |
| **S6** | No veta al bueno | de los que quedan dentro de 1,5 mm, veta 2 como mucho |
| **S7** | Avisa si el escaneo es de otro | con el escaneo y las etiquetas del paciente siguiente del grupo, veta 22 de 24 o más |

S1, S2 y S3 son los de [`registro-simulado.md`](registro-simulado.md) §5, con sus mismas reglas.

- **`auto` pasa a usar `bordes` si, en las dos series, se cumplen S2, S3, S5, S6 y S7 y además al menos 20
  de los 24 quedan dentro de 1,5 mm.** S1, con los 24, se dice aparte. Si no falla ninguno, S3 no tiene
  nada que mirar y no lo impide.
- **Si falla cualquiera de ellos, `auto` se queda como está** y `bordes` queda como opción.
- **S5 con la serie completa es casi gratis**: ahí `auto` se queda a unos 25 mm. Donde dice algo es con
  huecos.
- **En los casos reales solo se comprueba que no empeora lo que ya se mide**: la distancia mediana de la
  corona al esmalte del CBCT, con el mismo programa para las dos poses. Ya se ha visto (§3), así que no
  cuenta como prueba.
- **Validez.** Nada vale si el CBCT simulado de estos pacientes se sale de lo admitido en
  [`registro-simulado.md`](registro-simulado.md) §3. Se comprueba antes de medir.

Si se cumple cada uno, y si `auto` cambia, lo dice el programa (`registro_simulado.py resume`).

**Enmienda, antes de registrar ninguno de `apartados-2`.** La motiva la revisión de §4. Se había congelado
en `5ed7b1f`, y con aquello se ensayó en `apartados-1`. Ha cambiado esto:

| | Antes | Ahora | Por qué |
|---|---|---|---|
| Un diente que no encuentra su sitio a menos de 2 mm | dejaba de contar | cuenta como que no encaja | con los de delante movidos 3 mm no vetaba ninguno de 4 |
| Otro sitio que encaje igual | se buscaba entre las ocho candidatas | se va a buscar alrededor de la mejor | las ocho suelen ser giros del mismo sitio: con dos copias de la boca a 3 o 5 mm vetaba 5 de 9 |
| S6 y S7 | no estaban | son criterios | `auto` habría cambiado aunque `bordes` vetara a los 24 buenos |
| S1 para cambiar `auto` | no contaba | 20 de 24 | `auto` habría cambiado con la mitad por encima de 1,5 mm |

El precio del primer cambio: con tres dientes de menos en el CBCT y dos etiquetas falsas, vetaría a uno
bueno.

## 6 · Resultado

Una sola ejecución, desde `345ee76`, con los 24 escaneos de `apartados-2`. El CBCT simulado se miró
antes y vale: las ocho cifras de [`registro-simulado.md`](registro-simulado.md) §3 caen dentro también en
estos doce.

| Registro y serie | Error mediano (mm) | Peor punto, mediana | Peor punto, peor caso | Hacia la raíz (+) |
|---|---|---|---|---|
| `auto`, completa | 12,39 (0,70–31,38) | 24,83 | 73,00 | +1,46 |
| `auto`, con huecos | 2,33 (0,78–15,84) | 5,08 | 19,75 | +1,25 |
| `bordes`, completa | **0,14** (0,06–0,27) | 0,32 | 0,68 | −0,03 |
| `bordes`, con huecos | **0,14** (0,06–0,30) | 0,33 | 0,76 | −0,04 |

| Criterio, para `bordes` | Serie completa | Con huecos |
|---|---|---|
| **S1** · Es aceptable | sí: 24 de 24 dentro de 1,5 mm | sí: 24 de 24 |
| **S2** · Lo que declara es honesto | sí: cubre el error en 24 de 24; declara 0,27 mm de mediana | sí: en 23 de 24; declara 0,28 mm |
| **S3** · Avisa cuando falla | no evaluable: no falla ninguno | no evaluable: no falla ninguno |
| **S5** · Gana a `auto` | sí: más cerca en 24 de 24, y no pierde ninguno | sí: lo mismo |
| **S6** · No veta al bueno | sí: veta 0 de 24 | sí: 0 de 24 |
| **S7** · Avisa si el escaneo es de otro | sí: veta 24 de 24 | sí: 24 de 24 |

**`auto` pasa a usar `bordes`.**

- **El escaneo ya trae 0,09 mm de deformación propia, de mediana.** El mejor registro no bajaría mucho de ahí.
- **La confianza ahora distingue.** Los 24 buenos llegan a 0,7 en las dos series, y los de otra persona
  salen con cero. Con `auto` no llega ninguno. Aun así el caso sigue pidiendo revisión: el gate lleva
  siempre lo que el registro declara.
- **Con uno o dos cortes en las coronas no hay registro.** Ninguna pose llega al mínimo de vértices, y se
  usa el de siempre diciendo por qué. Lo encontró la revisión, después de medir: antes se perdía el caso.
- **S3 no se ha podido probar.** Sin fallos no hay aviso que juzgar. Que avisa cuando falla solo se ha
  visto estropeando los pacientes de diseño (§4).
- **`auto` cambia mucho de un grupo a otro.** Con la serie completa pone del revés a 12 de estos 24
  escaneos y deja los demás entre 0,7 y 6 mm. En los doce pacientes anteriores fueron 18 de 24.

Las cuentas se han rehecho aparte, desde la verdad y la pose guardadas, y salen iguales.

**Arreglado después: el tamaño del vóxel.** El programa lo redondeaba a la centésima. Uno de 0,249 mm pasaba por
0,25, y la imagen quedaba corrida hasta medio vóxel. Con 0,3 mm, el de estos simulados, no cambia ninguna pose, así
que las cifras de esta nota siguen valiendo. Con otros tamaños sí. Los 24 escaneos de `apartados-1`, que ya estaban
gastados, a otro tamaño:

| Vóxel (mm) | Error mediano antes (mm) | Ahora |
|---|---|---|
| 0,300 | 0,116 | 0,116 |
| 0,292 | 0,122 | 0,112 |
| 0,249 | 0,120 | 0,097 |

Se encogen a la vez la boca y el CBCT, así que una fila no se compara con otra. En personas no se sabe el error,
pero [cada diente encaja mejor](registro-en-personas.md#8--mirado-después).

## 7 · Si el CBCT se acaba a media corona

Pasa, por ejemplo, con un CBCT de un solo maxilar y el escaneo del otro: trae parte de las coronas, y el resto queda
más allá del último corte. Se vio el 2 de enero de 2027: la pose se iba, a veces varios milímetros, y en parte de los
casos salía con confianza de sobra.

**Por qué.** El registro mide cuánto baja el gris, de media en los puntos que caen dentro del CBCT. Qué puntos son esos
depende de la pose, así que la media también sube empujando fuera los que peor se ven. No era, como pareció al
principio, que donde se acaba la imagen se viera un borde falso: quitándolo no cambiaba nada. Contar siempre los mismos
puntos tampoco servía: con bocas de verdad quedaba peor.

**Qué hace ahora.** Si queda fuera más de un 10 % de las coronas, al final cada punto tira hacia su propio borde, se
marque mucho o poco, y el que lo tiene lejos cuenta menos. Nadie gana nada porque otro salga. En ese caso no mira el
tamaño, porque con media corona no se ve, y el aviso dice cuánta falta. Si falta más de un 60 %, con lo que queda no se
sabe a qué altura van, y se veta. Con menos de un 10 % no cambia nada.

**Lo que se vio al hacerlo.** No decide. Los doce escaneos de diseño sirvieron para elegir el método, y los 24 de
`apartados-1`, para comprobarlo:

| Queda fuera | Serie | Escaneos | Antes: pasan de 1,5 mm | y se fía | Ahora: pasan de 1,5 mm | y se fía |
|---|---|---|---|---|---|---|
| Una quinta parte | completa | 12 | 0 | 0 | 0 | 0 |
| La mitad | completa | 36 | 3 | 1 | 1 | 0 |
| La mitad | con huecos | 36 | 9 | 2 | 8 | 1 |
| Siete de cada diez | completa | 36 | 17 | 5 | 7 | 0 |

«Pasan de 1,5 mm» es que algún punto de la corona queda más lejos que eso, o que no hay pose. «Se fía», que sale con
confianza de 0,7 o más. Cuando además faltan cortes sueltos, la altura casi no se ve, y ahí se gana poco. En las 112
personas abiertas hasta ahora ([la nota](registro-en-personas.md)) solo hay dos con las coronas cortadas, y a las dos las
veta antes y después.

**Qué lo decide**, y se fija antes de medir. Los 24 escaneos de `apartados-2`, que no se han usado para hacer este
arreglo, con el CBCT cortado de esas tres maneras, con la serie completa y con huecos. Cada uno se registra con el
programa de ahora y con el de antes. Una sola ejecución, desde el commit que trae estos criterios.

| | Criterio | Se cumple si |
|---|---|---|
| **K1** | Con poco corte, como si nada | con una quinta parte fuera y la serie completa, los 24 quedan dentro de 1,5 mm en toda la corona |
| **K2** | Gana al de antes | juntando los tres cortes y las dos series, quedan dentro al menos tantos como antes, y se fía de menos de los que no |
| **K3** | Avisa si el escaneo es de otro | con el escaneo del paciente siguiente, ninguno llega a 0,7, en los tres cortes y las dos series |
| **K4** | Con la mitad fuera, acierta | con la serie completa, 22 de 24 o más quedan dentro de 1,5 mm, y de esos veta 2 como mucho |
| **K5** | Avisa cuando falla | de todos los que no quedan dentro, al menos 9 de cada 10 salen con confianza por debajo de 0,7 |

**El arreglo entra si se cumplen K1, K2 y K3**: no estropea nada y mejora lo que había. K4 y K5 dicen hasta dónde llega,
y se escriben salgan como salgan. Un escaneo sin pose cuenta como que no queda dentro, y como que avisa.

**Resultado (2 de enero de 2027): se cumplen los cinco, y el arreglo entra.** Una ejecución, desde el commit `adb1784`. De
cada fila, 24 escaneos:

| Queda fuera | Serie | Dentro de 1,5 mm: antes → ahora | Malos de los que se fía | Buenos que veta |
|---|---|---:|---:|---:|
| Una quinta parte | completa | 24 → 24 | 0 → 0 | 0 → 0 |
| Una quinta parte | con huecos | 24 → 24 | 0 → 0 | 0 → 0 |
| La mitad | completa | 24 → 24 | 0 → 0 | 1 → 0 |
| La mitad | con huecos | 18 → 22 | 3 → 1 | 1 → 4 |
| Siete de cada diez | completa | 13 → 18 | 4 → 0 | 5 → 13 |
| Siete de cada diez | con huecos | 8 → 15 | 2 → 0 | 4 → 13 |

| | Qué ha salido | ¿Se cumple? |
|---|---|---|
| **K1** | 24 de 24, con el peor punto a 0,93 mm | Sí |
| **K2** | quedan dentro 127 de 144, y antes 111. Se fía de 1 de los malos, y antes de 9 | Sí |
| **K3** | con el escaneo de otro, 0 de 144 llegan a 0,7 | Sí |
| **K4** | 24 de 24, y no veta ninguno. Error mediano, 0,16 mm | Sí |
| **K5** | de los 17 que no quedan dentro, avisa en 16. Antes, en 24 de 33 | Sí |

- **El único malo del que se fía** tiene media corona fuera y le faltan cortes: su peor punto queda a 1,53 mm, con una confianza de
  0,73.
- **El precio es vetar más.** Con siete de cada diez fuera rechaza 26 de los 33 que quedaban en su sitio. Con tan poca corona no hay
  manera de saber cuáles son.
- **Visto después en una persona.** En el CBCT de la 088, que casi no trae dientes, ahora acepta con 0,56 uno de los dos escaneos de
  otra persona que se probaron. Antes lo vetaba. Sigue pidiendo que alguien lo mire, porque no llega a 0,7.

## 8 · Si el paciente se mueve a media toma

El equipo tarda unos segundos en dar la vuelta. Si la cabeza se desplaza a la mitad, en el CBCT cada diente sale dos veces,
una al lado de la otra. El registro se quedaba con una de las dos copias, o entre las dos, y no lo decía.

**Cómo se nota.** En un CBCT bueno, con el escaneo apartado 1,5 mm de su sitio el borde encaja un tercio de lo que
encajaba. En uno movido encaja más de la mitad, porque al lado está la otra copia. Por eso, al acabar, mira los sitios de
alrededor, a entre 1,5 y 3,9 mm, y se queda con el mejor:

- Si ahí encaja tres cuartas partes o más de lo que en su sitio, **veta**: no se sabe cuál de las dos copias vale.
- Si encaja un 42 % o más, **avisa** de que el paciente pudo moverse, dice que hay que mirar si los dientes salen con el
  contorno doble, y declara como error esa distancia.
- Si a más de una décima parte de las coronas le faltan cortes, solo veta, porque al subir o bajar el escaneo encaja casi igual
  aunque nadie se mueva. Y con las coronas a medias (§7) no lo mira.

**Lo que se vio al hacerlo.** No decide. «Movidos» son los seis pacientes de diseño con la cabeza desplazada de golpe, a
media vuelta y hacia un lado cualquiera. «Quietos», los mismos sin moverse y los doce de `apartados-1`:

| | Serie | Escaneos | Encaja al lado, de mediana | Veta | Avisa |
|---|---|---|---|---|---|
| Quietos | completa | 36 | 31 % (20–44) | 0 | 1 |
| Quietos | con huecos | 36 | 38 % (26–60) | 0 | — |
| Movidos 2 mm | completa | 12 | 84 % (58–97) | 9 | 3 |
| Movidos 2 mm | con huecos | 12 | 88 % (58–97) | 10 | — |

- **Un salto de 1 mm no lo nota.** En los cuatro escaneos que se probaron, la pose quedaba a 0,8 mm como mucho de las dos copias.
- **Los de 3 mm los veta todos**, los cuatro que se probaron.
- **En personas también señala a alguien.** En las 112 [abiertas](registro-en-personas-2.md) avisa en tres escaneos, de la 024, la 249 y
  la 004. De la 024 y la 249 son tres de los cuatro escaneos en los que menos cuadran los dos registros de esa nota. No se sabe
  si se movieron: nadie lo apuntó.
- **También salta si se han movido dientes**, como en una ortodoncia. Con los seis de delante echados 3 mm hacia atrás, o los de
  detrás abiertos 1,5 mm, el escaneo encaja de verdad en dos sitios, en cada uno con unos dientes: salta en los 22 escaneos de
  diseño que se probaron. Por eso el aviso nombra las dos cosas. Desde el §9 las distingue si al menos la mitad sigue en su sitio.

**Qué lo decide**, y se fija antes de medir. Los doce pacientes de `apartados-2` con un salto de 2 mm, 24 escaneos que no se han
usado para hacer esto, y los mismos doce sin moverse. Una sola ejecución, desde el commit que trae estos criterios.

| | Criterio | Se cumple si, con la serie completa |
|---|---|---|
| **M1** | Lo nota | de los 24 movidos, en 22 o más veta o avisa |
| **M2** | No molesta a los quietos | de los 24 quietos no veta ninguno, y avisa en 2 como mucho |
| **M3** | Lo que declara es honesto | en los movidos que no veta, lo declarado cubre el error mediano con las dos copias |

**El aviso entra si se cumplen M1 y M2.** Con huecos se cuenta lo mismo y no decide.

**Resultado: se cumplen los tres, y el aviso entra.** Una sola vez, desde `d3fd51b`:

| | Qué ha salido | ¿Se cumple? |
|---|---|---|
| **M1** | lo nota en los 24: veta 23 y avisa en el otro | Sí |
| **M2** | de los 24 quietos no veta ninguno, ni avisa en ninguno | Sí |
| **M3** | solo uno no se veta. Declara 1,5 mm, y queda a 0,7 de una copia y a 1,3 de la otra | Sí |

| | Serie | Encaja al lado, de mediana | Veta | Avisa |
|---|---|---|---|---|
| Quietos | completa | 26 % (20–37) | 0 | 0 |
| Quietos | con huecos | 34 % (23–50) | 0 | 0 |
| Movidos 2 mm | completa | 90 % (70–97) | 23 | 1 |
| Movidos 2 mm | con huecos | 90 % (71–98) | 22 | 1 |

- **En 8 de los 24 se había quedado con la segunda copia**, a 2 mm de donde la boca empezó la toma. Seis de los 24 ya los vetaba la
  comprobación de antes, que solo mira a más de 2 mm.
- **Con huecos se le escapa uno**, que queda a 0,6 mm de una copia y a 1,8 de la otra. Pide que alguien lo mire, porque su confianza es
  0,64, pero no dice por qué.
- Los 48 escaneos de otra persona que se probaron con estos CBCT, todos vetados.

## 9 · Si se han movido dientes entre las dos pruebas

Con una ortodoncia entre el CBCT y el escaneo, unos dientes están en el mismo sitio y otros no. La pose quedaba bien, porque
mandan los que no se han movido, pero el registro se vetaba: con seis de catorce fuera de sitio parecía el escaneo de otra
persona. Y si todos se habían ido hacia el mismo lado parecía que el paciente se hubiera movido (§8).

**Qué hace ahora.** Cuando va a vetar por eso, mira cuáles encajan de verdad: los que por su cuenta no se irían a más de 0,5 mm.
Si son la mitad o más, se apoya solo en ellos:

- Vuelve a ajustar la pose con esos, hasta que no entra ni sale ninguno.
- Comprueba que esos no encajan también en otro sitio. Si el paciente se movió a media toma, cada diente encaja en los dos sitios;
  con una ortodoncia, cada uno encaja solo en uno.
- Dice en cuáles se apoya, y que los demás se han movido respecto a ellos. Sobre esos no se puede planificar juntando las dos
  pruebas.

Si no llegan a la mitad, o si encajan en otro sitio, veta como antes. Cuáles se han movido **en el hueso** no lo puede saber: solo
ve que unos se han movido respecto a otros.

Con el escaneo de otra persona nunca llegan a la mitad. En las 223 parejas que se han probado en el
[conjunto público](registro-en-personas.md), encajan como mucho 6 de 14.

**En los doce escaneos de diseño**, con la serie completa. Antes vetaba los doce de alinear, los doce de retraer y diez de ensanchar:

| Qué se ha movido | Los acepta | Error, mediana | El peor punto | De los dientes en que se apoya, movidos |
|---|---:|---:|---:|---:|
| nada | 12 de 12 | 0,15 mm | 0,66 mm | |
| los seis de delante, 1,5 mm cada uno hacia un lado | 9 | 0,16 mm | 0,64 mm | 1 de 74 |
| los seis, 3 mm hacia atrás | 8 | 0,18 mm | 0,64 mm | 0 de 65 |
| los de detrás, 1,5 mm hacia fuera | 2 | 0,30 mm | 0,75 mm | 1 de 8 |

Con los de detrás sigue vetando casi siempre: se mueven entre seis y nueve, y los que quedan no llegan a la mitad. Los 20 escaneos de
un paciente movido salen como antes, y en ninguno se apoya en unos pocos. De los 60 con el escaneo de otra persona los veta todos.

**Qué lo decide**, y se fija antes de medir. Los doce pacientes de `apartados-2`, 24 escaneos, con la serie completa, a los que se
les mueven dientes de tres maneras. «Alinear»: los seis de delante, 1,5 mm cada uno hacia un lado. «Retraer»: los seis, 3 mm hacia
atrás. «Ensanchar»: los de detrás, 1,5 mm hacia fuera. Y los mismos sin tocar, con el escaneo de otra persona y con el paciente
movido (§8), para ver que nada de eso se cuela. Una sola ejecución, desde el commit que trae estos criterios.

| | Criterio | Se cumple si |
|---|---|---|
| **O1** | Sirve | de los 48 de alinear y retraer, no veta la mitad o más |
| **O2** | Acierta | en todos los que no veta de las tres maneras, la corona entera de los dientes que no se han movido queda a menos de 1,5 mm de su sitio |
| **O3** | Dice bien en cuáles se apoya | de esos dientes, como mucho 1 de cada 20 se había movido |
| **O4** | No abre la puerta | sigue vetando los 48 escaneos de otra persona, y vetando o avisando en los 24 de un paciente movido. Con los 48 sin tocar da la misma pose que antes, bit a bit |

**Entra si se cumplen O2, O3 y O4.** O1 dice si ha valido la pena.

**Resultado: se cumplen los cuatro, y entra.** Una sola vez, desde `7ec947b7`:

| | Qué ha salido | ¿Se cumple? |
|---|---|---|
| **O1** | acepta 28 de los 48: 14 de alinear y 14 de retraer | Sí |
| **O2** | en los 33 que acepta de las tres maneras; el peor punto queda a 0,87 mm | Sí |
| **O3** | 7 de 257 se habían movido, 1 de cada 37 | Sí, pero con «ensanchar» falla |
| **O4** | veta los 48 de otra persona; de los 24 de un paciente movido veta 23 y avisa en el otro; los 48 sin tocar salen idénticos | Sí |

| Qué se ha movido | Los acepta | Error, mediana | El peor punto | De los dientes en que se apoya, movidos |
|---|---:|---:|---:|---:|
| los seis de delante, 1,5 mm cada uno hacia un lado | 14 de 24 | 0,13 mm | 0,54 mm | 1 de 121 |
| los seis, 3 mm hacia atrás | 14 de 24 | 0,14 mm | 0,58 mm | 1 de 120 |
| los de detrás, 1,5 mm hacia fuera | 5 de 24 | 0,31 mm | 0,87 mm | 5 de 16 |

- **Con los de detrás abiertos no acierta en cuáles.** El criterio junta las tres maneras, y por separado esta no lo cumpliría. Solo se
  apoya en unos pocos en dos escaneos, y 5 de esos 16 dientes se habían movido. La pose queda bien, a 0,76 mm en el peor punto, y
  la confianza es de 0,73 y 0,76: no llama la atención. Los otros tres que acepta quedan por debajo de 0,7.
- **Sigue vetando 20 de los 48** de alinear y retraer.

## 10 · Lo que no se puede afirmar

Lo mismo que en [`registro-simulado.md`](registro-simulado.md) §6. Y además:

- **Que avise siempre que el escaneo sea de otra persona.** Se ha probado con otras arcadas de los mismos
  grupos, y no con dos bocas parecidas ni con la misma persona años después.
- **Que un veto quiera decir que el escaneo es de otra persona.** También veta con muchos dientes movidos.
- **Que los dientes en que se apoya sean los que no se han movido en el hueso.** Solo se ve que encajan juntos (§9).
- **Que lo declarado cubra el error en una persona.** Casi todo lo que declara es una constante sacada del
  simulador.

## 11 · Cómo se repite

La medida del §6, desde `345ee76`, que todavía tiene el `auto` de antes:

```bash
scripts/fabrica_simulados.sh apartados-2
D=data/processed/registro-simulado
uv run python scripts/parecido_cbct.py --reales SERIE_A SERIE_B --simulados $D/apartados-2/*/serie \
    --salida $D/parecido-2.json
uv run python scripts/registro_simulado.py mide $D/apartados-2/* --salida $D/medida-2 \
    --registros auto bordes --parecido $D/parecido-2.json
```

La del §7, con los mismos pacientes, desde el commit que dice ahí:

```bash
for corte in 0.2 0.5 0.7; do
  uv run python scripts/registro_simulado.py mide $D/apartados-2/* --salida $D/cortado-$corte \
      --corte $corte --registros auto antes --parecido $D/parecido-2.json
done
```

Y la del §8, también desde el suyo:

```bash
SALTO=2 scripts/fabrica_simulados.sh apartados-2
for grupo in apartados-2 apartados-2-movidos; do
  uv run python scripts/registro_simulado.py mide $D/$grupo/* --salida $D/$grupo-se-movio
done
```

La del §9, que además repite las dos de arriba:

```bash
for como in alinear retraer ensanchar; do
  uv run python scripts/registro_simulado.py mide $D/apartados-2/* --salida $D/ortodoncia-$como --ortodoncia $como
done
for grupo in apartados-2 apartados-2-movidos; do
  uv run python scripts/registro_simulado.py mide $D/$grupo/* --salida $D/ortodoncia-$grupo
done
```
