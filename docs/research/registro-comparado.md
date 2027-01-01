# ¿Bastaba con un registro de los que ya había?

> **En una frase:** para acertar bastaba, si alguien les da lo que piden. Un ICP corriente bien hecho deja los
> dientes tan cerca como el nuestro (0,14 mm). El publicado queda más cerca si le dan los dientes del CBCT
> perfectos (0,04), e igual si los marca una red y se le quita el último paso (0,15). Lo que aporta el nuestro es
> no necesitar esos dientes ni un umbral de gris.
>
> **Estado (2027-01-01):** medido una vez, desde `27b22a4`, con los criterios fijados antes (§5).
>
> **Qué es esto y qué no.** Las cifras salen del simulador de [`registro-simulado.md`](registro-simulado.md):
> error exacto, con anatomía real e imágenes simuladas. No es el error en un paciente vivo ni ninguna
> validación clínica.

## 1 · La pregunta

[Nuestro registro](registro-por-bordes.md) deja las coronas a 0,14 mm de su sitio en 24 escaneos
simulados. Solo se había comparado con los que teníamos antes, y fallaban. Falta saber si bastaba con otro: uno
que ya está publicado, o un ICP corriente bien hecho.

## 2 · Con qué se compara

**El publicado** es el de Kim et al.,
[*Best of Both Modalities*](https://papers.miccai.org/miccai-2024/095-Paper2796.html) (MICCAI 2024). Une la
corona del escaneo con la raíz del CBCT, y para eso los registra en tres pasos:

1. Casa el centro de cada diente en las dos pruebas.
2. **Etapa gruesa:** ajusta todas las coronas a la vez, acercando cada punto al plano de la superficie que
   tiene enfrente (un ICP de punto a plano). Cada diente solo busca pareja en el suyo.
3. **Etapa fina:** repite el ajuste por grupos de tres dientes vecinos, de un extremo al otro, para corregir
   lo que se dobla el escaneo. Cada diente acaba con su propia pose.

**El ICP corriente** arranca de los mismos centros y ajusta todas las coronas a la vez, también de punto a
plano, contra el contorno que da un umbral de gris en la imagen.

| Qué necesita cada uno | El nuestro | El publicado | ICP corriente |
|---|---|---|---|
| El número de cada diente en el escaneo | sí | sí | sí |
| Los dientes del CBCT separados y con su número | no | sí | sí, para arrancar |
| Un umbral de gris | no | no | sí |
| Avisa si no se fía de sí mismo | sí | no | no |

## 3 · Para que no se les haga perder

Está en [`scripts/registro_comparado.py`](../../scripts/registro_comparado.py). Los autores no han publicado su
código, así que se ha escrito leyendo el artículo, su suplemento y su respuesta a los revisores. Lo que
cuentan se ha seguido. Lo que no cuentan se ha decidido a su favor, probando en los pacientes de diseño:

| No lo dicen | Se ha decidido | Por qué |
|---|---|---|
| Qué parejas de puntos valen | las que miran hacia el mismo lado (60 grados como mucho) y, de esas, las más cercanas | sin eso, 8 de los 12 escaneos de diseño se quedan lejos, aunque los dientes del CBCT sean perfectos |
| Si los centros son del diente entero, con raíz | sí, como en su figura | tras ese paso, las dos superficies nos quedan a 1,04 mm; a ellos, a 1,15 |
| Qué pasa si un diente lleva distinto número en cada prueba | no pasa: coinciden siempre | un número cambiado tira de toda la arcada |
| Cuándo avisar | si, de cada 10 dientes, no quedan 4 a menos de 0,4 mm de su superficie | es un añadido nuestro, el mismo para los dos |

**De dónde salen los dientes del CBCT.** El publicado los da por separados y numerados; los suyos los
marcaron dos expertos. Aquí hay dos versiones:

- **Exacta.** Los dientes con los que el simulador fabricó al paciente, con su raíz. Es lo mejor que podría
  haber, y no lo tendrá nadie: no sale de la imagen, es la solución.
- **De una red.** Qué es diente lo dice un modelo que mira el CBCT (`cbct-diente/modelo_p025.pt`, el del
  proyecto). De qué diente es cada trozo, la verdad. Separar y numerar los dientes también tiene sus errores, y
  aquí se los damos hechos.

**Una segmentación publicada queda entre las dos.** Nuestra red coincide con la verdad en 0,88–0,93 (Dice: 1 es
idéntica) y [la de otro trabajo](https://arxiv.org/abs/2112.01784), en 0,95. Y a Kim et al., tras la etapa gruesa,
les quedan 0,25 mm de media entre las dos superficies; aquí, 0,14 con la exacta y 0,72 con la red. Así que, con
una buena segmentación, lo esperable del publicado es algo entre sus dos cifras.

**Al ICP corriente** se le dan los centros de la segunda versión, contando solo la corona de cada diente, y el
umbral que mejor le fue en los de diseño. En un CBCT de verdad no hay con qué elegir ese umbral.

**Los tres se han ajustado con los mismos pacientes**, los seis de diseño (12 escaneos). El nuestro se ensayó
además en otros doce pacientes antes de su medida, y de ahí no salió ningún cambio.

## 4 · Lo que se ha visto ya

Nada de esto decide: son los 12 escaneos con los que se han ajustado los tres.

| | Serie completa: error mediano (mm) | Peor punto de todos | Con huecos: error mediano | Peor punto de todos |
|---|---|---|---|---|
| El nuestro | 0,15 (0,10–0,28) | 0,66 | 0,13 (0,07–0,29) | 0,63 |
| Publicado, segmentación exacta | 0,04 (0,02–0,10) | 0,81 | 0,05 (0,03–0,14) | 0,77 |
| … sin la etapa fina | 0,06 (0,03–0,15) | 0,96 | 0,07 (0,03–0,16) | 0,91 |
| Publicado sin la etapa fina, segmentación de la red | 0,17 (0,08–0,24) | 0,79 | 0,18 (0,10–0,24) | 0,86 |
| … con la etapa fina | 0,20 (0,15–0,28) | 0,97 | 0,24 (0,17–0,31) | 1,15 |
| ICP corriente | 0,14 (0,09–0,27) | 0,80 | 0,15 (0,10–0,28) | 0,72 |

Todos dejan los 12 dentro de 1,5 mm, ninguno sale del revés y nadie avisa de uno bueno. Con el escaneo de otra
persona avisan siempre, menos el publicado con los dientes exactos, que con la serie completa deja pasar 1 de 12.

**Por qué sale así**, en esos mismos 12:

- **Con los dientes perfectos, el publicado sabe algo que la imagen no enseña.** Mientras gira el aparato el
  paciente se mueve un poco, y toda la imagen sale desplazada entre 0,07 y 0,18 mm. Los dientes exactos no: están
  en su sitio de verdad. Midiendo contra donde la imagen enseña los dientes, los tres que solo la miran a ella
  empatan con la serie completa: 0,11 mm el nuestro, 0,11 el publicado con la red y 0,10 el ICP.
- **La etapa fina ayuda con los dientes exactos y estorba con los de la red.** Ajustar de tres en tres corrige lo
  que se dobla el escaneo, pero con tan poca superficie también pesan más los fallos de la segmentación.
- **La raíz tira del arranque.** El centro de un diente entero está más hacia la raíz que el de su corona, y al
  casarlos el escaneo empieza unos 6 mm desplazado. El publicado sale de ahí siempre, porque cada diente solo
  busca pareja en el suyo. El ICP corriente, solo 6 o 7 veces de 12, y 3 o 5 con huecos. Por eso se le dan los
  centros de las coronas.
- **El umbral del ICP cambia el error, pero no lo estropea.** Con 1000 y la serie completa quedan 0,14 mm; con 800
  o 1200, 0,17 y 0,16; con 600 o 1600, 0,24 y 0,28. Siempre con los 12 dentro de 1,5 mm.

## 5 · Qué se mide y cómo se leerá

Los 24 escaneos de `apartados-2`, con la serie completa y con huecos. Son los mismos con los que se decidió el
nuestro, y ninguno de los otros dos los ha visto. El error es el de siempre, con el mismo código: la distancia
entre dónde deja el registro cada vértice de la corona y dónde está de verdad. En la etapa fina del publicado,
cada vértice va con la pose de su diente. El nuestro se vuelve a pasar, porque desde entonces ha cambiado el
recorte del CBCT, aunque no el registro.

**Se juzgan tres comparaciones**, cada una en las dos series:

| | Contra el nuestro | Por qué esa |
|---|---|---|
| **C1** | El publicado entero, con la segmentación exacta | es lo mejor que puede dar |
| **C2** | El publicado sin la etapa fina, con la de la red | con esa red, en los de diseño la etapa fina lo empeora |
| **C3** | El ICP corriente | es lo que se puede hacer con cualquier programa de mallas |

- **Gana** el que queda más cerca en 20 de los 24 escaneos o más (el error mediano de cada uno), sin sacar de
  1,5 mm ninguno que el otro deje dentro. Es el criterio S5 con el que se decidió el nuestro. Si no gana
  ninguno, **empatan**.
- **Si la diferencia mediana no llega a 0,05 mm, en la práctica da igual**, gane quien gane. Es menos de lo que
  se equivoca un escáner al medir de un canino a una muela
  ([0,08 mm](registro-simulado.md#4--el-aparato-y-el-escáner)).
- **Si la serie completa y la de huecos no dicen lo mismo**, se dicen las dos.
- Al lado, sin que decidan nada: el publicado con la red y la etapa fina, el ICP con los centros de la
  segmentación exacta, cuántos salen del revés, a cuántos de los suyos avisa cada uno sin motivo y a cuántos de
  otra persona avisa.

**Lo que se dirá:**

| Si… | Se dirá |
|---|---|
| gana o empata el publicado en C1 | Con los dientes del CBCT perfectos, el publicado es mejor que el nuestro, o igual, y cuánto. |
| gana o empata el publicado en C2 | Con una segmentación como las que hay, el publicado es igual de exacto o más. El nuestro no aporta exactitud: aporta no necesitar esa segmentación. |
| gana o empata el ICP en C3 | Un ICP bien hecho basta, si alguien le da el arranque y el umbral. El nuestro no es más exacto: es el que no los necesita. |
| gana el nuestro en C1, C2 o C3 | Queda más cerca en el simulador, y cuánto. No que sea mejor en una persona, ni, en C2, que ganara a una segmentación mejor que esta. |

**Una sola ejecución**, desde un commit limpio, y se escribe salga como salga. Un fallo de la máquina no cuenta:
se repite y se dice. Un registro que se rompe sí cuenta, como un escaneo sin pose. Quién gana lo dice el
programa (`registro_comparado.py resume`), no una cuenta a mano. Que el CBCT simulado de estos pacientes vale ya
se comprobó ([`registro-por-bordes.md`](registro-por-bordes.md) §6).

## 6 · Resultado

Una sola ejecución, desde `27b22a4`, con los 24 escaneos de `apartados-2`. Ningún registro se rompió.

| | Serie completa: error mediano (mm) | Peor punto de todos | Con huecos: error mediano | Peor punto de todos |
|---|---|---|---|---|
| **El nuestro** | 0,14 (0,05–0,27) | 0,68 | 0,14 (0,06–0,34) | 0,76 |
| Publicado, segmentación exacta | **0,04** (0,03–0,07) | 0,59 | **0,06** (0,04–0,10) | 0,54 |
| … sin la etapa fina | 0,08 (0,04–0,12) | 0,85 | 0,09 (0,04–0,14) | 0,80 |
| Publicado sin la etapa fina, segmentación de la red | 0,15 (0,07–0,31) | 0,83 | 0,16 (0,09–0,34) | 0,89 |
| … con la etapa fina | 0,21 (0,12–0,41) | 2,66 | 0,24 (0,12–0,40) | 2,60 |
| ICP corriente | 0,14 (0,07–0,26) | 0,78 | 0,14 (0,06–0,35) | 1,36 |

En cuántos escaneos queda cada uno más cerca que el nuestro, y la mediana de la diferencia (con menos, más cerca):

| | Contra el nuestro | Serie completa | Con huecos | Quién gana, en las dos |
|---|---|---|---|---|
| **C1** | Publicado, segmentación exacta | 24 de 24; −0,101 mm | 24 de 24; −0,083 mm | **el publicado** |
| **C2** | Publicado sin la etapa fina, segmentación de la red | 9 de 24; +0,013 mm | 10 de 24; +0,006 mm | **empatan** |
| **C3** | ICP corriente | 10 de 24; +0,005 mm | 10 de 24; +0,006 mm | **empatan** |

**Así que, como estaba escrito:**

- **Con los dientes del CBCT perfectos, el publicado es mejor que el nuestro**: 0,04 mm frente a 0,14.
- **Con una segmentación como las que hay, es igual de exacto**, sin su etapa fina. El nuestro no aporta exactitud:
  aporta no necesitar esa segmentación.
- **Un ICP bien hecho basta**, si alguien le da el arranque y el umbral. El nuestro no es más exacto: es el que no
  los necesita.

**Al lado, sin que decida nada:**

- **Ninguno sale del revés**, y los tres que se juzgan dejan los 24 dentro de 1,5 mm en las dos series.
- **Los huecos apenas cuentan**: el error mediano sube 0,03 mm como mucho.
- **El publicado tal cual, con su etapa fina y nuestra red, es el único que falla**: saca de 1,5 mm a 3 de 24, y a 2
  con huecos. El aviso no lo ve, porque mira la etapa gruesa. En uno de los tres, además, nuestro modelo había
  dejado sin número el 39 % de las coronas del escaneo. Con los dientes perfectos esa misma etapa lo mejora.
- **Los tres avisan con el escaneo de otra persona**, 24 de 24, y ninguno avisa de uno bueno. El nuestro trae su
  aviso. A los otros dos se lo pusimos nosotros (§3), y con una regla así de sencilla bastó.
- **El ICP depende del arranque en un escaneo** de los 24 con huecos: con los centros de la red, su peor punto
  queda a 1,36 mm; con los de la exacta, a 0,45.
- **El nuestro sale como cuando se decidió**: un escaneo cambia 0,04 mm y los demás, menos de 0,02.

**Por qué gana el publicado con los dientes perfectos.** Mirado después de medir, así que explica y no prueba:

- Con la serie completa, dos tercios de la ventaja vienen de que esos dientes no salen de la imagen (§4). Contra
  donde la imagen los enseña, su etapa gruesa queda a 0,10 mm y el nuestro a 0,11.
- El otro tercio es la etapa fina, que corrige lo que se dobla el escaneo. El nuestro mueve la arcada de una pieza,
  y eso no lo puede hacer.
- Un detalle que faltaba en §3: en esa versión el escaneo lleva también las etiquetas del clínico. El nuestro y los
  demás llevan las de nuestro modelo, como en un caso real.

Las cuentas se han rehecho aparte, desde la verdad y las poses, y salen iguales.

## 7 · Lo que no se podrá afirmar

Lo mismo que en [`registro-simulado.md`](registro-simulado.md) §6. Y además:

- **Que los autores sacarían estas cifras con su programa.** Es una reproducción hecha desde el artículo.
- **Que en una clínica el publicado llegue a lo de la red.** Aquí los dientes ya vienen separados y con el número
  bueno.
- **Que el umbral del ICP valga para otro aparato.** Está elegido con los grises de este simulador.

## 8 · Cómo se repite

```bash
R=data/processed/registro-simulado C=data/processed/registro-comparado
~/.venvs/dental-gpu/bin/python scripts/registro_comparado.py segmenta $R/apartados-2/* \
    --modelo data/processed/cbct-diente/modelo_p025.pt --salida $C/dientes
uv run python scripts/registro_simulado.py mide $R/apartados-2/* --salida $C/nuestro
uv run python scripts/registro_comparado.py mide $R/apartados-2/* --dientes $C/dientes \
    --salida $C/medida --nuestro $C/nuestro
```

Los pacientes los fabrica [`scripts/fabrica_simulados.sh`](../../scripts/fabrica_simulados.sh). Son 36 minutos con
seis núcleos (`--procesos`), y se puede cortar y volver a lanzar igual.
