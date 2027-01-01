# Camino clásico del registro: declarar cuánto depende la pose de la semilla, y si lo declarado cubre el error del fantasma

> **El registro por cortes se quitó el 1 de enero de 2027**, y con él el paso que miraba si el caso iba por
> ese camino (§2.1 y §3.3). Ese código está en el commit `0146eba08b5c95d280fb585d42d2269d148c507c`.
>
> **Estado (2026-11-28): ejecutado; resultados en §9.** P1, P3 y P4 pasan: la declaración de la
> semilla **se queda**, encendida por defecto. **P2 falla (1 de 12)**: la dispersión por semilla
> no cubre el error del fantasma. En el caso B, 2 de 8 semillas dan la vuelta y el gate lo dice.
> El pre-registro se fijó en `7464ce5`. Este documento fijó, **antes de
> ejecutar** la batería del fantasma (§2.1) y la declaración del caso B (§3.3), qué se mide, con
> qué criterios y qué se dirá en cada caso. Las dos se ejecutan una sola vez, desde el commit que
> fija este documento y con el árbol limpio. Las decisiones de diseño las tomó quien implementa,
> **por decisión que el responsable del proyecto delegó**. **Ya se ha visto** todo lo que las
> medidas 1–3 dieron sobre el caso B
> ([`consistencia-registro-caso-b.md`](consistencia-registro-caso-b.md) §5,
> [`registro-navaja-arranques.md`](registro-navaja-arranques.md) §9.2), y con ello casi todo lo
> que declarará B (§5, «Lo que ya se ha visto»). **No se ha construido, escaneado ni registrado
> ninguna configuración de la batería**, ni para cronometrarla. Todo lo que se declara es
> **precisión**, no exactitud.

## 1 · Las preguntas

La medida 3 mostró que el **camino clásico** del registro (las series densas:
`fusion_agents.preparacion.nubes_para_registro` con una submuestra aleatoria de 4000 vértices y
el árbitro de HU, y después `fusion_agents.registration.icp` desde la identidad, multiescala) no
queda fijado por los datos en el caso B: 7 de 20 semillas dan la vuelta (mediana del
desplazamiento de las coronas > 5 mm <!--const:VUELTA_SEMILLA_MM-->), K1 falla hasta 2,6 mm, y
la semilla sola mueve la pose 1–2 mm. Hoy el gate de ese camino solo recibe la confianza que sale
del residuo, y el residuo no distingue esas poses (rms con pareja 0,63–0,70 mm en vueltas y en
poses buenas).

La corrección honesta en el producto, como hizo #119 con el registro por cortes, **no es cambiar
la pose sino declararlo**. Las preguntas:

- **Principal.** En el fantasma `fantasma_arcada` con series densas, que **sí tiene verdad**,
  ¿cubre la dispersión con la semilla que se declara el error verdadero de las coronas?
- **Que la pose no cambia.** Con la medida encendida, ¿es la pose devuelta la misma, bit a bit,
  que con ella apagada? En el fantasma y en el caso B.
- **Coste.** ¿Cuánto tiempo añaden los ocho registros de más en un caso real, el B?
- **Caso B.** ¿Qué declara el código para el caso B? Ya se sabe casi todo por la medida 3; aquí
  se comprueba que el código del producto lo reproduce.

## 2 · Los datos

### 2.1 · La batería del fantasma, fija

Doce configuraciones de `packages/fusion-agents/tests/fantasma_arcada.py`, tal como lo deja este
commit. Son **las de la batería de la medida del arranque**
([`registro-incertidumbre-arranque.md`](registro-incertidumbre-arranque.md) §2.1, F1…F12) **sin
el hueco**: la misma anatomía, los mismos escaneos y el mismo plano, sin `quita`, así que todos
los cortes de la rejilla regular están. Son series densas, y ahí `por_cortes` lanza `SerieDensa`
y el pipeline sigue por el camino clásico. No se añade ninguna configuración nueva ni se ajusta
ninguna.

`campo` son los argumentos de `campo_cbct` (siempre `paso=0.4`); `escaneo`, los de
`escaneo_superior`. «0,45 realistas» es `paso_z=0.45, raices="realistas"`; «0,8» es
`paso_z=0.8` con raíces cónicas y esmalte macizo. «Capa» es `esmalte="capa",
desenfoque_mm=0.18`. «Objetivos» es lo de §2.3.

| | Campo | Escaneo | Plano | Objetivos | De |
|---|---|---|---|---|---|
| D1 | losa densa (abajo) | `escaneo_superior()` | modo del esmalte | 1 | F1 |
| D2 | 0,8 | `escaneo_superior()` | 0,0 | 2 | F2 |
| D3 | 0,45 realistas | `escaneo_superior()` | 0,0 | 2 | F3 |
| D4 | D3 + capa | `escaneo_superior()` | 0,0 | 5 | F4 |
| D5 | D4 + `oclusion="sobremordida"` | `escaneo_superior()` | 0,0 | 5 | F5 |
| D6 | D4 | `encia="cuello", corona="corta", desborde_mm=0.0` | 0,0 | 5 | F6 |
| D7 | D4 | `encia="cuello", corona="corta", desborde_mm=1.0` | 0,0 | 5 | F7 |
| D8 | D4 | `encia="cuello", corona="corta", desborde_mm=3.0` | 0,0 | 5 | F8 |
| D9 | D3 | `encia="cuello", corona="corta", desborde_mm=3.0` | 0,0 | 2 | F9 |
| D10 | D4 | `encia="cuello", corona="normal", desborde_mm=3.0` | 0,0 | 5 | F10 |
| D11 | D2 + `inclinacion` = 10° alrededor de x | `escaneo_superior()` | 0,0 | 2 | F11 |
| D12 | D3 + `esmalte="cascara", dentina=1200.0` | `escaneo_superior()` | 0,0 | 2 | F12 |

Las de la medida del arranque venían a su vez de los tests y de las notas del registro anatómico,
que usaban series densas con estas anatomías: D3, D9 y D12 coinciden con casos densos de
[`registro-anatomico.md`](registro-anatomico.md) (§8.1, §11 y §12); las demás combinan los mismos
parámetros.

**D1, la losa densa.** La de F1 sin el hueco: rejilla de 0,4 mm en x ∈ [−32, 32) e y ∈ [−16, 20),
cortes cada 0,45 mm de −3 a 9 mm, las coronas de las dos arcadas a 2200 HU, y una losa de esmalte
a 2200 HU en x ∈ [−30, 30), y ∈ [30, 46), z = 0,15 mm, que cae en un corte de la rejilla. Origen
(3, −2, 1,5) y `centers` en float32. Es la única en la que el plano sale del modo del esmalte,
como en el pipeline; en F1 la losa puso el modo en el plano del fantasma, y quitar el hueco no
cambia cuántos puntos tiene cada corte. Que el modo caiga en la losa **no se ha comprobado** aquí
(no se ha construido el campo): si no cae, el error del plano entra en E de D1 y se dirá.

**El plano en las demás.** Como en la medida del arranque, D2–D12 reciben `plano=0.0`, el plano
del fantasma, que llega a `nubes_para_registro` por su argumento `plano`. El pipeline no lo pasa:
con `dos_arcadas=True` usa el modo del esmalte, que en `campo_cbct` cayó dentro de la arcada
inferior en las series de la medida del arranque (§2.1 de su nota; es el fallo que describe
registro-anatomico §4). Así **el error del plano no entra** en E de D2–D12, **salvo en
D11**, donde 0,0 es el plano de la boca antes de inclinarla (hasta unos 1,7 mm en los incisivos,
registro-incertidumbre-arranque §2.1). Con el plano dado, `nubes_para_registro` no usa
`dos_arcadas`; el plano no depende de la semilla.

**La llamada.** `fusion_agents.semilla.prepara_clasico` con `arcada="maxilar"` (el escaneo es
superior; en el pipeline sale del nombre), el HU del campo, `dos_arcadas=True` (lo que pasa
`caso_completo.py`), las etiquetas FDI del escaneo y el `plano` de la tabla. Es lo que hace
`IngestionPipeline.prepara_registro` en el camino clásico. Antes, el script mira qué haría el
pipeline con `registro="auto"`: llama a `prepara_por_cortes` con las etiquetas y su base
anatómica, y lo anota (`SerieDensa`, `ValueError` o que registró por cortes). Una configuración
que no fuera por el camino clásico se mide igual (es lo que hace `registro="clasico"`) y se dice.

**El escáner y la verdad.** Igual que en la medida del arranque: el escaneo en su propio marco,
`fichero = R·mundo + t` con R = 97° alrededor de (0,3, 1,0, 0,2) y t = (40, −12, 80) mm, el
movimiento de `test_anatomico.py`. La verdad de cada vértice es su posición en el mundo del CBCT
(con `inclinacion`, la boca girada como el campo). Las **coronas verdaderas** son los vértices
con FDI > 0 del mismo escaneo sin desborde. ⚠️ **Aquí un solo movimiento no basta para todo:** el
ICP clásico arranca en la identidad, así que no es equivariante al movimiento del escáner solo
(registro-navaja-arranques §3.4), y E depende del movimiento elegido. Se usa el mismo que en la
batería anterior, y se dice (§7).

Si una configuración lanza **cualquier excepción**, se escribe su JSON con el paso en que saltó
(`failed_step`: construir el fantasma, mirar la ruta del pipeline, el calentamiento, la llamada
sin la medida, la llamada con ella o la evaluación), el tipo, el mensaje y la traza, se sigue con
las demás, **cuenta como no cubierta** en P2 y **es fallo de P1 y de P4** (§4), sea cual sea el
paso: una configuración que no llegó al final no ha mostrado que la pose no cambie ni que lo
declarado sea finito, y una excepción dentro de la medida es justo lo que la medida le haría a
`fuse` en el producto. Solo una interrupción (`KeyboardInterrupt`, `SystemExit`) termina la
ejecución, que queda como `error`.

### 2.2 · El caso B

La ejecución de referencia de la medida 3: commit `eef9d27`, árbol limpio, contenedor con SHA-256
`c1baaf680771b675fe83e74be473fb0c377920a5dd0b333197ad0cabd06d82f7`, en
`data/processed/demo-c3/caso-b` de la copia principal. Se carga **sin reingerir**, con los
cargadores de `scripts/registro_navaja_arranques.py` (importados, no copiados): el campo semilla
y la superficie del escáner del almacén de artefactos, y las etiquetas de `derived/seg_teeth` y
`reg.ct_to_ios` del contenedor. Es la entrada de la medida 3, cuyo V0 la reprodujo a 2·10⁻¹⁴ mm.
13 dientes, 61.170 vértices de corona de 134.573.

**Las etiquetas de la población son las del contenedor**, no las que `caso_completo.py` pasa a
`fuse` (`etiquetas_origen=etq_ios`). En su código (en `eef9d27` y en este commit) el contenedor
escribe `derived/seg_teeth` desde esa misma variable `etq_ios`, que no se reasigna entre la
llamada a `fuse` y la de `exportar`, convertida a `int16`; así que deberían coincidir, pero no se
ha comprobado byte a byte (`etq_ios` no se guarda aparte). La pose no depende de ellas
(`corona_origen` es `None` en los dos); la población, `n_vertices`, la mediana y el máximo sí.
Lo que se declara para B es **la medida sobre las etiquetas del contenedor**, y
`declaracion.json` lo dice.

### 2.3 · Los grupos, del código

En incertidumbre-arranque P2 se leyó solo donde U no era 0 por construcción. Aquí se buscó lo
mismo, en el código, antes de ejecutar nada. **La semilla entra en cuatro sitios**, de un solo
generador por llamada:

1. la submuestra de 4000 vértices del escaneo (`MUESTRA` <!--const:MUESTRA-->), si el escaneo
   tiene más;
2. el árbitro: la submuestra de cada candidato con más de 4000 gaussianas y el ICP con que se
   puntúa (la medida pasa `icp(seed=s)` también ahí, como la medida 3);
3. la submuestra final del objetivo, si tiene más de 4000;
4. las dos primeras escalas de `icp` (0,1 y 0,35 de los puntos), que submuestrean **siempre**
   que la nube tenga más de unos pocos puntos; solo la escala 1,0 usa todos.

El punto 4 basta: **ninguna configuración tiene U_semilla = 0 por construcción**. Además, todos
los escaneos tienen más de 4000 vértices (14 coronas de 48 × 32 vértices, de las que el escaneo
deja más de la mitad, más la encía). Así que **el grupo de P2 es toda la batería, las 12**.

**Objetivos (descriptivo).** Cuántos objetivos distintos puede elegir el árbitro entre los cinco
umbrales (1200, 1400, 1600, 1800 y 1900 HU), sobre el lóbulo del plano. Sale de los valores que
da `campo_cbct`:

- **1 (D1):** la losa es toda 2200; los cinco candidatos son el mismo conjunto, y el árbitro no
  puede cambiar nada. Solo la submuestra y el ICP dependen de la semilla.
- **2 (D2, D3, D9, D11, D12):** sin desenfoque hay dentina (1600, o 1200 en D12) y esmalte
  (2200): 1200–1600 eligen corona y raíz, 1800–1900 solo el esmalte (en D12, 1200 todo y
  1400–1900 la cáscara).
- **5 (D4–D8, D10):** con desenfoque los valores son continuos y cada umbral da otro conjunto.

El script vuelve a contarlo sobre el lóbulo que eligió la preparación y lo informa, sin que eso
cambie el grupo. Se informa E ≤ U_semilla por subgrupo, sin criterio.

**Poblaciones.** U_semilla se mide sobre los vértices del escáner con FDI > 0, el desborde sobre
la encía incluido cuando lo hay (D7, D8, D9 y D10), porque es lo que hace el segmentador real. E
se mide solo sobre las coronas verdaderas. En las demás coinciden.

## 3 · Procedimiento, fijado antes de ejecutar

### 3.1 · Lo que cambia en el producto

Un módulo nuevo, `fusion_agents.semilla`. `prepara_clasico` prepara las nubes **exactamente**
como antes (`nubes_para_registro(..., registrar=icp)`, semilla 0) y, con `mide_semilla` (por
defecto), registra además 8 veces <!--const:N_SEMILLAS_DISPERSION--> con las semillas 1…8: la
del pipeline es la 0 (`SEMILLA_CLASICA` <!--const:SEMILLA_CLASICA-->; ni `nubes_para_registro` ni
el `icp` del agente reciben otra, y el `--semilla` de `caso_completo.py` no llega al registro).
Cada semilla `s` va a los dos sitios, como en la medida 3 (`registra_b`):
`nubes_para_registro(..., registrar=partial(icp, seed=s), semilla=s)` y después
`icp(origen_s, destino_s, seed=s)`. `prepara_clasico` pasa `semilla=SEMILLA_CLASICA` explícita a
`nubes_para_registro`; el `icp` del agente y el del árbitro la reciben por su valor por defecto,
y un test comprueba que los dos defectos son `SEMILLA_CLASICA`.

**Solo con el `icp` por defecto.** Las semillas repiten `icp`. Si el agente que registra tuviera
otro registrador, la dispersión compararía dos algoritmos y daría vueltas espurias; en ese caso
`prepara_clasico` no mide y `sin_dispersion_semilla` lo dice. Hoy el agente del pipeline
(`fusion_ios_cbct`) usa el `icp` por defecto.

**La pose de referencia** es la que devuelve el pipeline: el registrador del agente (`icp`,
semilla 0) sobre las nubes que se devuelven. Cada pose se aplica por su cuaternión, como la guarda
el pipeline, a **todos** los vértices de corona del escáner (FDI > 0) cuando hay etiquetas de ese
escaneo; si no las hay, si no corresponden a sus vértices o si ninguna es de diente, a **todos**
los vértices del escaneo, y se dice (`population: "all"`, `population_reason`).

En `informe["seed_spread_mm"]`: `seeds`, `population`, `n_vertices`, la **mediana** y el **máximo**
de todos los desplazamientos juntos (las 8 semillas sobre los mismos vértices), `vertical` (el
mayor, entre semillas, del valor absoluto de la media de Δz), redondeados a 0,01 mm como
`threshold_spread_mm`; `flips`, cuántas semillas tienen la **mediana** de su desplazamiento por
encima de 5 mm (`VUELTA_SEMILLA_MM` <!--const:VUELTA_SEMILLA_MM-->, el `VUELTA_MM` de
`precision_registro.py` con la regla de la mediana de la medida 3, estrictamente mayor), y
`not_converged`. Además, para leerlo: la mediana de cada semilla (`per_seed_median`) y el umbral
que eligió su árbitro (`per_seed_target_hu`).

Dos decisiones fijadas aquí:

- **Las vueltas entran en la mediana y el máximo.** La medida 3 las sacaba de sus medianas porque
  medía cuánto mueve quitar un diente; aquí se declara cuánto se mueve la pose del producto, y
  sacar las vueltas haría depender la mediana de la propia regla de vuelta y escondería lo peor.
  Se cuentan aparte en `flips` y tienen su propia línea en el gate. Con vueltas, el máximo será de
  decenas de milímetros, y la mediana sube.
- **`not_converged` hereda el sentido de `icp`:** `converged` es falso solo si las tres escalas
  agotan sus 60 iteraciones. Una semilla que no converge entra y se cuenta.

**En el gate**, en el camino clásico (`IngestionPipeline._motivos_de_preparacion`), una línea
siempre que se midió: «la pose cambia con la semilla del submuestreo (8 semillas): las coronas se
mueven X mm de mediana y Y de máximo, Z mm en altura. Es precisión: no acota el error» (con
«; N de esas semillas no convergen» antes del punto si alguna no converge, como la línea del
arranque, y «los vértices del escaneo (sin etiquetas FDI: encía incluida)» en lugar de «las
coronas» si se midió sobre todo). Y, si `flips` > 0, otra: «N de 8 semillas dan una pose a más de
5 mm de la elegida: la pose no está fijada por los datos». Si no se puede medir (el ICP no puede
registrar, o la medida lanza **cualquier** excepción), `sin_dispersion_semilla` lo dice, con el
tipo de la excepción, y va al gate: la medida es una declaración añadida a una pose ya calculada,
y un fallo suyo no puede tumbar la fusión. En la batería eso deja la configuración sin
`seed_spread_mm`, y P4 la cuenta como fallo (§4).

Lo que **no** cambia: el origen, el destino y el resto del informe que se devuelven son los de
antes, porque cada registro de más usa su propio generador y no toca ninguna entrada; la pose la
sigue calculando el `GeometricFusionAgent` sobre esas nubes, así que es la misma bit a bit, y la
confianza también. El contrato UOS no cambia: el número viaja en los motivos del gate y en
`registration_report` (el `registro.json` de `caso_completo.py`). `mide_semilla=False`, en
`prepara_clasico`, `prepara_registro` y `fuse`, lo apaga. El registro por cortes y el anatómico no
pasan por aquí.

**Otros que llaman a `fuse` por el camino clásico.** `fuse` y `prepara_registro` encienden la
medida por defecto, así que también la pagan dos scripts de medida que ya existían y no la
apagan: `consistencia_registro.py` (la medida 1, `fuse(..., dos_arcadas=True)`, que guarda
`hitl_reasons`) y la P5 de `precision_registro.py` (`fuse(..., registro="clasico")`; su V0 solo
si el registro anatómico cae al de siempre). Volver a ejecutarlos costaría ocho registros más
por llamada, y la medida 1 guardaría además las líneas de la semilla en sus `hitl_reasons`. Las
poses que miden no cambian y su lógica no se toca.

### 3.2 · Por configuración del fantasma

1. **Qué haría el pipeline** (`ruta_del_pipeline`, §2.1), anotado.
2. **Tiempos (descriptivos).** Una llamada a `prepara_clasico` sin la medida, **sin
   cronometrar**, calienta. Después se cronometra `prepara_clasico` (`time.perf_counter`, una vez
   cada una): primero **sin** la medida, luego **con** ella. La razón se informa sin criterio.
3. **P1.** Los dos resultados devuelven el mismo origen y destino byte a byte, el mismo informe
   salvo `seed_spread_mm` (que solo está con la medida; o `sin_dispersion_semilla`, si no se pudo
   medir, que lo ve P4), y la pose de cada uno (`icp` sobre su
   origen y su destino) mueve los vértices de la población 0,0 mm de una a otra.
4. **Error verdadero E.** La pose con la medida aplicada a las coronas verdaderas;
   E = mediana, sobre esos vértices, de |corona registrada − corona verdadera|. También el p95, el
   máximo y la componente vertical con signo (mediana y media de Δz en el DICOM). Se anota si la
   pose elegida es ella misma una vuelta respecto a la verdad (E > 5 mm), sin criterio.
5. **Dispersión declarada U_semilla** = la mediana de `seed_spread_mm`, como la ve el gate. Se
   informan también el máximo y la altura.
6. **Cubierta** si E ≤ U_semilla. Descriptivo: E ≤ máximo, y |E vertical| ≤ `vertical`.
7. **Objetivos** contados sobre el lóbulo que eligió la preparación (§2.3), descriptivo.

### 3.3 · El caso B

1. Comprueba la referencia como la medida 3 (commit, `git_dirty: false`, SHA-256 del contenedor)
   y se niega si esa medida ya no apunta a ella.
2. **Qué haría el pipeline:** `prepara_por_cortes` con las etiquetas (`rn.prepara_a`); se espera
   `SerieDensa`, y se anota.
3. **V0.** Prepara con la llamada del pipeline tal cual (`prepara_clasico` con `arcada="maxilar"`,
   `dos_arcadas=True`, las etiquetas y la medida encendida por defecto) y registra con `icp` sobre
   lo devuelto. Si las coronas quedan a más de 0,01 mm de `reg.ct_to_ios`, escribe `V0.json` y se
   detiene sin declarar.
4. **Tiempo (P3).** Las entradas ya cargadas, fuera del cronómetro. Una llamada a
   `prepara_clasico` sin la medida, **sin cronometrar**, calienta. Después se cronometra solo
   `prepara_clasico` cuatro veces, en este orden fijo: **sin, con, sin, con** (`ORDEN_P3`). De cada
   variante se queda el **mínimo** de sus dos tiempos, y P3 mide la diferencia.
5. **P1 sobre B**, como en §3.2: la llamada de V0 frente a la última sin la medida del paso 4, con
   el desplazamiento sobre los 61.170 vértices de corona.
6. **P4** sobre `seed_spread_mm`, y **P5** (§4).
7. Escribe `seed_spread_mm`, las líneas del gate, P1, P3, P4, P5 y el informe en
   `declaracion.json`.

## 4 · Criterios, fijados en este commit

| | Criterio | Fantasma | B |
|---|---|---|---|
| **P1** | La pose con la medida es la misma que sin ella: desplazamiento máximo 0,0 mm, y origen, destino e informe (salvo `seed_spread_mm`) idénticos byte a byte | las 12: una que lanza, en cualquier paso (§2.1), es fallo | sí |
| **P2** | E ≤ U_semilla (la mediana) en al menos el 80 %, redondeado hacia arriba, de las configuraciones del grupo (§2.3: **toda la batería**): **10 de las 12**. Una que lanza cuenta como no cubierta. **Solo decide la redacción** | sí | — |
| **P3** | Coste: lo que la medida añade a `prepara_clasico` (§3.3: mínimo de dos con ella menos mínimo de dos sin ella, las entradas fuera del cronómetro, tras una llamada de calentamiento) es como mucho **120 s** | — (la razón se informa sin criterio) | sí |
| **P4** | Cordura: `seed_spread_mm` con mediana, máximo y altura finitos, una mediana finita por semilla, y `flips` y `not_converged` enteros. Una vuelta o una semilla sin converger **no** es fallo: se cuenta | las 12: una que lanza, en cualquier paso (§2.1), es fallo | sí |
| **P5** | Descriptivo: las vueltas declaradas en B (de 8) frente a la medida 3, y la mediana de cada semilla frente a la suya | — | sí |
| **V0** | La pose reconstruida está a 0,01 mm o menos de `reg.ct_to_ios` | — | puerta |

Cada fichero nombra la parte que decide: `criterios.json` lleva `phantom_part` (`P1_phantom` y
`P4_phantom`; P2 solo la redacción) y `declaracion.json` lleva `b_part` (`P1_b`, `P3_b` y
`P4_b`). `decision_de_envio` del script los junta.

**P5, la redacción fijada ahora.** «El caso B declara N vueltas de 8. La tasa de vueltas del
camino clásico en B ya se conocía por la medida 3 (7 de 20 registros completos desde cero; las
semillas 7 y 8 entre la 1 y la 8): esto comprueba que el código del producto recorre el mismo
camino, no descubre nada.» Si N no es 2 o alguna mediana por semilla no coincide con la de la
medida 3 a 0,01 mm, se dice, y se busca la causa antes del commit de resultados, sin cambiar
nada del criterio.

**Por qué 120 s, dicho antes.** Es el mismo presupuesto de ingeniería que en la medida del
arranque, frente a una ejecución del caso completo que ya tarda muchos minutos, no una prueba
científica. Lo que se espera sale de los ficheros de la medida 3 en B
(`data/processed/registro-navaja-arranques/B-b16d0fc6512c/`), contando registros clásicos por la
hora a la que se escribió cada etapa (`written_at`):

| Etapa | Intervalo | Registros | s por registro |
|---|---|---|---|
| inicio → V0 | 2,31 s | 1 desde cero, con la carga y `prepara_a` | ≤ 2,31 |
| V0 → equivarianza | 19,10 s | 10 desde cero (semilla 0, 115 iteraciones) | 1,91 |
| equivarianza → navaja | 903,73 s | 559 (279 desde cero y 280 en caliente) | 1,62 de media |
| navaja → arranques | 1041,41 s | 840 en caliente o perturbados (mediana 69 iteraciones) | 1,24 |
| toda la ejecución | 1966,58 s (32,8 min) | 1410 | 1,39 de media |

Restando a la navaja los 280 en caliente a 1,24 s queda **1,99 s por registro desde cero**
(mediana de 116 iteraciones finales frente a 72 en caliente). Cada semilla de más es un registro
desde cero completo (la preparación, el árbol del campo de 1,34 millones de gaussianas, cinco ICP
del árbitro y el final), así que se esperan **unos 16 s** (8 × 1,99) más un ICP final de
referencia, con una horquilla de 10 s (al ritmo en caliente) a 19 s (la cota de V0). Unas 6–12
veces por debajo del límite. Dos salvedades: son medias por llamada sacadas de los límites de cada
etapa, no un cronómetro de `prepara_clasico`; y la ejecución del caso A de la misma medida
compartió CPU con la de B durante sus primeros 3 min (hasta 161 s de la navaja), lo que alarga,
no acorta, esas cifras.

## 5 · Qué se dirá en cada caso

**La regla de decisión.** La declaración **se queda, encendida por defecto**, si y solo si P1
pasa en el fantasma y en B, **P3 pasa en B** y P4 pasa en el fantasma y en B. P1 y P4 del
fantasma piden las 12 configuraciones (§4). **Cualquiera sin evaluar es no se queda**: P3 sin
evaluar (`b` no se ejecuta o se detiene en V0), y también P1 y P4 del fantasma sin evaluar
(`fantasma` no se ejecuta, falla o se interrumpe antes de escribir `criterios.json`). Si no se
queda, en el commit de
resultados el valor por defecto de `mide_semilla` pasa a `False`, el pipeline deja de declarar la
semilla, y `AGENTS.md` lo dice con el criterio que falló o que no se evaluó. **P2 no decide si se
queda; decide la redacción:**

- **Si P2 pasa:** «en el fantasma denso cubrió el error en X de las 12 configuraciones». No es una
  cota del error en un caso real.
- **Si P2 falla:** `AGENTS.md` y esta nota dicen que **la dispersión con la semilla no acota el
  error**. La línea del gate ya lo dice desde este commit («Es precisión: no acota el error») y no
  cambia.

**Caso B.** Se informa con estas palabras: «la dispersión que el camino clásico declara para el
caso B», sin llamarla error.

**Lo que se espera, dicho antes.** Del código y de lo ya visto:

- **P1 pasa** en las 12 y en B: los registros de más usan cada uno su generador y no tocan
  ninguna entrada, y la pose sale de las mismas nubes. Un test lo comprueba en un campo sintético.
- **P4 pasa:** la medida no puede dar un no finito salvo que el ICP lance, y entonces no hay
  `seed_spread_mm` y P4 falla, que es lo que tiene que pasar.
- **P3:** unos 16 s en B (§4), muy por debajo del límite.
- **Las 12 configuraciones van por el camino clásico** (`SerieDensa`): en una rejilla regular el
  mayor hueco de la banda es el paso, por debajo del doble del paso que pide `por_cortes`.
- **Objetivos** como en §2.3 (1, 2 o 5).
- **P2 no se predice.** No se sabe si el ICP clásico llega a la cuenca buena desde el arranque del
  fantasma (el escáner girado 97° y trasladado (40, −12, 80) mm respecto a la verdad): en B, desde 110° y 61,6 mm, llegaron 13 de 20 semillas. Si
  la pose elegida es buena y las 8 semillas también, E será el sesgo del ICP contra la corona del
  fantasma, que ninguna dispersión ve, y U_semilla probablemente no lo cubra; si alguna semilla da
  la vuelta, U_semilla (que la incluye) sube y puede cubrir; si la pose elegida es la vuelta, E es
  de milímetros y depende de cuántas semillas la comparten. Nada de eso se lee del código.
- **B, P5:** 2 vueltas de 8 (las semillas 7 y 8), 0 sin converger, el árbitro en 1200 HU en las 8,
  y las medianas por semilla de la medida 3 a 0,01 mm: 0,56; 2,09; 1,76; 0,82; 0,31; 0,63; 10,64
  y 25,61 mm. La referencia de aquí es la pose reconstruida y la de la medida 3 la del contenedor,
  a 1,6·10⁻¹⁴ mm una de otra; ninguna de esas medianas está cerca de un límite de redondeo.
- **B, lo demás:** el máximo será de al menos 25,61 mm (una semilla tiene esa mediana); la mediana
  conjunta, del orden de 1 mm (entre la cuarta y la quinta mediana por semilla, 0,82 y 1,76 mm, es
  una aproximación, no una cuenta exacta); la altura no se predice. Así que el gate de B tendrá las
  dos líneas.

**Lo que ya se ha visto.**

- Las medidas 1–3 sobre el caso B completas, y con ellas las poses y las medianas de las semillas
  1…8 (`navaja.json`) y su tasa de vueltas (`suelo.json`). La declaración de B es casi entera
  predecible, y se dice: P5 comprueba el camino del código, no mide nada nuevo. Esas poses no se
  han usado para calcular de antemano la mediana, el máximo ni la altura conjuntos, porque eso
  exigía cargar el escaneo de B.
- Los tiempos de la medida 3 (`run-record.json` y las horas de cada etapa), para la expectativa
  de P3.
- **Ninguna configuración de la batería**: no se han construido ni sus campos (en la medida del
  arranque sí se construyeron, para contar vóxeles). Los objetivos de §2.3 salen del código.
- Los tests unitarios ejecutan la medida sobre un campo aleatorio pequeño (`fusion-agents`), sobre
  el caso sintético del orquestador y sobre una losa densa de 0,6 mm que **no** está en la batería
  (`tests/test_dispersion_semilla.py`); comprueban estructura y P1, no E ni U_semilla.

## 6 · Lo que no se hará

- **No se cambia la pose.** Ni `nubes_para_registro`, ni `icp`, ni la semilla del pipeline, ni una
  constante, ni la confianza. Los registros de más solo se miden.
- **No se ajusta U_semilla con el fantasma.** Ni el número de semillas, ni la regla de la vuelta,
  ni la combinación, ni un factor que la haga cubrir. Si P2 falla, cambia la redacción, no el
  número.
- **No se toca la medida 3** ni su script: está gastada, y `registra_b` no pasa por
  `prepara_clasico`. Tampoco `consistencia_registro.py` (medida 1) ni la P5 de
  `precision_registro.py`, aunque sí pasan por él sin apagar la medida (§3.1): volver a
  ejecutarlos pagaría los ocho registros y, en la medida 1, guardaría las líneas de la semilla
  en `hitl_reasons`, con las mismas poses. Lo que sí cambia es el coste de los tests del
  orquestador: cada `fuse` con
  `malla=` en el caso sintético paga ocho registros clásicos más (`test_pipeline.py` pasa de unos
  7 s a unos 60 s). Se deja así a propósito, como en #119, para que sigan ejecutando lo que hace el
  producto. Y un `caso_completo.py` sobre una serie densa tarda unos 16 s más.
- **Una sola ejecución** de cada subcomando, desde el commit que fija este documento con el árbol
  limpio. El script se niega si este documento no está en git o tiene cambios sin confirmar, y
  guarda su blob. Se niega si ya existe **cualquier** salida de ese subcomando (`<subcomando>-*`),
  venga del commit que venga. Un intento fallido queda en disco y también bloquea; repetir
  exigiría una enmienda que lo diga.

## 7 · Lo que no se podrá afirmar

- **Que U_semilla acota el error en un caso real.** Aunque P2 pase, el fantasma no tiene el ruido,
  los artefactos ni la anatomía de un CBCT real, el plano se le da en D2–D12, y E depende del
  único movimiento del escáner que se prueba (§2.1).
- **La exactitud del caso B.** Lo declarado es precisión, y en B no hay verdad ni puntos
  anatómicos.
- **Que el coste medido en B valga para otro caso**: depende del tamaño del campo y de cuántas
  iteraciones necesite cada semilla, y B es un solo caso.
- **Validación clínica.** Nada de esto lo es.

## 8 · Huellas y salidas

- [`scripts/dispersion_semilla.py`](../../scripts/dispersion_semilla.py), subcomandos `fantasma` y
  `b`. Se niega con el árbol de código sucio, con este documento sin versionar o con cambios, con
  cualquier salida ya existente de ese subcomando y, `b`, con otra ejecución de referencia o si la
  medida 3 ya no apunta a ella. El analizador no acepta abreviaturas.
- El `run-record.json` se escribe al empezar (`status: "running"`) y se reescribe al terminar,
  también si algo falla (`ok`, `aborted` o `error`, con el tipo en `error_type`). Guarda:
  `git_head`, `git_dirty`, el blob de este documento; la sha256 de los valores resueltos de las
  constantes en mayúsculas de `por_cortes`, `preparacion`, `registration`, `geometric`,
  `export_agents.anatomia`, `semilla`, `fantasma_arcada` y del propio script (la batería
  incluida); la sha256 del fichero del fantasma o, en `b`, las de las entradas de B; la versión de
  `geometric-fusion-agent`; las semillas, y los argumentos ya interpretados con las rutas
  sustituidas por su papel.
- Salidas en `data/processed/dispersion-semilla/<subcomando>-<commit[:12]>/` de la copia principal:
  `fantasma` escribe un JSON por configuración (`D1.json` … `D12.json`) y `criterios.json` (P1, P2,
  P4, los objetivos, la ruta del pipeline y la razón de tiempos, con `phantom_part`); `b`,
  `V0.json` y `declaracion.json` (la dispersión, las líneas del gate, P1, P3, P4 y P5, con
  `b_part`). Cada JSON se escribe antes de imprimir nada de él. La decisión del commit de
  resultados sale de `decision_de_envio` sobre los dos.

## 9 · Resultados

Ejecutado una sola vez cada subcomando el 2026-11-28 desde `7464ce5`, con el árbol limpio y uno
detrás de otro (fantasma 19:16:41–19:18:30 UTC, B 19:18:30–19:19:29 UTC), los dos con
`status: ok`. Salidas en `data/processed/dispersion-semilla/fantasma-7464ce59e97d/` y
`b-7464ce59e97d/` (sin versionar).

### 9.1 · Criterios

| | Resultado | Límite | |
|---|---|---|---|
| V0 (B) | máx 2·10⁻¹⁴ mm; la serie es densa (`SerieDensa`), camino clásico | ≤ 0,01 mm | sí |
| P1 fantasma | 0,0 mm en las 12; las 12 registran | 0,0 mm | **sí** |
| P1 B | 0,0 mm; origen, destino e informe idénticos salvo la medida | 0,0 mm | **sí** |
| P2 | E ≤ U_semilla en **1 de 12** (D5) | ≥ 10 de 12 | **no** |
| P3 (B) | +16,0 s (mínimos 1,7 s sin y 17,7 s con) | ≤ 120 s | **sí** |
| P4 | 12 de 12 en el fantasma y B, vueltas y no convergidas contadas | — | **sí** |

**Decisión (§5):** la declaración **se queda, encendida por defecto** (`mide_semilla=True`). P2
falla: la dispersión por semilla **no acota el error**, y así lo dicen `AGENTS.md` y la nota. La
línea del gate ya lo decía; no cambia ningún texto del código.

### 9.2 · El fantasma

Las 12 configuraciones van por el camino clásico en el pipeline (`SerieDensa`).

| | E (mm) | E vertical (mm) | U_semilla (mediana) | Máximo | Vueltas | Sin converger | E ≤ U | Pose elegida es vuelta |
|---|---:|---:|---:|---:|---:|---:|---|---|
| D1 | 22,33 | −0,35 | 4,65 | 23,83 | 4 | 0 | no | **sí** |
| D2 | 0,71 | +0,71 | 0,24 | 1,06 | 0 | 2 | no | no |
| D3 | 3,41 | +0,13 | 0,26 | 0,81 | 0 | 0 | no | no |
| D4 | 3,81 | −0,61 | 3,74 | 51,24 | 2 | 1 | no | no |
| D5 | 0,20 | +0,17 | 0,47 | 52,61 | 2 | 0 | **sí** | no |
| D6 | 1,47 | −1,46 | 0,11 | 0,26 | 0 | 0 | no | no |
| D7 | 1,47 | −1,46 | 0,11 | 0,26 | 0 | 0 | no | no |
| D8 | 1,47 | −1,46 | 0,11 | 0,26 | 0 | 0 | no | no |
| D9 | 0,52 | −0,51 | 0,10 | 0,34 | 0 | 0 | no | no |
| D10 | 2,60 | −2,60 | 0,19 | 0,46 | 0 | 0 | no | no |
| D11 | 2,95 | +0,57 | 1,00 | 3,38 | 0 | 1 | no | no |
| D12 | 3,51 | +0,16 | 0,21 | 0,57 | 0 | 0 | no | no |

- **El camino clásico se equivoca bastante más que el registro por cortes, también en el
  fantasma**: E entre 0,2 y 3,8 mm sin contar D1. **En D1 la pose elegida (semilla 0) es una
  vuelta: 22 mm de error**, con un residuo sobre los puntos con pareja de 0,62 mm, del mismo orden
  que las configuraciones bien registradas (0,56–0,73 mm). La confianza no lo distingue.
- **La medida detecta las vueltas donde existen**: 4 de 8 semillas en D1 y 2 de 8 en D4 y D5. En
  esas tres el gate diría «la pose no está fijada por los datos». En D1 lo diría justo cuando la
  pose elegida es la mala.
- **Donde no hay vueltas, la dispersión es pequeña (0,10–1,00 mm) y el error es un sesgo** que
  ninguna semilla ve: vertical en D6–D10 (0,5–2,6 mm), en planta en D3, D11 y D12. Es lo mismo que
  en el registro por cortes ([`registro-incertidumbre-arranque.md`](registro-incertidumbre-arranque.md) §9).
- Descriptivo: con el máximo en lugar de la mediana se cubrirían 5 de 12; con la componente
  vertical, 4 de 12. Coste en el fantasma ×10,2 (6,7 s sin, 68,4 s con).

### 9.3 · Caso B

| | Mediana | Máximo | Altura | Vueltas | Sin converger |
|---|---:|---:|---:|---:|---:|
| Semillas 1–8 | 1,06 mm | 50,54 mm | 9,57 mm | **2 de 8** | 0 |

- Medianas por semilla: 0,56 · 2,09 · 1,76 · 0,82 · 0,31 · 0,63 · **10,64** · **25,61** mm. Las
  vueltas son las semillas 7 y 8, **las mismas que la medida 3**, con las mismas medianas: P5
  comprueba que el código del producto reproduce aquella medida, no descubre nada (§5).
- El gate de B dice ahora: «la pose cambia con la semilla del submuestreo (8 semillas): las coronas
  se mueven 1.06 mm de mediana y 50.54 de máximo, 9.57 mm en altura. Es precisión: no acota el
  error» y «2 de 8 semillas dan una pose a más de 5 mm de la elegida: la pose no está fijada por
  los datos».

### 9.4 · Lo que se dice

- El camino clásico declara ahora cuánto depende su pose de la semilla y si alguna semilla da la
  vuelta, a un coste de unos 16 s por caso denso, sin cambiar la pose ni la confianza.
- **Lo declarado es precisión y no acota el error**: en el fantasma el error real quedó por encima
  de la dispersión en 11 de 12 configuraciones.
- **Lo que sí aporta es el aviso de vuelta**, que la confianza no da: en el fantasma una pose dada
  la vuelta tiene el mismo residuo que una buena, y en el caso B dos de cada ocho semillas dan la
  vuelta.
- Nada de esto mide la exactitud del caso B.
