# Consistencia del registro escáner↔CBCT con dos escaneos: caso B

> **Estado (2026-11-20): ejecutada una vez; la lectura prevista NO se sostiene (§5).** La
> discrepancia entre escaneos (2,1 mm) cae dentro de la variabilidad del propio registro
> con el mismo escaneo, que depende de la submuestra aleatoria y a veces da la vuelta a la
> arcada (≈180°) sin que el residuo lo note. Lo que la ejecución sí establece es que el
> registro escáner↔CBCT de este caso tiene una precisión de **1–3 mm**. Esto mide la **precisión** del registro, no su exactitud:
> un sesgo que comparta los dos caminos (el mismo CBCT, el mismo algoritmo) se cancela y no
> aparece. No sustituye al TRE con puntos anatómicos marcados por una persona.
>
> ⚠️ **Corrección del 2026-12-31 (§6).** Los escaneos PREVIO son de antes de que cambiaran las coronas
> de arriba, y el CBCT, de después. Los **1–3 mm** salen de registrar unas coronas que ya no estaban:
> **no se deben citar como la precisión de este caso**. Que el registro era inestable sí se sostiene: con
> el escaneo que sí corresponde sale parecido.

## 1 · La pregunta

El registro del caso B deja los dientes posteriores a 0,2–0,6 mm del esmalte del CBCT y los
incisivos y el 26 a 1–2 mm. Esa comprobación es visual y usa el mismo CBCT con que se
registró. ¿Cuánto cambia la posición que el registro asigna a cada diente si en lugar de un
escaneo se usa **otro escaneo independiente de la misma boca**?

Si dos escaneos A y B de los mismos dientes se registran por separado contra el CBCT
(`A→CBCT`, `B→CBCT`) y además entre sí (`A→B`), un punto `x` de una corona de A llega al
CBCT por dos caminos: `A→CBCT(x)` y `B→CBCT(A→B(x))`. Su distancia mide cuánto depende la
pose del escaneo concreto. El registro directo `A→B` es mucho más preciso (centésimas) y
fija el suelo de la medida.

## 2 · Los datos, y por qué este par

Hay cuatro escaneos superiores de este paciente. Se alinearon entre sí **antes** de
escribir este protocolo y sin tocar el CBCT, para saber cuáles son adquisiciones
independientes. Se usó la distancia exacta de punto a superficie: la distancia al vértice
más cercano se infla unos 0,2 mm por la resolución de la malla.

| Par (coronas) | Mediana | p95 | Escala relativa |
|---|---:|---:|---:|
| PREVIO → ESCANEADO PREVIO | **0,063 mm** | 0,59 | 0,999 |
| POST HIGIENE → Visualization 18-28 | 0,11 mm | 0,53 | 1,002 |
| POST HIGIENE → PREVIO | 0,53 mm | 2,28 | 0,976 |

Los números son los del procedimiento de §3 y en la dirección del par (A → B); en la
primera versión de esta tabla venían de una exploración previa con otro método (0,052).

- **Par principal: PREVIO y ESCANEADO PREVIO.** La ficha
  [`dataset-histora.md`](dataset-histora.md) los documenta como dos adquisiciones
  independientes de la misma sesión, y encajan a centésimas.
- **Par secundario, solo descriptivo: POST HIGIENE y Visualization 18-28.** No se sabe qué
  es el segundo: el repositorio lo llama «derivado del CBCT» en un sitio y «réplica virtual
  del molde» en otro, y es un sólido cerrado. Si sale del propio CBCT o de POST, el par no
  es independiente.
- **PREVIO y POST no tienen la misma forma.** Un ajuste con escala da 0,976, pero no es una
  escala uniforme: las distancias entre centroides de dientes van de 0,91 a 1,02 de una a
  otra (11–21: 0,915; 16–26: 0,965; 12–22: 1,019). La discrepancia se concentra en el 11 y
  el 26. No se sabe por qué. Lo que comparten los dos escaneos del par se cancela, pero la
  precisión que se mida es la de escaneos de la sesión PREVIO y **no se traslada a POST**.
- **No se sabe de qué sesión es el CBCT.**
- POST HIGIENE se registra además para comprobar que el procedimiento es el de la
  ejecución de referencia (§3, V1).

## 3 · Procedimiento, fijado antes de ejecutar

**Registro de cada escaneo contra el CBCT.** El del pipeline, como en
`caso_completo.py` y en `run-5-modelo`:
- `IngestionPipeline.run` con recorte dental y tope de 1.500.000 primitivas;
- `fuse(malla=…, dos_arcadas=True)`;
- serie densa, así que el camino de siempre con árbitro.

Cada escaneo entra en su propia carpeta de caso con el mismo nombre de malla
(`escaneo-superior.stl`), para que la arcada se lea igual («maxilar»). Sin segmentación
y sin ajuste de campo, que corren después del registro y no lo cambian. Mismo CBCT
(`CASE-64A77C`), semilla 0, entorno `~/.venvs/dental-gpu` como run-5.

**Coronas de cada escaneo.** Solo POST tiene etiquetas FDI. Primero se limpian como hace
`caso_completo.py` antes de usarlas: se rellenan huecos y se absorben islas. Eso quita el
«17» de 198 vértices que es parte del 16, como en run-5. Para los demás escaneos se
transfieren:
- POST se alinea al otro escaneo con un ajuste de similitud (con escala) sobre el 70 % de
  correspondencias más cercanas. Se arranca de dos poses, el ICP desde la identidad y el
  barrido global de SO(3) (`icp_global`), y se queda la de menor residuo. Medido al
  explorar: para Visualization solo funciona el barrido, y para PREVIO solo la identidad
  (el barrido elige una pose volteada);
- cada vértice del otro escaneo a menos de 0,5 mm de una corona de POST toma su código.

Las etiquetas solo sirven para agrupar por diente y elegir los puntos de corona; no entran
en ningún registro contra el CBCT.

**Registro directo A→B.** ICP rígido de las coronas de A contra la malla de B:
- desde las mismas dos poses de partida, cada una refinada con recortes 0,8 y 0,5 a escala
  completa;
- se queda la de menor mediana de distancia exacta a la superficie de B, y esa distancia
  es el suelo;
- si la mediana pasa de 0,2 mm, el par se declara no interpretable. No se prueba ningún
  otro método.

**La medida.** Para cada vértice de corona `x` de A:
`d(x) = ‖A→CBCT(x) − B→CBCT(A→B(x))‖` en mm DICOM. Se informa:
- por diente, mediana y p95 de `d`, su suelo y su **cobertura**: vértices de corona
  transferidos a A frente a los de POST para esa pieza, corregido por la densidad de cada
  malla;
- **una pieza es legible solo si su cobertura es ≥ 0,5 y la mediana de su suelo ≤ 0,2
  mm.** Las cifras de conjunto y de grupo se calculan solo sobre piezas legibles. La cifra
  sobre todas las piezas se da aparte;
- por grupos, solo con piezas legibles: anteriores (13–23) y posteriores (14–17 y 24–27);
- la diferencia rígida entre los dos caminos, como ángulo en grados y como traslación en
  el centroide de las coronas;
- el suelo por diente;
- de cada camino, su rms, su solapamiento, su confianza y los motivos de revisión.

## 4 · Condiciones de validez y lectura

- **V1.** POST, registrado por este procedimiento, reproduce el `reg.ct_to_ios` de
  `run-5-modelo` a menos de 0,01 mm en sus vértices de corona. Si no, el procedimiento no es
  el de la ejecución de referencia y la medida no la describe.
- **V2.** El suelo del par principal tiene una mediana ≤ 0,2 mm.

**Es descriptiva, sin aprobado ni suspenso.** Se lee contra tres referencias fijadas aquí:
- el vóxel del CBCT, 0,30 mm;
- el ε del registro intraoral↔CBCT, 1,5 mm;
- la comprobación corona→esmalte de run-5: posteriores 0,2–0,6 mm, incisivos y 26 a
  1–2 mm.

**Lo que la medida puede decir:** cuánto varía la pose del CBCT entre dos escaneos de la
sesión PREVIO, pieza por pieza, en las piezas legibles. **Lo que no puede decir:** de dónde
viene el error de 1–2 mm que run-5, registrado con POST, muestra en los incisivos y el 26.
- Precisamente en esas piezas PREVIO difiere más de POST: 1,05 mm en el 11 y 0,80 en el 26,
  frente a 0,26–0,53 en el resto.
- La transferencia solo cubre allí el 18–29 % de la corona.
- El suelo del par sube a 0,34 mm.

Con las cifras de la exploración, el 11 y el 26 saldrán no legibles. Se escribe antes de
ejecutar, para que no parezca una decisión tomada a la vista del resultado.

**Lo que no se hará:**
- usar esto para ajustar el registro de ningún caso que luego se puntúe con puntos;
- cambiar el par, el procedimiento o los grupos después de ver un resultado;
- ejecutar más de una vez, salvo que una ejecución aborte antes de escribir resultados.
  El script no muestra ningún número de la medida antes de escribirlo, y comprueba V1 antes
  de registrar ningún otro escaneo, así que un fallo de V1 aborta sin resultados.

Código: [`scripts/consistencia_registro.py`](../../scripts/consistencia_registro.py).
Se ejecuta con `--par previo,repetido --par post,vis`: A = PREVIO y B = ESCANEADO PREVIO en
el par principal.

### Enmienda del 2026-11-19, antes de ejecutar

Una revisión del script y del protocolo, hecha antes de registrar ningún escaneo salvo POST
(V1), encontró nueve defectos. Se corrigieron todos antes de la ejecución. **V1 ya se
comprobó en la revisión: POST reproduce run-5 a 1,8·10⁻¹⁴ mm.** Lo que cambió:

- **La lectura se acota.** El par principal no puede hablar del error de run-5 en incisivos
  y en el 26 (§4). Se añade la regla de piezas legibles.
- **Las etiquetas se limpian** como en el pipeline.
- **V1 va primero** y aborta sin resultados.
- **Ningún número se muestra antes de escribirse.**
- **La distancia es exacta también junto a triángulos largos.** La primera versión fallaba en
  3 de cada 3000 puntos del modelo Visualization, por hasta 0,11 mm.
- **La tabla de §2 usa el procedimiento y la dirección fijados.**
- **La afirmación del 2,4 % se sustituye por lo medido.**
- **El caso de cada escaneo se crea con un enlace duro**, para que no quede escrito el nombre
  del fichero del proveedor.

## 5 · Resultados

Ejecución única: `data/processed/caso-agosto/consistencia-registro-1/`, commit 126d83c, árbol
limpio. Verificada por tres revisiones independientes. Una recalculó la medida sin el
script; otra contrastó cada registro con la imagen; la tercera hizo controles sintéticos.

**Lo que salió, tal como estaba previsto medirlo:**

| | Par principal (PREVIO → ESCANEADO PREVIO) | Par secundario (POST → Visualization) |
|---|---:|---:|
| V1 (POST reproduce run-5) | 1,8·10⁻¹⁴ mm ✓ | — |
| Suelo directo (V2) | 0,063 mm ✓ (p95 0,59) | 0,11 mm (p95 0,53) |
| Piezas legibles | 12–16, 21–25, 27 (el 11 y el 26 no) | 11–15, 21–25, 27 |
| Discrepancia en piezas legibles | **2,14 mm** (p95 2,74) | 2,20 mm (p95 3,67) |
| Anteriores / posteriores | 2,27 / 1,96 mm | 2,23 / 2,12 mm |
| Diferencia rígida | 3,8° · 1,59 mm en el centroide | 7,0° · 1,86 mm |

La aritmética es correcta:
- una copia idéntica de POST da 1,5·10⁻⁸ mm;
- un recálculo independiente da 2,138 mm;
- los cuatro registros usan el mismo campo del CBCT, con un solo blob en el almacén.

**Desviación descubierta después de ejecutar: el suelo no era el que se fijó.** El protocolo
tomó como suelo el registro directo entre escaneos (0,063 mm). Ese número acota solo un
tramo de los dos caminos. El suelo que importa es la variabilidad del propio registro
contra el CBCT **con el mismo escaneo**, y no se midió antes. Se midió después, cambiando
solo la semilla de la submuestra de 4.000 vértices que usa el registro (20 semillas por
escaneo):

| Comparación | Vueltas de ≈180° | Discrepancia sin vueltas, mediana (RIC) |
|---|---:|---:|
| PREVIO consigo mismo, otra semilla | 53 de 190 | 1,00 mm (0,62–1,53) |
| ESCANEADO PREVIO consigo mismo | 75 de 190 | 1,85 mm (0,76–3,05) |
| PREVIO frente a ESCANEADO PREVIO | 139 de 400 | 2,31 mm (1,93–2,77) |

El valor de la ejecución (2,09 mm sobre todos los vértices) cae en el percentil 36 de la
distribución entre escaneos. Con este ruido, la medida **no puede** ver si cambiar de
escaneo añade error: la lectura de §4 no se sostiene, y se dice así en vez de repetir la
medida con otro número.

**Lo que sí queda establecido sobre el registro de este caso:**

- **Precisión de 1–3 mm y unos 4° sobre las coronas.** En una fracción grande de semillas
  el registro cae girado ≈180°. Depende de detalles arbitrarios: la semilla, el orden de los
  vértices (leer un STL movido los reordena) y el arranque desde la identidad.
- **El árbitro elige otro umbral de densidad según la semilla y el escaneo:** 1200 en POST,
  1400 en PREVIO, y 1600–1900 en algunas semillas. Por eso los dos caminos no registran
  contra el mismo objetivo.
- **El residuo no avisa.** Una vuelta da rms 0,679 mm, igual que una pose buena (0,664–0,680).
  El solapamiento sí avisa: 3–9 % en las vueltas frente al 13–16 % en las buenas, y todos
  quedan por debajo del 20 % del gate, con confianza 0.
- **Ninguna pose encaja todas las piezas a la vez.** Medido como distancia al esmalte (≥900):
  - PREVIO queda 0,7–1,2 mm por fuera en 21, 22, 23 y 26;
  - ESCANEADO PREVIO lo corrige desplazándose 1,4 mm hacia posterior y se hunde 1 mm en
    11, 12 y 24;
  - POST queda 1–2 mm por delante en 11, 21, 22 y 26.
- **La comprobación corona→esmalte de run-5 no distingue poses.** Es de un solo lado: un
  vértice hundido en el diente da ≈0 igual que uno sobre la superficie. En 11–15 puntúa
  igual dos poses separadas 2 mm.

**Consecuencia para el artículo:** el registro tal como está no sirve para afirmar nada por
debajo de unos 2 mm en este caso. Arreglarlo es el paso siguiente: que no dependa de la
semilla ni del marco del fichero, que detecte las vueltas y que lo elija un criterio que
discrimine poses. Después, esta medida se repite con otro número y su suelo correcto
medido antes.

## 6 · Corrección del 2026-12-31: por qué PREVIO y POST no tienen la misma forma

§2 dejó dos cosas sin saber: por qué los dos escaneos no casaban y de qué sesión es el CBCT. Se han
comparado los escaneos enteros, no solo las coronas, y todo apunta a lo mismo: **entre PREVIO y POST
cambiaron las coronas de arriba, y el CBCT es de después.**

| Se lleva un escaneo sobre el otro | Queda a menos de 0,1 mm | Trozo seguido más grande |
|---|---:|---:|
| PREVIO y ESCANEADO PREVIO con POST, arcada de abajo | 44 y 41 % | 36 y 34 % |
| PREVIO y ESCANEADO PREVIO con POST, encía y paladar de arriba | 51 y 57 % | 39 y 29 % |
| PREVIO y ESCANEADO PREVIO con POST, arcada de arriba entera | 23 y 21 % | 7 y 8 % |
| Referencia: dos escaneos de la misma sesión, o uno y su modelo cerrado | 34–54 % | 18–47 % |
| Referencia: dos personas distintas | 6–18 % | 1–8 % |

- **Es la misma boca.** La arcada de abajo, la encía y el paladar son los mismos en las dos sesiones.
- **Lo que cambia son las coronas de arriba.** Con las dos arcadas puestas una sobre otra, del 16 al 25 la
  superficie queda a 0,4–0,8 mm de mediana. En el 11 y el 26, más de la mitad de la corona no tiene nada a
  menos de 1 mm. En el 17 y el 27 el cambio, 0,2–0,3 mm, no se distingue del que sale al comparar POST con
  su modelo cerrado.
- **El CBCT es de después.** Con el registro nuevo, POST deja fuera de su sitio 1 de 14 coronas; PREVIO y
  ESCANEADO PREVIO, 8 cada uno. El CBCT tiene además metal junto a 12–14 y 21–27.

Es un ajuste rígido y la parte de la superficie que coincide. El programa no está en el repositorio.

**Lo que cambia:**

- Las filas de PREVIO y ESCANEADO PREVIO de §5 registran contra el CBCT unas coronas que ya no estaban.
  Sus cifras, también los **1–3 mm**, no son la precisión del registro en este caso.
- Que ninguna pose de PREVIO encaje todas las piezas a la vez (§5) tiene ahora una explicación sencilla.
  Que POST quedara 1–2 mm por delante en 11, 21, 22 y 26 no se explica así. Con el registro nuevo la pose
  cambia 3,0 mm y encajan 12 de 13 ([`registro-por-bordes.md`](registro-por-bordes.md), §3).
- La fila de POST y Visualization de §5 no compara dos escaneos: el modelo cerrado sale de POST. Sus
  2,20 mm son solo lo que se movía el registro.
- Los 0,452 mm de [`registro_ios_cbct.py`](../../scripts/registro_ios_cbct.py) también son de PREVIO, así
  que no son lo mejor que se puede registrar esta boca. De ahí salió el margen de 1,5 mm <!--const:EPSILON_IOS_CBCT_MM-->
  ([ADR 004](../architecture/004-fusion.md), §2.6), que no cambia: dice a partir de qué error el resultado
  ya no sirve.
- El protocolo del registro anatómico tomaba ese par como medida primaria. Si se retoma, necesita otro.

**Lo que no cambia:** el registro de entonces era inestable. Con POST, que sí corresponde a ese CBCT, daba
la vuelta en 7 de 20 semillas ([medida 3](registro-navaja-arranques.md), §9.2), y en el resto la pose se
movía 0,3–2,1 mm ([dispersión con la semilla](registro-dispersion-semilla.md), §9.3). Desde el 2026-12-31
el registro por defecto es otro ([`registro-por-bordes.md`](registro-por-bordes.md)).
