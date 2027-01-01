# Dudas sobre la norma UOS 0.4

Cada sitio en el que la norma no dice algo que hizo falta, lo dice de dos formas o no se entiende. De cada uno: dónde
está, qué se decidió y por qué. Las reglas se escribieron y se probaron antes de abrir ningún caso; lo que cambió después
está en [Lo que cambió al ver los casos](#lo-que-cambió-al-ver-los-casos).

## De qué dudas depende cada veredicto

| Casos | Sale | Con la otra lectura | Duda |
|---|---|---|---|
| c01 | error | aviso | [1](#1-un-registro-puede-nombrar-un-marco-que-no-está-declarado) |
| c03, c08, c18 | aviso | válido | [2](#2-qué-avisos-son-de-rutina) |
| c06 | aviso | error | [5](#5-una-versión-menor-posterior-antes-de-la-10) |
| los 17 que traen `views.json`, también c02, c13 y c19 | — | error | [3](#3-viewsjson-y-los-sidecars-están-declarados) |
| los 15 con la clínica en la capa 2 y sin `derived_from`, también c02, c13 y c19 | — | error | [4](#4-la-capa-2-sin-derived_from) |

Los otros 14 errores (c04, c05, c07, c09–c12, c14–c17, c20–c22) no dependen de ninguna: en cada uno hay un defecto y una
fila de §13.3 que lo nombra.

## Las que cambian un veredicto

### 1. Un registro puede nombrar un marco que no está declarado

**§3.2, §4.1, §13.3 (15).** §4.1 dice que `frames` lleva «every coordinate frame named in the case». §3.2 solo obliga a
que llegue al canónico el marco que nombra un *asset*. Ninguna comprobación habla de un registro que nombra un marco
que no está en `frames`.

Se decidió que es un **error** de la 15: §3.2 trata los registros como aristas «over the set of frames», y una que sale
de ese conjunto es una contradicción interna, que es como §1.4 define un error.

Solo afecta a **c01**: es c19 con un registro añadido, `reg.ct_to_ios`, desde `frame.ct_001`, que no está declarado y que
ningún asset usa. Leyendo la 15 al pie de la letra no habría error, y quedaría el aviso de registro provisional (16). Es
el veredicto menos seguro de los 22. Falta una frase en §3.2: si los dos marcos de un registro tienen que estar declarados.

### 2. Qué avisos son de rutina

**§1.4, §13.3.** La norma tiene una sola clase de aviso. No distingue el que sale en todos los contenedores del que dice
algo de este. Peor: los dos «canonical examples» de §1.4 son uno de cada, el original referenciado (sale siempre, §3.4.3)
y el registro sin revisar.

Se decidió que es de rutina lo que ya le saldría a `valid.uos` (apéndice C): originales fuera (6), sin propósito (17e) y sin
convenio anatómico (17n). También la falta de `views.json` (14), lo que se resume al final (21) y las fuentes sin resolver
de la extensión de fidelidad. Todo lo demás cambia el veredicto a aviso. Con eso:

- **c03**: el volumen no está en `applied_to` (17e), el registro no dice para qué sirve (17n) y no hay escena (21).
- **c08**: una inferencia con la procedencia sin resolver (17f) y sin `clearances` (17n).
- **c18**: registro provisional (16) y tres assets de capa 3 sin `clearances` (17n).

Haría falta una columna en la tabla de §13.3, o dos códigos distintos.

### 3. `views.json` y los sidecars, ¿están declarados?

**§2.3, §4, §13.3 (17g), §14.5.** «What is not declared here cannot be in a `.uos`», y 17g da error por cada entrada que el
manifiesto no declara. Pero ningún sitio dice cómo se declara `views.json`, y §14.4 la deja reescribir sin más, lo que no
cuadra con un asset, que es inmutable.

Se decidió no exigirlo para `views.json` (ruta reservada, con comprobaciones propias), para `provenance/chain.json` (9 y 11)
ni para `provenance/signatures/` (la 12 manda avisar). Los 17 casos que traen `views.json` la traen sin declarar, incluido
c19, cuyo manifiesto es el del apéndice C: al pie de la letra, no habría casi ningún contenedor válido.

Con los sidecars pasa algo parecido. §14.5 dice «declare both as assets» y en los casos ninguno lo está: solo los nombra
`sidecar_uri`. Se dan por declarados, pero entonces **ninguna huella da fe de ellos**. Se puede cambiar `color_gain`,
`grey_range` o `corrections` sin que nada lo note, salvo el CRC del ZIP. Es lo que pasa en c12 y c14: su manifiesto es
idéntico al de c08 y al de c18, y lo que cambia es un sidecar.

### 4. La capa 2 sin `derived_from`

**§13.3 (17c), §3.1, §8, apéndice C.** «Layer 2 declares `derived_from`», y es un error. El apéndice C imprime un manifiesto
que «a validator actually accepts», con `asset.clinical` en la capa 2 y `derived_from: []`.

Se decidió exigir que no esté vacío, salvo en `clinical/observations.json`: ahí cada valor declara lo suyo (17d). Al pie de la
letra serían error 15 de los 22, también `valid.uos`. Habría que decir si «declares» admite la lista vacía y, si la admite,
para qué sirve 17c: una escena sin origen también pasaría.

De paso: §8 titula «why layer 1», el propio fichero dice `layer: 1`, y el manifiesto le pone 2.

### 5. Una versión menor posterior, antes de la 1.0

**§15.1, §15.2, §13.3 (orden de la 4).** §15.1: antes de la 1.0 «no compatibility is promised», y abrir otra menor da «a
plausible wrong answer». §15.2 y §13.3: una menor posterior se lee sin tener en cuenta lo que no se conoce, y hay que decirlo.

Se decidió leerla y avisar, porque lo piden dos reglas con MUST y §15.1 no llega a decir que se rechace. **c06** declara 0.99 y
queda en aviso. Si se rechaza, es un error. Una versión mayor, o una menor anterior a la 0.3, se rechaza con error, aunque
la norma dice «refuse» y no que el contenedor esté mal.

## La norma dice dos cosas

6. **El esquema y el contrato** (§1.5, §13.3: 3 y 4). Si el manifiesto no valida contra el esquema es un aviso (3); si no
   encaja en el contrato, un error (4). Quien no tiene la implementación solo tiene el esquema, así que para él son lo mismo.
   Cada fallo del esquema se cuenta como error de la 4.
7. **17h no la comprueba el esquema.** Dice que lo de `external` y la dirección de contenido «is enforced by the schema, not
   by the algorithm». El esquema publicado no tiene ninguna condición entre `external`, `uri` y `sha256`. Quien se fíe
   de esa frase no lo comprueba. Se hace a mano, dentro de la 4.
8. **Las fechas** (§4.8, §4.20). `consent.obtained` es `date-time`, RFC 3339, y el ejemplo de la norma escribe `"2026-08-01"`.
   Se admite una fecha sola y se dice, sin cambiar el veredicto.
9. **`locators`** (§4.2). La tabla dice `string`; el esquema, una lista de objetos. Además, ninguna tabla describe
   `Locator`: `value` y `note` solo están en el esquema.
10. **El sidecar del sidecar** (§13.3 17f, §14.5). 17f pide `sidecar_uri` en *todo* asset de `derived/`, y §14.5 pide declarar el
    sidecar como asset de `derived/`. Juntas no se pueden cumplir. Un asset que es el sidecar de otro queda exento.
11. **Segmentaciones en otro formato** (§13.3 17j). `derived/seg_*` con otro `dtype` es un error, y un `derived_seg` «in another
    format» se acepta con aviso. ¿Y un `derived/seg_x.nrrd`? Error si declara un `dtype` distinto; aviso si no declara ninguno.
12. **Un registro de capa 3** (§4.3, §3.2, §9). La tabla dice que `regulatory` es para el que «was produced by a model»; §3.2, que
    es de la capa 2; §9, que nada fuera de `derived/` declara la 3. No se dice nada, porque la 17 habla de assets.
13. **`quarantined`** (§4.17). No se define en ningún sitio. El texto pide `deidentification` a `pseudonymized` y
    `anonymized`; la tabla y 17e, a todo lo que no sea `identified`. Se siguió 17e. Al pie de la letra, un caso en cuarentena
    puede ser `UOS-Distributable`.
14. **`uos_version`** (§4.1, apéndice A). Hay que mirarla «before anything else» y el apéndice A la usa para reconocer el
    fichero, pero la tabla le da un valor por defecto y el esquema no la exige. Si falta, se lee como 0.4.
15. **Extensión exigida que no se conoce** (§12, §13.3 19). §12 dice «MUST refuse» y la 19 solo avisa. `validar` avisa y `leer` no
    da ningún valor.
16. **El umbral de ocupación** (§5.3, §5.6). El texto pide `occupancy` y `subsampling.method` como dos claves; el ejemplo mete la
    primera dentro de la segunda. Se buscan las dos formas.
17. **`clearances`** (§9.1, §18). «Everything inferred ships as `investigational`», y en c18 tres de los seis assets de capa 3
    (`field_fit`, `appearance` y `clinical_020`) no traen ninguno.
18. **Referencias y números.** La tabla de comprobaciones está en §13.3, y §13.2 se queda en una frase. §14.1 cita «section
    12.3». El apéndice C dice «three assets» y son cuatro. Los códigos 20 y 21 significan dos cosas cada uno: unidades o
    pérdidas, niveles o procedencia.

## Falta un dato

19. **Tolerancias.** La norma da 2·10⁻³ para la rotación y 10⁻³ para 15b. Estas son inventadas:

    | Qué | Dónde | Valor |
    |---|---|---|
    | La matriz del nodo es la del registro | 17m, «within tolerance» | 10⁻³ por coeficiente |
    | Cuaternión unitario | 17i | la norma, a 10⁻² de 1 |
    | `up` paralelo a la mirada | 17k | seno del ángulo < 10⁻³ |
    | `fov` «in a sane range» | 17k | de 5 a 120 grados |
    | Última fila de la matriz | 15 | 10⁻⁶ |

20. **Las etiquetas del sidecar** (§13.3 17f). Tienen que ser códigos ISO 3950, y la norma no dice en qué clave van ni cómo.
    Ver más abajo.
21. **`source_positions_sha256`** (§13.3 17j). Solo sale en esa fila. Faltan la clave donde va (en los casos,
    `encoding`), los bytes exactos (se tomó el accessor tal como está guardado, sin huecos, y cuadra) y qué se hace si
    el origen es un `.ply`, que no tiene `POSITION`.
22. **Qué asset indexa una segmentación** (§9.1, 17j). «The source asset», en singular, y `source_assets` es una lista;
    `encoding.indexes` lo dice en texto libre. Se usa `<layer>` si el nombre es `seg_gaussians.<layer>.bin` y, si no, el primer
    origen que se pueda contar.
23. **La extensión de fidelidad** (§3.1, 20 y 21). Sus reglas están en `docs/spec/uos-fidelity-provenance-v1.md`, que no viaja
    con la norma. Con las tres frases de §3.1 se decidió que es error:
    - una pérdida de un origen que falta o no es igual en `inherited_losses`;
    - un ciclo en los orígenes, o que `sources` y `derived_from` no coincidan;
    - un asset que sale de la capa 3 y no lo es;
    - `verified` sin evidencia, o una evidencia sobre un asset que no está declarado.

    Falta saber cuál de esas es aviso y cuál error.
24. **Valores que solo están en el esquema.** Los de `occlusion` (`articulator` no sale en el texto), `fit_for`
    (`guided_surgery`) y `clearances.status`.
25. **La ficha dental** (§8.1, apéndice D):
    - Los valores de `author` no están en ninguna parte. Se admite cualquier palabra en minúsculas.
    - `reviewed`: el texto dice que el texto libre lo «declare» y la tabla no lo exige. Si falta, cuenta como no revisado: aviso.
    - Los campos «kept in the manifest», ¿pueden ir en una entrada? Se decidió que no.
    - Una respuesta ancha y otra concreta que se contradicen, como `absent` en toda la arcada y 6 mm en un diente. Solo está
      definido para los campos de texto que se repiten.
    - `target.image` es «a number» y su tipo es texto. Se pide un texto con un número.
    - Los avisos nombran «campos» que no están en la tabla de campos: `observed`, `reviewed` y `author`.
    - `vocabulary` y `notices`, ¿son obligatorios? Se decidió que no.
26. **Hallazgos sin número.** Hay que dar un código a cada uno (§13.3) y no lo tienen: los nombres de entrada de §2.1 (se
    puso 17g), un fichero que no es un ZIP (1), una extensión desconocida en `extensions_used` (19), una fecha mal escrita (4) y
    un id de asset repetido (4).
27. **`UOS-Distributable`** (§13.1). «Consistent with the payload», ¿incluye que un volumen no esté en `applied_to`? Se
    decidió que no, porque es un aviso. Un localizador que identifica sí lo impide (§3.4.3), y no está en la lista de §13.1.
28. **El empate entre caminos** (§3.2). «The ascending sequence of registration ids» no dice desde qué extremo se escribe la
    secuencia. Se escribe desde el marco del asset.
29. **Un volumen referenciado sin `parts`** (§3.4.2, §6, 7). Un directorio se reconoce porque lleva `parts`, y la 7 pide que no
    esté vacío, así que nunca fallaría. Se trata como directorio todo volumen referenciado, y sin `parts` es un error.
30. **«A case that could have one»** (17n, `occlusion`). Se avisa si hay algún asset `mesh_gs_scene`, porque §4.21 dice que el
    de una arcada también contesta.
31. **Un contenedor sin escena** (§13.1). `UOS-Core` es «the floor» y no se dice qué pasa por debajo. Se avisa. Es c03.
32. **`null` donde se espera un valor** (§9.1, §5.6, §10). En `error` está dicho que `null` es un error. No lo está en
    `model_output`, `corrections` ni `grey_range`, donde también se rechaza. En una vista, `null` cuenta como que no está.
33. **JSON con claves repetidas.** Dos lectores pueden leer manifiestos distintos, igual que con los nombres de entrada
    repetidos. No se comprueba.

## Lo que la norma pide y ninguna comprobación mira

«Conforme» se define por la tabla de §13.3. Lo que la norma exige o da por hecho en otro sitio, y la tabla no mira, sale
como observación y no cambia el veredicto:

- Toda capa de gaussianas que no sea de la 3 cuelga de la escena, y ninguna de `derived/` lo hace (§5.2).
- El perfil `uos-twin/1.0` lleva su umbral de ocupación (§5.3).
- El volumen trae su sidecar (§6.1). `origin_mm` y `value_range` a `null` van «with a warning», y no se dice quién avisa.
- La escena declara el original del que sale (§5.1). Solo se ve si se declara de la capa 2.
- El marco y `n_primitives` del descriptor son los de la capa (§5.6).
- La visita de un asset está declarada (§3.3, §14.3). Para las vistas sí hay comprobación. Esto no se avisa.
- Los ids de marcos y registros no se repiten (§4.3, §4.4). `handedness` y las unidades de los demás marcos (§3.2).

Al revés, `mode`, `kernel` y `colorSpace` de un splat (§5.4) no están en 17i y se cuentan como error, porque sin ellos no
se sabe leer lo que 17i comprueba.

## Para leer los valores

Salen de c18. c14 es el mismo caso con un defecto en `field.gs.json`.

| | c18 |
|---|---|
| `centro_mm` | (−2,2; 22,0; 3,3) |
| `gris_field` | 1400,0 |
| `gris_field_fit` | 1400,0 |
| `color_diente_11` | (0,7843; 0,7255; 0,6353), que es (200, 185, 162) sobre 255 |

34. **La fórmula de una gaussiana no está escrita** (§5.6). No se dice si `density` es la altura del pico o la integral. Se
    dedujo que es el pico, porque solo así sale el 1,97 del texto: `Σ ρ·exp(−m²/2)`.
35. **¿Con corte a 3σ o sin él?** §5.6 dice que el ajuste es «what all the Gaussians add up to»; §5.4.1, que los splats se cortan
    a 3σ. Se suman todas. En c18 cambia el resultado: **1400,0** sin corte y **1386,6** con él.
36. **El orden del cuaternión en un `.ply` de UOS** no está en la norma. §5.4.1 da (w,x,y,z) para el 3DGS de siempre y
    (x,y,z,w) para glTF. Se usó el primero, que es el que dicen el descriptor y un comentario del fichero, en texto libre. En
    c18 todas las rotaciones son la identidad, así que equivocarse no se nota.
37. **El color de un diente en la capa de apariencia** no se define. §5.4.1 da el de una gaussiana. Se tomó la mediana por canal
    de las que llevan el código 11, porque §3.1 habla de medianas. En c18 las 48 tienen el mismo color.
38. **`CIELAB` sin su blanco** (§9.2). `derived/clinical_020.json` dice (76,0; 1,5; 13,5) para ese diente. El color de la apariencia
    da (75,8; 1,6; 13,6) con D65 y (76,0; 2,7; 13,8) con D50, así que será D65, pero hay que adivinarlo.
39. **El rango de gris viejo** (§5.6). Está en un comentario del `.ply` «called `hu_range`», sin decir cómo se escribe. Se toman los
    dos primeros números que le siguen. Ningún caso lo usa.
40. **Un contenedor que no es válido** (§1.4). No se puede presentar como válido, y no se dice si se puede leer. `leer` da lo que
    se puede y lo advierte en `notas`.

## Lo que cambió al ver los casos

- **Las etiquetas** (duda 20). Se suponía una lista, o un objeto con los códigos por clave. En los casos es
  `"labels": {"present": [...], "n_labelled": …, "n_total": …}`, y la primera pasada daba error en los seis que lo traen
  (c05, c08, c12, c14, c18 y c22). La regla es la misma, que sean códigos ISO 3950 o 0; cambió dónde se buscan. Con eso
  c08 y c18 pasaron de error a aviso.
- **El gris de c14.** Su descriptor dice `sum` y su perfil es de los que se leen por `sample`. La primera versión hacía caso al
  descriptor y daba 2882,9, fuera del rango de 300 a 2000. Ahora da `null` y lo explica. El veredicto no cambia: ya era error.

Y dos cosas que se vieron y no se tocaron:

- **c01** es c19 con un registro provisional añadido, y eso hace pensar que lo que se quería probar era el aviso. La regla de
  la duda 1 se queda como estaba, porque en la norma no hay nada nuevo que la cambie.
- **El aviso 14** se puso de rutina porque el manifiesto del apéndice C no nombra `views.json`. c19 tiene ese manifiesto y sí la
  trae, con la lista vacía, así que la razón era mala. No cambia ningún veredicto: los cinco casos sin ella ya tienen otro
  aviso o un error.
