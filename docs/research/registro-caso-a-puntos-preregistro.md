# Pre-registro: TRE del caso A con puntos anatómicos

> **El código se quitó el 1 de enero de 2027** y está en el commit
> `0146eba08b5c95d280fb585d42d2269d148c507c`.
>
> ⚠️ **2026-12-31: sin efecto.** No llegó ningún punto, y el escaneo del caso A
> [no encaja en ese CBCT](dataset-noviembre.md#6--el-escaneo-de-arriba-no-era-el-de-ese-cbct):
> medir su error no diría nada del registro. El error se mide ahora en
> [pacientes simulados](registro-simulado.md).

**Fecha:** 2026-11-20. **Estado:** fijado **antes de recibir ningún punto**. A la fecha de
este commit no se ha enviado el encargo a nadie y la carpeta de anotaciones está vacía.
Enmendado el 2026-11-28 (§5.1, §10 y §11), también antes de recibir ningún punto.

Este documento fija qué se va a medir con los puntos anatómicos del caso A, contra qué
registros, con qué comandos y qué se podrá concluir. Se escribe antes porque lo que se usa
para elegir deja de valer para medir: si esto se decidiera después de ver los puntos, el
TRE resultante estaría elegido con ellos.

Protocolo de marcado: [`uos-protocolo-puntos-anatomicos.md`](../spec/uos-protocolo-puntos-anatomicos.md).
Contexto: [`registro-anatomico.md`](registro-anatomico.md), §7 a §9 y §11.

## 1 · Qué pregunta contesta

El registro anatómico del caso A sale **vetado por cobertura** (C = 0,43 frente a un mínimo
de 0,5; [`registro-anatomico.md`](registro-anatomico.md) §8.2). Sin verdad no se puede
saber si es un registro malo o una guarda mal calibrada para series reales. Los puntos
marcados por personas son la única referencia independiente disponible para este caso.

Pregunta secundaria: el fantasma muestra un sesgo vertical hacia la raíz de 0,4–4,4 mm
cuando la encía etiquetada entra en la banda (§11), y el veto no lo ve. La componente
vertical del TRE es la única medida del caso real que puede mostrarlo.

## 2 · Datos que se marcan

- **Caso A, arcada superior.** Serie CBCT `c1bd42bdd9d7`: 301 cortes de una adquisición
  con huecos (paso mediano 0,15 mm, salto máximo 6,15 mm). Las cabeceras no tienen ninguna
  etiqueta identificable con valor; comprobado con `scripts/inventario_series_cbct.py`
  sobre el ZIP de envío, que escribió el inventario sin necesitar
  `--permitir-identificables`. Salida guardada en
  `data/processed/puntos-anatomicos/inventario-zip/` (`inventario.json`, SHA-256
  `a76c51556608a80d5a5e23c79cb2fda1b1dd352a61ce1014c3794c23fcb67e39`).
- **Cortes reales en la zona de las coronas** (altura en mm, la que muestra Slicer en la
  vista axial), los mismos que lista la guía y comprobados hoy contra las cabeceras:
  24,94 · 25,09 · 26,29 · 27,19 · 27,64 · 27,94 · 28,54 · 28,84 · 28,99 · 29,29 · 29,89 ·
  30,94 · 31,09 · 31,39 · 31,84 · 32,14 · 32,59.
- **Paquete preparado para el envío** (`data/processed/envio/`), el mismo para las dos
  observadoras:

  | Fichero | SHA-256 |
  |---|---|
  | `caso-A-puntos.zip` (304 ficheros: `cbct/`, `escaneo-superior.stl`, guía ES/EN en PDF) | `1f94159a0dcd59b524e9e1be7c550a8990e9bcde1d5e24695b896eb8c0555fe4` |
  | `escaneo-superior.stl` | `abca87e971dab2d6a49d60edfe7f73f95ce62410603df86e72373a8c874197cb` |
  | `instrucciones.pdf` | `f1c422dca14f31910e66f52c56568ede4cbf32c47d3610dd846089459ecbbfe7` |
  | `instructions-en.pdf` | `dad88c930c272012499b9c9829053d7818e03a49d1c252ddb7ff5abd1d74b449` |

  El contenido del ZIP coincide fichero a fichero con los ficheros del paquete que incluye
  (los `.md` de la guía no van). Los nombres internos van por papel; ninguno es el del
  fabricante.

## 3 · Observadoras

- **Dos observadoras independientes**, especialistas que ya conocen 3D Slicer. Sus
  nombres no constan en el repositorio: aquí son la observadora 1 y la 2. Si aceptan,
  aparecerán con su nombre en los agradecimientos del artículo, **nunca como autoras**.
- Cada una marca **sin ver los puntos de la otra ni hablarlo con ella** hasta haber
  entregado, y marca el CBCT y el escáner en sesiones distintas.
- Ninguna ve la superposición que calcula el programa.
- Cada una entrega en su propia carpeta (`anotaciones/<observadora>/cbct.mrk.json` y
  `escaner.mrk.json`). Al recibir cada entrega se anota su SHA-256 y la fecha, antes de
  ejecutar nada.
- **No se ejecuta la puntuación hasta tener las dos entregas**, o hasta que el usuario dé
  por cerrada la espera, anotándolo con fecha en este documento. Con una sola entrega se
  informa su TRE como **no conforme al protocolo**, que exige dos observadores: sin suelo
  entre observadoras, sin la lectura de §7 y sin veredicto sobre el veto.

## 4 · Registros que se puntúan

Los dos, con los mismos puntos y en la misma ejecución de la puntuación. Se informan los
dos sea cual sea el resultado.

**R1 · Registro por cortes, `run-6`** (`fusion_agents.por_cortes`, el camino `auto` en una
serie dispersa). Es un artefacto ya generado; se puntúa tal cual.
- Código: commit `57eb021f7b74f2b174449d4f9ca279507a691369`, árbol limpio (su
  `run-record.json`).
- Contenedor: `data/processed/verification-20261109/series-c1bd42bdd9d7/run-6/export/another_patient.uos`,
  SHA-256 `239e258e077d7b53a561740d67d8188705992dd00a3e992f38b5d05819f8034a`.
- Registro: `reg.ct_to_ios`.
- Comando con que se generó:

  ```
  uv run python scripts/caso_completo.py \
      --caso <caso A> \
      --cbct data/processed/verification-20261007/input/series-c1bd42bdd9d7 \
      --salida data/processed/verification-20261109/series-c1bd42bdd9d7/run-6 \
      --semilla 0 \
      --fdi data/processed/fdi-votada/another_upper/etiquetas_upper.npy \
      --ajusta-campo --gs-apariencia data/processed/gs-escaner-full --entrena-apariencia \
      --lado-foto <foto 1>=11 --lado-foto <foto 2>=16 \
      --margen-gingival aplica
  ```

  La ruta del directorio del caso y los nombres de las fotos están literales en el
  `run-record.json`; aquí no se copian.

**R2 · Registro anatómico** (`fusion_agents.anatomico`, rama `feat/registro-banda-escaner`).
- Código: HEAD de la rama, `543e28952ff6d24cfe993c6fc1a2910731a27f71`.
- Huellas (`uv run python scripts/precision_registro.py --huellas` en ese commit):
  - `huella_constantes` `6e0a24b30e59f5813b09fcd2b445a2a3fb2426230e9979026d06e9cd07ff2b68`
  - `huella_protocolo` `b4a345e95b24b8c20ee36aec167aed1510f37dffef0c7b144e65b581e4bacfef`
- Comando: el de R1 con `--registro anatomico` y otra salida, desde una copia limpia de ese
  commit:

  ```
  systemd-run --user --scope -q -p MemoryMax=5G -p MemorySwapMax=0 \
  uv run python scripts/caso_completo.py \
      <los mismos argumentos que R1, salvo --salida> \
      --registro anatomico \
      --salida data/processed/verification-20261120/series-c1bd42bdd9d7/anatomico-543e289
  ```

- Su `run-record.json` tiene que decir `git_head` = `543e289…` y `git_dirty: false`;
  `--huellas` tiene que dar los dos valores de arriba; tiene que existir `registro.json`
  (solo lo escribe el camino anatómico) y el informe de registro no puede llevar la clave
  `sin_anatomico`, que es la que deja el orquestador cuando cae al ICP de siempre. El
  `.uos` dice `icp_surface` en los dos casos y no sirve para distinguirlos. Si algo de esto
  falla, el contenedor no es R2.
- **R2 se ejecuta y su `.uos` se anota aquí con su SHA-256 antes de abrir ninguna
  entrega.** Si la ejecución falla por memoria u otra causa, se repite una sola vez con el
  mismo límite y se informa.
- El método no tiene azar (§2 de `registro-anatomico.md`): la semilla solo afecta a la
  apariencia, que no interviene en el registro. Lo que se puntúa es `reg.ct_to_ios`.
- El registro vetado se escribe igual en el contenedor, con confianza 0 y el motivo en la
  puerta humana: se puntúa **esa** pose, la que el método devuelve.
- Si la ejecución no reproduce el veto de §8.2 (C = 0,43), se declara la diferencia y se
  puntúa lo que salga; no se repite hasta obtener el valor esperado.

**R2, ejecutado el 2026-11-20, 13:03–13:25.** `run-record.json`: `git_head` `543e2895…`,
`git_dirty: false`. `registro.json` existe, con `method` `fusion_agents.anatomico` y
`constants_sha256` igual a la `huella_constantes` de arriba; no hay `sin_anatomico`.
Contenedor `data/processed/verification-20261120/series-c1bd42bdd9d7/anatomico-543e289/export/another_patient.uos`,
SHA-256 `c84b978db2b83bd62c8268be05df44d0a05d5c9ed4d47af359833494fcc15b50`.
**Diferencia declarada:** la búsqueda queda vetada, como en §8.2, pero el motivo dice
cobertura 0,50 (mínimo 0,5) y no 0,43. No se ha investigado ni se repite: se puntúa esta
pose.

**R2b · Registro anatómico con el filtro de inclinación** (§11.1 de `registro-anatomico.md`).
Añadido el 2026-11-20 a las 13:05, **antes de enviar la petición y sin ninguna entrega**. El
filtro deja de emparejar las caras de banda más inclinadas que la pared de su corona, que en
el fantasma corrigen el sesgo hacia la raíz de §11. R2 no cambia y se sigue puntuando tal
cual: R2b no lo sustituye.
- Código: `00887406…` de la misma rama (`git rev-parse 0088740` da el hash completo).
- Huellas (`--huellas` en ese commit):
  - `huella_constantes` `c2c75645343a866384487a963a3fee8818e520f60756b6254b97e5448d0233f9`
  - `huella_protocolo` `b4a345e95b24b8c20ee36aec167aed1510f37dffef0c7b144e65b581e4bacfef`
- Comando: el de R2 desde una copia limpia de `0088740`, con salida
  `data/processed/verification-20261120/series-c1bd42bdd9d7/anatomico-0088740`.
- Las mismas comprobaciones que R2 (`git_head`, `git_dirty: false`, huellas, `registro.json`,
  sin `sin_anatomico`), y el mismo requisito: su `.uos` se anota aquí con su SHA-256 antes de
  abrir ninguna entrega.
- La misma regla de lectura que R1 y R2 (§7). **R2 frente a R2b no elige nada**: que uno
  cumpla y el otro no se informa como resultado de este caso, no como motivo para encender
  el filtro por defecto. El margen del filtro se eligió viendo el fantasma, y el filtro tiene
  un límite medido (coronas de 4 mm con la franja de referencia contaminada) en el que no
  quita nada.
- **R2b, ejecutado el 2026-11-22, 14:00–14:46** (el 20 se lanzó a las 13:25 y se paró en el
  corte antes de terminar; aquella salida parcial se borró). `run-record.json`: `git_head`
  `0088740f…`, `git_dirty: false`. `registro.json` existe, con `method`
  `fusion_agents.anatomico` y `constants_sha256` igual a la huella de arriba; no hay
  `sin_anatomico`. Contenedor
  `data/processed/verification-20261120/series-c1bd42bdd9d7/anatomico-0088740/export/another_patient.uos`,
  SHA-256 `3bbd881602bd2b46e232835adec98a8c4124da0f4d6f8b9e6f7abac051c8d736`.
  Queda vetado, como R2: cobertura 0,48 (mínimo 0,5), frente a 0,50 de R2. Se puntúa esta
  pose.

**Secundario, no es un tercer método.** `--ajuste 16-mv,26-mv,13-c,23-c`, en la ejecución
de R1 (no depende del registro del contenedor), calcula un registro rígido con esos cuatro
puntos, su error en los demás y un *leave-one-out* sobre todos los puntos comunes. Dice si
un registro por puntos alcanzaría el criterio A1 en este caso; no se compara con R1 ni R2
para elegir.

## 5 · Comando de puntuación

Se ejecuta una vez por registro con las dos observadoras, la observadora 1 **siempre
primero** (la herramienta identifica cada fichero por su nombre, que es el mismo para las
dos), y otra vez por observadora, con un solo `--cbct-puntos` y un solo `--ios-puntos`,
para la sensibilidad de §6.

**Herramienta fijada.** Se puntúa con `scripts/tre_puntos.py` y `fusion_agents.tre` tal como
están en el commit de este pre-registro. Lo que §6 pide y la herramienta no da (agregados
por tipo de diente, componente vertical, U por punto) se añade en un script commiteado
**antes de abrir ninguna entrega**. Cualquier cambio posterior se declara y se informan los
resultados con las dos versiones.

**Convenio del STL, fijado sin mirar el registro.** Cada observadora declara si cargó el STL
como LPS o RAS. Antes de puntuar se comprueba con una prueba que no depende de ningún
registro: la distancia de sus puntos del escáner a la superficie del STL, en coordenadas del
fichero, tiene que ser < 0,5 mm con el convenio declarado. Si falla con el declarado y se
cumple con el contrario, se usa el contrario y se dice. Si las dos usaron convenios
distintos, las listas se pasan al mismo convenio antes de promediar (cambio de signo en x e
y, commiteado antes de puntuar).

```
uv run python scripts/tre_puntos.py \
    --uos <contenedor de R1 o R2> \
    --cbct-puntos data/processed/puntos-anatomicos/anotaciones/<obs1>/cbct.mrk.json \
    --cbct-puntos data/processed/puntos-anatomicos/anotaciones/<obs2>/cbct.mrk.json \
    --ios-puntos data/processed/puntos-anatomicos/anotaciones/<obs1>/escaner.mrk.json \
    --ios-puntos data/processed/puntos-anatomicos/anotaciones/<obs2>/escaner.mrk.json \
    --stl-cargado-como <lps|ras, lo que declaren> \
    --cbct-serie data/processed/verification-20261007/input/series-c1bd42bdd9d7 \
    --salida data/processed/puntos-anatomicos/puntuacion-<fecha>/<R1|R2>
```

`--cbct-serie` excluye los puntos del CBCT a más de 0,05 mm de un corte real <!--const:TOLERANCIA_CORTE_MM-->
y los declara.

### 5.1 · Nota del 2026-11-28, antes de recibir ningún punto: lo que §6 pide y la herramienta no da

Hecha con la carpeta de anotaciones sin ningún fichero, en el mismo commit que la enmienda §11. No
cambia ningún criterio: dice con qué se calcula lo que §6 y §7 ya piden, y fija lo que dejaban
abierto.

**[`puntua_tre_caso_a.py`](https://github.com/ANFAIA/Agentic-Smart-Health/blob/0146eba08b5c95d280fb585d42d2269d148c507c/scripts/puntua_tre_caso_a.py)**, commiteado antes de abrir ninguna entrega, como pide esta
sección. No toca `tre_puntos.py` ni `fusion_agents.tre`: lee sus salidas y **recalcula** cada punto
desde las mismas entregas con las mismas funciones, porque la herramienta solo guarda normas. Si un
valor recalculado (TRE por punto, desacuerdo entre observadoras, suelos de altura, puntos fuera de
corte, etiquetas emparejadas) no coincide con el `tre.json`, se niega a puntuar. Tres pasos:

1. **`previo`, antes de los comandos de arriba y sin leer ningún registro.** Hace la prueba del
   convenio del STL de cada observadora (distancia exacta de cada punto del escáner a la superficie
   del STL del paquete, comprobado por su SHA-256, con el convenio declarado y con el contrario).
   Los puntos sin colocar no entran en la prueba: su posición es la que Slicer deja por omisión, no
   una marca, y se listan aparte. Si las dos observadoras usaron convenios distintos, escribe la
   lista del escáner de la observadora 2 pasada al de la 1 (signo de x e y) en
   `puntuacion-<fecha>/previo/`, y esa es la que se pasa a `tre_puntos.py`. Lista además las
   descripciones no vacías y los puntos sin colocar, para fijar la lista de dudosos **antes** de
   puntuar. Si la prueba falla con los dos convenios, el convenio queda sin resolver y no se puntúa
   hasta que este documento diga qué hacer. Con el STL del caso A, el convenio contrario deja
   algunos puntos a menos de 0,5 mm de la superficie (la arcada con x e y cambiados de signo cae
   cerca de sí misma): la prueba discrimina porque exige **todos** los puntos, no la mayoría.
2. **Los comandos de §5**, con salida `puntuacion-<fecha>/<R1|R2|R2b>/` (las dos observadoras, la
   1 primero) y `puntuacion-<fecha>/<R1|R2|R2b>-obs1/` y `-obs2/` (cada una sola, la sensibilidad
   de §6).
3. **`puntua`**, con las dos carpetas de entrega, la lista de dudosos (`--dudosos`, vacía si no hay
   ninguno) y la serie. Escribe `puntuacion-<fecha>/lectura-<commit[:12]>/` (`puntuacion.json`,
   `puntuacion.md` y `run-record.json`): por registro, TRE por punto y por tipo de diente, el
   vector del TRE y su componente vertical (definidos en §11), suelo de altura de cada observadora
   y su máximo *s_k*, desacuerdo en el CBCT, en el escáner y vertical en el CBCT, U_k, A1 por punto
   y por registro (§7) y el A1 llano de §6 al lado; los excluidos con su motivo; la tabla por región
   de `tre_puntos.py` tal cual; y las lecturas de §7 (veto y sesgo vertical), §10 (con la
   `declaracion.json` fijada, comprobada por su SHA-256) y §11 (con la función `lectura` de
   [`sesgo_vertical.py`](https://github.com/ANFAIA/Agentic-Smart-Health/blob/0146eba08b5c95d280fb585d42d2269d148c507c/scripts/sesgo_vertical.py)). Se niega con el árbol sucio, con este documento sin commitear, si
   el SHA-256 de alguna entrega no está anotado aquí (§3), si `--dudosos` no es la lista anotada
   aquí, si la puntuación no está bajo `data/processed/puntos-anatomicos/` o cae dentro de la
   carpeta de entregas, si falta alguno de los tres registros o sus ejecuciones por observadora, y
   si la salida ya existe. Con una sola entrega lo marca todo como no conforme (§3) y no da U, ni
   §7, ni veto. Ninguna ruta de entrega llega a las salidas: el `argv` se guarda por papeles y cada
   entrega por su SHA-256.

**La lista de dudosos se anota antes de puntuar, en una línea.** La de §6 («se fija y se anota
antes de ejecutar la puntuación») se escribe en este documento, después de leer `previo` y antes
de `puntua`, en **una sola línea** que empieza por `Dudosos fijados antes de puntuar:`, con las
etiquetas separadas por comas o `ninguno`. `puntua` se niega si no hay exactamente una línea así, si
`--dudosos` no es esa lista, o si una puntuación anterior de la misma carpeta usó otra. Un cambio de
script después de puntuar (§5: «se informan los resultados con las dos versiones») permite una
segunda `lectura-<commit>` desde otro commit, pero con la misma lista; la misma puntuación desde el
mismo commit no se repite.

**Elecciones que §6 y §7 no fijaban, declaradas aquí antes de ver ningún punto.**
- El vector del TRE, su componente vertical y el desacuerdo vertical entre observadoras son los
  que define §11, también para §6 y §7.
- «Suelo medio de altura» y «desacuerdo vertical medio» (§7) son medias **sobre los puntos
  comunes** de *s_k* (el mayor de los dos suelos) y de |Δz| entre las observadoras en el CBCT.
- El «§11» que cita la lectura del sesgo vertical de §7 es el de
  [`registro-anatomico.md`](registro-anatomico.md), el del fantasma (como en §1), no la enmienda
  §11 de este documento. La frase de §7 se escribe literal, y esta aclaración va aparte.
- La lectura del sesgo vertical de §7 se da para R2 y, por §4 («la misma regla de lectura que R1 y
  R2 (§7)»), también para R2b. Para R1 la lectura vertical es la de §11.
- Un punto sin colocar en Slicer (`positionStatus` distinto de `defined`) cuenta como no marcado.
- Una etiqueta dudosa para una observadora se excluye para las dos, como el resto de exclusiones.
- Si las dos observadoras usaron convenios distintos, se pasa la lista de la 2 al de la 1.

**Ensayo, hecho el 2026-11-28 antes de recibir ningún punto.** La cadena entera (`previo`, los
comandos de §5 con el contenedor de R1 y `--cbct-serie` de la serie real, y `puntua`) se ejecutó en
modo `--ensayo` sobre **puntos sintéticos construidos con la propia transformada de R1**: en el
CBCT, un punto por diente del protocolo exactamente sobre la altura de un corte DICOM real, en el
contorno de la corona del escáner llevada al CBCT por R1; en el escáner, ese mismo punto llevado al
fichero STL por R1; la «observadora 2», otro punto del mismo contorno a unas décimas. El ensayo no
dice nada del TRE de R1: por construcción, su TRE es cero. Resultados, en cuatro variantes (todo en
LPS; todo en RAS con el STL cargado como RAS; observadora 1 en LPS y 2 en RAS, con la conversión de
`previo`; y el escáner desplazado +0,5 mm en la z del CBCT): ocho puntos comunes, TRE máximo del
orden de 10⁻¹⁴ mm y componente vertical nula en las tres primeras; en la cuarta, TRE 0,500 mm y
componente vertical +0,500 mm en todos los puntos, con el signo esperado. `previo` corrigió un
convenio declarado al revés a propósito. El modo `--ensayo` no exige árbol limpio ni la lista de
dudosos anotada, y a cambio se niega a leer o escribir bajo `data/processed/puntos-anatomicos/` y a
correr si la carpeta de entregas tiene algún fichero; sus salidas quedaron fuera del repositorio y
de `data/processed/`. No se ensayó contra R2 ni R2b: con puntos construidos sobre la pose de R1,
su TRE sería la diferencia entre las poses en los puntos, y eso no se mira antes de las entregas.

## 6 · Qué se informa

Por registro (R1, R2 y R2b), todo y siempre:
- **TRE por punto** sobre la media de las dos observadoras (`per_point_mm` de `tre.json`), y
  **por tipo de diente** (molar 16/26, premolar 14/24, canino 13/23, incisivo 11/21), con
  mediana y máximo agregados a partir de esos valores. La tabla por región que trae
  `tre_puntos.py` (cuadrante × sector, RMS y máximo) se adjunta tal cual.
- **Componente vertical del TRE**, con signo, sobre el eje z del DICOM (S en LPS, el mismo
  eje del suelo de altura), positiva hacia +S, que en la arcada superior es hacia la raíz.
  No depende de ningún eje estimado.
- **Suelo de altura por punto** en la serie dispersa: la mitad del mayor hueco con los
  cortes vecinos.
- **Concordancia entre observadoras**, por punto (`max_pairwise_mm_per_point` de
  `tre.json`) y por tipo de diente (agregada a partir de esos valores), en el CBCT y en el
  escáner por separado, y su componente vertical en el CBCT. Es el suelo de la medida: un TRE menor que el desacuerdo entre
  observadoras no se distingue de cero.
- **Puntos excluidos** y por qué: no marcados por las dos, fuera de un corte real, o
  señalados como dudosos por la propia observadora (en la descripción del punto o en sus
  notas). La lista de exclusiones por notas se fija y se anota antes de ejecutar la
  puntuación. Los ficheros recibidos no se editan.
- TRE de cada observadora por separado, como sensibilidad; no sustituye al de la media.
- **Criterio A1** de la [ficha de uso previsto](../spec/uos-uso-previsto-v0.1.md): TRE máximo
  ≤ 1,5 mm en cada punto. Se dice si cada registro lo cumple. <!--const:EPSILON_IOS_CBCT_MM-->

## 7 · Lectura fijada de antemano

**Incertidumbre por punto.** Para cada punto común *k*:

U_k = √(d_cbct,k² + d_ios,k² + s_k²)

con *d* el desacuerdo entre las dos observadoras en cada modalidad y *s_k* el mayor de sus
dos suelos de altura. El punto **cumple** A1 si TRE_k + U_k ≤ 1,5 mm, **falla** si <!--const:EPSILON_IOS_CBCT_MM-->
TRE_k − U_k > 1,5 mm, y si no es **indeterminado**. <!--const:EPSILON_IOS_CBCT_MM-->

**Por registro, la misma regla para R1, R2 y R2b.** Un registro **cumple** si cumplen todos los
puntos comunes, con n ≥ 6 y al menos uno por cuadrante; **falla** si falla al menos uno; en
cualquier otro caso, incluido n < 6, es **indeterminado**.

Lectura para la pregunta del veto:
- **R2 cumple**: el veto fue una falsa alarma en este caso. Es compatible con una guarda
  demasiado estricta **en esta serie**; no dice nada de otras series y **no fija un mínimo
  nuevo**: recalibrar la guarda exige otro conjunto que no sean estos puntos.
- **R2 falla**: el veto acertó; el registro es malo en este caso.
- **R2 indeterminado**: no se puede decir, y se dice así.

**Sesgo vertical.** Si la media de la componente vertical de R2 hacia la raíz supera la suma
del suelo medio de altura y del desacuerdo vertical medio entre observadoras en el CBCT, es
coherente con el sesgo de §11. No prueba su causa.

## 8 · Lo que los puntos no hacen

- **No ajustan nada.** Ningún registro, constante, umbral ni guarda se elige o se cambia con
  estos puntos.
- **Si un registro se cambia después de verlos**, estos puntos dejan de valer para medir el
  método cambiado. Su TRE exige puntos nuevos o un marcado nuevo, reservado antes de mirar.
- **No se usan para elegir el camino por defecto** entre R1, R2 y R2b. Una elección así exigiría
  puntos nuevos.
- No se escriben en el `.uos`: declarar un TRE en el manifiesto exige una versión sucesora y
  la identidad de quien verificó.

## 9 · Qué se podrá concluir, y qué no

- **Sí:** el TRE de R1, R2 y R2b en este caso, con su incertidumbre, y si el veto de R2 fue una
  falsa alarma o un acierto **aquí**.
- **No es validación clínica.** Es un solo caso, una sola arcada, como mucho ocho puntos,
  en una serie dispersa y adquirida en oclusión.
- **No mide el método en general**, ni su exactitud en otros equipos o series.
- Las observadoras no son una verdad perfecta: su desacuerdo es el límite de lo que se
  puede afirmar, no un error que se pueda restar.
- **No toca el caso B**, que tiene su propio protocolo de precisión, ciego y pendiente
  ([`registro-anatomico-protocolo.md`](registro-anatomico-protocolo.md)).

## 10 · Enmienda del 2026-11-28, antes de recibir ningún punto

Hecha **antes de ver ningún punto**: la petición ya se envió a las observadoras, pero a la fecha
de esta enmienda no ha llegado ninguna entrega y la carpeta de anotaciones solo tiene
subcarpetas vacías, sin ningún fichero. Lo que no se menciona aquí queda como estaba.

**Motivo.** El registro por cortes declara ahora, además de lo que se mueve la pose con el umbral
del contorno, lo que se mueve con la orientación de partida
([`registro-incertidumbre-arranque.md`](registro-incertidumbre-arranque.md)). La pose que
devuelve no cambia ni en un bit, así que R1 sigue siendo el mismo registro y se puntúa tal cual.
Lo que cambia es que el código declara para R1 una incertidumbre, U, y esa cifra se puede
contrastar con los puntos.

**Lo que se añade: una lectura descriptiva, solo para R1.** Se compara la **mediana del TRE de
R1** (la mediana, entre los puntos comunes, del TRE por punto sobre la media de las dos
observadoras de §6; con una sola entrega, la mediana del TRE por punto de esa observadora,
informada como no conforme al protocolo igual que el resto) con la **U declarada para R1** por
`scripts/incertidumbre_arranque.py r1`, ejecutado una sola vez desde el commit del pre-registro
de esa nota, antes de abrir ninguna entrega: el campo `U_mm` de
`data/processed/incertidumbre-arranque/r1-<commit[:12]>/declaracion.json`. La redacción queda
fijada ahora:

- TRE mediano ≤ U: «compatible con la incertidumbre declarada».
- TRE mediano > U: «la incertidumbre declarada no cubre el error en este caso».

**Lo que esta lectura vale, dicho antes.**

- **La U de R1 ya es casi conocida.** La nota de la incertidumbre la predice en ≈ 1,6–1,7 mm
  (su §5), con resultados de la medida 3 sobre el caso A que ya se han visto: la dispersión
  entre umbrales de R1, 1,61 mm de mediana, y los mismos ocho arranques de 5°, 0,18–0,41 mm. Es
  **más que el 1,5 mm de A1** (§6, §7). <!--const:EPSILON_IOS_CBCT_MM--> Así que el umbral de
  esta lectura estaba prácticamente fijado al escribirla, y «compatible» sale para cualquier TRE
  mediano hasta unos 1,6–1,7 mm, **también con un R1 que falle A1**. «Compatible» no dice nada
  sobre A1 y **no es evidencia a favor de R1**: solo dice que la precisión que el código declara
  no queda por debajo del error medido.
- **No se agregan las mismas cosas.** U es una mediana de desplazamientos **entre poses**
  calculados sobre todos los vértices de corona etiquetados del escáner; el TRE mediano es una
  mediana **entre puntos anatómicos**, como mucho ocho, de la distancia a lo que marcan las
  observadoras. Las dos poblaciones son distintas, y la comparación es descriptiva por eso.

**Lo que no cambia.** Ni A1, ni la regla por punto de §7 (la U_k de las observadoras es otra cosa:
el desacuerdo entre ellas y el suelo de altura, no la U del registro), ni las lecturas de R2 y
R2b, ni la del sesgo vertical, ni la herramienta de §5, ni nada más. La lectura nueva no decide
si R1 cumple A1, no se usa para excluir puntos y no ajusta nada (§8). Si `r1` no se ejecuta
antes de la primera entrega, o se detiene en su V0, esta lectura no se hace y se dice.

**Ejecutado (2026-11-28).** `r1` se ejecutó una vez desde `2fe061d`, con el árbol limpio y la
carpeta de anotaciones sin ningún fichero: `data/processed/incertidumbre-arranque/r1-2fe061d6d7a4/declaracion.json`,
**U = 1,62 mm** (umbral 1,61 mm, arranque 0,21 mm de mediana). Es la cifra con la que se hará
esta lectura. En el fantasma, que tiene verdad, la U declarada no cubrió el error real en 0 de 7
configuraciones ([`registro-incertidumbre-arranque.md`](registro-incertidumbre-arranque.md) §9):
el registro tiene allí un sesgo vertical que ninguna dispersión ve.

## 11 · Enmienda del 2026-11-28, antes de recibir ningún punto: el sesgo vertical de R1

Hecha **antes de ver ningún punto**, como la de §10: a la fecha de esta enmienda no ha llegado
ninguna entrega y la carpeta de anotaciones solo tiene subcarpetas vacías, sin ningún fichero. Lo
que no se menciona aquí queda como estaba, salvo dos definiciones que §6 y §7 dejaban abiertas y
que se fijan aquí para todo el documento (abajo).

**Motivo.** En el fantasma, con verdad, el registro por cortes deja las coronas desplazadas hacia
la raíz, y ninguna dispersión lo ve ([`registro-incertidumbre-arranque.md`](registro-incertidumbre-arranque.md)
§9.2). Si ese sesgo es el que tiene R1, la componente vertical del TRE de §6 es la única medida del
caso real que puede mostrarlo. Para que eso sea una prueba y no una explicación a posteriori, el
tamaño esperado se fija antes de los puntos:
[`registro-sesgo-vertical.md`](registro-sesgo-vertical.md) reconstruye el fantasma con el muestreo
de R1 (su paso en planta y la altura de sus cortes respecto a su plano oclusal) en una familia fija
de diez variantes anatómicas, y escribe un intervalo. Lo ejecuta una sola vez
`scripts/sesgo_vertical.py prediccion`, desde el commit de esta enmienda y antes de abrir ninguna
entrega: el bloque `prediction` de `data/processed/sesgo-vertical/<commit[:12]>/prediccion.json`.

**La predicción se anota aquí antes de abrir ninguna entrega**, como la U de §10: en cuanto
`prediccion` termine, se escriben en este documento, con fecha, el SHA-256 de `prediccion.json`, el
punto, el intervalo y la hora de fin de su `run-record.json`, en un commit anterior al que anote la
primera entrega (§3). `puntua_tre_caso_a.py` no hace esta lectura si el SHA-256 no está
anotado aquí, si el commit que lo anotó no es antecesor estricto del que anotó cada entrega, o si
el `run-record.json` de la predicción no dice `status: ok`, árbol limpio y la carpeta de entregas
vacía al empezar y justo antes de escribir la predicción (el script la comprueba las dos veces); y
dice por qué.

**Lo que se añade: una lectura descriptiva, solo para R1.**

- **Componente vertical de R1**: para cada punto común *k*, v_k = T⁻¹·s_k − c_k, el punto del
  escáner llevado al marco del CBCT con `reg.ct_to_ios` (T, que va del CBCT al escáner) menos el
  punto del CBCT, los dos en LPS del DICOM; su componente vertical es la z de v_k, positiva hacia
  +S (hacia la raíz en la arcada superior). §6 fijaba el eje y el signo pero no qué punto se resta
  de cuál; queda definido aquí, también para §6 y §7, antes de ver ningún punto. s_k y c_k son
  los puntos medios de las dos observadoras, como el TRE por punto de §6, después de sus
  exclusiones. Se lee **la media de esa componente entre los puntos comunes**. Con una sola
  entrega, la de esa observadora, informada como no conforme al protocolo igual que el resto (§3).
- **Desacuerdo vertical**: la media, entre los puntos comunes, de |Δz| entre las dos observadoras
  en el CBCT. Es la componente vertical del desacuerdo de §6 y el «desacuerdo vertical medio» de
  §7, que §7 no definía; queda definido aquí también para §7.
- Se compara, sin redondear, con el intervalo predicho `interval_mm` = [mín, máx] (extremos
  incluidos) y su anchura `width_mm`. La redacción queda fijada ahora:
  - desacuerdo vertical **mayor** que la anchura del intervalo: «no legible: el desacuerdo vertical
    medio entre observadoras supera la anchura del intervalo predicho», y nada más;
  - si no, media **dentro** del intervalo: «compatible con el sesgo vertical del fantasma»;
  - media **fuera**: «el sesgo vertical del fantasma no explica la componente vertical de R1».
  - Con una sola entrega no hay desacuerdo con que juzgar si se puede leer: se da la frase de
    dentro o fuera con «(no conforme al protocolo: una sola observadora)».

La función `lectura` de `sesgo_vertical.py` escribe exactamente estas frases.

**Lo que esta lectura vale, dicho antes.**

- **Es un solo caso**, y la anatomía, las intensidades y el ruido del fantasma no son los de un
  CBCT real. Lo único que se toma del caso A es el muestreo.
- **No es independiente de lo ya visto.** El desfase residual del caso real se conoce desde la
  nota del registro por cortes: un barrido diente a diente sobre el DICOM pedía bajar el escáner
  0,25 mm con las etiquetas del `.uos` (0,62 con las votadas sin limpiar), es decir, el escáner
  hacia la raíz, en el mismo sentido que el fantasma. «Compatible» solo diría que la medida con
  puntos no contradice el desfase ya visto; no lo confirma ni dice su causa.
- **El desacuerdo vertical entre observadoras y el suelo de altura pueden taparlo.** El intervalo
  es probablemente de décimas de mm; el suelo de altura de la serie dispersa (§6: la mitad del
  mayor hueco con los cortes vecinos) llega en los cortes de la zona de las coronas que lista §2 a
  1,05 mm (el corte 24,94, con un hueco de 2,1 mm por debajo) y a 0,75 en el extremo superior (el
  32,59), varias veces la anchura esperada del intervalo, y el desacuerdo vertical entre
  observadoras puede ser del mismo orden. Por eso la regla de «no legible»; el suelo de altura no
  entra en ella y se informa al lado.
- **El intervalo supone un plano oclusal sin error.** El fantasma recibe su plano exacto
  (`plano = 0`), mientras que el de R1 es el que estima el pipeline (el modo de la altura del
  esmalte). La única variante de la batería con error del plano dado, F11, se deja fuera por
  diseño, y ya se había visto que da 1,37 mm de componente vertical, más que el resto. Un valor de
  R1 fuera del intervalo puede venir del plano, y «fuera» no lo distingue.
- **Puntos frente a coronas.** El intervalo sale de la media sobre todos los vértices de corona del
  fantasma; los puntos son puntas de cúspide y bordes incisales, como mucho ocho. Si el error no es
  una traslación pura, la componente vertical en las puntas es otra; el script informa también,
  descriptivo, la del fantasma en sus puntas.
- «Fuera» no dice qué lo explica, ni «dentro» que el sesgo sea la causa.

**Lo que no cambia.** Ni A1, ni la regla por punto de §7, ni las lecturas de R2 y R2b, ni la del
sesgo vertical de §7, ni la de §10, ni la herramienta de §5, ni nada más, salvo las dos
definiciones de arriba (el vector del TRE y el desacuerdo vertical), que §6 y §7 no fijaban del
todo. **No se aplica ninguna corrección a R1**: la predicción no se resta de su pose ni de su TRE.
La lectura nueva no decide si R1 cumple A1, no se usa para excluir puntos y no ajusta nada (§8). Si
`prediccion` no se ejecuta antes de la primera entrega, si se detiene en su V0, en el muestreo o en
la segunda guarda de entregas, o si alguna variante no registra y no hay predicción, esta lectura
no se hace y se dice.

**Predicción anotada (2026-11-28, antes de abrir ninguna entrega).** `prediccion` se ejecutó una
vez desde `ca23e30`, con el árbol limpio y la carpeta de entregas sin ningún fichero en las dos
comprobaciones (al empezar y justo antes de escribir). Terminó con `status: ok` a las
2026-11-28T18:12:51Z. `data/processed/sesgo-vertical/ca23e3026f24/prediccion.json`, SHA-256
`11ebec5b9aefe57242fb040ede3f78ccc8bf11ffc0a238b0af3824319e0510f6`: **punto +0,64 mm, intervalo
[+0,22 ; +0,75] mm** (ancho 0,53 mm), positivo hacia la raíz. Valores exactos en el fichero:
punto 0,6422228667453045, extremos 0,21709744019685098 y 0,7473180684158793.
