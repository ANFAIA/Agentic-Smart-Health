# Medidas con el criterio puesto antes

> **Estado (2027-01-02):** la lista completa de lo que este proyecto ha juzgado con criterios escritos antes de
> ejecutar, salga bien o mal. Es la que cita el artículo
> ([`uos-white-paper.tex`](../spec/uos-white-paper.tex), §6.1 y tabla 4). Si haces otra medida así, añádela.

## 1. Qué entra

- **Un sí o un no decidido de antemano.** El criterio está en un commit anterior a la ejecución. Se ejecuta una
  vez, con el árbol limpio, y se escribe lo que salga.
- **Una línea por cada cosa que se juzga**, con todas sus versiones, en orden. «4 de 5» quiere decir que cumple
  cuatro de sus cinco criterios, y para pasar hay que cumplirlos todos.

Las fechas están en un historial público, pero nadie de fuera las ha comprobado. Nada de esto es validación
clínica.

## 2. Lo que el programa hace hoy: 20

Diecinueve juzgan una parte del programa o su norma. La última compara nuestro registro con otros dos.

| Qué | Con qué datos | Cumple | Desde el commit | Nota y apartado |
|---|---|---|---|---|
| **Pasa a la primera (4)** | | | | |
| Registro por el borde de cada diente | 24 escaneos simulados, pacientes 13 a 24 | 5 de 5; un sexto no se pudo juzgar, porque nada falló | `345ee76` | [registro-por-bordes](registro-por-bordes.md), 6 |
| Numerar con la lista de dientes | 106 arcadas | 4 de 4 | `8a2c244` | [numeracion-con-huecos](numeracion-con-huecos.md), 7 |
| Resalte | 376 casos | 1 de 1 | `b2972a7` | [mordida](mordida.md), 6 |
| Contradicciones entre fuentes | 3.975 y 4.225 casos inventados | 7 de 7, 7 de 7 | `80e8e11`, `2027322` | [contradicciones](contradicciones-entre-fuentes.md), 8 y 10 |
| **Falla y luego pasa, con datos nuevos (5)** | | | | |
| Numerar un escaneo | 80 arcadas; 120 nuevas tres veces; un escaneo clínico | 3 de 6, 4 de 4, 4 de 5, 2 de 2, 4 de 4 | `c4d3839`, `54bf7fc`, `3f36c4c`, `e081440`, `ccc4e37` | [segmentacion-fdi-escaner](segmentacion-fdi-escaner.md), 6.6, 6.19 y 6.21 a 6.23 |
| El número de cada punto del CBCT | 24 escaneos simulados, dos veces; el caso B | 3 de 4, 4 de 4, 5 de 5 | `dbc560b`, `c90e367`, `4b23406` | [numero-de-cada-punto](numero-de-cada-punto.md), 5 y 6; segmentacion-fdi-escaner, 6.24 |
| Borde de la encía | 120 arcadas; un escaneo clínico | 6 de 6, 2 de 2. Antes fallaron otras variantes (apartados 3 y 4) | `54bf7fc`, `ce45fa0` | segmentacion-fdi-escaner, 6.19 y 6.20 |
| Color de las fotos | 18 y 24 bocas simuladas | 0 de 4, 3 de 3 | `ffeb1fd`, `ba7c140` | [color-de-las-fotos](color-de-las-fotos.md), 2 y 5 |
| Un asistente local, `gemma4:12b` | 55 preguntas, nuevas cada vez | 7 de 8, 6 de 8, 8 de 8. `granite4.2:8b` hizo las dos primeras y no pasó, con 6 y 5 de 8: no se cuenta aparte | `8c945fb`, `c26f2d5`, `887212e` | [asistente-local](asistente-local.md), 4, 10 y 13 |
| **Falla y luego pasa, con los mismos datos (1)** | | | | |
| Frontera entre dos dientes | 98 arcadas, cuatro veces | 3 de 4, y 5 de 5 tres veces | `8ec4bce`, `e49c42c`, `95763c7`, `7d88dc4` | [dientes-partidos](dientes-partidos.md), 5 y 6 |
| **No pasa (9)** | | | | |
| Registro por el borde de cada diente, en personas | 100 personas de un conjunto público, 21 de ellas mordiendo en el CBCT | 2 de 4 | `de6297f` | [registro-en-personas](registro-en-personas.md), 6 y 7 |
| Registro sin números de diente (ICP) | 24 escaneos simulados, pacientes 1 a 12; objetos sintéticos | 1 de 3, 3 de 4 | `afb21fe`, `7464ce5` | [registro-simulado](registro-simulado.md), 7; [registro-dispersion-semilla](registro-dispersion-semilla.md), 9 |
| Numerar un escaneo con la red que solo aprendió de datos abiertos | 39 arcadas de Poseidon3D; 804 escaneos de Bite2Text; un escaneo clínico | 5 de 6 para publicarla; 11 de 11 para compararla con la de hoy | `849995d` | [modelo-fdi-abierto](modelo-fdi-abierto.md), 9 |
| Borde de la encía, la versión que mueve más dientes | 40 arcadas | 3 de 4 ⚠️ | `1aaeb46` | segmentacion-fdi-escaner, 6.8 |
| Solapamiento | 376 casos | 0 de 1 | `b2972a7` | mordida, 6 |
| Informes en prosa | 296 informes, 60 frases trampa, 20 tablas | 5 de 7 | `304cc7c` | [informes-en-prosa-local](informes-en-prosa-local.md), 7 |
| Control del CBCT | 21 series con fallos puestos a propósito | 4 de 5; 6 de 6 en la mitad sintética | `71875fb`, donde entró todo junto | [control-cbct](control-cbct.md), 7 y 8 |
| Nitidez de la apariencia | Un escaneo clínico, cinco entrenamientos | 0 de 1 ⚠️ | `e15bd46` | [resolucion-apariencia](resolucion-apariencia.md), 1 y 2 |
| Un lector escrito solo con la norma | 22 contenedores de prueba; 20 nuevos | 2 de 4, 3 de 4 | `cac94fe`, `c275115` | [lector-independiente](lector-independiente.md), 5, 6 y 9 |
| **Comparado con otros, y no gana (1)** | | | | |
| Registro por el borde de cada diente, contra el publicado de Kim et al. y un ICP bien hecho | Los mismos 24 escaneos | gana 0 de 3: pierde una y empata dos | `27b22a4` | [registro-comparado](registro-comparado.md), 5 y 6 |

⚠️ La nota dice que el criterio se puso antes, pero entró en el mismo commit que el resultado, y los datos habían
servido para diseñar el método. Están aquí porque juzgan algo que el programa hace y no pasan: quitarlas nos
favorecería.

## 3. Métodos que se dejaron: 15, y dos cumplían

Donde solo hay un número, es un apartado de [segmentacion-fdi-escaner](segmentacion-fdi-escaner.md).

| Método | Cumple | Desde el commit | Nota y apartado |
|---|---|---|---|
| La red de numerar anterior, C2 | 5 de 6 | `6602771` | 6.10 |
| Un segundo modelo que mira cada diente | no pasa | `6afd214` | 6.11 |
| El mismo, entrenado con recortes de C2 | no pasa | `7279aed` | 6.12 |
| El mismo, que se calla si duda | no pasa | `29a32ea` | 6.13 |
| Otra red de testigo, para no perder coronas | no pasa | `9e33e4c` | 6.16 |
| Cuatro variantes del borde de la encía | ninguna pasa | `eee3993` | 6.17 |
| Una de esas cuatro, `M8`, con datos nuevos | **6 de 6** | `bdb1645` | 6.18 |
| Numerar el CBCT con una red de ToothFairy2 | 1 de 4 | `00b5041` | [toothfairy2-caso-b](toothfairy2-caso-b.md), 4 |
| Registro por cortes | 1 de 3 | `afb21fe` | [registro-simulado](registro-simulado.md), 7 |
| Registro por cortes: quitar un diente y cambiar el arranque | 2 de 3 | `b16d0fc` | [registro-navaja-arranques](registro-navaja-arranques.md), 9 |
| Registro por cortes: declarar cuánto depende del arranque | 3 de 4 | `2fe061d` | [registro-incertidumbre-arranque](registro-incertidumbre-arranque.md), 9 |
| Registro por cortes: predecir su desvío hacia la raíz | no se cumple | `ca23e30` | [registro-sesgo-vertical](registro-sesgo-vertical.md), 9; registro-simulado, 7 |
| Registro anatómico | 1 de 3 | `afb21fe` | registro-simulado, 7 |
| Registro anatómico: avisar cuando su filtro no puede actuar | **2 de 2** | `ab38b64` | [registro-anatomico](registro-anatomico.md), 11.3 |
| Registro anatómico: no usar el borde interior del esmalte | 2 de 6 | `d707b47` | registro-anatomico, 12 |

## 4. Lo que no se cuenta

- **Con el criterio y el resultado en el mismo commit**, que no deja comprobar el orden. Son experimentos de
  métodos que se dejaron, y **todos fallaron el criterio que se habían puesto**: los dos primeros intentos con el
  borde de la encía (`ba28438` y `47e89b1`), dos arreglos del registro anatómico (`4c6162b` y `0088740`), la raíz
  sacada del CBCT por densidad (`a842c13`), la distancia del margen a la cresta (`2e1009b`) y la textura de las
  fotos (`e15bd46`).
- **Las que solo describen**, sin un sí o un no: cuánto cambia el registro del caso B al repetirlo
  ([`126d83c`](consistencia-registro-caso-b.md)) y una segunda semilla de la red de numerar (`882ccb2`, 6.15).

## 5. De dónde sale cada cifra del artículo

| Apartado | Está en |
|---|---|
| Figuras 1, 3, 4 y 5, §3.3 y §5 | [paciente-de-ejemplo](paciente-de-ejemplo.md). La figura 1 es de su exportación anterior, y lo que ha cambiado no se ve en ella |
| §3.2, las dos versiones que dejaban pasar números de diente | [`uos-v0.3-review-response.md`](../spec/uos-v0.3-review-response.md) |
| §3.4, las reglas que comparan fuentes | [`reglas.csv`](../../packages/uos/src/uos/contradicciones/reglas.csv) y [ADR 008](../architecture/008-contradicciones.md) |
| §3.5, los contenedores de prueba, los programas ajenos y los dos lectores | [`expected.json`](../../fixtures/uos-0.4/expected.json), [paciente-de-ejemplo](paciente-de-ejemplo.md) y [lector-independiente](lector-independiente.md), 5 a 9; el 4 % que sobraba, en la [norma](../spec/uos-format-spec-v0.4.tex), donde habla de los contenedores escritos antes |
| §4.1, cómo se siembra la densidad y cómo se ajusta | [`cbct_agent.py`](../../packages/ingestion-agents/src/ingestion_agents/cbct_agent.py) y [`ajuste.py`](../../packages/gaussian-engine/src/gaussian_engine/ajuste.py) |
| §4.3, resolución y tamaño | [resolucion-modalidades](resolucion-modalidades.md), 2, 4 y 10; [3dgs-volumetrico-cbct](3dgs-volumetrico-cbct.md), hallazgos 1 y 4; paciente-de-ejemplo, lo que pesan la densidad y su rejilla |
| §6.1, pacientes simulados y datos | [registro-simulado](registro-simulado.md), 2 a 4, y las fichas `dataset-*.md` |
| §6.2, figura 6 y apéndice B | [registro-por-bordes](registro-por-bordes.md), 3, 4 y 6; registro-simulado, 7; registro-comparado, 2 a 6; [`bordes.py`](../../packages/fusion-agents/src/fusion_agents/bordes.py) |
| §6.2, en personas, y figura 7 | [registro-en-personas](registro-en-personas.md), 3, 7 y 8; [dataset-cbct-ios-289](dataset-cbct-ios-289.md) |
| Figura 8 | la arcada `000047_lower` de [Poseidon3D](dataset-poseidon3d.md), con las predicciones de [numeracion-con-huecos](numeracion-con-huecos.md), 7. Es la única de las 18 que arregla la lista en la que, sin ella, hay tantos números como dientes y no se salta ninguno |
| Figura 9 | la pregunta `origen-3` de la tercera prueba de [asistente-local](asistente-local.md), 13 |
| §6.3 y §6.4 | las notas del apartado 2; las cuatro arcadas mal numeradas, en numeracion-con-huecos, 9; la red de datos abiertos, en [modelo-fdi-abierto](modelo-fdi-abierto.md), 2 y 9; lo que se mueve la malla, en [`cierre-mvp.md`](../cierre-mvp.md), 1 (desde un OBJ, 3,8 × 10⁻⁶ mm, y 4,59 × 10⁻⁶ en su versión de agosto); «una de cada diez», en el [README del servidor](../../apps/uos-query-server/README.md) |
| §7 | registro-por-bordes, 1; registro-simulado, 7; registro-navaja-arranques, registro-incertidumbre-arranque y registro-dispersion-semilla, 9; registro-comparado, 6; 3dgs-volumetrico-cbct; resolucion-apariencia y paciente-de-ejemplo, la gaussiana mediana; asistente-local, 4, 5, 10 y 11; [dataset-histora](dataset-histora.md), 4 |
| §8 | [`uos-uso-previsto-v0.2.md`](../spec/uos-uso-previsto-v0.2.md); lo que ninguna huella cubre, en lector-independiente, 7 |
