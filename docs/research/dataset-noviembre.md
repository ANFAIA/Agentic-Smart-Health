# Dataset — noviembre (caso clínico propio: el segundo paciente)

> ⚠️ **2026-12-31: el escaneo de arriba con el que se trabajó no encaja en el CBCT de este caso** (§6). Sus
> cifras de registro no miden el registro y no se deben usar. Se han retirado sus capturas y el vídeo de
> `docs/assets/`, y mientras se aclara no se publica nada nuevo.
>
> **Estado (2026-11-26):** dato **clínico propio**, no una cohorte pública. Un solo
> paciente, distinto del de [`dataset-histora.md`](dataset-histora.md). El equipo clínico
> confirmó el **consentimiento para uso y publicación**; lo comunicó el responsable del
> proyecto el 2026-11-26. Ningún dataset de terceros entra aquí.

## 1 · Licencia

**No hay licencia de terceros.** El dato es de la clínica y se publica por el
consentimiento de arriba, no por una licencia. Los derivados publicados se rigen por la
licencia del repositorio (Apache 2.0), como el resto de `docs/`.

## 2 · Qué contiene

| Modalidad | Detalle |
|---|---|
| CBCT | Rejilla anisótropa, **0,15 × 0,15 × 0,45 mm**. El espaciado bueno sale de las posiciones (`IPP`), no de `SliceThickness` (ver [`segmentacion-diente-cbct.md` §6](segmentacion-diente-cbct.md#6--lo-que-no-se-puede-concluir)). |
| Escáner intraoral | Arcadas superior e inferior. |

En el repositorio se le llama **segundo paciente** y, en el visor, **caso de noviembre**.

## 3 · Qué se puede publicar

Ahora, nada nuevo: ver el aviso de arriba. Hasta entonces se publicaban los derivados (renders,
GIF y vídeo del visor, gráficas y cifras agregadas), con tres salvedades operativas, las mismas que
en `histora`:

- **Los ficheros crudos no se versionan**: ni DICOM, ni STL, ni el contenedor `.uos`.
  Viven fuera del repositorio o en `data/processed/`, que está ignorado.
- **No hay identificadores directos en el repositorio.** Los nombres de fichero del
  proveedor y las iniciales del paciente no se escriben. Las capturas del visor tapan el
  identificador `urn:uuid` del caso.
- **Ningún dato de este caso sale a servicios externos.**

## 4 · Dónde se usa

| Fichero | Para qué |
|---|---|
| [`segmentacion-diente-cbct.md` §6](segmentacion-diente-cbct.md#6--lo-que-no-se-puede-concluir) | Una ejecución de la segmentación por diente sobre este caso, sin validez y anotada como tal. |

## 5 · Lo que este caso NO puede responder

- **Un paciente no es una muestra.** Igual que `histora`, todo lo que sale de aquí es
  *proof of concept*.
- **No hay anotación** de referencia: no sirve para medir un segmentador.
- **La registración CBCT → escáner no la ha verificado una persona.** El contenedor de
  los medios declara un rms de 0,56 mm, y el rms no es árbitro de calidad (ver
  `segmentacion-diente-cbct.md` §5c).

## 6 · El escaneo de arriba no era el de ese CBCT

El [registro nuevo](registro-por-bordes.md) vetó este caso. Al mirar por qué, salió que el problema no era
el registro. El caso tiene otro escaneo de arriba, y ese sí encaja:

| | El que se usaba | El otro |
|---|---:|---:|
| Dientes fuera de su sitio en el CBCT | 8 de 13 | 1 de 16 |

Tampoco se parecen entre sí, y no son el uno el espejo del otro:

| | Estos dos | Dos bocas distintas | La misma boca |
|---|---:|---:|---:|
| Superficie a menos de 0,1 mm, puestos uno sobre otro | 10 % | 6–9 % | 21–54 % |
| Distancia entre coronas del mismo sitio, una a una | 0,11 mm | 0,09–0,13 mm | 0,01–0,04 mm |

No se sabe por qué no encaja: saldría igual si a la misma persona le hubieran rehecho después todas las
coronas de arriba. Lo seguro es que ese escaneo no sirve con ese CBCT.

**Qué cambia.** Ningún registro puede acertar con un escaneo que no es el de ese CBCT. Lo que se había medido
sobre este caso, al que las notas llaman **caso A**, no dice nada del registro: ni lo bueno (que por cortes
va mejor que el camino viejo) ni lo malo (que el anatómico falla). Las notas que lo cuentan lo avisan ahora
arriba. Lo que se midió solo sobre el escaneo, como la numeración y el margen de la encía, sigue en pie:
ahí no entra el CBCT.

**Qué queda.** El registro que se usa hoy se eligió y se midió en
[pacientes simulados](registro-simulado.md), sin este caso.
