# Reglas derivadas de la norma UOS 0.4

Este inventario se fija a partir de `norma/norma.tex`, `norma/uos-fidelity-provenance-v1.md` y los tres esquemas publicados, antes de volver a implementar y ejecutar los casos. “Error” invalida; “aviso” conserva validez. Los requisitos puramente visuales/informativos no se convierten en defectos si la tabla de validación no los eleva.

## Algoritmo de validación (§15, §16)

| Check | Clase | Regla | Sección principal |
|---|---|---|---|
| 1 | E, detener | El fichero es ZIP legible y la primera entrada física es `manifest.json`. | §3 |
| 2 | E, detener | Todas las entradas usan STORE. | §3 |
| 3 | W | Comprobar el manifiesto contra el schema publicado por separado del contrato aceptado. Solo un fallo del schema que el contrato acepte se informa como deriva del artefacto normativo; schema ausente/ilegible también avisa. En minor superior se omite. | §4, §16 |
| 4 | E/W | Validar el contrato del manifiesto: tipos, fechas, campos requeridos, URI, claves desconocidas/duplicadas, IDs de asset únicos; versión major superior es error. En minor superior se ignoran y nombran campos desconocidos. Alias de 0.3 solo se traducen cuando declara 0.3. | §7, §16 |
| 5 | E | Para cada asset embebido, URI presente, hash exacto SHA-256 y bytes coincidentes. | §8 |
| 6 | W / reporte | Una declaración por contenedor de cuántos originales externos y cuáles; también `external_count`. | §8 |
| 7 | E | Directorio embebido: parts no vacías; cada entrada existe, coincide hash y bytes; ningún archivo adicional bajo prefijo; digest de parts según algoritmo normativo y suma de bytes. | §8, §12 |
| 8 | E | Cada `sidecar_uri` existe y contiene objeto JSON. | §15 |
| 9 | E | Si hay chain, URI exacta, entrada, JSON, `case_id`, links y hashes consistentes con prev y hash del manifest. | §13 |
| 10 | W | `prev_manifest_sha256` sin chain: historial no recorrible. | §13 |
| 11 | E | chain en ZIP sin estar declarada. | §13 |
| 12 | W | Directorio reservado de firmas presente; indicar cantidad sin verificar firmas. | §13 |
| 13 | E | Cada view es objeto con id/label de texto, visit declarada y única; camera es objeto con position/target/up numéricos de tres componentes y fov numérico si aparece; la cámara no mira desde su posición. `layers`, si aparece, es mapa de capas conocidas a objeto con visible booleano y opacity [0,1]. `mpr` es objeto/null y `clip_planes` array/null. | §14 |
| 14 | W | Falta views.json. | §14 |
| 15 | E | Frames nombrados declarados; frames de assets alcanzan canonical; matrices de registro rígidas y finitas (rotación/traslación, sin escala ni reflexión salvo handedness de extremos), tolerancia 2e-3 en RRᵀ y última fila. | §6, §9 |
| 15b | W | Caminos múltiples desde frame usado por asset que discrepan >1e-3; mínimo de aristas y desempate lexicográfico por IDs desde frame asset a canonical; tope opcional de 20k pasos se informa. | §6 |
| 16 | W | Registro provisional si `operator` empieza `auto:` y `verified_by` es null. | §7 |
| 17 | E | Capa 3 únicamente bajo `derived/`; todo payload bajo `derived/` capa 3. | §5, §17 |
| 17b | E | Payload de capa distinta de 3 no lleva códigos FDI en GLB `extras.uos_fdi`/`_REGION_ID`, ni propiedad PLY `region_id`. | §10 |
| 17c | E | Asset capa 2 tiene `derived_from` salvo justificación de extensión fidelity; registro auto: declara regulatory. | §5, §7 |
| 17d | E | `clinical/`: sin valores layer 3; inferred nunca layer 1; medidas no inferidas; layer 2 con derived_from. | §11 |
| 17e | E/W | PHI, deidentification, applied_to y fechas; Gaussian de volumen measured o con density necesita `CleanRecognizableVisualFeatures`; uso permitido por consentimiento; uso ausente avisa. | §11, §12 |
| 17f | E/W | Assets derived tienen sidecar y éste declara modelo, fuentes, encoding; labels son FDI ISO 3950; referencias resuelven. Fuente unresolved de clinical inference avisa y señala procedencia incompleta. | §17, §18 |
| 17g | E | Manifiesto exhaustivo: toda entrada declarada como asset URI/part/sidecar, salvo manifest, views, chain y firmas; nombres no duplicados; directorios ZIP vacíos. | §4, §15 |
| 17h | E en 4 | External URI content address con hash igual; embedded URI es path. | §8 |
| 17i | E/W | GLB/KHR splats: scale >=0, opacity [0,1], quaternion unit dentro tolerancia, grados SH completos; si no se puede leer payload comprimido/sparse avisar. | §10 |
| 17j | E/W | Todo payload que declare `encoding.dtype:int16-le` comprueba byte length/count, count frente al primer source asset `.glb`/`.ply`, códigos FDI/0 desde bytes y hash de POSITION si presente. `derived/seg_*` no puede declarar otro dtype. Otra forma de segmentación se acepta con aviso de que no se comprobó. | §10, §17 |
| 17k | E/W | Vistas con volumen tienen mpr/clip_planes; sin volumen null/ausentes; up no paralelo y FOV 1–179 (aviso). | §14 |
| 17l | E | Orden y versión de chain: version=i+1; created no retrocede. | §13 |
| 17m | E | Nodo con `uos_gs_uri` apunta asset declarado y su matrix coincide con transpuesta del registro frame→canonical, tolerancia absoluta 1e-4 + relativa 1e-5; omitida = identidad. | §9, §10 |
| 17n | W | No hay ni occlusion ni registro de mordida; falta clearance en capa 3; falta fit_for en registro; canonical no tiene convención anatómica útil ni está conectado a frame con convención útil. | §12 |
| 17o | E/W | Locator solo external; locator identifying en pseudonymized/anonymized error; cualquier locator avisa por destino no comprobado. | §8 |
| 17p | E/W | Dental record y extensión juntos; entries según catálogo, IDs estables, target/field no duplicados ni contradictorios, convenciones exactas, purpose consistente, privacidad y referencias. Texto/escala no revisados avisan; huecos no son finding. | §11, Apéndice record |
| 17q | E | Volumen: frame LPS y UID; sidecar UID coincide; guided_surgery requiere max_error_mm. | §12 |
| 17r | E | Measurement error estructura/enum/nonnegative/null/method; sin extras. | §11 |
| 17s | E | Correcciones: model_output permitido; corrections válidas/no vacías excepto ausentes; `unchanged` no puede tener; dientes viajan; límites de vertices. | §17 |
| 17t | E | Densidad descriptor acorde al schema/perfil, density column existe, color_gain finito y >0. | §10 |
| 17u | W | Descriptor measured=false con alguna columna measured=true. | §10 |
| 17v | W | IDs frame/registration/visit duplicados, asset visita desconocida, frame no mm/right. | §6, §7 |
| 17w | W | Volumen sin sidecar; descriptor discrepante frame/count; missing occupancy; splat sin mode/kernel/colorSpace; PLY de escena no nombrado por su node, o asset layer3 nombrado por un node de escena. | §9, §10, §12 |
| 18 | E | `used ⊆ extensions`, `required ⊆ used`, uri extensión no-null referencia asset declarado. | §15 |
| 19 | W | Extensión declarada pero no usada; una advertencia por required. Una used desconocida no genera finding de validación. | §15 |
| 20 | E/W | canonical units != mm error; reglas de fidelity provenance. | §6, extensión fidelity |
| 21 | E/W | Reglas de origen/proceso fidelity; clinical alternatives sin selección avisan. | §5, extensión fidelity |

## Otras reglas normativas que alimentan esos checks

- Contenedor ZIP STORE: nombres ASCII, relativos, slash, sin `..`; manifest primero. Reservar rutas y no esconder payload sin declarar (§3).
- Esquema manifest 2020-12 con `additionalProperties:false` y tipos/enums; objeto JSON no repite key, `uos_version` requerido aunque schema ponga default. Versionado: negar major futuro, tolerar higher minor ignorando/nominando campos y omitir schema; 0.3 alias solo en 0.3. Nunca reemitir ignorando campos (§4, §7, §16).
- Externos usan `sha256:<hex>` igual al sha256 declarado, `external=true`; no fetch. Internos URI path. Los locators son opcionales, no contrato y no se resuelven. Directorio digest preferentemente UID + pixel hash si completos; de otro modo nombre + file hash (§8, §12).
- Grafo de registros no dirigido: inversa al recorrer atrás, composición derecha-a-izquierda, ruta shortest, empate sequence ids lexicográfica desde asset a canonical; no promediar caminos. Units mm, handedness right, transform row-major. Cada asset visit debe existir (missing visita avisa), vista sin visit existente error (§6).
- Todo identificador, campos, enums, propiedades y restricciones de cada objeto core como declara el schema; assets exhaustivos, visits, frames, part, external/local y regulatory layers (§7).
- PHI state explícito; `quarantined` se trata como `identified`. No nombre, pseudonym aleatorio o HMAC (no hash plano). Anonymized/pseudonymized requieren deidentification; missing volume/image2d applied_to avisa; Gaussian layer measured o con columna density exige clean visual features; date shift solo identified. No serial de device. Purpose debe ser consentido. No inferir HU desde Modality/rescale (§11–12).
- Extensiones additional, used/required coherentes; prefijo uos reservado; extensiones add-only van used y no required; payload también hash (§15).
- Todos los payloads bajo derived son layer3, reversibles; sidecar con model/source/encoding. Seg binary int16-le por vertex/Gaussian; códigos en capa inferida son string en JSON y no empotrados en layer1/2. Clinical inference separado, alternativas preservadas, provenance/evidence y revisión (§10–11, §17).
- PLY: leer header, tipos y orden de propiedades, ASCII/binary little-endian; densidad por descriptor explícito o profile defaults twin=sample/fitted=sum; si el descriptor no declara semántica no se adivina. `grey_range` se lee del descriptor o, para perfiles heredados twin/fitted sin bloque density, del comment `hu_range`; grey = low + density*(high-low), nunca HU. Para `sum`, evaluar todas las gaussianas sin cutoff con distancia Mahalanobis, escalas lineales y quaternion PLY wxyz. La escena usa glTF accessors, normalización, SH y `color_gain`; la agregación de un color único de pieza no está especificada. El centro se lleva a canonical por registro (§9–10, §17).
- GLB: parse GLB JSON+BIN chunks and glTF accessors/bufferViews/strides/components; mesh root canonical, splat children transformed, matrix GLTF column major. KHR Gaussian semantics and validations as check 17i; scene extras/fdi rules. Views camera and volume pairing (§9–10, §14).
- Dental record: exact four convention texts, fields/catalogue and conditional notices as Appendix record; block notice makes nondistributable; unknown/not_asked downgrade to warning except lab manufacturing; urgent/asap/stat override; no missing-data validator finding. Values shape, IDs, target conflicts, coding systems, FDI, time ranges, personal fields and identifying fields as text (§11, Appendix record).
- Report requested by `TAREA.md` wraps the above as verdict valid/warning/error; `error` iff any E. `distributable` derived independently using §15: privacy state, deidentification, each PLY descriptor, locators, purpose+consent, layer isolation, record block/review flags, and valid container. Report findings include section/message/path; routine warnings remain findings but status warning per assignment.

## Datos de lectura (`lector leer`)

- `centro_mm`: posición de la gaussiana en el índice 680 (contando desde 0) de `scene/field.ply`; transformar su frame a canonical con la regla de registros anterior.
- `gris_field`: density of Gaussian index 680 under the descriptor reading/profile and grey range (or legacy PLY header comment). `gris_field_fit`: density from `derived/field_fit.ply` at the canonical center; use sum of all Gaussian contributions `rho*exp(-m²/2)` for `sum`, sin cutoff 3-sigma de render. Convert density to grey as `low + rho*(high-low)`; the range is not HU.
- `color_diente_44`: componentes sRGB normalizadas `[0,1]`, leídas de la información de color de capa 3 para FDI 44. La norma define tres tercios CIELAB en clinical JSON y colores SH gaussianos individuales en la capa de apariencia, pero no define un RGB resumen único de la pieza. La agregación elegida desde la capa de apariencia queda en `dudas.md`.

## Interpretación y límites a registrar en dudas.md

Solo se registran ambigüedades reales del texto: no se completa con conjetura una regla sin especificar. Lo que sea requisito claro y no esté implementado no cuenta como duda; se programa antes de pasar los 20 contenedores. El contrato de informe de esta tarea añade `verdict`; `external_count` se conserva porque el check 6 lo exige.
