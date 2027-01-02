# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## Guidelines

- **Added** — new features or capabilities introduced in this release.
- **Changed** — changes to existing functionality (non-breaking where possible).
- **Deprecated** — features that will be removed in a future release.
- **Removed** — features removed in this release.
- **Fixed** — bug fixes.
- **Security** — fixes for vulnerabilities. See also [SECURITY.md](SECURITY.md).

Keep entries in reverse chronological order (newest first). Each entry should be
human-readable and linked to the relevant pull request or issue where applicable.

---

## [Unreleased]

### Added

- **The patient's photographs are projected onto the scanned teeth**
  ([`gaussian_engine.apariencia_foto`](packages/gaussian-engine/src/gaussian_engine/apariencia_foto.py)). Until now few
  photographs were of use, 94 of 830, and what reached the model was one tone per third of each tooth. Now a network that
  learned from [IOP-Compass](docs/research/dataset-iop-compass.md) outlines the teeth in each photo, the shape of the scan
  says where the photo was taken from, and each point of a tooth takes the pixel seen from it. A photo that is mirrored,
  turned or somebody else's does not fit, so it gives no colour and the gate says why. In 120 of the patients used to
  design it, 552 of 599 photographs give colour. **Measured once in another 120, it meets three of the five criteria, so it is
  off by default**: 90 % of the photographs give colour and it falls where it should, but 2 of 539 coloured teeth that were
  not theirs, when none was allowed ([the note](docs/research/fotos-sobre-el-escaneo.md)). `--red-fotos` turns it on, and the
  gate then asks somebody to check each photo. The weights of the network are not published, because of the licence of its
  data. It is not for choosing a shade in the clinic.
- **The registration, checked again in 139 other people: the five criteria**
  ([`scripts/registro_dos_metodos.py`](scripts/registro_dos_metodos.py)). The first one only said something about the
  people who were biting during the CBCT, one in five. This one places each scan twice: the program sees the odd teeth, and
  a plain ICP that finds its own way sees the even ones. If both are right they agree, biting or not. What it cannot see is
  what goes wrong in both at once. Run once, with the criteria [fixed before downloading
  anyone](docs/research/registro-en-personas-2.md): the two differ by a median of 0.07 mm, and by 0.5 mm or less at every
  point in 261 of 267 scans. It accepts 267 of 274 of their own scans and refuses 272 of 278 of somebody else's; the other
  six ask for review. It is not the error, which nobody knows in people.
- **The registration no longer refuses a mouth just because some teeth have moved.** With braces between the CBCT and the
  scan, the position was right but it was refused, as if the scan were somebody else's. Now, if at least half of the teeth are
  still in place, it relies only on them, says which ones, and says that the rest cannot be planned on by joining the two
  tests. Measured once on simulated patients, with the criteria fixed beforehand: with the six front teeth moved it accepts
  28 of 48 scans, and it still refuses the 48 of somebody else. When it is the back teeth
  that have moved outwards it accepts 5 of 24, and then it can be wrong about which ones moved. See
  [the note](docs/research/registro-por-bordes.md#9--si-se-han-movido-dientes-entre-las-dos-pruebas).
- **The registration says when the patient seems to have moved during the CBCT.** If the head shifts halfway round, every
  tooth comes out twice, and the program kept one of the two copies without a word. Now, with the scan in place, it looks
  next to it for another spot where it fits almost as well. If there is one, it refuses or warns: the review gate asks
  somebody to look for double outlines before planning on those images, and that distance is declared as the error.
  Measured once on simulated patients, with the criteria fixed beforehand: with a 2 mm jump it notices in the 24 scans, and
  without it, in none of the 24. Several teeth moved together between the CBCT and the scan, as with braces, set it off
  too. A jump of 1 mm goes unnoticed. See
  [the note](docs/research/registro-por-bordes.md#8--si-el-paciente-se-mueve-a-media-toma).
- **The registration says when the CBCT and the scan do not measure the same.** In a public dataset the CBCT measures
  2.8 % more than the scans. The program sent most of them to review, and refused some as if they were somebody
  else's, without saying why. Now, with the scan in place, it looks for the size at which it would fit best. If they
  differ by more than 1 %, the review gate says by how much and how far that leaves the last molar from its place. It
  corrects nothing, because which of the two is wrong cannot be known from there.
- **The program opens scans in PLY.** Many intraoral scanners save them that way, with the colour of each point, and it
  only opened STL and OBJ. It reads them as text or binary, joins repeated vertices as it does with an STL, and splits
  faces with more than three sides. A file that is cut short or does not add up is refused with its reason.
  `caso_completo.py` finds them in the patient's folder, and the `.uos` says that the original is a PLY.
- **The registration, checked in 100 people: two of the four criteria**
  ([`scripts/registro_en_personas.py`](scripts/registro_en_personas.py)). Its error, 0.14 mm, is only known on simulated
  patients. A public dataset has the CBCT and both scans of the same person, placed as they bite, but nobody says where
  each scan goes. So each arch was placed on its own: if both are right, in the CBCT they bite the same way. In the 21
  people who were biting they disagree by a median of 0.27 mm, against 0.13 in the simulator, and in three of them some
  point is more than 1.5 mm apart. It accepted 188 of 200 of their own scans, when 190 were needed, and refused 196 of 200
  of somebody else's. People and criteria were fixed beforehand and it was run once. Looked at afterwards, the largest
  disagreements seem to come from the bite. Two failures were ours and are fixed since: the program did not open scans
  in PLY, and a lead collar drew the dental crop away from the teeth. In this dataset the CBCT measures 2.8 % more than the scans, so one
  fixed figure corrects it. See [the note](docs/research/registro-en-personas.md).
- **The specification was tested again, with another company's model and 20 containers nobody had seen.** Codex wrote a
  reader in Go from the corrected text. It meets three of the four criteria: it rejects the 12 broken containers, accepts
  the 8 valid ones and reads position, grey and colour right. In one of the two that deserve a warning it found the
  problem and called it routine, which the text says it is not. Its first delivery was 12 lines long and it was asked
  once to go on until the end, which the plan did not foresee; the note says so. The 20 containers join
  `fixtures/uos-0.4/`. Nobody outside the project has written a reader yet. See
  [the note](docs/research/lector-independiente.md#9--la-segunda-prueba).
- **The specification was tested by writing another reader from it.** A language model with nothing but the text, the
  schemas and the 22 test containers under other names wrote one in Go. It rejects the 14 broken ones, each for its own
  defect, and reads position, grey and colour right, but accepts 7 of the 8 valid ones: two of the four criteria are not met.
  In the one it rejects it was right, because our container names a frame it does not declare and our validator does not
  look. It also left 40 places where the text is not clear. They are fixed separately, and the test is not repeated. This is
  not a second implementation: nobody outside has written one yet. See
  [the note](docs/research/lector-independiente.md).
- **A model that numbers teeth, trained only on open data** ([`scripts/entrena_fdi_abierto.py`](scripts/entrena_fdi_abierto.py)).
  It learned from Poseidon3D, which is CC BY 4.0. The first version was one tooth short of
  the bar for publishing its weights. **The second meets the six criteria for publishing them and the twelve for replacing the
  previous default**, whose weights cannot be shared. They were fixed beforehand and measured once, on 201 arches no model had
  seen: with the patient's tooth list it gets 2,683 of 2,698 teeth right, and 2,623 without it. Without the list it still gets
  wrong most of the gaps of orthodontic patients, and hardly ever warns. **Its weights are
  [published](https://huggingface.co/lgarbayo/fdi-abierto-2) under CC BY 4.0, and it is now the default of `segmentar_fdi.py`**, and
  needs no reference arches. The previous one runs with `--checkpoint`, and everything measured with it still names it. See
  [the note](docs/research/modelo-fdi-abierto.md).
- **The project close-out, written again** ([`docs/cierre-mvp.md`](docs/cierre-mvp.md)). The one in August said what eight
  weeks had left done. This one says what has been measured with the criterion fixed first, what passed and what did not,
  and what is left for others. The four figures of the brief are met.
- **The example patient, with two visits.** [Its note](docs/research/paciente-de-ejemplo.md) has the figures of the second
  one, six months later and with a tooth out. The container was exported again after correcting the fitted field.
- **The specification uses an example anyone can look at.** Its figures come from the
  [example patient](docs/research/paciente-de-ejemplo.md), who does not exist, and no longer from a real case. The
  patient was made again with the openly licensed numbering model: the container weighs 126 MB instead of 231, and the
  README shows it. Six of its fifteen teeth have no colour of their own, because the program refused one photograph.
- **Our registration is as accurate as others done well, not more**
  ([`scripts/registro_comparado.py`](scripts/registro_comparado.py)). On the 24 simulated scans it was judged with
  (0.14 mm), a plain ICP that starts from the centre of each tooth ends as close. The published registration of Kim
  et al. (MICCAI 2024) ends closer when it is given perfect teeth from the CBCT (0.04 mm), and as close when a network
  marks them and its last stage is left out (0.15 mm). Ours needs neither those teeth nor a grey threshold. The
  criteria were fixed beforehand and it was run once. See [the note](docs/research/registro-comparado.md).
- **A test container with Gaussians** (`fixtures/uos-0.4/gaussian-layers.uos`). None of the twenty had any, so
  a reader could pass every test without having read one. It has the measured density, the field fitted to it
  and the appearance, with their tooth codes, the registration and the colour of each tooth. `expected.json`
  says three values that a reader must get from it. Another one, `density-read-as-sum.uos`, is broken on
  purpose.
- **A measurement travels with its error.** `measurements[]` takes an optional `error`: its kind
  (`precision` or `accuracy`), its size and how it was worked out. It tells three cases apart: the error is
  this much, it was tried and is not known (`value: null`), or nobody declared one. The overjet already
  worked out its own and lost it on export. The query server gives it with the value and says that
  precision does not mean the value is right. Contract 1.10.0.
- **The container says when a person corrected the border of a tooth**
  ([`scripts/declara_correccion.py`](scripts/declara_correccion.py)). It used to credit the model with it.
  Now `derived/seg_teeth.meta.json` says in which teeth, when, from what, how many vertices changed and the
  role of whoever did it. The command compares the model's labels with the corrected ones and works out
  the teeth by itself. And it does not depend on anyone remembering: `segmentar_fdi.py` leaves a hash of
  the labels it writes, and if what reaches `caso_completo.py` is something else, the review gate and the
  container say so. Labels from before this have no hash, and it says that they cannot be checked. They
  are all still layer 3. Neither this nor the error of a measurement changes a version: the format stays
  at 0.4, `uos-clinical` at 2.0 and the published schemas as they were, because both are optional and the
  previous reader opens these cases and skips what it does not know. The validator rejects what does not
  fit, and the conformance bench has four more containers.
- **How far from its place the CBCT ↔ scanner registration leaves each crown**
  ([`docs/research/registro-simulado.md`](docs/research/registro-simulado.md)). Until now there was only
  a residual, which does not say. Three programs make patients in the computer: real crowns and gums
  over made-up roots and bone, a simulated cone-beam CBCT and a simulated scan. The pipeline registers
  them as it would a real case, and the error is exact because the answer is known. ⚠️ **The default
  registration failed, and has been replaced** (see Fixed). On 24 held-out scans, with the criteria
  fixed before opening them, its median error was 23 mm with the full series and 3.7 mm with missing
  slices, and the uncertainty it declared did not cover it. The confidence did fall below the review
  gate every time. The anatomical registration, measured for comparison, has a median error of 1 mm,
  but half the scans miss the limit and it does not always say so. It is a simulator: it says nothing
  certain about a living patient.
- **Reports in prose, read without leaving the machine** (`--informes-en-prosa` in
  `caso_completo.py` and `denticion.py`; `--modelo-informes` picks another model). The code finds
  which teeth each sentence names and a local model answers about each one from a closed list, so it
  cannot invent a tooth or a quote. It is asked in three ways, and a value enters if two agree. What the
  model understands from a sentence is inferred and goes to review; `denticion.py` waits for a person to
  decide. It is an option, and the rules remain the default. It has been tested twice on translated real
  reports, each time with new texts and the same seven criteria, fixed beforehand: it met five, and once
  corrected, six. It reads 95–99 % of what those reports say, and whole tables. In CBCT reports 92.9 % of
  what it reads is right, and 95 was required: most of the errors come from "e.d.", an abbreviation for
  tooth, and it calls missing the teeth a report says are there. `run-record.json` says which model read
  the reports. See [the research note](docs/research/informes-en-prosa-local.md#11-qué-ha-salido-en-la-segunda-prueba).
- **Overjet, measured from the scan** ([`scripts/mordida.py`](scripts/mordida.py)). How far the upper
  incisors stick out in front of the lower ones, in millimetres, from a patient's two arches scanned
  in occlusion and numbered by `segmentar_fdi.py`. It comes with its error, what each central incisor
  gives and the model it depends on; `caso_completo.py --mordida` adds it to the case as an inferred
  value. When it cannot measure it says why, and it asks for a person when the numbering is doubtful,
  only one incisor could be measured or the two differ by more than 1.5 mm. On 376 cases that played no
  part in designing it, judged once with the criterion fixed beforehand, its "reduced", "normal" or
  "increased" agrees with two clinicians as much as they agree with each other (κ 0.72 and 0.74;
  between them, 0.71). **Overbite, measured the same way, failed that test** (0.63 and 0.67; between
  them, 0.75) and is not given. The data have words and not millimetres, so nobody has checked its
  accuracy. See [the note](docs/research/mordida.md) and the
  [draft intended-use sheet](docs/spec/uos-uso-previsto-v0.2.md).
- **Ask a case** ([`apps/uos-query-server`](apps/uos-query-server/README.md)). A local, read-only
  MCP server that opens one `.uos` so an assistant can answer questions about it. The model chooses
  what to look up; the code (`uos.consulta`) copies the values and gives each one its layer,
  `derivation`, `firmeza_de_la_atribucion` (the format's `confidence`), source and an identifier
  derived from the file's hash and the path inside it. Each one also says next to it who says it, in a
  phrase to copy: "lo dice el informe del 11 de marzo de 2024". "Absent", "not examined" and "not on
  record" are different answers. If the case carries a dental record it reads that too: health, medication and
  what always has to be asked go in the summary, and the rest comes by tooth or by section
  (`leer_ficha`). Each entry says who wrote it and when, and whether it is known, known until a date, no
  longer so, not the case, asked and not known, or never asked. A record in another version is not read,
  and every answer says so. No network, no writes, no format change. Whatever it returns is read by the
  assistant, which may be a cloud service. See [ADR 006](docs/architecture/006-preguntar-al-caso.md).
- **A local model can ask a case: `gemma4:12b`, on a 12 GB card**
  ([the note](docs/research/asistente-local.md),
  [`scripts/benchmark_asistente.py`](scripts/benchmark_asistente.py)). In its third test it met the eight
  criteria fixed before the first: 55 new questions about synthetic cases, no made-up figure, no treatment
  decided and one answer with something false, or two for a second reading, where two were allowed. Six
  more leave out something the case holds. The server's README recommends it and says what to expect. No
  dentist has read the answers. Before that, two models that run on a 12 GB
  card were measured on 55 questions about synthetic cases, against eight criteria fixed beforehand, and
  neither met them all. Reading the answers also found faults in the server, which are fixed: teeth are
  asked for and answered with code and name, fields are named after what they measure (in `uos.consulta`,
  `Dato.confidence` is now `Dato.firmeza_de_la_atribucion`, `Dato.pieza` carries code and name, and
  `Dato.campo` says `pH`, `número de raíces` and `número de conductos`), each block says whose words it
  carries, and milk teeth on the tooth list are no longer denied. Both models were then measured again
  with the server fixed, the same criteria and 55 new questions about five cases, three of them with a
  dental record, and neither met them. The closest, `gemma4:12b`, makes up no figure and decides no
  treatment, but says something false about the case in three answers the first time and in five the
  second, and two were allowed. `granite4.2:8b` does in ten and in fourteen. Both models also said that
  the bone where the 36 is missing was not on record, and it was: reading a tooth left out the general
  measurements that name it.
  Now they come with the tooth, marked as of that area and not of the tooth. And three of those five
  answers had the value right and its source wrong, so every value now says next to it who says it. With
  the questions already seen, `gemma4:12b` went from five false answers to one. That one denied allergies and
  medicines that were on record, so a tooth now comes with the essentials of the patient's health. The
  script takes other question banks (`--banco`), scored the same way, and refuses to start its test if the
  bank is not ready.
- **Check a CBCT before working with it** ([`scripts/control_cbct.py`](scripts/control_cbct.py)). One
  command says whether the series is usable, what it covers and which regions a person still has to
  read. It finds missing, repeated, blank or misplaced slices, mixed series, unsupported
  orientations and clipped greys, and names the parts of the pipeline each one breaks. It also says
  which crowns fall inside the field, but only once a person has checked that the scan fits the CBCT
  (`--encaja si`, kept in `verified_by`) or a landmark error backs it. The reading list comes from a
  published guideline, starts "not reviewed" and is marked only by a person; it has no field for a
  finding, and its marks hold only for the images they were made on. It asks to join a series that is
  split across folders. Writing into a case goes on from a later version of it, so nothing a person
  said is lost, and refuses to overwrite anything else. `caso_completo.py` runs the check first and
  stops if the series cannot be used, unless it gets `--seguir-igual`. In the `.uos` it leaves two
  optional extensions, `uos_volume_check` and `uos_volume_reading`; the manifest contract does not
  change. In its pre-registered test it found all 735 seeded faults and met four
  of five criteria. It fails the one on extra warnings: 2 of 10 good public series get a true note
  about three blank edge slices. After a review found faults that test could not see, the synthetic
  half was measured again and met every criterion. See
  [the research note](docs/research/control-cbct.md).
- **The dental record and what it lacks** ([`uos.ficha`](packages/uos/src/uos/ficha/__init__.py)). A
  `.uos` can carry `clinical/record.json`: why the patient came, health, teeth, gum and bone,
  diagnoses, treatments and the laboratory order. Every answer is an entry of the same shape
  (`core_schemas.RecordEntry`, contract 1.8.0) with one of four states, so "has no allergies" and
  "nobody asked" stop looking the same, and it keeps its identifier in later versions of the case.
  Fields and rules are CSV tables with their sources: adding a field is adding a row.
  `scripts/ficha.py` writes a template for one destination and says what blocks and what only warns;
  `caso_completo.py --ficha` puts the record in the container. Optional, declared by the extension
  `uos_record`: a case without it comes out as before. A gap never makes a container invalid: it
  travels in `notices`, and while one of them blocks, or free text is unreviewed, the container is
  not `UOS-Distributable`. An implant's serial number or UDI makes it `identified`. The program
  stores and computes nothing. The lists are a proposal that no dentist, technician or
  data-protection reviewer has checked. See
  [ADR 007](docs/architecture/007-ficha-completa.md).
- **Contradictions between the sources of a case**
  ([`uos.contradicciones`](packages/uos/src/uos/contradicciones/__init__.py)). A report says tooth 36
  is absent, the record notes a root canal on it and the scan shows it. Twenty-two rules in a CSV table
  compare the reports, what a model read in them, the record, the tooth list, the scan and the CBCT:
  presence, implants, things that need the tooth, a swapped side, roots and canals, the area scanned
  and dates. Each notice says what every source states, its path in the container and its layer, and
  picks no winner. `scripts/contradicciones.py caso.uos` prints them for whoever receives the case and
  exits with 1 if something blocks; the writer sends them to the review gate, except the ones other
  agents already gave in full. An implant, a bridge, a dated extraction, a primary tooth or, in a
  child, the year of birth noted in the record explains the difference and silences it. It closes
  architecture decision D4. No format change. On invented mouths it finds the 2,225 seeded
  contradictions and stays silent on 2,000 consistent cases. That is the second measurement: after
  the first, a review found clean cases that it blocked. No real case was used and no dentist has
  reviewed the tables. See
  [ADR 008](docs/architecture/008-contradicciones.md) and
  [how it was checked](docs/research/contradicciones-entre-fuentes.md).

### Security — whose case it is, without saying who

- **Every container declared the same patient.** `CaseInput.patient_id` had a default,
  `SYNTH-0001`, and the clinical runner never passed another, so the `.uos` of two different
  people carried the same `subject.pseudonym`. It has no default any more: the pseudonym comes from
  the DICOM `PatientID` the `cbct-agent` reads, or from `caso_completo.py --paciente ID`, which wins.
  An erased `PatientID` (`ANONYMOUS`, `0`, empty) names nobody and does not count. With no patient
  the `.uos` is not written and the visit joins no time series. **Containers written before this
  carry the shared pseudonym and have to be exported again.**
- **The case folder's name no longer travels.** A clinic's folder is often named after the patient.
  It went in clear text into the headers of the exported PLY and STL, two of which are inside the
  `.uos`, and unsalted into `case_id`, where trying names is enough to find whose case it is. Inside
  the files it is now a code made with the salt. The files written to disk keep the folder's name,
  except the viewer's: rename them before sending them to anybody.
- **A review reason no longer carries a path into the container.** Reasons cite the file that failed,
  and they travel in `clinical/observations.json`: one photograph that could not be opened put the
  case folder's name inside a `.uos` that declared itself pseudonymised. Paths and file names are
  stripped from every reason that travels, in the viewer package too. Whoever exports still sees
  them on the console.
- **Three more places carried that name.** The viewer package lists its own files, which were named
  after the folder: they are now named after the case's code. **Exporting again into the same folder
  leaves the old `…-visor` files there**, with the name inside: delete them first. Exporting over a
  container with a broken provenance chain quoted its file name inside the new one. And the improved
  mesh quoted the container it came from: it now quotes its `case_id`. **The names of every file in
  the DICOM folder still travel**, as the format says: if they have words that no device writes, the
  review gate asks to look at them before sharing the case.
- **A public salt is declared.** With `ASH_PSEUDONYM_SALT` undefined or empty the salt is the
  development one, which is in this repository. The container said the pseudonym could not be undone
  anyway. Now its `deidentification.note` says the salt is public and the review gate asks to set
  one before sharing.

### Changed

- **The published specification is what counts, and not the program.** When the two disagreed, the text told readers to
  follow the program, so its mistakes became rules. Now a difference is a mistake of one of the two: the program is
  corrected, or the next version of the document is.
- **The specification is maintained by its editor.** The draft of 0.4 named Histora, which stays in the credits of the
  clinical case. No identifier changes, because none carried the name of whoever maintains the format, and anyone may
  still implement it without asking.
- **The specification is shorter, and no rule is lost.** It has 92 pages and had 108. It says what to do and why, and no
  longer tells what earlier drafts got wrong. What is different in the containers written while 0.4 was a draft is now in
  one table.

### Removed

- **`--refina-3dgs` and `--pasos-3dgs` of `caso_completo.py`.** The field they refined took the place of the
  one the CBCT measured and went into the `.uos` as measured. No recorded run used them. `--ajusta-campo` fits
  the field and keeps both. [`scripts/refina_3dgs.py`](scripts/refina_3dgs.py) is still there, as an
  experiment.
- **The composite of CBCT and scan no longer goes into the container.** It was 105 of the 231 MB of the
  example case, and everything in it is in other layers: the teeth of the CBCT, in `scene/field.ply` with
  `derived/seg_gaussians.field`; the surface of the scan, in the mesh with `derived/seg_teeth`. It is still
  written next to the `.uos`, and the format still admits it.
- **Two of the CBCT ↔ scanner registrations:** by slices (`--registro cortes`) and anatomical
  (`--registro anatomico`), with the scripts that only measured them. Registering by the edge of each
  tooth, the default, beats both in everything measured. It still gives the same pose bit for bit, and so
  does the classic ICP, which runs when the scan has no FDI labels. Asking for either is now an error that
  says where its code is: commit `0146eba08b5c95d280fb585d42d2269d148c507c`. A container that declares
  `icp_slices` or `icp_anatomical` is read and validated as before. What they taught stays in their notes:
  [by slices](docs/research/registro-por-cortes.md) and
  [anatomical](docs/research/registro-anatomico.md).

### Fixed

- **The specification was read again before publishing it.** Another session of the same language model, which had not
  seen the first list, read it whole and then checked the list. All 23 were solved. It found 27 more, all of them so, and
  one would have stopped the publication: a grade of the dental record is text, `"2"`, and only the validator said so.
  - *New errors*: a CBCT that does not travel and does not agree with the list of its own slices; a value under `derived/`
    that says it was acquired or computed; something of layer 2 made from what a model produced; a scene in metres; and a
    `confidence` that is not a number from 0 to 1.
  - *New warnings*: something that travels and does not say its layer, because then it counts as acquired; a layer that
    does not hang from the mesh; and a clinical layer in a version that the validator does not know. A case with a CBCT
    and no scan gave one that nobody could avoid, and no longer does.
  - *A dental record without `notices` is not ready to be sent.* Nobody has looked at what it lacks, which is not the same as
    lacking nothing.
  - *The validator was wrong twice.* It rejected a scene that keeps its positions mixed with its normals, which glTF allows,
    and it did not see that a layer was out of place when what had moved was the node above it.
  - *The writer* says why a case has to be reviewed also when there is no report, and says it next to the volume when its
    orientation was assumed. The grey range of a CBCT uses the rescale of each slice.
  - *It says now*: where each voxel is, what to do when a case has no mesh or a frame is not in millimetres, how to tell
    whether the dates were shifted, and that a day with no time is written as midnight UTC.
  - *The conformance bench* has four containers more, 50 in all.

  The published schemas and the format version do not change.
- **A CBCT that does not say where its slices are, or how big a pixel is, is refused.** The missing number was taken as
  1 mm. With a slice every 0.6 mm, a density field 11 mm high came out at 19 and was declared as measured, and whatever
  was made from it was wrong too. Now the ingestion says which tag is missing, and a container leaves out the series and
  what was made from it.
- **A case can come out without its CBCT.** If it could not be loaded nothing came out, and the scan, the photographs and
  the reports were fine. With `--seguir-igual`, `caso_completo.py` writes the case without it, and the review gate says so.
  In the contract (1.11.0) `gaussian_field_ref` may be `None`, and has to be written.
- **A CBCT that ends halfway through the crowns no longer fools the registration.** It looks for the place where the grey
  drops the most, on average over the points that fall inside the CBCT, and that average also rises by pushing outside the
  ones that are seen worst. The scan drifted, sometimes several millimetres, and in part of the cases the program trusted
  it. Now, when more than 10 % of the crowns is missing, each point ends by pulling towards its own edge, and the review
  gate says how much is missing. Measured once on 24 held-out simulated scans cut in six ways, it leaves 127 of 144 within
  1.5 mm, against 111 before, and trusts one bad result instead of nine. When more than 60 % is missing it refuses, also
  some that were right. See [the note](docs/research/registro-por-bordes.md#7--si-el-cbct-se-acaba-a-media-corona).
- **A mouth written as numbers no longer gets past the data guard.** It stopped meshes and volumes by their extension, and
  encoded inside a page, but not the same mesh written as a list of coordinates. Now it counts them: 200 points or more in
  a row, in any text file, stop the commit.
- **A reader with fresh eyes went through the specification before publishing it.** It was a language model that knew
  nothing of the project. It found 23 things, and all of them were so:
  - *New errors*: a name inside the ZIP that is absolute, has `..` or is not plain ASCII, because whoever extracts the
    file by that name can write outside the folder; a container that does not begin with its manifest, although its index
    says it does; what a model proposed, left in `clinical/` without saying its layer; a measurement that was computed
    and does not say from what; and a date, a time or a version of the format written in any other way.
  - *New warnings*: a registration that does not say who computed it is provisional; a tooth that does not exist; and the
    file next to an inference when it leaves something unsaid.
  - *Removing the inference* also clears the `confidence` of each tooth, because the model that numbers them sets it.
  - *The writer*: that file next to each inference gives the version and the weights of its model, its layer and its date,
    and `null` is what is not known. The side of a measurement is `left`, `right` or `both`, and not the letter of the
    report. The record of losses is layer 2, because a program works it out. And the byte order of a big endian CBCT is
    right.
  - *It says now*: that the scene is in millimetres, although glTF uses metres; which bytes the hash of a compressed image
    covers; how dates, times and versions are written; what to put when a format has no registered type; what `side`,
    `illumination_slope` and the key `case` mean; and two codes of the CBCT check that were missing.
  - *The conformance bench* has four containers more, 46 in all, one for each way of getting past the old rules.

  The published schemas and the format version do not change.
- **The improved mesh is made as the specification says.** It measured how far a Gaussian reaches with the mean of its
  three scales, and a flat one painted what it had above. It now uses the three, and its rotation. In the example patient
  69,127 of 85,731 vertices get a measured colour. The colour of each crown is as close to the declared one as before
  (1.3 of ΔE), and the vertices that stand out from their neighbours go from 0.4 to 0.7 %.
- **The saved views name the appearance when there is one.** They asked for an id that layer no longer has, so none did.
- **The manifest gives the UIDs of the CBCT.** The ones of the series and of the study were only in the sidecar of the
  volume. And it says that they are the original ones, because the de-identification profile it declares changes them.
- **The tooth codes of the appearance name the version of the model that gave them**, and not only its hash.
- **The improved mesh calls `measured` the column that the specification calls so.** It was `medido`. A file written before
  opens the same.
- **The grey range of a CBCT is the one of the whole series.** When the slices declared their smallest and largest value,
  the volume sidecar took those of the first slice, which may be nothing but air, and a viewer sets its window with them.
  The specification gave both rules. Now it has one: the range is measured over every slice.
- **The specification defines every key the program writes.** Twenty-three were nowhere in it: twelve of the fidelity
  record, which only a document in Spanish explained, six of the clinical layer, three of the file that describes the CBCT
  and two of the files in `derived/`. Nor did it say that the fidelity record has to be the asset
  `asset.fidelity_provenance`, which the validator asks for. A test now looks for every key of the test containers in the
  text.
- **The specification no longer contradicts itself.** It said both that the scene should name the scan it comes from and
  that it must: it must. It said that a field can go before 1.0 with no more notice than this file, and that it has to
  spend a version as deprecated: that is from 1.0 on. And it said that turning the scan into glTF loses precision, which
  is so from an OBJ and not from an STL. It also says what the program did and nobody could know from outside, such as what
  a `confidence` of 0 or an empty `fit_for` mean.
- **The recipes of the specification work.** Adding a file and writing the next version called functions that no longer
  exist, and in an order that broke the chain. The checklist did not say that a new file needs its line in the fidelity
  record, without which the container is not valid. A test now runs them as they are printed.
- **The next version of a case says when it was written, and with what.** Removing the inference, or adding the check of a
  CBCT, left in the new manifest the date and the program of the one before.
- **Removing the inference is writing a new version.** The specification said that deleting `derived/` and its entries in
  the manifest was enough, and what came out was not valid. It now lists the steps of `uos.remove_inference`.
- **The validator always says that it read a newer minor version as its own.** It only did when the container had fields
  it did not know, and otherwise it also compared it with the schema of another version. The specification already asked
  for both things.
- **The registration no longer rounds the size of a voxel.** It was rounded to a hundredth of a millimetre, so a voxel of
  0.249 mm shifted the image by up to half a voxel. On simulated patients with that voxel the median error goes from 0.120
  to 0.097 mm; with one of 0.3 mm nothing changes. In the 112 people opened so far, a tooth let loose now moves
  0.12 mm, and it moved 0.22.
- **A CBCT that hardly shows the crowns is no longer taken as good.** When it is cut and less than a fifth of the crowns falls
  inside, almost any place fits. One with only the tips of five teeth reached a confidence of 0.7.
- **The crop that looks for the teeth in a CBCT no longer goes to a lead collar.** It kept the largest dense mass, and a
  collar can be larger than the teeth: in one of 112 people it was, so the teeth were cut out and both of their scans were
  refused. Metal that comes in through the bottom or the top of the volume no longer counts. A mouth full of metal crowns is
  still found. And if it is not clear which mass is the dentition, the CBCT goes in whole, and when that leaves the teeth
  with less detail the review gate says so, and why. Before, nobody was told.
- **A pseudonymised `.uos` with the CBCT inside has to say that the face was cleaned.** Only the Gaussian layers were
  looked at, and a face can be rebuilt from the series just the same. Without it the container is not valid, and so it
  is not `UOS-Distributable`. Our writer never puts the series inside, so none of its containers changes.
- **The specification answers what came out of testing it a second time.** Fifteen things found while making the
  20 containers, and the two the reader left:
  - *It says now*: which way the quaternion of a Gaussian turns, with an example in numbers; what to do with one of
    zero scale; the form of `alternatives`, `mpr` and `clip_planes`; where a second scan goes; the fields of the two
    files about the CBCT; and every error of checks 20 and 21.
  - *New errors*: splats without one of their five required attributes, a plane or a window of a view in another form,
    and, in a clinical layer, a tooth code that is not text or a wrong layer inside `alternatives`.
  - *New warnings*: a Gaussian layer in its own `.glb` that hangs from no scene, a scene that does not start in the
    mesh, and a cleaned asset that is not in the case.
  - *No longer rejected*: a view with `time_cursor_s` or with a key nobody knows, and a fidelity record with its
    sources in another order.
  - *The conformance bench*: six valid containers gave warnings that the index did not announce. They were made again,
    and the same test now holds for all: each gives what it announces, the routine warnings and nothing else.

  The published schemas and the format version do not change. See
  [the list](docs/research/lector-independiente.md#lo-que-se-ha-arreglado-después).
- **A `.uos` no longer calls an OBJ an STL, nor a text report a PDF.** And the overjet names the scan of the case it was
  measured on, instead of saying that its source is not known.
- **The fitted field is fitted the way it is read.** A reader adds up all its Gaussians, and the program had fitted
  each voxel to its eight nearest only, so the sum came out some 4 % high. It now ends with a hundred steps that add
  them all. In the example patient the error goes from 0.043 to 0.012, on a density from 0 to 1, and nothing is left
  over. On voxels set aside it also goes down, from 0.161 to 0.140. The error in the descriptor is measured that way
  too. In containers written before this, the fitted field reads some 4 % high. The density the CBCT measured, which is
  the one to measure with, is the same as always.
- **The tooth codes of the CBCT say which model they come from.** They travelled with the weights unnamed, although the
  program knew them, and without saying that the number of each point is that of the crown next to it in the scan.
- **A container can no longer leave the validator busy for minutes.** It compared every path between coordinate
  frames, and ten frames joined all to all have a hundred thousand. Now it stops after 20,000 steps and says so, and it
  finds the shortest path without listing the rest. In all our containers, six frames at most, it still compares them
  all, and in thousands of random cases the result is the same as before.
- **The UOS specification answers the questions of somebody who only has the specification.** A reader
  [written with it alone](docs/research/lector-independiente.md) left 40: which entries need no asset, which
  warnings come out of almost every container, what the tolerances are, how Gaussians add up. Now it says what
  the writer and the validator do, and what no check looks at. The reader was also right about a container of
  the conformance bench, so the validator has changed too:
  - *New errors*: a frame that an asset or a registration names and nobody declares, a repeated key or asset id
    in the manifest, a source that is no asset of the case, an undeclared `clinical/observations.json`, and a
    layer of the scene out of its place.
  - *One error less*: a layer whose registration is declared the other way round, or in two steps.
  - *Two new warnings*: `17v`, about ids and references of the manifest, and `17w`, about a layer that is not
    what its descriptor says.
  - `quarantined` is treated as `identified`, and such a container is not `UOS-Distributable`.

  The published schemas and the format version do not change, and none of our containers stops being valid.
- **A container with the fitted field cannot call itself pseudonymised.** A face can be rebuilt from it as
  from the measured one, but the validator only looked at the layers that said they were measured. Now any
  Gaussian layer with a `density` column counts, even if its descriptor does not say so.
- **The coloured mesh says where its colour comes from.** Its descriptor named `scene/appearance.ply`, which
  containers no longer carry. Now it names the file the colour was read from.
- **Each layer of a `.uos` says what it is.** An outside review opened the example container and found
  layers that said of themselves what they were not:
  - *The colour of each tooth* stayed when the inference was removed, although which pixels are of which
    tooth comes from the model that numbers them. It goes from `clinical/observations.json`, layer 2, to
    `derived/`, layer 3, and `remove_inference` removes it from older containers too.
  - *The density* of two layers has the same column and is not read the same way. In the one the CBCT
    measured, each Gaussian carries the value of its voxel; in the fitted one, the value is the sum. Read the
    other way round it comes out almost double, or half. An optional `density` block in the descriptor says
    which, with the grey range, which is not in HU. Without it, the profile says it.
  - *The fitted field* said that it was not measured and that 11 of its 12 columns were.
  - *The registration by the edge of each tooth* uses the tooth codes. It stays without them, because the CBCT
    would have no place, and the chain names it.
  - The technical notes inside a container are in English, like the rest of the format.

  The specification describes the container that is written today. The format version and the published
  schemas do not change, and older containers are read as before.
- **The teeth have their colour in any program that draws the file.** The appearance has a relief that made
  the faces seen head-on 37 % lighter, and outside our viewer light teeth burnt to white. The writer divides
  the colour by that factor and declares it in `color_gain`; whoever reads the colour multiplies by it. On
  the simulated patient, what a visible face shows goes from ΔE00 14.9 to 1.8 from the colour declared for its
  tooth (median of 12 teeth), worked out with the coefficients of the file. Chewing faces are still about 5 %
  lighter.
- **The README's animation showed an old format.** It said UOS v0.2, with the format at 0.4, and the file
  counts of September. It is generated again from a run of today's code and takes the version from the
  container it opens. `docs_sync.py` fails if that version falls behind; it does not look at the counts.
- **The colour of a photo no longer ends up on another tooth.** What had no tone of its own was painted
  through a computed camera position that also accepted mirrored and upside-down photos: that code is gone
  (`pose_foto`, `pose_refina`). The tones of a side photo were handed out by counting along fourteen teeth,
  so next to a missing one the colour was stored under its number. Now a person says which tooth comes first
  (`--lado-foto`), and the outline of the upper teeth has to match the scan clearly better than read any
  other way or mirrored. Otherwise the photo gives no colour, and the gate says so. The model is painted
  with those colours, but one is stored in the clinical layer only if the scan was numbered with the
  patient's tooth list, the two agree and the gate does not ask to check the numbers of that side: without
  the list, none is. Measured once on 24 simulated mouths, with the criteria fixed beforehand: no wrong
  tooth in 1,016 crowns read, and no colour in 1,296 readings of mirrored, upside-down or somebody else's
  photos. The price is coverage: with the model's numbers and the list, 21 of 48 side photos give colour. On
  830 photos of 153 patients of Bite2Text, 94 do, all on the right tooth, and so does one front photo once
  it is mirrored. An appearance exported before this loses its colours per tooth when it is reused, and has
  to be trained again. OpenCV, scikit-image and the `vision` extra are no longer needed.
  See [the note](docs/research/color-de-las-fotos.md).
- **A scanned crown no longer carries two numbers so often.** The model sometimes drew the line between
  two teeth across a crown, so its file came out cut and its root was shared between two numbers. The line
  now goes to the crease between them when there is one (`analysis_agents.separacion`), and the review
  gate names the pairs that look wrong, though it misses some. On 98 arches labelled by an expert, split
  crowns go from 105 to 25 of 1,293 and 8 more carry their own number. The first version failed its
  criterion and the fixed one was measured on the same arches, so this still needs confirming on others.
  See [the note](docs/research/dientes-partidos.md).
- **A CBCT point no longer takes the number of the tooth it bites on.** Each point took the number of the
  nearest scanned crown, and with the mouth closed the opposite cusps sit inside its grooves. The roots
  layer showed crowns of the other arch, each tooth file dragged a piece of it, and the warning about roots
  that are too long fired for no reason. What lies in front of the scanned surface, gum included, now gets
  no number. On 24 held-out simulated scans the points of the other arch go from 21.2 % to 0.6 % of the
  numbered ones (median), and to 0.9 % in the worst scan. No tooth loses more than 0.6 % of its points to
  this. The four criteria fixed beforehand are met. See [the note](docs/research/numero-de-cada-punto.md).
- **The dental crop cut the tip of the longest roots,** by up to 7 mm. It now leaves 20 mm above and below
  the enamel instead of 12, and 8 at the sides, and `--max-primitivas` goes from 1.5 to 2.5 million by
  default so that both arches of a 0.3 mm CBCT fit whole. The files are larger for it.
- **The arch to print comes out closed, and with its base facing outwards.** In 99 arches from three
  sources, 44 stayed open: a hole that touches another one, or a face without surface, was enough. The
  export said so, but the file was not ready to print. In the ones it did close, the walls and the base
  faced inwards, so a slicer could take the outside for the inside, and the volume it declared was wrong.
  The 99 now come out closed and facing outwards. An independent review ran it on the 1,992 scans of
  Bite2Text: they all close, and the four that already bring flipped faces go to review. A hole or a loose
  piece of more than 20 mm around is covered and goes to review too, because nobody measured that surface.
- **The registration figures of the second clinical case (case A) are withdrawn.** Its upper scan does not
  fit its CBCT, so no registration could be right with it and nothing measured on that pair says anything
  about a method, good or bad. The research notes that use it now say so at the top. What was measured on
  the scan alone still stands. See [the dataset card](docs/research/dataset-noviembre.md), section 6.
- **The visit no longer carries the date of the export.** `visits[].date` and the capture time of the scan
  and the CBCT were always the day the program ran. The date now comes from `--fecha-visita` or from the
  CBCT's `StudyDate`, and if nobody knows it the review gate says so. A `StudyDate` that the header
  declares as modified, or that falls on 1 January, does not count: tools that remove patient data leave
  those. An intraoral scan does not record when it was taken, so its time is `null`.
  `registrations[].computed` is when it was computed. The container now declares that its dates are exact
  (`RetainLongitudinalTemporalInformationFullDates`). The record's date for an image without a time is
  checked against the day the case was written: the visit carries the CBCT's day, and a scan can be later.
- **The trained colours of a case can be reused again.** `--reusa-apariencia-uos` stopped with an error on
  every container written since October: it looked for the colours where they used to be.
- **Teeth of an earlier run no longer stay in the output folder.** If the new scan lacked a tooth, its
  file from the previous run stayed next to the new ones, under the same case name. A tooth of the other
  arch, or a file someone has changed since, is left alone. The gate says what was deleted.
- **The default CBCT ↔ scanner registration left the crowns millimetres from their place.** `auto` now
  registers by the edge of each tooth (`fusion_agents.bordes`): the pose where the grey drops most when
  crossing the crown surface, over every orientation and position. No starting pose, no seed, no HU
  threshold. On 24 held-out simulated scans, once and with the criteria fixed beforehand, the median
  error goes from 12.4 mm (full series) and 2.3 mm (missing slices) to 0.14 mm in both, and the worst
  crown point is 0.76 mm off. It sets the confidence to 0 when the scan does not seem to belong to that
  CBCT; it does the same when the teeth have moved between the two, even if the pose is right. It needs
  the scan's FDI labels: without them the old ICP runs, and the gate says so. Not measured on a living
  patient. See [the note](docs/research/registro-por-bordes.md).
- **The frontal view was turned when a wisdom tooth was on one side only,** 6.2° in a real case. The
  cameras now take the patient's right from pairs of teeth (11 and 21, 12 and 22), and a tooth without
  its pair does not count.
- **With several scans in the folder, the full-case runner used the first by name and did not say so.** It
  also skipped the scanner program's closed model, wrongly taken for a mesh made from the CBCT, and in a
  full export it could pick the bite scan. `--escaneo` now chooses the scan. When nobody chooses and
  another one could be the case's, the review gate says it.
- **Why the two sets of scans of case B did not match.** The upper crowns were changed between them, and
  the CBCT was taken afterwards. The published "1–3 mm" was measured by registering crowns that were no
  longer in the mouth, so it must not be cited as the precision of that case. With the right scan the old
  registration moved 0.3–2.1 mm with the seed ([the note](docs/research/consistencia-registro-caso-b.md),
  §6).
- **A report that says "Fecha: 11/03/2024" was dated the day somebody copied its file.** `report-agent`
  only understood `2024-03-11`, so the patient's history could come out in the wrong order, and nobody
  was told. It now reads the usual Spanish ways of writing a date and picks the report's own among the
  others: not the birth date, an expiry, a treatment or another visit. When it does not know (two dates
  that differ, one that does not exist, `03/04/2025` in an English report, teeth from two days) the
  values go without a date, `observed` is `null` in the container, and the review gate says which report
  it is. What it costs: a report that says "Volver el 15/05/2024", or with the day of a reprint at its
  foot, may be left without a date. The file's date is no longer used. Contract 1.9.0:
  `RegionalObservation.timestamp` may be `None`, and has to be written.
  Nothing else it reads changes. The colour measured on the photographs no longer carries the report's
  date: like them, it has none.
- **A registration nobody should trust no longer looks like a good one in the container.** With zero
  confidence `fit_for` is empty and the chain note says so, also when there is no report.
- **The container said `icp_surface` whatever had registered the scan.** `registrations[].method` now
  says which registration it was: `crown_edge` or `icp_surface`.
- **The validator reports a broken container instead of failing on it.** A cut download, one changed
  byte, an encrypted entry or a JSON of another shape ended in an exception, and a clinical layer, a
  volume sidecar or a GLB that is not JSON was skipped without a word. Each is now an error of the
  check that could not run. It names the file and does not quote it, because the content may name
  the patient. It no longer passes what it could not read either: half a scene, Gaussians without
  their data or with a value that is not a number, a `.ply` that is not one, a damaged descriptor,
  labels that do not say how many they are or that index an asset nobody declares. Check 8, that
  every declared sidecar is there, only ran on series that travel inside. With the originals
  referenced, which is the normal case, a missing one passed; and a measured layer without its own
  passed the rule about the patient's face too. Six rules reported another check's number: they are
  now `11`, `17c`, `17k`, `18` and the new `17q`. A test compares the specification's table with the
  code in both directions, and the class of each check.
- **Three more things no longer pass the validator**: a registration matrix with scale, a mirror or
  zeros, which places the teeth where they are not; two entries with the same name, of which it only
  read one; and an entry named like a directory that carries content. A `.ply` layer without its
  descriptor, which skipped the rule about the patient's face, is still valid and no longer
  `UOS-Distributable`.
- **The manifest called every picture an intraoral photograph**, also when the dental record says it
  is a periapical. What the record says of an image, and the teeth it shows, is now what the
  manifest says. The review gate also says when the record describes images that are not in the case.
- **Two cases could write the same container.** What follows a dot in the case folder's name was taken
  for an extension, so `Case.1` and `Case.2` both wrote `Case.uos`, and the second continued the
  version chain of the first, which is another patient. The viewer's JSON did the same. And two case
  folders in different places can share their whole name: when the container there is another
  patient's, or was made with another key, nothing in that folder is overwritten. The export fails and
  says so, and `caso_completo.py` stops before the long part.
- **The default report reader took values out of context.** From "Diente 14 no tiene 2 raíces" it
  read two roots; from "paciente de 45 años, pH 6,8 en saliva", the pH of tooth 45; from "sin
  caries", caries; from "bracket ausente", a missing tooth. All with confidence 0.9. What it used to
  read now has to pass a second, strict reading: every word before the value, what follows it and the
  heading above it have to be ones that change nothing. The rest is discarded with its reason, and a
  person sees the sentence. So are the teeth under a treatment plan or an earlier visit, also when
  the plan is split by quadrant, a finding the report denies somewhere else or marks as pending or
  resolved, a form's empty boxes, rows with different dates or patients, and a tooth the report
  contradicts itself about, which kept the last value and dropped the first.
  **Nothing enters that did not enter before, and some tables that used to enter now wait for a
  person**: those with a percentage next to the finding, two pH values in one line, an implant, blank
  lines between the cells of a row, or a heading the rules do not know. A report that says it uses
  American numbering is refused. The one real report in table form we have reads exactly as before.
- **The tooth list could mark a missing tooth as present.** `denticion.py --resto-presentes` wrote it
  even if a report could not be read, or said "Dientes 14 y 15 ausentes", which the rules do not
  read. Now it writes nothing and says what a person has to decide. It also asks when one report calls
  a tooth absent and another says something of it that was discarded.
- **A discarded value no longer stores the report's sentence.** It can carry the patient's name. The
  case keeps the tooth, the value and the reason; the sentence is only printed.
- **A value that belongs to no tooth keeps its confidence and its source.** Occlusion indices and the
  other measurements of the whole mouth reached the `.uos` without `confidence`, and without their
  source when it was more than one file. Both now travel with the value.
- **The viewer package no longer passes what a model produced off as the report's.** Its sidecar listed
  every measurement of the whole mouth as a bare number, inferred or not, and the findings a model
  read in the report next to the transcribed ones. The inferred ones now travel only in the `.uos`,
  and the review gate says so.
- **A scan without `FrameOfReferenceUID` no longer costs the whole case.** The manifest did not
  validate without it, so the mesh, the photographs, the report and the density field were lost with
  the series. Now only the series stays out, and the gate and the container say why. A `DICOMDIR`
  next to the slices did the same: it is no longer taken for one of them.
- **A case with a scan and a CBCT nobody has registered writes its container.** The DICOM series
  stayed out, as documented, but the density field went in with a frame that connects to nothing:
  the manifest did not validate and the whole case was lost. Now nothing from the CBCT travels, the
  gate and the container say what stayed out and why, and the mesh, the photos and the clinical layer
  ship. If nothing is left to show, no container is written.
- **A failed export keeps the previous container.** It was written in place and validated afterwards,
  so an invalid one replaced the good one and the next version chained to it.
- **Every Gaussian layer is described from its own file.** In a segmented case the fitted field has a
  `region_id` column its `.gs.json` did not mention; the composite did not declare the occupancy
  threshold §5.3 requires; an appearance PLY passed with `--gs-apariencia` was described as a density
  field, with logarithmic scales declared as millimetres; and the trained appearance was described as
  its PLY, when it travels as glTF, which stores it another way. Where the colour comes from is read
  from each file too. A layer whose file says it is not in millimetres now stays out, and the
  container says so.
- **When no container is written, the reason is shown**, and the improved mesh is no longer built from
  the container of an earlier run. With an ñ or an accent in the folder's name that mesh was not
  written at all, and nothing said so.
- **`verifica_contenedor.py` checks what containers carry today.** Four of its checks could no longer
  fire, because the writer had changed a word or a file name: a tooth the report calls absent and a
  model labels, the units, the subsampling and the whole appearance layer. The absent tooth is
  reported only if nothing in the container explains it (an implant, a primary tooth, a person who
  says it is there, a line in the review reasons about that tooth). A broken file is one more finding
  and no longer hides the others.
- **A segmentation's sidecar says what each regulator says.** It still wrote `status` and
  `jurisdictions`, the pair `clearances[]` replaced because a status with no jurisdiction means
  nothing. The asset and its sidecar now carry the same block.

### UOS format 0.4

The format's identifiers stop carrying a company's name. Version 0.3 named its
extensions `histora_*`, its profiles `histora-*/x.y` and its media type
`application/vnd.histora.uos`. HISTORA® is a registered trademark of Gemedata
Inc., which does not use this code, and a reader seeing it in a manifest would
conclude the format is theirs. They move to the format's own namespace, which
`uos_fidelity_provenance` already used, so 0.4 has one extension prefix where
0.3 had two. No identifier changes meaning. The editor maintains the
specification and holds its copyright, and Apache 2.0 still covers the document
and the reference implementation alike.

**What breaks a reader written for 0.3**

- **Extension names.** `histora_clinical`, `histora_clinical_inference`,
  `histora_gs_measured` and `histora_reversible` are `uos_clinical`,
  `uos_clinical_inference`, `uos_gs_measured` and `uos_reversible`.
- **Payload schemas.** `histora-clinical/2.0`, `histora-clinical-inference/1.0`
  and `histora-reversible/1.0` are `uos-clinical/2.0`,
  `uos-clinical-inference/1.0` and `uos-reversible/1.0`.
- **`.gs.json` profiles.** `histora-twin/1.0`, `histora-twin-fitted/1.0` and
  `histora-gs-appearance/1.0` are `uos-twin/1.0`, `uos-twin-fitted/1.0` and
  `uos-gs-appearance/1.0`.
- **The proposed media type** is `application/vnd.uos+zip`: vendor tree,
  product-name form, `+zip` because the container is a ZIP (RFC 6838 §3.2,
  RFC 6839 §3.6). It names the format and no company, so it outlives a change
  of maintainer; the intended registrant is whoever maintains the specification.
  Still proposed and unregistered. A container mentions it only in the free-text
  note of `fhir_map.case`, which no reader parses.
- **The segmentation model name** in `derived/` sidecars is `ash-seg-teeth`. It
  is issuer data, not a format identifier.
- **The schema `$id`s** name `uos-spec-v0.4-draft`; the files are
  `schemas/uos-manifest-0.4.schema.json` and
  `schemas/uos-validation-report-0.4.schema.json`, and the fixture is
  `fixtures/uos-0.4/`, regenerated by the writer.

**Reading 0.3 containers.** The reference reader and validator still read them.
The 0.3 names are translated to the 0.4 ones only when the container declares
`uos_version: "0.3"`, the validator warns with the list (check 4), and the
writer never emits them. Specification §15, "Reading a 0.3 container", has the
closed table and the reason this does not contradict refusing an earlier minor.

**Fixed**

- The validator stops at a compressed container (check 2). It used to reject it
  and go on reading every entry whole, so a hostile one could fill the memory.
- `provisional-registration.uos`, in the conformance fixture, now carries the
  unreviewed registration it announces. It was a copy of `valid.uos`, and the
  test only checked that it validated. `expected.json` names, for every case
  that is not `valid`, the `code` of the finding a validator must report, and
  the tests check it.
- The specification's example of `clinical/observations.json` shows findings as
  the writer emits them: `{system, code, display}`, not bare words.

**Implementation identifiers.** Schemas written by the pipeline and the
research scripts, none of which travel in a `.uos`, use `ash-`:
`ash-run-record/1.0`, `ash-tre/1.0`, `ash-margin-annotation/1.0`,
`ash-cbct-inventory/1.0`, `ash-malla-mejorada/1.0`. One is kept:
`histora-sesgo-vertical/1.0` is the schema of the frozen `prediccion.json` of
the case A landmark pre-registration, whose SHA-256 is recorded, and the
pending scorer rejects a prediction with any other schema.
[`sesgo_vertical.py`](https://github.com/ANFAIA/Agentic-Smart-Health/blob/0146eba08b5c95d280fb585d42d2269d148c507c/scripts/sesgo_vertical.py) and
[`puntua_tre_caso_a.py`](https://github.com/ANFAIA/Agentic-Smart-Health/blob/0146eba08b5c95d280fb585d42d2269d148c507c/scripts/puntua_tre_caso_a.py)
are untouched.

### UOS format 0.3

Version 0.2 could not stay 0.2. Two external reviews of the specification
changed what travels inside a container, and under the format's own rules those
are not minor changes — they rename values, change what a field means and
remove one. §17 now says plainly that a pre-1.0 minor promises no
compatibility, because promising it and breaking it is worse than not promising
it: a reader trusting minor compatibility opens a 0.3 container with 0.2
assumptions and gets a plausible wrong answer.

**What breaks a reader written for 0.2**

- **Extension names.** `ash_clinical`, `ash_gs_measured` and `ash_reversible`
  are `histora_clinical`, `histora_gs_measured` and `histora_reversible`.
  Renamed, not aliased.
- **Profile identifiers.** `histora-gs-apariencia/1.0` is
  `histora-gs-appearance/1.0`; `histora-twin-ajustado/1.0` is
  `histora-twin-fitted/1.0`.
- **The composite PLY column `origen`** is `source_modality`.
- **Scene node names and `.gs.json` `role` values** are English:
  `"campo gaussiano del twin"` is `"twin density field"`, and the other three
  likewise.
- **`.gs.json` column `meaning`, layer `note` and the unit `gaussiana`** are
  English. `scale` and `unit` values were already English.
- **The `comment` lines in every PLY header** are English — 37 of them across
  the field, composite and appearance layers. They are not documentation about
  the format: they are what makes a `.ply` self-describing, and they carry the
  warning that the INRIA 3DGS convention uses the same property names with
  different meaning. A reader that parsed those strings breaks; one that read
  them to know what it was opening could not, unless it read Spanish.
- **The FDI code no longer travels in any layer-1 asset**, in any of its three
  forms — `extras.uos_fdi`, `_REGION_ID`, a `region_id` PLY property. Per-tooth
  identity lives in `derived/seg_teeth.bin` and disappears when that directory
  is stripped. The mesh ships as a single primitive.
- **`digest_of_parts` is computed over SOP Instance UID and pixel hash** when
  every part declares them, falling back to name and file hash otherwise. A
  0.2 container still verifies; a 0.3 one identifies the clinical series rather
  than one serialisation of it.
- **`Regulatory` is `{layer, clearances}`.** `status` and `jurisdictions` are
  gone: a status without a jurisdiction was not a statement about anything.
- **The conformance fixture is renamed**, cases and index alike:
  `fixtures/uos-0.3/expected.json`, keys `file`/`expects`/`why`, classes
  `valid`/`error`/`warning`/`valid-with-warning`.

**Added**

- `Locator` and `Asset.locators`: where to find a referenced original, as a
  hint. `identifying` has no default, and check 17o makes an identifying
  locator an error in a de-identified container.
- Stable finding codes (`UOS-E-005`, `UOS-E-017b`) and
  `schemas/uos-validation-report-0.3.schema.json`.
- Field documentation on every type, so the published schema documents all 103
  fields instead of none, and the specification's field tables are generated
  from those same types.
- `uos.marcos`: what traversing the registration graph means — inversion,
  composition order, deterministic path choice, and check 15b for paths that
  disagree.
- De-identification, purpose of use, occlusion, per-value regulatory layers,
  DICOM identity on parts and frames, and the `UOS-Distributable` profile.
- A whole manifest in Appendix B, lifted from the fixture.



### Added

- **UOS format specification** (`docs/spec/uos-format-spec-v0.4.tex`, written as v0.3): a self-contained
  LaTeX source covering the container, data model, manifest, scenes, volume, clinical
  layer, `derived/`, views, provenance, extensions, the 22-check validation algorithm and
  a cookbook of seven recipes. Written to be sufficient on its own: someone who has never
  seen this repository should be able to open, render, verify, extend and re-emit a `.uos`
  from it.
- `Informe.externos` in the UOS validator: how many acquired originals a container
  references without holding.
- `uos.version`: version branching for readers. A container declaring the reader's own
  version or older is parsed strictly; a higher **minor** is parsed leniently, ignoring and
  naming the fields it does not know; a higher **major** is refused. The danger in the last
  case is not the unknown fields — those could be ignored too — but the known ones, which a
  major is free to redefine.
- Versioning policy and a recipe for regenerating the improved mesh, both in the format
  specification.

<!-- List new features, agents, schemas, or capabilities added since the last release. -->

### Fixed — the white paper still described the old publishing act

- §10 said a version is published by tagging the repository, «which is what makes the schema's
  identifier resolve to that version». That stopped being true when the pre-release pointer
  arrived: the identifier already resolves while the version is a draft, and publishing is what
  **freezes** it. The paragraph now states the two requirements that cannot share a name and the
  two tags that follow — and that publishing is an explicit act rather than a side effect of
  pushing a tag, which is what it used to be.

### Changed — two tags, because the identifier had two jobs

- **The `$id` now names `uos-spec-v0.3-draft`, and `uos-spec-v0.3` will not exist until the
  version is published.** One tag was doing two things whose requirements pull opposite ways:
  resolving the `$id` while the version is being written, which means following the content,
  and marking the publication, which means never moving. That is why `uos-spec-v0.3` had to be
  moved twice in two days — every correction to a draft schema forced a violation of the rule
  in order to keep the identifier resolving.
- **The exception added to §15 a revision ago is withdrawn.** It made the rule conditional on
  the `Status` on the title page: draft tags movable, released tags frozen. That works and it
  is fragile, because the mode lives in prose and nothing obliges anyone to flip it — the day
  somebody corrects a schema without checking the title page, they are moving a released tag
  and the rule only describes it. With the two tags separated the rule needs no exception, so
  the original wording stands: **a published tag MUST NOT be moved; a correction is a new one.**
- A moving identifier that says it moves misleads nobody; one that promises immutability and
  moves does. That is the whole argument for the suffix, and it is what SemVer pre-release
  identifiers are for. `esquema.py` carries it as `PRELANZAMIENTO`, so publishing means
  deleting one string and creating the release tag once.
- `version_uos` now checks the `$id` against the tag name `esquema.py` declares rather than
  assuming it, and `tag_esquema`'s pattern recognises a suffixed tag. §15 keeps the record of
  both moves: they were symptoms, and deleting the record would delete the reason the two
  tags exist.

### Fixed — where a version tag points

- **`uos-spec-v0.3` moves to the merge commit on `main`.** It was first pushed from the
  working branch that carried the fix, before that branch's pull request was merged. The
  commit became an ancestor of `main` immediately afterwards and its tree is identical to
  `main`'s, so the `$id` published the right bytes throughout and nothing downstream changes
  — but `docs/architecture/branching-and-release-workflow.md` says version tags are created
  only from `main`, and a tag pushed from a branch is not that.
- **The rule that let it happen is written down.** The release rules said which *branch* a
  version tag comes from and never which *commit* it points at, and without that sentence
  "create the tag on `main`" and "create the tag on the branch that is about to reach `main`"
  read the same. They now say: the merge commit on `main`, not the commit of the branch that
  was merged, even though that commit becomes an ancestor a moment later.
- §15 of the specification records **both** moves of this tag rather than one: the first
  changed what the identifier published, the second did not change a byte of it.

> A check that the tag is an ancestor of `main` was considered and **not** added. Any pull
> request that creates or moves a version tag — including the one that adds the check — has
> that tag outside `main` while it is open, so the gate would fail on its own pull request,
> and a gate like that gets switched off. `tag_esquema` keeps checking the thing that
> actually did damage: that the tag publishes *that* schema.

### Fixed — the version drift, and the guardian that should have caught it

- **`docs-guardian`'s `versiones` check was dead, and printed «no drift» on every run.**
  It looked for the card row labelled `**Versión**`; `AGENTS.md` had been translated and
  says `**Version**`. Run against the repository, `_ficha_de` returned no card for **all 14
  agents**, so `revisar_versiones` compared nothing and returned an empty list — a
  permanently green gate, which this repository's own documentation calls the worst kind.
  It had already let something through: `uos-export-agent` declared `0.14.0` in code
  (`agente.py:236`) against a card saying `0.6.0`, while the `docs-guardian` card carried
  `0.14.0` with its own history ending at `0.6.0`. **The two were swapped and nothing saw
  it.** Both spellings are now accepted, as `_ENCABEZADO_COMPROBACIONES` already did for
  `Comprobación`/`Check`.
- **A report from the reference implementation did not validate against its own published
  schema.** `schemas/uos-validation-report-0.3.schema.json` required `const: "0.2"` while
  `Report.as_dict()` emitted `"0.3"` — and §13.3 claims the report «is validated against it
  by the reference implementation on every case of the conformance fixture». There was no
  such test; the suite's only `jsonschema.validate` checks the manifest. Now the version
  comes from one place (`validador.REPORTE_VERSION`) and **the test the specification
  described exists**, running over every fixture in the bank.
- **The format version lived in seven places and five had fallen behind.** The package's
  `pyproject` (`0.2.0`), the report schema's `title` and `const`, the fixture bank's index,
  and the specification's running head — which announced `v0.2` on **every page** of a
  document whose cover said 0.3. The `.tex` now defines `\uosver` once; the bank's index and
  the fixture generator derive theirs from `UOS_VERSION`.
- **Two new checks**, `version_uos` and `tag_esquema`, so none of the above can drift again.
  The second checks something stronger than existence, and that is what it caught: the tag
  `uos-spec-v0.3` exists and resolves, and what it **publishes** is the broken
  validation-report schema — so an outside implementer who resolves the `$id` §1.5 calls
  «retrievable» downloads the artifact that rejects our own reports. An identifier that
  resolves to the wrong document is worse than one that does not resolve, because a 404 is
  visible. The check skips a tag the clone does not know, and never touches the network.
- **The «released 2026-09-23» annotation on this section is withdrawn.** It was added on
  `develop` the evening the tag was pushed, and it disagreed with the two places that decide:
  the specification's title page still says `Status: Draft`, and §18 still lists what the
  version does not do. §15 now names the title page as the authority, so this heading gains
  its release date when that page stops saying `Draft` — not when a tag is pushed. Pushing a
  tag is what makes the `$id` resolve during development; it is not the release.
- **`uos-spec-v0.3` is moved, and §15 now says when that is allowed.** The specification
  already said a published tag must not be moved and never said what *published* means, so
  the answer had to be decided the first time it mattered. It is the `Status` on the title
  page: while a version declares itself `Draft`, its tag is a pre-release pointer that exists
  so the `$id` resolves during development and may be moved; once the title page stops saying
  `Draft`, the tag freezes and a correction needs a new identifier. 0.3 is a draft, it is one
  day old, it sits under `[Unreleased]` here, and no second implementation consumes it — so
  moving it costs nothing and minting 0.3.1 would have renamed `UOS_VERSION`, two schema
  files, the fixture directory and the specification's own filename to fix a two-value typo.
  The move is recorded in §15 with its date and its reason rather than left implicit.
- **Twelve sentences in the specification said «v0.2» meaning «this version»**, and are
  rewritten to say so — which removes the class of drift rather than moving it to 0.4.
  Three more said it meaning a **draft earlier than 0.2** (the schema published under the
  `uos-spec-v0.2` tag already declares `extensions_used`/`extensions_required`), and neither
  number was true: those are reworded, not renumbered. The genuinely historical mentions
  are untouched.
- **Stale measured figures.** Appendix D said the mesh travels in «15 primitives (14 teeth +
  remainder)»; it has travelled as a single unpartitioned primitive since 0.5.0 reverted
  exactly that, which the code, the validator, a hard assertion in the tests and the
  conformance fixture all agree on. The reserved-path listing gained the
  `derived/seg_gaussians.<layer>` entries that 0.6.0 introduced and §5.3 already named. And
  the entry and asset counts are marked **pending re-measurement** rather than recomputed by
  reading the writer — in a table titled *Measured figures*, a derived number is not a
  measurement.
- **The normative `field.gs.json` example would have been rejected by our own validator.**
  It omitted `subsampling.method` and `occupancy`, which §5.3 makes mandatory, and wrote the
  enum values in Spanish (`"lineal"`, `"sigma_normalizada"`) where the wire format is
  `"linear"` and `"normalised_sigma"`.

### Changed

- **The white paper is now a product white paper**
  (`docs/spec/uos-white-paper.tex`). It was written as a research article — *Problem →
  Approach → Mathematical formulation → What Gaussian splatting contributes → Results →
  Negative results → Discussion* — and it co-titled the format with the representation,
  spending about 40% of its body on 3DGS. That is the wrong document for the two readers
  the specification does not serve: the clinician deciding what a case in this format is
  worth to them, and the partner deciding what exists and what is measured. UOS is now the
  only subject of the title. The mathematical formulation, the `SE(3)` algebra and the
  seeding sweep move to an appendix; Gaussian splatting keeps one section, which states
  what it buys (capacity allocation across modalities of different resolution) and what it
  does not (enhancement of a single acquisition). Three sections are new: **a case walked
  end to end**, from acquisition to the patient's next visit; **what the recipient gets
  today**; and **status and openness**, which says plainly what is a published artefact and
  what is a statement of intent. An executive summary replaces the academic abstract, and a
  table of contents is added. The three negative results stay, at the same weight — a format
  whose purpose is to keep measurement and inference apart earns nothing if its authors
  exempt themselves from the rule.
- Two claims in that document were **stale and are corrected**. It described the mesh as
  partitioned into one primitive per tooth so that a foreign glTF viewer could pick one;
  0.5.0 reverted exactly that, because the partition comes from a segmentation model and was
  baked into a layer-1 asset. And it cited the specification as **v0.2** in both the abstract
  and the bibliography.

- **BREAKING — `scene/scene.glb` no longer carries the FDI code, in either form.** The mesh
  stops being split into one *primitive* per tooth with `extras.uos_fdi`, and the
  `KHR_gaussian_splatting` primitive stops carrying `_REGION_ID`. Both are FDI codes, both
  come from a segmentation model — Layer 3 — and both were baked into an asset the manifest
  declared Layer 1, so deleting `derived/` stopped short of removing the inference the
  three-plane separation promises it removes. Raised as **B-1** in an external review of the
  format specification, and blocking: the claim that Layer 1 is not regulated medical
  software is what the separation buys, and a documented compromise does not sustain it in
  front of an auditor.

  Nothing is lost. `derived/seg_teeth.bin` already shipped with every partitioned container,
  and per-tooth selection is rebuilt in the reader by vertex index — for Gaussians, by the
  same nearest-crown-vertex join that produced them. **What is lost is interoperability, and
  it is deliberate**: a foreign glTF viewer opens the container, draws the arch, and cannot
  select a tooth. Picking now requires `derived/`, which is what makes the separation true
  rather than merely documented.
- **BREAKING — the reference implementation's public API is English** (**G-1**).
  `lee_manifiesto` → `read_manifest`, `valida` → `validate`, `escribe_uos` → `write_uos`,
  `Manifiesto` → `Manifest`, `Registro` → `Registration`, `Sujeto` → `Subject`, `Vista` →
  `View`, `Informe` → `Report` with `.valid`, `.errors`, `.warnings`, `.levels`,
  `.distributable`. The format's success criterion is that a second implementer can open a
  container, and every name they have to type was in a language they may not read.

  **The eleven module files keep their Spanish names, deliberately.** An integrator never
  types one: `__init__.py` re-exports everything, so what gets written is
  `from uos import validate`, not `from uos.validador import validate`. Renaming them is a
  breaking change to a listing nobody reads, and the specification now says they are a map
  of this implementation rather than an API. The same line applies to `export_agents`, which
  the cookbook cites: it is the project's pipeline, not the format's reference
  implementation, and the specification says so instead of quietly leaving it bilingual.

  The payoff is that `esquema.py`'s title mapping collapses. It existed only as a bridge
  while the classes were Spanish; now they are called what the schema should call them, so
  only the one-line English descriptions remain — the docstrings stay Spanish because they
  are twelve lines of reasoning meant for us, not one line of definition meant for a reader.
- **BREAKING — the extension prefix is `histora_`.** Every normative identifier renamed:
  the extensions (`histora_clinical`, `histora_gs_measured`, `histora_reversible`), the
  profile ids (`histora-twin/1.0`, `histora-twin-fitted/1.0`, `histora-gs-appearance/1.0`),
  the clinical schema (`histora-clinical/2.0`) and the segmentation model id. `ash_` was the
  summer-grant project's prefix, not anything anybody held, and the specification told
  writers not to squat on it **without saying who owned it** — which is not a rule that can
  be followed. Renamed rather than aliased: the format is unpublished, no second
  implementer has written against it, and this is the cheapest this change will ever be.
  Raised as **G-2**.
- **Ownership and licence are stated.** The document's copyright holder is named on the
  cover, and Apache 2.0 is declared to cover **the document and the reference
  implementation alike** — the review's point being that a specification whose licence
  covers only the code is not reusable as a specification. The schema `$id` resolves and is
  pinned to a tag rather than a branch, because an identifier returning different content
  depending on the day does not identify; it deliberately names no domain nobody holds, and
  the media type's `vnd.` registration is noted as naming an organisation rather than
  requiring a matching domain.
- **A conformance fixture** (**G-4**): one valid container and seven broken ones, each with
  a single defect and the expected result written beside it. It exists so a second
  implementer can check their reader against something other than their own output, which
  is what checking against your own output amounts to. Built by **running the real writer**
  over synthetic data — a hand-assembled fixture tests what its author believes the writer
  emits — and regenerated and verified by the test suite on every run, because a fixture
  nobody checks is worse than none: a stale case would tell an implementer their reader is
  wrong when the fixture is.

  It found a bug the first time it ran. `valida()` raised `ValidationError` on a manifest
  that does not fit the contract, instead of reporting it — so a container from another
  emitter with a malformed manifest took the validator down rather than being rejected by
  it. A validator that crashes on bad input fails at the one thing it exists for: what
  reaches it is, by definition, data nobody trusts yet.
- **The specification has a glossary** (Appendix C). It now sits across four worlds —
  DICOM, FHIR, glTF and medical-device regulation — and a competent implementer typically
  knows one: someone arriving from graphics knows what an accessor is and has never met a
  SOP Instance UID, and someone arriving from a PACS is the other way round. Every one of
  the twenty-two terms carries a normative rule somewhere in the document, so each is
  defined and cross-referenced to the section where it does its work rather than assumed.

  Three of them were being used without ever being named: **SaMD** — the concept carried
  the whole three-layer argument while the acronym never appeared — the **Target
  Registration Error**, present only as a field name, and the full **Frame of Reference
  UID**, which a `\textbf{}` split across a line break. A term the reader cannot search for
  is a term the document does not really define.
- **The document says how it changes** (**G-3**): who maintains it, where changes are
  opened, what a change must carry, who decides and how a version is published. It
  previously referred to "the process of §16", and §16 described no process.
- **Signals name their destination before anyone invents one** (**G-5**): when `UOS-Sig` is
  implemented it must reuse DICOM waveform objects or an existing open biomedical
  time-series format rather than defining one.
- **Ten validator checks the specification declared normative and the algorithm never ran**
  (**T-3**). The two that matter most are structural: every ZIP entry must be declared by
  the manifest — the opposite direction was checked and this one was not, and an undeclared
  file travels with no hash accrediting it and no regulatory layer, which is the shape a
  leak would take — and every asset under `derived/` must carry a sidecar naming its model,
  its sources and its encoding, where before only *declared* sidecars were checked. The
  rest: `derived_from` resolves to declared ids, `KHR_gaussian_splatting` invariants
  (`SCALE ≥ 0`, `OPACITY` in [0,1], unit `ROTATION`) and complete spherical-harmonic
  degrees, the segmentation join by byte count, view/volume coherence, camera sanity, and
  chain ordering (`version` consecutive, `created` not going backwards).

  Four of the fourteen were finished in a second pass, after an audit showed the first had
  counted the item rather than its points: a node carrying `extras.uos_gs_uri` must have a
  `matrix` equal to the **transpose** of the registration taking its frame to the canonical
  one — glTF is column-major and the manifest row-major, and confusing them places the
  cloud rotated and mirrored without anything failing; `encoding.count` is checked against
  the **source asset's** vertex count and not only against its own sidecar; the FDI
  vocabulary is read from the payload's bytes rather than from the sidecar's own list of
  labels, since both are written by the same emitter on the same line; and check 3 is now
  skipped, and says it was skipped, when the container declares a higher minor — running a
  schema with `additionalProperties: false` against it contradicted the compatibility a
  minor is defined to promise, in the one case that promise exists for.

  The check the review asked for that is **not** in the algorithm is the external asset's
  content address. It was already enforced one layer earlier, by a model validator, so a
  manifest with that inconsistency never parses. Adding it again would be code that cannot
  run, which suggests a coverage that comes from somewhere else; the specification now says
  where the rule lives instead.
- **`derived/seg_gaussians.*` are declared as assets.** They shipped inside the ZIP and
  outside the manifest — no hash, no regulatory layer, nothing linking them to the layer
  they index. Found by the undeclared-entries check above, not by rereading: an omission
  from B-1's second pass.
- **`value_range` is measured during the `parts[]` hash, not left null** (**T-2**). The
  justification for leaving it null was that sweeping every pixel on every export is too
  expensive, and it does not hold: the writer already reads every byte of every slice for
  the file hash and, since D-3, for the PixelData hash, so the minimum and maximum come out
  of a read already paid for. A cost that did not exist was being paid with a defect that
  did — a viewer with no display window. The specification now states where it is computed,
  and the export walks the series **once** for the parts, their DICOM identity and the
  range together: three reads per slice down to two. `null` is reserved for the one honest
  case, an issuer that never had the pixels.
- **The reversibility argument is corrected** (**T-1**). The specification said converting
  to glTF is lossy because "the ingested mesh is `float64`". A binary STL stores vertices as
  `float32` *by definition of the format*, so the `float64` is the loader's widening and the
  conversion loses **nothing** — the measured residual is the STL's own `float32`. From an
  OBJ, which is decimal text, the loss is real. The claim was true for half the inputs and
  stated for all of them. `scene.glb` still must declare `derived_from`, for provenance and
  regulatory layer rather than resolution.
- **`source_positions_sha256` in the segmentation sidecar** (**T-4**). The join between
  `derived/seg_teeth.bin` and the scene is positional, and the specification admitted that
  breaking it "breaks that join silently". A format should not have silent joins: the
  sidecar now accredits the source `POSITION` accessor and the validator recomputes it.
- The specification names **JWS or COSE Sign1** as the destination for signatures rather
  than leaving a private scheme to be invented (**T-5**), records that the Gaussian layers
  are **monolithic** so addressable is not confused with streamable (**T-7**), states that
  check 4 must run *after* the version branch, and updates the reference registration to
  carry its `regulatory` and `fit_for` (**T-6**).
- **BREAKING — clinical findings travel coded.** `findings: ["aparato_ortodoncico"]`
  interoperates with nothing: not with the FHIR `Observation` it maps to, which expects a
  coded `code`; not with a foreign practice-management system; not with a second
  implementer. A finding is now `{system, code, display}`, with this issuer's closed
  vocabulary demoted to `display` where it belongs. Raised as **D-5**.

  **The SNOMED `code` is `null`, deliberately.** Assigning one is an act of clinical
  terminology, not of programming: it needs a licensed browser and somebody who answers for
  the equivalence. A guessed code would be indistinguishable — to the connector that
  resolves it against a terminology server — from a correct one, which is the plausible,
  silent, already-inside-the-clinical-record failure ADR 003 calls the worst kind. `null`
  says *not mapped*; a number put there by hand says *mapped*, and lies. The file declares
  why, so nobody reads it as a gap.
- **BREAKING — normative enum values that were Spanish are now English**: `scale: "lineal"`
  → `"linear"`, `unit: "sigma_normalizada"` → `"normalised_sigma"`. A reader branches on
  these strings, so they are wire format rather than labels for us. `role`, `note` and
  `meaning` stay in Spanish, being human labels.
- **Occlusion, sites and registration fitness** (**D-9**). `reg.mandible_to_maxilla` is a
  reserved id: mandible-to-maxilla is the clinically most important registration of a dental
  case and the format did not name it, which invites every writer to call it something
  different. `occlusion` must be declared even when the answer is `single_arch` — silence is
  never "there is none". `Registration` gains `max_error_mm`,
  `target_registration_error_mm` with its region, and `fit_for`: an RMS average does not
  license guided implant surgery, where the maximum local error is what decides, and an
  empty `fit_for` means *not declared* rather than *fit for nothing*. `uos_site` reserves a
  vocabulary for implant sites, edentulous spans, pontics and abutments, which `uos_fdi`
  could not name.
- The specification names where UOS maps onto what already exists rather than reinventing
  it (**D-4**, **D-6**): DICOM's Spatial Registration Object and Encapsulated STL Storage,
  FHIR `Provenance` for the manifest chain, and FHIR R5's `ImagingSelection` for
  `projection.fdi_targets` — the last so nobody invents a private extension for something
  R5 already has. It also documents that a US reader sees `"27"` as a different tooth under
  the Universal Numbering System.
- **BREAKING — a DICOM slice's identity is its SOP Instance UID and its pixels, not its
  file's hash.** `Part.sha256` covers the whole file, so any de-identification changes it —
  and de-identification is the step every clinical flow takes, and the one B-3 now requires.
  The traceability the format promises, "whoever holds the series can prove it is this
  case's, slice by slice", broke at exactly the most common step. `Part` gains
  `sop_instance_uid` and `pixel_data_sha256`; the volume asset gains `series_instance_uid`
  and `study_instance_uid`; and the `parts[]` digest is computed over identity when every
  part declares it, falling back to name and file hash so older containers still verify.
  Verification is now two levels, reported separately — a de-identified file that preserves
  identity passes the first and fails the second, and that is information, not an error.
  Raised as **D-3**.
- **Frames anchor to DICOM and declare their anatomical convention.**
  `dicom_frame_of_reference_uid` `(0020,0052)` is required on every frame a `volume`
  declares: `frame.ct_001` is a string the writer invented, and a reader receiving the
  series through another channel could only trust it. `anatomical` is `LPS`, `RAS` or
  `device` — "right-handed" fixes chirality, not orientation, and DICOM, an intraoral
  scanner and glTF can all be right-handed while agreeing on nothing useful. Volume frames
  must be LPS. Raised as **D-1** and **D-2**.
- **A `measured` Gaussian layer declares its occupancy threshold** and its subsampling
  method. "One primitive per *occupied* voxel" hides a decision that changes which tissue
  appears — raising the threshold erases dentine before enamel — and a descriptor that
  says `measured: true` while staying silent about it applies the silence rule backwards.
  Raised as **D-8**.
- **BREAKING — the container stops calling CBCT grey values Hounsfield units.** It
  published the fit error as `±N HU` for a scanner that is not calibrated in them: CBCT
  greys depend on the device, the field of view and the position inside the volume. The
  error is now expressed in the field's own unit with the caveat attached, and the volume
  sidecar declares `calibrated_hu`, true only for a conventional CT. Raised as **D-7**.
- The synthetic DICOM writer now emits `FrameOfReferenceUID`. It never had, while the
  fixture's docstring claimed "complete headers" — found by D-1's new rule, not by reading.
- **`UOS-Distributable`**, a profile orthogonal to the conformance levels. Core/Vol/Sig/Full
  describe which asset kinds a container holds — whether a reader can *open* it. Nothing
  described whether it is in a condition to *leave* the organisation that issued it, which
  is the question asked immediately before attaching a case to an email. A container earns
  the profile when `phi_state` is not `identified`, `deidentification` is present and
  consistent with the payload, `purpose_of_use` is declared and within `consent.scope`, no
  asset declares layer 3 outside `derived/`, and it validates against its own manifest. One
  profile and not five flags, because separately they decide nothing: a container with its
  purpose declared and a reconstructible face inside is no more sendable than one with
  neither. Raised as **B-6**.

  Failing it is **not an error** — it is the normal state of a case living inside the
  clinic. It is reported, with what is missing, and the export sends that to the human gate.
  Our own containers do not currently earn it, for the reason B-3 gives.
- **The published JSON Schema is entirely in English.** Field names and enum values already
  were, being the wire format; `title` and `description` were generated by pydantic from
  Spanish class names and docstrings, so `schemas/uos-manifest-0.3.schema.json` shipped
  `"title": "Desidentificacion"` over twelve Spanish lines about Safe Harbor. This is the
  one artifact that exists so somebody outside can check their reader against something
  other than their own output, and half of it was unreadable to its audience. The `$defs`
  keys are the English titles and every `$ref` is rewritten to match. Generating the schema
  now raises, naming the models, as soon as one appears without a translation, and a test
  asserts the published file carries no Spanish. Part of **G-1**; what remains of it is the
  breaking rename of module names, public API and normative enum values.
- **BREAKING — `pseudonymized` and `anonymized` now require a `deidentification` block.**
  `phi_state` treated de-identification as a property of DICOM tags, and the container
  identifies a person with no tags at all: `scene/field.ply` is the CBCT density including
  soft tissue, and a facial surface reconstructs from it — an "image comparable" to a
  full-face photograph under HIPAA Safe Harbor, a biometric datum under the GDPR. The
  dentition identifies on its own. The block names what was actually done, in the
  vocabulary DICOM PS3.15 Annex E already defines, because *what was done* is the only one
  of the two statements anybody can check. Raised as **B-3**.

  **The exporter now computes `phi_state` from what it ships.** Our pipeline pseudonymises
  the patient identifier with an HMAC — correct, and enough for the tags — and does not
  implement defacing. So a container carrying a `measured` Gaussian layer derived from the
  CBCT declares `identified`, with the reason sent to the human gate. It is the honest
  answer available today; the day defacing exists, the same container declares
  `pseudonymized` truthfully. The `options` list declares only what actually runs: an
  option named but not executed is the worst kind of lie, the kind an auditor reads as a
  guarantee.
- **BREAKING — `acquisition.device` is an object with fixed keys** (`manufacturer`,
  `model`, `software_version`) and no serial number. A free `str→str` map in a clinical
  container ends up holding the serial, which Safe Harbor lists as a direct identifier
  alongside the patient's name.
- `deidentification.date_shift_days` may only travel in a container already declared
  `identified`. Shifting every date by the same amount preserves longitudinality and is the
  recommended PS3.15 option; publishing how far undoes exactly the measure it claims.
- **`subject.consent` and `purpose_of_use`**, from one closed vocabulary (`treatment`,
  `lab_manufacturing`, `second_opinion`, `research`, `model_training`). A container leaving
  for a dental laboratory, for a second opinion, and for a training pipeline are three
  different legal acts and the format distinguished none of them, so every recipient had to
  assume one. `purpose_of_use` must be contained in `consent.scope`, and neither is ever
  defaulted — assuming a legal act is the failure the field exists to prevent. Raised as
  **B-4**.
- Recipe §14.9 becomes *prepare a container for distribution*: removing `derived/` is one
  of three steps, and doing only it produces a container that is regulatorily clean and
  still legally undeclared. The other two are declaring the purpose and checking the PHI
  claim against the payload.
- The reference implementation already satisfied B-3's pseudonym rule: `cbct_agent.pseudonymize`
  is an HMAC-SHA256 under `ASH_PSEUDONYM_SALT`, not the plain truncated hash the
  specification described. The specification's wording was what was wrong, and it now
  states the requirement normatively.
- **BREAKING — regulatory layer is declared per value, not per file** (`ash-clinical/2.0`).
  `clinical/observations.json` declared `layer: 1` once, for all of it, on the grounds that
  it is "the transcription of a report a person signed". Most of it is. The `color` block —
  CIELAB per crown third with the flash falloff regressed out — is not: the pipeline
  computes it from the photographs, and nobody signed it. The format had extraction
  provenance per value (`derivation`, answering *how*) and no regulatory layer per value,
  so nothing answered *who answers for it*: a reader who deleted `derived/` kept computed
  measurements believing they kept a signed report. Raised as **B-2**.

  `confidence`, `agent` and `derivation` move down with it. They used to be written once
  per tooth over a `setdefault`, so with two observations on one tooth `findings`
  accumulated while those three were overwritten by the last — and, worse, the same
  `confidence` floated over `color`, which comes from an entirely different chain. The
  file-level `regulatory` stays as the declared **default**.
- **The specification defines layer 2 for the first time**, and `regulatory` changes shape.
  `layer` accepted `1..3` while the document defined only 1 and 3, so every deterministic
  computation — the ICP transform, the STL converted to glTF, the subsampled density field,
  the trained appearance — shipped as Layer 1 without anybody saying so. Layer 2 is
  *computed by a deterministic, reproducible procedure from layer-1 assets, with no trained
  model*; it may live outside `derived/` but **must** declare `derived_from`, because a
  reproducibility claim the container cannot substantiate is not a claim. Raised as **B-5**.
- **BREAKING — `regulatory.status` and `regulatory.jurisdictions` are replaced by
  `clearances[]`.** `status` was free text and `jurisdictions: []` was ambiguous — none, or
  not declared? — which is exactly the ambiguity the format forbids in `fdi_targets` and
  `derivation`. A clearance is `{jurisdiction, regime, status, reference}` with `status`
  closed to `not_a_device | investigational | submitted | cleared | withdrawn`. An empty
  array now means *not declared* by written definition, and the validator warns for every
  Layer 3 asset that leaves it empty.
- **BREAKING — `Registro.regulatory` loses its default.** With `default_factory` every
  registration arrived carrying `layer: 1`, so a transform computed by an ICP was, on
  paper, as acquired as the CBCT it came from, and "declared layer 1" was indistinguishable
  from "nobody declared it". It is now optional and the validator requires it whenever
  `operator` begins with `auto:`.
- New validator checks 17c and 17d: layer 2 declares `derived_from`, layer-3 assets without
  clearances warn, automatic registrations declare their layer; and inside `clinical/`, no
  value is layer 3, no `inferred` value is layer 1, and every layer-2 value names its
  sources.
- **BREAKING — the Gaussian layers stop carrying `region_id` too.** `scene/field.ply` and
  `scene/composite.ply` shipped a `region_id` column: the same FDI code, from the same
  segmenter, in two more assets the manifest declares Layer 1. The external review named
  only the two forms inside the glTF because it reviewed the specification, not one of our
  containers. The column is now extracted as the file enters the container and rewritten as
  `derived/seg_gaussians.<layer>.bin` — the per-Gaussian sibling of `derived/seg_teeth.bin`,
  one file per layer because each has its own count and order, each with its `.meta.json`.
  The working files the export agents leave on disk are untouched: what is regulated is the
  container, not the working directory.

  This also closes the gap that made the column necessary. A Gaussians-only container
  carries no mesh, so `seg_teeth.bin` indexes nothing and per-tooth selection had no
  mechanism other than the column — the coupling `uos.agente` documented as "the two things
  go together". With a per-Gaussian file, both profiles rebuild selection from `derived/`
  and neither needs Layer 3 inside a Layer 1 payload.
- The stripped PLY also loses the header `comment` lines that describe the column, and
  gains one naming where the codes went. `composite-export-agent` writes "de las del CBCT,
  79118 llevan codigo FDI en region_id" — true of its working file and false of the
  container. A header describing an absent value is worse than describing nothing: a reader
  goes looking for bytes that are not there.
- §16 of the specification declares that no partitioned scene is emitted under `derived/`.
  B-1 point 5 offers that second GLB as the conforming way to keep per-tooth selection for a
  generic glTF reader, and the reference writer does not produce it: the reader it would
  serve barely exists — reaching `derived/scene_partitioned.glb` means already knowing
  enough about the format to join `derived/seg_teeth.bin` instead, at 0.22 MB against 17.8 —
  and a duplicate of the same geometry with nothing declaring which copy governs is worse
  than the loss. Declared rather than left silent, so a second implementer reads it as a
  choice and not an oversight.
- New validator check (17b): every GLB in an asset that is not Layer 3 is parsed, and both
  `extras.uos_fdi` and `_REGION_ID` are rejected; every PLY is checked for a `region_id`
  property. Check 17 verifies where Layer 3 is *declared*; this verifies where its content
  *is*. Without it, check 17 passes on a
  container whose Layer 1 scene is full of model output — which is exactly what happened
  between `uos-export-agent` 0.4.0 and 0.5.0.
- `scene/appearance.gs.json` stops declaring a `region_id` column, which the shipped
  primitive no longer has. A descriptor that names a column the container does not carry is
  the same failure the descriptor's own derivation was written to prevent.
- **The public documentation surface is now entirely in English.** The root `README.md`,
  `AGENTS.md`, `CONTRIBUTING.md`, `SECURITY.md`, `docs/cierre-mvp.md` and the three
  package READMEs (`ingestion-agents`, `fusion-agents`, `tooth-aggregation`) are
  translated, including the headers of the four blocks generated by `docs_sync.py`.
  Internal documentation (`docs/architecture/`, `docs/research/`, `notebooks/`) and every
  code identifier stay in Spanish: a package README is a cover page, a module name is an
  API.
- Each script under `scripts/` declares its own one-line English summary for the README
  table (`RESUMEN_EN`, or `# resumen-en:` in shell). `docs_sync.py` reads it with `ast`
  and **fails in red** if a script does not declare one, so a newly added script cannot
  slip a Spanish row into the English cover page. The docstrings themselves — essays of
  dozens of lines that argue what each script does and does not measure — stay in
  Spanish and untranslated, and `--help` with them.
- `CONTRIBUTING.md` describes the `develop`/`main` workflow: branches and pull requests
  target `develop`, `develop` into `main` only for a release, tags and releases from
  `main`.
- `SECURITY.md` lists the components that actually exist. The withdrawn
  `slicer-mcp-server` is gone from the scope, and `apps/research-agent` — the only
  component holding an API key and reaching the network — and
  `packages/tooth-aggregation` are now in it.
- **BREAKING — `UOSExportAgent.export()` no longer accepts `sin_originales`.** Acquired
  originals — the DICOM series, the scanner STL, the photographs, the reports — are always
  referenced by content address and never carried. Callers passing the argument get a
  `TypeError`; there is no replacement, because there is no longer a mode in which they
  travel. Carrying them was never a profile: a duplicated `= False` in the orchestrator's
  signature once beat the agent's `= True` and shipped 216 MB of source data inside a
  container that declared it carried none.
- The validator reports referenced originals **once per container** instead of once per
  asset. When every original is external, a per-asset warning fires on every container and
  distinguishes nothing — on the example case it was 13 identical lines burying the one
  warning that mattered.
- Tests that need a carried DICOM series now build that container themselves with
  `escribe_uos` instead of asking the exporter for one. They exercise `_valida_serie`, and
  a validator has to work on files another emitter wrote.
- The published JSON Schema is regenerated: the `Extension` docstring it embeds now names
  the glTF version that introduced `extensionsUsed`/`extensionsRequired` instead of dating
  it as "years ago".

<!-- List modifications to existing behaviour, APIs, or agent configurations. -->

### Fixed

- **`uos_version` was written and never read.** Neither the reader nor the validator
  compared it with their own, so the compatibility a version number exists to provide was
  unenforceable: every model sets `extra="forbid"`, and an optional field added by a later
  minor did not warn, it broke parsing. A reader that ignores fields it does not understand
  is additionally barred from re-emitting that case — it would drop them, and the provenance
  chain would still verify a successor with content silently missing.
- **A registration is provisional by who computed it, not by which algorithm.** The rule
  required `method == "auto_dl"`, and the only registration the pipeline emits declares
  `icp_surface`: automatic, unverified, 0.666 mm of residual — and it did not trip the
  warning that exists for it. It now keys on an `operator` beginning `auto:` with no
  `verified_by`.
- The manifest schema's `$id` resolves. It pointed at `histora.dev`, a domain nobody
  registered; it now points at the schema in this repository, pinned to the
  `uos-spec-v0.2` tag so the identifier always names the same document.
- The scene's `uos_note` no longer describes the scanner STL as carried inside the
  container. It is referenced by content address, and the mesh is regenerated from the
  scene rather than returned.

<!-- List bugs or incorrect behaviours that have been corrected. -->

---

<!-- Releases will be added above this line as version tags are cut. Example:

## [0.2.0] - YYYY-MM-DD

### Added
- Agent-orchestrator: fusion agent for multimodal temporal integration.

### Fixed
- core-schemas: corrected STL export schema validation edge case.

[0.2.0]: https://github.com/anfaia/agentic-smart-health/compare/v0.1.0...v0.2.0

-->

[Unreleased]: https://github.com/anfaia/agentic-smart-health/commits/main
