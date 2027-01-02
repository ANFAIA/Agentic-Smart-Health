# Project close-out: what is measured, what is not solved and what is left for others

**Date: 2027-01-01.** It replaces the one from 2026-08-25, which closed the eight weeks of the grant and is in
the history of this file.

What works comes with its number. What does not work comes with its number too.

---

## 1 · The four figures from the brief

| Commitment | Target | Measured | |
|---|---|---|---|
| Ingestion of a complete set (scan, CBCT, reports and photographs) | < 60 s <!--const:LATENCY_BUDGET_S--> | **14.5 s**, with a CBCT of 301 slices | met |
| Error of the mesh that comes back out | < 0.1 mm <!--const:REVERSIBILITY_BUDGET_MM--> | **0 mm** in 120 STL scans, and 3.8 × 10⁻⁶ mm from an OBJ, which carries more digits | met |
| Automated test coverage | > 80 % | **97 %** | met |
| Reliability of the ingestion agents | > 95 % | **100 %**: 14 files of one real case and 120 public scans | met |

The first two and the last are measured with [`scripts/metricas.py`](../scripts/metricas.py); coverage, by CI. CI has no
graphics card, so training the Gaussians and running the networks is only checked by hand.

- **In August reliability stayed at 93.8 %.** What failed was a report scanned without text. It is now read with OCR,
  marked as less sure, and sent to a person.
- **The real case needed a person first.** Its folder mixes two CBCT series, and the program refuses to choose. Before
  separating them it would have been 13 of 14.
- **Reliable means that it does what it says**, not that it is right. What is right is measured in §3.

---

## 2 · What is finished

- **The format.** A [specification](spec/uos-format-spec-v0.4.tex), its schemas, a validator and 50 test containers,
  33 of them broken on purpose.
- **The program** that turns a clinic's files into a container: it reads them, places the CBCT on the scan, numbers the
  teeth, and says where each value comes from and what a person has to check.
- **The [viewer](https://github.com/lgarbayo/uos-viewer)**, which opens a container in the browser without sending it
  anywhere.
- **An [example patient](research/paciente-de-ejemplo.md)** with two visits and nobody behind it.
- **A [server](../apps/uos-query-server/README.md)** so that an assistant can answer about a case. The code gives the
  values, never the model.
- **A [model that numbers teeth](research/modelo-fdi-abierto.md)** trained only on open data, so anyone can train it
  again. Its second version meets every criterion for publishing its weights (§3). They are [published](https://huggingface.co/lgarbayo/fdi-abierto-2), and it is the one the program uses.

---

## 3 · What has been measured with the criterion fixed first

Each one was run once and written down whatever came out.

**It met its criterion:**

| What | Result |
|---|---|
| [Placing the CBCT on the scan](research/registro-por-bordes.md) | 0.14 mm of median error in 24 simulated scans |
| [The same, when the CBCT ends halfway through the crowns](research/registro-por-bordes.md#7--si-el-cbct-se-acaba-a-media-corona) | the five criteria, on those simulated scans: 127 of 144 registrations stay within 1.5 mm, against 111 before, and it trusts one bad result instead of nine |
| [Noticing that the patient moved during the CBCT](research/registro-por-bordes.md#8--si-el-paciente-se-mueve-a-media-toma) | the three criteria, on simulated patients: with a 2 mm jump halfway through it notices in the 24 scans, and without it, in none of the 24 |
| [Teeth moved between the two tests, as with braces](research/registro-por-bordes.md#9--si-se-han-movido-dientes-entre-las-dos-pruebas) | the four criteria, on simulated patients: it accepts 28 of 48 scans with the front teeth moved, and still refuses the 48 of somebody else. With the back teeth moved it can be wrong about which ones |
| [Numbering when teeth are missing](research/numeracion-con-huecos.md), with the patient's tooth list | 56 of 68 quadrants right, against 33 without the list |
| [Which tooth each CBCT point belongs to](research/numero-de-cada-punto.md) | points taken from the opposite arch fall from 21 % to 0.6 % |
| [Colour of each tooth from the photographs](research/color-de-las-fotos.md) | the three criteria |
| [Contradictions between the sources of a case](research/contradicciones-entre-fuentes.md) | the seven criteria, on invented mouths |
| [Overjet](research/mordida.md) | it agrees with the clinicians as much as they agree with each other |
| [Asking a case with a local model](research/asistente-local.md), at the third attempt | 50 of 55 answers right, no made-up figure, one false answer (two for a second reader, and two were allowed) |

**It did not:**

| What | What happened |
|---|---|
| [Placing the CBCT on the scan, in people](research/registro-en-personas.md) | 2 of 4 criteria, in 100 people of a public dataset. Nobody knows there where each scan goes, so the two arches were placed apart and compared: 0.27 mm of disagreement, the median of the 21 who were biting, which is not the error. In 3 of them some point is more than 1.5 mm apart, and it accepts 188 of 200 of their own scans, when 190 were needed |
| [The same, by two methods that see different teeth](research/registro-en-personas-2.md) | the five criteria, in 139 other people: 0.07 mm apart, the median, which is not the error. It accepts 267 of 274 of their own scans and refuses 272 of 278 of somebody else's |
| [Overbite](research/mordida.md) | it says more than the clinician; the program does not give it |
| [The pixels of the photographs on the scan](research/fotos-sobre-el-escaneo.md) | 3 of 5 criteria, in 120 patients: 90 % of the photos give colour, but 2 of 539 coloured teeth that were not theirs. Off by default |
| [Numbering teeth](research/modelo-fdi-abierto.md) with a model trained only on open data | First, 5 of 6 criteria, one tooth short. The second version, in 201 arches no model had seen, meets the six for publishing it and the twelve for replacing the model the program uses, which cannot be shared. With the patient's tooth list it gets 2,683 of 2,698 teeth right, and 2,623 without it. Without the list it still gets most gaps of orthodontic patients wrong, and hardly ever warns |
| [Reading reports in prose](research/informes-en-prosa-local.md) with a local model, tried twice | First, 5 of 7 criteria. Then, corrected and with new texts, 6 of 7: in CBCT reports 92.9 % of what it reads is right, when 95 was needed. Most of it is one abbreviation for "tooth", which makes it call missing the teeth a report says are there. An option, off by default |
| [Checking a CBCT before using it](research/control-cbct.md) | it finds every fault, but warns about 2 of 10 good series |
| [The boundary between two teeth](research/dientes-partidos.md) | it failed one criterion; once corrected it passes, but on the same scans |
| [Moving the gum edge](research/segmentacion-fdi-escaner.md) | it passes on public scans; on a clinic's scan it leaves three teeth where they were. Off by default |
| [Writing another reader with the specification alone](research/lector-independiente.md), tried twice | First, 2 of 4 criteria: it rejected a valid container and it was right, because the mistake was ours. Then, with the text corrected, 20 new containers and another company's model, 3 of 4: it tells the 12 broken ones from the 8 valid ones and reads every value exactly, but it took for routine a warning that the text says is not |

**And one that corrects us:** placing the CBCT on the scan
[is not more accurate than other methods](research/registro-comparado.md). A careful plain ICP ends as close. Ours
needs less from whoever uses it.

---

## 4 · What is not solved

- **Nobody knows how far off the registration is in a living patient.** Its error is known only where the patient is
  simulated. There are two real cases and nobody has marked the right answer on them, and in the 239 people we have only
  looked at whether two registrations agree (§3).
- **No dentist has reviewed the tables**: the fields of the record, the rules that say what is missing and the ones that
  find contradictions. They come from published guidelines and are a proposal.
- **Nobody outside the project has written a reader or a container yet.** The two readers of §3 were written by language
  models.
- **The format has no signatures and no bite-force recordings.** It says so, and the validator warns if it finds any.
- **A tooth that no photograph shows whole has no colour of its own.** It gets the median of the others, and says so.
- **The root of a printed tooth is a reconstruction.** Its error is only known at the crown, where there is a scan to
  compare it with.

---

## 5 · What is left, and who can do it

None of this is programming:

1. **The patients' written permission** before publishing anything made with their data.
2. **An hour of a dentist**, to go through the tables of §4.
3. **Somebody from outside** who opens a container, and writes one with their own program.
4. **A reference in real people** for the registration: points marked by specialists
   ([protocol](spec/uos-protocolo-puntos-anatomicos.md)).

---

## 6 · What someone takes away from here

A container with a public specification and one rule: **what was measured and what a model guessed do not mix, and the
guesses can be removed without breaking the case**. That is why a part that fails does not spoil the rest.

What nobody takes away is a validated clinical product. It was never promised, and there isn't one.

---

## Project milestones

| Week | Milestone | |
|---|---|---|
| 2 | Multi-agent architecture review and clinical attribute schema for the Digital Twin | ✅ |
| 4 | PoC demo: ingestion agents + first version of the Digital Twin on synthetic data | ✅ |
| 6 | Integrated system: fusion and export agents, STL regeneration from the Digital Twin | ✅ |
| 8 | MVP tested, preliminary validation with the partner organisation, final technical documentation | 🟡 |

🟡 The program is tested and documented. **The validation with the partner organisation has not happened**, and it is not
code: it is §5.
