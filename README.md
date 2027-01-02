# Agentic Smart Health

Multi-agent system for integrating, analysing and representing heterogeneous dental clinical data on a patient **Digital Twin**, built on Gaussian Splatting with per-point/per-region clinical attributes and support for time series.

[![tests](https://github.com/ANFAIA/Agentic-Smart-Health/actions/workflows/tests.yml/badge.svg)](https://github.com/ANFAIA/Agentic-Smart-Health/actions/workflows/tests.yml)

> Open source · Apache 2.0 · Python ≥ 3.13

![A simulated patient orbiting in uos-viewer](docs/assets/visor/ejemplo-orbita.gif)

A patient who does not exist, opened in [uos-viewer](https://github.com/lgarbayo/uos-viewer), the open
viewer for the [UOS format](docs/spec/uos-format-spec-v0.4.tex). The patient is simulated, so showing a
case does not mean showing a patient. The `.uos` was written by this pipeline
([`scripts/caso_completo.py`](scripts/caso_completo.py)) as for any other case: it was given a scan, a
CBCT, five photographs, a report and a record.

| Real | Invented |
|---|---|
| **The shape of the crowns and the gum.** They are scans of people, from the public dataset [Poseidon3D](docs/research/dataset-poseidon3d.md). The upper and the lower arch belong to two different people | **The roots, the bone and the CBCT**, made by our [simulator](docs/research/registro-simulado.md) |
| | **The colour.** The program takes it from the photographs, and the photographs are computer renders |
| | **The report and the record**, written for this |

The rest is what the program did, mistakes included:

- **A [model](docs/research/modelo-fdi-abierto.md) numbers the teeth**, and all fifteen numbers are
  right. It learned from Poseidon3D, but not from these two arches.
- **The gum edge of teeth 17 and 28 did not come out like this on its own.** The program warned that it
  could not see it clearly, and it was replaced with the one drawn by the clinician who labelled the
  dataset. The container says so.
- **The colour of six of the fifteen teeth is not measured**: 17 and 24 to 28. The photograph of the left
  side did not match the scan clearly enough, so the program refused it, and no other shows those teeth
  whole. They get the median of the others, and their bars in the odontogram are grey.
- **The CBCT is [placed on the scan automatically](docs/research/registro-por-bordes.md).** The right
  place is known here, because the patient is invented: the median error is 0.2 mm, and 0.5 mm at the
  worst point. In a person it is not known.

| Dark mode | Light mode |
|---|---|
| ![Front view in dark mode, with the layer panel](docs/assets/visor/ejemplo-visor-oscuro.png) | ![The same view in light mode](docs/assets/visor/ejemplo-visor-claro.png) |
| **Tooth 11 isolated** from the odontogram | **Occlusal view** |
| ![Tooth 11 isolated with its record](docs/assets/visor/ejemplo-pieza-11.png) | ![Occlusal view of the upper arch](docs/assets/visor/ejemplo-oclusal.png) |

The container weighs 126 MB and is not versioned; [this note](docs/research/paciente-de-ejemplo.md) says
what it holds and how to make it again. Anyone using these images has to cite the dataset: see
[License](#license).

---

## Project context

Dental care produces highly heterogeneous data: CBCT scans (DICOM), STL, OBJ or PLY files from intraoral scanners, clinical reports as PDF and 2D photographs. That information lives fragmented in silos, one per vendor and one per clinic, which makes real longitudinal follow-up impossible and undermines the patient's sovereignty over their own health data.

**Agentic Smart Health** addresses this with a multi-agent architecture that autonomously organises, integrates and analyses heterogeneous dental data, projecting it onto a digital twin of the patient. The process is reversible: the system can regenerate STL files and images directly from the Digital Twin.

---

## How it all fits together (the short version)

Several **agents** (workers with a single responsibility) translate heterogeneous
clinical files (DICOM, STL, PDF, photo) into a **common document** — the
`TwinSnapshot` from [`core-schemas`](packages/core-schemas/) — then enrich it and
materialise it so a **viewer** can show it; an **orchestrator**
([`agent-orchestrator`](apps/agent-orchestrator/)) hands out the work. The
"model" (LLM) is not a central layer: it is the *brain* reasoning **inside** one
specific agent, and almost none needs one. Today only `research-agent` does; the
`report-agent` can use one that runs on this machine, as an option.

> 📐 **Full map of the 6 layers and the path the data takes** (written for newcomers):
> [`docs/architecture/multi-agent-pipeline.md` §0](docs/architecture/multi-agent-pipeline.md#0-vista-de-conjunto-para-quien-llega-nuevo).

## Pipeline demo

The animation below is generated from a real run over the public synthetic case: raw
OBJ/DICOM/report/photo files are ingested by the agents, assembled into a
`TwinSnapshot`, fused and segmented, exported as STL/PLY/PNG/viewer files, and finally
packaged as a `.uos` container.

![Animated synthetic pipeline demo](docs/assets/pipeline-demo.svg)

Regenerate the pipeline animation and its measured event log with:

```bash
uv run python scripts/demo_pipeline_readme.py
```

The measured event log behind the SVG is versioned at
[`docs/assets/pipeline-demo-events.json`](docs/assets/pipeline-demo-events.json). The
generated DICOM, STL, PLY and `.uos` files are created in `/tmp` and cleaned up by
default; run with `--keep-workdir` to inspect them.

## Quickstart

### Prerequisites

- Python ≥ 3.13
- [`uv`](https://docs.astral.sh/uv/getting-started/installation/) installed on the system

### Installation

Clone the repository and install every workspace dependency with a single command:

```bash
git clone https://github.com/anfaia/agentic-smart-health.git
cd agentic-smart-health
make install
```

That runs `uv sync`, which resolves and locks all dependencies (internal and external) and creates the virtual environment in `.venv/`.

### Available commands

<!-- generado: make — no editar a mano -->
| Command | Runs |
|---|---|
| `make install` | `uv sync` |
| `make hooks` | `git config core.hooksPath .githooks` |
| `make test` | `uv run pytest` |
| `make lint` | `uv run ruff check` |
| `make docs` | `uv run python scripts/docs_sync.py --write` |
<!-- /generado: make -->

`make install` also enables the repository's **git hooks**
(`git config core.hooksPath .githooks`), and the `pre-commit` hook does two things:

- **Stops the commit** if `data_guard.py` finds third-party data staged (a PDF, a
  mesh, a large binary). This is the only place where that is cheap to catch: once
  committed, removing it means rewriting history.
- **Regenerates the generated blocks** of the documentation — variable, script and
  command tables, and the agent registry — and **adds them to the same commit**, so
  the docs always travel with the change that affects them. It only touches what
  sits between the markers; never the prose.

If it ever gets in the way, `git commit --no-verify` skips it, and CI will still
flag it on the PR.

### Activating the environment (optional)

If you need to work inside the virtual environment directly:

```bash
source .venv/bin/activate
```

Or prefix any command with `uv run` to execute it inside the environment without activating it:

```bash
uv run python -c "import core_schemas; print('workspace OK')"
```

---

## Current status

**It reads a clinic's files, builds the case and writes it into a `.uos`**, and the whole path has an
integration test. The [example patient](docs/research/paciente-de-ejemplo.md) closes at 24 entries and 21
assets, with UOS-Core and UOS-Vol conformance and 0 errors. Acquired data does not travel inside: the container
names each original by its hash, and the CBCT slice by slice. The
[reference viewer](https://github.com/lgarbayo/uos-viewer) opens it in the browser without uploading anything.

What is **measured**, every number obtained by re-reading what was produced rather than by promising it:

| What | Measurement | On |
|---|---|---|
| Mesh reversibility | **3.8 × 10⁻⁶ mm** maximum deviation, against a budget of **0.1 mm** | real scan, 110,804 vertices | <!--const:REVERSIBILITY_BUDGET_MM-->
| CBCT ↔ intraoral registration, error | **0.14 mm** median, with the full series and with missing slices; the worst crown point is 0.76 mm off, and it has to be under 1.5 mm <!--const:EPSILON_IOS_CBCT_MM--> | 24 held-out [simulated scans](docs/research/registro-por-bordes.md), where the answer is known. Not measured on a living patient. On the same scans a careful plain ICP ends as close, and a published method ends closer (0.04 mm) if it is given perfect teeth from the CBCT. Ours needs neither those teeth nor a grey threshold ([comparison](docs/research/registro-comparado.md)) |
| CBCT ↔ intraoral registration, in people | The two arches, each placed on its own, disagree by **0.27 mm** (median of the 21 people who were biting during the CBCT; 0.13 mm in simulation). It is not the error, which nobody knows there. **Two of the four criteria** fixed beforehand are met: in 3 of the 21 some point is more than 1.5 mm apart, and it accepts 188 of 200 of their own scans, when 190 were needed. It refuses 196 of 200 of somebody else's | [100 people](docs/research/registro-en-personas.md) of a public dataset |
| CBCT ↔ intraoral registration, two methods in people | In 139 other people, the program with the odd teeth and a plain ICP with the even ones put the scan **0.07 mm** apart (median). It is not the error. **The five criteria** fixed beforehand are met: it accepts 267 of 274 of their own scans and refuses 272 of 278 of somebody else's | [139 people](docs/research/registro-en-personas-2.md) of the same dataset |
| CBCT ↔ intraoral registration, residual | 0.452 mm over the overlapping population. It does not say how far off the pose is | real patient |
| Render from the field | **PSNR 102 dB · SSIM 0.99999999**, byte-for-byte reproducible | twin → PLY → render cycle |
| Printable arch | **0.372 mm (p95) · bias −0.02 mm** — *this is not reversibility*: it measures the root reconstructor against the scanned crown | the only band with two measurements of the same tissue |

**Data contract** — `core-schemas` (Pydantic v2, schema **`1.11.0`**). The <!--const:SCHEMA_VERSION-->
`TwinSnapshot` is the common document, carrying `provenance` per value. Ingestion
agents are deterministic and *fail-loud*: they never raise, they return status and
confidence, and there is a **human-in-the-loop gate** on a threshold (0.7). The <!--const:DEFAULT_HITL_THRESHOLD-->
orchestrator honours a budget of <60 s. <!--const:LATENCY_BUDGET_S-->

**It does not do**: the `pathology-agent`. Colour pixel by pixel is off by default: it needs a network whose
weights cannot be published, and [in its test](docs/research/fotos-sobre-el-escaneo.md) 2 of 539 photos coloured teeth that
were not theirs. Without it each crown carries one tone per third. `3dgs-engine` is an empty placeholder: the Gaussians are trained in
[`gaussian-engine`](packages/gaussian-engine/).

> 📋 **The closing inventory** — what was measured, what met its criterion and what did not, what is not solved
> and who can solve it — is in [`docs/cierre-mvp.md`](docs/cierre-mvp.md).

---

## Monorepo architecture

The repository is organised as a **monorepo managed with [`uv` workspaces](https://docs.astral.sh/uv/concepts/workspaces/)**. The root `pyproject.toml` declares the workspace and automatically groups every member under `apps/` and `packages/`:

```toml
[tool.uv.workspace]
members = ["apps/*", "packages/*"]
```

This lets each application and package keep its own `pyproject.toml` and independent lifecycle while sharing a single virtual environment (`.venv/`) at the root and a common lockfile (`uv.lock`). Internal dependencies resolve through workspace references (`workspace = true`), without going through PyPI.

```
agentic-smart-health/          ← workspace root
├── pyproject.toml             ← uv workspace declaration
├── uv.lock                    ← unified lockfile
├── Makefile                   ← development commands
├── apps/
│   ├── agent-orchestrator/    ← orchestrator of the multi-agent system
│   ├── research-agent/        ← research agent (RAG + scientific literature)
│   └── uos-query-server/      ← read-only MCP server: ask a .uos, every value with its origin
├── packages/
│   ├── core-schemas/          ← shared Pydantic schemas (the TwinSnapshot contract)
│   ├── ingestion-agents/      ← 4 ingestion agents (mesh · cbct · report · image)
│   ├── fusion-agents/         ← geometric and semantic fusion over the twin
│   ├── analysis-agents/       ← anatomical segmentation: region_id (FDI) per Gaussian
│   ├── export-agents/         ← mesh, field and render regenerated from the twin, with the error measured
│   ├── gaussian-engine/       ← fitting anisotropic ellipsoids to the density the CBCT measured
│   ├── uos/                   ← Unified Oral Scene container: the whole case with its relations declared
│   ├── tooth-aggregation/     ← aggregating per-point labels into tooth instances
│   └── 3dgs-engine/           ← placeholder (3DGS reconstruction lives today in notebooks + gsplat)
├── data/
│   └── research-agent/        ← knowledge base of the research agent
├── fixtures/                  ← conformance bench: 50 synthetic .uos and what each must classify as
├── schemas/                   ← published JSON Schema of the UOS manifest, per version (§1.5)
├── docs/                      ← documentation (see the note below)
├── notebooks/                 ← experimentation and exploration (01–09)
├── tests/                     ← global test suite
├── scripts/                   ← utilities: Blender render, PR auditor, dataset fetchers
└── .github/
    └── workflows/             ← CI: code review agent (ai-code-reviewer)
```

---

## Applications (`apps/`)

### `agent-orchestrator`

Central orchestrator of the multi-agent system. It coordinates the agents of each pipeline phase:

- **Ingestion** ✅ *(implemented)*: fires the 4 `ingestion-agents` in parallel over one acquisition (STL + CBCT + report + N photos), assembles the `TwinSnapshot` and applies the human review gate; budget of <60 s. <!--const:LATENCY_BUDGET_S-->
- **Fusion** ✅ *(implemented)*: `IngestionPipeline.fuse()` chains **two** `GeometricFusionAgent` runs — scanner↔scanner registration and the scanner↔CBCT one, each with its `rms_error_mm` and its verification status — and the `SemanticFusionAgent`, which hangs the report's findings off FDI codes and flags the conflict when report and geometry disagree.
- **Analysis** 🟡 *(the anatomical part, yes; the clinical part, no)*: the `segmentation-agent` runs **inside `fuse()`**, between the two fusion stages, and fills `PipelineResult.analysis`. ⚠️ Its quality is measured and is the MVP's main gap: **11 of 14 teeth are discarded on anatomical grounds** ([`docs/research/segmentacion-fdi-escaner.md`](docs/research/segmentacion-fdi-escaner.md)). Clinical reasoning — the `pathology-agent` — is still `planned`, and ships with mandatory human review by design.
- **Export** ✅ *(all four channels)*: `export-agents` regenerates from the `TwinSnapshot` the **mesh** as STL, the **Gaussian field** as PLY (in the twin's frame or in the CBCT's real millimetres) and a **multi-view render** as PNG by Beer-Lambert, each with its measured error — maximum and mean deviation for geometry, PSNR/SSIM for the image. The orchestrator fires them with `IngestionPipeline.exportar(result, destino)`, and the full path **input → twin → file** is tested end to end in `tests/test_e2e.py`.

It depends on `core-schemas` and `ingestion-agents` (via the workspace) so that data contracts stay shared with the rest of the system.

### Interoperability with [3D Slicer](https://www.slicer.org/) and other platforms

**Through open formats, not through a server.** The pipeline materialises every case as
STL, PLY and PNG, plus the `TwinSnapshot`'s own JSON, and Slicer reads all of them
natively. That is already interoperability: there is no protocol to negotiate and no
service to keep alive, and the file still opens ten years from now without us.

There used to be a `slicer-mcp-server` here and it **has been withdrawn**. It was a
directory holding a `server.py` of **zero lines**, described in this very README in the
present tense — "exposes an interface", "lets agents interact" — and unblocking it
depended on a third party confirming the call's format and direction. An empty piece we
cannot unblock ourselves is not architecture: it is an intention written where facts are
documented.

An MCP server for Slicer would make sense for **live, bidirectional** interaction — an agent
driving the Slicer session, not reading a file. Nobody has asked for that yet, and when they do it
gets built. See issue #40, which is now a question for the partner rather than a component
of this repository.

### `research-agent`

An autonomous research agent that searches, ingests and summarises scientific literature on 3D Gaussian Splatting, the DICOM standard and clinical regulation. Built with Python, Anthropic Claude / Ollama, Qdrant and local embeddings.

**Main capabilities:**
- Semantic paper search on Semantic Scholar and arXiv
- Document ingestion and indexing through RAG (Qdrant + fastembed)
- Structured report generation in Markdown
- Local execution with Ollama (free, no API key)

**Run modes:**
- `uv run python -m src.main` — Claude with native tool calling (requires an API key)
- `uv run python -m src.main_local` — local Ollama (free, 100% private)

**Starting corpus.** The reference PDFs are **not in the repository**: they are
third-party binaries and the licence of many of them does not allow
redistribution. What is versioned is the inventory
([`manifest.yaml`](data/research-agent/knowledge_base/manifest.yaml): title, DOI or
arXiv ID, URL and the licence verified at the source for each document). To
materialise them:

```bash
uv run python scripts/fetch_knowledge_base.py          # download what is missing
uv run python scripts/fetch_knowledge_base.py --check  # check only
```

A couple of publishers (Wiley, AAAI) will not serve the PDF to a script: those are
left as manual downloads and the command prints the link. The agent works without a
corpus — `search_references` discovers new literature — but `read_directory` and
`index` will find nothing until it has been run.

**Layout:**
- `src/main.py` — CLI orchestrator with Claude
- `src/main_local.py` — local variant with Ollama
- `src/tools.py` — system tools (disk sandbox)
- `src/rag.py` — RAG engine (Qdrant + fastembed)
- `src/references.py` — paper discovery

It does not depend on `core-schemas`; it keeps its own internal models for RAG.

**Note:** this agent is a port of [jeicob](https://github.com/lgarbayo/jeicob), adapted to fit the monorepo.

### `uos-query-server`

**Ask a case.** A local, read-only [MCP](https://modelcontextprotocol.io) server that opens one
`.uos` and lets an assistant (Claude, VS Code or any other MCP client) answer questions about it.
The model chooses what to look up and writes the answer; the code supplies the figures, each with
its layer, its `derivation`, how firmly it is tied to that tooth and its source. "Absent", "not
examined" and "not on record" are three different answers. If the case carries a dental record, it
reads that too, and says who wrote each entry and when: "has no allergies", "nobody knows" and
"nobody asked" do not look the same.

It runs over `stdio` only, opens no connection and writes nothing. ⚠️ But **the assistant reads
whatever it returns**, and the assistant may be a cloud service. With real patients it would have to
be a model that runs on your own machine. We recommend one, `gemma4:12b` on a 12 GB card: in its third
test it met the bar we had set, with one answer in 55 that said something false, or two for a second
reading ([the note](docs/research/asistente-local.md)). Check what it cites before using it. It answers
what the case says; it is not a diagnosis and has not been clinically validated.

How to connect it: [`apps/uos-query-server/README.md`](apps/uos-query-server/README.md). Why it
works this way, and what the format is missing:
[ADR 006](docs/architecture/006-preguntar-al-caso.md).

---

## Shared packages (`packages/`)

One sentence per package; the full card for each agent is in [`AGENTS.md`](AGENTS.md).

### `core-schemas`

**Single source of truth** for the types: Pydantic v2 schemas shared across the whole
workspace — `TwinSnapshot`, `Provenance`, per-tooth FDI observations, one entry of the dental
record — versioned, today `1.11.0`. <!--const:SCHEMA_VERSION-->

### `ingestion-agents`

The **4 ingestion agents** (`mesh` · `cbct` · `report` · `image`), one per modality.
Deterministic and *fail-loud*, with `Provenance` per value, a content-addressed
`ArtifactStore` and EXIF discarded by construction. To add one: the `add-ingestion-agent`
skill.

### `export-agents`

The only family that **writes** output files: STL, PLY, multi-view PNG and a printable
arch. All of them **measure what they produce by re-reading it**. Two things that surprise
people: the field's PLY is not a 3DGS `.ply`, and the render does not rasterise splats —
`density` is radiological attenuation, not opacity, so it composites by Beer-Lambert,
which is also order-independent and therefore byte-for-byte reproducible.

### `uos`

**The container and its manifest**, the project's deliverable: an uncompressed ZIP holding
the whole case with **the relations between its parts declared**. The rule that holds it
up is that **the measured and the inferred do not mix**: inference lives only under
`derived/`, and a `.uos` with no `derived/` is still valid and complete. Schema in
[`schemas/`](schemas/), format in
[`docs/spec/uos-format-spec-v0.4.tex`](docs/spec/uos-format-spec-v0.4.tex). `uos.consulta` answers
questions about a container and says where each value comes from; `uos-query-server` serves it.
`scripts/control_cbct.py` (`uos.control`) looks at a CBCT before anyone works with it: whether the
series is usable, what it covers and which regions a person still has to read
([research note](docs/research/control-cbct.md)).

**The dental record** (`uos.ficha`) is what a person fills in: why the patient came, health, teeth,
gum, diagnoses, treatments and the laboratory order. Every answer has the same shape and one of four
states, so "has no allergies" and "nobody asked" do not look the same. The fields, and what a case
needs before it is sent, are CSV tables with their sources.
[`scripts/ficha.py`](scripts/ficha.py) writes a template and says what is missing; the gaps travel
with the case. ⚠️ The lists are a proposal: no dentist, technician or data-protection reviewer has
checked them. See
[ADR 007](docs/architecture/007-ficha-completa.md).

**Contradictions between sources** (`uos.contradicciones`). The reports, what a model read in them,
the record, the tooth list, the scan and the CBCT all speak of the same teeth and may disagree. A
closed table of rules compares them inside the written `.uos`, so whoever receives it can repeat the
check. It shows what each source states, where and with which layer, and never picks a winner.
[`scripts/contradicciones.py`](scripts/contradicciones.py) prints it. ⚠️ Checked on invented mouths
only, and no dentist has reviewed the tables. See
[ADR 008](docs/architecture/008-contradicciones.md).

### `fusion-agents`

**Fusion** (ADR 004): registers the scan to the CBCT by the edge of each tooth, always declaring its
`rms_error_mm` and whether anyone has verified it, and anchors the report's findings to FDI codes,
with the **conflict** flagged when report and geometry disagree. How far from their place it leaves the
crowns has been measured on simulated patients, not on a living one
([`docs/research/registro-por-bordes.md`](docs/research/registro-por-bordes.md)). In people it was
only checked that the two arches agree, in 100 ([note](docs/research/registro-en-personas.md)), and that two very
different methods do, in another 139 ([note](docs/research/registro-en-personas-2.md)).

### `analysis-agents`

**Anatomical analysis**: `region_id` per Gaussian and the `FDI → confidence` map. ⚠️ Its
quality is measured and is the MVP's main gap
([`docs/research/segmentacion-fdi-escaner.md`](docs/research/segmentacion-fdi-escaner.md)).
Where teeth are missing the model shifts their numbers, so a scan can be numbered with the
patient's tooth list, taken from the reports
([`docs/research/numeracion-con-huecos.md`](docs/research/numeracion-con-huecos.md)). And where it draws
the line between two teeth across a crown, that line is moved to the crease between them when there is one
([`docs/research/dientes-partidos.md`](docs/research/dientes-partidos.md)).

The **model is trained only on openly licensed scans**. Measured once on 201 arches no model had seen, it
gets 99.4 % of the teeth right with the patient's tooth list and 97.2 % without it, better than the one before, and
meets every criterion set for publishing it and for being the default. It is the default since 2 January 2027. Where
teeth are missing it needs that list: without it, it still gets many gaps wrong and hardly ever says so.
Its weights are on [Hugging Face](https://huggingface.co/lgarbayo/fdi-abierto-2), under CC BY 4.0, and go in
`data/processed/a3-checkpoints/`
([`docs/research/modelo-fdi-abierto.md`](docs/research/modelo-fdi-abierto.md)).

It also **measures the overjet**, in millimetres and with its error, from the two arches scanned in
occlusion. On whether it is reduced, normal or increased, in 376 cases it agrees with two clinicians as
much as they agree with each other. Nobody has checked the millimetres with a caliper. Overbite fell
short and is not given ([`docs/research/mordida.md`](docs/research/mordida.md)).

A person can correct by hand where a tooth ends in the scan. The container then says in which teeth, when
and with what role, and does not credit the model with it. They declare it with
[`scripts/declara_correccion.py`](scripts/declara_correccion.py). If nobody does, it shows too, because
`segmentar_fdi.py` leaves a hash of the labels it writes.

### `gaussian-engine`

**Field fitting**: from isotropic voxel-sized seeds to measured ellipsoids. The only
package that touches `torch`, and it imports it inside the function so it installs without
CUDA.

**Photographs on the scan** (`apariencia_foto`): each point of a scanned tooth takes the pixel of the
photograph that sees it best. A network outlines the teeth in each photo, and the camera is the one that
puts the scanned teeth on those outlines
([`docs/research/fotos-sobre-el-escaneo.md`](docs/research/fotos-sobre-el-escaneo.md)). It did not pass its test, so it is
off unless `--red-fotos` is given.

### `tooth-aggregation`

**Point → tooth aggregation** (instances + FDI). Deliberately free of `torch`: the
*forward* pass is the caller's business.

### `3dgs-engine`

**Placeholder.** 3DGS reconstruction lives today in the [notebooks](notebooks/) with
`gsplat` and Blender. It gets promoted to a package once the recipe stops being
experimental.

---

## Notebooks — proofs of concept (spikes)

Nine **technical validation spikes** (not the final system, and not clinical results) that
de-risk the architectural decisions before each link becomes an agent. They run on real,
gitignored datasets: **Teeth3DS+** (01–06) and **Bite2Text** (07). Notebook `07` is the one
that wires the ingestion agents into the reconstruction flow, with colour taken from the
photos and a 31.5 dB holdout.

What each one validates, its scope and how to run them:
[`notebooks/README.md`](notebooks/README.md).


## Code review and CI

Every Pull Request goes through a **static review guardian agent**
([`ai-code-review.yml`](.github/workflows/ai-code-review.yml)). It uses no LLM: it combines
Ruff and MyPy with a bespoke architecture auditor, and reviews **only the Python files the
PR touches**. It publishes inline annotations and a summary comment. Architecture
violations and coverage below 80% block the merge.

On top of that, [`docs_sync.py`](scripts/docs_sync.py) checks that this documentation does
not drift from the code — cited paths, agent registry, constants, the tree above — and a
pre-commit hook aborts the commit if it tries to version clinical data.

**Literature watch** — the repository's only scheduled job
([`literature-watch.yml`](.github/workflows/literature-watch.yml)): every Monday it
searches arXiv for what was published that week, reads the licence from arXiv's OAI-PMH
(it does not assume it) and opens a PR proposing new manifest entries. **It does not
merge.** No PDF is ever written to the runner: they are downloaded into memory to compute
`sha256` and released right there.


Repository utilities (this table is generated by `docs_sync.py`):

<!-- generado: scripts — no editar a mano -->
| Script | What it does |
|---|---|
| [`scripts/ablacion_recetas.py`](scripts/ablacion_recetas.py) | Training recipe ablation: what each component contributes. |
| [`scripts/altura_corona.py`](scripts/altura_corona.py) | Measures clinical crown height on the intraoral scanner mesh. |
| [`scripts/audit_pr.py`](scripts/audit_pr.py) | Architecture guardian for pull requests in the monorepo. |
| [`scripts/benchmark_asistente.py`](scripts/benchmark_asistente.py) | Scores local language models that answer questions about a case over MCP. |
| [`scripts/benchmark_color_fotos.py`](scripts/benchmark_color_fotos.py) | Checks which tooth each photo colour is given to, on simulated mouths where it is known. |
| [`scripts/benchmark_color_real.py`](scripts/benchmark_color_real.py) | Checks that photo pixels land on the right scanned tooth, against expert outlines. |
| [`scripts/benchmark_contradicciones.py`](scripts/benchmark_contradicciones.py) | Checks that seeded contradictions are found and that consistent cases stay silent. |
| [`scripts/benchmark_control_cbct.py`](scripts/benchmark_control_cbct.py) | Scores the CBCT series check: faults seeded in copies, false alarms on good series and tooth coverage. |
| [`scripts/benchmark_dientes_partidos.py`](scripts/benchmark_dientes_partidos.py) | Counts scanned crowns split between two tooth numbers, before and after separation. |
| [`scripts/benchmark_huecos.py`](scripts/benchmark_huecos.py) | Scores tooth numbering on scans with missing teeth, with and without a tooth list. |
| [`scripts/benchmark_identidad.py`](scripts/benchmark_identidad.py) | Scores the per-tooth verifier and renumbering against C2, each on its own. |
| [`scripts/benchmark_informes.py`](scripts/benchmark_informes.py) | Scores a local language model reading free-text dental reports, tooth by tooth. |
| [`scripts/benchmark_margen.py`](scripts/benchmark_margen.py) | Scores crown-gum boundary methods against Teeth3DS+ expert labels. |
| [`scripts/benchmark_modelo_abierto.py`](scripts/benchmark_modelo_abierto.py) | Scores the openly licensed scanner FDI model against C3 on unseen scans. |
| [`scripts/benchmark_mordida.py`](scripts/benchmark_mordida.py) | Scores measured overjet and overbite against the words two clinicians wrote. |
| [`scripts/benchmark_pose.py`](scripts/benchmark_pose.py) | Scores tooth numbering with one canonicalisation reference against voting. |
| [`scripts/benchmark_separacion.py`](scripts/benchmark_separacion.py) | Scores tooth-to-tooth separation of a candidate FDI checkpoint against today's. |
| [`scripts/blender_render_views.py`](scripts/blender_render_views.py) | Headless Blender multi-view renderer for intraoral meshes. |
| [`scripts/caso_completo.py`](scripts/caso_completo.py) | Runs the full pipeline over one real clinical case, stage by stage. |
| [`scripts/cbct_simulado.py`](scripts/cbct_simulado.py) | Simulates a dental cone-beam CT of the synthetic patient and writes a DICOM series. |
| [`scripts/composicion_cbct_ios.py`](scripts/composicion_cbct_ios.py) | Composes CBCT teeth and IOS gum geometry as Gaussians. |
| [`scripts/consistencia_registro.py`](scripts/consistencia_registro.py) | Measures how much the scan-to-CBCT pose depends on which scan is used. |
| [`scripts/contradicciones.py`](scripts/contradicciones.py) | Says where the sources of a case contradict each other, without picking a winner. |
| [`scripts/control_cbct.py`](scripts/control_cbct.py) | Checks a CBCT series before anyone works with it: whether it is usable, what it covers and which regions to read. |
| [`scripts/data_guard.py`](scripts/data_guard.py) | Blocks third-party, oversized or clinical data from entering the repository. |
| [`scripts/declara_correccion.py`](scripts/declara_correccion.py) | Declares that a person corrected the border of some teeth in a scan's labels. |
| [`scripts/demo_pipeline_readme.py`](scripts/demo_pipeline_readme.py) | Regenerates the README pipeline animation from the synthetic case. |
| [`scripts/denticion.py`](scripts/denticion.py) | Builds a patient's tooth list from their reports, for a person to review. |
| [`scripts/desplazamiento_relativo.py`](scripts/desplazamiento_relativo.py) | Measures whether tooth displacement can be reported robustly. |
| [`scripts/dispersion_semilla.py`](scripts/dispersion_semilla.py) | Runs the pre-registered check of whether the seed spread the classic scan-to-CBCT registration now declares covers the true crown error on a dense synthetic phantom, and declares it for case B. |
| [`scripts/docs_sync.py`](scripts/docs_sync.py) | Checks that documentation stays aligned with code and repository inventory. |
| [`scripts/entrena_6_15.sh`](scripts/entrena_6_15.sh) | Trains a second C2 seed and a 2,048-point C2 and scores both against the baseline (section 6.15). |
| [`scripts/entrena_diente_cbct.py`](scripts/entrena_diente_cbct.py) | Trains the CBCT tooth segmenter against the threshold baseline. |
| [`scripts/entrena_dientes_foto.py`](scripts/entrena_dientes_foto.py) | Trains the network that outlines and numbers the teeth of an intraoral photo. |
| [`scripts/entrena_fdi_abierto.py`](scripts/entrena_fdi_abierto.py) | Trains the openly licensed scanner FDI model on Poseidon3D only. |
| [`scripts/entrena_fdi_escaner.py`](scripts/entrena_fdi_escaner.py) | Trains the scanner FDI point model with larger chunks, rotations and more data. |
| [`scripts/entrena_gs_escaner.py`](scripts/entrena_gs_escaner.py) | Trains real 3DGS over the scanner surface. |
| [`scripts/entrena_pieza.py`](scripts/entrena_pieza.py) | Trains the per-tooth crop model: is it a tooth, and which position in its quadrant. |
| [`scripts/entrenar_3dgs.py`](scripts/entrenar_3dgs.py) | Negative experiment: trains 3DGS from a dental arch. |
| [`scripts/eval_informes.py`](scripts/eval_informes.py) | Measures how much report content reaches the shared data contract. |
| [`scripts/fabrica_simulados.sh`](scripts/fabrica_simulados.sh) | Builds the simulated patients of one group: anatomy, CBCT and FDI labels, resumable. |
| [`scripts/fetch_cbct_ios.py`](scripts/fetch_cbct_ios.py) | Fetches people with a CBCT and both intraoral scans by HTTP range, and draws them. |
| [`scripts/fetch_cbct_scidb.py`](scripts/fetch_cbct_scidb.py) | Fetches a fixed subset of a public CBCT dataset by HTTP range, without the full zip. |
| [`scripts/fetch_ioslandmarks.py`](scripts/fetch_ioslandmarks.py) | Reads IOSLandmarks-1k (numbered arches, exam only), checks its labels and splits it. |
| [`scripts/fetch_knowledge_base.py`](scripts/fetch_knowledge_base.py) | Materialises the research agent knowledge base. |
| [`scripts/fetch_poseidon3d.py`](scripts/fetch_poseidon3d.py) | Fetches Poseidon3D (scans with missing teeth) and converts it to npz. |
| [`scripts/fetch_teeth3ds.sh`](scripts/fetch_teeth3ds.sh) | Downloads Teeth3DS+ reproducibly from the official Google Drive source. |
| [`scripts/fetch_teeth3ds_osf.py`](scripts/fetch_teeth3ds_osf.py) | Fetches unused Teeth3DS+ patients from OSF by HTTP range, without full zips. |
| [`scripts/ficha.py`](scripts/ficha.py) | Writes a dental record template and says what a case lacks before it is sent. |
| [`scripts/figuras_articulo.py`](scripts/figuras_articulo.py) | Draws the article's images and computes the figures of its example patient. |
| [`scripts/fotos_iop.py`](scripts/fotos_iop.py) | Matches IOP-Compass tooth outlines to the Bite2Text photos and splits the patients. |
| [`scripts/genera_fixture.py`](scripts/genera_fixture.py) | Generates 30 of the 50 containers of the format's conformance fixture; the other 20 are fixed. |
| [`scripts/inventario_series_cbct.py`](scripts/inventario_series_cbct.py) | Builds a de-identified CBCT series inventory and coverage figure for clinic review. |
| [`scripts/malla_mejorada.py`](scripts/malla_mejorada.py) | Builds the improved STL from the UOS container and nothing else. |
| [`scripts/metricas.py`](scripts/metricas.py) | Computes the measured metrics promised in the project brief. |
| [`scripts/mide_personas.sh`](scripts/mide_personas.sh) | Numbers the scans of one drawn group of people and measures the registration on them, resumable. |
| [`scripts/mide_segmentacion.py`](scripts/mide_segmentacion.py) | Measures how much FDI segmentation can be discarded from a `.uos` file. |
| [`scripts/mide_toothfairy2_entrenamiento.py`](scripts/mide_toothfairy2_entrenamiento.py) | Measures box height and arch separation over ToothFairy2 training labels. |
| [`scripts/mordida.py`](scripts/mordida.py) | Measures a case's overjet, in millimetres, from its two numbered arches. |
| [`scripts/numero_simulado.py`](scripts/numero_simulado.py) | Measures which tooth each numbered CBCT point belongs to, on simulated patients. |
| [`scripts/paciente_simulado.py`](scripts/paciente_simulado.py) | Builds a synthetic patient with real crowns and gums, plus its two intraoral scans. |
| [`scripts/parecido_cbct.py`](scripts/parecido_cbct.py) | Compares simulated CBCT series with real ones: crown edge, greys and noise. |
| [`scripts/prepara_series_cbct.py`](scripts/prepara_series_cbct.py) | Separates DICOM ZIP series into hashed working copies without rewriting data. |
| [`scripts/promedio_y_escala.py`](scripts/promedio_y_escala.py) | Measures design questions around per-tooth registration and scaling. |
| [`scripts/puntua_margen.py`](scripts/puntua_margen.py) | Scores a case's crown-gum margin against closed curves a person traced. |
| [`scripts/refina_3dgs.py`](scripts/refina_3dgs.py) | Optimises the seeded Gaussian field as a 3DGS representation. |
| [`scripts/registro_comparado.py`](scripts/registro_comparado.py) | Compares the scan registration with a published one and a plain ICP, on simulations. |
| [`scripts/registro_dos_metodos.py`](scripts/registro_dos_metodos.py) | Places each scan with two registrations that share nothing, and measures the gap. |
| [`scripts/registro_en_personas.py`](scripts/registro_en_personas.py) | Measures the registration on real people, from how their two arches bite. |
| [`scripts/registro_entre_cbct.py`](scripts/registro_entre_cbct.py) | Registers one CBCT onto another of the same patient with point-to-plane ICP. |
| [`scripts/registro_ios_cbct.py`](scripts/registro_ios_cbct.py) | Measures whether the intraoral scanner and CBCT can be aligned. |
| [`scripts/registro_navaja_arranques.py`](scripts/registro_navaja_arranques.py) | Runs the pre-registered leave-one-tooth-out and displaced-start precision measures of the classic scan-to-CBCT registration on case B. |
| [`scripts/registro_simulado.py`](scripts/registro_simulado.py) | Measures the CBCT-to-scanner registration error on simulated patients. |
| [`scripts/resolucion_modalidades.py`](scripts/resolucion_modalidades.py) | Simulates the effective resolution of each dental modality. |
| [`scripts/restaura_apariencia.py`](scripts/restaura_apariencia.py) | Restores archived appearance after verifying its source hashes and carried data. |
| [`scripts/segmenta_cbct_toothfairy2.py`](scripts/segmenta_cbct_toothfairy2.py) | Runs the official ToothFairy2 nnU-Net checkpoint on a CBCT series. |
| [`scripts/segmentar_fdi.py`](scripts/segmentar_fdi.py) | Labels each tooth in a dental arch with its FDI code. |
| [`scripts/seguimiento_histora.py`](scripts/seguimiento_histora.py) | Measures gingival margin movement between two scans. |
| [`scripts/tre_puntos.py`](scripts/tre_puntos.py) | Measures CBCT-to-scanner target registration error from expert landmarks. |
| [`scripts/verifica_complete_case.py`](scripts/verifica_complete_case.py) | Audits CBCT source hashes and compares independent complete-case executions. |
| [`scripts/verifica_contenedor.py`](scripts/verifica_contenedor.py) | Verifies that a `.uos` container tells the truth about itself. |
| [`scripts/watch_literature.py`](scripts/watch_literature.py) | Watches scientific literature and proposes manifest entries. |
| [`scripts/white_paper_docx.py`](scripts/white_paper_docx.py) | Converts the white paper's LaTeX source to .docx for reviewers to edit. |
<!-- /generado: scripts -->

Development tools install with `uv sync --group dev` (group `dev`: `ruff`, `mypy`). Full agent card in [`AGENTS.md`](AGENTS.md).

---

## Environment variables

Copy the example file and set the variables you need:

```bash
cp .env.example .env
```

`.env.example` documents **only the variables the code actually reads**, together
with who uses them and what happens if they are unset. This table is generated by
[`scripts/docs_sync.py`](scripts/docs_sync.py) from the code, and CI fails if it
drifts — which is why it is not edited by hand. A `—` in the last column means the
call carries no default (the module may have its own fallback):

<!-- generado: env-vars — no editar a mano -->
| Variable | Read in | Default |
|---|---|---|
| `ANTHROPIC_API_KEY` | `apps/research-agent/src/main.py` | — |
| `ASH_PSEUDONYM_SALT` | `packages/ingestion-agents/src/ingestion_agents/cbct_agent.py` | — |
| `OLLAMA_HOST` | `apps/research-agent/src/main_local.py` | `http://localhost:11434` |
| `QDRANT_PATH` | `apps/research-agent/src/rag.py` | — |
| `RESEARCH_AGENT_LOCAL_MODEL` | `apps/research-agent/src/main_local.py` | `qwen2.5:7b` |
| `RESEARCH_AGENT_MODEL` | `apps/research-agent/src/main.py` | `claude-opus-4-8` |
<!-- /generado: env-vars -->

None of them is needed to run `make test`. The pseudonym salt is the only one that
is a **secret**: without it the pipeline still runs, but the pseudonyms it emits are
not fit for patient data — and if it changes later, they stop matching the ones
already emitted.

---

## Documentation

> **Note:** the `docs/` directory is reserved exclusively for research and architecture documentation. It holds no user documentation and no usage tutorials.
>
> - `docs/architecture/` — design decisions, architecture diagrams and ADRs (Architecture Decision Records).
> - `docs/research/` — bibliographic references and research notes on Gaussian Splatting, DICOM/STL standards, clinical interoperability and applicable regulation (GDPR, HIPAA).
> - `docs/spec/` — the normative specification of the `.uos` format and the project white paper, in LaTeX.

Technical documentation aimed at developers and contributors stays in this README and in each component's `pyproject.toml`.

### Where to start reading

| Document | Answers |
|---|---|
| [`docs/cierre-mvp.md`](docs/cierre-mvp.md) | what is measured, what is unresolved and what is left for later |
| [`docs/spec/uos-format-spec-v0.4.tex`](docs/spec/uos-format-spec-v0.4.tex) | the format specification: what a `.uos` carries, how it is read, how it is extended |
| [`docs/spec/uos-white-paper.tex`](docs/spec/uos-white-paper.tex) | why a new format is needed, which hypotheses were tested and with what results |
| [`docs/research/lector-independiente.md`](docs/research/lector-independiente.md) | whether the specification alone is enough to write another reader, tested twice |
| [`docs/research/segmentacion-fdi-escaner.md`](docs/research/segmentacion-fdi-escaner.md) | why FDI segmentation is not solved, with the measurement |
| [`docs/architecture/branching-and-release-workflow.md`](docs/architecture/branching-and-release-workflow.md) | how `develop`, `main`, pull requests, tags and releases are used |
| [`docs/research/frontera-encia-desde-foto.md`](docs/research/frontera-encia-desde-foto.md) | where the tooth-gum boundary actually is, and what is missing to use it |
| [`docs/research/color-por-pieza-desde-foto.md`](docs/research/color-por-pieza-desde-foto.md) | the shade of each crown, and how the flash falloff is discounted without inverting it |
| [`docs/research/color-de-las-fotos.md`](docs/research/color-de-las-fotos.md) | which tooth the colour of a photo belongs to, and when no tooth gets it |
| [`docs/research/fotos-sobre-el-escaneo.md`](docs/research/fotos-sobre-el-escaneo.md) | how the pixels of a photo reach the right tooth of the scan, and how its test went |
| [`docs/research/segmentacion-diente-cbct.md`](docs/research/segmentacion-diente-cbct.md) | how far a classifier gets on the CBCT, and where it stops getting there |
| [`docs/research/mordida.md`](docs/research/mordida.md) | whether measured overjet and overbite agree with two clinicians, and why only the overjet is given |
| [`docs/spec/uos-uso-previsto-v0.1.md`](docs/spec/uos-uso-previsto-v0.1.md) | the intended use the system is evaluated against, with acceptance criteria fixed before evaluating |
| [`docs/spec/uos-uso-previsto-v0.2.md`](docs/spec/uos-uso-previsto-v0.2.md) | the draft that adds measuring the overjet as a second intended use, with its own criteria |
| [`docs/spec/uos-paquete-clinica-plantilla.md`](docs/spec/uos-paquete-clinica-plantilla.md) | what the de-identified CBCT inventory for the clinic contains, and what it does not |
| [`docs/spec/uos-protocolo-puntos-anatomicos.md`](docs/spec/uos-protocolo-puntos-anatomicos.md) | how specialists mark landmarks to measure CBCT-to-scanner registration error |
| [`docs/spec/uos-protocolo-margen-gingival.md`](docs/spec/uos-protocolo-margen-gingival.md) | how a person traces gingival margin lines on a scan so a case's segmentation can be scored |

---

## Institutions & Support

- **[ANFAIA](https://github.com/ANFAIA)** — Artificial Intelligence Non-Profit Research Association driving open-source AI solutions for global health.

- **HISTORA** — the dental startup this work was carried out with.

---

## License

[Apache License 2.0](LICENSE)

**The images `docs/assets/visor/ejemplo-*` carry one more condition: their source has to be cited.** The
crowns and the gum come from Poseidon3D, by Tibor Kubík and Michal Španěl, licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/):

> T. Kubík and M. Španěl, *LMVSegRNN and Poseidon3D: Addressing Challenging Teeth Segmentation Cases in
> 3D Dental Surface Orthodontic Scans*, Bioengineering 11(10), 1014, 2024.
> [doi:10.3390/bioengineering11101014](https://doi.org/10.3390/bioengineering11101014). Data:
> <https://zenodo.org/records/15608906>.

**They have been modified.** The model base of arches `000128` and `000101` was removed, they were closed
together as if they were one mouth, and scanner noise, colour, roots and bone were added.

---

*ANFAIA Summer Grants 2026 · July – August 2026*
