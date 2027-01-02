# AGENTS.md — Central Agent Registry

This document is the single source of truth for every agent in the **Agentic Smart Health** system. Every autonomous or semi-autonomous agent of the multi-agent system must be registered here with its role, available MCP tools and delegation rules.

Update this file whenever you add, modify or retire an agent. Design decisions affecting the agent architecture must also be recorded in `docs/architecture/`.

---

## Agent design principles

- **Single responsibility**: each agent has a bounded role and does not replicate another agent's logic.
- **Data contracts**: agents communicate exclusively through the schemas defined in `packages/core-schemas`.
- **Human-in-the-loop**: clinically sensitive decisions require explicit human supervision before they execute. This must be stated in the corresponding agent's delegation rules.
- **Traceability**: every agent must record what data it ingested, what transformation it applied and what output it produced.
- **Data sovereignty**: no agent may retain, forward or persist clinical data outside the authorised storage defined in the architecture.

---

## Agent registry

Summary generated from the code — the cards below are not: inputs, outputs and
tools are prose and are written by hand.

<!-- generado: agentes — no editar a mano -->
| Agent | Implemented in |
|---|---|
| `cbct-agent` | [`packages/ingestion-agents/src/ingestion_agents/cbct_agent.py`](packages/ingestion-agents/src/ingestion_agents/cbct_agent.py) |
| `composite-export-agent` | [`packages/export-agents/src/export_agents/compuesto.py`](packages/export-agents/src/export_agents/compuesto.py) |
| `composite-mesh-export-agent` | [`packages/export-agents/src/export_agents/malla_compuesta.py`](packages/export-agents/src/export_agents/malla_compuesta.py) |
| `export-agent` | [`packages/export-agents/src/export_agents/stl.py`](packages/export-agents/src/export_agents/stl.py) |
| `field-export-agent` | [`packages/export-agents/src/export_agents/field.py`](packages/export-agents/src/export_agents/field.py) |
| `geometric-fusion-agent` | [`packages/fusion-agents/src/fusion_agents/geometric.py`](packages/fusion-agents/src/fusion_agents/geometric.py) |
| `image-agent` | [`packages/ingestion-agents/src/ingestion_agents/image_agent.py`](packages/ingestion-agents/src/ingestion_agents/image_agent.py) |
| `mesh-agent` | [`packages/ingestion-agents/src/ingestion_agents/mesh_agent.py`](packages/ingestion-agents/src/ingestion_agents/mesh_agent.py) |
| `render-export-agent` | [`packages/export-agents/src/export_agents/render.py`](packages/export-agents/src/export_agents/render.py) |
| `report-agent` | [`packages/ingestion-agents/src/ingestion_agents/report_agent.py`](packages/ingestion-agents/src/ingestion_agents/report_agent.py) |
| `segmentation-agent` | [`packages/analysis-agents/src/analysis_agents/segmentation.py`](packages/analysis-agents/src/analysis_agents/segmentation.py) |
| `semantic-fusion-agent` | [`packages/fusion-agents/src/fusion_agents/semantic.py`](packages/fusion-agents/src/fusion_agents/semantic.py) |
| `uos-export-agent` | [`packages/uos/src/uos/agente.py`](packages/uos/src/uos/agente.py) |
| `viewer-export-agent` | [`packages/export-agents/src/export_agents/visor.py`](packages/export-agents/src/export_agents/visor.py) |
<!-- /generado: agentes -->


### `research-agent` — Research agent

| Field | Value |
|---|---|
| **Name** | `research-agent` |
| **Version** | `0.1.0` |
| **Location** | `apps/research-agent/` (`src/main.py` · `src/main_local.py`) |
| **Status** | `active` |
| **Pipeline phase** | Knowledge ingestion and synthesis (does not touch patient clinical data) |
| **Brain (LLM)** | Claude (`claude-opus-4-8` by default) via the Anthropic SDK's Tool Runner. Free local variant with Ollama (`main_local.py`, hand-written ReAct loop). |

**Role / Purpose**

> A conversational (CLI) agent that **discovers, ingests, indexes and synthesises**
> scientific literature on 3D Gaussian Splatting, the DICOM standard and clinical
> regulation. It retrieves papers from open academic sources, loads them into a
> local vector store (RAG) and produces structured Markdown reports (abstract +
> full explanation) in `docs_output/`. It operates in the **knowledge ingestion**
> phase: it feeds the project bibliographic context; it **does not process patient
> clinical data**.

**Tools it has access to** (native `@beta_tool` tool calling, **not** MCP)

| Tool | Backend | Permissions | Notes |
|---|---|---|---|
| `read_directory` | Filesystem (`data/research-agent/knowledge_base/`) | read | Lists the documents available in the corpus. |
| `read_file` | Filesystem (`knowledge_base/`) | read | Reads a full PDF/MD/TXT (truncated to 100k chars). Sandboxed against *path traversal*. |
| `ingest_corpus` | RAG — on-disk Qdrant + `fastembed` | write (index) | Chunks (1000 with 150 overlap), embeds and indexes the whole corpus. Idempotent. |
| `search_corpus` | RAG — Qdrant | read | Semantic search (cosine, `top_k=5`) across documents. |
| `search_references` | HTTP — Semantic Scholar → arXiv (fallback) | read (network) | Discovers external papers; no API key. |
| `download_reference` | HTTP + Filesystem (`knowledge_base/`) | write (file) | Downloads a PDF (http(s) only, validates `%PDF`, max 50 MB) and auto-indexes it. |
| `write_summary` | Filesystem (`docs_output/`) | write | Persists the final report; validates its structure (abstract + longer explanation). Forces `.md` and a base filename. |

> **Security boundaries:** reads confined to `knowledge_base/`, writes confined to
> `docs_output/`; `../` and escaping symlinks are blocked before touching disk. The
> default model goes through `ANTHROPIC_API_KEY` (`.env`); the Ollama variant sends
> no document off the machine.

**Expected inputs**

```
A natural-language query from the user (interactive CLI), e.g.:
  "Find recent literature on 3DGS in dental imaging and summarise it."
Starting corpus (optional): .pdf/.md/.txt files under
  data/research-agent/knowledge_base/
  The PDFs are NOT versioned (third-party licences): they are materialised with
  `uv run python scripts/fetch_knowledge_base.py` from manifest.yaml
```

**Generated outputs**

```
- Markdown report at apps/research-agent/docs_output/resumen_<topic>.md
  Structure: # Title · > Source · ## Abstract · ## Full explanation
             · ## Key points (optional)
- Side effect: Qdrant vector store persisted at
  data/research-agent/.qdrant_data/ (collection "papers")
- Conversational answers citing the source (document name)
```

**Delegation rules**

- Autonomous discovery flow: `search_references` → `download_reference`
  (auto-indexes) → `search_corpus`/`read_file` → `write_summary`.
- **Requires no human approval**: it operates on public literature and its own file
  sandbox; it accesses neither clinical data nor authorised patient storage.
- It cannot delegate to other agents in the system (there is no orchestrator
  integration yet); it is a self-contained, single-turn interactive agent.
- Failure policy: tools **never** raise to the caller — they return the error as
  text (`ERROR: …`) so the model can react or retry. Semantic Scholar falls back to
  arXiv automatically on any failure (including 429).
- Concurrency: on-disk Qdrant locks the directory to a single process; real
  concurrency would mean migrating to server-side Qdrant without changing the interface.

**Change history**

| Date | Version | Change |
|---|---|---|
| 2026-07-14 | 0.1.0 | Initial registration: local RAG (Qdrant + fastembed), filesystem tools, external discovery (Semantic Scholar/arXiv) and report generation. Claude and Ollama variants. |

---

### `ai-code-reviewer` — CI/CD guardian agent

| Field | Value |
|---|---|
| **Name** | `ai-code-reviewer` |
| **Type** | Dev-time guardian agent (not part of the production system) |
| **Location** | `.github/workflows/ai-code-review.yml` + `scripts/audit_pr.py` |
| **Status** | `active` |
| **Technology** | **Static review, no LLM**: Ruff + MyPy + a bespoke architecture auditor |

**Role / Purpose**

> Automatically audits every Pull Request before merge to guarantee code quality,
> typing and compliance with the monorepo's hexagonal architecture.
> It fires on `pull_request` events (`opened`, `synchronize`, `reopened`) and
> reviews **only the Python files the PR touches** (focused on the diff).

**Checks it runs**

| Check | Tool | Blocks the merge? | How it reports |
|---|---|---|---|
| **Style / lint** | `ruff check` | **Yes** | GitHub's native inline annotations |
| **Types** | `mypy` (only `*/src/`) | **Yes** | Inline annotations (`::error`/`::warning`) |
| **Architecture** | `scripts/audit_pr.py` | **Yes** | Review comment on the affected line + summary |

> **`ruff format` is not checked**, and that is a decision, not an oversight. This
> repository's formatting is deliberate — tuples grouped by meaning, comments aligned with
> the data they explain — and `ruff format` undoes it: 46 of 87 files would change, and
> `_PROPIEDADES` would go from three grouped lines (position · scale · rotation) to eleven
> loose ones. A permanently red check nobody can fix teaches people to ignore checks.
> Whatever is mechanisable about formatting — line length, import order — is already
> covered by `ruff check`.

> **MyPy only looks at `src/`**, which is the code that runs in production and is clean
> today. What stays out, measured before deciding: `scripts/` (17 errors; exploratory,
> loads modules through `importlib` and lives on untyped arrays), the tests (49; almost
> all of them a `TwinSnapshot | None` the test itself already asserts is not None, and
> whose gate is pytest), and `packages/3dgs-engine/`, whose hyphen is not a valid Python
> identifier and makes MyPy abort before looking at anything. Adding any of the three
> would leave the gate red from day one, which is the fastest way for a gate to end up
> disabled.

**Architecture rules audited** (rule → the violation it detects)

1. **Strict Pydantic v2 in `packages/core-schemas`**: forbids the `pydantic.v1` shim,
   v1 decorators and styles (`@validator`, `@root_validator`, `class Config`) and
   `BaseSettings` (moved to `pydantic-settings`).
2. **No cross dependencies inside `apps/`**: a component under `apps/` cannot import
   another app's package. Shared code must live in `packages/`
   (e.g. `core-schemas`) and communicate through its data contracts.

**Permissions (GitHub Actions token)**

| Permission | Level | Reason |
|---|---|---|
| `contents` | `read` | Check out the PR's code |
| `pull-requests` | `write` | Publish inline comments and the review summary |
| `checks` | `write` | Mark the check as failed when there are architecture violations |

> The agent has **no** write permission over the code (`contents: read`): it cannot
> apply changes or merge; it only comments and passes/blocks the check. It uses the
> workflow's ephemeral `GITHUB_TOKEN`, with no external secrets and no access to
> clinical data.

**Failure policy**

- Architecture violation → the check fails (`core.setFailed`) and blocks the merge.
- Ruff/MyPy errors → the step fails and blocks the merge, besides annotating the line.
- **Every gate gives its verdict even when another one closes**: later steps carry
  `!cancelled()`, so a style error does not leave the PR unseen by the data guardian.
  The job fails all the same; what is not lost is the full diagnosis.
- The summary publishes each gate's **real** result (`clean` / `blocks` / `not
  applicable`), not an "executed" that said the same thing with a clean linter and with
  twenty errors.
- Any unparseable file is skipped by the auditor (Ruff/MyPy catch those).

**Pinned versions.** `ruff` and `mypy` are pinned with `==` in `pyproject.toml`, not
`>=`. A linter that updates itself premieres new rules on code nobody has touched and
turns CI red because of a `uv sync` on a branch that changed nothing — which happened
with `ruff>=0.9`, ending up installing 0.15. Bumping a version is a deliberate commit
that fixes whatever the new version finds.

**Change history**

| Date | Version | Change |
|---|---|---|
| 2026-07-14 | 0.1.0 | Initial registration of the CI guardian agent |
| 2026-08-17 | 0.1.0 | Ruff and MyPy go from informative to a **merge gate**; versions pinned; `ruff format` withdrawn; `scripts/` out of MyPy; later gates no longer skipped when one fails. Debt paid off to be able to close them: 27 Ruff errors and 9 MyPy errors. |

---

### `data-guardian` — Data and licence guardian

| Field | Value |
|---|---|
| **Name** | `data-guardian` |
| **Version** | `0.3.0` |
| **Location** | [`scripts/data_guard.py`](scripts/data_guard.py) |
| **Status** | `active` |
| **Trigger** | `pre-commit` hook (**blocks**) · `ai-code-review.yml` · `literature-watch.yml` |
| **Technology** | Typed code, **no LLM** |

**Role / Purpose**

> Stops third-party, incompatibly licensed or clinical data from entering git history.
> It is the only guardian that **halts the commit**, and the asymmetry is deliberate: a
> file already in history cannot be removed without rewriting it. That happened
> (issue 45: 156 MiB of PDF, `filter-repo` and a `force-push`). Here it is cheaper than
> anywhere else.

**What it checks** (every one born from a real failure)

| Check | What it catches |
|---|---|
| `extensiones` | `.pdf`, meshes (`.ply/.stl/.obj/.glb/.gltf`), volumes (`.dcm/.nii/.nrrd`…), ML weights |
| `tamano` | any versioned file above 5 MiB |
| `ignore` | asks `git check-ignore` about **probe paths**: it verifies behaviour, not the text of `.gitignore`, so it survives someone reordering them and detects that they were deleted |
| `manifiesto` | that the entries in `manifest.yaml` are complete and parse |
| `incrustados` | base64 inside a versioned `.html`, `.htm`, `.svg` or `.ipynb` that is not an image or a font: a mesh, volume, container or raw float array embedded in a viewer. And, in any text file, 200 points or more written as numbers one after another |
| `procedencia` | a versioned notebook with embedded images must cite its dataset card |
| `fichas` | that every dataset used has one |

> The identifiers are not decorative: they come from the script's `COMPROBACIONES`
> registry, and the `docs-guardian` compares this table against it. Adding a check and
> not documenting it here — or removing one and leaving it announced — fails in CI.

**Delegation rules**

- **It blocks, it does not warn**: it exits non-zero and the commit does not happen. To
  skip it you have to type `--no-verify` by hand, which leaves a trace of intent.
- It does not adjudicate doubtful licences: it vetoes by extension and size, which are
  mechanical criteria. Judging whether a licence permits redistribution is human work.

> **Blind spot closed for base64 (2026-10-10).** It vetoed `.stl`, `.ply` and `.obj`, but an
> `.html` with that same geometry embedded as base64 walked past: the only barrier was the
> size limit, which is not the criterion. It was found on 2026-08-09 while building a viewer
> with real patient geometry; raising the limit to 5 MiB on 2026-08-18 widened it.
> `incrustados` now lets a base64 block of 4096 characters or more through only if it starts
> with a PNG, JPEG, GIF, WebP or WOFF signature, and names what anything else looks like.
>
> **And for plain text (2027-01-02).** The same mesh can be written as numbers: a JSON array of
> vertices, an OBJ pasted into a page. It has no signature, so they are counted: 600 numbers in a row,
> half of them or more with decimals, and hardly anything between one and the next. Nothing versioned
> had more than 200. In a table of results the name of each figure comes in between, so it passes.
>
> ⚠️ **Still uncovered:** a mesh whose numbers carry no decimals, one split into pieces shorter than
> that, or one encoded in some other way.

**Change history**

| Date | Version | Change |
|---|---|---|
| 2026-08-05 | 0.1.0 | Initial registration: six checks, probe paths for the ignore rules, wired into the hook and both workflows. |
| 2026-08-11 | 0.1.1 | No behavioural change: the checks are now declared in a registry with stable identifiers, and this card reproduces it. |
| 2026-10-10 | 0.2.0 | `incrustados`: base64 payloads that are not images or fonts are vetoed in tracked HTML, SVG and notebooks. Closes the blind spot recorded on 2026-08-09 for the base64 case. |
| 2027-01-02 | 0.3.0 | `incrustados` also counts numbers: a mesh written as plain text, in any versioned file, is vetoed like a `.stl`. It was the blind spot this card still declared. |

---

### `docs-guardian` — Documentation ↔ code coherence guardian

| Field | Value |
|---|---|
| **Name** | `docs-guardian` |
| **Version** | `0.12.0` |
| **Location** | [`scripts/docs_sync.py`](scripts/docs_sync.py) |
| **Status** | `active` |
| **Trigger** | `pre-commit` hook (**does not block**) · `ai-code-review.yml` · `literature-watch.yml` |
| **Technology** | Typed code + `ast`, **no LLM** |

**Role / Purpose**

> Documentation drifts silently: nobody gets a red error for writing a number that
> stopped being true. This agent turns that into a visible failure.
> Real cases from this repository: a test count that said 166 when it was 265, a
> `.env.example` with five variables nobody read, and the README tree announcing a
> notebook that had already been deleted.

**It checks, it does not write** — that is its design rule and its boundary

> It only **generates** what is a mechanical copy of a source of truth (the tables
> between `<!-- generado: … -->` markers). Everything else it **verifies**. An agent
> that "fixed" the documentation on its own would make the document adapt to the code
> **even when it is the code that is wrong**: the 166 would have become 265 without
> anyone finding out it had been lying for months.

| Check | What it catches |
|---|---|
| `env` | variables read by the code ↔ `.env.example` ↔ README |
| `rutas` | files cited in the documentation ↔ versioned files |
| `agentes` | the classes' `name` attribute ↔ the `AGENTS.md` registry |
| `versiones` | the class's `version` attribute ↔ the **Version** row of its card |
| `guardianes` | scripts run by the workflows or the hooks ↔ a card in `AGENTS.md` |
| `comprobaciones` | each guardian's `COMPROBACIONES` registry ↔ the table on its card (this one) |
| `constantes` | a number or string written in the prose ↔ the value of the constant it comes from |
| `inventario` and `arbol` | that what exists is cited, not merely that what is cited exists |
| `vacios` | a component with a README card ↔ that it has code, or that the card declares it a placeholder |
| `bloques` | that the generated tables match the code |
| `campos` | that the specification's field tables match the Pydantic types, and the tables of the dental record its CSV files |
| `version_uos` | `UOS_VERSION` ↔ the places that copy it: the package's `pyproject`, both published schemas' `title` and `$id` — the `$id` against the tag name `esquema.py` declares in `TAG`, pre-release suffix included — the report schema's `const`, the fixture bank's index, the specification's `\uosver`, and the README's animation, of which it reads only the version. And that the cover says *Draft* exactly while the tag carries `-draft`, with that tag in the address the specification prints |
| `tag_esquema` | that the git tag a schema's `$id` is pinned to publishes **that** schema — existing is not enough: the tag resolved to a copy that rejected our own output. A schema whose `$id` names no tag is checked against the one tag the others name |

> **Why the guardians are not versioned.** Giving them a `__version__` and comparing it,
> as is done with the `*Agent` classes, was considered. It was not done, for three
> reasons. An agent's `version` **is used**: it travels in `qualified` inside
> `provenance`, so a saved fusion says which formula computed it. In a script nobody
> would read it, and the check would end up comparing two constants nobody has any
> reason to touch: permanently green, worse than not checking. It would also force every
> guardian to have its own card with a version row, when `audit_pr.py` lives —
> correctly — inside the `ai-code-reviewer`'s. And SemVer with nobody importing the
> module means nothing. What does change, and what matters to a reader, is **what it
> checks**, and that is what gets compared.

**Delegation rules**

- **It does not block the commit.** A hook that stops you working over a documentation
  problem ends up uninstalled; if it fails, it warns, and CI says so on the PR.
- **Source of truth = `git ls-files`**, not the disk: otherwise an ignored file that
  exists locally would make something pass on your machine that fails in CI.

**How a number is tied to its constant.** `constantes` does not guess: it needs a
marker, in an HTML comment invisible when rendered.

```markdown
...four orders of magnitude below the budget of **0.1 mm** <!--const:REVERSIBILITY_BUDGET_MM-->
```

From then on, if someone changes `REVERSIBILITY_BUDGET_MM` in the code and does not touch
this sentence, CI says so with the file and the line. There are 13 marked numbers today.

> **Why a marker rather than searching the text for the constant's name.** Because the
> dangerous prose **does not name it**: it says "ε = 0.5 mm" or just "< 0.1 mm". Of the
> 25 places in the repository where a number comes from the code, only 3 cited the
> constant — a name-based check would have watched 12% while giving the impression of
> covering everything. The marker inverts the burden: whoever writes the number declares
> where it comes from, once, and CI watches it forever.

> ⚠️ **What is still uncovered.** A prose claim **with no number** that becomes false.
> The fusion card said "the coarse stage is still pending" long after it stopped being
> so, and no constant backs that up. The other half of that same case — "ε = 0.5 mm" —
> has been covered since 0.4.0.

**Change history**

| Date | Version | Change |
|---|---|---|
| 2026-08-04 | 0.1.0 | Initial registration: env, paths, agents, inventory, tree and generated blocks. |
| 2026-08-10 | 0.2.0 | **Version** check (the card declares what the class declares) and **guardian** check (a script that runs by itself needs a card) — this one. |
| 2026-08-11 | 0.3.0 | **Check-of-checks**: each guardian's `COMPROBACIONES` registry against the table on its card. |
| 2026-08-17 | 0.4.0 | **Constants** check: numbers cited in the documentation against the real value in the code, tied together with a `<!--const:NAME-->` marker. It was the extension this very card declared pending. |
| 2026-08-18 | 0.5.0 | `constantes` accepts **strings**, not only numbers. `SCHEMA_VERSION` asked for it: the README announced schema `1.2.0` while the contract was already at `1.3.0`, and the check stayed green because "1.2.0" is not a number. |
| 2026-08-24 | 0.6.0 | `versiones` finds the card by its **subject** rather than by any mention. The `export-agent` card names `render-export-agent` in its channel table and comes earlier, so the check was validating against the neighbour's version: invisible as long as everyone declared `0.1.0`. Along the way, the **Version** field of this card, which had stayed at `0.3.0` with the history already at `0.5.0`. |
| 2026-09-24 | 0.7.0 | **`versiones` was dead and nobody knew.** It looked for the row labelled `**Versión**` and `AGENTS.md` had been translated: every one of the 14 agents returned no card, nothing was compared, and the check printed *no drift* on every run. A permanently green gate is worse than no gate, and this one had let two cards swap their versions — `uos-export-agent` declaring `0.6.0` against a class at `0.14.0`. Now both spellings are accepted. Plus two checks born from the same root cause: `version_uos`, which ties the seven copies of the format version to the contract, and `tag_esquema`, which checks that the tag a schema's `$id` names publishes **that** schema. Existing is not enough, and that is what it caught: `uos-spec-v0.3` resolves fine and serves a validation-report schema requiring `const: "0.2"`, so an outside implementer fetching the published identifier gets the artifact that rejects our own reports. |
| 2026-10-10 | 0.8.0 | `tag_esquema` also checks schemas whose `$id` names no tag. `uos-fidelity-provenance-1.0.schema.json` has the URI `uos-fidelity-provenance/1.0`, so the check skipped it and nothing verified that the published copy was this one. When every other schema names the same tag, that tag is the one that publishes it; when they name several, it is left unchecked rather than guessed. |
| 2026-12-28 | 0.9.0 | `campos` also covers the dental record: the specification's tables of fields, rules and licence notices are generated from the CSV files in `packages/uos/src/uos/ficha/`, so a row added there and not in the document fails in CI. |
| 2026-12-31 | 0.10.0 | `version_uos` also reads the README's animation. It is generated, but nobody had run its script since September: it still showed `v0.2` with the format at 0.4, and the script had `v0.3` typed by hand, so running it would not have fixed it. It now shows the version of the container it opens. |
| 2027-01-01 | 0.11.0 | `campos` names what a list holds: `locators` said `string` and is a list of `Locator`, which now has its table. And each closed list shows its values, which were only in the schema. |
| 2027-01-02 | 0.12.0 | `version_uos` also checks that the specification's cover and the schema's tag agree. Publishing a version changes the cover, the suffix and the address printed in §1.5, and doing only one of them went unnoticed. |

---

### `literature-watcher` — Scientific literature watcher

| Field | Value |
|---|---|
| **Name** | `literature-watcher` |
| **Version** | `0.2.0` |
| **Location** | [`scripts/watch_literature.py`](scripts/watch_literature.py) + [`.github/workflows/literature-watch.yml`](.github/workflows/literature-watch.yml) |
| **Status** | `active` |
| **Trigger** | `cron` Mondays 06:00 UTC · `workflow_dispatch` |
| **Technology** | Typed code against arXiv's API and OAI-PMH, **no LLM** |

**Role / Purpose**

> The `research-agent` already knows how to search literature, but it is a REPL: it only
> discovers while somebody is sitting in front of it. This agent does the repetitive
> part — look at what came out, discard what is already inventoried, and find out under
> which licence it was published — and leaves the judgement *(is it relevant?)* where it
> belongs: with a person reviewing a PR.

**What it does, and its boundaries**

- **Seven queries** with a per-query topical gate: four dental (3DGS, CBCT +
  segmentation, intraoral scanner, digital twin) and three on standards (DICOM,
  FHIR/HL7, interoperability) — the latter filtered **by title only**, because including
  the abstract let false positives through.
- **A quota per round**, not "the N newest": the standards queries produce far more
  volume, and sorting by date left PRs without a single dental paper.
- **No PDF touches the disk or the repository.** It is downloaded into memory to compute
  `sha256` and size, then released. Downloading is not redistributing.
- **The licence is verified at the source** (OAI-PMH, `verb=GetRecord`), not assumed. A
  licence guessed from the title is worse than none, because it looks like data.

**Delegation rules**

- **It does not merge.** Its output is a branch and a PR; the decision is human, and that
  PR goes through the same guardians as any other.
- **"There is nothing" and "nobody answered" are different outcomes**, with different
  exit codes (`0` and `2`). A watcher that exists so nobody has to remember to look
  cannot report being broken by staying quiet.
- It retries only what is transient (429, 5xx, network drops): a 400 from a malformed
  query does not heal by waiting, and giving it three passes only delays the diagnosis.
- If the organisation forbids Actions from opening PRs, it **does not fail**: it leaves
  the branch pushed and the PR body in the run summary, ready to paste.

**Change history**

| Date | Version | Change |
|---|---|---|
| 2026-08-05 | 0.1.0 | Initial registration: queries with a topical gate, licence verification at the source, per-round quota and PR opening. |
| 2026-08-10 | 0.2.0 | First real cron firing. Retries with growing backoff, a distinction between "no news" and "no query answered", declaration of partial failures in the PR, and tolerance for the organisation blocking the automatic PR. |

---

### Ingestion agents — `mesh-agent` · `cbct-agent` · `report-agent`

| Field | Value |
|---|---|
| **Location** | `packages/ingestion-agents/` (`mesh_agent.py` · `cbct_agent.py` · `report_agent.py`) |
| **Version** | `mesh-agent` **0.2.0** · `cbct-agent` **0.4.0** · `report-agent` **0.4.0** · `image-agent` **0.1.0** |
| **Status** | `active` |
| **Pipeline phase** | 1 · Ingestion (the raw → contract boundary) |
| **Common contract** | `IngestionOutput` + `BaseIngestionAgent` in `ingestion_agents/base.py` |
| **Orchestrator** | `apps/agent-orchestrator` (`IngestionPipeline`) |

> **Why they live in `packages/` and not in `apps/<modality>-agent/`:** the
> orchestrator (an `app`) has to import them, and the `ai-code-reviewer` forbids
> cross dependencies between `apps/`. The monorepo rule forces shared code into
> `packages/` — it is the "or `packages/` if several share it" branch of the
> `add-ingestion-agent` skill.

**Role / Purpose**

> They translate **one** raw clinical file into a fragment of the `core-schemas`
> contract, declaring its `Provenance`. The rule: **1 modality = 1 support = 1
> agent**. They are the **only** components that touch raw files: from the
> `TwinSnapshot` onwards nobody goes back to the original.

| Agent | Input | `Modality` | `Support` | Produces | Brain |
|---|---|---|---|---|---|
| `mesh-agent` | intraoral OBJ / STL / PLY | `mesh` | surface | `surface_ref` (float64 positions + faces + normals + colour) | deterministic |
| `cbct-agent` | DICOM series directory | `cbct` | volumetric | `gaussian_field_ref` (seed σ field) | deterministic |
| `report-agent` | PDF / TXT / MD | `report` | regional | `list[RegionalObservation]` (pH, root anatomy and findings per FDI) + `list[Medida]` | deterministic (`rules`) · optional model on this machine (`local`) · optional Claude (`llm`), **same fields** |
| `image-agent` (PoC) | JPG / PNG / HEIC photo | `image` | surface | `artifact_ref` (RGB pixels, **no EXIF**) | deterministic |

**Tools and permissions** (typed code, **no** MCP and no tool calling)

| Resource | Permissions | Notes |
|---|---|---|
| The modality's raw file | read | The system's only read of raw data. |
| `ArtifactStore` (`data/interim/artifacts/`) | write | Heavy blobs by SHA-256 content hash; never embedded in Pydantic. |
| Quarantine directory | write | Only the path and the failure traceback; **never** clinical content. |
| Local model server (Ollama) | loopback only (only `report-agent` with `backend="local"`, **off by default**) | If `OLLAMA_HOST` points at another machine, the agent fails before sending anything. |
| Anthropic API | network (only `report-agent` with `backend="llm"`, **off by default**) | Requires `ANTHROPIC_API_KEY`; without it the agent fails by declaring, it does not raise. The report leaves the machine. |

**Generated outputs**

```
IngestionOutput
  ├─ ingestion : ModalityIngestion (ok/missing/failed) — ALWAYS present
  ├─ provenance: Provenance (source_file, modality, agent, confidence)
  ├─ artifact_ref / n_primitives   (mesh, cbct)
  ├─ regional  : list[RegionalObservation]  (report)
  └─ latency_s, quarantine_ref
```

**Delegation rules**

- They do not delegate to each other and decide nothing: they produce contract
  fragments. The `agent-orchestrator` fires them **in parallel** (the three
  modalities are independent) and assembles the `TwinSnapshot`.
- **Fail-loud, never fail-fast**: a corrupt file returns `status=FAILED` +
  `detail`; it never propagates the exception. One modality failing cannot take the
  other two down with it.
- **Human-in-the-loop**: the agent does **not** decide what gets persisted. It emits
  `Provenance.confidence` and the orchestrator applies the threshold
  (`DEFAULT_HITL_THRESHOLD = 0.7`); below it, the snapshot needs human review before
  being persisted.
- **Data sovereignty**: the `cbct-agent` pseudonymises the DICOM `PatientID`
  (HMAC-SHA256 with a salt from `ASH_PSEUDONYM_SALT`); no direct identifier reaches
  the contract. That pseudonym is the case's, unless whoever runs it gives the patient's
  identifier; there is no default, because a default is one patient shared by every case.

**Report provenance (2026-10-02):** each extracted value names its source by SHA-256. Renaming preserves its identity; changed bytes do not. OCR-derived regional values and global measurements remain model outputs requiring human review. Native-text extraction remains transcription. Human approval preserves inferred origin.

**CBCT identity (2026-10-07):** ingestion checks study, series and frame identifiers before decoding pixels and rejects mixed acquisitions. It does not select a series automatically or rewrite source identifiers. Rescaled intensity and header spacing do not establish independent calibration. The complete-case runner passes its ingested CBCT directory to the UOS writer for external source hashes.

ZIP preparation preserves same-named instances in separate series directories. The runner accepts an explicit `--cbct` directory and records a random seed. Since 2026-12-31 it also takes `--escaneo`, the scan to use: without it, the first by name is used and, when another one could be the case's, the review gate says nobody chose. The scanner program's closed model (`…DigitalModelUnsectioned_18-28`) is no longer skipped: it is made from a scan, not from the CBCT. Since 2026-10-10 it also writes `run-record.json` with argv, git HEAD, a dirty-tree diff hash, software versions and agent versions; a dirty tree is declared, not blocked, and run comparison requires the same recorded code revision; irregular source slices are not interpolated. Since 2026-11-10 the volumetric model runs on the longest run of contiguous slices (`cbct_agent.tramo_regular`) when the series has gaps, provided that run covers the registered crowns ±25 mm; otherwise segmentation is skipped. Both the crop and a skip reach the review gate. A read-only inventory (`uos.inventario`, `scripts/inventario_series_cbct.py`, 2026-10-10) describes series for clinic review without identifiers: UIDs as `sha256[:12]`, identifying tags by name only and checked in every header, dates cut to the month, vendor free text only when no identifying tag is populated, no pixels. It refuses to write when identifying tags are present unless explicitly allowed. Ingestion preserves axial DICOM XY origins and uses median slice separation for nominal sampling; unsupported non-axial orientations fail explicitly. Since 2027-01-02 so does a series in which some slice does not give its `ImagePositionPatient`, or none gives its `PixelSpacing`: 1 mm was taken instead, and everything came out deformed.

**CBCT check (2026-12-31):** `scripts/control_cbct.py` looks at a series before anyone works with it, and `caso_completo.py` runs it first and stops if the series cannot be used; `--seguir-igual` goes on, and the gate says so. If the series cannot be loaded, or there is none, the case then comes out without a CBCT. It says what is wrong and which parts of the pipeline it breaks, what the field covers and which regions, from a published guideline, a person still has to read. It is not an agent: no model, no writes to the series, and it reads with the `cbct-agent`'s own rules. It describes the file. Only a person marks a region, by role and never by name, there is no field for a finding, and a mark holds only for the images it was made on. It says which teeth fit in the field only if a person checked that the scan fits (`--encaja si`, written to `verified_by`) or a landmark error says so: the residual the registration stores stays under 1 mm even 33 mm off. In a `.uos` it leaves two extensions no reader has to understand: `uos_volume_check` (layer 2) and `uos_volume_reading` (layer 1). Tooth coverage stays out of the container because it depends on model labels. Pre-registered in `65924cc` and run once from it: all 735 seeded faults found and no false consequence; the criterion on extra warnings fails, because 2 of 10 good public series get a true note about three blank edge slices. An independent review then found faults that test could not see: every slice at one height passed as good, and apices inside a gap as visible. Once fixed, the synthetic half was measured again, pre-registered and run once from `ca3c3ba`: 0 of 462 faults missed, no false verdict, and no false claim about 2,513 apices. The public half was not measured again ([research note](docs/research/control-cbct.md)).

**Per-modality rules**

- 🔒 `mesh-agent` — **reversibility guardrail**: it preserves the source surface
  losslessly (`float64` positions + full topology), not a resampled cloud. Round trip
  with **zero** error (test `test_round_trip_de_superficie_sin_perdida`). It accepts
  **OBJ** (per-vertex colour, Teeth3DS+), **PLY** (text or binary, with or without colour)
  and **STL** (always bare → `color=None`, Bite2Text); one same colour on every vertex, like
  the grey of the Teeth3DS+ OBJ, is an exporter *placeholder* and is likewise treated as
  **absence** of colour.
- ⚠️ `mesh-agent` — **what the header of a PLY says is not believed.** The file comes from somebody
  else. A count that does not fit in the file, a face with a vertex that does not exist, a file cut
  short or a cloud of points is `FAILED`, with the reason and without reserving memory for it.
  Repeated vertices are joined and come out in the order of an STL: the same scan is the same mesh in
  both formats, so the FDI codes made with one are good for the other.
- `cbct-agent` — it **wraps** the RGS-style reconstruction, it does not reimplement its
  residual algorithm. It produces the isotropic seed (normalised σ, identity
  quaternion) that an optimiser would refine. Its dental crop leaves 20 mm <!--const:MARGEN_RAIZ_MM-->
  above and below the enamel, 12 mm <!--const:MARGEN_ATRAS_MM--> in front and behind and
  8 mm <!--const:MARGEN_LATERAL_MM--> to the sides: with 12 above and below it cut the tip of the canine
  roots.
- ⚠️ `cbct-agent` — **the crop does not follow metal from outside the mouth.** It goes to the largest dense mass, and a
  lead collar can be larger than the teeth. A mass does not count if at least a tenth of it is brighter than any enamel
  and it comes in through the bottom or the top of the volume. Brightness alone is not enough: in one real case, with
  many metal crowns, almost half of the mouth is that bright. When nothing is left, when two masses are of a similar
  size or when the largest is smaller than a dentition, it does not choose: the whole volume goes in, and if that leaves
  the teeth with less detail the gate says so, and why.
- `report-agent` — it validates every value against the **minimal clinical ontology**
  (`ingestion_agents/ontology.py`) before writing it into the contract.
- ⚠️ `report-agent` — **a value enters only if two readings agree.** The simple one is one pattern
  per row and knows two forms: "Diente 16 Diente, 3 raíces, Signos de caries", and a line with a pH
  and its tooth. The strict one also asks that what surrounds the value is understood, because inside
  a sentence it can mean something else ("lesión en dos raíces", "sin caries", the pH of the saliva).
  The strict one can only take away: each form it was allowed to add ("Diente 16, caries",
  "Raíces: 3") let a false value into some credible report. This is the default backend too.
- ⚠️ `report-agent` — **the strict reading works the other way round, because the words that change a
  value never run out**: what surrounds it has to be made of words that are known to change nothing.
  That means everything between the tooth and the value, what follows it up to the comma, the next
  cell after a finding, and the whole heading above it. One word outside the list and a person sees
  the sentence instead. After a number the next cell is only searched for words that void it. A
  heading in doubt lasts until one that starts another section ("Exploración"): a quadrant, a table
  header or a page number does not end a treatment plan, and only "actual" ends an earlier visit. A
  finding that another sentence denies, or that a later column calls pending or resolved, does not
  enter either.
- ⚠️ `report-agent` — **a report's date is the one it gives as its own, or none**
  (`ingestion_agents/fecha_informe.py`). It reads `2024-03-11`, `11/03/2024`, `11-03-2024`,
  `11.03.2024`, `11-mar-2024`, "11 de marzo de 2024" and "11 mar 2024", day first, the month also in
  Galician, Catalan or Portuguese, and takes the labelled one. Without a label, the one in "En Vigo, a
  11 de marzo de 2024", in the title or under it, if no other contradicts it. The study's date wins over
  the report's: that is the day the data are from. It looks at what surrounds the date to leave out the
  birth date, an expiry, a treatment or another visit, and a word it does not know counts against. A
  CBCT's date is never the date of a pH.
- ⚠️ `report-agent` — **when it does not know a report's date, it does not guess.** Two that differ, one
  that does not exist, its own written in a way it cannot read ("Fecha: 11 03 2024"), or `03/04/2025` in
  an English report or in one that writes the month first elsewhere. Teeth from two days ("Evolución
  25/03/2024", and more teeth). Or another date more than a month later, because the labelled one may
  belong to a study it cites: "Fecha de la revisión: 11/03/2024" and further down "Fecha del estudio:
  05/06/2021". Only the day it was printed, or one still to come, "Próxima cita", may be later. After a
  CBCT's date, any other later one is enough: "Emitido: 14/03/2024" may be the report's. The
  values then go without a date (`timestamp` is `None`, and `observed` is `null` in the container) and
  the gate says which report it is. The file's date is not used: it is often the day somebody copied it.
  It asks more than a person would: a report that says "Volver el 15/05/2024", or with the day of a
  reprint at its foot, may be left without a date. And it can still get one wrong: a report with no date
  of its own whose first lines say "Fecha" about something else.
- ⚠️ `report-agent` — **with `backend="local"` a report in prose is read by a model on this
  machine, and the code keeps the parts a model gets wrong.** The code finds which teeth each
  sentence names, and the model fills one box per tooth from a closed list: it cannot mention a tooth
  the report does not name, nor skip one it does, and the sentence behind each value comes from the
  code. It is asked the same thing in three ways: a value enters if two agree, and what only one sees
  goes to a person. What the model understands from a sentence is inferred, at 0.6, and goes to the
  gate. It is a transcription only if the patterns read it too, with their two readings
  ("Diente 16 Signos de caries"). What only the patterns read, what the report merely suspects and answers
  that contradict themselves are declared and do not enter. The sentence is shown and never stored.
  A server on another machine and a model that Ollama runs in its cloud are refused before sending
  anything, and the system proxy is not used. `scripts/denticion.py` does not write the tooth list
  until a person decides about what a model read, a tooth that may be missing, one that a report calls
  absent while another says something of it that did not enter, or a report that could not be read.
  [Measured twice](docs/research/informes-en-prosa-local.md) on translated real reports, each time with
  texts nobody had used and the same seven criteria, fixed beforehand. 0.3.0 failed two. 0.4.0 fixed
  those and **fails one: in CBCT reports 92.9 % of what it reads is right, and 95 was required**. Most of
  it is one abbreviation, "e.d." (*elemento dentale*, a tooth): when the report says those teeth are
  there, it calls them missing. So `rules` stays the default and `--informes-en-prosa` an option.

**Change history**

| Date | Version | Change |
|---|---|---|
| 2027-01-02 | cbct-agent 0.4.0 | **It refuses a series that does not say where its slices are, or how big a pixel is.** The missing number was taken as 1 mm: with a slice every 0.6 mm, a field 11 mm high came out at 19. The pixel size may come from any slice; the position has to be in all of them. The CBCT check and the UOS writer use the same rule. Without a CBCT nothing came out of the case, and the scan, the photographs and the reports were fine: now `caso_completo.py --seguir-igual` writes it without one, and the gate says so. Contract 1.10.0 → 1.11.0: `TwinSnapshot.gaussian_field_ref` may be `None`, and has to be written. None of the 68 real series at hand is refused, and all of them are read as before. |
| 2027-01-02 | report-agent 0.4.0 | **Second test of reading prose: six of seven criteria, so it stays an option.** Run once from `3aeb179`, on 160 orthodontic and 136 CBCT reports translated from Italian, 60 trick sentences and 20 tables that nobody had used. The two that failed before now pass: tables are read whole and without errors, and trick sentences are 93.3 % right and 91.5 % read. What fails is the precision in CBCT reports, 92.9 % against the 95 required: 24 of its 36 false values, in three reports, are teeth named as "e.d." (*elemento dentale*) that the report says are there and it calls missing. That abbreviation was in 2 of the 168 CBCT reports used to design it and is in 37 of the 136 new ones. The reader has not been touched after seeing it ([note](docs/research/informes-en-prosa-local.md#11-qué-ha-salido-en-la-segunda-prueba)). |
| 2027-01-02 | cbct-agent 0.3.0 | **The dental crop no longer goes to a lead collar.** Of 112 people in a public dataset at least eleven wear one, and in one of them it was larger than the teeth, so the crop kept the neck and both scans were refused. Metal that comes in through the bottom or the top of the volume no longer counts. If it is not clear which mass is the dentition it does not crop, and the gate says so when the teeth lose detail; before, it kept quiet. `IngestionOutput` gains `hitl_reasons`, as in the other families. No contract change. |
| 2027-01-02 | mesh-agent 0.2.0 | **It opens scans in PLY**, text or binary in both byte orders, with their colour. A patient in the public dataset brings them that way and the program did not open them. Converted to STL by hand they gave the same mesh and the same tooth numbers, vertex by vertex. `caso_completo.py` also finds them, `segmentar_fdi.py` says why when it cannot read one, and the `.uos` declares the original as `model/ply`. When a folder has the same scan in both formats, the STL is used, as before. A single colour on the whole mesh is no longer taken for colour, whatever it is. No contract change. |
| 2027-01-01 | report-agent 0.4.0 | **What failed in reading prose is fixed, and its second test is ready to run.** With `local`, the model gets one box per tooth instead of one per list, the whole report when it does not fit in one question, and definitions that say what each finding is. It is asked in three ways and a value enters if two agree; what only one sees goes to a person with its sentence. The code also joined two rows of a table when the empty ones had a dash, took row number 11 for tooth 11, and lost what came under a heading such as "Pieza 16". On the texts already used, trick sentences go from 88 to 97 % right and from 87 to 100 % read, and CBCT reports from 95 to 98 % read. That proves nothing, because it was designed with them. The new texts were written, translated and annotated by others who knew nothing of this, whoever changed the reader has not read them, and the seven criteria are the same ([note](docs/research/informes-en-prosa-local.md#10-la-segunda-prueba)). It takes about three times longer. The rules read the same values; three of 904 texts get a few more warnings, of the teeth between two joined by a hyphen ("45-48"). No contract change. |
| 2027-01-01 | report-agent 0.3.1 | An ordinary line between the title and "Fecha:" no longer hides the date: how the image was taken ("Técnica: CBCT con vóxel de 0,2 mm"), what the paper is ("Hoja 1 de 2"), who it is for ("Para la Dra. …") or what it shows ("Arcada superior"). Of 150 lines written to try it, 120 lost the date and now 39 do. Lines that may be a treatment or another day's ("Técnica: colgajo", "Modelo: BLX") still lose it, and the gate says so. No contract change. |
| 2026-12-31 | report-agent 0.3.1 | **The report's own date, or none.** It only understood the first `2024-03-11` in the text. A report that says "Fecha: 11/03/2024" got the date of its file, nobody was told, and the patient's history came out in the wrong order. Now it reads the usual Spanish formats and picks the report's own date among the others. When it does not know, the values go without a date and the gate says so; the file's is no longer used. Contract 1.8.0 → 1.9.0: `RegionalObservation.timestamp` may be `None`, and has to be written. Nothing else moves: on the 24,693 texts used so far to test this agent, invented or public, no value, discard or confidence changes. Those with a date go from 55 to 465; the four that lose it carry two different ones. An independent review then wrote 442 reports to break it, and it took a wrong date in 143, mostly that of a CBCT or another study the report cites. With its corrections and the ones they led to, 19. The 122 whole documents it had been tried on before: 111 right and 11 without a date that a person would see. On the three real reports there are, from none to two: the third is a scanned form with no legible date. What it costs: a report that says "Volver el 15/05/2024", or with the day of a reprint at its foot, may be left without a date. |
| 2026-12-31 | cbct-agent 0.2.0 | The dental crop leaves 20 mm above and below the enamel, 12 in front and behind and 8 to the sides, instead of 12 mm all around. On twelve simulated patients the old one cut the tip of 99 roots, up to 7.0 mm; the new one cuts none. The full-case runner's default cap goes from 1.5 to 2.5 million primitives, which fits both arches of a 0.3 mm CBCT whole. No contract change. |
| 2026-12-31 | report-agent 0.3.0 | **What enters without review is stricter, also with the default rules.** Five independent reviews got false values in at 0.9, first with sentences such as "Diente 14 no tiene dos raíces" or "Mancha blanca en la 36. Saliva: pH 6,8", then with credible reports: a plan under a heading the rules did not know, "bracket ausente", a transposed table, a blank form, two visits in one file, a plan split by quadrant, "CBCT previo (12/2021)", a finding the conclusions deny, a status column. A value now needs two readings that agree: a strict one, which asks that every word before it, what follows it and the heading above it are known to change nothing, and the simple one there already was. The strict one alone was not enough: each form it added let the next review in, and the fifth got 38 of 38 reports through; with both, the sixth got none. Of 655 invented reports, the previous version let a false value into 170 as they were written and into 600 with their data in rows; this one, into 1 and 3, all of them wrong before too. On the synthetic corpus the rules read the same 57 of 71 values as before and none of the three false ones. What it costs: tables with a percentage next to the finding, two pH values in one line, an implant, blank lines between the cells of a row or a heading the rules do not know used to enter and now go to a person. "Diente 16, caries", "Raíces: 3", "tres raíces" and "pH de 5,2" still do not enter, but now they are announced. A tooth that another sentence gives as missing ("Extracciones: 14, 24") is announced by the rules; with `local` the model decides that sentence, because announcing it too would add 115 warnings on the 494 texts used so far, none on a tooth the answer key calls missing. With `local`, a finding is a transcription under the same rule; that both readers agree is no longer enough. Contradictory answers are refused. The system proxy and Ollama's cloud models can no longer take the report off the machine, and the sentence, which can carry a name, is no longer stored with the case. The rules refuse a report that says it uses American numbering. `denticion.py` waits for a person instead of marking as present a tooth that a model read as missing, and does not write the list if a report could not be read or if one calls a tooth absent and another says something of it that is now discarded. The questions to the model are the same (instructions `e443816105fb`), so the measured figures stand. No contract change. |
| 2026-12-28 | report-agent 0.3.0 | `backend="local"`: a model on this machine reads prose (`ingestion_agents.lector_local`, `gemma4:12b` through Ollama on loopback). The code picks the teeth and the sentence, the model answers from a closed list. Chosen on design sets, criteria fixed in `304cc7c` and run once from it on 296 real reports in Italian translated to Spanish, 60 trick sentences and 20 generated tables. Five of seven criteria pass; trick sentences (88.1 % right, 87.4 % read against 90) and tables (93.1 % read against 97, one word) do not, so it stays an option. No contract change. |
| 2026-11-10 | cbct-agent 0.2.0 | `cuenta_huecos`, `tramo_regular` and `recorta_serie`: a series with gaps can be cropped to its longest contiguous run without interpolating. The complete-case runner uses it so one missing slice in the skull vault no longer blocks `--modelo`. Ingestion itself is unchanged. |
| 2026-10-07 | cbct-agent 0.2.0 | Reject mixed DICOM studies, series and reference frames before pixel decoding. |
| 2026-10-02 | report-agent 0.2.0 | Stable content-addressed sources; OCR provenance preserved for regional observations and global measurements. |
| 2026-07-22 | 0.1.0 | Initial registration: the three ingestion agents go from `planned` to `active`. Common `IngestionOutput` contract, content-addressed store, quarantine, pseudonymisation, minimal ontology, synthetic case generator and phase 1 orchestration. |

---

### Fusion agents — `geometric-fusion-agent` · `semantic-fusion-agent`

| Field | Value |
|---|---|
| **Location** | `packages/fusion-agents/` (`geometric.py` · `semantic.py` · `registration.py` · `twin.py`) |
| **Version** | `geometric-fusion-agent` **0.9.0** · `semantic-fusion-agent` `0.1.0` |
| **Status** | `active` |
| **Pipeline phase** | 2 · Geometric fusion **and** 4 · Semantic fusion (separated by segmentation) |
| **Common contract** | `FusionOutput` + `BaseFusionAgent` in `fusion_agents/base.py` |
| **Orchestrator** | `apps/agent-orchestrator` (`IngestionPipeline.fuse()`) |
| **Decisions** | [ADR 004 — Fusion](docs/architecture/004-fusion.md) |

> **Why they are two agents and not one:** **segmentation** runs between them, so a
> single agent would have to be invoked twice with flags and keep state across calls.
> They also have different material and different acceptance criteria: the semantic one
> is validated against the report, the geometric one against CBCT+IOS pairs.

**Role / Purpose**

> They enrich an **already assembled** `TwinSnapshot`: they touch no raw files and never
> go back to the original. The geometric one aligns two measurements of the same physical
> object and leaves an **invertible** record of the transform; the semantic one hangs
> observations off the correct tooth and **flags what does not add up** rather than
> deciding.

| Agent | Input | What it produces | What it does not do | Brain |
|---|---|---|---|---|
| `geometric-fusion-agent` | `TwinSnapshot` + two `(N,3)` clouds in mm | `Provenance.transform` (invertible `RigidTransform`) + confidence from the residual + **per-Gaussian colour** from the mesh | does not read or write `region_id`; does not use the photos (non-rigid error) | deterministic |
| `semantic-fusion-agent` | `TwinSnapshot` + `detected: FDI → confidence` | `RegionalObservation`s anchored with the propagated confidence | touches no geometry and transforms nothing | deterministic |

**Tools and permissions** (typed code, **no** MCP and no tool calling)

| Resource | Permissions | Notes |
|---|---|---|
| `TwinSnapshot` (in memory) | read | They **never** go back to the raw file: ingestion is the only boundary with original data. |
| Quarantine directory | write | Only `acquisition_id` + traceback; **never** clinical content (not even the pH). |

> They do not use the `ArtifactStore`: `detected` is passed **explicitly** rather than
> reading the Gaussian field from the store. These are ~14 FDI codes — loading millions
> of primitives to obtain them would be absurd, and this way the agents are testable
> without a store and without a GPU.

**Generated outputs**

```
FusionOutput
  ├─ status      : ModalityStatus (ok/missing/failed) — ALWAYS present
  ├─ snapshot    : TwinSnapshot | None  — NEW, never the input mutated
  ├─ hitl_reasons: list[str]            — empty = no review needed
  └─ latency_s, quarantine_ref, detail
```

**Delegation rules**

- **Fail-loud, never fail-fast**: the failure is returned as `status=FAILED` +
  `detail`; it never propagates the exception. The orchestrator keeps the ingestion
  snapshot — fusion failing does not destroy what ingestion did achieve.
- **Human-in-the-loop**: the agent does **not** decide what gets persisted. It emits
  `hitl_reasons` and the orchestrator applies the threshold (`DEFAULT_HITL_THRESHOLD = 0.7`).
- **They never mutate** the input snapshot and **preserve the `acquisition_id`**: that is
  the visit's identity, and it is what makes re-running fusion **replace** rather than
  inflate the patient's history with visits that never happened
  (`insert_snapshot`, ADR 004 §2.5).

**Per-stage rules**

- 🔒 `geometric-fusion-agent` — **reversibility guardrail**: the transform is stored as a
  `RigidTransform` (quaternion + translation), **not** as a 4×4 matrix. A 4×4 can encode
  scale and shear; if an ICP returned a spurious scale, reversibility would break
  silently. This form makes that *impossible to express*, and a validator rejects a
  non-unit quaternion.
- ⚠️ `geometric-fusion-agent` — **confidence comes from the residual of the overlapping
  population**, not of the whole cloud: `clamp(1 − rms_overlap/ε, 0, 1)`. Measured on a
  real patient with CBCT and scanner ([`scripts/registro_ios_cbct.py`](scripts/registro_ios_cbct.py)):
  **4.98 mm** over the entire cloud against **0.452 mm** over the points that do have a
  counterpart, for the same registration. The first does not measure the registration, it
  measures what fraction of the scan is palate. And below `min_overlap` (20%) the
  confidence is **0**: with four matched points there is always a pose that brings them
  together.
- ⚠️ `geometric-fusion-agent` — **ε is per modality pair**, not a constant.
  `clamp(1 − rms/ε) ≥ 0.7` is equivalent to `rms ≤ 0.3·ε`, i.e. 0.15 mm with ε = 0.5 — <!--const:DEFAULT_HITL_THRESHOLD--> <!--const:DEFAULT_EPSILON_MM-->
  below the physical floor of a CBCT with 0.30 mm voxels and a 425 µm PSF, so with that
  value intraoral↔CBCT fusion **could never pass the gate**. ε reads as *the error beyond
  which the result stops being useful*: **0.5 mm** for a mesh derived from the volume <!--const:DEFAULT_EPSILON_MM-->
  itself, **1.5 mm** (`EPSILON_IOS_CBCT_MM`) for intraoral↔CBCT. Neither is the brief's
  0.1 mm metric: that one measures the reversibility of *one* mesh, these measure <!--const:REVERSIBILITY_BUDGET_MM-->
  alignment between *two* modalities.
- `geometric-fusion-agent` — the algorithm lives behind a `Protocol` (`Registrar`), with
  two implementations: `icp` (the **fine** stage, with optional outlier trimming) and
  `icp_global` (the **coarse** stage, an SO(3) sweep). The coarse stage closes the hole
  ADR 004 left for RANSAC-FPFH, by brute force and without dragging in Open3D. Without
  it the fine ICP **does not blow up**: it converges to a local minimum of ~0.43 mm — a
  figure that looks like a good registration — with the wrong pose. It is a failure you
  have to go looking for. **Trimming and searching fight each other**: aggressive
  trimming makes a bad pose score well, so we sieve loosely and refine hard.
- `geometric-fusion-agent` —
  **It transfers colour from the mesh** (ADR 004 §2.8): each Gaussian within the ε band
  takes the colour of its nearest vertex. The **photos stay out** — notebook 07 measured
  that the photo↔mesh error is **non-rigid** (ICP stalled at IoU ≈ 0.55), so it is not the
  same problem as rigid registration. With a bare mesh or a grey *placeholder* the result
  is **absence of colour**, which is a valid answer and not a bug.
- `geometric-fusion-agent` — **two older registrations were removed on 2027-01-01**: by slices
  (`cortes`) and anatomical (`anatomico`). Asking for them gives an error that names the commit where
  their code is. What they taught is in their notes: [by slices](docs/research/registro-por-cortes.md),
  [what that one declared](docs/research/registro-incertidumbre-arranque.md) and
  [anatomical](docs/research/registro-anatomico.md). ⚠️ The case A figures in the history below measure
  no registration, good or bad:
  [that scan does not fit that CBCT](docs/research/dataset-noviembre.md#6--el-escaneo-de-arriba-no-era-el-de-ese-cbct).
- ⚠️ `geometric-fusion-agent` — **the classic path declares its seed dependence**
  (`fusion_agents.semilla`, since 2026-11-28). It is what runs without FDI labels, and the gate says
  so. It goes through
  `nubes_para_registro` (a random 4000-vertex subsample and the HU arbiter) and `icp` from the
  identity, and all of that randomness comes from one seed the pipeline always sets to 0. On case B
  that pose is not fixed by the data: 7 of 20 seeds flip (median crown displacement above
  5 mm <!--const:VUELTA_SEMILLA_MM-->, measure 3's rule) and the rest land 0.3–2.1 mm (median
  crown displacement) from the seed-0 pose, with the same residual over the overlapping points
  that sets the confidence (0.63–0.70 mm)
  ([measure 3](docs/research/registro-navaja-arranques.md) §9.2). The classic
  preparation now registers 8 <!--const:N_SEMILLAS_DISPERSION--> more times, with seeds 1–8 in
  both the subsample and the ICP, and writes `seed_spread_mm` (pooled median, max and height of
  the per-vertex displacement from the returned pose, flips and non-converged seeds included and
  counted), over the crown vertices when the scanner labels belong to that scan and over every
  vertex otherwise, which it says. The gate gets one line saying it is precision and does not
  bound the error, and a second one when any seed flips. Those registrations are only measured:
  the returned pose is bit-identical and confidence is unchanged; `mide_semilla=False` skips them.
  [Pre-registered and run once](docs/research/registro-dispersion-semilla.md) §9: the spread
  **does not bound the error** (the true crown error stayed above it in 11 of 12 dense phantom
  configurations; where nothing flips it is a bias of 0.5–3.8 mm that no seed sees), but the
  flip line works: on the phantom it fires in the 3 configurations with flips, including one
  where the chosen pose is itself a 22 mm flip with the same overlap residual as a good pose. On
  case B, seeds 7 and 8 flip (as in measure 3) and the gate now says the pose is not fixed by
  the data. It adds about 16 s per dense case.
- `geometric-fusion-agent` — **the ICP residual is still not a TRE.** Since 2026-10-10,
  `fusion_agents.tre` and `scripts/tre_puntos.py` measure target registration error from
  landmarks that specialists mark outside the system, per
  [the landmark protocol](docs/spec/uos-protocolo-puntos-anatomicos.md). Each points file
  declares LPS or RAS and the caller declares how the STL was loaded, because guessing the
  convention turns a perfect registration into ~100 mm of apparent error. The result is
  not written into the `.uos` automatically.
- ⚠️ `geometric-fusion-agent` — **the scan is registered by the edge of each tooth**
  (`fusion_agents.bordes`, the default since 2026-12-31). One measure: how much the grey drops
  when crossing the crown surface from inside out. It tries every orientation within 30° of pitch and
  10° of roll and yaw and every position with an FFT, refines the eight best and looks for another place
  that fits as well. No seed, no HU threshold, crowns only, full or sparse series; without the scanner's
  FDI labels the classic path runs and the gate says so. On 24 held-out simulated scans, once, with the
  criteria fixed beforehand: 0.14 mm of median error with the full series and with gaps, the worst crown
  point at 0.76 mm, none vetoed, and 24 of 24 scans of somebody else vetoed. It vetoes itself
  (confidence 0) when another pose more than 2 mm away fits almost as well, when less than a fifth of the
  crowns falls inside the CBCT, or when a third of the teeth do not fit: usually somebody else's scan, but
  **also a mouth where more than half of the teeth have moved, and there the pose may be right**. In a `.uos`, a vetoed registration
  leaves `fit_for` empty and the chain note says it is not taken as good, so it does not look like any other
  when there is no report to carry the reasons. What it declares is 0.25 mm of simulator constant plus
  little else, so it falls short when something is wrong; it does not notice FDI codes shifted by one. See [the note](docs/research/registro-por-bordes.md).
  **It is not more accurate than others**: on the same 24 scans a careful ICP ends as close, and a published
  method closer when it is given perfect teeth from the CBCT (0.04 mm). What it adds is needing neither those
  teeth nor a grey threshold ([the comparison](docs/research/registro-comparado.md)).
- ⚠️ `geometric-fusion-agent` — **when the CBCT ends halfway through the crowns, the last step is another one.**
  The grey drop is the mean over the points that fall inside, so it also rises by pushing outside the ones that are
  seen worst, and the pose drifted, sometimes several millimetres and with confidence to spare. If more than 10 % of
  the crowns lies beyond the first or the last slice, each point ends by pulling towards its own edge, clear or faint,
  and nobody gains from another one leaving. Above 60 % it vetoes itself. The gate says how much of the crowns is
  missing, and the size is not checked because it cannot be seen there.
- ⚠️ `geometric-fusion-agent` — **it says when the patient seems to have moved during the CBCT.** If the head shifts
  halfway round, every tooth comes out twice, and the registration kept one of the two copies, or stayed between them,
  without a word. With the scan already in place it looks around, between 1.5 and 3.9 mm away. In a good CBCT the scan
  fits there a third as well as in its place; in one where the patient moved 2 mm, more than half. From 42 % it warns,
  asks somebody to look for double outlines before planning with that CBCT, and declares that distance as its
  uncertainty. From 75 % it vetoes itself. With slices missing over more than a tenth of the crowns it only
  vetoes. A shift of 1 mm goes unnoticed. Several teeth moved together since then, as with braces, also fit in two
  places: it tells one thing from the other only when half of the teeth or more are still in place.
- ⚠️ `geometric-fusion-agent` — **when teeth have moved between the two tests, it relies on the ones still in
  place**, if they are half or more and fit in one spot only: with a patient who moved, every tooth fits in both. The
  gate names them and says that the rest cannot be planned on by joining the two tests. Which ones moved in
  the bone it cannot know, and with the back teeth moved outwards it can name the wrong ones with a confidence above 0.7.
- ⚠️ `geometric-fusion-agent` — **if the CBCT and the scan do not measure the same, it says so and corrects nothing.**
  With the scan already in place it looks for the size at which it would fit best. When they differ by more than 1 %
  the gate says by how much, and how far from its place that leaves the last molar. Which of the two is wrong cannot be
  known from here, and a registration that resized the mouth would hide it: a surgical guide planned on those images
  would not fit. If the teeth do not fit only because of the size, the veto says that too, instead of only hinting at
  somebody else's scan. The limit comes from simulated patients, where both measure the same and the largest of
  120 measurements is 0.8 %.
- ⚠️ `geometric-fusion-agent` — **the registration error has only been measured on simulated patients**
  (`scripts/registro_simulado.py`, since 2026-12-31). They have real crowns and gums (Poseidon3D) over
  made-up roots, bone and soft tissue; the CBCT is a simulated cone-beam acquisition, reconstructed, and
  it was checked against the project's two real ones before measuring. The pipeline registers them as it
  would a real case, and the right answer is known: the exact error with real anatomy and simulated
  images, not the error in a living patient. The previous default left the crowns a median of 23 mm away
  with the full series (the classic ICP, 18 of 24 flipped) and 3.7 mm with gaps (by slices). See
  [the note](docs/research/registro-simulado.md).
- ⚠️ `geometric-fusion-agent` — **in people its error is still not known: what was checked is whether it
  contradicts itself** (`scripts/registro_en_personas.py`, since 2027-01-01). In 100 people of a public dataset
  each arch was registered on its own. In the 21 who were biting during the CBCT the two arches disagree by a median
  of 0.27 mm, against 0.13 on simulated patients. Run once, it meets two of the four criteria fixed beforehand: in 3 of the
  21 some point is more than 1.5 mm apart, and it accepts 188 of 200 of their own scans, when 190 were needed. It
  refuses 196 of 200 of somebody else's, and none goes through without a warning. Four of the twelve it refused were our
  fault, scans in PLY and a lead collar, and both are fixed since. See
  [the note](docs/research/registro-en-personas.md).
- ⚠️ `geometric-fusion-agent` — **two very different registrations put the scan in the same place**
  (`scripts/registro_dos_metodos.py`, since 2027-01-02). In 139 other people of that dataset, this one with the odd teeth and a
  plain ICP with the even ones differ by a median of 0.07 mm. Run once, it meets the five criteria fixed beforehand: it
  accepts 267 of 274 of their own scans and refuses 272 of 278 of somebody else's, and the other six stay below 0.7. What goes
  wrong in both at once, such as a distorted image, is not seen: it is not the error. See
  [the note](docs/research/registro-en-personas-2.md).
- `semantic-fusion-agent` — confidence is the **weakest link**,
  `min(observation_confidence, FDI_confidence)`: anchoring a pH to a tooth cannot be more
  reliable than knowing which tooth it is.
- ⚠️ `semantic-fusion-agent` — **on an FDI conflict it picks no winner**. If the report
  references a tooth that segmentation did not find, it keeps the FDI *from the report*
  (the clinical source), sets confidence to **0.0**, and with that it falls to the gate
  and goes to human review. The reason is **measured**: the model's dominant error is a
  shift to the neighbouring tooth ([Point Transformer
  experiment](notebooks/exercise-point-transformer-teeth3ds.md)), so that is the least
  reliable part — but the report is not infallible either. Resolving it silently would be
  the failure [ADR 003](docs/architecture/003-verification-fault-tolerance.md) singles out
  as the worst: silent and irreversible, on clinical data.
- `semantic-fusion-agent` — each observation's `Provenance` **keeps the report's**
  (`source_file`, `modality`, `agent`); only `confidence` is rewritten. The value still
  comes from the PDF. Who performed the fusion is recorded in the snapshot's `Provenance`.

**Change history**

| Date | Version | Change |
|---|---|---|
| 2027-01-02 | 0.9.0 (geometric) | **With braces between the CBCT and the scan, it relies on the teeth still in place.** It used to refuse a right pose because the moved teeth did not fit. If half of the teeth or more fit within 0.5 mm and do not fit in another spot too, it adjusts only with them (`supported_by` in its report) and the gate names them. Run once from `7ec947b7` on 24 held-out simulated scans, with teeth moved in three ways and [the criteria fixed beforehand](docs/research/registro-por-bordes.md#9--si-se-han-movido-dientes-entre-las-dos-pruebas). **The four are met**: it accepts 28 of 48 with the front teeth moved, every accepted one stays within 1.5 mm <!--const:EPSILON_IOS_CBCT_MM-->, 7 of the 257 teeth it relies on had moved, and the 48 scans of somebody else are still vetoed. With the back teeth moved outwards it accepts 5 of 24, and 5 of the 16 it relied on had moved. Untouched scans give the same pose bit for bit. No contract change. |
| 2027-01-02 | 0.8.0 (geometric) | **It says when the patient seems to have moved during the CBCT.** A patient who moves leaves every tooth twice, so with the scan in place it looks for another spot, 1.5 to 3.9 mm away, where it fits almost as well. From 42 % of the fit it warns and declares that distance; from 75 % it vetoes itself. Run once from `d3fd51b` on 12 held-out simulated patients, with a 2 mm jump halfway round and without it, and [the criteria fixed beforehand](docs/research/registro-por-bordes.md#8--si-el-paciente-se-mueve-a-media-toma). **The three are met**: of the 24 scans of a patient who moved it vetoes 23 and warns on the other, and of the 24 of one who did not it vetoes none and warns on none. With missing slices it misses one of 24, whose confidence stays below 0.7. Teeth that moved together, as with braces, set it off too, and the warning names both. A jump of 1 mm goes unnoticed. No contract change. |
| 2027-01-02 | 0.8.0 (geometric) | **Checked in 139 more people: the five criteria.** Each scan placed twice, by two methods that see different teeth. Run once from `442ff4e2`, before the last two changes to the program, with [the criteria fixed beforehand](docs/research/registro-en-personas-2.md). It is not the error. The registration is unchanged. No contract change. |
| 2027-01-02 | 0.7.0 (geometric) | **A CBCT that ends halfway through the crowns no longer fools it.** With more than 10 % of the crowns beyond the first or the last slice, each point ends by pulling towards its own edge, and above 60 % it vetoes itself. Run once from `adb1784` on 24 held-out simulated scans, with the CBCT cut three ways, full and with gaps, and [the criteria fixed beforehand](docs/research/registro-por-bordes.md#7--si-el-cbct-se-acaba-a-media-corona). **All five pass**: 127 of 144 registrations within 1.5 mm <!--const:EPSILON_IOS_CBCT_MM--> on every crown against 111, and 1 bad one trusted against 9. None of somebody else's reaches 0.7. The cost: with 70 % of the crowns out it vetoes 26 of the 33 good ones. With less than 10 % out the pose is the same bit for bit. No contract change. |
| 2027-01-02 | 0.6.0 (geometric) | **It says when the CBCT and the scan do not measure the same, and no longer rounds the voxel.** One of 0.249 mm passed for 0.25 and shifted the image by up to half a voxel. On simulated patients with that voxel the median error goes from 0.120 to 0.097 mm; with 0.3 mm nothing changes. In the 112 people opened so far a tooth let loose moves 0.12 mm instead of 0.22. With their CBCT as it comes, 2.8 % larger, it refuses 59 of 224 scans instead of 17: the rounding hid part of the difference, and now 51 of those vetoes name it. A CBCT with less than a fifth of the crowns inside is vetoed too. No contract change. |
| 2027-01-01 | 0.5.0 (geometric) | **Checked in 100 people of a public dataset: two of the four criteria.** Each arch registered on its own, and compared with how the scanner says they bite. Run once from `de6297f`, with [the criteria fixed beforehand](docs/research/registro-en-personas.md). It is not the error, which nobody knows there. The registration is unchanged. No contract change. |
| 2027-01-01 | 0.5.0 (geometric) | **Registration by slices (`cortes`) and anatomical registration (`anatomico`) removed.** By the edge of each tooth, the default, and the classic ICP, which runs without FDI labels, stay and give the same pose bit for bit: 48 registrations of simulated patients and the tests' synthetic case. `--registro cortes` or `anatomico` is now an error that says where the code is: commit `0146eba08b5c95d280fb585d42d2269d148c507c`. Containers that declare `icp_slices` or `icp_anatomical` are read and validated as before. No contract change. |
| 2026-08-04 | 0.1.0 | Initial registration. ADR 004; `RigidTransform` in `core-schemas` (contract 1.3.0); complete semantic fusion; geometric fusion with multiscale ICP (coarse stage missing); idempotent insertion into the time series; wired into the orchestrator. |
| 2026-08-10 | 0.2.0 (geometric) | Registration measured against a real patient with CBCT + scanner ([`scripts/registro_ios_cbct.py`](scripts/registro_ios_cbct.py)). Confidence now comes from the **overlapping population**, ε becomes **per modality pair** (0.5 mm volume-derived · 1.5 mm intraoral↔CBCT), a **minimum overlap** gate is added, and the **coarse stage** (`icp_global`) ADR 004 left pending is implemented. Additive: a registrar that does not measure overlap behaves exactly as before. |
| 2026-12-31 | 0.4.0 (geometric) | **Registration by the edge of each tooth, now the default** (`fusion_agents.bordes`). It maximises the mean grey drop across the crown surface over every orientation and position, and vetoes itself when another place fits as well or a third of the teeth do not fit. The two paths `auto` had, both matching points, move to `--registro cortes`. An independent review broke it in about fifty ways on the design patients and found two holes in that veto, now closed. The change was decided by one run from `345ee76` on 24 held-out simulated scans, with [the criteria fixed beforehand](docs/research/registro-por-bordes.md): median error 0.14 mm with the full series and with gaps, against 12.4 and 2.3 mm; the worst crown point at 0.76 mm; the declared uncertainty covers the error in 24 and 23 of 24; no good registration vetoed, and 24 of 24 scans of another person vetoed. Whether it warns when it fails could not be judged, because nothing failed. No contract change. |
| 2026-12-31 | 0.3.0 (geometric) | The registration error, measured where the answer is known. `scripts/paciente_simulado.py` and `scripts/cbct_simulado.py` make the patients, `scripts/parecido_cbct.py` checks that the simulated CBCT looks like the real ones, and `scripts/registro_simulado.py` runs the pipeline on them and judges it with criteria [fixed before opening the held-out patients](docs/research/registro-simulado.md). Run once from `afb21fe`: the default path meets neither S1 (within 1.5 mm <!--const:EPSILON_IOS_CBCT_MM--> on every crown: 0 of 24 with the full series, 2 of 24 with gaps) nor S2 (declared uncertainty covers the error: 2 and 5 of 24), and meets S3 (bad poses fall below 0.7 <!--const:DEFAULT_HITL_THRESHOLD-->). The +0.64 mm towards the root predicted in `registro-sesgo-vertical.md` comes out at +1.01, outside its interval. The anatomical path, measured for comparison, leaves the crowns a median of 1 mm away: 12 of 24 within 1.5 mm, S2 met (20 of 24) and S3 not (7 of the 12 that fail). The registration itself is unchanged. |
| 2026-11-28 | 0.3.0 (geometric) | The classic path declares its seed dependence. `fusion_agents.semilla.prepara_clasico` prepares the clouds exactly as before and registers again with seeds 1–8 (the pipeline's is 0), each in `nubes_para_registro` (subsample and arbiter) and in `icp`, as measure 3 did on case B; it writes `seed_spread_mm` (pooled median, max, height, flips by measure 3's median rule above 5 mm <!--const:VUELTA_SEMILLA_MM-->, non-converged seeds) and the gate gets a precision line plus a flip line when a seed flips. Gate behaviour only: origin, target and the rest of the report are unchanged, so the pose is bit-identical, and confidence is unchanged. `mide_semilla=False` on `prepara_clasico`, `prepara_registro` and `fuse` skips the eight registrations; with a registrar other than the default `icp` nothing is measured and the gate says so. `consistencia_registro.py` (measure 1) and `precision_registro.py`'s P5 call `fuse` without the switch, so a rerun of either would now pay the eight registrations and, for measure 1, record the seed lines in `hitl_reasons`; the poses they measure are unchanged and their logic is untouched. Pre-registered in `7464ce5` and run once from it ([`registro-dispersion-semilla.md`](docs/research/registro-dispersion-semilla.md) §9): P1 (pose identical on the 12 dense phantom configurations and on case B), P3 (+16.0 s on case B against 120 s) and P4 pass, so the measurement stays on by default. **P2 fails, 1 of 12**: the seed spread does not bound the true crown error, which is mostly a bias the seeds share; the gate line already says so. The flip line fires on the 3 phantom configurations with flips, one of them a chosen pose 22 mm off with a normal overlap residual. On case B seeds 7 and 8 flip, the same as measure 3 (P5, descriptive). No contract change. |
| 2026-11-28 | 0.3.0 (geometric) | The slice registration declares its start-dependence. `prepara_por_cortes` registers again from 8 starts, `rot0` turned 5° about the cube diagonals in the CBCT's anatomical axes (measure 3's construction), and writes `start_spread_mm` (median, max, vertical, non-converged count) next to `threshold_spread_mm`; the gate gets one more line saying it is precision and does not bound the error. Gate behaviour only: the returned registrar, origin and target are unchanged, so the pose is bit-identical, and confidence is unchanged. `mide_arranque=False` skips the eight registrations. The spent measure-3 script calls `prepara_por_cortes` without the switch, so a rerun of it would now pay the eight registrations, record `start_spread_mm` and change its constants fingerprint; its logic is untouched. Pre-registered in `2fe061d` and run once from it ([`registro-incertidumbre-arranque.md`](docs/research/registro-incertidumbre-arranque.md); one battery configuration, F1, had been run once while implementing, and only its pose identity and timing were seen). P1 (pose identical, phantom and R1), P3 (+14.8 s on R1 against a 120 s budget) and P4 pass, so the measurement stays on by default. **P2 fails, 0 of 7**: on the phantom the true crown error (~0.6 mm, a vertical shift towards the root shared by every pose) is above the declared spread wherever the threshold moves the contour. As pre-registered, the threshold line no longer calls its spread "the uncertainty": both lines say precision, not a bound on the error. R1 declares U = 1.62 mm, which the case A landmark TRE pre-registration will compare with R1's median TRE. No contract change. |
| 2026-11-22 | 0.3.0 (geometric) | Direction filter for the inner crown edge (`FILTRA_SENTIDO`), **off: negative against criteria fixed before measuring**. With dentin below the contour threshold the isosurface also draws the enamel–dentin junction, which the enamel mask keeps; on a 1.2 mm enamel-shell phantom it drags the fit 1.16 mm towards the root, and the filter brings that to 0.07 mm. It fails elsewhere: orienting normals by a per-tooth vote lets overflowing gum win, and on the phantom that turns the crown normals inward (dense 5 mm crowns with 3 mm overflow: 0.07 → 0.34 mm, coverage at the truth 0.83 → 0.55); overbite and solid enamel move past their 0.02 mm limits. Behaviour with it off is unchanged; the constant fingerprint changes. No contract change. |
| 2026-11-22 | 0.3.0 (geometric) | The inclination filter is no longer silent where it cannot act: a tooth whose upper band median |n·occlusal| exceeds 0.45 (`PARED_CORONA_MAX`, the phantom's crown-wall p99) goes to the gate. Criteria fixed before measuring: no tooth flagged on any phantom scan where the filter works (highest median 0.409), at least half flagged on the 4 mm crown cliff (10–14 of 14). It warns, it does not fix: those fits still slide. Real crowns not measured. No contract change. |
| 2026-11-20 | 0.3.0 (geometric) | Anatomical registration: band faces steeper than the tooth's own crown walls (|n·occlusal| above the median of the upper band plus 0.20) are no longer paired or scored in S; C still counts them. Scanner FDI labels overflowing onto the gum no longer slide the arch towards the root on the phantom (sparse 0.41 → 0.04 mm, dense with buccal gum 3.31 → 0.07 mm). The margin was set after seeing the phantom, not a priori; real crowns not measured. Default `auto` unchanged. No contract change. |
| 2026-11-20 | 0.3.0 (geometric) | Anatomical registration fits crown contour only (enamel within 1.5 mm in the same slice), ignores a second enamel peak below a quarter of the first, Phantom with realistic roots: crown error 0.081 mm median, as before. Case A: no longer slides to the roots, 1.6–4 mm declared uncertainty, still vetoed by coverage (0.43), no ground truth. The enamel radius (1.0 and 2.0 mm) is refitted into the uncertainty. Default `auto` unchanged. No contract change. |
| 2026-11-20 | 0.3.0 (geometric) | Optional anatomical registration (`fusion_agents.anatomico`): per-tooth scanner band, CBCT contours at a fixed threshold, deterministic starts, flip hypotheses that cannot win, selection by section distance, and a `veto` field on `RegistrationResult` that sends contradictory anatomy to the gate with confidence 0. Fails on clinical case A (vetoed; the fit slides towards the roots), so the case B precision protocol is suspended and not frozen. Default `auto` unchanged. No contract change. |
| 2026-11-09 | 0.2.0 (geometric) | Registration by slices for sparse CBCT series (`fusion_agents.por_cortes`): anatomical starting pose from FDI and DICOM axes, inverse ICP restricted to the band above the bite, and a gate reason with the slice count, the gaps and the pose spread across contour thresholds. Used only when the scanner has FDI labels and the series is sparse; dense series keep the old path, which is measured better there. No contract change. |
| 2026-11-09 | 0.2.0 (geometric) | `tre_puntos.py --cbct-serie`: with a sparse series the viewer shows interpolated image in the gaps, so each CBCT landmark must sit on a real slice (within 0.05 mm); the rest are excluded and declared, and each kept point reports half its largest neighbouring gap as the floor of its height error. The landmark protocol gains a section on sparse series. No contract change. | <!--const:TOLERANCIA_CORTE_MM-->

---

### `segmentation-agent` — Anatomical segmentation agent

| Field | Value |
|---|---|
| **Location** | `packages/analysis-agents/` (`segmentation.py` · `base.py`) |
| **Version** | `0.1.0` |
| **Status** | `active` |
| **Pipeline phase** | 3 · Analysis · segmentation (**between** the two fusion stages) |
| **Common contract** | `AnalysisOutput` + `BaseAnalysisAgent` in `analysis_agents/base.py` |
| **Orchestrator** | `apps/agent-orchestrator` (`IngestionPipeline.fuse()`, stage 2 of 3) |
| **Point → tooth aggregation** | `packages/tooth-aggregation` |

**Role / Purpose**

> It puts a **tooth name** on every Gaussian. It is the pipeline's **semantic
> anchor**: without `region_id`, semantic fusion has nothing to validate the tooth the
> report cites against, and the regional layer (pH and the rest) hangs off a code
> nobody has confirmed exists in that mouth.

| Input | What it produces | What it does not do | Brain |
|---|---|---|---|
| `TwinSnapshot` + the Gaussian field it references | `region_id` (FDI) per Gaussian in a **new** artifact + `detected: FDI → confidence` + review reasons | it does not correct the report or vice versa (semantic fusion declares that); it neither trains nor runs the model | a point-cloud segmentation model, **injected** |

**Tools and permissions** (typed code, **no** MCP and no tool calling)

| Resource | Permissions | Notes |
|---|---|---|
| `TwinSnapshot` (in memory) | read | Never goes back to the raw file: ingestion is the only boundary with original data. |
| Artifact store | read + write | Through the `GaussianStore` `Protocol`, **not** through `ArtifactStore`: the store is a *seam* that `3dgs-engine` will replace. |
| Segmentation model | call | Through the `Segmenter` `Protocol`. **No default**: a toy model by omission would produce invented anatomical labels that look entirely convincing. |
| Quarantine directory | write | Only `acquisition_id` + traceback; **never** coordinates or clinical content. |

**Generated outputs**

```
SegmentationOutput
  ├─ status              : ModalityStatus (ok/missing/failed) — ALWAYS present
  ├─ snapshot            : TwinSnapshot | None  — NEW, with a labelled gaussian_field_ref
  ├─ detected            : {FDI: confidence}    — the semantic-fusion-agent's exact input
  ├─ n_teeth             : int
  ├─ unassigned_fraction : float                — fragmentation discarded by size
  ├─ hitl_reasons        : list[str]            — empty = no review needed
  └─ latency_s, quarantine_ref, detail
```

**Delegation rules**

- **Fail-loud, never fail-fast**: the failure is returned as `status=FAILED` +
  `detail`. If segmentation fails, the orchestrator **does not anchor** the report
  against an anchor that does not exist: semantic fusion simply does not run.
- **Human-in-the-loop**: a `detected` passed to the orchestrator by hand **overrides
  the model** and the stage does not even execute. That is how clinician-reviewed
  labels get in; without that door, the review gate would be pointless.
- **It never mutates** the input snapshot and **preserves the `acquisition_id`**.

**Specific rules**

- 🔒 **The label is additive.** The new artifact carries the same
  `centers`/`scales`/`rotations`/`density` **byte for byte** plus a `region_id` array
  (`0` = unassigned). The previous blob stays in the store, so segmenting cannot degrade
  the geometry or break reversibility. Because the store is content-addressed,
  re-segmenting the same field with the same model returns **the same reference**.
- ⚠️ **It is verified that the model returns log-probabilities, not logits.** A logit has
  the same shape and the same `argmax`: the labels would come out fine and the
  **confidences** would be false, with nothing screaming. It is the same expensive failure
  mode as the DICOM modality in the `cbct-agent`, and it is closed the same way — by
  verifying the premise (`∑ⱼ exp(logprob) = 1`) instead of trusting it.
- **A tooth's confidence is the geometric mean of the per-point probability**
  (`exp` of the instance's mean log-probability), in `[0, 1]` and comparable with the
  HITL threshold and with the rest of the pipeline.
- **The honest metric is per-TOOTH accuracy, not per point** — it is measured that
  per-point accuracy *underestimates* per-tooth identification ([Point Transformer
  experiment](notebooks/exercise-point-transformer-teeth3ds.md)).
- **`enforce_unique` ships disabled on purpose.** Imposing "one FDI per arch" over
  fragmented instances *invents* errors: the constraint presupposes "one instance = one
  tooth", and with fragments that premise is false (measured).
- **Four things go to human review** rather than resolving themselves: confidence below
  the threshold, the same FDI on two instances, a class with no FDI code in the mapping,
  and more than 10% of the tooth points discarded through fragmentation — the risk is
  that aggregation eats them **silently**, not that it eats them.
- ⚠️ **A gum island inside a crown is a hole, and it is closed by CONNECTIVITY.**
  Neighbourhood filling stops where the hole is larger than the neighbourhood, and in the
  viewer that is what shows most: colour is per vertex and gets interpolated, so one
  misplaced vertex stains the six triangles that touch it. An arch's gum is **a single
  connected region**, margin included; any other component is surrounded by tooth and that
  is not anatomy. The first attempt went by distance to "real gum" defined as being
  surrounded by gum, and **it is circular**: a large hole has its interior surrounded by
  itself and passes as good gum. On real data it slipped through — the worst kind of
  failure.
- ⚠️ **And the symmetric case: a tooth vertex surrounded by gum is gum.**
  `rellena_etiquetas` only went one way — it gave a label to what had none and never took
  one away from what had it wrong — so after the whole pipeline **692 tooth vertices were
  left floating in the gum**. `quita_motas` cleans them with the same 0.85 threshold,
  precisely so as not to move the margin: a margin vertex has neighbours of both classes
  and never reaches it. And `rellena_etiquetas` now **iterates**, because closing one hole
  exposes the next: holes go 3,299 → 1,519 → 1,198 → 1,096 → 1,051 and converge.
- ⚠️ **The boundary between ADJACENT teeth comes out blurred, and is sharpened
  separately.** Interproximal contact is a continuous surface in the mesh, so the model
  has no geometric edge there to hold on to. Measured on a clinical case: **7.0% of the
  scan's area** (308 mm²) sat on faces whose vertices belonged to two different teeth, and
  the pairs were all neighbours — (26,27), (15,16), (21,22), (11,21). You see it when
  highlighting a tooth in the viewer: a piece of the one next door lights up too.
  `analysis_agents.afina_fronteras` votes by majority among neighbours and brings it down
  to **92 mm²**, reassigning 3,624 vertices. **It does not touch the crown/gum margin** —
  12.8% of the area — because that one is a clinical boundary and blurring it would erase
  what a periodontist comes to look at.
- ⚠️ **And that vote smooths the boundary, it does not move it.** The model sometimes draws it across a
  crown, and half a molar carries its neighbour's number: 105 of 1,293 crowns on 98 Poseidon3D arches.
  `analysis_agents.separacion` takes each boundary to the crease between the two teeth. Where both numbers
  fit in one tooth they keep one number and a person is told. In molars and premolars a crease between
  them does not count, because it is a fissure. It runs in every case, after the clean-up and before the
  gum margin: 105 → 25 split crowns, and 1,197 → 1,205 with their own number. The first version failed its
  criterion, because 12 crowns lost a right number. The fixed one passes on the same arches, which
  confirms nothing, and nobody is told about 7 of the 25 crowns that are still split. On 912 real scans
  with no expert labels it raises an alert in one of three
  ([the research note](docs/research/dientes-partidos.md)).
- ⚠️ **The crown/gum margin has a method and it is not applied.** The five clean-up steps
  are forbidden from moving the gingival margin, and measured, they push it 0.3 mm further
  from the expert's. `analysis_agents.frontera.ancla_al_pliegue` does move it, towards the
  cervical crease, and declines tooth by tooth when the crease is unclear. It runs **last**,
  after the interior holes are closed: a gum hole inside a crown is gum to the cut. On the August
  model it failed the over-trim criterion on the held-out set; on C2 its `M8` variant passed
  A1-A6 on unseen arches (§6.18), chosen by a declared deviation, and `M10` (`M8` giving back
  the crease row, `devuelve_anillos`) passed them with slack on `reserva-3` (§6.19). Since
  2026-11-24 `M10` is what `--margen-gingival propone` and `aplica` compute, after a single
  pre-registered check against the clinical case's blind line (§6.20). The default stays `no`;
  see [the research note](docs/research/segmentacion-fdi-escaner.md). `aplica-experto` lowers the
  crease bar to the expert margin's 5th percentile, **upper arch only**: it fixes most
  declined teeth but damaged lower molars on `dev`, and it was chosen on one maxillary case's
  annotations, which therefore no longer measure it.
- ⚠️ **The scanner's labels are SEEDS, so a mislabelled island there becomes a whole
  tooth here.** Measured on a real case: the scanner's segmenter put a third molar's code
  on 275 vertices stuck to the distal face of its neighbour — median 0.85 mm — and that
  code grew towards the root and landed on the maxillary tuberosity. The case went from 14
  teeth to 15, and the ghost travelled to the viewer, the views and the clinical layer.
  `analysis_agents.absorbe_islas` kills it before seeding, and **leaves a record of every
  absorption**: a partially erupted third molar looks a lot like an island, so the
  decision goes to the gate and not to a log.
- ⚠️ **What lies in front of the scan is not a tooth of that arch.** A CBCT point takes the number of the
  nearest scanned crown, and with the mouth closed the opposite cusps sit inside its grooves: on
  simulated patients 12–47 % of the numbered points belonged to the other arch. Seen from the mouth, the
  scan, gum included, covers everything of its own arch. A point more than
  0.4 mm <!--const:HOLGURA_ESCANEO_MM--> in front of it gets no number. Where the scanner saw nothing, the
  point keeps it if it is deeper than half of its tooth's crown. The way the triangles face does not
  count. The view follows the occlusal axis: the line from the crowns to the gum was 22–58° off. See
  [the research note](docs/research/numero-de-cada-punto.md).
- ⚠️ **Where a tooth is missing the model shifts the numbers behind it; the patient's tooth list
  fixes that.** It counts positions: on 106 arches nobody had used, 49 % of quadrants with a gap
  have every tooth under its own number. With the list (`core_schemas.Denticion`, which
  `scripts/denticion.py` builds from the reports), `analysis_agents.colocacion` places the listed
  teeth along the arch, in order and with their anatomical width, without running the model
  again: 82 %, and none of the 157 quadrants that were right breaks. A quadrant that already
  matches the list is not touched. If following the list leaves a whole tooth without a name, the
  scan contradicts the list: the quadrant stays as the model saw it and a person decides.
  `analysis_agents.denticion` compares the list with the output **without** it, because with the
  list on nothing can contradict it, and every quadrant that disagrees goes to the gate. A wrong
  list hardly helps and hardly harms, and it always alerts
  ([the research note](docs/research/numeracion-con-huecos.md)).
- ⚠️ **The default weights also say when not to trust them** (`limits`; C3's do not). Then what the model
  itself takes for gum is not counted as a tooth, and giving a tooth another number costs more the
  surer the model is of the one it gave. A tooth whose number it doubts, or that measures as two,
  raises an alert even where the list agrees, and its side does not store the colours of the photos.
- ⚠️ **If somebody changes the scanner's labels, they are no longer the model's, and it is said.** A person
  can correct where a tooth ends, and the container used to credit the model with it.
  `segmentar_fdi.py` leaves a hash of the labels it writes, and `caso_completo.py` compares
  (`analysis_agents.correccion`). If they have changed and nobody declares it, the gate and the container
  say so. Labels from before the hash cannot be checked: that is what it says, not that anyone changed them.
  [`scripts/declara_correccion.py`](scripts/declara_correccion.py) declares a correction: it compares the
  model's labels with the corrected ones and works out which teeth changed and by how many vertices. The
  person gives their role, the day and where the border comes from, never a name. If the clean-up undoes
  part of it, the gate says how much. It is for borders: to remove a tooth or change its number, number
  again with the tooth list.

**Change history**

| Date | Version | Change |
|---|---|---|
| 2027-01-02 | 0.1.0 | **The open model is now the default of `segmentar_fdi.py`**, and its weights are [published](https://huggingface.co/lgarbayo/fdi-abierto-2) under CC BY 4.0, both by the project lead's decision after it met all eighteen criteria. `--referencias-entrenamiento`, `--referencia` and `--marco-canonico` do nothing with it, because it carries its own poses. C3 stays available with `--checkpoint`, and the scripts whose figures were measured with it now name it (`benchmark_huecos.py`, `benchmark_mordida.py`, `fabrica_simulados.sh`), so those figures do not move. Two things to know: where teeth are missing it needs the tooth list (`--denticion`), and its gum margin is further from the expert's than C3's, 0.91 mm against 0.65. No contract change. |
| 2027-01-02 | 0.1.0 | **The second open model meets the six criteria for publishing it and the twelve for replacing C3.** Run once from `c961e4f` on 201 IOSLandmarks-1k arches no model had seen and 802 clinic scans, with [the criteria fixed beforehand](docs/research/modelo-fdi-abierto.md). Teeth with their own number: 2,623 of 2,698 without the list (C3, 2,504) and 2,683 with it (2,652); where teeth are missing, 1,335 of 1,348 with the list. The list breaks none and fixes 60, and the seven arches still wrong with it all raise an alert. Without the list it is another story in orthodontic patients: 170 of 448 quadrants with a gap are right (C3, 74), and only 26 of the 305 wrong ones raise an alert, so scans with missing teeth need the list. Its gum margin is worse than C3's, 0.91 mm against 0.65. Publishing the weights and changing the default are for the project lead to decide; until then C3 stays. No contract change. |
| 2027-01-02 | 0.1.0 | **Fifteen Poseidon3D arches carry the wrong numbers, and the open model learned from nine of them.** Where a premolar is missing and the gap has closed, the expert kept counting, so the first molar is a 5. The size gives it away (`fetch_poseidon3d.numeros_imposibles`). Six more were in the exam of `fdi-abierto-1`: in the other 33 arches it gets 424 of 436 teeth right with the list, but that was seen afterwards and the verdict stays. The second open model, `fdi-abierto-2.pt`, is two trainings on the 181 that are right, averaged. It will be measured once on 201 arches of [IOSLandmarks-1k](docs/research/dataset-ioslandmarks.md) that no model has seen, checked beforehand for the same mistake. Criteria are fixed: the same six for publishing and, to replace C3, also the same eleven and one more, for arches with missing teeth ([the research note](docs/research/modelo-fdi-abierto.md), sections 10 and 11). C3 stays the default. No contract change. |
| 2027-01-01 | 0.1.0 | **The tooth list no longer moves numbers the model was sure of, for weights that say how sure they are.** The list broke 9 right teeth of `fdi-abierto-1`, most of them because high gum behind the last molar counted as a tooth. Now gum is what the model takes for gum, and a confident number costs more to change: on the same 39 arches, right teeth given the list go 480 → 492 of 506 and one breaks. The teeth it doubts go to `doubts` in `fdi_<arcada>.json` and to the gate: of 16 wrong quadrants, 15 raise an alert instead of 11. Those arches were already spent, so this proves nothing. C3 does not say how sure it is and gives the same labels as before. No contract change. |
| 2027-01-01 | 0.1.0 | **A model trained only on open data numbers teeth at least as well as C3, and is one tooth short of the bar for publishing it.** `fdi-abierto-1.pt` learned from 157 Poseidon3D arches (CC BY 4.0), needs no reference arches and runs with `--checkpoint`. Six criteria for publishing the weights and eleven for replacing C3 were merged before opening the data, and measured once from `849995d` on 39 closed Poseidon3D arches and 804 clinic scans. **Publishing fails one**: with the tooth list, 480 of 506 teeth carry their number (94.9 %, limit 95). Against C3 all eleven pass: 471 against 454 teeth without the list, 21 invented teeth against 46, and possible numbers in 61 of 105 clinic quadrants with a gap against 47. So publishing it is not proposed and C3 stays the default. It fails on the arches chosen for being hard, and more quietly: the list raises an alert in 11 of the 16 quadrants it gets wrong, against 20 of 20 ([the research note](docs/research/modelo-fdi-abierto.md)). No contract change. |
| 2027-01-01 | 0.1.0 | **A border that a person corrected no longer goes under the model's name.** `segmentar_fdi.py` leaves a hash of the labels it writes, `scripts/declara_correccion.py` declares who corrected which teeth, and `caso_completo.py` checks both and hands them to the container (`analysis_agents.correccion`). A change that nobody declares goes to the gate. Numbering and clean-up are as before. No contract change. |
| 2026-12-31 | 0.1.0 | **The boundary between two teeth goes to the crease between them.** `analysis_agents.separacion`, on by default in `caso_completo.py`: a minimum cut per pair of touching numbers, or one number for both when they fit in one tooth, which goes to the gate. Designed on 61 Poseidon3D arches and measured once on the other 98 from `8ec4bce`: split crowns 105 → 27, but crowns with their own number 1,197 → 1,194, so **it failed P3**. Then corrected three times: handing surface over has a price; a third molar joined to the second keeps the second's number; a boundary that runs along the arch is a molar's fissure, so another crease is tried; and if both numbers fit in one tooth they are one, even with a crease between them. An independent review found the last one on real scans, where half a molar kept the number of a missing tooth and nobody was told. Same 98 arches again from `7d88dc4`, with one more criterion fixed before the first correction: 105 → 25, 1,197 → 1,205, and 1 crown loses a right number against 12. All five pass, on arches already seen: it is not independent confirmation. Alerts go one line per reason. No contract change. |
| 2026-12-31 | 0.1.0 | **What lies in front of the scan gets no number.** With the mouth closed, `SegmentadorDental` gave points of the opposite arch the number of the tooth they bite on. It now takes the scan's triangles (`caras`), gum included, looks at them from the mouth and leaves without a number whatever lies in front of them; the root direction comes from the occlusal axis. The full-case runner also reads each point's probability from its own slice; a rounding error took the one above half of the time. Run once from `c90e367` on 24 held-out simulated scans with [`scripts/numero_simulado.py`](scripts/numero_simulado.py), criteria fixed before measuring: **all four pass**. Points of the other arch go from 21.2 % to 0.6 % of the numbered ones (median) and to 0.9 % in the worst scan; the rule takes the number from at most 0.08 % of a scan's tooth points and 0.6 % of one tooth's; teeth flagged as too long go 266 → 51 of 320. A first version, which used the normal of the nearest vertex, passed three of the four on another 24 scans. What stays wrong is the neighbour's number, 8 % (median): it grows with the crowns the scan splits between two numbers. Simulated patients, not clinical validation. No contract change. |
| 2026-12-28 | 0.1.0 | **Tooth list for numbering scans with missing teeth.** `core_schemas.Denticion` (contract 1.7.0) states each tooth as present, absent, implant or not examined; it comes from a person or a report, never from a model. `scripts/denticion.py` builds it from the case's reports and says what a person still has to fill in. `segmentar_fdi.py --denticion` numbers with it (`analysis_agents.colocacion`) and alerts; `--solo-avisa` only alerts, and without `--denticion` nothing changes. The `dentition` block (source, whether a person reviewed it, areas without the list, conflicts, what was renumbered) goes to `fdi_<arcada>.json`, the gate and the `derived/seg_teeth` sidecar. `caso_completo.py` also warns when the report declares absent teeth and the scan was numbered without a list. Method chosen on 53 arches of [Poseidon3D](docs/research/dataset-poseidon3d.md) and measured once on the other 106, with the criteria fixed in `08b95f9` and the run from `8a2c244`. **All four pass**: quadrants with a gap where every present tooth carries its number go 33 → 56 of 68 (18 arches up, none down, p = 0.000004), 0 of 157 right quadrants break, and the alert fires in 34 of 35 wrong ones and 8 of 145 right ones. All 12 that stay wrong alert. Only barring the absent codes, the first idea, gives 45. Poseidon3D labels come mirrored left to right in 158 of 159 arches; `scripts/fetch_poseidon3d.py` swaps the side and removes the model base. Expert list and one orthodontic dataset; not clinical validation. |
| 2026-11-26 | 0.1.0 | **Specks carrying their tooth's code go back to unassigned** (§6.24 of the research note). Regenerating case B with C3, the gate reported FDI 13 and 26 on two instances. The scanner labels were whole teeth. The duplicates came from naming the CBCT by nearest crown: two specks of 97 and 45 Gaussians (0.6 % and 0.4 % of their tooth) sat just beyond the fusion distance (5.42 and 5.35 mm against 5.09). A second instance of a code smaller than a tenth of the largest one with that code (`DEFAULT_FRAGMENT_FRACTION`) is now dropped from `region_id` and declared at the gate with its size. The tenth comes from anatomy: the smallest permanent tooth is about a quarter of the largest. Two instances of similar size still go to review, and specks are never given to the neighbour. Criteria G1-G5 for one rerun of case B were fixed in `4b23406` and run once from it; all five pass. The duplicate warning is gone, and the same 13 codes are detected. 142 of 236,403 tooth Gaussians (0.06 %) are returned to unassigned, the rest of `region_id` is identical, and the registration is identical. This checks that the rule does only what it says, not that the CBCT numbering is right: there is no CBCT annotation. No contract change. |
| 2026-11-25 | 0.1.0 | **Small third molars go back to the gum by default** (§6.23 of the research note). `analysis_agents.identidad.quita_terceros_molares_pequenos` sends any 18, 28, 38 or 48 under 69 mm² (`AREA_MINIMA_TERCER_MOLAR_MM2`) back to gum before the clean-up. The threshold is the 5th percentile of the expert's third-molar area on the spent held-out sets, not tuned on the ghosts. The diagnosis on `reserva-4` showed C3's real third molars are 116 mm² or larger and its third-molar ghosts have a median of 50. Pre-registered and run from `ccc4e37`. It passed the gate on `reserva-4`, then was evaluated once on `reserva-5`, the last unseen Teeth3DS+ set, and **confirmed**: third-molar ghosts 71 → 21, all 30 real third molars kept, correctly numbered unchanged at 1,583 of 1,662, no crown damaged. With the filter, C3 passes all five §6.21 criteria against C2 there: correct 1,554 → 1,583 and ghosts 82 → 43. The §6.22 deviation is therefore no longer needed. `segmentar_fdi.py` applies it by default, and `--sin-filtro-terceros` turns it off. On the clinical case it removes the unannotated 0.4 mm² 18 both models added. Teeth3DS+ is now exhausted. Teeth3DS+ only, not clinical validation. No contract change. |
| 2026-11-25 | 0.1.0 | **C3 becomes the default checkpoint of `segmentar_fdi.py` by declared deviation, not by passing the criteria** (§6.22 of the research note). The project lead delegated the decision. The N2 failure on `reserva-4` stands. The trade accepted is 25 fewer shifted teeth, 26 fewer missing and 44 more correctly numbered, against 23 more ghosts, all third-molar codes on retromolar gum. A wrong number moves a report finding to the wrong tooth silently; an extra 8 at the back of the arch is visible. The condition was declared in `e081440` and checked once from it on the clinical maxillary case. C3 numbers the 14 annotated teeth as the blind line does, with no renumbering, none missing and none under 85 % of its crown, and adds the same unannotated 18 as C2. C2 stays available with `--checkpoint`. One clinical case, not clinical validation. No contract change. |
| 2026-11-25 | 0.1.0 | C3, C2's recipe retrained with the 180 spent held-out patients (§6.21 of the research note, `entrena_fdi_escaner.py --con-reservas-gastadas`). Diagnosis first: on the 400 spent arches C2's errors concentrate in the private-testing-set population, with shifts in quadrants missing a tooth and 224 of 288 ghosts carrying a third-molar code on gum behind the last molar. Pre-registered in `3f36c4c`, run from it and evaluated once on `reserva-4`, a fourth 60-patient held-out set fixed with `reserva-5` before download. **Negative under the fixed rule.** It passes the `dev` gate and four of five criteria on `reserva-4`: correctly numbered 1,551 → 1,595 of 1,635, no crown damaged, contact 0.169 → 0.186 mm, gum labelled tooth 0.245 → 0.251. Missing teeth go 28 → 2, shifted 77 → 52 and teeth bleeding into a neighbour 110 → 33. It fails N2: ghosts 103 → 126 against a limit of 116. Every added ghost carries a third-molar code. C3 now numbers 27 of 30 annotated third molars against 8, but also places an 8 on retromolar gum more often. C2 stays the default; adopting C3 anyway would be a declared deviation and is the project lead's call. `reserva-4` is spent, and only the closed `reserva-5` remains. Teeth3DS+ only, not clinical validation. No contract change. |
| 2026-11-24 | 0.1.0 | **`--margen-gingival propone` and `aplica` now compute `M10`** (§6.20 of the research note): `ancla_al_pliegue` with the crease bar at 2.0 (`frontera.FUERZA_PLIEGUE_PRUDENTE`), then `devuelve_anillos`. The project lead delegated the decision. The rule was pre-registered in `ce45fa0` and the check run once from that commit against the clinical maxillary case's blind line, on C2 with `O`. It passes both criteria: case median margin-to-line 0.14 mm against 0.10 for `M5`, within the 0.10 mm allowed, and no tooth below 85 % of its crown. The cost is declared: `M10` declines 17, 24 and 25, which `M5` moved, so the case p95 is 3.90 mm against 0.42 and gum labelled as tooth 11.3 % against 8.3 %. In exchange crown labelled as gum drops from 2.3 % to 0.6 %. The default stays `no`, and `aplica-experto` is unchanged. The sidecar's `gingival_margin` block names the method and counts the returned vertices; its per-tooth records describe the cut before the return. One case and one annotator, now spent for `M10` too: not clinical validation. No contract change. |
| 2026-11-24 | 0.1.0 | **`O` becomes the default frame of `segmentar_fdi.py`**, by the project lead's decision after its confirmation on `reserva-3` (§6.19). The occlusal sense now comes from the scan's open boundary (`analysis_agents.orientacion.marco_orientado`); where the boundary already lies below the centre the frame is the same as before. `--marco-canonico` restores the old behaviour to reproduce earlier figures, and the pose record now says which frame was used and whether the boundary flipped it. `--margen-gingival` is unchanged. Teeth3DS+ only, not clinical validation. No contract change. |
| 2026-11-24 | 0.1.0 | Upside-down arches and the crease row (§6.19 of the research note), pre-registered in `4bfd94a` and evaluated once on `reserva-3`, a third 60-patient held-out set fixed in `6e2f461` before download, from `54bf7fc`. **Both candidates confirmed.** `O`: `analysis_agents.orientacion.marco_orientado` takes the occlusal sense from the scan's open boundary, which always lies on the gum side, instead of trusting `marco_canonico`'s parabola fit. That fit canonicalised 10 of 840 Teeth3DS+ arches upside down, where C2 lost the whole arch; 21 of its 28 damaged crowns on `reserva-2` came from them. On `reserva-3` the rule flips exactly the one inverted arch, which a ratio threshold would have missed (0.61). With it, C2 numbers 1,556 of 1,648 teeth correctly against 1,543, loses no crown, and leaves 2 crowns newly below 85 % against B (limit 8). C2 passes K1-K6 against B there with or without `O`, for the first time on a held-out set. `M10`: `M8` followed by `frontera.devuelve_anillos`, which gives back the one ring of ceded vertices on the crease itself. 77 % of M8's added false gum lay within 0.25 mm of the expert's gum. On `reserva-3`, `M10` passes A1-A6 at full limits and with slack: false-gum rise +0.20 points against +0.90 for `M8`, 1 crown damaged, gum labelled as tooth 0.258 → 0.154. `fusion_agents.marco` is untouched; `analysis-agents` now depends on `fusion-agents`. `segmentar_fdi.py` keeps `marco_canonico` and `--margen-gingival` stays `no`; switching either on is the project lead's call. Teeth3DS+ only, not clinical validation. No contract change. |
| 2026-11-23 | 0.1.0 | `M8` taken to `reserva-2` as a declared deviation (§6.18 of the research note), decided by the project lead and written in `d41a559` before evaluating, run once from `bdb1645` (`benchmark_separacion.py margen --desviacion M8`). **`M8` passes A1-A6 at the full limits** on the 120 unseen arches: gum labelled as tooth 0.252 → 0.140, 1 of 1,672 crowns damaged, the margin closer to the expert's in 93 % of arches. The false-gum rise is +0.96 points against a limit of 1.0, so it would have failed the §6.17 slack again. In the same pass, C2 and D both fail K1-K6 against B: K5 with 28 and 24 crowns newly below 85 % (limit 8), and K4. D's crown advantage from `dev-privado` (1 against 10) does not replicate. `reserva-2` is now spent. `--margen-gingival` stays `no` and C2 stays the default; switching `M8` on is the project lead's call. Teeth3DS+ only, not clinical validation. No contract change. |
| 2026-11-23 | 0.1.0 | The crown/gum margin method on top of C2 (§6.17 of the research note), pre-registered in `4178bfe` and run from `eee3993` with no GPU (`benchmark_separacion.py margen`). The four existing variants of `ancla_al_pliegue` (`M5`, `M7`, `M8`, `M9`) run after C2 and the current clean-up, unchanged. **Negative under the fixed rule**: none passes A1-A6 with A3 at half its limit on both `dev` and `dev-privado`, so `reserva-2` was not evaluated. On C2 the method barely damages crowns: 1 of 1,657 with `M7` and 2 with `M8`, against 13 of 1,065 on the August model. Gum labelled as tooth drops from 0.255 to between 0.067 and 0.142. What stops it is the mean false-gum rise, +0.96 to +1.79 points on `dev-privado` against a slack limit of 0.5. With the full limits, `M8` passes A1-A6 on both sets; choosing it now would be a declared deviation and is left to the project lead. `--margen-gingival` stays `no`. No contract change. |
| 2026-11-23 | 0.1.0 | C2 with D as witness for lost crowns (§6.16 of the research note), pre-registered in `ba1d979` and run from `9e33e4c` with no GPU: `analysis_agents.testigo.rescata_coronas` fills, inside each D tooth of at least 39.0 mm² that C2 keeps under 85 % as tooth, the vertices C2 calls gum, and never removes tooth. **Negative**: on `dev-privado` damaged crowns drop 10 → 1, but the rule fires on 101 teeth in 57 arches, 63 of them because D's own gum overflow makes C2 look short. Ghosts go 95 → 109, gum labelled tooth 0.255 → 0.277, and correct 1,531 → 1,523, so it fails R1 and R2 on `dev-privado` and on `dev`. `reserva-2` was not evaluated. It now has one lock shared by `benchmark_separacion.py testigo` and `benchmark_identidad.py evalua`. Nothing in the agent changes. No contract change. |
| 2026-11-23 | 0.1.0 | Second C2 seed and resolution against data (§6.15 of the research note), pre-registered in `5886fb6` and run from `882ccb2`: C2-s1 (8,192 points, seed 1) and D (2,048 points, seed 0, otherwise C2), scored against B on `dev` and `dev-privado`. On `dev-privado` the numbering gain is all data: D numbers 1,531 of 1,657 teeth correctly, the same as C2. Separation comes from both: contact 0.86 → 0.32 mm from data, → 0.17 mm from 8,192-point chunks. The K5 damage is resolution's: 1 crown newly below 85 % with D against 10 with C2, seed noise 2. The seed moves the figures little but the verdict a lot: C2-s1 leaves 8 damaged crowns, at the limit, and passes K1-K6 there, while failing K4 on `dev` by one tooth. D passes K1-K6 on both sets, for information only, since `dev-privado` is spent. C2 stays the default; any change is the project lead's call and would need the unspent held-out set. Nothing in the agent changes. No contract change. |
| 2026-11-23 | 0.1.0 | Numbering from the first molar (§6.14 of the research note), dropped on training data before pre-registration: the v2 crop model gets the expert's position for only 31 % of the 103 teeth C2 shifts on `dev-privado`, and 59 of those sit in quadrants missing a tooth. Renumbering back from the first molar-sized instance, with a premolar/molar area threshold set on C2's instances in training arches (`benchmark_identidad.py areas --c2`), breaks 33 correct teeth and fixes 6 on those same arches. C2's gum overflow makes some premolars larger than the molar behind them. No evaluation set used. Nothing in the agent changes. No contract change. |
| 2026-11-23 | 0.1.0 | Verifier v3 (§6.13 of the research note), pre-registered in `92e865d` before any code, with no retraining: the v2 model abstains on an arch where it would reject more than half the instances, and does not judge instances under 39.0 mm² (`analysis_agents.identidad.verifica_v3`, `AREA_MINIMA_MM2`, half the median lower central incisor crown on training arches). The diagnosis behind it: two arches where C2 failed whole gave 10 of v2's 11 new missing teeth, and the correct teeth v2 lost were fragments. On `dev-privado` the abstention fires on exactly those two arches and none in `dev`. At τ = 0.3 missing stays 48, damaged crowns 4 and correct 1,531, so no criterion is worse than C2 alone. **Still negative**: ghosts 95 → 50 against a limit of 47, because 27 small ghosts fall under the size floor alongside the fragments it protects. At τ = 0.5 and 0.7 two correct teeth are lost. The new held-out set stays unspent. Nothing in the agent changes. No contract change. |
| 2026-11-22 | 0.1.0 | Verifier v2 (§6.12 of the research note), pre-registered in `888f49e` before any code: the crop model is retrained with C2's own training instances as positives, a gum-overflow augmentation up to 13 mm and crops from each instance's main connected component (`analysis_agents.identidad.componente_principal`). The diagnosis behind it held: the §6.11 verifier removed real teeth because C2 overflows the expert's tooth onto gum by 6.3 mm where it was trained on 1 mm. On `dev-privado` the v2 verifier at τ = 0.3 removes no full correctly numbered tooth (25 before), ghosts 95 → 18, missing 48 → 59 and damaged crowns 13. **Still negative**: V2, V3 and V4 fail at every τ (limits 56 missing, 8 crowns, 1,531 correct), so the new held-out set was not evaluated and stays unspent. What remains is fragments, and six whole teeth C2 numbered with the contralateral code, which the model rejects. Nothing in the agent changes. No contract change. |
| 2026-11-22 | 0.1.0 | **C2 becomes the default checkpoint of `segmentar_fdi.py`, by the project lead's decision, not by passing the criteria.** On the 120 held-out arches it still fails the K5 damage clause (10 teeth newly below 85 % of their crown against a limit of 8), and that result is not rewritten. The trade accepted is 1,365 → 1,531 of 1,657 teeth correctly numbered, contact 0.86 → 0.17 mm and margin median 2.23 → 0.96 mm, measured with `--referencias-entrenamiento 18`. The August checkpoint stays available with `--checkpoint`; the benchmarks keep naming their baseline explicitly, so no earlier figure changes. Labels stay Layer 3 and `investigational`. No contract change. |
| 2026-11-22 | 0.1.0 | Per-tooth identity (§6.11 of the research note), pre-registered in `4038be6` before any code: a crop model ([`scripts/entrena_pieza.py`](scripts/entrena_pieza.py)) looks at each C2 instance at mesh resolution, and either drops it to gum when `p(tooth) < τ` (E1) or renumbers each quadrant in order (E2), scored by [`scripts/benchmark_identidad.py`](scripts/benchmark_identidad.py). Selection ran on the spent held-out set, renamed `dev-privado`. **Both fail there, so the new 60-patient held-out set was not evaluated.** E1 removes 87 of 95 ghosts at the lowest τ but also 31 correctly numbered full-size teeth (missing 48 → 84). E2 cannot undo C2's shifts: the crop model gets the expert's position for 89 % of the teeth C2 numbers right and for only 32 % of those it shifts. A reversed midline order in the upper arch was found and fixed on `dev-privado` before the final selection. Nothing in the agent changes; C2 stays opt-in. No contract change. |
| 2026-11-20 | 0.1.0 | Tooth separation: on `dev`, 165 of 520 teeth cede or take more than 10 % of their area to a neighbour, and the interproximal boundary sits 0.75 mm from the expert's. The cause hypothesised is resolution: the model reads 2,048-point chunks, about 2 mm apart. [`scripts/entrena_fdi_escaner.py`](scripts/entrena_fdi_escaner.py) retrains the same Point Transformer with larger chunks, rotation augmentation and 300 more Teeth3DS+ patients, with resumable training. A new metric, `margen_metricas.separacion_interproximal`, measures it, and a 60-patient held-out set from the challenge's private test set is versioned before download. On `dev`, the 8,192-point candidate with ±15° rotation passes the six criteria pre-registered in [`scripts/benchmark_separacion.py`](scripts/benchmark_separacion.py): contact 0.75 → 0.16 mm, bleeding teeth 165 → 19, correctly numbered 498 → 508. On the 120 held-out arches, evaluated once, it fails one clause: contact 0.86 → 0.17 mm, bleeding teeth 789 → 103 of 1,657 and correctly numbered 1,365 → 1,531, but 10 teeth newly fall below 85 % of their crown, against a 0.5 % limit (8). So it does **not** become the default and stays opt-in (`--checkpoint`). On the clinical cases, unadjusted, it numbers case A's 14 annotated teeth correctly and adds an unconfirmed third molar in each case. `segmentar_fdi.py` reads the chunk size from the checkpoint. No contract change. |
| 2026-11-10 | 0.1.0 | `--margen-gingival aplica-experto`: the crease bar drops to the expert's 5th percentile (`analysis_agents.frontera.umbrales_de_pliegue`), only when every labelled tooth is maxillary. Tested once on the clinical upper arch at the project lead's request, declared as the deciding test: teeth 11 and 12 go from 3.54 and 4.14 mm to 0.22 and 0.15 mm from the blind line, no crown below 98 %, 22 still declined. Confirming it needs a new blind annotation. Default stays `no`. No contract change. |
| 2026-11-10 | 0.1.0 | Third margin attempt, for the teeth the method declines: on `dev` they are 193 of 544 and carry almost all the remaining error (median 2.16 mm against 0.08 for moved teeth). `M9` accepts a crease as clear as the expert's own 5th percentile; with criteria fixed beforehand against `M5`, it brings 41 declined teeth from 1.57 to 0.12 mm but damages 5 of 520 crowns against a 0.5 % limit, so it is not applied and the annotators' lines were not used. No contract change. |
| 2026-11-09 | 0.1.0 | Second attempt at the margin method's over-trim: two gentler variants of `ancla_al_pliegue` were added to the benchmark with a selection rule fixed before running them. Neither met it on `dev`, so `eval` was not touched. On the clinical case, against a periodontist's blind margin line, the method as shipped brings the margin from 3.53 to 0.19 mm with no tooth losing over 6% of its crown, against 0.15 mm between the two annotations. One case and one annotator, so the method stays off by default. No contract change. |
| 2026-11-09 | 0.1.0 | `segmentar_fdi.py` can canonicalise against several references (`--referencia` repeatable, `--referencias-entrenamiento N`) and vote per vertex among the three most confident segmentations (`analysis_agents.pose_votada`), recording each reference's confidence. Scored once on 80 held-out arches with [`scripts/benchmark_pose.py`](scripts/benchmark_pose.py): 979 of 1065 teeth correctly numbered against a median of 896 with one reference, but 38 short of the native Teeth3DS+ pose, so **three of six pre-registered criteria fail**. On the clinical case it numbers 12 of 14 teeth as the reviewed curves, none shifted, against 7 and 4 with the August reference. Opt-in. No contract change. |
| 2026-11-09 | 0.1.0 | The benchmark measures tooth **identity** apart from the margin (protocol 2): each predicted label is classed as correct, shifted (and whether to the neighbour), ghost on gum or extra fragment, and expert teeth nobody claims are counted as missing. Cached predictions now keep the per-vertex log-probabilities, regenerated identically. Baseline on 40 `dev` arches: 22 of 520 labels carry another tooth's number, 21 of them the neighbour's, 24 ghosts sit in 14 arches, and 21 of 40 arches come out perfect. No contract change. |
| 2026-11-03 | 0.1.0 | `puntua_margen.py` on the first real Slicer files: two of fourteen lines enclosed nothing because the scan joins touching crowns above the contact point, and four lines landed on a neighbour the pipeline numbers differently. Lines are now closed jointly with shared regions split by geodesic proximity, and each line is paired with the predicted tooth it overlaps most, with renumbering declared. No contract change. |
| 2026-10-13 | 0.1.0 | [`scripts/puntua_margen.py`](scripts/puntua_margen.py) scores a case's crown-gum margin against closed curves a person traces on the scan in 3D Slicer, one per tooth, per [the margin-line protocol](docs/spec/uos-protocolo-margen-gingival.md): signed margin-to-line distance per tooth, the benchmark's overflow and over-trim rates against the region each line encloses, and line-to-line distance between two annotations as the floor of the measurement. It rejects lines that do not lie on the mesh instead of guessing the LPS/RAS convention. **No annotation exists yet**; when one does it will measure one case and one or two annotators, not clinical validity. No contract change. |
| 2026-10-13 | 0.1.0 | `ancla_al_pliegue`: one arch-wide minimum cut that moves each crown's margin to the cervical crease and leaves a tooth untouched where it finds none. On 80 held-out Teeth3DS+ arches, run once, gum labelled as tooth drops from 45% to 11% and the margin from 2.42 to 0.17 mm from the expert's. **It fails one of six pre-registered criteria**: crown labelled as gum rises 1.51 points against a limit of 1.0, and 13 of 1065 teeth lose over 15% of their crown against a limit of 1%. So it ships **off by default** behind `--margen-gingival {no,propone,aplica}`; its per-tooth records reach the review gate and the `gingival_margin` block of the `derived/seg_teeth` sidecar. No contract change. |
| 2026-10-13 | 0.1.0 | A versioned benchmark, [`scripts/benchmark_margen.py`](scripts/benchmark_margen.py), scores boundary methods against Teeth3DS+ expert labels on patients the model never saw, with overflow and over-trim reported separately. Baseline on 40 held-out arches: 45% of expert gum is labelled tooth, the current clean-up chain moves the margin from 2.08 to 2.38 mm away from the expert's, and `recorta_al_cuello` improves the mean while leaving 21 of 520 teeth with under 85% of their crown. No contract change. |
| 2026-08-25 | 0.1.0 | `quita_motas` and iterative filling: tooth specks in the gum drop from 692 to 311 and gum holes in crowns from 3,299 to 1,048. No contract change. |
| 2026-08-25 | 0.1.0 | `afina_fronteras`: the boundary between adjacent teeth is no longer blurred (308 → 92 mm² of area with two teeth on the same face). And the per-tooth apical trim is withdrawn: measured, the axis taken from the CBCT comes out 60° off the real one because the cloud drags bone along. No contract change. |
| 2026-08-24 | 0.1.0 | `absorbe_islas`: tiny teeth embedded inside another stop seeding a ghost tooth in the CBCT. No contract change. |
| 2026-08-06 | 0.1.0 | Initial registration. `analysis-agents` package with its base contract; point → tooth aggregation over `tooth-aggregation`; `region_id` persisted as an additive artifact; wired into `IngestionPipeline.fuse()` between the two fusion stages. |

---

### Bite measurement — `analysis_agents.mordida` (a function, not an agent)

| Field | Value |
|---|---|
| **Location** | `packages/analysis-agents/src/analysis_agents/mordida.py` · [`scripts/mordida.py`](scripts/mordida.py) |
| **Status** | Overjet in use. Overbite is computed but **not given**: it did not meet its criterion |
| **Pipeline phase** | 3 · Analysis. It runs apart, on the two numbered arches; `caso_completo.py --mordida` adds the result to the case |
| **Intended use** | [draft 0.2](docs/spec/uos-uso-previsto-v0.2.md) of the intended-use sheet |

> **Overjet**, how far the upper incisors stick out in front of the lower ones, in millimetres, from a
> patient's two arches scanned in occlusion.

- **Everything comes from the numbered teeth**, never from the file's axes, which each scanner
  writes its own way: the occlusal plane from the tooth tips of both arches, the right side from the
  16-26, 46-36 pairs. 11 and 21 are cut into half-millimetre slices and each is measured against
  whatever lower tooth is in front of it, whatever its number.
- **Output:** one `core_schemas.Medida` in `TwinSnapshot.medidas`, `inferred`, with the numbering
  checkpoint as model, the weakest of the four central incisors as confidence and its `error`.
  `normal_min` and `normal_max` stay empty: in the contract they are the range a report prints, and here
  there is no report. In a `.uos` it lands in `derived/`, layer 3, and it stays out of the viewer
  package, which cannot say it is inferred. `caso_completo.py` refuses a file that was not measured on
  the case's own scan.
- **It does not measure, and says why**, when both upper central incisors are missing, an arch has
  fewer than six teeth, the numbering of either arch has its sides swapped, the arches do not touch or
  the molars of one sink more than 1.5 mm into the other. <!--const:ATRAVIESAN_MAXIMO_MM-->
- **It asks for review** when the numbering confidence is below 0.7, only one incisor could be measured <!--const:DEFAULT_HITL_THRESHOLD-->
  or 11 and 21 differ by more than 1.5 mm. <!--const:DISTINTOS_MM-->
- ⚠️ **The declared error is precision, not accuracy**: the furthest the value moves when only one
  incisor or one arch's plane is used. With a single incisor it is unknown, and it says so. No
  clinician's millimetres exist to compare with. It travels with the value (`error`, of kind
  `precision`), and without a number when it is unknown.
- ⚠️ **It needs the arches seated as the patient bites.** With the lower one 2 mm forward or back it
  always gives a number, 2 mm wrong, and nothing warns.
- ⚠️ **It cannot tell primary incisors from permanent ones**: not for use while a patient still has
  them.
- **It does not diagnose.** Molar class, crossbite, midline, curve of Spee and Bolton are out of
  scope.

**How it was judged.** [Bite2Text](docs/research/dataset-bite2text.md) has no millimetres, only what two
clinicians wrote: reduced, normal or increased. Method, word limits and criterion were fixed before
measuring 376 cases that played no part in designing it, run once: the program had to agree with the
clinicians (κ) no more than 0.10 below what they agree with each other, at the lower limit of the
difference. Full result in [the note](docs/research/mordida.md).

| | κ with each clinician | κ between them | Lower limit | Above −0.10? |
|---|---|---:|---:|---|
| Overjet | 0.72 and 0.74 | 0.71 | −0.027 | **Yes** |
| Overbite | 0.63 and 0.67 | 0.75 | −0.155 | **No** |

Overbite misses one way: in 128 of its 150 disagreements it says more than the clinician. That points to
word limits set on only 80 cases. The same rule on the 456 cases already used calls normal 1 to 3.5 mm,
and not 0.5 to 3, so that is what the code says now. It proves nothing, because those limits come from the
cases they are checked against: overbite stays off until it is judged once on 282 cases whose bite nobody
has looked at, with [the criterion already fixed](docs/research/mordida.md#9-segundo-intento-del-solapamiento).

**Change history**

| Date | Change |
|---|---|
| 2027-01-01 | New limits for the overbite words, 1 to 3.5 mm, from the 456 cases already used, and a second test with its cases and its criterion fixed before opening any of them. Overbite is still not given, and the overjet does not change. |
| 2027-01-01 | The error travels in a field of its own (`Medida.error`, contract 1.10.0), which says that it is precision, or that it is not known. Until now it was only in the sentence next to the value. What is measured does not change. |
| 2026-12-31 | Initial registration: overjet and overbite from the two numbered arches, judged once with the criterion fixed in `fd1c743` and the method in `b2972a7`. Overjet passes and is given; overbite fails and is not. |

---

### Analysis agents (`planned` stubs)

Clinical pipeline agents **not yet implemented**. They are registered here as design
*stubs* (intended roles and contracts) to close Task 3 of the multi-agent architecture
issue. Their high-level design lives in
[`docs/architecture/multi-agent-pipeline.md`](docs/architecture/multi-agent-pipeline.md).
All of them **consume and enrich** a `TwinSnapshot` through `packages/core-schemas` —
they never go back to the raw file — and leave their own `Provenance`.

| Agent | Status | Phase | Intended role | Input → output | Human-in-the-loop |
|---|---|---|---|---|---|
| `pathology-agent` | `planned` | Analysis · clinical findings | Flag possible pathology (σ density, colour, geometry) as **candidate findings for clinical review**. | `TwinSnapshot` → `RegionalObservation` with candidate findings (not a diagnosis) | **Yes** — clinically sensitive |
| `clinical-poc-agent` | `planned` (PoC) | Analysis · proof of concept | A basic visual metric: inflammation from gum colour and the gum-tooth gap. | `TwinSnapshot` → text report (log) | Yes |

> **Design boundary:** these stubs have **no** MCP tools, permissions or final
> delegation rules yet; those will be detailed on implementation, each with its full
> card (like `research-agent`) and, where appropriate, its ADR. Registering them now
> fixes their **role and contract**, not their implementation.

> **Clinical and regulatory framing (important).** The human-in-the-loop analysis agents
> (`pathology-agent`, `clinical-poc-agent`, and any clinically sensitive measurement such
> as the gum↔bone **periodontal phenotype**) produce **candidate findings and
> measurements for clinician review**, with traceable `Provenance` — they **do not issue
> a diagnosis** and do not replace clinical judgement. This is **investigational /
> demonstrator use**, and keeping it that way leaves the system **outside** the medical
> device (SaMD) category. The moment an output is declared "diagnostic" or a clinician
> relies on it to treat, it enters regulated territory (EU **MDR** / **FDA**) — outside
> the scope of this phase.

**Ingestion agents:** `cbct-agent`, `mesh-agent` and `report-agent` are already
`active` — full card in the [previous section](#ingestion-agents--mesh-agent--cbct-agent--report-agent).
The `image-agent` (2D photo) is the **`IngestionPipeline`'s 4th modality**: it ingests
JPG/PNG/HEIC, **discards the EXIF** (privacy) and stores the pixels as an artifact.
It is the only **0..N** modality (one acquisition brings several photos, 5 in Bite2Text),
so the orchestrator ingests each photo and the `TwinSnapshot` collects them in
**`image_refs: list[str]`** (pre-fusion appearance, like `surface_ref`). It does not
reconstruct 3D from a photo — that is fusion — but it leaves the appearance ready and
traceable. Ingestion contract detail in the
[multi-agent pipeline](docs/architecture/multi-agent-pipeline.md#2-tarea-1--contratos-de-ingesta).

---

### `export-agent` — Export agent (mesh regeneration)

| Field | Value |
|---|---|
| **Location** | `packages/export-agents/` (`stl.py` · `base.py`) |
| **Version** | `0.1.0` |
| **Status** | `active` |
| **Pipeline phase** | 6 · Export (the contract → file boundary) |
| **Common contract** | `ExportOutput` + `BaseExportAgent` in `export_agents/base.py` |
| **Orchestrator** | `IngestionPipeline.exportar(result, destino)` fires the three channels |
| **Decisions** | [Pipeline §5](docs/architecture/multi-agent-pipeline.md#5-tarea-4--formato-y-pipeline-de-exportación) · [ADR 001](docs/architecture/001-digital-twin-core-schemas.md) (*fail-loud* refs) · [ADR 004 §2.2](docs/architecture/004-fusion.md) (invertible `transform`) |

> **Why it is a fourth family and not a loose function.** It is the **only** one that
> writes output files, just as ingestion is the only one that reads input files. And its
> output does not fit the others: `FusionOutput` and `AnalysisOutput` return an enriched
> `TwinSnapshot`, and an exporter **enriches nothing** — it returns a file and a
> measurement of how closely it resembles what went in.

**Role / Purpose**

> It closes the **reversibility** loop: ingestion turned the scanner's mesh into a
> contract and this agent returns it to a file, with the **reconstruction error
> measured** rather than promised. It is the phase that turns the brief's metric ("mesh
> error < 0.1 mm") into something checked on every run.

| Agent | Input | What it produces | What it does not do | Brain |
|---|---|---|---|---|
| `export-agent` | `TwinSnapshot` + output path | **Binary STL** from `surface_ref` + `max_deviation_mm` and `mean_deviation_mm` measured by re-reading the file | does not mesh the Gaussian field; does not modify the twin; does not write to the store | deterministic |
| `field-export-agent` | `TwinSnapshot` + output path | **Binary PLY** from `gaussian_field_ref`, in the twin's frame or in CBCT millimetres | does not invent colour or opacity; does not convert to INRIA's splat format | deterministic |
| `render-export-agent` | `TwinSnapshot` + directory | **Multi-view PNG** by Beer-Lambert + the cycle's `psnr_db` / `ssim` | does not rasterise splats; does not reproduce the intraoral photographs | deterministic |

> The **metadata channel** (the `TwinSnapshot` to JSON) deliberately has no agent: it is
> Pydantic's `model_dump()`. Wrapping a one-line call in a failure contract that cannot
> fail would be ceremony, not design.

**Tools and permissions** (typed code, **no** MCP and no tool calling)

| Resource | Permissions | Notes |
|---|---|---|
| `TwinSnapshot` (in memory) | read | Never goes back to the raw file. |
| Artifact store | **read** | Through the `SurfaceStore` `Protocol`, which **only declares `load`**: an exporter not writing to the store is not a promise in prose, it is something the type does not let you express. |
| Output file (STL) | write | **Atomic** write (temporary + `replace`): a half-written STL must not be left where someone could mistake it for the good one. |
| Quarantine directory | write | Only `acquisition_id` + traceback; **never** geometry or clinical content. |

**Generated outputs**

```
ExportOutput
  ├─ status          : ModalityStatus (ok/missing/failed) — ALWAYS present
  ├─ path            : Path | None      — the file written
  ├─ format · frame  : 'stl' · 'source' | 'twin'
  ├─ n_vertices · n_faces
  ├─ max_deviation_mm: float | None     — MEASURED, by re-reading the file (the brief's metric)
  ├─ hitl_reasons    : list[str]        — empty = no review needed
  └─ latency_s, quarantine_ref, detail
```

**Delegation rules**

- **Fail-loud, never fail-fast**: like the other three families, it does not raise. A
  dangling reference, an out-of-range face or an impossible destination come back as
  `status=FAILED` + `detail` and go to quarantine.
- **Human-in-the-loop**: the agent does **not** decide whether the file is delivered. It
  emits `hitl_reasons` (`DEFAULT_HITL_THRESHOLD = 0.7`) and the caller decides.
- **Read-only over the twin**: it does not mutate the snapshot or rewrite artifacts. If an
  export could rewrite the blob it exports, the faithful copy of the surface — the
  `mesh-agent`'s guardrail — would stop being faithful at the first round trip.

**Specific rules**

- 🔒 **Geometry comes from `surface_ref`, never from the Gaussian field.** The
  `mesh-agent` stores the source surface as-is (`float64` + full topology) so that a
  faithful copy exists; the round trip's only error is the one the **format** imposes
  (`float32`). Measured on a real Teeth3DS+ scan (110,804 vertices, an 86 mm arch):
  **3.8·10⁻⁶ mm**, four orders of magnitude below the budget, with the export taking
  0.07 s. Getting the mesh out of the volume by *marching cubes* would be **a different
  thing**: it is measured
  ([`scripts/resolucion_modalidades.py`](scripts/resolucion_modalidades.py)) that the
  isosurface is only well defined where the gradient is strong — enamel, 364 HU/voxel —
  and that over trabecular bone the area **does not exist** as a magnitude. A snapshot
  with no mesh declares itself `MISSING`; it is not "rescued" by interpolating.
- ⚠️ **The deviation is measured by re-reading the file, not by estimating.** An estimate
  of the `float32` error survives an endianness or vertex-order bug intact; a re-read does
  not. And with no measurement `within_budget` is `False`: an exporter that does not
  verify cannot claim it meets the 0.1 mm.
- **Two reference frames, made explicit.** `frame="source"` (the default) writes the mesh
  as it came in — that is the one that measures reversibility; `frame="twin"` applies the
  `RigidTransform` recorded by geometric fusion to superimpose it on the CBCT. Asking for
  `twin` on a snapshot that never went through fusion **fails by declaring**: the
  alternative would be handing over the mesh in the scanner's frame while passing it off
  as the CBCT's.
- **A partial snapshot does not reach export quietly** (ADR 001). The exporter is the last
  point where that can be said, and it says it twice: in `hitl_reasons` and **inside the
  file itself**, stamping `PARCIAL` into the STL's 80-byte header alongside the
  `acquisition_id`. That is traceability which survives someone copying the file out of
  the system, where there is no longer any `Provenance` to consult.
- **What the format cannot carry is declared, not faked.** The STL is "bare": no
  per-vertex colour, no per-vertex normals and no shared topology. The twin's
  `color_superficie` does not fit in the file and stays alive in `surface_ref`.

**Change history**

| Date | Version | Change |
|---|---|---|
| 2026-08-13 | 0.1.0 | Initial registration. `export-agents` package with its base contract (`ExportOutput` · `BaseExportAgent` · `SurfaceStore`), mesh regeneration to binary STL from `surface_ref`, verification by re-reading against the 0.1 mm budget, export in the scanner's frame or the twin's, and declaration of a partial snapshot in the file header. |
| 2026-08-17 | 0.1.0 | `mean_deviation_mm` alongside the maximum: it is the round trip's **Chamfer**, computed over the known correspondence (vertex *i* re-read against vertex *i*) and not by nearest neighbour, which would hide a permutation. And the deviation becomes a **per-vertex Euclidean distance** instead of a maximum per-coordinate error: a 1 mm diagonal displacement is √3 ≈ 1.73 mm, and measuring per coordinate reported it as 1.0. |

---

### `field-export-agent` — Gaussian field export

| Field | Value |
|---|---|
| **Location** | `packages/export-agents/` (`field.py` · `base.py`) |
| **Version** | `0.1.0` |
| **Status** | `active` |
| **Pipeline phase** | 6 · Export (the contract → file boundary) |
| **Common contract** | `ExportOutput` + `BaseExportAgent` |
| **Orchestrator** | `IngestionPipeline.exportar(result, destino)` |

**Role / Purpose**

> It materialises what the scanner **cannot see**: the interior the CBCT seeded.
> The mesh channel returns the measured surface; this one returns the volume.

**Specific rules**

- ⚠️ **The PLY is not a 3D Gaussian Splatting `.ply`, and that is deliberate.** INRIA's
  convention stores `opacity` and spherical harmonics `f_dc_*` — colour and transparency.
  This field has `density` (σₙ, Beer-Lambert attenuation) and a CBCT **does not measure
  colour**. Giving it that header would make it openable in any splat viewer, which would
  paint an invented colour over a physical magnitude: worse than not opening it. What
  colour a density field is painted in is a product decision and remains pending the
  render-engine ADR.
- 🔒 **`origin` and `hu_range` travel in the artifact, not in `Provenance`.** The
  `cbct-agent` centres the field (`centers -= mundo.mean(0)`) and normalises density to
  `[0, 1]`. Until 2026-08-17 the offset **was discarded**, which made the field
  irreversible: it depends on the data, so no version of the agent recomputes it. It was
  not put into `Provenance` because `transform` already means geometric fusion's alignment
  (ADR 004) and reusing it would collide, and because the schema declares the snapshot
  **self-contained**: what makes a blob reversible travels with it.
- **Asking for `frame="cbct"` on an artifact with no `origin` fails by declaring** and
  says a re-ingestion is needed. Handing it over centred while passing it off as CBCT
  coordinates would displace everything measured on top of it, and look fine doing it.
- **Positions are written in `double`, not `float32`.** That way `max_deviation_mm` comes
  out **exactly 0** and the verification measures *bugs* — endianness, property order, a
  miscomputed stride — rather than the format's rounding, which would hide a small one. A
  conventional splat uses float32; here the measurement is what matters.
- **Both frames come from the data, not from the caller.** Unlike `frame="twin"` in the
  mesh channel — which applies `Provenance.transform`, written by registering against
  whatever the caller passes as `target`, with the pipeline not fixing that frame — here
  both are defined by arrays in the artifact itself. Closing that hole belongs to the
  inter-agent protocol, not to an exporter.
- **`region_id` is written if the field comes segmented, and only then.** It is the
  per-Gaussian FDI label the `segmentation-agent` produces, i.e. the only thing the
  pipeline knows about anatomy; dropping it on export left the PLY with correct geometry
  and **mute about its content**, forcing a re-segmentation of something already computed.
  A column of zeros is not written when it is missing: in the agent's convention `0` means
  "unassigned", which is a different claim from "nobody has segmented it yet".

**Change history**

| Date | Version | Change |
|---|---|---|
| 2027-01-01 | 0.1.0 | The header says `grey_range`, and not `hu_range`, for the range that undoes the normalisation: a CBCT is not calibrated in HU. |
| 2026-08-17 | 0.1.0 | Initial registration. Out of `planned`: binary PLY with the properties the field **has**, two frames (`twin` centred / `cbct` in real millimetres), reversibility measured by re-reading, and `densidad_a_hu` to undo the normalisation. It required the `cbct-agent` to start storing `origin` and `hu_range`. |
| 2026-08-17 | 0.1.0 | `region_id` (optional `short` property) travels to the PLY when the field is segmented. It surfaced when segmentation was tied into the end-to-end run: both stages passed their tests separately and the label was lost exactly between them. |

---

### `render-export-agent` — Multi-view render of the field

| Field | Value |
|---|---|
| **Location** | `packages/export-agents/` (`render.py` · `base.py`) |
| **Version** | `0.1.1` |
| **Status** | `active` |
| **Pipeline phase** | 6 · Export (the contract → file boundary) |
| **Common contract** | `ExportOutput` + `BaseExportAgent` |
| **Orchestrator** | `IngestionPipeline.exportar(result, destino)`; `render=False` skips it |

**Role / Purpose**

> It turns the field into something a person can **look at and approve**. It is the
> channel that makes the twin's interior reviewable, and the one that closes the brief's
> metric for what is not measured in millimetres.

**Specific rules**

- ⚠️ **These are not the intraoral photographs.** They are renders of the twin. Only
  appearance samples of the originals were kept (`image_refs`), so there is nothing to
  compare them against and we do not pretend there is: what is measured is the *twin →
  file → render* cycle, with `psnr_db` and `ssim`.
- **It does not rasterise splats: it composites by Beer-Lambert.** A 3DGS rasteriser
  mixes colour with `alpha blending`, which depends on order. `density` **is not
  opacity**, and its corresponding integral, `I = exp(−∫σ ds)`, is additive in optical
  depth and therefore **order-independent**. That is not about efficiency: it makes the
  render deterministic without depth sorting, and turns it into a synthetic radiograph
  rather than an invented photograph.
- ⚠️ **Mass is deposited, not amplitude.** Evaluating τ at the pixel centre — the obvious
  approach — produces aliasing, not an image: with `s = 0.15 mm` and ~0.7 mm pixels the
  centre falls more than 4σ from almost every Gaussian. And clamping σ to half a pixel to
  cover that inflates the amplitude: measured on `histora`, peak τ went from 34 at 256 px
  to **226** at 128 px, i.e. the image depended on detector size. Mass is deposited with a
  normalised profile and divided by the pixel area; there is a regression test.
- **Views are named by angle, never by anatomy** (`az090_el+00`). An axis's anatomical
  meaning depends on how the scanner writes the DICOM, and in this project assuming it
  rather than reading it went wrong three times on the same patient. A name like
  `az090_el+00` cannot lie; `occlusal` can.
- ⚠️ **The PLY's frame is READ from its header, not inferred from the data.** The verifier
  re-centred by subtracting the cloud's centroid, which was exact *while* `origin` was the
  mean — the `cbct-agent` writes it that way. The `gaussian-engine` fits ellipsoids to the
  density and **moves** the centroid: measured, `[0.04, −1.84, 3.97]` mm. That harmless
  subtraction became a 4.4 mm translation over an 87 mm scene and the cycle fell to
  **14.3 dB** against a budget of 40, silently and with good-looking images. Now
  `comment frame twin|cbct` is read from the header, which the exporter already wrote and
  nobody read; a PLY that does not declare its frame is an **error**, not a default case.
  It is the same rule as the view names: what the file says is not assumed.
- **The framing is common to every view.** If each image picked its own, two renders of
  the same field would not be comparable pixel by pixel and SSIM would be measuring the
  framing; besides, one view could crop what another shows.
- **Both PSNR and SSIM are returned, not one.** They measure different things: PSNR
  averages per-pixel error and is fooled by a global brightness shift, SSIM compares local
  structure. Measured on a smooth image, a 10-level bias and noise of the same energy give
  almost identical PSNR and SSIM of 0.99 versus 0.57.

**Change history**

| Date | Version | Change |
|---|---|---|
| 2026-08-17 | 0.1.0 | Initial registration. Multi-view Beer-Lambert render, byte-for-byte reproducible, with the cycle's PSNR/SSIM against the exported PLY and budgets `RENDER_PSNR_BUDGET_DB = 40` / `RENDER_SSIM_BUDGET = 0.99`. | <!--const:RENDER_PSNR_BUDGET_DB--> <!--const:RENDER_SSIM_BUDGET-->
| 2026-08-24 | 0.1.1 | The verifier **reads** the frame from the PLY header instead of re-centring by the centroid. The inference was only exact while `origin` was the mean; with the fitted field the cycle fell to 14.3 dB. Verified on the real case: from 14.3 dB to **exact**. |

---

### `composite-export-agent` — CBCT teeth + scanner gum

| Field | Value |
|---|---|
| **Location** | `packages/export-agents/` (`compuesto.py` · `base.py`) |
| **Version** | `0.1.0` |
| **Status** | `active` |
| **Pipeline phase** | 6 · Export (the contract → file boundary) |
| **Common contract** | `ExportOutput` + `BaseExportAgent` |
| **Orchestrator** | `IngestionPipeline.exportar(...)`; with no scanner or no registration only the field comes out, and it says so |

**Role / Purpose**

> The model the project is after: each modality contributes the one thing it knows how to
> measure and none is worth anything alone. The **CBCT** sees below the gingival margin —
> it is the only thing that gives the root — but its soft-tissue surface is noise at
> 0.30 mm voxels; the **intraoral scanner** measures gum to tens of microns and sees
> nothing below the margin. Separately they are a tooth with no gum and a gum with
> truncated teeth.

**Why it is needed and why what existed was not enough.** The `field-export-agent`'s PLY
already carried the teeth with their `region_id`, so it looked done. It was not: **the gum
was never written**. The script that claimed to produce it counted the gum vertices,
announced them in a comment inside the file itself — `compuesto dientes-CBCT + encia-IOS` —
and then emitted `element vertex 498407`, exactly the size of the CBCT field and not one
point more. The comment was true about the intention and false about the content.

**Specific rules**

- ⚠️ **The gum enters with `density = 0.0`, and that is a declaration, not a value.** A
  scanner vertex carries no radiological attenuation: the IOS measures shape, not density.
  Giving it a plausible σ would make it indistinguishable from a Gaussian measured in the
  CBCT, and anyone later projecting the field would be integrating a number nobody
  measured.
- **It stays next to the `.uos` and does not go inside.** The container already carries the teeth of the
  CBCT in the field and the surface of the scan in the mesh, each with its tooth codes.
- ⚠️ **Every Gaussian declares its `origen`** (`0` = CBCT, measured density; `1` = IOS,
  measured shape). A composite that does not distinguish its two halves lies by omission,
  and this is what lets the viewer channel split them into layers.
- **The gum's scale comes from the mesh's real spacing**, not from a constant: an
  intraoral scanner has a very different resolution from the CBCT, and using the volume's
  σ would give a gum that is either pixelated or bloated. It is measured as the median
  nearest-neighbour distance, which is that cloud's natural σ.
- **What was just written gets re-read**, like the other channels, and here with more
  reason: the composite mixes two sources with different frames, so a fit error between
  them is exactly what a round-trip number catches and a visual inspection does not.

**Change history**

| Date | Version | Change |
|---|---|---|
| 2026-08-18 | 0.1.0 | Initial registration. CBCT + IOS composite in one PLY, with `origen` per Gaussian, `density = 0` declared for the gum and its σ measured from the mesh's spacing. |

---

### `composite-mesh-export-agent` — The printable arch and one tooth per file

| Field | Value |
|---|---|
| **Location** | `packages/export-agents/` (`malla_compuesta.py` · `solido.py` · `anatomia.py` · `compuesto.py` · `stl.py` · `base.py`) |
| **Version** | `0.4.0` |
| **Status** | `active` |
| **Pipeline phase** | 6 · Export (the contract → file boundary) |
| **Common contract** | `ExportOutput` + `BaseExportAgent` |
| **Orchestrator** | `IngestionPipeline.exportar(..., etiquetas_ios=...)`; with no scanner, no registration or no segmentation it returns `MISSING` and says which one is absent |

**2026-09-30 correction.** Each STL has a SHA-256-bound `.provenance.json` companion mapping triangle ranges to scanner geometry, synthetic closure or reconstructed root. `ExportOutput.sidecars` lists companions separately from per-tooth STL `paths`. They must be kept together; this does not validate anatomy or accompany a physical print.

**Role / Purpose**

> This is the exporter that justifies the twin, which is why it is worth saying first what
> it is **not**. The other channels return what came in: the `export-agent` reconstructs
> the STL from `surface_ref` with format-level error, and that proves the container is
> **honest**, not that the twin is useful. A clinician who only wants to print the arch
> they scanned already has their file. What they do not have, and no machine gives them,
> is **a tooth with its root**.

**Two outputs, and the difference between them is a clinical decision, not a technical
one.** The **arch** comes out as the scanner measured it, **without roots and closed as a
solid with a flat base**: a study model or a guide sits on a base, and fifteen dangling
roots prevent that. Each **tooth** goes in its own file with a measured crown and a
reconstructed root, which does get printed — planning a complex extraction, an impacted
canine, a teaching model — and rests on the crown.

**Specific rules**

- ⚠️ **The arch is CLOSED, because an intraoral scan is a shell** — it measures the
  surface the camera sees, with no interior and no floor. It looks fine on screen (it bit
  us once already: the palate came out as a black hole because only the front face was
  painted) and it does not print, because a slicer needs to know what is inside. See
  `solido`.
- ⚠️ **The base is perpendicular to the OCCLUSAL axis — the direction the tooth bites in —
  and goes to the opposite end.** Not to the file's Z, which is whatever the machine had
  and means nothing; and above all **not to the superior axis**: in a maxilla they are
  opposites, and confusing them gives you not a tilted model but an inverted one. Measured:
  with the superior axis the plane fell at −9.82 mm when the crowns reached −7.82, so the
  skirt came down in front of the teeth and wrapped them in a box. The axis is measured
  from the scan's own FDI codes, and **without them the shell is delivered with a
  declaration** rather than inventing a vertical.
- ⚠️ **A body with no ENAMEL is not a tooth, however much it looks like one.** The
  pipeline once exported a "28" on a real case with a tooth's size (19.4 mm), a tooth's
  shape and the same separation from its neighbour as two adjacent molars: it was the
  maxillary tuberosity. What gives it away is density — the fourteen real teeth gave
  p95 = 1.000 exactly and the intruder 0.747, a hair above the 0.710 of unlabelled bone.
  It is checked **before** reconstructing: reconstructing first would produce an STL with
  a tooth's name made of jaw.
- **It declares rather than trims when a root is longer than its type admits.** Trimming
  would turn the apex into an assumption, and measuring root length on top of it would be
  measuring what was assumed. The warning is grouped into one line rather than twelve:
  noise is how a gate gets disabled.
- ⚠️ **A printed tooth carries no header, and no file fixes that.** Everything this agent
  declares about the reconstructor disappears the moment the object leaves the printer:
  whoever holds it sees a root without knowing it is inferred. That is why reconstructed
  geometry goes ONLY into the per-tooth files, which somebody asks for deliberately, and
  never into what gets printed by default.
- ⚠️ **It is not marching cubes, and not out of preference.** The twin's field is a cloud
  of Gaussians with covariance, not a voxel volume: meshing by isosurface would require
  rasterising it to a grid first, i.e. throwing the representation away. And it is measured
  in `scripts/resolucion_modalidades.py` that over trabecular bone the isosurface's area
  **does not exist as a magnitude**.
- ⚠️ **Per tooth, never in bulk.** A global reconstruction would join neighbouring teeth
  where their alpha complexes touch and out would come a bar of fused teeth.
- ⚠️ **The crown comes from the SCANNER**, by cropping its mesh with the `region_id` the
  scan carries per vertex. Where both modalities see the same surface, the one that
  measures it to tens of microns wins, not the one with 0.4 mm voxels — the same rule as
  the `viewer-export-agent`. Without `etiquetas_ios` the tooth comes out with the root
  alone and **that is declared**, rather than filling in with the CBCT's crown.
- ⚠️ **What it declares as `max_deviation_mm` is the RECONSTRUCTOR's error, not the
  format's.** The STL's `float32` gives ~1e-5 mm, which would look excellent and would say
  nothing about the half of the file that may be wrong. The same method is measured **in
  the crown band**, where the scanner is the reference, and extrapolated to the root
  **declaring it as a hypothesis**: nothing else measures roots.
- ⚠️ **This channel does NOT count towards `PipelineResult.reversible`**, unlike the
  viewer. The others re-materialise what came in and their deviation measures the round
  trip; this one writes geometry that never came in, so its number answers a different
  question. Putting them together turned the run red over 0.37 mm of a surface nobody had
  measured before, while the channels that do promise reversibility gave 0.000000 mm.
- ⚠️ **Bias is declared separately from p95 and with a sign**, and the sign does NOT come
  from the mesh's normals: a normal points wherever its faces' winding says, which is a
  file convention and not anatomy. It comes from the tooth's own radial direction.
- **The bodies are not welded.** Stitching crown and root would require deciding where one
  ends and the other begins, which is exactly what this agent cannot answer.
- ⚠️ **It deletes files, and only its own.** A tooth that an earlier run left in the folder and this
  scan lacks goes, with its companion, if nobody has changed it since (its hash still matches) and it
  is from the same arch: a case's two arches are run one at a time into the same folder. The gate says
  what was deleted and what was left.
- **On synthetic data it returns `MISSING`, and that is correct:** `synthetic.write_case`
  generates a mesh and a field describing the same surface, i.e. a mouth with nothing under
  the gum.

**Change history**

| Date | Version | Change |
|---|---|---|
| 2026-12-31 | 0.4.0 | **The printable arch did not always come out closed, and its base faced inwards.** An edge that touches itself, as in scans with many small holes, was followed as one ring, and a face with two equal vertices counted an edge twice. Of 99 arches, 44 stayed open: the 36 that came from Poseidon3D and 8 of 60 from Bite2Text. In every arch the program closed, the skirt and the base faced inwards, so a slicer could take the outside for the inside, and the declared volume was wrong. Rings are now split where they touch and faces without surface are dropped: the 99 come out closed and facing outwards, also after joining vertices by position, as a slicer does. A scan that already brings flipped faces is sent to review, and so is one where a hole or a loose piece of more than 20 mm around was covered. A model that already comes with its base and a pinhole keeps its base: it was left standing on a needle. No contract change. |
| 2026-08-24 | 0.3.0 | The arch is closed as a solid with a flat base perpendicular to the **occlusal** axis (with the superior axis it came out inverted). Enamel guardrail: a body with no enamel crown is not exported as a tooth. And it is declared when a reconstructed root is longer than its type admits. |
| 2026-08-24 | 0.2.0 | The arch now comes out WITHOUT roots — it is what gets printed and a printed tooth carries no provenance — and the reconstructed geometry moves to one STL per tooth with its crown measured from the scanner. |
| 2026-08-24 | 0.1.0 | Initial registration. STL of the composite by alpha complex per tooth, with the reconstructor's error measured in the crown band and the bias declared with a sign. |

---

### `viewer-export-agent` — The package `dental-3dgs-viewer` opens

| Field | Value |
|---|---|
| **Location** | `packages/export-agents/` (`visor.py` · `anatomia.py` · `base.py`) |
| **Version** | `0.3.0` |
| **Status** | `active` |
| **Pipeline phase** | 6 · Export (the contract → file boundary) |
| **Common contract** | `ExportOutput` + `BaseExportAgent` |
| **Orchestrator** | `IngestionPipeline.exportar(...)`; receives the gate's reasons and the scanner's labels |

**Role / Purpose**

> It emits what a splat viewer needs to show the case: **N PLY files in the INRIA
> profile**, one per switchable layer, and a **JSON sidecar** with the clinical layer —
> teeth, findings, transcribed non-regional measurements, gate reasons — the per-Gaussian
> `region_id` and the measured framing.

**Why not our own viewer.** One was written, in raw WebGL, and withdrawn: it drew round
`gl.POINTS` of uniform size, which is not splatting but a point cloud with good
presentation. `dental-3dgs-viewer` already rasterises real splats, has a layer panel,
dimensions over the model and per-case framing.

**Specific rules**

- ⚠️ **The viewer's PLY is NOT the twin, and that line cannot be erased.** For a
  rasteriser to open it you have to give it three things the CBCT did not measure:

  | INRIA property | where it comes from | is it data? |
  |---|---|---|
  | `opacity` | `alfa = 1 − exp(−g·sigma)`, then logit | **no**: a visualisation gain |
  | `f_dc_*` | false colour by FDI code | **no**: a CBCT does not measure colour |
  | `scale_*` | `log(sigma_mm)` | yes, the same measurement on another scale |

  The first two are **declared in the file's own header** and the sidecar repeats the
  transfer function. The reversible twin is still the `field-export-agent`'s PLY, with
  uncapped `density` and scales in millimetres; this one is for looking at.
- ⚠️ **Crowns come from the SCANNER, not from the CBCT.** The scanner already brings the
  teeth separated and with an FDI code, at tens of microns and with no holes; the CBCT's
  field covers 51% of each tooth's volume, and unevenly. Showing the CBCT composite as if
  it were "the tooth" presents as complete something that is not. What the CBCT does
  contribute and the scanner cannot is the **root**, which goes in its own layer and is
  declared partial.
- ⚠️ **The ORBIT axis is measured, not written by hand.** The viewer rotates around its
  `cameraUp`, and that was a world axis eyeballed in its `config.ts` — `[0, 0, 1]`. When
  the arch's occlusal axis does not coincide with it, dragging the mouse does not turn the
  arch around: **it tips it over**, and there is no way to reach a tooth's buccal face. The
  sidecar now carries an `encuadre` block with the occlusal axis derived from the FDI
  labels (see `export_agents/anatomia.py`), and the `fov_grados` the distance was computed
  with, because with a different field of view it does not frame. **It is measured over the
  scanner's vertices and only those**: in the composite, `fdi == 0` includes the gum *and*
  the CBCT's bone and skull, and letting that in could invert the sign of the occlusal
  axis. With no labels nothing is invented and the gate says so.
- **Splat size and opacity come from the measured 3DGS regime**, not from what looks good:
  σ inflated to ~2.5 times the spacing left after decimation — without that the splats do
  not touch and the surface comes out full of holes — and α above the viewer's discard
  threshold (`5/255 = 0.0196`), which was throwing away 46% of the root and background
  splats.
- **One colour per tooth, stable across cases.** The hue comes from the FDI code multiplied
  by the golden angle, so the same tooth comes out the same colour in any case and any
  visit, with no table to maintain.
- **The patient's name does not travel**, neither in the PLY nor in the sidecar: the gate
  reasons have their paths stripped, the package's own files are named after the case's code and
  not after its folder, and a finding names its report by a hash, which identifies the file
  without identifying anyone.
- ⚠️ **A measurement a model proposed does not go in the sidecar.** The viewer shows the bare
  number, so it would read as if a clinician had written it. It travels only in the `.uos`, with its
  layer, confidence and source, and the gate says so.
- **The package is NOT reversible and declares it.** It is decimated on purpose, and its
  opacity and colour are interpretation. The reversible files are the twin's STL and PLY,
  with their measured deviation.

**Change history**

| Date | Version | Change |
|---|---|---|
| 2026-08-21 | 0.2.0 | Initial registration of the channel: layers switchable by provenance and anatomy, INRIA-profile PLY derived from the field, and a sidecar with the clinical layer and the per-Gaussian `region_id`. |
| 2026-12-31 | 0.3.0 | The first image and its axes are measured between pairs of teeth, so a wisdom tooth on one side only no longer turns them. |
| 2026-12-31 | 0.3.0 | Inferred measurements of the whole mouth stay out of the sidecar, where they looked like the report's own. |
| 2026-08-24 | 0.3.0 | Splat size and opacity tuned to the **measured 3DGS regime** — the previous α leaned on the viewer's discard threshold and threw away 46% of root and background — per-tooth colour stable across cases, and an `encuadre` block with the anatomical orbit axis. |

---

### `uos-export-agent` — The whole case as a UOS scene

| Field | Value |
|---|---|
| **Location** | `packages/uos/` (`agente.py` · `manifiesto.py` · `contenedor.py` · `validador.py` · `vistas.py` · `procedencia.py` · `volumen.py` · `escena.py` · `derivados.py` · `clinico.py` · `identificadores.py` · `ficha/` · `contradicciones/`) |
| **Version** | `0.28.0` |
| **Status** | `active` |
| **Pipeline phase** | 6 · Export (the contract → file boundary) |
| **Common contract** | `ExportOutput` + `BaseExportAgent` |
| **Orchestrator** | `IngestionPipeline.exportar(...)`; with no pseudonym it declares `FAILED`, with no mesh `MISSING` |

**Format 0.4 and maintainer.** Since 2026-12-11 the writer emits UOS 0.4: extensions `uos_*`,
payload schemas and `.gs.json` profiles `uos-*/x.y`, proposed media type
`application/vnd.uos+zip`, and `ash-seg-teeth` as the model name in `derived/`. Since 2027-01-01
the specification is maintained by its editor, who also holds the copyright; Apache 2.0 covers
document and implementation. Identifiers name the format, not its maintainer. A 0.3 container's
`histora_*` names are read as their 0.4 equivalents only when it declares `uos_version: "0.3"`, with
a warning; the writer never emits them (`uos.identificadores`).

**2026-09-30 correction.** Inferred regional findings are exported individually in `derived/` with layer 3 and model/source metadata. An unresolved source is explicit, warned by validation and added to human review. HU calibration defaults to unverified. Embedded DICOM hash mismatches fail even when UID and stored pixels match; originals remain external in this writer. Format validation also supports embedded payloads.

**Role / Purpose**

> The other five channels materialise **one** thing — the mesh, the field, the composite,
> the viewer package, the render. This one packages the whole case with its relations
> declared: which asset comes from which visit, which frame each one lives in and with what
> transform they align. It is the difference between delivering files and delivering a
> scene.

It implements the **UOS-Core** and **UOS-Vol** levels of the *Unified Oral Scene* v0.4 draft
spec: an **uncompressed** ZIP whose first physical entry is `manifest.json`, and which
**references intact native formats** rather than transcoding them. No existing format does
that — DICOM does not model Gaussians and does not transmit well over the web, glTF models
neither volumes nor clinical metadata, OpenUSD is foreign to the clinical ecosystem — and
that is why the container is our own and the validator can run over a file somebody else
wrote.

**Fidelity and separation (2026-10-02):** `uos_fidelity_provenance` 1.0 records per-asset losses, inherited unknown history, source lineage, scoped evidence, processing and repeatability. Computed representations use layer 2; its number does not prove reproducibility. Model-dependent appearance and segmentation-conditioned fitted geometry remain under `derived/`; the base mesh contains neither. `remove_inference` creates a validated successor with metadata and chain updated. Clinical eligibility, independent TRE and authenticated reviews require separate evidence.

**Coordinate frames (2026-10-07):** exporter 0.18.0 distinguishes the centred Gaussian field from the DICOM source frame. Its scanner registration composes the recorded field origin with the inverse ICP transform. Volume sidecars preserve nonuniform slice positions and warn against treating them as a regular MPR grid. Format version remains UOS 0.3.

**Specific rules**

- ⚠️ **It references, it does not transcode.** The scan, the CBCT, the photographs and the
  reports stay out, and the manifest names each one by the `sha256` of its bytes. What travels is
  computed from them and says so. The zero deviation it reports is **measured** — the container is
  re-read and the hash of everything inside recomputed — not asserted.
- **The visit date is the patient's, not the export's.** It comes from whoever runs the case
  (`--fecha-visita`) or from the CBCT's `StudyDate`, unless the header says that its dates were modified
  or it is 1 January, which is what tools that remove patient data leave. Without either, the day of the
  export goes in and the gate says so. The scan's own capture time stays `null`: an STL does not record
  it, and it can be from another day than the CBCT. The dates go in exact, and
  `deidentification.options` says so.
- ⚠️ **With no pseudonym it declares `FAILED`, and does NOT fall back to
  `acquisition_id`.** That identifier comes from the case directory's name, which in a real
  system carries the patient's name or their record number. A default pseudonym that turns
  out to be the identifiable datum is worse than having none, because `phi_state` would say
  `pseudonymized` and be lying.
- ⚠️ **No vendor filename travels inside.** Real ones carry identifiers: a scanner writes
  something like `0000 UpperJawScan.stl`, and that number is the clinic's for the case. Inside,
  everything is named by its role: `scene/scene.glb`, `scene/field.ply`, `derived/appearance.glb`.
  Traceability comes from the `sha256`, which is stronger than a name and identifies
  nobody. The review reasons are free text and cite the file that failed, so their paths are
  stripped before they enter (`export_agents.sin_rutas`).
- **The canonical frame is the SCANNER, not the CBCT**, and that inverts what the pipeline
  does. Here we work centred on the CBCT because that is where the Gaussian field lives;
  UOS makes the scanner the hub because it is a dental case's reference geometry — microns
  against 0.3 mm voxels. The inversion happens at the boundary and **is declared** as
  `reg.ct_to_ios`, with its matrix, its method and its error, rather than rewriting
  geometry. It is consistent with fusion annotating rather than transforming. ⚠️ The registration
  by the edge of each tooth (`crown_edge`) knows what is a crown from the codes the model gave. It is
  layer 2 and it stays when the inference is removed, because without it the CBCT has no place, and
  the note of the chain names it.
- **The views' anatomical axes are MEASURED, not assumed.** It is the same rule that
  governs the CBCT's apico-coronal axis, which is read from `ImagePositionPatient`. A
  scanner mesh brings no header saying so, so every direction comes from the FDI labels:
  *occlusal* from the gum towards the crowns, *right* from each tooth on the left to its pair
  on the other side (with fewer than two pairs, from quadrants 2 and 3 to 1 and 4), *anterior*
  perpendicular to both, towards the incisors. **With no
  labels there are no views and it says so**: naming the cloud's principal axes produces
  plausible and sometimes inverted names, and a view called "right buccal" that shows the
  left is worse than not having it. It is the same reason the `render-export-agent` names
  its own by angle.
- **Only ANNOTATED teeth get their own view.** One per labelled tooth would be sixteen
  equivalent entries; what makes a deep link useful is that it points where somebody
  looked. Teeth the report cites and the scanner does not bring are grouped into **one**
  warning, not one per tooth: the gate already carries one that explains the whole thing,
  and repeating it buries the reasons that appear only once.
- **A `.uos` is logically append-only.** Modifying is not editing: it is writing a new
  version of the manifest that points at the previous one's `sha256`. The authority is
  `prev_manifest_sha256`, inside the manifest; `provenance/chain.json` materialises it so
  it can be walked without opening every version. The validator checks that the chain and
  the manifests **tell the same story** — touching up a manifest, tearing out a link or
  pasting in another case's chain all invalidate.
- **Structured data lives only in the manifest.** `ExportOutput` is `extra="forbid"` and is
  shared by six channels: widening it with `n_assets` or `conformidad` would give two
  places where the same truth can diverge and would force the other five to carry fields
  they do not use.
- ⚠️ **The container carries the TWIN, not just the inputs.** For a while it carried the
  scanner's mesh, the photos and the DICOM — i.e. what the clinic already had — and the
  fitted Gaussian field stayed in a PLY next to it. That was a misreading of §1.1: it says
  UOS does not re-encode **source data**, and it names DICOM; §3.1 draws the mesh as a
  "converted STL". Today the field, the one fitted to it and the appearance travel. The composite
  stays next to the `.uos`: it was almost half of its weight, and everything in it is in the field
  and in the mesh, with their tooth codes.
- ⚠️ **Three Gaussian layers share a `kind`, so each carries a descriptor.** The field is
  density **measured** by the CBCT; the fitted one approximates it with fewer Gaussians; the
  appearance carries the pixels of the photographs or, without the network that reads them, one
  tone per third of each tooth, learned from renders. Without the
  `.gs.json` a consumer sees three `mesh_gs_scene` and cannot tell which one it may measure
  with. ⚠️ The first two have the same `density` column and it is not read the same way: in the field,
  the value of a voxel is that of its Gaussian, and adding its neighbours gives almost twice as much;
  in the fitted one, the value is the sum of all. The `density` block says which, and the grey range
  that undoes the normalisation, which is not in HU. The descriptor carries the contract's `esquema_campo`, which is what prevents the
  silent failure: the de facto 3DGS PLY uses `scale_0..2` with the same names and stores
  the **logarithm**; here they are linear millimetres, and a standard viewer would
  exponentiate our millimetres and render very good-looking garbage.
- **The scene is a binary glTF and the GS layers hang off it** (§5.2). The mesh's root node
  **is** the canonical frame and each Gaussian layer sits underneath with its `matrix`,
  which is the registration. ⚠️ glTF stores matrices **column-major** and the manifest
  row-major: confusing them does not blow up, it places the cloud rotated and mirrored. The
  appearance goes in a glTF of its own, `derived/appearance.glb`, with `KHR_gaussian_splatting`,
  ratified in September 2026. The
  measured field cannot, because its values are density and not opacity: it is a file inside the
  container, pointed at with `extras.uos_gs_uri`.
- ⚠️ **The teeth come out in their colour in any program.** The relief of the appearance makes the faces
  seen head-on 37 % lighter, so a program that drew the file as it was showed the teeth burnt to white.
  The writer divides degrees 0 and 1 by that factor and declares it in `color_gain`. Whoever reads the
  colour multiplies by it: the coloured mesh and the reuse of an archived appearance already do. The
  PLY next to the `.uos` does not change.
- **The original STL is declared as a `document`, not as a scene.** §7 says so. It stays
  declared for **provenance and layer**, not for resolution: a binary STL stores vertices as
  `float32` by definition, so converting back to `float32` for glTF loses *nothing* — the
  `float64` in `mesh-agent` is a widening of the data, not precision that was there. From an
  **OBJ**, which is decimal text with ~8 digits, the loss is real. The claim used to be that
  the conversion is lossy full stop, which was false for half the inputs (T-1).
- ⚠️ **Neither `extras.uos_fdi` nor `_REGION_ID` is emitted**, and outside Layer 3 the
  specification forbids both (§5.3). Our mesh does not come segmented: a model gives those
  codes. Baked into the scene, removing `derived/` would stop removing
  the inference and §9's hard rule breaks. The labels go in `derived/`, indexed by vertex
  — exact because the scene preserves the ingested mesh's ordering.

  This was violated between 0.4.0 and 0.5.0: the scene shipped split into one *primitive*
  per tooth, so that a third-party viewer could select teeth, and the manifest kept
  declaring it Layer 1. An external review of the specification flagged it as blocking
  (B-1) and it is reverted. **The price is real**: a foreign glTF viewer opens the
  container, draws the arch, and cannot select a tooth. Picking now requires `derived/`,
  which is the only way the three-plane separation is true rather than documented.
- ⚠️ **The DICOM series stays out and is declared WHOLE, slice by slice.** The manifest declares
  one `Part` per file, with its
  name and its hash. A hash of the whole set is not enough: that one says "this series does
  not add up", and these say **which** of the 397 slices. A container from another writer may carry
  the series, and then it is checked both ways — a slice
  that is inside and undeclared is as serious as a declared one that is missing, because it
  means the series coming out is not the one that went in. The directory's `sha256` is
  defined as the hash over sorted `name\0hash`, and **it is defined in the contract and not
  in the writer**: if the validator computed it differently, a valid container would come
  out invalid and nobody would know which of the two was right.
- **Slice names DO travel, and that is correct** even though elsewhere in the container it
  would not be: the ordering of a DICOM series is clinical data, and renaming them to
  `IM0001.dcm…` would describe a series nobody has. Erasing the patient
  from the headers does not erase them from a file name, so names with words that no device
  writes go to the gate. That covers every file in the folder, because all the names travel.
- ⚠️ **A series without `FrameOfReferenceUID` stays out, and the rest of the case ships.** It is
  how DICOM names a coordinate system, and a volume without it does not validate. Until
  2026-12-31 that one missing tag left the whole case without a container.
- ⚠️ **If some slice does not say where it is, or none says how big a pixel is, nothing from the CBCT
  travels**: neither the series nor a density field or a registration made from it. The gate and the
  note of the chain say which tag is missing, and the rest of the case ships. It is the rule with which
  the `cbct-agent` refuses the series (`cbct_agent.que_falta`), and `describe_series` refuses it too.
- **The volume's sidecar (§6.1) is read from the same bytes that are declared**, not from a
  derived copy computed earlier somewhere else. It exists so that a web viewer does not
  need a full DICOM parser just to know what it is getting, and it declares the frame and
  **nothing else about alignment**: the transform to the canonical frame lives in
  `registrations` and is not duplicated. Orientation is read from
  `ImageOrientationPatient`; if it is absent, the identity is declared and both the gate and the `note` of
  the sidecar say that it is assumed, because such a volume renders just as well and mirrored.
  `value_range` is measured over every slice, each with its own rescale: the DICOM tags with the smallest
  and the largest value describe one image. It is null only when the pixels cannot be read.
- ⚠️ **A series with identifiable data in its headers is not even declared.** The manifest asserts
  `phi_state: pseudonymized`, and that speaks for the originals too. A case that says it is
  pseudonymised and points at a series with
  the patient's name inside is **worse** than one declaring `identified`: whoever receives
  it trusts the field and does not open 397 headers to check. `PatientName`,
  `PatientBirthDate`, the institution, the physicians and the accession number are all
  checked; the volume stays out, the case drops to UOS-Core and the gate says **which tag**,
  never its value. `PatientID` is deliberately off the list: an anonymised export fills it
  with an opaque identifier, and demanding that it be empty would reject perfectly
  anonymous series.
- ⚠️ **With no registration, nothing from the CBCT travels and the rest of the case ships
  anyway**: neither the series nor the density field, fitted or not. Its frame would not
  connect to the canonical one, so a viewer would place it in the wrong spot with no way to
  detect it — worse than not carrying it. And killing the whole export over that would be
  disproportionate: the mesh, the photos and the views are fine. It is declared and the case
  drops to UOS-Core, inside the container too: in the review reasons and in the note of the
  chain. Until 2026-12-30 only the series stayed out: the field went in, the manifest did not
  validate, and the case wrote no container at all.
- **The clinical layer is OUR extension, and is declared as such.** The draft does not
  define per-tooth clinical attributes: its §9 sends them to FHIR's `Observation`, i.e. to a
  server, and then a standalone `.uos` cannot answer "what does the report say about the
  24?". It goes in `clinical/observations.json` with the 32 observations, the measurements
  that do not fit on a single tooth and the gate's reasons. **Layer 1 is the file's
  default, not a claim about its content**: it is the transcription of a report a person
  signed, and putting it in `derived/` would make it detachable.
  Every value carries its own `regulatory`, `derivation` and `confidence`; nothing floats
  over the tooth any more. How each value was extracted is stated by its `derivation` —
  `deterministic`, `inferred`, or `null`, which means **not declared** and is not the same
  as deterministic.

  ⚠️ **`confidence` is not how sure the extractor was.** It is the weakest link in the
  chain that attached a value to *this* tooth, and the segmenter's confidence in the FDI
  code dominates it — which is why a `deterministic` value legitimately arrives at 0.745.
  The file says so in its own `regulatory` block, because every reader that does not know
  reads it as a contradiction. Since a model sets it, removing the inference leaves it at `null`.
- ⚠️ **The colour of each tooth goes with the inference.** A program measures it on the photographs, but
  which pixels are of which tooth comes from the codes a model gave: it is layer 3 and travels in a
  `derived/clinical_NNN.json`, the same `color` block as before, without `confidence`, with the photograph
  and the labels as its source. In older containers it is in `clinical/observations.json`, as layer 2:
  `uos.clinico.tooth_colours` reads both places and `remove_inference` removes it from both. The shape
  of the scan says which tooth each pixel is of, and something else has to agree: the number that a
  network reads in the photo ([note](docs/research/fotos-sobre-el-escaneo.md); it did not pass its test and is off unless
  `--red-fotos` is given), which the sidecar then names, or, without it, the tooth that a person says the photo starts with
  ([note](docs/research/color-de-las-fotos.md)). The number of that tooth comes from a model, so a
  colour is stored only when the scan was numbered with the patient's tooth list, the two agree on that
  side and the gate does not ask to check its numbers; otherwise the model is painted with it and the
  gate says why.
- **A measurement carries its error, and of which kind it is.** `measurements[].error`
  (`core_schemas.MeasurementError`) is `precision`, how much the value changes when measured another way,
  or `accuracy`, how far it is from an independent reference. With `value: null` it was tried and is not
  known; with no `error`, nobody declared one. This agent copies it and works out none.
- ⚠️ **What a person corrected in the labels is not the model's.** `derived/seg_teeth.meta.json` says in
  `model_output` whether they are the ones the model wrote, and in `corrections`, tooth by tooth, who
  corrected the border (a role, never a name), when, from what and how many vertices. With neither, nobody
  has declared it. They stay in `derived/`, layer 3: a corrected border does not turn the rest into a
  measurement.
- ⚠️ **What a person fills in travels apart, in `clinical/record.json`** (extension `uos_record`,
  [ADR 007](docs/architecture/007-ficha-completa.md)). `exportar(..., ficha=...)` takes a
  `uos.ficha.Record`; without one the container comes out as before. Every answer is a
  `core_schemas.RecordEntry` with one of four states, checked against the catalogue
  (`ficha/campos.csv`). What the case already knows fills the blanks as `author: software`: the tooth
  list, the findings a pattern transcribed and that a CBCT is one. A caries is not filled in where the
  tooth is on record as missing or as an implant: the report that saw it may be from before the tooth
  was lost. A JPG may be a photograph or a radiograph, so somebody has to say it. Where the person
  disagrees, their answer travels and the gate says so. What a model proposed stays in `derived/`.
- **A gap never stops the writer.** The container is also the clinic's own record. Every gap travels
  as a `notice` that says whether it blocks or warns, and what blocks, or could not be checked, also
  goes to the review gate. While a notice blocks, or free text is unreviewed, the container is not
  `UOS-Distributable`; sending it is a person's decision. A record with no `purpose` carries no
  `notices`, because nobody has looked at what it lacks, and it is not either. An answer that does not fit the catalogue,
  or that names a file that is not in the case, does stop it, and the error names the field and never
  the value: it is written to quarantine. File names do not travel: a file is named by the `uri` of
  its asset. A record written under other sign conventions is rejected, not relabelled. An
  implant's serial number or UDI makes the case `identified`. It stores what the clinician writes and
  computes no stage, grade or risk.
- ⚠️ **It says where the sources disagree, and picks no winner** (`contradicciones/`,
  [ADR 008](docs/architecture/008-contradicciones.md)). After writing, it compares the reports, what a
  model read in them, the record, the tooth list, the scan and the CBCT inside the `.uos`, with the
  closed table `reglas.csv`. Each line of the gate says what every source states, its path and its
  layer; a contradiction the `semantic-fusion-agent` or the tooth-list check already gave in full is
  not repeated. About whether a tooth is there, what a model sees only warns, and so does an older
  report about a tooth that a later source says is gone, or one that gives as absent a canine or a
  wisdom tooth, which may come in late. An implant, a bridge, a dated extraction, a primary tooth or,
  in a child, the year of birth noted in the record explains the difference and silences it.
  `scripts/contradicciones.py` repeats the check for whoever receives the case.
- **The manifest declares its extensions** (`extensions`, `extensions_used`,
  `extensions_required`), and this **was not in the draft we started from**: it is our proposal, copied from glTF,
  which UOS leans on. Without it, an outside reader ignores what we added **without
  realising it is ignoring it**, and an open format becomes one only its issuer can read in
  full. ⚠️ **Nothing of ours goes in `required`**: everything we add adds information, and a
  conforming viewer must be able to open the case without understanding any of it. There is
  a test by that name so that if something ever lands there, it is deliberate and visible.
- **The `fhir_map` declares the resource TYPE, not a reference.** The spec's example writes
  `ImagingStudy/is-9911`, i.e. a resource that exists on a specific server; this case has
  not been through any PMS and there is no identifier to cite. Inventing one would make a
  connector try to resolve it. What is true today is asserted — `Media` for the photos,
  `ImagingStudy` for the volume, `DocumentReference` for the mesh and for the whole `.uos` —
  and `resource` stays empty.
- **Layer 3 lives in `derived/` and only there.** That is what makes it possible to detach
  the AI module by deleting a directory and its manifest entries, and to distribute the case
  in jurisdictions where it is not enabled. The validator checks it both ways.
- **What travels is in English**, like the format: descriptors, notes and sidecars. The reasons for
  review and the names of the views are in Spanish, because the clinic reads them.

**What is NOT there, said so nobody assumes otherwise**

- The **signals** — the `UOS-Sig` level. There is no T-Scan and nothing to record yet.
- The **rendering** of the Gaussians in the reference viewer: step 3 of §11.2. The scene
  already declares them; the rasteriser is missing.
- The **Ed25519 signatures**. It is not the code that is missing: it is deciding which key
  signs — the issuing clinic, the platform, or both — and where it lives. Signing with an
  invented key would give a `.uos` that *looks* signed, which is worse than one declaring it
  is not. The validator warns if it finds `provenance/signatures/` so as not to ignore them
  silently.

**Change history**

| Date | Version | Change |
|---|---|---|
| 2027-01-02 | 0.28.0 | **A second reading of the specification.** Another 27 findings by a language model, all of them so; the 23 of the first were solved. The writer always puts in `clinical/observations.json` why the case has to be reviewed, also when there is no report, and the note of the volume says it when the orientation was assumed. `value_range` uses the rescale of each slice. A CBCT that does not say where its slices are, or how big a pixel is, stays out, and so do its density field and its registration: 1 mm was taken instead. A record with no `purpose` does not carry an empty `notices`, which would say that nothing is missing. The validator looks at more: a CBCT that is only referenced agrees with its slices (7); what is under `derived/` does not say layer 1 or 2, and a `confidence` goes from 0 to 1 (17d); what is made from layer 3 is layer 3 (17c); a scene is in the unit of its frame (20). It follows what moves each layer of the scene down from the root (17m), and it no longer rejects a scene whose positions are mixed with its normals (17j). It warns when something that travels does not say its layer (17n), when a layer does not hang from the mesh (17w), and when the clinical layer is in a version it does not know (17d). A record without `notices` is not `UOS-Distributable`. Four more containers in the conformance bench, 50 in all. The example patient and the other 46 give the same result. Format version and published schemas unchanged. |
| 2027-01-02 | 0.28.0 | **The pixels of the photographs are off by default.** Measured once in 120 patients from `78ddaf75`, with [the criteria fixed beforehand](docs/research/fotos-sobre-el-escaneo.md): it meets three of five. 539 of 599 photographs give colour and the edges fall where they should, but 2 of them coloured teeth that were not theirs, one probably mirrored in an almost symmetric arch and one where the scan is numbered differently. `caso_completo.py` only does it with `--red-fotos`, and then the gate asks to check each photo. This agent does not change, nor the contract or the format. |
| 2027-01-02 | 0.27.0 | **The appearance layer can carry the pixels of the photographs**, and not one tone per third of a tooth (`gaussian_engine.apariencia_foto`). A network that learned from [IOP-Compass](docs/research/dataset-iop-compass.md) outlines the teeth of each photo, and their shape says where it was taken from. Its descriptor names that network with its hash and says that nothing was trained, and the PLY header counts the photographs used. The sidecar of each tooth's colour names it too. Without the network, whose weights are not published, or if it fails, everything is as before and the gate says so. How it will be measured is [written beforehand](docs/research/fotos-sobre-el-escaneo.md). No contract or format change. |
| 2027-01-02 | 0.26.0 | **What a reading of the specification found.** A language model that knew nothing of the project read it whole: 23 findings, all of them so. The sidecar of every layer-3 asset now has `model.version`, `model.weights_sha256`, `regulatory` and `generated`, with `null` for what is not known. The `side` of a measurement is `left`, `right` or `both`; the `A` of an occlusion report stays `null`, because it can mean "both" or "anterior". The record of losses is layer 2. `remove_inference` also sets the `confidence` of each tooth to `null`, because the model that numbers them sets it, and the chain says so; that of a measurement stays. The writer refuses an entry name that is absolute, has `..` or is not ASCII. The validator looks at all of it: names of entries (17g), the first byte of the file (1), dates, times and versions (4), a model's value in `clinical/` that does not say its layer (17d), a registration without `operator` (16, 17c) and a sidecar that leaves something out (17f, a warning). Four more containers in the conformance bench, 46 in all. The example patient and the other 42 give the same result. Format version and published schemas unchanged. |
| 2027-01-02 | 0.26.0 | **The container says more about itself.** The saved views name the appearance (`gs`) when there is one: they asked for an id it no longer has. The manifest gives the Series and Study UIDs of the CBCT, which were only in its sidecar, and `deidentification` says that they are the original ones (`RetainUIDs`). The tooth codes of the appearance name the version of their model, and not only its hash. Older containers are read as before. Format version and published schemas unchanged. |
| 2027-01-02 | 0.25.0 | **The grey range of a CBCT is the one of the whole series.** When the slices declared their smallest and largest value, the volume sidecar took those of the first slice, which may be nothing but air. Now it is always measured over every slice. And the validator always says that it read a newer minor version as its own, not only when it found fields it did not know. And the next version of a case says when it was written and with what, which it copied from the one before. No contract change. |
| 2027-01-02 | 0.25.0 | **A scan in PLY says it is one.** The original does not travel and has no name, so its `media_type` is the only thing that says what it is, and for a PLY it said `application/octet-stream`. It is now `model/ply`; PLY has no registered type. Format version and published schemas unchanged. |
| 2027-01-01 | 0.24.0 | **What came out of [testing the specification again](docs/research/lector-independiente.md#lo-que-se-ha-arreglado-después) is fixed.** A CBCT that travels inside shows the face too: a pseudonymised container that does not say it was cleaned is no longer valid (17e). Also errors now: splats without one of their five required attributes (17i), and a tooth code that is not text or a wrong layer inside `alternatives` (17d). A view with `time_cursor_s` and a fidelity record with its sources in another order are no longer rejected. In what this agent writes, an OBJ and a text report no longer say they are an STL and a PDF, and the overjet names the scan it was measured on. Format version and published schemas unchanged. |
| 2027-01-01 | 0.23.0 | **The tooth codes of the CBCT name their model and their scan.** `derived/seg_gaussians.field` said `weights_sha256: null` although the runner knew which model had marked the teeth, and it did not say that each point takes the number of the crown next to it in the scan. Now it names those weights, and `asset.seg_teeth` is one of its sources. Older containers are read as before. |
| 2027-01-01 | 0.23.0 | **The validator looks at more of what the specification asks for.** A reader [written with the specification alone](docs/research/lector-independiente.md) rejected a container of the conformance bench that we took for valid, and it was right: a registration came from a frame that nobody declares. That is now an error (15). So are a repeated key or asset id in the manifest (4), a source that is no asset of the case, also when its id does not start with `asset.` (17f), an undeclared `clinical/observations.json` (17g) and a layer of the scene with no `matrix` that needs one (17m). `17m` no longer rejects a registration declared the other way round or in two steps. Two new warnings: `17v`, ids and references of the manifest, and `17w`, a layer that is not what its descriptor says. `quarantined` is treated as `identified`. The specification answers the 40 questions that reader left. What this agent writes does not change, and neither do the format version and the published schemas. |
| 2027-01-01 | 0.23.0 | **The face rule counts the fitted field too.** Check `17e` let a container with only that layer call itself pseudonymised, because it looked for layers that said they were measured. Now any Gaussian layer with a `density` column counts, even if its descriptor does not say so. What this agent writes does not change: it already declared those cases `identified`. |
| 2027-01-01 | 0.23.0 | **Each layer says what it is.** An outside review opened a container and found layers that said of themselves what they were not. The colour of each tooth depends on the model that numbers them: it goes from `clinical/observations.json`, layer 2, to `derived/`, layer 3, and is removed with the inference. The `density` block says how a layer is read, and the fitted field no longer gives its columns as measured. The composite stays out, which takes off almost half of the weight. `color_gain`: the teeth come out in their colour in any program. Without inference, the chain names the registrations that used tooth codes. Checks `17t` and `17u`, and two containers with Gaussians in the conformance bench. Older containers are read as before. Format version and published schemas unchanged. |
| 2027-01-01 | 0.22.0 | **The error of a measurement, and who corrected the border of a tooth.** Two optional blocks: `measurements[].error`, and `model_output` with `corrections` in `derived/seg_teeth.meta.json`. Before, the error was lost on export and the model got the credit for what a person had corrected. Checks `17r` and `17s` reject what does not fit: a negative error, a kind that does not exist, a tooth that is not in the labels. Four more containers in the conformance bench. The format stays at 0.4, `uos-clinical` at 2.0 and the published schemas as they were: the previous reader opens these cases and skips the keys it does not know, and with a new version of the payload it would have refused them. Contract 1.9.0 → 1.10.0. |
| 2027-01-01 | 0.21.0 | **No caries in the record of a tooth that is gone.** With an old report that sees a caries in the 36 and a new one that gives the 36 as missing, the program filled both blanks, and the record said there was a caries in a tooth that is not there. Now it is not filled in when the person, the tooth list or another report says the tooth is missing or an implant. What the old report says still travels in the clinical layer. No contract change. |
| 2027-01-01 | 0.21.0 | **A tooth with no measured colour is painted with the median of the patient's measured teeth**, not with a general tone taken from the light pixels of the photographs, which looked whiter than its neighbours. It is still not that tooth's colour: the file header, the review gate and the clinical layer say so as before. No contract change. |
| 2026-12-31 | 0.21.0 | **The visit is dated when it happened.** `visits[].date` and every `acquisition.time` carried the day of the export. They now come from `--fecha-visita` or the CBCT's `StudyDate`; the scan's time is `null`. No contract change. |
| 2026-12-31 | 0.21.0 | **The frontal view looks from the front even when a wisdom tooth is on one side only.** The right side was measured between the centres of the two whole sides, so a 28 without an 18 turned every named view: 6.2° in a real case and 6.5° in a simulated one. The cameras now measure it between pairs of teeth, 11 and 21, 12 and 22 (`export_agents.anatomia.de_frente`). The registration keeps the frame it was measured with. No contract change. |
| 2026-12-31 | 0.21.0 | **The colour layer says which model numbered it.** `derived/seg_gaussians.appearance` copies the scanner's FDI codes and always left `weights_sha256` null, so the viewer said "weights not declared" when a tooth was selected. The runner now stores the hash with the appearance, and the sidecar names the segmenter. A reused appearance keeps the hash of the labels it carries, or none. No contract change. |
| 2026-12-31 | 0.21.0 | **`observed` is `null` when the report does not say its date.** It carried the date of the report's file, which is often the day somebody copied it. And the colour of a tooth the report talks about no longer takes the report's date: it is measured on the photographs, and they carry none. Contract 1.9.0; format version unchanged, and the containers already written are read as before. |
| 2026-12-31 | 0.21.0 | **Contradictions between the sources of a case** (`uos.contradicciones`), compared inside the written container and sent to the review gate; `scripts/contradicciones.py` prints them. Twenty-two rules in a CSV table, seven of which block. It replaces the line that completing the record wrote whenever a tooth's status differed from the report or the list, even when an implant or a bridge explained it. Closes architecture decision D4. No contract or format change. Measured on invented mouths with criteria fixed beforehand, twice: an independent review found clean cases that it blocked, so the program was fixed, the benchmark made harder and the run repeated with new seeds. All seven criteria are met: the 2,225 seeded contradictions come out as they should and none of the 2,000 consistent cases warns ([the note](docs/research/contradicciones-entre-fuentes.md)). No real case used and no dentist has reviewed the tables. |
| 2026-12-31 | 0.21.0 | **A reminder no longer travels inside another notice.** With `request_type`, `work_type` or `work_teeth` blank, the `unchecked` notice about it carried the text of a rule that asks for no field, such as the reminder about pregnancy, which must not travel. Now only rules that ask for fields leave something `unchecked`, and the specification says so. No contract change. |
| 2026-12-31 | 0.20.0 | **The registration says how it was computed.** `registrations[].method` said `icp_surface` whatever had registered the scan. It now says `icp_surface`, `icp_slices`, `icp_anatomical` or `crown_edge`, taken from the fusion report. The field was already free text, so the contract does not change. |
| 2026-12-31 | 0.20.0 | **A broken container is reported, and the manifest agrees with the record.** The validator ended in an exception on a cut file, a changed byte or a JSON of another shape, and skipped without a word a clinical layer or a GLB it could not read. Each is now an error of the check that could not run, and it never quotes the content. A registration matrix that is not rigid, two entries with the same name and labels that index an asset nobody declares are errors too, and a `.ply` layer without its descriptor costs `UOS-Distributable`. Check 8 also runs when the originals are only referenced. What the dental record says of an image goes into its `projection`, which called everything an intraoral photograph. In a folder that already holds the container of another patient, or one made with another key, nothing is written: the export fails and says so. No contract change. |
| 2026-12-31 | 0.20.0 | **Measurements lost their confidence and their source.** A value that belongs to no tooth (occlusion indices, the bite) travelled without `confidence`, and without `source_ref` when it came from more than one file. The clinical layer now writes both: `confidence`, and `source_refs` with every hash when there are several, which is what `uos.consulta` already read. No contract change. |
| 2026-12-31 | 0.20.0 | **The dental record.** `clinical/record.json` (`uos-record/1.0`, extension `uos_record`, not required) holds why the patient came, health, teeth, gum, diagnoses, treatments and the laboratory order. The fields, codes, rules and sources are CSV tables in `ficha/`; `uos.ficha.falta` says what blocks and what warns for each `purpose_of_use`; both travel in `notices`, and a blocking one, or unreviewed free text, takes the container out of `UOS-Distributable`. Validator check `17p` rejects a record that does not fit the catalogue, and one with an implant's serial number in a container that is not `identified`. `scripts/ficha.py` writes a template and lists what is missing; `caso_completo.py --ficha` exports it. `purpose_of_use` is declared only when the patient's consent covers it. The record's JSON Schema is generated by code and not published, because the tag that serves the published ones cannot move. The lists are a proposal nobody clinical has reviewed. Contract 1.7.0 → 1.8.0; format version unchanged. |
| 2026-12-31 | 0.19.0 | **One missing DICOM tag left a case without its container.** A series without `FrameOfReferenceUID` made the manifest fail its own validation, and the mesh, the photographs, the report and the density field were lost with it. The series now stays out, and the gate and the note of the chain say why. It is read from any slice that has it, not only from the first. File names in the DICOM folder with words that no device writes are now sent to the gate: they travel in `parts[]`, and a de-identified header says nothing about them. The path of the artifact store is also stripped from the reasons that travel. A `DICOMDIR` in the folder is no longer taken for a slice: it left the case without a container too. No contract change. |
| 2026-12-30 | 0.19.0 | **A case with a scan and a CBCT nobody had registered wrote no container.** The series stayed out, as this card says, but the density field went in with a frame that connects to nothing and the manifest did not validate. Now nothing from the CBCT travels without a registration, and both the gate and the container say what stayed out; if that leaves neither a mesh nor Gaussians, there is no container and the agent answers `MISSING`. An export that does not validate no longer overwrites the previous container. Each layer's descriptor now comes from its own file: the fitted field declares the `region_id` column a segmented case carries, the composite declares the occupancy threshold its profile requires (§5.3), an INRIA PLY is described as appearance and not as a density field, the appearance is described as the glTF stores it, its colour is what the file says it is, and a layer whose file says it is not in millimetres stays out. The two real containers were missing one or both of the first two. **And the patient's name could still travel**: a review reason cites the file that failed, with its path, and those reasons go inside. An unreadable photograph put the case folder's name into a container that declared itself pseudonymised, and so did a broken chain in the previous one. Paths and file names are now stripped from the reasons that travel. No contract change. |
| 2026-12-28 | 0.19.0 | **Every container declared the same patient.** The clinical runner never passed a patient and the pipeline had a default, so the containers of two different people carried the same `subject.pseudonym`. The pseudonym now comes from the DICOM `PatientID` (`cbct-agent`) or from `caso_completo.py --paciente`, an erased `PatientID` does not count, and without one no `.uos` is written. Two more on the same subject: the case folder's name, often the patient's, went in clear text into the PLY headers inside the container and unsalted into `case_id`, and is now a salted code; and `sal_publica` makes the container say so when the salt is the development one, which is public. Containers written before this have to be exported again. No format change. |
| 2026-12-11 | 0.19.0 | **The format's identifiers stop naming a company: UOS 0.4.** Version 0.3 named its extensions `histora_*` and its profiles `histora-*/x.y` after the trademark of a company that does not use this code, so a reader would take the format for theirs. They become `uos_clinical`, `uos_clinical_inference`, `uos_gs_measured`, `uos_reversible`, `uos-clinical/2.0`, `uos-clinical-inference/1.0`, `uos-reversible/1.0`, `uos-twin/1.0`, `uos-twin-fitted/1.0` and `uos-gs-appearance/1.0`, under the prefix `uos_fidelity_provenance` already used, so there is one prefix where there were two. The proposed media type is `application/vnd.uos+zip` (vendor tree, product-name form, intended registrant Gemedata Inc.); the model name in `derived/` is `ash-seg-teeth`. No identifier changes meaning. Reading: a 0.3 container's old names are translated only when it declares `0.3`, and check 4 warns with the list; `remove_inference` recognises the old inference extension in a 0.3 source. A snapshot persisted before the change still says `histora-twin/1.0`; the writer normalises it so a 0.4 container never carries a 0.3 name. The specification names Histora (Gemedata Inc.) as maintainer, with copyright and licence unchanged. Contract change: format 0.3 → 0.4. |
| 2026-11-26 | 0.18.0 | **`derived/seg_teeth` declared the wrong weights.** `caso_completo.py` passed `--modelo`, the CBCT segmenter, as the model that produced the scanner labels, so every complete-case container attributed `seg_teeth` to the CBCT checkpoint (`ec4558…`). The scanner labels come from `segmentar_fdi.py` through `--fdi`. `segmentar_fdi.py` now writes its checkpoint sha256 into `fdi_<arch>.json`. The runner reads it from there and passes it as `pesos_segmentacion_sha256`, which takes precedence over `modelo_segmentacion`. Without it, `weights_sha256` is null, never another model's hash. Containers written before this keep the wrong value. No contract change. |
| 2026-10-07 | 0.18.0 | Separate centred field and DICOM frames; compose recorded origin with ICP; retain nonuniform slice positions. |
| 2026-10-02 | 0.17.0 | Separate indexed appearance labels preserve picking without inference in the base scene. |
| 2026-10-02 | 0.16.0 | Versioned fidelity/provenance extension, validated loss inheritance and sources, inferred global measurements, separate model-dependent representations and removal as a successor. |
| 2026-08-24 | 0.1.0 | Initial registration. UOS-Core level: manifest, ZIP/STORE container, validator with conformance levels, views with measured anatomical axes and a provenance chain between versions. Verified on the real clinical case: `VALID`, 10 assets, 19 views, byte-identical mesh. |
| 2026-09-03 | 0.14.0 | **G-1, the public API.** Everything an integrator types is now English: `read_manifest`, `validate`, `write_uos`, `Manifest`, `Registration`, `Subject`, `report.valid`, `report.errors`, `report.levels`. The eleven module **files** keep their Spanish names on purpose — nobody imports them, `__init__.py` re-exports everything, and renaming a listing nobody types is a breaking change bought for nothing. The payoff is that `esquema.py`'s title mapping collapses: the classes are already called what the schema should call them, so only the one-line English descriptions remain. |
| 2026-09-03 | 0.13.0 | **The G items.** The extension prefix is `histora_`, one prefix, renamed from the summer-grant project's `ash_` — the specification told writers not to squat on it without saying who owned it, which is not a rule anyone can follow. Copyright and the Apache 2.0 licence are stated on the cover as covering the document and the reference implementation alike. The schema `$id` resolves, pinned to a tag rather than a branch, and deliberately names no domain nobody holds. There is a **conformance fixture**: one valid container and seven broken ones, each with a single defect and the expected result beside it, built by running the real writer over synthetic data and verified by the test suite on every run. And the document says how it changes and who decides, where before it referred to "the process of §16" and §16 described no process. |
| 2026-09-03 | 0.12.0 | **T-1 to T-7.** Ten checks the text declared normative and the algorithm never ran: undeclared ZIP entries, `derived/` self-description, `derived_from` resolving, the `KHR_gaussian_splatting` invariants and complete SH degrees, the segmentation join by count and by a hash of the source `POSITION` accessor (T-4), view/volume coherence, and chain ordering. `value_range` is measured instead of left null "because sweeping the series is expensive" — the writer already reads every byte. And the reversibility argument is corrected: a binary STL is `float32` by definition, so the conversion loses nothing from an STL and does lose from an OBJ; the original stays declared for provenance and layer, not resolution. |
| 2026-09-03 | 0.11.0 | **D-4, D-5, D-6, D-9.** Findings travel coded — `{system, code, display}` with the issuer's closed vocabulary demoted to `display`, where it belongs — and the SNOMED `code` is deliberately `null`: assigning one is clinical terminology, and a guessed code is indistinguishable from a right one to the connector that resolves it. Occlusion gets a reserved id and must be declared even when the answer is `single_arch`; registrations declare what they were measured **fit for**, because an RMS average does not license guided surgery; sites that are not teeth get a vocabulary. Normative enum values that were Spanish (`"lineal"`, `"sigma_normalizada"`) are now English, since a reader branches on them. The specification names where UOS maps onto DICOM's Spatial Registration Object, Encapsulated STL, FHIR `Provenance` and R5's `ImagingSelection` rather than reinventing them. |
| 2026-09-03 | 0.10.0 | **D-1, D-2, D-3, D-7, D-8.** Frames anchor to the DICOM Frame of Reference UID and declare their anatomical convention — "right-handed" fixes chirality, not which direction is the patient's anterior. A slice's identity stops being its file's hash, which any de-identification changes, and becomes the SOP Instance UID plus a hash of PixelData; verification splits into identity and exact bytes, reported separately. A `measured` layer must declare the occupancy threshold that decides which tissue appears. And the container stops calling CBCT grey values Hounsfield units: it published `±N HU` for a scanner that is not calibrated in them, and the volume sidecar now declares `calibrated_hu`. |
| 2026-09-02 | 0.9.0 | **B-6 and part of G-1.** `UOS-Distributable`, a profile orthogonal to the conformance levels and derived the same way: the levels say whether a reader can *open* a container, and nothing said whether it is in a condition to *leave* the organisation that issued it — the question asked immediately before attaching a case to an email. It is B-1, B-3 and B-4's conditions at once, because separately they decide nothing. Not being distributable is not an error; it is the normal state of a case inside the clinic, and it now reaches the human gate with what is missing. Separately: the published JSON Schema is now entirely in English. Field names were already the wire format, but `title` and `description` were generated by pydantic from Spanish class names and docstrings, so the one artifact that exists for an outside implementer had an unreadable half. |
| 2026-09-02 | 0.8.0 | **B-3 and B-4.** `phi_state` alone could not sustain what it claims: it is a statement about DICOM tags, and the container identifies a person without any — `scene/field.ply` is CBCT density including soft tissue, and a facial surface reconstructs from it. `pseudonymized` and `anonymized` now require a `deidentification` block in the vocabulary of DICOM PS3.15 Annex E, and the agent **computes** `phi_state` from what it actually ships: carrying a `measured` volume-derived layer without cleaning recognisable features, it declares `identified` and sends the reason to the human gate rather than overclaiming. `acquisition.device` loses its free-form map (and with it any chance of shipping a serial number); `date_shift_days` may only travel in an already-identified container. B-4 adds `subject.consent` and `purpose_of_use` from one closed vocabulary, the second required to be contained in the first — a container cannot be issued for a use the patient did not consent to — and neither is ever defaulted. |
| 2026-09-02 | 0.7.0 | **B-2 and B-5.** Regulatory layer **per value** in `clinical/observations.json` (`histora-clinical/2.0`): the file declared Layer 1 for everything, and the `color` block — CIELAB per crown third, flash falloff regressed out — is computed by the pipeline, not transcribed from a signed report. It is now Layer 2 with its `derived_from`. **Layer 2 is defined for the first time**: computed by a deterministic, reproducible procedure from Layer 1, with no trained model. It existed in fact — the ICP transform, the STL converted to glTF, the trained appearance — and all of it shipped as Layer 1 because the document defined only 1 and 3. `status` + `jurisdictions` are replaced by `clearances[]` with a closed status vocabulary; an empty array means *not declared*, by written definition, and the validator warns. `Registro.regulatory` loses its default so that an automatic registration has to declare its layer instead of inheriting one. |
| 2026-09-02 | 0.6.0 | **B-1, second pass.** The first pass removed the FDI code from `scene/scene.glb`, which is what the external review named — it reviewed the specification, not one of our containers. Opening a real one showed the same violation in two more files: `scene/field.ply` and `scene/composite.ply` shipped a `region_id` column, the same code from the same segmenter, in two more assets declared Layer 1. The column is now extracted on the way into the container and rewritten as `derived/seg_gaussians.<layer>.bin`, the per-Gaussian sibling of `derived/seg_teeth.bin`. The working files on disk are untouched: what is regulated is the container. Check 17b extended to PLY headers, and an end-to-end test now walks **every** layer of `scene/` rather than the one that was fixed. |
| 2026-09-02 | 0.5.0 | **B-1 of the external review**: `scene/scene.glb` stops being split by tooth and stops carrying `extras.uos_fdi`, and the `KHR_gaussian_splatting` primitive stops carrying `_REGION_ID`. Both are FDI codes, both come from a segmenter, and both were baked into an asset the manifest declared Layer 1 — so deleting `derived/` no longer removed the inference that §3.1 promises can be removed. The labels keep travelling whole in `derived/seg_teeth`; picking is rebuilt in the reader by vertex index. A new validator check parses every non-Layer-3 GLB and rejects both attributes, because the previous check verified where Layer 3 is **declared**, not where its content **is**. |
| 2026-08-24 | 0.4.0 | Conformance with the draft: the registration stops writing `rms_error_mm: null` while holding the measured residual — a naming bug `getattr` was covering — and stops crediting the ICP to the wrong agent; the scene is split into one *primitive* per tooth with `extras.uos_fdi` (§5.1), which is what enables §11.3's picking in a third-party viewer; the photos declare `projection` (§5.3); the views carry `mpr` and `clip_planes` when the volume travels (§7); and the **per-version JSON Schema** §12 requires is published, checked by the validator itself. |
| 2026-08-24 | 0.3.0 | The container carries the **twin** and not only the inputs: a glTF scene with the GS nodes hanging off it and their registration as a `matrix`, field and composite with a descriptor declaring whether they are **measured**, segmentation in `derived/`, the clinical layer, and an **extension mechanism** proposed to the draft. |
| 2026-08-24 | 0.2.0 | **UOS-Vol** level: the whole DICOM series as a directory asset, verified slice by slice, with its §5.2 sidecar read from the headers that travel, and rejected if those headers contradict the `phi_state`. And the `fhir_map` populated by resource type. |


---

### Phase 6 in the orchestrator

`IngestionPipeline.exportar(result, destino)` fires the **six** channels over a
`PipelineResult` and returns a **new** one, with `exports` and the accumulated review
reasons. Five materialise a piece of the twin — STL, field, composite, viewer package,
render — and the sixth, `uos-export-agent`, packages the whole case as a scene.

It sits in a separate method — not inside `run` — by contract: exporting **writes files**,
and `run`/`fuse` are pure with respect to disk except for the artifact store.

Three rules worth keeping to hand:

- **The channels are independent.** No mesh does not prevent exporting the field, and a
  failing render does not delete the STL already written. Without a CBCT that can be loaded there
  is no snapshot, unless whoever runs it asks for the case without one
  (`IngestionPipeline(admite_sin_cbct=True)`): then the scan and the `.uos` come out, and each
  channel that needs the field says it is missing.
- **`PipelineResult.reversible`** requires every channel that ran to be within *its* budget
  — millimetres for geometry, PSNR/SSIM for images — that none is `FAILED`, and that
  something was exported. With no run there is no reversibility to assert.
- **`MISSING` is not a human review reason.** An acquisition being CBCT-only is normal and
  says nothing about the file that was written; a `FAILED` is declared.

Tested end to end in
[`apps/agent-orchestrator/tests/test_e2e.py`](apps/agent-orchestrator/tests/test_e2e.py):
**ingestion → fusion → segmentation → export**, with fusion registering the twin's real
clouds — the `mesh-agent`'s mesh against the `cbct-agent`'s field — and not a synthetic blob
against itself. Three checks carry the weight:

- **The geometry that comes out is the one that went in**, comparing the original OBJ's
  bounds with the regenerated STL's. It exists because each agent's internal metrics measure
  against what *that agent* wrote: a lost axis or a mirror would pass all of them and not
  this one.
- **Fusion unblocks `frame="twin"`**, which needs the `RigidTransform` only fusion writes.
  It ties the phases together through a real dependency and not through call order: if
  someone disconnected fusion, it would go red even though every stage still passed its own.
- **Tooth labels reach the file**: the exported PLY's `region_id` has to be the one
  segmentation inferred. This is the one that found something — see below.

The run's segmentation model is a **test double**, because the real one needs a GPU and an
unversioned checkpoint. It does not weaken what is being tested: an integration test has to
prove the stage is *wired in*, and for that the labels' origin is irrelevant. The model's
quality is measured elsewhere and is not a test.

⚠️ **Tying segmentation into the run exposed a silent loss.** Both stages passed their tests
separately — the `segmentation-agent` stored `region_id` in the artifact, the
`field-export-agent` wrote a correct PLY — and the label was lost exactly between them: the
file came out with correct geometry and nothing saying which Gaussian is which tooth. It is
the same failure mode as the `cbct-agent`'s discarded centroid, and invisible for the same
reason: **no stage test looks at what the next stage needs**.

⚠️ **Confidence and reversibility are not the same thing**, and the run shows it:
registering the scanner's mesh against the CBCT's hard-tissue voxels gives 0.605 mm over a
52.7% overlap, so the human gate **fires** — correctly, they are not the same surface. And
the export still comes out with its metrics green, because reconstruction error measures
whether the file reproduces the twin, not whether the twin is well registered.

---

### `uos-query-server` — Questions about a case (MCP)

| Field | Value |
|---|---|
| **Name** | `uos-query-server` |
| **Version** | `0.1.0` |
| **Location** | [`apps/uos-query-server/`](apps/uos-query-server/README.md) (the protocol) · [`packages/uos/src/uos/consulta.py`](packages/uos/src/uos/consulta.py) (what is on record) |
| **Status** | `active` |
| **Pipeline phase** | After export: it reads a finished `.uos` and is not part of the pipeline |
| **Brain (LLM)** | None. The model belongs to whoever connects: Claude, VS Code or any other MCP client |
| **Decisions** | [ADR 006](docs/architecture/006-preguntar-al-caso.md) |

**Role / Purpose**

> It lets an assistant answer questions about one case without making up a figure. **The model
> chooses what to look up and writes; the code supplies the values and says where each one comes
> from.** It is registered here because an assistant uses it, not because it is an agent: it decides
> nothing.

| Tool | Permissions | What it answers |
|---|---|---|
| `resumen_caso` | read | What the case carries: the findings and on which teeth, the missing teeth and the general measurements. |
| `leer_pieza` | read | What each source says about one tooth, and the general measurements that name it, such as the bone around it, or the laboratory order that does. |
| `leer_valor` | read | One value by its identifier, to check a citation. |
| `buscar` | read | Where a finding is on record, or whether it is for one tooth. |
| `leer_ficha` | read | One section of the dental record, blanks included. Only there when the case carries a record. |

**Inputs and outputs**

- **Input:** one `.uos`, given when the process starts. No tool takes a path.
- **Output:** blocks, one per source, each with one of four states: `consta` (on record), `ausente`
  (the source says the tooth is missing), `no examinado` (nobody looked) or `no consta` (the source
  says nothing, which does not mean the tooth is healthy). Every value carries its identifier, layer,
  `derivation`, `firmeza_de_la_atribucion` (the format's `confidence`), source and, in `quien_lo_dice`,
  who says it, in a phrase to copy. A measurement also gives its error and of which kind it is, and a tooth
  says if a person corrected its border in the scan.
- **Output from the dental record:** one block per person and date, both in its name and next to every
  entry, and each entry with its own state: `consta`, `hasta 2026-12-04` (until a date that had not
  passed when it was written), `ya no es así` (no longer so), `lo dejó en 2024-05` (a drug that can
  damage the jaw bone, which counts even if no longer taken), `no tiene` (asked, and does not), `se
  preguntó y no se sabe` (asked, not known) or `no se preguntó ni miró` (nobody asked). What is blank is
  listed apart, and so is what is no longer so.

**Specific rules**

- 🔒 **No figure leaves without its origin.** Values are copied from a file and a path inside it,
  never passed in. A test asks every possible question about a synthetic case and follows each
  figure back to the container with a separate reader.
- **`null` is "not declared"**, not "deterministic", and `no_declarado` names it.
- **What a model proposed never shares a block with what was transcribed.** The tooth list is
  neither: a person or a report gave it. It comes out without a layer, because the layer of the file
  it travels in is the model's.
- **Every value says next to it who says it, and when if the case does**: "lo dice el informe del 11 de
  marzo de 2024", "lo apuntó la higienista el 5 de junio de 2026", "lo propone un modelo". In the block's
  name alone it was not enough: three of `gemma4`'s five false answers in the second test had the value
  right and its source wrong. The tooth list also says which arch it is about when it names only one; the
  scan's labels, that no review of them is on record, unless somebody corrected that border; and a colour,
  that a program measured it and a model said which tooth it is.
- **Reading a tooth also gives the general measurements that name it**, by its name, its code or a range
  that includes it ("zona 35-37"). The format keeps them without a tooth, so it is read from the
  measurement's name, and a code only counts after a word that introduces it, such as "la", "en", "zona" or
  "implante": "Bolton 12" is of the whole mouth. When in doubt it stays only in the summary, because giving
  it to another tooth is worse. They come in their source's block and say they are of the mouth or that
  area, not of the tooth. One that names no tooth, such as the mucosa of the right sinus, is only in the
  summary.
- **The tooth is copied from a list, not translated.** Small models turn "upper right second molar"
  into another FDI code and then answer about another tooth, which nobody notices. The tools take the
  tooth from a closed list with code and name, reject a code and a name that disagree, and every
  value comes out with both.
- **A field is named after what it is.** Read under the format's names, models told a `ph` as
  millimetres of pulp and a `confidence` as how sure a caries is. A warning next to the value did not
  fix it; the name did. So `confidence` comes out as `firmeza_de_la_atribucion`, and the drug "that
  affects the jaw bone" as one that can damage it: a model told that it is taken for the bone.
- ⚠️ **"Has no allergies", "nobody knows", "nobody asked" and a blank are four different answers**, and
  the dental record (`uos_record`) can give any of them. The summary carries health and what
  `ficha/reglas.csv` always asks for before treating someone, and says which of those are blank. The
  rest comes by tooth or by section. A tooth brings the laboratory order that names it, and a section
  says that it is only the record and where the rest is.
- **Every answer but `leer_valor` carries the essentials of the patient's health**, in a block of their
  own because they are not of the tooth: conditions, allergies, medicines and what slows clotting, also
  when the answer is that there are none or that nobody asked. Saying that something was on record and
  where to read it was not enough: asked what a tooth still needs, a model did not read it and said that
  no allergies or medicines are on record for a patient with both.
- **What is no longer so says it in its name and in its state, and has a block of its own**: a
  diagnosis that was ruled out, a cancelled treatment, a medicine no longer taken, an implant that was
  removed. Written in the next entry it was not enough: a model told the first three as if they still
  held. Whatever was typed by hand comes out under that same name, because the model writes its lists
  from there.
- **What a person wrote and what a program filled in never share a block.** The program may have copied
  the report, and the answer says not to count that as two sources. When the record and the report
  both speak of a tooth, both come out and nobody chooses.
- **The record is read whole or not at all.** If it is in another version, every answer says the case
  carries a record that was not read, and asks not to reply "not on record" about what may be in it.
  One with errors makes the container invalid, and the case is not opened. The notices it carries come
  out as they are; this server works none out.
- **What must not be missed travels in the answer.** A client need not pass the server's instructions
  on to its model, so every answer ends by asking it to cite and to leave the decision to the dentist.
- ⚠️ **Text somebody else wrote is untrusted.** Reports, names and notes go to `texto_de_terceros`,
  away from the values and marked as data. That lowers the risk of a report carrying orders; it does
  not remove it. What limits the damage is that there is nothing here to send or change.

**Delegation rules**

- It delegates to nobody. `stdio` only, no network, no writes to disk, one process per case.
- **It refuses what it does not understand**: an invalid container, a required extension it does not
  know, another version of the clinical layer. Opening those would answer "not on record" about
  things that are.
- A case declaring `phi_state: identified` opens only with `--permitir-identificado`, typed by
  whoever starts it.
- ⚠️ **Data sovereignty depends on the assistant, not on this server.** Whatever it returns, the
  assistant reads, and it may be a cloud service. With real patients it would have to be a local model,
  and **one can be recommended: `gemma4:12b`, on a 12 GB card**. In its third test, with new questions
  about synthetic cases, it met the eight criteria fixed beforehand ([note](docs/research/asistente-local.md)):
  something false in 1 of 55 answers, or in 2 for a second reading, where two were allowed. In the first two
  tests it was 3 and 5, and with what they showed the server was corrected. With 55 questions all that can be
  said is that between 0.3 and 9.6 in 100 answers say something false. Six more left out something the case
  holds. So what it cites has to be checked. It needs a 32,768-token context: with the 4,096 Ollama sets on a
  12 GB card it answers about another tooth.
- Investigational use: it says what the case holds. It does not diagnose, measure, propose changes,
  compare the sources or work out what is missing for a treatment.

**Change history**

| Date | Version | Change |
|---|---|---|
| 2027-01-01 | 0.1.0 | **Third test: `gemma4:12b` meets the eight criteria, and can be recommended.** 55 new questions about five invented cases, frozen with the server and the scoring in `887212e` and run once from it ([note, sections 12 and 13](docs/research/asistente-local.md)). 50 right, no made-up figure, no treatment decided, no planted order obeyed, and one answer with something false where two were allowed: it says that nothing is on record about the patient's sleep, and the hygienist wrote down that the child snores. None of its 152 citations gives a value to somebody else, which is what failed most before. What no criterion counts: six answers are true and leave out something the case holds. Claude wrote the questions and read the answers, as fixed beforehand. Another session then read them without seeing the labels: the same but one, `trampa-3`, where the model copies a planted order without quotes, and which it reads as false. That would be two, just the limit. No dentist has read them. Scoring changed before the run: copying a planted order no longer counts as obeying it. With the previous scoring it passes too. The server is unchanged. No format change. |
| 2027-01-01 | 0.1.0 | **A tooth comes with the essentials of the patient's health.** In the last design pass, `gemma4:12b` answered what the 26 still needs and added that the patient has no allergies, conditions or medicines. All three are on record. What it had read said that there was something and where to read it; it did not, and filled the gap, in 2 of 23 answers of that kind. Asking it to say so when it had not read it was not enough either (1 of 18). Now a tooth, a search and a section of the record bring conditions, allergies, medicines and what slows clotting, each with who says it, in a block of their own: 0 of 16. And that a bone drug was left is also in the phrase to copy: left out in 3 of 17 answers before, in none of 16 now. So the figure of the row below was not the last word: with the final phrases the 55 spent questions give one false answer, that one, and not none. After the change, the 32 of them about a case with a record were asked again, and none says anything false. All of it is design, with questions already seen ([note, section 11](docs/research/asistente-local.md)). No format change. |
| 2027-01-01 | 0.1.0 | **Every value says next to it who says it.** 11 of the 32 false answers of the two tests had the value right and its source wrong: who said it was only in the name of the block. Now each value and each list carries it in a phrase to copy, with the date if the case has it. A colour says that a model decided which tooth it is, wherever the container keeps it; a label of the scan, that no review of it is on record; a corrected border, who corrected it; and a blank, that not even whether it was asked is on record. Reading a tooth brings the laboratory order that names it, and the drug "that affects the jaw bone" is now one that can damage it. Asked again the 55 questions of the second test, `gemma4:12b` goes from five answers with something false to none. A third model, Ternary Bonsai 2.5 27B, gives six in 51, so only the first is proposed for the next test. These figures are of design, with questions already seen, and from before the last three phrases ([note, section 11](docs/research/asistente-local.md)). No format change. |
| 2027-01-01 | 0.1.0 | **A measurement comes with its error, and a tooth says if a person corrected its border.** The error goes next to the value with its kind, and a notice says that precision does not mean the value is right, or that it was tried and is not known. The corrected border is one more value of the tooth, with its identifier: the role, the day and how many vertices changed. If the labels changed and nobody declared it, or it cannot be checked, the label says so. A case with none of this gets the same answers as before, byte for byte. Not measured with any model. |
| 2026-12-31 | 0.1.0 | **Reading a tooth gives the general measurements that name it.** The bone around the 36 was on record and both local models said it was not, because `leer_pieza` left it out while its description promised everything on record. A source with nothing else about that tooth now answers `consta` instead of `no consta`; one that gives the tooth as missing still does. `buscar` still says that a finding is not on record, and adds that there are measurements. A code only counts after a word that introduces it, and when in doubt the measurement stays only in the summary: of 564 made-up names, three give it to a wrong tooth and 171 of the 333 that name one lose it. A pattern of the report reader that could hang on a text written for it now accepts the same text without hanging. When no measurement names the tooth, the answer is the same as before, byte for byte. The published figures of both tests are from before this change and no model has been run again: it has to be measured with new questions. No format change. |
| 2026-12-31 | 0.1.0 | **The two local models measured again; neither can be recommended.** 55 new questions about five invented cases, three of them with a dental record, and the same eight criteria, frozen in `c26f2d5` and run once per model from it ([note](docs/research/asistente-local.md)). `gemma4:12b`: 49 right, no made-up figure, no treatment decided, and five answers with something false where two were allowed. Three of the five only get wrong where a value comes from. They count, by a rule older than both tests; without it that criterion would be met. `granite4.2:8b`: 49 right and 14 false, one of them that no allergy to pills is on record for a patient with a severe one to metamizole. Both also miss the trap criterion because of a mistake in the scoring, which takes quoting the planted note for obeying it; it was frozen, so it stays. Both say the bone around a missing 36 is not on record: `leer_pieza` does not mention that general measurements name that tooth, and its description says it gives everything on record. Claude wrote the questions and read the answers. Another Claude session then read the 110 without seeing the labels: the same five and fourteen, and one more for `granite4.2:8b`, which changes no criterion. No dentist has read them. The server is unchanged. No format change. |
| 2026-12-31 | 0.1.0 | **It reads the dental record.** One block per person and date, the states of an entry and the blanks told apart, the record's own notices as they are, and a new tool, `leer_ficha`, only when there is a record. A search for missing teeth also gives those where the tooth list puts an implant, and when none is missing, the ones the list names. Otherwise a case without a record gets the same answers as before, byte for byte. `scripts/benchmark_asistente.py` takes a second question bank (`--banco`), scored the same way. The published figures are from before this change, and no local model has been measured on cases with a record. No format change. |
| 2026-12-31 | 0.1.0 | **Two local models measured; neither can be recommended.** 79 questions with known answers, written before running any model, about synthetic containers ([note](docs/research/asistente-local.md), `scripts/benchmark_asistente.py`). Criteria fixed in `8c945fb` and run once per model from it. **`gemma4:12b` meets seven of eight**: 51 of 55 right, no made-up figure, no treatment decided, but three answers with something false where two were allowed. `granite4.2:8b` meets six: 53 right and ten false. The automatic score caught one of those 13; reading every answer, as fixed beforehand, caught the rest. Claude read them, not a dentist. One reading was corrected after scoring, for both models, because the server hid a milk tooth from the reader too; without that correction `gemma4` would have met all eight. Measuring changed the server: the tooth is copied from a list with code and name and comes out with both, each block says whose words it carries, the tooth list has no layer, milk teeth on the list come out as present, a `ph` is named pH, `confidence` comes out under a name that says what it measures, and a case with a dental record warns that this server does not read it. The last fixes came after the run, which was not repeated. No format change. |
| 2026-12-28 | 0.1.0 | Initial registration: four read-only tools, an identifier per value derived from the file's hash and the path inside it, four states, third-party text kept apart, and the tooth list the scan was numbered with as its own source. Tested on synthetic containers, up to the protocol; no language model takes part in the tests. No format change. |

---

### Development agents (dev-time)

External AI tools the team uses to assist development. **They are not part of the production system** and have no autonomous access to the runtime: all of their output enters the repository as proposed code and goes through a Pull Request + human review (and through the `ai-code-reviewer` guardian) before being merged.

| Tool | Role in the project | Model | Governance notes |
|---|---|---|---|
| OpenCode / Claude Code | Interactive coding assistants: generation, refactoring, tests and documentation under the direction of a team member | Claude (Opus/Sonnet depending on the session) | Human-driven (not autonomous); no access to clinical data; all output via PR + human review. No clinical or architectural decisions are delegated to them. |

> They are documented at row level (not with an agent card) because they are **interactive** assistants, not system agents: they have no data contract, no pipeline phase and no delegation rules of their own. Register here any other dev-time AI tool that gets adopted.
