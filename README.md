# UM6P Learn 2030 — Business Statistics AI Tutor

A course-grounded AI tutor for the MSc Business Analytics *Business
Statistics* course, built from `UM6P_Learn_2030_Implementation_Guide.docx`.

> **Prototype.** For local, single-user demonstration only. No
> authentication. The tutor sends selected course passages and questions to
> the configured language-model provider (Groq, Gemini, OpenAI;
> Ollama stays on this machine): use approved, non-confidential material and synthetic
> learner IDs until institutional privacy review is complete. Verify every
> answer against the cited pages.

## What is implemented

| Version | Deliverable | Status |
|---|---|---|
| V0.1 | Local RAG tutor with course citations, 4 modes (Explain, Socratic, Practice, Python) | ✅ |
| V0.2 | Deterministic statistics engine, Regression Lab, Sampling/CLT Lab, Statistics Toolkit | ✅ |
| V0.3 | Competency graph, draft diagnostic bank, transparent scoring, SQLite progress, learning path | ✅ (items need professor approval) |
| V0.4 | MIT `open-learning-ai-tutor` pedagogical engine: **Guided Problem Tutor** | ✅ audited and integrated (see `integrations/mit/README.md`) |
| V0.5 | MIT `mit-learn` discovery catalogue: **MIT Open Learning resources** per topic (page + panels under tutor answers, guided problems, diagnostic recommendations) | ✅ via the public MIT Learn search API, offline snapshot fallback |
| V0.6 | **Adaptive practice** in the Guided Problem Tutor: a new problem every time (11 topics × 3 levels, random business scenarios, exact computed solutions), final answers checked deterministically, difficulty adapted from diagnostic results and practice outcomes | ✅ (`pedagogy/problem_generator.py`, `pedagogy/adaptive.py`; templates and thresholds need professor review) |
| V1.0 | Canvas LTI 1.3 pilot | Plan only: `integrations/canvas/` (needs institutional authorization) |

Changes from the guide's baseline code:

- Overlay pages in Beamer PDFs are merged during ingestion so each slide is
  indexed once, and duplicate chunks are removed.
- Retrieval can blend TF-IDF keyword ranking with the semantic ranking
  (reciprocal rank fusion), for terms like "R-squared" and "VIF". It is off
  by default: on the seed evaluation set, semantic-only retrieval ranked
  better (MRR 0.963 against 0.910).
- With no API key, the tutor runs in **retrieval-only mode**: it lists the
  relevant course passages instead of generating an answer.
- Python 3.12 instead of the guide's 3.11, because MIT's
  `open-learning-ai-tutor` requires it.
- The MIT engine is used for **guided problem solving**: it assesses each
  student message, picks a pedagogical move, and never gives the answer.
  Its unsandboxed Python tools are replaced by the course statistics engine.
- Statistics-engine results can be passed to the tutor
  (**Ask the tutor to interpret**). The tutor explains the numbers but does
  not compute them.

## Project layout

```
app/main.py              Streamlit entry point (navigation)
app/views/               tutor, guided_tutor (MIT engine), regression_lab, sampling_lab, toolkit, diagnostic
core/                    config, retriever (semantic + keyword), tutor (OpenAI Responses API or OpenAI-compatible chat)
stats_engine/            regression (OLS, logistic, VIF), probability, inference, simulation
pedagogy/                competencies.json, question_bank.json, guided_problems.json (DRAFTS), assessment.py
database/progress.py     SQLite attempt storage (pseudonymous IDs)
integrations/mit/        MIT engine adapter, safe statistics tools, audit
integrations/canvas/     LTI 1.3 plan (needs institutional authorization)
evaluation/              seed evaluation set + runner (retrieval metrics, rubric CSV)
scripts/                 sync_course.py (approved PDFs), fetch_mit_repos.sh (audit clones in vendor/)
ingest.py                builds data/indexes/{embeddings.npy, documents.json}
tests/                   pytest suite (offline, no model download)
```

## Setup

### Linux / WSL (as used for this build)

```bash
cd ~/Dev/UM6P-Learn
mamba create -y -p ./.venv python=3.12        # or: python3.12 -m venv .venv
./.venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
./.venv/bin/python -m pip install -r requirements.txt
cp .env.example .env                           # then choose LLM_PROVIDER, set its key and COURSE_SOURCE_DIR
```

### Language-model provider

| `LLM_PROVIDER` | Cost | Key variable | Default model |
|---|---|---|---|
| `groq` | free tier (rate-limited) | `GROQ_API_KEY` | `openai/gpt-oss-120b` |
| `gemini` | free tier (rate-limited) | `GEMINI_API_KEY` | `gemini-2.5-flash` |
| `ollama` | free, runs locally | none | `qwen2.5:7b` |
| `openai` | paid | `OPENAI_API_KEY` | `gpt-4.1-mini` |

Set `LLM_MODEL` to override the model. Read each provider's terms before
sending course material: free tiers may allow the provider to use prompts to
improve its products.

### Windows PowerShell (as in the guide)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Installing CPU-only PyTorch first is optional. It avoids a multi-gigabyte
CUDA download that `sentence-transformers` does not need here.

## Build the knowledge base and run

```bash
python scripts/sync_course.py      # copies approved PDFs from COURSE_SOURCE_DIR
python ingest.py                   # extracts, chunks, embeds -> data/indexes/
python -m streamlit run app/main.py --server.address 127.0.0.1
```

Open http://localhost:8501. The corpus allow-list in `scripts/sync_course.py`
contains Lectures 01–06, the probability primer and both syllabi. The
capstone-project catalogue and the `*_original_2012.tex` sources are
excluded. Re-run both scripts whenever course PDFs change, then restart
Streamlit to reload the cached index.

## Tests and evaluation

```bash
python -m pytest                              # deterministic unit tests
python evaluation/run_eval.py retrieval --hybrid
python evaluation/run_eval.py answers         # needs a configured provider; writes rubric CSV
```

See `evaluation/README.md` for the 100-item target, the acceptance criteria
and the current seed coverage.

## Docker

```bash
docker build -t um6p-learn:0.6 .
docker run --rm -p 127.0.0.1:8501:8501 --env-file .env \
  -v "$PWD/data:/app/data:ro" -v um6p-state:/app/state um6p-learn:0.6
```

The course data is mounted read-only. Diagnostic progress is written to the
`um6p-state` volume. The embedding model downloads the first time the
container starts. For offline use, provide an approved Hugging Face model
cache instead.

## Streamlit Community Cloud

1. Push the repository to GitHub. `.gitignore` publishes the course index
   (`data/indexes/`) but not the source PDFs, `.env` or the progress database.
2. On share.streamlit.io: **Create app**, repository and branch `main`, main
   file `app/main.py`; under **Advanced settings** choose Python **3.12** and
   paste the secrets:
   ```toml
   LLM_PROVIDER = "groq"
   GROQ_API_KEY = "gsk_..."
   LLM_MODEL = "openai/gpt-oss-120b"
   ```
   `core/config.py` reads these from `st.secrets` when there is no `.env`.
3. Every push to `main` redeploys the app.

On the free tier the progress database lives on ephemeral storage: it resets
whenever the app restarts, and learner IDs are not authenticated. All
visitors share one Groq rate limit.

## Known limitations

- Beamer PDFs lose some mathematical notation in text extraction. Using the
  LaTeX sources would improve this.
- Similarity scores are not probabilities of correctness. No abstention
  threshold is set. On the seed set, the best match for in-scope questions
  scored at least 0.30, and for out-of-scope questions at most 0.20. Confirm
  this with the full 100-item set before setting `min_score`.
- The diagnostic items and the 80 % thresholds are illustrative drafts.
- The OpenAI path is covered by unit tests with a mock client only. Run the
  answer evaluation with a real key before any demonstration.
- `store=False` does not mean zero data retention by the provider. Check
  the provider's data controls.

## Troubleshooting

- **Ingestion finds no content:** check `COURSE_SOURCE_DIR` and that the
  PDFs contain selectable text.
- **Import errors:** check that the `.venv` interpreter is selected in
  VS Code.
- **Authentication or model errors:** check the key, account access and
  `LLM_MODEL` (free-tier model names change; see the provider's model list).
- **Port 8501 is busy:** add `--server.port 8502`.
