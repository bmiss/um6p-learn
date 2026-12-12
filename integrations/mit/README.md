# MIT Open Learning integration (V0.4–V0.5)

## Audit (6 December 2026)

Commits recorded in `vendor/PINNED_COMMITS.txt` (run `bash scripts/fetch_mit_repos.sh`).

| | open-learning-ai-tutor | learn-ai | mit-learn |
|---|---|---|---|
| Commit | `1baa18c` (PyPI 0.2.18) | `2388be2` | `2e18687` |
| Licence | MIT | MIT | BSD-3-Clause |
| What it is | Pedagogical engine (~1,700 lines, LangGraph) | Django service hosting MIT's chatbots, including `TutorBot` around the engine | Course-discovery portal (Django, React, OpenSearch, Qdrant) |
| Python | ≥ 3.12 (uses 3.12 f-string syntax) | ≥ 3.14 | — |
| External services | LLM via any LangChain chat model; LangSmith *only if* `LANGSMITH_API_KEY` is set | Postgres, Redis, Keycloak, Celery, Posthog, LangSmith | Postgres, OpenSearch, Qdrant, Keycloak, Celery |
| Upstream tests | **63 passed** (isolated Python 3.12 env) | not run (needs the full service stack) | not run (needs the full service stack) |
| Decision | **Integrated** (V0.4) | Used as the reference for how to drive the engine | **Catalogue integrated through its public API** (V0.5); stack not deployed |

### Findings that shaped the integration

1. **Unsandboxed code execution.** By default the engine gives the model
   `execute_python` and `python_calculator` tools, which run model-written
   code in-process through `langchain_experimental.PythonREPL`. The guide
   forbids running model-generated code automatically, so we pass
   `stats_tools.STATS_TOOLS` instead. These are the deterministic
   `stats_engine` functions plus an AST-restricted calculator, and a test
   checks the code tools are never exposed. The `langchain-experimental`
   and `e2b-code-interpreter` packages still get installed as transitive
   dependencies, but they are never called. The upstream test run also warns
   that `langchain-experimental` is being sunset (no longer maintained).
2. **LangSmith prompt sync.** If `LANGSMITH_API_KEY` is set, the engine
   downloads its prompts from LangSmith and uploads missing ones.
   `GuidedProblemTutor` refuses to start in that case unless
   `ALLOW_LANGSMITH=1` is set.
3. **Persona.** MIT's prompt targets "a college freshman majoring in math".
   We replace that sentence through the engine's `prompt_overrides`
   mechanism and keep all of MIT's tutoring rules. If an upgrade changes the
   upstream prompt, startup fails loudly, which forces a re-audit.
4. **History trimming.** The engine trims the chat to the last N messages,
   which could leave a tool reply without the tool call it answers. The
   adapter keeps only student messages and final tutor replies between
   turns.

## How it is wired

`guided_tutor.GuidedProblemTutor` drives the engine the way learn-ai's
`TutorBot` does, using the Canvas variant (JSON problem set with
`problem_set_files` and `solution_set_files`):

```
student message ─► MIT assessment (wrong / numerical error / asks for solution / …)
                ─► MIT intent rules (hypothesis, self-correction, hint, …)
                ─► MIT tutor reply (≤ 1 hint, never the answer)
                    └─ tools: UM6P stats_engine + course search
```

Each problem set includes the problem statement, the instructor solution
(seen only by the engine) and the course passages most relevant to the
problem. Problems come from `pedagogy/guided_problems.json` (multi-step,
draft), the diagnostic bank, or text pasted by the student.

The UI is on the **Guided Problem Tutor** page. When a diagnostic answer is
wrong, the diagnostic page offers a button that opens that item in the
guided tutor.

`adapter.py` keeps a common `TutoringBackend` interface so the baseline RAG
tutor and the MIT engine can be benchmarked side by side.

## mit-learn: MIT Open Learning resources (V0.5)

`learn_catalog.py` uses the discovery layer of mit-learn without running its
stack. The search views in the pinned source declare no permission classes
(`learning_resources_search/views.py`, `vector_search/views.py`), and the
production deployment answers them without login:

| Endpoint | Engine | Used for |
|---|---|---|
| `GET api.learn.mit.edu/api/v1/learning_resources_search/` | OpenSearch keyword | free **courses** |
| `GET api.learn.mit.edu/api/v0/vector_learning_resources_search/` | Qdrant semantic | free **videos** (better precision on narrow topics; `v0` = may change) |

* **Fixed topic queries only.** `TOPIC_QUERIES` maps each competency to a
  courses query and a videos query, tuned on live results. Student text is
  never sent to MIT. On the tutor page, the question is matched to a topic
  locally with the course embedding model (threshold 0.25, calibrated on the
  evaluation set).
* **Where it appears:** the *MIT Open Learning resources* page, and an
  expander under tutor answers, guided problems and diagnostic
  recommendations.
* **Resilience:** results are cached for 24 h. If the API fails, the app shows
  `mit_learn_snapshot.json`, which you refresh with
  `python scripts/snapshot_mit_learn.py`.
* **Content:** links only. The material is mostly MIT OpenCourseWare (CC
  BY-NC-SA), and none of it has been reviewed by UM6P faculty.
  The catalogue has little video material on chi-square tests, so the
  *categorical data* videos are weaker.
