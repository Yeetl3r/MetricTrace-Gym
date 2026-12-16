---
title: MetricTrace-Gym
colorFrom: blue
colorTo: green
sdk: docker
app_port: 8000
---

# MetricTrace-Gym

An OpenEnv-style reinforcement learning environment in which an agent audits a simulated corporate sustainability report. The agent navigates pages, extracts tables and submits a finding. A deterministic grader scores the finding against ground truth drawn from EU CSRD / ESRS and ISSB S1/S2 style disclosures. No LLM is involved in grading.

```mermaid
flowchart LR
    Agent["Agent (LLM or policy)"] -- "POST /step (Action)" --> API["FastAPI: server/app.py"]
    API --> Env["ESGAuditEnvironment: reset / step / state"]
    Env --> Docs["12-page document store + 3 TaskConfigs"]
    Env --> Grader["Deterministic reward and grader"]
    Grader --> Env
    Env -- "Observation, reward, done" --> Agent
```

## API design

Typed Pydantic models in `models.py` define the contract; `client.py` wraps the HTTP API; `server/environment.py` holds the state machine; `openenv.yaml` is the manifest.

| Endpoint | Purpose |
|---|---|
| `POST /reset` | Start an episode for a `task_id` |
| `POST /step` | Send an `Action`, get `(observation, reward, done, info)` |
| `GET /state` | Full internal state |
| `GET /tasks`, `GET /health` | Task list, liveness |

Sessions are keyed by the `X-Session-Id` header (default `default`). Each session gets its own environment instance.

**Actions**

| Action | Arguments |
|---|---|
| `search_page` | `query` or `page_number` (1-indexed, at least one required) |
| `extract_table` | `table_index` (default 0) |
| `submit_finding` | `metric_name`, `value`, `unit`, optional `evidence_pages`, `discrepancy_detected`, `narrative_assessment` |

Malformed or out-of-range actions do not crash the episode: the error string is returned in the observation with a -0.05 reward so an LLM agent can correct itself.

## Tasks

| Task | Objective | Max steps |
|---|---|---|
| `easy_water_consumption` | Read Total Water Consumption (7.2 megalitres) from one table | 10 |
| `medium_scope1_aggregation` | Sum Scope 1 emissions over facility, fleet (kg to tonnes conversion) and fugitive tables: 44,750 + 2,500 + 200 = 47,450 tCO2e | 15 |
| `hard_greenwashing_detection` | Compare the CEO letter's claimed 10% emissions cut with the table's +3.0% change, report 128,750 tCO2e and flag the discrepancy | 20 |

## Reward and grading

Rewards are fixed constants in `server/environment.py` (the `reward_weights` fields on each `TaskConfig` are declared but not read by the step logic).

| Event | Reward |
|---|---|
| First evidence page visited | +0.10 (+0.05 once all evidence pages are visited) |
| Table extracted (any / from evidence page) | +0.05 / +0.15 extra |
| Valid submission schema | +0.10 |
| Metric name fuzzy match (token overlap >= 0.6) | +0.05 |
| Unit equivalent (alias table, e.g. `metric_tons_co2e` = `tCO2e`) | +0.10 |
| Value within task tolerance / within 5% / within 15% | +0.35 / +0.20 / +0.10 |
| Evidence pages overlap | up to +0.05 |
| Correct discrepancy flag (hard) / wrong flag | +0.20 / -0.10 |
| Narrative keyword hits (hard) | up to +0.10 |
| Invalid action | -0.05 |

The score is cumulative reward divided by a per-difficulty maximum (1.05 / 1.15 / 1.35), clamped to [0.001, 0.999]. Non-finite submitted values are rejected.

## Run

```bash
pip install -r requirements.txt
uvicorn server.app:app --host 0.0.0.0 --port 8000
```

Docker (the Dockerfile lives in `server/`, build from the repository root):

```bash
docker build -f server/Dockerfile -t metrictrace-gym .
docker run -p 8000:8000 metrictrace-gym
```

The front-matter above (`sdk: docker`, `app_port: 8000`) is Hugging Face Spaces metadata. Spaces expects a root-level `Dockerfile`; this repository keeps it in `server/`, so a Space needs that file copied or referenced.

Baseline agent (`inference.py`) reads `API_BASE_URL`, `MODEL_NAME`, `ENV_BASE_URL` and one of `HF_TOKEN` / `GROQ_API_KEY` / `OPENAI_API_KEY`; the defaults point at Groq with `llama-3.3-70b-versatile`:

```bash
export GROQ_API_KEY=...
python inference.py
```

An earlier version of this README reported baseline scores of 0.952, 0.870 and 0.889 (mean 0.904) for that model. Those runs are not reproduced here and depend on an external API, so treat them as reported rather than verified.

## Tests and CI

`tests/test_environment_grader.py` replays oracle trajectories for all three tasks and asserts the exact per-step rewards, checks unit and name matching, action validation, invalid-page recovery, and the HTTP endpoints through `TestClient`. It runs offline.

```bash
pip install -r requirements.txt pytest
pytest -c tests/pytest.ini tests -q
```

`.github/workflows/ci.yml` runs `ruff check --select E9,F63,F7,F82` and the tests on Python 3.11. `tests/pytest.ini` exists because the repository root has an `__init__.py` with relative imports that pytest would otherwise try to import.

## References

CSRD: https://finance.ec.europa.eu/capital-markets-union-and-financial-markets/company-reporting-and-auditing/company-reporting/corporate-sustainability-reporting_en ·
ISSB S1/S2: https://www.ifrs.org/issued-standards/ifrs-sustainability-standards-navigator/ ·
GHG Protocol: https://ghgprotocol.org/

MIT licensed, see [LICENSE](LICENSE).
