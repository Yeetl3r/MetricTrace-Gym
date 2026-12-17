---
title: MetricTrace-Gym
colorFrom: blue
colorTo: green
sdk: docker
app_port: 8000
---

# MetricTrace-Gym

An OpenEnv-compatible and Gymnasium-compatible reinforcement learning environment where an agent audits synthetic corporate sustainability reports. The agent navigates pages, extracts structured tables, normalizes units, cross-checks narrative claims against quantitative tables, and submits a typed finding. Grading is 100% deterministic and programmatic, aligned with EU CSRD / ESRS and ISSB S1/S2 style disclosures.

```mermaid
flowchart LR
    Agent["Agent (LLM, RL policy, or Gymnasium client)"] -- "Action" --> Adapter["FastAPI (server/app.py) or ESGAuditGymEnv (gym_env.py)"]
    Adapter --> Env["ESGAuditEnvironment: reset(task_id, seed) / step / state"]
    Env --> Gen["Default 12-page fixture (seed=None) or Seeded procedural generator (seed=int)"]
    Env --> Grader["Anti-reward-hacking tracker + TaskConfig.reward_weights grader"]
    Grader --> Env
    Env -- "Observation, reward, done" --> Agent
```

## Architecture and Interfaces

- `models.py`: Typed Pydantic v2 schemas (`Action`, `Observation`, `State`, `TaskConfig`, `GroundTruth`) with a `@model_validator(mode="after")` on `Action` enforcing required payloads per `action_type`.
- `server/environment.py`: Stateful environment with:
  - Default deterministic 12-page fixture when `seed=None` (backwards compatible).
  - Seeded procedural ESG report generator when `seed=<int>`: randomized company name, shuffled page order, 2 to 6 distractor pages, randomized numeric values and units (`kg CO2e` vs. `metric tons CO2e`, `litres` vs. `megalitres`), dynamically updated CSRD alignment index, and 50/50 randomized greenwashing polarity (`discrepancy_detected` can be `True` or `False`).
  - Anti-reward-hacking state tracking (`visited_evidence_pages` and `extracted_evidence_tables`): shaping rewards fire at most once per unique evidence page or `(page_number, table_index)`, and non-evidence table extraction yields `0.0`.
  - Single-source-of-truth `TaskConfig.reward_weights` wired directly into step shaping, submission grading, and score normalization.
- `server/app.py`: FastAPI HTTP server with bounded LRU + TTL session eviction (default 256 sessions, 30-minute TTL), `DELETE /session` cleanup, strict CORS (`allow_credentials=False` with wildcard origins), anti-leak `GET /state` redaction (omits `task_config.ground_truth` while `done=False` unless `METRICTRACE_EXPOSE_GROUND_TRUTH=1` is set), and a minimal HTML status/API index at `/`.
- `client.py`: `ESGAuditClient` generating a unique `uuid4` `X-Session-Id` header per client instance by default, supporting `reset(task_id, seed=None)` and `delete_session()`.
- `gym_env.py`: `ESGAuditGymEnv(gymnasium.Env)` exposing `gymnasium.spaces.Dict` action and observation spaces (including a `MultiBinary(max_pages)` `evidence_pages` bitmask for page citations), 5-tuple `step()` returns distinguishing `terminated` (finding submitted) from `truncated` (step limit reached), verified against `gymnasium.utils.env_checker.check_env`.
- `inference.py`: OpenAI-compatible LLM tool-calling runner with a hard turn budget (`max_steps * 2`) and consecutive non-tool/malformed turn cap (`max_consecutive_invalid=3`) to prevent runaway loops.
- `eval_baselines.py`: Deterministic multi-seed evaluation harness writing measured results to `results/baseline_eval.json`.

## HTTP API

| Endpoint | Method | Purpose |
|---|---|---|
| `/reset` | `POST` | Start an episode (`task_id`, optional integer `seed`) |
| `/step` | `POST` | Execute an `Action`, return `(observation, reward, done, info)` |
| `/state` | `GET` | Retrieve session state (`task_config.ground_truth` is redacted while `done=False` unless `METRICTRACE_EXPOSE_GROUND_TRUTH=1`; full state returned once `done=True`) |
| `/session` | `DELETE` | Evict the current `X-Session-Id` session |
| `/tasks` | `GET` | List available tasks |
| `/schema` | `GET` | Pydantic JSON schemas for Action, Observation, and State |
| `/metadata` | `GET` | Environment metadata |
| `/health` | `GET` | Liveness and active session count |

## Actions

| Action | Arguments |
|---|---|
| `search_page` | `query` or `page_number` (1-indexed; at least one required) |
| `extract_table` | `table_index` (0-indexed, default `0`) |
| `submit_finding` | `metric_name`, `value`, `unit`, optional `evidence_pages`, `discrepancy_detected`, `narrative_assessment` |

## Tasks

| Task | Objective | Default Max Steps |
|---|---|---|
| `easy_water_consumption` | Extract Total Water Consumption and its reported unit (`megalitres` or `litres` when seeded) | 10 (12 seeded) |
| `medium_scope1_aggregation` | Aggregate Scope 1 emissions across facility stationary and mobile/fugitive tables, converting `kg CO2e` to `metric_tons_co2e` | 15 (18 seeded) |
| `hard_greenwashing_detection` | Cross-check the CEO letter's claimed GHG reduction against the quantitative summary table, convert units if needed, and flag whether a discrepancy exists (50/50 polarity when seeded) | 20 |

## Reward and Grading

All shaping and submission rewards are read from `TaskConfig.reward_weights` (`DEFAULT_REWARD_WEIGHTS` in `server/environment.py`):

| Event | Weight |
|---|---|
| Unique evidence page discovered (at most once per page) | +0.10 (+0.05 once all evidence pages are visited) |
| Unique evidence table extracted (at most once per `(page, table_index)`) | +0.05 (+0.15 on first evidence table) |
| Repeated search/extract on visited page/table, or non-evidence table | 0.00 |
| Valid submission schema | +0.10 |
| Metric name fuzzy match (token overlap >= 0.6) | +0.05 |
| Equivalent unit (alias table) | +0.10 |
| Numeric value within tolerance / within 5% / within 15% | +0.35 / +0.20 / +0.10 |
| Evidence pages overlap | up to +0.05 |
| Correct / incorrect discrepancy flag (hard task) | +0.20 / -0.10 |
| Narrative keyword coverage (hard task) | up to +0.10 |
| Invalid or out-of-range action / no-match search | -0.05 / -0.02 |

Normalized score is `cumulative_reward / max_possible_reward`, clamped to `[0.001, 0.999]`, where `max_possible_reward` is computed directly from the active `reward_weights` and episode ground truth.

## Multi-Seed Baseline Evaluation

Measured locally via `python eval_baselines.py --seeds 50 --output results/baseline_eval.json` across seeds `0..49` on all 3 tasks (150 episodes per policy; hard-task polarity split across seeds `0..49`: 20 discrepancy `true`, 30 consistent `false`):

| Policy | Overall Mean Score | Overall Success Rate (`score >= 0.5`) | Overall Mean Steps | Easy Mean Score | Medium Mean Score | Hard Mean Score |
|---|---:|---:|---:|---:|---:|---:|
| `random` | 0.1870 | 2.00% | 6.22 | 0.1840 | 0.1843 | 0.1926 |
| `heuristic_search` (observation-only) | 0.9990 | 100.00% | 4.00 | 0.9990 | 0.9990 | 0.9990 |
| `oracle` (ground-truth upper bound) | 0.9990 | 100.00% | 4.00 | 0.9990 | 0.9990 | 0.9990 |

Full per-task standard deviations, min/max scores, and seed metadata are recorded in [results/baseline_eval.json](results/baseline_eval.json).

## Usage

### Run HTTP Server

```bash
pip install -r requirements.txt
uvicorn server.app:app --host 0.0.0.0 --port 8000
```

### Run via Docker (Root Dockerfile, Hugging Face Spaces compatible)

```bash
docker build -t metrictrace-gym .
docker run -p 8000:8000 metrictrace-gym
```

### Use Gymnasium Adapter

```python
from gym_env import ESGAuditGymEnv

env = ESGAuditGymEnv(task_id="medium_scope1_aggregation", render_mode="ansi")
obs, info = env.reset(seed=42)
```

### Run Multi-Seed Baselines

```bash
python eval_baselines.py --seeds 50 --output results/baseline_eval.json
```

### Run LLM Baseline Inference

```bash
export GROQ_API_KEY=...
python inference.py
```

## Tests and CI

```bash
pip install -r requirements.txt pytest ruff
ruff check --select E9,F63,F7,F82 .
pytest -q
```

`.github/workflows/ci.yml` runs `ruff` and bare `pytest -q` offline on Python 3.11.

## References

- CSRD: https://finance.ec.europa.eu/capital-markets-union-and-financial-markets/company-reporting-and-auditing/company-reporting/corporate-sustainability-reporting_en
- ISSB S1/S2: https://www.ifrs.org/issued-standards/ifrs-sustainability-standards-navigator/
- GHG Protocol: https://ghgprotocol.org/

MIT licensed, see [LICENSE](LICENSE).
