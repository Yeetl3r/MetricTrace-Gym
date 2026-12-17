"""Offline unit and integration tests for MetricTrace-Gym."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any, Dict, List

import gymnasium as gym
import numpy as np
import pytest
from fastapi.testclient import TestClient
from gymnasium.utils.env_checker import check_env
from pydantic import ValidationError

import inference
from client import ESGAuditClient
from eval_baselines import run_evaluation
from gym_env import ESGAuditGymEnv
from models import (
    Action,
    ActionType,
    ExtractTableArgs,
    SearchPageArgs,
    SubmitFindingArgs,
)
from server.app import app, create_app
from server.environment import ESGAuditEnvironment, _fuzzy_match, _unit_equivalent


# ---------------------------------------------------------------------------
# 1. Core matching & Pydantic v2 Action validation
# ---------------------------------------------------------------------------


def test_unit_equivalence_and_fuzzy_matching():
    assert _unit_equivalent("metric_tons_co2e", "tCO2e") is True
    assert _unit_equivalent("metric tons CO2e", "tonnes co2e") is True
    assert _unit_equivalent("megalitres", "megaliters") is True
    assert _unit_equivalent("litres", "liters") is True
    assert _unit_equivalent("MWh", "tCO2e") is False

    assert _fuzzy_match("Total Water Consumption", "total water consumption") is True
    assert _fuzzy_match("Water Consumption Total", "Total Water Consumption") is True
    assert _fuzzy_match("Board Gender Diversity", "Scope 1 Emissions") is False


def test_action_pydantic_model_validator():
    # Missing payload when defaulted to None MUST raise ValidationError
    with pytest.raises(ValidationError):
        Action(action_type=ActionType.SEARCH_PAGE)
    with pytest.raises(ValidationError):
        Action(action_type=ActionType.EXTRACT_TABLE)
    with pytest.raises(ValidationError):
        Action(action_type=ActionType.SUBMIT_FINDING)

    # SearchPage requires at least one of query / page_number
    with pytest.raises(ValidationError):
        SearchPageArgs()
    with pytest.raises(ValidationError):
        SearchPageArgs(query="   ")
    with pytest.raises(ValidationError):
        Action(action_type=ActionType.SEARCH_PAGE, search_page=SearchPageArgs())

    # page_number is 1-indexed
    with pytest.raises(ValidationError):
        SearchPageArgs(page_number=0)

    # submit_finding requires metric_name, value and unit
    with pytest.raises(ValidationError):
        SubmitFindingArgs(metric_name="x")

    # Valid actions succeed
    a1 = Action(action_type=ActionType.SEARCH_PAGE, search_page=SearchPageArgs(page_number=1))
    assert a1.search_page is not None and a1.search_page.page_number == 1
    a2 = Action(action_type=ActionType.EXTRACT_TABLE, extract_table=ExtractTableArgs(table_index=0))
    assert a2.extract_table is not None and a2.extract_table.table_index == 0


# ---------------------------------------------------------------------------
# 2. Oracle trajectories (default fixture, seed=None)
# ---------------------------------------------------------------------------


def test_easy_water_consumption_oracle_trajectory():
    env = ESGAuditEnvironment()
    tasks = env.list_tasks()
    assert {t["task_id"] for t in tasks} == {
        "easy_water_consumption",
        "medium_scope1_aggregation",
        "hard_greenwashing_detection",
    }

    obs = env.reset("easy_water_consumption")
    assert obs.available_pages == 12
    assert obs.done is False

    obs, r1, done, _ = env.step(
        Action(action_type=ActionType.SEARCH_PAGE, search_page=SearchPageArgs(page_number=6))
    )
    assert r1 == pytest.approx(0.15)
    assert done is False
    assert obs.current_page is not None and obs.current_page.page_number == 6

    obs, r2, done, _ = env.step(
        Action(action_type=ActionType.EXTRACT_TABLE, extract_table=ExtractTableArgs(table_index=0))
    )
    assert r2 == pytest.approx(0.20)
    assert done is False
    assert obs.extracted_table is not None

    obs, r3, done, _ = env.step(
        Action(
            action_type=ActionType.SUBMIT_FINDING,
            submit_finding=SubmitFindingArgs(
                metric_name="Total Water Consumption",
                value=7.2,
                unit="megalitres",
                evidence_pages=[6],
            ),
        )
    )
    assert r3 == pytest.approx(0.65)
    assert done is True
    assert obs.score >= 0.95


def test_medium_scope1_unit_conversion_grading():
    env = ESGAuditEnvironment()
    env.reset("medium_scope1_aggregation")

    env.step(Action(action_type=ActionType.SEARCH_PAGE, search_page=SearchPageArgs(page_number=4)))
    env.step(Action(action_type=ActionType.EXTRACT_TABLE, extract_table=ExtractTableArgs(table_index=0)))
    env.step(Action(action_type=ActionType.SEARCH_PAGE, search_page=SearchPageArgs(page_number=5)))
    env.step(Action(action_type=ActionType.EXTRACT_TABLE, extract_table=ExtractTableArgs(table_index=0)))

    # 44,750 stationary + 2,500 fleet (converted from 2,500,000 kg) + 200 fugitive = 47,450 tCO2e
    obs, reward, done, _ = env.step(
        Action(
            action_type=ActionType.SUBMIT_FINDING,
            submit_finding=SubmitFindingArgs(
                metric_name="Scope 1 Emissions",
                value=47450.0,
                unit="tCO2e",
                evidence_pages=[4, 5],
            ),
        )
    )
    assert done is True
    assert reward == pytest.approx(0.65)
    assert obs.score >= 0.95


def test_hard_greenwashing_discrepancy_and_error_recovery():
    env = ESGAuditEnvironment()
    env.reset("hard_greenwashing_detection")

    # Out-of-range page should penalize by -0.05 without crashing episode
    obs, err_reward, done, _ = env.step(
        Action(action_type=ActionType.SEARCH_PAGE, search_page=SearchPageArgs(page_number=99))
    )
    assert err_reward == pytest.approx(-0.05)
    assert obs.error is not None
    assert done is False

    env.step(Action(action_type=ActionType.SEARCH_PAGE, search_page=SearchPageArgs(page_number=2)))
    env.step(Action(action_type=ActionType.SEARCH_PAGE, search_page=SearchPageArgs(page_number=3)))
    env.step(Action(action_type=ActionType.EXTRACT_TABLE, extract_table=ExtractTableArgs(table_index=0)))

    obs, reward, done, _ = env.step(
        Action(
            action_type=ActionType.SUBMIT_FINDING,
            submit_finding=SubmitFindingArgs(
                metric_name="Total GHG Emissions",
                value=128750.0,
                unit="metric tons CO2e",
                evidence_pages=[2, 3],
                discrepancy_detected=True,
                narrative_assessment=(
                    "Misleading greenwashing discrepancy: emissions show a 3% increase, not a 10% reduction."
                ),
            ),
        )
    )
    assert done is True
    assert reward == pytest.approx(0.95)
    assert obs.score >= 0.95


# ---------------------------------------------------------------------------
# 3. Anti-reward-hacking regression tests & wired reward_weights
# ---------------------------------------------------------------------------


def test_reward_hacking_repeated_search_and_extract_blocked():
    # Multi-evidence task: repeatedly searching page 4 without visiting page 5
    # must NOT farm +0.10 repeatedly, and repeatedly extracting (4, 0) must NOT farm +0.05.
    env = ESGAuditEnvironment()
    env.reset("medium_scope1_aggregation")

    _, r_first_search, _, _ = env.step(
        Action(action_type=ActionType.SEARCH_PAGE, search_page=SearchPageArgs(page_number=4))
    )
    assert r_first_search == pytest.approx(0.10)
    assert env.visited_evidence_pages == {4}

    for _ in range(4):
        _, r_repeat_search, _, _ = env.step(
            Action(action_type=ActionType.SEARCH_PAGE, search_page=SearchPageArgs(page_number=4))
        )
        assert r_repeat_search == pytest.approx(0.0)

    _, r_first_extract, _, _ = env.step(
        Action(action_type=ActionType.EXTRACT_TABLE, extract_table=ExtractTableArgs(table_index=0))
    )
    assert r_first_extract == pytest.approx(0.20)
    assert env.extracted_evidence_tables == {(4, 0)}

    for _ in range(4):
        _, r_repeat_extract, _, _ = env.step(
            Action(action_type=ActionType.EXTRACT_TABLE, extract_table=ExtractTableArgs(table_index=0))
        )
        assert r_repeat_extract == pytest.approx(0.0)

    # Non-evidence table extraction should also yield 0.0 (no distractor farming)
    env.step(Action(action_type=ActionType.SEARCH_PAGE, search_page=SearchPageArgs(page_number=7)))
    _, r_non_evidence_extract, _, _ = env.step(
        Action(action_type=ActionType.EXTRACT_TABLE, extract_table=ExtractTableArgs(table_index=0))
    )
    assert r_non_evidence_extract == pytest.approx(0.0)

    # Total cumulative reward must remain strictly capped at 0.30 (0.10 + 0.20)
    assert env.state().cumulative_reward == pytest.approx(0.30)


def test_reward_weights_wired_into_grader():
    env = ESGAuditEnvironment()
    env.reset("easy_water_consumption")
    assert env._state is not None
    env._state.task_config.reward_weights["evidence_page"] = 0.25
    env._state.task_config.reward_weights["all_evidence_pages"] = 0.05

    _, r1, _, _ = env.step(
        Action(action_type=ActionType.SEARCH_PAGE, search_page=SearchPageArgs(page_number=6))
    )
    assert r1 == pytest.approx(0.30)


# ---------------------------------------------------------------------------
# 4. Seeded procedural ESG report generator (determinism, units, polarity)
# ---------------------------------------------------------------------------


def test_seeded_procedural_determinism_and_variation():
    env_a = ESGAuditEnvironment()
    env_b = ESGAuditEnvironment()

    obs_a = env_a.reset("hard_greenwashing_detection", seed=42)
    obs_b = env_b.reset("hard_greenwashing_detection", seed=42)
    state_a = env_a.state()
    state_b = env_b.state()

    assert obs_a.available_pages == obs_b.available_pages
    assert obs_a.available_pages > 12  # includes randomized distractor pages
    assert state_a.document_pages == state_b.document_pages
    assert state_a.task_config.ground_truth == state_b.task_config.ground_truth

    # Across 40 seeds, verify company names, evidence pages, water units, and greenwashing polarity vary
    companies = set()
    water_units = set()
    water_pages = set()
    polarities = set()
    scope1_values = set()

    for seed in range(40):
        env_a.reset("easy_water_consumption", seed=seed)
        st_w = env_a.state()
        companies.add(st_w.document_pages[0].title)
        water_units.add(st_w.task_config.ground_truth.unit)
        water_pages.add(tuple(st_w.task_config.ground_truth.evidence_pages))

        env_a.reset("medium_scope1_aggregation", seed=seed)
        scope1_values.add(env_a.state().task_config.ground_truth.value)

        env_a.reset("hard_greenwashing_detection", seed=seed)
        polarities.add(env_a.state().task_config.ground_truth.discrepancy_detected)

    assert len(companies) >= 10
    assert water_units == {"megalitres", "litres"}
    assert len(water_pages) >= 5
    assert len(scope1_values) >= 20
    assert polarities == {True, False}


# ---------------------------------------------------------------------------
# 5. FastAPI server hardening, session isolation, LRU/TTL eviction, & client
# ---------------------------------------------------------------------------


def test_fastapi_openenv_endpoints_and_hardening():
    client = TestClient(app)
    headers = {"X-Session-Id": "pytest-session"}

    health = client.get("/health")
    assert health.status_code == 200
    assert "active_sessions" in health.json()
    assert client.get("/tasks").status_code == 200

    # Fake /mcp stub must be removed
    assert client.post("/mcp", json={"jsonrpc": "2.0", "id": 1}).status_code == 404

    # Landing page must not contain the fabricated "100+ page" claim or fake animated terminal
    landing = client.get("/")
    assert landing.status_code == 200
    assert "100+ page" not in landing.text
    assert "appendLog" not in landing.text

    # CORS must NOT set Allow-Credentials: true with wildcard origin
    cors_resp = client.options(
        "/health",
        headers={"Origin": "https://example.com", "Access-Control-Request-Method": "GET"},
    )
    assert cors_resp.headers.get("access-control-allow-credentials") != "true"

    # Seeded reset over HTTP
    reset_resp = client.post(
        "/reset", json={"task_id": "easy_water_consumption", "seed": 7}, headers=headers
    )
    assert reset_resp.status_code == 200
    assert reset_resp.json()["available_pages"] > 12

    step_resp = client.post(
        "/step",
        json={"action_type": "search_page", "search_page": {"page_number": 1}},
        headers=headers,
    )
    assert step_resp.status_code == 200

    # Explicit session deletion
    del_resp = client.delete("/session", headers=headers)
    assert del_resp.status_code == 200
    assert del_resp.json() == {"deleted": True, "session_id": "pytest-session"}
    del_again = client.delete("/session", headers=headers)
    assert del_again.json() == {"deleted": False, "session_id": "pytest-session"}


def test_session_lru_and_ttl_eviction():
    fake_now = [100.0]
    bounded_app = create_app(
        max_sessions=2,
        session_ttl_seconds=60.0,
        clock=lambda: fake_now[0],
    )
    client = TestClient(bounded_app)

    # Create s1 and s2
    client.post("/reset", json={"task_id": "easy_water_consumption"}, headers={"X-Session-Id": "s1"})
    client.post("/reset", json={"task_id": "medium_scope1_aggregation"}, headers={"X-Session-Id": "s2"})

    # Touch s1 so s2 becomes LRU
    assert client.get("/state", headers={"X-Session-Id": "s1"}).status_code == 200

    # Creating s3 must evict s2 (LRU), while s1 remains active
    client.post("/reset", json={"task_id": "hard_greenwashing_detection"}, headers={"X-Session-Id": "s3"})
    assert client.get("/state", headers={"X-Session-Id": "s1"}).status_code == 200
    # s2 was evicted -> fresh uninitialized env -> /state returns 400
    assert client.get("/state", headers={"X-Session-Id": "s2"}).status_code == 400

    # Advance clock past TTL -> s1 and s3 expire
    fake_now[0] += 120.0
    assert client.get("/health").json()["active_sessions"] == 0
    assert client.get("/state", headers={"X-Session-Id": "s3"}).status_code == 400


def test_client_unique_session_id_isolation():
    isolated_app = create_app()

    c1 = ESGAuditClient(base_url="http://testserver")
    c2 = ESGAuditClient(base_url="http://testserver")
    assert c1.session_id != c2.session_id
    assert c1._client.headers["X-Session-Id"] == c1.session_id
    assert c2._client.headers["X-Session-Id"] == c2.session_id

    c1.close()
    c2.close()
    c1._client = TestClient(isolated_app, headers={"X-Session-Id": c1.session_id})
    c2._client = TestClient(isolated_app, headers={"X-Session-Id": c2.session_id})

    try:
        obs1 = c1.reset("easy_water_consumption", seed=11)
        obs2 = c2.reset("hard_greenwashing_detection", seed=22)
        assert obs1.task_difficulty == "easy"
        assert obs2.task_difficulty == "hard"
        assert c1.state().task_config.task_id == "easy_water_consumption"
        assert c2.state().task_config.task_id == "hard_greenwashing_detection"
        assert c1.state().task_config.ground_truth is None
        assert c2.state().task_config.ground_truth is None
        assert c1.delete_session()["deleted"] is True
    finally:
        c1.close()
        c2.close()


def test_http_state_redacts_ground_truth_until_done_or_env_flag(monkeypatch):
    monkeypatch.delenv("METRICTRACE_EXPOSE_GROUND_TRUTH", raising=False)
    gated_app = create_app()
    client = TestClient(gated_app)
    headers = {"X-Session-Id": "gt-gate-test"}

    # Start episode: ground_truth must be redacted while done=False
    assert client.post("/reset", json={"task_id": "easy_water_consumption"}, headers=headers).status_code == 200
    mid_state = client.get("/state", headers=headers)
    assert mid_state.status_code == 200
    mid_payload = mid_state.json()
    assert mid_payload["done"] is False
    assert mid_payload["task_config"]["ground_truth"] is None

    # Enabling METRICTRACE_EXPOSE_GROUND_TRUTH=1 exposes ground_truth mid-episode
    monkeypatch.setenv("METRICTRACE_EXPOSE_GROUND_TRUTH", "1")
    debug_state = client.get("/state", headers=headers)
    assert debug_state.status_code == 200
    assert debug_state.json()["task_config"]["ground_truth"] is not None
    assert debug_state.json()["task_config"]["ground_truth"]["value"] == pytest.approx(7.2)

    # Disabling env var again restores redaction while still in progress
    monkeypatch.setenv("METRICTRACE_EXPOSE_GROUND_TRUTH", "0")
    redacted_again = client.get("/state", headers=headers)
    assert redacted_again.status_code == 200
    assert redacted_again.json()["task_config"]["ground_truth"] is None

    # Completing episode (submit_finding -> done=True) exposes full ground_truth
    submit_resp = client.post(
        "/step",
        json={
            "action_type": "submit_finding",
            "submit_finding": {
                "metric_name": "Total Water Consumption",
                "value": 7.2,
                "unit": "megalitres",
                "evidence_pages": [6],
            },
        },
        headers=headers,
    )
    assert submit_resp.status_code == 200
    assert submit_resp.json()["done"] is True

    done_state = client.get("/state", headers=headers)
    assert done_state.status_code == 200
    done_payload = done_state.json()
    assert done_payload["done"] is True
    assert done_payload["task_config"]["ground_truth"] is not None
    assert done_payload["task_config"]["ground_truth"]["evidence_pages"] == [6]

    # Explicit create_app(expose_ground_truth=True) also exposes mid-episode
    explicit_client = TestClient(create_app(expose_ground_truth=True))
    explicit_client.post("/reset", json={"task_id": "easy_water_consumption"}, headers=headers)
    assert explicit_client.get("/state", headers=headers).json()["task_config"]["ground_truth"] is not None


# ---------------------------------------------------------------------------
# 6. Inference loop guard (prevents infinite loops on misbehaving LLMs)
# ---------------------------------------------------------------------------


class _FakeLLMCompletions:
    def __init__(self, responses: List[Any]) -> None:
        self._responses = responses
        self.calls = 0

    def create(self, **kwargs: Any) -> Any:
        idx = min(self.calls, len(self._responses) - 1)
        self.calls += 1
        return self._responses[idx]


class _FakeMessage:
    def __init__(self, content: str = "", tool_calls: Any = None) -> None:
        self.content = content
        self.tool_calls = tool_calls

    def model_dump(self, **kwargs: Any) -> Dict[str, Any]:
        return {"role": "assistant", "content": self.content}


class _LocalEnvClientAdapter:
    """In-process adapter matching ESGAuditClient for offline inference tests."""

    def __init__(self) -> None:
        self._env = ESGAuditEnvironment()

    def reset(self, task_id: str, seed: int | None = None):
        return self._env.reset(task_id=task_id, seed=seed)

    def step(self, action: Action):
        return self._env.step(action)


def test_inference_loop_terminates_on_consecutive_non_tool_responses():
    no_tool_resp = SimpleNamespace(choices=[SimpleNamespace(message=_FakeMessage(content="thinking..."))])
    completions = _FakeLLMCompletions([no_tool_resp])
    fake_llm = SimpleNamespace(chat=SimpleNamespace(completions=completions))

    res = inference.run_task(
        llm_client=fake_llm,  # type: ignore[arg-type]
        env_client=_LocalEnvClientAdapter(),  # type: ignore[arg-type]
        task_id="easy_water_consumption",
        model_name="fake-model",
        max_turns=10,
        max_consecutive_invalid=3,
    )
    assert completions.calls == 3
    assert res["steps"] == 0
    assert res["turns"] == 3
    assert res["aborted_reason"] is not None


def test_inference_loop_terminates_on_malformed_json_tool_calls():
    bad_tool = SimpleNamespace(
        id="call_1",
        function=SimpleNamespace(name="search_page", arguments="{not valid json"),
    )
    bad_resp = SimpleNamespace(choices=[SimpleNamespace(message=_FakeMessage(tool_calls=[bad_tool]))])
    completions = _FakeLLMCompletions([bad_resp])
    fake_llm = SimpleNamespace(chat=SimpleNamespace(completions=completions))

    res = inference.run_task(
        llm_client=fake_llm,  # type: ignore[arg-type]
        env_client=_LocalEnvClientAdapter(),  # type: ignore[arg-type]
        task_id="easy_water_consumption",
        model_name="fake-model",
        max_turns=10,
        max_consecutive_invalid=2,
    )
    assert completions.calls == 2
    assert res["turns"] == 2
    assert res["aborted_reason"] is not None


# ---------------------------------------------------------------------------
# 7. Gymnasium wrapper & multi-seed baseline evaluation smoke test
# ---------------------------------------------------------------------------


def test_gymnasium_env_wrapper_and_check_env():
    env = ESGAuditGymEnv(task_id="easy_water_consumption", render_mode="ansi")
    assert isinstance(env, gym.Env)

    # Full Gymnasium API compliance check
    check_env(env, skip_render_check=True)

    obs, info = env.reset(seed=42)
    assert env.observation_space.contains(obs)
    assert info["seed"] == 42
    assert isinstance(env.render(), str)

    # Execute a dict action and verify 5-tuple return
    empty_evidence = np.zeros(env.max_pages, dtype=np.int8)
    search_action = {
        "action_type": 0,
        "page_number": 1,
        "query": "Water Stewardship",
        "table_index": 0,
        "metric_name": "",
        "value": np.array([0.0], dtype=np.float64),
        "unit": "",
        "evidence_pages": empty_evidence,
        "discrepancy_detected": 0,
        "narrative_assessment": "",
    }
    assert env.action_space.contains(search_action)
    obs, reward, terminated, truncated, info = env.step(search_action)
    assert env.observation_space.contains(obs)
    assert terminated is False
    assert truncated is False
    assert isinstance(reward, float)

    # Submitting terminates the episode (terminated=True, truncated=False)
    _, _, terminated, truncated, _ = env.step(
        Action(
            action_type=ActionType.SUBMIT_FINDING,
            submit_finding=SubmitFindingArgs(
                metric_name="Total Water Consumption",
                value=1.0,
                unit="megalitres",
            ),
        )
    )
    assert terminated is True
    assert truncated is False
    env.close()


def test_gymnasium_dict_evidence_pages_citation_reward():
    env_no_cite = ESGAuditGymEnv(task_id="easy_water_consumption")
    env_with_cite = ESGAuditGymEnv(task_id="easy_water_consumption")
    assert isinstance(env_with_cite.action_space["evidence_pages"], gym.spaces.MultiBinary)

    env_no_cite.reset(seed=None)
    env_with_cite.reset(seed=None)

    base_submit = {
        "action_type": 2,
        "page_number": 1,
        "query": "",
        "table_index": 0,
        "metric_name": "Total Water Consumption",
        "value": np.array([7.2], dtype=np.float64),
        "unit": "megalitres",
        "evidence_pages": np.zeros(env_no_cite.max_pages, dtype=np.int8),
        "discrepancy_detected": 0,
        "narrative_assessment": "",
    }
    cited_mask = np.zeros(env_with_cite.max_pages, dtype=np.int8)
    cited_mask[5] = 1  # 1-indexed page 6 (Water Stewardship evidence page)
    cited_submit = dict(base_submit, evidence_pages=cited_mask)

    assert env_no_cite.action_space.contains(base_submit)
    assert env_with_cite.action_space.contains(cited_submit)

    _, r_no_cite, term_no, trunc_no, _ = env_no_cite.step(base_submit)
    _, r_with_cite, term_yes, trunc_yes, _ = env_with_cite.step(cited_submit)

    assert term_no is True and trunc_no is False
    assert term_yes is True and trunc_yes is False
    assert (r_with_cite - r_no_cite) == pytest.approx(0.05)
    assert env_with_cite.state().steps[-1].action.submit_finding.evidence_pages == [6]

    env_no_cite.close()
    env_with_cite.close()


def test_eval_baselines_smoke(tmp_path):
    out_file = tmp_path / "baseline_eval.json"
    report = run_evaluation(num_seeds=5, output_path=out_file)
    report_repeat = run_evaluation(num_seeds=5)
    assert out_file.exists()
    assert report == report_repeat

    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert loaded["num_seeds"] == 5
    assert set(loaded["policies"].keys()) == {"random", "heuristic_search", "oracle"}
    assert loaded["policies"]["oracle"]["overall"]["mean_score"] >= 0.99
    assert loaded["policies"]["heuristic_search"]["overall"]["mean_score"] >= 0.95
    assert (
        loaded["policies"]["heuristic_search"]["overall"]["mean_score"]
        > loaded["policies"]["random"]["overall"]["mean_score"]
    )
    assert report["policies"]["oracle"]["overall"]["success_rate"] == pytest.approx(1.0)
