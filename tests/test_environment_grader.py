"""Offline unit tests for MetricTrace-Gym (OpenEnv / CSRD & ISSB task grader and HTTP API)."""

import pytest
from fastapi.testclient import TestClient

from models import (
    Action,
    ActionType,
    ExtractTableArgs,
    SearchPageArgs,
    SubmitFindingArgs,
)
from server.app import app
from server.environment import ESGAuditEnvironment, _fuzzy_match, _unit_equivalent


def test_unit_equivalence_and_fuzzy_matching():
    assert _unit_equivalent("metric_tons_co2e", "tCO2e") is True
    assert _unit_equivalent("metric tons CO2e", "tonnes co2e") is True
    assert _unit_equivalent("megalitres", "megaliters") is True
    assert _unit_equivalent("MWh", "tCO2e") is False

    assert _fuzzy_match("Total Water Consumption", "total water consumption") is True
    assert _fuzzy_match("Water Consumption Total", "Total Water Consumption") is True
    assert _fuzzy_match("Board Gender Diversity", "Scope 1 Emissions") is False


def test_action_pydantic_validation():
    # SearchPage needs at least one of query / page_number
    with pytest.raises(ValueError):
        Action(action_type=ActionType.SEARCH_PAGE, search_page=SearchPageArgs())
    # page_number is 1-indexed
    with pytest.raises(ValueError):
        SearchPageArgs(page_number=0)
    # submit_finding requires metric_name, value and unit
    with pytest.raises(ValueError):
        SubmitFindingArgs(metric_name="x")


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


def test_fastapi_openenv_endpoints():
    client = TestClient(app)
    headers = {"X-Session-Id": "pytest-session"}
    assert client.get("/health").status_code == 200
    assert client.get("/tasks").status_code == 200

    reset_resp = client.post(
        "/reset", json={"task_id": "easy_water_consumption"}, headers=headers
    )
    assert reset_resp.status_code == 200
    assert reset_resp.json()["available_pages"] == 12

    step_resp = client.post(
        "/step",
        json={"action_type": "search_page", "search_page": {"page_number": 6}},
        headers=headers,
    )
    assert step_resp.status_code == 200
