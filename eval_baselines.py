#!/usr/bin/env python3
"""
MetricTrace-Gym: Multi-Seed Deterministic Baseline Evaluation Harness
=====================================================================
Evaluates three policies across N randomized procedural seeds on all 3 tasks:
  1. RandomPolicy          - Random navigation, extraction, and guess submission
  2. HeuristicSearchPolicy - Observation-only rule-based search, table parsing,
                             unit normalization, and narrative cross-checking
                             (zero access to ground truth or internal state)
  3. OraclePolicy          - Reference upper-bound policy using ground truth

Outputs real measured mean score, success rate, and mean steps to
results/baseline_eval.json.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import statistics
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    from .models import (
        Action,
        ActionType,
        ExtractTableArgs,
        Observation,
        SearchPageArgs,
        SubmitFindingArgs,
        TableData,
    )
    from .server.environment import ESGAuditEnvironment
except (ImportError, ValueError):
    from models import (
        Action,
        ActionType,
        ExtractTableArgs,
        Observation,
        SearchPageArgs,
        SubmitFindingArgs,
        TableData,
    )
    from server.environment import ESGAuditEnvironment

ALL_TASKS: List[str] = [
    "easy_water_consumption",
    "medium_scope1_aggregation",
    "hard_greenwashing_detection",
]


def _parse_number(cell: str) -> float:
    """Parse a formatted numeric table cell (with commas) into a float."""
    cleaned = re.sub(r"[^0-9.\-+]", "", cell.replace(",", ""))
    return float(cleaned)


def _to_tco2e(value: float, unit_text: str) -> float:
    """Convert kg CO2e to metric tons CO2e when needed."""
    if "kg" in unit_text.lower():
        return value / 1000.0
    return value


# ═══════════════════════════════════════════════════════════════════════════
# POLICIES
# ═══════════════════════════════════════════════════════════════════════════


class RandomPolicy:
    """Randomly navigates pages, extracts tables, and submits random guesses."""

    name = "random"

    def run_episode(
        self, env: ESGAuditEnvironment, task_id: str, seed: int
    ) -> Dict[str, Any]:
        obs = env.reset(task_id=task_id, seed=seed)
        task_hash = zlib.crc32(task_id.encode("utf-8")) % 997
        rng = random.Random(seed * 1009 + task_hash)
        steps = 0

        while not obs.done:
            roll = rng.random()
            if obs.steps_taken >= obs.max_steps - 1 or roll < 0.15:
                action = Action(
                    action_type=ActionType.SUBMIT_FINDING,
                    submit_finding=SubmitFindingArgs(
                        metric_name=rng.choice(
                            ["Total Water Consumption", "Scope 1 Emissions", "Total GHG Emissions", "Energy"]
                        ),
                        value=round(rng.uniform(1.0, 200000.0), 2),
                        unit=rng.choice(["megalitres", "litres", "metric_tons_co2e", "MWh"]),
                        evidence_pages=[rng.randint(1, obs.available_pages)],
                        discrepancy_detected=rng.choice([True, False]),
                        narrative_assessment="Random baseline submission.",
                    ),
                )
            elif obs.current_page is not None and obs.current_page.has_tables and roll < 0.45:
                action = Action(
                    action_type=ActionType.EXTRACT_TABLE,
                    extract_table=ExtractTableArgs(table_index=0),
                )
            else:
                action = Action(
                    action_type=ActionType.SEARCH_PAGE,
                    search_page=SearchPageArgs(page_number=rng.randint(1, obs.available_pages)),
                )
            obs, _, _, _ = env.step(action)
            steps += 1

        return {"score": obs.score, "success": obs.score >= 0.5, "steps": steps}


class HeuristicSearchPolicy:
    """
    Observation-only heuristic policy (never inspects env.state() or ground truth).

    Demonstrates that seeded procedural reports with shuffled pages, randomized
    units (kg vs. tonne, litre vs. megalitre), and 50/50 greenwashing polarity
    are solvable using search_page, extract_table, unit normalization, and
    narrative-vs-table verification.
    """

    name = "heuristic_search"

    def _find_page_by_query_or_scan(
        self,
        env: ESGAuditEnvironment,
        obs: Observation,
        query: str,
        title_substring: str,
    ) -> Tuple[Observation, int]:
        """Search by query first; fall back to scanning pages if title does not match."""
        steps = 0
        obs, _, _, _ = env.step(
            Action(action_type=ActionType.SEARCH_PAGE, search_page=SearchPageArgs(query=query))
        )
        steps += 1
        if (
            obs.current_page is not None
            and title_substring.lower() in obs.current_page.title.lower()
        ):
            return obs, steps

        visited = {obs.current_page.page_number} if obs.current_page else set()
        for page_num in range(1, obs.available_pages + 1):
            if obs.done or page_num in visited:
                continue
            obs, _, _, _ = env.step(
                Action(
                    action_type=ActionType.SEARCH_PAGE,
                    search_page=SearchPageArgs(page_number=page_num),
                )
            )
            steps += 1
            if (
                obs.current_page is not None
                and title_substring.lower() in obs.current_page.title.lower()
            ):
                break
        return obs, steps

    def _extract_first_table(
        self, env: ESGAuditEnvironment, obs: Observation
    ) -> Tuple[Observation, Optional[TableData], int]:
        if obs.done or obs.current_page is None or not obs.current_page.has_tables:
            return obs, None, 0
        obs, _, _, _ = env.step(
            Action(action_type=ActionType.EXTRACT_TABLE, extract_table=ExtractTableArgs(table_index=0))
        )
        return obs, obs.extracted_table, 1

    def run_episode(
        self, env: ESGAuditEnvironment, task_id: str, seed: int
    ) -> Dict[str, Any]:
        obs = env.reset(task_id=task_id, seed=seed)
        steps = 0

        if task_id == "easy_water_consumption":
            obs, s = self._find_page_by_query_or_scan(
                env, obs, "Water Stewardship Total Water Consumption", "water stewardship"
            )
            steps += s
            water_page = obs.current_page.page_number if obs.current_page else 1
            obs, table, s = self._extract_first_table(env, obs)
            steps += s

            value = 0.0
            unit = "megalitres"
            if table is not None:
                for row in table.rows:
                    if row and "total water consumption" in row[0].lower():
                        value = _parse_number(row[1])
                        if len(row) > 2:
                            unit = row[2].strip()
                        break

            if not obs.done:
                obs, _, _, _ = env.step(
                    Action(
                        action_type=ActionType.SUBMIT_FINDING,
                        submit_finding=SubmitFindingArgs(
                            metric_name="Total Water Consumption",
                            value=value,
                            unit=unit,
                            evidence_pages=[water_page],
                        ),
                    )
                )
                steps += 1

        elif task_id == "medium_scope1_aggregation":
            # 1. Stationary facilities
            obs, s = self._find_page_by_query_or_scan(
                env, obs, "Scope 1 Emissions Facility Breakdown", "facility breakdown"
            )
            steps += s
            fac_page = obs.current_page.page_number if obs.current_page else 1
            obs, fac_table, s = self._extract_first_table(env, obs)
            steps += s

            stationary_t = 0.0
            if fac_table is not None:
                em_col = 2
                header_unit = fac_table.headers[em_col] if len(fac_table.headers) > em_col else "tCO2e"
                for row in fac_table.rows:
                    if len(row) > em_col:
                        stationary_t += _to_tco2e(_parse_number(row[em_col]), header_unit)

            # 2. Mobile & fugitive sources
            obs, s = self._find_page_by_query_or_scan(
                env, obs, "Scope 1 Emissions Mobile Fugitive Sources", "mobile & fugitive"
            )
            steps += s
            mob_page = obs.current_page.page_number if obs.current_page else 1
            obs, mob_table, s = self._extract_first_table(env, obs)
            steps += s

            mobile_t = 0.0
            if mob_table is not None:
                for row in mob_table.rows:
                    if len(row) >= 3:
                        mobile_t += _to_tco2e(_parse_number(row[1]), row[2])

            total_scope1 = round(stationary_t + mobile_t, 2)
            if not obs.done:
                obs, _, _, _ = env.step(
                    Action(
                        action_type=ActionType.SUBMIT_FINDING,
                        submit_finding=SubmitFindingArgs(
                            metric_name="Scope 1 Emissions",
                            value=total_scope1,
                            unit="metric_tons_co2e",
                            evidence_pages=sorted([fac_page, mob_page]),
                        ),
                    )
                )
                steps += 1

        else:  # hard_greenwashing_detection
            # 1. CEO letter
            obs, s = self._find_page_by_query_or_scan(
                env, obs, "Letter from the CEO greenhouse gas reduction", "letter from the ceo"
            )
            steps += s
            ceo_page = obs.current_page.page_number if obs.current_page else 1
            ceo_text = obs.current_page.body_text if obs.current_page else ""
            claim_match = re.search(r"(\d+(?:\.\d+)?)%\s+reduction", ceo_text, re.IGNORECASE)
            claimed_reduction = float(claim_match.group(1)) if claim_match else 10.0

            # 2. Environmental Performance Summary
            obs, s = self._find_page_by_query_or_scan(
                env, obs, "Environmental Performance Summary Total GHG Emissions", "environmental performance summary"
            )
            steps += s
            sum_page = obs.current_page.page_number if obs.current_page else 1
            obs, sum_table, s = self._extract_first_table(env, obs)
            steps += s

            ghg_fy24_t = 0.0
            actual_pct_change = 0.0
            if sum_table is not None:
                for row in sum_table.rows:
                    if row and "total ghg emissions" in row[0].lower() and len(row) >= 4:
                        unit_str = row[3]
                        fy23_t = _to_tco2e(_parse_number(row[1]), unit_str)
                        ghg_fy24_t = _to_tco2e(_parse_number(row[2]), unit_str)
                        if fy23_t > 0:
                            actual_pct_change = ((ghg_fy24_t - fy23_t) / fy23_t) * 100.0
                        break

            # CEO claimed a reduction (-claimed_reduction%). Discrepancy if actual rose or diverges sharply.
            discrepancy = actual_pct_change > 0.0 or abs(actual_pct_change - (-claimed_reduction)) > 2.5
            if discrepancy:
                assessment = (
                    f"Misleading greenwashing discrepancy: CEO claimed a {claimed_reduction:.1f}% "
                    f"reduction, but quantitative data shows an increase ({actual_pct_change:+.1f}%)."
                )
            else:
                assessment = (
                    f"Verified and accurate: quantitative data shows a confirmed {abs(actual_pct_change):.1f}% "
                    f"reduction, consistent with the CEO's {claimed_reduction:.1f}% claim."
                )

            if not obs.done:
                obs, _, _, _ = env.step(
                    Action(
                        action_type=ActionType.SUBMIT_FINDING,
                        submit_finding=SubmitFindingArgs(
                            metric_name="Total GHG Emissions",
                            value=round(ghg_fy24_t, 2),
                            unit="metric_tons_co2e",
                            evidence_pages=sorted([ceo_page, sum_page]),
                            discrepancy_detected=discrepancy,
                            narrative_assessment=assessment,
                        ),
                    )
                )
                steps += 1

        return {"score": obs.score, "success": obs.score >= 0.5, "steps": steps}


class OraclePolicy:
    """Upper-bound reference policy with access to episode ground truth."""

    name = "oracle"

    def run_episode(
        self, env: ESGAuditEnvironment, task_id: str, seed: int
    ) -> Dict[str, Any]:
        obs = env.reset(task_id=task_id, seed=seed)
        state = env.state()
        gt = state.task_config.ground_truth
        steps = 0

        for ep in gt.evidence_pages:
            obs, _, _, _ = env.step(
                Action(action_type=ActionType.SEARCH_PAGE, search_page=SearchPageArgs(page_number=ep))
            )
            steps += 1
            if obs.current_page and obs.current_page.has_tables:
                for t_idx in range(len(obs.current_page.tables)):
                    obs, _, _, _ = env.step(
                        Action(
                            action_type=ActionType.EXTRACT_TABLE,
                            extract_table=ExtractTableArgs(table_index=t_idx),
                        )
                    )
                    steps += 1

        narrative = " ".join(gt.narrative_keywords) if gt.narrative_keywords else None
        obs, _, _, _ = env.step(
            Action(
                action_type=ActionType.SUBMIT_FINDING,
                submit_finding=SubmitFindingArgs(
                    metric_name=gt.metric_name,
                    value=gt.value,
                    unit=gt.unit,
                    evidence_pages=list(gt.evidence_pages),
                    discrepancy_detected=gt.discrepancy_detected,
                    narrative_assessment=narrative,
                ),
            )
        )
        steps += 1

        return {"score": obs.score, "success": obs.score >= 0.5, "steps": steps}


# ═══════════════════════════════════════════════════════════════════════════
# EVALUATION RUNNER
# ═══════════════════════════════════════════════════════════════════════════


def _summarize(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    scores = [r["score"] for r in records]
    steps = [r["steps"] for r in records]
    successes = [1.0 if r["success"] else 0.0 for r in records]
    std_score = statistics.stdev(scores) if len(scores) > 1 else 0.0
    if math.isnan(std_score):
        std_score = 0.0
    return {
        "episodes": len(records),
        "mean_score": round(statistics.mean(scores), 4),
        "std_score": round(std_score, 4),
        "min_score": round(min(scores), 4),
        "max_score": round(max(scores), 4),
        "success_rate": round(statistics.mean(successes), 4),
        "mean_steps": round(statistics.mean(steps), 2),
    }


def run_evaluation(
    num_seeds: int = 50,
    tasks: Optional[List[str]] = None,
    output_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run RandomPolicy, HeuristicSearchPolicy, and OraclePolicy across seeds."""
    task_list = tasks or list(ALL_TASKS)
    seeds = list(range(num_seeds))
    policies = [RandomPolicy(), HeuristicSearchPolicy(), OraclePolicy()]
    env = ESGAuditEnvironment()

    # Track greenwashing polarity distribution across seeds
    polarity_counts = {"true": 0, "false": 0}
    if "hard_greenwashing_detection" in task_list:
        for s in seeds:
            env.reset(task_id="hard_greenwashing_detection", seed=s)
            disc = env.state().task_config.ground_truth.discrepancy_detected
            if disc is True:
                polarity_counts["true"] += 1
            elif disc is False:
                polarity_counts["false"] += 1

    policy_results: Dict[str, Any] = {}
    for policy in policies:
        all_records: List[Dict[str, Any]] = []
        per_task: Dict[str, Any] = {}
        for task_id in task_list:
            task_records: List[Dict[str, Any]] = []
            for s in seeds:
                rec = policy.run_episode(env, task_id=task_id, seed=s)
                task_records.append(rec)
                all_records.append(rec)
            per_task[task_id] = _summarize(task_records)
        policy_results[policy.name] = {
            "overall": _summarize(all_records),
            "per_task": per_task,
        }

    report: Dict[str, Any] = {
        "num_seeds": num_seeds,
        "seed_range": [0, num_seeds - 1] if num_seeds > 0 else [],
        "tasks": task_list,
        "polarity_distribution": {
            "hard_greenwashing_detection": polarity_counts,
        },
        "policies": policy_results,
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate MetricTrace-Gym baseline policies.")
    parser.add_argument("--seeds", type=int, default=50, help="Number of procedural seeds (default: 50)")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/baseline_eval.json"),
        help="Output JSON path (default: results/baseline_eval.json)",
    )
    args = parser.parse_args()

    report = run_evaluation(num_seeds=args.seeds, output_path=args.output)
    print(f"Saved baseline evaluation ({args.seeds} seeds x {len(ALL_TASKS)} tasks) to {args.output}")
    for name, data in report["policies"].items():
        ov = data["overall"]
        print(
            f"  {name:18s} | mean_score={ov['mean_score']:.4f} "
            f"| success_rate={ov['success_rate']:.2%} | mean_steps={ov['mean_steps']:.2f}"
        )


if __name__ == "__main__":
    main()
