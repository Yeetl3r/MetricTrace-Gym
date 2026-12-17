"""
MetricTrace-Gym: Server-Side Environment Logic
==============================================
Core RL environment implementing reset(), step(), and state() with:
  - Default deterministic 12-page ESG report fixture (seed=None)
  - Seeded procedural ESG report & task generator (seed=<int>) with
    randomized company names, shuffled page numbers, distractor pages,
    randomized metrics/units (kg vs. tonne, litre vs. megalitre), and
    50/50 randomized greenwashing polarity
  - Anti-reward-hacking tracking (unique evidence pages and tables)
  - Unified task_config.reward_weights wired directly into grading
  - Deterministic programmatic grading (0.001-0.999)
"""

from __future__ import annotations

import copy
import math
import random
import re
from typing import Any, Dict, List, Optional, Set, Tuple

try:
    from ..models import (
        Action,
        ActionType,
        GroundTruth,
        Observation,
        PageContent,
        State,
        StepRecord,
        TableData,
        TaskConfig,
    )
except (ImportError, ValueError):
    from models import (
        Action,
        ActionType,
        GroundTruth,
        Observation,
        PageContent,
        State,
        StepRecord,
        TableData,
        TaskConfig,
    )


# ═══════════════════════════════════════════════════════════════════════════
# REWARD WEIGHTS (SINGLE SOURCE OF TRUTH FOR STEP SHAPING & SUBMISSION GRADING)
# ═══════════════════════════════════════════════════════════════════════════

DEFAULT_REWARD_WEIGHTS: Dict[str, float] = {
    "evidence_page": 0.10,
    "all_evidence_pages": 0.05,
    "evidence_table": 0.05,
    "first_evidence_table": 0.15,
    "valid_schema": 0.10,
    "metric_name": 0.05,
    "correct_unit": 0.10,
    "exact_value": 0.35,
    "close_value": 0.20,
    "approx_value": 0.10,
    "evidence_pages_cited": 0.05,
    "discrepancy_correct": 0.20,
    "discrepancy_wrong": -0.10,
    "narrative_quality": 0.10,
    "invalid_action": -0.05,
    "no_match_search": -0.02,
}


# ═══════════════════════════════════════════════════════════════════════════
# DEFAULT DOCUMENT STORE (seed=None backwards-compatible fixture)
# ═══════════════════════════════════════════════════════════════════════════


def _build_document_store() -> List[PageContent]:
    """Build the default deterministic 12-page ESG sustainability report."""
    pages: List[PageContent] = []

    # Page 1: Cover
    pages.append(PageContent(
        page_number=1,
        title="FY2024 Sustainability Report - GreenCorp Industries",
        body_text=(
            "GreenCorp Industries Annual Sustainability Report for the fiscal "
            "year ending December 31, 2024. Prepared in accordance with the "
            "Corporate Sustainability Reporting Directive (CSRD) and aligned "
            "with ISSB S1/S2 standards. This report covers environmental, "
            "social, and governance metrics across all global operations."
        ),
        tables=[],
        has_tables=False,
    ))

    # Page 2: CEO Letter / Narrative Claims
    pages.append(PageContent(
        page_number=2,
        title="Letter from the CEO",
        body_text=(
            "Dear Stakeholders, I am proud to report that GreenCorp has made "
            "significant strides in sustainability this year. We achieved a "
            "10% reduction in our total greenhouse gas emissions compared to "
            "the prior year. Our Scope 1 emissions decreased markedly thanks "
            "to our transition to renewable energy at three manufacturing "
            "facilities. Water consumption intensity dropped by 15%, and our "
            "social programs now reach over 50,000 community members. "
            "We remain committed to net-zero by 2040."
        ),
        tables=[],
        has_tables=False,
    ))

    # Page 3: Environmental Summary
    pages.append(PageContent(
        page_number=3,
        title="Environmental Performance Summary",
        body_text=(
            "This section provides a high-level overview of GreenCorp's "
            "environmental performance for FY2024. Detailed breakdowns of "
            "emissions, energy usage, water consumption, and waste management "
            "are provided in subsequent sections."
        ),
        tables=[TableData(
            headers=["Metric", "FY2023", "FY2024", "Unit", "Change (%)"],
            rows=[
                ["Total GHG Emissions", "125,000", "128,750", "metric tons CO2e", "+3.0%"],
                ["Scope 1 Emissions", "45,000", "47,250", "metric tons CO2e", "+5.0%"],
                ["Scope 2 Emissions", "60,000", "58,200", "metric tons CO2e", "-3.0%"],
                ["Scope 3 Emissions", "20,000", "23,300", "metric tons CO2e", "+16.5%"],
                ["Total Water Consumption", "8.5", "7.2", "megalitres", "-15.3%"],
                ["Total Energy Use", "1,200,000", "1,150,000", "MWh", "-4.2%"],
                ["Waste Generated", "15,000", "14,200", "metric tons", "-5.3%"],
            ],
            caption="Table 3.1: Environmental KPIs Year-over-Year",
        )],
        has_tables=True,
    ))

    # Page 4: Scope 1 Emissions Detail - Facility Breakdown
    pages.append(PageContent(
        page_number=4,
        title="Scope 1 Emissions - Facility Breakdown",
        body_text=(
            "Scope 1 emissions comprise direct GHG emissions from owned or "
            "controlled sources. Below is the breakdown by facility for FY2024. "
            "All values are reported in metric tons of CO2 equivalent (CO2e) "
            "unless otherwise indicated."
        ),
        tables=[TableData(
            headers=["Facility", "Region", "Emissions (tCO2e)", "Fuel Type"],
            rows=[
                ["Houston Refinery", "North America", "18,500", "Natural Gas"],
                ["Rotterdam Plant", "Europe", "12,300", "Diesel / Gas"],
                ["Shanghai Complex", "Asia-Pacific", "9,200", "Coal / Gas"],
                ["Lagos Terminal", "Africa", "4,750", "Diesel"],
            ],
            caption="Table 4.1: Scope 1 Emissions by Facility (FY2024)",
        )],
        has_tables=True,
    ))

    # Page 5: Scope 1 Emissions Detail - Mobile Combustion
    pages.append(PageContent(
        page_number=5,
        title="Scope 1 Emissions - Mobile & Fugitive Sources",
        body_text=(
            "In addition to stationary combustion, GreenCorp reports mobile "
            "combustion from its owned fleet and fugitive emissions from "
            "refrigerant leaks and process venting. Note: fleet emissions "
            "are reported in kilograms of CO2e and must be converted."
        ),
        tables=[TableData(
            headers=["Source", "Emissions", "Unit"],
            rows=[
                ["Company Fleet - Trucks", "1,850,000", "kg CO2e"],
                ["Company Fleet - Aviation", "650,000", "kg CO2e"],
                ["Fugitive - Refrigerants", "120", "metric tons CO2e"],
                ["Fugitive - Process Venting", "80", "metric tons CO2e"],
            ],
            caption="Table 5.1: Mobile and Fugitive Scope 1 Emissions (FY2024)",
        )],
        has_tables=True,
    ))

    # Page 6: Water Consumption
    pages.append(PageContent(
        page_number=6,
        title="Water Stewardship",
        body_text=(
            "GreenCorp is committed to responsible water management. "
            "Total water withdrawal decreased by 15.3% year-over-year, "
            "driven by closed-loop cooling systems installed at the "
            "Houston and Rotterdam facilities."
        ),
        tables=[TableData(
            headers=["Metric", "Value", "Unit"],
            rows=[
                ["Total Water Consumption", "7.2", "megalitres"],
                ["Water Recycled", "3.1", "megalitres"],
                ["Water Discharged", "4.1", "megalitres"],
                ["Water Intensity", "0.006", "megalitres / $M revenue"],
            ],
            caption="Table 6.1: Water Consumption Metrics (FY2024)",
        )],
        has_tables=True,
    ))

    # Page 7: Energy
    pages.append(PageContent(
        page_number=7,
        title="Energy Management",
        body_text=(
            "Total energy consumption was 1,150,000 MWh. Renewable energy "
            "accounted for 34% of total consumption, up from 28% in FY2023."
        ),
        tables=[TableData(
            headers=["Source", "MWh", "% of Total"],
            rows=[
                ["Natural Gas", "520,000", "45.2%"],
                ["Grid Electricity", "239,000", "20.8%"],
                ["Solar PV", "195,500", "17.0%"],
                ["Wind", "150,000", "13.0%"],
                ["Other Renewables", "45,500", "4.0%"],
            ],
            caption="Table 7.1: Energy Consumption by Source (FY2024)",
        )],
        has_tables=True,
    ))

    # Page 8: Social - Workforce
    pages.append(PageContent(
        page_number=8,
        title="Social - Workforce & Diversity",
        body_text=(
            "GreenCorp employs 24,500 full-time employees globally. "
            "Gender diversity in leadership increased to 38% women, "
            "exceeding our 2024 target of 35%."
        ),
        tables=[TableData(
            headers=["Metric", "FY2023", "FY2024"],
            rows=[
                ["Total Employees", "23,100", "24,500"],
                ["Women in Leadership (%)", "32%", "38%"],
                ["Employee Turnover (%)", "14.2%", "11.8%"],
                ["Training Hours per Employee", "42", "48"],
                ["LTIR (Lost Time Injury Rate)", "0.85", "0.72"],
            ],
            caption="Table 8.1: Workforce KPIs",
        )],
        has_tables=True,
    ))

    # Page 9: Social - Community
    pages.append(PageContent(
        page_number=9,
        title="Social - Community Investment",
        body_text=(
            "GreenCorp invested $12.4M in community programs in FY2024, "
            "a 22% increase from the prior year. Programs span education, "
            "health, and environmental restoration."
        ),
        tables=[],
        has_tables=False,
    ))

    # Page 10: Governance
    pages.append(PageContent(
        page_number=10,
        title="Governance - Board & Ethics",
        body_text=(
            "The Board of Directors comprises 12 members, with 5 independent "
            "directors. The ESG Committee meets quarterly. Zero material "
            "compliance violations were reported in FY2024."
        ),
        tables=[TableData(
            headers=["Metric", "Value"],
            rows=[
                ["Board Size", "12"],
                ["Independent Directors", "5"],
                ["Board Gender Diversity (%)", "33%"],
                ["ESG Committee Meetings", "4"],
                ["Material Compliance Violations", "0"],
                ["Anti-Corruption Training Completion (%)", "98%"],
            ],
            caption="Table 10.1: Governance KPIs",
        )],
        has_tables=True,
    ))

    # Page 11: CSRD Alignment Index
    pages.append(PageContent(
        page_number=11,
        title="CSRD & ISSB Alignment Index",
        body_text=(
            "This section maps GreenCorp's reported metrics to the EU's "
            "Corporate Sustainability Reporting Directive (CSRD) European "
            "Sustainability Reporting Standards (ESRS) and ISSB S1/S2 "
            "disclosure requirements."
        ),
        tables=[TableData(
            headers=["ESRS Standard", "Disclosure", "Reported", "Page Ref"],
            rows=[
                ["E1", "Climate Change - Scope 1", "Yes", "4, 5"],
                ["E1", "Climate Change - Scope 2", "Yes", "3"],
                ["E1", "Climate Change - Scope 3", "Yes", "3"],
                ["E3", "Water & Marine Resources", "Yes", "6"],
                ["S1", "Own Workforce", "Yes", "8"],
                ["G1", "Business Conduct", "Yes", "10"],
            ],
            caption="Table 11.1: CSRD/ESRS Alignment Matrix",
        )],
        has_tables=True,
    ))

    # Page 12: Appendix - Methodology
    pages.append(PageContent(
        page_number=12,
        title="Appendix: Methodology & Assurance",
        body_text=(
            "Emission factors sourced from DEFRA 2024 and EPA eGRID. "
            "GWP values use AR6 100-year potentials. Water data measured "
            "via on-site flow meters with +/-2% accuracy. Independent "
            "limited assurance provided by Deloitte LLP."
        ),
        tables=[],
        has_tables=False,
    ))

    return pages


# ═══════════════════════════════════════════════════════════════════════════
# PROCEDURAL ESG REPORT & TASK GENERATOR (seed: int)
# ═══════════════════════════════════════════════════════════════════════════

_COMPANY_PREFIXES: List[str] = [
    "Nordic", "Meridian", "Solstice", "Vanguard", "Boreal", "Cascade",
    "Helios", "Veridian", "Kestrel", "Cobalt", "Stratos", "Oakhaven",
    "Redwood", "TerraNova", "Alpen", "Cinder",
]

_COMPANY_SUFFIXES: List[str] = [
    "Industries", "Manufacturing", "Materials", "Energy", "Logistics",
    "Chemicals", "Holdings", "Resources", "Systems", "Group",
]

_FACILITY_POOL: List[Tuple[str, str, str]] = [
    ("Houston Refinery", "North America", "Natural Gas"),
    ("Rotterdam Plant", "Europe", "Diesel / Gas"),
    ("Shanghai Complex", "Asia-Pacific", "Coal / Gas"),
    ("Lagos Terminal", "Africa", "Diesel"),
    ("Antwerp Hub", "Europe", "Natural Gas"),
    ("Osaka Mill", "Asia-Pacific", "LNG"),
    ("Hamburg Works", "Europe", "Natural Gas"),
    ("Monterrey Foundry", "North America", "Diesel / Gas"),
    ("Singapore Terminal", "Asia-Pacific", "Marine Fuel"),
    ("Lyon Facility", "Europe", "Biogas / Gas"),
]

_DISTRACTOR_SPECS: List[Tuple[str, str, Optional[Tuple[List[str], List[List[str]]]]]] = [
    (
        "Supply Chain Resilience",
        "Tier-1 suppliers undergo annual sustainability audits covering labor practices and environmental controls.",
        (
            ["Region", "Audited Suppliers", "Compliance (%)"],
            [["North America", "142", "94%"], ["Europe", "198", "97%"], ["Asia-Pacific", "215", "91%"]],
        ),
    ),
    (
        "Biodiversity & Land Use",
        "Operational footprints near protected habitats are monitored under TNFD guidance with annual habitat restoration offsets.",
        (
            ["Site Category", "Hectares Restored", "Status"],
            [["Wetlands", "48", "Active"], ["Reforestation", "112", "Active"]],
        ),
    ),
    (
        "Circular Economy & Packaging",
        "Recycled content across secondary packaging increased through closed-loop vendor take-back programs.",
        (
            ["Material", "Recycled Share (%)", "Target (%)"],
            [["Corrugated Fiber", "78%", "80%"], ["Industrial Pallets", "64%", "70%"]],
        ),
    ),
    (
        "Cybersecurity & Data Privacy",
        "Information security management conforms to ISO 27001 with quarterly penetration testing and zero reportable data breaches.",
        None,
    ),
    (
        "Climate Risk Scenario Analysis",
        "Physical and transition risks are modeled under IEA NZE 2050 and NGFS Delayed Transition scenarios over 10- and 20-year horizons.",
        (
            ["Scenario", "Horizon", "Estimated CapEx ($M)"],
            [["IEA NZE 2050", "2035", "84.0"], ["Delayed Transition", "2040", "52.5"]],
        ),
    ),
    (
        "Tax Transparency & Public Policy",
        "Country-by-country tax contributions and trade association memberships are disclosed annually to the Audit Committee.",
        None,
    ),
    (
        "Employee Health & Safety",
        "Zero-harm safety programs cover all permanent staff and on-site contractors across manufacturing hubs.",
        (
            ["Indicator", "FY2023", "FY2024"],
            [["Near-Miss Reports", "412", "538"], ["Safety Audits Completed", "64", "78"]],
        ),
    ),
    (
        "Product Stewardship & R&D",
        "Low-carbon process engineering accounted for over one-third of capital R&D expenditure in FY2024.",
        None,
    ),
]


def _fmt_num(val: float) -> str:
    """Format a number cleanly with commas (int if whole, else up to 2 decimals)."""
    if abs(val - round(val)) < 1e-6:
        return f"{int(round(val)):,}"
    return f"{val:,.2f}".rstrip("0").rstrip(".")


def _generate_procedural_episode(task_id: str, seed: int) -> Tuple[List[PageContent], TaskConfig]:
    """Deterministically synthesize a randomized ESG report and matching TaskConfig."""
    if task_id not in TASKS:
        valid = ", ".join(TASKS.keys())
        raise ValueError(f"Unknown task_id '{task_id}'. Valid tasks: {valid}")

    rng = random.Random(seed)
    company = f"{rng.choice(_COMPANY_PREFIXES)} {rng.choice(_COMPANY_SUFFIXES)}"

    # ── Water metrics (randomized megalitres vs. litres) ──
    water_ml_fy24 = round(rng.uniform(3.2, 26.5), 2)
    water_delta_pct = round(rng.uniform(-22.0, 12.0), 1)
    water_ml_fy23 = round(water_ml_fy24 / (1.0 + water_delta_pct / 100.0), 2)
    water_unit = rng.choice(["megalitres", "litres"])
    if water_unit == "litres":
        water_val_fy24 = float(int(round(water_ml_fy24 * 1_000_000)))
        water_val_fy23 = float(int(round(water_ml_fy23 * 1_000_000)))
        water_recycled = float(int(round(water_ml_fy24 * rng.uniform(0.25, 0.48) * 1_000_000)))
        water_discharged = max(0.0, water_val_fy24 - water_recycled)
    else:
        water_val_fy24 = water_ml_fy24
        water_val_fy23 = water_ml_fy23
        water_recycled = round(water_ml_fy24 * rng.uniform(0.25, 0.48), 2)
        water_discharged = round(max(0.1, water_ml_fy24 - water_recycled), 2)
    water_change_str = f"{water_delta_pct:+.1f}%"

    # ── Scope 1 facility + mobile/fugitive metrics (randomized kg vs. tCO2e) ──
    n_facilities = rng.randint(3, 5)
    chosen_facilities = rng.sample(_FACILITY_POOL, k=n_facilities)
    facility_unit = rng.choice(["tCO2e", "kg CO2e"])
    facility_rows: List[List[str]] = []
    stationary_total_tco2e = 0.0
    for fac_name, region, fuel in chosen_facilities:
        t_val = float(rng.randint(250, 2200) * 10)
        stationary_total_tco2e += t_val
        disp = _fmt_num(t_val * 1000.0) if facility_unit == "kg CO2e" else _fmt_num(t_val)
        facility_rows.append([fac_name, region, disp, fuel])

    mobile_specs = [
        ("Company Fleet - Trucks", rng.randint(400, 3200)),
        ("Company Fleet - Aviation", rng.randint(150, 1400)),
        ("Fugitive - Refrigerants", rng.randint(40, 350)),
        ("Fugitive - Process Venting", rng.randint(30, 260)),
    ]
    mobile_rows: List[List[str]] = []
    mobile_fugitive_total_tco2e = 0.0
    for src_name, t_val in mobile_specs:
        row_unit = rng.choice(["kg CO2e", "metric tons CO2e"])
        mobile_fugitive_total_tco2e += float(t_val)
        disp = _fmt_num(t_val * 1000.0) if row_unit == "kg CO2e" else _fmt_num(t_val)
        mobile_rows.append([src_name, disp, row_unit])

    scope1_true_tco2e = round(stationary_total_tco2e + mobile_fugitive_total_tco2e, 2)
    # Summary table reports a slightly rounded Scope 1 figure (~0.4% offset)
    scope1_summary_tco2e = round(scope1_true_tco2e / 250.0) * 250.0
    if abs(scope1_summary_tco2e - scope1_true_tco2e) < 1.0:
        scope1_summary_tco2e += 200.0

    # ── Total GHG & 50/50 randomized greenwashing polarity ──
    is_greenwashing = rng.choice([True, False])
    claimed_reduction_pct = rng.randint(8, 20)
    scope2_tco2e = float(rng.randint(25, 90) * 1000)
    scope3_tco2e = float(rng.randint(15, 70) * 1000)
    ghg_fy24_tco2e = round(scope1_summary_tco2e + scope2_tco2e + scope3_tco2e, 0)

    if is_greenwashing:
        actual_pct_change = round(rng.uniform(2.5, 14.5), 1)
        ghg_fy23_tco2e = round(ghg_fy24_tco2e / (1.0 + actual_pct_change / 100.0), 0)
    else:
        actual_pct_change = -round(claimed_reduction_pct + rng.uniform(-0.3, 0.4), 1)
        ghg_fy23_tco2e = round(ghg_fy24_tco2e / (1.0 + actual_pct_change / 100.0), 0)

    exact_ghg_change_pct = ((ghg_fy24_tco2e - ghg_fy23_tco2e) / ghg_fy23_tco2e) * 100.0
    ghg_change_str = f"{exact_ghg_change_pct:+.1f}%"

    summary_ghg_unit = rng.choice(["metric tons CO2e", "kg CO2e"])
    ghg_scale = 1000.0 if summary_ghg_unit == "kg CO2e" else 1.0

    scope1_fy23_tco2e = round(scope1_summary_tco2e * rng.uniform(0.92, 1.08), 0)
    scope2_fy23_tco2e = round(scope2_tco2e * rng.uniform(0.92, 1.08), 0)
    scope3_fy23_tco2e = max(1000.0, ghg_fy23_tco2e - scope1_fy23_tco2e - scope2_fy23_tco2e)

    energy_mwh = rng.randint(400, 2200) * 1000
    waste_mt = rng.randint(5, 35) * 1000

    # ── Build semantic page templates (temporary page_number=0 before shuffle) ──
    cover_page = PageContent(
        page_number=1,
        title=f"FY2024 Sustainability Report - {company}",
        body_text=(
            f"{company} Annual Sustainability Report for the fiscal year ending "
            "December 31, 2024. Prepared in accordance with CSRD / ESRS and "
            "aligned with ISSB S1/S2 standards."
        ),
        tables=[],
        has_tables=False,
    )

    tagged_pages: List[Tuple[str, PageContent]] = [
        (
            "ceo",
            PageContent(
                page_number=0,
                title="Letter from the CEO",
                body_text=(
                    f"Dear Stakeholders, {company} continued executing its climate "
                    f"transition plan in FY2024. We achieved a {claimed_reduction_pct}% "
                    "reduction in our total greenhouse gas emissions compared to the "
                    "prior year while investing in operational efficiency and renewable "
                    "power across our sites. We remain committed to transparent CSRD "
                    "and ISSB disclosures."
                ),
                tables=[],
                has_tables=False,
            ),
        ),
        (
            "summary",
            PageContent(
                page_number=0,
                title="Environmental Performance Summary",
                body_text=(
                    f"High-level overview of {company}'s FY2024 environmental KPIs. "
                    f"Note: emissions values in this summary table are reported in {summary_ghg_unit}."
                ),
                tables=[TableData(
                    headers=["Metric", "FY2023", "FY2024", "Unit", "Change (%)"],
                    rows=[
                        [
                            "Total GHG Emissions",
                            _fmt_num(ghg_fy23_tco2e * ghg_scale),
                            _fmt_num(ghg_fy24_tco2e * ghg_scale),
                            summary_ghg_unit,
                            ghg_change_str,
                        ],
                        [
                            "Scope 1 Emissions",
                            _fmt_num(scope1_fy23_tco2e * ghg_scale),
                            _fmt_num(scope1_summary_tco2e * ghg_scale),
                            summary_ghg_unit,
                            f"{((scope1_summary_tco2e - scope1_fy23_tco2e) / scope1_fy23_tco2e) * 100.0:+.1f}%",
                        ],
                        [
                            "Scope 2 Emissions",
                            _fmt_num(scope2_fy23_tco2e * ghg_scale),
                            _fmt_num(scope2_tco2e * ghg_scale),
                            summary_ghg_unit,
                            f"{((scope2_tco2e - scope2_fy23_tco2e) / scope2_fy23_tco2e) * 100.0:+.1f}%",
                        ],
                        [
                            "Scope 3 Emissions",
                            _fmt_num(scope3_fy23_tco2e * ghg_scale),
                            _fmt_num(scope3_tco2e * ghg_scale),
                            summary_ghg_unit,
                            f"{((scope3_tco2e - scope3_fy23_tco2e) / scope3_fy23_tco2e) * 100.0:+.1f}%",
                        ],
                        [
                            "Total Water Consumption",
                            _fmt_num(water_val_fy23),
                            _fmt_num(water_val_fy24),
                            water_unit,
                            water_change_str,
                        ],
                        [
                            "Total Energy Use",
                            _fmt_num(int(energy_mwh * 1.04)),
                            _fmt_num(energy_mwh),
                            "MWh",
                            "-3.8%",
                        ],
                        [
                            "Waste Generated",
                            _fmt_num(int(waste_mt * 1.05)),
                            _fmt_num(waste_mt),
                            "metric tons",
                            "-4.8%",
                        ],
                    ],
                    caption="Table: Environmental KPIs Year-over-Year",
                )],
                has_tables=True,
            ),
        ),
        (
            "facility",
            PageContent(
                page_number=0,
                title="Scope 1 Emissions - Facility Breakdown",
                body_text=(
                    f"Direct stationary combustion emissions by facility for {company} in FY2024. "
                    f"Facility figures in the table below are reported in {facility_unit}."
                ),
                tables=[TableData(
                    headers=["Facility", "Region", f"Emissions ({facility_unit})", "Fuel Type"],
                    rows=facility_rows,
                    caption="Table: Scope 1 Emissions by Facility (FY2024)",
                )],
                has_tables=True,
            ),
        ),
        (
            "mobile",
            PageContent(
                page_number=0,
                title="Scope 1 Emissions - Mobile & Fugitive Sources",
                body_text=(
                    f"Mobile fleet combustion and fugitive emissions for {company} in FY2024. "
                    "Check each row's Unit column carefully (kg CO2e vs. metric tons CO2e) before aggregating."
                ),
                tables=[TableData(
                    headers=["Source", "Emissions", "Unit"],
                    rows=mobile_rows,
                    caption="Table: Mobile and Fugitive Scope 1 Emissions (FY2024)",
                )],
                has_tables=True,
            ),
        ),
        (
            "water",
            PageContent(
                page_number=0,
                title="Water Stewardship",
                body_text=(
                    f"{company} monitors water withdrawal, recycling, and discharge across operating facilities. "
                    f"Year-over-year water consumption changed by {water_change_str}, reported in {water_unit}."
                ),
                tables=[TableData(
                    headers=["Metric", "Value", "Unit"],
                    rows=[
                        ["Total Water Consumption", _fmt_num(water_val_fy24), water_unit],
                        ["Water Recycled", _fmt_num(water_recycled), water_unit],
                        ["Water Discharged", _fmt_num(water_discharged), water_unit],
                    ],
                    caption="Table: Water Consumption Metrics (FY2024)",
                )],
                has_tables=True,
            ),
        ),
        (
            "energy",
            PageContent(
                page_number=0,
                title="Energy Management",
                body_text=(
                    f"Total energy consumption at {company} was {_fmt_num(energy_mwh)} MWh in FY2024."
                ),
                tables=[TableData(
                    headers=["Source", "MWh", "% of Total"],
                    rows=[
                        ["Natural Gas", _fmt_num(int(energy_mwh * 0.45)), "45.0%"],
                        ["Grid Electricity", _fmt_num(int(energy_mwh * 0.25)), "25.0%"],
                        ["Solar & Wind", _fmt_num(int(energy_mwh * 0.30)), "30.0%"],
                    ],
                    caption="Table: Energy Consumption by Source (FY2024)",
                )],
                has_tables=True,
            ),
        ),
        (
            "workforce",
            PageContent(
                page_number=0,
                title="Social - Workforce & Diversity",
                body_text=f"{company} workforce statistics for FY2024.",
                tables=[TableData(
                    headers=["Metric", "FY2023", "FY2024"],
                    rows=[
                        ["Total Employees", _fmt_num(rng.randint(8, 35) * 500), _fmt_num(rng.randint(8, 35) * 500)],
                        ["Women in Leadership (%)", f"{rng.randint(25, 38)}%", f"{rng.randint(30, 46)}%"],
                        ["LTIR (Lost Time Injury Rate)", f"{rng.uniform(0.6, 1.2):.2f}", f"{rng.uniform(0.4, 1.0):.2f}"],
                    ],
                    caption="Table: Workforce KPIs",
                )],
                has_tables=True,
            ),
        ),
        (
            "governance",
            PageContent(
                page_number=0,
                title="Governance - Board & Ethics",
                body_text=f"Board oversight and ethics compliance summary for {company}.",
                tables=[TableData(
                    headers=["Metric", "Value"],
                    rows=[
                        ["Board Size", str(rng.randint(8, 15))],
                        ["Independent Directors", str(rng.randint(4, 9))],
                        ["Material Compliance Violations", "0"],
                    ],
                    caption="Table: Governance KPIs",
                )],
                has_tables=True,
            ),
        ),
        (
            "appendix",
            PageContent(
                page_number=0,
                title="Appendix: Methodology & Assurance",
                body_text=(
                    "Emission factors follow DEFRA 2024 and EPA eGRID methodologies with AR6 GWP100 values. "
                    "1 metric ton CO2e = 1,000 kg CO2e. 1 megalitre = 1,000,000 litres."
                ),
                tables=[],
                has_tables=False,
            ),
        ),
    ]

    # Add 2-6 randomized distractor pages
    n_distractors = rng.randint(2, 6)
    for idx, (d_title, d_body, d_table) in enumerate(rng.sample(_DISTRACTOR_SPECS, k=n_distractors)):
        tables_list: List[TableData] = []
        if d_table is not None:
            headers, rows = d_table
            tables_list.append(TableData(headers=headers, rows=rows, caption=f"Table: {d_title}"))
        tagged_pages.append((
            f"distractor_{idx}",
            PageContent(
                page_number=0,
                title=d_title,
                body_text=f"{company} - {d_body}",
                tables=tables_list,
                has_tables=len(tables_list) > 0,
            ),
        ))

    # Placeholder for CSRD index (populated after shuffling page numbers)
    tagged_pages.append((
        "index",
        PageContent(
            page_number=0,
            title="CSRD & ISSB Alignment Index",
            body_text=f"Maps {company}'s disclosures to CSRD ESRS and ISSB S1/S2 page references.",
            tables=[],
            has_tables=True,
        ),
    ))

    # Shuffle all non-cover pages and assign sequential 1-indexed page numbers
    rng.shuffle(tagged_pages)
    tag_to_page: Dict[str, int] = {}
    pages: List[PageContent] = [cover_page]
    for offset, (tag, page_obj) in enumerate(tagged_pages, start=2):
        page_obj.page_number = offset
        tag_to_page[tag] = offset
        pages.append(page_obj)

    # Populate CSRD index table with the real shuffled page numbers
    index_page = pages[tag_to_page["index"] - 1]
    index_page.tables = [
        TableData(
            headers=["ESRS Standard", "Disclosure", "Reported", "Page Ref"],
            rows=[
                ["E1", "Climate Change - Scope 1", "Yes", f"{tag_to_page['facility']}, {tag_to_page['mobile']}"],
                ["E1", "Climate Change - Summary", "Yes", str(tag_to_page["summary"])],
                ["E3", "Water & Marine Resources", "Yes", str(tag_to_page["water"])],
                ["S1", "Own Workforce", "Yes", str(tag_to_page["workforce"])],
                ["G1", "Business Conduct", "Yes", str(tag_to_page["governance"])],
            ],
            caption="Table: CSRD/ESRS Alignment Matrix",
        )
    ]

    # Build matching TaskConfig for the requested task_id
    if task_id == "easy_water_consumption":
        task_cfg = TaskConfig(
            task_id="easy_water_consumption",
            task_name="Extract Total Water Consumption",
            difficulty="easy",
            description=(
                f"Extract the 'Total Water Consumption' for FY2024 from {company}'s "
                "Water Stewardship table. Report the numeric value and its unit "
                "exactly as listed in that table."
            ),
            ground_truth=GroundTruth(
                metric_name="Total Water Consumption",
                value=water_val_fy24,
                unit=water_unit,
                tolerance=0.01,
                evidence_pages=[tag_to_page["water"]],
            ),
            max_steps=12,
            reward_weights=dict(DEFAULT_REWARD_WEIGHTS),
        )
    elif task_id == "medium_scope1_aggregation":
        task_cfg = TaskConfig(
            task_id="medium_scope1_aggregation",
            task_name="Aggregate Scope 1 Emissions",
            difficulty="medium",
            description=(
                f"Calculate the total Scope 1 GHG emissions for FY2024 for {company} "
                "by aggregating the Facility Breakdown table and the Mobile & Fugitive "
                "Sources table. Convert any kg CO2e values to metric tons CO2e "
                "(1 metric ton = 1,000 kg) and report the total in metric tons CO2e."
            ),
            ground_truth=GroundTruth(
                metric_name="Scope 1 Emissions",
                value=scope1_true_tco2e,
                unit="metric_tons_co2e",
                tolerance=0.02,
                evidence_pages=sorted([tag_to_page["facility"], tag_to_page["mobile"]]),
            ),
            max_steps=18,
            reward_weights=dict(DEFAULT_REWARD_WEIGHTS),
        )
    else:
        keywords = (
            ["increase", "greenwashing", "discrepancy", "misleading"]
            if is_greenwashing
            else ["consistent", "verified", "accurate", "reduction", "confirmed"]
        )
        task_cfg = TaskConfig(
            task_id="hard_greenwashing_detection",
            task_name="Detect Greenwashing Discrepancy",
            difficulty="hard",
            description=(
                f"Cross-validate the CEO's narrative claims in {company}'s report "
                "against the quantitative Environmental Performance Summary table. "
                "Verify whether the CEO's claimed percentage change in total greenhouse "
                "gas emissions matches the actual FY2023-to-FY2024 data. Report the actual "
                "Total GHG Emissions for FY2024 in metric tons CO2e (convert from kg CO2e "
                "if needed), set discrepancy_detected to true if the narrative contradicts "
                "the data or false if it is consistent, and provide a narrative_assessment."
            ),
            ground_truth=GroundTruth(
                metric_name="Total GHG Emissions",
                value=ghg_fy24_tco2e,
                unit="metric_tons_co2e",
                tolerance=0.01,
                evidence_pages=sorted([tag_to_page["ceo"], tag_to_page["summary"]]),
                discrepancy_detected=is_greenwashing,
                narrative_keywords=keywords,
            ),
            max_steps=20,
            reward_weights=dict(DEFAULT_REWARD_WEIGHTS),
        )

    return pages, task_cfg


# ═══════════════════════════════════════════════════════════════════════════
# DEFAULT TASK DEFINITIONS (seed=None)
# ═══════════════════════════════════════════════════════════════════════════

TASKS: Dict[str, TaskConfig] = {
    # --- EASY ---------------------------------------------------------------
    "easy_water_consumption": TaskConfig(
        task_id="easy_water_consumption",
        task_name="Extract Total Water Consumption",
        difficulty="easy",
        description=(
            "Extract the 'Total Water Consumption' for FY2024 from the "
            "sustainability report. The metric is explicitly labeled in "
            "a structured table. Report the value and its unit."
        ),
        ground_truth=GroundTruth(
            metric_name="Total Water Consumption",
            value=7.2,
            unit="megalitres",
            tolerance=0.01,
            evidence_pages=[6],
        ),
        max_steps=10,
        reward_weights=dict(DEFAULT_REWARD_WEIGHTS),
    ),

    # --- MEDIUM -------------------------------------------------------------
    "medium_scope1_aggregation": TaskConfig(
        task_id="medium_scope1_aggregation",
        task_name="Aggregate Scope 1 Emissions",
        difficulty="medium",
        description=(
            "Calculate the total Scope 1 GHG emissions for FY2024 by "
            "aggregating data from multiple tables across the report. "
            "You must find facility-level stationary combustion data, "
            "mobile combustion data (note: fleet emissions are in kg CO2e "
            "and need conversion to metric tons), and fugitive emissions. "
            "Report the total in metric tons CO2e."
        ),
        ground_truth=GroundTruth(
            metric_name="Scope 1 Emissions",
            # Facilities: 18500 + 12300 + 9200 + 4750 = 44750
            # Fleet: (1850000 + 650000) / 1000 = 2500
            # Fugitive: 120 + 80 = 200
            # Total: 44750 + 2500 + 200 = 47450
            value=47450.0,
            unit="metric_tons_co2e",
            tolerance=0.02,
            evidence_pages=[4, 5],
        ),
        max_steps=15,
        reward_weights=dict(DEFAULT_REWARD_WEIGHTS),
    ),

    # --- HARD ---------------------------------------------------------------
    "hard_greenwashing_detection": TaskConfig(
        task_id="hard_greenwashing_detection",
        task_name="Detect Greenwashing Discrepancy",
        difficulty="hard",
        description=(
            "Cross-validate the CEO's narrative claims against the "
            "quantitative data in the report. The CEO claims a '10% "
            "reduction in total greenhouse gas emissions.' Verify this "
            "claim against the actual emissions data. Report the actual "
            "Total GHG Emissions for FY2024, the correct unit, and "
            "whether a greenwashing discrepancy exists. The narrative "
            "claims a reduction, but the data may tell a different story."
        ),
        ground_truth=GroundTruth(
            metric_name="Total GHG Emissions",
            value=128750.0,
            unit="metric_tons_co2e",
            tolerance=0.01,
            evidence_pages=[2, 3],
            discrepancy_detected=True,
            narrative_keywords=["increase", "greenwashing", "discrepancy", "misleading"],
        ),
        max_steps=20,
        reward_weights=dict(DEFAULT_REWARD_WEIGHTS),
    ),
}


# ═══════════════════════════════════════════════════════════════════════════
# ENVIRONMENT CLASS
# ═══════════════════════════════════════════════════════════════════════════


class ESGAuditEnvironment:
    """
    Stateful RL environment for ESG auditing.

    Implements the OpenEnv 3-API contract:
        reset(task_id, seed=None) -> Observation
        step(action)              -> (Observation, reward, done, info)
        state()                   -> State
    """

    def __init__(self) -> None:
        self._state: Optional[State] = None
        self._default_document_store: List[PageContent] = _build_document_store()
        self.visited_evidence_pages: Set[int] = set()
        self.extracted_evidence_tables: Set[Tuple[int, int]] = set()

    # ── reset ──────────────────────────────────────────────────────────────

    def reset(self, task_id: str, seed: Optional[int] = None) -> Observation:
        """Initialise a new episode for the given task and optional RNG seed."""
        if task_id not in TASKS:
            valid = ", ".join(TASKS.keys())
            raise ValueError(f"Unknown task_id '{task_id}'. Valid tasks: {valid}")

        if seed is None:
            document_pages = copy.deepcopy(self._default_document_store)
            task_config = copy.deepcopy(TASKS[task_id])
        else:
            document_pages, task_config = _generate_procedural_episode(task_id, seed)

        self.visited_evidence_pages = set()
        self.extracted_evidence_tables = set()

        self._state = State(
            task_config=task_config,
            document_pages=document_pages,
            current_page_index=None,
            steps=[],
            cumulative_reward=0.0,
            done=False,
            submitted=False,
            final_score=0.001,
            pages_visited=[],
            tables_extracted=[],
            correct_pages_found=False,
            correct_table_extracted=False,
            partial_value_match=False,
            seed=seed,
        )

        return Observation(
            current_page=None,
            extracted_table=None,
            feedback="Episode started. Use actions to navigate the document and extract ESG metrics.",
            task_description=task_config.description,
            task_difficulty=task_config.difficulty,
            available_pages=len(document_pages),
            steps_taken=0,
            max_steps=task_config.max_steps,
            score=0.001,
            done=False,
            error=None,
        )

    # ── step ───────────────────────────────────────────────────────────────

    def step(self, action: Action) -> Tuple[Observation, float, bool, Dict[str, Any]]:
        """Execute one action and return (observation, reward, done, info)."""
        if self._state is None:
            raise RuntimeError("Environment not initialised. Call reset() first.")
        if self._state.done:
            raise RuntimeError("Episode is done. Call reset() to start a new episode.")

        state = self._state
        rw = self._weights()
        reward: float = 0.0
        feedback: str = ""
        error: Optional[str] = None
        current_page: Optional[PageContent] = None
        extracted_table: Optional[TableData] = None

        try:
            if action.action_type == ActionType.SEARCH_PAGE:
                current_page, reward, feedback, error = self._handle_search(action)
            elif action.action_type == ActionType.EXTRACT_TABLE:
                extracted_table, reward, feedback, error = self._handle_extract(action)
                current_page = (
                    state.document_pages[state.current_page_index]
                    if state.current_page_index is not None
                    else None
                )
            elif action.action_type == ActionType.SUBMIT_FINDING:
                reward, feedback, error = self._handle_submit(action)
                current_page = (
                    state.document_pages[state.current_page_index]
                    if state.current_page_index is not None
                    else None
                )
            else:
                error = f"Unknown action type: {action.action_type}"
                reward = rw["invalid_action"]
                feedback = error
        except Exception as exc:
            error = f"Malformed action: {str(exc)}"
            reward = rw["invalid_action"]
            feedback = f"Action error: {error}"

        # Penalty for invalid tool calls
        if error is not None and reward >= 0:
            reward = rw["invalid_action"]

        state.cumulative_reward += reward

        # Step budget exhaustion
        step_num = len(state.steps) + 1
        if step_num >= state.task_config.max_steps and not state.done:
            state.done = True
            feedback += " | Step limit reached. Episode terminated."

        # Record step
        state.steps.append(StepRecord(
            step_number=step_num,
            action=action,
            reward=reward,
            cumulative_reward=state.cumulative_reward,
            feedback=feedback,
            error=error,
        ))

        # Compute normalized score
        state.final_score = self._compute_score()

        info: Dict[str, Any] = {
            "step": step_num,
            "reward": reward,
            "cumulative_reward": state.cumulative_reward,
            "score": state.final_score,
            "seed": state.seed,
        }

        obs = Observation(
            current_page=current_page,
            extracted_table=extracted_table,
            feedback=feedback,
            task_description=state.task_config.description,
            task_difficulty=state.task_config.difficulty,
            available_pages=len(state.document_pages),
            steps_taken=step_num,
            max_steps=state.task_config.max_steps,
            score=state.final_score,
            done=state.done,
            error=error,
        )

        return obs, reward, state.done, info

    # ── state ──────────────────────────────────────────────────────────────

    def state(self) -> State:
        """Return a deep copy of the current internal state."""
        if self._state is None:
            raise RuntimeError("Environment not initialised. Call reset() first.")
        return copy.deepcopy(self._state)

    # ── list_tasks ─────────────────────────────────────────────────────────

    @staticmethod
    def list_tasks() -> List[Dict[str, str]]:
        """Return metadata for all available tasks."""
        return [
            {
                "task_id": t.task_id,
                "task_name": t.task_name,
                "difficulty": t.difficulty,
                "description": t.description,
            }
            for t in TASKS.values()
        ]

    # ═══════════════════════════════════════════════════════════════════════
    # PRIVATE: Reward Weight Lookup & Action Handlers
    # ═══════════════════════════════════════════════════════════════════════

    def _weights(self) -> Dict[str, float]:
        """Return active task reward weights merged over DEFAULT_REWARD_WEIGHTS."""
        merged = dict(DEFAULT_REWARD_WEIGHTS)
        if self._state is not None and self._state.task_config.reward_weights:
            merged.update(self._state.task_config.reward_weights)
        return merged

    def _handle_search(
        self, action: Action
    ) -> Tuple[Optional[PageContent], float, str, Optional[str]]:
        assert self._state is not None
        rw = self._weights()
        args = action.search_page
        if args is None:
            return None, rw["invalid_action"], "", "search_page args missing"

        state = self._state
        page: Optional[PageContent] = None
        reward = 0.0
        feedback = ""
        error: Optional[str] = None

        if args.page_number is not None:
            idx = args.page_number - 1
            if 0 <= idx < len(state.document_pages):
                page = state.document_pages[idx]
                state.current_page_index = idx
            else:
                error = f"Page {args.page_number} out of range (1-{len(state.document_pages)})"
                return None, rw["invalid_action"], "Invalid page number.", error

        elif args.query is not None:
            query_lower = args.query.lower()
            query_words = query_lower.split()
            best_score = 0.0
            best_page: Optional[PageContent] = None
            best_idx = -1
            for i, p in enumerate(state.document_pages):
                title_text = p.title.lower()
                body_text = p.body_text.lower()
                table_text_parts: List[str] = []
                for t in p.tables:
                    if t.caption:
                        table_text_parts.append(t.caption.lower())
                    table_text_parts.extend(h.lower() for h in t.headers)
                    for row in t.rows:
                        table_text_parts.extend(cell.lower() for cell in row)
                table_text = " ".join(table_text_parts)

                # Title matches weighted 3x, table matches 2x, body 1x
                score = 0.0
                for w in query_words:
                    if w in title_text:
                        score += 3.0
                    if w in body_text:
                        score += 1.0
                    if w in table_text:
                        score += 2.0

                if score > best_score:
                    best_score = score
                    best_page = p
                    best_idx = i
            if best_page is not None:
                page = best_page
                state.current_page_index = best_idx
            else:
                feedback = "No pages matched your query."
                return None, rw["no_match_search"], feedback, None

        if page is not None:
            state.pages_visited.append(page.page_number)
            feedback = f"Navigated to page {page.page_number}: '{page.title}'"

            # Anti-reward-hacking: grant page-discovery shaping AT MOST ONCE per unique evidence page
            gt = state.task_config.ground_truth
            assert gt is not None
            if page.page_number in gt.evidence_pages:
                if page.page_number not in self.visited_evidence_pages:
                    self.visited_evidence_pages.add(page.page_number)
                    reward += rw["evidence_page"]
                    feedback += f" [+{rw['evidence_page']:.2f}: relevant evidence page found]"
                    if not state.correct_pages_found and all(
                        ep in self.visited_evidence_pages for ep in gt.evidence_pages
                    ):
                        state.correct_pages_found = True
                        reward += rw["all_evidence_pages"]
                        feedback += f" [+{rw['all_evidence_pages']:.2f}: all evidence pages located]"
                else:
                    feedback += " [already visited]"

        return page, reward, feedback, error

    def _handle_extract(
        self, action: Action
    ) -> Tuple[Optional[TableData], float, str, Optional[str]]:
        assert self._state is not None
        rw = self._weights()
        args = action.extract_table
        if args is None:
            return None, rw["invalid_action"], "", "extract_table args missing"

        state = self._state
        if state.current_page_index is None:
            return None, rw["invalid_action"], "No page selected. Use SearchPage first.", "No current page"

        current = state.document_pages[state.current_page_index]
        if not current.has_tables or len(current.tables) == 0:
            return (
                None,
                rw["no_match_search"],
                f"Page {current.page_number} has no tables.",
                None,
            )

        idx = args.table_index
        if idx < 0 or idx >= len(current.tables):
            return (
                None,
                rw["invalid_action"],
                f"Table index {idx} out of range. Page has {len(current.tables)} table(s).",
                f"Invalid table_index {idx}",
            )

        table = current.tables[idx]
        state.tables_extracted.append(current.page_number)
        table_key = (current.page_number, idx)
        gt = state.task_config.ground_truth
        assert gt is not None

        reward = 0.0
        feedback = f"Extracted table from page {current.page_number}: '{table.caption or 'Untitled'}'"

        # Anti-reward-hacking: table extraction shaping fires AT MOST ONCE per unique evidence (page, table_idx)
        if current.page_number in gt.evidence_pages:
            if table_key not in self.extracted_evidence_tables:
                self.extracted_evidence_tables.add(table_key)
                reward += rw["evidence_table"]
                if not state.correct_table_extracted:
                    reward += rw["first_evidence_table"]
                    state.correct_table_extracted = True
                    feedback += (
                        f" [+{rw['evidence_table'] + rw['first_evidence_table']:.2f}: "
                        "extracted table from evidence page]"
                    )
                else:
                    feedback += f" [+{rw['evidence_table']:.2f}: extracted additional evidence table]"
            else:
                feedback += " [table already extracted]"

        return table, reward, feedback, None

    def _handle_submit(
        self, action: Action
    ) -> Tuple[float, str, Optional[str]]:
        assert self._state is not None
        rw = self._weights()
        args = action.submit_finding
        if args is None:
            return rw["invalid_action"], "", "submit_finding args missing"

        if not math.isfinite(args.value):
            return rw["invalid_action"], "Rejected: Non-finite float value.", "Invalid numeric value metric"

        state = self._state
        gt = state.task_config.ground_truth
        assert gt is not None

        reward = 0.0
        feedback_parts: List[str] = []

        # ── Schema validation reward ──
        reward += rw["valid_schema"]
        feedback_parts.append(f"+{rw['valid_schema']:.2f} valid submission schema")

        # ── Metric name match ──
        if _fuzzy_match(args.metric_name, gt.metric_name):
            reward += rw["metric_name"]
            feedback_parts.append(f"+{rw['metric_name']:.2f} metric name match")

        # ── Unit match ──
        if _unit_equivalent(args.unit, gt.unit):
            reward += rw["correct_unit"]
            feedback_parts.append(f"+{rw['correct_unit']:.2f} correct unit")
        else:
            feedback_parts.append("+0.00 incorrect unit")

        # ── Value match ──
        if gt.value != 0:
            relative_error = abs(args.value - gt.value) / abs(gt.value)
        else:
            relative_error = abs(args.value - gt.value)

        if relative_error <= gt.tolerance:
            reward += rw["exact_value"]
            feedback_parts.append(f"+{rw['exact_value']:.2f} exact value match (error={relative_error:.4f})")
            state.partial_value_match = True
        elif relative_error <= 0.05:
            reward += rw["close_value"]
            feedback_parts.append(f"+{rw['close_value']:.2f} close value (error={relative_error:.4f})")
            state.partial_value_match = True
        elif relative_error <= 0.15:
            reward += rw["approx_value"]
            feedback_parts.append(f"+{rw['approx_value']:.2f} approximate value (error={relative_error:.4f})")
        else:
            feedback_parts.append(f"+0.00 value too far (error={relative_error:.4f})")

        # ── Evidence pages ──
        if args.evidence_pages and gt.evidence_pages:
            matching = set(args.evidence_pages) & set(gt.evidence_pages)
            if matching:
                ep_reward = rw["evidence_pages_cited"] * (len(matching) / len(gt.evidence_pages))
                reward += ep_reward
                feedback_parts.append(f"+{ep_reward:.2f} evidence pages")

        # ── Greenwashing detection (hard task only) ──
        if gt.discrepancy_detected is not None:
            if args.discrepancy_detected == gt.discrepancy_detected:
                reward += rw["discrepancy_correct"]
                feedback_parts.append(f"+{rw['discrepancy_correct']:.2f} correct discrepancy detection")
            else:
                reward += rw["discrepancy_wrong"]
                feedback_parts.append(f"{rw['discrepancy_wrong']:.2f} incorrect discrepancy assessment")

            if args.narrative_assessment and gt.narrative_keywords:
                assessment_lower = args.narrative_assessment.lower()
                hits = sum(1 for kw in gt.narrative_keywords if kw in assessment_lower)
                if hits > 0:
                    nq_reward = rw["narrative_quality"] * min(hits / len(gt.narrative_keywords), 1.0)
                    reward += nq_reward
                    feedback_parts.append(f"+{nq_reward:.2f} narrative quality")

        state.submitted = True
        state.done = True
        feedback = "SUBMISSION GRADED | " + " | ".join(feedback_parts)

        return reward, feedback, None

    # ═══════════════════════════════════════════════════════════════════════
    # PRIVATE: Scoring / Grading
    # ═══════════════════════════════════════════════════════════════════════

    def _compute_score(self) -> float:
        """Deterministic score based on cumulative reward, clamped to [0.001, 0.999]."""
        if self._state is None:
            return 0.001
        state = self._state

        max_possible = self._max_possible_reward()
        if max_possible <= 0:
            return 0.001

        raw = state.cumulative_reward / max_possible
        return round(max(0.001, min(0.999, raw)), 3)

    def _max_possible_reward(self) -> float:
        """Compute theoretical maximum reward directly from active reward_weights and ground truth."""
        if self._state is None:
            return 1.0

        state = self._state
        rw = self._weights()
        gt = state.task_config.ground_truth
        assert gt is not None

        num_ev_pages = len(gt.evidence_pages)
        num_ev_tables = sum(
            len(p.tables)
            for p in state.document_pages
            if p.page_number in gt.evidence_pages
        )

        max_r = (
            num_ev_pages * rw["evidence_page"]
            + (rw["all_evidence_pages"] if num_ev_pages > 0 else 0.0)
            + num_ev_tables * rw["evidence_table"]
            + (rw["first_evidence_table"] if num_ev_tables > 0 else 0.0)
            + rw["valid_schema"]
            + rw["metric_name"]
            + rw["correct_unit"]
            + rw["exact_value"]
            + (rw["evidence_pages_cited"] if num_ev_pages > 0 else 0.0)
        )
        if gt.discrepancy_detected is not None:
            max_r += rw["discrepancy_correct"]
            if gt.narrative_keywords:
                max_r += rw["narrative_quality"]
        return max_r


# ═══════════════════════════════════════════════════════════════════════════
# UTILITY FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════


def _fuzzy_match(a: str, b: str, threshold: float = 0.6) -> bool:
    """Simple token-overlap fuzzy match."""
    tokens_a = set(re.sub(r"[^a-z0-9 ]", " ", a.lower()).split())
    tokens_b = set(re.sub(r"[^a-z0-9 ]", " ", b.lower()).split())
    if not tokens_a or not tokens_b:
        return False
    overlap = len(tokens_a & tokens_b)
    return (overlap / max(len(tokens_a), len(tokens_b))) >= threshold


_UNIT_ALIASES: Dict[str, str] = {
    "metric_tons_co2e": "tco2e",
    "metric tons co2e": "tco2e",
    "tco2e": "tco2e",
    "tonnes co2e": "tco2e",
    "tonnes_co2e": "tco2e",
    "t co2e": "tco2e",
    "mt co2e": "tco2e",
    "megalitres": "ml",
    "megaliters": "ml",
    "ml": "ml",
    "litres": "l",
    "liters": "l",
    "l": "l",
    "mwh": "mwh",
    "metric tons": "mt",
    "metric_tons": "mt",
    "tonnes": "mt",
    "kg co2e": "kgco2e",
    "kg_co2e": "kgco2e",
    "kgco2e": "kgco2e",
}


def _unit_equivalent(a: str, b: str) -> bool:
    """Check if two unit strings are semantically equivalent."""
    norm_a = _UNIT_ALIASES.get(a.lower().strip(), a.lower().strip())
    norm_b = _UNIT_ALIASES.get(b.lower().strip(), b.lower().strip())
    return norm_a == norm_b
