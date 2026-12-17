"""
MetricTrace-Gym: Gymnasium Environment Adapter
==============================================
Wraps ESGAuditEnvironment in a genuine gymnasium.Env interface with typed
Dict action/observation spaces, 5-tuple step() returns (obs, reward,
terminated, truncated, info), and seeded reset() support.
"""

from __future__ import annotations

import json
import string
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces

    GYMNASIUM_AVAILABLE = True
except ImportError:  # pragma: no cover
    GYMNASIUM_AVAILABLE = False
    gym = None  # type: ignore[assignment]
    spaces = None  # type: ignore[assignment]

try:
    from .models import (
        Action,
        ActionType,
        ExtractTableArgs,
        Observation,
        SearchPageArgs,
        State,
        SubmitFindingArgs,
    )
    from .server.environment import ESGAuditEnvironment
except (ImportError, ValueError):
    from models import (
        Action,
        ActionType,
        ExtractTableArgs,
        Observation,
        SearchPageArgs,
        State,
        SubmitFindingArgs,
    )
    from server.environment import ESGAuditEnvironment

_PRINTABLE_CHARSET = frozenset(string.printable)
_ACTION_TYPE_LIST: List[ActionType] = [
    ActionType.SEARCH_PAGE,
    ActionType.EXTRACT_TABLE,
    ActionType.SUBMIT_FINDING,
]


def _sanitize_text(text: Optional[str], max_length: int) -> str:
    """Clamp and sanitize text to printable ASCII characters for spaces.Text."""
    if not text:
        return ""
    cleaned = "".join(ch if ch in _PRINTABLE_CHARSET else " " for ch in text)
    return cleaned[:max_length]


_BaseEnv = gym.Env if GYMNASIUM_AVAILABLE else object


class ESGAuditGymEnv(_BaseEnv):  # type: ignore[misc]
    """
    Gymnasium-compatible wrapper around ESGAuditEnvironment.

    Action Space (gymnasium.spaces.Dict):
        - action_type: Discrete(3) -> 0=search_page, 1=extract_table, 2=submit_finding
        - page_number: Discrete(max_pages, start=1)
        - query: Text(max_length=128)
        - table_index: Discrete(8)
        - metric_name: Text(max_length=128)
        - value: Box(low=-1e12, high=1e12, shape=(1,), dtype=float64)
        - unit: Text(max_length=64)
        - evidence_pages: MultiBinary(max_pages) -> 1-indexed page citation bitmask (index i = page i+1)
        - discrepancy_detected: Discrete(3) -> 0=None, 1=False, 2=True
        - narrative_assessment: Text(max_length=512)

    Note: step() also accepts a typed Pydantic Action instance directly.
    """

    metadata = {"render_modes": ["ansi"]}

    def __init__(
        self,
        task_id: str = "easy_water_consumption",
        render_mode: Optional[str] = None,
        max_pages: int = 32,
    ) -> None:
        if not GYMNASIUM_AVAILABLE:
            raise ImportError(
                "gymnasium is required to use ESGAuditGymEnv. Install with `pip install gymnasium`."
            )
        super().__init__()
        self.task_id = task_id
        self.render_mode = render_mode
        self.max_pages = max_pages
        self._env = ESGAuditEnvironment()
        self._last_obs: Optional[Observation] = None

        self.action_space = spaces.Dict(
            {
                "action_type": spaces.Discrete(3),
                "page_number": spaces.Discrete(max_pages, start=1),
                "query": spaces.Text(min_length=0, max_length=128, charset=_PRINTABLE_CHARSET),
                "table_index": spaces.Discrete(8),
                "metric_name": spaces.Text(min_length=0, max_length=128, charset=_PRINTABLE_CHARSET),
                "value": spaces.Box(low=-1e12, high=1e12, shape=(1,), dtype=np.float64),
                "unit": spaces.Text(min_length=0, max_length=64, charset=_PRINTABLE_CHARSET),
                "evidence_pages": spaces.MultiBinary(max_pages),
                "discrepancy_detected": spaces.Discrete(3),
                "narrative_assessment": spaces.Text(
                    min_length=0, max_length=512, charset=_PRINTABLE_CHARSET
                ),
            }
        )

        self.observation_space = spaces.Dict(
            {
                "current_page_number": spaces.Discrete(max_pages + 1),
                "available_pages": spaces.Discrete(max_pages + 1),
                "steps_taken": spaces.Discrete(64),
                "max_steps": spaces.Discrete(64),
                "has_tables": spaces.Discrete(2),
                "num_tables": spaces.Discrete(16),
                "score": spaces.Box(low=0.0, high=1.0, shape=(1,), dtype=np.float32),
                "task_description": spaces.Text(
                    min_length=0, max_length=2048, charset=_PRINTABLE_CHARSET
                ),
                "page_title": spaces.Text(min_length=0, max_length=256, charset=_PRINTABLE_CHARSET),
                "page_text": spaces.Text(min_length=0, max_length=4096, charset=_PRINTABLE_CHARSET),
                "table_json": spaces.Text(min_length=0, max_length=8192, charset=_PRINTABLE_CHARSET),
                "feedback": spaces.Text(min_length=0, max_length=1024, charset=_PRINTABLE_CHARSET),
                "error": spaces.Text(min_length=0, max_length=512, charset=_PRINTABLE_CHARSET),
            }
        )

    @property
    def raw_env(self) -> ESGAuditEnvironment:
        """Access the underlying ESGAuditEnvironment."""
        return self._env

    def state(self) -> State:
        """Return a deep copy of the underlying environment state."""
        return self._env.state()

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        super().reset(seed=seed)
        if options and "task_id" in options:
            self.task_id = str(options["task_id"])

        raw_obs = self._env.reset(task_id=self.task_id, seed=seed)
        self._last_obs = raw_obs
        obs_dict = self._encode_observation(raw_obs)
        info: Dict[str, Any] = {
            "task_id": self.task_id,
            "seed": seed,
            "score": raw_obs.score,
            "raw_observation": raw_obs,
        }
        return obs_dict, info

    def step(
        self, action: Union[Dict[str, Any], Action]
    ) -> Tuple[Dict[str, Any], float, bool, bool, Dict[str, Any]]:
        typed_action = action if isinstance(action, Action) else self._decode_action(action)
        raw_obs, reward, done, info = self._env.step(typed_action)
        self._last_obs = raw_obs

        internal_state = self._env.state()
        terminated = bool(done and internal_state.submitted)
        truncated = bool(done and not internal_state.submitted)

        obs_dict = self._encode_observation(raw_obs)
        info = dict(info)
        info["raw_observation"] = raw_obs
        info["submitted"] = internal_state.submitted

        return obs_dict, float(reward), terminated, truncated, info

    def render(self) -> Optional[str]:
        if self.render_mode != "ansi" or self._last_obs is None:
            return None
        obs = self._last_obs
        page_str = (
            f"Page {obs.current_page.page_number}: {obs.current_page.title}"
            if obs.current_page
            else "No page selected"
        )
        return (
            f"[{self.task_id}] step={obs.steps_taken}/{obs.max_steps} "
            f"score={obs.score:.3f} | {page_str} | {obs.feedback}"
        )

    def close(self) -> None:
        self._last_obs = None

    # ── Encoding / Decoding ────────────────────────────────────────────────

    def _decode_action(self, action_dict: Dict[str, Any]) -> Action:
        raw_type = action_dict.get("action_type", 0)
        if isinstance(raw_type, ActionType):
            action_type = raw_type
        elif isinstance(raw_type, str):
            action_type = ActionType(raw_type)
        else:
            action_type = _ACTION_TYPE_LIST[int(raw_type)]

        if action_type == ActionType.SEARCH_PAGE:
            query = str(action_dict.get("query", "")).strip()
            page_number = int(action_dict.get("page_number", 1))
            if query:
                return Action(
                    action_type=ActionType.SEARCH_PAGE,
                    search_page=SearchPageArgs(query=query),
                )
            return Action(
                action_type=ActionType.SEARCH_PAGE,
                search_page=SearchPageArgs(page_number=max(1, page_number)),
            )

        if action_type == ActionType.EXTRACT_TABLE:
            table_idx = max(0, int(action_dict.get("table_index", 0)))
            return Action(
                action_type=ActionType.EXTRACT_TABLE,
                extract_table=ExtractTableArgs(table_index=table_idx),
            )

        val_raw = action_dict.get("value", 0.0)
        if isinstance(val_raw, np.ndarray):
            value = float(val_raw.flat[0])
        elif isinstance(val_raw, (list, tuple)):
            value = float(val_raw[0])
        else:
            value = float(val_raw)

        disc_raw = action_dict.get("discrepancy_detected", 0)
        if isinstance(disc_raw, bool):
            discrepancy: Optional[bool] = disc_raw
        elif disc_raw is None or int(disc_raw) == 0:
            discrepancy = None
        else:
            discrepancy = int(disc_raw) == 2

        raw_evidence = action_dict.get("evidence_pages")
        if raw_evidence is None:
            evidence_pages: List[int] = []
        elif isinstance(raw_evidence, np.ndarray):
            evidence_pages = [
                idx + 1 for idx, flag in enumerate(raw_evidence.flat) if int(flag) != 0
            ]
        elif (
            isinstance(raw_evidence, (list, tuple))
            and len(raw_evidence) == self.max_pages
            and all(v in (0, 1, False, True) for v in raw_evidence)
        ):
            evidence_pages = [idx + 1 for idx, flag in enumerate(raw_evidence) if int(flag) != 0]
        else:
            evidence_pages = [int(p) for p in raw_evidence if int(p) >= 1]
        narrative = str(action_dict.get("narrative_assessment", "")).strip() or None

        return Action(
            action_type=ActionType.SUBMIT_FINDING,
            submit_finding=SubmitFindingArgs(
                metric_name=str(action_dict.get("metric_name", "")),
                value=value,
                unit=str(action_dict.get("unit", "")),
                evidence_pages=evidence_pages,
                discrepancy_detected=discrepancy,
                narrative_assessment=narrative,
            ),
        )

    def _encode_observation(self, obs: Observation) -> Dict[str, Any]:
        page_num = obs.current_page.page_number if obs.current_page else 0
        has_tables = 1 if (obs.current_page and obs.current_page.has_tables) else 0
        num_tables = len(obs.current_page.tables) if obs.current_page else 0
        page_title = obs.current_page.title if obs.current_page else ""
        page_text = obs.current_page.body_text if obs.current_page else ""
        table_json = (
            json.dumps(obs.extracted_table.model_dump(mode="json"))
            if obs.extracted_table
            else ""
        )

        return {
            "current_page_number": min(page_num, self.max_pages),
            "available_pages": min(obs.available_pages, self.max_pages),
            "steps_taken": min(obs.steps_taken, 63),
            "max_steps": min(obs.max_steps, 63),
            "has_tables": has_tables,
            "num_tables": min(num_tables, 15),
            "score": np.array([obs.score], dtype=np.float32),
            "task_description": _sanitize_text(obs.task_description, 2048),
            "page_title": _sanitize_text(page_title, 256),
            "page_text": _sanitize_text(page_text, 4096),
            "table_json": _sanitize_text(table_json, 8192),
            "feedback": _sanitize_text(obs.feedback, 1024),
            "error": _sanitize_text(obs.error, 512),
        }
