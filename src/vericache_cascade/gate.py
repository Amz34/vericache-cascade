"""Pillar 3: Deterministic Fail-Closed Verification & Citation Grounding Gate."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from .memory import ContextSlice

CITE_PATTERN = re.compile(r"\[cid:([A-Za-z0-9_.:-]+)\]")


@dataclass(frozen=True)
class GateReport:
    """Structured outcome from the deterministic verification gate."""

    passed: bool
    checks: dict[str, bool]
    reasons: list[str]
    cited_ids: list[str]


class DeterministicGate:
    """Fail-closed verifier enforcing completeness, citation grounding, and schema invariants."""

    def __init__(
        self,
        min_chars: int = 24,
        require_citations: bool = True,
        forbidden_patterns: tuple[str, ...] = (),
    ) -> None:
        self.min_chars = min_chars
        self.require_citations = require_citations
        self.forbidden_patterns = tuple(re.compile(p, re.IGNORECASE) for p in forbidden_patterns)

    def verify(
        self,
        output_text: str,
        retrieved_slices: list[ContextSlice],
        expected_json_keys: tuple[str, ...] | None = None,
    ) -> GateReport:
        reasons: list[str] = []
        txt = (output_text or "").strip()

        # 1. Completeness & non-truncation
        complete_ok = (
            len(txt) >= self.min_chars
            and not txt.endswith("...")
            and txt.count("(") == txt.count(")")
            and txt.count("[") == txt.count("]")
            and txt.count("{") == txt.count("}")
        )
        if not complete_ok:
            reasons.append("incomplete_or_unbalanced_output")

        # 2. Citation grounding
        cited = CITE_PATTERN.findall(txt)
        valid_ids = {s.chunk_id for s in retrieved_slices}
        if self.require_citations and retrieved_slices:
            cite_ok = len(cited) > 0 and all(cid in valid_ids for cid in cited)
            if not cited:
                reasons.append("missing_grounding_citations")
            elif any(cid not in valid_ids for cid in cited):
                reasons.append("fabricated_citation_id")
        else:
            cite_ok = all(cid in valid_ids for cid in cited)
            if not cite_ok:
                reasons.append("fabricated_citation_id")

        # 3. Policy / forbidden patterns
        policy_ok = not any(pat.search(txt) for pat in self.forbidden_patterns)
        if not policy_ok:
            reasons.append("forbidden_pattern_detected")

        # 4. Optional JSON schema check
        schema_ok = True
        if expected_json_keys:
            try:
                obj = json.loads(txt)
                schema_ok = isinstance(obj, dict) and all(k in obj for k in expected_json_keys)
            except Exception:
                schema_ok = False
            if not schema_ok:
                reasons.append("json_schema_mismatch")

        checks = {
            "completeness": complete_ok,
            "citation_grounding": cite_ok,
            "policy_compliance": policy_ok,
            "schema_validity": schema_ok,
        }
        return GateReport(
            passed=all(checks.values()),
            checks=checks,
            reasons=reasons,
            cited_ids=cited,
        )
