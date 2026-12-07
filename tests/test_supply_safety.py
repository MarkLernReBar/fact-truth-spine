"""Tests for the 9-dimension deterministic supply-safety compiler."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from fact_truth_spine.supply_safety import (
    SUPPLY_SAFETY_DIMENSIONS,
    SUPPLY_SAFETY_SCHEMA_VERSION,
    compile_supply_safety,
    validate_supply_safety_snapshot,
)
from fact_truth_spine.types import SpineContractError


def _fact(
    field_key: str,
    value: Any,
    now: datetime,
    *,
    sources: list[dict[str, Any]] | None = None,
    age_seconds: int = 300,
) -> dict[str, Any]:
    eids = [s["evidence_id"] for s in sources] if sources else [f"ev-{field_key}-1"]
    row: dict[str, Any] = {
        "fact_revision_id": f"fr-{field_key}",
        "field_key": field_key,
        "value": value,
        "evidence_ids": eids,
        "valid_from": (now - timedelta(seconds=age_seconds)).isoformat(),
        "valid_until": (now + timedelta(days=7)).isoformat(),
    }
    if sources is not None:
        row["evidence_sources"] = sources
    return row


def _source(eid: str, receipt: str, stype: str, now: datetime, age_seconds: int = 600) -> dict:
    return {
        "evidence_id": eid,
        "source_receipt_id": receipt,
        "source_type": stype,
        "observed_at": (now - timedelta(seconds=age_seconds)).isoformat(),
        "valid_until": (now + timedelta(days=7)).isoformat(),
    }


def _full_passing_facts(now: datetime, *, with_sources: bool = False) -> list[dict[str, Any]]:
    def _srcs(tag: str) -> list[dict[str, Any]] | None:
        if not with_sources:
            return None
        return [
            _source(f"ev-{tag}-1", f"rcpt-{tag}-1", "official_registry", now),
            _source(f"ev-{tag}-2", f"rcpt-{tag}-2", "company_site", now),
        ]

    return [
        _fact("domain", "https://www.northstar.example/home", now, sources=_srcs("dom")),
        _fact("workspace_identity", "ws-1", now, sources=_srcs("ws")),
        _fact("account_identity", "acct-1", now, sources=_srcs("acct")),
        _fact("contact_identity", "contact-1", now, sources=_srcs("con")),
        _fact("account_contact_count", 1, now, sources=_srcs("sat")),
        _fact("recent_activity", "none", now, sources=_srcs("act")),
        _fact("confirmed_work_history", "false", now, sources=_srcs("wh")),
        _fact("verification_status", "verified", now, sources=_srcs("ver")),
        _fact("persona", "owner", now, sources=_srcs("per")),
        _fact("deliverability", "deliverable", now, sources=_srcs("del")),
        _fact("priority_score", 80, now, sources=_srcs("prio")),
        _fact("available_contact_count", 1, now, sources=_srcs("scar")),
    ]


class TestSupplySafetyCompiler:
    def test_nine_dimensions_pass_with_ranked_evidence_tiers_and_scarcity_bonus(self) -> None:
        now = datetime(2026, 8, 1, 12, 0, tzinfo=UTC)
        policy = {
            "policy_id": "prod_supply",
            "version": "v2",
            "scarcity_bonus": 10,
            "evidence_tiers": {
                "authoritative": {"rank": 3, "source_types": ["official_registry"]},
                "primary": {"rank": 2, "source_types": ["company_site"]},
                "directory": {"rank": 1, "source_types": ["web_directory"]},
            },
            "evidence_requirements": {
                dim: {"minimum_tier": "primary", "minimum_sources": 2}
                for dim in SUPPLY_SAFETY_DIMENSIONS
            },
        }

        compiled = compile_supply_safety(
            facts=_full_passing_facts(now, with_sources=True),
            policy=policy,
            evaluated_at=now,
        )
        assert compiled.status == "pass"
        assert compiled.reason_codes == ()
        assert compiled.snapshot["schema_version"] == SUPPLY_SAFETY_SCHEMA_VERSION
        assert set(compiled.snapshot["dimensions"]) == set(SUPPLY_SAFETY_DIMENSIONS)
        # Priority 80 + critical scarcity bonus 10 = 90.00.
        assert compiled.snapshot["dimensions"]["promotion"]["value"]["score"] == "90.00"
        assert compiled.snapshot["dimensions"]["promotion"]["value"]["scarcity_tier"] == "critical"
        assert compiled.snapshot["dimensions"]["domain"]["evidence_grade"]["status"] == "pass"

    def test_three_valued_algebra_block_dominates_abstain_and_evidence_tier_abstains(self) -> None:
        now = datetime(2026, 8, 1, 12, 0, tzinfo=UTC)
        facts = _full_passing_facts(now, with_sources=True)
        # Public email domain => block; missing persona => abstain. Block must dominate.
        facts[0] = _fact(
            "domain",
            "gmail.com",
            now,
            sources=[
                _source("ev-dom-1", "rcpt-1", "official_registry", now),
                _source("ev-dom-2", "rcpt-2", "company_site", now),
            ],
        )
        facts = [f for f in facts if f["field_key"] != "persona"]

        res = compile_supply_safety(facts=facts, policy={}, evaluated_at=now)
        assert res.status == "block"
        assert "public_domain_rejected" in res.reason_codes
        assert "supply_evidence_missing" in res.reason_codes

        # Insufficient evidence tier (only directory rank 1 vs minimum rank 2) => abstain.
        weak_facts = _full_passing_facts(now, with_sources=True)
        weak_facts[0] = _fact(
            "domain",
            "northstar.example",
            now,
            sources=[
                _source("ev-dom-1", "rcpt-1", "web_directory", now),
                _source("ev-dom-2", "rcpt-2", "web_directory", now),
            ],
        )
        graded = compile_supply_safety(
            facts=weak_facts,
            policy={
                "evidence_tiers": {
                    "primary": {"rank": 2, "source_types": ["official_registry", "company_site"]},
                    "directory": {"rank": 1, "source_types": ["web_directory"]},
                },
                "evidence_requirements": {
                    dim: {"minimum_tier": "primary", "minimum_sources": 2}
                    for dim in SUPPLY_SAFETY_DIMENSIONS
                },
            },
            evaluated_at=now,
        )
        assert graded.status == "abstain"
        assert "supply_evidence_tier_insufficient" in graded.reason_codes

    def test_verification_carries_forward_from_valid_prior_snapshot_and_tamper_rejected(
        self,
    ) -> None:
        now = datetime(2026, 8, 1, 12, 0, tzinfo=UTC)
        first = compile_supply_safety(
            facts=_full_passing_facts(now),
            policy={"policy_id": "p1", "version": "v1"},
            evaluated_at=now,
        )
        assert first.status == "pass"

        next_facts = [
            f
            if f["field_key"] != "verification_status"
            else _fact("verification_status", "unknown", now)
            for f in _full_passing_facts(now)
        ]
        carried = compile_supply_safety(
            facts=next_facts,
            policy={"policy_id": "p1", "version": "v1"},
            evaluated_at=now,
            prior_snapshot=first.snapshot,
            prior_verdict_id="verdict-prior-1",
            prior_valid_until=now + timedelta(hours=2),
        )
        assert carried.status == "pass"
        assert carried.snapshot["dimensions"]["verification"]["reason_code"] == (
            "verification_carried_forward"
        )
        assert carried.snapshot["dimensions"]["verification"]["carried_from_verdict_id"] == (
            "verdict-prior-1"
        )

        # Tampering snapshot status without matching dimension statuses fails validation.
        tampered = dict(carried.snapshot, status="block")
        with pytest.raises(SpineContractError, match="conflicts with dimensions"):
            validate_supply_safety_snapshot(
                tampered,
                verdict_fact_revision_ids=[f["fact_revision_id"] for f in next_facts],
            )
