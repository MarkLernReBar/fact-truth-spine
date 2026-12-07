"""Nine-dimension deterministic supply-safety compiler with 3-valued algebra.

Compiles cited accepted facts into one immutable, validated policy snapshot
covering nine orthogonal dimensions:

1. ``domain`` (rejects public mail and directory domains)
2. ``identity`` (workspace, account, and contact dedupe grain)
3. ``saturation`` (account contact capacity ceiling)
4. ``activity`` (active or recent engagement blocking)
5. ``work_history`` (prior confirmed work-history blocking)
6. ``verification`` (mailbox/channel verification with valid prior carry-forward)
7. ``persona`` (allowed target persona matching)
8. ``deliverability`` (allowed deliverability class matching)
9. ``promotion`` (weighted Decimal priority score + scarcity tier bonus)

Algebra: ``block > abstain > pass``. Missing, stale, conflicting, or
under-corroborated evidence maps to ``abstain`` rather than silently passing.
Optional ranked ``evidence_tiers`` + ``evidence_requirements`` enforce minimum
source tier rank, minimum independent ``source_receipt_id`` counts, and
freshness SLOs on every required dimension.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal, InvalidOperation
from typing import Any
from urllib.parse import urlsplit

from .types import SpineContractError

SUPPLY_SAFETY_LEGACY_SCHEMA_VERSION = "supply_safety.v1"
SUPPLY_SAFETY_SCHEMA_VERSION = "supply_safety.v2"
SUPPLY_SAFETY_POLICY_KEY = "supply_eligibility"

SUPPLY_SAFETY_DIMENSIONS: tuple[str, ...] = (
    "domain",
    "identity",
    "saturation",
    "activity",
    "work_history",
    "verification",
    "persona",
    "deliverability",
    "promotion",
)

_STATUS_VALUES = frozenset({"pass", "block", "abstain"})
_POLICY_KEYS = frozenset(
    {
        "policy_id",
        "version",
        "required_dimensions",
        "fields",
        "public_domains",
        "directory_domains",
        "maximum_contacts_per_account",
        "recent_activity_blocking_values",
        "work_history_blocking_values",
        "verification_verified_values",
        "verification_invalid_values",
        "verification_unknown_values",
        "allowed_personas",
        "allowed_deliverability",
        "priority_weights",
        "scarcity_field",
        "scarcity_critical_max",
        "scarcity_limited_max",
        "scarcity_bonus",
        "max_evidence_age_seconds",
        "evidence_tiers",
        "evidence_requirements",
    }
)
_FIELD_KEYS = frozenset(
    {
        "domain",
        "workspace_identity",
        "account_identity",
        "contact_identity",
        "account_contact_count",
        "recent_activity",
        "confirmed_work_history",
        "verification",
        "persona",
        "deliverability",
    }
)
_DEFAULT_FIELDS: dict[str, str] = {
    "domain": "domain",
    "workspace_identity": "workspace_identity",
    "account_identity": "account_identity",
    "contact_identity": "contact_identity",
    "account_contact_count": "account_contact_count",
    "recent_activity": "recent_activity",
    "confirmed_work_history": "confirmed_work_history",
    "verification": "verification_status",
    "persona": "persona",
    "deliverability": "deliverability",
}
_STABLE_KEY = re.compile(r"^[a-z][a-z0-9_]{1,119}$")


@dataclass(frozen=True, slots=True)
class SupplySafetyCompilation:
    """Result of compiling accepted facts against a supply-safety policy."""

    snapshot: dict[str, Any]
    status: str
    reason_codes: tuple[str, ...]


def _stable_key(value: Any, label: str) -> str:
    normalized = str(value or "").strip().lower()
    if not _STABLE_KEY.fullmatch(normalized):
        raise SpineContractError(f"{label} must be a stable snake_case key")
    return normalized


def _string_list(
    value: Any,
    label: str,
    *,
    maximum: int = 100,
    lower: bool = True,
) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        raise SpineContractError(f"{label} must be a list")
    normalized = tuple(
        dict.fromkeys(
            (str(item or "").strip().lower() if lower else str(item or "").strip())
            for item in value
            if str(item or "").strip()
        )
    )
    if not normalized or len(normalized) > maximum:
        raise SpineContractError(f"{label} must contain between 1 and {maximum} unique values")
    return normalized


def _bounded_int(value: Any, label: str, *, minimum: int, maximum: int) -> int:
    if isinstance(value, bool):
        raise SpineContractError(f"{label} must be an integer")
    try:
        normalized = int(value)
    except (TypeError, ValueError):
        raise SpineContractError(f"{label} must be an integer") from None
    if normalized < minimum or normalized > maximum:
        raise SpineContractError(f"{label} must be between {minimum} and {maximum}")
    return normalized


def _as_datetime(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return value if value.tzinfo is not None else None
    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value)
            return parsed if parsed.tzinfo is not None else None
        except ValueError:
            return None
    return None


def _canonical_digest(value: Any) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=True,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _domain(value: Any) -> str:
    raw = str(value or "").strip().lower()
    if not raw:
        return ""
    parsed = urlsplit(raw if "://" in raw else f"https://{raw}")
    return (parsed.hostname or "").removeprefix("www.")


def _matches_domain(value: str, configured: Iterable[str]) -> bool:
    return any(value == item or value.endswith(f".{item}") for item in configured)


def _truth_token(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value or "").strip().lower()


def _normalized_evidence_policy(
    raw_policy: Mapping[str, Any],
    *,
    required_dimensions: Iterable[str],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    raw_tiers = raw_policy.get("evidence_tiers")
    raw_requirements = raw_policy.get("evidence_requirements")
    if raw_tiers in (None, {}) and raw_requirements in (None, {}):
        return {}, {}
    if not isinstance(raw_tiers, Mapping) or not raw_tiers:
        raise SpineContractError("evidence_tiers must be a non-empty object")
    if not isinstance(raw_requirements, Mapping) or not raw_requirements:
        raise SpineContractError("evidence_requirements must be a non-empty object")
    if len(raw_tiers) > 10:
        raise SpineContractError("evidence_tiers cannot contain more than 10 tiers")

    tiers: dict[str, dict[str, Any]] = {}
    ranks: set[int] = set()
    registered_sources: set[str] = set()
    for raw_key, raw_val in raw_tiers.items():
        tier_key = _stable_key(raw_key, "evidence tier")
        if not isinstance(raw_val, Mapping) or set(raw_val) != {"rank", "source_types"}:
            raise SpineContractError(
                f"evidence tier {tier_key} must contain rank and source_types"
            )
        rank = _bounded_int(
            raw_val.get("rank"),
            f"evidence tier {tier_key} rank",
            minimum=1,
            maximum=100,
        )
        if rank in ranks:
            raise SpineContractError("evidence tier ranks must be unique")
        ranks.add(rank)
        source_types = _string_list(
            raw_val.get("source_types"),
            f"evidence tier {tier_key} source_types",
            maximum=50,
        )
        overlap = registered_sources.intersection(source_types)
        if overlap:
            raise SpineContractError(
                "evidence source types may belong to only one tier: " + ", ".join(sorted(overlap))
            )
        registered_sources.update(source_types)
        tiers[tier_key] = {"rank": rank, "source_types": list(source_types)}

    required_set = set(required_dimensions)
    requirements: dict[str, dict[str, Any]] = {}
    for raw_dim, raw_val in raw_requirements.items():
        dim = _stable_key(raw_dim, "evidence requirement dimension")
        if dim not in SUPPLY_SAFETY_DIMENSIONS:
            raise SpineContractError("evidence_requirements contains an unknown dimension")
        if dim not in required_set:
            raise SpineContractError(
                "evidence_requirements must apply only to required_dimensions"
            )
        if not isinstance(raw_val, Mapping) or set(raw_val) != {
            "minimum_tier",
            "minimum_sources",
        }:
            raise SpineContractError(
                f"evidence requirement {dim} must contain minimum_tier and minimum_sources"
            )
        min_tier = _stable_key(
            raw_val.get("minimum_tier"),
            f"evidence requirement {dim} minimum_tier",
        )
        if min_tier not in tiers:
            raise SpineContractError(
                f"evidence requirement {dim} references an unknown tier {min_tier!r}"
            )
        requirements[dim] = {
            "minimum_tier": min_tier,
            "minimum_sources": _bounded_int(
                raw_val.get("minimum_sources"),
                f"evidence requirement {dim} minimum_sources",
                minimum=1,
                maximum=20,
            ),
        }
    missing = sorted(required_set - set(requirements))
    if missing:
        raise SpineContractError(
            "evidence_requirements must define every required_dimension: " + ", ".join(missing)
        )
    return (
        {k: tiers[k] for k in sorted(tiers)},
        {k: requirements[k] for k in sorted(requirements)},
    )


def _normalized_policy(raw_policy: Mapping[str, Any]) -> dict[str, Any]:
    unknown = sorted(set(raw_policy) - _POLICY_KEYS)
    if unknown:
        raise SpineContractError(
            "supply safety policy has unknown keys: " + ", ".join(unknown)
        )
    fields = dict(_DEFAULT_FIELDS)
    configured_fields = raw_policy.get("fields") or {}
    if not isinstance(configured_fields, Mapping):
        raise SpineContractError("supply safety fields must be an object")
    unknown_fields = sorted(set(configured_fields) - _FIELD_KEYS)
    if unknown_fields:
        raise SpineContractError(
            "supply safety fields have unknown keys: " + ", ".join(unknown_fields)
        )
    for logical_key, field_key in configured_fields.items():
        fields[str(logical_key)] = _stable_key(field_key, f"{logical_key} field")

    required = _string_list(
        raw_policy.get("required_dimensions") or SUPPLY_SAFETY_DIMENSIONS,
        "required_dimensions",
        maximum=len(SUPPLY_SAFETY_DIMENSIONS),
    )
    if any(dim not in SUPPLY_SAFETY_DIMENSIONS for dim in required):
        raise SpineContractError("required_dimensions contains an unknown dimension")

    priority_weights = raw_policy.get("priority_weights") or {"priority_score": 1}
    if not isinstance(priority_weights, Mapping) or not priority_weights:
        raise SpineContractError("priority_weights must be a non-empty object")
    normalized_weights = {
        _stable_key(k, "priority field"): _bounded_int(
            v, f"priority weight {k}", minimum=-100, maximum=100
        )
        for k, v in priority_weights.items()
    }
    if not any(normalized_weights.values()):
        raise SpineContractError("priority_weights must include at least one non-zero weight")

    critical_max = _bounded_int(
        raw_policy.get("scarcity_critical_max", 1),
        "scarcity_critical_max",
        minimum=0,
        maximum=100_000,
    )
    limited_max = _bounded_int(
        raw_policy.get("scarcity_limited_max", 3),
        "scarcity_limited_max",
        minimum=0,
        maximum=100_000,
    )
    if limited_max < critical_max:
        raise SpineContractError("scarcity_limited_max cannot be below scarcity_critical_max")

    evidence_tiers, evidence_requirements = _normalized_evidence_policy(
        raw_policy,
        required_dimensions=required,
    )
    normalized: dict[str, Any] = {
        "policy_id": _stable_key(
            raw_policy.get("policy_id") or "supply_safety_default",
            "policy_id",
        ),
        "version": _stable_key(raw_policy.get("version") or "v1", "version"),
        "required_dimensions": required,
        "fields": fields,
        "public_domains": _string_list(
            raw_policy.get("public_domains") or ("gmail.com", "outlook.com"),
            "public_domains",
        ),
        "directory_domains": _string_list(
            raw_policy.get("directory_domains") or ("linkedin.com", "facebook.com", "yelp.com"),
            "directory_domains",
        ),
        "maximum_contacts_per_account": _bounded_int(
            raw_policy.get("maximum_contacts_per_account", 3),
            "maximum_contacts_per_account",
            minimum=1,
            maximum=1_000,
        ),
        "recent_activity_blocking_values": _string_list(
            raw_policy.get("recent_activity_blocking_values") or ("live", "recent", "active"),
            "recent_activity_blocking_values",
        ),
        "work_history_blocking_values": _string_list(
            raw_policy.get("work_history_blocking_values")
            or ("confirmed", "worked", "true", "yes"),
            "work_history_blocking_values",
        ),
        "verification_verified_values": _string_list(
            raw_policy.get("verification_verified_values") or ("verified", "valid"),
            "verification_verified_values",
        ),
        "verification_invalid_values": _string_list(
            raw_policy.get("verification_invalid_values") or ("invalid", "undeliverable"),
            "verification_invalid_values",
        ),
        "verification_unknown_values": _string_list(
            raw_policy.get("verification_unknown_values") or ("unverified", "unknown"),
            "verification_unknown_values",
        ),
        "allowed_personas": _string_list(
            raw_policy.get("allowed_personas") or ("owner", "operations_leader"),
            "allowed_personas",
        ),
        "allowed_deliverability": _string_list(
            raw_policy.get("allowed_deliverability") or ("deliverable", "verified"),
            "allowed_deliverability",
        ),
        "priority_weights": normalized_weights,
        "scarcity_field": _stable_key(
            raw_policy.get("scarcity_field") or "available_contact_count",
            "scarcity_field",
        ),
        "scarcity_critical_max": critical_max,
        "scarcity_limited_max": limited_max,
        "scarcity_bonus": _bounded_int(
            raw_policy.get("scarcity_bonus", 10),
            "scarcity_bonus",
            minimum=0,
            maximum=100,
        ),
        "max_evidence_age_seconds": _bounded_int(
            raw_policy.get("max_evidence_age_seconds", 2_592_000),
            "max_evidence_age_seconds",
            minimum=60,
            maximum=31_536_000,
        ),
    }
    if evidence_tiers:
        normalized["evidence_tiers"] = evidence_tiers
        normalized["evidence_requirements"] = evidence_requirements
    return normalized


def _fact_citation(
    fact: Mapping[str, Any],
    *,
    evaluated_at: datetime,
    max_age_seconds: int,
    require_source_bindings: bool,
) -> tuple[dict[str, Any] | None, str | None]:
    fact_id = str(fact.get("fact_revision_id") or "").strip()
    evidence_ids = tuple(
        str(v) for v in (fact.get("evidence_ids") or ()) if str(v).strip()
    )
    valid_from = _as_datetime(fact.get("valid_from"))
    valid_until = _as_datetime(fact.get("valid_until"))
    if not fact_id or not evidence_ids:
        return None, "supply_evidence_missing"
    if (
        valid_from is None
        or valid_until is None
        or valid_from > evaluated_at
        or valid_until <= evaluated_at
    ):
        return None, "supply_evidence_stale"
    if max_age_seconds and (evaluated_at - valid_from).total_seconds() > max_age_seconds:
        return None, "supply_evidence_stale"

    evidence_sources: list[dict[str, Any]] = []
    if require_source_bindings:
        raw_sources = fact.get("evidence_sources")
        if not isinstance(raw_sources, (list, tuple)):
            return None, "supply_evidence_source_missing"
        expected_ids = set(evidence_ids)
        seen_ids: set[str] = set()
        for raw in raw_sources:
            if not isinstance(raw, Mapping):
                continue
            eid = str(raw.get("evidence_id") or "").strip()
            srid = str(raw.get("source_receipt_id") or "").strip()
            stype = str(raw.get("source_type") or "").strip().lower()
            obs = _as_datetime(raw.get("observed_at"))
            s_until = _as_datetime(raw.get("valid_until"))
            if (
                eid not in expected_ids
                or eid in seen_ids
                or not srid
                or not _STABLE_KEY.fullmatch(stype)
                or obs is None
                or s_until is None
            ):
                continue
            seen_ids.add(eid)
            evidence_sources.append(
                {
                    "evidence_id": eid,
                    "source_receipt_id": srid,
                    "source_type": stype,
                    "observed_at": obs.isoformat(),
                    "valid_until": s_until.isoformat(),
                }
            )
        if seen_ids != expected_ids:
            return None, "supply_evidence_source_missing"
        evidence_sources.sort(key=lambda item: item["evidence_id"])
        for source in evidence_sources:
            obs = _as_datetime(source["observed_at"])
            s_until = _as_datetime(source["valid_until"])
            if (
                obs is None
                or s_until is None
                or obs > evaluated_at
                or s_until <= evaluated_at
                or s_until <= obs
                or (max_age_seconds and (evaluated_at - obs).total_seconds() > max_age_seconds)
            ):
                return None, "supply_evidence_stale"

    citation: dict[str, Any] = {
        "fact_revision_id": fact_id,
        "evidence_ids": list(dict.fromkeys(evidence_ids)),
        "valid_from": valid_from.isoformat(),
        "valid_until": valid_until.isoformat(),
    }
    if require_source_bindings:
        citation["evidence_sources"] = evidence_sources
    return citation, None


def _dimension(
    *,
    status: str,
    reason_code: str,
    citations: Iterable[Mapping[str, Any]] = (),
    value: Any = None,
    **extra: Any,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "status": status,
        "reason_code": reason_code,
        "value": value,
        "citations": [dict(c) for c in citations],
    }
    out.update(extra)
    return out


def _source_type_ranks(
    evidence_tiers: Mapping[str, Mapping[str, Any]],
) -> dict[str, tuple[str, int]]:
    return {
        str(stype): (str(tier), int(spec["rank"]))
        for tier, spec in evidence_tiers.items()
        for stype in spec["source_types"]
    }


def _apply_evidence_grade(
    *,
    result: dict[str, Any],
    requirement: Mapping[str, Any],
    evidence_tiers: Mapping[str, Mapping[str, Any]],
) -> None:
    ranks = _source_type_ranks(evidence_tiers)
    min_tier = str(requirement["minimum_tier"])
    min_rank = int(evidence_tiers[min_tier]["rank"])
    min_sources = int(requirement["minimum_sources"])

    sources_by_eid: dict[str, dict[str, Any]] = {}
    citation_eids: set[str] = set()
    for citation in result.get("citations") or ():
        citation_eids.update(str(v) for v in citation.get("evidence_ids") or ())
        for source in citation.get("evidence_sources") or ():
            eid = str(source.get("evidence_id") or "")
            if eid:
                sources_by_eid[eid] = dict(source)

    sources = [sources_by_eid[k] for k in sorted(sources_by_eid)]
    ranked = [(s, ranks.get(str(s.get("source_type") or ""), ("", 0))) for s in sources]
    achieved_rank = max((rank for _s, (_t, rank) in ranked), default=0)
    achieved_tier = next(
        (t for t, spec in evidence_tiers.items() if int(spec["rank"]) == achieved_rank),
        "",
    )
    qualifying_receipts = {
        str(s["source_receipt_id"]) for s, (_t, rank) in ranked if rank >= min_rank
    }
    base_failure = (
        str(result.get("reason_code") or "") if result.get("status") == "abstain" else ""
    )
    if base_failure:
        failure = base_failure
    elif not citation_eids or set(sources_by_eid) != citation_eids:
        failure = "supply_evidence_source_missing"
    elif achieved_rank < min_rank:
        failure = "supply_evidence_tier_insufficient"
    elif len(qualifying_receipts) < min_sources:
        failure = "supply_evidence_corroboration_insufficient"
    else:
        failure = ""

    result["evidence_grade"] = {
        "minimum_tier": min_tier,
        "minimum_rank": min_rank,
        "minimum_sources": min_sources,
        "achieved_tier": achieved_tier,
        "achieved_rank": achieved_rank,
        "independent_source_count": len(qualifying_receipts),
        "evidence_ids": sorted(sources_by_eid),
        "source_receipt_ids": sorted({str(s["source_receipt_id"]) for s in sources}),
        "source_types": sorted({str(s["source_type"]) for s in sources}),
        "status": "abstain" if failure else "pass",
        "reason_code": failure or "supply_evidence_grade_satisfied",
    }
    if failure:
        result["status"] = "abstain"
        result["reason_code"] = failure


def compile_supply_safety(
    *,
    facts: Iterable[Mapping[str, Any]],
    policy: Mapping[str, Any],
    evaluated_at: datetime,
    prior_snapshot: Mapping[str, Any] | None = None,
    prior_verdict_id: str | None = None,
    prior_valid_until: datetime | None = None,
) -> SupplySafetyCompilation:
    """Compile accepted facts into a nine-dimension supply-safety snapshot."""

    normalized = _normalized_policy(policy)
    evidence_tiers = normalized.get("evidence_tiers") or {}
    evidence_requirements = normalized.get("evidence_requirements") or {}
    evidence_grading = bool(evidence_tiers)

    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for fact in facts:
        field_key = str(fact.get("field_key") or "").strip()
        if field_key:
            grouped.setdefault(field_key, []).append(fact)

    def accepted_fact(
        logical_key: str,
    ) -> tuple[Mapping[str, Any] | None, dict[str, Any] | None, str | None]:
        field_key = normalized["fields"][logical_key]
        values = grouped.get(field_key, ())
        distinct = {
            json.dumps(
                item.get("value"),
                ensure_ascii=True,
                allow_nan=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            for item in values
        }
        if len(distinct) > 1:
            return (
                None,
                None,
                "supply_fact_conflicting" if evidence_grading else "supply_evidence_conflict",
            )
        if not values:
            return None, None, "supply_evidence_missing"
        citation, failure = _fact_citation(
            values[0],
            evaluated_at=evaluated_at,
            max_age_seconds=normalized["max_evidence_age_seconds"],
            require_source_bindings=evidence_grading,
        )
        return values[0], citation, failure

    dimensions: dict[str, dict[str, Any]] = {}

    # 1. Domain
    dom_fact, dom_cit, failure = accepted_fact("domain")
    if failure or dom_fact is None or dom_cit is None:
        dimensions["domain"] = _dimension(
            status="abstain",
            reason_code=failure or "supply_evidence_missing",
            citations=((dom_cit,) if dom_cit else ()),
        )
    else:
        dom_val = _domain(dom_fact.get("value"))
        is_pub = _matches_domain(dom_val, normalized["public_domains"])
        is_dir = _matches_domain(dom_val, normalized["directory_domains"])
        dimensions["domain"] = _dimension(
            status="block" if is_pub or is_dir or not dom_val else "pass",
            reason_code=(
                "public_domain_rejected"
                if is_pub
                else "directory_domain_rejected"
                if is_dir
                else "domain_missing"
                if not dom_val
                else "official_domain_confirmed"
            ),
            citations=(dom_cit,),
            value=dom_val,
            domain_kind="public" if is_pub else "directory" if is_dir else "official",
        )

    # 2. Identity
    id_cits: list[dict[str, Any]] = []
    id_vals: dict[str, str] = {}
    id_failure: str | None = None
    for logical in ("workspace_identity", "account_identity", "contact_identity"):
        id_fact, cit, err = accepted_fact(logical)
        if err and id_failure is None:
            id_failure = err
        if id_fact is not None:
            id_vals[logical] = str(id_fact.get("value") or "").strip().lower()
        if cit is not None:
            id_cits.append(cit)
    all_id_present = len(id_vals) == 3 and all(id_vals.values())
    dimensions["identity"] = _dimension(
        status="abstain" if id_failure or not all_id_present else "pass",
        reason_code=id_failure
        or ("identity_incomplete" if not all_id_present else "identity_grain_confirmed"),
        citations=id_cits,
        value=id_vals,
        dedupe_grain=[
            normalized["fields"]["workspace_identity"],
            normalized["fields"]["account_identity"],
            normalized["fields"]["contact_identity"],
        ],
    )

    # 3. Saturation
    sat_fact, sat_cit, failure = accepted_fact("account_contact_count")
    sat_val: int | None = None
    if sat_fact is not None:
        raw_sat = sat_fact.get("value")
        if isinstance(raw_sat, bool):
            failure = "saturation_value_invalid"
        else:
            try:
                sat_val = int(raw_sat)  # type: ignore[arg-type]
            except (TypeError, ValueError):
                failure = "saturation_value_invalid"
    saturated = sat_val is not None and sat_val >= normalized["maximum_contacts_per_account"]
    dimensions["saturation"] = _dimension(
        status="abstain" if failure else "block" if saturated else "pass",
        reason_code=failure or ("account_saturated" if saturated else "account_capacity_available"),
        citations=((sat_cit,) if sat_cit else ()),
        value=sat_val,
        maximum_contacts_per_account=normalized["maximum_contacts_per_account"],
    )

    # 4. Activity
    act_fact, act_cit, failure = accepted_fact("recent_activity")
    act_val = _truth_token(act_fact.get("value")) if act_fact is not None else ""
    active = act_val in normalized["recent_activity_blocking_values"]
    dimensions["activity"] = _dimension(
        status="abstain" if failure else "block" if active else "pass",
        reason_code=failure or ("recent_activity_detected" if active else "recent_activity_clear"),
        citations=((act_cit,) if act_cit else ()),
        value=act_val,
    )

    # 5. Work history
    wh_fact, wh_cit, failure = accepted_fact("confirmed_work_history")
    wh_val = _truth_token(wh_fact.get("value")) if wh_fact is not None else ""
    worked = wh_val in normalized["work_history_blocking_values"]
    dimensions["work_history"] = _dimension(
        status="abstain" if failure else "block" if worked else "pass",
        reason_code=failure
        or ("confirmed_work_history_detected" if worked else "confirmed_work_history_clear"),
        citations=((wh_cit,) if wh_cit else ()),
        value=wh_val,
    )

    # 6. Verification (with valid prior carry-forward)
    ver_fact, ver_cit, failure = accepted_fact("verification")
    ver_val = _truth_token(ver_fact.get("value")) if ver_fact is not None else ""
    carried_from: str | None = None
    if (
        not failure
        and ver_val in normalized["verification_unknown_values"]
        and isinstance(prior_snapshot, Mapping)
        and prior_verdict_id
        and prior_valid_until is not None
        and prior_valid_until > evaluated_at
        and prior_snapshot.get("policy_id") == normalized["policy_id"]
        and prior_snapshot.get("policy_version") == normalized["version"]
    ):
        prior_ver = (prior_snapshot.get("dimensions") or {}).get("verification")
        if isinstance(prior_ver, Mapping) and prior_ver.get("value") in {
            *normalized["verification_verified_values"],
            *normalized["verification_invalid_values"],
        }:
            ver_val = str(prior_ver["value"])
            carried_from = str(prior_verdict_id)
    verified = ver_val in normalized["verification_verified_values"]
    invalid = ver_val in normalized["verification_invalid_values"]
    unknown = ver_val in normalized["verification_unknown_values"]
    dimensions["verification"] = _dimension(
        status=(
            "abstain"
            if failure or unknown or (not verified and not invalid)
            else "block"
            if invalid
            else "pass"
        ),
        reason_code=failure
        or (
            "verification_carried_forward"
            if carried_from
            else "verification_verified"
            if verified
            else "verification_invalid"
            if invalid
            else "verification_unknown"
        ),
        citations=((ver_cit,) if ver_cit else ()),
        value=ver_val,
        carried_from_verdict_id=carried_from,
    )

    # 7. Persona
    per_fact, per_cit, failure = accepted_fact("persona")
    per_val = _truth_token(per_fact.get("value")) if per_fact is not None else ""
    per_ok = per_val in normalized["allowed_personas"]
    dimensions["persona"] = _dimension(
        status="abstain" if failure else "pass" if per_ok else "block",
        reason_code=failure or ("persona_allowed" if per_ok else "persona_rejected"),
        citations=((per_cit,) if per_cit else ()),
        value=per_val,
    )

    # 8. Deliverability
    del_fact, del_cit, failure = accepted_fact("deliverability")
    del_val = _truth_token(del_fact.get("value")) if del_fact is not None else ""
    del_ok = del_val in normalized["allowed_deliverability"]
    dimensions["deliverability"] = _dimension(
        status="abstain" if failure else "pass" if del_ok else "block",
        reason_code=failure or ("deliverability_allowed" if del_ok else "deliverability_rejected"),
        citations=((del_cit,) if del_cit else ()),
        value=del_val,
    )

    # 9. Promotion (weighted priority + scarcity bonus)
    prio_cits: list[dict[str, Any]] = []
    weighted_total = Decimal("0")
    abs_weight_total = Decimal("0")
    prio_failure: str | None = None
    prio_vals: dict[str, str] = {}
    for field_key, weight in normalized["priority_weights"].items():
        values = grouped.get(field_key, ())
        if len({json.dumps(item.get("value"), sort_keys=True, default=str) for item in values}) > 1:
            prio_failure = (
                "supply_fact_conflicting" if evidence_grading else "supply_evidence_conflict"
            )
            continue
        if not values:
            prio_failure = prio_failure or "supply_evidence_missing"
            continue
        cit, cit_err = _fact_citation(
            values[0],
            evaluated_at=evaluated_at,
            max_age_seconds=normalized["max_evidence_age_seconds"],
            require_source_bindings=evidence_grading,
        )
        if cit_err or cit is None:
            prio_failure = prio_failure or cit_err or "supply_evidence_missing"
            continue
        try:
            numeric = Decimal(str(values[0].get("value")))
        except (InvalidOperation, TypeError, ValueError):
            prio_failure = prio_failure or "promotion_value_invalid"
            continue
        numeric = max(Decimal("0"), min(Decimal("100"), numeric))
        prio_vals[field_key] = str(numeric.normalize())
        prio_cits.append(cit)
        weighted_total += numeric * Decimal(weight)
        abs_weight_total += abs(Decimal(weight))

    scarcity_values = grouped.get(normalized["scarcity_field"], ())
    scarcity_val: int | None = None
    if not scarcity_values:
        prio_failure = prio_failure or "supply_evidence_missing"
    else:
        sc_cit, sc_err = _fact_citation(
            scarcity_values[0],
            evaluated_at=evaluated_at,
            max_age_seconds=normalized["max_evidence_age_seconds"],
            require_source_bindings=evidence_grading,
        )
        if sc_err or sc_cit is None:
            prio_failure = prio_failure or sc_err or "supply_evidence_missing"
        else:
            prio_cits.append(sc_cit)
            raw_sc = scarcity_values[0].get("value")
            if isinstance(raw_sc, bool):
                prio_failure = prio_failure or "scarcity_value_invalid"
            else:
                try:
                    scarcity_val = int(raw_sc)  # type: ignore[arg-type]
                except (TypeError, ValueError):
                    prio_failure = prio_failure or "scarcity_value_invalid"

    scarcity_tier = (
        "unknown"
        if scarcity_val is None
        else "critical"
        if scarcity_val <= normalized["scarcity_critical_max"]
        else "limited"
        if scarcity_val <= normalized["scarcity_limited_max"]
        else "available"
    )
    base_prio = weighted_total / abs_weight_total if abs_weight_total else Decimal("0")
    if scarcity_tier == "critical":
        base_prio += Decimal(normalized["scarcity_bonus"])
    elif scarcity_tier == "limited":
        base_prio += Decimal(normalized["scarcity_bonus"]) / Decimal("2")
    prio_score = max(Decimal("0"), min(Decimal("100"), base_prio))
    dimensions["promotion"] = _dimension(
        status="abstain" if prio_failure else "pass",
        reason_code=prio_failure or "promotion_priority_compiled",
        citations=prio_cits,
        value={
            "score": format(prio_score.quantize(Decimal("0.01")), "f"),
            "scarcity_tier": scarcity_tier,
            "scarcity_count": scarcity_val,
            "signals": prio_vals,
        },
    )

    for dim, req in evidence_requirements.items():
        _apply_evidence_grade(
            result=dimensions[dim],
            requirement=req,
            evidence_tiers=evidence_tiers,
        )

    req_dims = normalized["required_dimensions"]
    req_statuses = [dimensions[k]["status"] for k in req_dims]
    overall = (
        "block"
        if "block" in req_statuses
        else "abstain"
        if "abstain" in req_statuses
        else "pass"
    )
    reason_codes = tuple(
        dict.fromkeys(
            str(dimensions[k]["reason_code"])
            for k in req_dims
            if dimensions[k]["status"] != "pass"
        )
    )
    snapshot: dict[str, Any] = {
        "schema_version": (
            SUPPLY_SAFETY_SCHEMA_VERSION
            if evidence_grading
            else SUPPLY_SAFETY_LEGACY_SCHEMA_VERSION
        ),
        "policy_id": normalized["policy_id"],
        "policy_version": normalized["version"],
        "policy_digest": _canonical_digest(normalized),
        "status": overall,
        "reason_codes": list(reason_codes),
        "required_dimensions": list(req_dims),
        "dimensions": dimensions,
        "evaluated_at": evaluated_at.isoformat(),
    }
    if evidence_grading:
        snapshot["evidence_tiers"] = evidence_tiers
        snapshot["evidence_requirements"] = evidence_requirements

    validate_supply_safety_snapshot(
        snapshot,
        verdict_fact_revision_ids=(
            fact.get("fact_revision_id")
            for values in grouped.values()
            for fact in values
            if fact.get("fact_revision_id")
        ),
    )
    return SupplySafetyCompilation(
        snapshot=snapshot,
        status=overall,
        reason_codes=reason_codes,
    )


def validate_supply_safety_snapshot(
    snapshot: Mapping[str, Any] | None,
    *,
    verdict_fact_revision_ids: Iterable[Any] = (),
) -> None:
    """Reject malformed, uncited, or status-inconsistent supply-safety snapshots."""

    if snapshot in (None, {}):
        return
    if not isinstance(snapshot, Mapping):
        raise SpineContractError("supply safety snapshot must be an object")
    version = snapshot.get("schema_version")
    if version not in {SUPPLY_SAFETY_LEGACY_SCHEMA_VERSION, SUPPLY_SAFETY_SCHEMA_VERSION}:
        raise SpineContractError("supply safety snapshot version is invalid")

    expected_keys = {
        "schema_version",
        "policy_id",
        "policy_version",
        "policy_digest",
        "status",
        "reason_codes",
        "required_dimensions",
        "dimensions",
        "evaluated_at",
    }
    if version == SUPPLY_SAFETY_SCHEMA_VERSION:
        expected_keys.update({"evidence_tiers", "evidence_requirements"})
    if set(snapshot) != expected_keys:
        raise SpineContractError("supply safety snapshot shape is invalid")
    if snapshot.get("status") not in _STATUS_VALUES:
        raise SpineContractError("supply safety snapshot status is invalid")
    if not re.fullmatch(r"[0-9a-f]{64}", str(snapshot.get("policy_digest") or "")):
        raise SpineContractError("supply safety policy digest is invalid")

    req_list = snapshot.get("required_dimensions")
    if not isinstance(req_list, list) or not req_list or len(set(req_list)) != len(req_list):
        raise SpineContractError("supply safety required_dimensions are invalid")
    if any(k not in SUPPLY_SAFETY_DIMENSIONS for k in req_list):
        raise SpineContractError("supply safety required_dimensions contain an unknown dimension")

    dimensions = snapshot.get("dimensions")
    if not isinstance(dimensions, Mapping) or set(dimensions) != set(SUPPLY_SAFETY_DIMENSIONS):
        raise SpineContractError("supply safety dimensions are invalid")

    allowed_fact_ids = {str(v) for v in verdict_fact_revision_ids}
    req_statuses: list[str] = []
    req_reasons: list[str] = []
    for key, res in dimensions.items():
        if not isinstance(res, Mapping) or res.get("status") not in _STATUS_VALUES:
            raise SpineContractError(f"supply safety {key} result is invalid")
        reason_code = _stable_key(res.get("reason_code"), f"supply safety {key} reason_code")
        citations = res.get("citations")
        if not isinstance(citations, list):
            raise SpineContractError(f"supply safety {key} citations must be a list")
        for cit in citations:
            if not isinstance(cit, Mapping):
                raise SpineContractError("supply safety citation must be an object")
            fid = str(cit.get("fact_revision_id") or "")
            if not fid or fid not in allowed_fact_ids:
                raise SpineContractError("supply safety citation is outside the verdict fact set")
            eids = cit.get("evidence_ids")
            if not isinstance(eids, list) or not eids:
                raise SpineContractError("supply safety citation evidence_ids are invalid")
        if key in req_list:
            req_statuses.append(str(res["status"]))
            if res["status"] != "pass":
                req_reasons.append(reason_code)

    expected_status = (
        "block"
        if "block" in req_statuses
        else "abstain"
        if "abstain" in req_statuses
        else "pass"
    )
    if snapshot.get("status") != expected_status:
        raise SpineContractError("supply safety snapshot status conflicts with dimensions")
    if snapshot.get("reason_codes") != list(dict.fromkeys(req_reasons)):
        raise SpineContractError("supply safety snapshot reason_codes conflict with dimensions")
