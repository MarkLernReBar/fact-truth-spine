"""Shared scalar enums, contract errors, and closed component failure taxonomy."""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from types import MappingProxyType


class SpineContractError(ValueError):
    """Raised when a truth-spine contract would violate a fail-closed invariant."""


class CurrentFactConflictError(SpineContractError):
    """Raised when more than one revision claims the same current fact version."""


class PiiClass(StrEnum):
    NONE = "none"
    BUSINESS = "business"
    PERSONAL = "personal"
    SENSITIVE = "sensitive"


class RiskTier(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class ValidationDisposition(StrEnum):
    VALID = "valid"
    INVALID = "invalid"


class AdjudicationDisposition(StrEnum):
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    REVIEW_REQUIRED = "review_required"
    ABSTAINED = "abstained"


class ReceiptStatus(StrEnum):
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    BLOCKED = "blocked"
    ABSTAINED = "abstained"


class EntityResolutionDisposition(StrEnum):
    RESOLVED = "resolved"
    AMBIGUOUS = "ambiguous"
    REJECTED = "rejected"


class GapDecision(StrEnum):
    ACTION = "action"
    STOP = "stop"


class FieldDelivery(StrEnum):
    """Delivery decision for one cached fact field."""

    REUSE = "reuse"
    REVERIFY = "reverify"
    RECHECK_POLICY = "recheck_policy"


COMPONENT_FAILURE_CODES: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        "blueprint_compile": frozenset(
            {
                "invalid_blueprint",
                "unknown_field",
                "unsafe_override",
                "schema_version_unsupported",
            }
        ),
        "run_admission": frozenset(
            {
                "not_entitled",
                "rbac_denied",
                "engine_disabled",
                "capacity_denied",
                "provider_unhealthy",
            }
        ),
        "research_plan": frozenset(
            {
                "invalid_plan",
                "unauthorized_tool_requested",
                "unbounded_plan",
                "planning_model_failed",
            }
        ),
        "source_adapter": frozenset(
            {
                "binding_missing",
                "credential_unavailable",
                "rate_limited",
                "provider_timeout",
                "provider_contract_invalid",
                "source_unavailable",
                "no_company_candidate",
                "no_new_company_candidate",
                "contact_evidence_exhausted",
                "source_selection_failed",
                "retrieval_effect_failed",
            }
        ),
        "evidence_retrieval": frozenset(
            {
                "unsafe_url",
                "empty_result",
                "retrieval_timeout",
                "crawl_limit_reached",
                "content_unavailable",
            }
        ),
        "content_sanitize": frozenset(
            {
                "content_too_large",
                "content_type_unsupported",
                "content_integrity_failed",
            }
        ),
        "entity_resolve": frozenset(
            {
                "entity_ambiguous",
                "wrong_subject_type",
                "aggregator_only",
                "identity_conflict",
            }
        ),
        "fact_extract": frozenset(
            {
                "invalid_structured_output",
                "unsupported_inference",
                "subject_mismatch",
                "model_unavailable",
                "context_limit_exceeded",
                "usage_reconciliation_pending",
            }
        ),
        "evidence_validate": frozenset(
            {
                "quote_missing",
                "document_hash_mismatch",
                "source_locator_invalid",
                "subject_evidence_mismatch",
            }
        ),
        "claim_adjudicate": frozenset(
            {
                "unit_mismatch",
                "semantic_context_mismatch",
                "source_conflict",
                "freshness_failed",
                "needs_human_review",
                "usage_reconciliation_pending",
            }
        ),
        "gap_plan": frozenset(
            {
                "no_progress",
                "budget_exhausted",
                "tool_loop_detected",
                "gap_unresolvable",
                "usage_reconciliation_pending",
            }
        ),
        "fact_compile": frozenset(
            {
                "claim_not_accepted",
                "fact_version_conflict",
                "retention_policy_blocked",
            }
        ),
        "eligibility_gate": frozenset(
            {
                "required_fact_missing",
                "ruleset_version_mismatch",
                "verdict_invalidated",
                "policy_blocked",
            }
        ),
        "contact_research": frozenset(
            {
                "person_not_found",
                "company_as_person",
                "employer_mismatch",
                "employment_stale",
                "contact_source_unavailable",
                "contact_search_empty",
                "contact_budget_exhausted",
                "contact_contract_invalid",
                "contact_shortage",
                "retrieval_profile_missing",
            }
        ),
        "contact_verify": frozenset(
            {
                "email_unverified",
                "generic_inbox",
                "domain_mismatch",
                "provider_unavailable",
            }
        ),
        "promote_publish": frozenset(
            {
                "verdict_not_current",
                "promotion_denied",
                "knowledge_deferred",
                "downstream_unavailable",
            }
        ),
        "performance_optimize": frozenset(
            {
                "sample_too_small",
                "benchmark_not_comparable",
                "cross_tenant_content_detected",
                "proposal_regressed_cohort",
            }
        ),
    }
)

STAGE_UNAVAILABLE_CODES: Mapping[str, str] = MappingProxyType(
    {
        "blueprint_compile": "invalid_blueprint",
        "run_admission": "engine_disabled",
        "research_plan": "invalid_plan",
        "source_adapter": "binding_missing",
        "evidence_retrieval": "content_unavailable",
        "content_sanitize": "content_integrity_failed",
        "entity_resolve": "entity_ambiguous",
        "fact_extract": "model_unavailable",
        "evidence_validate": "document_hash_mismatch",
        "claim_adjudicate": "needs_human_review",
        "gap_plan": "gap_unresolvable",
        "fact_compile": "claim_not_accepted",
        "eligibility_gate": "required_fact_missing",
        "contact_research": "contact_source_unavailable",
        "contact_verify": "provider_unavailable",
        "promote_publish": "downstream_unavailable",
        "performance_optimize": "sample_too_small",
    }
)

__all__ = [
    "AdjudicationDisposition",
    "COMPONENT_FAILURE_CODES",
    "CurrentFactConflictError",
    "EntityResolutionDisposition",
    "FieldDelivery",
    "GapDecision",
    "PiiClass",
    "ReceiptStatus",
    "RiskTier",
    "STAGE_UNAVAILABLE_CODES",
    "SpineContractError",
    "ValidationDisposition",
]
