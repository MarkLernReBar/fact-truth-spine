"""Tests for frozen domain contracts, UUIDv5 receipt spine, and reference stores."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any
from uuid import uuid4

import pytest

from fact_truth_spine.contracts import (
    DELIVERY_READY,
    DELIVERY_REVIEW,
    AcceptedFactRevision,
    CandidateClaim,
    ClaimAdjudication,
    ComponentReceipt,
    EvidenceDocument,
    EvidenceSpan,
    EvidenceValidationResult,
    FactInvalidation,
    ResolvedEvidenceSpan,
    canonical_digest,
    compile_accepted_fact,
    component_idempotency_key,
    delivery_field_decision,
    deterministic_receipt_id,
    select_current_fact,
    source_anchored_evidence_window,
    validate_candidate_evidence,
    validate_field_freshness_days,
    validate_receipt_spine,
)
from fact_truth_spine.store import (
    InMemoryTruthSpineStore,
    SQLiteTruthSpineStore,
    TruthSpineStore,
)
from fact_truth_spine.types import (
    AdjudicationDisposition,
    CurrentFactConflictError,
    FieldDelivery,
    PiiClass,
    ReceiptStatus,
    RiskTier,
    SpineContractError,
    ValidationDisposition,
)

NOW = datetime(2026, 7, 24, 5, 0, tzinfo=UTC)


def uid() -> str:
    return str(uuid4())


def _doc(
    *,
    organization_id: str,
    evidence_id: str | None = None,
    subject_id: str = "account:acme",
) -> EvidenceDocument:
    return EvidenceDocument(
        evidence_id=evidence_id or uid(),
        organization_id=organization_id,
        subject_id=subject_id,
        source_type="web_page",
        source_locator="https://example.test/acme",
        content_hash="a" * 64,
        source_receipt_id=uid(),
        observed_at=NOW - timedelta(hours=1),
        retrieved_at=NOW,
        valid_until=NOW + timedelta(days=30),
        retention_until=NOW + timedelta(days=90),
        resolved_spans=(
            ResolvedEvidenceSpan(source_locator="article#employees", quote_hash="b" * 64),
        ),
        pii_class=PiiClass.BUSINESS,
    )


def _claim(*, organization_id: str, document: EvidenceDocument) -> CandidateClaim:
    return CandidateClaim(
        claim_id=uid(),
        organization_id=organization_id,
        subject_type="company",
        subject_id=document.subject_id,
        field_key="employee_count",
        value=42,
        evidence=(
            EvidenceSpan(
                evidence_id=document.evidence_id,
                document_hash=document.content_hash,
                source_locator="article#employees",
                quote_hash="b" * 64,
            ),
        ),
        extraction_receipt_id=uid(),
        extracted_at=NOW + timedelta(minutes=1),
        risk_tier=RiskTier.MEDIUM,
        pii_class=PiiClass.BUSINESS,
    )


def _accepted_chain(
    organization_id: str | None = None,
) -> tuple[EvidenceDocument, CandidateClaim, EvidenceValidationResult, ClaimAdjudication]:
    org_id = organization_id or uid()
    document = _doc(organization_id=org_id)
    claim = _claim(organization_id=org_id, document=document)
    validation = EvidenceValidationResult(
        validation_id=uid(),
        organization_id=org_id,
        claim_id=claim.claim_id,
        disposition=ValidationDisposition.VALID,
        checked_evidence_ids=(document.evidence_id,),
        failure_codes=(),
        validation_receipt_id=uid(),
        validated_at=NOW + timedelta(minutes=2),
    )
    adjudication = ClaimAdjudication(
        adjudication_id=uid(),
        organization_id=org_id,
        claim_id=claim.claim_id,
        validation_id=validation.validation_id,
        validation_passed=True,
        disposition=AdjudicationDisposition.ACCEPTED,
        reason_codes=(),
        adjudication_receipt_id=uid(),
        adjudicated_at=NOW + timedelta(minutes=3),
    )
    return document, claim, validation, adjudication


def _compile_fact(
    *,
    organization_id: str | None = None,
    revision: int = 1,
    supersedes_revision_id: str = "",
) -> AcceptedFactRevision:
    document, claim, validation, adjudication = _accepted_chain(organization_id)
    return compile_accepted_fact(
        fact_revision_id=uid(),
        claim=claim,
        validation=validation,
        adjudication=adjudication,
        documents=(document,),
        revision=revision,
        valid_from=NOW,
        valid_until=NOW + timedelta(days=30),
        retention_until=NOW + timedelta(days=90),
        supersedes_revision_id=supersedes_revision_id,
    )


def _receipt(
    *,
    organization_id: str,
    run_id: str,
    component_id: str,
    start: datetime,
    campaign_id: str | None = None,
    stage_id: str | None = None,
    parent_receipt_ids: tuple[str, ...] = (),
    status: ReceiptStatus = ReceiptStatus.SUCCEEDED,
    failure_code: str = "",
    salt: str = "",
    duration_ms: int = 25,
) -> ComponentReceipt:
    resolved_campaign = campaign_id or uid()
    resolved_stage = stage_id or uid()
    input_digest = canonical_digest({"input": salt})
    key = component_idempotency_key(
        organization_id=organization_id,
        campaign_id=resolved_campaign,
        run_id=run_id,
        stage_id=resolved_stage,
        component_id=component_id,
        attempt=1,
        input_digest=input_digest,
    )
    return ComponentReceipt(
        receipt_id=deterministic_receipt_id(key),
        organization_id=organization_id,
        campaign_id=resolved_campaign,
        run_id=run_id,
        stage_id=resolved_stage,
        component_id=component_id,
        attempt=1,
        idempotency_key=key,
        status=status,
        input_digest=input_digest,
        output_digest=(
            canonical_digest({"output": salt}) if status is ReceiptStatus.SUCCEEDED else ""
        ),
        failure_code=failure_code,
        started_at=start,
        completed_at=start + timedelta(milliseconds=duration_ms),
        latency_ms=duration_ms,
        cost_usd=Decimal("0.0012"),
        parent_receipt_ids=parent_receipt_ids,
    )


@pytest.fixture(params=["memory", "sqlite"])
def spine_store(request: pytest.FixtureRequest) -> Any:
    if request.param == "memory":
        yield InMemoryTruthSpineStore()
    else:
        s = SQLiteTruthSpineStore(":memory:")
        yield s
        s.close()


def test_source_anchored_window_and_field_delivery_decisions() -> None:
    source_date = NOW - timedelta(days=20)
    observed, retrieved, valid_until, retention_until = source_anchored_evidence_window(
        source_observed_at=source_date,
        acquired_at=NOW,
    )
    assert observed == source_date
    assert retrieved == NOW
    assert valid_until == source_date + timedelta(days=30)
    assert retention_until >= NOW

    with pytest.raises(SpineContractError, match="after acquisition"):
        source_anchored_evidence_window(
            source_observed_at=NOW + timedelta(minutes=1), acquired_at=NOW
        )

    assert validate_field_freshness_days(0, field_key="opt_out") == 0
    with pytest.raises(SpineContractError, match="exceeds"):
        validate_field_freshness_days(31, field_key="employee_count")

    policy_ok = delivery_field_decision(
        field_key="suppression_status",
        kind="policy",
        observed_at=NOW,
        as_of=NOW,
        source_reachable=True,
    )
    assert policy_ok.delivery is FieldDelivery.RECHECK_POLICY
    assert policy_ok.cached_value_used is False
    assert policy_ok.state == DELIVERY_READY

    policy_down = delivery_field_decision(
        field_key="suppression_status",
        kind="policy",
        observed_at=NOW,
        as_of=NOW,
        source_reachable=False,
    )
    assert policy_down.state == DELIVERY_REVIEW

    reused = delivery_field_decision(
        field_key="employee_count",
        freshness_days=14,
        observed_at=NOW - timedelta(days=5),
        as_of=NOW,
    )
    assert reused.delivery is FieldDelivery.REUSE
    assert reused.cached_value_used is True

    expired = delivery_field_decision(
        field_key="employee_count",
        freshness_days=14,
        observed_at=NOW - timedelta(days=15),
        as_of=NOW,
    )
    assert expired.delivery is FieldDelivery.REVERIFY


def test_candidate_evidence_rejects_tampering_staleness_and_cross_org() -> None:
    org_id = uid()
    document = _doc(organization_id=org_id)
    claim = _claim(organization_id=org_id, document=document)

    validate_candidate_evidence(claim, (document,))
    with pytest.raises(SpineContractError, match="nonexistent"):
        validate_candidate_evidence(claim, ())
    with pytest.raises(SpineContractError, match="content hash"):
        validate_candidate_evidence(claim, (replace(document, content_hash="c" * 64),))
    with pytest.raises(SpineContractError, match="locator and quote"):
        validate_candidate_evidence(
            replace(claim, evidence=(replace(claim.evidence[0], quote_hash="d" * 64),)),
            (document,),
        )
    with pytest.raises(SpineContractError, match="subject"):
        validate_candidate_evidence(claim, (replace(document, subject_id="account:other"),))
    with pytest.raises(SpineContractError, match="cross organizations"):
        validate_candidate_evidence(claim, (replace(document, organization_id=uid()),))
    with pytest.raises(SpineContractError, match="stale"):
        validate_candidate_evidence(
            replace(claim, extracted_at=NOW + timedelta(days=31)),
            (document,),
        )


def test_current_selector_handles_superseding_invalidation_expiration_and_conflict() -> None:
    org_id = uid()
    first = _compile_fact(organization_id=org_id)
    second = replace(
        _compile_fact(
            organization_id=org_id,
            revision=2,
            supersedes_revision_id=first.fact_revision_id,
        ),
        subject_type=first.subject_type,
        subject_id=first.subject_id,
        field_key=first.field_key,
    )

    assert (
        select_current_fact(
            (first, second),
            (),
            organization_id=org_id,
            subject_type=first.subject_type,
            subject_id=first.subject_id,
            field_key=first.field_key,
            as_of=NOW + timedelta(days=1),
        )
        == second
    )

    invalidation = FactInvalidation(
        invalidation_id=uid(),
        organization_id=org_id,
        fact_revision_id=second.fact_revision_id,
        reason_code="source_retracted",
        invalidation_receipt_id=uid(),
        invalidated_at=NOW + timedelta(hours=1),
    )
    assert (
        select_current_fact(
            (first, second),
            (invalidation,),
            organization_id=org_id,
            subject_type=first.subject_type,
            subject_id=first.subject_id,
            field_key=first.field_key,
            as_of=NOW + timedelta(days=1),
        )
        == first
    )

    assert (
        select_current_fact(
            (first, second),
            (),
            organization_id=org_id,
            subject_type=first.subject_type,
            subject_id=first.subject_id,
            field_key=first.field_key,
            as_of=NOW + timedelta(days=31),
        )
        is None
    )

    conflict = replace(second, fact_revision_id=uid(), value=84)
    with pytest.raises(CurrentFactConflictError):
        select_current_fact(
            (first, second, conflict),
            (),
            organization_id=org_id,
            subject_type=first.subject_type,
            subject_id=first.subject_id,
            field_key=first.field_key,
            as_of=NOW + timedelta(days=1),
        )


def test_receipt_spine_determinism_lineage_cycles_and_conflict_rejection() -> None:
    org_id, campaign_id, run_id = uid(), uid(), uid()
    parent = _receipt(
        organization_id=org_id,
        campaign_id=campaign_id,
        run_id=run_id,
        component_id="evidence_retrieval",
        start=NOW,
        salt="parent",
    )
    child = _receipt(
        organization_id=org_id,
        campaign_id=campaign_id,
        run_id=run_id,
        component_id="content_sanitize",
        start=NOW + timedelta(seconds=1),
        parent_receipt_ids=(parent.receipt_id,),
        salt="child",
    )

    validate_receipt_spine((parent, child, parent))
    assert deterministic_receipt_id(parent.idempotency_key) == parent.receipt_id

    # Tampering any bound identity field fails contract check.
    with pytest.raises(SpineContractError):
        replace(parent, attempt=2)
    with pytest.raises(SpineContractError, match="parent is missing"):
        validate_receipt_spine((child,))
    with pytest.raises(SpineContractError, match="conflicting"):
        validate_receipt_spine(
            (parent, replace(parent, output_digest=canonical_digest({"other": 1})))
        )

    # Cycle detection even at zero latency.
    a = _receipt(
        organization_id=org_id,
        campaign_id=campaign_id,
        run_id=run_id,
        component_id="evidence_retrieval",
        start=NOW,
        salt="a",
        duration_ms=0,
    )
    b = _receipt(
        organization_id=org_id,
        campaign_id=campaign_id,
        run_id=run_id,
        component_id="content_sanitize",
        start=NOW,
        salt="b",
        duration_ms=0,
    )
    with pytest.raises(SpineContractError, match="cycle"):
        validate_receipt_spine(
            (
                replace(a, parent_receipt_ids=(b.receipt_id,)),
                replace(b, parent_receipt_ids=(a.receipt_id,)),
            )
        )


def test_reference_stores_persist_documents_receipts_facts_and_invalidations(
    spine_store: TruthSpineStore,
) -> None:
    org_id, campaign_id, run_id = uid(), uid(), uid()
    doc, claim, validation, adjudication = _accepted_chain(org_id)
    fact_v1 = compile_accepted_fact(
        fact_revision_id=uid(),
        claim=claim,
        validation=validation,
        adjudication=adjudication,
        documents=(doc,),
        revision=1,
        valid_from=NOW,
        valid_until=NOW + timedelta(days=30),
        retention_until=NOW + timedelta(days=90),
    )

    spine_store.save_document(doc)
    spine_store.save_document(doc)  # idempotent replay
    assert spine_store.get_document(doc.evidence_id) == doc
    with pytest.raises(SpineContractError, match="conflicting"):
        spine_store.save_document(replace(doc, subject_id="account:tampered"))

    r1 = _receipt(
        organization_id=org_id,
        campaign_id=campaign_id,
        run_id=run_id,
        component_id="evidence_retrieval",
        start=NOW,
        salt="r1",
    )
    r2 = _receipt(
        organization_id=org_id,
        campaign_id=campaign_id,
        run_id=run_id,
        component_id="fact_compile",
        start=NOW + timedelta(seconds=2),
        parent_receipt_ids=(r1.receipt_id,),
        salt="r2",
    )
    spine_store.append_receipt(r1)
    spine_store.append_receipt(r1)  # idempotent
    spine_store.append_receipt(r2)
    spine_store.verify_receipt_spine(organization_id=org_id)
    with pytest.raises(SpineContractError, match="conflicting"):
        spine_store.append_receipt(replace(r1, output_digest=canonical_digest({"tamper": True})))

    spine_store.save_fact_revision(fact_v1)
    assert (
        spine_store.current_fact(
            organization_id=org_id,
            subject_type="company",
            subject_id=doc.subject_id,
            field_key="employee_count",
            as_of=NOW + timedelta(days=1),
        )
        == fact_v1
    )

    inv = FactInvalidation(
        invalidation_id=uid(),
        organization_id=org_id,
        fact_revision_id=fact_v1.fact_revision_id,
        reason_code="retracted",
        invalidation_receipt_id=uid(),
        invalidated_at=NOW + timedelta(hours=2),
    )
    spine_store.append_invalidation(inv)
    assert (
        spine_store.current_fact(
            organization_id=org_id,
            subject_type="company",
            subject_id=doc.subject_id,
            field_key="employee_count",
            as_of=NOW + timedelta(days=1),
        )
        is None
    )
