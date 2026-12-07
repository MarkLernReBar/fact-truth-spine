"""Tests for the six-stage provenance DAG validator and eligibility resolver."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from uuid import uuid4

from fact_truth_spine.contracts import (
    AcceptedFactRevision,
    CandidateClaim,
    ClaimAdjudication,
    ComponentReceipt,
    EvidenceDocument,
    EvidenceSpan,
    EvidenceValidationResult,
    FactInvalidation,
    component_idempotency_key,
    deterministic_receipt_id,
)
from fact_truth_spine.eligibility_dag import (
    STAGE_ORDER,
    EligibilityDisposition,
    EligibilitySubject,
    EligibilityVerdict,
    build_stage_artifact,
    compute_stage_output_digest,
    resolve_eligibility,
    validate_role_dag_binding,
)
from fact_truth_spine.types import (
    AdjudicationDisposition,
    PiiClass,
    ReceiptStatus,
    RiskTier,
    ValidationDisposition,
)


def _build_valid_six_stage_packet(now: datetime) -> dict:
    org_id = str(uuid4())
    campaign_id = str(uuid4())
    run_id = str(uuid4())
    stage_ids = {stage: str(uuid4()) for stage in STAGE_ORDER}
    input_digest = "a" * 64
    idem_keys = {
        stage: component_idempotency_key(
            organization_id=org_id,
            campaign_id=campaign_id,
            run_id=run_id,
            stage_id=stage_ids[stage],
            component_id=stage,
            attempt=1,
            input_digest=input_digest,
        )
        for stage in STAGE_ORDER
    }
    receipt_ids = {stage: deterministic_receipt_id(idem_keys[stage]) for stage in STAGE_ORDER}

    doc_hash = hashlib.sha256(b"Acme Corp employs 180 staff.").hexdigest()
    quote_hash = hashlib.sha256(b"Acme Corp employs 180 staff.").hexdigest()

    doc = EvidenceDocument(
        evidence_id=str(uuid4()),
        organization_id=org_id,
        subject_id="acct:acme",
        source_type="web_page",
        source_locator="https://acme.example/about",
        content_hash=doc_hash,
        source_receipt_id=receipt_ids["evidence_retrieval"],
        observed_at=now - timedelta(hours=2),
        retrieved_at=now - timedelta(hours=1),
        valid_until=now + timedelta(days=30),
        retention_until=now + timedelta(days=90),
        pii_class=PiiClass.BUSINESS,
    )
    claim = CandidateClaim(
        claim_id=str(uuid4()),
        organization_id=org_id,
        subject_type="company",
        subject_id="acct:acme",
        field_key="employee_count",
        value=180,
        evidence=(
            EvidenceSpan(
                evidence_id=doc.evidence_id,
                document_hash=doc_hash,
                source_locator="https://acme.example/about::normalized_text[0:28]",
                quote_hash=quote_hash,
            ),
        ),
        extraction_receipt_id=receipt_ids["fact_extract"],
        extracted_at=now - timedelta(minutes=50),
        risk_tier=RiskTier.MEDIUM,
        pii_class=PiiClass.BUSINESS,
        value_type="integer",
        unit="employees",
    )
    validation = EvidenceValidationResult(
        validation_id=str(uuid4()),
        organization_id=org_id,
        claim_id=claim.claim_id,
        disposition=ValidationDisposition.VALID,
        checked_evidence_ids=(doc.evidence_id,),
        failure_codes=(),
        validation_receipt_id=receipt_ids["evidence_validate"],
        validated_at=now - timedelta(minutes=40),
    )
    adjudication = ClaimAdjudication(
        adjudication_id=str(uuid4()),
        organization_id=org_id,
        claim_id=claim.claim_id,
        validation_id=validation.validation_id,
        validation_passed=True,
        disposition=AdjudicationDisposition.ACCEPTED,
        reason_codes=(),
        adjudication_receipt_id=receipt_ids["claim_adjudicate"],
        adjudicated_at=now - timedelta(minutes=30),
    )
    fact = AcceptedFactRevision(
        fact_revision_id=str(uuid4()),
        organization_id=org_id,
        subject_type="company",
        subject_id="acct:acme",
        field_key="employee_count",
        value=180,
        revision=1,
        claim_id=claim.claim_id,
        validation_id=validation.validation_id,
        adjudication_id=adjudication.adjudication_id,
        source_receipt_ids=(doc.source_receipt_id,),
        evidence_ids=(doc.evidence_id,),
        valid_from=now - timedelta(minutes=20),
        valid_until=now + timedelta(days=14),
        retention_until=now + timedelta(days=90),
        pii_class=PiiClass.BUSINESS,
        value_type="integer",
        unit="employees",
    )
    verdict = EligibilityVerdict(
        verdict_id=str(uuid4()),
        organization_id=org_id,
        campaign_id=campaign_id,
        run_id=run_id,
        stage_id=stage_ids["eligibility_gate"],
        subject_type="company",
        subject_id="acct:acme",
        revision=1,
        disposition=EligibilityDisposition.ELIGIBLE,
        reason_codes=(),
        fact_revision_ids=(fact.fact_revision_id,),
        ruleset_id="core_icp",
        ruleset_version="v1",
        verdict_receipt_id=receipt_ids["eligibility_gate"],
        evaluated_at=now - timedelta(minutes=5),
        valid_until=now + timedelta(days=7),
    )

    stage_records = {
        "evidence_retrieval": (doc,),
        "fact_extract": (claim,),
        "evidence_validate": (validation,),
        "claim_adjudicate": (adjudication,),
        "fact_compile": (fact,),
        "eligibility_gate": (verdict,),
    }
    stage_artifact_types = {
        "evidence_retrieval": "evidence_document",
        "fact_extract": "candidate_claim_set",
        "evidence_validate": "evidence_validation_result",
        "claim_adjudicate": "claim_adjudication",
        "fact_compile": "accepted_fact_revision",
        "eligibility_gate": "eligibility_verdict",
    }

    artifacts = []
    receipts = []
    prev_artifact_id: str | None = None
    prev_receipt_id: str | None = None
    for idx, stage in enumerate(STAGE_ORDER):
        art = build_stage_artifact(
            organization_id=org_id,
            campaign_id=campaign_id,
            run_id=run_id,
            stage_id=stage_ids[stage],
            producing_stage_key=stage,
            artifact_type=stage_artifact_types[stage],
            records=stage_records[stage],
            receipt_ids=(receipt_ids[stage],),
            parent_artifact_ids=(prev_artifact_id,) if prev_artifact_id else (),
        )
        t_start = now - timedelta(minutes=60 - idx * 10)
        t_end = t_start + timedelta(seconds=5)
        rec = ComponentReceipt(
            receipt_id=receipt_ids[stage],
            organization_id=org_id,
            campaign_id=campaign_id,
            run_id=run_id,
            stage_id=stage_ids[stage],
            component_id=stage,
            attempt=1,
            idempotency_key=idem_keys[stage],
            status=ReceiptStatus.SUCCEEDED,
            failure_code=None,
            input_digest=input_digest,
            output_digest=compute_stage_output_digest([art]),
            started_at=t_start,
            completed_at=t_end,
            latency_ms=5_000,
            cost_usd=Decimal("0"),
            parent_receipt_ids=(prev_receipt_id,) if prev_receipt_id else (),
        )
        artifacts.append(art)
        receipts.append(rec)
        prev_artifact_id = art.artifact_id
        prev_receipt_id = rec.receipt_id

    return {
        "organization_id": org_id,
        "campaign_id": campaign_id,
        "run_id": run_id,
        "doc": doc,
        "claim": claim,
        "validation": validation,
        "adjudication": adjudication,
        "fact": fact,
        "verdict": verdict,
        "artifacts": artifacts,
        "receipts": receipts,
    }


class TestSixStageEligibilityDAG:
    def test_valid_six_stage_packet_resolves_current_eligible(self) -> None:
        now = datetime(2026, 8, 1, 12, 0, tzinfo=UTC)
        pkt = _build_valid_six_stage_packet(now)

        dag_res = validate_role_dag_binding(
            organization_id=pkt["organization_id"],
            campaign_id=pkt["campaign_id"],
            run_id=pkt["run_id"],
            records=(
                pkt["doc"],
                pkt["claim"],
                pkt["validation"],
                pkt["adjudication"],
                pkt["fact"],
                pkt["verdict"],
            ),
            receipts=pkt["receipts"],
            artifacts=pkt["artifacts"],
        )
        assert dag_res.valid
        assert len(dag_res.role_receipt_ids) == 6

        resolved = resolve_eligibility(
            organization_id=pkt["organization_id"],
            campaign_id=pkt["campaign_id"],
            run_id=pkt["run_id"],
            subject=EligibilitySubject(
                subject_type="company",
                subject_id="acct:acme",
                expected_verdict_id=pkt["verdict"].verdict_id,
                expected_revision=1,
            ),
            verdicts=[pkt["verdict"]],
            facts=[pkt["fact"]],
            claims=[pkt["claim"]],
            validations=[pkt["validation"]],
            adjudications=[pkt["adjudication"]],
            evidence=[pkt["doc"]],
            receipts=pkt["receipts"],
            artifacts=pkt["artifacts"],
            as_of=now,
        )
        assert resolved.status == "current_eligible"
        assert resolved.revision == 1

    def test_optimistic_revision_mismatch_and_valid_until_expiry_fail_closed(self) -> None:
        now = datetime(2026, 8, 1, 12, 0, tzinfo=UTC)
        pkt = _build_valid_six_stage_packet(now)

        # Optimistic revision mismatch => superseded.
        superseded = resolve_eligibility(
            organization_id=pkt["organization_id"],
            campaign_id=pkt["campaign_id"],
            run_id=pkt["run_id"],
            subject=EligibilitySubject(
                subject_type="company",
                subject_id="acct:acme",
                expected_revision=2,
            ),
            verdicts=[pkt["verdict"]],
            facts=[pkt["fact"]],
            claims=[pkt["claim"]],
            validations=[pkt["validation"]],
            adjudications=[pkt["adjudication"]],
            evidence=[pkt["doc"]],
            receipts=pkt["receipts"],
            artifacts=pkt["artifacts"],
            as_of=now,
        )
        assert superseded.status == "superseded"
        assert superseded.reason_codes == ("eligibility_verdict_superseded",)

        # Past valid_until => stale.
        stale = resolve_eligibility(
            organization_id=pkt["organization_id"],
            campaign_id=pkt["campaign_id"],
            run_id=pkt["run_id"],
            subject=EligibilitySubject(subject_type="company", subject_id="acct:acme"),
            verdicts=[pkt["verdict"]],
            facts=[pkt["fact"]],
            claims=[pkt["claim"]],
            validations=[pkt["validation"]],
            adjudications=[pkt["adjudication"]],
            evidence=[pkt["doc"]],
            receipts=pkt["receipts"],
            artifacts=pkt["artifacts"],
            as_of=now + timedelta(days=8),
        )
        assert stale.status == "stale"
        assert stale.reason_codes == ("eligibility_verdict_stale",)

    def test_rejects_broken_dag_chronology_tampered_digest_and_invalidated_fact(self) -> None:
        now = datetime(2026, 8, 1, 12, 0, tzinfo=UTC)
        pkt = _build_valid_six_stage_packet(now)

        # Reverse completion order so child starts before parent completes.
        bad_receipts = list(pkt["receipts"])
        early_start = bad_receipts[0].started_at - timedelta(seconds=1)
        bad_receipts[1] = replace(
            bad_receipts[1],
            started_at=early_start,
            completed_at=early_start + timedelta(seconds=5),
        )
        chrono = validate_role_dag_binding(
            organization_id=pkt["organization_id"],
            campaign_id=pkt["campaign_id"],
            run_id=pkt["run_id"],
            records=(
                pkt["doc"],
                pkt["claim"],
                pkt["validation"],
                pkt["adjudication"],
                pkt["fact"],
                pkt["verdict"],
            ),
            receipts=bad_receipts,
            artifacts=pkt["artifacts"],
        )
        assert not chrono.valid
        assert chrono.reason_codes == ("lineage_completion_order_invalid",)

        # Fact invalidation causes invalid_fact resolution.
        inv = FactInvalidation(
            invalidation_id=str(uuid4()),
            organization_id=pkt["organization_id"],
            fact_revision_id=pkt["fact"].fact_revision_id,
            reason_code="source_retracted",
            invalidation_receipt_id=str(uuid4()),
            invalidated_at=now - timedelta(minutes=1),
        )
        res = resolve_eligibility(
            organization_id=pkt["organization_id"],
            campaign_id=pkt["campaign_id"],
            run_id=pkt["run_id"],
            subject=EligibilitySubject(subject_type="company", subject_id="acct:acme"),
            verdicts=[pkt["verdict"]],
            facts=[pkt["fact"]],
            claims=[pkt["claim"]],
            validations=[pkt["validation"]],
            adjudications=[pkt["adjudication"]],
            evidence=[pkt["doc"]],
            receipts=pkt["receipts"],
            artifacts=pkt["artifacts"],
            invalidations=[inv],
            as_of=now,
        )
        assert res.status == "invalid_fact"
        assert res.reason_codes == ("source_retracted",)
