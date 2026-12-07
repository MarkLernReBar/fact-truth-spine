"""Persistence-neutral deterministic services for the evidence-to-fact truth spine."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any
from uuid import uuid5

from .compiler_contracts import (
    AgentEvidenceContext,
    AgentEvidenceSpan,
    ClaimAdjudicationRequest,
    EntityResolution,
    EntityResolutionRequest,
    EvidenceSanitizationRequest,
    EvidenceValidationBundle,
    EvidenceValidationRequest,
    FactCompilationRequest,
    FactSheet,
    GapActionOrStop,
    GapControlRequest,
    ModelOperationAccountingPort,
    ModelOperationReservation,
    StageExecutionContext,
    StageResult,
)
from .contracts import (
    RECEIPT_NAMESPACE,
    AcceptedFactRevision,
    ClaimAdjudication,
    ComponentReceipt,
    EvidenceSpanValidation,
    EvidenceValidationResult,
    ModelInvocationMetadata,
    canonical_digest,
    component_idempotency_key,
    deterministic_receipt_id,
)
from .sanitizer import (
    DEFAULT_CONTENT_LIMITS,
    ContentSanitizationError,
    ContentSanitizerLimits,
    sanitize_content,
)
from .types import (
    COMPONENT_FAILURE_CODES,
    AdjudicationDisposition,
    EntityResolutionDisposition,
    GapDecision,
    ReceiptStatus,
    SpineContractError,
    ValidationDisposition,
)


def _now_utc() -> datetime:
    return datetime.now(UTC)


def _deterministic_uuid(scope: str, value: Any) -> str:
    return str(uuid5(RECEIPT_NAMESPACE, f"{scope}:{canonical_digest(value)}"))


def receipt_identity(
    execution: StageExecutionContext,
    input_value: Any,
) -> tuple[str, str, str]:
    """Return ``(input_digest, idempotency_key, deterministic_receipt_id)``."""
    input_digest = canonical_digest(input_value)
    idempotency_key = component_idempotency_key(
        organization_id=execution.organization_id,
        campaign_id=execution.campaign_id,
        run_id=execution.run_id,
        stage_id=execution.stage_id,
        component_id=execution.component_id,
        attempt=execution.attempt,
        input_digest=input_digest,
    )
    return (
        input_digest,
        idempotency_key,
        deterministic_receipt_id(idempotency_key),
    )


def reserve_model_operation(
    *,
    accounting: ModelOperationAccountingPort,
    execution: StageExecutionContext,
    input_value: Any,
) -> ModelOperationReservation:
    """Reserve effect-once model authority using the component receipt identity."""
    input_digest, idempotency_key, _ = receipt_identity(execution, input_value)
    reservation = accounting.reserve(
        idempotency_key=idempotency_key,
        organization_id=execution.organization_id,
        component_id=execution.component_id,
        input_digest=input_digest,
    )
    if (
        reservation.idempotency_key != idempotency_key
        or reservation.organization_id != execution.organization_id
        or reservation.component_id != execution.component_id
        or reservation.input_digest != input_digest
        or reservation.state != "reserved"
    ):
        raise SpineContractError("model accounting reservation does not match component attempt")
    return reservation


def finalize_model_operation(
    *,
    accounting: ModelOperationAccountingPort,
    reservation: ModelOperationReservation,
    invocation: ModelInvocationMetadata,
) -> ModelOperationReservation:
    """Finalize a reserved operation only after provider usage is reconciled."""
    if reservation.state != "reserved":
        raise SpineContractError("only reserved model operations may finalize")
    if invocation.reconciliation_state != "reconciled":
        raise SpineContractError("model operation cannot finalize before usage reconciliation")
    finalized = accounting.finalize(reservation=reservation, invocation=invocation)
    if (
        finalized.reservation_id != reservation.reservation_id
        or finalized.idempotency_key != reservation.idempotency_key
        or finalized.state != "finalized"
    ):
        raise SpineContractError(
            "model accounting finalize did not preserve reservation identity"
        )
    return finalized


def fail_model_operation(
    *,
    accounting: ModelOperationAccountingPort,
    reservation: ModelOperationReservation,
    failure_code: str,
) -> ModelOperationReservation:
    """Close a reservation once with a failure code from the component's taxonomy."""
    if reservation.state != "reserved":
        raise SpineContractError("only reserved model operations may fail")
    if failure_code not in COMPONENT_FAILURE_CODES.get(reservation.component_id, frozenset()):
        raise SpineContractError("model operation failure code does not belong to its component")
    failed = accounting.fail(reservation=reservation, failure_code=failure_code)
    if (
        failed.reservation_id != reservation.reservation_id
        or failed.idempotency_key != reservation.idempotency_key
        or failed.state != "failed"
    ):
        raise SpineContractError("model accounting failure did not preserve reservation identity")
    return failed


def build_component_receipt(
    *,
    execution: StageExecutionContext,
    input_value: Any,
    output_value: Any | None,
    status: ReceiptStatus,
    failure_code: str = "",
    completed_at: datetime | None = None,
    model_invocation: ModelInvocationMetadata | None = None,
) -> ComponentReceipt:
    """Build one content-safe, effect-once component receipt."""
    input_digest, idempotency_key, receipt_id = receipt_identity(execution, input_value)
    completion = (completed_at or _now_utc()).astimezone(UTC)
    if completion < execution.started_at:
        completion = execution.started_at
    latency_ms = int((completion - execution.started_at).total_seconds() * 1000)
    return ComponentReceipt(
        receipt_id=receipt_id,
        organization_id=execution.organization_id,
        campaign_id=execution.campaign_id,
        run_id=execution.run_id,
        stage_id=execution.stage_id,
        component_id=execution.component_id,
        attempt=execution.attempt,
        idempotency_key=idempotency_key,
        status=status,
        input_digest=input_digest,
        output_digest=canonical_digest(output_value) if output_value is not None else "",
        failure_code=failure_code,
        started_at=execution.started_at,
        completed_at=completion,
        latency_ms=latency_ms,
        cost_usd=(model_invocation.cost_usd if model_invocation is not None else Decimal("0")),
        parent_receipt_ids=execution.parent_receipt_ids,
        model_invocation=model_invocation,
    )


def _success(
    *,
    execution: StageExecutionContext,
    input_value: Any,
    output: Any,
    completed_at: datetime | None = None,
    model_invocation: ModelInvocationMetadata | None = None,
) -> StageResult[Any]:
    return StageResult(
        receipt=build_component_receipt(
            execution=execution,
            input_value=input_value,
            output_value=output,
            status=ReceiptStatus.SUCCEEDED,
            completed_at=completed_at,
            model_invocation=model_invocation,
        ),
        output=output,
    )


def _failure(
    *,
    execution: StageExecutionContext,
    input_value: Any,
    failure_code: str,
    failure_reason: str,
    status: ReceiptStatus = ReceiptStatus.FAILED,
    completed_at: datetime | None = None,
    model_invocation: ModelInvocationMetadata | None = None,
) -> StageResult[Any]:
    return StageResult(
        receipt=build_component_receipt(
            execution=execution,
            input_value=input_value,
            output_value=None,
            status=status,
            failure_code=failure_code,
            completed_at=completed_at,
            model_invocation=model_invocation,
        ),
        output=None,
        failure_reason=failure_reason,
    )


def sanitize_evidence(
    *,
    execution: StageExecutionContext,
    request: EvidenceSanitizationRequest,
    completed_at: datetime | None = None,
) -> StageResult[AgentEvidenceContext]:
    """Sanitize raw evidence and verify every cited quote resolves to exact character offsets.

    Fails closed with ``content_integrity_failed`` when any requested quote
    vanishes after active-tag stripping and Unicode/whitespace normalization.
    """
    if execution.component_id != "content_sanitize":
        raise SpineContractError("sanitize_evidence requires content_sanitize execution")
    if execution.organization_id != request.document.organization_id:
        raise SpineContractError("sanitization execution cannot cross organizations")
    limits = ContentSanitizerLimits(
        max_input_bytes=request.max_bytes,
        max_output_chars=DEFAULT_CONTENT_LIMITS.max_output_chars,
        max_depth=DEFAULT_CONTENT_LIMITS.max_depth,
        max_nodes=DEFAULT_CONTENT_LIMITS.max_nodes,
        max_json_key_chars=DEFAULT_CONTENT_LIMITS.max_json_key_chars,
    )
    try:
        sanitized = sanitize_content(
            content=request.retrieved.content,
            content_type=request.retrieved.media_type,
            expected_content_hash=request.document.content_hash,
            limits=limits,
        )
    except ContentSanitizationError as exc:
        return _failure(
            execution=execution,
            input_value=request,
            failure_code=exc.code.value,
            failure_reason=exc.reason,
            completed_at=completed_at,
        )

    spans: list[AgentEvidenceSpan] = []
    for requested in request.requested_quotes:
        exact = sanitized.resolve_exact_spans(requested.quote)
        if not exact:
            return _failure(
                execution=execution,
                input_value=request,
                failure_code="content_integrity_failed",
                failure_reason="requested_quote_missing_after_sanitization",
                completed_at=completed_at,
            )
        spans.append(
            AgentEvidenceSpan(
                source_locator=(
                    f"{request.document.source_locator}"
                    f"::normalized_text[{exact[0].start}:{exact[0].end}]"
                ),
                quote=requested.quote,
                quote_hash=exact[0].quote_hash,
            )
        )
    prompt_data = sanitized.as_untrusted_prompt_data()
    context = AgentEvidenceContext(
        evidence_id=request.document.evidence_id,
        organization_id=request.document.organization_id,
        subject_id=request.document.subject_id,
        document_hash=request.document.content_hash,
        sanitized_text=prompt_data,
        sanitized_text_hash=hashlib.sha256(prompt_data.encode("utf-8")).hexdigest(),
        spans=tuple(spans),
        removed_instruction_count=(
            len(sanitized.injection_markers) + sanitized.removed_active_content_nodes
        ),
    )
    return _success(
        execution=execution,
        input_value=request,
        output=context,
        completed_at=completed_at,
    )


def resolve_entity(
    *,
    execution: StageExecutionContext,
    request: EntityResolutionRequest,
    completed_at: datetime | None = None,
) -> StageResult[EntityResolution]:
    """Resolve one exact tenant subject or return a closed ambiguity/conflict failure code."""
    if execution.component_id != "entity_resolve":
        raise SpineContractError("resolve_entity requires entity_resolve execution")
    if execution.organization_id != request.organization_id:
        raise SpineContractError("entity execution cannot cross organizations")
    matching_type = tuple(
        c for c in request.candidates if c.subject_type == request.expected_subject_type
    )
    if not matching_type:
        return _failure(
            execution=execution,
            input_value=request,
            failure_code="wrong_subject_type",
            failure_reason="no_candidate_matches_expected_subject_type",
            completed_at=completed_at,
        )
    non_aggregators = tuple(c for c in matching_type if not c.is_aggregator)
    if not non_aggregators:
        return _failure(
            execution=execution,
            input_value=request,
            failure_code="aggregator_only",
            failure_reason="only_aggregator_candidates_available",
            completed_at=completed_at,
        )
    exact = tuple(c for c in non_aggregators if c.subject_id == request.expected_subject_id)
    if len(exact) > 1:
        domains = {c.domain for c in exact if c.domain}
        code = "identity_conflict" if len(domains) > 1 else "entity_ambiguous"
        return _failure(
            execution=execution,
            input_value=request,
            failure_code=code,
            failure_reason="multiple_exact_subject_candidates",
            completed_at=completed_at,
        )
    if not exact:
        return _failure(
            execution=execution,
            input_value=request,
            failure_code="entity_ambiguous",
            failure_reason="no_exact_subject_candidate",
            completed_at=completed_at,
        )
    output = EntityResolution(
        organization_id=request.organization_id,
        expected_subject_type=request.expected_subject_type,
        expected_subject_id=request.expected_subject_id,
        disposition=EntityResolutionDisposition.RESOLVED,
        resolved_candidate=exact[0],
    )
    return _success(
        execution=execution,
        input_value=request,
        output=output,
        completed_at=completed_at,
    )


def validate_candidate_claims(
    *,
    execution: StageExecutionContext,
    request: EvidenceValidationRequest,
    validated_at: datetime,
    completed_at: datetime | None = None,
) -> StageResult[EvidenceValidationBundle]:
    """Verify every citation against trusted document and sanitized offset-span lineage."""
    if execution.component_id != "evidence_validate":
        raise SpineContractError("validate_candidate_claims requires evidence_validate execution")
    if execution.organization_id != request.claim_set.organization_id:
        raise SpineContractError("validation execution cannot cross organizations")
    _, _, validation_receipt_id = receipt_identity(execution, request)
    documents = {doc.evidence_id: doc for doc in request.documents}
    contexts = {ctx.evidence_id: ctx for ctx in request.evidence_contexts}
    results: list[EvidenceValidationResult] = []
    for claim in request.claim_set.claims:
        span_results: list[EvidenceSpanValidation] = []
        aggregate_codes: list[str] = []
        for span in claim.evidence:
            document = documents.get(span.evidence_id)
            context = contexts.get(span.evidence_id)
            codes: list[str] = []
            if document is None or context is None:
                codes.append("quote_missing")
            else:
                if (
                    document.organization_id != claim.organization_id
                    or context.organization_id != claim.organization_id
                    or document.subject_id != claim.subject_id
                    or context.subject_id != claim.subject_id
                ):
                    codes.append("subject_evidence_mismatch")
                if (
                    document.content_hash != span.document_hash
                    or context.document_hash != span.document_hash
                ):
                    codes.append("document_hash_mismatch")
                locator_matches = tuple(
                    trusted
                    for trusted in context.spans
                    if trusted.source_locator == span.source_locator
                )
                if not locator_matches:
                    codes.append("source_locator_invalid")
                elif not any(trusted.quote_hash == span.quote_hash for trusted in locator_matches):
                    codes.append("quote_missing")
            unique_codes = tuple(dict.fromkeys(codes))
            aggregate_codes.extend(unique_codes)
            span_results.append(
                EvidenceSpanValidation(
                    evidence_id=span.evidence_id,
                    source_locator=span.source_locator,
                    quote_hash=span.quote_hash,
                    disposition=(
                        ValidationDisposition.INVALID
                        if unique_codes
                        else ValidationDisposition.VALID
                    ),
                    failure_codes=unique_codes,
                )
            )
        failure_codes = tuple(dict.fromkeys(aggregate_codes))
        disposition = (
            ValidationDisposition.INVALID if failure_codes else ValidationDisposition.VALID
        )
        results.append(
            EvidenceValidationResult(
                validation_id=_deterministic_uuid(
                    "evidence_validation",
                    {
                        "receipt_id": validation_receipt_id,
                        "claim_id": claim.claim_id,
                        "spans": span_results,
                    },
                ),
                organization_id=claim.organization_id,
                claim_id=claim.claim_id,
                disposition=disposition,
                checked_evidence_ids=tuple(
                    dict.fromkeys(span.evidence_id for span in claim.evidence)
                ),
                failure_codes=failure_codes,
                validation_receipt_id=validation_receipt_id,
                validated_at=validated_at,
                span_results=tuple(span_results),
            )
        )
    output = EvidenceValidationBundle(
        organization_id=request.claim_set.organization_id,
        results=tuple(results),
    )
    return _success(
        execution=execution,
        input_value=request,
        output=output,
        completed_at=completed_at,
    )


def requires_complex_escalation(*, request: ClaimAdjudicationRequest) -> bool:
    """Server-policy escalation check; models cannot self-route around high risk or conflicts."""
    return bool(request.conflicting_claims) or (
        request.claim.risk_tier in request.policy.escalate_risk_tiers
    )


def adjudicate_claim(
    *,
    execution: StageExecutionContext,
    request: ClaimAdjudicationRequest,
    adjudicated_at: datetime,
    model_invocation: ModelInvocationMetadata | None = None,
    completed_at: datetime | None = None,
) -> StageResult[ClaimAdjudication]:
    """Apply deterministic acceptance policy with server-enforced complex escalation."""
    if execution.component_id != "claim_adjudicate":
        raise SpineContractError("adjudicate_claim requires claim_adjudicate execution")
    if execution.organization_id != request.claim.organization_id:
        raise SpineContractError("adjudication execution cannot cross organizations")
    escalation_required = requires_complex_escalation(request=request)
    if escalation_required and (
        model_invocation is None or model_invocation.task_class != "complex"
    ):
        return _failure(
            execution=execution,
            input_value=request,
            failure_code="needs_human_review",
            failure_reason="complex_policy_escalation_required",
            status=ReceiptStatus.BLOCKED,
            completed_at=completed_at,
            model_invocation=model_invocation,
        )

    reasons: list[str] = []
    if request.validation.disposition is not ValidationDisposition.VALID:
        reasons.append("semantic_context_mismatch")
    if any(not doc.is_current(as_of=adjudicated_at) for doc in request.documents):
        reasons.append("freshness_failed")
    if (
        request.claim.field_contract_id != request.field_contract.contract_id
        or request.claim.field_contract_version != request.field_contract.version
        or request.claim.value_type != request.field_contract.value_type
        or request.field_contract.value_type != request.policy.accepted_value_type
    ):
        reasons.append("semantic_context_mismatch")
    if (
        request.claim.unit != request.field_contract.unit
        or request.field_contract.unit != request.policy.accepted_unit
    ):
        reasons.append("unit_mismatch")
    if (
        request.policy.semantic_context
        and request.field_contract.semantic_context != request.policy.semantic_context
    ):
        reasons.append("semantic_context_mismatch")
    if request.policy.max_age_seconds:
        cutoff: datetime | None = adjudicated_at.astimezone(UTC) - timedelta(
            seconds=request.policy.max_age_seconds
        )
        cited_ids = {span.evidence_id for span in request.claim.evidence}
        if any(
            doc.evidence_id in cited_ids and doc.observed_at < cutoff  # type: ignore[operator]
            for doc in request.documents
        ):
            reasons.append("freshness_failed")
    else:
        cutoff = None
    if request.policy.require_conflict_free and any(
        conflict.value != request.claim.value or conflict.unit != request.claim.unit
        for conflict in request.conflicting_claims
    ):
        reasons.append("source_conflict")
    reasons = list(dict.fromkeys(reasons))
    accepted = not reasons
    disposition = (
        AdjudicationDisposition.ACCEPTED
        if accepted
        else (
            AdjudicationDisposition.REVIEW_REQUIRED
            if "source_conflict" in reasons or "needs_human_review" in reasons
            else AdjudicationDisposition.REJECTED
        )
    )
    _, _, adjudication_receipt_id = receipt_identity(execution, request)
    output = ClaimAdjudication(
        adjudication_id=_deterministic_uuid(
            "claim_adjudication",
            {
                "receipt_id": adjudication_receipt_id,
                "claim_id": request.claim.claim_id,
                "policy_id": request.policy.policy_id,
                "policy_version": request.policy.version,
            },
        ),
        organization_id=request.claim.organization_id,
        claim_id=request.claim.claim_id,
        validation_id=request.validation.validation_id,
        validation_passed=(request.validation.disposition is ValidationDisposition.VALID),
        disposition=disposition,
        reason_codes=tuple(reasons),
        adjudication_receipt_id=adjudication_receipt_id,
        adjudicated_at=adjudicated_at,
        policy_id=request.policy.policy_id,
        policy_version=request.policy.version,
        conflict_claim_ids=tuple(c.claim_id for c in request.conflicting_claims),
        freshness_cutoff=cutoff,
        escalated=escalation_required,
        model_invocation=model_invocation,
    )
    return _success(
        execution=execution,
        input_value=request,
        output=output,
        completed_at=completed_at,
        model_invocation=model_invocation,
    )


def compile_fact_sheet(
    *,
    execution: StageExecutionContext,
    request: FactCompilationRequest,
    completed_at: datetime | None = None,
) -> StageResult[FactSheet]:
    """Compile only fully linked, accepted, retention-safe fact revisions."""
    if execution.component_id != "fact_compile":
        raise SpineContractError("compile_fact_sheet requires fact_compile execution")
    if execution.organization_id != request.organization_id:
        raise SpineContractError("fact compilation execution cannot cross organizations")
    facts: list[AcceptedFactRevision] = []
    for item in request.items:
        claim = item.claim
        validation = item.validation
        adjudication = item.adjudication
        if (
            validation.organization_id != claim.organization_id
            or validation.claim_id != claim.claim_id
            or adjudication.organization_id != claim.organization_id
            or adjudication.claim_id != claim.claim_id
            or adjudication.validation_id != validation.validation_id
            or validation.disposition is not ValidationDisposition.VALID
            or adjudication.disposition is not AdjudicationDisposition.ACCEPTED
        ):
            return _failure(
                execution=execution,
                input_value=request,
                failure_code="claim_not_accepted",
                failure_reason="claim_acceptance_chain_is_incomplete",
                completed_at=completed_at,
            )
        cited_span_keys = {
            (span.evidence_id, span.source_locator, span.quote_hash) for span in claim.evidence
        }
        validated_span_keys = {
            (r.evidence_id, r.source_locator, r.quote_hash) for r in validation.span_results
        }
        if (
            not validation.span_results
            or validated_span_keys != cited_span_keys
            or any(
                r.disposition is not ValidationDisposition.VALID for r in validation.span_results
            )
        ):
            return _failure(
                execution=execution,
                input_value=request,
                failure_code="claim_not_accepted",
                failure_reason="validation_does_not_exactly_cover_claim_spans",
                completed_at=completed_at,
            )
        cited_ids = {span.evidence_id for span in claim.evidence}
        documents = {doc.evidence_id: doc for doc in item.documents}
        if set(documents) != cited_ids:
            return _failure(
                execution=execution,
                input_value=request,
                failure_code="claim_not_accepted",
                failure_reason="compiled_evidence_set_does_not_match_claim",
                completed_at=completed_at,
            )
        if set(validation.checked_evidence_ids) != cited_ids:
            return _failure(
                execution=execution,
                input_value=request,
                failure_code="claim_not_accepted",
                failure_reason="validation_does_not_cover_all_evidence",
                completed_at=completed_at,
            )
        if any(
            documents[span.evidence_id].content_hash != span.document_hash
            for span in claim.evidence
        ):
            return _failure(
                execution=execution,
                input_value=request,
                failure_code="claim_not_accepted",
                failure_reason="compiled_document_hash_does_not_match_claim",
                completed_at=completed_at,
            )
        if any(
            doc.organization_id != claim.organization_id or doc.subject_id != claim.subject_id
            for doc in documents.values()
        ):
            return _failure(
                execution=execution,
                input_value=request,
                failure_code="claim_not_accepted",
                failure_reason="compiled_evidence_crosses_subject_boundary",
                completed_at=completed_at,
            )
        if any(not doc.is_current(as_of=request.compiled_at) for doc in documents.values()):
            return _failure(
                execution=execution,
                input_value=request,
                failure_code="claim_not_accepted",
                failure_reason="compiled_evidence_is_not_current",
                completed_at=completed_at,
            )
        evidence_valid_from = max(doc.observed_at for doc in documents.values())
        evidence_valid_until = min(doc.valid_until for doc in documents.values())
        if item.valid_from < evidence_valid_from or item.valid_until > evidence_valid_until:
            return _failure(
                execution=execution,
                input_value=request,
                failure_code="retention_policy_blocked",
                failure_reason="fact_validity_exceeds_evidence_validity",
                completed_at=completed_at,
            )
        if item.retention_until < item.valid_until or any(
            doc.retention_until < item.valid_until for doc in documents.values()
        ):
            return _failure(
                execution=execution,
                input_value=request,
                failure_code="retention_policy_blocked",
                failure_reason="evidence_retention_does_not_cover_fact_validity",
                completed_at=completed_at,
            )
        facts.append(
            AcceptedFactRevision(
                fact_revision_id=item.fact_revision_id,
                organization_id=claim.organization_id,
                subject_type=claim.subject_type,
                subject_id=claim.subject_id,
                field_key=claim.field_key,
                value=claim.value,
                revision=item.revision,
                claim_id=claim.claim_id,
                validation_id=validation.validation_id,
                adjudication_id=adjudication.adjudication_id,
                source_receipt_ids=tuple(
                    sorted({doc.source_receipt_id for doc in documents.values()})
                ),
                evidence_ids=tuple(sorted(cited_ids)),
                valid_from=item.valid_from,
                valid_until=item.valid_until,
                retention_until=item.retention_until,
                pii_class=claim.pii_class,
                supersedes_revision_id=item.supersedes_revision_id,
                value_type=claim.value_type,
                unit=claim.unit,
                field_contract_id=claim.field_contract_id,
                field_contract_version=claim.field_contract_version,
                policy_id=adjudication.policy_id,
                policy_version=adjudication.policy_version,
            )
        )
    if len({fact.field_key for fact in facts}) != len(facts):
        return _failure(
            execution=execution,
            input_value=request,
            failure_code="fact_version_conflict",
            failure_reason="multiple_fact_revisions_claim_same_field",
            completed_at=completed_at,
        )
    output = FactSheet(
        organization_id=request.organization_id,
        subject_type=request.subject_type,
        subject_id=request.subject_id,
        facts=tuple(facts),
        compiled_at=request.compiled_at,
    )
    return _success(
        execution=execution,
        input_value=request,
        output=output,
        completed_at=completed_at,
    )


def guard_gap_action(
    *,
    execution: StageExecutionContext,
    request: GapControlRequest,
    completed_at: datetime | None = None,
) -> StageResult[GapActionOrStop]:
    """Enforce monotonic budget, tool authority, loop, and progress guards."""
    if execution.component_id != "gap_plan":
        raise SpineContractError("guard_gap_action requires gap_plan execution")
    if execution.organization_id != request.unresolved.organization_id:
        raise SpineContractError("gap execution cannot cross organizations")
    now = request.now or _now_utc()
    if request.previous_budget is not None and not request.budget.is_monotonic_successor_of(
        request.previous_budget
    ):
        raise SpineContractError("research budget cannot increase between iterations")
    if (
        request.budget.remaining_calls < 1
        or request.budget.remaining_tokens < 1
        or request.budget.remaining_cost_usd <= 0
        or request.budget.iteration >= request.budget.max_iterations
        or now >= request.budget.deadline
    ):
        return _failure(
            execution=execution,
            input_value=request,
            failure_code="budget_exhausted",
            failure_reason="research_budget_exhausted",
            status=ReceiptStatus.BLOCKED,
            completed_at=completed_at,
        )
    if request.previous_unresolved is not None and (
        request.previous_unresolved.evidence_set_digest == request.unresolved.evidence_set_digest
        and request.previous_unresolved.accepted_fact_count
        == request.unresolved.accepted_fact_count
    ):
        return _failure(
            execution=execution,
            input_value=request,
            failure_code="no_progress",
            failure_reason="evidence_and_fact_state_unchanged",
            status=ReceiptStatus.ABSTAINED,
            completed_at=completed_at,
        )
    if request.proposed.decision is GapDecision.ACTION:
        if request.proposed.tool_key not in request.allowed_tools.tool_keys:
            return _failure(
                execution=execution,
                input_value=request,
                failure_code="gap_unresolvable",
                failure_reason="proposed_tool_is_not_authorized",
                status=ReceiptStatus.BLOCKED,
                completed_at=completed_at,
            )
        if request.proposed.action_digest in request.prior_action_digests:
            return _failure(
                execution=execution,
                input_value=request,
                failure_code="tool_loop_detected",
                failure_reason="proposed_action_was_already_attempted",
                status=ReceiptStatus.ABSTAINED,
                completed_at=completed_at,
            )
    return _success(
        execution=execution,
        input_value=request,
        output=request.proposed,
        completed_at=completed_at,
    )


__all__ = [
    "adjudicate_claim",
    "build_component_receipt",
    "compile_fact_sheet",
    "fail_model_operation",
    "finalize_model_operation",
    "guard_gap_action",
    "receipt_identity",
    "requires_complex_escalation",
    "reserve_model_operation",
    "resolve_entity",
    "sanitize_evidence",
    "validate_candidate_claims",
]
