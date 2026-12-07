"""Provider-neutral domain contracts, evidence lineage, and deterministic UUIDv5 receipts."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, is_dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from enum import Enum
from typing import Any
from uuid import UUID, uuid5

from .types import (
    COMPONENT_FAILURE_CODES,
    AdjudicationDisposition,
    CurrentFactConflictError,
    FieldDelivery,
    PiiClass,
    ReceiptStatus,
    RiskTier,
    SpineContractError,
    ValidationDisposition,
)

SCHEMA_VERSION = "v1"
RECEIPT_NAMESPACE = UUID("9626ac86-8f1e-5f68-97d7-f6a5c70641ef")

EVIDENCE_VALIDITY_WINDOW = timedelta(days=30)
EVIDENCE_RETENTION_WINDOW = timedelta(days=365)
FIELD_FRESHNESS_DAYS_DEFAULT = EVIDENCE_VALIDITY_WINDOW.days
FIELD_FRESHNESS_DAYS_CEILING = EVIDENCE_VALIDITY_WINDOW.days
FIELD_FRESHNESS_DAYS_NEVER = 0

POLICY_FIELD_KIND = "policy"
DELIVERY_READY = "ready"
DELIVERY_REVIEW = "review"

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_KEY_RE = re.compile(r"^[a-z][a-z0-9_]{1,119}$")


def _text(value: str, label: str) -> str:
    normalized = str(value or "").strip()
    if not normalized:
        raise SpineContractError(f"{label} is required")
    return normalized


def _key(value: str, label: str) -> str:
    normalized = _text(value, label).lower()
    if not _KEY_RE.fullmatch(normalized):
        raise SpineContractError(f"{label} must be a stable snake_case key")
    return normalized


def _uuid(value: str, label: str) -> str:
    normalized = _text(value, label)
    try:
        return str(UUID(normalized))
    except (ValueError, AttributeError) as exc:
        raise SpineContractError(f"{label} must be a UUID") from exc


def _timestamp(value: datetime, label: str) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None:
        raise SpineContractError(f"{label} must be timezone-aware")
    return value.astimezone(UTC)


def _sha256(value: str, label: str) -> str:
    normalized = _text(value, label).lower()
    if not _SHA256_RE.fullmatch(normalized):
        raise SpineContractError(f"{label} must be a lowercase SHA-256 digest")
    return normalized


def _unique(values: Sequence[str], label: str) -> tuple[str, ...]:
    normalized = tuple(_text(value, label) for value in values)
    if not normalized or len(normalized) != len(set(normalized)):
        raise SpineContractError(f"{label} values must be non-empty and unique")
    return normalized


def _json_value(value: Any, label: str) -> Any:
    try:
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise SpineContractError(f"{label} must be canonical JSON") from exc
    return value


def _canonical_value(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return _canonical_value(asdict(value))
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, datetime):
        return _timestamp(value, "timestamp").isoformat().replace("+00:00", "Z")
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, bytes):
        return {
            "byte_length": len(value),
            "sha256": hashlib.sha256(value).hexdigest(),
        }
    if isinstance(value, Mapping):
        return {str(key): _canonical_value(item) for key, item in sorted(value.items())}
    if isinstance(value, (tuple, list)):
        return [_canonical_value(item) for item in value]
    return value


def canonical_digest(value: Any) -> str:
    """Return a deterministic SHA-256 digest for any contract-compatible value."""
    payload = json.dumps(
        _canonical_value(value),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def stable_idempotency_key(scope: str, *values: Any) -> str:
    """Build a stable namespaced key from canonical inputs."""
    return f"{_key(scope, 'idempotency scope')}:{canonical_digest(values)}"


def source_anchored_evidence_window(
    *,
    source_observed_at: datetime | None,
    acquired_at: datetime,
    valid_for: timedelta = EVIDENCE_VALIDITY_WINDOW,
    retain_for: timedelta = EVIDENCE_RETENTION_WINDOW,
) -> tuple[datetime, datetime, datetime, datetime]:
    """Anchor an evidence validity window to source observation time, never ingest time.

    Returns ``(observed_at, retrieved_at, valid_until, retention_until)``.
    """
    acquired = _timestamp(acquired_at, "acquired at")
    if source_observed_at is None:
        observed = acquired
    else:
        observed = _timestamp(source_observed_at, "source observed at")
        if observed > acquired:
            raise SpineContractError("source_observed_at cannot be after acquisition")
    if valid_for <= timedelta(0):
        raise SpineContractError("valid_for must be positive")
    if retain_for < valid_for:
        raise SpineContractError("retain_for cannot be shorter than valid_for")
    valid_until = observed + valid_for
    retention_until = max(acquired, observed + retain_for)
    return observed, acquired, valid_until, retention_until


def validate_field_freshness_days(value: Any, *, field_key: str = "") -> int:
    """Validate a field reuse window in whole days, refusing windows above the evidence ceiling."""
    if isinstance(value, bool):
        raise SpineContractError(
            f"freshness_days must be a whole number of days for field {field_key or '?'}"
        )
    try:
        days = int(value)
    except (TypeError, ValueError) as exc:
        raise SpineContractError(
            f"freshness_days must be a whole number of days for field {field_key or '?'}"
        ) from exc
    if days < FIELD_FRESHNESS_DAYS_NEVER:
        raise SpineContractError(
            f"freshness_days {days} for field {field_key or '?'} is negative"
        )
    if days > FIELD_FRESHNESS_DAYS_CEILING:
        raise SpineContractError(
            f"freshness_days {days} for field {field_key or '?'} exceeds the "
            f"{FIELD_FRESHNESS_DAYS_CEILING}-day evidence window"
        )
    return days


def field_freshness_window(freshness_days: Any, *, field_key: str = "") -> timedelta:
    return timedelta(days=validate_field_freshness_days(freshness_days, field_key=field_key))


@dataclass(frozen=True)
class FieldDeliveryDecision:
    """One field's delivery verdict and reason."""

    field_key: str
    delivery: FieldDelivery
    state: str
    reason: str
    as_of: datetime
    freshness_days: int
    observed_at: datetime | None = None
    cached_value_used: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "field_key", _key(self.field_key, "field key"))
        object.__setattr__(self, "delivery", FieldDelivery(self.delivery))
        if self.state not in (DELIVERY_READY, DELIVERY_REVIEW):
            raise SpineContractError("delivery state must be ready or review")
        object.__setattr__(self, "reason", _text(self.reason, "delivery reason"))
        object.__setattr__(self, "as_of", _timestamp(self.as_of, "as of"))
        object.__setattr__(
            self,
            "freshness_days",
            validate_field_freshness_days(self.freshness_days, field_key=self.field_key),
        )
        if self.observed_at is not None:
            object.__setattr__(self, "observed_at", _timestamp(self.observed_at, "observed at"))
        if self.delivery is not FieldDelivery.REUSE and self.cached_value_used:
            raise SpineContractError("a value that is not reused cannot be cached")

    @property
    def ready(self) -> bool:
        return self.state == DELIVERY_READY

    @property
    def requires_source(self) -> bool:
        return self.delivery is not FieldDelivery.REUSE


def delivery_field_decision(
    *,
    field_key: str,
    kind: str = "fact",
    freshness_days: Any = FIELD_FRESHNESS_DAYS_DEFAULT,
    observed_at: datetime | None,
    as_of: datetime,
    source_reachable: bool = True,
) -> FieldDeliveryDecision:
    """Decide whether one field can be reused from cache, must be reverified, or rechecked."""
    freshness = validate_field_freshness_days(freshness_days, field_key=field_key)
    current = _timestamp(as_of, "as of")
    observed = None if observed_at is None else _timestamp(observed_at, "observed at")
    reachable = bool(source_reachable)

    def decide(delivery: FieldDelivery, reason: str) -> FieldDeliveryDecision:
        if delivery is FieldDelivery.REUSE:
            state = DELIVERY_READY
        else:
            state = DELIVERY_READY if reachable else DELIVERY_REVIEW
        return FieldDeliveryDecision(
            field_key=field_key,
            delivery=delivery,
            state=state,
            reason=reason,
            as_of=current,
            freshness_days=freshness,
            observed_at=observed,
            cached_value_used=delivery is FieldDelivery.REUSE,
        )

    if str(kind or "").strip().lower() == POLICY_FIELD_KIND:
        return decide(
            FieldDelivery.RECHECK_POLICY,
            "policy_field_rechecked" if reachable else "policy_source_unreachable",
        )
    if freshness == FIELD_FRESHNESS_DAYS_NEVER:
        return decide(FieldDelivery.REVERIFY, "freshness_never_reuse")
    if observed is None:
        return decide(FieldDelivery.REVERIFY, "observation_unestablished")
    if observed > current:
        return decide(FieldDelivery.REVERIFY, "observation_after_delivery")
    if current < observed + timedelta(days=freshness):
        return decide(FieldDelivery.REUSE, "within_freshness_window")
    return decide(FieldDelivery.REVERIFY, "freshness_window_expired")


def component_idempotency_key(
    *,
    organization_id: str,
    campaign_id: str,
    run_id: str,
    stage_id: str,
    component_id: str,
    attempt: int,
    input_digest: str,
    schema_version: str = SCHEMA_VERSION,
) -> str:
    """Bind one component attempt to every effect-once identity field."""
    component = _key(component_id, "component id")
    if component not in COMPONENT_FAILURE_CODES:
        raise SpineContractError("idempotency component is not registered in failure taxonomy")
    if isinstance(attempt, bool) or not isinstance(attempt, int) or attempt < 1:
        raise SpineContractError("idempotency attempt must be a positive integer")
    if schema_version != SCHEMA_VERSION:
        raise SpineContractError("unsupported idempotency schema version")
    return stable_idempotency_key(
        "truth_spine_component",
        {
            "schema_version": schema_version,
            "organization_id": _uuid(organization_id, "organization id"),
            "campaign_id": _uuid(campaign_id, "campaign id"),
            "run_id": _uuid(run_id, "run id"),
            "stage_id": _uuid(stage_id, "stage id"),
            "component_id": component,
            "attempt": attempt,
            "input_digest": _sha256(input_digest, "input digest"),
        },
    )


def deterministic_receipt_id(idempotency_key: str) -> str:
    """Derive a deterministic UUIDv5 receipt identifier from an idempotency key."""
    return str(uuid5(RECEIPT_NAMESPACE, _text(idempotency_key, "idempotency key")))


@dataclass(frozen=True)
class ModelInvocationMetadata:
    """Provider-neutral accounting metadata for one model-backed episode."""

    trace_id: str
    provider: str
    adapter_family: str
    endpoint_class: str
    model: str
    task_class: str
    pricing_authority: str
    pricing_version: str
    prompt_digest: str
    response_digest: str
    input_tokens: int
    cached_input_tokens: int
    output_tokens: int
    reasoning_tokens: int
    tool_call_count: int
    provider_request_count: int
    provider_operation_refs: tuple[str, ...]
    latency_ms: int
    cost_usd: Decimal
    outcome: str
    reconciliation_state: str
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(self, "trace_id", _text(self.trace_id, "model trace id"))
        object.__setattr__(self, "provider", _key(self.provider, "model provider"))
        adapter_family = _key(self.adapter_family, "model adapter family")
        if adapter_family not in {
            "openai_responses",
            "anthropic_messages",
            "openai_compatible",
        }:
            raise SpineContractError("model adapter family is unsupported")
        object.__setattr__(self, "adapter_family", adapter_family)
        endpoint_class = _key(self.endpoint_class, "model endpoint class")
        if endpoint_class not in {
            "official_openai",
            "official_anthropic",
            "openai_compatible",
        }:
            raise SpineContractError("model endpoint class is unsupported")
        object.__setattr__(self, "endpoint_class", endpoint_class)
        object.__setattr__(self, "model", _text(self.model, "model"))
        task_class = _key(self.task_class, "task class")
        if task_class not in {"simple", "complex"}:
            raise SpineContractError("model task class must be simple or complex")
        object.__setattr__(self, "task_class", task_class)
        object.__setattr__(
            self, "pricing_authority", _key(self.pricing_authority, "model pricing authority")
        )
        object.__setattr__(
            self, "pricing_version", _text(self.pricing_version, "model pricing version")
        )
        object.__setattr__(self, "prompt_digest", _sha256(self.prompt_digest, "prompt digest"))
        object.__setattr__(
            self, "response_digest", _sha256(self.response_digest, "response digest")
        )
        for field_name in (
            "input_tokens",
            "cached_input_tokens",
            "output_tokens",
            "reasoning_tokens",
            "tool_call_count",
            "provider_request_count",
            "latency_ms",
        ):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise SpineContractError(f"{field_name} must be a non-negative integer")
        if self.cached_input_tokens > self.input_tokens:
            raise SpineContractError("cached input tokens cannot exceed total input tokens")
        if self.reasoning_tokens > self.output_tokens:
            raise SpineContractError("reasoning tokens cannot exceed total output tokens")
        operation_refs = tuple(self.provider_operation_refs)
        if len(operation_refs) != len(set(operation_refs)):
            raise SpineContractError("model provider operation references must be unique")
        for operation_ref in operation_refs:
            normalized_ref = _text(operation_ref, "model provider operation reference")
            if not normalized_ref.startswith("sha256:"):
                raise SpineContractError(
                    "model provider operation references must be opaque one-way values"
                )
            _sha256(normalized_ref.split(":", 1)[1], "model provider operation reference digest")
        object.__setattr__(self, "provider_operation_refs", operation_refs)
        cost = Decimal(str(self.cost_usd))
        if not cost.is_finite() or cost < 0:
            raise SpineContractError(
                "model invocation cost_usd must be a non-negative finite decimal"
            )
        object.__setattr__(self, "cost_usd", cost)
        outcome = _key(self.outcome, "model invocation outcome")
        if outcome not in {"completed", "failed", "ambiguous"}:
            raise SpineContractError(
                "model invocation outcome must be completed, failed, or ambiguous"
            )
        object.__setattr__(self, "outcome", outcome)
        reconciliation_state = _key(self.reconciliation_state, "model reconciliation state")
        if reconciliation_state not in {"pending", "reconciled", "failed"}:
            raise SpineContractError(
                "model reconciliation state must be pending, reconciled, or failed"
            )
        object.__setattr__(self, "reconciliation_state", reconciliation_state)
        if self.schema_version != SCHEMA_VERSION:
            raise SpineContractError("unsupported ModelInvocationMetadata schema version")


@dataclass(frozen=True)
class ModelOperationProgress:
    """Content-safe progress snapshot for one provider-neutral model episode."""

    trace_ref: str
    provider: str
    adapter_family: str
    endpoint_class: str
    model: str
    task_class: str
    provider_request_count: int
    provider_operation_refs: tuple[str, ...] = ()
    outcome: str = "started"

    def __post_init__(self) -> None:
        trace_ref = str(self.trace_ref or "").strip()
        if trace_ref:
            if not trace_ref.startswith("sha256:"):
                raise SpineContractError("model progress trace reference must be opaque")
            _sha256(trace_ref.split(":", 1)[1], "model progress trace reference digest")
        object.__setattr__(self, "trace_ref", trace_ref)
        object.__setattr__(self, "provider", _key(self.provider, "model provider"))
        adapter_family = _key(self.adapter_family, "model adapter family")
        if adapter_family not in {
            "openai_responses",
            "anthropic_messages",
            "openai_compatible",
        }:
            raise SpineContractError("model adapter family is unsupported")
        object.__setattr__(self, "adapter_family", adapter_family)
        endpoint_class = _key(self.endpoint_class, "model endpoint class")
        if endpoint_class not in {
            "official_openai",
            "official_anthropic",
            "openai_compatible",
        }:
            raise SpineContractError("model endpoint class is unsupported")
        object.__setattr__(self, "endpoint_class", endpoint_class)
        object.__setattr__(self, "model", _text(self.model, "model"))
        task_class = _key(self.task_class, "task class")
        if task_class not in {"simple", "complex"}:
            raise SpineContractError("model task class must be simple or complex")
        object.__setattr__(self, "task_class", task_class)
        if (
            isinstance(self.provider_request_count, bool)
            or not isinstance(self.provider_request_count, int)
            or self.provider_request_count < 0
        ):
            raise SpineContractError(
                "model provider request count must be a non-negative integer"
            )
        operation_refs = tuple(self.provider_operation_refs)
        if len(operation_refs) != len(set(operation_refs)):
            raise SpineContractError("model provider operation references must be unique")
        for operation_ref in operation_refs:
            normalized_ref = _text(operation_ref, "model provider operation reference")
            if not normalized_ref.startswith("sha256:"):
                raise SpineContractError(
                    "model provider operation references must be opaque one-way values"
                )
            _sha256(normalized_ref.split(":", 1)[1], "model provider operation reference digest")
        object.__setattr__(self, "provider_operation_refs", operation_refs)
        outcome = _key(self.outcome, "model operation progress outcome")
        if outcome not in {"started", "completed", "failed", "ambiguous"}:
            raise SpineContractError("model operation progress outcome is unsupported")
        object.__setattr__(self, "outcome", outcome)


@dataclass(frozen=True)
class EvidenceSpan:
    """A claim's immutable binding to a location and quote hash inside one document."""

    evidence_id: str
    document_hash: str
    source_locator: str
    quote_hash: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "evidence_id", _uuid(self.evidence_id, "evidence id"))
        object.__setattr__(self, "document_hash", _sha256(self.document_hash, "document hash"))
        object.__setattr__(self, "source_locator", _text(self.source_locator, "source locator"))
        object.__setattr__(self, "quote_hash", _sha256(self.quote_hash, "quote hash"))


@dataclass(frozen=True)
class ResolvedEvidenceSpan:
    """A locator and quote hash deterministically resolved in source content."""

    source_locator: str
    quote_hash: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "source_locator", _text(self.source_locator, "source locator"))
        object.__setattr__(self, "quote_hash", _sha256(self.quote_hash, "quote hash"))


@dataclass(frozen=True)
class EvidenceDocument:
    """Retrieved source evidence before semantic interpretation or acceptance."""

    evidence_id: str
    organization_id: str
    subject_id: str
    source_type: str
    source_locator: str
    content_hash: str
    source_receipt_id: str
    observed_at: datetime
    retrieved_at: datetime
    valid_until: datetime
    retention_until: datetime
    resolved_spans: tuple[ResolvedEvidenceSpan, ...] = ()
    pii_class: PiiClass = PiiClass.NONE
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(self, "evidence_id", _uuid(self.evidence_id, "evidence id"))
        object.__setattr__(self, "organization_id", _uuid(self.organization_id, "organization id"))
        object.__setattr__(self, "subject_id", _text(self.subject_id, "subject id"))
        object.__setattr__(self, "source_type", _key(self.source_type, "source type"))
        object.__setattr__(self, "source_locator", _text(self.source_locator, "source locator"))
        object.__setattr__(self, "content_hash", _sha256(self.content_hash, "content hash"))
        object.__setattr__(
            self, "source_receipt_id", _uuid(self.source_receipt_id, "source receipt id")
        )
        observed_at = _timestamp(self.observed_at, "observed at")
        retrieved_at = _timestamp(self.retrieved_at, "retrieved at")
        valid_until = _timestamp(self.valid_until, "valid until")
        retention_until = _timestamp(self.retention_until, "retention until")
        if observed_at > retrieved_at:
            raise SpineContractError("observed_at cannot be after retrieved_at")
        if valid_until <= observed_at:
            raise SpineContractError("valid_until must be after observed_at")
        if retention_until < valid_until:
            raise SpineContractError("evidence cannot expire from retention before validity")
        object.__setattr__(self, "observed_at", observed_at)
        object.__setattr__(self, "retrieved_at", retrieved_at)
        object.__setattr__(self, "valid_until", valid_until)
        object.__setattr__(self, "retention_until", retention_until)
        span_keys = tuple((span.source_locator, span.quote_hash) for span in self.resolved_spans)
        if len(span_keys) != len(set(span_keys)):
            raise SpineContractError("resolved evidence spans must be unique")
        object.__setattr__(self, "pii_class", PiiClass(self.pii_class))
        if self.schema_version != SCHEMA_VERSION:
            raise SpineContractError("unsupported EvidenceDocument schema version")

    def is_current(self, *, as_of: datetime) -> bool:
        current = _timestamp(as_of, "as of")
        return self.observed_at <= current < self.valid_until


@dataclass(frozen=True)
class CandidateClaim:
    """An extracted assertion that is not yet authoritative."""

    claim_id: str
    organization_id: str
    subject_type: str
    subject_id: str
    field_key: str
    value: Any
    evidence: tuple[EvidenceSpan, ...]
    extraction_receipt_id: str
    extracted_at: datetime
    risk_tier: RiskTier
    pii_class: PiiClass = PiiClass.NONE
    schema_version: str = SCHEMA_VERSION
    value_type: str = "json"
    unit: str = ""
    field_contract_id: str = ""
    field_contract_version: str = ""
    model_invocation: ModelInvocationMetadata | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "claim_id", _uuid(self.claim_id, "claim id"))
        object.__setattr__(self, "organization_id", _uuid(self.organization_id, "organization id"))
        object.__setattr__(self, "subject_type", _key(self.subject_type, "subject type"))
        object.__setattr__(self, "subject_id", _text(self.subject_id, "subject id"))
        object.__setattr__(self, "field_key", _key(self.field_key, "field key"))
        object.__setattr__(self, "value", _json_value(self.value, "claim value"))
        if not self.evidence:
            raise SpineContractError("candidate claims require evidence")
        evidence_ids = tuple(span.evidence_id for span in self.evidence)
        if len(evidence_ids) != len(set(evidence_ids)):
            raise SpineContractError("candidate evidence references must be unique")
        object.__setattr__(
            self,
            "extraction_receipt_id",
            _uuid(self.extraction_receipt_id, "extraction receipt id"),
        )
        object.__setattr__(self, "extracted_at", _timestamp(self.extracted_at, "extracted at"))
        object.__setattr__(self, "risk_tier", RiskTier(self.risk_tier))
        object.__setattr__(self, "pii_class", PiiClass(self.pii_class))
        object.__setattr__(self, "value_type", _key(self.value_type, "claim value type"))
        object.__setattr__(self, "unit", str(self.unit or "").strip().lower())
        if self.field_contract_id:
            object.__setattr__(
                self, "field_contract_id", _key(self.field_contract_id, "field contract id")
            )
        if self.field_contract_version:
            object.__setattr__(
                self,
                "field_contract_version",
                _key(self.field_contract_version, "field contract version"),
            )
        if bool(self.field_contract_id) != bool(self.field_contract_version):
            raise SpineContractError(
                "candidate claim field contract id and version must be supplied together"
            )
        if self.model_invocation is not None and not isinstance(
            self.model_invocation, ModelInvocationMetadata
        ):
            raise SpineContractError(
                "candidate claim model invocation must use ModelInvocationMetadata"
            )
        if self.model_invocation is not None and self.model_invocation.task_class != "simple":
            raise SpineContractError("candidate claim extraction must use the simple task class")
        if self.schema_version != SCHEMA_VERSION:
            raise SpineContractError("unsupported CandidateClaim schema version")


@dataclass(frozen=True)
class EvidenceSpanValidation:
    """Deterministic validation result for one exact cited evidence span."""

    evidence_id: str
    source_locator: str
    quote_hash: str
    disposition: ValidationDisposition
    failure_codes: tuple[str, ...] = ()
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(self, "evidence_id", _uuid(self.evidence_id, "evidence id"))
        object.__setattr__(self, "source_locator", _text(self.source_locator, "source locator"))
        object.__setattr__(self, "quote_hash", _sha256(self.quote_hash, "quote hash"))
        disposition = ValidationDisposition(self.disposition)
        object.__setattr__(self, "disposition", disposition)
        codes = tuple(_key(value, "span validation failure code") for value in self.failure_codes)
        allowed = COMPONENT_FAILURE_CODES["evidence_validate"]
        if any(code not in allowed for code in codes):
            raise SpineContractError("unknown span validation failure code")
        if disposition is ValidationDisposition.VALID and codes:
            raise SpineContractError("valid evidence spans cannot carry failure codes")
        if disposition is ValidationDisposition.INVALID and not codes:
            raise SpineContractError("invalid evidence spans require a failure code")
        object.__setattr__(self, "failure_codes", codes)
        if self.schema_version != SCHEMA_VERSION:
            raise SpineContractError("unsupported EvidenceSpanValidation schema version")


@dataclass(frozen=True)
class EvidenceValidationResult:
    """Deterministic proof that each cited span resolves to immutable evidence."""

    validation_id: str
    organization_id: str
    claim_id: str
    disposition: ValidationDisposition
    checked_evidence_ids: tuple[str, ...]
    failure_codes: tuple[str, ...]
    validation_receipt_id: str
    validated_at: datetime
    schema_version: str = SCHEMA_VERSION
    span_results: tuple[EvidenceSpanValidation, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "validation_id", _uuid(self.validation_id, "validation id"))
        object.__setattr__(self, "organization_id", _uuid(self.organization_id, "organization id"))
        object.__setattr__(self, "claim_id", _uuid(self.claim_id, "claim id"))
        disposition = ValidationDisposition(self.disposition)
        object.__setattr__(self, "disposition", disposition)
        object.__setattr__(
            self,
            "checked_evidence_ids",
            tuple(_uuid(value, "checked evidence id") for value in self.checked_evidence_ids),
        )
        if not self.checked_evidence_ids or len(self.checked_evidence_ids) != len(
            set(self.checked_evidence_ids)
        ):
            raise SpineContractError("checked evidence ids must be non-empty and unique")
        codes = tuple(_key(value, "validation failure code") for value in self.failure_codes)
        allowed = COMPONENT_FAILURE_CODES["evidence_validate"]
        if any(code not in allowed for code in codes):
            raise SpineContractError("unknown evidence validation failure code")
        if disposition is ValidationDisposition.VALID and codes:
            raise SpineContractError("valid evidence cannot carry failure codes")
        if disposition is ValidationDisposition.INVALID and not codes:
            raise SpineContractError("invalid evidence requires a stable failure code")
        object.__setattr__(self, "failure_codes", codes)
        object.__setattr__(
            self,
            "validation_receipt_id",
            _uuid(self.validation_receipt_id, "validation receipt id"),
        )
        object.__setattr__(self, "validated_at", _timestamp(self.validated_at, "validated at"))
        if self.span_results:
            span_keys = tuple(
                (item.evidence_id, item.source_locator, item.quote_hash)
                for item in self.span_results
            )
            if len(span_keys) != len(set(span_keys)):
                raise SpineContractError("span validation results must be unique")
            if {item.evidence_id for item in self.span_results} != set(self.checked_evidence_ids):
                raise SpineContractError(
                    "span validation results must cover every checked evidence id"
                )
            span_is_valid = all(
                item.disposition is ValidationDisposition.VALID for item in self.span_results
            )
            if span_is_valid != (disposition is ValidationDisposition.VALID):
                raise SpineContractError(
                    "aggregate validation disposition must match its span results"
                )
        if self.schema_version != SCHEMA_VERSION:
            raise SpineContractError("unsupported EvidenceValidationResult schema version")


@dataclass(frozen=True)
class ClaimAdjudication:
    """Policy and semantic decision over one validated candidate claim."""

    adjudication_id: str
    organization_id: str
    claim_id: str
    validation_id: str
    validation_passed: bool
    disposition: AdjudicationDisposition
    reason_codes: tuple[str, ...]
    adjudication_receipt_id: str
    adjudicated_at: datetime
    schema_version: str = SCHEMA_VERSION
    policy_id: str = ""
    policy_version: str = ""
    conflict_claim_ids: tuple[str, ...] = ()
    freshness_cutoff: datetime | None = None
    escalated: bool = False
    model_invocation: ModelInvocationMetadata | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "adjudication_id", _uuid(self.adjudication_id, "adjudication id"))
        object.__setattr__(self, "organization_id", _uuid(self.organization_id, "organization id"))
        object.__setattr__(self, "claim_id", _uuid(self.claim_id, "claim id"))
        object.__setattr__(self, "validation_id", _uuid(self.validation_id, "validation id"))
        if not isinstance(self.validation_passed, bool):
            raise SpineContractError("validation_passed must be a boolean")
        disposition = AdjudicationDisposition(self.disposition)
        object.__setattr__(self, "disposition", disposition)
        codes = tuple(_key(value, "adjudication reason code") for value in self.reason_codes)
        allowed = COMPONENT_FAILURE_CODES["claim_adjudicate"]
        if any(code not in allowed for code in codes):
            raise SpineContractError("unknown claim adjudication reason code")
        if disposition is AdjudicationDisposition.ACCEPTED:
            if not self.validation_passed:
                raise SpineContractError("a claim cannot be accepted without valid evidence")
            if codes:
                raise SpineContractError("accepted claims cannot carry failure reasons")
        elif not codes:
            raise SpineContractError("non-accepted adjudication requires a stable reason code")
        object.__setattr__(self, "reason_codes", codes)
        object.__setattr__(
            self,
            "adjudication_receipt_id",
            _uuid(self.adjudication_receipt_id, "adjudication receipt id"),
        )
        object.__setattr__(
            self, "adjudicated_at", _timestamp(self.adjudicated_at, "adjudicated at")
        )
        if self.policy_id:
            object.__setattr__(self, "policy_id", _key(self.policy_id, "policy id"))
        if self.policy_version:
            object.__setattr__(self, "policy_version", _key(self.policy_version, "policy version"))
        if bool(self.policy_id) != bool(self.policy_version):
            raise SpineContractError("adjudication policy id and version must be supplied together")
        conflict_ids = tuple(_uuid(value, "conflict claim id") for value in self.conflict_claim_ids)
        if len(conflict_ids) != len(set(conflict_ids)) or self.claim_id in conflict_ids:
            raise SpineContractError(
                "conflict claim ids must be unique and cannot include the adjudicated claim"
            )
        object.__setattr__(self, "conflict_claim_ids", conflict_ids)
        if self.freshness_cutoff is not None:
            object.__setattr__(
                self, "freshness_cutoff", _timestamp(self.freshness_cutoff, "freshness cutoff")
            )
        if not isinstance(self.escalated, bool):
            raise SpineContractError("escalated must be a boolean")
        if self.model_invocation is not None:
            if not isinstance(self.model_invocation, ModelInvocationMetadata):
                raise SpineContractError(
                    "adjudication model invocation must use ModelInvocationMetadata"
                )
            if self.escalated and self.model_invocation.task_class != "complex":
                raise SpineContractError("escalated adjudication must use the complex task class")
        if self.escalated and self.model_invocation is None:
            raise SpineContractError(
                "escalated adjudication requires metered model invocation metadata"
            )
        if self.schema_version != SCHEMA_VERSION:
            raise SpineContractError("unsupported ClaimAdjudication schema version")


@dataclass(frozen=True)
class AcceptedFactRevision:
    """An accepted, versioned fact eligible for deterministic current selection."""

    fact_revision_id: str
    organization_id: str
    subject_type: str
    subject_id: str
    field_key: str
    value: Any
    revision: int
    claim_id: str
    validation_id: str
    adjudication_id: str
    source_receipt_ids: tuple[str, ...]
    evidence_ids: tuple[str, ...]
    valid_from: datetime
    valid_until: datetime
    retention_until: datetime
    pii_class: PiiClass
    supersedes_revision_id: str = ""
    schema_version: str = SCHEMA_VERSION
    value_type: str = "json"
    unit: str = ""
    freshness_days: int = FIELD_FRESHNESS_DAYS_DEFAULT
    field_contract_id: str = ""
    field_contract_version: str = ""
    policy_id: str = ""
    policy_version: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "fact_revision_id", _uuid(self.fact_revision_id, "fact revision id")
        )
        object.__setattr__(self, "organization_id", _uuid(self.organization_id, "organization id"))
        object.__setattr__(self, "subject_type", _key(self.subject_type, "subject type"))
        object.__setattr__(self, "subject_id", _text(self.subject_id, "subject id"))
        object.__setattr__(self, "field_key", _key(self.field_key, "field key"))
        object.__setattr__(self, "value", _json_value(self.value, "fact value"))
        if (
            isinstance(self.revision, bool)
            or not isinstance(self.revision, int)
            or self.revision < 1
        ):
            raise SpineContractError("fact revision must be a positive integer")
        object.__setattr__(self, "claim_id", _uuid(self.claim_id, "claim id"))
        object.__setattr__(self, "validation_id", _uuid(self.validation_id, "validation id"))
        object.__setattr__(self, "adjudication_id", _uuid(self.adjudication_id, "adjudication id"))
        object.__setattr__(
            self,
            "source_receipt_ids",
            tuple(
                _uuid(value, "source receipt id")
                for value in _unique(self.source_receipt_ids, "source receipt id")
            ),
        )
        object.__setattr__(
            self,
            "evidence_ids",
            tuple(
                _uuid(value, "evidence id") for value in _unique(self.evidence_ids, "evidence id")
            ),
        )
        valid_from = _timestamp(self.valid_from, "valid from")
        valid_until = _timestamp(self.valid_until, "valid until")
        retention_until = _timestamp(self.retention_until, "retention until")
        if valid_until <= valid_from:
            raise SpineContractError("fact valid_until must be after valid_from")
        if retention_until < valid_until:
            raise SpineContractError("fact cannot expire from retention before validity")
        object.__setattr__(self, "valid_from", valid_from)
        object.__setattr__(self, "valid_until", valid_until)
        object.__setattr__(self, "retention_until", retention_until)
        object.__setattr__(self, "pii_class", PiiClass(self.pii_class))
        object.__setattr__(self, "value_type", _key(self.value_type, "fact value type"))
        object.__setattr__(self, "unit", str(self.unit or "").strip().lower())
        object.__setattr__(
            self,
            "freshness_days",
            validate_field_freshness_days(self.freshness_days, field_key=self.field_key),
        )
        for id_field, version_field, label in (
            ("field_contract_id", "field_contract_version", "field contract"),
            ("policy_id", "policy_version", "policy"),
        ):
            identifier = str(getattr(self, id_field) or "").strip()
            version = str(getattr(self, version_field) or "").strip()
            if bool(identifier) != bool(version):
                raise SpineContractError(f"fact {label} id and version must be supplied together")
            if identifier:
                object.__setattr__(self, id_field, _key(identifier, f"{label} id"))
                object.__setattr__(self, version_field, _key(version, f"{label} version"))
        supersedes = str(self.supersedes_revision_id or "").strip()
        if self.revision == 1 and supersedes:
            raise SpineContractError("first fact revision cannot supersede another revision")
        if self.revision > 1 and not supersedes:
            raise SpineContractError("later fact revisions must name the superseded revision")
        object.__setattr__(
            self,
            "supersedes_revision_id",
            _uuid(supersedes, "supersedes revision id") if supersedes else "",
        )
        if self.schema_version != SCHEMA_VERSION:
            raise SpineContractError("unsupported AcceptedFactRevision schema version")

    @property
    def selector_key(self) -> tuple[str, str, str, str]:
        return (self.organization_id, self.subject_type, self.subject_id, self.field_key)

    def is_current(self, *, as_of: datetime) -> bool:
        current = _timestamp(as_of, "as of")
        return self.valid_from <= current < self.valid_until


def validate_candidate_evidence(
    claim: CandidateClaim,
    documents: Iterable[EvidenceDocument],
) -> None:
    """Prove that every candidate citation resolves to current tenant evidence."""
    evidence_documents = tuple(documents)
    by_id = {document.evidence_id: document for document in evidence_documents}
    if len(by_id) != len(evidence_documents):
        raise SpineContractError("evidence document ids must be unique")
    cited_ids = {span.evidence_id for span in claim.evidence}
    for span in claim.evidence:
        document = by_id.get(span.evidence_id)
        if document is None:
            raise SpineContractError("candidate claim references nonexistent evidence")
        if document.organization_id != claim.organization_id:
            raise SpineContractError("candidate evidence cannot cross organizations")
        if document.subject_id != claim.subject_id:
            raise SpineContractError("candidate evidence subject does not match claim")
        if document.content_hash != span.document_hash:
            raise SpineContractError("candidate evidence content hash does not match")
        resolved = {
            (resolved_span.source_locator, resolved_span.quote_hash)
            for resolved_span in document.resolved_spans
        }
        if (span.source_locator, span.quote_hash) not in resolved:
            raise SpineContractError(
                "candidate citation locator and quote do not resolve in evidence"
            )
        if not document.is_current(as_of=claim.extracted_at):
            raise SpineContractError("candidate claim references stale evidence")
    if set(by_id) != cited_ids:
        raise SpineContractError(
            "candidate evidence document set must exactly match its citations"
        )


def compile_accepted_fact(
    *,
    fact_revision_id: str,
    claim: CandidateClaim,
    validation: EvidenceValidationResult,
    adjudication: ClaimAdjudication,
    documents: Iterable[EvidenceDocument],
    revision: int,
    valid_from: datetime,
    valid_until: datetime,
    retention_until: datetime,
    supersedes_revision_id: str = "",
) -> AcceptedFactRevision:
    """Compile an accepted revision only from one fully linked acceptance chain."""
    evidence_documents = tuple(documents)
    validate_candidate_evidence(claim, evidence_documents)
    if validation.organization_id != claim.organization_id:
        raise SpineContractError("claim validation cannot cross organizations")
    if validation.claim_id != claim.claim_id:
        raise SpineContractError("validation does not belong to the candidate claim")
    cited_ids = {span.evidence_id for span in claim.evidence}
    if set(validation.checked_evidence_ids) != cited_ids:
        raise SpineContractError("validation must cover every cited evidence document")
    if validation.disposition is not ValidationDisposition.VALID:
        raise SpineContractError("accepted facts require valid evidence")
    if adjudication.organization_id != claim.organization_id:
        raise SpineContractError("claim adjudication cannot cross organizations")
    if adjudication.claim_id != claim.claim_id:
        raise SpineContractError("adjudication does not belong to the candidate claim")
    if adjudication.validation_id != validation.validation_id:
        raise SpineContractError("adjudication does not use the supplied validation")
    if adjudication.disposition is not AdjudicationDisposition.ACCEPTED:
        raise SpineContractError("only accepted adjudications may compile facts")
    source_receipt_ids = tuple(
        sorted({document.source_receipt_id for document in evidence_documents})
    )
    return AcceptedFactRevision(
        fact_revision_id=fact_revision_id,
        organization_id=claim.organization_id,
        subject_type=claim.subject_type,
        subject_id=claim.subject_id,
        field_key=claim.field_key,
        value=claim.value,
        revision=revision,
        claim_id=claim.claim_id,
        validation_id=validation.validation_id,
        adjudication_id=adjudication.adjudication_id,
        source_receipt_ids=source_receipt_ids,
        evidence_ids=tuple(sorted(cited_ids)),
        valid_from=valid_from,
        valid_until=valid_until,
        retention_until=retention_until,
        pii_class=claim.pii_class,
        supersedes_revision_id=supersedes_revision_id,
        value_type=claim.value_type,
        unit=claim.unit,
        field_contract_id=claim.field_contract_id,
        field_contract_version=claim.field_contract_version,
        policy_id=adjudication.policy_id,
        policy_version=adjudication.policy_version,
    )


@dataclass(frozen=True)
class FactInvalidation:
    """Append-only invalidation of one accepted fact revision."""

    invalidation_id: str
    organization_id: str
    fact_revision_id: str
    reason_code: str
    invalidation_receipt_id: str
    invalidated_at: datetime
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(self, "invalidation_id", _uuid(self.invalidation_id, "invalidation id"))
        object.__setattr__(self, "organization_id", _uuid(self.organization_id, "organization id"))
        object.__setattr__(
            self, "fact_revision_id", _uuid(self.fact_revision_id, "fact revision id")
        )
        object.__setattr__(self, "reason_code", _key(self.reason_code, "invalidation reason"))
        object.__setattr__(
            self,
            "invalidation_receipt_id",
            _uuid(self.invalidation_receipt_id, "invalidation receipt id"),
        )
        object.__setattr__(
            self, "invalidated_at", _timestamp(self.invalidated_at, "invalidated at")
        )
        if self.schema_version != SCHEMA_VERSION:
            raise SpineContractError("unsupported FactInvalidation schema version")


@dataclass(frozen=True)
class ComponentReceipt:
    """Atomic, content-safe diagnostic receipt for one component attempt."""

    receipt_id: str
    organization_id: str
    campaign_id: str
    run_id: str
    stage_id: str
    component_id: str
    attempt: int
    idempotency_key: str
    status: ReceiptStatus
    input_digest: str
    output_digest: str
    failure_code: str
    started_at: datetime
    completed_at: datetime
    latency_ms: int
    cost_usd: Decimal
    parent_receipt_ids: tuple[str, ...] = ()
    schema_version: str = SCHEMA_VERSION
    model_invocation: ModelInvocationMetadata | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "receipt_id", _uuid(self.receipt_id, "receipt id"))
        object.__setattr__(self, "organization_id", _uuid(self.organization_id, "organization id"))
        object.__setattr__(self, "campaign_id", _uuid(self.campaign_id, "campaign id"))
        object.__setattr__(self, "run_id", _uuid(self.run_id, "run id"))
        object.__setattr__(self, "stage_id", _uuid(self.stage_id, "stage id"))
        component_id = _key(self.component_id, "component id")
        if component_id not in COMPONENT_FAILURE_CODES:
            raise SpineContractError("receipt component is not registered in failure taxonomy")
        object.__setattr__(self, "component_id", component_id)
        if isinstance(self.attempt, bool) or not isinstance(self.attempt, int) or self.attempt < 1:
            raise SpineContractError("receipt attempt must be a positive integer")
        status = ReceiptStatus(self.status)
        object.__setattr__(self, "status", status)
        object.__setattr__(self, "input_digest", _sha256(self.input_digest, "input digest"))
        expected_key = component_idempotency_key(
            organization_id=self.organization_id,
            campaign_id=self.campaign_id,
            run_id=self.run_id,
            stage_id=self.stage_id,
            component_id=component_id,
            attempt=self.attempt,
            input_digest=self.input_digest,
            schema_version=self.schema_version,
        )
        object.__setattr__(self, "idempotency_key", _text(self.idempotency_key, "idempotency key"))
        if self.idempotency_key != expected_key:
            raise SpineContractError(
                "receipt idempotency key must bind its complete attempt scope"
            )
        if self.receipt_id != deterministic_receipt_id(expected_key):
            raise SpineContractError("receipt id must be derived from its idempotency key")
        failure_code = str(self.failure_code or "").strip().lower()
        if status is ReceiptStatus.SUCCEEDED:
            if failure_code:
                raise SpineContractError("successful receipts cannot carry a failure code")
            object.__setattr__(self, "output_digest", _sha256(self.output_digest, "output digest"))
        else:
            if failure_code not in COMPONENT_FAILURE_CODES[component_id]:
                raise SpineContractError(
                    "terminal non-success receipts require a component failure code"
                )
            if self.output_digest:
                object.__setattr__(
                    self, "output_digest", _sha256(self.output_digest, "output digest")
                )
        object.__setattr__(self, "failure_code", failure_code)
        started_at = _timestamp(self.started_at, "started at")
        completed_at = _timestamp(self.completed_at, "completed at")
        if completed_at < started_at:
            raise SpineContractError("receipt completion cannot precede start")
        object.__setattr__(self, "started_at", started_at)
        object.__setattr__(self, "completed_at", completed_at)
        if isinstance(self.latency_ms, bool) or not isinstance(self.latency_ms, int):
            raise SpineContractError("latency_ms must be an integer")
        if self.latency_ms < 0:
            raise SpineContractError("latency_ms cannot be negative")
        measured_ms = int((completed_at - started_at).total_seconds() * 1000)
        if abs(measured_ms - self.latency_ms) > 1:
            raise SpineContractError("latency_ms must match receipt timestamps")
        cost = Decimal(str(self.cost_usd))
        if not cost.is_finite() or cost < 0:
            raise SpineContractError("cost_usd must be a non-negative finite decimal")
        object.__setattr__(self, "cost_usd", cost)
        parent_ids = tuple(_uuid(value, "parent receipt id") for value in self.parent_receipt_ids)
        if len(parent_ids) != len(set(parent_ids)) or self.receipt_id in parent_ids:
            raise SpineContractError(
                "parent receipt ids must be unique and cannot self-reference"
            )
        object.__setattr__(self, "parent_receipt_ids", parent_ids)
        if self.model_invocation is not None:
            if not isinstance(self.model_invocation, ModelInvocationMetadata):
                raise SpineContractError(
                    "receipt model invocation must use ModelInvocationMetadata"
                )
            if self.model_invocation.cost_usd != self.cost_usd:
                raise SpineContractError("receipt cost must match model invocation metering")
            if self.model_invocation.reconciliation_state == "pending":
                raise SpineContractError(
                    "terminal receipts cannot carry pending model reconciliation"
                )
        if self.schema_version != SCHEMA_VERSION:
            raise SpineContractError("unsupported ComponentReceipt schema version")


def validate_receipt_spine(receipts: Iterable[ComponentReceipt]) -> None:
    """Validate tenant/run lineage, acyclicity, ordering, and effect-once consistency."""
    by_id: dict[str, ComponentReceipt] = {}
    by_idempotency_key: dict[str, ComponentReceipt] = {}
    for receipt in receipts:
        prior_id = by_id.get(receipt.receipt_id)
        if prior_id is not None and prior_id != receipt:
            raise SpineContractError("receipt id has conflicting payloads")
        prior_key = by_idempotency_key.get(receipt.idempotency_key)
        if prior_key is not None and prior_key != receipt:
            raise SpineContractError("idempotency key has conflicting receipt payloads")
        by_id[receipt.receipt_id] = receipt
        by_idempotency_key[receipt.idempotency_key] = receipt

    for receipt in by_id.values():
        for parent_id in receipt.parent_receipt_ids:
            parent = by_id.get(parent_id)
            if parent is None:
                raise SpineContractError("receipt parent is missing from the spine")
            if parent.organization_id != receipt.organization_id:
                raise SpineContractError("receipt lineage cannot cross organizations")
            if parent.campaign_id != receipt.campaign_id:
                raise SpineContractError("receipt lineage cannot cross campaigns")
            if parent.run_id != receipt.run_id:
                raise SpineContractError("receipt lineage cannot cross runs")
            if parent.completed_at > receipt.started_at:
                raise SpineContractError("receipt parent must complete before its child starts")

    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(receipt_id: str) -> None:
        if receipt_id in visiting:
            raise SpineContractError("receipt lineage cannot contain a cycle")
        if receipt_id in visited:
            return
        visiting.add(receipt_id)
        for parent_id in by_id[receipt_id].parent_receipt_ids:
            visit(parent_id)
        visiting.remove(receipt_id)
        visited.add(receipt_id)

    for receipt_id in by_id:
        visit(receipt_id)


def select_current_fact(
    facts: Iterable[AcceptedFactRevision],
    invalidations: Iterable[FactInvalidation],
    *,
    organization_id: str,
    subject_type: str,
    subject_id: str,
    field_key: str,
    as_of: datetime,
) -> AcceptedFactRevision | None:
    """Select one current accepted fact or fail closed on a revision conflict."""
    selector = (
        _uuid(organization_id, "organization id"),
        _key(subject_type, "subject type"),
        _text(subject_id, "subject id"),
        _key(field_key, "field key"),
    )
    current = _timestamp(as_of, "as of")
    invalidated_ids = {
        invalidation.fact_revision_id
        for invalidation in invalidations
        if invalidation.organization_id == selector[0] and invalidation.invalidated_at <= current
    }
    candidates = [
        fact
        for fact in facts
        if fact.selector_key == selector
        and fact.fact_revision_id not in invalidated_ids
        and fact.is_current(as_of=current)
    ]
    if not candidates:
        return None
    highest_revision = max(fact.revision for fact in candidates)
    latest = [fact for fact in candidates if fact.revision == highest_revision]
    if len(latest) != 1:
        raise CurrentFactConflictError("multiple values claim the same current fact revision")
    return latest[0]


__all__ = [
    "AcceptedFactRevision",
    "CandidateClaim",
    "ClaimAdjudication",
    "ComponentReceipt",
    "DELIVERY_READY",
    "DELIVERY_REVIEW",
    "EVIDENCE_RETENTION_WINDOW",
    "EVIDENCE_VALIDITY_WINDOW",
    "EvidenceDocument",
    "EvidenceSpan",
    "EvidenceSpanValidation",
    "EvidenceValidationResult",
    "FIELD_FRESHNESS_DAYS_CEILING",
    "FIELD_FRESHNESS_DAYS_DEFAULT",
    "FIELD_FRESHNESS_DAYS_NEVER",
    "FactInvalidation",
    "FieldDeliveryDecision",
    "ModelInvocationMetadata",
    "ModelOperationProgress",
    "POLICY_FIELD_KIND",
    "RECEIPT_NAMESPACE",
    "ResolvedEvidenceSpan",
    "SCHEMA_VERSION",
    "canonical_digest",
    "compile_accepted_fact",
    "component_idempotency_key",
    "delivery_field_decision",
    "deterministic_receipt_id",
    "field_freshness_window",
    "select_current_fact",
    "source_anchored_evidence_window",
    "stable_idempotency_key",
    "validate_candidate_evidence",
    "validate_field_freshness_days",
    "validate_receipt_spine",
]
