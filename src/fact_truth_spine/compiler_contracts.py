"""Frozen pipeline contracts for evidence-to-fact compilation.

Every contract enforces boundary invariants at construction time:
- ``AgentEvidenceSpan`` requires canonical ``::normalized_text[start:end]`` offsets.
- ``EvidenceSanitizationRequest`` enforces single-organization, hash-matched lineage.
- ``ClaimAdjudicationRequest`` enforces exact span-level validation coverage.
- ``ResearchBudgetState`` enforces monotonic decay across iterations.
- ``StageResult`` ties output presence strictly to ``ReceiptStatus.SUCCEEDED``.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any, Generic, Protocol, TypeVar
from uuid import UUID

from .contracts import (
    SCHEMA_VERSION,
    AcceptedFactRevision,
    CandidateClaim,
    ClaimAdjudication,
    ComponentReceipt,
    EvidenceDocument,
    EvidenceValidationResult,
    ModelInvocationMetadata,
    ModelOperationProgress,
    canonical_digest,
)
from .types import (
    EntityResolutionDisposition,
    GapDecision,
    ReceiptStatus,
    RiskTier,
    SpineContractError,
)

_CANONICAL_NORMALIZED_LOCATOR = re.compile(
    r"^.+::normalized_text\[(?P<start>[0-9]+):(?P<end>[0-9]+)\]$"
)


def _required(value: str, label: str) -> str:
    normalized = str(value or "").strip()
    if not normalized:
        raise SpineContractError(f"{label} is required")
    return normalized


def _stable_key(value: str, label: str) -> str:
    normalized = _required(value, label).lower()
    if (
        len(normalized) < 2
        or len(normalized) > 120
        or not normalized[0].isalpha()
        or any(ch not in "abcdefghijklmnopqrstuvwxyz0123456789_" for ch in normalized)
    ):
        raise SpineContractError(f"{label} must be a stable snake_case key")
    return normalized


def _uuid(value: str, label: str) -> str:
    normalized = _required(value, label)
    try:
        return str(UUID(normalized))
    except (ValueError, AttributeError) as exc:
        raise SpineContractError(f"{label} must be a UUID") from exc


def _sha256(value: str, label: str) -> str:
    normalized = _required(value, label).lower()
    if len(normalized) != 64 or any(ch not in "0123456789abcdef" for ch in normalized):
        raise SpineContractError(f"{label} must be a lowercase SHA-256 digest")
    return normalized


def _aware(value: datetime, label: str) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None:
        raise SpineContractError(f"{label} must be timezone-aware")
    return value.astimezone(UTC)


def _non_negative_int(value: int, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise SpineContractError(f"{label} must be a non-negative integer")
    return value


def _non_negative_decimal(value: Decimal | str | int, label: str) -> Decimal:
    normalized = Decimal(str(value))
    if not normalized.is_finite() or normalized < 0:
        raise SpineContractError(f"{label} must be a non-negative finite decimal")
    return normalized


@dataclass(frozen=True)
class StageExecutionContext:
    """Effect-once identity and timing for one pipeline component attempt."""

    organization_id: str
    campaign_id: str
    run_id: str
    stage_id: str
    component_id: str
    attempt: int
    started_at: datetime
    parent_receipt_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for field_name in ("organization_id", "campaign_id", "run_id", "stage_id"):
            object.__setattr__(
                self,
                field_name,
                _uuid(getattr(self, field_name), field_name.replace("_", " ")),
            )
        object.__setattr__(self, "component_id", _stable_key(self.component_id, "component id"))
        if isinstance(self.attempt, bool) or not isinstance(self.attempt, int):
            raise SpineContractError("attempt must be an integer")
        if self.attempt < 1:
            raise SpineContractError("attempt must be positive")
        object.__setattr__(self, "started_at", _aware(self.started_at, "started at"))
        parent_ids = tuple(_uuid(value, "parent receipt id") for value in self.parent_receipt_ids)
        if len(parent_ids) != len(set(parent_ids)):
            raise SpineContractError("parent receipt ids must be unique")
        object.__setattr__(self, "parent_receipt_ids", parent_ids)


@dataclass(frozen=True)
class ModelOperationReservation:
    """Effect-once reservation token for one model-backed attempt."""

    reservation_id: str
    idempotency_key: str
    organization_id: str
    component_id: str
    input_digest: str
    state: str = "reserved"

    def __post_init__(self) -> None:
        object.__setattr__(self, "reservation_id", _uuid(self.reservation_id, "reservation id"))
        object.__setattr__(
            self, "idempotency_key", _required(self.idempotency_key, "idempotency key")
        )
        object.__setattr__(self, "organization_id", _uuid(self.organization_id, "organization id"))
        object.__setattr__(self, "component_id", _stable_key(self.component_id, "component id"))
        object.__setattr__(self, "input_digest", _sha256(self.input_digest, "input digest"))
        state = _stable_key(self.state, "reservation state")
        if state not in {"reserved", "finalized", "failed"}:
            raise SpineContractError(
                "model operation reservation state must be reserved, finalized, or failed"
            )
        object.__setattr__(self, "state", state)


class ModelOperationAccountingPort(Protocol):
    """Effect-once reserve/finalize/fail boundary for metered model calls."""

    def reserve(
        self,
        *,
        idempotency_key: str,
        organization_id: str,
        component_id: str,
        input_digest: str,
    ) -> ModelOperationReservation: ...

    def start(self, reservation: ModelOperationReservation) -> ModelOperationReservation: ...

    def observe(
        self,
        *,
        reservation: ModelOperationReservation,
        progress: ModelOperationProgress,
    ) -> ModelOperationReservation: ...

    def finalize(
        self,
        *,
        reservation: ModelOperationReservation,
        invocation: ModelInvocationMetadata,
    ) -> ModelOperationReservation: ...

    def fail(
        self,
        *,
        reservation: ModelOperationReservation,
        failure_code: str,
    ) -> ModelOperationReservation: ...


@dataclass(frozen=True)
class RetrievedEvidenceContent:
    """Ephemeral raw bytes paired with an immutable evidence document."""

    evidence_id: str
    organization_id: str
    media_type: str
    content: bytes
    content_hash: str
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(self, "evidence_id", _uuid(self.evidence_id, "evidence id"))
        object.__setattr__(self, "organization_id", _uuid(self.organization_id, "organization id"))
        object.__setattr__(self, "media_type", _required(self.media_type, "media type").lower())
        if not isinstance(self.content, bytes):
            raise SpineContractError("retrieved evidence content must be bytes")
        expected_hash = hashlib.sha256(self.content).hexdigest()
        if _sha256(self.content_hash, "content hash") != expected_hash:
            raise SpineContractError("retrieved evidence content hash does not match bytes")
        if self.schema_version != SCHEMA_VERSION:
            raise SpineContractError("unsupported RetrievedEvidenceContent schema version")


@dataclass(frozen=True)
class RequestedEvidenceQuote:
    source_locator: str
    quote: str
    quote_hash: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "source_locator", _required(self.source_locator, "source locator"))
        quote = _required(self.quote, "evidence quote")
        object.__setattr__(self, "quote", quote)
        expected = hashlib.sha256(quote.encode("utf-8")).hexdigest()
        if self.quote_hash and self.quote_hash != expected:
            raise SpineContractError("evidence quote hash does not match exact quote")
        object.__setattr__(self, "quote_hash", expected)


@dataclass(frozen=True)
class EvidenceSanitizationRequest:
    document: EvidenceDocument
    retrieved: RetrievedEvidenceContent
    requested_quotes: tuple[RequestedEvidenceQuote, ...]
    max_bytes: int

    def __post_init__(self) -> None:
        if self.document.evidence_id != self.retrieved.evidence_id:
            raise SpineContractError("retrieved content does not belong to evidence document")
        if self.document.organization_id != self.retrieved.organization_id:
            raise SpineContractError("retrieved content cannot cross organizations")
        if self.document.content_hash != self.retrieved.content_hash:
            raise SpineContractError("retrieved content hash does not match evidence document")
        if not self.requested_quotes:
            raise SpineContractError("sanitization requires at least one requested quote")
        if len({q.quote_hash for q in self.requested_quotes}) != len(self.requested_quotes):
            raise SpineContractError("requested evidence quotes must be unique")
        if isinstance(self.max_bytes, bool) or not isinstance(self.max_bytes, int):
            raise SpineContractError("max_bytes must be an integer")
        if self.max_bytes < 1:
            raise SpineContractError("max_bytes must be positive")


@dataclass(frozen=True)
class AgentEvidenceSpan:
    """Span bound to exact character offsets ``::normalized_text[start:end]``."""

    source_locator: str
    quote: str
    quote_hash: str

    def __post_init__(self) -> None:
        locator = _required(self.source_locator, "source locator")
        match = _CANONICAL_NORMALIZED_LOCATOR.fullmatch(locator)
        if match is None or int(match.group("start")) >= int(match.group("end")):
            raise SpineContractError(
                "agent evidence source locator must use canonical normalized-text offsets"
            )
        object.__setattr__(self, "source_locator", locator)
        object.__setattr__(self, "quote", _required(self.quote, "evidence quote"))
        object.__setattr__(self, "quote_hash", _sha256(self.quote_hash, "quote hash"))


@dataclass(frozen=True)
class AgentEvidenceContext:
    evidence_id: str
    organization_id: str
    subject_id: str
    document_hash: str
    sanitized_text: str
    sanitized_text_hash: str
    spans: tuple[AgentEvidenceSpan, ...]
    removed_instruction_count: int = 0
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(self, "evidence_id", _uuid(self.evidence_id, "evidence id"))
        object.__setattr__(self, "organization_id", _uuid(self.organization_id, "organization id"))
        object.__setattr__(self, "subject_id", _required(self.subject_id, "subject id"))
        object.__setattr__(self, "document_hash", _sha256(self.document_hash, "document hash"))
        text = _required(self.sanitized_text, "sanitized text")
        object.__setattr__(self, "sanitized_text", text)
        if (
            _sha256(self.sanitized_text_hash, "sanitized text hash")
            != hashlib.sha256(text.encode("utf-8")).hexdigest()
        ):
            raise SpineContractError("sanitized text hash does not match sanitized text")
        if not self.spans:
            raise SpineContractError("agent evidence context requires resolved spans")
        if len({(span.source_locator, span.quote_hash) for span in self.spans}) != len(self.spans):
            raise SpineContractError("agent evidence spans must be unique")
        _non_negative_int(self.removed_instruction_count, "removed instruction count")
        if self.schema_version != SCHEMA_VERSION:
            raise SpineContractError("unsupported AgentEvidenceContext schema version")

    @property
    def safe_digest(self) -> str:
        return canonical_digest(
            {
                "evidence_id": self.evidence_id,
                "organization_id": self.organization_id,
                "subject_id": self.subject_id,
                "document_hash": self.document_hash,
                "sanitized_text_hash": self.sanitized_text_hash,
                "span_hashes": tuple(span.quote_hash for span in self.spans),
            }
        )


@dataclass(frozen=True)
class EntityCandidate:
    candidate_id: str
    organization_id: str
    subject_type: str
    subject_id: str
    display_name: str
    aliases: tuple[str, ...] = ()
    domain: str = ""
    is_aggregator: bool = False
    evidence_ids: tuple[str, ...] = ()
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(self, "candidate_id", _uuid(self.candidate_id, "candidate id"))
        object.__setattr__(self, "organization_id", _uuid(self.organization_id, "organization id"))
        object.__setattr__(self, "subject_type", _stable_key(self.subject_type, "subject type"))
        object.__setattr__(self, "subject_id", _required(self.subject_id, "subject id"))
        object.__setattr__(self, "display_name", _required(self.display_name, "display name"))
        aliases = tuple(_required(alias, "entity alias") for alias in self.aliases)
        if len({alias.casefold() for alias in aliases}) != len(aliases):
            raise SpineContractError("entity aliases must be unique")
        object.__setattr__(self, "aliases", aliases)
        object.__setattr__(self, "domain", str(self.domain or "").strip().lower())
        if not isinstance(self.is_aggregator, bool):
            raise SpineContractError("is_aggregator must be a boolean")
        evidence_ids = tuple(_uuid(value, "evidence id") for value in self.evidence_ids)
        if len(evidence_ids) != len(set(evidence_ids)):
            raise SpineContractError("entity evidence ids must be unique")
        object.__setattr__(self, "evidence_ids", evidence_ids)
        if self.schema_version != SCHEMA_VERSION:
            raise SpineContractError("unsupported EntityCandidate schema version")


@dataclass(frozen=True)
class EntityResolutionRequest:
    organization_id: str
    expected_subject_type: str
    expected_subject_id: str
    candidates: tuple[EntityCandidate, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "organization_id", _uuid(self.organization_id, "organization id"))
        object.__setattr__(
            self,
            "expected_subject_type",
            _stable_key(self.expected_subject_type, "expected subject type"),
        )
        object.__setattr__(
            self, "expected_subject_id", _required(self.expected_subject_id, "expected subject id")
        )
        if not self.candidates:
            raise SpineContractError("entity resolution requires candidates")
        if len({c.candidate_id for c in self.candidates}) != len(self.candidates):
            raise SpineContractError("entity candidate ids must be unique")
        if any(c.organization_id != self.organization_id for c in self.candidates):
            raise SpineContractError("entity candidates cannot cross organizations")


@dataclass(frozen=True)
class EntityResolution:
    organization_id: str
    expected_subject_type: str
    expected_subject_id: str
    disposition: EntityResolutionDisposition
    resolved_candidate: EntityCandidate | None
    failure_code: str = ""
    conflicting_candidate_ids: tuple[str, ...] = ()
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(self, "organization_id", _uuid(self.organization_id, "organization id"))
        object.__setattr__(
            self,
            "expected_subject_type",
            _stable_key(self.expected_subject_type, "expected subject type"),
        )
        object.__setattr__(
            self, "expected_subject_id", _required(self.expected_subject_id, "expected subject id")
        )
        disposition = EntityResolutionDisposition(self.disposition)
        object.__setattr__(self, "disposition", disposition)
        if disposition is EntityResolutionDisposition.RESOLVED:
            if self.resolved_candidate is None or self.failure_code:
                raise SpineContractError("resolved entity requires one candidate and no failure")
            if self.resolved_candidate.organization_id != self.organization_id:
                raise SpineContractError("resolved entity cannot cross organizations")
        else:
            if self.resolved_candidate is not None:
                raise SpineContractError("unresolved entity cannot carry a resolved candidate")
            if self.failure_code not in {
                "entity_ambiguous",
                "wrong_subject_type",
                "aggregator_only",
                "identity_conflict",
            }:
                raise SpineContractError("unresolved entity requires a closed failure code")
        conflict_ids = tuple(
            _uuid(value, "conflicting candidate id") for value in self.conflicting_candidate_ids
        )
        if len(conflict_ids) != len(set(conflict_ids)):
            raise SpineContractError("conflicting entity candidate ids must be unique")
        if self.schema_version != SCHEMA_VERSION:
            raise SpineContractError("unsupported EntityResolution schema version")


@dataclass(frozen=True)
class FieldContract:
    contract_id: str
    version: str
    field_key: str
    value_type: str
    unit: str = ""
    semantic_context: str = ""
    max_age_seconds: int = 0
    risk_tier: RiskTier = RiskTier.MEDIUM

    def __post_init__(self) -> None:
        object.__setattr__(self, "contract_id", _stable_key(self.contract_id, "contract id"))
        object.__setattr__(self, "version", _stable_key(self.version, "contract version"))
        object.__setattr__(self, "field_key", _stable_key(self.field_key, "field key"))
        object.__setattr__(self, "value_type", _stable_key(self.value_type, "value type"))
        object.__setattr__(self, "unit", str(self.unit or "").strip().lower())
        object.__setattr__(
            self, "semantic_context", str(self.semantic_context or "").strip().lower()
        )
        _non_negative_int(self.max_age_seconds, "max age seconds")
        object.__setattr__(self, "risk_tier", RiskTier(self.risk_tier))


@dataclass(frozen=True)
class FieldContractBundle:
    organization_id: str
    contracts: tuple[FieldContract, ...]
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(self, "organization_id", _uuid(self.organization_id, "organization id"))
        if not self.contracts:
            raise SpineContractError("field contract bundle cannot be empty")
        keys = tuple(c.field_key for c in self.contracts)
        if len(keys) != len(set(keys)):
            raise SpineContractError("field contract keys must be unique")
        if self.schema_version != SCHEMA_VERSION:
            raise SpineContractError("unsupported FieldContractBundle schema version")

    def for_field(self, field_key: str) -> FieldContract | None:
        return next((c for c in self.contracts if c.field_key == field_key), None)


@dataclass(frozen=True)
class CandidateClaimSet:
    organization_id: str
    subject_type: str
    subject_id: str
    claims: tuple[CandidateClaim, ...]
    extraction_receipt_id: str
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(self, "organization_id", _uuid(self.organization_id, "organization id"))
        object.__setattr__(self, "subject_type", _stable_key(self.subject_type, "subject type"))
        object.__setattr__(self, "subject_id", _required(self.subject_id, "subject id"))
        object.__setattr__(
            self,
            "extraction_receipt_id",
            _uuid(self.extraction_receipt_id, "extraction receipt id"),
        )
        if not self.claims:
            raise SpineContractError("candidate claim set cannot be empty")
        claim_ids = tuple(claim.claim_id for claim in self.claims)
        if len(claim_ids) != len(set(claim_ids)):
            raise SpineContractError("candidate claim ids must be unique")
        for claim in self.claims:
            if (
                claim.organization_id != self.organization_id
                or claim.subject_type != self.subject_type
                or claim.subject_id != self.subject_id
                or claim.extraction_receipt_id != self.extraction_receipt_id
            ):
                raise SpineContractError("candidate claim set lineage must be homogeneous")
        if self.schema_version != SCHEMA_VERSION:
            raise SpineContractError("unsupported CandidateClaimSet schema version")


@dataclass(frozen=True)
class EvidenceValidationRequest:
    claim_set: CandidateClaimSet
    documents: tuple[EvidenceDocument, ...]
    evidence_contexts: tuple[AgentEvidenceContext, ...]

    def __post_init__(self) -> None:
        if not self.documents or not self.evidence_contexts:
            raise SpineContractError(
                "evidence validation requires documents and sanitized contexts"
            )
        organization_id = self.claim_set.organization_id
        if any(doc.organization_id != organization_id for doc in self.documents):
            raise SpineContractError("validation documents cannot cross organizations")
        if any(ctx.organization_id != organization_id for ctx in self.evidence_contexts):
            raise SpineContractError("validation contexts cannot cross organizations")
        if {doc.evidence_id for doc in self.documents} != {
            ctx.evidence_id for ctx in self.evidence_contexts
        }:
            raise SpineContractError(
                "validation documents and contexts must bind the same evidence ids"
            )


@dataclass(frozen=True)
class EvidenceValidationBundle:
    organization_id: str
    results: tuple[EvidenceValidationResult, ...]
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(self, "organization_id", _uuid(self.organization_id, "organization id"))
        if not self.results:
            raise SpineContractError("evidence validation bundle cannot be empty")
        if any(r.organization_id != self.organization_id for r in self.results):
            raise SpineContractError("validation bundle cannot cross organizations")
        if len({r.claim_id for r in self.results}) != len(self.results):
            raise SpineContractError("validation bundle must contain one result per claim")
        if self.schema_version != SCHEMA_VERSION:
            raise SpineContractError("unsupported EvidenceValidationBundle schema version")


@dataclass(frozen=True)
class FieldAcceptancePolicy:
    policy_id: str
    version: str
    field_key: str
    accepted_value_type: str
    accepted_unit: str = ""
    semantic_context: str = ""
    max_age_seconds: int = 0
    require_conflict_free: bool = True
    escalate_risk_tiers: tuple[RiskTier, ...] = (RiskTier.HIGH,)

    def __post_init__(self) -> None:
        object.__setattr__(self, "policy_id", _stable_key(self.policy_id, "policy id"))
        object.__setattr__(self, "version", _stable_key(self.version, "policy version"))
        object.__setattr__(self, "field_key", _stable_key(self.field_key, "field key"))
        object.__setattr__(
            self,
            "accepted_value_type",
            _stable_key(self.accepted_value_type, "accepted value type"),
        )
        object.__setattr__(self, "accepted_unit", str(self.accepted_unit or "").strip().lower())
        object.__setattr__(
            self, "semantic_context", str(self.semantic_context or "").strip().lower()
        )
        _non_negative_int(self.max_age_seconds, "max age seconds")
        if not isinstance(self.require_conflict_free, bool):
            raise SpineContractError("require_conflict_free must be a boolean")
        tiers = tuple(RiskTier(value) for value in self.escalate_risk_tiers)
        if len(tiers) != len(set(tiers)):
            raise SpineContractError("escalation risk tiers must be unique")
        object.__setattr__(self, "escalate_risk_tiers", tiers)


@dataclass(frozen=True)
class ClaimAdjudicationRequest:
    claim: CandidateClaim
    validation: EvidenceValidationResult
    field_contract: FieldContract
    policy: FieldAcceptancePolicy
    documents: tuple[EvidenceDocument, ...]
    conflicting_claims: tuple[CandidateClaim, ...] = ()

    def __post_init__(self) -> None:
        if self.validation.claim_id != self.claim.claim_id:
            raise SpineContractError("adjudication validation does not belong to claim")
        if self.validation.organization_id != self.claim.organization_id:
            raise SpineContractError("adjudication validation cannot cross organizations")
        if self.field_contract.field_key != self.claim.field_key:
            raise SpineContractError("field contract does not apply to claim field")
        if self.policy.field_key != self.claim.field_key:
            raise SpineContractError("adjudication policy does not apply to claim field")
        if not self.documents:
            raise SpineContractError("adjudication requires evidence documents")
        if any(doc.organization_id != self.claim.organization_id for doc in self.documents):
            raise SpineContractError("adjudication evidence cannot cross organizations")
        document_ids = tuple(doc.evidence_id for doc in self.documents)
        cited_ids = tuple(span.evidence_id for span in self.claim.evidence)
        if len(document_ids) != len(set(document_ids)) or set(document_ids) != set(cited_ids):
            raise SpineContractError("adjudication documents must exactly match claim citations")
        if any(doc.subject_id != self.claim.subject_id for doc in self.documents):
            raise SpineContractError("adjudication evidence cannot cross subjects")
        documents_by_id = {doc.evidence_id: doc for doc in self.documents}
        if any(
            documents_by_id[span.evidence_id].content_hash != span.document_hash
            for span in self.claim.evidence
        ):
            raise SpineContractError(
                "adjudication document hashes must exactly match claim citations"
            )
        cited_span_keys = {
            (span.evidence_id, span.source_locator, span.quote_hash) for span in self.claim.evidence
        }
        validation_span_keys = {
            (span.evidence_id, span.source_locator, span.quote_hash)
            for span in self.validation.span_results
        }
        if (
            not self.validation.span_results
            or set(self.validation.checked_evidence_ids) != set(cited_ids)
            or validation_span_keys != cited_span_keys
        ):
            raise SpineContractError(
                "adjudication validation must exactly cover every cited evidence span"
            )
        if any(
            conflict.organization_id != self.claim.organization_id
            or conflict.subject_id != self.claim.subject_id
            or conflict.field_key != self.claim.field_key
            for conflict in self.conflicting_claims
        ):
            raise SpineContractError("adjudication conflicts must share subject and field")


@dataclass(frozen=True)
class ClaimAdjudicationSet:
    organization_id: str
    adjudications: tuple[ClaimAdjudication, ...]
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(self, "organization_id", _uuid(self.organization_id, "organization id"))
        if not self.adjudications:
            raise SpineContractError("claim adjudication set cannot be empty")
        if any(item.organization_id != self.organization_id for item in self.adjudications):
            raise SpineContractError("claim adjudication set cannot cross organizations")
        if len({item.claim_id for item in self.adjudications}) != len(self.adjudications):
            raise SpineContractError("claim adjudication set must contain one result per claim")
        if self.schema_version != SCHEMA_VERSION:
            raise SpineContractError("unsupported ClaimAdjudicationSet schema version")


@dataclass(frozen=True)
class FactCompilationItem:
    fact_revision_id: str
    claim: CandidateClaim
    validation: EvidenceValidationResult
    adjudication: ClaimAdjudication
    documents: tuple[EvidenceDocument, ...]
    revision: int
    valid_from: datetime
    valid_until: datetime
    retention_until: datetime
    supersedes_revision_id: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "fact_revision_id", _uuid(self.fact_revision_id, "fact revision id")
        )
        if not self.documents:
            raise SpineContractError("fact compilation item requires evidence documents")
        document_ids = tuple(doc.evidence_id for doc in self.documents)
        if len(document_ids) != len(set(document_ids)):
            raise SpineContractError("fact compilation evidence documents must be unique")
        if isinstance(self.revision, bool) or not isinstance(self.revision, int):
            raise SpineContractError("fact revision must be an integer")
        if self.revision < 1:
            raise SpineContractError("fact revision must be positive")
        object.__setattr__(self, "valid_from", _aware(self.valid_from, "valid from"))
        object.__setattr__(self, "valid_until", _aware(self.valid_until, "valid until"))
        object.__setattr__(self, "retention_until", _aware(self.retention_until, "retention until"))


@dataclass(frozen=True)
class FactCompilationRequest:
    organization_id: str
    subject_type: str
    subject_id: str
    items: tuple[FactCompilationItem, ...]
    compiled_at: datetime

    def __post_init__(self) -> None:
        object.__setattr__(self, "organization_id", _uuid(self.organization_id, "organization id"))
        object.__setattr__(self, "subject_type", _stable_key(self.subject_type, "subject type"))
        object.__setattr__(self, "subject_id", _required(self.subject_id, "subject id"))
        if not self.items:
            raise SpineContractError("fact compilation request cannot be empty")
        for item in self.items:
            if (
                item.claim.organization_id != self.organization_id
                or item.claim.subject_type != self.subject_type
                or item.claim.subject_id != self.subject_id
            ):
                raise SpineContractError("fact compilation items cannot cross subjects")
        object.__setattr__(self, "compiled_at", _aware(self.compiled_at, "compiled at"))


@dataclass(frozen=True)
class UnresolvedFieldSet:
    organization_id: str
    subject_type: str
    subject_id: str
    field_keys: tuple[str, ...]
    evidence_set_digest: str
    accepted_fact_count: int
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(self, "organization_id", _uuid(self.organization_id, "organization id"))
        object.__setattr__(self, "subject_type", _stable_key(self.subject_type, "subject type"))
        object.__setattr__(self, "subject_id", _required(self.subject_id, "subject id"))
        if not self.field_keys:
            raise SpineContractError("unresolved field set cannot be empty")
        field_keys = tuple(_stable_key(value, "field key") for value in self.field_keys)
        if len(field_keys) != len(set(field_keys)):
            raise SpineContractError("unresolved field keys must be unique")
        object.__setattr__(self, "field_keys", field_keys)
        object.__setattr__(
            self, "evidence_set_digest", _sha256(self.evidence_set_digest, "evidence set digest")
        )
        _non_negative_int(self.accepted_fact_count, "accepted fact count")
        if self.schema_version != SCHEMA_VERSION:
            raise SpineContractError("unsupported UnresolvedFieldSet schema version")


@dataclass(frozen=True)
class ResearchBudgetState:
    iteration: int
    remaining_calls: int
    remaining_tokens: int
    remaining_cost_usd: Decimal
    deadline: datetime
    max_iterations: int
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _non_negative_int(self.iteration, "budget iteration")
        _non_negative_int(self.remaining_calls, "remaining calls")
        _non_negative_int(self.remaining_tokens, "remaining tokens")
        object.__setattr__(
            self,
            "remaining_cost_usd",
            _non_negative_decimal(self.remaining_cost_usd, "remaining cost"),
        )
        object.__setattr__(self, "deadline", _aware(self.deadline, "budget deadline"))
        if isinstance(self.max_iterations, bool) or not isinstance(self.max_iterations, int):
            raise SpineContractError("max_iterations must be an integer")
        if self.max_iterations < 1 or self.iteration > self.max_iterations:
            raise SpineContractError("budget iteration exceeds maximum iterations")
        if self.schema_version != SCHEMA_VERSION:
            raise SpineContractError("unsupported ResearchBudgetState schema version")

    def is_monotonic_successor_of(self, previous: ResearchBudgetState) -> bool:
        return (
            self.iteration >= previous.iteration
            and self.remaining_calls <= previous.remaining_calls
            and self.remaining_tokens <= previous.remaining_tokens
            and self.remaining_cost_usd <= previous.remaining_cost_usd
            and self.deadline <= previous.deadline
            and self.max_iterations == previous.max_iterations
        )


@dataclass(frozen=True)
class AllowedToolProjection:
    organization_id: str
    tool_keys: tuple[str, ...]
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(self, "organization_id", _uuid(self.organization_id, "organization id"))
        tool_keys = tuple(_stable_key(value, "tool key") for value in self.tool_keys)
        if len(tool_keys) != len(set(tool_keys)):
            raise SpineContractError("allowed tool keys must be unique")
        object.__setattr__(self, "tool_keys", tool_keys)
        if self.schema_version != SCHEMA_VERSION:
            raise SpineContractError("unsupported AllowedToolProjection schema version")


@dataclass(frozen=True)
class GapActionOrStop:
    decision: GapDecision
    action_key: str = ""
    tool_key: str = ""
    arguments: Mapping[str, Any] | None = None
    stop_reason: str = ""
    action_digest: str = ""
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        decision = GapDecision(self.decision)
        object.__setattr__(self, "decision", decision)
        if decision is GapDecision.ACTION:
            object.__setattr__(self, "action_key", _stable_key(self.action_key, "action key"))
            object.__setattr__(self, "tool_key", _stable_key(self.tool_key, "tool key"))
            arguments = dict(self.arguments or {})
            digest = canonical_digest(
                {
                    "action_key": self.action_key,
                    "tool_key": self.tool_key,
                    "arguments": arguments,
                }
            )
            if self.action_digest and self.action_digest != digest:
                raise SpineContractError("gap action digest does not match action")
            object.__setattr__(self, "arguments", arguments)
            object.__setattr__(self, "action_digest", digest)
            if self.stop_reason:
                raise SpineContractError("gap action cannot carry a stop reason")
        else:
            if self.action_key or self.tool_key or self.arguments or self.action_digest:
                raise SpineContractError("gap stop cannot carry an action")
            object.__setattr__(
                self, "stop_reason", _stable_key(self.stop_reason, "gap stop reason")
            )
        if self.schema_version != SCHEMA_VERSION:
            raise SpineContractError("unsupported GapActionOrStop schema version")


@dataclass(frozen=True)
class GapControlRequest:
    unresolved: UnresolvedFieldSet
    previous_unresolved: UnresolvedFieldSet | None
    budget: ResearchBudgetState
    previous_budget: ResearchBudgetState | None
    allowed_tools: AllowedToolProjection
    proposed: GapActionOrStop
    prior_action_digests: tuple[str, ...] = ()
    now: datetime | None = None

    def __post_init__(self) -> None:
        if self.allowed_tools.organization_id != self.unresolved.organization_id:
            raise SpineContractError("gap tool projection cannot cross organizations")
        if self.previous_unresolved is not None and (
            self.previous_unresolved.organization_id != self.unresolved.organization_id
            or self.previous_unresolved.subject_id != self.unresolved.subject_id
        ):
            raise SpineContractError("gap progress state cannot cross subjects")
        if self.now is not None:
            object.__setattr__(self, "now", _aware(self.now, "gap evaluation time"))
        digests = tuple(
            _sha256(value, "prior action digest") for value in self.prior_action_digests
        )
        if len(digests) != len(set(digests)):
            raise SpineContractError("prior action digests must be unique")
        object.__setattr__(self, "prior_action_digests", digests)


@dataclass(frozen=True)
class FactSheet:
    organization_id: str
    subject_type: str
    subject_id: str
    facts: tuple[AcceptedFactRevision, ...]
    compiled_at: datetime
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(self, "organization_id", _uuid(self.organization_id, "organization id"))
        object.__setattr__(self, "subject_type", _stable_key(self.subject_type, "subject type"))
        object.__setattr__(self, "subject_id", _required(self.subject_id, "subject id"))
        if not self.facts:
            raise SpineContractError("fact sheet cannot be empty")
        if any(
            fact.organization_id != self.organization_id
            or fact.subject_type != self.subject_type
            or fact.subject_id != self.subject_id
            for fact in self.facts
        ):
            raise SpineContractError("fact sheet lineage must be homogeneous")
        if len({fact.field_key for fact in self.facts}) != len(self.facts):
            raise SpineContractError("fact sheet may contain only one revision per field")
        object.__setattr__(self, "compiled_at", _aware(self.compiled_at, "compiled at"))
        if self.schema_version != SCHEMA_VERSION:
            raise SpineContractError("unsupported FactSheet schema version")


T = TypeVar("T")


@dataclass(frozen=True)
class StageResult(Generic[T]):
    """One typed stage output paired with its atomic diagnostic receipt."""

    receipt: ComponentReceipt
    output: T | None
    failure_reason: str = ""

    def __post_init__(self) -> None:
        succeeded = self.receipt.status is ReceiptStatus.SUCCEEDED
        if succeeded != (self.output is not None):
            raise SpineContractError(
                "stage result must contain output exactly when its receipt succeeded"
            )
        if succeeded and self.failure_reason:
            raise SpineContractError("successful stage result cannot carry a failure reason")
        if not succeeded and not str(self.failure_reason or "").strip():
            raise SpineContractError("non-success stage result requires a failure reason")


__all__ = [
    "AgentEvidenceContext",
    "AgentEvidenceSpan",
    "AllowedToolProjection",
    "CandidateClaimSet",
    "ClaimAdjudicationRequest",
    "ClaimAdjudicationSet",
    "EntityCandidate",
    "EntityResolution",
    "EntityResolutionRequest",
    "EvidenceSanitizationRequest",
    "EvidenceValidationBundle",
    "EvidenceValidationRequest",
    "FactCompilationItem",
    "FactCompilationRequest",
    "FactSheet",
    "FieldAcceptancePolicy",
    "FieldContract",
    "FieldContractBundle",
    "GapActionOrStop",
    "GapControlRequest",
    "ModelOperationAccountingPort",
    "ModelOperationReservation",
    "RequestedEvidenceQuote",
    "ResearchBudgetState",
    "RetrievedEvidenceContent",
    "StageExecutionContext",
    "StageResult",
    "UnresolvedFieldSet",
]
