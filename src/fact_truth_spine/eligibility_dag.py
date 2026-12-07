"""Six-stage provenance DAG validator and optimistic-revision eligibility resolver.

Validates complete semantic proof packets spanning the six-stage truth pipeline:

``evidence_retrieval -> fact_extract -> evidence_validate -> claim_adjudicate
-> fact_compile -> eligibility_gate``

Enforces:
- Strict tenant, campaign, and run scope consistency across all records, receipts, and artifacts.
- Acyclic, chronologically ordered parent-child receipt and artifact DAGs
  (``parent.completed_at <= child.started_at``).
- SHA-256 payload digests, deterministic UUIDv5 artifact identities, and exact
  canonical record bindings for every stage output.
- Optimistic revision checks (``expected_verdict_id`` / ``expected_revision``),
  ``valid_until`` expiry, fact supersession, and invalidation checks.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, is_dataclass
from datetime import datetime
from decimal import Decimal
from enum import Enum, StrEnum
from types import MappingProxyType
from typing import Any
from uuid import UUID, uuid5

from .contracts import (
    RECEIPT_NAMESPACE,
    AcceptedFactRevision,
    CandidateClaim,
    ClaimAdjudication,
    ComponentReceipt,
    EvidenceDocument,
    EvidenceValidationResult,
    FactInvalidation,
)
from .types import AdjudicationDisposition, ReceiptStatus, ValidationDisposition

STAGE_ORDER: tuple[str, ...] = (
    "evidence_retrieval",
    "fact_extract",
    "evidence_validate",
    "claim_adjudicate",
    "fact_compile",
    "eligibility_gate",
)


class EligibilityDisposition(StrEnum):
    ELIGIBLE = "eligible"
    INELIGIBLE = "ineligible"
    BLOCKED = "blocked"
    NEEDS_DATA = "needs_data"


_DISPOSITION_STATUS: Mapping[EligibilityDisposition, str] = MappingProxyType(
    {
        EligibilityDisposition.ELIGIBLE: "current_eligible",
        EligibilityDisposition.INELIGIBLE: "current_denied",
        EligibilityDisposition.BLOCKED: "current_denied",
        EligibilityDisposition.NEEDS_DATA: "unknown",
    }
)


@dataclass(frozen=True, slots=True)
class RoleBindingSpec:
    """Canonical stage output contract in the six-stage provenance DAG."""

    stage_key: str
    record_type: str
    artifact_types: tuple[str, ...]
    direct_receipt_field: str | None
    predecessor_stage_key: str | None


ROLE_BINDING_SPECS: Mapping[str, RoleBindingSpec] = MappingProxyType(
    {
        "evidence_retrieval": RoleBindingSpec(
            stage_key="evidence_retrieval",
            record_type="EvidenceDocument",
            artifact_types=("evidence_document",),
            direct_receipt_field="source_receipt_id",
            predecessor_stage_key=None,
        ),
        "fact_extract": RoleBindingSpec(
            stage_key="fact_extract",
            record_type="CandidateClaim",
            artifact_types=("candidate_claim_set",),
            direct_receipt_field="extraction_receipt_id",
            predecessor_stage_key="evidence_retrieval",
        ),
        "evidence_validate": RoleBindingSpec(
            stage_key="evidence_validate",
            record_type="EvidenceValidationResult",
            artifact_types=("evidence_validation_result",),
            direct_receipt_field="validation_receipt_id",
            predecessor_stage_key="fact_extract",
        ),
        "claim_adjudicate": RoleBindingSpec(
            stage_key="claim_adjudicate",
            record_type="ClaimAdjudication",
            artifact_types=("claim_adjudication",),
            direct_receipt_field="adjudication_receipt_id",
            predecessor_stage_key="evidence_validate",
        ),
        "fact_compile": RoleBindingSpec(
            stage_key="fact_compile",
            record_type="AcceptedFactRevision",
            artifact_types=("accepted_fact_revision",),
            direct_receipt_field=None,
            predecessor_stage_key="claim_adjudicate",
        ),
        "eligibility_gate": RoleBindingSpec(
            stage_key="eligibility_gate",
            record_type="EligibilityVerdict",
            artifact_types=("eligibility_verdict",),
            direct_receipt_field="verdict_receipt_id",
            predecessor_stage_key="fact_compile",
        ),
    }
)

_SPEC_BY_RECORD_TYPE: Mapping[str, RoleBindingSpec] = MappingProxyType(
    {spec.record_type: spec for spec in ROLE_BINDING_SPECS.values()}
)

_RECORD_ID_FIELD: Mapping[str, str] = MappingProxyType(
    {
        "EvidenceDocument": "evidence_id",
        "CandidateClaim": "claim_id",
        "EvidenceValidationResult": "validation_id",
        "ClaimAdjudication": "adjudication_id",
        "AcceptedFactRevision": "fact_revision_id",
        "EligibilityVerdict": "verdict_id",
    }
)


@dataclass(frozen=True, slots=True)
class EligibilityVerdict:
    """Immutable eligibility verdict bound to compiled fact revisions and a TTL."""

    verdict_id: str
    organization_id: str
    campaign_id: str
    run_id: str
    stage_id: str
    subject_type: str
    subject_id: str
    revision: int
    disposition: EligibilityDisposition
    reason_codes: tuple[str, ...]
    fact_revision_ids: tuple[str, ...]
    ruleset_id: str
    ruleset_version: str
    verdict_receipt_id: str
    evaluated_at: datetime
    valid_until: datetime
    schema_version: str = "v1"
    policy_snapshot: Mapping[str, Any] | None = None
    supersedes_verdict_id: str | None = None


@dataclass(frozen=True, slots=True)
class StageArtifact:
    """Digest-pinned output artifact emitted by one stage of the provenance DAG."""

    artifact_id: str
    organization_id: str
    campaign_id: str
    run_id: str
    stage_id: str
    producing_stage_key: str
    artifact_type: str
    schema_version: str
    payload: Mapping[str, Any]
    payload_digest: str
    receipt_ids: tuple[str, ...]
    parent_artifact_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class EligibilitySubject:
    """Target subject selector with optional optimistic verdict/revision expectations."""

    subject_type: str
    subject_id: str
    expected_verdict_id: str | None = None
    expected_revision: int | None = None

    def __post_init__(self) -> None:
        if not self.subject_type or not self.subject_type.strip():
            raise ValueError("subject_type is required")
        if not self.subject_id or not self.subject_id.strip():
            raise ValueError("subject_id is required")


@dataclass(frozen=True, slots=True)
class RoleDAGValidation:
    """Pure verdict for one six-stage provenance DAG proof packet."""

    valid: bool
    reason_codes: tuple[str, ...]
    role_receipt_ids: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True, slots=True)
class EligibilityResolution:
    """Resolved current eligibility status for one subject at ``as_of``."""

    status: str
    reason_codes: tuple[str, ...]
    verdict_id: str | None
    subject_type: str
    subject_id: str
    revision: int | None
    ruleset_id: str | None
    ruleset_version: str | None
    evaluated_at: datetime | None
    valid_until: datetime | None
    verdict_receipt_id: str | None
    fact_revision_ids: tuple[str, ...]
    policy_snapshot: Mapping[str, Any] | None = None


def _canonical_value(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Decimal):
        return format(value.normalize(), "f")
    if isinstance(value, UUID):
        return str(value)
    if is_dataclass(value) and not isinstance(value, type):
        return _canonical_value(asdict(value))
    if isinstance(value, Mapping):
        return {str(k): _canonical_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical_value(item) for item in value]
    return value


def _sha256_canonical(value: Any) -> str:
    encoded = json.dumps(
        _canonical_value(value),
        ensure_ascii=True,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def canonical_record_binding(record: Any) -> dict[str, str]:
    """Return the canonical ``{record_type, record_id, record_digest}`` binding."""

    record_type = type(record).__name__
    if record_type not in _RECORD_ID_FIELD:
        raise ValueError(f"unsupported truth record type: {record_type}")
    id_field = _RECORD_ID_FIELD[record_type]
    record_id = str(getattr(record, id_field))
    return {
        "record_type": record_type,
        "record_id": record_id,
        "record_digest": _sha256_canonical(record),
    }


def derive_stage_artifact_id(
    *,
    organization_id: str,
    campaign_id: str,
    run_id: str,
    stage_id: str,
    producing_stage_key: str,
    artifact_type: str,
    schema_version: str,
    payload_digest: str,
    receipt_ids: tuple[str, ...],
) -> str:
    """Derive a deterministic UUIDv5 artifact identifier from its immutable header."""

    material = json.dumps(
        {
            "organization_id": organization_id,
            "campaign_id": campaign_id,
            "run_id": run_id,
            "stage_id": stage_id,
            "producing_stage_key": producing_stage_key,
            "artifact_type": artifact_type,
            "schema_version": schema_version,
            "payload_digest": payload_digest,
            "receipt_ids": list(receipt_ids),
        },
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    )
    return str(uuid5(RECEIPT_NAMESPACE, material))


def artifact_ref_projection(artifact: StageArtifact) -> dict[str, Any]:
    """Return the canonical artifact reference hashed into a receipt's ``output_digest``."""

    return {
        "artifact_id": artifact.artifact_id,
        "artifact_type": artifact.artifact_type,
        "schema_version": artifact.schema_version,
        "payload_digest": artifact.payload_digest,
        "producing_stage_key": artifact.producing_stage_key,
        "receipt_ids": list(artifact.receipt_ids),
    }


def compute_stage_output_digest(artifacts: Iterable[StageArtifact]) -> str:
    """Compute the canonical ``output_digest`` committed onto a stage's ``ComponentReceipt``."""

    refs = [artifact_ref_projection(a) for a in artifacts]
    return _sha256_canonical(refs)


def build_stage_artifact(
    *,
    organization_id: str,
    campaign_id: str,
    run_id: str,
    stage_id: str,
    producing_stage_key: str,
    artifact_type: str,
    records: Iterable[Any],
    receipt_ids: tuple[str, ...],
    parent_artifact_ids: tuple[str, ...] = (),
    schema_version: str = "v1",
    extra_payload: Mapping[str, Any] | None = None,
) -> StageArtifact:
    """Build a digest-pinned :class:`StageArtifact` carrying canonical record bindings."""

    bindings = sorted(
        (canonical_record_binding(record) for record in records),
        key=lambda item: (item["record_type"], item["record_id"]),
    )
    payload: dict[str, Any] = {"record_bindings": bindings}
    if extra_payload:
        payload.update(extra_payload)
    payload_digest = _sha256_canonical(payload)
    artifact_id = derive_stage_artifact_id(
        organization_id=organization_id,
        campaign_id=campaign_id,
        run_id=run_id,
        stage_id=stage_id,
        producing_stage_key=producing_stage_key,
        artifact_type=artifact_type,
        schema_version=schema_version,
        payload_digest=payload_digest,
        receipt_ids=receipt_ids,
    )
    return StageArtifact(
        artifact_id=artifact_id,
        organization_id=organization_id,
        campaign_id=campaign_id,
        run_id=run_id,
        stage_id=stage_id,
        producing_stage_key=producing_stage_key,
        artifact_type=artifact_type,
        schema_version=schema_version,
        payload=payload,
        payload_digest=payload_digest,
        receipt_ids=receipt_ids,
        parent_artifact_ids=parent_artifact_ids,
    )


def _has_cycle(parents_by_id: Mapping[str, tuple[str, ...]]) -> bool:
    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(node_id: str) -> bool:
        if node_id in visiting:
            return True
        if node_id in visited:
            return False
        visiting.add(node_id)
        for parent_id in parents_by_id.get(node_id, ()):
            if parent_id in parents_by_id and visit(parent_id):
                return True
        visiting.remove(node_id)
        visited.add(node_id)
        return False

    return any(visit(node_id) for node_id in parents_by_id)


def _is_ancestor(
    ancestor_id: str,
    descendant_id: str,
    parents_by_id: Mapping[str, tuple[str, ...]],
) -> bool:
    stack = list(parents_by_id.get(descendant_id, ()))
    seen: set[str] = set()
    while stack:
        current = stack.pop()
        if current == ancestor_id:
            return True
        if current in seen:
            continue
        seen.add(current)
        stack.extend(parents_by_id.get(current, ()))
    return False


def _fail(reason: str) -> RoleDAGValidation:
    return RoleDAGValidation(valid=False, reason_codes=(reason,), role_receipt_ids=())


def validate_role_dag_binding(
    *,
    organization_id: str,
    campaign_id: str,
    run_id: str,
    records: Iterable[Any],
    receipts: Iterable[ComponentReceipt],
    artifacts: Iterable[StageArtifact],
    required_roles: Iterable[str] = STAGE_ORDER,
) -> RoleDAGValidation:
    """Validate a six-stage semantic provenance DAG without external I/O."""

    record_list = tuple(records)
    receipt_list = tuple(receipts)
    artifact_list = tuple(artifacts)
    required = tuple(required_roles)

    if (
        not required
        or len(required) != len(set(required))
        or any(role not in ROLE_BINDING_SPECS for role in required)
    ):
        return _fail("lineage_proof_incomplete")

    records_by_role: dict[str, list[Any]] = {role: [] for role in required}
    for record in record_list:
        spec = _SPEC_BY_RECORD_TYPE.get(type(record).__name__)
        if spec is None:
            return _fail("lineage_record_role_invalid")
        if getattr(record, "organization_id", None) != organization_id:
            return _fail("lineage_scope_invalid")
        if spec.stage_key in records_by_role:
            records_by_role[spec.stage_key].append(record)

    if any(not records_by_role[role] for role in required):
        return _fail("lineage_proof_incomplete")

    receipts_by_id: dict[str, ComponentReceipt] = {}
    receipt_parents: dict[str, tuple[str, ...]] = {}
    for receipt in receipt_list:
        if receipt.receipt_id in receipts_by_id:
            return _fail("lineage_receipt_role_invalid")
        if (
            receipt.organization_id != organization_id
            or receipt.campaign_id != campaign_id
            or receipt.run_id != run_id
        ):
            return _fail("lineage_scope_invalid")
        receipts_by_id[receipt.receipt_id] = receipt
        receipt_parents[receipt.receipt_id] = receipt.parent_receipt_ids

    artifacts_by_id: dict[str, StageArtifact] = {}
    artifact_parents: dict[str, tuple[str, ...]] = {}
    artifacts_by_role: dict[str, list[StageArtifact]] = {role: [] for role in required}
    for artifact in artifact_list:
        if artifact.artifact_id in artifacts_by_id:
            return _fail("lineage_artifact_role_invalid")
        if (
            artifact.organization_id != organization_id
            or artifact.campaign_id != campaign_id
            or artifact.run_id != run_id
        ):
            return _fail("lineage_scope_invalid")
        artifacts_by_id[artifact.artifact_id] = artifact
        artifact_parents[artifact.artifact_id] = artifact.parent_artifact_ids
        if artifact.producing_stage_key in artifacts_by_role:
            artifacts_by_role[artifact.producing_stage_key].append(artifact)

    for node_id, parents in receipt_parents.items():
        if (
            len(parents) != len(set(parents))
            or node_id in parents
            or any(pid not in receipts_by_id for pid in parents)
        ):
            return _fail("lineage_parent_invalid")
    for node_id, parents in artifact_parents.items():
        if (
            len(parents) != len(set(parents))
            or node_id in parents
            or any(pid not in artifacts_by_id for pid in parents)
        ):
            return _fail("lineage_parent_invalid")
    if _has_cycle(receipt_parents) or _has_cycle(artifact_parents):
        return _fail("lineage_parent_invalid")

    role_receipts: dict[str, str] = {}
    role_artifacts: dict[str, tuple[str, ...]] = {}

    for role in required:
        spec = ROLE_BINDING_SPECS[role]
        role_records = records_by_role[role]
        role_outputs = artifacts_by_role[role]

        by_type: dict[str, list[StageArtifact]] = {t: [] for t in spec.artifact_types}
        for artifact in role_outputs:
            if artifact.artifact_type in by_type:
                by_type[artifact.artifact_type].append(artifact)
        if len(role_outputs) != len(spec.artifact_types) or any(
            len(by_type[t]) != 1 for t in spec.artifact_types
        ):
            return _fail("lineage_artifact_role_invalid")

        ordered_artifacts = [by_type[t][0] for t in spec.artifact_types]
        primary_stage_id = ordered_artifacts[0].stage_id
        expected_bindings = sorted(
            (canonical_record_binding(rec) for rec in role_records),
            key=lambda item: (item["record_type"], item["record_id"]),
        )

        main_receipt_id = ""
        for artifact in ordered_artifacts:
            if artifact.stage_id != primary_stage_id:
                return _fail("lineage_stage_mismatch")
            if len(artifact.receipt_ids) != 1:
                return _fail("lineage_artifact_receipt_invalid")
            if main_receipt_id and artifact.receipt_ids[0] != main_receipt_id:
                return _fail("lineage_artifact_receipt_invalid")
            main_receipt_id = artifact.receipt_ids[0]

            if artifact.payload_digest != _sha256_canonical(artifact.payload):
                return _fail("lineage_artifact_digest_invalid")
            expected_id = derive_stage_artifact_id(
                organization_id=artifact.organization_id,
                campaign_id=artifact.campaign_id,
                run_id=artifact.run_id,
                stage_id=artifact.stage_id,
                producing_stage_key=artifact.producing_stage_key,
                artifact_type=artifact.artifact_type,
                schema_version=artifact.schema_version,
                payload_digest=artifact.payload_digest,
                receipt_ids=artifact.receipt_ids,
            )
            if artifact.artifact_id != expected_id:
                return _fail("lineage_artifact_identity_invalid")

            bindings = artifact.payload.get("record_bindings")
            if not isinstance(bindings, list):
                return _fail("lineage_record_binding_invalid")
            if any(binding not in bindings for binding in expected_bindings):
                return _fail("lineage_record_binding_invalid")

        main_receipt = receipts_by_id.get(main_receipt_id)
        if main_receipt is None:
            return _fail("lineage_artifact_receipt_invalid")
        if (
            main_receipt.stage_id != primary_stage_id
            or main_receipt.component_id != role
            or main_receipt.status is not ReceiptStatus.SUCCEEDED
        ):
            return _fail("lineage_receipt_role_invalid")
        if main_receipt.output_digest != compute_stage_output_digest(ordered_artifacts):
            return _fail("lineage_output_digest_invalid")

        if spec.direct_receipt_field:
            for record in role_records:
                direct_id = str(getattr(record, spec.direct_receipt_field, ""))
                direct_receipt = receipts_by_id.get(direct_id)
                if (
                    direct_receipt is None
                    or direct_receipt.stage_id != primary_stage_id
                    or direct_receipt.component_id != role
                    or direct_receipt.status is not ReceiptStatus.SUCCEEDED
                ):
                    return _fail("lineage_receipt_role_invalid")
                if direct_id != main_receipt_id and direct_id not in receipt_parents.get(
                    main_receipt_id, ()
                ):
                    return _fail("lineage_receipt_role_invalid")

        role_receipts[role] = main_receipt_id
        role_artifacts[role] = tuple(a.artifact_id for a in ordered_artifacts)

    # Chronological monotonicity across every receipt parent edge.
    for child_id, parents in receipt_parents.items():
        child = receipts_by_id[child_id]
        for parent_id in parents:
            parent = receipts_by_id[parent_id]
            if parent.completed_at > child.started_at:
                return _fail("lineage_completion_order_invalid")

    # Causal DAG ancestry across consecutive stages.
    for role in required:
        predecessor = ROLE_BINDING_SPECS[role].predecessor_stage_key
        if predecessor is None or predecessor not in role_receipts:
            continue
        if not _is_ancestor(role_receipts[predecessor], role_receipts[role], receipt_parents):
            return _fail("lineage_parent_invalid")
        if any(
            not _is_ancestor(pred_art, cur_art, artifact_parents)
            for pred_art in role_artifacts[predecessor]
            for cur_art in role_artifacts[role]
        ):
            return _fail("lineage_parent_invalid")

    return RoleDAGValidation(
        valid=True,
        reason_codes=(),
        role_receipt_ids=tuple((role, role_receipts[role]) for role in required),
    )


def _resolution(
    verdict: EligibilityVerdict,
    *,
    status: str,
    reason_codes: tuple[str, ...],
    fact_revision_ids: tuple[str, ...] | None = None,
    verdict_receipt_id: str | None = None,
    keep_receipt_id: bool = True,
) -> EligibilityResolution:
    return EligibilityResolution(
        status=status,
        reason_codes=reason_codes,
        verdict_id=verdict.verdict_id,
        subject_type=verdict.subject_type,
        subject_id=verdict.subject_id,
        revision=verdict.revision,
        ruleset_id=verdict.ruleset_id or None,
        ruleset_version=verdict.ruleset_version or None,
        evaluated_at=verdict.evaluated_at,
        valid_until=verdict.valid_until,
        verdict_receipt_id=verdict.verdict_receipt_id if keep_receipt_id else verdict_receipt_id,
        fact_revision_ids=(
            verdict.fact_revision_ids if fact_revision_ids is None else fact_revision_ids
        ),
        policy_snapshot=dict(verdict.policy_snapshot) if verdict.policy_snapshot else None,
    )


def resolve_eligibility(
    *,
    organization_id: str,
    campaign_id: str,
    run_id: str,
    subject: EligibilitySubject,
    verdicts: Iterable[EligibilityVerdict],
    facts: Iterable[AcceptedFactRevision],
    claims: Iterable[CandidateClaim],
    validations: Iterable[EvidenceValidationResult],
    adjudications: Iterable[ClaimAdjudication],
    evidence: Iterable[EvidenceDocument],
    receipts: Iterable[ComponentReceipt],
    artifacts: Iterable[StageArtifact],
    as_of: datetime,
    invalidations: Iterable[FactInvalidation] = (),
) -> EligibilityResolution:
    """Resolve current eligibility for one subject with TTL, revision, and 6-stage DAG checks."""

    scoped_verdicts = [
        v
        for v in verdicts
        if v.organization_id == organization_id
        and v.campaign_id == campaign_id
        and v.run_id == run_id
        and v.subject_type == subject.subject_type
        and v.subject_id == subject.subject_id
    ]
    if not scoped_verdicts:
        return EligibilityResolution(
            status="missing",
            reason_codes=("eligibility_verdict_missing",),
            verdict_id=None,
            subject_type=subject.subject_type,
            subject_id=subject.subject_id,
            revision=None,
            ruleset_id=None,
            ruleset_version=None,
            evaluated_at=None,
            valid_until=None,
            verdict_receipt_id=None,
            fact_revision_ids=(),
            policy_snapshot=None,
        )

    scoped_verdicts.sort(key=lambda v: (v.revision, v.evaluated_at, v.verdict_id), reverse=True)
    newest = scoped_verdicts[0]

    # Optimistic concurrency / revision check.
    if (
        subject.expected_verdict_id is not None
        and subject.expected_verdict_id != newest.verdict_id
    ) or (
        subject.expected_revision is not None
        and subject.expected_revision != newest.revision
    ):
        return _resolution(
            newest,
            status="superseded",
            reason_codes=("eligibility_verdict_superseded",),
        )

    if newest.evaluated_at > as_of:
        return _resolution(
            newest,
            status="future_dated",
            reason_codes=("eligibility_verdict_future_dated",),
        )
    if newest.valid_until <= as_of:
        return _resolution(
            newest,
            status="stale",
            reason_codes=("eligibility_verdict_stale",),
        )
    if not all(
        (
            newest.schema_version,
            newest.revision > 0,
            newest.ruleset_id,
            newest.ruleset_version,
            newest.verdict_receipt_id,
        )
    ):
        return _resolution(
            newest,
            status="unversioned",
            reason_codes=("eligibility_verdict_unversioned",),
        )

    receipt_list = tuple(receipts)
    receipts_by_id = {r.receipt_id: r for r in receipt_list}
    verdict_receipt = receipts_by_id.get(newest.verdict_receipt_id)
    if verdict_receipt is None or verdict_receipt.status is not ReceiptStatus.SUCCEEDED:
        return _resolution(
            newest,
            status="invalid_fact",
            reason_codes=("verdict_receipt_invalid",),
            keep_receipt_id=False,
        )

    cited_ids = newest.fact_revision_ids
    if not cited_ids:
        return _resolution(
            newest,
            status="invalid_fact",
            reason_codes=("fact_citations_missing",),
            fact_revision_ids=(),
        )
    if len(cited_ids) != len(set(cited_ids)):
        return _resolution(
            newest,
            status="invalid_fact",
            reason_codes=("duplicate_fact_reference",),
            fact_revision_ids=(),
        )

    all_facts = tuple(facts)
    facts_by_id = {f.fact_revision_id: f for f in all_facts}
    newest_fact_by_key: dict[tuple[str, str, str], AcceptedFactRevision] = {}
    for fact in all_facts:
        if fact.organization_id != organization_id:
            continue
        k = (fact.subject_type, fact.subject_id, fact.field_key)
        prev = newest_fact_by_key.get(k)
        if prev is None or (fact.revision, fact.valid_from, fact.fact_revision_id) > (
            prev.revision,
            prev.valid_from,
            prev.fact_revision_id,
        ):
            newest_fact_by_key[k] = fact

    active_invalidations = {
        inv.fact_revision_id: inv
        for inv in invalidations
        if inv.organization_id == organization_id and inv.invalidated_at <= as_of
    }
    claims_by_id = {c.claim_id: c for c in claims}
    validations_by_id = {v.validation_id: v for v in validations}
    adjudications_by_id = {a.adjudication_id: a for a in adjudications}
    evidence_by_id = {e.evidence_id: e for e in evidence}

    reasons: list[str] = []
    cited_facts: list[AcceptedFactRevision] = []
    for fact_id in cited_ids:
        cited_fact = facts_by_id.get(fact_id)
        if cited_fact is None:
            reasons.append("fact_missing")
            continue
        cited_facts.append(cited_fact)
        if (
            cited_fact.organization_id != organization_id
            or cited_fact.subject_type != subject.subject_type
            or cited_fact.subject_id != subject.subject_id
        ):
            reasons.append("fact_subject_mismatch")
            continue
        newest_for_field = newest_fact_by_key.get(
            (cited_fact.subject_type, cited_fact.subject_id, cited_fact.field_key)
        )
        if (
            newest_for_field is None
            or newest_for_field.fact_revision_id != cited_fact.fact_revision_id
        ):
            reasons.append("fact_superseded")
            continue
        if cited_fact.valid_from > as_of:
            reasons.append("fact_future_dated")
            continue
        if cited_fact.valid_until <= as_of:
            reasons.append("fact_stale")
            continue
        if cited_fact.fact_revision_id in active_invalidations:
            reasons.append(active_invalidations[cited_fact.fact_revision_id].reason_code)
            continue

        claim = claims_by_id.get(cited_fact.claim_id)
        validation = validations_by_id.get(cited_fact.validation_id)
        adjudication = adjudications_by_id.get(cited_fact.adjudication_id)
        if (
            claim is None
            or validation is None
            or validation.claim_id != cited_fact.claim_id
            or validation.disposition is not ValidationDisposition.VALID
            or adjudication is None
            or adjudication.claim_id != cited_fact.claim_id
            or adjudication.validation_id != cited_fact.validation_id
            or not adjudication.validation_passed
            or adjudication.disposition is not AdjudicationDisposition.ACCEPTED
        ):
            reasons.append("lineage_incomplete")
            continue

        if any(
            (doc := evidence_by_id.get(eid)) is None
            or doc.subject_id != subject.subject_id
            or doc.observed_at > as_of
            or doc.valid_until <= as_of
            for eid in cited_fact.evidence_ids
        ):
            reasons.append("evidence_not_current")
            continue

    if reasons:
        return _resolution(
            newest,
            status="invalid_fact",
            reason_codes=tuple(dict.fromkeys(reasons)),
        )

    proof_claims = {c.claim_id: c for f in cited_facts if (c := claims_by_id.get(f.claim_id))}
    proof_vals = {
        v.validation_id: v for f in cited_facts if (v := validations_by_id.get(f.validation_id))
    }
    proof_adjs = {
        a.adjudication_id: a
        for f in cited_facts
        if (a := adjudications_by_id.get(f.adjudication_id))
    }
    proof_docs = {
        d.evidence_id: d
        for f in cited_facts
        for eid in f.evidence_ids
        if (d := evidence_by_id.get(eid))
    }
    proof_records: tuple[Any, ...] = (
        *proof_docs.values(),
        *proof_claims.values(),
        *proof_vals.values(),
        *proof_adjs.values(),
        *cited_facts,
        newest,
    )
    dag_check = validate_role_dag_binding(
        organization_id=organization_id,
        campaign_id=campaign_id,
        run_id=run_id,
        records=proof_records,
        receipts=receipt_list,
        artifacts=artifacts,
        required_roles=STAGE_ORDER,
    )
    if not dag_check.valid:
        return _resolution(
            newest,
            status="invalid_lineage",
            reason_codes=dag_check.reason_codes,
        )

    return _resolution(
        newest,
        status=_DISPOSITION_STATUS[newest.disposition],
        reason_codes=newest.reason_codes,
    )
