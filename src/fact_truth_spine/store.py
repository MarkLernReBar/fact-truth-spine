"""Persistence-neutral reference stores (in-memory and SQLite) for the truth spine.

Both implementations enforce append-only immutability, idempotent receipt replay,
conflicting-payload rejection, receipt-spine lineage verification, and fail-closed
current-fact selection via :func:`~fact_truth_spine.contracts.select_current_fact`.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime
from decimal import Decimal
from typing import Any, Protocol

from .contracts import (
    AcceptedFactRevision,
    ComponentReceipt,
    EvidenceDocument,
    FactInvalidation,
    ModelInvocationMetadata,
    ResolvedEvidenceSpan,
    select_current_fact,
    validate_receipt_spine,
)
from .types import PiiClass, ReceiptStatus, SpineContractError


class TruthSpineStore(Protocol):
    """Persistence contract for documents, receipts, fact revisions, and invalidations."""

    def save_document(self, document: EvidenceDocument) -> None: ...

    def get_document(self, evidence_id: str) -> EvidenceDocument | None: ...

    def append_receipt(self, receipt: ComponentReceipt) -> None: ...

    def list_receipts(
        self, *, organization_id: str | None = None
    ) -> tuple[ComponentReceipt, ...]: ...

    def save_fact_revision(self, fact: AcceptedFactRevision) -> None: ...

    def append_invalidation(self, invalidation: FactInvalidation) -> None: ...

    def current_fact(
        self,
        *,
        organization_id: str,
        subject_type: str,
        subject_id: str,
        field_key: str,
        as_of: datetime,
    ) -> AcceptedFactRevision | None: ...

    def verify_receipt_spine(self, *, organization_id: str | None = None) -> None: ...


class InMemoryTruthSpineStore:
    """Thread-safe in-memory reference spine store."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._documents: dict[str, EvidenceDocument] = {}
        self._receipts: dict[str, ComponentReceipt] = {}
        self._receipts_by_key: dict[str, ComponentReceipt] = {}
        self._facts: dict[str, AcceptedFactRevision] = {}
        self._invalidations: dict[str, FactInvalidation] = {}

    def save_document(self, document: EvidenceDocument) -> None:
        with self._lock:
            existing = self._documents.get(document.evidence_id)
            if existing is not None and existing != document:
                raise SpineContractError("evidence document id has conflicting payload")
            self._documents[document.evidence_id] = document

    def get_document(self, evidence_id: str) -> EvidenceDocument | None:
        with self._lock:
            return self._documents.get(evidence_id)

    def append_receipt(self, receipt: ComponentReceipt) -> None:
        with self._lock:
            existing_id = self._receipts.get(receipt.receipt_id)
            if existing_id is not None and existing_id != receipt:
                raise SpineContractError("receipt id has conflicting payloads")
            existing_key = self._receipts_by_key.get(receipt.idempotency_key)
            if existing_key is not None and existing_key != receipt:
                raise SpineContractError("idempotency key has conflicting receipt payloads")
            self._receipts[receipt.receipt_id] = receipt
            self._receipts_by_key[receipt.idempotency_key] = receipt

    def list_receipts(self, *, organization_id: str | None = None) -> tuple[ComponentReceipt, ...]:
        with self._lock:
            rows = list(self._receipts.values())
        if organization_id is not None:
            rows = [r for r in rows if r.organization_id == organization_id]
        return tuple(rows)

    def save_fact_revision(self, fact: AcceptedFactRevision) -> None:
        with self._lock:
            existing = self._facts.get(fact.fact_revision_id)
            if existing is not None and existing != fact:
                raise SpineContractError("fact revision id has conflicting payload")
            self._facts[fact.fact_revision_id] = fact

    def append_invalidation(self, invalidation: FactInvalidation) -> None:
        with self._lock:
            existing = self._invalidations.get(invalidation.invalidation_id)
            if existing is not None and existing != invalidation:
                raise SpineContractError("invalidation id has conflicting payload")
            self._invalidations[invalidation.invalidation_id] = invalidation

    def current_fact(
        self,
        *,
        organization_id: str,
        subject_type: str,
        subject_id: str,
        field_key: str,
        as_of: datetime,
    ) -> AcceptedFactRevision | None:
        with self._lock:
            facts = tuple(self._facts.values())
            invalidations = tuple(self._invalidations.values())
        return select_current_fact(
            facts,
            invalidations,
            organization_id=organization_id,
            subject_type=subject_type,
            subject_id=subject_id,
            field_key=field_key,
            as_of=as_of,
        )

    def verify_receipt_spine(self, *, organization_id: str | None = None) -> None:
        validate_receipt_spine(self.list_receipts(organization_id=organization_id))


def _encode_dt(value: datetime) -> str:
    return value.isoformat()


def _decode_dt(value: str) -> datetime:
    return datetime.fromisoformat(value)


def _encode_model_invocation(meta: ModelInvocationMetadata | None) -> dict[str, Any] | None:
    if meta is None:
        return None
    return {
        "trace_id": meta.trace_id,
        "provider": meta.provider,
        "adapter_family": meta.adapter_family,
        "endpoint_class": meta.endpoint_class,
        "model": meta.model,
        "task_class": meta.task_class,
        "pricing_authority": meta.pricing_authority,
        "pricing_version": meta.pricing_version,
        "prompt_digest": meta.prompt_digest,
        "response_digest": meta.response_digest,
        "input_tokens": meta.input_tokens,
        "cached_input_tokens": meta.cached_input_tokens,
        "output_tokens": meta.output_tokens,
        "reasoning_tokens": meta.reasoning_tokens,
        "tool_call_count": meta.tool_call_count,
        "provider_request_count": meta.provider_request_count,
        "provider_operation_refs": list(meta.provider_operation_refs),
        "latency_ms": meta.latency_ms,
        "cost_usd": str(meta.cost_usd),
        "outcome": meta.outcome,
        "reconciliation_state": meta.reconciliation_state,
        "schema_version": meta.schema_version,
    }


def _decode_model_invocation(data: dict[str, Any] | None) -> ModelInvocationMetadata | None:
    if data is None:
        return None
    return ModelInvocationMetadata(
        trace_id=data["trace_id"],
        provider=data["provider"],
        adapter_family=data["adapter_family"],
        endpoint_class=data["endpoint_class"],
        model=data["model"],
        task_class=data["task_class"],
        pricing_authority=data["pricing_authority"],
        pricing_version=data["pricing_version"],
        prompt_digest=data["prompt_digest"],
        response_digest=data["response_digest"],
        input_tokens=int(data["input_tokens"]),
        cached_input_tokens=int(data["cached_input_tokens"]),
        output_tokens=int(data["output_tokens"]),
        reasoning_tokens=int(data["reasoning_tokens"]),
        tool_call_count=int(data["tool_call_count"]),
        provider_request_count=int(data["provider_request_count"]),
        provider_operation_refs=tuple(data["provider_operation_refs"]),
        latency_ms=int(data["latency_ms"]),
        cost_usd=Decimal(data["cost_usd"]),
        outcome=data["outcome"],
        reconciliation_state=data["reconciliation_state"],
        schema_version=data["schema_version"],
    )


class SQLiteTruthSpineStore:
    """Zero-dependency SQLite reference store preserving exact truth-spine contracts."""

    def __init__(self, path: str = ":memory:") -> None:
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS evidence_documents (
                evidence_id TEXT PRIMARY KEY,
                organization_id TEXT NOT NULL,
                payload_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS component_receipts (
                receipt_id TEXT PRIMARY KEY,
                idempotency_key TEXT UNIQUE NOT NULL,
                organization_id TEXT NOT NULL,
                payload_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS accepted_facts (
                fact_revision_id TEXT PRIMARY KEY,
                organization_id TEXT NOT NULL,
                subject_type TEXT NOT NULL,
                subject_id TEXT NOT NULL,
                field_key TEXT NOT NULL,
                payload_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS fact_invalidations (
                invalidation_id TEXT PRIMARY KEY,
                organization_id TEXT NOT NULL,
                fact_revision_id TEXT NOT NULL,
                payload_json TEXT NOT NULL
            );
            """
        )
        self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @staticmethod
    def _encode_document(doc: EvidenceDocument) -> str:
        return json.dumps(
            {
                "evidence_id": doc.evidence_id,
                "organization_id": doc.organization_id,
                "subject_id": doc.subject_id,
                "source_type": doc.source_type,
                "source_locator": doc.source_locator,
                "content_hash": doc.content_hash,
                "source_receipt_id": doc.source_receipt_id,
                "observed_at": _encode_dt(doc.observed_at),
                "retrieved_at": _encode_dt(doc.retrieved_at),
                "valid_until": _encode_dt(doc.valid_until),
                "retention_until": _encode_dt(doc.retention_until),
                "resolved_spans": [
                    {"source_locator": s.source_locator, "quote_hash": s.quote_hash}
                    for s in doc.resolved_spans
                ],
                "pii_class": doc.pii_class.value,
                "schema_version": doc.schema_version,
            },
            sort_keys=True,
            separators=(",", ":"),
        )

    @staticmethod
    def _decode_document(raw: str) -> EvidenceDocument:
        d = json.loads(raw)
        return EvidenceDocument(
            evidence_id=d["evidence_id"],
            organization_id=d["organization_id"],
            subject_id=d["subject_id"],
            source_type=d["source_type"],
            source_locator=d["source_locator"],
            content_hash=d["content_hash"],
            source_receipt_id=d["source_receipt_id"],
            observed_at=_decode_dt(d["observed_at"]),
            retrieved_at=_decode_dt(d["retrieved_at"]),
            valid_until=_decode_dt(d["valid_until"]),
            retention_until=_decode_dt(d["retention_until"]),
            resolved_spans=tuple(
                ResolvedEvidenceSpan(
                    source_locator=s["source_locator"], quote_hash=s["quote_hash"]
                )
                for s in d["resolved_spans"]
            ),
            pii_class=PiiClass(d["pii_class"]),
            schema_version=d["schema_version"],
        )

    @staticmethod
    def _encode_receipt(r: ComponentReceipt) -> str:
        return json.dumps(
            {
                "receipt_id": r.receipt_id,
                "organization_id": r.organization_id,
                "campaign_id": r.campaign_id,
                "run_id": r.run_id,
                "stage_id": r.stage_id,
                "component_id": r.component_id,
                "attempt": r.attempt,
                "idempotency_key": r.idempotency_key,
                "status": r.status.value,
                "input_digest": r.input_digest,
                "output_digest": r.output_digest,
                "failure_code": r.failure_code,
                "started_at": _encode_dt(r.started_at),
                "completed_at": _encode_dt(r.completed_at),
                "latency_ms": r.latency_ms,
                "cost_usd": str(r.cost_usd),
                "parent_receipt_ids": list(r.parent_receipt_ids),
                "schema_version": r.schema_version,
                "model_invocation": _encode_model_invocation(r.model_invocation),
            },
            sort_keys=True,
            separators=(",", ":"),
        )

    @staticmethod
    def _decode_receipt(raw: str) -> ComponentReceipt:
        d = json.loads(raw)
        return ComponentReceipt(
            receipt_id=d["receipt_id"],
            organization_id=d["organization_id"],
            campaign_id=d["campaign_id"],
            run_id=d["run_id"],
            stage_id=d["stage_id"],
            component_id=d["component_id"],
            attempt=int(d["attempt"]),
            idempotency_key=d["idempotency_key"],
            status=ReceiptStatus(d["status"]),
            input_digest=d["input_digest"],
            output_digest=d["output_digest"],
            failure_code=d["failure_code"],
            started_at=_decode_dt(d["started_at"]),
            completed_at=_decode_dt(d["completed_at"]),
            latency_ms=int(d["latency_ms"]),
            cost_usd=Decimal(d["cost_usd"]),
            parent_receipt_ids=tuple(d["parent_receipt_ids"]),
            schema_version=d["schema_version"],
            model_invocation=_decode_model_invocation(d["model_invocation"]),
        )

    @staticmethod
    def _encode_fact(f: AcceptedFactRevision) -> str:
        return json.dumps(
            {
                "fact_revision_id": f.fact_revision_id,
                "organization_id": f.organization_id,
                "subject_type": f.subject_type,
                "subject_id": f.subject_id,
                "field_key": f.field_key,
                "value": f.value,
                "revision": f.revision,
                "claim_id": f.claim_id,
                "validation_id": f.validation_id,
                "adjudication_id": f.adjudication_id,
                "source_receipt_ids": list(f.source_receipt_ids),
                "evidence_ids": list(f.evidence_ids),
                "valid_from": _encode_dt(f.valid_from),
                "valid_until": _encode_dt(f.valid_until),
                "retention_until": _encode_dt(f.retention_until),
                "pii_class": f.pii_class.value,
                "supersedes_revision_id": f.supersedes_revision_id,
                "schema_version": f.schema_version,
                "value_type": f.value_type,
                "unit": f.unit,
                "freshness_days": f.freshness_days,
                "field_contract_id": f.field_contract_id,
                "field_contract_version": f.field_contract_version,
                "policy_id": f.policy_id,
                "policy_version": f.policy_version,
            },
            sort_keys=True,
            separators=(",", ":"),
        )

    @staticmethod
    def _decode_fact(raw: str) -> AcceptedFactRevision:
        d = json.loads(raw)
        return AcceptedFactRevision(
            fact_revision_id=d["fact_revision_id"],
            organization_id=d["organization_id"],
            subject_type=d["subject_type"],
            subject_id=d["subject_id"],
            field_key=d["field_key"],
            value=d["value"],
            revision=int(d["revision"]),
            claim_id=d["claim_id"],
            validation_id=d["validation_id"],
            adjudication_id=d["adjudication_id"],
            source_receipt_ids=tuple(d["source_receipt_ids"]),
            evidence_ids=tuple(d["evidence_ids"]),
            valid_from=_decode_dt(d["valid_from"]),
            valid_until=_decode_dt(d["valid_until"]),
            retention_until=_decode_dt(d["retention_until"]),
            pii_class=PiiClass(d["pii_class"]),
            supersedes_revision_id=d["supersedes_revision_id"],
            schema_version=d["schema_version"],
            value_type=d["value_type"],
            unit=d["unit"],
            freshness_days=int(d["freshness_days"]),
            field_contract_id=d["field_contract_id"],
            field_contract_version=d["field_contract_version"],
            policy_id=d["policy_id"],
            policy_version=d["policy_version"],
        )

    @staticmethod
    def _encode_invalidation(inv: FactInvalidation) -> str:
        return json.dumps(
            {
                "invalidation_id": inv.invalidation_id,
                "organization_id": inv.organization_id,
                "fact_revision_id": inv.fact_revision_id,
                "reason_code": inv.reason_code,
                "invalidation_receipt_id": inv.invalidation_receipt_id,
                "invalidated_at": _encode_dt(inv.invalidated_at),
                "schema_version": inv.schema_version,
            },
            sort_keys=True,
            separators=(",", ":"),
        )

    @staticmethod
    def _decode_invalidation(raw: str) -> FactInvalidation:
        d = json.loads(raw)
        return FactInvalidation(
            invalidation_id=d["invalidation_id"],
            organization_id=d["organization_id"],
            fact_revision_id=d["fact_revision_id"],
            reason_code=d["reason_code"],
            invalidation_receipt_id=d["invalidation_receipt_id"],
            invalidated_at=_decode_dt(d["invalidated_at"]),
            schema_version=d["schema_version"],
        )

    def save_document(self, document: EvidenceDocument) -> None:
        encoded = self._encode_document(document)
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json FROM evidence_documents WHERE evidence_id = ?",
                (document.evidence_id,),
            ).fetchone()
            if row is not None:
                if row[0] != encoded:
                    raise SpineContractError("evidence document id has conflicting payload")
                return
            self._conn.execute(
                "INSERT INTO evidence_documents (evidence_id, organization_id, payload_json) "
                "VALUES (?, ?, ?)",
                (document.evidence_id, document.organization_id, encoded),
            )
            self._conn.commit()

    def get_document(self, evidence_id: str) -> EvidenceDocument | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json FROM evidence_documents WHERE evidence_id = ?",
                (evidence_id,),
            ).fetchone()
        return self._decode_document(row[0]) if row is not None else None

    def append_receipt(self, receipt: ComponentReceipt) -> None:
        encoded = self._encode_receipt(receipt)
        with self._lock:
            by_id = self._conn.execute(
                "SELECT payload_json FROM component_receipts WHERE receipt_id = ?",
                (receipt.receipt_id,),
            ).fetchone()
            if by_id is not None:
                if by_id[0] != encoded:
                    raise SpineContractError("receipt id has conflicting payloads")
                return
            by_key = self._conn.execute(
                "SELECT payload_json FROM component_receipts WHERE idempotency_key = ?",
                (receipt.idempotency_key,),
            ).fetchone()
            if by_key is not None:
                if by_key[0] != encoded:
                    raise SpineContractError("idempotency key has conflicting receipt payloads")
                return
            self._conn.execute(
                "INSERT INTO component_receipts "
                "(receipt_id, idempotency_key, organization_id, payload_json) "
                "VALUES (?, ?, ?, ?)",
                (receipt.receipt_id, receipt.idempotency_key, receipt.organization_id, encoded),
            )
            self._conn.commit()

    def list_receipts(self, *, organization_id: str | None = None) -> tuple[ComponentReceipt, ...]:
        with self._lock:
            if organization_id is None:
                rows = self._conn.execute("SELECT payload_json FROM component_receipts").fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT payload_json FROM component_receipts WHERE organization_id = ?",
                    (organization_id,),
                ).fetchall()
        return tuple(self._decode_receipt(r[0]) for r in rows)

    def save_fact_revision(self, fact: AcceptedFactRevision) -> None:
        encoded = self._encode_fact(fact)
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json FROM accepted_facts WHERE fact_revision_id = ?",
                (fact.fact_revision_id,),
            ).fetchone()
            if row is not None:
                if row[0] != encoded:
                    raise SpineContractError("fact revision id has conflicting payload")
                return
            self._conn.execute(
                "INSERT INTO accepted_facts "
                "(fact_revision_id, organization_id, subject_type, subject_id, field_key, "
                "payload_json) VALUES (?, ?, ?, ?, ?, ?)",
                (
                    fact.fact_revision_id,
                    fact.organization_id,
                    fact.subject_type,
                    fact.subject_id,
                    fact.field_key,
                    encoded,
                ),
            )
            self._conn.commit()

    def append_invalidation(self, invalidation: FactInvalidation) -> None:
        encoded = self._encode_invalidation(invalidation)
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json FROM fact_invalidations WHERE invalidation_id = ?",
                (invalidation.invalidation_id,),
            ).fetchone()
            if row is not None:
                if row[0] != encoded:
                    raise SpineContractError("invalidation id has conflicting payload")
                return
            self._conn.execute(
                "INSERT INTO fact_invalidations "
                "(invalidation_id, organization_id, fact_revision_id, payload_json) "
                "VALUES (?, ?, ?, ?)",
                (
                    invalidation.invalidation_id,
                    invalidation.organization_id,
                    invalidation.fact_revision_id,
                    encoded,
                ),
            )
            self._conn.commit()

    def current_fact(
        self,
        *,
        organization_id: str,
        subject_type: str,
        subject_id: str,
        field_key: str,
        as_of: datetime,
    ) -> AcceptedFactRevision | None:
        with self._lock:
            fact_rows = self._conn.execute(
                "SELECT payload_json FROM accepted_facts "
                "WHERE organization_id = ? AND subject_type = ? "
                "AND subject_id = ? AND field_key = ?",
                (organization_id, subject_type, subject_id, field_key),
            ).fetchall()
            inv_rows = self._conn.execute(
                "SELECT payload_json FROM fact_invalidations WHERE organization_id = ?",
                (organization_id,),
            ).fetchall()
        facts = tuple(self._decode_fact(r[0]) for r in fact_rows)
        invalidations = tuple(self._decode_invalidation(r[0]) for r in inv_rows)
        return select_current_fact(
            facts,
            invalidations,
            organization_id=organization_id,
            subject_type=subject_type,
            subject_id=subject_id,
            field_key=field_key,
            as_of=as_of,
        )

    def verify_receipt_spine(self, *, organization_id: str | None = None) -> None:
        validate_receipt_spine(self.list_receipts(organization_id=organization_id))


__all__ = [
    "InMemoryTruthSpineStore",
    "SQLiteTruthSpineStore",
    "TruthSpineStore",
]
