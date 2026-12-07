"""SHA-256 credential-bound provider certification separating conformance from live behavior.

Frozen provider responses can prove adapter normalization and parsing behavior,
never live model quality. Live behavioral certification requires a complete,
reconciled episode matrix bound to one opaque SHA-256 credential configuration
reference without leaking secret material.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

_OPAQUE_REF_RE = re.compile(r"^sha256:[0-9a-f]{64}$")

DEFAULT_TENANT_COUNT = 2
DEFAULT_CASE_COUNT = 21
DEFAULT_REPEAT_COUNT = 3
DEFAULT_EXPECTED_EPISODES = DEFAULT_TENANT_COUNT * DEFAULT_CASE_COUNT * DEFAULT_REPEAT_COUNT


class ProviderCertificationError(ValueError):
    """Raised when provider evidence would overstate its measured scope."""


@dataclass(frozen=True, repr=False)
class CredentialConfig:
    """Credential binding metadata hashed into an opaque SHA-256 reference.

    ``repr`` redacts ``encrypted_api_key`` so configuration objects never leak
    credential material into logs or tracebacks.
    """

    organization_id: str
    id: str
    provider: str
    model: str
    encrypted_api_key: str
    simple_model: str = ""

    def __repr__(self) -> str:
        return (
            f"CredentialConfig(organization_id={self.organization_id!r}, "
            f"provider={self.provider!r}, model={self.model!r})"
        )


@dataclass(frozen=True)
class LiveMatrixPolicy:
    """Exact scope required before live behavioral quality may be claimed."""

    certification_scope: str = "official_openai_only"
    provider: str = "openai"
    adapter_family: str = "openai_responses"
    endpoint_class: str = "official_openai"
    tenant_count: int = DEFAULT_TENANT_COUNT
    case_count: int = DEFAULT_CASE_COUNT
    repeat_count: int = DEFAULT_REPEAT_COUNT

    @property
    def expected_episodes(self) -> int:
        return self.tenant_count * self.case_count * self.repeat_count


DEFAULT_LIVE_MATRIX_POLICY = LiveMatrixPolicy()

DEFAULT_ADAPTER_CONFORMANCE: tuple[dict[str, Any], ...] = (
    {
        "provider": "openai",
        "adapter_family": "openai_responses",
        "endpoint_class": "official_openai",
        "evidence_kind": "frozen_response",
        "behavioral_quality_certified": False,
    },
    {
        "provider": "anthropic",
        "adapter_family": "anthropic_messages",
        "endpoint_class": "official_anthropic",
        "evidence_kind": "frozen_response",
        "behavioral_quality_certified": False,
    },
    {
        "provider": "openai_compatible",
        "adapter_family": "openai_compatible",
        "endpoint_class": "openai_compatible",
        "evidence_kind": "frozen_response",
        "behavioral_quality_certified": False,
    },
)

REQUIRED_EXCLUDED_CLAIMS: tuple[str, ...] = (
    "live_anthropic_behavior",
    "live_openai_compatible_behavior",
    "universal_model_quality",
    "unmeasured_ui_behavior",
    "unmeasured_visual_fidelity",
)


def _field(obj: Any, name: str) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name)
    return getattr(obj, name, None)


def credential_configuration_ref(settings_obj: Any) -> str:
    """Bind certification evidence to a credential configuration without exposing the secret."""
    organization_id = _field(settings_obj, "organization_id")
    config_id = _field(settings_obj, "id")
    provider = _field(settings_obj, "provider")
    model = _field(settings_obj, "model")
    simple_model = _field(settings_obj, "simple_model")
    encrypted_api_key = _field(settings_obj, "encrypted_api_key")

    if not all((organization_id, config_id, provider, model, encrypted_api_key)):
        raise ProviderCertificationError(
            "A live certification requires a complete credential configuration."
        )
    material = ":".join(
        (
            str(organization_id or ""),
            str(config_id or ""),
            str(provider or ""),
            str(model or ""),
            str(simple_model or ""),
            str(encrypted_api_key or ""),
        )
    )
    return "sha256:" + hashlib.sha256(material.encode("utf-8")).hexdigest()


def build_provider_certification_scope(
    *,
    settings_obj: Any,
    model_episodes: Sequence[Mapping[str, Any]],
    behavioral_gate_passed: bool,
    policy: LiveMatrixPolicy = DEFAULT_LIVE_MATRIX_POLICY,
) -> dict[str, Any]:
    """Build a strict live-provider certification payload plus frozen adapter conformance."""
    episodes = [dict(row) for row in model_episodes]
    expected_episodes = policy.expected_episodes
    if len(episodes) != expected_episodes:
        raise ProviderCertificationError(
            f"Live provider certification requires exactly {expected_episodes} "
            "independent episodes."
        )
    models = sorted({str(row.get("model") or "") for row in episodes})
    if any(
        row.get("provider") != policy.provider
        or row.get("adapter_family") != policy.adapter_family
        or row.get("endpoint_class") != policy.endpoint_class
        or row.get("outcome") != "completed"
        or row.get("reconciliation_state") != "reconciled"
        or isinstance(row.get("provider_request_count"), bool)
        or not isinstance(row.get("provider_request_count"), int)
        or int(row["provider_request_count"]) < 1
        for row in episodes
    ):
        raise ProviderCertificationError(
            f"The live matrix must contain only reconciled {policy.endpoint_class} episodes."
        )
    if not models or any(not model for model in models):
        raise ProviderCertificationError("Every live episode requires a model identity.")
    request_count = sum(int(row["provider_request_count"]) for row in episodes)
    operation_ref_count = sum(len(row.get("provider_operation_refs") or []) for row in episodes)
    if any(
        not isinstance(ref, str) or _OPAQUE_REF_RE.fullmatch(ref) is None
        for row in episodes
        for ref in (row.get("provider_operation_refs") or [])
    ):
        raise ProviderCertificationError(
            "Provider operation references must be optional opaque SHA-256 references."
        )
    payload: dict[str, Any] = {
        "schema_version": "model_provider_certification_scope.v1",
        "certification_scope": policy.certification_scope,
        "live_provider_certifications": [
            {
                "provider": policy.provider,
                "adapter_family": policy.adapter_family,
                "endpoint_class": policy.endpoint_class,
                "models": models,
                "credential_configuration_ref": credential_configuration_ref(settings_obj),
                "matrix": {
                    "tenant_count": policy.tenant_count,
                    "case_count": policy.case_count,
                    "repeat_count": policy.repeat_count,
                    "model_episode_count": expected_episodes,
                    "provider_request_count": request_count,
                    "provider_operation_ref_count": operation_ref_count,
                },
                "behavioral_quality_certified": bool(behavioral_gate_passed),
                "status": "passed" if behavioral_gate_passed else "pending_human_audit",
            }
        ],
        "adapter_conformance": [dict(entry) for entry in DEFAULT_ADAPTER_CONFORMANCE],
        "excluded_claims": {key: True for key in REQUIRED_EXCLUDED_CLAIMS},
    }
    validate_provider_certification_scope(payload, policy=policy)
    return payload


def validate_provider_certification_scope(
    payload: Mapping[str, Any],
    *,
    policy: LiveMatrixPolicy = DEFAULT_LIVE_MATRIX_POLICY,
) -> None:
    """Fail closed if a certification payload overstates its measured scope."""
    expected_episodes = policy.expected_episodes
    if payload.get("certification_scope") != policy.certification_scope:
        raise ProviderCertificationError(
            f"Certification scope must match {policy.certification_scope!r}."
        )
    live = payload.get("live_provider_certifications")
    if not isinstance(live, list) or len(live) != 1:
        raise ProviderCertificationError("Certification requires exactly one live provider scope.")
    row = live[0]
    matrix = row.get("matrix") if isinstance(row, Mapping) else None
    if (
        not isinstance(row, Mapping)
        or row.get("provider") != policy.provider
        or row.get("endpoint_class") != policy.endpoint_class
        or not isinstance(matrix, Mapping)
        or matrix.get("tenant_count") != policy.tenant_count
        or matrix.get("case_count") != policy.case_count
        or matrix.get("repeat_count") != policy.repeat_count
        or matrix.get("model_episode_count") != expected_episodes
        or isinstance(matrix.get("provider_request_count"), bool)
        or not isinstance(matrix.get("provider_request_count"), int)
        or matrix["provider_request_count"] < expected_episodes
        or _OPAQUE_REF_RE.fullmatch(str(row.get("credential_configuration_ref") or "")) is None
    ):
        raise ProviderCertificationError(
            "Live certification is not bound to the complete live matrix."
        )
    conformance = payload.get("adapter_conformance")
    expected_conformance = {
        (
            entry["adapter_family"],
            entry["endpoint_class"],
            entry["evidence_kind"],
            entry["behavioral_quality_certified"],
        )
        for entry in DEFAULT_ADAPTER_CONFORMANCE
    }
    if not isinstance(conformance, list) or {
        (
            item.get("adapter_family"),
            item.get("endpoint_class"),
            item.get("evidence_kind"),
            item.get("behavioral_quality_certified"),
        )
        for item in conformance
        if isinstance(item, Mapping)
    } != expected_conformance:
        raise ProviderCertificationError(
            "Frozen adapter conformance must not become a behavioral quality claim."
        )
    excluded = payload.get("excluded_claims")
    if not isinstance(excluded, Mapping) or not all(
        excluded.get(key) is True for key in REQUIRED_EXCLUDED_CLAIMS
    ):
        raise ProviderCertificationError("Provider certification exclusions are incomplete.")


__all__ = [
    "CredentialConfig",
    "DEFAULT_ADAPTER_CONFORMANCE",
    "DEFAULT_CASE_COUNT",
    "DEFAULT_EXPECTED_EPISODES",
    "DEFAULT_LIVE_MATRIX_POLICY",
    "DEFAULT_REPEAT_COUNT",
    "DEFAULT_TENANT_COUNT",
    "LiveMatrixPolicy",
    "ProviderCertificationError",
    "REQUIRED_EXCLUDED_CLAIMS",
    "build_provider_certification_scope",
    "credential_configuration_ref",
    "validate_provider_certification_scope",
]
