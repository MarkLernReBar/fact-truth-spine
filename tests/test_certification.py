"""Tests for SHA-256 credential-bound provider certification scope."""

from __future__ import annotations

import pytest

from fact_truth_spine.certification import (
    CredentialConfig,
    ProviderCertificationError,
    build_provider_certification_scope,
    credential_configuration_ref,
    validate_provider_certification_scope,
)


def _settings() -> CredentialConfig:
    return CredentialConfig(
        organization_id="org-acme-001",
        id="cred-cfg-001",
        provider="openai",
        model="gpt-4.1",
        simple_model="gpt-4.1-mini",
        encrypted_api_key="enc:v1:not-a-raw-secret",
    )


def _episodes(
    *,
    provider: str = "openai",
    endpoint_class: str = "official_openai",
    count: int = 126,
) -> list[dict[str, object]]:
    adapter_family = (
        "openai_responses" if endpoint_class == "official_openai" else "anthropic_messages"
    )
    return [
        {
            "provider": provider,
            "adapter_family": adapter_family,
            "endpoint_class": endpoint_class,
            "model": "gpt-4.1" if idx % 2 else "gpt-4.1-mini",
            "provider_request_count": 1 + (idx % 2),
            "provider_operation_refs": [],
            "outcome": "completed",
            "reconciliation_state": "reconciled",
        }
        for idx in range(count)
    ]


def test_certification_separates_live_quality_from_frozen_adapter_conformance() -> None:
    cfg = _settings()
    assert "enc:v1:not-a-raw-secret" not in repr(cfg)
    ref = credential_configuration_ref(cfg)
    assert ref.startswith("sha256:") and len(ref) == 71

    payload = build_provider_certification_scope(
        settings_obj=cfg,
        model_episodes=_episodes(),
        behavioral_gate_passed=True,
    )
    assert payload["certification_scope"] == "official_openai_only"
    live = payload["live_provider_certifications"][0]
    assert live["credential_configuration_ref"] == ref
    assert live["behavioral_quality_certified"] is True
    assert live["matrix"] == {
        "tenant_count": 2,
        "case_count": 21,
        "repeat_count": 3,
        "model_episode_count": 126,
        "provider_request_count": 189,
        "provider_operation_ref_count": 0,
    }
    assert all(
        row["behavioral_quality_certified"] is False for row in payload["adapter_conformance"]
    )
    assert "enc:v1:not-a-raw-secret" not in repr(payload)


def test_incomplete_credential_config_is_refused() -> None:
    with pytest.raises(ProviderCertificationError):
        credential_configuration_ref({"organization_id": "org-1", "provider": "openai"})


@pytest.mark.parametrize(
    "episodes",
    [
        _episodes(count=125),
        _episodes(provider="anthropic", endpoint_class="official_anthropic"),
        [{**row, "provider_request_count": 0} for row in _episodes()],
        [{**row, "provider_operation_refs": ["not-a-sha256-ref"]} for row in _episodes()],
    ],
)
def test_incomplete_or_non_matching_matrix_is_refused(episodes: list[dict[str, object]]) -> None:
    with pytest.raises(ProviderCertificationError):
        build_provider_certification_scope(
            settings_obj=_settings(),
            model_episodes=episodes,
            behavioral_gate_passed=False,
        )


def test_frozen_adapter_conformance_cannot_be_promoted_to_behavioral_quality() -> None:
    payload = build_provider_certification_scope(
        settings_obj=_settings(),
        model_episodes=_episodes(),
        behavioral_gate_passed=False,
    )
    payload["adapter_conformance"][1]["behavioral_quality_certified"] = True

    with pytest.raises(ProviderCertificationError, match="behavioral quality"):
        validate_provider_certification_scope(payload)
