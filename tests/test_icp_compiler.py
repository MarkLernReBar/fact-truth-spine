"""Tests for the three-layer deterministic ICP compiler."""

from __future__ import annotations

import pytest

from fact_truth_spine.icp_compiler import (
    LAYER_COMPILED_DEFAULT,
    LAYER_USER_OVERRIDE,
    STATUS_COMPILED,
    STATUS_NO_BLUEPRINT,
    STATUS_NOT_COMPILED,
    BlueprintValidationError,
    NoBlueprintError,
    OverrideValidationError,
    ThreeLayerIcpCompiler,
)


class TestThreeLayerIcpCompiler:
    def test_idempotent_compile_and_surviving_path_keyed_user_overrides(self) -> None:
        compiler = ThreeLayerIcpCompiler(workspace_id="ws-1")
        assert compiler.rules_preview()["status"] == STATUS_NO_BLUEPRINT
        with pytest.raises(NoBlueprintError):
            compiler.compile()

        compiler.save_blueprint(
            {
                "name": "Mid-Market Industrial",
                "firmographics": {
                    "target_industries": ["Manufacturing", "Logistics"],
                    "employee_min": 50,
                    "employee_max": 500,
                },
                "geography": {"states": ["tx", "oh"]},
                "technology": {"platforms": ["NetSuite", "SAP"]},
                "readiness": {"min_score": 70, "require_evidence": True},
            }
        )
        assert compiler.rules_preview()["status"] == STATUS_NOT_COMPILED

        art1, created1 = compiler.compile()
        assert created1 is True
        assert art1.version == 1

        # Recompiling unchanged blueprint is idempotent.
        art1_again, created_again = compiler.compile()
        assert created_again is False
        assert art1_again.version == 1

        # Set a path-keyed user override on min_score.
        overrides, changed = compiler.update_overrides(
            set_values={"readiness_rules.icp_alignment.min_score": 82}
        )
        assert changed is True
        assert overrides == {"readiness_rules.icp_alignment.min_score": 82}

        # Idempotent repeat override writes no new version.
        _, changed_again = compiler.update_overrides(
            set_values={"readiness_rules.icp_alignment.min_score": 82}
        )
        assert changed_again is False
        assert len(compiler.override_versions) == 1

        # Update blueprint v2 and recompile: compiled defaults update, user override survives!
        compiler.save_blueprint(
            {
                "name": "Mid-Market Industrial v2",
                "firmographics": {
                    "target_industries": ["Manufacturing", "Distribution"],
                    "employee_min": 100,
                    "employee_max": 1000,
                },
                "readiness": {"min_score": 65},
            }
        )
        assert compiler.rules_preview()["stale"] is True
        art2, created2 = compiler.compile()
        assert created2 is True
        assert art2.version == 2

        preview = compiler.rules_preview()
        assert preview["status"] == STATUS_COMPILED
        assert preview["stale"] is False
        effective = preview["effective_config"]
        assert effective["scorer_profile"]["name"] == "Mid-Market Industrial v2"
        assert effective["scorer_profile"]["company_size"] == (
            "Organizations with 100-1000 employees."
        )
        # Surviving user override wins over blueprint v2's compiled 65.
        assert effective["readiness_rules"]["icp_alignment"]["min_score"] == 82

        rules_by_key = {item["key"]: item for item in preview["rules"]}
        assert rules_by_key["readiness_rules.icp_alignment.min_score"]["layer"] == (
            LAYER_USER_OVERRIDE
        )
        assert rules_by_key["scorer_profile.name"]["layer"] == LAYER_COMPILED_DEFAULT

        # Clearing the override restores the compiled default (65).
        cleared, was_cleared = compiler.update_overrides(
            clear_keys=["readiness_rules.icp_alignment.min_score"]
        )
        assert was_cleared is True
        assert cleared == {}
        assert compiler.effective_config()["readiness_rules"]["icp_alignment"]["min_score"] == 65

    def test_rejects_unknown_blueprint_fields_inverted_ranges_and_bad_overrides(self) -> None:
        compiler = ThreeLayerIcpCompiler(workspace_id="ws-2")
        with pytest.raises(BlueprintValidationError) as exc_info:
            compiler.save_blueprint(
                {
                    "unknown_field": 123,
                    "firmographics": {"employee_min": 500, "employee_max": 100},
                    "geography": {"states": ["TEXAS"]},
                }
            )
        msg = str(exc_info.value)
        assert "unknown_field" in msg
        assert "employee_max" in msg
        assert "TEXAS" in msg

        with pytest.raises(OverrideValidationError):
            compiler.update_overrides(
                set_values={"readiness_rules.icp_alignment.min_score": 150}
            )
        with pytest.raises(OverrideValidationError):
            compiler.update_overrides(clear_keys=["nonexistent.rule"])
