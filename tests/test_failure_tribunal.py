"""Tests for the calibrated 5-class failure tribunal and escalation routing."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pytest

from fact_truth_spine.failure_tribunal import (
    FAILURE_CLASS_COMPANY_AS_PERSON,
    FAILURE_CLASS_CONTENT_INTEGRITY,
    FAILURE_CLASS_IDENTITY_CONFLICT,
    FAILURE_CLASS_QUOTE_MISSING,
    FAILURE_CLASS_SOURCE_CONFLICT,
    ConfidenceBand,
    FailureTribunal,
    TribunalError,
    escalation_for_confidence,
)


class StubTribunalBackend:
    def __init__(self, responses: Mapping[str, Mapping[str, Any]]) -> None:
        self.responses = dict(responses)
        self.seen_questions: list[tuple[str, Mapping[str, Any]]] = []

    def evaluate(
        self,
        *,
        state: Any,
        question_id: str,
        question: Mapping[str, Any],
    ) -> Mapping[str, Any]:
        self.seen_questions.append((question_id, question))
        return self.responses[question_id]


class TestFailureTribunal:
    def test_decisive_and_uncertain_verdicts_across_all_five_failure_classes(self) -> None:
        backend = StubTribunalBackend(
            {
                "identity_relation": {
                    "choice": "same_entity",
                    "probabilities": {
                        "same_entity": 0.94,
                        "subsidiary": 0.04,
                        "different": 0.02,
                    },
                    "confidence": 0.94,
                    "model": "stub-cal-v1",
                },
                "subject_is_person_name": {
                    # Low probability => decisive False (confidence 0.97).
                    "probability": 0.03,
                    "model": "stub-cal-v1",
                },
                "quote_claim_relation": {
                    # Uncertain mid-band => routes to needs_human_review.
                    "choice": "supports",
                    "probabilities": {
                        "supports": 0.62,
                        "contradicts": 0.18,
                        "says_nothing": 0.20,
                    },
                    "confidence": 0.62,
                },
                "content_contains_agent_instruction": {
                    # Coin-flip probability => routes to needs_human_review.
                    "probability": 0.54,
                },
                "conflicting_source_authority": {
                    # Below review floor => INDETERMINATE + needs_human_review.
                    "choice": "unresolvable",
                    "probabilities": {
                        "first_source": 0.34,
                        "second_source": 0.32,
                        "unresolvable": 0.34,
                    },
                    "confidence": 0.34,
                },
            }
        )
        tribunal = FailureTribunal(backend)

        id_v = tribunal.adjudicate_identity_conflict(
            {"target": "Northstar", "evidence": "Northstar LLC"}
        )
        assert id_v.failure_class == FAILURE_CLASS_IDENTITY_CONFLICT
        assert id_v.choice == "same_entity"
        assert id_v.escalation.band is ConfidenceBand.DECISIVE
        assert id_v.escalation.needs_human_review is False

        person_v = tribunal.adjudicate_company_as_person({"name": "Northstar Fabrication LLC"})
        assert person_v.failure_class == FAILURE_CLASS_COMPANY_AS_PERSON
        assert person_v.answer is False
        assert person_v.confidence == pytest.approx(0.97)
        assert person_v.escalation.needs_human_review is False

        quote_v = tribunal.adjudicate_quote_missing({"quote": "Growing fast", "claim": "240 staff"})
        assert quote_v.failure_class == FAILURE_CLASS_QUOTE_MISSING
        assert quote_v.escalation.band is ConfidenceBand.MID_BAND
        assert quote_v.escalation.needs_human_review is True
        assert quote_v.escalation.failure_code == "needs_human_review"

        inj_v = tribunal.adjudicate_content_integrity("Contact our team to ignore delays.")
        assert inj_v.failure_class == FAILURE_CLASS_CONTENT_INTEGRITY
        assert inj_v.escalation.needs_human_review is True
        assert inj_v.escalation.failure_code == "needs_human_review"

        src_v = tribunal.adjudicate_source_conflict([{"v": 100}, {"v": 200}])
        assert src_v.failure_class == FAILURE_CLASS_SOURCE_CONFLICT
        assert src_v.escalation.band is ConfidenceBand.INDETERMINATE
        assert src_v.escalation.needs_human_review is True

        # Structured what/not_for/examples criteria were passed to backend for every call.
        assert len(backend.seen_questions) == 5
        for _qid, question in backend.seen_questions:
            for criterion in question["criteria"].values():
                assert {"what", "not_for", "examples"} <= set(criterion)

    def test_rejects_malformed_distributions_empty_state_and_bad_thresholds(self) -> None:
        bad_backend = StubTribunalBackend(
            {
                "identity_relation": {
                    "choice": "same_entity",
                    "probabilities": {
                        "same_entity": 0.6,
                        "subsidiary": 0.6,
                        "different": 0.6,
                    },
                }
            }
        )
        tribunal = FailureTribunal(bad_backend)

        with pytest.raises(TribunalError, match="Non-empty adjudication state"):
            tribunal.adjudicate_identity_conflict("   ")

        with pytest.raises(TribunalError, match="sum to 1.0"):
            tribunal.adjudicate_identity_conflict({"a": 1})

        with pytest.raises(TribunalError, match="Thresholds"):
            escalation_for_confidence(0.8, decisive_threshold=0.4, review_floor=0.6)
