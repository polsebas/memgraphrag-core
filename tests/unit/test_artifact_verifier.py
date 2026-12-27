"""Artifact versions, incremental invalidation, and work-order verification."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from memgraphrag_core.domain.artifacts import (
    ArtifactDependency,
    ArtifactVersion,
    check_artifact_freshness,
    fact_revision,
    invalidate_affected,
    refresh_branches,
    register_artifact,
)
from memgraphrag_core.domain.models import (
    Fact,
    FactCategory,
    GlobalMemoryState,
    Passage,
)
from memgraphrag_core.domain.verifier import (
    ArtifactClaim,
    ArtifactDraft,
    ArtifactVerifier,
    DefectCode,
    RepairOp,
    VerificationVerdict,
)

T0 = datetime(2026, 11, 1, 15, 0, tzinfo=UTC)
FARE_TTL = 3600
AFTER_FARE = T0 + timedelta(seconds=FARE_TTL)

FARE = "vuelo ib6844--quoted_price--usd 780"
HOTEL = "hotel centro--has_room--familiar"
BUDGET = "cliente--has_budget--usd 4200"
MIAMI = "cliente--rejected_route--miami"
FAILED_HOTEL = "hotel puerta del sol--returned_error--http 409"


def make_fact(head: str, relation: str, tail: str, pid: str, **extra: Any) -> Fact:
    return Fact(
        head_entity=head,
        head_type="Thing",
        relation=relation,
        tail_entity=tail,
        tail_type="Thing",
        passage_ids=[pid],
        created_at=T0,
        **extra,
    )


def add(memory: GlobalMemoryState, fact: Fact) -> None:
    memory.register_schema_candidate(fact.head_type, fact.relation, fact.tail_type)
    assert memory.add_fact(fact) is not None


@pytest.fixture
def memory() -> GlobalMemoryState:
    state = GlobalMemoryState(tau=1)
    for pid in ("p_fare", "p_hotel", "p_budget", "p_miami", "p_409", "p_weather"):
        state.add_passage(Passage(id=pid, text=f"text of {pid}", created_at=T0))
    add(state, make_fact("Vuelo IB6844", "QUOTED_PRICE", "USD 780", "p_fare", ttl_seconds=FARE_TTL))
    add(state, make_fact("Hotel Centro", "HAS_ROOM", "Familiar", "p_hotel"))
    add(
        state,
        make_fact(
            "Cliente",
            "HAS_BUDGET",
            "USD 4200",
            "p_budget",
            category=FactCategory.HARD_CONSTRAINT,
            metadata={"attribute": "total_usd", "operator": "<=", "value": 4200},
        ),
    )
    rejected = FactCategory.REJECTED_OPTION
    add(state, make_fact("Cliente", "REJECTED_ROUTE", "Miami", "p_miami", category=rejected))
    failure = FactCategory.TOOL_FAILURE
    add(
        state,
        make_fact("Hotel Puerta del Sol", "RETURNED_ERROR", "HTTP 409", "p_409", category=failure),
    )
    return state


@pytest.fixture
def verifier() -> ArtifactVerifier:
    return ArtifactVerifier(single_valued_relations=["QUOTED_PRICE"])


def make_draft(*extra: ArtifactClaim, total: float = 4100) -> ArtifactDraft:
    return ArtifactDraft(
        artifact_id="itinerary-v1",
        claims=[
            ArtifactClaim(claim_id="c_fare", branch="flights", fact_ids=[FARE]),
            ArtifactClaim(claim_id="c_hotel", branch="hotel", fact_ids=[HOTEL]),
            ArtifactClaim(claim_id="c_budget", branch="constraints", fact_ids=[BUDGET]),
            *extra,
        ],
        attributes={"total_usd": total},
    )


def only_claim(**fields: Any) -> ArtifactDraft:
    claim = ArtifactClaim(claim_id="c1", branch="flights", **fields)
    return ArtifactDraft(artifact_id="a1", claims=[claim], attributes={"total_usd": 1})


def codes(verdict: VerificationVerdict) -> list[DefectCode]:
    return [defect.code for defect in verdict.defects]


def itinerary(memory: GlobalMemoryState) -> ArtifactVersion:
    return register_artifact(memory, "itinerary-v1", make_draft().dependencies(), as_of=T0)


# --- versions -----------------------------------------------------------------


def test_revision_ignores_passage_order(memory: GlobalMemoryState) -> None:
    fact = memory.facts[HOTEL]
    fact.passage_ids = ["p_hotel", "p_weather"]
    first = fact_revision(memory, fact, T0)
    fact.passage_ids = ["p_weather", "p_hotel"]
    assert fact_revision(memory, fact, T0) == first


def test_revision_changes_on_update_invalidation_expiry_and_evidence(
    memory: GlobalMemoryState,
) -> None:
    fact = memory.facts[FARE]
    seen = {fact_revision(memory, fact, T0)}
    assert fact_revision(memory, fact, AFTER_FARE - timedelta(seconds=1)) in seen
    seen.add(fact_revision(memory, fact, AFTER_FARE))
    fact.confidence = 0.5
    seen.add(fact_revision(memory, fact, T0))
    memory.add_passage(Passage(id="p_fare", text="corrected fare", created_at=T0))
    seen.add(fact_revision(memory, fact, T0))
    fact.is_invalidated = True
    seen.add(fact_revision(memory, fact, T0))
    assert len(seen) == 5


# --- incremental invalidation -------------------------------------------------


def test_expired_fare_only_invalidates_flights(memory: GlobalMemoryState) -> None:
    artifact = itinerary(memory)
    assert itinerary(memory).status == "valid"
    assert invalidate_affected([artifact], memory, as_of=T0) == []

    [report] = invalidate_affected([artifact], memory, as_of=AFTER_FARE)
    assert report.reused_branches == ["hotel", "constraints"]
    assert report.invalidated_branches == ["flights"]
    assert report.reasons == {"flights": [f"{FARE}: expired"]}
    assert artifact.status == "needs_revalidation"


def test_refresh_keeps_reused_branches_untouched(memory: GlobalMemoryState) -> None:
    artifact = itinerary(memory)
    new_fare = make_fact("Vuelo IB6844", "QUOTED_PRICE", "USD 810", "p_fare")
    add(memory, new_fare)
    refreshed = refresh_branches(
        artifact,
        memory,
        {"flights": ArtifactDependency(fact_ids=[new_fare.fact_key])},
        as_of=AFTER_FARE,
    )
    assert refreshed.status == "valid"
    assert refreshed.depends_on["hotel"] == artifact.depends_on["hotel"]
    assert refreshed.depends_on["flights"].version != artifact.depends_on["flights"].version


def test_reported_change_reaches_facts_through_their_passage(memory: GlobalMemoryState) -> None:
    artifact = itinerary(memory)
    report = check_artifact_freshness(artifact, memory, as_of=T0, changed_ids=["p_hotel"])
    assert report.invalidated_branches == ["hotel"]
    assert artifact.status == "valid"


def test_corrected_passage_invalidates_only_its_branch(memory: GlobalMemoryState) -> None:
    artifact = itinerary(memory)
    memory.add_passage(Passage(id="p_fare", text="corrected fare", created_at=T0))
    report = check_artifact_freshness(artifact, memory, as_of=T0)
    assert report.reasons == {"flights": ["version changed"]}
    assert report.reused_branches == ["hotel", "constraints"]


def test_source_passage_counts_as_evidence(memory: GlobalMemoryState) -> None:
    fact = memory.facts[HOTEL]
    fact.passage_ids = ["p_weather"]
    before = fact_revision(memory, fact, T0)
    memory.add_passage(Passage(id="p_hotel", text="corrected hotel", created_at=T0))
    assert fact.source_passage_id == "p_hotel"
    assert fact_revision(memory, fact, T0) != before


def test_artifact_built_on_expired_input_is_never_valid(memory: GlobalMemoryState) -> None:
    artifact = register_artifact(
        memory, "late", {"flights": ArtifactDependency(fact_ids=[FARE])}, as_of=AFTER_FARE
    )
    assert artifact.status == "needs_revalidation"


def test_removed_fact_invalidates_its_branch(memory: GlobalMemoryState) -> None:
    artifact = itinerary(memory)
    del memory.facts[HOTEL]
    report = check_artifact_freshness(artifact, memory, as_of=T0)
    assert report.reasons == {"hotel": [f"{HOTEL}: missing"]}


# --- verifier -----------------------------------------------------------------


def test_valid_draft_is_accepted_and_serializable(
    memory: GlobalMemoryState, verifier: ArtifactVerifier
) -> None:
    verdict = verifier.verify(make_draft(), memory, as_of=T0)
    assert (verdict.verdict, verdict.defects) == ("accepted", [])
    assert set(verdict.input_versions) == {"flights", "hotel", "constraints"}
    assert verdict.unchecked_constraints == []
    restored = VerificationVerdict.model_validate(json.loads(verdict.model_dump_json()))
    assert restored == verdict


def test_raw_passage_is_enough_backing(
    memory: GlobalMemoryState, verifier: ArtifactVerifier
) -> None:
    verdict = verifier.verify(only_claim(passage_ids=["p_weather"]), memory, as_of=T0)
    assert verdict.verdict == "accepted"


def test_invalid_passage_names_the_replacement(
    memory: GlobalMemoryState, verifier: ArtifactVerifier
) -> None:
    for bad_passage in ("p_invented", "p_weather"):
        draft = only_claim(fact_ids=[FARE], passage_ids=[bad_passage])
        verdict = verifier.verify(draft, memory, as_of=T0)
        assert verdict.verdict == "repair"
        [defect] = verdict.defects
        assert (defect.code, defect.layer_owner) == (DefectCode.INVALID_PASSAGE, "M_pas")
        assert defect.action.op is RepairOp.REPLACE_CITATION
        assert defect.action.arguments == {
            "remove_passage_id": bad_passage,
            "use_passage_ids": ["p_fare"],
        }


def test_missing_source_on_optional_claim_asks_to_remove_it(
    memory: GlobalMemoryState, verifier: ArtifactVerifier
) -> None:
    verdict = verifier.verify(only_claim(required=False), memory, as_of=T0)
    assert verdict.verdict == "repair"
    assert codes(verdict) == [DefectCode.MISSING_SOURCE, DefectCode.MISSING_SOURCE]
    assert verdict.defects[-1].action.op is RepairOp.REMOVE_CLAIM


def test_missing_fact_with_a_real_passage_is_repairable(
    memory: GlobalMemoryState, verifier: ArtifactVerifier
) -> None:
    draft = only_claim(fact_ids=["invented"], passage_ids=["p_fare"])
    verdict = verifier.verify(draft, memory, as_of=T0)
    assert (verdict.verdict, codes(verdict)) == ("repair", [DefectCode.MISSING_SOURCE])
    assert verdict.defects[0].action.arguments == {"remove_fact_id": "invented"}


@pytest.mark.parametrize("citation", [{"fact_ids": [FARE]}, {"passage_ids": ["p_fare"]}])
def test_stale_evidence_after_ttl(
    memory: GlobalMemoryState, verifier: ArtifactVerifier, citation: dict[str, list[str]]
) -> None:
    draft = only_claim(**citation)
    just_before = AFTER_FARE - timedelta(seconds=1)
    assert verifier.verify(draft, memory, as_of=just_before).verdict == "accepted"
    verdict = verifier.verify(draft, memory, as_of=AFTER_FARE)
    assert (verdict.verdict, codes(verdict)) == ("repair", [DefectCode.STALE_EVIDENCE])


def test_blocked_without_evidence_in_the_graph(
    memory: GlobalMemoryState, verifier: ArtifactVerifier
) -> None:
    invented = verifier.verify(only_claim(fact_ids=["invented"]), memory, as_of=T0)
    assert invented.verdict == "blocked"
    assert codes(invented) == [DefectCode.MISSING_SOURCE, DefectCode.INSUFFICIENT_EVIDENCE]

    del memory.passages["p_hotel"]
    orphan = verifier.verify(only_claim(fact_ids=[HOTEL]), memory, as_of=T0)
    assert orphan.verdict == "blocked"
    assert codes(orphan) == [DefectCode.INVALID_PASSAGE, DefectCode.INSUFFICIENT_EVIDENCE]

    empty = ArtifactDraft(artifact_id="empty")
    assert verifier.verify(empty, memory, as_of=T0).verdict == "blocked"


def test_blocked_on_contradiction_until_it_is_resolved(
    memory: GlobalMemoryState, verifier: ArtifactVerifier
) -> None:
    rival = make_fact("Vuelo IB6844", "QUOTED_PRICE", "USD 940", "p_fare")
    add(memory, rival)
    verdict = verifier.verify(make_draft(), memory, as_of=T0)
    assert verdict.verdict == "blocked"
    [defect] = verdict.defects
    assert defect.code is DefectCode.UNRESOLVED_CONTRADICTION
    assert defect.action.arguments == {"fact_keys": [FARE, rival.fact_key]}

    rival.is_invalidated = True
    assert verifier.verify(make_draft(), memory, as_of=T0).verdict == "accepted"


def test_blocked_on_conflict_reported_by_the_caller(
    memory: GlobalMemoryState, verifier: ArtifactVerifier
) -> None:
    verdict = verifier.verify(
        make_draft(), memory, as_of=T0, unresolved_conflicts=[(HOTEL, FAILED_HOTEL)]
    )
    assert (verdict.verdict, codes(verdict)) == (
        "blocked",
        [DefectCode.UNRESOLVED_CONTRADICTION],
    )


def test_rejected_option_failed_tool_and_budget(
    memory: GlobalMemoryState, verifier: ArtifactVerifier
) -> None:
    layover = ArtifactClaim(
        claim_id="c_layover", branch="flights", fact_ids=[FARE], uses=["  MIAMI "]
    )
    retry = ArtifactClaim(
        claim_id="c_retry", branch="hotel", fact_ids=[HOTEL], uses=["Hotel Puerta del Sol"]
    )
    verdict = verifier.verify(make_draft(layover, retry, total=4350), memory, as_of=T0)
    assert verdict.verdict == "repair"
    assert [(d.target_id, d.code) for d in verdict.defects] == [
        ("c_layover", DefectCode.CONSTRAINT_VIOLATION),
        ("c_retry", DefectCode.TOOL_FAILURE_REPEAT),
        ("itinerary-v1", DefectCode.CONSTRAINT_VIOLATION),
    ]

    memory.facts[MIAMI].is_invalidated = True
    memory.facts[FAILED_HOTEL].is_invalidated = True
    assert verifier.verify(make_draft(layover, retry), memory, as_of=T0).verdict == "accepted"


def test_rejected_option_is_found_through_a_cited_fact(
    memory: GlobalMemoryState, verifier: ArtifactVerifier
) -> None:
    layover = make_fact("Vuelo AA900", "LAYOVER_IN", "Miami", "p_miami")
    add(memory, layover)
    verdict = verifier.verify(only_claim(fact_ids=[layover.fact_key]), memory, as_of=T0)
    assert codes(verdict) == [DefectCode.CONSTRAINT_VIOLATION]
    # Citing the rejection itself explains a decision; it does not propose Miami.
    assert verifier.verify(only_claim(fact_ids=[MIAMI]), memory, as_of=T0).verdict == "accepted"


def test_constraint_without_a_usable_rule_is_reported_as_unchecked(
    memory: GlobalMemoryState, verifier: ArtifactVerifier
) -> None:
    for metadata in (
        {},
        {"attribute": "total_usd", "operator": "<=", "value": "4200"},
        {"attribute": "nights", "operator": "<=", "value": 7},
    ):
        memory.facts[BUDGET].metadata = metadata
        verdict = verifier.verify(make_draft(total=9999), memory, as_of=T0)
        assert verdict.unchecked_constraints == [BUDGET]


# --- approval -----------------------------------------------------------------


def test_approve_rejects_a_verdict_on_older_inputs(
    memory: GlobalMemoryState, verifier: ArtifactVerifier
) -> None:
    draft = make_draft()
    verdict = verifier.verify(draft, memory, as_of=T0)
    assert verifier.approve(draft, verdict, memory, as_of=T0).verdict == "accepted"

    memory.add_passage(Passage(id="p_fare", text="corrected fare", created_at=T0))
    stale = verifier.approve(draft, verdict, memory, as_of=T0)
    assert stale.verdict == "repair"
    [defect] = stale.defects
    assert (defect.code, defect.target_id) == (DefectCode.STALE_VERIFICATION, "flights")
    assert defect.action.op is RepairOp.REVERIFY

    fresh = verifier.verify(draft, memory, as_of=T0)
    assert verifier.approve(draft, fresh, memory, as_of=T0).verdict == "accepted"


def test_approve_rejects_an_edited_draft(
    memory: GlobalMemoryState, verifier: ArtifactVerifier
) -> None:
    verdict = verifier.verify(make_draft(), memory, as_of=T0)
    result = verifier.approve(make_draft(total=4000), verdict, memory, as_of=T0)
    assert [(d.code, d.target_id) for d in result.defects] == [
        (DefectCode.STALE_VERIFICATION, "itinerary-v1")
    ]


def test_approve_never_upgrades_a_failed_verdict(
    memory: GlobalMemoryState, verifier: ArtifactVerifier
) -> None:
    draft = make_draft(total=9999)
    failed = verifier.verify(draft, memory, as_of=T0)
    memory.facts[BUDGET].is_invalidated = True
    assert verifier.approve(draft, failed, memory, as_of=T0) == failed


def test_approve_catches_a_rejection_added_after_the_verdict(
    memory: GlobalMemoryState, verifier: ArtifactVerifier
) -> None:
    draft = make_draft()
    verdict = verifier.verify(draft, memory, as_of=T0)
    rejected = FactCategory.REJECTED_OPTION
    late = make_fact("Cliente", "REJECTED_HOTEL", "Hotel Centro", "p_hotel", category=rejected)
    add(memory, late)
    result = verifier.approve(draft, verdict, memory, as_of=T0)
    assert codes(result) == [DefectCode.CONSTRAINT_VIOLATION]
