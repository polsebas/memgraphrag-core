"""Programmatic artifact verifier that emits work-order defects.

Experimental. The checks are structural: they prove that citations exist, are in
force, and respect active constraints. They do not prove that a passage says what
the claim text says.
"""

from __future__ import annotations

import operator
from collections.abc import Callable, Collection, Iterable
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field

from memgraphrag_core.domain.artifacts import (
    ArtifactDependency,
    content_digest,
    dependency_version,
    evidence_ids,
    find_fact,
)
from memgraphrag_core.domain.models import Fact, FactCategory, GlobalMemoryState

Verdict = Literal["accepted", "repair", "blocked"]
LayerOwner = Literal["M_fac", "M_pas", "artifact", "verification"]
FactPair = tuple[str, str]

_OPERATORS: dict[str, Callable[[Any, Any], bool]] = {
    "<=": operator.le,
    ">=": operator.ge,
    "==": operator.eq,
    "!=": operator.ne,
}


class DefectCode(StrEnum):
    MISSING_SOURCE = "MISSING_SOURCE"
    INVALID_PASSAGE = "INVALID_PASSAGE"
    STALE_EVIDENCE = "STALE_EVIDENCE"
    CONSTRAINT_VIOLATION = "CONSTRAINT_VIOLATION"
    TOOL_FAILURE_REPEAT = "TOOL_FAILURE_REPEAT"
    STALE_VERIFICATION = "STALE_VERIFICATION"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    UNRESOLVED_CONTRADICTION = "UNRESOLVED_CONTRADICTION"


# No edit to the artifact fixes these: the graph itself lacks an answer.
_BLOCKING = {DefectCode.INSUFFICIENT_EVIDENCE, DefectCode.UNRESOLVED_CONTRADICTION}


class RepairOp(StrEnum):
    ADD_SOURCE = "add_source"
    REPLACE_CITATION = "replace_citation"
    REMOVE_CLAIM = "remove_claim"
    REFRESH_FACT = "refresh_fact"
    REPLACE_OPTION = "replace_option"
    ADJUST_ATTRIBUTE = "adjust_attribute"
    RESOLVE_CONFLICT = "resolve_conflict"
    REVERIFY = "reverify"


class RepairAction(BaseModel):
    op: RepairOp
    arguments: dict[str, Any] = Field(default_factory=dict)


class Defect(BaseModel):
    """One work order: what is wrong, where, who owns it, and what to do."""

    target_id: str
    code: DefectCode
    layer_owner: LayerOwner
    detail: str
    action: RepairAction


class ArtifactClaim(BaseModel):
    """One statement of the draft with its citations.

    ``uses`` names the options or resources the claim proposes (a layover city, a
    hotel). A claim that is not ``required`` can be dropped instead of blocking.
    """

    claim_id: str
    branch: str
    text: str = ""
    fact_ids: list[str] = Field(default_factory=list)
    passage_ids: list[str] = Field(default_factory=list)
    uses: list[str] = Field(default_factory=list)
    required: bool = True


class ArtifactDraft(BaseModel):
    """``attributes`` holds the values that hard constraints are evaluated against."""

    artifact_id: str
    claims: list[ArtifactClaim] = Field(default_factory=list)
    attributes: dict[str, int | float | str] = Field(default_factory=dict)

    @property
    def content_version(self) -> str:
        return content_digest(self.model_dump(mode="json"))

    def dependencies(self) -> dict[str, ArtifactDependency]:
        """Cited inputs grouped by branch, without a version."""
        branches: dict[str, ArtifactDependency] = {}
        for claim in self.claims:
            entry = branches.setdefault(claim.branch, ArtifactDependency())
            entry.fact_ids = sorted({*entry.fact_ids, *claim.fact_ids})
            entry.passage_ids = sorted({*entry.passage_ids, *claim.passage_ids})
        return branches


class VerificationVerdict(BaseModel):
    """JSON-serializable verdict bound to the exact versions that were checked."""

    artifact_id: str
    verdict: Verdict
    artifact_version: str
    input_versions: dict[str, str] = Field(default_factory=dict)
    as_of: datetime
    defects: list[Defect] = Field(default_factory=list)
    unchecked_constraints: list[str] = Field(
        default_factory=list,
        description="Active HARD_CONSTRAINT keys with no rule or no matching attribute",
    )


def _normalize(text: str) -> str:
    return " ".join(text.split()).casefold()


def _verdict_for(defects: Collection[Defect]) -> Verdict:
    if any(defect.code in _BLOCKING for defect in defects):
        return "blocked"
    return "repair" if defects else "accepted"


class ArtifactVerifier:
    """Checks a draft against M_fac and M_pas at a point in time.

    ``single_valued_relations`` lists relations that admit one tail per head. Two
    active facts that disagree on such a relation are a contradiction. Other
    relations are assumed multi-valued, because ``Fact`` does not say.
    """

    def __init__(self, *, single_valued_relations: Iterable[str] = ()) -> None:
        self._single_valued = {_normalize(name) for name in single_valued_relations}

    def verify(
        self,
        draft: ArtifactDraft,
        memory: GlobalMemoryState,
        *,
        as_of: datetime | None = None,
        unresolved_conflicts: Iterable[FactPair] = (),
    ) -> VerificationVerdict:
        moment = as_of or datetime.now(UTC)
        active = [fact for fact in memory.facts.values() if not fact.is_suppressed(moment)]
        rivals = self._rival_index(active, unresolved_conflicts)

        defects: list[Defect] = []
        if not draft.claims:
            defects.append(
                Defect(
                    target_id=draft.artifact_id,
                    code=DefectCode.INSUFFICIENT_EVIDENCE,
                    layer_owner="artifact",
                    detail="the draft has no claims to verify",
                    action=RepairAction(op=RepairOp.ADD_SOURCE),
                )
            )
        for claim in draft.claims:
            live = self._check_sources(claim, memory, moment, defects)
            self._check_contradictions(claim, live, rivals, defects)
            self._check_options(claim, live, active, defects)
        unchecked = self._check_hard_constraints(draft, active, defects)

        return VerificationVerdict(
            artifact_id=draft.artifact_id,
            verdict=_verdict_for(defects),
            artifact_version=draft.content_version,
            input_versions={
                name: dependency_version(memory, dependency, moment)
                for name, dependency in draft.dependencies().items()
            },
            as_of=moment,
            defects=defects,
            unchecked_constraints=unchecked,
        )

    def approve(
        self,
        draft: ArtifactDraft,
        verdict: VerificationVerdict,
        memory: GlobalMemoryState,
        *,
        as_of: datetime | None = None,
        unresolved_conflicts: Iterable[FactPair] = (),
    ) -> VerificationVerdict:
        """Approve only if ``verdict`` was accepted for these exact versions.

        The draft is verified again at ``as_of``, so a constraint or a rival fact
        added after ``verdict`` is caught even when no cited input changed.
        """
        if verdict.verdict != "accepted":
            return verdict
        current = self.verify(
            draft, memory, as_of=as_of, unresolved_conflicts=unresolved_conflicts
        )
        stale: list[Defect] = []
        checked = (verdict.artifact_id, verdict.artifact_version)
        if checked != (current.artifact_id, current.artifact_version):
            stale.append(
                self._stale_verification(
                    draft.artifact_id, verdict.artifact_version, current.artifact_version
                )
            )
        for branch in sorted({*verdict.input_versions, *current.input_versions}):
            before = verdict.input_versions.get(branch, "")
            now = current.input_versions.get(branch, "")
            if before != now:
                stale.append(self._stale_verification(branch, before, now))
        if not stale:
            return current
        defects = stale + current.defects
        return current.model_copy(
            update={"defects": defects, "verdict": _verdict_for(defects)}
        )

    @staticmethod
    def _stale_verification(target_id: str, checked: str, current: str) -> Defect:
        return Defect(
            target_id=target_id,
            code=DefectCode.STALE_VERIFICATION,
            layer_owner="verification",
            detail=f"verdict covers version {checked or 'none'}, current is {current or 'none'}",
            action=RepairAction(
                op=RepairOp.REVERIFY,
                arguments={"checked_version": checked, "current_version": current},
            ),
        )

    def _rival_index(
        self, active: list[Fact], unresolved_conflicts: Iterable[FactPair]
    ) -> dict[str, set[str]]:
        """Map each active fact key to the active fact keys that contradict it."""
        rivals: dict[str, set[str]] = {}
        groups: dict[FactPair, list[str]] = {}
        for fact in active:
            relation = _normalize(fact.relation)
            if relation in self._single_valued:
                groups.setdefault((_normalize(fact.head_entity), relation), []).append(
                    fact.fact_key
                )
        for keys in groups.values():
            for key in keys:
                rivals.setdefault(key, set()).update(other for other in keys if other != key)

        by_id = {fact.fact_id or fact.fact_key: fact.fact_key for fact in active}
        by_id.update({fact.fact_key: fact.fact_key for fact in active})
        for first, second in unresolved_conflicts:
            if first in by_id and second in by_id:
                rivals.setdefault(by_id[first], set()).add(by_id[second])
                rivals.setdefault(by_id[second], set()).add(by_id[first])
        return rivals

    def _check_sources(
        self,
        claim: ArtifactClaim,
        memory: GlobalMemoryState,
        as_of: datetime,
        defects: list[Defect],
    ) -> list[Fact]:
        """Append citation defects and return the cited facts still in force."""

        def report(
            code: DefectCode, owner: LayerOwner, detail: str, op: RepairOp, **arguments: Any
        ) -> None:
            defects.append(
                Defect(
                    target_id=claim.claim_id,
                    code=code,
                    layer_owner=owner,
                    detail=detail,
                    action=RepairAction(op=op, arguments=arguments),
                )
            )

        known: list[Fact] = []
        live: list[Fact] = []
        has_backing = False
        has_stale = False
        for fact_id in claim.fact_ids:
            fact = find_fact(memory, fact_id)
            if fact is None:
                report(
                    DefectCode.MISSING_SOURCE,
                    "M_fac",
                    f"fact {fact_id} does not exist in M_fac",
                    RepairOp.REPLACE_CITATION,
                    remove_fact_id=fact_id,
                )
                continue
            known.append(fact)
            if fact.is_suppressed(as_of):
                has_stale = True
                state = "is invalidated" if fact.is_invalidated else "expired by ttl_seconds"
                report(
                    DefectCode.STALE_EVIDENCE,
                    "M_fac",
                    f"fact {fact_id} {state}",
                    RepairOp.REFRESH_FACT,
                    fact_id=fact_id,
                )
                continue
            live.append(fact)
            if any(pid in memory.passages for pid in evidence_ids(fact)):
                has_backing = True
            else:
                report(
                    DefectCode.INVALID_PASSAGE,
                    "M_pas",
                    f"fact {fact_id} has no evidence passage left in M_pas",
                    RepairOp.ADD_SOURCE,
                    fact_id=fact_id,
                )

        fact_evidence = {pid for fact in known for pid in evidence_ids(fact)}
        for passage_id in claim.passage_ids:
            if passage_id not in memory.passages:
                problem = "does not exist in M_pas"
            elif known and passage_id not in fact_evidence:
                problem = "is not evidence of the facts the claim cites"
            elif not known and self._only_backs_suppressed(passage_id, memory, as_of):
                has_stale = True
                report(
                    DefectCode.STALE_EVIDENCE,
                    "M_pas",
                    f"passage {passage_id} only backs expired or invalidated facts",
                    RepairOp.REPLACE_CITATION,
                    remove_passage_id=passage_id,
                )
                continue
            else:
                has_backing = has_backing or not known
                continue
            report(
                DefectCode.INVALID_PASSAGE,
                "M_pas",
                f"passage {passage_id} {problem}",
                RepairOp.REPLACE_CITATION,
                remove_passage_id=passage_id,
                use_passage_ids=sorted(
                    {pid for fact in live for pid in evidence_ids(fact)} & set(memory.passages)
                ),
            )

        if not claim.fact_ids and not claim.passage_ids:
            report(
                DefectCode.MISSING_SOURCE,
                "artifact",
                "the claim cites no fact and no passage",
                RepairOp.ADD_SOURCE,
            )
        if not has_backing and not has_stale:
            if claim.required:
                report(
                    DefectCode.INSUFFICIENT_EVIDENCE,
                    "M_pas",
                    "no citation of this required claim resolves to evidence in the graph",
                    RepairOp.ADD_SOURCE,
                )
            else:
                report(
                    DefectCode.MISSING_SOURCE,
                    "artifact",
                    "this optional claim has no evidence in the graph",
                    RepairOp.REMOVE_CLAIM,
                )
        return live

    @staticmethod
    def _only_backs_suppressed(
        passage_id: str, memory: GlobalMemoryState, as_of: datetime
    ) -> bool:
        citing = [f for f in memory.facts.values() if passage_id in evidence_ids(f)]
        return bool(citing) and all(f.is_suppressed(as_of) for f in citing)

    @staticmethod
    def _check_contradictions(
        claim: ArtifactClaim,
        live: list[Fact],
        rivals: dict[str, set[str]],
        defects: list[Defect],
    ) -> None:
        for fact in live:
            against = sorted(rivals.get(fact.fact_key, ()))
            if against:
                defects.append(
                    Defect(
                        target_id=claim.claim_id,
                        code=DefectCode.UNRESOLVED_CONTRADICTION,
                        layer_owner="M_fac",
                        detail=f"{fact.fact_key} contradicts active facts {against}",
                        action=RepairAction(
                            op=RepairOp.RESOLVE_CONFLICT,
                            arguments={"fact_keys": [fact.fact_key, *against]},
                        ),
                    )
                )

    @staticmethod
    def _check_options(
        claim: ArtifactClaim, live: list[Fact], active: list[Fact], defects: list[Defect]
    ) -> None:
        """Match proposed options with active rejections (tail) and tool failures (head).

        Entities of cited declarative facts count as proposed, so leaving ``uses``
        empty does not hide a rejected option.
        """
        proposed = {_normalize(name) for name in claim.uses}
        for fact in live:
            if fact.category is FactCategory.DECLARATIVE:
                proposed |= {_normalize(fact.head_entity), _normalize(fact.tail_entity)}
        for guard in active:
            if guard.category is FactCategory.REJECTED_OPTION:
                option, code = guard.tail_entity, DefectCode.CONSTRAINT_VIOLATION
                why = "was explicitly rejected"
            elif guard.category is FactCategory.TOOL_FAILURE:
                option, code = guard.head_entity, DefectCode.TOOL_FAILURE_REPEAT
                why = f"failed before ({guard.tail_entity})"
            else:
                continue
            if _normalize(option) in proposed:
                defects.append(
                    Defect(
                        target_id=claim.claim_id,
                        code=code,
                        layer_owner="artifact",
                        detail=f"{option} {why}",
                        action=RepairAction(
                            op=RepairOp.REPLACE_OPTION,
                            arguments={"avoid": option, "because_of": guard.fact_key},
                        ),
                    )
                )

    @staticmethod
    def _check_hard_constraints(
        draft: ArtifactDraft, active: list[Fact], defects: list[Defect]
    ) -> list[str]:
        """Evaluate rules stored in ``Fact.metadata`` and return the unevaluable ones.

        A rule is ``{"attribute": "total_usd", "operator": "<=", "value": 4200}``.
        """
        unchecked: list[str] = []
        for fact in active:
            if fact.category is not FactCategory.HARD_CONSTRAINT:
                continue
            attribute = fact.metadata.get("attribute")
            compare = _OPERATORS.get(str(fact.metadata.get("operator")))
            limit = fact.metadata.get("value")
            if attribute not in draft.attributes or compare is None or limit is None:
                unchecked.append(fact.fact_key)
                continue
            actual = draft.attributes[attribute]
            try:
                satisfied = compare(actual, limit)
            except TypeError:
                unchecked.append(fact.fact_key)
                continue
            if not satisfied:
                rule = f"{attribute} {fact.metadata['operator']} {limit}"
                defects.append(
                    Defect(
                        target_id=draft.artifact_id,
                        code=DefectCode.CONSTRAINT_VIOLATION,
                        layer_owner="artifact",
                        detail=f"{attribute}={actual} breaks {rule}",
                        action=RepairAction(
                            op=RepairOp.ADJUST_ATTRIBUTE,
                            arguments={"rule": rule, "because_of": fact.fact_key},
                        ),
                    )
                )
        return unchecked
