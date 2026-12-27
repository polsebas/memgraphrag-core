"""Deterministic revisions for M_fac / M_pas and per-branch artifact dependencies.

Experimental. Nothing here mutates ``GlobalMemoryState``, so the graph and vector
stores need no synchronization.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Collection, Iterable, Mapping
from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field

from memgraphrag_core.domain.models import Fact, GlobalMemoryState, Passage

ArtifactStatus = Literal["valid", "needs_revalidation"]
_MISSING = "missing"


class ArtifactDependency(BaseModel):
    """Inputs of one artifact branch and the version they had when it was built."""

    fact_ids: list[str] = Field(default_factory=list)
    passage_ids: list[str] = Field(default_factory=list)
    version: str = ""


class ArtifactVersion(BaseModel):
    """A derived artifact with explicit dependencies per branch."""

    artifact_id: str
    depends_on: dict[str, ArtifactDependency] = Field(default_factory=dict)
    status: ArtifactStatus = "valid"


class FreshnessReport(BaseModel):
    """Which branches can be reused and which must be recomputed."""

    artifact_id: str
    as_of: datetime
    status: ArtifactStatus
    reused_branches: list[str] = Field(default_factory=list)
    invalidated_branches: list[str] = Field(default_factory=list)
    reasons: dict[str, list[str]] = Field(default_factory=dict)


def content_digest(payload: object) -> str:
    """Hash of the canonical JSON form. Stable across processes."""
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def find_fact(memory: GlobalMemoryState, fact_id: str) -> Fact | None:
    try:
        return memory.get_fact(fact_id)
    except KeyError:
        return None


def evidence_ids(fact: Fact) -> list[str]:
    """Every M_pas id the fact points to, in a stable order."""
    return sorted({pid for pid in (*fact.passage_ids, fact.source_passage_id) if pid})


def passage_revision(passage: Passage) -> str:
    return content_digest(passage.model_dump(mode="json"))


def _passage_revision_or_missing(memory: GlobalMemoryState, passage_id: str) -> str:
    passage = memory.passages.get(passage_id)
    return _MISSING if passage is None else passage_revision(passage)


def fact_revision(memory: GlobalMemoryState, fact: Fact, as_of: datetime) -> str:
    """Changes when the fact is updated, invalidated, expires, or its evidence changes."""
    payload = fact.model_dump(mode="json", exclude={"passage_ids"})
    payload["expired"] = fact.is_expired(as_of)
    payload["evidence"] = {
        pid: _passage_revision_or_missing(memory, pid) for pid in evidence_ids(fact)
    }
    return content_digest(payload)


def dependency_version(
    memory: GlobalMemoryState, dependency: ArtifactDependency, as_of: datetime
) -> str:
    facts: dict[str, str] = {}
    for fact_id in dependency.fact_ids:
        fact = find_fact(memory, fact_id)
        facts[fact_id] = _MISSING if fact is None else fact_revision(memory, fact, as_of)
    passages = {pid: _passage_revision_or_missing(memory, pid) for pid in dependency.passage_ids}
    return content_digest({"facts": facts, "passages": passages})


def _stamp(
    memory: GlobalMemoryState, branches: Mapping[str, ArtifactDependency], as_of: datetime
) -> dict[str, ArtifactDependency]:
    return {
        name: dependency.model_copy(
            update={"version": dependency_version(memory, dependency, as_of)}
        )
        for name, dependency in branches.items()
    }


def register_artifact(
    memory: GlobalMemoryState,
    artifact_id: str,
    branches: Mapping[str, ArtifactDependency],
    *,
    as_of: datetime | None = None,
) -> ArtifactVersion:
    """Record an artifact with the current version of each branch."""
    moment = as_of or datetime.now(UTC)
    artifact = ArtifactVersion(
        artifact_id=artifact_id, depends_on=_stamp(memory, branches, moment)
    )
    artifact.status = check_artifact_freshness(artifact, memory, as_of=moment).status
    return artifact


def refresh_branches(
    artifact: ArtifactVersion,
    memory: GlobalMemoryState,
    branches: Mapping[str, ArtifactDependency],
    *,
    as_of: datetime | None = None,
) -> ArtifactVersion:
    """Replace only the recomputed branches. The others keep their recorded version."""
    moment = as_of or datetime.now(UTC)
    refreshed = ArtifactVersion(
        artifact_id=artifact.artifact_id,
        depends_on={**artifact.depends_on, **_stamp(memory, branches, moment)},
    )
    refreshed.status = check_artifact_freshness(refreshed, memory, as_of=moment).status
    return refreshed


def _stale_reasons(
    memory: GlobalMemoryState,
    dependency: ArtifactDependency,
    as_of: datetime,
    changed_ids: Collection[str],
) -> list[str]:
    reasons: list[str] = []
    for fact_id in dependency.fact_ids:
        fact = find_fact(memory, fact_id)
        if fact is None:
            reasons.append(f"{fact_id}: missing")
            continue
        if fact.is_invalidated:
            reasons.append(f"{fact_id}: invalidated")
        elif fact.is_expired(as_of):
            reasons.append(f"{fact_id}: expired")
        if {fact_id, fact.fact_key, *evidence_ids(fact)} & set(changed_ids):
            reasons.append(f"{fact_id}: reported as changed")
    for passage_id in dependency.passage_ids:
        if passage_id not in memory.passages:
            reasons.append(f"{passage_id}: missing")
        elif passage_id in changed_ids:
            reasons.append(f"{passage_id}: reported as changed")
    if not reasons and dependency_version(memory, dependency, as_of) != dependency.version:
        reasons.append("version changed")
    return reasons


def check_artifact_freshness(
    artifact: ArtifactVersion,
    memory: GlobalMemoryState,
    *,
    as_of: datetime | None = None,
    changed_ids: Collection[str] = (),
) -> FreshnessReport:
    """Compare recorded versions with memory at ``as_of``. Does not modify the artifact.

    ``changed_ids`` forces fact or passage ids to count as changed even when the
    recorded version still matches.
    """
    moment = as_of or datetime.now(UTC)
    reused: list[str] = []
    reasons: dict[str, list[str]] = {}
    for name, dependency in artifact.depends_on.items():
        found = _stale_reasons(memory, dependency, moment, changed_ids)
        if found:
            reasons[name] = found
        else:
            reused.append(name)
    return FreshnessReport(
        artifact_id=artifact.artifact_id,
        as_of=moment,
        status="needs_revalidation" if reasons else "valid",
        reused_branches=reused,
        invalidated_branches=list(reasons),
        reasons=reasons,
    )


def invalidate_affected(
    artifacts: Iterable[ArtifactVersion],
    memory: GlobalMemoryState,
    *,
    changed_ids: Collection[str] = (),
    as_of: datetime | None = None,
) -> list[FreshnessReport]:
    """Mark affected artifacts ``needs_revalidation`` and return only their reports."""
    moment = as_of or datetime.now(UTC)
    affected: list[FreshnessReport] = []
    for artifact in artifacts:
        report = check_artifact_freshness(
            artifact, memory, as_of=moment, changed_ids=changed_ids
        )
        if report.invalidated_branches:
            artifact.status = "needs_revalidation"
            affected.append(report)
    return affected
