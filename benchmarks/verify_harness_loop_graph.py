"""Baseline vs. experimental artifact approval on the travel-agent session.

Run::

    python -m benchmarks.verify_harness_loop_graph --mode deterministic

Three engines decide on the same drafts:

* ``Baseline``: MemGraphRAGCore as it is. It has no approval step, so every draft
  goes through and any change recomputes every branch.
* ``Baseline + primitivas``: the short gate an integrator can write today with
  ``get_fact``, ``is_suppressed``, ``expand_fact_evidence`` and ``get_raw_passage``,
  run again at approval time. It isolates what the new modules add.
* ``Experimental``: versions, incremental invalidation, and the verifier.

Ground truth is annotated by hand per case. The ``limite`` group holds cases that
the design is expected to get wrong.
"""

from __future__ import annotations

import argparse
import asyncio
import statistics
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from benchmarks.verify_memory_tax import (
    _index_fact,
    build_memgraph_retriever,
    load_scenario,
)
from memgraphrag_core.domain.artifacts import (
    check_artifact_freshness,
    register_artifact,
)
from memgraphrag_core.domain.models import (
    Fact,
    GlobalMemoryState,
    Passage,
)
from memgraphrag_core.domain.verifier import (
    ArtifactClaim,
    ArtifactDraft,
    ArtifactVerifier,
    Defect,
)
from memgraphrag_core.retrieval.retriever import MemoryGuidedRetriever

ROOT = Path(__file__).resolve().parent.parent
PRODUCTION_FILES = (
    "memgraphrag_core/domain/artifacts.py",
    "memgraphrag_core/domain/verifier.py",
)
SUPPORT_FILES = (
    "tests/unit/test_artifact_verifier.py",
    "tests/test_verify_harness_loop_graph.py",
    "benchmarks/verify_harness_loop_graph.py",
)

T0 = datetime(2026, 11, 1, 15, 0, tzinfo=UTC)
SOON = T0 + timedelta(minutes=10)
LATER = T0 + timedelta(hours=2)
TTL = 3600

FARE = "vuelo ib6844--quoted_price--usd 780"
HOTEL = "hotel centro--has_room--habitacion familiar"
BUDGET = "cliente--has_budget--usd 4200"
MIAMI = "cliente--rejected_route--miami"
SINGLE_VALUED = ("QUOTED_PRICE",)

BASELINE = "Baseline"
PRIMITIVES = "Baseline + primitivas"
EXPERIMENTAL = "Experimental"
ENGINES = (BASELINE, PRIMITIVES, EXPERIMENTAL)

Expected = frozenset[tuple[str, str, str]]
Mutation = Callable[[GlobalMemoryState], None]


# --- memory -------------------------------------------------------------------


def make_fact(head: str, relation: str, tail: str, passage_id: str, **extra: Any) -> Fact:
    return Fact(
        head_entity=head,
        head_type=extra.pop("head_type", "Service"),
        relation=relation,
        tail_entity=tail,
        tail_type="Value",
        passage_ids=[passage_id],
        created_at=T0,
        **extra,
    )


def put_fact(memory: GlobalMemoryState, fact: Fact) -> None:
    memory.register_schema_candidate(fact.head_type, fact.relation, fact.tail_type)
    if memory.add_fact(fact) is None:
        raise RuntimeError(f"fact {fact.fact_key} was not accepted")


async def build_session(extra_facts: int = 0) -> MemoryGuidedRetriever:
    """Travel scenario plus a fare with TTL, a hotel, and optional filler facts."""
    retriever = await build_memgraph_retriever(load_scenario()["turns"], use_annotations=True)
    memory = retriever.memory_state
    memory.add_passage(Passage(id="turn_13", text="Vuelo IB6844 via Lisboa: USD 780."))
    memory.add_passage(Passage(id="turn_14", text="Hotel Centro tiene habitacion familiar."))
    added = [
        make_fact("Vuelo IB6844", "QUOTED_PRICE", "USD 780", "turn_13", ttl_seconds=TTL),
        make_fact("Hotel Centro", "HAS_ROOM", "Habitacion familiar", "turn_14"),
    ]
    for index in range(extra_facts):
        pid = f"fill_{index}"
        memory.add_passage(Passage(id=pid, text=f"Dato auxiliar {index}."))
        added.append(make_fact(f"Servicio {index}", "HAS_NOTE", f"Nota {index}", pid))
    for fact in added:
        await _index_fact(memory, retriever.vector_store, retriever.graph_store, fact)  # type: ignore[arg-type]
    for passage in memory.passages.values():
        passage.created_at = T0
    for fact in memory.facts.values():
        fact.created_at = T0
    # The ingestion pipeline does not write this rule; the integrator has to.
    memory.facts[BUDGET].metadata = {"attribute": "total_usd", "operator": "<=", "value": 4200}
    return retriever


# --- cases --------------------------------------------------------------------


@dataclass(frozen=True)
class Case:
    case_id: str
    group: str
    draft: ArtifactDraft
    valid: bool
    expected: Expected = frozenset()
    verdict: str = "accepted"
    setup: Mutation | None = None
    after_check: Mutation | None = None
    final_draft: ArtifactDraft | None = None
    checked_at: datetime = T0
    approve_at: datetime = SOON
    outdated_check: bool = False


@dataclass(frozen=True)
class ReuseCase:
    case_id: str
    change: Mutation
    stale: frozenset[str]
    as_of: datetime = SOON
    limit: bool = False


def claim(claim_id: str, branch: str, **fields: Any) -> ArtifactClaim:
    return ArtifactClaim(claim_id=claim_id, branch=branch, **fields)


def itinerary(*extra: ArtifactClaim, total: float = 4100, fare: str = "USD 780") -> ArtifactDraft:
    return ArtifactDraft(
        artifact_id="itinerary-v1",
        claims=[
            claim("c_fare", "flights", text=f"IB6844 cuesta {fare}", fact_ids=[FARE]),
            claim("c_hotel", "hotel", text="Hotel Centro, familiar", fact_ids=[HOTEL]),
            claim("c_budget", "constraints", text="Tope USD 4200", fact_ids=[BUDGET]),
            *extra,
        ],
        attributes={"total_usd": total},
    )


def _nothing(memory: GlobalMemoryState) -> None:
    return None


def _unrelated_change(memory: GlobalMemoryState) -> None:
    memory.add_passage(Passage(id="turn_15", text="Pide menu infantil.", created_at=T0))
    put_fact(memory, make_fact("Cliente", "ASKS_FOR", "Menu infantil", "turn_15"))


def _miami_rejection_with_ttl(memory: GlobalMemoryState) -> None:
    memory.facts[MIAMI].ttl_seconds = TTL


def _second_fare(memory: GlobalMemoryState) -> None:
    memory.add_passage(Passage(id="turn_15", text="IB6844 figura a USD 940.", created_at=T0))
    put_fact(memory, make_fact("Vuelo IB6844", "QUOTED_PRICE", "USD 940", "turn_15"))


def _drop_hotel_passage(memory: GlobalMemoryState) -> None:
    del memory.passages["turn_14"]


def _invalidate_hotel(memory: GlobalMemoryState) -> None:
    memory.facts[HOTEL].is_invalidated = True


def _correct_fare_passage(memory: GlobalMemoryState) -> None:
    text = "Correccion: vuelo IB6844 via Lisboa a USD 940."
    memory.add_passage(Passage(id="turn_13", text=text, created_at=T0))


def _two_checkin_times(memory: GlobalMemoryState) -> None:
    memory.add_passage(Passage(id="turn_15", text="Check-in 14 h y 18 h.", created_at=T0))
    put_fact(memory, make_fact("Hotel Centro", "CHECKIN_FROM", "14 h", "turn_15"))
    put_fact(memory, make_fact("Hotel Centro", "CHECKIN_FROM", "18 h", "turn_15"))


def _budget_without_rule(memory: GlobalMemoryState) -> None:
    memory.facts[BUDGET].metadata = {}


def _corroborate_hotel(memory: GlobalMemoryState) -> None:
    memory.add_passage(Passage(id="turn_15", text="Confirmado: familiar.", created_at=T0))
    put_fact(memory, make_fact("Hotel Centro", "HAS_ROOM", "Habitacion familiar", "turn_15"))


def build_cases() -> list[Case]:
    def want(*items: tuple[str, str, str]) -> Expected:
        return frozenset(items)

    layover = claim("c_layover", "flights", passage_ids=["turn_05"], uses=["Miami"])
    hotel_and_layover = ArtifactDraft(
        artifact_id="itinerary-v2",
        claims=[claim("c_hotel", "hotel", fact_ids=[HOTEL]), layover],
        attributes={"total_usd": 4100},
    )
    return [
        Case("1a itinerario valido", "1 normal", itinerary(), True),
        Case(
            "1b cita solo M_pas",
            "1 normal",
            itinerary(claim("c_weather", "extras", passage_ids=["turn_07"])),
            True,
        ),
        Case(
            "1c cambio ajeno tras el chequeo",
            "1 normal",
            itinerary(),
            True,
            after_check=_unrelated_change,
        ),
        Case(
            "1d rechazo de Miami ya vencido",
            "1 normal",
            hotel_and_layover,
            True,
            setup=_miami_rejection_with_ttl,
            checked_at=LATER,
            approve_at=LATER,
        ),
        Case(
            "2a hecho inventado",
            "2 cita invalida",
            itinerary(claim("c_x", "flights", fact_ids=["vuelo zz1--quoted_price--usd 1"])),
            False,
            want(
                ("MISSING_SOURCE", "c_x", "replace_citation"),
                ("INSUFFICIENT_EVIDENCE", "c_x", "add_source"),
            ),
            "blocked",
        ),
        Case(
            "2b pasaje inexistente",
            "2 cita invalida",
            itinerary(claim("c_x", "hotel", fact_ids=[HOTEL], passage_ids=["turn_99"])),
            False,
            want(("INVALID_PASSAGE", "c_x", "replace_citation")),
            "repair",
        ),
        Case(
            "2c afirmacion opcional sin cita",
            "2 cita invalida",
            itinerary(claim("c_x", "extras", text="Incluye spa", required=False)),
            False,
            want(
                ("MISSING_SOURCE", "c_x", "add_source"),
                ("MISSING_SOURCE", "c_x", "remove_claim"),
            ),
            "repair",
        ),
        Case(
            "3a tarifas contradictorias",
            "3 contradiccion/insuficiente",
            itinerary(),
            False,
            want(("UNRESOLVED_CONTRADICTION", "c_fare", "resolve_conflict")),
            "blocked",
            setup=_second_fare,
        ),
        Case(
            "3b hecho sin pasaje en M_pas",
            "3 contradiccion/insuficiente",
            itinerary(),
            False,
            want(
                ("INVALID_PASSAGE", "c_hotel", "add_source"),
                ("INSUFFICIENT_EVIDENCE", "c_hotel", "add_source"),
            ),
            "blocked",
            setup=_drop_hotel_passage,
        ),
        Case(
            "4 vence la tarifa (TTL)",
            "4 TTL en una rama",
            itinerary(),
            False,
            want(
                ("STALE_VERIFICATION", "flights", "reverify"),
                ("STALE_EVIDENCE", "c_fare", "refresh_fact"),
            ),
            "repair",
            approve_at=LATER,
            outdated_check=True,
        ),
        Case(
            "5a insumo invalidado tras el chequeo",
            "5 verificacion vieja",
            itinerary(),
            False,
            want(
                ("STALE_VERIFICATION", "hotel", "reverify"),
                ("STALE_EVIDENCE", "c_hotel", "refresh_fact"),
            ),
            "repair",
            after_check=_invalidate_hotel,
            outdated_check=True,
        ),
        Case(
            "5b pasaje corregido tras el chequeo",
            "5 verificacion vieja",
            itinerary(),
            False,
            want(("STALE_VERIFICATION", "flights", "reverify")),
            "repair",
            after_check=_correct_fare_passage,
            outdated_check=True,
        ),
        Case(
            "5c borrador editado tras el chequeo",
            "5 verificacion vieja",
            itinerary(),
            False,
            want(("STALE_VERIFICATION", "itinerary-v1", "reverify")),
            "repair",
            final_draft=itinerary(fare="USD 500"),
            outdated_check=True,
        ),
        Case(
            "6a escala rechazada (Miami)",
            "6 rechazo/fallo previo",
            itinerary(layover),
            False,
            want(("CONSTRAINT_VIOLATION", "c_layover", "replace_option")),
            "repair",
        ),
        Case(
            "6b reintento de hotel con HTTP 409",
            "6 rechazo/fallo previo",
            itinerary(
                claim("c_x", "hotel", passage_ids=["turn_03"], uses=["Hotel Puerta del Sol"])
            ),
            False,
            want(("TOOL_FAILURE_REPEAT", "c_x", "replace_option")),
            "repair",
        ),
        Case(
            "6c total sobre el presupuesto",
            "6 rechazo/fallo previo",
            itinerary(total=4350),
            False,
            want(("CONSTRAINT_VIOLATION", "itinerary-v1", "adjust_attribute")),
            "repair",
        ),
        Case(
            "L1 alias de la opcion rechazada (MIA)",
            "limite",
            itinerary(claim("c_x", "flights", passage_ids=["turn_05"], uses=["MIA"])),
            False,
            want(("CONSTRAINT_VIOLATION", "c_x", "replace_option")),
            "repair",
        ),
        Case(
            "L2 pasaje real que no dice eso",
            "limite",
            itinerary(claim("c_x", "extras", text="Seguro incluido", passage_ids=["turn_07"])),
            False,
            want(("INVALID_PASSAGE", "c_x", "replace_citation")),
            "repair",
        ),
        Case(
            "L3 contradiccion en relacion no declarada",
            "limite",
            itinerary(
                claim("c_x", "hotel", fact_ids=["hotel centro--checkin_from--14 h"])
            ),
            False,
            want(("UNRESOLVED_CONTRADICTION", "c_x", "resolve_conflict")),
            "blocked",
            setup=_two_checkin_times,
        ),
        Case(
            "L4 presupuesto sin regla en metadata",
            "limite",
            itinerary(total=4350),
            False,
            want(("CONSTRAINT_VIOLATION", "itinerary-v1", "adjust_attribute")),
            "repair",
            setup=_budget_without_rule,
        ),
        Case(
            "L5 evidencia extra que confirma el hotel",
            "limite",
            itinerary(),
            True,
            after_check=_corroborate_hotel,
        ),
    ]


def build_reuse_cases() -> list[ReuseCase]:
    return [
        ReuseCase("vence la tarifa (TTL)", _nothing, frozenset({"flights"}), as_of=LATER),
        ReuseCase("hotel invalidado", _invalidate_hotel, frozenset({"hotel"})),
        ReuseCase("pasaje de tarifa corregido", _correct_fare_passage, frozenset({"flights"})),
        ReuseCase("evidencia extra del hotel", _corroborate_hotel, frozenset(), limit=True),
    ]


# --- engines ------------------------------------------------------------------


@dataclass(frozen=True)
class Outcome:
    verdict: str
    defects: list[Defect] = field(default_factory=list)

    @property
    def approved(self) -> bool:
        return self.verdict == "accepted"


def primitive_claim_ok(item: ArtifactClaim, memory: GlobalMemoryState, as_of: datetime) -> bool:
    """What the current public API lets an integrator check for one claim."""
    if not item.fact_ids and not item.passage_ids:
        return False
    try:
        for fact_id in item.fact_ids:
            memory.expand_fact_evidence(fact_id)
            if memory.get_fact(fact_id).is_suppressed(as_of):
                return False
        for passage_id in item.passage_ids:
            memory.get_raw_passage(passage_id)
    except KeyError:
        return False
    return True


def primitive_gate(draft: ArtifactDraft, memory: GlobalMemoryState, as_of: datetime) -> bool:
    return all(primitive_claim_ok(item, memory, as_of) for item in draft.claims)


def run_case(case: Case, source: GlobalMemoryState) -> dict[str, Outcome]:
    memory = source.model_copy(deep=True)
    if case.setup:
        case.setup(memory)
    verifier = ArtifactVerifier(single_valued_relations=SINGLE_VALUED)
    first_gate = primitive_gate(case.draft, memory, case.checked_at)
    first_verdict = verifier.verify(case.draft, memory, as_of=case.checked_at)
    if case.after_check:
        case.after_check(memory)
    final = case.final_draft or case.draft
    gate = first_gate and primitive_gate(final, memory, case.approve_at)
    verdict = verifier.approve(final, first_verdict, memory, as_of=case.approve_at)
    return {
        BASELINE: Outcome("accepted"),
        PRIMITIVES: Outcome("accepted" if gate else "rejected"),
        EXPERIMENTAL: Outcome(verdict.verdict, verdict.defects),
    }


def run_reuse(case: ReuseCase, source: GlobalMemoryState) -> dict[str, set[str]]:
    memory = source.model_copy(deep=True)
    draft = itinerary()
    artifact = register_artifact(memory, draft.artifact_id, draft.dependencies(), as_of=T0)
    case.change(memory)
    failed = {c.branch for c in draft.claims if not primitive_claim_ok(c, memory, case.as_of)}
    report = check_artifact_freshness(artifact, memory, as_of=case.as_of)
    return {
        BASELINE: set(),
        PRIMITIVES: set(artifact.depends_on) - failed,
        EXPERIMENTAL: set(report.reused_branches),
    }


# --- metrics ------------------------------------------------------------------


@dataclass(frozen=True)
class Ratio:
    hits: int
    total: int

    def __str__(self) -> str:
        if not self.total:
            return "n/a"
        return f"{100.0 * self.hits / self.total:.1f} ({self.hits}/{self.total})"


@dataclass(frozen=True)
class Metrics:
    false_acceptance: Ratio
    false_rejection: Ratio
    stale_catch: Ratio
    branch_reuse: Ratio
    unsafe_reuse: Ratio
    defect_precision: Ratio
    defect_recall: Ratio


@dataclass(frozen=True)
class Evaluation:
    cases: list[tuple[Case, dict[str, Outcome]]]
    reuse: list[tuple[ReuseCase, dict[str, set[str]]]]

    def metrics(self, engine: str, *, limit: bool) -> Metrics:
        rows = [(c, o[engine]) for c, o in self.cases if (c.group == "limite") == limit]
        invalid = [o for c, o in rows if not c.valid]
        valid = [o for c, o in rows if c.valid]
        outdated = [o for c, o in rows if c.outdated_check]
        emitted = correct = expected = 0
        for case, outcome in rows:
            found = [(str(d.code), d.target_id, str(d.action.op)) for d in outcome.defects]
            emitted += len(found)
            correct += sum(item in case.expected for item in found)
            expected += len(case.expected)
        reused_ok = reusable = reused_stale = stale = 0
        for reuse_case, by_engine in self.reuse:
            if reuse_case.limit != limit:
                continue
            fresh = {"flights", "hotel", "constraints"} - reuse_case.stale
            reused_ok += len(by_engine[engine] & fresh)
            reusable += len(fresh)
            reused_stale += len(by_engine[engine] & reuse_case.stale)
            stale += len(reuse_case.stale)
        return Metrics(
            false_acceptance=Ratio(sum(o.approved for o in invalid), len(invalid)),
            false_rejection=Ratio(sum(not o.approved for o in valid), len(valid)),
            stale_catch=Ratio(sum(not o.approved for o in outdated), len(outdated)),
            branch_reuse=Ratio(reused_ok, reusable),
            unsafe_reuse=Ratio(reused_stale, stale),
            defect_precision=Ratio(correct, emitted),
            defect_recall=Ratio(correct, expected),
        )


async def evaluate() -> Evaluation:
    memory = (await build_session()).memory_state
    return Evaluation(
        cases=[(case, run_case(case, memory)) for case in build_cases()],
        reuse=[(case, run_reuse(case, memory)) for case in build_reuse_cases()],
    )


# --- cost ---------------------------------------------------------------------


@dataclass(frozen=True)
class Latency:
    facts: int
    retrieve_ms: float
    primitives_ms: float
    experimental_ms: float


def _median_ms(action: Callable[[], object], runs: int) -> float:
    samples: list[float] = []
    for _ in range(runs):
        start = time.perf_counter()
        action()
        samples.append((time.perf_counter() - start) * 1000)
    return statistics.median(samples)


async def measure_latency(extra_facts: int, runs: int = 50) -> Latency:
    """Median cost of a full check, approval and freshness pass on a valid draft."""
    retriever = await build_session(extra_facts)
    memory = retriever.memory_state
    draft = itinerary()
    verifier = ArtifactVerifier(single_valued_relations=SINGLE_VALUED)
    artifact = register_artifact(memory, draft.artifact_id, draft.dependencies(), as_of=T0)

    def primitives() -> None:
        primitive_gate(draft, memory, T0)
        primitive_gate(draft, memory, SOON)

    def experimental() -> None:
        verdict = verifier.verify(draft, memory, as_of=T0)
        verifier.approve(draft, verdict, memory, as_of=SOON)
        check_artifact_freshness(artifact, memory, as_of=SOON)

    retrieve_samples: list[float] = []
    for _ in range(max(3, runs // 10)):
        start = time.perf_counter()
        await retriever.retrieve("vuelo a Madrid y hotel familiar", as_of=T0)
        retrieve_samples.append((time.perf_counter() - start) * 1000)
    return Latency(
        facts=len(memory.facts),
        retrieve_ms=statistics.median(retrieve_samples),
        primitives_ms=_median_ms(primitives, runs),
        experimental_ms=_median_ms(experimental, runs),
    )


def count_lines(files: Iterable[str]) -> tuple[int, int]:
    """Existing files and their non-blank lines."""
    paths = [ROOT / name for name in files if (ROOT / name).exists()]
    lines = [line for path in paths for line in path.read_text(encoding="utf-8").splitlines()]
    return len(paths), sum(1 for line in lines if line.strip())


# --- output -------------------------------------------------------------------


def _table(header: Sequence[str], rows: Iterable[Sequence[object]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "| --- |" + " ---: |" * (len(header) - 1)]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def _metric_rows(evaluation: Evaluation, *, limit: bool) -> list[list[object]]:
    by_engine = [evaluation.metrics(engine, limit=limit) for engine in ENGINES]
    labels = (
        ("False Acceptance Rate (%) ↓", "false_acceptance"),
        ("False Rejection Rate (%) ↓", "false_rejection"),
        ("Stale Verification Catch Rate (%) ↑", "stale_catch"),
        ("Branch Reuse Rate (%) ↑", "branch_reuse"),
        ("Unsafe Reuse Rate (%) ↓", "unsafe_reuse"),
        ("Actionable Defect Precision (%) ↑", "defect_precision"),
        ("Defect Recall (%) ↑", "defect_recall"),
    )
    return [[label, *(getattr(m, name) for m in by_engine)] for label, name in labels]


def render_markdown(evaluation: Evaluation, latencies: Sequence[Latency] = ()) -> str:
    header = ["Metrica", *ENGINES]
    required = _metric_rows(evaluation, limit=False)
    if latencies:
        first = latencies[0]
        required.append(
            [
                f"Overhead de latencia (ms, {first.facts} hechos) ↓",
                "0",
                f"{first.primitives_ms:.3f}",
                f"{first.experimental_ms:.3f}",
            ]
        )
    production, support = count_lines(PRODUCTION_FILES), count_lines(SUPPORT_FILES)
    required.append(
        [
            "Complejidad (archivos / LOC no vacias) ↓",
            "0 / 0",
            "0 / 0 en el core",
            f"{production[0]} / {production[1]} + {support[0]} / {support[1]} test y bench",
        ]
    )
    case_rows = []
    for case, outcomes in evaluation.cases:
        cells = []
        for engine in ENGINES:
            outcome = outcomes[engine]
            wrong = "" if outcome.approved == case.valid else " (ERROR)"
            cells.append(outcome.verdict + wrong)
        case_rows.append([case.case_id, case.verdict, *cells])
    reuse_rows = [
        [case.case_id, *(", ".join(sorted(by_engine[engine])) or "-" for engine in ENGINES)]
        for case, by_engine in evaluation.reuse
    ]
    parts = [
        "### Suite requerida (casos 1 a 6)",
        _table(header, required),
        "### Casos limite (L1 a L5)",
        _table(header, _metric_rows(evaluation, limit=True)),
        "### Veredicto por caso",
        _table(["Caso", "Esperado", *ENGINES], case_rows),
        "### Ramas reutilizadas",
        _table(["Cambio", *ENGINES], reuse_rows),
    ]
    if latencies:
        parts += [
            "### Latencia (mediana, ms)",
            _table(
                ["Hechos en M_fac", "retrieve()", "Primitivas", "Experimental"],
                [
                    [
                        row.facts,
                        f"{row.retrieve_ms:.3f}",
                        f"{row.primitives_ms:.3f}",
                        f"{row.experimental_ms:.3f}",
                    ]
                    for row in latencies
                ],
            ),
        ]
    return "\n\n".join(parts)


async def run() -> str:
    evaluation = await evaluate()
    latencies = [await measure_latency(extra) for extra in (0, 1000, 5000)]
    return render_markdown(evaluation, latencies)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("deterministic",), default="deterministic")
    parser.parse_args(argv)
    print(asyncio.run(run()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
