"""Locks the deterministic numbers of the harness/loop/graph benchmark."""

from __future__ import annotations

from benchmarks.verify_harness_loop_graph import (
    BASELINE,
    EXPERIMENTAL,
    PRIMITIVES,
    Ratio,
    evaluate,
    render_markdown,
)


async def test_required_suite_separates_the_three_engines() -> None:
    evaluation = await evaluate()
    baseline = evaluation.metrics(BASELINE, limit=False)
    primitives = evaluation.metrics(PRIMITIVES, limit=False)
    experimental = evaluation.metrics(EXPERIMENTAL, limit=False)

    assert baseline.false_acceptance == Ratio(12, 12)
    assert primitives.false_acceptance == Ratio(6, 12)
    assert experimental.false_acceptance == Ratio(0, 12)
    assert experimental.false_rejection == Ratio(0, 4)
    assert experimental.stale_catch == Ratio(4, 4)
    assert experimental.branch_reuse == primitives.branch_reuse == Ratio(6, 6)
    assert primitives.unsafe_reuse == Ratio(1, 3)
    assert experimental.unsafe_reuse == Ratio(0, 3)
    assert experimental.defect_precision == experimental.defect_recall == Ratio(17, 17)
    for case, outcomes in evaluation.cases:
        if case.group != "limite":
            assert outcomes[EXPERIMENTAL].verdict == case.verdict, case.case_id


async def test_known_limits_are_still_limits() -> None:
    """If one of these improves, update the report instead of hiding the change."""
    limits = (await evaluate()).metrics(EXPERIMENTAL, limit=True)
    assert limits.false_acceptance == Ratio(4, 4)
    assert limits.false_rejection == Ratio(1, 1)
    assert limits.branch_reuse == Ratio(2, 3)


async def test_render_includes_both_suites() -> None:
    """Latency is left out on purpose: measuring it takes seconds."""
    rendered = render_markdown(await evaluate())
    assert "False Acceptance Rate" in rendered
    assert "Casos limite" in rendered
    assert "Latencia" not in rendered
