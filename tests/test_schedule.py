"""Tests for the RTC schedule (`objectnav_eval.schedule`).

Simulator-free on purpose: the scheduler is pure bookkeeping over numpy arrays,
and the `d = 0` bit-identity invariant (LATENCY_MASKING.md section 8, invariant
1) is checked here against the executor's own anchoring arithmetic without a
checkpoint or a scene.
"""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[1]
for p in (str(_ROOT / "src"),):
    if p not in sys.path:
        sys.path.insert(0, p)

from continuous_demos.action_chunking import relative_to_pose  # noqa: E402
from objectnav_eval.schedule import (  # noqa: E402
    ChunkScheduler,
    DelaySource,
    chunk_differentials,
)

H, GAP = 20, 10


def arc_chunk(step: float = 0.02, turn: float = 0.03) -> np.ndarray:
    """A gentle constant-curvature chunk: every row anchored on the emission pose,
    like every real chunk."""
    diffs = np.tile([step, 0.0, turn], (H, 1))
    poses, x, y, th = [], 0.0, 0.0, 0.0
    for dx, dy, dth in diffs:
        x += math.cos(th) * dx - math.sin(th) * dy
        y += math.sin(th) * dx + math.cos(th) * dy
        th += dth
        poses.append([x, y, th])
    return np.array(poses)


def make(kind="fixed", delay=0, delay_max=0, overrun_rate=0.0, seed=0):
    return ChunkScheduler(GAP, DelaySource(kind, delay=delay, delay_max=delay_max,
                                           seed=seed), overrun_rate=overrun_rate,
                          seed=seed)


# ======================================================================================
# The differentials twin
# ======================================================================================
def test_chunk_differentials_recovers_the_generating_differentials():
    """`chunk_differentials` must invert the composition exactly -- it is the numpy twin
    of the training stack's decompose_chunk, and the prefix rows it emits must mean what
    the model's codec reads them as."""
    chunk = arc_chunk()
    diffs = chunk_differentials(chunk)
    assert np.allclose(diffs, np.tile([0.02, 0.0, 0.03], (H, 1)), atol=1e-12)


def test_chunk_differentials_are_anchor_free():
    """The same physical trajectory, expressed relative to two different anchors,
    yields the same differentials -- the property that keeps the frame problem out
    of the model. Built from one absolute trajectory re-expressed via
    `pose_to_relative`, so the two relative chunks genuinely differ row-wise."""
    from continuous_demos.action_chunking import pose_to_relative

    anchor_a = np.array([3.0, -1.0, 0.7])
    absolute = np.stack([relative_to_pose(anchor_a, row) for row in arc_chunk()])
    anchor_b = np.array([-2.0, 5.0, -1.3])
    chunk_a = np.stack([pose_to_relative(anchor_a, row) for row in absolute])
    chunk_b = np.stack([pose_to_relative(anchor_b, row) for row in absolute])
    assert not np.allclose(chunk_a, chunk_b)  # the inputs really differ...
    # ...but their differentials only differ at row 0, whose delta is measured
    # FROM the anchor itself; rows 1+ are anchor-free, and those are exactly the
    # rows a commitment is sliced from (the tail starts at row `gap` > 0).
    da, db = chunk_differentials(chunk_a), chunk_differentials(chunk_b)
    assert np.allclose(da[1:], db[1:], atol=1e-12)


# ======================================================================================
# d = 0 identity, tiling, and the reciprocal chaining
# ======================================================================================
def test_d0_is_the_executors_own_anchoring_exactly():
    """Invariant 1: with d = 0 the plan is exactly the anchored rows [0, gap) --
    bit-identical to what ChunkExecutor.execute has always produced."""
    sched = make("fixed", delay=0)
    sched.reset(0)
    anchor = np.array([1.0, 2.0, 0.5])
    chunk = arc_chunk()
    prefix, d = sched.observe(anchor)
    assert d == 0 and prefix.shape == (0, 3)
    plan = sched.accept(chunk)
    expected = np.stack([relative_to_pose(anchor, chunk[j]) for j in range(GAP)])
    assert np.array_equal(plan.setpoints, expected)
    assert plan.committed == 0 and not plan.tossed


@pytest.mark.parametrize("d", [0, 1, 3, 10])
def test_interval_is_exactly_tiled_for_every_d(d):
    sched = make("fixed", delay=d)
    sched.reset(0)
    pose = np.zeros(3)
    prefix, d0 = sched.observe(pose)
    assert d0 == 0, "first decision has no tail; d = 0 is stated, not emergent"
    plan = sched.accept(arc_chunk())
    assert plan.setpoints.shape == (GAP, 3)
    prefix, d1 = sched.observe(plan.setpoints[-1])
    assert d1 == d and prefix.shape == (d, 3)
    plan = sched.accept(arc_chunk())
    assert plan.setpoints.shape == (GAP, 3)
    assert plan.committed == d


def test_commitment_continues_the_previous_chunks_plan():
    """The reciprocal chaining: interval k+1's committed rows are the previous chunk's
    anchored rows [gap, gap+d) -- the previous plan continued, never re-anchored."""
    d = 4
    sched = make("fixed", delay=d)
    sched.reset(0)
    anchor0 = np.array([0.3, -0.2, 0.1])
    chunk0 = arc_chunk()
    sched.observe(anchor0)
    sched.accept(chunk0)
    prefix, _ = sched.observe(np.array([9.9, 9.9, 9.9]))  # live pose is NOT the anchor
    plan = sched.accept(arc_chunk(step=0.01))
    expected_committed = np.stack(
        [relative_to_pose(anchor0, chunk0[GAP + j]) for j in range(d)]
    )
    assert np.allclose(plan.setpoints[:d], expected_committed, atol=1e-12)
    # And the prefix is the previous chunk's differentials at exactly those rows.
    assert np.allclose(prefix, chunk_differentials(chunk0)[GAP:GAP + d], atol=1e-12)


def test_variable_d_sequence_chains_without_gaps_or_double_booking():
    sched = make("uniform", delay_max=10, seed=7)
    sched.reset(3)
    chunks, anchors = [], []
    pose = np.zeros(3)
    last_plan = None
    for k in range(6):
        prefix, d = sched.observe(pose)
        chunk = arc_chunk(step=0.01 + 0.002 * k)
        plan = sched.accept(chunk)
        assert plan.setpoints.shape == (GAP, 3)
        if k > 0:
            # committed rows continue the PREVIOUS chunk from ITS anchor
            expected = np.stack(
                [relative_to_pose(anchors[-1], chunks[-1][GAP + j]) for j in range(d)]
            ) if d else np.zeros((0, 3))
            assert np.allclose(plan.setpoints[:d], expected, atol=1e-12)
        chunks.append(chunk)
        anchors.append(pose.copy())
        pose = plan.setpoints[-1].copy()
        last_plan = plan
    assert last_plan is not None


# ======================================================================================
# Overrun: toss, hold, zero prefix
# ======================================================================================
def test_overrun_holds_the_last_commanded_pose_and_zeroes_the_next_prefix():
    d = 3
    sched = make("fixed", delay=d)
    sched.reset(0)
    sched.observe(np.zeros(3))
    sched.accept(arc_chunk())
    prefix, _ = sched.observe(np.zeros(3))
    plan = sched.accept(arc_chunk(), d_actual=d + 1)   # late: toss
    assert plan.tossed
    hold = plan.setpoints[d - 1]
    assert np.array_equal(plan.setpoints[d:], np.tile(hold, (GAP - d, 1)))
    # next decision: prefix is d zeros, commitment holds the same pose
    prefix, d2 = sched.observe(np.zeros(3))
    assert d2 == d and np.array_equal(prefix, np.zeros((d, 3)))
    plan2 = sched.accept(arc_chunk())
    assert np.array_equal(plan2.setpoints[:d], np.tile(hold, (d, 1)))
    assert sched.trace[-2]["tossed"] and not sched.trace[-1]["tossed"]


def test_overrun_injection_is_reproducible_and_traced():
    a = make("fixed", delay=2, overrun_rate=0.5, seed=11)
    b = make("fixed", delay=2, overrun_rate=0.5, seed=11)
    for sched in (a, b):
        sched.reset(1)
        pose = np.zeros(3)
        for _ in range(8):
            sched.observe(pose)
            sched.accept(arc_chunk())
    assert [t["tossed"] for t in a.trace] == [t["tossed"] for t in b.trace]
    assert any(t["tossed"] for t in a.trace) and not all(t["tossed"] for t in a.trace)


# ======================================================================================
# Contracts that must fail loudly
# ======================================================================================
def test_protocol_misuse_raises():
    sched = make("fixed", delay=0)
    sched.reset(0)
    with pytest.raises(RuntimeError, match="accept"):
        sched.accept(arc_chunk())
    sched.observe(np.zeros(3))
    with pytest.raises(RuntimeError, match="observe"):
        sched.observe(np.zeros(3))


def test_headroom_and_length_changes_raise():
    sched = make("fixed", delay=10)
    sched.reset(0)
    sched.observe(np.zeros(3))
    with pytest.raises(ValueError, match="headroom"):
        sched.accept(arc_chunk()[:15])          # H - gap = 5 < max_delay = 10
    sched = make("fixed", delay=2)
    sched.reset(0)
    sched.observe(np.zeros(3))
    sched.accept(arc_chunk())
    sched.observe(np.zeros(3))
    with pytest.raises(ValueError, match="length changed"):
        sched.accept(arc_chunk()[:15])


def test_delay_draws_are_a_separate_reproducible_stream():
    a, b = DelaySource("uniform", delay_max=10, seed=5), DelaySource(
        "uniform", delay_max=10, seed=5)
    a.reset(2)
    b.reset(2)
    assert [a.draw() for _ in range(20)] == [b.draw() for _ in range(20)]
    b.reset(3)
    assert [a.draw() for _ in range(20)] != [b.draw() for _ in range(20)]


def test_exp_delay_source_matches_the_training_law():
    """base**d weights over [0, delay_max] -- the geometric law the RTC checkpoints
    trained under; RL rollouts default to it so conditioned behavior gets gradient
    over the distribution it will see."""
    src = DelaySource("exp", delay_max=10, base=0.8, seed=9)
    src.reset(0)
    draws = np.array([src.draw() for _ in range(4000)])
    assert draws.min() >= 0 and draws.max() <= 10
    counts = np.bincount(draws, minlength=11).astype(float)
    assert bool((counts[:-1] >= counts[1:] * 0.8).all()), "must decay ~geometrically"
    assert abs(draws.mean() - 3.07) < 0.35   # E[d] ~ 3.07 at base 0.8, d_max 10
    assert src.max_delay == 10
    with pytest.raises(ValueError, match="base"):
        DelaySource("exp", delay_max=10, base=1.0)


def test_pending_commitment_is_exactly_the_plan_prefix():
    sched = make("fixed", delay=4)
    sched.reset(0)
    sched.observe(np.zeros(3))
    sched.accept(arc_chunk())
    sched.observe(np.array([1.0, 2.0, 0.3]))
    pending = sched.pending_commitment()
    plan = sched.accept(arc_chunk())
    assert pending is not None and np.array_equal(pending, plan.setpoints[:4])
    assert sched.pending_commitment() is None
