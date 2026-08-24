"""The RTC schedule: who drives the robot while the model thinks.

This module is the single home of the latency-masking schedule specified in
``docs/LATENCY_MASKING.md`` and formalized (reciprocal view, glossary) in
``spatial_training/docs/RTC_TRAINING.md``. Both rollout paths -- this repo's
:class:`~objectnav_eval.runner.EpisodeRunner` and spatial_training's continuous
RL env actor -- consume it, so the schedule exists exactly once.

The reciprocal schedule, in one paragraph: nothing is "committed" when a chunk
is generated -- the chunk merely carries a **tail**, its rows past the first
``gap``. At each observation the scheduler draws ``d`` from the delay source,
slices the first ``d`` tail rows as the **commitment** (they will drive the
robot while the model thinks), and hands their body-frame differentials to the
policy as the prefix it must be consistent with. When the chunk arrives, the
interval is exactly tiled: ``d`` committed ticks, then ``gap - d`` fresh ticks
from the new chunk; the new chunk's own tail is retained in full. ``d`` is
always the *assumed* delay -- configured or sampled, never a measured latency
(LATENCY_MASKING.md section 3) -- so nothing here reads a clock.

Two representations ride together, on purpose:

* The commitment is retained as **global setpoints**, computed once from the
  chunk's own observation anchor. Committed ticks continue the previous chunk's
  plan; re-anchoring them on a later pose would shift the plan by whatever
  tracking error accumulated and double-apply it.
* The prefix crossing to the policy is **commanded body-frame differentials**
  (LATENCY_MASKING.md section 8, invariant 3) -- anchor-free, so the same
  numbers whichever chunk they are read from, which is what keeps the frame
  problem out of the model entirely.

The scheduler owns no simulator and no clock; it is pure bookkeeping over
numpy arrays, which is what makes the ``d = 0`` bit-identity invariant testable
without a checkpoint or a scene. It is, however, importable only where
``objectnav_eval`` is (the ``vln`` environment): the ``executor`` import below
pulls ``habitat_sim`` transitively. Both consumers -- this repo's runner and
spatial_training's env actor -- live there, so this costs nothing today; if a
sim-free consumer ever appears, move ``_body_delta`` out of ``executor`` rather
than copying it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from continuous_demos.action_chunking import relative_to_pose
from objectnav_eval.executor import _body_delta


def chunk_differentials(poses: np.ndarray) -> np.ndarray:
    """Anchor-relative chunk rows -> per-tick body-frame differentials.

    The numpy twin of the training stack's ``bin_codec.decompose_chunk`` (and the
    same maths as :meth:`TickRecord.commanded_body_delta`): row ``j`` is the
    motion during tick ``j`` expressed in the robot's frame at the start of that
    tick, with row 0 measured from the anchor (the origin of the relative frame).
    Kept next to the scheduler because the prefix rows it emits must mean exactly
    what the model's codec will read them as.
    """
    poses = np.asarray(poses, dtype=np.float64).reshape(-1, 3)
    out = np.zeros_like(poses)
    prev = np.zeros(3, dtype=np.float64)
    for j, row in enumerate(poses):
        out[j] = _body_delta(prev, row)
        prev = row
    return out


class DelaySource:
    """Where ``d_assumed`` comes from (LATENCY_MASKING.md section 4).

    ``fixed`` (the sweep that produces the figure) and ``uniform`` (does the
    rollout match what training saw) -- the two sources whose ``d`` is known at
    request time and reproducible from flags plus a seed. They are the
    degenerate cases of the full interface: ``draw()`` returns ``d_assumed`` at
    request time, and the scheduler records the realized trace so a run can be
    replayed. A ``measured`` source would be told ``d_actual`` on arrival; that
    plumbing lands with real-hardware deployment, not before.

    Draws come off a SEPARATE stream seeded ``seed + episode_index``: if they
    shared the policy's generator, changing the delay policy would perturb the
    policy's own samples and no difference would be attributable.
    """

    KINDS = ("fixed", "uniform", "exp")

    def __init__(self, kind: str, delay: int = 0, delay_max: int = 0, seed: int = 0,
                 base: float = 0.8):
        if kind not in self.KINDS:
            raise ValueError(f"delay source must be one of {self.KINDS}, got {kind!r}")
        if kind == "fixed" and delay < 0:
            raise ValueError(f"fixed delay must be >= 0, got {delay}")
        if kind in ("uniform", "exp") and delay_max < 0:
            raise ValueError(f"{kind} delay_max must be >= 0, got {delay_max}")
        if kind == "exp" and not 0.0 < base < 1.0:
            raise ValueError(f"exp base must be in (0, 1), got {base}")
        self.kind = kind
        self.delay = int(delay)
        self.delay_max = int(delay_max)
        self.base = float(base)
        self.seed = int(seed)
        self._rng = np.random.default_rng(self.seed)
        # The geometric law RL rollouts default to, matching the RTC checkpoints'
        # own training draw (spatial_training's `sample_prefix_len` with the same
        # base): weights base**d over [0, delay_max], normalized once here.
        if kind == "exp":
            w = self.base ** np.arange(self.delay_max + 1, dtype=np.float64)
            self._probs = w / w.sum()
        else:
            self._probs = None

    @property
    def max_delay(self) -> int:
        """The largest ``d`` this source can emit -- what the chunk length is
        validated against (``max_delay <= H - gap``)."""
        return self.delay if self.kind == "fixed" else self.delay_max

    def reset(self, episode_index: int = 0) -> None:
        self._rng = np.random.default_rng(self.seed + int(episode_index))

    def draw(self) -> int:
        if self.kind == "fixed":
            return self.delay
        if self.kind == "exp":
            return int(self._rng.choice(self.delay_max + 1, p=self._probs))
        return int(self._rng.integers(0, self.delay_max + 1))


@dataclass
class IntervalPlan:
    """One decision interval's worth of motion: exactly ``gap`` global setpoints,
    the first ``committed`` of which continue the previous chunk (or the hold
    fallback) and the rest of which are the arriving chunk's fresh span."""

    setpoints: np.ndarray  # (gap, 3) global [X, Y, theta]
    d_assumed: int
    committed: int  # == d_assumed; named so consumers read intent, not algebra
    tossed: bool = False


class ChunkScheduler:
    """The reciprocal schedule. Protocol per decision: ``observe()`` then
    ``accept()``, strictly alternating; ``reset()`` between episodes.

    Invariants carried from LATENCY_MASKING.md section 8:

    * the observation clock is the CALLER's -- nothing here shifts it;
    * every interval is exactly ``gap`` ticks, tiled ``d`` committed +
      ``gap - d`` fresh, for any ``d`` sequence;
    * the splice index equals the prefix length -- both are ``d_assumed``, held
      in one field;
    * the prefix is commanded differentials, never achieved poses;
    * with ``d = 0`` everywhere, ``accept()`` returns exactly the anchored rows
      ``[0, gap)`` -- what ``ChunkExecutor.execute`` has always produced.

    Overrun (``d_actual > d_assumed``, or the injection coin) tosses the chunk:
    the rest of the interval holds the last COMMANDED pose (fallback A --
    commanded, not achieved, so the commanded velocity is zero and invariant 3
    survives), and the tail empties, so the next prefix is ``d`` zeros. A tossed
    chunk's stop flag goes with it: the observation it came from is stale by
    definition (the doc's open question, resolved for consistency).
    """

    def __init__(self, gap: int, source: DelaySource, overrun_rate: float = 0.0,
                 seed: int = 0):
        if gap < 1:
            raise ValueError(f"gap must be >= 1, got {gap}")
        if not 0.0 <= overrun_rate <= 1.0:
            raise ValueError(f"overrun_rate must be in [0, 1], got {overrun_rate}")
        self.gap = int(gap)
        self.source = source
        self.overrun_rate = float(overrun_rate)
        self._overrun_seed = int(seed)
        # Separate stream from the delay draws for the same attribution reason:
        # switching injection on must not change which delays were drawn.
        self._overrun_rng = np.random.default_rng(self._overrun_seed)
        self._tail_setpoints: Optional[np.ndarray] = None
        self._tail_diffs: Optional[np.ndarray] = None
        self._hold_pose: Optional[np.ndarray] = None
        self._pending: Optional[Dict[str, Any]] = None
        self._chunk_len: Optional[int] = None
        self.trace: List[Dict[str, Any]] = []

    # -- protocol -----------------------------------------------------------
    def reset(self, episode_index: int = 0) -> None:
        self.source.reset(episode_index)
        self._overrun_rng = np.random.default_rng(self._overrun_seed + int(episode_index))
        self._tail_setpoints = self._tail_diffs = self._hold_pose = None
        self._pending = None
        self._chunk_len = None
        self.trace = []

    def observe(self, pose: np.ndarray) -> tuple:
        """Called at each observation, with the pose the observation was taken
        from. Draws ``d``, slices the commitment, and returns
        ``(prefix_diffs (d, 3), d_assumed)`` -- the two things that cross to the
        policy with the request. ``d = 0`` at the first decision of an episode:
        there is no tail, stated rather than falling out of the loop.
        """
        if self._pending is not None:
            raise RuntimeError("observe() called twice without accept(): the "
                               "schedule alternates strictly")
        anchor = np.asarray(pose, dtype=np.float64).reshape(3).copy()
        if self._tail_setpoints is None and self._hold_pose is None:
            d = 0
        else:
            d = int(self.source.draw())
        if self._hold_pose is not None:
            committed = np.repeat(self._hold_pose[None, :], d, axis=0)
            prefix = np.zeros((d, 3), dtype=np.float64)
        elif d > 0:
            committed = self._tail_setpoints[:d].copy()
            prefix = self._tail_diffs[:d].copy()
        else:
            committed = np.zeros((0, 3), dtype=np.float64)
            prefix = np.zeros((0, 3), dtype=np.float64)
        self._pending = {"d": d, "anchor": anchor, "committed": committed}
        return prefix, d

    def pending_commitment(self) -> Optional[np.ndarray]:
        """The committed setpoints of the CURRENT decision -- ``observe()``
        called, ``accept()`` not yet. What an opportunistic executor may run
        while the policy computes: these rows are exactly what ``accept()``
        will place at ``plan.setpoints[:d]``, so executing them early changes
        wall-clock and nothing else. ``None`` outside the observe->accept
        window; a ``(0, 3)`` array at ``d = 0``."""
        if self._pending is None:
            return None
        return self._pending["committed"]

    def accept(self, chunk_poses: np.ndarray, d_actual: int = 0) -> IntervalPlan:
        """Called when the chunk arrives. Returns the interval's
        :class:`IntervalPlan` and retains the chunk's full tail for the next
        ``observe()``. ``d_actual`` defaults to 0 -- "always on time"; every
        ``d_actual <= d_assumed`` produces an identical trajectory, so the knob
        exists solely to inject overruns (as does ``overrun_rate``).
        """
        if self._pending is None:
            raise RuntimeError("accept() called without a preceding observe()")
        pending, self._pending = self._pending, None
        d, anchor, committed = pending["d"], pending["anchor"], pending["committed"]

        poses = np.asarray(chunk_poses, dtype=np.float64).reshape(-1, 3)
        self._validate_chunk_len(len(poses))

        # The injection coin is drawn UNCONDITIONALLY when the rate is on, so a
        # real d_actual fault landing on the same step does not skip a draw and
        # shift every later injection -- the streams stay independently
        # reproducible when the two mechanisms are combined.
        injected = (self.overrun_rate > 0.0
                    and bool(self._overrun_rng.random() < self.overrun_rate))
        tossed = (int(d_actual) > d) or injected
        if tossed:
            # Fallback A: hold the last COMMANDED pose for the rest of the
            # interval. With no commitment (d = 0) that is the observation
            # anchor -- the robot has not been commanded anywhere since.
            hold = committed[-1] if d > 0 else anchor
            bridge = np.repeat(hold[None, :], self.gap - d, axis=0)
            plan = np.concatenate([committed, bridge], axis=0)
            self._tail_setpoints = self._tail_diffs = None
            self._hold_pose = hold.copy()
        else:
            setpoints = np.stack(
                [relative_to_pose(anchor, poses[j]) for j in range(len(poses))]
            )
            plan = np.concatenate([committed, setpoints[d:self.gap]], axis=0)
            self._tail_setpoints = setpoints[self.gap:]
            self._tail_diffs = chunk_differentials(poses)[self.gap:]
            self._hold_pose = None
        self.trace.append(
            {"d_assumed": d, "d_actual": int(d_actual), "tossed": tossed}
        )
        return IntervalPlan(setpoints=plan, d_assumed=d, committed=d, tossed=tossed)

    # -- internals ----------------------------------------------------------
    def _validate_chunk_len(self, n: int) -> None:
        """The headroom must exist and must not change mid-episode.

        ``max_delay <= H - gap`` is checked on the first chunk, when ``H`` is
        first known -- a source configured beyond the chunk's budgeted overlap
        would otherwise slice short and silently walk the schedule backwards.
        A mid-episode length change breaks every retained index and raises for
        the same reason the executor refuses an empty chunk: loudly.
        """
        if self._chunk_len is None:
            if n < self.gap:
                raise ValueError(
                    f"chunk has {n} rows but gap={self.gap}: nothing to execute"
                )
            if self.source.max_delay > n - self.gap:
                raise ValueError(
                    f"delay source can emit d={self.source.max_delay} but the chunk "
                    f"budgets only H - gap = {n} - {self.gap} = {n - self.gap} rows "
                    "of headroom (d <= H - gap, LATENCY_MASKING.md section 1)"
                )
            self._chunk_len = n
        elif n != self._chunk_len:
            raise ValueError(
                f"chunk length changed mid-episode: {self._chunk_len} -> {n}"
            )
