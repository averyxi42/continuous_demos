# Latency masking: moving while the model thinks

**A chunk requested from the observation at tick `t` is not available at tick `t`.
Something has to drive the robot in between, and that something has to be
consistent with the chunk that eventually arrives.**

This document specifies how inference delay is simulated in this harness, who
decides how large it is, and what happens when the delay exceeds what was
planned for. It is a design document for a mechanism that is **partly built**;
see [Status](#9-status-and-what-is-deliberately-not-built) for what exists.

The approach follows real-time chunking (RTC, [arXiv:2506.07339]) and its
training-time variant ([arXiv:2512.05964], Black/Ren/Equi/Levine, Dec 2025). The
harness deliberately implements neither masking algorithm: it implements the
*schedule* both of them share, and the choice between them lives on the model
side.

---

## The three things to internalize

> **1.** The prefix length **is** the delay. The prefix crosses the wire with the
> request, so the delay must be known *before* inference starts — which is why a
> measured latency cannot be the delay the model is conditioned on.
>
> **2.** Observations stay on a fixed clock. Nothing — not a slow model, not a
> tossed chunk — shifts when the next observation happens. That invariant is what
> keeps the whole schedule static and computable in advance.
>
> **3.** At `H = 2s`, which is exactly the shipped 2.5 Hz configuration, the
> overrun fallback's tail **is** the next chunk's prefix. No amount of cleverness
> in bridging the gap changes what the model is conditioned on afterwards.

---

## Contents

1. [The three parameters and the one constraint](#1-the-three-parameters-and-the-one-constraint)
2. [The schedule](#2-the-schedule)
3. [Two delays, and only one of them is a schedule](#3-two-delays)
4. [Who sets the delay](#4-who-sets-the-delay)
5. [Overrun handling](#5-overrun-handling)
6. [The zero-prefix hazard](#6-the-zero-prefix-hazard)
7. [What every run must record](#7-what-every-run-must-record)
8. [Invariants that must not break](#8-invariants-that-must-not-break)
9. [Status, and what is deliberately not built](#9-status-and-what-is-deliberately-not-built)
10. [Provenance](#10-provenance)

---

## 1. The three parameters and the one constraint

| symbol | this repo | meaning |
| --- | --- | --- |
| `H` | chunk length (`fm_n_ticks`, checkpoint-carried) | prediction horizon: how many actions a chunk contains |
| `s` | `--gap` | execution horizon: control ticks executed per observation |
| `d` | *new* | inference delay, in control ticks |

`dt` is **0.04 s for every model in this project** and has never changed. One
control tick is 40 ms.

The constraint is `d <= H - s`: the arriving chunk must still have actions left
after the ones consumed during the delay. It is the same constraint as the
paper's Figure 1.

**The overlap `H - s` is not slack that happened; it was budgeted for this.**
Every run to date has generated it and thrown it away — `ChunkExecutor.execute`
truncates to `gap = min(self.gap, len(poses))` (`executor.py:258`). Latency
masking up to `d = H - s` therefore costs no additional generation.

| corpus | `H` | `s` | max `d` | max delay | fraction of a step maskable |
| --- | --- | --- | --- | --- | --- |
| `v2_25hz` | 10 | 5 | 5 | 200 ms | 100% |
| **`v2_25hz_obs2.5hz`** | **20** | **10** | **10** | **400 ms** | **100%** |
| `v2_25hz_obs1hz` | 30 | 25 | 5 | 200 ms | 20% |

The middle row is the target configuration. Note `H = 2s` there exactly, which
has consequences in §5 that are not obvious.

For calibration: the paper's real-world runs measured 108 ms (training-time RTC)
and 135 ms (inference-time RTC) end-to-end on a 50 Hz robot. At 25 Hz those are
`d = 3` and `d = 4` — comfortably inside the headroom, and the regime worth
sweeping first.

### `s` is not a free variable here

General RTC treats the execution horizon as something to shrink so the robot
re-observes as fast as inference allows. **This project does not.** Observations
are budgeted at a fixed 2.5 Hz — generous for model latency, still reactive — and
`s` stays welded to the corpus's `obs_stride_frames` for the reason
`docs/SAMPLE101_EVALS.md` gives: a mismatched `--gap` executes a fraction of each
chunk and presents as a slow, weak policy without erroring.

Consequences worth stating, because they make this a *simpler* problem than
general RTC:

* The schedule is fully static, computable from `(H, s, d)` alone.
* A `d` sweep holds the policy-step rate fixed, so runs are comparable in both
  policy steps and sim time. The episode budget currency question
  (`docs/GEOMETRIC_BUDGET.md`) does not arise between `d` values — only between
  the three corpora above.

A future in which the model chooses its own decision frequency reintroduces `s`
as a variable, and with it a coupling worth recording now: **`d <= H - s` means a
model asking for a longer execution horizon shrinks its own room to think.**
The two compete for the same `H`. The dataset layer already supports variable
spacing — `reconstruct_reference_trajectory` derives each row's realized gap from
consecutive `frame_index` values and never reads a stride parameter
(`action_chunking.py:97-103`) — so the constraint, not the corpus format, is what
that future has to answer.

### What this removes from data generation

`SpacingConfig`'s random observation-stride modes were introduced as a *proxy* for
varying inference latency (`action_chunking.py:69-76`). Once the delay is modelled
explicitly as a prefix, that proxy has no remaining motivation, and the corpora
actually in use are fixed-stride anyway.

The randomness does not disappear, it relocates: training-time conditioning
samples `d` per example, because the delay is not known in advance. Randomness
moves from *when the next observation lands* to *how much of this chunk is
already committed*, which is the axis on which it means something. Any future
non-uniform observation spacing should therefore be motivated by something
intentional — faster re-observation when the robot moves faster, or in cluttered
geometry — and a corpus mixing that motivation with the old latency-proxy one is
not readable after the fact.

---

## 2. The schedule

Deadline-driven, on a fixed observation clock. Chunk `k` is requested at tick
`ks`; its local index `j` corresponds to absolute tick `ks + j`.

```
tick ks         observe, issue request k.
                prefix = the d actions committed for ticks [ks, ks+d)
tick ks + d     DEADLINE.
                on time -> splice chunk k at local index d; execute [d, d+s)
                late     -> toss chunk k; run an overrun fallback for s ticks
tick (k+1)s     observe, issue request k+1.  UNCONDITIONALLY.
```

So each chunk uses local `[0, d)` as its given prefix, executes local `[d, d+s)`,
and leaves local `[d+s, H)` unused. That unused tail is the region inference-time
RTC soft-masks with decaying weights and training-time RTC ignores; at `d = H - s`
it vanishes.

### Why the prefix is well-defined

Chunk `k+1`'s prefix covers absolute ticks `[(k+1)s, (k+1)s + d)`. Under normal
operation those ticks are executed by chunk `k`, at its local indices `[s, s+d)` —
which exist iff `s + d <= H`, the same constraint again. The prefix is therefore
always a contiguous run of actions from exactly one chunk, never a splice of two.

That holds because `d <= s`, which `d <= H - s` guarantees only while **`H <= 2s`**.
At the target config `H = 2s` exactly, so `d <= s` with equality at `d = 10`.
**If `H` ever exceeds `2s`, `d > s` becomes reachable and the prefix spans two
chunks** — chunk `k`'s executed range begins at local `d`, so a prefix window
opening at local `s < d` reaches back into chunk `k-1`. That is an assumption to
write down, not to discover.

### The delay is a scheduling fiction

Nothing blocks. The sim advances `d` ticks on the previous chunk and splices; no
wall-clock is consumed and a slow model does not make the run slower. This is
what makes a measured-latency source cheap to try.

---

## 3. Two delays

The prefix length must be fixed at request time; a measured latency is only known
after inference returns. These are therefore two different quantities and
conflating them is the failure this section exists to prevent.

| | `d_assumed` | `d_actual` |
| --- | --- | --- |
| known | at request time | on arrival |
| decides | prefix length, splice index | whether the deadline was met |
| in the paper | — | — (held equal, never named) |
| in simulation | the swept parameter | fault injection only |
| on real hardware | a policy you commit to | what the GPU did |

**Every `d_actual` in `[0, d_assumed]` produces an identical trajectory.** The
schedule is determined by `d_assumed` alone. So ordinary simulation runs set
`d_actual = 0` — "always on time" — and the knob exists solely to inject overruns.

It is kept as a tick count rather than a boolean because a `measured` source
produces one naturally, and because a fallback other than the default reads its
magnitude.

### The three cases

* `d_actual < d_assumed` — chunk arrives early, held until the deadline.
  Harmless; reactivity was paid for and not used.
* `d_actual == d_assumed` — the design point.
* `d_actual > d_assumed` — **overrun.** The robot has executed past the point the
  arriving chunk assumes. Splicing at `d_assumed` walks it backwards in the
  chunk's own frame; splicing at `d_actual` conditions the model on a prefix of
  the wrong length. Neither raises, both produce a plausible trajectory, and §5
  is the answer.

---

## 4. Who sets the delay

`d_assumed` comes from a registrable **delay source**, in the same idiom as
`EpisodeSource`, `GoalSource` and the policy-backend registry. There is no single
right distribution, because there is no single question:

| source | `d` known | reproducible | the question it answers |
| --- | --- | --- | --- |
| **`fixed`** | request time | from flags | *does prefix conditioning beat naive async* — the sweep that produces the figure |
| **`uniform`** | request time | from seed | *does the rollout match what training saw* |
| **`fitted`** | request time | from seed | *would it survive our latency profile*, including burstiness |
| **`measured`** | on arrival | **no** | *does it survive this GPU, today* |

`fixed` is the default and the one to build first: a sweep over fixed `d` is the
experiment, and the other three are variance on top of a result that does not yet
exist.

Two properties the interface needs from the start, because retrofitting either is
how the silent version happens:

1. It returns `d_assumed` at request time.
2. It is *told* `d_actual` on arrival, so the overrun rate is measurable rather
   than assumed to be zero.

Sources where the two are equal by construction (`fixed`, `uniform`, `fitted`) are
the degenerate case of that interface, not a different one.

### Discipline

* **Separate RNG stream.** If `d` draws come off the same generator as the flow
  head's noise, changing the delay policy perturbs the policy's samples and no
  difference is attributable. Independent stream, seeded `seed + episode_count`
  like everything else here.
* **One quantization site.** `d = ceil(latency / dt)`. At `dt = 0.04` a whole band
  of latencies collapses onto one tick; that is fine, but it needs one definition.
* **i.i.d. draws understate the tail.** Real latency is bursty — contention arrives
  in runs. Consecutive overruns are the regime that actually breaks splicing, and
  a clean `uniform` result is not deployment evidence.
* **`measured` breaks flag-reproducibility**, which this package is otherwise
  organized around. The answer is not to refuse it but to record the realized `d`
  trace, so a `measured` run replays as a `scripted` one — the same move
  `GeometricBudget` makes so a finished run can be re-scored rather than re-run.

---

## 5. Overrun handling

On overrun the chunk is **tossed**, not spliced late. A fallback drives the `s`
ticks from the deadline to the next splice.

### The arithmetic that decides which fallbacks are possible

At the deadline (absolute tick `ks + d`), the previous chunk `k-1` sits at its
local index `s + d`. It has `H - (s + d)` actions left. The bridge needs `s` ticks.
So the previous chunk covers the bridge iff

> **`2s + d <= H`**

and the uncovered tail is `max(0, 2s + d - H)` ticks, which lands at the **end** of
the bridge — exactly where the next chunk's prefix window is.

| regime | uncovered | next prefix is |
| --- | --- | --- |
| `H >= 2s + d` | 0 | entirely real commanded motion |
| `2s < H < 2s + d` | `2s + d - H`, less than `d` | **mixed** — real motion then fallback, discontinuous inside the prefix |
| `H == 2s` | exactly `d` | entirely fallback |
| `H < 2s` | `2s + d - H`, more than `d` | entirely fallback, plus part of the earlier bridge |

**At the shipped configuration `H = 2s = 20`, the uncovered tail is exactly `d`,
which is exactly the prefix window.** Continuing the previous chunk changes the
robot's motion during the bridge but *cannot* change what the next chunk is
conditioned on. None of the three corpora in §1 satisfies `H >= 2s + d` for any
`d > 0` — `v2_25hz` and `v2_25hz_obs2.5hz` sit at `H = 2s`, and `v2_25hz_obs1hz`
at `H = 30 < 2s = 50` covers only `5 - d` ticks of a 25-tick bridge. Supporting
full coverage is a **corpus-cut decision** — `H >= 2s + d_max` — not a runtime one.

The mixed regime should be avoided outright: a prefix containing a discontinuity
is worse than a prefix that is uniformly anything.

### The trade-off a longer `H` buys and sells

These two desirable properties are **mutually exclusive for `d > 0`**:

* a single-chunk prefix in normal operation needs `H <= 2s` (§2);
* a real-motion prefix after an overrun needs `H >= 2s + d`.

A corpus cut for one forgoes the other. The current corpora take the first, which
is the right default: normal operation is every step of every run, and an overrun
is a rare event that does not exist at all until deployment is imminent. A
multi-chunk prefix is not fatal — it is still just "what the robot did" — but it
splices two chunks' outputs, and its continuity at that seam is precisely what
prefix conditioning is supposed to provide rather than something to assume.

### Fallback A — hold position (default)

Insert a chunk of zero relative actions. The robot comes to a stop for `s` ticks
and the next chunk conditions on `d` zeros.

Zeros mean the same thing in both representations in play here — anchor-relative
poses and per-tick body differentials — so the toss introduces no ambiguity
between the harness's space and the codec's.

* **For:** trivially simple; composes when overruns repeat; physically safe (a
  stopped robot cannot drive into geometry); the prefix is exactly defined.
* **Against:** the zero prefix is rare in the corpus — see §6.

### Fallback B — coast on the last commanded differential

Repeat the last commanded per-tick differential for the bridge. The prefix is then
a constant-velocity segment, which is abundant in the corpus rather than rare.

* **For:** in-distribution prefix; no discontinuity in the executed trajectory.
* **Against:** drives blind on a stale action for up to `s` ticks (400 ms). The
  robot navmesh is already optimistic for a 0.28 m base
  (`docs/POINTNAV_GENERATION.md`), so coasting into geometry is a real outcome, not
  a hypothetical. `robot_contacts` in `executor.py` is what would measure it.

### Fallback C — continue the previous chunk

Execute the previous chunk's remaining actions, falling back to A or B for the
uncovered tail.

* **Only meaningful when `2s + d <= H`**, which no current corpus satisfies. At
  `H = 2s` it is strictly cosmetic with respect to conditioning.
* Recorded here so that a future corpus cut with `H >= 2s + d_max` has the
  reasoning available, and so nobody re-derives the constraint wrongly. It is
  easy to check only the prefix window and conclude `2d + s <= H`; that is the
  wrong inequality.

### Why this is a named strategy and not an inlined branch

"How a tossed chunk is absorbed" is a choice with at least three defensible
answers whose relative merit is an empirical question, and the executed
trajectory, the next prefix and the collision exposure all differ between them.
Inlining one is the kind of decision this codebase has regretted before.

---

## 6. The zero-prefix hazard

Fallback A conditions the next chunk on zeros. That asks the model to be
continuous with a stop — which is prefix conditioning working exactly as designed,
applied to an input meaning "stationary". The robot *is* stopped, so continuity
from rest is physically correct. The question is whether this model accelerates
out of it.

**This repo has already run the adjacent experiment.** From the
`--boundary-policy` work:

| | exactly-zero ticks | chunks with a frozen second half |
| --- | --- | --- |
| `keep` (default) | **0.79%** | — |
| `clamp` | **11.70%** | **11.65%** |

Trained on `clamp`, the policy stood still for long stretches — "a head that
models the conditional distribution puts mass on 'do nothing', and freezing is
self-reinforcing", observed directly in rollout video. A separate prior
measurement puts settling at 2-4% of training data but 21-70% of rollout ticks.

Those results are about zero *targets*, not zero *conditioning*, so they do not
transfer directly. But they establish that this policy family has a freezing
attractor and that near-stationary signals feed it. The failure to design against
is therefore not the one-chunk hiccup:

> **overrun -> zero prefix -> model continues at zero -> sustained freeze**,
> spending no geometric budget while it happens.

Two consequences:

1. **The training `d` distribution should deliberately include zero prefixes.**
   Otherwise "resume from rest mid-episode" is seen roughly once per episode, at
   spawn, and almost nowhere else.
2. **Post-overrun recovery needs its own instrument** — ticks-until-motion-resumed,
   not episode success. An overrun costing `s` ticks and one triggering a 200-tick
   freeze are indistinguishable in the aggregate metrics.

The `GeometricBudget` sim-time backstop is what would end such an episode, since a
frozen agent spends no geometric units. That is the existing design working, not a
reason to relax the instrument above.

---

## 7. What every run must record

An overrun is a legitimate event, not an error, and must be counted rather than
smoothed — the same discipline episode screening follows.

* the realized `(d_assumed, d_actual)` trace, per policy step
* the overrun count and rate, with a reason code
* which fallback was in force
* the tossed chunk's stats, flagged as tossed — inference happened and its latency
  is real data even though its actions were discarded

A recorded `d` trace is what turns an irreproducible `measured` run into a
replayable `scripted` one.

---

## 8. Invariants that must not break

1. **`d = 0` is bit-identical to the current harness.** Request at `ks`, arrives at
   `ks`, executes local `[0, s)` — the existing behaviour exactly. This is the first
   test to write, it needs no checkpoint (`--policy forward` or `goal_pursuit`
   suffice), and it is the same standard `--panoramic` / `--no-phases` were held to.
2. **The observation clock never shifts.** Not for a slow model, not for a tossed
   chunk. Request `k+1` is issued at `(k+1)s` unconditionally.
3. **The prefix is commanded actions, never achieved poses.** Training conditions
   on ground-truth chunk actions, so deployment must feed back what the model
   previously *asked for*. See the open question below.
4. **`d <= s`**, which `d <= H - s` guarantees only while `H <= 2s`. Above that
   the prefix window reaches back into the previous chunk (§2).
5. **The splice index equals the prefix length.** Both are `d_assumed`. If they
   ever differ, the model is conditioned on a window it did not execute.

### Open questions

* **Commanded vs achieved.** Invariant 3 keeps the model in distribution but means
  it is conditioned on motion the robot did not quite perform, while the next chunk
  is anchored where the robot actually ended up. Both are individually correct and
  the combination is a real inconsistency, larger here than on a well-tracking
  manipulator. `TrackingDiagnostic` in `probes.py` already measures the gap
  (commanded vs achieved displacement, lag, undershoot, saturation); read it for the
  2.5 Hz corpus at `gap 10` before deciding whether this is a footnote or a
  constraint.
* **Does a tossed chunk's stop decision go with it?** Consistency says yes — the
  observation it came from is stale by definition — but discarding a stop can cost a
  success outright.
* **Step 0 has no previous chunk.** `d = 0` for the first request, stated rather
  than falling out of the loop structure. The robot is stationary at spawn, so
  nothing is lost.
* **Does the PID controller actually hold on a repeated setpoint?** Fallback A
  issues `setpoint == current pose`, `s` times. It should hold. This is a physics
  sim and "should" is what the empirical-verification rule exists for.

---

## 9. Status, and what is deliberately not built

**Built (branch `rtc`, both repos, 2026-08-23).** The schedule lives in
`objectnav_eval/schedule.py` (`ChunkScheduler` + `DelaySource`, `fixed` and
`uniform`), in the *reciprocal* formalization written up in
`spatial_training/docs/RTC_TRAINING.md` — commitment decided at observation
time from the previous chunk's retained full tail, one `(gap, 3)` global
setpoint block per interval, executed via `ChunkExecutor.execute_setpoints`.
The runner routes through it under `--delay-source`; the prefix crosses the
wire only when non-empty (a `d = 0` request is byte-identical to a pre-RTC
one); the flow backend refuses a prefix on a checkpoint whose
`fm_config.rtc_delay_max` is absent; every run records the per-step
`(d_assumed, d_actual, tossed)` trace in its shard-level records (the merged
top-level jsonl drops it, as it does the other rich fields). The masking algorithm is the paper's
*training-time* conditioning, implemented in `spatial_training`'s flow module
(inference-time inpainting was deliberately not built — see RTC_TRAINING.md
§8). The `d = 0` identity holds at the scheduler level by test
(`tests/test_schedule.py`) **and end to end in the simulator**: two-episode
`--policy forward` runs under `--delay-source none` vs `fixed --delay 0`
produced bit-identical full per-episode records (every field including the
trajectory and tick data; only wall-clock and the delay bookkeeping differ),
and a `--delay 3` run executed the schedule with the expected trace
(`d_0 = 0`, then 3 committed ticks per decision). The overrun path (injection
via `--overrun-rate`) implements fallback A only.

**Overrun handling is future-proofing.** `d_actual` is only ever exercised when
deployment on a real machine is imminent, which is the eventual goal but not near.
It is specified here — rather than deferred entirely — because the `d_assumed` /
`d_actual` split has to be in the interface from the start, and because the
fallback arithmetic in §5 constrains a *corpus-cut* decision that would otherwise
be made without it.

**Disturbance recovery is expected to need RL.** An imitation-trained policy has
no reason to recover gracefully from a forced stop mid-episode; it has never seen
one. The overrun handler is therefore best understood as a **disturbance
injector**, whose value is (a) validating deployment behaviour once that is close,
and (b) providing a disturbance to train against under RL. Evaluating a
supervised checkpoint under injected overruns measures how far outside its
training distribution the disturbance is — which is worth knowing, but is not the
same as measuring whether the system is deployable.

**Not built, and not this document's subject:** the masking algorithm itself.
Inference-time inpainting (pseudoinverse guidance inside the Euler loop) and
training-time action conditioning (per-token flow timestep, clean prefix rows,
postfix-only loss) both sit behind the same `generate(observation, prefix, d)`
interface — which is the paper's own framing and the reason this harness can be
built before that choice is made.

### One trap for whoever implements the model side

The repo's flow codec integrates **`t = 1` (noise) down to `t = 0` (data)**
(`FlowActionCodec.generate`). The paper's Algorithm 1 integrates the other way,
with `tau = 1.0` meaning *clean* — so its `time = where(prefix_mask, 1.0, time)`
becomes `0.0` here. Transcribing it literally pins the prefix rows at pure noise.
It will run, produce a well-formed chunk, and print a number.

Relatedly, the head's latent space is **per-tick body-frame differentials**, not
anchor-relative poses (`generate` returns differentials; `denormalize` is
`compose_chunk(generate(...))`, `bin_codec.py:87-125`). A differential is
anchor-free, so a prefix expressed that way is the same numbers whether anchored
at `t` or `t + d` — which is why the frame problem stays confined to the executor
and never reaches the model. `decompose_chunk(previous_poses[:d])` is exactly the
previous chunk's first `d` differential rows.

---

## 10. Provenance

**Verified in this repo:** the `H` / `s` / `dt` table (`docs/SAMPLE101_EVALS.md`,
which pins `--gap` per corpus); the discarded overlap (`executor.py:258`); the
per-chunk re-anchoring (`executor.py:262`); the differential latent space and the
`t = 1 -> 0` integration direction (`flow_matching_head.py`, `bin_codec.py`); the
`boundary_policy` zero-tick measurements (this repo's `--boundary-policy` commit
and `tests/test_action_chunking.py`).

**Derived here, and checked numerically over all four `(H, s)` configurations in
this document for every legal `d`:** the schedule and its index arithmetic;
`d <= s` following from `H <= 2s`; the `uncovered = max(0, 2s + d - H)` bridging
result and the four regimes in §5.

**Cited, not reproduced:** everything attributed to [arXiv:2512.05964] and
[arXiv:2506.07339] — the comparative results, the real-world latencies, and the
three training-time changes. Nothing in this repo has reproduced them.

**From prior work, not re-measured here:** the settling figures (2-4% of training
data, 21-70% of rollout ticks).

[arXiv:2506.07339]: https://arxiv.org/abs/2506.07339
[arXiv:2512.05964]: https://arxiv.org/abs/2512.05964

---

## Scope

This document covers the harness: the schedule, the delay sources, and the
overrun semantics. It does not cover the masking algorithm, which is a model-side
concern, or the training recipe, which lives in `/Projects/spatial_training`.
