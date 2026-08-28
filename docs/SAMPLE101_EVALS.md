# Running the standard policy evaluation (`sample101`)

Every closed-loop policy number quoted in this project since 2026-08-06 comes from one
episode set, one navmesh and one command shape. This document is how to reproduce them
and how to read them. If you are about to evaluate a checkpoint, read the two
"silently wrong" sections first -- both failure modes produce plausible numbers rather
than errors.

## The episode set

**`sample101`** -- 101 episode ids from HM3D ObjectNav `val`, drawn once and reused so
that every run is paired against every other:

    /Projects/spatial_training/dump/eval_system/episode_sets/sample101_ids.txt

Pass it verbatim; do not re-sample. Runs that draw their own episodes are not
comparable to anything in the results table, and a differently-packed set silently
changes which seed each episode gets (this happened once and invalidated ~19 of 36
"paired" episodes).

    IDS=$(cat /Projects/spatial_training/dump/eval_system/episode_sets/sample101_ids.txt)

On `--navmesh dataset` all 101 are scored. On `--navmesh robot` only ~70 survive
screening, which is one of several reasons those two are not comparable.

## The command

```bash
cd /Projects/habitat_physical_nav

/workspace/conda/envs/vln/bin/python scripts/eval_objectnav_policy.py \
  --episodes   /Projects/spatial_training/data/datasets/objectnav/hm3d/v1/val \
  --scene-root /Projects/spatial_training/data/scene_datasets \
  --output-dir /Projects/spatial_training/dump/eval_system/pose_v5/<RUN_NAME> \
  --episode-ids "$IDS" \
  --ckpt <checkpoint dir> \
  --policy-python   /workspace/conda/envs/longnav_vlm/bin/python \
  --policy-sys-path /Projects/spatial_training/src \
  --policy-backend <BACKEND> --policy-seed 1000 \
  --max-steps <CAP> --dt 0.04 --gap <GAP> \
  --success-distance 1.0 --distance-to VIEW_POINTS \
  --seed 0 --navmesh dataset --fresh-sim-per-episode \
  --no-pose-injection \
  --auto-stop --auto-stop-delay <DELAY> \
  --pid-preset baseline --keep-tracking-series      # video records by DEFAULT;
                                                   # --no-record-video to skip it
```

**`--no-pose-injection` is part of the command, not an option.** ObjectNav in this
project is the NOPOSE format: the SFT `objectnav_nopose` corpus carries no pose, and the
RL conversation templates reproduce it byte for byte. A checkpoint can still *declare* a
pose spec -- v3 and everything warm-started from it do, because their mixtures include
pose-bearing PointNav -- and the bridge will then inject pose unless told not to. So
omitting this flag silently evaluates an ObjectNav policy under a condition it was never
trained for, and the run completes normally with a lower number.

This invalidated the 2026-08-15 RL rows below, whose command was assembled from this
block back when it did not carry the flag.

**A correction, so this note is not over-read.** A 2026-08-24 v8 stop-head run was also
missing the flag, and I initially attributed its 8-point oracle deficit against the anchor
to that. That attribution was WRONG. A paired ablation on one fixed checkpoint (v8
ck1800, pose on vs off, everything else identical) found pose injection makes **no
difference to navigation**: +/-1.3 points, p ~ 0.74, at both the 70 s and 140 s budgets.
The deficit was real in both conditions. Run with the flag because it is the matched
condition for a NOPOSE-format policy -- not because omitting it is what moves oracle
success, which on the evidence it does not. **Diff your flags against the run script that produced the
number you are comparing to** (`dump/eval_system/run_sample400_pair.sh` for the anchor),
not against this template alone.

The simulator (`vln`, habitat_sim) and the model (`longnav_vlm`, transformers +
flash-attn) **cannot share a Python environment** -- their dependency sets conflict.
The harness runs the policy in a second interpreter over a unix socket, which is what
`--policy-python` and `--policy-sys-path` are for.

`--fresh-sim-per-episode` is not optional for comparable numbers: without it
`HabitatRobotSim.reset()` leaks physics state between episodes.

Working launch scripts for every run below live in
`/Projects/spatial_training/dump/eval_system/run_*.sh` -- copy the nearest one rather
than assembling flags by hand.

## Silently wrong #1: `--gap` must match the corpus

**`--dt` is 0.04 for every model in this project.** The control tick rate has never
changed. What changes is `--gap`, the number of ticks executed per observation, and it
**must equal the `obs_stride_frames` of the corpus the checkpoint trained on**:

| trained on | obs rate | chunk len | `--gap` |
|---|---|---|---|
| `v2_25hz` | 5 Hz | 10 | **5** |
| `v2_25hz_obs2.5hz` | 2.5 Hz | 20 | **10** |
| `v2_25hz_obs1hz` | 1 Hz | 30 | **25** |

A wrong `--gap` executes a fraction of each chunk and discards the rest. It does not
error. It presents as a slow, weak policy. (The same trap in `--dt` once cost a run
that was silently executing at 0.8x speed.)

Confirm from the checkpoint itself rather than the run name:

```bash
python -c "import json; c=json.load(open('<ckpt>/turn_vector_head_config.json'));
print(c.get('fm_n_ticks') or c.get('target_shape'))"
```

## Silently wrong #2: budget is in POLICY steps, not seconds

`--max-steps` and `--auto-stop-delay` count **policy steps**, and one policy step is
`gap * dt` seconds. So the same `--max-steps` buys different amounts of sim time at
different rates. **Compare models at matched sim time, not matched steps.**

| rate | `--gap` | 70 s | 140 s | 350 s |
|---|---|---|---|---|
| 5 Hz | 5 | `--max-steps 350` | 700 | 1750 |
| 2.5 Hz | 10 | `--max-steps 175` | 350 | 875 |
| 1 Hz | 25 | `--max-steps 70` | 140 | 350 |

`--auto-stop-delay` scales the same way; **6.0 s** is the convention (30 / 15 / 6 steps
at gap 5 / 10 / 25). A delay mismatch changes `success` without changing the oracle
metrics, which is one more reason to read the oracle ones.

## Backends

| head | flags |
|---|---|
| flow matching (v8/v9/v10) | `--policy-backend flow_rollout` (no `--policy-decode`; one generation mode by design) |
| autoregressive (v11) | `--policy-backend ar_rollout --policy-decode sample` |
| regression / vector | `--policy-backend vector_rollout` |
| bin head | `--policy-backend bin_rollout --policy-decode sample` |
| **CNF** | **no backend exists.** `VectorRolloutPolicy.from_checkpoint` fails (it routes through `TurnVectorRegressor.from_pretrained`, which strictly loads the flow's ~170 tensors into a `TargetNormalizer`). `VectorRolloutPolicy(TurnFlowPolicy.from_pretrained(dir, proc), proc, cfg)` does load and decode -- so this is a construction change, not a new rollout implementation. |
| blind controls | `--policy forward` or `--policy zero` |

`--policy-decode` matters more than the checkpoint for sampling heads: on one bin-head
checkpoint, `sample` gave 0.178 success against `argmax`'s 0.067. Always state which.

## Which metrics to read

**Read the oracle metrics.** None of the current checkpoints has a stop classifier, and
evaluation runs with `--auto-stop`, so termination is driven by the harness. `success`
measures whether the agent was still within 1 m when forced termination fired -- i.e. it
measures `--auto-stop-delay`. `spl` inherits that.

| metric | use it? | why |
|---|---|---|
| `oracle_success` | **yes** | ever reached within `--success-distance`. Stop-independent. |
| `npwpl` | **yes** | progress toward goal, normalised by start distance, weighted by path length. Reads `min_m` and `path_at_min_m` only -- stop-independent. |
| `min_m` | yes | closest approach |
| `oracle_spl` | **no, it is broken** | see below |
| `success`, `spl`, `soft_spl` | no | harness-driven termination |

### `oracle_spl` is currently wrong

`OracleSPL.update_metric` freezes path length incorrectly and returns **1.000** on
episodes where the agent travelled further than the geodesic before first reaching the
goal -- 12 of 13 such episodes in one run. Recompute it:

```python
ospl = start_m / max(start_m, path_at_min_m) if oracle_success else 0.0
```

Both columns appear as `oSPL_rep` (as reported) and `oSPL_fix` (recomputed) in the
results below. The defect inverts conclusions: on the budget comparison the reported
column makes a longer episode look like an *efficiency gain*, where the corrected one
shows it flat or falling.

### `--navmesh dataset`, not `robot`

`dataset` is the default since 2026-08-06. On `robot` the agent is a physics body that is
**not constrained to the mesh**, so `snap_point` can resolve its proxy across an island
boundary and the metric silently starts measuring a *different goal instance*: on
`wcojb4TFT35:0#26` a 4.4 cm step moved the proxy 2.73 m and `distance_to_goal` fell
6.193 -> 1.189 in one tick, with 168 of 320 ticks breaking the 1-Lipschitz bound. Zero
violations for the same trajectory on `dataset`.

Screening also differs (101 scored vs ~70), so **runs on different meshes are not
comparable at all**. Everything before 2026-08-06 used `robot`; see
`docs/OBJECTNAV_EVAL.md`.

## Episode sets: `sample101`, `sample400`, and the two id notations

Read this before pooling, splicing or converting episode lists. Established
2026-08-15 by resolving every set through the loader; the naive string mapping is
wrong and looks plausible.

**The sets.**

| set | n | defined in | notation |
|---|---|---|---|
| `sample400` | 400 | `spatial_training/src/longnav/constants.py['sample400']` | `SCENE_k` |
| `sample101` | 101 | `constants.py['sample101']` **and** `dump/eval_system/episode_sets/sample101_ids.txt` | `SCENE_k` / uid |
| `sample400` (uid form) | 400 | `dump/eval_system/episode_sets/sample400_ids.txt` (generated 2026-08-15) | uid |

Verified relations, all exact: **`sample101` (both notations) is the SAME set** (101/101),
and **`sample101` is a strict subset of `sample400`** (101/101). `sample400` minus
`sample101` = 299 episodes.

**The two notations, and why converting by string is wrong.**

* `SCENE_k` (constants.py): `k` is the **0-based index** into that scene's episode list
  as `ObjectNavFileSource` loads it.
* uid (`episodes.py::_convert`): `f"{scene}:{episode_id}"`, plus a `#N` suffix **only when
  that (scene, episode_id) key repeats**. HM3D val reuses `episode_id` heavily (most are
  `0`), so nearly every uid carries a suffix -- and **`N` is an occurrence counter, not an
  episode index**. `mv2HUxq3B53:0#56` is the 56th episode in that scene carrying
  `episode_id == 0`, not episode 56.

Mapping `SCENE_k` -> uid by reading the number after `#` therefore mismatches: it scores
19/101 where the truth is 101/101. Convert through the loader instead:

```python
from objectnav_eval.episodes import ObjectNavFileSource
eps = ObjectNavFileSource(Path(".../hm3d/v1/val")).load()      # 2000 episodes
per = collections.defaultdict(list)
for e in eps: per[e.uid.split(":")[0]].append(e.uid)           # per-scene, in load order
uid = per[scene][k]                                            # SCENE_k -> uid
```

**The splicing rule (this is the trap).** Per-episode seeds are assigned as
`seed + episode_count` (`objectnav_eval/bridge.py`) -- i.e. by **position in the run's
sequence**, not by episode identity. So the same episode gets a different seed in a
101-episode run than in a 400-episode run. Consequences:

* You may NOT form a 400-episode result by concatenating an existing 101-run with a fresh
  299-run **unless both checkpoints being compared use exactly the same packing for both
  halves** -- otherwise the paired comparison silently pairs different-seeded episodes.
  This is the failure the warning at the top of this document refers to.
* The cheap-looking optimisation "sample101 is a subset, so only run the other 299" is
  therefore only safe as a matched pair of partial runs. Running the full set for every
  checkpoint you intend to compare is the boring, correct default.

**Pose injection is part of the comparison, and has already bitten.** The documented
cotrain-v3 anchor (`pose_v5/cotrain_v3_ckpt12000_sample101_dsnavmesh_NOPOSE`, oracle
0.663) was run with `--no-pose-injection`; the 2026-08-15 RL evals (`a09_ck55`,
`a09_ck303`) were **not**, though the RL training templates are the nopose format. The
configs are otherwise identical (175 steps, dt 0.04, gap 10, success_distance 1.0,
navmesh dataset, auto-stop 15, policy-seed 1000, seed 0, flow_rollout, pid baseline). Treat
the 0.663 -> 0.713 delta as carrying this confound until a matched pair exists. When
comparing checkpoints, diff the two `objectnav_eval_results.json` `config` blocks and
require zero differences outside `ckpt`/`output_dir`/`episode_ids`/`gpus`.

## Results

All: `sample101`, `--navmesh dataset`, n=101, flow-matching head with planar-SE(2) pose
injection. `turns_k` = thousands of observation-turns of supervision consumed
(`steps x obs_per_episode`), which is the honest training measure since slower corpora
yield fewer turns per step.

### Decision frequency, at matched 70 s

| run | Hz | ckpt | turns_k | oracle_succ | oSPL_rep | oSPL_fix | NPWPL | min_m | path_m |
|---|---|---|---|---|---|---|---|---|---|
| v8 | 5.0 | 5800 | 594 | 0.366 | 0.164 | 0.139 | 0.266 | 3.49 | 23.6 |
| v9 | 2.5 | 2000 | 101 | 0.426 | 0.230 | 0.191 | 0.296 | 3.31 | 27.6 |
| **v9** | **2.5** | **9600** | 485 | 0.535 | 0.334 | **0.265** | **0.358** | 2.94 | 23.4 |
| v10 | 1.0 | 5400 | 109 | 0.495 | 0.271 | 0.217 | 0.308 | 3.13 | 23.1 |
| v10 | 1.0 | 8400 | 169 | 0.525 | 0.306 | 0.248 | 0.333 | 2.64 | 24.5 |
| **v10** | **1.0** | **20000** | 402 | **0.564** | 0.306 | 0.246 | 0.341 | **2.52** | 22.3 |

5 Hz is last on every oracle metric **while having consumed the most supervision of any
run**. 2.5 Hz and 1 Hz are statistically indistinguishable (all paired CIs span zero).

Behavioural, same runs: `flip_rate` falls monotonically with rate -- 0.022 / 0.017 /
0.014 against the training corpus's 0.0076. All policies under-drive (0.34-0.45 vs the
corpus's 0.517).

### Episode budget, same checkpoint

| Hz | ckpt | sim s | oracle_succ | oSPL_fix | NPWPL | min_m | path_m |
|---|---|---|---|---|---|---|---|
| 2.5 | 9600 | 70 | 0.535 | 0.265 | **0.358** | 2.94 | 23.4 |
| 2.5 | 9600 | 140 | 0.653 | 0.265 | 0.317 | 2.18 | 37.1 |
| 1.0 | 5400 | 70 | 0.495 | 0.217 | **0.308** | 3.13 | 23.1 |
| 1.0 | 5400 | 350 | **0.743** | 0.205 | 0.238 | 1.76 | **64.7** |

More time buys arrivals and destroys efficiency, at both rates (all paired deltas
significant). The extreme case is 1 Hz at 350 s: the highest oracle success anywhere at
the lowest NPWPL anywhere -- 64.7 m of path to reach goals a straight line would cover
in ~7. That is searching, not navigating.

### Flow-SDE RL on the cotrain-v3 SFT policy (2026-08-15)

The first RL checkpoints in this project to be measured on `sample101`. Both are from
`flow_sde_freezehead_a09` (frozen head, SFT merged into the base, a=0.9, lr 2e-6,
ref-KL measured not constrained; see spatial_training `docs/FLOW_SDE_RL.md`). The
training pool was `v1_train8x4` -- **24 episodes over 4 HM3D train scenes**, and the
run's own "eval" is that same set, so these are the only held-out numbers it has.

> **THESE TWO RL ROWS ARE NOT COMPARABLE TO THE ANCHOR.** They were run WITH pose
> injection; the anchor was run with `--no-pose-injection`. ObjectNav in this project is
> the NOPOSE format -- the RL conversation templates reproduce the SFT nopose corpus
> byte-for-byte -- so pose-on is not even the matched condition for the RL policy. The
> cause was copying `run_v9_eval.sh` (a pose model's script) without diffing its flags.
> A matched `sample400` pair (both checkpoints, `--no-pose-injection`, identical packing)
> supersedes these numbers; until it lands, quote nothing from this table as a gain over
> SFT. What DOES survive is the ck55 -> ck303 movement, since those two share flags.

| checkpoint | RL delta norm | oracle_succ | oracle_spl | success | spl | pose |
|---|---|---|---|---|---|---|
| SFT anchor (cotrain-v3 ck12000) | -- | 0.663 | 0.434 | -- | -- | **off** |
| a09 ck55 | 0.011 | 0.663 | 0.397 | 0.554 | 0.225 | **on (mismatched)** |
| a09 ck303 | 0.024 | 0.713 | 0.456 | 0.584 | 0.270 | **on (mismatched)** |

"RL delta norm" is the Frobenius norm of the RL LoRA's effective delta on one probe
module, against the SFT adapter's 1.075 on the same module -- i.e. the policy moved
~1% of an SFT-adapter's worth by ck55 and ~2% by ck303.

Read carefully:

* ck303 reads +0.050 oracle success and +0.022 oracle_spl against the anchor, but see
  the warning above -- that delta spans a pose-injection difference and is not a
  measurement of RL gain. The contamination story below is unaffected: it concerns the
  val scenes themselves, on 20 val scenes the model has never seen (contamination audited: the SFT mixture is MP3D
  ObjectNav + HM3D-**train** PointNav, 0 of 86,093 rows on any HM3D val scene, and no
  ancestor checkpoint in the warm-start chain saw one either).
* At n=101 the standard error is ~0.045, so **+0.050 is ~1.1 s.e. -- suggestive, not
  significant**. What raises it above noise-shaped: all four metrics moved the same
  way, the gain grew with policy displacement between two checkpoints of one run
  (0.663 -> 0.713 as the delta doubled), and no single category carries it.
* It contradicts the natural prior that 24 episodes cannot transfer. If real, the
  transferred quantity is presumably EXECUTION (approach, path efficiency) rather than
  scene knowledge -- consistent with oSPL being what moved most on the training pool.
* Both evals use a COMPOSED checkpoint. That run merged the SFT LoRA into the base, so
  its saved adapter is the RL delta alone; the harness checkpoint is the exact
  rank-stack of SFT+RL into one r=256/alpha=512 adapter (verified 0.0 error). Feeding
  the raw RL adapter to the harness would evaluate the pretrained VLM plus a 1% delta
  and score near zero -- that ck55 landed exactly on the SFT anchor is the check that
  the composition is right.

### Training direction

5 Hz models get **worse** with training (v7: spl 0.141 -> 0.115 -> 0.067 across
ck5800/9800/11200, `frozen_frac` tripling to 0.514); 2.5 and 1 Hz improve monotonically
(v9 spl 0.104 -> 0.196; v10 0.149 -> 0.171 -> 0.185). A training confound cannot flip the
sign of a derivative, which is the strongest evidence that the rate effect is real.

## Where the raw data lives

    /Projects/spatial_training/dump/eval_system/pose_v5/<RUN>/
        objectnav_eval_results.json    aggregate metrics
        objectnav_eval_results.jsonl   one line per episode (the summary record)
        shards/shard_N.json            the exact config the workers ran
        shards/shard_N_results.json    FULL per-episode records: trajectory, tracking,
                                       motion, contact, coherence, pose_injected
        shards/shard_N.log             per-episode lines as they complete
        videos/<scene>_<ep>.mp4        real-time playback
        logs/policy_shard<N>.log       the policy server, incl. which head loaded

The run directories for the table above:

    pose_v8_flow_ckpt5800_sample101_dsnavmesh
    pose_v9_2p5hz_ckpt2000_sample101_dsnavmesh
    pose_v9_2p5hz_ckpt9600_sample101_dsnavmesh
    pose_v9_2p5hz_ckpt9600_sample101_dsnavmesh_350st
    pose_v10_1hz_ckpt5400_sample101_dsnavmesh
    pose_v10_1hz_ckpt5400_sample101_dsnavmesh_STEPPARITY
    pose_v10_1hz_ckpt8400_sample101_dsnavmesh
    pose_v10_1hz_ckpt20000_sample101_dsnavmesh

**Field names differ between the two levels.** The summary `.jsonl` uses `start_m`,
`min_m`, `path_at_min_m`; the shard `_results.json` uses `geodesic_start_m`,
`min_distance_to_goal_m`, `path_at_min_m`. Reading one set against the other silently
yields zeros.

Per-tick trajectories are in the shard records (`trajectory.tick_pose`,
`tick_camera`, `tick_height`, `chunks`) whenever `--log-trajectory` was on (default), so
a finished run can usually answer a new question without being re-run.

## Verifying before you trust a run

```bash
# 1. what did the workers actually run?
python -c "import json; c=json.load(open('<RUN>/shards/shard_0.json')); c=c.get('config',c)
print({k:c.get(k) for k in ['ckpt','policy_backend','policy_decode','gap','dt',
      'max_steps','auto_stop_delay','navmesh','success_distance','seed','policy_seed']})"

# 2. per-scene banner: navmesh and PID actually applied
grep -h "navmesh \|pid " <RUN>/shards/shard_0.log | head -2

# 3. the impossibility check -- start - min can never exceed distance travelled
python - <<'EOF'
import json
bad=[r['uid'] for r in (json.loads(l) for l in open('<RUN>/objectnav_eval_results.jsonl'))
     if isinstance(r.get('npwpl'),(int,float))
     and r['start_m']-r['min_m'] > r['path_at_min_m']+0.25]
print(f'{len(bad)} impossible episodes', bad[:5])
EOF
```

That third check catches the navmesh/goal-instance defect. Expect **0-1** on
`--navmesh dataset` and ~5 of 70 on `robot`.

## Pairing runs for comparison

Always compare on the intersection of scored uids, never on aggregate means from
different runs:

```python
import json, statistics as st, math
def load(d):
    return {r['uid']: r for r in (json.loads(l) for l in
            open(f'{d}/objectnav_eval_results.jsonl'))
            if isinstance(r.get('npwpl'), (int, float))}
A, B = load(RUN_A), load(RUN_B)
common = sorted(set(A) & set(B))
d = [B[u]['npwpl'] - A[u]['npwpl'] for u in common]
mu = st.mean(d); h = 1.96 * st.stdev(d) / math.sqrt(len(d))
print(f'{mu:+.3f} [{mu-h:+.3f}, {mu+h:+.3f}]  n={len(common)}')
```

At n=101 the MDE on a success-rate difference is roughly 0.10. **n=45 cannot resolve
success-rate differences at all** (MDE ~0.23), and `val_mini` (n=14) is unusable for
ranking -- it once put a checkpoint at 0.357 where n=280 gave 0.139.

Older runs on `--navmesh robot` live in the same directory with `_oracledelay`,
`_MIRROR90`, `_FOREIGN` or `_PID_*` suffixes. They are internally consistent and **not
comparable** to anything above.

## Related

* `docs/OBJECTNAV_EVAL.md` -- the harness architecture and every extension point
* `docs/EVAL_QUICKSTART.md` -- the one-command version
* `docs/GEOMETRIC_BUDGET.md` -- the alternative episode budget and its conversions
* `scripts/compare_policies.py` -- paired comparison with McNemar
* `scripts/rescore_budget.py` -- re-score finished runs under a geometric cap
