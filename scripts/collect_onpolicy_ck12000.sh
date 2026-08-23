#!/usr/bin/env bash
# Collect a TRUE on-policy corpus by rolling out the standard SFT checkpoint and having
# the rollout WRITE its own observations (--save-frames). Never decode the debug MP4:
# that video has distance_to_goal, the goal name and the step index rendered into the
# corner, which is how the previous on-policy corpora ended up with the labels in the
# pixels (retracted 2026-08-23).
#
# The checkpoint is ck12000 -- the same one v8 will warm-start from -- deliberately. An
# on-policy corpus is only on-policy with respect to the policy that produced it; collect
# from one checkpoint and initialise from another and the label distribution no longer
# matches the model being trained.
#
# SPLIT DISCIPLINE. train rollouts come from HM3D v1 *train* episodes, validation
# rollouts from HM3D v1 *val*. The two scene sets are disjoint on disk (803 vs 102, 0
# overlap, verified), and HM3D val is touched by NO corpus in this lineage: the PointNav
# corpus is 100% HM3D train (684/684 sampled) and the ObjectNav demonstrations are MP3D.
# Scene-disjointness within a single corpus is not enough -- it has to hold against
# everything the checkpoint has ever seen, which is why the split is HM3D val and not a
# partition of the rollout archive.
#
# --evaluate-every 1 because the label IS the distance measure: at the default cadence
# most frames would carry a stale value. No --auto-stop: the oracle would end each
# episode on arrival, and the frames a stop head most needs are the ones at and just
# past the goal, where at deployment nothing else will end the episode.
set -euo pipefail

if [ $# -lt 1 ]; then
  echo "usage: collect_onpolicy_ck12000.sh SPLIT GPUS   (SPLIT is train or val)" >&2
  exit 2
fi
SPLIT=$1
GPUS=${2:-0,1,2,3}
PER_SCENE=${PER_SCENE:-20}
MAX_STEPS=${MAX_STEPS:-350}          # 350 policy steps x gap 10 x dt 0.04 = 140 s sim
CKPT=/Projects/spatial_training/dump/pose_injection/run_cotrain_v3_nopose_mix/checkpoint-12000
OUT=/Projects/data/onpolicy_ck12000/$SPLIT

case "$SPLIT" in
  # The PRE-SAMPLED train variant (80 HM3D train scenes x 100 episodes), not the full
  # split: the full split holds ~3.9M episodes across 80 shards and the harness parses
  # it eagerly, so sampling from it costs many minutes of RAM-hungry JSON parsing to
  # reach a subset this file already is. Verified: 80/80 of its scenes are HM3D *train*
  # and 0 are HM3D val, so the split discipline is unchanged.
  train) EPISODES=/Projects/data/datasets/objectnav/hm3d/v1_train100x80 ;;
  val)   EPISODES=/Projects/data/datasets/objectnav/hm3d/v1/val ;;
  *) echo "split must be train or val (got $SPLIT)" >&2; exit 2 ;;
esac

cd /Projects/habitat_physical_nav
exec /workspace/conda/envs/vln/bin/python scripts/eval_objectnav_policy.py \
  --episodes "$EPISODES" \
  --scene-root /Projects/data/scene_datasets \
  --output-dir "$OUT" \
  --save-frames "$OUT/frames" \
  --ckpt "$CKPT" \
  --policy-python /workspace/conda/envs/longnav_vlm/bin/python \
  --policy-sys-path /Projects/spatial_training/src \
  --policy-backend flow_rollout --policy-seed 1000 \
  --sample-per-scene "$PER_SCENE" \
  --max-steps "$MAX_STEPS" --dt 0.04 --gap 10 \
  --success-distance 1.0 --distance-to VIEW_POINTS \
  --seed 0 --navmesh dataset --fresh-sim-per-episode \
  --evaluate-every 1 --no-record-video \
  --gpus "$GPUS"
