"""Extract a uid subset of an ObjectNav split into a derived dataset directory.

Why this exists: the RL env actors each parse their episodes path at startup. The full
HM3D v1 train split is 133 MB gzipped over 80 scene shards -- minutes of parse and ~15 GB
RSS per actor -- while a training subset is a few thousand episodes. Rather than teaching
the env a uid-filtered parse (a second implementation of shard loading), this writes the
subset AS a standard split directory: same schema, same per-scene ``content/*.json.gz``
layout, every non-episode key (``goals_by_category`` etc.) copied through verbatim. The
stock loader then reads it in seconds and NOTHING downstream changes.

Input uids follow ``objectnav_eval.episodes`` convention: ``scene:episode_id`` with an
``#occurrence`` suffix from the second appearance on, counted in shard load order --
recomputed here with the same rule against the SOURCE split, which is the convention the
uid list was generated under. NOTE: loading the DERIVED directory re-derives occurrence
suffixes over the filtered shards, so an episode's uid there generally differs from its
uid in the source split (fewer earlier occurrences). The episodes themselves are copied
verbatim; only the load-time label changes. Consumers that sample the derived directory
whole (the RL env with shard=None) never resolve uids and are unaffected -- but do not
use a source-split uid list to select episodes FROM the derived directory.

Two selection modes, mutually exclusive:

* ``--uids-py/--uids-var``: an explicit uid list (see the uid note below);
* ``--sample-per-scene N --sample-seed S``: draw N episodes uniformly per scene shard
  during the same single pass, seeded per scene as ``random.Random(f"{S}|{scene}")`` --
  reproducible from (split, N, S) alone, no uid artifact to lose, and growing N keeps
  no relation to smaller sets (a fresh run's pool, not an extension).

Usage:
    python scripts/extract_episode_subset.py \
        --split /Projects/spatial_training/data/datasets/objectnav/hm3d/v1/train \
        --sample-per-scene 100 --sample-seed 0 \
        --out /Projects/spatial_training/data/datasets/objectnav/hm3d/v1_train100x80
"""
from __future__ import annotations

import argparse
import gzip
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path


def load_uids(uids_py: Path, uids_var: str) -> set:
    ns: dict = {}
    exec(uids_py.read_text(), ns)  # the file is a generated literal list, nothing else
    return set(ns[uids_var])


def scene_name_of(scene_id: str) -> str:
    return Path(scene_id).stem.replace(".basis", "")


def extract(split: Path, out: Path, uids: set = None,
            sample_per_scene: int = 0, sample_seed: int = 0) -> None:
    content_in = split / "content"
    shards = sorted(content_in.glob("*.json.gz"))
    if not shards:
        raise FileNotFoundError(f"no content/*.json.gz under {split}")
    (out / "content").mkdir(parents=True, exist_ok=True)

    # The split-level <split>.json.gz usually holds only category tables; copy verbatim.
    for top in split.glob("*.json.gz"):
        shutil.copy2(top, out / top.name)

    remaining = set(uids) if uids else None
    total_kept = 0
    for shard in shards:
        with gzip.open(shard, "rt") as f:
            data = json.load(f)
        episodes = data.get("episodes") or []
        if remaining is not None:
            seen: dict = defaultdict(int)
            kept = []
            for ep in episodes:
                base = f"{scene_name_of(ep['scene_id'])}:{ep['episode_id']}"
                seen[base] += 1
                uid = base if seen[base] == 1 else f"{base}#{seen[base]}"
                if uid in remaining:
                    kept.append(ep)
                    remaining.discard(uid)
        else:
            scene = shard.name[: -len(".json.gz")]
            rng = random.Random(f"{sample_seed}|{scene}")
            n = min(sample_per_scene, len(episodes))
            idx = sorted(rng.sample(range(len(episodes)), n))
            kept = [episodes[i] for i in idx]
        if kept:
            data["episodes"] = kept
            with gzip.open(out / "content" / shard.name, "wt") as f:
                json.dump(data, f)
            total_kept += len(kept)
        print(f"{shard.name}: kept {len(kept)}/{len(episodes)}", flush=True)

    if remaining:
        raise RuntimeError(
            f"{len(remaining)} uids not found in {split} (e.g. {sorted(remaining)[:5]}) "
            "-- refusing to write a silently short subset")
    print(f"done: {total_kept} episodes -> {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", type=Path, required=True)
    p.add_argument("--uids-py", type=Path)
    p.add_argument("--uids-var")
    p.add_argument("--sample-per-scene", type=int, default=0)
    p.add_argument("--sample-seed", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if bool(a.uids_py) == bool(a.sample_per_scene):
        p.error("exactly one of --uids-py or --sample-per-scene is required")
    if a.uids_py:
        uids = load_uids(a.uids_py, a.uids_var)
        print(f"{len(uids)} uids requested")
        extract(a.split, a.out, uids=uids)
    else:
        extract(a.split, a.out, sample_per_scene=a.sample_per_scene,
                sample_seed=a.sample_seed)
