"""Annotate an existing pose2d corpus with per-frame distance-to-goal sidecars.

Reads a corpus produced by ``generate_pose2d_dataset.py`` (``metadata/<scene>.jsonl``
with per-frame ``pose2d``), joins each episode back to its source ObjectNav
``.json.gz`` shard for the goal set, and writes one sidecar JSONL per scene under
``--output-dir`` plus an ``annotation_manifest.json`` recording what the numbers
mean. Nothing in the corpus is modified. See ``objectnav_eval.annotation`` for
the design (navmesh/distance provenance, height chaining, null serialisation).

No simulator is stepped and nothing is rendered: ``--navmesh dataset`` loads the
scene's shipped ``.navmesh`` into a standalone ``PathFinder``; ``--navmesh robot``
loads a baked robot navmesh from ``--navmesh-cache`` (bake them first with
``--bake-missing``, the one mode that builds a simulator -- once per scene, then
the cache is standalone forever).

``--navmesh`` is REQUIRED and must match the run whose reward these targets will
be compared to: every RL run in the current lineage measures on ``dataset``
(``config.yaml`` ``navmesh: dataset``), and a sidecar produced on the wrong mesh
is plausible-looking numbers in the wrong currency.

Resumable per scene by episode id, like the rest of the pipeline. Failures are
reason-coded into ``<output-dir>/failed_episodes.log`` (``cut -d: -f1`` for a
histogram) and never abort the shard.

Usage:
    # smoke test on the bundled example dataset (a few episodes, dataset mesh)
    python scripts/annotate_distance_to_goal.py \
        --corpus-dir recordings --dataset examples/17DRP5sb8fy.json.gz \
        --output-dir /tmp/annotation_smoke --scene-root /Projects/data/scene_datasets \
        --navmesh dataset --scenes 17DRP5sb8fy --limit-episodes 3

    # the real run (dataset mesh, matching the RL env's config)
    python scripts/annotate_distance_to_goal.py \
        --corpus-dir recordings --dataset /path/to/objectnav_shards/ \
        --output-dir <corpus-sibling>/distance_to_goal \
        --scene-root /Projects/data/scene_datasets --navmesh dataset
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from continuous_demos.corpus_guard import assert_output_dir_is_safe
from continuous_demos.episode_io import (
    DEFAULT_URDF_PATH,
    find_scene_dataset_config,
    resolve_scene_path,
)
from objectnav_eval.annotation import (
    AnnotationSpec,
    append_row,
    distance_series_objectnav,
    distance_series_pointnav,
    load_done_ids,
    write_or_check_manifest,
)
from objectnav_eval.navmesh import (
    ROBOT_NAVMESH_HEIGHT,
    ROBOT_NAVMESH_RADIUS,
    dataset_pathfinder,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--corpus-dir", required=True,
                        help="Corpus root containing metadata/<scene>.jsonl (e.g. recordings)")
    parser.add_argument("--dataset", required=False, default=None,
                        help="Source ObjectNav .json.gz shard, or a directory of "
                             "<scene>.json.gz shards (the goal source). Optional for a "
                             "pure-PointNav corpus, whose goals are inline (goal2d)")
    parser.add_argument("--output-dir", required=True,
                        help="Sidecar directory. Never inside metadata/ or images/.")
    parser.add_argument("--scene-root", default=None,
                        help="Scene datasets root (else HABITAT_SCENE_ROOT / ./data chain)")
    parser.add_argument("--navmesh", required=True, choices=["dataset", "robot"],
                        help="Which mesh distances are measured on. MUST match the "
                             "consuming run's env config (current lineage: dataset).")
    parser.add_argument("--navmesh-cache", default=None,
                        help="Directory of baked robot navmeshes (required with --navmesh robot)")
    parser.add_argument("--bake-missing", action="store_true",
                        help="Bake missing robot navmeshes (builds one simulator, reused "
                             "across scenes) instead of failing")
    parser.add_argument("--distance-to", default="VIEW_POINTS", choices=["VIEW_POINTS", "POINT"],
                        help="Goal aggregation; the RL env default is VIEW_POINTS")
    parser.add_argument("--height-mode", default="chained", choices=["chained", "fixed"],
                        help="Navmesh-snap height prior per frame (see annotation module)")
    parser.add_argument("--scenes", default=None,
                        help="Comma-separated scene names to annotate (default: all shards)")
    parser.add_argument("--limit-episodes", type=int, default=None,
                        help="Annotate at most N new episodes per scene (testing)")
    return parser.parse_args()


def log_failure(output_dir: Path, scene: str, episode_id: str, reason: str) -> None:
    with open(output_dir / "failed_episodes.log", "a") as f:
        f.write(f"{reason}\t{scene}\t{episode_id}\t{time.strftime('%Y-%m-%d %H:%M:%S')}\n")


def robot_navmesh_path(cache_dir: Path, scene_name: str) -> Path:
    return cache_dir / (
        f"{scene_name}.robot_r{ROBOT_NAVMESH_RADIUS}_h{ROBOT_NAVMESH_HEIGHT}.navmesh"
    )


class RobotNavmeshBaker:
    """Builds (once) and reuses a robot sim to bake robot navmeshes to disk.

    One simulator for all scenes, switched with ``reset(scene_id=...)`` --
    habitat-sim aborts the process at teardown when two Simulators are alive.
    Only used with ``--bake-missing``; the annotation itself never builds a sim.
    """

    def __init__(self, scene_root):
        self.scene_root = scene_root
        self.robot_sim = None

    def bake(self, scene_path: Path, target: Path) -> None:
        scene_dataset_config = find_scene_dataset_config(scene_path, self.scene_root)
        if self.robot_sim is None:
            from continuous_demos.episode_io import build_robot_sim

            # Tiny render target: the navmesh recompute does not depend on it.
            self.robot_sim = build_robot_sim(
                scene_path, scene_dataset_config, 64, 64, str(DEFAULT_URDF_PATH)
            )
        else:
            kwargs = {"scene_id": str(scene_path)}
            if scene_dataset_config is not None:
                kwargs["scene_dataset_config"] = scene_dataset_config
            self.robot_sim.reset(**kwargs)
        target.parent.mkdir(parents=True, exist_ok=True)
        if not self.robot_sim.sim.pathfinder.save_nav_mesh(str(target)):
            raise RuntimeError(f"save_nav_mesh failed for {target}")
        print(f"  baked robot navmesh -> {target}")


def get_pathfinder(args, scene_name: str, scene_path: Path, baker):
    if args.navmesh == "dataset":
        pathfinder = dataset_pathfinder(scene_path)
        if pathfinder is None:
            raise FileNotFoundError(
                f"no shipped navmesh next to {scene_path.name}; --navmesh dataset "
                "cannot be annotated for this scene"
            )
        return pathfinder

    import habitat_sim

    cache = Path(args.navmesh_cache)
    target = robot_navmesh_path(cache, scene_name)
    if not target.exists():
        if not args.bake_missing:
            raise FileNotFoundError(
                f"{target} not baked; re-run with --bake-missing (builds a simulator "
                "once per missing scene) or bake separately first"
            )
        baker.bake(scene_path, target)
    pathfinder = habitat_sim.nav.PathFinder()
    pathfinder.load_nav_mesh(str(target))
    if not pathfinder.is_loaded:
        raise RuntimeError(f"failed to load baked navmesh {target}")
    return pathfinder


def episodes_by_id(dataset_arg: str, scene_name: str):
    from continuous_demos.objectnav_dataset import load_objectnav_episodes

    dataset_path = Path(dataset_arg)
    if dataset_path.is_dir():
        dataset_path = dataset_path / f"{scene_name}.json.gz"
    if not dataset_path.exists():
        raise FileNotFoundError(f"no goal source shard for {scene_name}: {dataset_path}")
    return {ep.episode_id: ep for ep in load_objectnav_episodes(str(dataset_path))}


def main():
    args = parse_args()
    corpus_dir = Path(args.corpus_dir)
    metadata_dir = corpus_dir / "metadata"
    output_dir = Path(args.output_dir)
    if args.navmesh == "robot" and not args.navmesh_cache:
        raise SystemExit("--navmesh robot requires --navmesh-cache")

    shards = sorted(metadata_dir.glob("*.jsonl"))
    if not shards:
        raise SystemExit(f"no metadata shards under {metadata_dir}")
    if args.scenes:
        wanted = set(args.scenes.split(","))
        shards = [s for s in shards if s.stem in wanted]
        missing = wanted - {s.stem for s in shards}
        if missing:
            raise SystemExit(f"--scenes named shards that do not exist: {sorted(missing)}")

    # The corpus and the goal shards are inputs; refuse to write into either.
    extra = [corpus_dir / "images"]
    if args.dataset:
        extra.append(Path(args.dataset))
    assert_output_dir_is_safe(
        output_dir,
        dataset_path=shards[0],
        extra_protected=tuple(extra),
    )

    spec = AnnotationSpec(
        navmesh=args.navmesh,
        distance_to=args.distance_to,
        height_mode=args.height_mode,
        robot_navmesh_radius=ROBOT_NAVMESH_RADIUS if args.navmesh == "robot" else None,
        robot_navmesh_height=ROBOT_NAVMESH_HEIGHT if args.navmesh == "robot" else None,
    ).validate()
    output_dir.mkdir(parents=True, exist_ok=True)
    write_or_check_manifest(output_dir, spec.manifest(args.dataset or "inline:goal2d"))

    baker = RobotNavmeshBaker(args.scene_root)
    totals = {"done": 0, "skipped": 0, "failed": 0}
    for shard in shards:
        scene_name = shard.stem
        with open(shard) as f:
            first = json.loads(f.readline())
        scene_path = resolve_scene_path(first["scene_id"], args.scene_root)
        pathfinder = get_pathfinder(args, scene_name, Path(scene_path), baker)
        episodes = episodes_by_id(args.dataset, scene_name) if args.dataset else None

        sidecar = output_dir / f"{scene_name}.jsonl"
        done = load_done_ids(sidecar)
        new_here = 0
        d0_deltas = []
        with open(shard) as f:
            for line in f:
                if args.limit_episodes is not None and new_here >= args.limit_episodes:
                    break
                row = json.loads(line)
                episode_id = row["episode_id"]
                if episode_id in done:
                    totals["skipped"] += 1
                    continue
                task = (row.get("recording") or {}).get("task")
                if task not in (None, "objectnav", "pointnav"):
                    log_failure(output_dir, scene_name, episode_id,
                                f"task_unsupported: recording.task={task!r}")
                    totals["failed"] += 1
                    continue
                try:
                    if task == "pointnav":
                        # goals are inline; the storey is resolved by checksum against
                        # the recorded first-segment geodesic (island indices are NOT
                        # load-stable -- see resolve_pointnav_island)
                        segs = row.get("segments") or []
                        if not segs or segs[0].get("geodesic_m") is None:
                            raise ValueError("pointnav row has no segments[0].geodesic_m "
                                             "checksum; cannot resolve the storey safely")
                        result = distance_series_pointnav(
                            pathfinder, row["pose2d"], row["goal2d"],
                            segs[0]["geodesic_m"], spec
                        )
                    else:
                        if episodes is None:
                            raise ValueError("objectnav rows need --dataset for goals")
                        episode = episodes.get(episode_id)
                        if episode is None:
                            log_failure(output_dir, scene_name, episode_id,
                                        "goal_join_miss: episode id not in goal source shard")
                            totals["failed"] += 1
                            continue
                        result = distance_series_objectnav(
                            pathfinder, episode, row["pose2d"], spec
                        )
                except Exception as exc:  # reason-coded, never aborts the shard
                    log_failure(output_dir, scene_name, episode_id,
                                f"series_error: {type(exc).__name__}: {exc}")
                    totals["failed"] += 1
                    continue
                result.update(
                    episode_id=episode_id,
                    episode_index=row.get("episode_index"),
                    scene_id=row["scene_id"],
                    sidecar_schema_version=1,
                )
                append_row(sidecar, result)
                done.add(episode_id)
                new_here += 1
                totals["done"] += 1
                recorded = (None if task == "pointnav" else
                            (getattr(episode, "info", None) or {}).get("geodesic_distance"))
                if recorded is not None and result["start_distance"] is not None:
                    d0_deltas.append(result["start_distance"] - float(recorded))

        summary = f"{scene_name}: {new_here} annotated, {len(done) - new_here} already done"
        if d0_deltas:
            import numpy as np

            summary += (f"; start-distance vs episode info: mean {np.mean(d0_deltas):+.3f} m, "
                        f"max |{np.max(np.abs(d0_deltas)):.3f}| m over {len(d0_deltas)}")
        print(summary)

    print(f"total: {totals['done']} annotated, {totals['skipped']} skipped (resume), "
          f"{totals['failed']} failed (see failed_episodes.log)")


if __name__ == "__main__":
    main()
