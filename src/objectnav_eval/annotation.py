"""Post-hoc per-frame distance-to-goal annotation for existing pose2d corpora.

The value co-train needs a return-to-go target per observation, and a return
bakes in the reward shape, the clip, gamma, and the policy-step cadence. The
sufficient statistic under all of those is the geodesic distance-to-goal at
every recorded frame, so that is what gets stored -- at the corpus's native
frame cadence, as a *sidecar* next to (never inside) the corpus: the corpus
files are append-only artifacts other things reference, and a sidecar can be
regenerated or superseded without touching them.

Two decisions here are provenance, not preference, and both are recorded in a
manifest that later appends must agree with (the ``corpus_guard`` philosophy:
a silent disagreement would produce value targets in a different currency than
the rewards they will be compared to):

* **Which navmesh.** The RL env measures its reward on a configurable navmesh
  (`navmesh: dataset` for every run in the current lineage -- NOT the robot
  mesh; see ``objectnav_eval.navmesh.apply_navmesh_choice`` for why both
  exist). The annotation must be produced on the same mesh as the run it will
  train a value function for, so ``navmesh`` is a required, recorded choice
  with no default.
* **Which distance.** ``distance_to`` (VIEW_POINTS vs POINT) changes every
  number; the RL env default is VIEW_POINTS.

The distance itself is computed by habitat's own ``DistanceToGoal`` measure
driven through ``continuous_demos.objectnav.StaticPoseNavAdapter`` -- the same
measure and adapter code path the task layer uses -- never by a local
reimplementation. A second "equivalent" implementation would not raise when it
drifted (the ``relative_se2`` rule).

Height: ``pose2d`` is planar, but a navmesh snap needs a height prior or a
pose over a stairwell can resolve to the wrong storey. ``height_mode``:

* ``"chained"`` (default): frame ``i`` snaps at the height frame ``i-1``
  snapped to (seeded from the episode's ``start_position``), so the prior
  tracks ramps the way the live adapter's physical height does.
* ``"fixed"``: every frame snaps at the start height -- what
  ``ObjectNavTask.evaluate_trajectory`` does.

Non-finite distances (``inf``: no path on this mesh; ``nan``: snap failed or
ill-posed query) are serialised as JSON ``null`` so the sidecar stays strict
JSON, with the exact kind preserved per frame in ``nonfinite_frames``.

Only the ObjectNav corpus schema is supported. A ``recording.task`` of
``"pointnav"`` is refused by name: those rows carry no base height and no 3-D
anchor, so a multi-storey scene cannot be annotated safely post hoc -- the
right fix is recording base height at generation time, not guessing here.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

SIDECAR_SCHEMA_VERSION = 1
MANIFEST_NAME = "annotation_manifest.json"

NAVMESH_CHOICES = ("dataset", "robot")
DISTANCE_TO_CHOICES = ("VIEW_POINTS", "POINT")
HEIGHT_MODES = ("chained", "fixed")


# ---------------------------------------------------------------------------
# Spec + manifest
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AnnotationSpec:
    """Everything that changes what the numbers mean.

    ``robot_navmesh_radius`` / ``_height`` are recorded only so a robot-mesh
    sidecar names the mesh it was cut for; they are not free parameters (the
    bake goes through ``episode_io.build_robot_sim``, which owns the values).
    """

    navmesh: str
    distance_to: str = "VIEW_POINTS"
    height_mode: str = "chained"
    snap_agent_position: bool = True
    robot_navmesh_radius: Optional[float] = None
    robot_navmesh_height: Optional[float] = None

    def validate(self) -> "AnnotationSpec":
        if self.navmesh not in NAVMESH_CHOICES:
            raise ValueError(f"navmesh must be one of {NAVMESH_CHOICES}, got {self.navmesh!r}")
        if self.distance_to not in DISTANCE_TO_CHOICES:
            raise ValueError(
                f"distance_to must be one of {DISTANCE_TO_CHOICES}, got {self.distance_to!r}")
        if self.height_mode not in HEIGHT_MODES:
            raise ValueError(
                f"height_mode must be one of {HEIGHT_MODES}, got {self.height_mode!r}")
        if self.navmesh == "robot" and (
            self.robot_navmesh_radius is None or self.robot_navmesh_height is None
        ):
            raise ValueError("navmesh='robot' requires the recorded radius/height")
        return self

    def manifest(self, dataset_path: str) -> Dict[str, Any]:
        entry: Dict[str, Any] = {
            "sidecar_schema_version": SIDECAR_SCHEMA_VERSION,
            "navmesh": self.navmesh,
            "distance_to": self.distance_to,
            "height_mode": self.height_mode,
            "snap_agent_position": self.snap_agent_position,
            "goal_source": str(dataset_path),
        }
        if self.navmesh == "robot":
            entry["robot_navmesh_radius"] = self.robot_navmesh_radius
            entry["robot_navmesh_height"] = self.robot_navmesh_height
        return entry


def write_or_check_manifest(output_dir, manifest: Dict[str, Any]) -> None:
    """First writer stamps the manifest; every later run must agree exactly.

    A hard error, not a warning: appending rows produced under a different
    navmesh or distance definition would leave one sidecar file holding two
    incomparable quantities under one name, and nothing downstream could tell.
    """
    path = Path(output_dir) / MANIFEST_NAME
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(manifest, f, indent=2, sort_keys=True)
            f.write("\n")
        return
    with open(path) as f:
        existing = json.load(f)
    disagreements = sorted(
        k for k in set(existing) | set(manifest) if existing.get(k) != manifest.get(k)
    )
    if disagreements:
        detail = ", ".join(
            f"{k}: existing={existing.get(k)!r} run={manifest.get(k)!r}" for k in disagreements
        )
        raise ValueError(
            f"{path} disagrees with this run on [{detail}]. Refusing to mix "
            "annotations produced under different definitions in one sidecar "
            "directory; use a fresh --output-dir (or delete the old one on purpose)."
        )


# ---------------------------------------------------------------------------
# Strict-JSON series encoding
# ---------------------------------------------------------------------------


def encode_series(values: Iterable[float]) -> Tuple[List[Optional[float]], List[List[Any]]]:
    """``(series, nonfinite_frames)``: non-finite -> ``null``, kind preserved.

    ``nonfinite_frames`` is ``[[index, "inf"|"-inf"|"nan"], ...]`` -- empty for
    a clean episode, and enough to reconstruct the array exactly.
    """
    out: List[Optional[float]] = []
    nonfinite: List[List[Any]] = []
    for i, v in enumerate(values):
        v = float(v)
        if math.isfinite(v):
            out.append(v)
        else:
            out.append(None)
            kind = "nan" if math.isnan(v) else ("inf" if v > 0 else "-inf")
            nonfinite.append([i, kind])
    return out, nonfinite


def decode_series(series: Sequence[Optional[float]],
                  nonfinite_frames: Sequence[Sequence[Any]]) -> np.ndarray:
    values = np.array([math.nan if v is None else float(v) for v in series], dtype=float)
    for idx, kind in nonfinite_frames:
        values[int(idx)] = {"nan": math.nan, "inf": math.inf, "-inf": -math.inf}[kind]
    return values


# ---------------------------------------------------------------------------
# Resume
# ---------------------------------------------------------------------------


def load_done_ids(sidecar_path) -> set:
    """Episode ids already annotated in this sidecar shard.

    Tolerates a truncated final line (a killed run mid-write): the broken row
    is not counted done, so the episode is redone -- appending a duplicate row
    is avoided by rewriting the file without the broken tail first.
    """
    path = Path(sidecar_path)
    if not path.exists():
        return set()
    done = set()
    good_lines: List[str] = []
    broken = False
    with open(path) as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError:
                broken = True
                break
            done.add(row["episode_id"])
            good_lines.append(stripped)
    if broken:
        with open(path, "w") as f:
            for line in good_lines:
                f.write(line + "\n")
    return done


def append_row(sidecar_path, row: Dict[str, Any]) -> None:
    path = Path(sidecar_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


# ---------------------------------------------------------------------------
# Height chaining
# ---------------------------------------------------------------------------


def chained_snap(pathfinder, xy: Sequence[float], height_prior: float):
    """Snap planar ``[X, Y]`` at ``height_prior``; return ``(snapped_y, ok)``.

    ``ok`` False means the snap fell off the mesh (NaN) -- the caller keeps the
    previous prior, so one bad frame does not strand the rest of the episode at
    a broken height.
    """
    point = np.array([xy[0], height_prior, -xy[1]], dtype=np.float32)
    snapped = pathfinder.snap_point(point)
    y = float(snapped[1])
    if math.isnan(float(snapped[0])) or math.isnan(y):
        return height_prior, False
    return y, True


# ---------------------------------------------------------------------------
# The series (habitat-lab imported lazily: this module must stay importable in
# environments without it, so the pure pieces above are unit-testable anywhere)
# ---------------------------------------------------------------------------


def resolve_pointnav_island(pathfinder, start_xy, goal_xy, expected_geodesic: float,
                            tolerance_m: float = 1.0):
    """Recover TODAY's island index for a recorded PointNav episode.

    Island indices are NOT stable across navmesh loads (measured: a scene that had 6
    islands at generation has 5 on reload), so `sampling.island` cannot be used
    directly. The corpus stores its own checksum instead: `segments[0].geodesic_m`,
    the start->first-goal geodesic AT GENERATION on the shipped mesh. Snap start and
    goal onto each of today's islands and keep the island that REPRODUCES that
    number; refuse if none lands within `tolerance_m` -- a wrong floor produces a
    plausible distance series with no error anywhere, which is worse than a skip.

    Returns (island_index, seed_snap, |geodesic - expected|).
    """
    import numpy as np

    from objectnav_eval.navmesh import geodesic

    best = None
    for k in range(int(pathfinder.num_islands)):
        sp = pathfinder.snap_point(
            np.array([start_xy[0], 0.0, -start_xy[1]], dtype=np.float32), island_index=k)
        if math.isnan(float(sp[0])):
            continue
        gp = pathfinder.snap_point(
            np.array([goal_xy[0], float(sp[1]), -goal_xy[1]], dtype=np.float32),
            island_index=k)
        if math.isnan(float(gp[0])):
            continue
        d = float(geodesic(pathfinder, np.asarray(sp), [np.asarray(gp)]))
        if not math.isfinite(d):
            continue
        err = abs(d - float(expected_geodesic))
        if best is None or err < best[2]:
            best = (k, np.asarray(sp), err)
    if best is None or best[2] > tolerance_m:
        raise ValueError(
            f"no island reproduces the recorded first-segment geodesic "
            f"{expected_geodesic:.2f} m (best err "
            f"{best[2]:.2f} m)" if best else
            f"no island admits both start and first goal")
    return best


def distance_series_pointnav(
    pathfinder,
    poses,
    goal2d,
    expected_geodesic0: float,
    spec: AnnotationSpec,
) -> Dict[str, Any]:
    """Per-frame geodesic to the CURRENT goal for a PointNav episode.

    The storey is resolved by `resolve_pointnav_island` (checksum against the
    recorded first-segment geodesic); chained heights carry it from there. Goals
    are piecewise-constant (`goal2d` per tick); the goal snap is recomputed only
    when the goal changes, constrained to the resolved island.
    """
    import numpy as np

    from objectnav_eval.navmesh import geodesic

    poses = np.asarray(poses, dtype=float)
    goals = np.asarray(goal2d, dtype=float)
    if len(goals) != len(poses):
        raise ValueError(f"goal2d ({len(goals)}) != pose2d ({len(poses)})")
    island, seed, checksum_err = resolve_pointnav_island(
        pathfinder, poses[0][:2], goals[0][:2], expected_geodesic0)
    height = float(seed[1])

    distances: List[float] = []
    heights: List[float] = []
    goal_key = None
    goal_pt = None
    for pose, goal in zip(poses, goals):
        if spec.height_mode == "chained":
            height, _ok = chained_snap(pathfinder, pose[:2], height)
        key = (round(float(goal[0]), 6), round(float(goal[1]), 6))
        if key != goal_key:
            goal_key = key
            gsnap = pathfinder.snap_point(
                np.array([goal[0], height, -goal[1]], dtype=np.float32),
                island_index=int(island))
            goal_pt = None if math.isnan(float(gsnap[0])) else np.asarray(gsnap)
        if goal_pt is None:
            distances.append(float("nan"))
        else:
            start = pathfinder.snap_point(
                np.array([pose[0], height, -pose[1]], dtype=np.float32))
            if math.isnan(float(start[0])):
                distances.append(float("inf"))
            else:
                distances.append(float(geodesic(pathfinder, start, [goal_pt])))
        heights.append(height)

    finite = [d for d in distances if math.isfinite(d)]
    series, nonfinite = encode_series(distances)
    heights_series, _ = encode_series(heights)
    return {
        "distance_to_goal": series,
        "nonfinite_frames": nonfinite,
        "snap_height_y": heights_series,
        "height0": float(seed[1]),
        "n_frames": int(len(poses)),
        "n_nonfinite": len(nonfinite),
        "start_distance": series[0],
        "final_distance": series[-1],
        "min_distance": (min(finite) if finite else None),
        "resolved_island": int(island),
        "island_checksum_err_m": float(checksum_err),
    }


def distance_series_objectnav(
    pathfinder,
    episode,
    poses: Sequence[Sequence[float]],
    spec: AnnotationSpec,
) -> Dict[str, Any]:
    """Per-frame geodesic distance-to-goal for one recorded episode.

    Uses habitat's ``DistanceToGoal`` (the measure the task layer and the RL
    env report) over a ``StaticPoseNavAdapter`` -- the offline-scoring adapter
    ``ObjectNavTask.evaluate_trajectory`` uses -- so the numbers are the task
    layer's by construction, not by test.
    """
    from continuous_demos.objectnav import ObjectNavConfig, StaticPoseNavAdapter
    from habitat.tasks.nav.nav import DistanceToGoal

    poses = np.asarray(poses, dtype=float)
    if poses.ndim != 2 or poses.shape[0] == 0 or poses.shape[1] < 2:
        raise ValueError(f"poses must be a non-empty [N, >=2] array, got {poses.shape}")
    if not getattr(episode, "goals", None):
        raise ValueError(
            f"Episode {episode.episode_id} has no goals; check that "
            "goals_by_category was joined."
        )

    height0 = float(episode.start_position[1])
    config = ObjectNavConfig(
        distance_to=spec.distance_to,
        snap_agent_position=spec.snap_agent_position,
    )
    adapter = StaticPoseNavAdapter(
        pathfinder, height0, snap_agent_position=spec.snap_agent_position
    )
    episode._shortest_path_cache = None
    measure = DistanceToGoal(sim=adapter, config=config)

    distances: List[float] = []
    heights: List[float] = []
    height = height0
    for index, pose in enumerate(poses):
        if spec.height_mode == "chained":
            height, _ok = chained_snap(pathfinder, pose[:2], height)
            adapter.height = height
        adapter.set_pose(pose)
        if index == 0:
            measure.reset_metric(episode=episode, task=None)
        else:
            measure.update_metric(episode=episode, task=None)
        distances.append(float(measure.get_metric()))
        heights.append(float(height if spec.height_mode == "chained" else height0))

    finite = [d for d in distances if math.isfinite(d)]
    series, nonfinite = encode_series(distances)
    heights_series, _ = encode_series(heights)
    return {
        "distance_to_goal": series,
        "nonfinite_frames": nonfinite,
        "snap_height_y": heights_series,
        "height0": height0,
        "n_frames": int(len(poses)),
        "n_nonfinite": len(nonfinite),
        "start_distance": series[0],
        "final_distance": series[-1],
        "min_distance": (min(finite) if finite else None),
    }
