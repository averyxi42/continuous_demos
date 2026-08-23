"""Write a rollout's RAW observations and their aligned per-step labels to disk.

This module exists because of a specific failure. On-policy observations were once
recovered by decoding each episode's debug ``video.mp4``. Those videos carry a rendered
HUD -- ``video.annotate`` prints ``distance_to_goal`` at full float precision, the goal
category and the step index into the top-left corner -- so a distance or stop head
trained on decoded frames reads text instead of seeing a room. It reached precision
1.000 and 0.207 m distance error on nominally held-out scenes before anyone opened a
JPEG. Two training runs and every offline analysis built on those frames were discarded
(2026-08-23).

The frame written here is the sensor render, captured before any overlay function is
called on it, and its label is sampled at the instant the policy was asked to act rather
than after the chunk executed. Both properties are the point:

* **No HUD**, because nothing has drawn on this array. The video writer copies before
  annotating (``video.py``), so the two paths cannot alias.
* **No frame->step mapping to get wrong.** The image and its label are appended in the
  same iteration of the same loop. The mined corpora were additionally misaligned by an
  fps assumption (25 assumed, 12.5 written), pairing image(2k) with label(k) and halving
  every episode -- silently. There is no fps here, and no assumption to be wrong about.

Layout, one directory per run::

    <dir>/images/<uid>/step_00000.jpg      # raw sensor RGB, one per policy step
    <dir>/episodes/<uid>.json              # parallel label arrays + episode outcome
    <dir>/manifest.json                    # written once by the caller

``distance_to_goal`` is ``None`` on any step where the task's measure was non-finite or
had not been refreshed; consumers must treat it as missing rather than as a number. It
is refreshed every ``--evaluate-every`` ticks, so a corpus intended for distance or stop
supervision wants ``--evaluate-every 1``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np


class EpisodeFrameWriter:
    """Accumulates one episode's frames and labels; writes the JSON on :meth:`close`."""

    def __init__(self, root: str | Path, uid: str, *, quality: int = 95):
        self.root = Path(root)
        self.uid = uid
        self.quality = int(quality)
        self.image_dir = self.root / "images" / uid
        self.image_dir.mkdir(parents=True, exist_ok=True)
        (self.root / "episodes").mkdir(parents=True, exist_ok=True)
        self.rgb_paths: List[str] = []
        self.poses: List[List[float]] = []
        self.distances: List[Optional[float]] = []
        self.sim_times: List[float] = []
        self.goal_poses: List[Optional[List[float]]] = []
        self._closed = False

    def add(self, rgb: np.ndarray, *, pose, distance: float, sim_time: float,
            goal_pose=None) -> None:
        """One policy step. `distance` is the value read BEFORE the chunk executed."""
        from PIL import Image
        idx = len(self.rgb_paths)
        path = self.image_dir / f"step_{idx:05d}.jpg"
        Image.fromarray(np.ascontiguousarray(rgb, dtype=np.uint8)).save(
            path, quality=self.quality)
        self.rgb_paths.append(str(path))
        self.poses.append([float(v) for v in pose])
        d = float(distance)
        self.distances.append(d if np.isfinite(d) else None)
        self.sim_times.append(float(sim_time))
        self.goal_poses.append(None if goal_pose is None
                               else [float(v) for v in goal_pose])

    def close(self, *, episode: Any, record: Dict[str, Any],
              success_distance: float) -> Optional[Path]:
        """Write the label JSON. Returns its path, or None if the episode had no steps."""
        if self._closed or not self.rgb_paths:
            return None
        self._closed = True
        # Per-frame arrival label, the same predicate the harness scores success with.
        # None (not False) where the distance is missing: inventing a negative at an
        # unlabelled frame is how a stop head learns never to fire.
        stop = [None if d is None else bool(d <= success_distance)
                for d in self.distances]
        out = self.root / "episodes" / f"{self.uid}.json"
        out.write_text(json.dumps({
            "uid": self.uid,
            "episode_id": getattr(episode, "episode_id", None),
            "scene_id": getattr(episode, "scene_id", None),
            "goal": getattr(episode, "object_category", None),
            "num_steps": len(self.rgb_paths),
            "rgb_paths": self.rgb_paths,
            "pose2d": self.poses,
            "distance_to_goal": self.distances,
            "stop_target": stop,
            "sim_time": self.sim_times,
            "goal_pose": (self.goal_poses if any(g is not None for g in self.goal_poses)
                          else None),
            "success_distance": float(success_distance),
            # Outcome, so a consumer can filter (e.g. drop episodes that never arrived)
            # without joining against the eval JSONL.
            "success": record.get("success"),
            "spl": record.get("spl"),
            "terminated": record.get("terminated"),
            "distance_to_goal_m": record.get("distance_to_goal_m"),
            "min_distance_to_goal_m": record.get("min_distance_to_goal_m"),
            "geodesic_start_m": record.get("geodesic_start_m"),
        }, indent=None))
        return out
