"""Pure-logic tests for objectnav_eval.annotation (no simulator, no habitat).

The distance series itself is habitat's DistanceToGoal over a real navmesh and
stays empirical (the smoke run on the example dataset); what is pinned here is
everything around it -- the strict-JSON encoding, the resume semantics, the
manifest refusal, and the height chaining -- because those failing silently
would corrupt a sidecar without changing how it looks.
"""

import json
import math

import numpy as np
import pytest

from objectnav_eval.annotation import (
    AnnotationSpec,
    append_row,
    chained_snap,
    decode_series,
    encode_series,
    load_done_ids,
    write_or_check_manifest,
)


class TestSpec:
    def test_defaults_validate(self):
        AnnotationSpec(navmesh="dataset").validate()

    def test_bad_choices_raise(self):
        with pytest.raises(ValueError):
            AnnotationSpec(navmesh="both").validate()
        with pytest.raises(ValueError):
            AnnotationSpec(navmesh="dataset", distance_to="CENTROID").validate()
        with pytest.raises(ValueError):
            AnnotationSpec(navmesh="dataset", height_mode="live").validate()

    def test_robot_requires_recorded_mesh_params(self):
        with pytest.raises(ValueError):
            AnnotationSpec(navmesh="robot").validate()
        AnnotationSpec(
            navmesh="robot", robot_navmesh_radius=0.28, robot_navmesh_height=1.0
        ).validate()


class TestSeriesEncoding:
    def test_round_trip_preserves_kind(self):
        values = [1.5, math.inf, 0.0, math.nan, -math.inf, 2.25]
        series, nonfinite = encode_series(values)
        assert series == [1.5, None, 0.0, None, None, 2.25]
        assert json.loads(json.dumps(series)) == series  # strict JSON
        decoded = decode_series(series, nonfinite)
        assert decoded[0] == 1.5 and decoded[5] == 2.25
        assert decoded[1] == math.inf and decoded[4] == -math.inf
        assert math.isnan(decoded[3])

    def test_clean_episode_has_no_nonfinite_entries(self):
        series, nonfinite = encode_series([0.5, 0.25])
        assert nonfinite == []
        assert decode_series(series, nonfinite).tolist() == [0.5, 0.25]


class TestResume:
    def test_done_ids_and_truncated_tail(self, tmp_path):
        sidecar = tmp_path / "scene.jsonl"
        append_row(sidecar, {"episode_id": "a", "n_frames": 3})
        append_row(sidecar, {"episode_id": "b", "n_frames": 4})
        with open(sidecar, "a") as f:
            f.write('{"episode_id": "c", "n_fr')  # killed mid-write
        done = load_done_ids(sidecar)
        assert done == {"a", "b"}  # c is redone, not counted
        # and the broken tail was dropped so redoing c cannot duplicate a row
        rows = [json.loads(l) for l in open(sidecar)]
        assert [r["episode_id"] for r in rows] == ["a", "b"]

    def test_missing_file_is_empty(self, tmp_path):
        assert load_done_ids(tmp_path / "nope.jsonl") == set()


class TestManifest:
    def manifest(self, **kw):
        spec = AnnotationSpec(navmesh=kw.pop("navmesh", "dataset"), **kw).validate()
        return spec.manifest("shards/x.json.gz")

    def test_first_write_then_agree(self, tmp_path):
        write_or_check_manifest(tmp_path, self.manifest())
        write_or_check_manifest(tmp_path, self.manifest())  # no raise

    def test_disagreement_names_the_key(self, tmp_path):
        write_or_check_manifest(tmp_path, self.manifest())
        with pytest.raises(ValueError, match="height_mode"):
            write_or_check_manifest(tmp_path, self.manifest(height_mode="fixed"))

    def test_navmesh_disagreement_refused(self, tmp_path):
        write_or_check_manifest(tmp_path, self.manifest())
        robot = self.manifest(
            navmesh="robot", robot_navmesh_radius=0.28, robot_navmesh_height=1.0
        )
        with pytest.raises(ValueError, match="navmesh"):
            write_or_check_manifest(tmp_path, robot)


class _StubPathfinder:
    """snap_point that answers a fixed y for on-mesh queries and NaN off it."""

    def __init__(self, y=0.15, off_mesh=False):
        self.y = y
        self.off_mesh = off_mesh
        self.queries = []

    def snap_point(self, p):
        self.queries.append(np.asarray(p, dtype=float).copy())
        if self.off_mesh:
            return np.array([math.nan, math.nan, math.nan])
        return np.array([p[0], self.y, p[2]], dtype=float)


class TestChainedSnap:
    def test_planar_to_habitat_convention(self):
        # planar [X, Y] queries habitat [X, prior, -Y] -- the frame-3 mapping
        pf = _StubPathfinder(y=0.4)
        y, ok = chained_snap(pf, [2.0, 3.0], height_prior=1.0)
        assert ok and y == 0.4
        assert pf.queries[0].tolist() == [2.0, 1.0, -3.0]

    def test_off_mesh_keeps_prior(self):
        y, ok = chained_snap(_StubPathfinder(off_mesh=True), [0.0, 0.0], height_prior=0.7)
        assert not ok and y == 0.7


class TestThdaGoalFallback:
    """THDA episodes carry inline goals; the join must fall back to them."""

    def _shard(self, tmp_path):
        import gzip, json
        inline_goal = {"object_category": "hand_tool", "position": [1, 0, 2],
                       "view_points": [{"agent_state": {"position": [1, 0, 2],
                                                        "rotation": None}, "iou": 0.5}]}
        data = {
            "goals_by_category": {"sc.glb_chair": [{"object_category": "chair",
                                                    "position": [0, 0, 0],
                                                    "view_points": []}]},
            "episodes": [
                {"episode_id": "std", "scene_id": "mp3d/sc/sc.glb",
                 "object_category": "chair", "start_position": [0, 0, 0],
                 "start_rotation": [0, 0, 0, 1], "goals": []},
                {"episode_id": "thda", "scene_id": "mp3d/sc/sc.glb",
                 "object_category": "hand_tool", "is_thda": True,
                 "start_position": [0, 0, 0], "start_rotation": [0, 0, 0, 1],
                 "goals": [inline_goal]},
            ],
        }
        p = tmp_path / "sc.json.gz"
        with gzip.open(p, "wt") as f:
            json.dump(data, f)
        return p

    def test_standard_uses_join_thda_uses_inline(self, tmp_path):
        from continuous_demos.episode_io import load_demo_objectnav

        d = load_demo_objectnav(str(self._shard(tmp_path)))
        std, thda = d["episodes"]
        assert std["resolved_goals"][0]["object_category"] == "chair"   # join wins
        assert thda["resolved_goals"][0]["object_category"] == "hand_tool"  # inline fallback
        assert thda["resolved_goals"][0]["view_points"][0]["agent_state"]["position"] == [1, 0, 2]
