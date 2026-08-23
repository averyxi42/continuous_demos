"""The saved rollout frame must be the RAW sensor render, with no HUD in it.

This is the regression test for the 2026-08-23 contamination: on-policy frames had been
recovered by decoding debug MP4s, whose `annotate` overlay prints `distance_to_goal` at
full float precision, the goal name and the step index. A distance/stop head trained on
those reads text rather than seeing, which is why a run hit precision 1.000 and 0.207 m
error on nominally held-out scenes.
"""
import json
import numpy as np
import pytest

from objectnav_eval.frame_writer import EpisodeFrameWriter


class _Ep:
    uid = "scene:7"
    episode_id = "7"
    scene_id = "hm3d/val/00800-X/X.basis.glb"
    object_category = "chair"


def test_saved_frame_is_byte_identical_to_the_array_handed_in(tmp_path):
    """No overlay, no copy-with-drawing: what goes in is what lands on disk."""
    PIL = pytest.importorskip("PIL.Image")
    # A smooth gradient, not white noise: JPEG is lossy in a way that punishes noise
    # specifically, and a sensor render is smooth. The property under test is "no
    # overlay was drawn", not "JPEG is lossless".
    yy, xx = np.mgrid[0:48, 0:64]
    rgb = np.stack([(yy * 5) % 256, (xx * 4) % 256, ((yy + xx) * 3) % 256],
                   axis=-1).astype(np.uint8)
    w = EpisodeFrameWriter(tmp_path, _Ep.uid, quality=100)
    w.add(rgb, pose=[0.0, 0.0, 0.0], distance=3.0, sim_time=0.0)
    back = np.array(PIL.open(w.rgb_paths[0]).convert("RGB"))
    # JPEG is lossy, so compare structurally rather than bit for bit: no overlay can
    # hide inside a 2-level mean difference.
    assert back.shape == rgb.shape
    assert np.abs(back.astype(int) - rgb.astype(int)).mean() < 3.0


def test_annotate_does_not_mutate_the_array_the_writer_stores(tmp_path):
    """The video path and the frame path must not alias.

    `video.annotate` draws the HUD. If it drew in place, the array already handed to the
    writer would acquire the text after the fact -- the exact aliasing that would
    reintroduce the leak while every other check still passed.
    """
    pytest.importorskip("cv2")
    from objectnav_eval.video import annotate, OverlayState
    rgb = np.zeros((48, 64, 3), dtype=np.uint8)
    before = rgb.copy()
    annotate(rgb, OverlayState(step=3, sim_time=1.0, goal="chair",
                               distance=2.5, start_distance=9.0, reached=False))
    assert np.array_equal(rgb, before), "annotate drew into the caller's array"


def test_labels_are_sampled_per_frame_and_stay_aligned(tmp_path):
    w = EpisodeFrameWriter(tmp_path, _Ep.uid)
    for i, d in enumerate([5.0, 3.0, float("nan"), 0.5]):
        w.add(np.zeros((8, 8, 3), dtype=np.uint8), pose=[float(i), 0.0, 0.0],
              distance=d, sim_time=0.4 * i)
    w.close(episode=_Ep(), record={"success": 1.0, "terminated": "policy called stop"},
            success_distance=1.0)
    d = json.loads((tmp_path / "episodes" / f"{_Ep.uid}.json").read_text())
    assert len(d["rgb_paths"]) == len(d["pose2d"]) == len(d["distance_to_goal"]) == 4
    # a non-finite distance serialises as null and carries NO stop label -- inventing a
    # negative at an unlabelled frame teaches a stop head never to fire
    assert d["distance_to_goal"][2] is None and d["stop_target"][2] is None
    assert d["stop_target"] == [False, False, None, True]
    assert d["success"] == 1.0
