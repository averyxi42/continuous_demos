"""The RTC prefix on the policy wire: passed only when non-empty, refused where
it cannot be honoured.

Backends are stubbed with ``__new__`` in the suite's established way -- no
checkpoint, no VLM. What is pinned:

* a ``d = 0`` request is byte-identical on the wire to one from before the
  field existed (no ``prefix`` key, no kwarg), so every non-RTC run and every
  pre-RTC fake keeps working untouched;
* a non-empty prefix on a checkpoint not trained for one is REFUSED, not
  ignored -- the silent stub is the failure mode LATENCY_MASKING.md section 9
  names as worse than absence.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[1]
for p in (str(_ROOT / "src"),):
    if p not in sys.path:
        sys.path.insert(0, p)

from objectnav_eval.bridge import FlowRolloutBackend  # noqa: E402
from objectnav_eval.policies import BridgedPolicy, Observation  # noqa: E402


def obs():
    return Observation(rgb=np.zeros((4, 4, 3), dtype=np.uint8), goal="chair",
                       step=0, pose=np.zeros(3), sim_time=0.0)


class _LegacyBridge:
    """A bridge from before the prefix existed: act() has no such kwarg."""

    def __init__(self):
        self.calls = []

    def act(self, rgb, pose=None, goal=None):
        self.calls.append({"pose": pose, "goal": goal})
        return {"chunk": np.zeros((20, 3)), "stop": False, "stats": {}}


def test_empty_prefix_never_touches_the_bridge_signature():
    policy = BridgedPolicy(_LegacyBridge())
    policy.act(obs())                                   # no prefix at all
    policy.act(obs(), prefix=np.zeros((0, 3)))          # d = 0
    assert len(policy.bridge.calls) == 2


def test_nonempty_prefix_fails_loudly_on_a_legacy_bridge():
    policy = BridgedPolicy(_LegacyBridge())
    with pytest.raises(TypeError, match="prefix"):
        policy.act(obs(), prefix=np.zeros((3, 3)))


def _flow_backend_stub(rtc_delay_max: int) -> FlowRolloutBackend:
    backend = FlowRolloutBackend.__new__(FlowRolloutBackend)
    backend.rtc_delay_max = rtc_delay_max
    return backend


def test_flow_backend_refuses_prefix_on_a_pre_rtc_checkpoint():
    backend = _flow_backend_stub(rtc_delay_max=0)
    with pytest.raises(ValueError, match="not.*trained"):
        backend.act(np.zeros((4, 4, 3), dtype=np.uint8),
                    prefix=np.zeros((3, 3)))


def test_flow_backend_refuses_prefix_beyond_the_trained_ceiling():
    backend = _flow_backend_stub(rtc_delay_max=4)
    with pytest.raises(ValueError, match="delay ceiling"):
        backend.act(np.zeros((4, 4, 3), dtype=np.uint8),
                    prefix=np.zeros((5, 3)))
