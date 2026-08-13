"""`--latent-mode` must survive the whole path, or a sampled run silently reports a mean one.

This is the same failure `--anchor-offset` produced once already: a flag declared on the
parser, parsed correctly, and then never copied onto `EvalConfig`, so every run in a sweep
was the control. It cost a 216-run sweep. Nothing about that bug was visible in the results
-- the numbers were plausible, just answers to a different question.

Latent mode is worse in one respect: `mean` and `sample` are the SAME WEIGHTS answering two
ways, so there is no checkpoint mismatch, no shape error, and no log line that differs
unless someone puts one there. A sampled run recorded as a mean run is unrecoverable after
the fact.

The chain pinned here is:

    add_arguments -> argparse -> config_from_args -> EvalConfig -> _stop_head_args -> kwargs

and each link is asserted separately, so a break names the link.
"""

import argparse

import pytest

from objectnav_eval.config import add_arguments, config_from_args
from objectnav_eval.policies import _stop_head_args


def _cfg(*extra):
    parser = add_arguments(argparse.ArgumentParser())
    return config_from_args(parser.parse_args(["--episodes", "x", *extra]))


class TestFlagReachesTheBackend:
    def test_sample_mode_survives_to_backend_kwargs(self):
        cfg = _cfg("--latent-mode", "sample")
        assert cfg.latent_mode == "sample"
        assert _stop_head_args(cfg)["latent_mode"] == "sample"

    def test_pin_flow_noise_survives_to_backend_kwargs(self):
        cfg = _cfg("--pin-flow-noise", "7")
        assert cfg.pin_flow_noise == 7
        assert _stop_head_args(cfg)["pin_flow_noise"] == 7

    def test_zero_is_a_real_seed_and_not_dropped(self):
        """`0` is falsey. A truthiness check here would silently drop a legitimate seed."""
        cfg = _cfg("--pin-flow-noise", "0")
        assert cfg.pin_flow_noise == 0
        assert _stop_head_args(cfg)["pin_flow_noise"] == 0

    def test_explicit_mean_is_still_recorded(self):
        """Passing `mean` must not be indistinguishable from passing nothing: the whole
        point is that the run record says which arm ran."""
        cfg = _cfg("--latent-mode", "mean")
        assert cfg.latent_mode == "mean"
        assert _stop_head_args(cfg)["latent_mode"] == "mean"


class TestOffIsOff:
    def test_absent_flags_add_no_kwargs(self):
        """An ObjectNav run predating the latent must produce exactly the backend kwargs it
        always did -- not `latent_mode=None`, which a backend that predates it would reject."""
        args = _stop_head_args(_cfg())
        assert "latent_mode" not in args
        assert "pin_flow_noise" not in args

    def test_defaults_are_none(self):
        cfg = _cfg()
        assert cfg.latent_mode is None
        assert cfg.pin_flow_noise is None


class TestRefusals:
    def test_unknown_mode_is_rejected_by_the_parser(self):
        with pytest.raises(SystemExit):
            _cfg("--latent-mode", "argmax")

    @pytest.mark.parametrize("mode", ["mean", "sample"])
    def test_both_documented_modes_parse(self, mode):
        assert _cfg("--latent-mode", mode).latent_mode == mode


class TestBackendAcceptsTheKwargs:
    """The LAST link, which the tests above did not cover and which was broken.

    `TestFlagReachesTheBackend` asserts the kwargs are *produced*; it never asserted anything
    *accepts* them. The signature edit landed on `VectorRolloutBackend` instead of
    `FlowRolloutBackend` -- a first-match replacement -- so the flag parsed, reached the
    config, reached the backend kwargs, and then died with `TypeError: unexpected keyword
    argument 'latent_mode'` after the simulator had already built a scene. A chain test that
    stops one link short of the consumer is a chain test with a hole in it.
    """

    def test_flow_backend_accepts_latent_kwargs(self):
        import inspect

        from objectnav_eval.bridge import FlowRolloutBackend

        params = inspect.signature(FlowRolloutBackend.__init__).parameters
        assert "latent_mode" in params
        assert "pin_flow_noise" in params

    def test_every_kwarg_stop_head_args_emits_is_a_real_server_flag(self):
        """Generalised, against the ACTUAL contract.

        `_stop_head_args` keys do not map 1:1 onto backend kwargs -- `PolicyBridge` turns each
        into a command-line flag for `policy_server.py`, which may rename it (`--no-pose-
        injection` becomes the backend's `disable_pose`). So the invariant is that every
        emitted key is a flag the server parser recognises; asserting against the backend
        signature instead reports a false failure for every renamed flag.
        """
        import argparse
        import importlib.util
        import sys
        from pathlib import Path

        from objectnav_eval.config import add_arguments, config_from_args
        from objectnav_eval.policies import _stop_head_args

        args = add_arguments(argparse.ArgumentParser()).parse_args(
            ["--episodes", "x", "--latent-mode", "sample", "--pin-flow-noise", "3",
             "--no-pose-injection", "--goal-placement", "segment"]
        )
        emitted = set(_stop_head_args(config_from_args(args)))

        spec = importlib.util.spec_from_file_location(
            "_ps", Path(__file__).resolve().parents[1] / "scripts" / "policy_server.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules["_ps"] = mod
        spec.loader.exec_module(mod)
        parser = mod.build_parser() if hasattr(mod, "build_parser") else None
        if parser is None:
            pytest.skip("policy_server has no importable parser factory")
        known = {a.dest for a in parser._actions}
        assert emitted <= known, f"server does not recognise: {sorted(emitted - known)}"
