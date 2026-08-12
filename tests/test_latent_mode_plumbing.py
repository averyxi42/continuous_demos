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
