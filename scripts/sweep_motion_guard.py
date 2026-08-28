"""Offline test of a MOTION guard on the stop head: fire only if the base is also slow.

The oracle guard (`--stop-requires-oracle`) is not deployable -- it reads the true
distance. A motion guard is: "only accept a stop if the robot has actually settled".
This scores it exactly, offline, for the same reason the threshold sweep is exact --
the policy never sees the stop decision, so the trajectory up to step t is unchanged
by when a stop would have fired.

THE MOTION SIGNAL IS CRUDE AND TRANSLATION-ONLY. There is no per-tick series in the
records; `stop.trace[t][2]` is cumulative path length, so the only available speed is
      v_t = (path_m[t] - path_m[t-1]) / (gap * dt)
i.e. mean translation speed over the chunk *preceding* the decision. Consequences:
  * Rotation is invisible. A robot turning in place to search scores v ~ 0 and looks
    exactly like a robot that has arrived and settled. This is the guard's main
    weakness and it is a property of the logging, not of the idea.
  * Step 0 has no preceding chunk, so it can never fire under the guard.
Anything better needs the per-tick series, which is stored by default since 2026-08-26
(`TrackingDiagnostic.keep_series`) and carries yaw as well -- runs recorded before that
date have translation only.
"""
import argparse, json, math, pathlib, sys
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import importlib.util
_spec = importlib.util.spec_from_file_location(
    "sw", str(pathlib.Path(__file__).resolve().parent / "sweep_stop_threshold.py"))
sw = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(sw)


def speeds(record, chunk_s):
    """Mean translation speed over the chunk before each decision. speed[0] is NaN."""
    path = np.array([row[2] if len(row) > 2 and row[2] is not None else np.nan
                     for row in record["stop"]["trace"]], float)
    v = np.full(path.shape, np.nan)
    v[1:] = np.diff(path) / chunk_s
    return v


def evaluate(record, threshold, v_cap, success_distance, chunk_s):
    """-> (outcome, step, distance, spl). outcome: success|fail|never|censored."""
    probs = [row[0] for row in record["stop"]["trace"]]
    v = speeds(record, chunk_s)
    for t, p in enumerate(probs):
        if p is None or p < threshold:
            continue
        if not (np.isfinite(v[t]) and v[t] <= v_cap):
            continue
        d = sw.distance_when_asked(record, t)
        if d is None:
            return "censored", t, None, None
        ok = d < success_distance
        return ("success" if ok else "fail"), t, d, sw.spl_at(record, t, ok)
    return ("censored" if record.get("terminated") == "policy called stop" else "never",
            None, None, None)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results")
    ap.add_argument("--success-distance", type=float, default=None)
    ap.add_argument("--thresholds", default="0.5,0.7,0.8,0.9,0.95,0.98,0.99")
    ap.add_argument("--speeds", default="inf,1.0,0.5,0.3,0.2,0.1,0.05")
    args = ap.parse_args()

    records, traced, config = sw.load(args.results)
    R = args.success_distance if args.success_distance is not None else float(
        config.get("success_distance", 1.0))
    chunk_s = float(config.get("gap", 10)) * float(config.get("dt", 0.04))
    print(f"{len(traced)} traced episode(s)   success_distance {R} m   "
          f"chunk {chunk_s:.2f} s ({config.get('gap')} x {config.get('dt')})")

    # is speed informative at all, on its own?
    V, Y = [], []
    for r in traced:
        v = speeds(r, chunk_s)
        d = np.array([sw.distance_when_asked(r, t) if sw.distance_when_asked(r, t) is not None
                      else np.nan for t in range(len(v))], float)
        k = np.isfinite(v) & np.isfinite(d)
        V.append(v[k]); Y.append((d[k] < R).astype(float))
    V, Y = np.concatenate(V), np.concatenate(Y)
    o = np.argsort(V); ys = Y[o]                      # LOW speed should mean "arrived"
    P, N = ys.sum(), len(ys) - ys.sum()
    auc = float(np.sum((1 - ys) * np.cumsum(ys)) / (P * N))
    print(f"speed alone as an arrival classifier: AUC {auc:.4f} (low speed = positive)")
    print(f"  median speed  on-mask {np.median(V[Y > .5]):.3f} m/s   "
          f"off-mask {np.median(V[Y < .5]):.3f} m/s")
    print(f"  frac of steps below 0.10 m/s: on-mask {(V[Y>.5]<0.10).mean():.3f}   "
          f"off-mask {(V[Y<.5]<0.10).mean():.3f}")

    ths = [float(x) for x in args.thresholds.split(",")]
    vs = [float(x) for x in args.speeds.split(",")]
    print("\nsuccess rate over ALL traced episodes  (rows: stop threshold, cols: speed cap m/s)")
    head = "".join(f"{('v<=' + ('inf' if v == float('inf') else f'{v:g}')):>10s}" for v in vs)
    print(f"{'thresh':>8}{head}")
    grid = {}
    for th in ths:
        cells = []
        for v in vs:
            out = [evaluate(r, th, v, R, chunk_s) for r in traced]
            kinds = [o[0] for o in out]
            rate = kinds.count("success") / len(traced)
            spl = sum(o[3] for o in out if o[3] is not None) / len(traced)
            grid[(th, v)] = (rate, spl, kinds.count("fail"), kinds.count("censored"))
            cells.append(f"{rate:10.3f}")
        print(f"{th:>8.2f}" + "".join(cells))
    print("\nSPL over the same denominator")
    print(f"{'thresh':>8}{head}")
    for th in ths:
        print(f"{th:>8.2f}" + "".join(f"{grid[(th, v)][1]:10.3f}" for v in vs))
    print("\nfalse stops (fired outside the radius) / censored")
    print(f"{'thresh':>8}{head}")
    for th in ths:
        print(f"{th:>8.2f}" + "".join(f"{grid[(th, v)][2]:6d}/{grid[(th, v)][3]:<4d}" for v in vs))
    best = max(grid.items(), key=lambda kv: kv[1][0])
    print(f"\nbest: success {best[1][0]:.3f} spl {best[1][1]:.3f} at threshold {best[0][0]} "
          f"speed cap {best[0][1]}   (threshold-only best: "
          f"{max(grid[(t, float('inf'))][0] for t in ths):.3f})")


if __name__ == "__main__":
    main()
