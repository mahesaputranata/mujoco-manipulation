"""A real hand: the cube moved along a path recorded from my hand with a Quest 3 (quest_server.py).

The take (data/quest/first_session/take_013_smooth.csv) is played back faster or slower
(hand_motion.py, motion "recorded"), so "speed" is its rms speed, as for the synthetic motions.
Played at the speed it was recorded at, that is REAL_SPEED.

    main  tracking alone and tracking + prediction (v1, 0.2 s ahead) at 5-37 cm/s, against the
          synthetic jitter at the same speeds: is it the speed or the shape of real motion?
    h1    hypothesis 1, the time between seeing and acting is what fails: a shorter lead (0.1 s), a
          faster camera (60 instead of 20 frames per second), both, and both with a wider glitch
          gate (the tracker rejects frames whose cube moved faster than 0.5 m/s; the take peaks at 0.66)
    oracle the arm is told exactly where the cube is (no camera): can the arm keep up at all?
    h2    real handovers (data/quest/h2_natural, h2_slow_on_purpose), each take at its own real
          speed, with computed torque (tracks only / predicts) and with the old system
    slow  real slow motion (data/quest/slow_circling: the same circling, slower on purpose) vs
          take 13 slowed down to the same speed: is a slowed-down fast take a fair stand-in?
    val   choosing the final set-up on validation trials (seed 1, never reported as results):
          computed torque with tracking only / prediction (0.05 s) / prediction with v2's speed
          dead-band (0.05 or 0.1 s), on real handovers, synthetic circle and jitter, take 13
    ct    hypothesis 3, a faster arm: computed-torque feedforward (controllers.py) removes the
          servo's 0.2 s delay; the lead shrinks to 0.05 s (chosen on seed-1 trials, results/quest_ct_val)

30 trials per setting: enough to tell 20% from 80%, not 90% from 95%.

    python quest_sweep.py            # run missing settings (resumable), then summarize and plot
    python quest_sweep.py --plot     # only summarize and plot existing results

Results: results/quest/<setting>/ (trials.csv, run_info.json), summary.csv, quest.png
"""
import argparse
import csv
import statistics
import subprocess
import sys
from pathlib import Path

import numpy as np

import hand_recording as hr
from eval_place import ROOT, wilson_interval
from hand_motion import load_recording

OUT = ROOT / "results" / "quest"
TAKE = ROOT / "data" / "quest" / "first_session" / "take_013_smooth.csv"
TRIALS = 30
REAL_SPEED = 36.8  # cm/s: the take's rms speed as played back (hand_motion.load_recording)
SPEEDS = [5, 10, 20, REAL_SPEED]
H1_SPEEDS = [20, REAL_SPEED]
RECORDED = ["--motion", "recorded", "--recording", str(TAKE)]
CT_LEAD = "0.05"  # s: with computed torque only the camera's frame delay is left to make up for
H1 = {"h1_lead0.1_20hz": ["--predict", "0.1"],
      "h1_lead0.2_60hz": ["--predict", "0.2", "--track-hz", "60"],
      "h1_lead0.1_60hz": ["--predict", "0.1", "--track-hz", "60"],
      "h1_lead0.1_60hz_gate1.5": ["--predict", "0.1", "--track-hz", "60", "--gate-speed", "1.5"]}
# The synthetic jitter at 5 and 10 cm/s comes from the dynamic sweep (100 trials each).
DYNAMIC = {("jitter", "track", 5): "track_jitter5", ("jitter", "track", 10): "track_jitter10",
           ("jitter", "predict", 5): "predict_jitter5", ("jitter", "predict", 10): "predict_jitter10"}


def takes(session):
    """(take name, file, its real rms speed in cm/s, rounded as the flag gets it) for a recording session."""
    for f in sorted((ROOT / "data" / "quest" / session).glob("take_*.csv")):
        yield f.stem.split("_")[1], f, round(100 * load_recording(str(f))[2], 2)


def settings():
    """(name, motion, variant, speed, extra eval_place.py flags)."""
    for v in SPEEDS:
        yield f"track{v:g}", "recorded", "track", v, RECORDED
        yield f"predict{v:g}", "recorded", "predict", v, RECORDED + ["--predict", "0.2"]
    for v in (20, REAL_SPEED):
        yield f"jitter_predict{v:g}", "jitter", "predict", v, ["--motion", "jitter", "--predict", "0.2"]
    for v in H1_SPEEDS:
        for variant, flags in H1.items():
            yield f"{variant}_{v:g}", "recorded", variant, v, RECORDED + flags
        oracle = RECORDED + ["--perception", "oracle"]  # overrides the camera
        yield f"oracle_track{v:g}", "recorded", "oracle_track", v, oracle
        yield f"oracle_predict{v:g}", "recorded", "oracle_predict", v, oracle + ["--predict", "0.2"]
    ct = ["--controller", "computed_torque"]
    for session, motion in (("h2_natural", "handover"), ("h2_slow_on_purpose", "slow_handover")):
        for take, f, v in takes(session):
            rec = ["--motion", "recorded", "--recording", str(f)]
            yield f"{session}_{take}_ct_track", motion, "ct_track", v, rec + ct
            yield f"{session}_{take}_ct_predict", motion, "ct_predict", v, rec + ct + ["--predict", CT_LEAD]
            if session == "h2_natural":
                yield f"{session}_{take}_old_predict", motion, "predict", v, rec + ["--predict", "0.2"]
    for take, f, v in takes("slow_circling"):
        yield f"slow_circling_{take}_ct_predict", "slow_real", "ct_predict", v, \
            ["--motion", "recorded", "--recording", str(f)] + ct + ["--predict", CT_LEAD]
        yield f"take013_at_{take}_ct_predict", "slow_scaled", "ct_predict", v, RECORDED + ct + ["--predict", CT_LEAD]
    candidates = {"track": [], "p05": ["--predict", "0.05"], "p05v2": ["--predict", "0.05", "--predict-v2"],
                  "p10v2": ["--predict", "0.1", "--predict-v2"]}
    scenes = [(f"handover{take}", v, ["--motion", "recorded", "--recording", str(f)])
              for take, f, v in takes("h2_natural")]
    scenes += [("circle", 10, ["--motion", "circle"]), ("jitter", 10, ["--motion", "jitter"]),
               ("take013", 20, RECORDED)]
    for scene, v, motion in scenes:
        for cand, flags in candidates.items():
            yield f"val_{scene}_{cand}", f"val_{scene}", cand, v, motion + ct + flags + ["--seed", "1"]
    for v in SPEEDS:
        yield f"ct_track{v:g}", "recorded", "ct_track", v, RECORDED + ct
        yield f"ct_predict{v:g}", "recorded", "ct_predict", v, RECORDED + ct + ["--predict", CT_LEAD]


def run_missing(force=False):
    for name, _, _, speed, flags in settings():
        if (OUT / name / "trials.csv").exists() and not force:
            continue
        cmd = [sys.executable, "eval_place.py", "--perception", "camera", "--track", "--speed", str(speed),
               "--trials", str(TRIALS), "--tag", f"quest/{name}", *flags]
        print("running", name, flush=True)
        subprocess.run(cmd, cwd=ROOT, check=True, stdout=subprocess.DEVNULL)


def summarize():
    found = [(OUT / name, motion, variant, speed) for name, motion, variant, speed, _ in settings()]
    found += [(ROOT / "results" / "dynamic" / name, *key) for key, name in DYNAMIC.items()]
    rows = []
    for path, motion, variant, speed in found:
        if not (path / "trials.csv").exists():
            continue
        with open(path / "trials.csv") as f:
            trials = list(csv.DictReader(f))
        ok = sum(t["outcome"] == "OK" for t in trials)
        lo, hi = wilson_interval(ok, len(trials))
        vals = lambda k: [float(t[k]) for t in trials if t.get(k) not in (None, "", "nan")]
        mid = lambda xs: statistics.median(xs) if xs else float("nan")
        rows.append(dict(setting=path.name, motion=motion, variant=variant, speed_cm_s=speed, trials=len(trials),
                         ok=ok, success=ok / len(trials), ci_lo=lo, ci_hi=hi,
                         lag_median=mid(vals("track_lag_mm")), pred_err_median=mid(vals("pred_err_mm")),
                         frames_lost_median=mid(vals("frames_lost"))))
    with open(OUT / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})
    return rows


WINDOW = (-2.0, 1.5)  # s around the start of each hold


def handover_profiles(session):
    """Hand speed around every handover hold of a session: a stop (hand_recording.find_pauses) that
    comes right after moving towards the robot. Returns (t, speeds (n, len(t)) in cm/s, holds (n,) in s)."""
    t_rel = np.arange(WINDOW[0], WINDOW[1], 1 / hr.RESAMPLE_HZ)
    curves, holds = [], []
    for f in sorted((ROOT / "data" / "quest" / session).glob("take_*.csv")):
        with open(f) as fh:
            rows = [r for r in csv.DictReader(fh) if r["tracked"] == "1"]
        t = np.array([float(r["t"]) for r in rows])
        ts, xy = hr.resample(t, np.array([[float(r["desk_x"]), float(r["desk_y"])] for r in rows]))
        xy = hr.smooth(xy)
        _, speed, _ = hr.motion(ts, xy)
        for start, end in hr.find_pauses(ts, speed):
            i, j = np.searchsorted(ts, start), np.searchsorted(ts, start - hr.HANDOVER_LOOKBACK_S)
            if not (i > j and xy[i, 0] - xy[j:i, 0].min() >= hr.HANDOVER_APPROACH):
                continue  # a stop, but not after moving towards the robot
            if start + WINDOW[0] < ts[0] or start + WINDOW[1] > ts[-1]:
                continue
            curves.append(100 * np.interp(start + t_rel, ts, speed))
            holds.append(end - start)
    return t_rel, np.array(curves), np.array(holds)


def print_handovers():
    for session in ("h2_natural", "h2_slow_on_purpose"):
        t, c, holds = handover_profiles(session)
        last, during = c[:, (t >= -1) & (t < 0)].mean(axis=1), c[:, (t >= 0) & (t < 0.3)].mean(axis=1)
        print(f"{session}: {len(c)} handovers; speed in the last 1 s before the hold median "
              f"{np.median(last):.1f} cm/s (max {last.max():.1f}); first 0.3 s of the hold {np.median(during):.2f} cm/s; "
              f"hold {np.median(holds):.2f} s median (10th percentile {np.percentile(holds, 10):.2f} s)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plot", action="store_true", help="don't run anything; summarize existing results")
    parser.add_argument("--force", action="store_true", help="re-run settings that already have results")
    args = parser.parse_args()
    if not args.plot:
        run_missing(args.force)
    rows = summarize()
    print(f"\n{'setting':28s} {'success':>9s} {'95% CI':>10s} {'lag':>7s} {'pred err':>9s} {'lost':>5s}")
    for r in rows:
        print(f"{r['setting']:28s} {r['ok']:>4d}/{r['trials']:<4d} {100 * r['ci_lo']:4.0f}-{100 * r['ci_hi']:3.0f}% "
              f"{r['lag_median']:6.1f}  {r['pred_err_median']:8.1f} {r['frames_lost_median']:5.0f}")
    print_handovers()
    from plot_results import plot_handover, plot_quest  # matplotlib is only needed here
    plot_quest(rows, OUT / "quest.png", REAL_SPEED, [*H1, "oracle_predict"], H1_SPEEDS)
    plot_handover({s: handover_profiles(s) for s in ("h2_natural", "h2_slow_on_purpose")}, rows,
                  OUT / "handover.png")
    print(f"\nsaved {OUT / 'summary.csv'} and {OUT / 'quest.png'}")


if __name__ == "__main__":
    main()
