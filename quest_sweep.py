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

from eval_place import ROOT, wilson_interval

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
    from plot_results import plot_quest  # matplotlib is only needed here
    plot_quest(rows, OUT / "quest.png", REAL_SPEED, [*H1, "oracle_predict"], H1_SPEEDS)
    print(f"\nsaved {OUT / 'summary.csv'} and {OUT / 'quest.png'}")


if __name__ == "__main__":
    main()
