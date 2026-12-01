"""Dynamic targets: how fast may the cube move while the robot tries to grasp it?

A hand holds the cube and moves it (hand_motion.py: circle, sway, jitter) at a range of speeds,
while the improved system (camera perception, gravity-compensated control) picks it. Planner
variants, each compared on the same trials:
    once    looks once per attempt, then moves blindly (the baseline)
    again   looks again once the gripper is above the cube and re-plans the descent (Option A)
    track   watches the cube every frame of the descent and the grasp (Option B, visual servoing)
    predict tracks and aims 0.2 s ahead with a Kalman filter (Option C1). The lead was fixed from
            Option B's measured lag and checked on other trials (seed 1), not tuned on these.
    predict2  C1 v2: frame trust set by the gripper's height and a speed dead-band, both from
            measurements on the seed-1 trials
    ct_track  tracks, with computed-torque feedforward (controllers.py) instead of PD + gravity
    final   the final set-up: computed torque + prediction v2 with a 0.05 s lead (the arm no longer
            lags 0.2 s; chosen on seed-1 trials, results/quest/val_*)

    python dynamic_sweep.py            # run missing settings (resumable), then summarize and plot
    python dynamic_sweep.py --plot     # only summarize and plot existing results
    python dynamic_sweep.py --confirm  # the chosen set-up (ct_track) on fresh trials (seed 2)

ct_track was picked as best *after* seeing these results (5 set-ups compared on the same trials),
so its score here carries some selection luck. --confirm re-runs it alone on new random trials:
the unbiased number. Results: results/dynamic_confirm/

Results: results/dynamic/<setting>/ (trials.csv, run_info.json), summary.csv, dynamic.png
"""
import argparse
import csv
import subprocess
import sys

import numpy as np

from eval_place import ROOT, wilson_interval

OUT = ROOT / "results" / "dynamic"
CONFIRM_OUT = ROOT / "results" / "dynamic_confirm"
CONFIRM = ("ct_track", 2)  # (variant, seed)
TRIALS = 100
MOTIONS = ["circle", "sway", "jitter"]
SPEEDS = [0.25, 0.5, 1, 2, 5, 10]  # cm/s
TOLERANCE = 0.95
VARIANTS = {"once": [], "again": ["--look-again"], "track": ["--track"],
            "predict": ["--track", "--predict", "0.2"],
            "predict2": ["--track", "--predict", "0.2", "--predict-v2"],
            "ct_track": ["--track", "--controller", "computed_torque"],
            "final": ["--track", "--controller", "computed_torque", "--predict", "0.05", "--predict-v2"]}
# variant -> extra eval_place.py flags


def settings():
    """(name, variant, motion, speed). The look-once runs keep their original names."""
    for variant in VARIANTS:
        prefix = "" if variant == "once" else f"{variant}_"
        yield f"{prefix}static0", variant, "static", 0.0
        for motion in MOTIONS:
            for v in SPEEDS:
                yield f"{prefix}{motion}{v:g}", variant, motion, float(v)


def run_missing(force=False, confirm=False):
    out, tag = (CONFIRM_OUT, "dynamic_confirm") if confirm else (OUT, "dynamic")
    for name, variant, motion, speed in settings():
        if confirm and variant != CONFIRM[0]:
            continue
        if (out / name / "trials.csv").exists() and not force:
            continue
        cmd = [sys.executable, "eval_place.py", "--perception", "camera", "--motion", motion, "--speed", str(speed),
               "--trials", str(TRIALS), "--tag", f"{tag}/{name}", *VARIANTS[variant]]
        if confirm:
            cmd += ["--seed", str(CONFIRM[1])]
        print("running", name, flush=True)
        subprocess.run(cmd, cwd=ROOT, check=True, stdout=subprocess.DEVNULL)


def summarize(out=OUT):
    rows = []
    for name, variant, motion, speed in settings():
        path = out / name / "trials.csv"
        if not path.exists():
            continue
        with open(path) as f:
            trials = list(csv.DictReader(f))
        ok = sum(t["outcome"] == "OK" for t in trials)
        lo, hi = wilson_interval(ok, len(trials))
        col = lambda k: np.array([float(t[k]) for t in trials if t.get(k) not in (None, "", "nan")])
        shift, age, lag = col("target_shift_mm"), col("look_age_s"), col("track_lag_mm")
        rows.append(dict(setting=name, variant=variant, motion=motion, speed_cm_s=speed, trials=len(trials), ok=ok,
                         success=ok / len(trials), ci_lo=lo, ci_hi=hi,
                         shift_median=np.median(shift), shift_p90=np.percentile(shift, 90),
                         look_age_s=np.median(age),
                         lag_median=np.median(lag) if len(lag) else np.nan,
                         lag_p90=np.percentile(lag, 90) if len(lag) else np.nan, regrasps=sum(int(t["attempts"]) > 1 for t in trials),
                         regrasp_ok=sum(int(t["attempts"]) > 1 and t["outcome"] == "OK" for t in trials)))
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})
    return rows


def print_table(rows):
    print(f"\n{'setting':16s} {'success':>9s} {'95% CI':>10s} {'shift median/p90 (mm)':>23s} {'look age':>9s} "
          f"{'re-grasps (ok)':>15s}")
    for r in rows:
        print(f"{r['setting']:16s} {r['ok']:>4d}/{r['trials']:<4d} {100 * r['ci_lo']:4.0f}-{100 * r['ci_hi']:3.0f}% "
              f"{r['shift_median']:11.1f} / {r['shift_p90']:5.1f}     {r['look_age_s']:5.2f} s   "
              f"{r['regrasps']:5d} ({r['regrasp_ok']})")
    print(f"\nFastest speed with success >= {TOLERANCE:.0%} (all slower speeds too):")
    for variant in VARIANTS:
        if not any(r["variant"] == variant for r in rows):
            continue
        parts = []
        for motion in MOTIONS:
            pts = sorted((r for r in rows if r["motion"] == motion and r["variant"] == variant),
                         key=lambda r: r["speed_cm_s"])
            ok_speed = 0.0
            for r in pts:
                if r["success"] < TOLERANCE:
                    break
                ok_speed = r["speed_cm_s"]
            parts.append(f"{motion} {ok_speed:g} cm/s")
        print(f"  look {variant:5s}: " + ", ".join(parts))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plot", action="store_true", help="don't run anything; summarize existing results")
    parser.add_argument("--force", action="store_true", help="re-run settings that already have results")
    parser.add_argument("--confirm", action="store_true", help="the chosen set-up alone on fresh trials (seed 2)")
    args = parser.parse_args()
    if args.confirm:
        run_missing(args.force, confirm=True)
        rows = summarize(CONFIRM_OUT)
        ok, n = sum(r["ok"] for r in rows if r["speed_cm_s"] > 0), sum(r["trials"] for r in rows if r["speed_cm_s"] > 0)
        print_table(rows)
        print(f"\n{CONFIRM[0]} on fresh trials (seed {CONFIRM[1]}): {ok}/{n} moving-cube trials succeed")
        return
    if not args.plot:
        run_missing(args.force)
    rows = summarize()
    print_table(rows)
    from plot_results import plot_dynamic  # matplotlib is only needed here
    # Main figure: the path from looking once to predicting (v1, the simpler of the two predictors,
    # which ties v2 overall). v1 vs v2: its own figure; 15 overlapping lines in one are unreadable.
    plot_dynamic(rows, MOTIONS, OUT / "dynamic.png", ["once", "again", "track", "predict", "ct_track"])
    from plot_results import plot_prediction
    plot_prediction(rows, MOTIONS, OUT / "prediction.png")
    print(f"\nsaved {OUT / 'summary.csv'} and {OUT / 'dynamic.png'}")


if __name__ == "__main__":
    main()
