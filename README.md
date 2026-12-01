# Robust pick-and-place in MuJoCo, driven by evaluation

[![tests](https://github.com/mahesaputranata/mujoco-manipulation/actions/workflows/tests.yml/badge.svg)](https://github.com/mahesaputranata/mujoco-manipulation/actions/workflows/tests.yml)

A 6-DOF UR5e arm with a Robotiq 2F-85 gripper picks a cube and places it in a box, in the
[MuJoCo](https://mujoco.org) physics simulator. The inverse kinematics is written from scratch.
The focus is **measuring** how robust the system is, then fixing what the measurements show.

![original system vs improved system on the same trial](results/gifs/trial7_compare.gif)

*Same cube pose, two systems. Left: the original planner's IK gets stuck in a local minimum.
Right: the improved system restarts IK, checks for collisions and completes the task.*

**Results**

- **80% → 99.8% success (400 → 499 of 500 held-out trials)** in the hardest setting: wide
  workspace, 5 mm / 5° perception noise, random cube size, mass and friction.
- **Grasp precision 4.5 mm → 0.4 mm** without noise, from gravity compensation plus waiting for
  the arm to arrive before closing the gripper.
- Breaking point found: the system holds 99–100% up to 10 mm / 10° of perception error and
  degrades beyond that. Under noise, perception error dominates; the controller barely matters.
- **The arm finds the cube with its own camera**: a fixed RGB camera replaces the simulator's
  exact cube pose. Perception error 0.6 ± 0.4 mm and 0.0 ± 0.5°; 500/500 held-out trials succeed.
- **It catches a moving cube**: with computed torque and plain tracking, **1789/1800 (99.4%)**
  on fresh trials with a hand moving the cube at up to 10 cm/s, ≥ 95% at every speed tested.
  Looking once, it managed only 0.5 cm/s.
- **Tested against a real human hand**: my hand motion, recorded with a Quest 3 (a WebXR
  pipeline with automatic quality checks) and replayed in the simulation. At my natural speed
  (37 cm/s) success drops to 10%. The cause was the servo's built-in 0.2 s delay (kd/kp);
  **computed-torque feedforward** removes it (joint lag 5× lower, grasp precision 0.4 → 0.1 mm,
  no waiting) and makes plain tracking work at 10 cm/s, but real speed stays hard (30%).
- **Real handovers work:** recorded handovers are a ~1 s burst at ~9 cm/s, then a 1.3 s hold at
  0.4 cm/s. Played back at real speed, tracking with computed torque succeeds in **89/90** trials.
- Continuous grasp measurements predicted *where* the original system would fail before any
  run actually failed.

## How the system works

```
RGB camera ──► perception ──► planner ──► IK ──► smooth trajectory ──► PD + gravity comp ──► MuJoCo physics
 (fixed)      cube pose        waypoints   damped        (smoothstep)       (Menagerie servos)
              (or: oracle)                 least squares
                                  ▲                                                          │
                                  └───────────── checks after each segment ◄─────────────────┘
                            (has the arm arrived? did the cube lift? still in hand?)
```

| Component | What it does |
|---|---|
| [`perception.py`](perception.py) | Fixed RGB camera → red-cube mask → top face → rays to the table → cube position, yaw and size |
| [`ik.py`](ik.py) | Damped least-squares IK from scratch; multi-start with collision rejection |
| [`demo_reach.py`](demo_reach.py) | Planner: grasp selection, IK waypoints, wait-to-arrive, segment checks, one re-grasp |
| [`controllers.py`](controllers.py) | Joint PD (Menagerie servo) and PD + gravity compensation |
| [`eval_place.py`](eval_place.py) | Randomized evaluation: success rate with 95% CI, failure types, margins, sweeps |
| [`render_trials.py`](render_trials.py) | Replays any trial from its seed as a GIF (also side by side) |
| [`hand_motion.py`](hand_motion.py), [`dynamic_sweep.py`](dynamic_sweep.py) | Dynamic targets: a hand moves the cube; success vs hand speed |
| [`predict.py`](predict.py) | Constant-velocity Kalman filter: where the moving cube will be |
| [`visibility_map.py`](visibility_map.py) | Segmentation renders: how much of the cube the camera sees, and what hides it |
| [`calib_sweep.py`](calib_sweep.py) | Camera calibration experiment: knocked camera, stale belief vs self-locating from ArUco tags |
| [`plot_controllers.py`](plot_controllers.py), [`plot_perception.py`](plot_perception.py) | Controller and perception figures |
| [`scene.py`](scene.py) | Builds the scene with `MjSpec`: UR5e + 2F-85 from MuJoCo Menagerie, cube, box |
| [`tests/`](tests) | Unit, integration and regression tests (pytest), run by CI on every push |
| [`fundamentals/`](fundamentals) | DH-parameter visualizers; FK/Jacobian/IK derivation drill in PyTorch |

The **original system** is the first working version: fixed grasp orientation, single-start IK,
plain PD control, and the gripper closing on a fixed schedule. The **improved system** has
every fix below.

## Evaluation

Each trial samples a cube position and a yaw over the full 360°. Optional variations:
perception noise (Gaussian error on the pose the planner sees), random cube physics (edge
3.6–6 cm, mass 50–300 g, friction 0.4–1.2) and a wider workspace. Each trial is deterministic
and reproducible from its seed. It is classified as `OK`, `IK_FAIL`, `GRASP_MISS`, `DROPPED` or
`MISSED_BOX`, and logs grasp offset, grasp twist, placement error and tracking errors.

| Setting (100 trials) | Original | Improved |
|---|---|---|
| Default workspace | 100% | 100% |
| + 5 mm / 5° perception noise | 94% | 100% |
| + random cube physics | 100% | 100% |
| Wide workspace | 92% | 100% |
| Wide + noise + physics | 81% | 100% |
| **Held out: wide + noise + physics, 500 trials, new seed** | **80%** (CI 76–83%) | **99.8%** (CI 99–100%) |

The one held-out failure (trial 225) is a large cube next to the robot base: with 6–7 mm of
perception error, a finger lands on top of the cube instead of beside it.

![outcomes of the original system in the hardest setting](results/baseline_wide_noise5mm5deg_randphys/outcomes.png)

*Original system, hardest setting. IK failures sit at the edges of the workspace. Most grasp
misses happen where the cube is rotated about 30–45° (right panel).*

### Breaking point: perception noise

| Noise (mm / deg) | 0 | 5 | 10 | 15 | 20 | 25 |
|---|---|---|---|---|---|---|
| Original | 100% | 94% | 71% | 53% | 38% | 25% |
| Improved | 100% | 100% | 99% | 82% | 65% | 49% |

At 15 mm / 15°, each of 100 poses was run with 10 noise samples: 858/1000 OK (95% CI 83–88%).
**No pose always failed, and 80 of 100 were fragile**, so failures come from perception error,
not from where the cube is. The re-grasp step rescued 229 of 371 missed grasps.

### Margin, not just pass/fail: yaw sweep

The cube stays at one spot while its yaw steps through one 90° period. Without noise, both
systems pass every yaw. Between about 15° and 75°, though, the original system shoves the cube
up to 19 mm and twists it up to 27° while closing; the gripper drags it square. Once noise is
added, its failures land exactly in that band.

![grasp offset and twist vs cube yaw](results/yawsweep_default_noise5mm5deg_x10/yaw_sweep.png)

| Yaw sweep | Original | Improved |
|---|---|---|
| Grasp offset, no noise | 8.5 ± 4.7 mm (max 19.4) | 0.4 ± 0.1 mm (max 0.9) |
| Grasp twist, no noise | ± 13.4° (max 27.5°) | ± 0.0° |
| Success, 5 mm / 5° noise, 10 samples per yaw | 293/310 | 310/310 |

## Control: gravity compensation and waiting to arrive

The joints start as MuJoCo position servos, which act as PD controllers:
`τ = kp·(q_target − q) − kd·q̇`. A PD controller only pushes when there is an error, so to hold
the arm up it **must sag** until `kp·error` equals the gravity torque: 11 mm at the gripper.

**Gravity compensation** adds the model's gravity torque `g(q)` (from recursive Newton–Euler) as
feedforward, sent through the servo as `ctrl = q_target + g(q)/kp`. This keeps the servo's
implicitly integrated damping and its torque limits. Computing the damping explicitly in Python
would put the wrist at the edge of numerical stability (kd·dt/I = 1.99, limit 2).

| Improved planner, 100 trials | PD, closes on schedule | PD + wait | Gravity comp, on schedule | **Gravity comp + wait** |
|---|---|---|---|---|
| Sag when holding still | 11.2 mm | 11.2 mm | 0.1 mm | **0.1 mm** |
| Reach error at grasp height | 5.9 mm | 11.1 mm | 10.9 mm | **1.9 mm** |
| Grasp offset (no noise) | 4.5 ± 1.1 mm | 5.9 ± 1.1 mm | 1.7 ± 0.4 mm | **0.4 ± 0.2 mm** |
| Placement error (no noise) | 5.0 ± 2.1 mm | 5.5 ± 2.5 mm | 1.8 ± 0.6 mm | **0.6 ± 0.3 mm** |
| Grasp offset (10 mm / 10° noise) | 8.0 ± 6.5 mm | 8.3 ± 6.6 mm | 9.6 ± 7.1 mm | 8.9 ± 6.5 mm |
| Success (10 mm / 10° noise) | 100% | 100% | 98% | 99% |
| Extra time per pick-and-place | — | 0.9 s | — | 0.6 s |

![gripper height while coming down to the cube, four control set-ups](results/controllers/tracking.png)

What the measurements showed:

1. **Two errors were cancelling.** Coming down, the PD lags behind the trajectory (gripper too
   high) while gravity pulls it down (too low). With plain PD they happened to cancel. Removing
   the sag exposed the lag: the gripper closed 11 mm above the cube's centre (dashed blue line).
2. **The planner closed the gripper on a fixed schedule**, assuming the arm keeps up. Fix:
   before closing or releasing, hold the target until the gripper is within 2 mm, has stopped
   moving, or 1.5 s have passed. Waiting needs gravity compensation: with plain PD it only
   lets the sag fully develop (solid orange line).
3. **Under perception noise the controller barely matters.** A 0.4 mm-precise arm aimed at the
   wrong spot still misses by the perception error. The next gain is in perception or in
   closing the loop visually, not in control.

![controller comparison](results/controllers/comparison.png)

## Perception: the arm finds the cube itself

Until now the planner was told the cube's exact pose by the simulator (an "oracle"). Now a fixed
RGB camera, like a webcam on a stand at a desk, sees the scene, and `perception.py` estimates the
cube's pose from the image alone: `eval_place.py --perception camera`.

![what the camera sees and what perception extracts](results/perception/camera_view.png)

**The geometry is the hard part, not the detector.** A colour threshold finds the red cube. But a
camera looking down at 45° also sees the cube's sides, so the centre of the red blob is not the
centre of the cube: projected onto the table it is about 2 cm off. Instead:

1. Find the **top face**, the brightest part of the blob (it is lit from above; Otsu's threshold).
2. Cast rays from the camera through the outline of the top face and intersect them with the
   plane of the cube's top.
3. Fit a rectangle: centre → position, angle → yaw, width → size.
4. The cube's height is not known in advance (random sizes), but a cube is as tall as it is
   wide, so: assume a height, measure the width, use it as the new height, and repeat. It converges
   in a few steps and estimates the size to within about 1 mm.

| 100 trials (500 held out) | Oracle (exact pose) | Camera | Camera perception error |
|---|---|---|---|
| Default workspace | 100%, grasp 0.4 ± 0.2 mm | 100%, grasp 0.7 ± 0.4 mm | 0.5 ± 0.3 mm, 0.0 ± 0.4° |
| + random cube physics | 100%, grasp 0.6 ± 0.2 mm | 100%, grasp 0.8 ± 0.4 mm | 0.4 ± 0.3 mm, 0.1 ± 0.4° |
| Wide workspace | 100%, grasp 0.3 ± 0.2 mm | 100%, grasp 0.7 ± 0.4 mm | 0.5 ± 0.3 mm, 0.0 ± 0.4° |
| **Held out: wide + physics, 500 trials** | | **500/500**, grasp 0.8 ± 0.5 mm | 0.6 ± 0.4 mm (max 1.8), 0.0 ± 0.5° |

What the measurements taught:

- **The edge of a mask is not where you think.** The outline was first pushed out by half a pixel
  (right for hard-edged pixels). Measured on 40 rendered cubes, MuJoCo's anti-aliasing makes 0.25
  pixel correct: the size bias went from +0.6 to +0.1 mm and the position error halved (1.3 → 0.6 mm).
- **Frames cannot be trusted blindly.** Under parallel load, this laptop's OpenGL once returned a
  wrong image (an estimate 77 cm from the cube) and, separately, aborted a worker process. The
  camera now looks twice and accepts only plausible, consistent estimates (rejected frames are
  counted), and the evaluation re-runs trials whose worker crashed instead of hanging.

The simulated camera is close to ideal: perfect lighting, no lens distortion or sensor noise. The
next section drops the last idealization, an exactly known camera pose.

## Camera calibration: what happens when the tripod moves

The camera-to-table geometry above needs the camera's exact pose (position and angle) and focal
length. On a real desk these come from a calibration that is never perfect, and a tripod gets
knocked. `calib_sweep.py` moves the *real* camera (rotation about a random axis, a shift in a random
direction, a wrongly believed focal length), one factor at a time, 100 trials per point, and compares
what perception believes:

- **stale:** the camera pose from before the knock (nobody noticed the tripod moved);
- **marker:** the camera locates itself in every image from four printed **ArUco tags** at known
  spots on the table (two near the robot base, two beyond the far edge of the workspace), with
  OpenCV's `solvePnP`.

![success and cube error vs camera calibration error](results/calibration/calibration.png)

| Camera error that still keeps success ≥ 95% | Stale calibration | Self-locating (4 tags) |
|---|---|---|
| Rotation | **0.5°** (93% at 1°, 41% at 2°, 16% at 3°) | **≥ 3°** (100% everywhere tested) |
| Shift | **10 mm** (83% at 20 mm) | **≥ 20 mm** |
| Focal length | ≥ 5% (cube error 6.8 mm) | ≥ 5% (cube error 1.3 mm) |
| A realistic knock: 1°, 5 mm, 2% at once | 93%, cube error 14 mm | **100%, cube error 0.7 mm** |

What the measurements showed:

- **Angle errors dominate.** With a stale calibration the cube error grows by about 15 mm per
  degree, exactly the prediction *camera distance × tan(angle)* (the dash-dot line). Since the
  system tolerates ~10 mm, a tripod knocked by **half a degree** is already at the limit. Shifts
  matter 1:1 (10 mm of camera shift → 10 mm of cube error), so they are much more forgiving.
- **One tag is not enough.** A single 8 cm tag located the camera so poorly (47 mm, 1.3°) that the
  cube error was 19 mm, worse than a 1° knock. Four tags spread across the table brought it to
  0.6 mm, as good as knowing the true camera: corners far apart pin the camera's angle down.
- **The camera's view needs a margin.** At first the far tags sat on the bottom edge of the image,
  and a 1° knock pushed them out of view, exactly when they were needed. The camera was re-aimed
  so all tags stay in view after a 3° knock.
- **The tags even absorb a wrong focal length** (a prediction that turned out wrong: I expected the
  marker method could not fix lens errors). With the focal length 5% off, the located camera is
  4 cm away from the truth, but rays to the table still land in the right places, because the
  cube lies almost in the tags' plane. The error comes back only with height: 1.3 mm at 5%.

For a real desk: tape four printed tags around the workspace, and the robot can re-locate its camera
from every image, so a knocked tripod stops being a silent failure.

## Dynamic targets: a cube that moves

A "hand" holds the cube and moves it while the robot tries to grasp it (`hand_motion.py`): a mocap
body the script moves every physics step, welded to the cube until the gripper has closed around it
(a handover). Three motions (a 4 cm circle, a ±5 cm sway, hand-like jitter) at 0.25–10 cm/s, 100
trials each, with camera perception: `dynamic_sweep.py`.

![success and cube travel vs hand speed](results/dynamic/dynamic.png)

*Middle panel: with prediction the gripper deliberately aims where the cube will be 0.2 s later,
not where it is, so its distance from the cube at closing is larger than with tracking alone (and
the arm's lag, right, smaller).*

| Hand speed (cm/s) | 0.25 | 0.5 | 1 | 2 | 5 | 10 |
|---|---|---|---|---|---|---|
| circle, looks once | 100% | 100% | 0% | 0% | 11% | 8% |
| circle, looks again | 100% | 100% | 99% | 0% | 0% | 1% |
| circle, tracks | 100% | 100% | 100% | 100% | 97% | 69% |
| circle, **tracks + predicts** | 98% | 100% | 100% | 99% | **96%** | **96%** |
| sway, looks once | 100% | 100% | 0% | 24% | 85% | 90% |
| sway, looks again | 100% | 100% | 100% | 100% | 76% | 94% |
| sway, tracks | 100% | 100% | 100% | 100% | 96% | 95% |
| sway, **tracks + predicts** | 99% | 100% | 100% | 100% | **100%** | **96%** |
| jitter, looks once | 100% | 100% | 100% | 100% | 89% | 49% |
| jitter, looks again | 100% | 100% | 100% | 100% | 95% | 62% |
| jitter, tracks | 100% | 100% | 100% | 100% | 99% | 96% |
| jitter, **tracks + predicts** | 98% | 98% | 99% | 100% | **100%** | **96%** |

Fastest speed with ≥ 95% success (all slower speeds too): looks once 0.5–2 cm/s, looks again
1–5, tracks 5–10, **tracks + predicts 10 cm/s for all three motions** (the fastest tested).

What the measurements showed:

- **The planner looks once, then moves blindly, and the look is 3.8 s old when the gripper
  closes** (2 s to above the cube, 1.5 s down, then the wait to arrive). In that time the cube
  travels speed × 3.8 s: the dash-dot line, which the measurements follow exactly at low speed.
- **The gripper catches the cube up to about 19 mm from where it aimed and misses beyond ~35 mm.**
  So a steadily moving cube is tolerated only up to **0.5 cm/s**, a speed no hand holds still at.
- **Success at high speed is luck, not skill.** The sway at 5–10 cm/s succeeds 85–90% because its
  back-and-forth period (2–4 s) happens to bring the cube back near its start just as the gripper
  closes. Pass/fail alone would have called the system *better* at 10 cm/s than at 1 cm/s; the
  measured cube travel shows why it isn't.
- Jitter stays within a few cm of its start, so it is tolerated up to 2 cm/s.

**Look again (Option A).** Once the gripper is above the cube, the planner takes a second look and
re-plans the descent from it (`--look-again`). The second look saw the cube in every trial: the
gripper above it does not block the camera's angled view. The look is now 1.8 s old when the gripper
closes instead of 3.8 s, so the tolerated speed doubles: circle 0.5 → 1 cm/s, sway 0.5 → 2 cm/s,
jitter 2 → 5 cm/s (success ≥ 95%). Still far below a real hand.

![the same moving cube, three planners: looks once, looks again, tracks](results/gifs/trial0_circle5_once_again_track.gif)

*The same trial, a cube circling at 5 cm/s (the hand moving it is invisible). Looking once or
twice, the gripper closes where the cube was and misses twice; tracking follows it and grasps it
on the first attempt.*

**Track (Option B).** The camera keeps watching every frame (20 Hz) of the descent and the grasp,
and the gripper's aim follows the cube (visual servoing, `--track`). Two problems had to be solved
first, both found by logging what the camera saw frame by frame:

- **The gripper's own shadow.** The light shines straight down, so from ~10 cm above the cube the
  gripper's shadow darkens its top face, and "brightest part = top face" fails: estimates were
  41–47 mm off. Tracking frames therefore fit a cube of the size measured in the first look to the
  **whole red silhouette** (`perception.fit_silhouette`): shadowed or partly covered, within ~1 mm.
- **Partly hidden cubes.** Fits are only trusted if at least 40% of the cube is visible. Measured
  on 296 tracking frames: under 30% visible was 43 mm off (median), 40–50% was 2.2 mm. (This
  threshold depends on lighting: under CI's software renderer the shadowed cube is darker, so
  fewer of its pixels pass the red test. A real camera will need it re-measured.)
- **Losing the cube, though the camera could see it.** Trials that lost 40+ frames failed 59% of
  the time, so I first assumed the arm blocked the camera's view. A segmentation render on every
  frame (`visibility_map.py`: 100 still-cube positions and rotations) showed it never does: the
  cube stays at least 40% visible at every gripper height, and only at the grasp do the fingers
  cover ~17% of it. The real cause was a **tracking-loss cascade**: the silhouette fit only searches
  near its start, one bad frame left the start 4–9 cm off, and every later frame started further
  away (23–56 frames lost in a row, with the cube 43–83% visible). Each fit now also starts from the
  red blob's centre and keeps the better match, so tracking recovers after a bad frame.

With tracking the aim stays within ~4–5 mm of the cube even at 10 cm/s: perception keeps up. What
remains is the **arm lagging behind the moving cube by about speed × 0.2 s** (right panel): ~9–10 mm
at 5 cm/s and 17 mm at 10 cm/s on the circle, with a long tail (90th percentile 49 mm at 10 cm/s).
That lag is the controller's, which motion prediction and a faster controller (computed torque)
address.

**Predict (Option C1).** A constant-velocity Kalman filter (`predict.py`) remembers how the cube has
been moving, and the gripper aims where the cube will be 0.2 s ahead (the lag measured above; fixed
in advance and checked on separate validation trials, seed 1, not tuned on the reported ones).

![tracking, prediction and computed torque, per hand motion](results/dynamic/prediction.png)

| 18 moving settings × 100 trials | Tracks only | Predicts, v1 | Predicts, v2 | **Computed torque, tracks only** | Computed torque + v2 (0.05 s) |
|---|---|---|---|---|---|
| Total successes (of 1800) | 1752 | 1779 | 1778 | **1792** | 1759 |
| ... on fresh trials (seed 2) | | | | **1789** | |
| Fastest speed ≥ 95%: circle / sway / jitter (cm/s) | 5 / 10 / 10 | 10 / 10 / 10 | 5 / 10 / 10 | **10 / 10 / 10** | 10 / 2 / 5 |
| Circle at 10 cm/s | 69% | 96% | 91% | 96% | 99% |
| Slow speeds (0.25–2 cm/s) | 100% | 98–100% | 99–100% | **100%** | 97–100% |
| Median arm lag, still cube | 1.6 mm | 4.6 mm | 3.2 mm | 3.0 mm | 4.4 mm |

The first three columns use the PD + gravity controller, which lags 0.2 s; the prediction runs were
re-run after a bug fix in the filter (see "A real hand" below; they moved by +4 and +2 trials).

- **v1** (the filter as first designed) aims ahead whenever it estimates any velocity. It reaches
  ≥ 95% success at every speed tested, up to 10 cm/s on all three motions. Its cost is a small lag
  floor (~5 mm even for a still cube): the filter reads the estimate's wobble as velocity and the
  0.2 s lead amplifies it. A first version had assumed 1.5 mm of camera noise instead of measuring
  it, and prediction looked useless until it was measured.
- **v2** sets the filter's trust in each frame from measurements on moving cubes (0.7 mm wobble
  with the gripper above 60 mm, 1.4 mm below, plus drift near the grasp), and only aims ahead once
  the cube clearly moves (no lead below 1 cm/s, full lead above 2 cm/s). It is perfect at slow
  speeds but more cautious on the fast circle (90%). Overall the two tie (1775 vs 1776).
- **What the earlier sweep got wrong.** Before the tracking-loss fix, v2 looked like the clear
  winner (1735 vs 1703) and v1 seemed to fail fast jitter (84%). Both effects were mostly the
  cascade: v2's refinements had been compensating for it. With the root cause fixed, the simpler
  v1 is at least as good, and tracking alone improved too (1709 → 1752).
- **The final set-up: computed torque, tracking only, no prediction.** Prediction existed to make
  up for the controller's 0.2 s delay; computed torque removes the delay itself (see "A real
  hand"), and then plain tracking is the best of all five: 1792/1800, ≥ 95% up to 10 cm/s on every
  motion.
- **The set-up I had chosen in advance lost.** On validation trials (seed 1) computed torque + v2
  with a 0.05 s lead scored best (169 vs 164 of 180 for tracking only), so I picked it before this
  sweep. Here it came fourth (1759). Its failures repeat on the same cube positions at every
  speed: v2 trusts close-up frames less, a rule measured at other positions, and near the robot's
  base it is the view from higher up that is ~12 mm off. The old, sluggish controller landed
  between the aim and the cube and still grasped; the precise one goes exactly where it is told and
  misses. A better controller exposed a weakness that the worse one had been hiding. The
  validation set (180 trials) was too small to see it.
- **Confirmed on fresh trials.** Picking tracking only *after* seeing this sweep would inflate its
  score (best of five on the same trials). Re-run alone on new random trials (seed 2,
  `dynamic_sweep.py --confirm`): **1789/1800 (99.4%)**, ≥ 95% up to 10 cm/s on every motion. The
  selection luck was negligible.

## A real hand: motion recorded with a Quest 3

The synthetic hand motions above are smooth and slow by design. To test against real human
motion, I recorded my own hand with a **Meta Quest 3** sliding an object on my desk, and played the
path back in the simulation.

**Recording pipeline** (`quest_server.py`, `quest/`, `hand_recording.py`). A WebXR page in the
headset's browser reads hand tracking (90 Hz) and streams the wrist position to a Python server on
the laptop over USB (`adb reverse`; no Unity, no app install). Passthrough shows the real desk.
The other hand is the button: a pinch starts and stops a take. Three fingertip touches on tape
marks define the desk frame (origin = where the cube starts, x = towards the robot). Each take is
**checked automatically** the moment it stops, and the headset reads out the verdict ("Redo:
tracking dropped for 0.5 s at 12 s: your hand probably left the headset's view"):

| Check | Threshold (first guess, to tune) |
|---|---|
| Tracking coverage / longest dropout | ≥ 95% of frames / ≤ 0.2 s |
| Tracking jumps | no frame-to-frame step > 3 cm |
| Object stays on the desk | wrist height within ±2 cm |
| Path fits the robot's workspace | within 12 cm of the start |
| Matches the requested kind | e.g. "stop-go" needs ≥ 3 stops, "turns" ≥ 3 sharp turns |

**First session: 17 takes, 1 accepted** ([all reports](data/quest/first_session/session.csv)).
Tracking itself was excellent: 90 Hz, 100% coverage, no jumps in most takes. The rejections were
my recording protocol: the object travelled beyond 12 cm (9 takes), my wrist rose by more than
2 cm, or the take was too short. The accepted take
([`take_013_smooth.csv`](data/quest/first_session/take_013_smooth.csv), 32 s) is a fast
back-and-forth at ~1.4 Hz within an 8 cm radius: **36.8 cm/s rms, peaks of 66 cm/s and
~4 m/s² acceleration**, roughly 4× the speed and 8× the acceleration the system had been tested
and built for.

**Playback** (`hand_motion.py`, motion `recorded`): the path is replayed faster or slower so that
its rms speed matches the requested one (back and forth, no jump at the end; each trial starts at
a random moment of the take), with tracking and prediction as above. 30 trials per setting
(`quest_sweep.py`), so differences under ~20 points are within noise.

![real vs synthetic hand motion, and hypothesis 1](results/quest/quest.png)

| Real hand (take 13), 30 trials each | 5 cm/s | 10 cm/s | 20 cm/s | **36.8 cm/s (real)** |
|---|---|---|---|---|
| Tracks only | 30/30 | 19/30 | 6/30 | 4/30 |
| Tracks + predicts 0.2 s ahead | 30/30 | 29/30 | 23/30 | **3/30** |
| Synthetic jitter, predicts | 100/100 | 96/100 | 24/30 | 2/30 |
| Perfect perception, predicts | | | 29/30 | 7/30 |
| **Computed torque**, tracks only | 29/30 | **29/30** | 17/30 | 5/30 |
| **Computed torque**, predicts 0.05 s ahead | 27/30 | 25/30 | 25/30 | **9/30** |

What this shows:

1. **At my natural speed the system fails (10%).** It holds up to 10 cm/s on real motion, as on
   synthetic motion.
2. **Speed is the problem, not the realism of the motion.** At the same rms speed, real and
   synthetic motion score alike with prediction (23 vs 24 at 20 cm/s). The synthetic results
   were representative, just for slow hands.
3. **Real motion needs prediction more.** At 10 cm/s, tracking alone gets 19/30 on the real take
   but 96/100 on jitter: real motion has more quick reversals at the same average speed.
4. **Hypothesis 1, "react sooner", is rejected.** A 0.1 s lead cut the prediction error from 88 to
   ~35 mm, and a 60 Hz camera (vs 20 Hz) and a wider glitch gate were added on top; none
   lifted success at real speed above 8/30. **Perfect perception** (no camera at all) **still
   fails: 7/30.** The camera measures the cube to 0.4 mm; what fails is the arm, which trails
   the cube by 40–100 mm.
5. **Why:** the arm reacts with a ~0.2 s delay, and on a 1.4 Hz back-and-forth that is a quarter
   of a cycle. Measured on the take itself, even a perfectly known velocity extrapolated 0.2 s
   ahead is off by 5.4 cm (median), against 1.5 cm for 0.1 s.

**Where the 0.2 s came from.** The arm's joints are position servos,
`force = kp·(target − q) − kd·q̇`. The damping term brakes every motion, also a commanded one, so
a joint moving at speed q̇ trails its target by (kd/kp)·q̇, and Menagerie's gains give
**kd/kp = 0.200 s on every joint**. The Kalman filter's 0.2 s lead had been compensating for the
controller all along.

**Hypothesis 3, a faster arm: computed torque** (`controllers.py`). The commanded motion goes in
as feedforward, through the servo's target:
`force = kp·(q_d − q) + kd·(q̇_d − q̇) + M(q)·q̈_d + c(q, q̇_d) + g(q)`. So the damping now acts on
the velocity *error*, and the inverse dynamics of the commanded motion (checked against MuJoCo's
`mj_inverse` to 1e-15) push the arm along. This is computed torque in its feedforward form: the
textbook form also scales the feedback by M(q), which needs damping computed outside the servo,
and that is unstable with this integrator and these gains. The prediction lead drops to 0.05 s
(only the camera's frame delay is left), chosen on separate seed-1 trials.

| Controller (no moving cube unless stated) | PD + gravity | Velocity feedforward | **Computed torque** |
|---|---|---|---|
| Worst joint error, 0.2 rad sine at 1.4 Hz | 10.2° | 2.5° | **1.8°** |
| Grasp precision, 100 trials (exact cube pose) | 0.4 mm | 0.1 mm | **0.1 mm** |
| Waiting for the arm to arrive, per pick | 0.6 s | 0 s | **0 s** |
| Success, 100 trials, exact pose / camera | 100% / 100% | 100% / 100% | 100% / 100% |

- **Better everywhere it can be measured without a moving cube:** 5× less lag, 4× better grasp
  precision, and the 0.6 s wait before each grasp is gone because the arm now arrives on time.
- **Tracking alone now works at 10 cm/s (29/30, up from 19/30)** on the real take, with no
  prediction at all.
- **At real speed it helps, but not enough: 9/30 (up from 3/30, overlapping intervals).** The arm
  now follows its commands to ~1° and saturates its torque only 1% of the time, but it still
  trails the cube by ~13 cm. Frame-by-frame logging shows why: detections fail mostly when the
  gripper is already at grasp height but 3+ cm off the cube (27–37% of those frames). At 1.4 Hz
  the cube swings ±6 cm; fingers that arrive low and beside it cover it from the camera and can
  knock it. **The limit has moved from the controller to the grasp strategy**: descending onto
  something that swings faster than the arm can line up.
- **A bug that logging found:** while the cube was unseen, the Kalman filter's *search* position
  (where the tracker looks next, and what the glitch gate compares with) kept extrapolating in a
  straight line, up to 78 cm away. Only the aim was capped. Now the search position is capped
  the same way (0.25 s). The prediction results on this page were re-run with the fix (they
  moved by at most 2 trials in 30).

**Hypothesis 2, handover: people slow down when they hand something over.** Take 13 was fast
scrubbing, not a handover. So I recorded real handovers: slide the object towards the robot's
side, hold it as if someone is taking it, pull it back, repeat (`data/quest/h2_natural`, 3 takes,
26 handovers). Separately, the same at a deliberately slow pace (`h2_slow_on_purpose`, 13
handovers), as the reference for "calm". All 10 takes of this session passed the quality check
(1 of 17 in the first session: a smaller taped area and a resting forearm fixed the protocol).

![hand speed around each handover hold, and success at real speed](results/quest/handover.png)

- **A handover is a short burst, then near-stillness.** The hand moves for about 1 s at ~9 cm/s
  (median peak; 12.6 cm/s at most in the last second), then holds at **0.4 cm/s for 1.3 s**
  (median; 10% of holds are shorter than 0.6 s). These holds are a lower bound: I pulled back
  because no robot took the object; a giver waits for the taker.
- **Natural handovers are already inside the system's range:** 5–7 cm/s rms, against 37 cm/s for
  the scrubbing take. Played back at their real speed, **tracking with computed torque succeeds
  in 89/90 trials** (deliberately slow: 89/90).
- **So H2 holds in a stronger form than hypothesised:** no special "wait until calm" strategy is
  needed for these handovers; the arm can simply follow the hand.
- **Prediction slightly hurts at handover speeds:** 83/90 with a 0.05 s lead (and the same pattern
  on the slow takes and on take 13 at 5–10 cm/s). Aiming ahead amplifies the small wobble of a
  nearly still cube; a speed dead-band (as in prediction v2) should remove this.
- **The old controller ties here (89/90):** at 5–7 cm/s its 0.2 s delay is only ~1 cm. Computed
  torque matters at higher speeds, and removes the 0.6 s wait before every grasp.

**Is a slowed-down fast take a fair stand-in for a slow hand?** Everything above below 36.8 cm/s
replays take 13 in slow motion. To check that, I recorded the same circling at four speeds, slower
each time on purpose (`data/quest/slow_circling`), and compared each with take 13 slowed to the
same speed (computed torque + 0.05 s prediction, 30 trials each):

| Speed (rms) | 31.5 | 20.4 | 12.6 | 8.0 cm/s | Total |
|---|---|---|---|---|---|
| Real slow take | 12/30 | 24/30 | 23/30 | 25/30 | **84/120** |
| Take 13 slowed down | 14/30 | 23/30 | 27/30 | 29/30 | **93/120** |

A slow hand keeps the size of its motion (3.4–3.9 cm vs 4.2 cm) but turns a little more often than
slow motion suggests, so its acceleration is 1.5–2× higher at 8–12 cm/s. No single pair differs
beyond noise, but overall **the slowed-down take is ~7 points optimistic**. Real takes at their own
speed are the better test.

Caveats: one person; 30 trials per setting; the simulated hand never waits for the robot
(harder than a real handover). The dynamic sweep above has been re-run with the fix and both
controllers.

## What failed, and the fixes

Each fix came from replaying a specific failed trial, not from guessing.

1. **Fingers closing on the cube's corners.** This was hidden without noise, because the gripper
   twists the cube square as it closes. **Fix:** turn the gripper to match the cube's yaw. A cube
   repeats every 90°, so the wrist never turns more than 45°.
2. **IK stuck in local minima** on reachable targets. Damped least squares wound the base joint
   the long way round into its ±360° limit. **Fix:** multi-start IK that keeps the converged
   solution closest to the current pose.
3. **IK solutions through the table.** A restart once put the forearm inside the floor.
   **Fix:** reject poses where the arm touches the floor or box, and allow restarts only for big
   moves at a safe height. Otherwise, interpolating in joint space sweeps the arm through the scene.
4. **Cube next to the box wall.** One finger would have entered the wall. **Fix:** fall back to
   the other grasp, with the fingers on the other pair of faces.
5. **Open-loop grasping.** **Fix:** check that the cube actually lifted; on a miss, back off,
   look again and re-plan once.
6. **Gravity sag and closing before the arm arrives** (see Control). **Fix:** gravity
   compensation, and wait for the arm to arrive before closing or releasing.

## Testing

Two layers, for two different questions:

- **Is each part correct?** A pytest suite (320 tests, ~2–5 min) runs on every push via GitHub Actions:
  - *unit:* IK round trips (FK → IK → same pose), behaviour on unreachable targets, collision
    detection, grasp angles square to the cube's faces, Wilson confidence intervals, trial sampling;
  - *integration:* a full pick-and-place with every controller in `CONTROLLERS` (new controllers
    are tested automatically), and a precision check for the final set-up;
  - *regression:* previously fixed failures stay fixed (trial 7: IK local minimum; trial 85: box
    wall), a success floor in the hardest setting, and seed reproducibility;
  - *perception:* camera projection round trips, cube pose recovered from synthetic images with a
    known answer, rendered-image accuracy, rejection of bad frames, an end-to-end run with the
    camera, and the calibration experiment (the camera is knocked by exactly the requested amount,
    every method gets the same knock, the tags locate the camera, stale misses after a 2° knock);
  - *prediction:* the Kalman filter learns a constant velocity exactly, keeps predicting without
    frames, and beats the current estimate on a circling cube; prediction cuts the lag on a swaying
    cube (judged on the median of 4 trials: a single-trial version passed on the laptop's GPU and
    failed under CI's software renderer);
  - *dynamic targets:* hand speeds, the weld carrying the cube, the handover, and a baseline test
    that documents the look-once limit (a cube moving 1 cm/s is missed) next to the look-again
    planner that catches it; tracking catches a 2 cm/s circle that both miss; the silhouette fit
    survives a shadowed, partly covered top face; the three trials that used to cascade (1, 2, 8
    at 10 cm/s) now succeed, checked under both renderers;
  - *controllers:* the servo's (kd/kp)·speed lag is characterized, velocity feedforward removes
    it, computed torque follows a 1.4 Hz sine best, its inverse dynamics match `mj_inverse`, and a
    jump in the target is not mistaken for a huge velocity;
  - *real hand recordings:* desk calibration (and refusing bad ones), every quality check on
    synthetic takes that are good or bad on purpose, a full recording session over HTTP, and
    playback at the requested speed with no jump and the right direction. CI renders with OSMesa (software OpenGL), and these tests must run there, not skip.
- **How well does the whole system work?** `eval_place.py`: scenario-based statistical evaluation
  (the results above).

The tests were checked by injecting bugs on purpose. Flipping the sign of gravity compensation, or
making the grasp ignore the cube's yaw, must make tests fail. The second one first went
unnoticed, which exposed a gap: an unaligned but well-centred gripper can hold a cube rotated by
30–40° by its corners without twisting it, so the twist check now also runs at 10° and 20°.

```bash
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/python -m pytest -q                # all tests
.venv/bin/python -m pytest -q -m "not slow"  # skip the longer success-floor run
```

## Limitations

This is still an idealized setup, and the limits are stated here on purpose:

- **Control:** the reported results (except "A real hand") use joint PD with gravity
  compensation, which lags 0.2 s behind commanded motion; computed-torque feedforward removes
  that lag and is evaluated in the dynamic-target and real-hand sections. It uses the exact
  model (the controller's model is the plant), which no real robot offers. The feedback stays the servo's PD (not
  scaled by the mass matrix). The grasped cube's weight is not compensated. There is no motor
  model, latency, backlash or sensor noise.
- **Perception:** a simulated, near-ideal camera; colour-based detection of one red cube. The pose
  is estimated once per attempt, not tracked during the motion.
- **Objects:** one rigid cube, always flat (only the yaw varies). A moving cube stays on the table:
  perception assumes the table plane, so a cube held up in the air needs depth sensing.
- **No sim-to-real gap:** the simulated robot is the "real" robot.
- **Real hand motion:** 11 accepted takes from one person (me); playback is 2D (on the desk), and
  the simulated hand does not react to the robot.

## Reproduce

```bash
git clone https://github.com/mahesaputranata/mujoco-manipulation && cd mujoco-manipulation
git clone https://github.com/google-deepmind/mujoco_menagerie third_party/menagerie
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

.venv/bin/python demo_reach.py                                    # watch one pick-and-place in 3D
.venv/bin/python eval_place.py                                    # improved system, 100 trials
.venv/bin/python eval_place.py --baseline                         # original system
.venv/bin/python eval_place.py --workspace wide --pos-noise 5 --yaw-noise 5 --rand-physics
.venv/bin/python eval_place.py --perception camera               # the arm finds the cube with its camera
.venv/bin/python calib_sweep.py                                   # camera calibration experiment (~20 min, resumable)
.venv/bin/python dynamic_sweep.py                                 # moving cube, 7 variants (~5 h, resumable)
.venv/bin/python dynamic_sweep.py --confirm                       # the final set-up on fresh trials (~1.2 h)
.venv/bin/python quest_sweep.py                                   # real hand take vs the system (~30 min, resumable)
.venv/bin/python quest_server.py --kind smooth --adb              # record takes with a Quest 3 (setup: see the file)
.venv/bin/python eval_place.py --controller pd --no-arrive        # improved planner, original control
.venv/bin/python eval_place.py --yaw-sweep --pos-noise 5 --yaw-noise 5 --repeats 10 --sweep-step 3
.venv/bin/python eval_place.py --baseline --workspace wide --replay 7   # replay one trial in 3D
.venv/bin/python render_trials.py --workspace wide --trial 7 --compare  # ... or as a GIF
.venv/bin/python render_trials.py --perception camera --motion circle --speed 5 --trial 0 \
    --planners once,again,track --closeup                         # the moving-cube GIF above
.venv/bin/python plot_controllers.py                              # controller figures (needs the runs above)
```

100 trials take about 20 s on 8 CPU cores. Results go to `results/<tag>/`: `trials.csv` (one row per
trial, with its seed) and `run_info.json` (the exact settings, git commit and library versions), so
every baseline stays traceable and every trial reproducible.

## Roadmap

The end goal is a real 6-DOF arm on a Jetson that folds cloth from a voice command, using a
vision-language-action (VLA) policy.

- [x] Scene, damped least-squares IK from scratch, pick-and-place
- [x] Randomized evaluation and robustness fixes
- [x] Gravity compensation and wait-to-arrive; controller comparison
- [x] Camera perception: fixed RGB camera, cube pose from the image
- [x] Camera calibration experiment; self-locating camera from ArUco tags
- [x] Dynamic targets: baseline, a second look above the cube, tracking with a shadow-robust
      silhouette fit, motion prediction with a Kalman filter (this page)
- [x] Real hand motion: Quest 3 recording pipeline with automatic quality checks, first take
      replayed against the system, hypothesis 1 tested and rejected
- [x] Computed-torque control (feedforward form): removes the servo's 0.2 s delay
- [x] Real arm: SO-101 assembled, servos registered, first forward-kinematics check on the hardware; next: LeRobot teleoperation and data collection
- [x] Real handovers (H2): recorded, analysed, 89/90 at real speed; slow-motion playback checked
      against real slow motion
- [x] Final set-up (computed torque + tracking), full re-run and confirmation on fresh trials
- [ ] Monte Carlo over the plant: model mismatch (link masses ±20%) and camera latency
- [ ] Operational-space / impedance control for contact-rich tasks

## Acknowledgements

The robot models come from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)
(UR5e, Robotiq 2F-85), under their respective licenses. They are not included in this repo.
The code here is under the [MIT License](LICENSE).
