"""Tests for the Quest 3 hand recordings: desk calibration, the take quality check and the recorder
server (hand_recording.py, quest_server.py). Takes are synthetic, good or bad on purpose."""
import json
import threading
import urllib.request

import numpy as np
import pytest

import hand_recording as hr
import quest_server as qs

HZ = 72  # Quest 3 hand tracking rate
# A desk as the headset sees it: 0.75 m up, turned 30 deg about the vertical (headset y is up)
ANGLE = np.radians(30)
ORIGIN = np.array([0.2, 0.75, -0.4])
DESK_R = np.column_stack([[np.cos(ANGLE), 0, -np.sin(ANGLE)], [-np.sin(ANGLE), 0, -np.cos(ANGLE)], [0, 1, 0]])
assert np.allclose(np.cross(DESK_R[:, 0], DESK_R[:, 1]), DESK_R[:, 2])  # right-handed, z up


def to_headset(desk_xyz):
    return ORIGIN + np.asarray(desk_xyz) @ DESK_R.T


def take(path, duration=30.0, noise=0.0003, seed=0, wrist_height=0.06):
    """(t, tracked, desk xyz) of a wrist following path(t) -> (x, y) on the desk, with tracking noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(0, duration, 1 / HZ)
    xy = np.array([path(s) for s in t])
    xyz = np.column_stack([xy, np.full(len(t), wrist_height)]) + rng.normal(0, noise, (len(t), 3))
    return t, np.ones(len(t), bool), xyz


def circle(speed=0.08, r=0.05):
    return lambda s: r * np.array([np.cos(speed / r * s) - 1, np.sin(speed / r * s)])


def stop_and_go(move=2.0, stop=1.0, speed=0.05):
    """Back and forth along y, stopping at each end."""
    def path(s):
        u = s % (2 * (move + stop))
        if u < move:
            return np.array([0, speed * u])
        if u < move + stop:
            return np.array([0, speed * move])
        if u < 2 * move + stop:
            return np.array([0, speed * (2 * move + stop - u)])
        return np.zeros(2)
    return path


def zigzag(side=0.06, speed=0.06):
    """Round and round a triangle: a sharp 120 deg turn at every corner, once per second."""
    corners = side * np.array([[0, 0], [1, 0], [0.5, np.sqrt(3) / 2], [0, 0]])
    def path(s):
        k, u = divmod(s * speed / side, 1.0)
        a, b = corners[int(k) % 3], corners[int(k) % 3 + 1]
        return a + u * (b - a)
    return path


def handovers():
    """Towards the robot (+x) for 1.5 s, hold 1 s, back for 1.5 s, rest 1 s; repeated."""
    def path(s):
        u, v = s % 5.0, 0.06
        if u < 1.5:
            x = v * u
        elif u < 2.5:
            x = v * 1.5
        elif u < 4.0:
            x = v * (4.0 - u)
        else:
            x = 0.0
        return np.array([x, 0.0])
    return path


# ---- calibration

def test_desk_frame_recovers_the_desk():
    p = to_headset([[0, 0, 0], [0.3, 0, 0], [0.1, 0.25, 0]])
    origin, R = hr.desk_frame(*p)
    assert np.allclose(origin, ORIGIN)
    assert np.allclose(R, DESK_R, atol=1e-9)
    assert np.allclose(hr.to_desk(to_headset([[0.05, -0.02, 0.07]]), origin, R), [[0.05, -0.02, 0.07]])


def test_desk_frame_points_up_whichever_side_the_third_point_is():
    p = to_headset([[0, 0, 0], [0.3, 0, 0], [0.1, -0.25, 0]])
    _, R = hr.desk_frame(*p)
    assert R[1, 2] > 0.99  # desk z = headset up


@pytest.mark.parametrize("points, words", [
    ([[0, 0, 0], [0.05, 0, 0], [0, 0.3, 0]], "closer than"),
    ([[0, 0, 0], [0.2, 0, 0], [0.4, 0, 0]], "one line"),
    ([[0, 0, 0], [0.3, 0, 0], [0, 0.3, 0.15]], "tilted"),
])
def test_bad_calibrations_are_refused(points, words):
    with pytest.raises(hr.CalibrationError, match=words):
        hr.desk_frame(*to_headset(points))


# ---- the quality check

def test_a_good_smooth_take_passes():
    rep = hr.check_take(*take(circle()), "smooth")
    assert rep["good"], rep["problems"]
    m = rep["metrics"]
    assert m["frame_hz"] == pytest.approx(HZ, rel=0.01)
    assert m["rms_speed_cm_s"] == pytest.approx(8, abs=0.5)
    assert m["accel_p95"] == pytest.approx(0.08 ** 2 / 0.05, abs=0.05)  # centripetal v^2/r
    assert "Good take" in hr.summary(rep)


def test_too_short():
    rep = hr.check_take(*take(circle(), duration=12), "smooth")
    assert not rep["good"] and "too short" in rep["problems"][0]


def test_a_dropout_is_found_and_located():
    t, tracked, xyz = take(circle())
    tracked[(t > 12) & (t < 12.5)] = False
    rep = hr.check_take(t, tracked, xyz, "smooth")
    assert not rep["good"]
    assert any("dropped for 0.5 s at 12 s" in p for p in rep["problems"])


def test_scattered_misses_are_fine_but_low_coverage_is_not():
    t, tracked, xyz = take(circle())
    tracked[::40] = False  # 2.5% of frames, never two in a row
    assert hr.check_take(t, tracked, xyz, "smooth")["good"]
    tracked[::8] = False  # 12.5%
    rep = hr.check_take(t, tracked, xyz, "smooth")
    assert any("tracked in only" in p for p in rep["problems"])


def test_a_tracking_jump_is_found():
    t, tracked, xyz = take(circle())
    xyz[1000] += [0.06, 0, 0]
    rep = hr.check_take(t, tracked, xyz, "smooth")
    assert rep["metrics"]["jumps"] == 2  # there and back
    assert any("jump" in p for p in rep["problems"])


def test_lifting_the_object_is_found():
    t, tracked, xyz = take(circle())
    xyz[(t > 20) & (t < 22), 2] += 0.08
    rep = hr.check_take(t, tracked, xyz, "smooth")
    assert any("rose or sank" in p and "at 20 s" in p for p in rep["problems"])


def test_leaving_the_workspace_is_found():
    rep = hr.check_take(*take(circle(r=0.1)), "smooth")
    assert any("from where it started" in p for p in rep["problems"])


def test_holding_still_is_not_a_take():
    rep = hr.check_take(*take(lambda s: np.zeros(2)), "stopgo")
    assert any("hardly moved" in p for p in rep["problems"])


def test_stop_and_go_is_recognised():
    data = take(stop_and_go())
    rep = hr.check_take(*data, "stopgo")
    assert rep["good"], rep["problems"]
    assert rep["metrics"]["pauses"] >= 8  # two stops per 6 s cycle
    assert not hr.check_take(*data, "smooth")["good"]


def test_sharp_turns_are_recognised():
    rep = hr.check_take(*take(zigzag()), "turns")
    assert rep["good"], rep["problems"]
    assert rep["metrics"]["turns"] >= 10
    assert hr.check_take(*take(circle()), "turns")["metrics"]["turns"] == 0


def test_handovers_go_towards_the_robot():
    rep = hr.check_take(*take(handovers()), "handover")
    assert rep["good"], rep["problems"]
    assert rep["metrics"]["approaches"] >= 5
    sideways = hr.check_take(*take(stop_and_go()), "handover")  # stops, but after moving along y
    assert not sideways["good"] and "approaches" in sideways["problems"][-1]


def test_unknown_kind():
    with pytest.raises(ValueError):
        hr.check_take(*take(circle()), "wave")


# ---- the recorder

def frames_of(t, tracked, xyz):
    """A take as the page sends it: headset coordinates, null where untracked."""
    head = to_headset(xyz)
    return [dict(t=float(s), tracked=bool(k), wrist=[*p, 0, 0, 0, 1] if k else None, palm=list(p) if k else None,
                 index=None, thumb=None) for s, k, p in zip(t + 1234.5, tracked, head)]


def calibrate(rec):
    for p in to_headset([[0, 0, 0], [0.3, 0, 0], [0.1, 0.25, 0]]):
        out = rec.event("calib_point", p=list(p))
        assert out["ok"]
    assert out["state"] == "idle"


def test_recorder_session(tmp_path):
    rec = qs.Recorder(tmp_path, "smooth")
    assert rec.event("start")["ok"] is False  # not calibrated yet
    calibrate(rec)
    assert rec.event("start")["state"] == "recording"
    t, tracked, xyz = take(circle())
    tracked[500:505] = False
    frames = frames_of(t, tracked, xyz)
    for k in range(0, len(frames), 18):  # in batches, as the page sends them
        assert rec.add_frames(frames[k:k + 18])["ok"]
    out = rec.event("stop")
    assert out["state"] == "idle" and out["takes"] == 1
    rep = out["report"]
    assert rep["good"], rep["problems"]
    saved = json.loads((tmp_path / "take_001_smooth.json").read_text())
    assert saved["summary"] == rep["summary"]
    assert np.allclose(saved["calibration"]["origin"], ORIGIN)
    rows = (tmp_path / "take_001_smooth.csv").read_text().splitlines()
    assert rows[0].split(",") == qs.COLUMNS and len(rows) == len(t) + 1
    cols = rows[501].split(",")
    assert cols[1] == "0" and cols[2] == "" and cols[-1] == ""  # untracked frame: empty, not zeros
    desk = np.array([[float(v) for v in r.split(",")[-3:]] for r in rows[1:20]])
    assert np.allclose(desk, xyz[:19], atol=1e-5)  # back in desk coordinates
    assert (tmp_path / "session.csv").read_text().splitlines()[1].startswith("1,smooth,1,")
    # a second recorder on the same folder continues the numbering
    assert qs.Recorder(tmp_path, "smooth").take == 1


def test_a_bad_calibration_starts_over(tmp_path):
    rec = qs.Recorder(tmp_path, "smooth")
    for p in to_headset([[0, 0, 0], [0.2, 0, 0], [0.4, 0, 0]]):
        out = rec.event("calib_point", p=list(p))
    assert not out["ok"] and "one line" in out["error"]
    assert out["state"] == "calibrating" and out["calib_points"] == 0
    assert not rec.event("calib_point", p=None)["ok"]


def test_leaving_the_session_drops_the_take_and_the_calibration(tmp_path):
    rec = qs.Recorder(tmp_path, "smooth")
    calibrate(rec)
    rec.event("start")
    rec.add_frames(frames_of(*take(circle(), duration=2)))
    out = rec.event("exit")
    assert out["dropped_take"] and out["state"] == "calibrating" and out["takes"] == 0
    assert not list(tmp_path.glob("take_*"))
    assert not rec.add_frames([{}])["ok"]


def test_a_take_without_frames_is_bad_not_a_crash(tmp_path):
    rec = qs.Recorder(tmp_path, "smooth")
    calibrate(rec)
    rec.event("start")
    rep = rec.event("stop")["report"]
    assert not rep["good"] and "no frames" in rep["problems"][0]


def test_server_over_http(tmp_path):
    rec = qs.Recorder(tmp_path, "turns")
    server = qs.ThreadingHTTPServer(("127.0.0.1", 0), qs.make_handler(rec))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}"

    def post(path, body):
        req = urllib.request.Request(url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
        return json.loads(urllib.request.urlopen(req).read())

    try:
        page = urllib.request.urlopen(url + "/").read().decode()
        assert "Hand recorder" in page and "app.js" in page
        assert b"onPinch" in urllib.request.urlopen(url + "/app.js").read()
        assert json.loads(urllib.request.urlopen(url + "/api/status").read())["kind"] == "turns"
        assert post("/api/event", {"type": "session_start"})["state"] == "calibrating"
        for p in to_headset([[0, 0, 0], [0.3, 0, 0], [0.1, 0.25, 0]]):
            out = post("/api/event", {"type": "calib_point", "p": list(p)})
        assert out["state"] == "idle"
        post("/api/event", {"type": "start"})
        assert post("/api/frames", {"frames": frames_of(*take(zigzag()))})["ok"]
        out = post("/api/event", {"type": "stop"})
        assert out["report"]["good"], out["report"]["problems"]
        assert json.loads(urllib.request.urlopen(url + "/api/last").read())["take"] == 1
        assert post("/api/event", {"type": "dance"})["ok"] is False
    finally:
        server.shutdown()
