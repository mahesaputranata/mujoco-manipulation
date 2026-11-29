"""Controller tests. Parametrized over CONTROLLERS, so every new controller is tested automatically."""
import numpy as np
import pytest

from controllers import CONTROLLERS
from demo_reach import Stepper, tcp_error
from scene import HOME_QPOS, build_model

import mujoco


def hold_still(model, data, controller, seconds=1.5):
    """Command the home pose and return the TCP error (m) afterwards."""
    step = Stepper(model, data, controller=controller)
    for _ in range(int(seconds / model.opt.timestep)):
        step(HOME_QPOS, 0.0)
    return tcp_error(model, data, HOME_QPOS, mujoco.MjData(model))


@pytest.mark.parametrize("controller", CONTROLLERS)
def test_controller_is_stable(model_data, controller):
    """Every controller must hold the arm without diverging (no NaNs, error within a few cm)."""
    model, data = model_data
    err = hold_still(model, data, controller)
    assert np.all(np.isfinite(data.qpos))
    assert err < 0.02


def test_pd_sags_under_gravity(model_data):
    """Characterization: plain PD needs a steady error to hold the arm up (about 11 mm at home)."""
    model, data = model_data
    assert hold_still(model, data, "pd") > 0.005


def test_gravity_compensation_removes_sag(model_data):
    model, data = model_data
    assert hold_still(model, data, "pd_gravity") < 0.001


def follow(model, data, controller, q_of_t, seconds=3.0, settle=1.0):
    """Command q_of_t(t) every physics step; the worst joint error (rad) after `settle` seconds."""
    step = Stepper(model, data, controller=controller)
    worst = 0.0
    for k in range(int(seconds / model.opt.timestep)):
        t = k * model.opt.timestep
        step(q_of_t(t), 0.0)
        if t > settle:
            worst = max(worst, np.abs(data.qpos[:6] - q_of_t(t)).max())
    return worst


def test_servo_lags_by_kd_over_kp(model_data):
    """Characterization: the servo's damping makes a joint moving at a steady speed trail its target
    by (kd / kp) * speed = 0.2 s of motion. This is the delay the moving-cube experiments ran into."""
    model, data = model_data
    kd_over_kp = -model.actuator_biasprm[:6, 2] / model.actuator_gainprm[:6, 0]
    assert np.allclose(kd_over_kp, 0.2)
    ramp = lambda t: HOME_QPOS + 0.1 * t  # 0.1 rad/s on every joint
    assert follow(model, data, "pd_gravity", ramp, seconds=2.0) == pytest.approx(0.2 * 0.1, rel=0.1)


@pytest.mark.parametrize("controller", ["pd_velocity", "computed_torque"])
def test_velocity_feedforward_removes_the_lag(model_data, controller):
    model, data = model_data
    ramp = lambda t: HOME_QPOS + 0.1 * t
    assert follow(model, data, controller, ramp, seconds=2.0) < 0.1 * 0.2 * 0.1  # a tenth of the PD lag


def test_computed_torque_follows_a_fast_sine_best():
    """At 1.4 Hz (the recorded hand's frequency), 0.2 rad on every joint."""
    sine = lambda t: HOME_QPOS + 0.2 * np.sin(2 * np.pi * 1.4 * t)
    errs = {name: follow(*build_model(), name, sine) for name in ("pd_gravity", "pd_velocity", "computed_torque")}
    assert errs["pd_velocity"] < errs["pd_gravity"] / 3
    assert errs["computed_torque"] < errs["pd_velocity"]


def test_inverse_dynamics_matches_mujoco(model_data):
    model, data = model_data
    ct = CONTROLLERS["computed_torque"](model)
    rng = np.random.default_rng(0)
    for _ in range(3):
        data.qpos[ct.dofs] = HOME_QPOS + rng.normal(0, 0.3, 6)
        mujoco.mj_forward(model, data)
        qd, qdd = rng.normal(0, 1, 6), rng.normal(0, 3, 6)
        ref = mujoco.MjData(model)
        ref.qpos[:] = data.qpos
        ref.qvel[ct.dofs], ref.qacc[ct.dofs] = qd, qdd
        mujoco.mj_inverse(model, ref)
        assert np.allclose(ct.feedforward(model, data, qd, qdd), ref.qfrc_inverse[ct.dofs], atol=1e-9)


@pytest.mark.parametrize("controller", ["pd_velocity", "computed_torque"])
def test_a_target_jump_is_not_read_as_a_huge_velocity(model_data, controller):
    """A new far target (e.g. after re-planning) must be held like a plain PD, not 'fed forward'."""
    model, data = model_data
    ctl = CONTROLLERS[controller](model)
    ctl(model, data, HOME_QPOS)
    jump = HOME_QPOS + 0.5
    offset = ctl(model, data, jump) - jump
    gravity_only = CONTROLLERS["pd_gravity"](model)(model, data, jump) - jump
    assert np.allclose(offset, gravity_only)
