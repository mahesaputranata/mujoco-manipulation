"""Arm controllers: turn the planner's joint-angle target into the 6 arm actuator commands.

The arm's actuators are MuJoCo position servos (from Menagerie):

    force = kp * (ctrl - q) - kd * qdot,   clipped to +-forcerange

A plain PD only pushes when there is an error. To hold the arm up against gravity it has
to push with the gravity torque g(q), so it must sag until kp * error = g(q).

Gravity compensation adds g(q), computed from the robot model, as a feedforward torque.
It is sent through the same servo by offsetting the command:

    ctrl = q_target + g(q) / kp   ->   force = kp * (q_target - q) - kd * qdot + g(q)

Why not compute the whole torque in Python and use torque actuators? The model uses
MuJoCo's implicitfast integrator, which treats the servo's damping term implicitly. Damping
computed in Python is explicit, and with these gains the wrist 3 joint sits at
kd * dt / inertia = 1.99, right at the explicit stability limit of 2. Feedforward through
the servo keeps the stable damping and the servo's torque limits.

The servo's damping brakes every motion, also a commanded one: moving at a steady joint speed
qdot, the arm trails its target by (kd / kp) * qdot. Menagerie's gains give kd / kp = 0.2 s on
every joint, so the arm reacts 0.2 s late (measured on moving cubes before this was known). The
dynamics controllers add the commanded motion as feedforward, again through the servo:

    force = kp * (q_d - q) + kd * (qdot_d - qdot) + tau_ff

    pd_velocity      tau_ff = g(q): the damping now acts on the velocity *error*, no steady lag
    computed_torque  tau_ff = M(q) qddot_d + c(q, qdot_d) + g(q): inverse dynamics of the
                     commanded motion (mass matrix, Coriolis/centrifugal, gravity) as well

This is computed torque in its feedforward form. The textbook form also multiplies the
feedback by M(q), which needs damping on the measured velocity computed in Python: unstable
here, as above. The commanded velocity and acceleration come from the planner's stream of
joint targets (one per physics step), differentiated and low-pass filtered.
"""
import mujoco
import numpy as np

from scene import arm_dof_ids


class ServoPD:
    """The Menagerie position servo as it is: command = joint target."""

    def __init__(self, model):
        pass

    def __call__(self, model, data, q_target):
        return q_target


class GravityCompPD:
    """PD servo + gravity compensation: adds the model's gravity torque g(q) as feedforward."""

    def __init__(self, model):
        self.dofs = arm_dof_ids(model)
        self.kp = model.actuator_gainprm[:6, 0].copy()
        self.scratch = mujoco.MjData(model)  # for g(q): same pose, zero velocity
        self.g = np.zeros(model.nv)

    def gravity(self, model, data):
        """Generalized gravity forces on the arm joints at the current pose.

        Recursive Newton-Euler with zero velocity and zero acceleration leaves only gravity.
        It includes the gripper (part of the model) but not a grasped object: payload is unmodelled.
        """
        s = self.scratch
        s.qpos[:] = data.qpos
        s.qvel[:] = 0
        mujoco.mj_kinematics(model, s)
        mujoco.mj_comPos(model, s)
        mujoco.mj_rne(model, s, 0, self.g)  # flg_acc=0: no inertial term
        return self.g[self.dofs]

    def __call__(self, model, data, q_target):
        return q_target + self.gravity(model, data) / self.kp


class VelocityFeedforwardPD(GravityCompPD):
    """Gravity compensation + velocity feedforward: removes the servo's (kd / kp) * qdot lag."""

    MAX_STEP = 0.02  # rad per physics step (10 rad/s): a bigger jump is a new target, not a motion
    FILTER_S = 0.02  # s, low-pass time constant of the commanded velocity and acceleration

    def __init__(self, model):
        super().__init__(model)
        self.kd = -model.actuator_biasprm[:6, 2].copy()
        self.dt = model.opt.timestep
        self.prev, self.qd, self.qdd = None, np.zeros(6), np.zeros(6)

    def commanded_motion(self, q_target):
        """Filtered velocity and acceleration of the joint target stream."""
        a = self.dt / (self.FILTER_S + self.dt)
        raw = np.zeros(6) if self.prev is None else (q_target - self.prev) / self.dt
        if np.abs(raw).max() * self.dt > self.MAX_STEP:
            raw = np.zeros(6)  # a jump: hold the new target like a plain PD would
        qd = self.qd + a * (raw - self.qd)
        self.qdd += a * ((qd - self.qd) / self.dt - self.qdd)
        self.prev, self.qd = q_target.copy(), qd
        return self.qd, self.qdd

    def feedforward(self, model, data, qd, qdd):
        return self.gravity(model, data)

    def __call__(self, model, data, q_target):
        q_target = np.asarray(q_target, float)
        qd, qdd = self.commanded_motion(q_target)
        tau = self.feedforward(model, data, qd, qdd) + self.kd * qd
        return q_target + tau / self.kp


class ComputedTorque(VelocityFeedforwardPD):
    """Inverse dynamics of the commanded motion as feedforward (see the module docstring)."""

    def feedforward(self, model, data, qd, qdd):
        """M(q) qddot_d + c(q, qdot_d) + g(q) on the arm joints, by recursive Newton-Euler.
        The rest of the model (gripper fingers) is taken as still. Includes the joints' armature."""
        s = self.scratch
        s.qpos[:] = data.qpos
        s.qvel[:] = 0
        s.qvel[self.dofs] = qd
        s.qacc[:] = 0
        s.qacc[self.dofs] = qdd
        mujoco.mj_kinematics(model, s)
        mujoco.mj_comPos(model, s)
        mujoco.mj_comVel(model, s)
        mujoco.mj_rne(model, s, 1, self.g)
        return self.g[self.dofs] + model.dof_armature[self.dofs] * qdd


CONTROLLERS = {"pd": ServoPD, "pd_gravity": GravityCompPD, "pd_velocity": VelocityFeedforwardPD,
               "computed_torque": ComputedTorque}
