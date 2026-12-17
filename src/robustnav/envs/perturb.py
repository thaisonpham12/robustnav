"""Friction and payload perturbations (PROJECT.md section 2.2).

Every call computes from the nominal values saved when the Perturbation is
created, so repeated calls never accumulate.
"""

import mujoco

# Geoms whose sliding friction is scaled. Casters are left out: their
# priority=1 means their own friction is used, and it never changes.
FRICTION_GEOMS = ("floor", "wheel_left", "wheel_right")
PAYLOAD_BODY = "chassis"


class Perturbation:
    def __init__(self, model):
        self.model = model
        self.geom_ids = [model.geom(name).id for name in FRICTION_GEOMS]
        self.body_id = model.body(PAYLOAD_BODY).id

        # Nominal values, copied so later changes to the model cannot alter them
        self.nominal_sliding = model.geom_friction[self.geom_ids, 0].copy()
        self.nominal_body_mass = float(model.body_mass[self.body_id])
        self.nominal_body_inertia = model.body_inertia[self.body_id].copy()
        self.nominal_total_mass = float(sum(model.body_mass))  # 5 kg

        # mj_setConst resets the state of the MjData it is given, so it gets
        # its own scratch MjData and never touches a simulation in progress.
        self._scratch = mujoco.MjData(model)

    def apply(self, friction_scale=1.0, payload_frac=0.0):
        """Set the model to nominal values with the given perturbation.

        friction_scale multiplies the sliding friction of the floor and both wheels.
        payload_frac adds payload_frac * 5 kg to the chassis body; its mass and
        inertia are scaled by the same factor (payload spread like the chassis).

        Call this before creating or resetting the MjData used for simulation.
        """
        if friction_scale <= 0:
            raise ValueError(f"friction_scale must be > 0, got {friction_scale}")
        if payload_frac < 0:
            raise ValueError(f"payload_frac must be >= 0, got {payload_frac}")

        self.model.geom_friction[self.geom_ids, 0] = self.nominal_sliding * friction_scale

        # 1 + payload_frac * 5.0 / 4.7 for the robot in robot.xml
        factor = 1 + payload_frac * self.nominal_total_mass / self.nominal_body_mass
        self.model.body_mass[self.body_id] = self.nominal_body_mass * factor
        self.model.body_inertia[self.body_id] = self.nominal_body_inertia * factor

        # Recompute constants that depend on mass, such as subtree mass
        mujoco.mj_setConst(self.model, self._scratch)
