"""Per-world strength of a robot's position actuators: a motor weaker or stronger than the nominal one.

``set(ids, scale)`` multiplies the position gain, the damping gain and the force limit of the named
joints' actuators by ``scale`` in the worlds ``ids``. Other actuators (the grippers) keep theirs.
"""
import torch

_FIELDS = ("actuator_gainprm", "actuator_biasprm", "actuator_forcerange")


class MotorStrength:
    def __init__(self, env, joints, entity="robot"):
        ids = [int(act.global_ctrl_ids[i]) for act in env.scene[entity].actuators
               for i, name in enumerate(act.target_names) if name in joints]
        if len(ids) != len(joints):
            raise ValueError(f"Expected one position actuator per joint, found {len(ids)} for {len(joints)}")
        sim = env.sim
        missing = tuple(f for f in _FIELDS if f not in sim._expanded_fields)
        if missing:
            sim.expand_model_fields(missing)  # recaptures the simulation graphs
        self.sim, self.ids = sim, torch.tensor(ids, device=env.device)
        self.kp = sim.get_default_field("actuator_gainprm")[self.ids, 0]
        bias = sim.get_default_field("actuator_biasprm")[self.ids]
        if not torch.allclose(bias[:, 1], -self.kp) or bool((self.kp <= 0).any()):
            raise ValueError("Expected position actuators (bias = -kp q - kd v) on the joints")
        self.kd = -bias[:, 2]
        self.force = sim.get_default_field("actuator_forcerange")[self.ids]

    def set(self, ids, scale):
        """``scale``: a number, or one per world of ``ids`` [len(ids)]."""
        scale = torch.as_tensor(scale, device=self.ids.device, dtype=self.kp.dtype).expand(len(ids))[:, None]
        rows, cols, model = ids[:, None], self.ids, self.sim.model
        model.actuator_gainprm[rows, cols, 0] = scale * self.kp
        model.actuator_biasprm[rows, cols, 1] = -scale * self.kp
        model.actuator_biasprm[rows, cols, 2] = -scale * self.kd
        model.actuator_forcerange[rows, cols] = scale[:, :, None] * self.force
