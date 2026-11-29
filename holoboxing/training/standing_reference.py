"""Hold the opponent's neutral world targets until episode reset."""

import torch
from torch.nn import functional as F

from holoboxing.evaluation.runtime.model_contract import INPUT_LINK_NAMES
from holoboxing.training.tasks.combat.mdp.geometry import decode_output
from holomotion.src.utils.torch_utils import quat_from_matrix

# The 225D reference is (5 future frames) x (5 links) x (3 position + 6
# rotation). The link order is the participant contract, so the pelvis index is
# looked up rather than written as a literal.
PELVIS = INPUT_LINK_NAMES.index("pelvis")


class WorldStandingReference:
    def __init__(self, neutral, num_envs, device, *, role=1):
        self.neutral = torch.as_tensor(neutral, device=device).float()
        if (
            self.neutral.shape != (225,)
            or not torch.isfinite(self.neutral).all()
        ):
            raise ValueError(
                "Standing reference requires a finite neutral 225D pose"
            )
        if role not in (0, 1) or type(num_envs) is not int or num_envs < 1:
            raise ValueError("Invalid standing role or environment count")
        self.role, self.num_envs = role, num_envs
        self.pending = torch.ones(num_envs, dtype=torch.bool, device=device)
        self.position = torch.empty(num_envs, 5, 5, 3, device=device)
        self.quaternion = torch.empty(num_envs, 5, 5, 4, device=device)
        self.anchor = torch.empty(num_envs, 3, device=device)
        self.height = torch.empty(num_envs, 1, device=device)

    def reset(self, ids):
        self.pending[ids] = True

    @torch.no_grad()
    def apply(self, measured, position, quaternion, anchor, height):
        ids = self.pending.nonzero().flatten()
        rows = 2 * ids + self.role
        if len(ids):
            p, r = decode_output(
                measured["position"][rows],
                measured["quaternion"][rows],
                self.neutral.expand(len(ids), -1),
                action_dim=225,
            )
            self.position[ids] = p
            self.quaternion[ids] = F.normalize(quat_from_matrix(r), dim=-1)
            self.anchor[ids] = anchor[rows]
            self.height[ids] = height[rows]
            self.pending[ids] = False
        role_rows = slice(self.role, None, 2)
        # Never recenter these targets on a robot displaced by contact.
        for output, fixed in (
            (position, self.position),
            (quaternion, self.quaternion),
            (anchor, self.anchor),
            (height, self.height),
        ):
            output[role_rows] = fixed
        return position, quaternion, anchor, height


class CrouchReference:
    """Push the opponent's reference pelvis down; feet and hands stay put.

    Why this is the missing opponent, in one line: against a stronger anchor
    every point we lost was defence -- conceded went 42.6 -> 50.2 (+18%),
    scored went 67.6 -> 69.5 (+0.3%), and the same signature appears in the
    user's own read ("the other side crouches deeper, hits our torso, we
    cannot reach its head"). The training pool is self-play, so it never
    contains a different *posture*, only different weights in the same
    posture. This is the cheapest way to put one there.

    The mechanism has to go through the reference, not the world. The 225D
    target is (5 frames) x (pelvis, 2 wrists, 2 ankles) relative to the
    current root, so subtracting ``depth`` from the pelvis z alone keeps the
    ankles planted and makes the lower controller flex the knees -- a squat.
    Moving the whole reference down in world space (or moving the root the
    solver is told about) would drive the feet through the floor instead,
    which reads as a fall, not as a crouch. Hands are deliberately left alone:
    body down, guard up, which is the posture that was beating us.

    Depth is metres and single-variable by design. Two ceilings, and they mean
    different things. 0.20 is where the *knee* solution stops reading as a
    squat and starts reading as a sit-down, so it is the largest depth worth
    using as a curriculum. 0.60 is the probe ceiling: deep enough that the
    tracking ratio (measured 70% at 0.12 m: 0.0845 m of pelvis drop) either
    holds or collapses, which is the only way to find where this mechanism
    gives up. Anything past 0.20 is a measurement, not a training opponent.
    """

    LIMIT = 0.60

    def __init__(self, depth, num_envs, device, *, role=1):
        self.depth = float(depth)
        if not 0.0 <= self.depth <= self.LIMIT:
            raise ValueError(
                f"crouch depth must lie in [0, {self.LIMIT}] m, "
                f"got {self.depth}"
            )
        if role not in (0, 1) or type(num_envs) is not int or num_envs < 1:
            raise ValueError("Invalid crouch role or environment count")
        self.role, self.num_envs = role, num_envs

    def reset(self, ids):
        """Stateless: the offset is a constant, not an episode variable."""

    @torch.no_grad()
    def apply(self, measured, position, quaternion, anchor, height):
        if self.depth:
            # Out of place: ``position`` arrives from ``decode_c`` and is
            # shared with whoever else reads the reference this step.
            position = position.clone()
            position[slice(self.role, None, 2), :, PELVIS, 2] -= self.depth
        return position, quaternion, anchor, height
