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
# The two feet, in contract order. They are the anchor the sit-back shift is
# measured against, so their order only matters for the pair being symmetric.
ANKLES = tuple(
    index
    for index, name in enumerate(INPUT_LINK_NAMES)
    if name.endswith("ankle_roll_link")
)
# The two hands, in contract order. ``JabReference`` offsets exactly one of
# them per cycle, so the order is the alternation order (left first).
WRISTS = tuple(
    index
    for index, name in enumerate(INPUT_LINK_NAMES)
    if name.endswith("wrist_yaw_link")
)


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
    """Push a reference's pelvis down; feet, hands and anchor stay put.

    Two roles, two different jobs, so two modes. The distinction is not
    cosmetic: it is the difference between *showing* a posture and *being
    forced into* one.

    ``mode="offset"`` (the opponent) subtracts ``depth`` from every frame of
    the pelvis row unconditionally. Why this is the missing opponent, in one
    line: against a stronger anchor every point we lost was defence --
    conceded went 42.6 -> 50.2 (+18%), scored went 67.6 -> 69.5 (+0.3%), and
    the same signature appears in the user's own read ("the other side
    crouches deeper, hits our torso, we cannot reach its head"). The training
    pool is self-play, so it never contains a different *posture*, only
    different weights in the same posture. This is the cheapest way to put
    one there.

    ``mode="clamp"`` (ourselves) forbids the pelvis from being *taller* than
    a fixed ceiling above the floor::

        pelvis_z = min(emitted_z, ground + base - depth)

    The difference matters because ``decode_c`` expresses the 225D target
    relative to the live pelvis: the pelvis row of the action is a *residual
    around wherever the body already is*, so an offset of 0.12 m has to be
    paid for out of the same output budget the policy uses to place its own
    stance, and the cheapest answer to a standing tax (upright, com_drop, and
    an AMP discriminator fitted on standing boxing) is to spend that budget
    standing up. ``min`` removes the option: the policy may go lower than the
    ceiling but never higher, so the posture is a constraint of its own
    reference rather than a bid it can outbid. Everything else is still the
    policy's -- wrists, ankles, torso -- so what it learns is "fight from
    here", not "stand still while the reference is dragged down".

    The ceiling has to be *absolute*, and that is the one thing an earlier
    version of this class got wrong. Writing it as ``anchor_z - depth`` (the
    live pelvis minus the depth) reads like the same constraint but is not
    one: it is a command that re-issues "12 cm below where you are" on every
    control step, so a body that complies by 70% per step sees the target
    move another 12 cm down, and descends until the legs bottom out. The
    opponent's ``offset`` mode escapes this only because the policy can buy
    its way back up with a 5 cm residual -- which is why 0.12 m asked lands
    at 0.0845 m and stays there. The clamp denies that escape, so it needs a
    floor fixed in the world instead: ``base`` is the pelvis height of the
    current stance above the floor (read it off ``eval/pelvis_h``; 0.706 for
    the v23 checkpoint), and ``depth`` is how far below it the ceiling sits.
    ``base - depth`` is then directly comparable to the 0.30 m fall line.

    The mechanism has to go through the reference, not the world. The 225D
    target is (5 frames) x (pelvis, 2 wrists, 2 ankles), so lowering the pelvis
    z alone keeps the ankles planted and makes the lower controller flex the
    knees -- a squat. Moving the whole reference down in world space would drive
    the feet through the floor instead, which reads as a fall, not as a crouch.
    Hands are deliberately left alone: body down, guard up.

    The *root* is the half that took two attempts. ``anchor`` is not a
    translation, it is the frame the controller is told the body stands in:
    ``build_link_observation`` feeds the network ``target = ref_pos - anchor``,
    so a pelvis row moved down without ``anchor`` is not a squat command, it is
    a command for a body whose pelvis hangs 21 cm below its own root. On this
    robot the root *is* the pelvis, so the legs would have to be 21 cm longer
    than the skeleton allows, and the tracker answers with a compromise: knees
    at 1.66 rad where the pose needs 1.81, hips at -0.84, every joint part of
    the way there, and the height refused -- ``opponent_pelvis_h`` 0.58 against
    a 0.496 ceiling, which reads as "the pelvis barely moves". The row and the
    frame have to fall together: ``anchor`` and ``height`` drop by the same
    ``drop``, which leaves ``pelvis - root`` at zero by construction and puts
    the ankles ``gap - drop`` below the root -- the flat-foot squat, expressed
    in the only coordinates the network can build it from.

    Depth is metres and single-variable by design. Before the root was moved
    with the pelvis, the delivered drop was a fraction of the ask -- 0.12 asked
    landed 0.0845, 0.40 asked landed 0.223 -- and those two numbers are still
    the lower bound to compare a run against: the shortfall was the root
    disagreement, not the legs. Read the achieved drop off ``pelvis_h`` and
    ``knee``, never off the flag, and read it against ``FOOT_FLOOR`` below.

    Two ceilings, and they mean different things. 0.20 is where the *knee*
    solution stops reading as a squat and starts reading as a sit-down, so it
    is the largest depth worth using as a curriculum. 0.60 is the probe
    ceiling: deep enough that the tracking ratio either holds or collapses,
    which is the only way to find where this mechanism gives up. Anything
    past 0.20 is a measurement, not a training posture.

    ``back`` is a horizontal wall, in metres of pelvis travel *away from the
    opponent*, and it is the one knob here with no measurement behind it.
    It was proposed as "the missing half of a deep squat": dropping the
    pelvis straight down with the feet pinned forces the knees forward and
    the torso over them, so sitting the hips back should let the knees fold
    under a torso that stays upright. The direction is computed per world
    from the two measured pelvises instead of a world axis, so it cannot be
    sign-flipped into a face-plant, and wrists and ankles do not move with
    it -- the guard stays in front, which is the posture that beats a low
    guard.

    What the runs actually showed: it does not buy height, not one
    centimetre. The depth 0.34 run that added ``back = 0.12`` reported the
    same 0.58 m pelvis as the run without it, and the drop to 0.514 came
    from ``apply`` moving the *root* with the pelvis at ``back = 0`` -- an
    earlier version of this docstring credited the sit-back for that jump,
    which is wrong: ``_sit_back`` writes ``[..., :2]`` only. Whether it buys
    torso uprightness at equal pelvis height is still untested; no run has
    compared tilt with and without it while holding the ceiling fixed. Treat
    it as an unvalidated second knob: never move it in the same run as a
    depth change, or the two cannot be separated afterwards.

    Like the depth, the shift is a one-sided wall rather than an offset, and
    for the same reason: the wall is "at least ``back`` metres behind the
    ankles", measured against the *emitted* ankle rows of this step. Adding
    ``back`` to the emitted pelvis -- which is also live-pelvis-relative --
    would re-issue the shift every step and walk the fighter backwards into
    the ropes at 5 cm per step until the hips ran out of travel. Expressed
    against the feet, it holds: the pelvis stops at the wall, may still sway
    further back or sideways, and follows the feet when he steps.
    """

    MODES = ("offset", "clamp")
    LIMIT = 0.60
    BACK_LIMIT = 0.15
    # The deepest pelvis height the legs can *make* with the sole flat, in
    # metres above the floor. Not a tuning knob: it is FK on the 29dof boxing
    # URDF with the ONNX default joint vector, walking hip_pitch / knee /
    # ankle_pitch down the chain until the ankle-pitch joint reaches its own
    # lower limit (-0.87267 rad) -- knee 1.812, hip -0.940, and 0.496 m of
    # pelvis. Past it the heels have to lift, which is a different posture.
    #
    # This number is the answer to "why does the pelvis not move". A clamp at
    # base - depth = 0.36 asks for 0.136 m that does not exist, and the frozen
    # tracker answers an impossible root-relative pelvis with a compromise: the
    # run with that ceiling measured 0.58, i.e. it delivered 0.126 of a 0.346
    # ask and stopped 0.084 m above the floor it could actually have reached.
    # Asking for the floor is not a weaker command; it is the only one the body
    # can honour, and it goes 8 cm deeper than asking for the impossible.
    FOOT_FLOOR = 0.496
    # A stance has to be above the 0.30 m fall line to be a stance at all, and
    # no humanoid pelvis sits at 1.2 m. Anything outside is a typo in the unit.
    BASE_RANGE = (0.30, 1.20)

    def __init__(
        self,
        depth,
        num_envs,
        device,
        *,
        role=1,
        mode="offset",
        back=0.0,
        base=0.71,
    ):
        self.depth = float(depth)
        if not 0.0 <= self.depth <= self.LIMIT:
            raise ValueError(
                f"crouch depth must lie in [0, {self.LIMIT}] m, "
                f"got {self.depth}"
            )
        self.back = float(back)
        if not 0.0 <= self.back <= self.BACK_LIMIT:
            raise ValueError(
                f"crouch back-shift must lie in [0, {self.BACK_LIMIT}] m, "
                f"got {self.back}"
            )
        self.base = float(base)
        low, high = self.BASE_RANGE
        if not low <= self.base <= high:
            raise ValueError(
                f"standing pelvis height must lie in [{low}, {high}] m, "
                f"got {self.base}"
            )
        if role not in (0, 1) or type(num_envs) is not int or num_envs < 1:
            raise ValueError("Invalid crouch role or environment count")
        if mode not in self.MODES:
            raise ValueError(f"crouch mode must be one of {self.MODES}")
        self.role, self.num_envs, self.mode = role, num_envs, mode
        # Per-world diagnostic. Expect 1.0: the pelvis row of the action is a
        # residual around the live pelvis, so commanding ``depth`` metres below
        # itself is outside the decoder's range and the cap does all the work.
        # A reading below 1 would mean the policy is asking for the squat on
        # its own -- the one number that says the posture moved from the
        # reference into the weights.
        self.engaged = torch.zeros(num_envs, device=device)

    def reset(self, ids):
        """Stateless: the offset is a constant, not an episode variable."""

    def _away(self, measured):
        """Unit vector in the floor plane, pointing away from the opponent.

        Read off the two measured pelvises rather than a world axis: the
        fighters swap sides between resets and the arena is symmetric, so a
        hardcoded +x would crouch away from the opponent half the time and
        into him the other half. A zero separation (bodies coincident, which
        the referee already scores) leaves the shift at zero instead of a NaN.
        """
        rows, theirs = (
            slice(self.role, None, 2),
            slice(1 - self.role, None, 2),
        )
        # ``measured["position"]`` is (2N, 5 links, 3) and link 0 is the
        # pelvis, the same row ``anchor`` is taken from.
        mine = measured["position"][rows, 0, :2]
        delta = mine - measured["position"][theirs, 0, :2]
        return delta / delta.norm(dim=-1, keepdim=True).clamp_min(1e-6)

    def _sit_back(self, position, rows, measured):
        """Push the pelvis to at least ``back`` metres behind the ankles.

        A wall, not an offset. ``back`` metres added to the emitted pelvis
        would be re-issued every step -- the emitted row is live-pelvis
        relative -- and the fighter would creep backwards until his hips ran
        out of travel. Measured against the emitted ankle rows instead, the
        pelvis stops at the wall, may still sway further back, and follows the
        feet when he steps.
        """
        unit = self._away(measured)[:, None, :]
        feet = 0.5 * (
            position[rows, :, ANKLES[0], :2] + position[rows, :, ANKLES[1], :2]
        )
        behind = ((position[rows, :, PELVIS, :2] - feet) * unit).sum(-1)
        position[rows, :, PELVIS, :2] += F.relu(self.back - behind)[
            ..., None
        ] * unit

    @torch.no_grad()
    def apply(self, measured, position, quaternion, anchor, height):
        if not self.depth:
            self.engaged.zero_()
        if not (self.depth or self.back):
            return position, quaternion, anchor, height
        # Out of place: ``position`` arrives from ``decode_c`` and is shared
        # with whoever else reads the reference this step.
        position = position.clone()
        anchor = anchor.clone()
        height = height.clone()
        rows = slice(self.role, None, 2)
        if self.back:
            self._sit_back(position, rows, measured)
        pelvis = position[rows, :, PELVIS, 2]
        if self.mode == "offset":
            lowered = pelvis - self.depth
            self.engaged.fill_(1.0)
        else:
            # Absolute ceiling above the floor this role stands on. ``height``
            # is the live pelvis height, so ``anchor - height`` is the ground
            # under it, and the cap does not move with the body -- which is
            # the whole point (see the class docstring: a live-pelvis cap
            # re-issues itself every step and sinks until the legs bottom out).
            # Shape: ``pelvis`` is (rows, frames), and so is this -- ``height``
            # is already (rows, 1), so it broadcasts along the frame axis by
            # itself. Adding a second axis here silently broadcasts to
            # (rows, rows, frames) instead, which is why the guard below is
            # explicit rather than left to the assignment that fails later.
            ceiling = (
                anchor[rows, 2:3] - height[rows] + (self.base - self.depth)
            )
            lowered = torch.minimum(pelvis, ceiling)
            if lowered.shape != pelvis.shape:
                raise ValueError(
                    "Crouch ceiling broadcast to "
                    f"{tuple(lowered.shape)} against a {tuple(pelvis.shape)} "
                    "pelvis -- check the axis added to the ceiling"
                )
            self.engaged.copy_((lowered < pelvis - 1e-6).float().mean(-1))
        # The root has to fall with the pelvis, and this is the half that was
        # missing. ``decode_c`` expresses every world target relative to the
        # *root*, and the controller turns them back into root-relative rows
        # with ``reference_root_pos = anchor``. Lowering the pelvis row alone
        # therefore does not ask for a squat: it asks for a body whose root
        # sits ``depth`` metres above its own pelvis -- on this robot the root
        # *is* the pelvis, so the observation says the legs are 21 cm longer
        # than the skeleton can make them, and the tracker answers with the
        # compromise that produced the report "the pelvis barely moves":
        # measured 0.58 against a 0.496 ceiling, knees at 1.66 rad where the
        # pose needs 1.81, every joint part of the way there and the height
        # refused. Dropping ``anchor`` and ``height`` by the same amount keeps
        # ``pelvis - root = 0`` (unchanged by construction) and moves the
        # ankles to ``gap - depth`` below the root, which is exactly the
        # flat-foot squat the legs can hold.
        # Frame 0, not the mean of the five. There is one ``anchor`` per env
        # because the lower controller takes one reference root, so the drop
        # has to be chosen for the whole horizon -- and the horizon only
        # agrees when the reference is static. For the standing opponent all
        # five frames are the same locked pose, so frame 0, the mean and the
        # maximum are the same number and this distinction does not exist.
        # For *our* reference the five frames are the policy's own 0.1 s of
        # future, and clipping them to one ceiling leaves the parenthesised
        # term unequal: a 4 cm downward ramp averages to 2 cm, which drops the
        # root 2 cm too little and hands the tracker a reference whose future
        # frames *rise* 2 cm -- the opposite of what was asked, and against a
        # tracker that is following this at 50 Hz. Frame 0 is the only one
        # that has to coincide with the root, because it is the one being
        # tracked now.
        # Emitted row, not the measured pelvis. This was tried the other way
        # (``measured - lowered``) on the theory that the policy's own request
        # stands above the body it has, which would leave ``pelvis - anchor``
        # equal to that gap and ask for a shorter leg. Measured, 3656-3665
        # against the same checkpoint: our pelvis finished at 0.635 against
        # 0.634, knee 1.247 against 1.260 -- identical -- so the gap is zero
        # and the theory was wrong. The sandbag was not unaffected: its rows
        # are one locked pose from reset, so its "gap" is the sag between that
        # pose and where it actually stands (0.19 m), and switching the base
        # moved it from 0.512 with 13.5 deg of tilt to 0.546 with 24.3 deg,
        # i.e. it stopped squatting and started folding. Kept as the emitted
        # row for that measurement; the third of the depth our own clamp
        # delivers is not bookkeeping and is still unexplained.
        drop = (pelvis - lowered)[:, 0]
        position[rows, :, PELVIS, 2] = lowered
        anchor[rows, 2] -= drop
        # ``height`` is the reference root's own height above the floor, so it
        # falls by the same amount: ``anchor - height`` is the ground and the
        # ground does not move.
        height[rows] -= drop[:, None]
        return position, quaternion, anchor, height


class JabReference:
    """Give the standing opponent's arm travel instead of only a hold.

    ``WorldStandingReference`` locks one pose at reset and rewrites it every
    step, so the sandbag has no way to score except for us to walk into its
    glove: with it, ``conceded_round`` sat at 0.00-0.03 while we scored 42-50.
    A target that never moves can answer "can you reach a lowered opponent",
    never "does that opponent break your stance", and the second question is
    the one the crouch experiment was actually asking. This writes one wrist
    row of its own role and nothing else -- not the pelvis, not the crouch,
    not the reward -- so a run with and without it differs by one variable.

    Choices that are not free:

    * Per-frame evaluation of the horizon (``u + frame * dt``), not one value
      copied into all five frames. The reference is 0.1 s of future; writing
      the same extension into every frame asks the tracker to *hold* it for
      80 ms, which is a different motion from the one intended and reads as a
      fist that teleports once per cycle.
    * Aim measured pelvis to pelvis, same reason ``CrouchReference._sit_back``
      measures its direction: the fighters swap sides between resets and the
      arena is symmetric, so a world axis points backwards half the time.
    * Hands alternate per cycle. A single hand is a lateral bias the policy
      can learn around -- half of its guard would never face a threat -- and
      against a symmetric opponent that is a bug, not a drill.
    * Phase drawn per world at reset. Sharing one clock across 4096 worlds
      puts every jab on the same control step, which the advantage function
      can memorise as a periodic signal instead of defending as a threat.
    """

    # Time budget of one punch, in seconds: out, at full extension, back.
    # Fixed in code rather than exposed, because they are what a boxing jab
    # is, not knobs -- the period is the knob, and it has to fit them.
    EXTEND = 0.18
    HOLD = 0.04
    RETRACT = 0.34
    CYCLE = EXTEND + HOLD + RETRACT

    def __init__(
        self,
        num_envs,
        device,
        *,
        role=1,
        period,
        reach,
        dt=0.02,
    ):
        if role not in (0, 1) or type(num_envs) is not int or num_envs < 1:
            raise ValueError("Invalid jab role or environment count")
        if not period >= self.CYCLE:
            raise ValueError(
                f"Jab period {period} s cannot fit a {self.CYCLE} s punch; "
                "below that the arm never returns to the guard"
            )
        if not reach > 0.0:
            raise ValueError("Jab reach must be positive")
        if not dt > 0.0:
            raise ValueError("Jab needs the control period it advances by")
        self.role, self.num_envs = role, num_envs
        self.period, self.reach, self.dt = float(period), float(reach), float(dt)
        self.clock = torch.zeros(num_envs, device=device)
        # Commanded extension of the current frame, in metres, published for
        # the log. Without it "the sandbag did not punch" and "the tracker
        # refused the punch" are the same 0.0 in every one of the 127 columns,
        # which is exactly how a whole round gets spent arguing about whether
        # the flag was even set. Command on the left, measured wrist speed on
        # the right, and the two answer different questions.
        self.last_amount = torch.zeros(num_envs, device=device)

    def reset(self, ids):
        """Fresh phase, so the worlds do not punch in unison."""
        self.clock[ids] = (
            torch.rand(len(ids), device=self.clock.device) * self.period
        )

    @staticmethod
    def _smooth(x):
        """C1 ramp on [0, 1]: zero slope at both ends, so the corners of the
        cycle are corners in position but not in velocity."""
        x = x.clamp(0.0, 1.0)
        return x * x * (3.0 - 2.0 * x)

    def _profile(self, u):
        """0 at the guard, 1 at full extension, three smooth segments."""
        out = torch.where(
            u <= self.EXTEND, self._smooth(u / self.EXTEND), torch.ones_like(u)
        )
        out = torch.where(
            u <= self.EXTEND + self.HOLD,
            out,
            1.0 - self._smooth((u - self.EXTEND - self.HOLD) / self.RETRACT),
        )
        return torch.where(
            u <= self.CYCLE, out, torch.zeros_like(u)
        ).clamp(0.0, 1.0)

    @torch.no_grad()
    def apply(self, measured, position, quaternion, anchor, height):
        # Same rule as the crouch: the reference is shared with whoever else
        # reads it this step, so the edit happens on a copy.
        position = position.clone()
        rows, theirs = slice(self.role, None, 2), slice(1 - self.role, None, 2)
        toward = (
            measured["position"][theirs, 0, :2]
            - measured["position"][rows, 0, :2]
        )
        forward = toward / toward.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        frames = torch.arange(5, device=self.clock.device, dtype=self.clock.dtype)
        # Each of the five frames is a moment inside the punch, not a copy of
        # the first one. ``clock`` is the frame-0 time and is never wrapped:
        # the phase is what has to be periodic, the clock is what the hand
        # alternation is counted from. Wrapping the clock here would make
        # ``clock / period`` a constant zero, i.e. one hand for the whole run.
        profile = self._profile(
            torch.remainder(
                self.clock[:, None] + frames[None, :] * self.dt, self.period
            )
        )
        amount = self.reach * profile
        hand = torch.remainder((self.clock / self.period).floor(), 2).long()
        for index, link in enumerate(WRISTS):
            weight = (hand == index).to(amount.dtype)
            position[rows, :, link, :2] += (
                forward[:, None, :] * (amount * weight[:, None])[..., None]
            )
        self.clock = self.clock + self.dt
        # Frame 0 only, and the commanded amount rather than a realised one:
        # the point of publishing it is to be independent of what the body did.
        self.last_amount = amount[:, 0]
        return position, quaternion, anchor, height


class ClosingReference:
    """Walk the sandbag in to the distance the real fight is fought at.

    The replay of match_01M8P83K49 held the answer in one table. Binning every
    frame by the pelvis gap:

        gap      time    our contacts  our points   its contacts  its points
        0.4 m    6.7 s        16            0           961           57
        0.5 m   20.1 s        33            0          2744          188
        0.6 m   27.1 s       111            0          3732          244
        0.8 m    0.4 s        12            0            10            1
        0.9 m    0.6 s        25            2             0            0

    93% of the round happened between 0.4 and 0.6 m, and in that band we were
    mute: 160 contacts, zero points. The only three points we scored all came
    at 0.86 m, off a lunge with 0.65 m/s of body speed -- a flying cross, not a
    boxing action. The winner scored 489 of its 529 points in the same band.

    So the stand-off is not a preference the policy can be argued out of. At
    0.744 m our arm is at full extension (``reach`` 0.44 m from our own trunk,
    ``elbow`` +16 deg, i.e. straight) and the only punch available is the
    lunge; at 0.55 m the same arm has to fold, which is exactly where the
    winner lives (``elbow`` -35 deg, root pitched 26.5 deg *forward* against
    our -4.2 deg back). Two hundred updates of range shaping moved the stance
    1.6 cm and stalled, because inside the run standing further away *scores
    more* (detrended corr(pts, gap) = +0.47). A price cannot cross that.

    What can is removing the choice. The bench walks in at ``speed`` and stops
    at ``target``; retreating no longer buys distance because the target
    follows. Nothing about the reward changes, so this is a curriculum, not a
    payment: it answers "can this body fight at 0.56 m" before asking whether
    it wants to.

    Mechanics, and why they are bounded. The standing reference rewrites the
    opponent's rows from one pose locked at reset, so the walk cannot be a
    velocity -- it is accumulated here as ``offset`` and re-applied on top of
    the rewritten pose every step. A rigid translation of all five rows keeps
    the stance exactly as it was (feet skate: this is a prop on rails, not a
    gait), and the advance per control step is capped by both ``speed * dt``
    and the remaining error, so the reference can never jump and can never
    push past the target. The last failure in this file was a wall that moved
    1.28 m in one step and flattened the fighter for 21 updates; the cap is
    the direct answer to it.

    0.56 m is the winner's own median at contact (0.547 m). The floor is 0.30
    so a mistyped target cannot ask the bench to walk through the ego.
    """

    LIMITS = (0.30, 1.20)

    def __init__(
        self,
        target,
        num_envs,
        device,
        *,
        role=1,
        speed=0.6,
        dt=0.02,
    ):
        if role not in (0, 1) or type(num_envs) is not int or num_envs < 1:
            raise ValueError("Invalid closing role or environment count")
        low, high = self.LIMITS
        if not low <= float(target) <= high:
            raise ValueError(
                f"closing target must lie in [{low}, {high}] m, got {target}"
            )
        if not 0.0 < float(speed) <= 1.5:
            raise ValueError(
                "closing speed must lie in (0, 1.5] m/s: above that the bench "
                "is charging, not closing"
            )
        if not dt > 0.0:
            raise ValueError("closing needs the control period it advances by")
        self.role, self.num_envs = role, num_envs
        self.target, self.speed, self.dt = float(target), float(speed), float(dt)
        # A vector, not a distance along the current line: the direction is
        # recomputed from the two live pelvises every step, so a scalar would
        # be silently re-projected when the ego circles, and a 90 deg turn
        # would swap the bench's whole accumulated advance onto a new axis.
        self.offset = torch.zeros(num_envs, 2, device=device)
        # Published for the log: a zero here with a zero gap says "it arrived",
        # a zero with a 2 m gap says "the reference was never wired".
        self.last_step = torch.zeros(num_envs, device=device)

    def reset(self, ids):
        """Every episode starts from the spawn, not from where the last one
        ended: the offset is a property of the drill, not of the fighter."""
        self.offset[ids] = 0.0

    @torch.no_grad()
    def apply(self, measured, position, quaternion, anchor, height):
        # Shared with the hold, the crouch and the jab: edit a copy, because
        # ``position`` arrives from ``decode_c`` and other readers hold it.
        position = position.clone()
        rows = slice(self.role, None, 2)
        theirs = slice(1 - self.role, None, 2)
        mine = measured["position"][rows, 0, :2]
        delta = measured["position"][theirs, 0, :2] - mine
        gap = delta.norm(dim=-1).clamp_min(1e-6)
        toward = delta / gap[:, None]
        # Both caps, and the second one is the important one: stop at the
        # target instead of overshooting by a step, so the approach cannot
        # oscillate around it.
        step = (gap - self.target).clamp(0.0, self.speed * self.dt)
        self.offset = self.offset + step[:, None] * toward
        self.last_step = step
        position[rows][..., :2] += self.offset[:, None, None, :]
        return position, quaternion, anchor, height
