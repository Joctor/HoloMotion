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


class ReachTether:
    """Keep the fist inside ``reach`` metres of the opponent's trunk.

    A wall on the wrist rows, not a price. Run 67 and the 200 updates after it
    (metrics 4041-4240) held ``contact_frac`` at 0.285 with a slope of 1e-5 per
    update while ``pts_round`` climbed 14% on force alone (``impact_ns`` 3.32
    -> 3.54). The arithmetic that explains it is in this run's own telemetry:
    ``reach_m`` averages 0.358 m to the opponent's trunk centre, the minimum is
    0.063, and ``guard_fwd_m`` says the glove waits 0.272 m in front of our own
    chest. The fist therefore sweeps roughly 0.47 -> 0.06 m, a 32 cm round trip
    every 370 ms, and 5.24 contact-steps per point against the referee's floor
    of 5.0 says the *per-contact* conversion is already finished. What is left
    is duty cycle, and a 32 cm backswing is why it is 0.285 and not 0.88.

    Money cannot buy the missing behaviour, and the last three runs are the
    evidence: ``range`` reached weight 0.55 with a 0.20 outer sigma and moved
    the stance 1.6 cm before stalling, because inside the run standing further
    away *scores more* (detrended corr(pts, gap) = +0.47: gap 0.7285 -> 140.5
    pts/min, 0.7433 -> 157.1). That is a barrier between two basins, not a
    slope: at 0.72 m the arm is at full extension and cannot reload, so the
    only way to improve is to leave and come back, and the basin where staying
    is free does not start until roughly 0.60 m. A weight pays for the basin it
    is standing in; it cannot move a body across the gap.

    So the geometry goes where the crouch proved it can go -- into the
    reference. This is deliberately the same shape as ``CrouchReference``'s
    clamp: forbid one direction, leave everything else to the policy. The fist
    may come closer than ``reach``, may move laterally, may change height; it
    may not come back past the wall. That is the user's own reading of the
    winner -- "not back to the chest, only a little" -- written as a constraint
    instead of a wish.

    Anchor, and why it is the pelvis. The 225D contract is pelvis plus two
    wrists plus two ankles, so the opponent's ``torso_link`` is not in
    ``measured``. Its pelvis is, and a pelvis is on the same vertical as its
    trunk for anything short of a fall, so the wall is measured as the forward
    component of the wrist offset from the opponent's pelvis along the line
    between the two pelvises. Same construction as ``JabReference``, and for
    the same reason: the fighters swap sides between resets, so a world axis
    would point the wrong way half the time.

    Forward component only, not the norm. Clamping the radial distance would
    drag both gloves onto the centreline and quietly narrow the guard, which is
    a second change wearing the first one's coat.

    ``start`` and ``steps`` anneal the wall, because the first metre of this is
    not free: the policy has to discover that the backswing is gone while the
    legs learn to drive from a standing start. Annealing counts calls to
    ``apply`` -- one per control step -- rather than updates, so it does not
    depend on how the runner batches.

    What it cannot do is enforce the pose: the rows are what the *tracker* is
    asked for, and the action is a residual on top, so delivery is partial by
    construction (the crouch clamp delivered ~90% of its ask; a frozen
    lower-body tracker delivered 36%). Judge it on ``reach_m`` and
    ``contact_frac``, never on the flag.
    """

    # Metres from the opponent's pelvis. 0.90 is more than the guard already
    # sits at, i.e. a tether loose enough to be off; 0.10 is inside the glove
    # and would push it through the trunk.
    LIMITS = (0.10, 0.90)

    def __init__(
        self,
        reach,
        num_envs,
        device,
        *,
        role=0,
        start=None,
        steps=0,
        dt=0.02,
    ):
        if role not in (0, 1) or type(num_envs) is not int or num_envs < 1:
            raise ValueError("Invalid tether role or environment count")
        low, high = self.LIMITS
        if not low <= float(reach) <= high:
            raise ValueError(
                f"tether reach must lie in [{low}, {high}] m, got {reach}"
            )
        start = float(reach) if start is None else float(start)
        if not low <= start <= high:
            raise ValueError(
                f"tether start must lie in [{low}, {high}] m, got {start}"
            )
        if int(steps) < 0:
            raise ValueError("tether anneal steps cannot be negative")
        if not dt > 0.0:
            raise ValueError("tether cannot run without a control period")
        # A wall that tightens is the useful direction; starting tighter than
        # the target would loosen it, which no run has ever wanted.
        if start < float(reach):
            raise ValueError(
                f"tether start {start} is already past its target {reach}; "
                "annealing would loosen the wall"
            )
        self.role, self.num_envs, self.dt = role, num_envs, float(dt)
        self.target = float(reach)
        # Kept public because the startup line has to say where the wall
        # started: "tether on and the tracker refused it" and "the anneal
        # never ran" are otherwise the same reading.
        self.start = start
        self.reach = start
        self._step = 0
        self.steps = int(steps)
        self._from, self._to = start, float(reach)

    def reset(self, ids):
        """Stateless per episode: the wall is a property of the drill."""

    def _toward(self, measured):
        """Unit vector in the floor plane, pointing from us at the opponent."""
        rows, theirs = (
            slice(self.role, None, 2),
            slice(1 - self.role, None, 2),
        )
        delta = (
            measured["position"][theirs, 0, :2]
            - measured["position"][rows, 0, :2]
        )
        return delta / delta.norm(dim=-1, keepdim=True).clamp_min(1e-6)

    def _advance(self):
        """One control step of the anneal. Never past the target."""
        if self.steps <= 0:
            return
        self._step = min(self._step + 1, self.steps)
        fraction = self._step / self.steps
        self.reach = self._from + (self._to - self._from) * fraction

    @torch.no_grad()
    def apply(self, measured, position, quaternion, anchor, height):
        # Shared with the standing hold and the crouch, so the edit happens on
        # a copy -- the same rule as the other two overrides.
        position = position.clone()
        rows, theirs = (
            slice(self.role, None, 2),
            slice(1 - self.role, None, 2),
        )
        toward = self._toward(measured)
        trunk = measured["position"][theirs, 0, :2]
        # (worlds, 5 frames, 2 wrists) forward offsets from the opponent's
        # pelvis; negative means the glove is on our side of it, i.e. the
        # distance the wall is about.
        offset = position[rows][:, :, WRISTS, :2] - trunk[:, None, None, :]
        along = (offset * toward[:, None, None, :]).sum(-1)
        excess = F.relu(-self.reach - along)
        position[rows, :, WRISTS, :2] += (
            excess[..., None] * toward[:, None, None, :]
        )
        self._advance()
        return position, quaternion, anchor, height
