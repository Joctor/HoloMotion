"""Hold the opponent's neutral world targets until episode reset."""

import torch
from torch.nn import functional as F

from holoboxing.evaluation.runtime.model_contract import INPUT_LINK_NAMES
from holoboxing.training.tasks.combat.config.sandbag import JOINT_NAMES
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
# Slack for comparing sums of second-long floats. A three-leg punch is added
# up from ``--self-jab-*`` values and compared against a period that was typed
# by hand, so equality arrives as 0.30000000000000004 vs 0.30. One microsecond
# is far below the 20 ms control step and far above the noise.
_TIME_EPS = 1e-6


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
    # These are the sandbag's defaults, not its contract, and they are the
    # class attribute so that ``extend=None`` reads as "the sandbag's own
    # punch" rather than as a number typed twice. A role that has to throw a
    # 227 ms punch cannot use them: the recovery leg alone (0.34 s) is longer
    # than the whole winner's cycle, which is why role 0 passes its own.
    EXTEND = 0.18
    HOLD = 0.04
    RETRACT = 0.34
    # Dwell at zero, before the outbound leg. Zero for the sandbag: a punch
    # that pauses at its own guard is a threat with a gap in it. Not zero for
    # role 0, where zero is not the guard but the *cocked* pose and the dwell
    # is the re-arm -- the 60-100 ms in a 227 ms cycle during which 755 is
    # folded and loaded, which is what makes the fold a resting state instead
    # of a crossing point.
    LOAD = 0.0
    CYCLE = EXTEND + HOLD + RETRACT

    def __init__(
        self,
        num_envs,
        device,
        *,
        role=1,
        period,
        reach,
        extend=None,
        hold=None,
        retract=None,
        load=None,
        armed_at_rest=False,
        dt=0.02,
    ):
        if role not in (0, 1) or type(num_envs) is not int or num_envs < 1:
            raise ValueError("Invalid jab role or environment count")
        # Per-instance phase lengths. ``None`` keeps the class constant, so
        # every sandbag run keeps the contract its own test pins (0.18 /
        # 0.04 / 0.34). The override exists for role 0, where the same
        # primitive is not a perturbation but the technique itself: 755's
        # cycle is 0.227 s and a 0.56 s primitive cannot be asked for it.
        # The shapes stay qualitatively the same -- accelerate, touch,
        # recover -- but the recovery leg is what carries most of the time
        # in the sandbag's version (0.34 of 0.56), and that is the leg a
        # 227 ms punch has no room for.
        self.EXTEND = float(self.EXTEND if extend is None else extend)
        self.HOLD = float(self.HOLD if hold is None else hold)
        self.RETRACT = float(self.RETRACT if retract is None else retract)
        self.LOAD = float(self.LOAD if load is None else load)
        if min(self.EXTEND, self.HOLD, self.RETRACT) <= 0.0:
            raise ValueError(
                f"Jab phases must be positive, got {self.EXTEND}, "
                f"{self.HOLD}, {self.RETRACT}"
            )
        if self.LOAD < 0.0:
            raise ValueError(f"Jab load dwell cannot be negative, {self.LOAD}")
        self.CYCLE = self.LOAD + self.EXTEND + self.HOLD + self.RETRACT
        # A punch that exactly fills its slot is the intended case, not an
        # error: it is the cadence with no dwell at the guard. That case has
        # to be compared with slack, because 0.09 + 0.05 + 0.16 is
        # 0.30000000000000004 in binary -- an exact fit reads as an overflow
        # and the run dies on the one configuration the flag was built for.
        if period < self.CYCLE - _TIME_EPS:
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
        # Which end of the profile is the resting pose. ``False`` (the
        # sandbag): zero offset means the arm is where the neutral pose put
        # it and the punch is a forward excursion from there. ``True`` (role
        # 0): the neutral pose *is* the plate -- ``WorldStandingReference``
        # freezes whatever the body did at reset, and what it does is stand at
        # the plate with a locked arm -- so a positive-only offset makes the
        # locked arm the zero of every cycle. The policy then has no pose to
        # return to, and the only way to load the next punch is to move the
        # body. Signed the other way, zero is the cocked pose 0.17 m behind
        # the plate, the elbow angle follows from that length, and the punch
        # is a brief excursion forward instead of the home position.
        self.armed_at_rest = bool(armed_at_rest)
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
        """0 at the loaded pose, 1 at full extension, four smooth segments.

        ``LOAD`` is a dwell at zero in front of the outbound leg. It is 0.0
        for the sandbag, so its profile is the three legs it always was; for
        role 0 it is the re-arm, and it is the difference between an arm that
        passes through the guard and an arm that lives there.
        """
        v = (u - self.LOAD).clamp_min(0.0)
        out = torch.where(
            v <= self.EXTEND, self._smooth(v / self.EXTEND), torch.ones_like(v)
        )
        out = torch.where(
            v <= self.EXTEND + self.HOLD,
            out,
            1.0 - self._smooth((v - self.EXTEND - self.HOLD) / self.RETRACT),
        )
        return torch.where(
            v <= self.EXTEND + self.HOLD + self.RETRACT,
            out,
            torch.zeros_like(v),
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
        amount = self.reach * (profile - 1.0) if self.armed_at_rest else (
            self.reach * profile
        )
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



def _quat_mul(a, b):
    """Hamilton product of two ``(w, x, y, z)`` quaternions, broadcast.

    Written out rather than imported because the only other one in the tree
    lives in ``holomotion``'s Isaac-side utilities, and this module has to stay
    importable by the standalone trainer.
    """
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        -1,
    )


def _quat_conj(q):
    return torch.cat((q[..., :1], -q[..., 1:]), -1)


def _table_tensor(entry, device):
    """Turn a ``replay_table.load`` entry into a shaped float32 tensor.

    The loader is standard-library only -- it has to run on boxes with no
    scientific stack, which is why the table is read with ``struct`` -- so it
    cannot hand back an array. It returns ``(shape, flat values)`` instead, and
    the reshape belongs here.

    This is not cosmetic. ``torch.as_tensor((shape, flat))`` reads the *pair* as
    the outermost dimension and then complains about the inner one:
    ``expected sequence of length 3 at dim 1 (got 45000)`` -- it saw a 2-element
    sequence whose second element is 45 000 long. That failure landed at
    construction, i.e. after the whole environment had been built and before
    the first rollout, which reads exactly like a launch that never started.
    """
    if (
        isinstance(entry, tuple)
        and len(entry) == 2
        and isinstance(entry[0], tuple)
    ):
        shape, values = entry
        count = 1
        for extent in shape:
            count *= extent
        if count != len(values):
            raise ValueError(
                f"replay table shape {shape} needs {count} values, "
                f"got {len(values)}"
            )
        return torch.tensor(
            values, dtype=torch.float32, device=device
        ).reshape(shape)
    # Already an array-like (a test fixture, or a caller that pre-shaped it).
    return torch.as_tensor(entry, dtype=torch.float32, device=device)


class ReplayReference:
    """Play a recorded fighter's five link rows as the opponent's reference.

    The thing this replaces is not a posture, it is the absence of motion.
    ``WorldStandingReference`` locks one frame at reset and rewrites it every
    step, so the sandbag's torso is a constant in the world; ``CrouchReference``
    moves that constant down and ``JabReference`` moves one wrist. Between them
    they cover "lower" and "one hand twitches", and neither is what the winner
    does. Measured off 755's own replay (``.probe/bake755.py``):

        pelvis over sole   0.582 - 0.764 m, mean 0.655, bobbing at 2.3 Hz
                           with a 4.9 Hz component -- 4.9 Hz is the 200 ms
                           scoring cooldown, so the body pulses at the punch
                           rate, not beside it. Measured against the *lower*
                           ankle: against the left one alone the floor reads
                           0.479, which is the left foot in the air mid-step,
                           not a deeper squat
        both wrists        1.1 - 1.3 m/s mean, continuously, for all 60 s

    Against that, our sandbag sits at 0.696 m and its wrists move at 0.00 m/s.
    The policy has been learning the cheapest way to keep a glove on a target
    that never moves, which is to shorten the arm (stroke 0.298 -> 0.254, elbow
    0.029 -> 0.016) and stand up straight (pitch 29.7 -> 27.4). Both are real
    optima and both are free only because the target is furniture.

    So the replay is not a better statue, it is the same fighter that beat us,
    played back kinematically. Everything hand-built was already in the data.

    Three failure modes this is shaped around, each of which cost a round
    somewhere else in this file:

    * **The pull saturates, the wall does not.** ``CrouchReference`` offset mode
      asked "go 12 cm below where you are" every step and delivered 8.4 cm,
      because a command re-issued relative to the live body is a bid the body
      answers 70% of and then gets asked again. Here the root is *set* from a
      base captured at reset -- ``base_anchor + drop(t)`` -- never accumulated,
      so the delivered height is the recorded height and cannot drift.

    * **The root has to fall with the pelvis.** This is the bug that made the
      first crouch report "the pelvis barely moves": the network is fed
      ``target = ref_pos - anchor``, so a pelvis row below its own root is a
      command for a body with longer legs than the skeleton has, and the tracker
      answers with a compromise. ``anchor`` and ``height`` are written here on
      every step, not once, which is also what makes the bob possible at all.

    * **Translation is not motion.** The earlier ``ClosingReference`` translated
      the opponent's rows toward us and flattened the sandbag in four updates
      (pelvis 0.758 -> 0.10, tilt 5 -> 74 deg), because translating ``position``
      while ``anchor`` stays put asks a standing tracker to slide its root 1.48 m
      at 0.6 m/s: it does not step, it leans, and then it falls. The recorded
      fighter walks 0.6 m/s too, so the same trap is waiting. The way out is not
      to filter the travel out afterwards but to express each frame against its
      own pelvis before it ever becomes a row: the body is then rigid around a
      root that only ever moves vertically, which is a squat-and-bob, and the
      walk becomes invisible by construction rather than by subtraction. The
      sandbag fights on a treadmill, which is what a stationary reference has to
      be; letting it travel is a separate experiment and needs a stepping
      reference, not this one.

    ``lift`` is the one hand-set number here, and its default of 0 needs no
    defence: the sandbag starts at its own 0.766 m stand, descends 755's
    10.9 cm, and lands at 0.657 m mean -- 755's own mean is 0.6569, so zero is
    "same absolute height" to the millimetre. Positive lift raises the body,
    asking for a shallower squat than the recording, which is a different
    question ("same technique, less depth") and one the frozen tracker can
    actually deliver. Neither reading is a correction of an error, so neither
    is hardcoded; the flag is how the run says which question it asked.

    ``speed`` exists because delivery is the open question, not fidelity: the
    frozen tracker delivered 36% of a crouch ask and refuses fast wrist rows in
    the ``JabReference``, so a 1.0x replay may arrive as a slow one. Half speed
    is the honest fallback -- it keeps the shape and halves the wrist speed --
    and ``replay_drop`` / ``replay_speed`` in the log are what
    tell "the flag did not arrive" from "the tracker refused it".
    """

    SPEED_RANGE = (0.25, 1.0)
    LIFT_RANGE = (-0.10, 0.20)

    def __init__(
        self,
        table,
        num_envs,
        device,
        *,
        role=1,
        dt=0.02,
        speed=1.0,
        lift=0.0,
    ):
        if role not in (0, 1) or type(num_envs) is not int or num_envs < 1:
            raise ValueError("Invalid replay role or environment count")
        low, high = self.SPEED_RANGE
        if not low <= float(speed) <= high:
            raise ValueError(
                f"replay speed must lie in [{low}, {high}], got {speed}"
            )
        if not dt > 0.0:
            raise ValueError("replay needs the control period it advances by")
        self.position = _table_tensor(table["position"], device)
        self.quaternion = _table_tensor(table["quaternion"], device)
        if self.position.dim() != 3 or self.position.shape[1:] != (
            len(INPUT_LINK_NAMES),
            3,
        ):
            raise ValueError(
                "replay positions must be (frames, "
                f"{len(INPUT_LINK_NAMES)}, 3), got "
                f"{tuple(self.position.shape)}"
            )
        if self.quaternion.shape != (
            self.position.shape[0],
            len(INPUT_LINK_NAMES),
            4,
        ):
            raise ValueError(
                "replay quaternions must be (frames, "
                f"{len(INPUT_LINK_NAMES)}, 4), got "
                f"{tuple(self.quaternion.shape)}"
            )
        self.frames = int(self.position.shape[0])
        if self.frames < 2:
            raise ValueError("a replay needs at least two frames")
        for name, tensor in (
            ("position", self.position),
            ("quaternion", self.quaternion),
        ):
            if not torch.isfinite(tensor).all():
                raise ValueError(f"replay {name} contains a non-finite value")
        norm = self.quaternion.norm(dim=-1)
        if not torch.allclose(norm, torch.ones_like(norm), atol=1e-3):
            raise ValueError("replay quaternions are not unit length")
        self.fps = float(table["fps"])
        if not self.fps > 0.0:
            raise ValueError(f"replay fps must be positive, got {self.fps}")
        self.role, self.num_envs, self.speed = role, num_envs, float(speed)
        # How far the pelvis sits above the *lower* foot on every frame, and
        # how far that is below the recording's own opening stance.
        #
        # Over the sole, not in world z, because the two differ by the feet and
        # only one of them is a squat. 755 steps through the round and lifts a
        # foot while doing it: its world pelvis height falls 20.3 cm at the
        # deepest, while its pelvis over the supporting foot falls 25.6 cm --
        # 5 cm of the world reading is the foot coming up. The sandbag's feet
        # stay planted, so a world-z drop would ask it to squat less than 755
        # did on the frames where 755 was mid-step, and the reference would
        # lose the bottom of the dip that the clinch is built on. The constant
        # sole thickness cancels in the difference, which is why this needs no
        # knowledge of the FK's sole offset.
        sole = self.position[:, ANKLES, 2].min(dim=1).values
        self.stand = float(self.position[0, PELVIS, 2] - sole[0])
        self.descent = (self.position[:, PELVIS, 2] - sole) - self.stand
        # Vertical offset applied to the whole descent. Zero plays the
        # recording verbatim: the sandbag starts at its own stand (0.766 m in
        # world z) and drops by 755's 10.9 cm, landing at 0.657 m mean. The
        # table's own mean pelvis height is 0.6569, so zero *is* "same absolute
        # height", to the millimetre -- an earlier version of this comment
        # claimed it landed at 0.587 and needed +0.068 to get back, which
        # subtracted the sandbag's over-sole stand (0.696) from a world-z
        # number. Positive lift raises the body, i.e. asks for a shallower
        # squat than the recording.
        #
        # Measured, not reasoned. At +0.068 the command was 0.043 and the body
        # delivered 0.041 -- it followed, because the ask was small. At 0 the
        # command is 0.109 and the same body delivers 0.056, stalling at
        # 0.705-0.710: the frozen lower controller saturates near 0.70 m and
        # hands back about half of anything deeper. Both readings are
        # defensible (same technique, or same target), which is why it is a
        # flag and not a default; 0 is the one that reproduces 755.
        self.lift = float(lift)
        low, high = self.LIFT_RANGE
        if not low <= self.lift <= high:
            raise ValueError(
                f"replay lift must lie in [{low}, {high}] m, got {self.lift}"
            )
        # Replay frames per control step. 50 fps against a 20 ms step is 1.0,
        # and the general form is kept so a 30 fps recording plays at the rate
        # it was recorded instead of 0.6x -- a silent slowdown that would look
        # exactly like a tracker refusing the rows.
        self.advance = self.speed * float(dt) * self.fps
        self.clock = torch.zeros(num_envs, device=device)
        self.pending = torch.ones(num_envs, dtype=torch.bool, device=device)
        # The sandbag's own root, captured once. Everything the replay emits is
        # an offset from here, so a body shoved by contact does not drag the
        # reference with it -- the same "never recenter" rule the standing hold
        # follows.
        self.base_anchor = torch.zeros(num_envs, 3, device=device)
        self.base_height = torch.zeros(num_envs, 1, device=device)
        # One frozen orientation per *link*, not per body. The standing hold
        # froze five distinct ones -- a pelvis, two wrists, two ankles -- and
        # the replay's delta is a per-link delta, so composing each link's own
        # delta onto its own base is what makes frame 0 reproduce the frozen
        # pose exactly. A single body quaternion would snap all five links to
        # the pelvis's orientation on the first step.
        self.base_quat = torch.zeros(
            num_envs, len(INPUT_LINK_NAMES), 4, device=device
        )
        self.base_quat[:, :, 0] = 1.0
        # Published for the log: how far below its own standing root the replay
        # is asking the pelvis to be, in metres. Signed like the crouch depth
        # (positive = lower), and it is a *command*, not a measurement.
        self.last_drop = torch.zeros(num_envs, device=device)

    def reset(self, ids):
        """Fresh phase per episode, so the worlds do not bob in unison.

        The standing hold gave every world the same locked pose, so a shared
        clock was harmless. Here it would put all 2048 sandbags at the same
        point of the same 60 s recording, which the advantage function can
        memorise as a periodic signal instead of answering it as a threat.
        """
        self.clock[ids] = torch.rand(
            len(ids), device=self.clock.device
        ) * self.frames
        self.pending[ids] = True

    @torch.no_grad()
    def apply(self, measured, position, quaternion, anchor, height):
        ids = self.pending.nonzero().flatten()
        if len(ids):
            rows = 2 * ids + self.role
            self.base_anchor[ids] = anchor[rows]
            self.base_height[ids] = height[rows]
            # The pose the standing hold just froze for this role -- frame 0 of
            # the horizon, all five links, so the replay's first frame is a
            # small deviation from it rather than a jump between two stances.
            # Only the rotation is used as an absolute: positions are folded
            # per frame (see below), which is what keeps the root the only
            # thing that moves.
            self.base_quat[ids] = quaternion[rows, 0]
            self.pending[ids] = False
        rows = slice(self.role, None, 2)
        # Wrapped here, not on ``self.clock``: the clock has to keep growing so
        # the five-frame horizon and the loop boundary stay consistent, and a
        # wrapped clock would also make the phase quantise to zero after one
        # lap. ``base`` is the only value that indexes the table directly, so it
        # is the only one that has to be reduced.
        base = torch.floor(self.clock).long() % self.frames
        frames = torch.arange(5, device=self.clock.device)
        index = (
            base[:, None] + (frames * self.advance).round().long()[None, :]
        ) % self.frames
        pose = self.position[index]
        # Split the fold in two axes, because the two want different things.
        #
        # In the floor plane the body is expressed against *its own* pelvis on
        # each frame, so the root is the only thing that could carry travel and
        # it never does: the sandbag bobs and sways in place. Folding against
        # one fixed point instead would leave 755's 0.6 m/s walk inside the
        # 100 ms horizon as a 6 cm sawtooth on the pelvis row, and a reference
        # that slides forward and snaps back every control step is the
        # ``ClosingReference`` failure in miniature -- the tracker answers by
        # leaning, not by stepping.
        #
        # In z it is expressed against the pelvis of the frame being tracked
        # now, so the horizon is the recording's own 100 ms of descent instead
        # of one height repeated five times. Repeating it would ask the tracker
        # to *hold* each height for 80 ms, which is a staircase rather than a
        # bob -- the same mistake ``JabReference`` documents about copying one
        # extension into all five frames.
        #
        # Folding everything against each link's own frame-0 position -- the
        # obvious reading of "relative to the start" -- is the one that is
        # wrong: every link is zero away from itself, so all five collapse onto
        # the root on the first frame.
        offset = torch.cat(
            (
                pose[..., :2] - pose[:, :, PELVIS:PELVIS + 1, :2],
                pose[..., 2:] - self.position[base][:, PELVIS, 2][
                    :, None, None, None
                ],
            ),
            dim=-1,
        )
        # How far below the recording's own opening stance the pelvis is now.
        # Measured over the sole (see ``self.descent`` in ``__init__``) and
        # against the table's frame 0, not against the sandbag's live height,
        # so it is a property of the recording: the same number every step,
        # never re-issued relative to a body that partly complied. That
        # distinction is the whole difference between the crouch that delivered
        # 8.4 cm of a 12 cm ask and this one.
        drop = self.descent[base]
        anchor[rows] = self.base_anchor + torch.stack(
            (
                torch.zeros_like(drop),
                torch.zeros_like(drop),
                drop + self.lift,
            ),
            dim=-1,
        )
        height[rows] = self.base_height + (drop + self.lift)[:, None]
        # ``anchor[rows]`` is (worlds, 3) and the rows are (worlds, horizon,
        # links, 3), so the anchor needs *two* axes inserted to broadcast along
        # the horizon and the link: one is not enough, and the failure is
        # ``size of tensor a (2048) must match the size of tensor b (5) at
        # non-singleton dimension 1`` -- worlds against links.
        position[rows] = anchor[rows][:, None, None, :] + offset
        # Orientation as a delta from the recording's own first frame, composed
        # onto the pose the hold froze. Position and rotation have to move
        # together: a wrist row moved without its rotation is two commands on
        # one joint, and the tracker resolves that by refusing both.
        #
        # ``base_quat`` is (worlds, links, 4) and gets one axis inserted, so it
        # broadcasts against ``relative`` (worlds, horizon, links, 4) along the
        # horizon. Composing the *same* quaternion onto all five links would
        # be the body-quaternion mistake again, one axis over.
        relative = _quat_mul(
            _quat_conj(self.quaternion[base])[:, None],
            self.quaternion[index],
        )
        quaternion[rows] = F.normalize(
            _quat_mul(self.base_quat[:, None], relative), dim=-1
        )
        self.last_drop = -(drop + self.lift)
        self.clock = self.clock + self.advance
        return position, quaternion, anchor, height


class JointReplay:
    """Play 755's 29 joint angles straight into the PD targets.

    ``ReplayReference`` speaks the reference contract -- five link poses -- and
    leaves the joint angles to the frozen lower controller. That controller
    answers a 10.9 cm crouch with 5.6 cm, because five points do not say how
    the knee should bend and the tracker never learned a squat that deep. The
    recording *has* the answer: ``joint_pos`` is 3000 rows of 29 absolute
    angles, baked into the same table under ``"joint"``.

    This class is the short circuit. It writes those angles into
    ``physics.targets`` after the controller has run, so the legs go where 755's
    legs went instead of where the tracker guessed. Nothing about the reference
    contract is involved: no fold, no anchor, no quaternion composition, no
    ``lift``. One row in, one row out.

    Two things it deliberately does *not* do.

    * **It does not move the root.** Joint angles decide how long the leg is
      (hip-to-ankle distance), not where the hip sits. Bending the knee while
      the pelvis stays put lifts the foot off the ground -- 16.8 cm at the
      deepest frame, 10.9 cm on average. Whether gravity then pulls the pelvis
      down is a physics question, not a command: the PD loop may hold the body
      up instead. That is why ``pelvis_h`` is logged next to this and why the
      first run is read as "did the body follow the legs", not assumed.

    * **It does not write ``qpos``.** Setting the root directly would be a
      teleport every 20 ms: velocities become discontinuities and the contact
      solver sees impulses that never happened. If the body does not sink on
      its own, the fix is a root offset written like ``ReplayReference``'s
      anchor, not a qpos poke.

    The angles are absolute and in the trainer's own joint order, both settled
    at bake time -- see ``.probe/bake755.py``. A table baked before the joint
    array existed raises here by name rather than silently playing five links
    through a class that promised joints.
    """

    SPEED_RANGE = (0.25, 1.0)

    def __init__(self, table, num_envs, device, *, dt=0.02, speed=1.0):
        if type(num_envs) is not int or num_envs < 1:
            raise ValueError("Invalid replay environment count")
        low, high = self.SPEED_RANGE
        if not low <= float(speed) <= high:
            raise ValueError(
                f"joint replay speed must lie in [{low}, {high}], got {speed}"
            )
        if "joint" not in table:
            raise ValueError(
                "replay table has no 'joint' array; re-bake it with "
                ".probe/bake755.py (the five-link table predates it)"
            )
        self.joint = _table_tensor(table["joint"], device)
        if self.joint.dim() != 2 or self.joint.shape[1] != len(JOINT_NAMES):
            raise ValueError(
                f"joint replay must be (frames, {len(JOINT_NAMES)}), got "
                f"{tuple(self.joint.shape)}"
            )
        if not torch.isfinite(self.joint).all():
            raise ValueError("joint replay contains a non-finite angle")
        self.frames = int(self.joint.shape[0])
        if self.frames < 2:
            raise ValueError("a replay needs at least two frames")
        self.fps = float(table["fps"])
        if not self.fps > 0.0:
            raise ValueError(f"replay fps must be positive, got {self.fps}")
        self.num_envs, self.speed = num_envs, float(speed)
        self.advance = self.speed * float(dt) * self.fps
        # Random phase per episode for the same reason ``ReplayReference``
        # draws one: 2048 worlds marching through the same 60 s recording in
        # lockstep is a periodic signal the advantage function can memorise,
        # not a threat it has to answer.
        self.clock = torch.zeros(num_envs, device=device)
        self.last_frame = torch.zeros(
            num_envs, dtype=torch.long, device=device
        )

    def reset(self, ids):
        self.clock[ids] = torch.rand(
            len(ids), device=self.clock.device
        ) * self.frames

    @torch.no_grad()
    def targets(self):
        """The 29 PD targets for this control step, then advance the clock."""
        base = torch.floor(self.clock).long() % self.frames
        self.clock = self.clock + self.advance
        self.last_frame = base
        return self.joint[base]

