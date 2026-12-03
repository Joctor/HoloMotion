"""Sandbag task on competition physics; policy and reward algorithms are shared."""

import logging
import re
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import torch
import warp as wp

from holoboxing.data.robot import robot_file
from holoboxing.evaluation.runtime.fall_rules import (
    FALL_BODY_NAMES,
    FALL_HEIGHT_M,
)
from holoboxing.evaluation.runtime.hand_hit_rules import scoring_config
from holoboxing.training.envs.control import (
    CommonLower,
    FrozenHoloMotionV2Controller,
)
from holoboxing.training.envs.mujoco_physics import CompetitionPhysics
from holoboxing.training.envs.mujoco_rewards import terms
from holoboxing.training.envs.nonfinite import (
    clear_invalid_rows,
    nonfinite_rows,
)
from holoboxing.training.envs.onnx_lower import OnnxLower
from holoboxing.training.rsl_rl.algorithms.ppo import require_finite
from holoboxing.training.rsl_rl.modules.amp import amp_frame
from holoboxing.training.standing_reference import (
    CrouchReference,
    JabReference,
)
from holoboxing.training.tasks.combat.config.sandbag import (
    AGENTS,
    BODY_NAMES,
    JOINT_NAMES,
    POINTS,
    ROLES,
)
from holoboxing.training.tasks.combat.mdp.geometry import (
    matrix,
    quat_apply_wxyz,
    raw_self,
    reframe_c,
    rotate,
)
from holoboxing.training.tasks.combat.mdp.observations import (
    ActorObservationNoise,
)
from holoboxing.training.tasks.combat.mdp.rewards import (
    ankle_spare,
    elbow_flexion,
    fist_torso_gap,
    guard_forward,
    hand_reach,
    press_level,
    pelvis_gap,
    punch_speed,
    reset_punch_state,
    torso_gap,
)
from holoboxing.training.tasks.combat.mdp.scoring import RuleScorer
from holomotion.src.motion_tracking.link_observation import quat_multiply_wxyz

NOMINAL = [
    -0.312,
    -0.312,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0.669,
    0.669,
    0.2,
    0.2,
    -0.363,
    -0.363,
    0.2,
    -0.2,
    0,
    0,
    0,
    0,
    0.6,
    0.6,
    0,
    0,
    0,
    0,
    0,
    0,
]
# Posture telemetry indices. Until now the metrics file carried no joint
# angle at all, so "the fighter stands more upright than the reference
# players" could only be argued from video. These are read once because
# ``body_pos_w``/``joint_pos`` follow BODY_NAMES/JOINT_NAMES order (see the
# soft-limit construction in __init__, which indexes the same way).
POSTURE_PELVIS = BODY_NAMES.index("pelvis")
POSTURE_TORSO = BODY_NAMES.index("torso_link")
POSTURE_HIP = (
    JOINT_NAMES.index("left_hip_pitch_joint"),
    JOINT_NAMES.index("right_hip_pitch_joint"),
)
POSTURE_KNEE = (
    JOINT_NAMES.index("left_knee_joint"),
    JOINT_NAMES.index("right_knee_joint"),
)
POSTURE_WAIST_PITCH = JOINT_NAMES.index("waist_pitch_joint")
# Per-hand swing telemetry. A mean elbow angle cannot distinguish an arm held
# at 20 deg from one sweeping 20 <-> 84 deg, and that difference is the whole
# technique being copied: the replay's winner swings the elbow 0.54-0.68 rad
# and the shoulder 0.96 rad inside a 227 ms cycle. These track a decaying
# max/min envelope so one column answers "how far does it move", not "where
# does it sit".
POSTURE_ELBOW = (
    JOINT_NAMES.index("left_elbow_joint"),
    JOINT_NAMES.index("right_elbow_joint"),
)
POSTURE_SHOULDER_PITCH = (
    JOINT_NAMES.index("left_shoulder_pitch_joint"),
    JOINT_NAMES.index("right_shoulder_pitch_joint"),
)
# 0.999 per control step at 50 Hz is a 20 s memory: long enough to span many
# 227 ms cycles, short enough that a posture change still shows up inside a
# single 100-step evaluation window.
SWING_DECAY = 0.999
# Neutral stance is hip_pitch -0.312 rad / knee 0.669 rad (see NOMINAL), so a
# learned ``hip_pitch`` rising toward 0 with ``knee`` falling toward 0 is the
# fighter standing up relative to the pose it started from.
NOMINAL_HIP_PITCH = NOMINAL[POSTURE_HIP[0]]
NOMINAL_KNEE = NOMINAL[POSTURE_KNEE[0]]

# Steps below the fall line before climbing back out counts as a recovery.
# 10 steps is 0.2 s: a single-step dip and bounce is the body wobbling over the
# boundary, not a fall, and paying for it would fund the wobble. The official
# window is 3 s (150 steps), so anything in between is time the referee is
# still counting and the table was previously paying nothing for.
RECOVERY_MIN_STEPS = 10

# Steps beyond ``gap_wall`` before the round is ended, 50 = 1.0 s at the 50 Hz
# control rate. A single step over the wall is a lunge or a shove; a second is
# a position. Ten steps would let the policy spend a fifth of every round at
# the old straight-arm station and still call it a round at 0.58 m.
GAP_WALL_STEPS = 50

CRITIC_BODIES = [
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
]

logger = logging.getLogger(__name__)


def action_scale(device):
    frequency = 10 * 2 * 3.1415926535
    result = []
    for n in JOINT_NAMES:
        inertia, effort = 0.003609725, 25.0
        if "hip_roll" in n or "knee" in n:
            inertia, effort = 0.025101925, 139.0
        elif "hip" in n or n == "waist_yaw_joint":
            inertia, effort = 0.010177520, 88.0
        elif "ankle" in n or n in ("waist_pitch_joint", "waist_roll_joint"):
            inertia, effort = 2 * 0.003609725, 50.0
        elif "wrist_pitch" in n or "wrist_yaw" in n:
            inertia, effort = 0.00425, 5.0
        result.append(0.25 * effort / (inertia * frequency**2))
    return torch.tensor(result, device=device)


class Scene(dict):
    pass


class Robot:
    body_names, joint_names = BODY_NAMES, JOINT_NAMES

    def __init__(self):
        self.data = SimpleNamespace()

    def find_joints(self, names, preserve_order=False):
        return self._find(names, JOINT_NAMES, preserve_order)

    def find_bodies(self, names, preserve_order=False):
        return self._find(names, BODY_NAMES, preserve_order)

    @staticmethod
    def _find(patterns, names, ordered):
        patterns = [patterns] if isinstance(patterns, str) else patterns
        ids = [
            i
            for pattern in patterns
            for i, name in enumerate(names)
            if re.fullmatch(pattern, name)
        ]
        ids = list(dict.fromkeys(ids)) if ordered else sorted(set(ids))
        return ids, [names[i] for i in ids]


class MujocoSandbagEnv:
    actor_dim, action_dim = 1097, 225

    def __init__(
        self,
        assets,
        paths,
        worlds,
        device,
        directory,
        seed=42,
        *,
        standing_reference=None,
        opponent_crouch=0.0,
        opponent_crouch_back=0.0,
        opponent_crouch_mode="offset",
        opponent_crouch_base=0.71,
        opponent_jab_period=0.0,
        opponent_jab_reach=0.26,
        opponent_replay=None,
        opponent_joint_replay=None,
        self_jab_period=0.0,
        self_jab_reach=0.17,
        self_jab_extend=0.05,
        self_jab_hold=0.10,
        self_jab_retract=0.09,
        self_jab_load=0.06,
        spawn_gap=0.0,
        gap_wall=0.0,
        gap_wall_start=None,
        gap_wall_step=0.0,
        self_crouch=0.0,
        self_crouch_back=0.0,
        self_crouch_base=0.71,
        push_scale=1.0,
        push_ramp=0,
        push_floor=0.5,
        balance_exponent=4.0,
        shaping_scale=1.0,
        match_bonus=0.0,
        match_scale=8.0,
    ):
        self.device, self.num_envs = torch.device(device), worlds
        self.standing_reference = standing_reference
        # Posture distortion applied to the opponent's reference only. Same
        # convention as every other probe knob: a constructor argument, not a
        # ``TrainConfig`` field, so old checkpoints keep resuming. See
        # ``CrouchReference`` for why the offset goes on the pelvis rather
        # than on the root.
        #
        # ``mode`` and ``back`` exist because the offset saturates and folds.
        # The offset is a *pull* -- "go this far below where you are" -- so
        # the delivered drop grows slower than the ask (0.12 -> 0.0845 is 70%,
        # 0.40 -> 0.223 is 56%) and the shortfall is spent on knees sliding
        # forward under pinned ankles, i.e. a fold. Two knobs fix the two
        # halves separately: ``back`` sits the hips behind the feet so the
        # knees can fold under an upright torso, and ``mode="clamp"`` turns
        # the depth into a ceiling measured from the floor, which is honest
        # where the pull is not. Defaults keep every archived opponent exactly
        # as it was -- offset, no sit-back -- so a run is only different when
        # it says so on the command line.
        self.opponent_crouch = CrouchReference(
            opponent_crouch,
            worlds,
            device,
            role=1,
            mode=opponent_crouch_mode,
            back=opponent_crouch_back,
            base=opponent_crouch_base,
        )
        # The same distortion applied to *our* reference, in the one mode that
        # cannot be answered: the pelvis row of the action is a residual
        # around the live pelvis, so an offset competes with the policy's own
        # stance budget, while a clamp is a ceiling on its reference. This is
        # the difference between teaching it about a crouching opponent and
        # teaching it to be one -- the opponent was injected with the weight's
        # own standing skill and could not fight from the squat (0.40 m asked
        # landed 0.223 m with 30% of its scoring rate), so the posture has to
        # be trained, not transplanted.
        self.self_crouch = CrouchReference(
            self_crouch,
            worlds,
            device,
            role=0,
            mode="clamp",
            back=self_crouch_back,
            base=self_crouch_base,
        )
        # A held posture is not a threat: every point the sandbag has scored
        # against us so far was one we walked into. This is the cheapest way
        # to put travel on its arm without touching the crouch or the reward,
        # so a run with it answers one question -- what happens when the
        # target moves toward us. Off by default (period 0) and only built
        # when asked, so every archived opponent keeps exactly the reference
        # it was trained against.
        self.opponent_jab = (
            JabReference(
                worlds,
                device,
                role=1,
                period=opponent_jab_period,
                reach=opponent_jab_reach,
            )
            if opponent_jab_period > 0.0
            else None
        )
        # A recorded fighter instead of a held pose. Not a fourth distortion of
        # the same statue: ``opponent_crouch`` moves the torso down and
        # ``opponent_jab`` moves one wrist, and measured, neither moved us (the
        # deep crouch left our pelvis at 0.691 with pitch +15.3, i.e. we leaned
        # instead of squatting, and the jab produced no change in any of the 127
        # columns). What the replay adds is the one thing the sandbag has never
        # had -- a body that moves -- because the cheapest way to keep a glove
        # on a target is only available while the target is furniture.
        #
        # Last in the chain by construction: it owns all five of the opponent's
        # rows, so anything placed after it would be overwritten. The command
        # line refuses the combinations instead of letting one silently win.
        self.opponent_replay = opponent_replay
        # The short circuit around the five-link contract: 755's own 29 joint
        # angles written into the opponent's PD targets, bypassing the frozen
        # tracker entirely. It exists because five points say where the pelvis
        # and wrists are and nothing about the knee, and the tracker answered a
        # 10.9 cm crouch with 5.6 cm. It is not a ``reference_overrides`` entry
        # -- those edit the five-link reference the tracker reads, this replaces
        # the tracker's output -- so it is kept out of that tuple and applied
        # after ``lower.autonomous`` instead.
        self.opponent_joint_replay = opponent_joint_replay
        if opponent_replay is not None and opponent_joint_replay is not None:
            raise ValueError(
                "opponent_replay and opponent_joint_replay write the same body; "
                "pick one"
            )
        # The same primitive on our own wrist rows, which is a different
        # experiment from the sandbag's: there the jab is a perturbation the
        # policy has to answer, here it is the technique the policy has to
        # learn, and the thing it replaces is a body that re-cocks the arm all
        # the way back to the shoulder (measured stroke 0.20 m, cycle 0.59-
        # 0.79 s, elbow locked at 0.00). 755 is 0.227 s with the guard held
        # folded, and 4301-4470 showed the reward cannot buy that: six
        # repricings, ceiling still 202 points, elbow 0.010 -> 0.007. A price
        # is a bid the policy may decline; a reference row is a target it has
        # to track. The reach is the arm's own shortening between the two
        # angles the winner uses -- sqrt(0.28^2 + 0.47^2 + 2*0.28*0.47*cos t)
        # is 0.739 m at 20 deg and 0.575 m at 83 deg -- so 0.17 m of travel
        # is what the elbow, and only the elbow, can produce.
        #
        # ``armed_at_rest=True`` puts that 0.17 m *behind* the pose the
        # standing reference froze, not in front of it. Run 4241 had the
        # positive-only version and lost the fold it inherited (0.268 ->
        # 0.043 in 25 updates) while the station drifted 0.648 -> 0.778: with
        # zero offset meaning "locked arm at the plate", the cycle had no
        # cocked pose to return to, so every punch was a body reset.
        self.self_jab = (
            JabReference(
                worlds,
                device,
                role=0,
                period=self_jab_period,
                reach=self_jab_reach,
                extend=self_jab_extend,
                hold=self_jab_hold,
                retract=self_jab_retract,
                load=self_jab_load,
                armed_at_rest=True,
            )
            if self_jab_period > 0.0
            else None
        )
        # Start the round at the distance the round is actually fought at.
        # Off by default (0.0) so every archived run keeps the 2.0 m spawn it
        # was trained from.
        #
        # This is a *placement*, not a motion: the two fighters are written
        # 0.58 m apart in ``_reset`` and nothing moves afterwards. The first
        # attempt put it in the reference instead -- a ``ClosingReference``
        # (since deleted) that translated the opponent's five rows toward us
        # every step -- and it flattened the sandbag in four updates
        # (``opponent_pelvis_h`` 0.758 -> 0.10, ``tilt`` 5 deg -> 74 deg). The
        # mechanism: the network is
        # fed ``target = ref_pos - anchor``, so translating ``position`` while
        # ``anchor`` stays put asks a *standing* tracker to slide its root
        # 1.48 m at 0.6 m/s. It does not step, it leans, and then it falls.
        #
        # A reset shift has neither problem. ``WorldStandingReference`` decodes
        # its pose from the live pelvis at reset and takes ``anchor`` from the
        # same live root, so both move with the body and the observation the
        # opponent controller sees is *identical* to the one at 2.0 m: it
        # stands exactly as well, just closer. Nothing in the reward changes
        # either -- the distance is not bought, it is given.
        #
        # Why this is the only lever left for ``contact_frac``: the metric is
        # time with a hand on the plate, and ``press`` is a product
        # (``level * load``) that is zero until contact exists, so no weight
        # can pay for the time spent approaching. Only geometry can. At 0.746 m
        # our arm is straight (``reach`` 0.44, elbow +16 deg) and a straight
        # arm has no return stroke, which caps the duty cycle at 0.31; 755
        # holds a 0.18 m slack elbow at 0.575 m and re-fires every 215 ms.
        self.spawn_gap = float(spawn_gap)
        if self.spawn_gap:
            if not 0.30 <= self.spawn_gap <= 1.90:
                raise ValueError(
                    "spawn gap must lie in [0.30, 1.90] m: 0.30 is the fall "
                    "line and 1.90 is inside the 2.0 m spawn, which would "
                    "make the flag a no-op that reads as a mistake"
                )
            # Filled on the first reset, when ``self.physics`` exists: the
            # torso/root offset is a property of the model, measured once.
            self.spawn_correction = None
        # Where the pair stands when the round starts, per role, in the same
        # units as ``ego/gap_m``. Only the placement writes it; the two drift
        # columns are read against it.
        self.spawn_xy = torch.zeros((worlds, 2, 2), device=device)
        # A placement is not a boundary. Run 4241-4244 put the pair at 0.58 m
        # and the gap was back at 0.77 m inside four updates, with every
        # geometry column (``reach`` 0.35, ``press_level`` 0.98, ``fist_gap``
        # 0.037) identical to the run that never had a spawn at all -- i.e.
        # the round slid back to the straight-arm station and the placement
        # bought one episode's worth of it.
        #
        # ``gap_wall`` is the boundary: stay beyond this distance for a whole
        # second and the round is over. A *boundary*, not a price -- the same
        # class of object as the fall line, so it cannot be outbid by
        # ``range`` or by any weight. 0 disables it, which is what every
        # archived run has.
        #
        # It tightens on its own, because a wall is a cliff and the policy is
        # not standing where the wall is. Run 4241-4264 (24 updates, spawn
        # 0.58): the gap left 0.58 at 0.4 m/s inside the first update (round
        # mean 0.678), settled at 0.750 by update 18, and paid for the 3 cm it
        # gave back with ``ankle_spare`` 0.279 -> 0.118 -- i.e. it is within
        # 1.6 deg of the ankle stop and the lean budget is spent. A wall at
        # 0.70 against a 0.750 equilibrium would therefore end *every* episode
        # about a second in, which prices the whole round at zero and leaves
        # "stand still" as the only surviving action. Starting the wall 3 cm
        # outside the current station and moving it 1 cm per update keeps it a
        # nudge: the policy is always one stance adjustment away from
        # compliant, and every episode still begins at ``spawn_gap``, so the
        # band it must learn to fight in is the band it wakes up in.
        self.gap_wall_target = float(gap_wall)
        self.gap_wall_start = (
            self.gap_wall_target
            if gap_wall_start is None
            else float(gap_wall_start)
        )
        self.gap_wall_step = float(gap_wall_step)
        self.gap_wall = self.gap_wall_start
        # Set on the first ``anneal_gap_wall`` call: the schedule is measured
        # from this process's first update, never from an absolute iteration.
        self.gap_wall_clock = None
        if self.gap_wall:
            if not 0.55 <= self.gap_wall_target <= 1.30:
                raise ValueError(
                    "gap wall must lie in [0.55, 1.30] m or be 0: below 0.55 "
                    "the wall fires at the winner's own station and above "
                    "1.30 it never fires"
                )
            if not self.gap_wall_target <= self.gap_wall_start <= 1.30:
                raise ValueError(
                    "gap wall start must lie between the target and 1.30 m: "
                    "starting inside the target would tighten on the first "
                    "update and starting past 1.30 means the wall never fires "
                    "until the schedule has already spent itself"
                )
            if self.gap_wall_step < 0.0:
                raise ValueError(
                    "gap wall step is metres per update and cannot be "
                    "negative: the wall only ever tightens"
                )
            if self.spawn_gap and self.gap_wall_target <= self.spawn_gap:
                raise ValueError(
                    "gap wall must be wider than the spawn gap, otherwise "
                    "every round ends on its first step"
                )
        self.gap_over = torch.zeros(worlds, dtype=torch.long, device=device)
        self.reference_overrides = tuple(
            item
            for item in (
                standing_reference,
                self.self_crouch,
                self.opponent_crouch,
                # Last, and it has to be: the standing hold rewrites every
                # opponent row on every step, so a jab placed above it would
                # be erased before the controller ever saw it. The crouch and
                # the jab do not overlap (pelvis row vs wrist rows), which is
                # why their order does not matter -- only that both come after
                # the hold.
                self.opponent_jab,
                # Ours, and it has to be after the hold for the same reason,
                # even though the hold only rewrites the opponent's rows: the
                # order is the only thing keeping "which writer owns the wrist
                # row" answerable from this one tuple. It writes role 0's
                # wrists and the crouch writes role 0's pelvis, so the two do
                # not overlap and their relative order does not matter.
                self.self_jab,
                # Last, and it owns every one of the opponent's rows: a replay
                # placed anywhere else would be partly overwritten by whatever
                # follows it. The command line refuses a crouch or a jab
                # alongside it for the same reason -- one writer per row is the
                # only thing that keeps whose command won answerable.
                self.opponent_replay,
            )
            if item is not None
        )
        # Shape of the fall-margin band, not a price: see
        # ``balance_margin_reward``. 2.0 is the historical square.
        self.balance_exponent = float(balance_exponent)
        # Objective-shape knobs, same convention as ``std_max``: passed as
        # constructor arguments rather than added to ``TrainConfig``, so the
        # key set of every checkpoint saved before them still resumes.
        # ``shaping_scale`` multiplies the 17 dense terms only, and
        # ``match_bonus`` adds a terminal payoff for the sign of the round
        # (see ``match_bonus_reward``). Both are 1 / 0 by default, i.e. the
        # table is byte-identical to the historical one.
        self.shaping_scale = float(shaping_scale)
        if not 0.0 < self.shaping_scale <= 1.0:
            raise ValueError("shaping_scale must lie in (0, 1]")
        self.match_bonus = float(match_bonus)
        if self.match_bonus < 0.0:
            raise ValueError("match_bonus must be nonnegative")
        self.match_scale = float(match_scale)
        if not self.match_scale > 0.0:
            raise ValueError("match_scale must be positive")
        # Set on every step to 1.0 where the round ended (timeout or a fall),
        # so the terminal term reads the round's own score once and once only.
        self.round_over = torch.zeros(worlds, device=device)
        self.physics = CompetitionPhysics(assets, worlds, device)
        self.scene = Scene({a: Robot() for a in AGENTS})
        self.scene.env_origins = torch.zeros((worlds, 3), device=device)
        self.scene.sensors = {}
        self.nominal = torch.tensor(NOMINAL, device=device)
        self.step_dt = 0.02
        self.max_episode_length = int(
            np.ceil(scoring_config()["round_duration_s"] / self.step_dt)
        )
        # Use the evaluator's CPU frame timestamps even on CUDA. Reciprocal
        # multiplication can otherwise move a strict KO boundary by one frame.
        self.frame_times = torch.tensor(
            [frame / 50 for frame in range(self.max_episode_length + 1)],
            dtype=torch.float64,
            device=device,
        )
        # Keep the runner's initial episode-length randomization unchanged.
        self.env = self
        self._sim_step_counter = self.common_step_counter = 0
        self.episode_length_buf = torch.zeros(
            worlds, dtype=torch.long, device=device
        )
        self.fall_started = torch.full(
            (worlds, 2), -1, dtype=torch.long, device=device
        )
        # One-shot "crossed the 0.30 m fall line" event and the KO outcome of the
        # step, both consumed by the reward terms before any reset happens.
        self.fall_entered = torch.zeros(
            (worlds, 2), dtype=torch.bool, device=device
        )
        # The other half of the same event: crossed back *up* through the line
        # after having been below it. See RECOVERY_MIN_STEPS for why it needs a
        # minimum dwell time rather than firing on any upward crossing.
        self.recovered = torch.zeros(
            (worlds, 2), dtype=torch.bool, device=device
        )
        self.ko_signal = torch.zeros((worlds, 2), device=device)
        # ``ko_signal`` is a signed per-step event: +1 when the opponent goes
        # down, -1 when we do. That is the right shape for a reward term and
        # the wrong shape for a statistic -- summing it cancels the two kinds
        # of knockout against each other, so a policy that knocks its opponent
        # out as often as it falls reads as "no knockouts" and the rate cannot
        # be recovered afterwards. These counters keep the two apart for the
        # whole process: row is the fighter, [*, 0] is how often it was
        # knocked out, [*, 1] how often it did the knocking. Per-role rather
        # than one total because the interesting asymmetry (we fall, they do
        # not) is exactly what a shared counter would hide.
        #
        # ``round_watch`` is the denominator: rounds ended, whatever the
        # reason. Kept here rather than reconstructed from ``done_fraction``
        # because a rate needs the count, not the mean, and a mean times
        # worlds times steps silently includes the steps where nothing
        # ended.
        self.ko_watch = torch.zeros((2, 2), dtype=torch.float64)
        self.round_watch = 0.0
        # Precursor rings: the last ``lead_steps`` samples of torso tilt, chest
        # gap, pelvis height, impulse and capture point for both fighters. A
        # knockout fires three seconds *after* the mistake
        # (``ko_confirmation_s``), so the posture on the KO step describes the
        # floor rather than the cause.
        #
        # The ring is 3 s long but the extrema are still read over the last
        # 0.5 s (``lead_fast``), so the columns that already exist keep the
        # meaning they had when this was a 25-step ring. The extra length is
        # there to answer the one question a 0.5 s window cannot: whether the
        # capture point was already out seconds before the body went, or
        # whether the whole excursion started from a normal stance. A fall is
        # over in half a second -- measured, pelvis 0.71 -> 0.26 in 25 steps --
        # so reading the window the fall happens in says nothing about what
        # preceded it.
        self.lead_steps = 150
        self.lead_fast = 25
        self.lead_tilt = torch.zeros((2, worlds, self.lead_steps), device=device)
        self.lead_gap = torch.zeros_like(self.lead_tilt)
        self.lead_pelvis = torch.zeros_like(self.lead_tilt)
        # Impulse *taken* and *dealt* over the same window. A fall 0.4 s after
        # a hit, a fall 0.4 s after throwing, and a fall with neither need
        # three different fixes -- brace, retract, or rebalance -- and the
        # average impulse of the round cannot tell them apart because hits are
        # sparse. The two sides are separate columns because the punch that
        # costs a fighter its balance is usually its own.
        self.lead_hit = torch.zeros_like(self.lead_tilt)
        self.lead_dealt = torch.zeros_like(self.lead_tilt)
        # Capture-point offset over the same window. Sampled as a ring rather
        # than read at the crossing, because by then the body is horizontal,
        # the pendulum height has collapsed and the offset has stopped meaning
        # anything: the question is whether the capture point was already
        # outside support before the body went. Read at the crossing it would
        # answer a different question -- how far the corpse landed from the
        # feet.
        self.lead_dcm = torch.zeros_like(self.lead_tilt)
        # Height difference between the two ankles over the same window. A
        # boxer that lifts the rear foot to step is standing on one ankle, and
        # half the base width disappears at exactly the moment the body is
        # already leaning towards that side. Nothing else in the log can see
        # this: the ankle spacing is measured at every step and reported as an
        # average, so a single-support instant reads as a slightly narrower
        # stance rather than as the base it actually had.
        self.lead_lift = torch.zeros_like(self.lead_tilt)
        # [role, 0..2] running sums of the window extrema over entries,
        # [role, 3] number of entries they were averaged over, [role, 4..8]
        # pitch at the crossing, capture-point peak, impulse taken, impulse
        # dealt, and the capture point at five lags before the crossing
        # (0.25/0.5/0.75/1.0/2.0 s), [role, 13..14] the higher foot, over the
        # window and at the crossing, [role, 15] the *signed* forward offset of
        # the CoM at the crossing. Everything else in this window that says
        # "forward" is an absolute value, so the ring could not tell a body
        # falling towards the opponent from one falling away from it -- and the
        # only signed number in the whole log was the trunk angle, which
        # rotates the opposite way in a sit-down. Sums rather than means so a
        # resume restarts the average instead of freezing it.
        self.lead_watch = torch.zeros(
            (2, 16), dtype=torch.float64, device=device
        )
        self.actor_noise = ActorObservationNoise(device, seed)
        self.generator = torch.Generator(device=device).manual_seed(seed)
        com_offsets = self.uniform((worlds, 2, 3), -1.0, 1.0) * torch.tensor(
            [0.025, 0.05, 0.05], device=device
        )
        self.physics.randomize_torso_com(com_offsets)
        self.previous_p = self.previous_q = self.history = None
        self.action_managers, self.controllers = {}, {}
        self.reward_terms, self.metrics = {}, {}
        # Decaying envelopes for the swing columns, one per hand. Two tensors
        # per hand and joint group: (high, low) in the metric's own units.
        # Split by hand because the two arms are not symmetric in this
        # technique: the replay's winner throws from both, and a single
        # average reads 0.30 when one arm is a full piston and the other is
        # locked -- the exact failure the column exists to catch. They are
        # seeded from the first measured pose in ``_reset`` so a resumed run
        # does not inherit the previous episode's swing.
        self.swing = {
            agent: {
                f"{joint}_{side}": (
                    torch.zeros(worlds, device=device),
                    torch.zeros(worlds, device=device),
                )
                for joint in ("elbow", "shoulder")
                for side in ("l", "r")
            }
            for agent in AGENTS
        }
        session = OnnxLower(paths["lower_onnx"], worlds, device, directory)
        names = session.metadata["joint_names"].split(",")
        order = [names.index(n) for n in JOINT_NAMES]
        gains = [
            torch.tensor(
                [float(v) for v in session.metadata[k].split(",")],
                device=device,
            )[order]
            for k in ("joint_stiffness", "joint_damping")
        ]
        self.physics.set_gains(*gains)
        scale = action_scale(device)
        for role, agent in enumerate(AGENTS):
            with robot_file(
                assets.resources.scene, ("red", "blue")[role]
            ) as xml:
                self.controllers[agent] = FrozenHoloMotionV2Controller(
                    config_path=paths["lower_config"],
                    lower_session=session,
                    robot_file_path=xml,
                    batch_size=worlds,
                    scene_joint_names=JOINT_NAMES,
                    device=device,
                )
            term = SimpleNamespace(
                _offset=self.nominal.expand(worlds, -1).clone()
                + self.uniform((worlds, 29), -0.01, 0.01),
                _scale=scale,
            )
            manager = SimpleNamespace(
                action=torch.zeros((worlds, 29), device=device),
                prev_action=torch.zeros((worlds, 29), device=device),
            )
            manager.get_term = lambda name, term=term: term
            self.action_managers[agent] = manager
            limits = np.asarray(
                [
                    self.physics.host.joint(("p1_", "p2_")[role] + n).range
                    for n in JOINT_NAMES
                ]
            )
            midpoint, half = (
                limits.mean(-1),
                (limits[:, 1] - limits[:, 0]) * 0.5 * 0.9,
            )
            self.scene[agent].data.soft_joint_pos_limits = torch.tensor(
                np.stack((midpoint - half, midpoint + half), -1),
                device=device,
                dtype=torch.float32,
            ).expand(worlds, -1, -1)
            for suffix in ("", "_torso"):
                self.scene.sensors[f"contact_sensor_{agent}{suffix}"] = (
                    SimpleNamespace(
                        body_names=BODY_NAMES, data=SimpleNamespace()
                    )
                )
        self.lower = CommonLower(self, self.controllers, AGENTS)
        # Shove amplitude, as a fraction of the fixed recipe below. It is a
        # dial rather than a curriculum on purpose: the fall rate is measured
        # per shove (``fallen_fraction`` against 2048/2 shoves per second), so
        # running the same weights at 0.0 / 0.5 / 1.0 separates "the policy
        # cannot balance" from "the shoves are too big for anybody", and the
        # latter is not something the actor can fix by learning. 0 disables
        # the impulse entirely, which is the clean readout a match wants.
        self.push_scale = float(push_scale)
        if not 0.0 <= self.push_scale <= 3.0:
            raise ValueError(
                f"push scale must lie in [0, 3], got {self.push_scale}"
            )
        # A constant shove is a fixed exam, and a fighter that has never
        # balanced under a small one cannot pass it: the immediate question
        # when a run falls twice a round is whether the impulse is simply past
        # what anybody can absorb, and a constant answers that only by being
        # re-run at a second value. A ramp answers it inside one run -- the
        # same weights are measured against a shove that grows until it
        # breaks, so the breaking amplitude is a number instead of a guess.
        # ``push_ramp`` 0 keeps the old behaviour exactly.
        self.push_ramp = int(push_ramp)
        if self.push_ramp < 0:
            raise ValueError(f"push ramp must be >= 0, got {self.push_ramp}")
        self.push_floor = float(push_floor)
        if not 0.0 <= self.push_floor <= 1.0:
            raise ValueError(
                f"push floor must lie in [0, 1], got {self.push_floor}"
            )
        # Set on the first step that reads it, so a resumed run ramps from
        # where it was resumed rather than from update zero.
        self.push_ramp_start = None
        self.next_push = self.uniform((worlds, 2), 1.0, 3.0)
        # Steps since the last shove actually applied, per fighter, and the
        # outcome counts that turn it into a verdict. A shove is a velocity
        # impulse, so a fall it causes lands inside the ~0.5 s the centre of
        # mass needs to travel the 0.22 m to the edge of support; shoves
        # arrive every 1-3 s, so a fall with no causal link still lands in
        # that window 25% of the time. The window and the baseline are the
        # same number, which is what makes the ratio readable from one run
        # instead of an A/B -- and it is the only way to tell "the shove put
        # it over" from "it put itself over while punching", because both
        # show up as the same ``fall_entered`` event.
        self.push_age = torch.full(
            (worlds, 2), 10**6, dtype=torch.long, device=device
        )
        # [role, 0] falls, [role, 1] falls within 25 steps of a shove,
        # [role, 2] within 50, [role, 3] climbs back out. float64 because these
        # are counts over a whole run and int64 overflow is not worth thinking
        # about.
        self.fall_watch = torch.zeros((2, 4), dtype=torch.float64)
        # Reward weights that anneal read this; the runner keeps it in step
        # with its own update counter so a resumed run continues the schedule.
        self.shaping_iteration = 0
        self.scorer = RuleScorer(self)

    def uniform(self, shape, lo, hi):
        return (
            torch.rand(shape, device=self.device, generator=self.generator)
            * (hi - lo)
            + lo
        )

    def get_opponent_id(self, agent):
        return AGENTS[1 - AGENTS.index(agent)]

    def get_opponent(self, agent):
        return self.scene[self.get_opponent_id(agent)]

    def _state(self):
        state = self.physics.state()
        for role, agent in enumerate(AGENTS):
            data = self.scene[agent].data
            p, q = state["position"][:, role], state["quaternion"][:, role]
            v, omega = state["velocity"][:, role], state["angular"][:, role]
            ipos = wp.to_torch(self.physics.model.body_ipos)
            if ipos.ndim == 2:
                ipos = ipos[None]
            local_com = ipos[:, self.physics.body_ids[role]]
            com_velocity = v + torch.cross(
                omega, rotate(matrix(q), local_com), dim=-1
            )
            data.body_pos_w, data.body_quat_w = p, q
            data.body_lin_vel_w, data.body_ang_vel_w = com_velocity, omega
            data.body_vel_w = torch.cat((com_velocity, omega), -1)
            data.root_pos_w, data.root_quat_w = p[:, 0], q[:, 0]
            data.root_lin_vel_w = com_velocity[:, 0]
            # subtree_com of the pelvis is the whole-robot centre of mass.
            data.root_com_w = state["center_of_mass"][:, role, 0]
            data.root_ang_vel_b = rotate(
                matrix(q[:, 0]).transpose(-1, -2), omega[:, 0]
            )
            data.joint_pos, data.joint_vel = (
                state["joint_position"][:, role],
                state["joint_velocity"][:, role],
            )
            data.joint_acc = state["joint_acceleration"][:, role]
            data.default_joint_pos_nominal = self.nominal
            data.default_joint_pos = (
                self.action_managers[agent].get_term("joint_pos")._offset
            )
            sensor = self.scene.sensors[f"contact_sensor_{agent}"].data
            sensor.net_forces_w_history = self.physics.net_history[:, :, role]
            sensor.net_forces_w = sensor.net_forces_w_history[:, 0]
            torso = self.scene.sensors[f"contact_sensor_{agent}_torso"].data
            torso.force_matrix_w_history = self.physics.paired_history[
                :, :, role, None
            ]
            torso.force_matrix_w = torso.force_matrix_w_history[:, 0]
        return state

    def _critic(self, agent, worlds=None):
        data = self.scene[agent].data
        count = self.num_envs if worlds is None else len(worlds)
        worlds = slice(None) if worlds is None else worlds
        body_pos, body_quat = data.body_pos_w[worlds], data.body_quat_w[worlds]
        ids = [BODY_NAMES.index(n) for n in CRITIC_BODIES]
        torso = BODY_NAMES.index("torso_link")
        inverse = matrix(body_quat[:, torso]).transpose(-1, -2)
        pos = rotate(
            inverse[:, None],
            body_pos[:, ids] - body_pos[:, torso, None],
        )
        orientation = inverse[:, None] @ matrix(body_quat[:, ids])
        root_inv = matrix(data.root_quat_w[worlds]).transpose(-1, -2)
        fists = [BODY_NAMES.index(n) for n in POINTS[1:3]]
        target = rotate(
            root_inv[:, None],
            body_pos[:, fists]
            - self.get_opponent(agent).data.body_pos_w[worlds, torso, None],
        ).flatten(1)
        return torch.cat(
            (
                pos.flatten(1),
                orientation[..., :2].flatten(1),
                rotate(root_inv, data.root_lin_vel_w[worlds]),
                data.root_ang_vel_b[worlds]
                + self.uniform((count, 3), -0.2, 0.2),
                data.joint_pos[worlds]
                - data.default_joint_pos[worlds]
                + self.uniform((count, 29), -0.01, 0.01),
                data.joint_vel[worlds] + self.uniform((count, 29), -0.5, 0.5),
                self.action_managers[agent].action[worlds],
                target + self.uniform((count, 6), -0.2, 0.2),
            ),
            -1,
        )

    def _read(self, reset, previous=None):
        """Read a frame, or refresh only reset worlds in an already-read frame."""
        measured_before = self.measured if previous is not None else None
        state = self._state()
        ids = [BODY_NAMES.index(n) for n in POINTS]
        p = state["position"][:, :, ids].flatten(0, 1)
        q = state["quaternion"][:, :, ids].flatten(0, 1)
        v = state["velocity"][:, :, ids].flatten(0, 1)
        omega = torch.stack(
            [self.scene[a].data.root_ang_vel_b for a in AGENTS], 1
        ).flatten(0, 1)
        mask = reset.repeat_interleave(2)
        pp = (
            p
            if self.previous_p is None
            else torch.where(mask[:, None, None], p, self.previous_p)
        )
        pq = (
            q
            if self.previous_q is None
            else torch.where(mask[:, None, None], q, self.previous_q)
        )
        raw = raw_self(p, q, v, omega, pp, pq)
        repeated = raw[:, None].expand(-1, 10, -1)
        self.history = (
            repeated.clone()
            if self.history is None
            else torch.where(
                mask[:, None, None],
                repeated,
                self.history
                if previous is not None
                else torch.cat((self.history[:, 1:], raw[:, None]), 1),
            )
        )
        self.measured = reframe_c(
            self.history,
            p,
            q,
            p.reshape(self.num_envs, 2, 5, 3).flip(1).flatten(0, 1),
        )
        actors = []
        torso, fists = BODY_NAMES.index("torso_link"), ids[1:3]
        for agent in AGENTS:
            data, other = self.scene[agent].data, self.get_opponent(agent).data
            inv = matrix(data.root_quat_w).transpose(-1, -2)
            actors.append(
                torch.cat(
                    (
                        data.root_ang_vel_b,
                        data.joint_pos - data.default_joint_pos,
                        data.joint_vel,
                        self.action_managers[agent].action,
                        rotate(
                            inv[:, None],
                            data.body_pos_w - data.root_pos_w[:, None],
                        ).flatten(1),
                        rotate(
                            inv[:, None],
                            data.body_pos_w[:, fists]
                            - other.body_pos_w[:, torso, None],
                        ).flatten(1),
                        rotate(
                            inv[:, None],
                            other.body_pos_w[:, fists]
                            - data.body_pos_w[:, torso, None],
                        ).flatten(1),
                    ),
                    -1,
                )
            )
        self.measured.update(
            actor=torch.stack(actors, 1).flatten(0, 1),
            position=p,
            quaternion=q,
            link_velocity_w=v,
            omega_b=omega,
        )
        if measured_before is not None:
            # A local reset must not replace healthy lower-controller inputs.
            for name, value in self.measured.items():
                measured_before[name][mask] = value[mask]
            self.measured = measured_before
            p, q = self.measured["position"], self.measured["quaternion"]
        noisy = self.actor_noise.observe(
            self.measured,
            self.common_step_counter,
            reset,
            refresh=previous is not None,
        )
        packed = torch.cat(
            (
                noisy["history"],
                noisy["task"][:, -15:],
                torch.zeros((2 * self.num_envs, 2), device=self.device),
            ),
            -1,
        )
        self.previous_p, self.previous_q = p.clone(), q.clone()
        if previous is not None:
            worlds = reset.nonzero().flatten()
            for i, agent in enumerate(AGENTS):
                previous[agent]["task_policy"][worlds] = packed[i::2][worlds]
                previous[agent]["critic"][worlds] = self._critic(agent, worlds)
            return previous
        return {
            a: {"task_policy": packed[i::2].clone(), "critic": self._critic(a)}
            for i, a in enumerate(AGENTS)
        }

    @torch.no_grad()
    def _place_opponent(self, ids, qpos):
        """Put the opponent where the round is actually fought, once.

        The metric this exists for is ``ego/gap_m``, the horizontal distance
        between the two ``torso_link`` origins, so the placement has to be
        expressed in the same units. ``_reset`` writes root qpos, and on this
        robot ``torso_link`` sits 4 mm behind the pelvis root (measured through
        the waist chain in the URDF), i.e. 8 mm across the pair. That constant
        is read off the initial state once -- both fighters start from the same
        joint vector, so it is exact at the spawn -- instead of paying a full
        forward pass over every world on every reset just to measure 8 mm.

        The line is taken from the live roots rather than from the x axis, so
        the placement survives the reset yaw noise. It is applied *after* that
        noise (see ``_reset``): 5 cm per fighter is a 10 cm spread, which is
        wider than the 0.4-0.6 m band the winner fights in, so a placement
        made before the noise would not be a placement at all.

        Signed, not clamped at zero: noise can leave the pair closer than the
        target and pushing back out is the same placement. Unlike the reference
        walk this replaces, it cannot overshoot or oscillate -- it happens once,
        between two control steps, and nothing moves afterwards.
        """
        if self.spawn_correction is None:
            host = self.physics.host
            torso = self.physics.initial.xpos[
                [host.body("p1_torso_link").id, host.body("p2_torso_link").id],
                :2,
            ]
            roots = self.physics.root_qi
            root = np.stack(
                [self.physics.initial.qpos[qi : qi + 2] for qi in roots]
            )
            self.spawn_correction = float(
                np.linalg.norm(torso[0] - torso[1])
                - np.linalg.norm(root[0] - root[1])
            )
        mine_at, theirs_at = self.physics.root_qi
        mine = qpos[ids, mine_at : mine_at + 2]
        qi = theirs_at
        theirs = qpos[ids, qi : qi + 2]
        delta = theirs - mine
        gap = delta.norm(dim=-1).clamp_min(1e-6)
        step = gap + self.spawn_correction - self.spawn_gap
        qpos[ids, qi : qi + 2] = theirs - delta / gap[:, None] * step[:, None]
        # Remember both stations, not just the target. ``gap_m`` alone cannot
        # say *who* moved: a pair that separates because we backed off and a
        # pair that separates because the bench was shoved out both read the
        # same. These two columns do -- and that difference decides whether
        # the fix is ``gap_wall`` (we retreat) or a bench that can step back
        # in (it was pushed).
        self.spawn_xy[ids, 0] = qpos[ids, mine_at : mine_at + 2]
        self.spawn_xy[ids, 1] = qpos[ids, qi : qi + 2]

    def anneal_gap_wall(self, iteration):
        """Tighten the wall by ``gap_wall_step`` per update, down to the target.

        Called by the runner once per update. In the environment rather than in
        the runner because the wall and its schedule are one object: a reader
        who finds ``gap_wall`` must be able to find the rule that moves it in
        the same file, and a schedule written in the loop that also owns the
        pool and the evaluator would be four floors away from the thing it
        changes.

        The clock starts at the first call, not at ``iteration == 0``. Every
        run of this project is a resume (`--resume model_4264`), so an absolute
        iteration would put ``start - step * 4264`` deep below the target on
        the very first update and the schedule would be over before the run
        began -- a constant wall at the destination, which is the cliff this
        whole design exists to avoid.
        """
        if not self.gap_wall_step:
            return self.gap_wall
        if self.gap_wall_clock is None:
            self.gap_wall_clock = int(iteration)
        elapsed = max(0, int(iteration) - self.gap_wall_clock)
        self.gap_wall = max(
            self.gap_wall_target,
            self.gap_wall_start - self.gap_wall_step * elapsed,
        )
        return self.gap_wall

    def _reset(self, ids):
        self.physics.reset(ids)
        for override in self.reference_overrides:
            override.reset(ids)
        if self.opponent_joint_replay is not None:
            self.opponent_joint_replay.reset(ids)
        qpos = wp.to_torch(self.physics.data.qpos)
        extent = torch.tensor(
            [0.05, 0.05, 0.01, 0.1, 0.1, 0.2], device=self.device
        )
        for role, agent in enumerate(AGENTS):
            qi = self.physics.root_qi[role]
            noise = self.uniform((len(ids), 6), -1.0, 1.0) * extent
            qpos[ids, qi : qi + 3] += noise[:, :3]
            r, p, y = (noise[:, 3:] * 0.5).unbind(-1)
            cr, cp, cy, sr, sp, sy = (
                r.cos(),
                p.cos(),
                y.cos(),
                r.sin(),
                p.sin(),
                y.sin(),
            )
            delta = torch.stack(
                (
                    cr * cp * cy + sr * sp * sy,
                    sr * cp * cy - cr * sp * sy,
                    cr * sp * cy + sr * cp * sy,
                    cr * cp * sy - sr * sp * cy,
                ),
                -1,
            )
            qpos[ids, qi + 3 : qi + 7] = quat_multiply_wxyz(
                delta, qpos[ids, qi + 3 : qi + 7]
            )
            joints = qpos[ids[:, None], self.physics.qi[role]] + self.uniform(
                (len(ids), 29), -0.1, 0.1
            )
            limits = self.scene[agent].data.soft_joint_pos_limits[ids]
            qpos[ids[:, None], self.physics.qi[role]] = joints.clamp(
                limits[..., 0], limits[..., 1]
            )
            elbow = qpos[
                ids[:, None], self.physics.qi[role][list(POSTURE_ELBOW)]
            ]
            shoulder = qpos[
                ids[:, None],
                self.physics.qi[role][list(POSTURE_SHOULDER_PITCH)],
            ]
            # One envelope per hand. ``POSTURE_ELBOW`` is ordered left, right,
            # so column 0 is the left elbow and column 1 the right; both sides
            # are seeded with the same normalisation ``elbow_flexion`` uses
            # (0.35 rad straight -> 1.45 rad folded), so the envelopes seeded
            # here and the values fed in ``step`` are on one scale.
            for side, column in (("l", 0), ("r", 1)):
                bent = self.swing[agent][f"elbow_{side}"]
                bent[0][ids] = ((elbow[:, column] - 0.35) / 1.10).clamp(
                    0.0, 1.0
                )
                bent[1][ids] = bent[0][ids]
                lift = self.swing[agent][f"shoulder_{side}"]
                lift[0][ids] = shoulder[:, column]
                lift[1][ids] = shoulder[:, column]
            self.action_managers[agent].action[ids] = 0
            self.action_managers[agent].prev_action[ids] = 0
            self.controllers[agent].reset(ids)
        if self.spawn_gap:
            self._place_opponent(ids, qpos)
        self.gap_over[ids] = 0
        reset_punch_state(self, ids)
        self.scorer.reset(ids)
        self.episode_length_buf[ids] = 0
        self.fall_started[ids] = -1
        self.fall_entered[ids] = False
        self.recovered[ids] = False
        self.ko_signal[ids] = 0
        self.next_push[ids] = self.uniform((len(ids), 2), 1.0, 3.0)
        # A fresh episode has no shove behind it, and must not be counted as
        # one -- otherwise every opening fall would be booked as shove-caused.
        self.push_age[ids] = 10**6

    def reset(self):
        self.common_step_counter = 0
        self.previous_p = self.previous_q = self.history = None
        self.actor_noise.reset_history()
        self._reset(torch.arange(self.num_envs, device=self.device))
        return self._read(
            torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        )

    def _amp(self, agent):
        data = self.scene[agent].data
        return amp_frame(
            data.root_ang_vel_b,
            data.joint_pos,
            data.joint_vel,
            self.nominal,
            torch.zeros_like(self.nominal),
        ).clone()

    def _update_falls(self):
        # The official referee reads solver xpos, not the refreshed policy FK.
        body_ids = self.physics.body_ids[
            :, [BODY_NAMES.index(name) for name in FALL_BODY_NAMES]
        ]
        heights = wp.to_torch(self.physics.data.xpos)[:, body_ids, 2]
        low = (
            heights.double() < self.physics.floor_height + FALL_HEIGHT_M
        ).any(-1)
        step = self.episode_length_buf[:, None]
        # A fighter that was upright last step and is below the line now just
        # entered the danger zone; the confirmed KO comes three seconds later.
        self.fall_entered.copy_(low & (self.fall_started < 0))
        # The mirror image, read off the *previous* ``fall_started``: already
        # below the line, above it now, and below it long enough to have been
        # a fall. This is the only event in the table that pays for the three
        # seconds between hitting the floor and the KO, and it is why a policy
        # that merely avoids the floor and one that can get up are no longer
        # priced the same.
        was_low = self.fall_started >= 0
        below_for = step - self.fall_started.clamp_min(0)
        self.recovered.copy_(
            was_low & ~low & (below_for >= RECOVERY_MIN_STEPS)
        )
        self.fall_started = torch.where(
            low,
            torch.where(self.fall_started < 0, step, self.fall_started),
            -1,
        )
        fallen = low & (
            (
                self.frame_times[step]
                - self.frame_times[self.fall_started.clamp_min(0)]
            )
            >= scoring_config()["ko_confirmation_s"]
        )
        # A fall enters the danger zone once, so ``fall_entered`` is an event
        # and the histogram below is over events, not over steps. The 25/50
        # step windows are 0.5 s and 1.0 s: the first is how long a 0.5 m/s
        # impulse needs to walk the centre of mass to the edge of support, the
        # second is the same plus a recovery attempt.
        entering = self.fall_entered
        if bool(entering.any()):
            for role in range(2):
                hit = entering[:, role]
                self.fall_watch[role, 0] += float(hit.sum())
                self.fall_watch[role, 1] += float(
                    (hit & (self.push_age[:, role] <= 25)).sum()
                )
                self.fall_watch[role, 2] += float(
                    (hit & (self.push_age[:, role] <= 50)).sum()
                )
                self.fall_watch[role, 3] += float(
                    self.recovered[:, role].sum()
                )
        return low, fallen

    def _record_lead_window(self):
        """What the three seconds before a fall looked like, as means.

        The KO counters say how often a round ends on the floor; they cannot
        say why, and the candidates need opposite fixes. A high ``lead_tilt``
        is a fighter leaning into its own punch -- fix the retreat or the
        action rate. A small ``lead_gap`` is being worked at chest range -- fix
        contact. A low ``lead_pelvis`` is a body that squatted itself under the
        line rather than toppling -- fix the stance. And the two impulse
        columns separate a fall caused by an incoming hit from one caused by
        the fighter's own punch, which the round average cannot do because
        hits are sparse. The window ends at the crossing (``fall_entered``),
        not at the KO, because the KO is three seconds late by construction.

        Each ring is refilled with the current sample when a world starts an
        episode, so a fall in its first half second averages its own stance
        rather than zeros or the previous round's posture.
        """
        try:
            tilt = torch.stack([self.metrics[a]["tilt_deg"] for a in AGENTS])
            gap = torch.stack([self.metrics[a]["gap"] for a in AGENTS])
            pelvis = torch.stack([self.metrics[a]["pelvis_h"] for a in AGENTS])
            pitch = torch.stack([self.metrics[a]["pitch_deg"] for a in AGENTS])
            com_fwd = torch.stack(
                [self.metrics[a]["com_fwd_signed"] for a in AGENTS]
            )
            dcm = torch.stack([self.metrics[a]["dcm"] for a in AGENTS])
            lift = torch.stack([self.metrics[a]["lift"] for a in AGENTS])
            dealt = torch.stack([self.metrics[a]["impulse"] for a in AGENTS])
            # What each fighter *took*: role 0 reads the other row's impulse.
            taken = torch.stack(
                [
                    self.metrics[AGENTS[1]]["impulse"],
                    self.metrics[AGENTS[0]]["impulse"],
                ]
            )
        except KeyError:
            # A sandbag round has no second row; the rings are a diagnostic,
            # never a prerequisite, so a missing row just skips the sample.
            return
        fresh = (self.episode_length_buf <= 1)[None, :, None]
        for ring, value in (
            (self.lead_tilt, tilt),
            (self.lead_gap, gap),
            (self.lead_pelvis, pelvis),
            (self.lead_hit, taken),
            (self.lead_dealt, dealt),
            (self.lead_dcm, dcm),
            (self.lead_lift, lift),
        ):
            ring.copy_(torch.roll(ring, 1, dims=-1))
            ring[:, :, 0] = value
            ring.copy_(torch.where(fresh, value[..., None], ring))
        entered = self.fall_entered
        if not bool(entered.any()):
            return
        hit = entered.t().to(torch.float64)
        fast = slice(0, self.lead_fast)
        self.lead_watch[:, 0] += (
            self.lead_tilt[..., fast].max(-1).values * hit
        ).sum(1)
        self.lead_watch[:, 1] += (
            self.lead_gap[..., fast].min(-1).values * hit
        ).sum(1)
        self.lead_watch[:, 2] += (
            self.lead_pelvis[..., fast].min(-1).values * hit
        ).sum(1)
        self.lead_watch[:, 3] += hit.sum(1)
        self.lead_watch[:, 4] += (pitch * hit).sum(1)
        self.lead_watch[:, 5] += (
            self.lead_dcm[..., fast].max(-1).values * hit
        ).sum(1)
        self.lead_watch[:, 6] += (
            self.lead_hit[..., fast].max(-1).values * hit
        ).sum(1)
        self.lead_watch[:, 7] += (
            self.lead_dealt[..., fast].max(-1).values * hit
        ).sum(1)
        # The capture point at five lags before the crossing, same sample as
        # everything above. One lag cannot distinguish a step (the whole
        # excursion inside half a second, which no dense term inside the
        # 0.37 s credit horizon can price) from a ramp (seconds of drift, which
        # a dead zone can). Signed by nothing here: the offset is a distance.
        for column, lag in ((8, 12), (9, 25), (10, 37), (11, 50), (12, 100)):
            self.lead_watch[:, column] += (self.lead_dcm[:, :, lag] * hit).sum(1)
        self.lead_watch[:, 13] += (
            self.lead_lift[..., fast].max(-1).values * hit
        ).sum(1)
        self.lead_watch[:, 14] += (lift * hit).sum(1)
        # Signed, and at the crossing only: the trunk angle says the body is
        # rotating backwards, this says where the mass actually is. If the two
        # disagree, the fall is a sit-down -- hips forward, trunk back -- and
        # the direction worth pricing is this one, not the angle.
        self.lead_watch[:, 15] += (com_fwd * hit).sum(1)

    def _nonfinite_worlds(self, values):
        invalid = nonfinite_rows(values, self.num_envs, self.device)
        if bool(invalid.any()):
            try:
                require_finite(values, "local environment transition")
            except FloatingPointError as error:
                logger.warning(
                    "Resetting %d nonfinite worlds at step %d; first ids=%s; %s",
                    int(invalid.sum()),
                    self.common_step_counter,
                    invalid.nonzero().flatten()[:16].tolist(),
                    error,
                )
        return invalid

    @torch.no_grad()
    def _posture(self, agent):
        """Heights, torso tilt and hip/knee flexion for the posture columns.

        Read-only: nothing here touches physics, rewards or the action path.
        ``tilt_deg`` is the torso's up-axis against world up, which is the same
        quantity ``upright_reward`` charges on, so the log and the penalty can
        finally be read against each other. ``hip_pitch``/``knee`` are the mean
        of the two legs; compare them to NOMINAL_HIP_PITCH/NOMINAL_KNEE to see
        whether the fighter is crouching below its start pose or standing up
        out of it.
        """
        body = self.scene[agent].data
        floor = self.physics.floor_height
        up = torch.zeros_like(body.body_quat_w[:, POSTURE_TORSO, :3])
        up[:, 2] = 1.0
        quat = body.body_quat_w[:, POSTURE_TORSO]
        axis = quat_apply_wxyz(quat, up)
        # Pitch and roll have to be measured against the direction the fighter
        # is facing, not against world x. The worlds do not share a heading --
        # the fighters turn as they circle -- so a world-frame pitch is the
        # mean of +15 and -12 deg, and it reads as 2 deg of lean no matter what
        # the bodies are doing. That is how a population standing at 16 deg of
        # tilt reported 4 deg of pitch and 3 deg of roll in the same sample.
        forward = torch.zeros_like(up)
        forward[:, 0] = 1.0
        facing = quat_apply_wxyz(quat, forward)
        heading = torch.atan2(facing[:, 1], facing[:, 0])
        cos, sin = heading.cos(), heading.sin()
        fx = cos * axis[:, 0] + sin * axis[:, 1]
        fy = -sin * axis[:, 0] + cos * axis[:, 1]
        return {
            "pelvis_h": body.body_pos_w[:, POSTURE_PELVIS, 2] - floor,
            "torso_h": body.body_pos_w[:, POSTURE_TORSO, 2] - floor,
            "tilt_deg": torch.rad2deg(
                torch.arccos(axis[:, 2].clamp(-1.0, 1.0))
            ),
            # ``tilt_deg`` is unsigned, and the two directions are different
            # failures: a torso that crossed the line face first was leaning
            # into its own punch, one that went over backwards was moved by
            # something it did not start. Positive is forward (+x).
            "pitch_deg": torch.rad2deg(torch.atan2(fx, axis[:, 2])),
            # The other signed component. ``tilt_deg`` cannot say whether the
            # lean is forward or sideways, and the two have different support
            # behind them; a body whose tilt is 17 deg while its pitch is 2 deg
            # is leaning sideways, which for a narrow base is the fatal one.
            "roll_deg": torch.rad2deg(torch.atan2(fy, axis[:, 2])),
            # Kept so the capture-point split can be expressed in the same
            # frame; world axes would reintroduce the cancellation above.
            "heading": heading,
            "hip_pitch": body.joint_pos[:, list(POSTURE_HIP)].mean(-1),
            "knee": body.joint_pos[:, list(POSTURE_KNEE)].mean(-1),
            # Where the forward lean is coming from. ``pitch_deg`` above is the
            # trunk's own angle, and two bodies can hold the same 40 deg with
            # completely different joints: one bends at the waist with the
            # pelvis upright, the other tips the whole pelvis over the toes.
            # The first keeps the hips free to step and costs no ankle range,
            # the second spends the recovery budget that a fall needs. A
            # replay of a losing match measured exactly this split -- the
            # winning fighter held 54 deg of trunk lean as 27 deg of pelvis
            # tilt plus 27 deg of waist -- so the two halves are logged apart
            # rather than as one number that cannot be acted on.
            "waist_pitch": body.joint_pos[:, POSTURE_WAIST_PITCH],
        }

    def _dcm_split(self, agent, heading):
        """Capture-point offset, split into its forward and lateral parts.

        The linear inverted pendulum says a body is doomed when
        ``com + com_vel / sqrt(g/h)`` leaves the support polygon, not when the
        centre of mass does. At 0.71 m the two differ by 0.27 m per m/s, so a
        fighter that is still standing, still 0.7 m tall, and moving sideways
        at 1 m/s is about a third of a second from the floor.

        The magnitude alone cannot say which way the body is going, and the two
        directions have different support behind them: a boxer's base is long
        front to back and narrow side to side, so the same 0.20 m offset is
        survivable forward and fatal sideways.

        Both the offset *and the base it is measured against* are projected on
        the fighter's own axes. Measuring the ankle separation along world y
        was wrong twice over: the worlds do not share a facing, so the same
        stance reads as 0.33 m wide facing along x and as the fore-aft stagger
        facing along y. That is how a mean ankle gap of 0.334 m and a mean
        lateral ratio of 1.47 could describe the same bodies -- the ratio was
        dividing by a projection that collapses on half of them.

        Returns a dict: ``total`` (offset norm), ``lateral`` and ``forward``
        (signed-free components), ``stance_w`` (lateral ankle gap),
        ``stance_d`` (fore-aft stagger), ``ratio`` (lateral offset in lateral
        half-widths, above 1.0 means outside the base) and ``lift`` (ankle
        height difference, zero when both feet carry weight).
        """
        body = self.scene[agent]
        feet = [
            body.body_names.index(name)
            for name in ("left_ankle_roll_link", "right_ankle_roll_link")
        ]
        ankles = body.data.body_pos_w[:, feet, :2]
        support = ankles.mean(dim=1)
        # Differential, not absolute: the ankle link sits a few centimetres up
        # even when the foot is flat, so "height above the floor" has a
        # non-zero baseline and a threshold on it would be true every step.
        # The difference between the two ankles is zero exactly when both feet
        # carry weight, which is the condition that matters.
        heights = body.data.body_pos_w[:, feet, 2]
        lift = (heights[:, 0] - heights[:, 1]).abs()
        com = body.data.root_com_w
        height = (com[:, 2] - self.physics.floor_height).clamp_min(0.10)
        omega = (9.81 / height).sqrt()
        dcm = com[:, :2] + body.data.root_lin_vel_w[:, :2] / omega[:, None]
        cos, sin = heading.cos(), heading.sin()
        # Lateral unit is (-sin, cos), forward is (cos, sin); same frame the
        # posture angles are reported in.
        split = torch.stack(
            [sin * ankles[:, 0, 0] - cos * ankles[:, 0, 1],
             sin * ankles[:, 1, 0] - cos * ankles[:, 1, 1]],
            dim=-1,
        )
        stagger = torch.stack(
            [cos * ankles[:, 0, 0] + sin * ankles[:, 0, 1],
             cos * ankles[:, 1, 0] + sin * ankles[:, 1, 1]],
            dim=-1,
        )
        width = (split[:, 0] - split[:, 1]).abs()
        depth = (stagger[:, 0] - stagger[:, 1]).abs()
        offset = dcm - support
        lateral = (sin * offset[:, 0] - cos * offset[:, 1]).abs()
        forward = (cos * offset[:, 0] + sin * offset[:, 1]).abs()
        # Ratio rather than a boolean: 1.0 means the capture point sits exactly
        # over the edge of the base, and the round is a coin toss from there.
        # The floor keeps a feet-together sample from exploding the average.
        ratio = lateral / (0.5 * width).clamp_min(0.02)
        # ``dcm`` is ``com + v / omega``, so the offset decomposes exactly into
        # a static part (where the mass is over the base) and a velocity part
        # (where it is going). Logged apart because they call for opposite
        # fixes: a static offset is a stance the policy holds and only a
        # reference change removes, while the velocity term is a fighter that
        # keeps stepping and disappears the moment the steps stop. Pricing
        # their sum charges for walking.
        com_offset = com[:, :2] - support
        velocity = body.data.root_lin_vel_w[:, :2]
        return {
            "total": offset.norm(dim=-1),
            "lateral": lateral,
            "forward": forward,
            "com_lat": (sin * com_offset[:, 0] - cos * com_offset[:, 1]).abs(),
            "com_fwd": (cos * com_offset[:, 0] + sin * com_offset[:, 1]).abs(),
            # The same projection with its sign kept. ``pitch_deg`` is the only
            # other signed quantity in the log and it describes the trunk, not
            # the mass: a body whose hips drive forward while the trunk rocks
            # back reads as "backwards" on the angle and "forwards" on the
            # video, and both are correct. This is the one column that decides
            # which of the two the reward should be watching, because it is
            # exactly what ``lean_back`` is built on.
            "com_fwd_signed": cos * com_offset[:, 0] + sin * com_offset[:, 1],
            "v_lat": (sin * velocity[:, 0] - cos * velocity[:, 1]).abs(),
            "v_fwd": (cos * velocity[:, 0] + sin * velocity[:, 1]).abs(),
            "stance_w": width,
            "stance_d": depth,
            "ratio": ratio,
            "lift": lift,
        }

    def _push_amplitude(self):
        """Shove scale for this control step, ramped if one was asked for.

        Read from ``shaping_iteration``, which the runner advances once per
        update, so the ramp is a staircase in updates rather than a continuous
        curve -- the shove level is a property of the exam, not of the step.
        The start is taken on first use rather than at construction: a resumed
        run would otherwise begin with ``iteration`` already past the ramp and
        jump straight to full amplitude, which is the opposite of a curriculum.
        """
        if not self.push_ramp:
            return self.push_scale
        if self.push_ramp_start is None:
            self.push_ramp_start = int(self.shaping_iteration)
        done = int(self.shaping_iteration) - self.push_ramp_start
        fraction = min(1.0, max(0.0, done / self.push_ramp))
        return self.push_scale * (
            self.push_floor + (1.0 - self.push_floor) * fraction
        )

    def step(self, actions):
        physical = torch.stack([actions[a] for a in AGENTS], 1).flatten(0, 1)
        start = {a: self._amp(a) for a in AGENTS}
        joint_actions, outputs = self.lower.autonomous(
            self.measured,
            physical,
            reference_override=self.reference_overrides or None,
        )
        require_finite((joint_actions, outputs), "lower controller output")
        for role, agent in enumerate(AGENTS):
            manager = self.action_managers[agent]
            manager.prev_action.copy_(manager.action)
            manager.action.copy_(joint_actions[agent])
            self.physics.targets[:, role] = outputs["joint_target"][agent]
        # After the loop, never inside it: the loop writes the tracker's answer
        # for both roles, so anything placed before it is overwritten by the
        # very body this class exists to bypass. ``targets`` is the PD position
        # setpoint -- absolute radians, trainer joint order -- which is exactly
        # what the recording stores, so there is nothing to convert here.
        if self.opponent_joint_replay is not None:
            self.physics.targets[:, 1] = self.opponent_joint_replay.targets()
        for _ in range(4):
            self.physics.substep()
        self._sim_step_counter += 4
        self.common_step_counter += 1
        self.episode_length_buf += 1
        self._state()
        # Score the finished control step with the official impulse gate before
        # any reward term reads the result.
        self.scorer.step()
        low, fallen = self._update_falls()
        # +1 when the opponent is knocked out on this step, -1 when we are.
        self.ko_signal.copy_(
            fallen.flip(1).to(torch.float32) - fallen.to(torch.float32)
        )
        # Counted from ``fallen`` rather than from ``ko_signal`` so the two
        # kinds of knockout are added, not subtracted. ``fallen`` is already
        # the confirmed event (three seconds below the line), and a world
        # leaves on the same step, so each knockout lands here exactly once.
        if bool(fallen.any()):
            for role in range(2):
                self.ko_watch[role, 0] += float(fallen[:, role].sum())
                self.ko_watch[role, 1] += float(fallen[:, 1 - role].sum())
        terminated = {
            agent: fallen[:, role] for role, agent in enumerate(AGENTS)
        }
        # The distance wall. Read here rather than inside a reward term because
        # it is not a price: a round fought at 0.77 m is not the round being
        # trained, and no weight can outbid a round that no longer happens.
        # ``self.gap_over`` is the dwell counter -- it resets the moment the
        # pair comes back inside, so a lunge out and back costs nothing.
        if self.gap_wall:
            walled = torso_gap(self, AGENTS[0]) > self.gap_wall
            self.gap_over = torch.where(
                walled, self.gap_over + 1, torch.zeros_like(self.gap_over)
            )
        else:
            walled = torch.zeros_like(low[:, 0])
            self.gap_over.zero_()
        over_wall = self.gap_over >= GAP_WALL_STEPS
        if bool(over_wall.any()):
            for agent in AGENTS:
                terminated[agent] = terminated[agent] | over_wall
        terminal = fallen.any(dim=1) | over_wall
        timeout = self.episode_length_buf >= self.max_episode_length
        done = terminal | timeout
        # The denominator, taken before ``invalid`` is folded in: a world is
        # counted as a round once, on the step it ends, whichever way it ends.
        # Keeping knockouts and rounds on the same event boundary is what
        # makes ``ko_against / round_watch`` a per-round probability rather
        # than a ratio of two differently-clocked counters.
        self.round_watch += float(done.sum())
        # Read by ``match_bonus_reward``. It lives on the environment because a
        # reward term only receives ``env``, and it is overwritten on every
        # step rather than set once, so a stale value cannot pay the same
        # round's result twice. A wall-ended round is excluded: the score at
        # the moment the pair separated is not a result, and paying it would
        # put a coin flip on the way out of the round.
        self.round_over.copy_((done & ~over_wall).to(torch.float32))
        rewards, infos = {}, {}
        for index, (role, agent) in enumerate(zip(ROLES, AGENTS, strict=True)):
            self.reward_terms[agent] = {
                name: weight * fn(self, **params) * 0.02
                for name, weight, fn, params in terms(
                    agent,
                    self.shaping_iteration,
                    balance_exponent=self.balance_exponent,
                    shape_scale=self.shaping_scale,
                    match_bonus=self.match_bonus,
                    match_scale=self.match_scale,
                )
            }
            rewards[agent] = sum(self.reward_terms[agent].values())
            infos[agent] = {
                "time_outs": timeout & ~terminal,
                "terminated": terminated[agent].clone(),
            }
            infos[f"amp_obs_{role}"] = torch.cat(
                (start[agent], self._amp(agent)), -1
            )
            infos[f"terminal_critic_{role}"] = self._critic(agent)
            gap = torso_gap(self, agent)
            # ``qpos`` slice of this fighter's root, for the drift column.
            mine_at = self.physics.root_qi[index]
            conceded = self.scorer.step_points[1 - index].float()
            scored_now = self.scorer.step_points[index].float()
            pelvis = pelvis_gap(self, agent)
            posture = self._posture(agent)
            # Swing envelopes, per hand. ``hi``/``lo`` first take the running
            # extreme, then relax toward the present value at SWING_DECAY, so a
            # metric reports the range over roughly the last 20 s rather than
            # the range since the run started. Seeded in ``_reset``.
            # ``elbow_flexion`` and the shoulder read are both [worlds, 2] with
            # the columns ordered left, right -- the same order ``_reset``
            # seeds in. They are kept as columns rather than averaged: one arm
            # piston and one arm locked is precisely the case a single mean
            # hides, and it averages to ~0.30, right at the pass mark.
            elbow = elbow_flexion(self, agent)
            shoulder = self.scene[agent].data.joint_pos[
                :, list(POSTURE_SHOULDER_PITCH)
            ]
            swing = {}
            for name, value in (("elbow", elbow), ("shoulder", shoulder)):
                for side, column in (("l", 0), ("r", 1)):
                    # ``hi``/``lo``, not ``high``/``low``: this method already
                    # has a ``low`` -- the per-world fall mask -- and reusing
                    # the name here silently replaced it with a [worlds]
                    # envelope, which only surfaced twenty lines later as
                    # "too many indices for tensor of dimension 1".
                    hi, lo = self.swing[agent][f"{name}_{side}"]
                    present = value[:, column]
                    hi = torch.maximum(hi, present)
                    lo = torch.minimum(lo, present)
                    hi = hi + (1.0 - SWING_DECAY) * (present - hi)
                    lo = lo + (1.0 - SWING_DECAY) * (present - lo)
                    self.swing[agent][f"{name}_{side}"] = (hi, lo)
                    swing[f"{name}_{side}"] = hi - lo
            dcm = self._dcm_split(agent, posture["heading"])
            # ``low`` is a bool mask; PyTorch refuses ``1.0 - bool``. Build the
            # complement once, in the dtype of the numbers it multiplies, and
            # use it for every "ignore the steps that are already down" column.
            upright = (~low[:, index]).to(dcm["total"].dtype)
            double = (dcm["lift"] <= 0.03).to(dcm["total"].dtype)
            self.metrics[agent] = {
                "fallen": low[:, index],
                "score": self.scorer.points[index].clone(),
                "conceded": self.scorer.points[1 - index].clone(),
                # The two numbers that decide whether a run is learning to
                # box at all: how far apart the torsos are, and how hard the
                # best hand hit this step. Impulse is N*s, so 5.0 == one point.
                "gap": gap,
                # The gap on the first step of the episode, and a mask that
                # says which steps those were. Together they are one number --
                # the delivered spawn -- because a raw mean over 3000 steps of
                # a value that is only written once is the spawn divided by
                # the episode length. This is the only column that can prove
                # the placement landed; ``gap_m`` is an average over the whole
                # round and would read 0.68 for a perfect 0.58 start.
                "gap_first": gap * (self.episode_length_buf == 1).to(gap.dtype),
                "first_step": (self.episode_length_buf == 1).to(gap.dtype),
                # Distance at the moment a point is scored -- the quantity
                # ``official_point``'s ``pocket_bonus`` is a function of, and
                # the only column that can show the policy moving into the
                # pocket rather than being placed there. Pelvis-to-pelvis, the
                # same axis the 755 replay was binned on, and the one a lean
                # cannot shorten: ``gap_m`` is torso-to-torso and would fall
                # 13 cm on a waist pitch alone. Written as num/den because the
                # quantity only exists on the ~0.2% of steps that score, and a
                # plain mean of a column that is zero everywhere else is the
                # scoring gap multiplied by the scoring rate.
                "point_gap": pelvis * scored_now,
                "point_count": scored_now,
                "impulse": self.scorer.peak_impulse(index),
                # Wrist speed towards the opponent torso, m/s. Impulse alone
                # cannot separate "missed" from "did not throw", and the two
                # call for opposite fixes.
                "punch_speed": punch_speed(self, agent),
                # Glove-to-torso distance, m, and whether any hand is in
                # contact at all. gap_m measures chests; this measures the
                # fist, which is what has to arrive.
                "reach": hand_reach(self, agent),
                # The two multipliers of ``low_forward_guard``, printed on
                # their own because the reward column cannot be decomposed
                # from the outside: with the height ramp at its top the term
                # is 0 whichever way the gloves or the ankles are, so for two
                # runs "0.000" was read as "the pose is not being rewarded"
                # when it could equally have been "the gate is shut". Guard
                # lead in metres (negative means the glove is behind the
                # chest) and push-off in radians (0.44 standing, 0.02 at the
                # flat-foot floor).
                "guard_fwd": guard_forward(self, agent),
                "ankle_spare": ankle_spare(self, agent),
                # The two multipliers of ``press``, logged on their own for the
                # same reason as the pair above. ``press_level`` is 1 with the
                # glove inside 6 cm of the opponent trunk's height and 0 at
                # 30 cm; ``fist_gap`` is the raw vertical offset of the closest
                # glove. The replay read 0.21 m on our own fighter while the
                # winner sat inside 0.10, and no column in the log carried that
                # number -- ``reach_m`` cannot, it is 0.60 m of horizontal with
                # 0.21 m of vertical buried in it.
                "press_level": press_level(self, agent).amax(dim=-1),
                "fist_gap": fist_torso_gap(self, agent).amin(dim=-1),
                # The trunk's speed along the fight line, enveloped over one
                # cycle of the 2.3 Hz rock (the same reading
                # ``pelvis_pump_reward`` is paid on). Logged because the reward
                # column alone cannot say whether the term is silent because
                # the fighter is parked or because the reach gate is shut --
                # the pair ``pelvis_pump`` 0.0 + ``reach_m`` 0.34 is a parked
                # glove, 0.0 + 0.60 is a fighter who never arrived.
                "pelvis_pump": (
                    self.punch_state[agent]["pump"]
                    if hasattr(self, "punch_state")
                    and agent in self.punch_state
                    and "pump" in self.punch_state[agent]
                    else torch.zeros(self.num_envs, device=self.device)
                ),
                # How far a completed punch travelled, m (EMA inside
                # ``complete_punch_reward``). The stroke ramp in that term is
                # the only price on the excursion, and its two constants were
                # reasoned rather than measured, so this column is what decides
                # whether the next run is "ramp too soft" or "already 8 cm".
                "punch_stroke": (
                    self.punch_stroke_ema.reshape(1).expand(self.num_envs)
                    if hasattr(self, "punch_stroke_ema")
                    else torch.zeros(self.num_envs, device=self.device)
                ),
                "contact": (
                    self.scorer.peak_impulse(index) > 0.05
                ).float(),
                # Only the opponent, and only when a scripted punch exists, so
                # every earlier run keeps its exact column set. The pair is the
                # whole point: ``jab_cmd`` is what the reference asked for this
                # step (0.0 means the flag is off), ``wrist_speed`` is what the
                # body actually produced. Commanded 0.26 m with a wrist at
                # 0.05 m/s is a tracker problem; commanded 0.0 is a wiring
                # problem; and from ``opponent_tilt_deg`` alone the two are
                # indistinguishable -- which is how one whole round went into
                # guessing whether the jab had been switched on at all.
                **(
                    {
                        "jab_cmd": self.opponent_jab.last_amount,
                        "wrist_speed": punch_speed(self, agent),
                    }
                    if index == 1 and self.opponent_jab is not None
                    else {}
                ),
                # The replay's own pair, same argument as the jab's: the drop
                # is what the reference asked for, ``opponent_pelvis_h`` is
                # what the body produced. A replay drop of 0.0 is a wiring
                # problem (the flag or the table never arrived); a drop of
                # 0.05 m against a recorded 0.06 m is the tracker refusing the
                # rows; and both are invisible in every other column.
                **(
                    {
                        "replay_drop": self.opponent_replay.last_drop,
                        "replay_speed": torch.full(
                            (self.num_envs,),
                            self.opponent_replay.speed,
                            device=self.device,
                        ),
                    }
                    if index == 1 and self.opponent_replay is not None
                    else {}
                ),
                # The joint replay has no command to compare against, because
                # the command *is* the joint angle and the joints are the body:
                # there is no tracker in between to refuse it. What can still
                # go wrong is the phase -- a clock that never advances, or a
                # reset that leaves every world on the same frame -- so the
                # frame index is what gets published. Read it against
                # ``opponent_pelvis_h``: a frame index that sweeps 0-2999 while
                # the pelvis stays at 0.766 means the angles arrived but the
                # root never sank, which is the one failure this design can
                # still have.
                **(
                    {
                        # float, because the runner averages it across worlds
                        # and ``mean`` is not defined for an integer tensor.
                        "joint_frame": (
                            self.opponent_joint_replay.last_frame.float()
                        ),
                    }
                    if index == 1 and self.opponent_joint_replay is not None
                    else {}
                ),
                # Ours, same pair and no pair: ``self_jab_cmd`` is what the
                # reference asked of the wrist this step. Read against
                # ``punch_mps`` and ``punch_stroke_m``, it separates "the flag
                # is off" (0.0), "the tracker refused the trajectory" (0.2 m
                # commanded, wrist still) and "the body followed" -- three
                # outcomes that every other column in this file renders
                # identically, which is how a whole round once went into
                # arguing about a column that was never wired up.
                **(
                    {"self_jab_cmd": self.self_jab.last_amount}
                    if index == 0 and self.self_jab is not None
                    else {}
                ),
                # Points awarded on this step, unscaled. The cumulative
                # ``score`` above is a running total whose meaning depends on
                # where in the episode the sample was taken, so it cannot be
                # read as "points per round" without dividing by the elapsed
                # fraction. This one multiplies straight into a rate: times
                # 3000 steps gives points per 60 s round, which is the number
                # the competition is actually scored on.
                "point_rate": self.scorer.step_points[index].float(),
                # Same rate for the other side. ``conceded`` above is the
                # cumulative ``points`` of the opponent, which is reset
                # mid-episode and therefore reads 2x (v7) to 11x (v8) lower
                # than the points actually conceded per round -- the two runs
                # are not comparable on it. This column sums the same
                # ``step_points`` the referee and ``taken_point`` use, so
                # 3000 x mean gives points conceded per 60 s round and
                # ``points_for_round:points_against_round`` is the exchange
                # ratio the reward table is actually pricing.
                "conceded_rate": self.scorer.step_points[1 - index].float(),
                # Posture, so that "stands too upright" is measured rather
                # than inferred from video. ``*_at_conceded`` are masked
                # products: divided by ``conceded_rate`` they give the
                # conditional mean over the steps the opponent scored on,
                # which is the geometry of being hit rather than the average
                # geometry of the round.
                **posture,
                # Range of motion over the last ~20 s, not the mean. A locked
                # elbow and a 35 deg piston read the same ``elbow_flex``; these
                # four columns are what separate "learned the technique" from
                # "holding the pose", and they are per hand because the
                # technique is: 755 throws 0.676 rad from the left elbow and
                # 0.533 from the right, so an averaged column would pass a
                # fighter that only ever moves one arm. ``elbow_*`` shares the
                # 0..1 units of ``elbow_flex`` (0.35 rad straight -> 1.45
                # folded); ``shoulder_*`` is radians of pitch.
                "elbow_swing_l": swing["elbow_l"],
                "elbow_swing_r": swing["elbow_r"],
                "shoulder_swing_l": swing["shoulder_l"],
                "shoulder_swing_r": swing["shoulder_r"],
                # Capture-point offset, m. Logged rather than priced for now:
                # the dead zone has to be set from the distribution this
                # policy actually produces, and the three previous attempts at
                # guessing a posture band all turned into a standing tax.
                # Split into forward and lateral because the base is long front
                # to back and narrow side to side: ``stance_w`` is the lateral
                # gap between the ankles, and ``dcm_lat_ratio`` is the lateral
                # offset measured in half-widths of that gap. Above 1.0 the
                # capture point is outside the base every step, which is a
                # stance that is already falling and merely has not been
                # pushed yet.
                "dcm": dcm["total"],
                "dcm_lat": dcm["lateral"],
                "dcm_fwd": dcm["forward"],
                # The same two components without the 1/omega velocity term.
                # ``dcm_lat == com_lat + v_lat / omega`` by construction, so the
                # pair says whether the capture point is out because the body
                # leans or because it is moving -- and only the first is
                # something a standing reference can be tuned against.
                "com_lat": dcm["com_lat"],
                "com_fwd": dcm["com_fwd"],
                # Sign kept: positive is ahead of the ankle midpoint, negative
                # behind. The absolute column above cannot answer "did the
                # body go forward or back", which is the one thing a video and
                # a log were disagreeing about.
                "com_fwd_signed": dcm["com_fwd_signed"],
                "v_lat": dcm["v_lat"],
                "v_fwd": dcm["v_fwd"],
                "stance_w": dcm["stance_w"],
                "stance_d": dcm["stance_d"],
                "dcm_lat_ratio": dcm["ratio"],
                # Same ratio with the steps that are already below the fall
                # line zeroed out. Once the body is down the ankle gap
                # collapses and the ratio explodes, so the unmasked peak says
                # "somebody fell" rather than "somebody leaned".
                "dcm_lat_ratio_ok": dcm["ratio"] * upright,
                # Share of steps whose capture point is past a candidate dead
                # zone. A dense penalty is only worth adding once its firing
                # rate is known: a zone below the standing value is a standing
                # tax, and one above the fall excursion never fires. These two
                # are the calibration, not the reward.
                "dcm_gt_25": (dcm["total"] > 0.25).float() * upright,
                "dcm_gt_30": (dcm["total"] > 0.30).float() * upright,
                # Denominator for the two columns above. They are counts, not
                # fractions, because the fraction has to be "of the steps still
                # standing": a fallen fighter keeps producing world-steps until
                # the KO confirms, and counting those in the denominator would
                # make the firing rate depend on the fall rate.
                "upright": upright,
                # Difference in ankle height, m. The stance width above
                # assumes both feet are down; a boxer mid-step is on one ankle,
                # and that is the instant the lateral half-width it was
                # leaning against disappears.
                "lift": dcm["lift"],
                "single_support": (dcm["lift"] > 0.03).float(),
                # The lateral ratio is only defined with two feet down: during
                # single support the "base" is one ankle, the half-width goes
                # to zero and the ratio measures the divide, not the lean. The
                # run reports single support on 56% of steps, so the unmasked
                # mean is mostly that artifact. Numerator and denominator are
                # logged so the runner can divide over double-support steps
                # only.
                "dcm_ratio_ds_num": dcm["ratio"] * double,
                "double_support": double,
                # Share of the five reference frames whose pelvis target the
                # self-crouch cap had to pull down. 1.0 means the policy still
                # commands a standing pelvis and the whole posture is the
                # cap's; below 1 it is asking for the squat on its own, which
                # is the only column that separates "forced to crouch" from
                # "learned to crouch". Role 1 has no self-crouch, so its copy
                # is identically zero.
                "self_crouch_clamped": self.self_crouch.engaged.clone()
                if index == 0
                else torch.zeros_like(conceded),
                "gap_at_conceded": gap * (conceded > 0).float(),
                "tilt_at_conceded": posture["tilt_deg"]
                * (conceded > 0).float(),
                # Per-hand split. Every aggregate above collapses the two
                # gloves into one number (``impulse`` is the max of the pair,
                # ``point_rate`` is their sum), so a policy that only ever
                # throws with the lead hand looks identical to a symmetric one
                # in the whole metrics file. It is not identical: the referee
                # cools each hand down separately for 200 ms, so a two-handed
                # fighter can score twice as often. These two columns exist so
                # that the collapse can be seen instead of inferred from video.
                "impulse_l": self.scorer.impulse_of(index)[:, 0],
                "impulse_r": self.scorer.impulse_of(index)[:, 1],
                "scored_l": self.scorer.scored[:, index, 0].float(),
                "scored_r": self.scorer.scored[:, index, 1].float(),
                # How folded the elbows actually are, on the same 0.35 -> 1.45
                # rad ramp ``press``'s ``fold_floor`` is priced on, averaged
                # over the two arms. Without it the fold thesis is unfalsifi-
                # able: a run can lose all of ``press``'s fold factor -- i.e.
                # throw every punch from a locked elbow -- and every column in
                # the log reads exactly the same as a run that folded.
                "elbow_flex": elbow_flexion(self, agent).mean(-1),
                # Distance each root has travelled from where the reset put it.
                # The two together answer what ``gap_m`` cannot: a pair that
                # separates because we stepped back and a pair that separates
                # because the bench was shoved out read identically on the gap
                # and need opposite fixes.
                **(
                    {
                        "slide": (
                            wp.to_torch(self.physics.data.qpos)[
                                :, mine_at : mine_at + 2
                            ]
                            - self.spawn_xy[:, index]
                        ).norm(dim=-1),
                    }
                    if self.spawn_gap
                    else {}
                ),
                "gap_over_wall": walled.float(),
            }
        self._record_lead_window()
        invalid = self._nonfinite_worlds(
            {
                "physics": {
                    name: wp.to_torch(getattr(self.physics.data, name))
                    for name in (
                        "qpos",
                        "qvel",
                        "qacc",
                        "qacc_warmstart",
                        "ctrl",
                    )
                },
                "targets": self.physics.targets,
                "joint_acceleration": self.physics.joint_acceleration,
                "net_history": self.physics.net_history,
                "paired_history": self.physics.paired_history,
                "rewards": rewards,
                "reward_terms": self.reward_terms,
                "infos": infos,
            }
        )
        done = done | invalid
        ids = done.nonzero().flatten()
        if len(ids):
            self._reset(ids)
        self.push_age += 1
        amplitude = self._push_amplitude()
        for role in range(len(AGENTS)):
            self.next_push[:, role] -= 0.02
            pushed = (self.next_push[:, role] <= 0).nonzero().flatten()
            if len(pushed):
                # The clock is reset whether or not the shove is applied, so a
                # disabled dial cannot turn into "try every step".
                self.next_push[pushed, role] = self.uniform(
                    (len(pushed),), 1.0, 3.0
                )
                if amplitude:
                    extent = torch.tensor(
                        [0.5, 0.5, 0.2, 0.52, 0.52, 0.78],
                        device=self.device,
                    )
                    delta_velocity_w = (
                        self.uniform((len(pushed), 6), -1.0, 1.0)
                        * extent
                        * amplitude
                    )
                    self.physics.push(pushed, role, delta_velocity_w)
                    # Only a shove that was actually applied restarts the
                    # clock the fall statistics are measured against.
                    self.push_age[pushed, role] = 0
        observations = self._read(done)
        bad_observation = self._nonfinite_worlds(observations)
        if bool(bad_observation.any()):
            self._reset(bad_observation.nonzero().flatten())
            invalid |= bad_observation
            done |= bad_observation
            observations = self._read(bad_observation, previous=observations)
        # A failed reset is not recoverable; never pass bad data to normalizers.
        require_finite(observations, "post-reset environment observation")
        if bool(invalid.any()):
            clear_invalid_rows(
                (rewards, infos, self.reward_terms, self.metrics), invalid
            )
        infos["invalid_envs"] = invalid
        return observations, rewards, done, infos

    def select_warp(self):
        """Make Warp's process-global device and stream point at this world."""
        wp.set_device(str(self.device))
        wp.set_stream(self.physics.warp_stream)

    @contextmanager
    def warp_scope(self):
        """Run inside this simulator's Warp device, then hand it back.

        Warp stores the *active* device and stream in process globals, and
        mujoco_warp allocates its per-step scratch -- the 1.1 GB ``epa_pr``
        table sized by ``naccdmax`` is one of them -- on whichever device is
        active at launch. With a 2048-world trainer on cuda:0 and a 256-world
        evaluator on cuda:1, both cannot be active: whoever was built last
        wins, and the next step of the other one allocates against the wrong
        GPU. Everything that touches this world therefore rebinds the pair
        and restores the previous one on exit.
        """
        previous_device, previous_stream = wp.get_device(), wp.get_stream()
        self.select_warp()
        try:
            yield self
        finally:
            wp.set_device(str(previous_device))
            wp.set_stream(previous_stream)

    def close(self):
        wp.synchronize_device(str(self.device))

    def diagnostic_state(self):
        """Failure-only evidence; post-step/reset state is not a replay checkpoint."""
        physics = self.physics
        data = physics.data
        ncon = min(int(wp.to_torch(data.nacon)[0]), data.naconmax)
        nefc = wp.to_torch(data.nefc)
        width = min(int(nefc.max()), data.njmax)
        return {
            "phase": "exception_time_may_follow_episode_reset",
            "physics_steps": physics.steps,
            "state": {
                name: wp.to_torch(getattr(data, name)).detach().cpu().clone()
                for name in (
                    "qpos",
                    "qvel",
                    "qacc",
                    "qacc_warmstart",
                    "ctrl",
                    "time",
                )
            },
            "contacts": {
                name: wp.to_torch(getattr(data.contact, name))[:ncon]
                .detach()
                .cpu()
                .clone()
                for name in (
                    "worldid",
                    "geom",
                    "dim",
                    "dist",
                    "frame",
                    "pos",
                    "efc_address",
                    "friction",
                )
            },
            "constraint_count": nefc.cpu().clone(),
            "constraint_force": wp.to_torch(data.efc.force)[:, :width]
            .cpu()
            .clone(),
            "body_ipos": wp.to_torch(physics.model.body_ipos).cpu().clone(),
            "targets": physics.targets.cpu().clone(),
            "joint_acceleration": physics.joint_acceleration.cpu().clone(),
            "net_history": physics.net_history.cpu().clone(),
            "paired_history": physics.paired_history.cpu().clone(),
        }
