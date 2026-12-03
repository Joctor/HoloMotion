"""Train or resume the boxing planner on competition physics."""

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

from holoboxing.training import cli as _common
from holoboxing.training.tasks.combat.config.sandbag import TrainConfig
from holoboxing.training.time_budget import (
    add_budget_arguments,
    budget_from_arguments,
)


def main(argv=None):
    started_at = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    _common.add_controller_arguments(parser)
    add_budget_arguments(parser)
    parser.add_argument(
        "--amp-motions",
        type=_common.existing_path,
        required=True,
        help="prepared directory from holoboxing.data prepare containing 50 Hz AMP references",
    )
    start = parser.add_mutually_exclusive_group(required=True)
    start.add_argument(
        "--supervised-checkpoint",
        type=_common.existing_path,
        help="epoch_*.pt produced by holoboxing.training.train_sl",
    )
    start.add_argument("--resume", type=_common.existing_path)
    start.add_argument(
        "--policy-checkpoint",
        type=_common.existing_path,
        help="RL actor initialization for a new stage; resets learner state",
    )
    start.add_argument(
        "--prior-checkpoint",
        type=_common.existing_path,
        help="start latent RL without imitation",
    )
    parser.add_argument(
        "--config",
        type=_common.existing_path,
        help="experiment-specific TrainConfig JSON",
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--training-mode",
        choices=("paired", "standing", "selfplay"),
        default="paired",
        help="paired learning, standing targets, or historical opponents",
    )
    parser.add_argument("--opponent-pool-capacity", type=int, default=8)
    parser.add_argument("--opponent-refresh-updates", type=int, default=256)
    parser.add_argument(
        "--opponent-frozen",
        type=_common.existing_path,
        action="append",
        metavar="CHECKPOINT",
        default=None,
        help=(
            "pin the training opponent to a checkpoint; repeat for several. "
            "Turns off snapshotting and refresh, so the opponent stays at the "
            "level it was saved at. Needed because in symmetric self-play a "
            "reprice of the scoring terms is cancelled at the equilibrium: "
            "taken_point -80 -> -140 moved the round task term from +75.9 to "
            "+1.17 while points scored and conceded both rose (42 -> 46 and "
            "56 -> 62). Against a fixed attacker the same price is a real "
            "gradient. Requires --training-mode selfplay."
        ),
    )
    parser.add_argument(
        "--eval-interval",
        type=int,
        default=25,
        help=(
            "run a greedy, fixed-opponent readout every N updates and log it "
            "as eval/* (0 disables). Training metrics sample the learner's "
            "exploration noise against a clean opponent, so their exchange "
            "ratio is a biased lower bound; this one is not."
        ),
    )
    parser.add_argument(
        "--eval-worlds",
        type=int,
        default=256,
        help="worlds in the dedicated eval simulator (separate GPU state)",
    )
    parser.add_argument(
        "--eval-steps",
        type=int,
        default=480,
        help=(
            "control steps per readout. 256 worlds x 480 steps is about 123k "
            "world-steps, roughly 2.5 training updates of physics, for a "
            "single-point exchange sd near 0.08. Note that 480 steps is 16% of "
            "a 60 s round, so eval/win_rate at that horizon is a 9.6 s "
            "scoreline (eval/horizon says which); 3000 makes it the round "
            "result at about 7x the cost."
        ),
    )
    parser.add_argument(
        "--eval-device",
        default="",
        help=(
            "device for the eval simulator's own physics buffers (empty = a "
            "second GPU when one exists, else --device). Keeping it off the "
            "training GPU matters: mujoco_warp allocates a ~1.1 GB per-step "
            "collision table at 2048 worlds, and two resident simulators on "
            "one device make that allocation fail."
        ),
    )
    parser.add_argument(
        "--eval-anchor",
        type=Path,
        default=None,
        help=(
            "training checkpoint whose ego actor becomes the evaluator's "
            "opponent, for the whole run. The pool's opponent changes every "
            "refresh, so eval/exchange against it is not comparable across "
            "points; a pinned opponent makes it a ruler. Pass the resume "
            "checkpoint to measure progress against the starting policy."
        ),
    )
    parser.add_argument(
        "--entropy-coef",
        type=float,
        default=None,
        help=(
            "override the entropy bonus (checkpoint default 4e-4). It is "
            "summed over 32 latent axes and is ~1.5x the policy surrogate in "
            "magnitude, so it sets sigma rather than the advantage does; "
            "resuming with a different value is allowed and logged."
        ),
    )
    parser.add_argument(
        "--std-fixed",
        type=float,
        default=0.0,
        help=(
            "pin the sampling sigma at this value for the whole run (0 = "
            "off). Unlike --std-max this writes the value into the parameter "
            "every update, so the entropy bonus cannot walk it back, the "
            "checkpoint stores the law it was trained under, and a later run "
            "without the flag does not silently restore the noise. Implies a "
            "ceiling of the same value."
        ),
    )
    parser.add_argument(
        "--std-max",
        type=float,
        default=0.0,
        help=(
            "probe ceiling on the sampling sigma (0 = off). The latent is a "
            "unit vector, so 0.24 is a ~50 degree departure from the greedy "
            "direction; 0.08 is a ~25 degree one. Frozen at the boundary, so "
            "read it as a probe, not a fix."
        ),
    )
    parser.add_argument(
        "--balance-exponent",
        type=float,
        default=4.0,
        help=(
            "shape of the fall-margin band in balance_margin_reward, not its "
            "price (default 4.0 = a quartic). Weights are -3.0 "
            "over a 0.45 -> 0.30 m span, i.e. -180 per round at the fall "
            "line: a square charges 20 per round for sitting 5 cm lower "
            "(0.40 m) and 135 at 0.32 m, a quartic charges 2.2 and 102. The "
            "quartic is the default because the square billed a normal "
            "crouch as a fall: 0.55 m costs 0.3 under the quartic and 3.3 "
            "under the square, while the bottom of the band keeps 76% of "
            "its price. Pass 2.0 to restore the historical square."
        ),
    )
    parser.add_argument(
        "--desired-kl",
        type=float,
        default=None,
        help=(
            "override the KL target the adaptive lr holds. The target lives "
            "in distribution space, so it buys less movement as sigma shrinks: "
            "holding KL fixed, the per-update mean displacement scales with "
            "sigma. Pinning sigma from 0.238 to 0.08 therefore needs about "
            "0.09 to keep the old action-space step (0.01 x (0.238/0.08)^2); "
            "at the old 0.01 the lr settles near 8e-5 and learning is ~3x "
            "slower."
        ),
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=None,
        help=(
            "discount factor (checkpoint default 0.995). At 50 Hz the 0.995 "
            "horizon is 200 steps = 4 s, so the final point of a 60 s round "
            "is weighted 4.9e-7 and 'win the round' is not in the objective "
            "at all. 0.9999 weights it 0.74 (0.9995 -> 0.22). The value "
            "scales with min(1/(1-gamma), 3000): ~200 steps at 0.995 and "
            "~2600 at 0.9999, so the fixed point moves from ~3.4 to ~60-80. "
            "That jump is why this flag is not usable without "
            "--critic-warmup."
        ),
    )
    parser.add_argument(
        "--gae-lambda",
        type=float,
        default=None,
        help=(
            "GAE trace decay (checkpoint default 0.95). With gamma 0.995 the "
            "advantage has decayed to 0.4 s, so a terminal payoff at the last "
            "step can only reach ~20 steps back; the cross-round credit comes "
            "from the critic's bootstrap, not from this knob. 0.98 is the "
            "usual partner of gamma >= 0.999."
        ),
    )
    parser.add_argument(
        "--match-bonus",
        type=float,
        default=0.0,
        help=(
            "terminal payoff W*tanh(net/8) in round units (0 = off). Applied "
            "once, on the step a round ends, so W=80 is worth 0.8*80 = 64 in "
            "the return (the runner weights task 0.8, the same factor the "
            "scoreboard carries) against a round task income of ~99. The "
            "derivative at net=0 is W/8, i.e. the marginal value of one "
            "point: 3.8 is what the table already pays for one, so W below "
            "~30 changes nothing. Does nothing measurable at gamma 0.995 -- "
            "it must be paired with --gamma."
        ),
    )
    parser.add_argument(
        "--critic-warmup",
        type=int,
        default=0,
        help=(
            "fit only the critic for the first N updates of this run (0 = "
            "off). Changing gamma rescales the value target, so the resumed "
            "critic is wrong by the ratio of horizons and every advantage in "
            "the first pass is biased rather than noisy. While the flag is "
            "set the actor loss, the clip term and the entropy bonus are all "
            "dropped; watch ego/value until it stops falling."
        ),
    )
    parser.add_argument(
        "--critic-warmup-lr",
        type=float,
        default=20.0,
        help=(
            "learning-rate multiplier and gradient ceiling for the critic "
            "during --critic-warmup (default 20x). Adam moves ~lr per "
            "coordinate whatever the residual is, so at the normal 1.5e-4 the "
            "critic cannot travel from a value of 3 to a value of 50 inside "
            "any warm-up worth running. Safe because the actor carries no "
            "gradient while the warm-up is on; restored exactly afterwards "
            "and never written into a checkpoint."
        ),
    )
    parser.add_argument(
        "--shape-scale",
        type=float,
        default=1.0,
        help=(
            "multiplier on the 17 dense shaping weights, leaving official/"
            "taken/ko/match at full price (default 1.0). By update 3060 the "
            "shaping net was +50.7/round against a scoring net of +48.6, i.e. "
            "the hints were worth as much as the objective; 0.1 asks whether "
            "the policy is being carried by them. Scaling the scoreboard too "
            "would change the question, so it is exempt."
        ),
    )
    parser.add_argument("--allow-resume-code-change", action="store_true")
    parser.add_argument(
        "--allow-mode-change",
        action="store_true",
        help=(
            "on resume, permit self-play -> standing (the reverse of the "
            "curriculum handover). Needed to drill an already-trained "
            "self-play fighter against a fixed sandbag, including a crouching "
            "one via --opponent-crouch-mode clamp. Closed by default because "
            "it drops the opponent pool: the sandbag carries no window, so "
            "the archived pool state is neither validated nor restored, and a "
            "later return to self-play re-seeds the pool from whatever "
            "weights the drill ended at. Optimiser, critic, AMP replay and "
            "the weights are all kept -- only the opponent curriculum is "
            "discarded, and that has to be said out loud on the command line."
        ),
    )
    parser.add_argument(
        "--pool-reset",
        action="store_true",
        help=(
            "on resume, discard the archived opponent window and re-seed it "
            "from the resuming weights. Needed whenever the window itself is "
            "the variable: ``validate`` refuses a capacity/interval change by "
            "design, so a run trained at interval 16 could never move to the "
            "default 256. Optimiser, critic and AMP replay are kept -- only "
            "the opponent curriculum restarts, one update after t=0."
        ),
    )
    parser.add_argument(
        "--opponent-crouch",
        type=float,
        default=0.0,
        help=(
            "lower the training opponent's reference pelvis by this many "
            "metres (0 = off, 0.12 = 15% of the 0.80 m standing pelvis "
            "height). Implemented in the 225D reference, not in the world: "
            "the ankles stay planted and the lower controller flexes the "
            "knees, so it is a squat rather than a fall. Exists because the "
            "self-play pool only ever contains one posture -- measured "
            "against a stronger anchor, conceded rose 18% while scored rose "
            "0.3%, i.e. the entire deficit is defence against a fighter who "
            "gets under our guard."
        ),
    )
    parser.add_argument(
        "--opponent-crouch-back",
        type=float,
        default=0.0,
        help=(
            "with --opponent-crouch, also sit the opponent's reference pelvis "
            "this many metres back, away from us, in the floor plane "
            "(0 = straight down). Same argument as --self-crouch-back and for "
            "the same reason: with the feet pinned and the hips directly "
            "above them, depth can only be spent by driving the knees forward "
            "and folding the torso over them, which is a fold and not a "
            "squat. Hips back lets the knees fold under a torso that stays "
            "upright, so the same depth is reachable without the 7 deg of "
            "extra lean that 0.40 m produced. The cost is 0.10 m of extra "
            "gap, which the range attractor at 0.80 m is already pulling "
            "against. Read the delivered posture off opponent_pelvis_h and "
            "opponent_tilt_deg, never off this flag."
        ),
    )
    parser.add_argument(
        "--opponent-crouch-mode",
        choices=("offset", "clamp"),
        default="offset",
        help=(
            "how --opponent-crouch is applied. 'offset' (default, what every "
            "archived run used) takes the depth off the live pelvis every "
            "step: a pull, so it saturates -- 0.12 delivered 0.0845 and 0.40 "
            "delivered 0.223. 'clamp' caps the reference pelvis at "
            "``--opponent-crouch-base`` minus the depth, measured from the "
            "floor: a wall, so the ask is the delivered height and the low "
            "end becomes reachable. Use 'clamp' whenever the question is "
            "'how low can it go', 'offset' whenever the numbers have to stay "
            "comparable to earlier runs. Requires a standing (sandbag) "
            "opponent to be worth anything -- in selfplay the opponent is "
            "built from its own weights and the depth is a bid it can answer."
        ),
    )
    parser.add_argument(
        "--opponent-crouch-base",
        type=float,
        default=0.71,
        help=(
            "the opponent's standing pelvis height, in metres above the "
            "floor, that --opponent-crouch-mode clamp measures the ceiling "
            "from. Only read by 'clamp'. 0.71 is the nominal G1 stance; a "
            "sandbag measured at opponent_pelvis_h 0.696 should be given "
            "0.696, otherwise the ceiling is that much off and the readout "
            "disagrees with the flag by 1.4 cm."
        ),
    )
    parser.add_argument(
        "--opponent-jab-period",
        type=float,
        default=0.0,
        help=(
            "seconds between the sandbag's punches (0 = it does not punch). "
            "The sandbag's reference is one locked pose rewritten every step, "
            "so every point it has ever scored was one we walked into "
            "(conceded_round 0.00-0.03 while we scored 42-50). This puts "
            "travel on one wrist row -- guard, extend, hold, retract, hands "
            "alternating, phase drawn per world -- and leaves the crouch, the "
            "pelvis and the reward untouched, so a run with and without it "
            "differs by one variable. A punch takes 0.56 s, so the floor is "
            "that; 1.0-1.4 s is a work rate a fighter has to answer without "
            "the round becoming a metronome. Requires --training-mode "
            "standing: in selfplay the opponent's reference is its own policy "
            "output and a scripted arm on top of it is two controllers on one "
            "joint."
        ),
    )
    parser.add_argument(
        "--self-jab-period",
        type=float,
        default=0.0,
        help=(
            "seconds per punch on OUR wrist rows (0 = off). This is the only "
            "cursor that has ever moved the cycle: the reward was repriced six "
            "times over 4301-4470, the ceiling stayed at 202 points and the "
            "elbow stayed at 0.01, because a price is a bid the policy can "
            "decline while a reference row is a target it has to track. "
            "755's cycle is 0.227 s and ours is 0.59-0.79 s; 0.24-0.32 s is "
            "what fits this control loop (0.02 s steps, 0.1 s of reference "
            "horizon). Watch ``ego/contact_frac``, not the period: a cycle "
            "that halves while ``t_c`` also halves leaves cf exactly where it "
            "was, and that is the failure mode this flag has. Requires "
            "--training-mode standing."
        ),
    )
    parser.add_argument(
        "--self-jab-reach",
        type=float,
        default=0.17,
        help=(
            "metres the glove travels between the cocked pose and full "
            "extension. 0.17 is not a station measurement, it is the arm's "
            "own shortening: sqrt(0.28^2 + 0.47^2 + 2*0.28*0.47*cos t) is "
            "0.739 m at 20 deg and 0.575 m at 83 deg, so a 0.17 m excursion "
            "out of a folded guard is exactly the elbow going from the "
            "winner's fold to the winner's extension. The offset is signed "
            "because the standing reference freezes the pose the body held at "
            "reset -- arms at the plate, elbow locked -- and a forward-only "
            "offset would call that locked arm the zero of every cycle. "
            "Negative puts zero at the cocked pose instead, and then the only "
            "way to track it is to bend the elbow."
        ),
    )
    parser.add_argument(
        "--self-jab-extend",
        type=float,
        default=0.05,
        help=(
            "seconds of the outbound leg. With --self-jab-load 0.06, "
            "--self-jab-hold 0.10 and --self-jab-retract 0.09 this is a "
            "0.30 s cycle, which is 755's 227 ms scaled to what 50 Hz can "
            "resolve: 0.227 s is 11.35 steps and a 3-step extension is below "
            "what the tracker can follow, so the mechanism is copied but not "
            "the clock. The four legs must fit inside the period."
        ),
    )
    parser.add_argument(
        "--self-jab-hold",
        type=float,
        default=0.10,
        help=(
            "seconds at full extension. This is where ``contact_frac`` comes "
            "from and it is the one phase 755 spends 44 percent of its cycle "
            "in (t_c 100 ms of T 227 ms). Ours was 0.05 of 0.30, i.e. 17 "
            "percent."
        ),
    )
    parser.add_argument(
        "--self-jab-retract",
        type=float,
        default=0.09,
        help=(
            "seconds of the recovery leg. The sandbag's is 0.34 -- longer "
            "than 755's entire cycle -- and it is the leg that decides the "
            "cadence, because a hand that is still coming back cannot punch."
        ),
    )
    parser.add_argument(
        "--self-jab-load",
        type=float,
        default=0.06,
        help=(
            "seconds parked at the cocked pose before the outbound leg. This "
            "is the re-arm: it makes the fold a resting state rather than a "
            "crossing point, which is what 755's 0.83 mean elbow says its "
            "cycle is. Set 0.0 to make the arm pass through the guard "
            "without stopping, which is what run 4241 did and why the fold it "
            "inherited (0.268) decayed to 0.043 in 25 updates."
        ),
    )
    parser.add_argument(
        "--spawn-gap",
        type=float,
        default=0.0,
        help=(
            "torso-to-torso distance, in metres, the two fighters are placed "
            "at on every reset (0 = the 2.0 m spawn). In the 755 replay 93%% of "
            "the round was fought between 0.4 and 0.6 m and every point we "
            "scored came from a 0.86 m lunge: at 0.744 m our arm is straight "
            "and the only punch available is the flying cross, at 0.55 m it "
            "has to fold. Standing further away also *scores* more inside the "
            "run (detrended corr(pts, gap) = +0.47), so no weight could buy "
            "the approach -- 200 updates of range shaping moved the stance "
            "1.6 cm -- and ``press`` is a product that pays nothing until "
            "contact exists, so the time spent closing can never be bought. "
            "Only geometry can put the body there. 0.58 is the winner's own "
            "median at contact (0.547) plus a margin for the glove overlap. "
            "This is a placement, not a motion: the reference is *not* "
            "translated (that was tried: it asks a standing tracker to slide "
            "its root and it falls over in four updates)."
        ),
    )
    parser.add_argument(
        "--gap-wall",
        type=float,
        default=0.0,
        help=(
            "torso distance, in metres, beyond which a round is over (0 = off)."
            " A spawn is a placement, not a boundary: run 4241-4264 started the "
            "pair at 0.58 m, was back at 0.678 m by the end of the first update "
            "(0.4 m/s of retreat) and settled at 0.750 m by update 18, with "
            "reach, press_level and fist_gap identical to the run that never had "
            "a spawn at all -- the policy simply re-opened the distance it was "
            "trained to hold, and paid for the 3 cm it gave back by draining "
            "ankle_spare 0.279 -> 0.118. No weight can outbid that, because a "
            "round fought at 0.75 m is not the round being trained. This wall "
            "is the same kind of object as the fall line: stay beyond it for a "
            "second and the episode ends. This is the *final* distance; pair it "
            "with --gap-wall-start to anneal down to it. 0.60 is the "
            "recommendation: it is the measured winner's station and 15 cm "
            "inside the arm's own length (0.746), so it cannot be satisfied by "
            "standing where the policy already stands. Read ego/gap_first_m and "
            "ego/slide_m / ego/opponent_slide_m on the first update: if the "
            "bench is the one that moved, the wall is punishing a shove rather "
            "than a retreat."
        ),
    )
    parser.add_argument(
        "--gap-wall-start",
        type=float,
        default=None,
        help=(
            "distance, in metres, the wall begins at before tightening toward "
            "--gap-wall (default = --gap-wall, i.e. a constant wall). A wall is "
            "a cliff and the policy is not standing where the wall is: at the "
            "0.750 m equilibrium a constant 0.70 m wall would end every episode "
            "about a second in, which prices the whole round at zero and leaves "
            "'stand still' as the only surviving action. Starting 3 cm outside "
            "the current station keeps it a nudge -- the policy is always one "
            "stance adjustment away from compliant -- while every episode still "
            "begins at --spawn-gap, so the band it has to learn to fight in is "
            "the band it wakes up in. 0.78 is the recommendation for a 0.750 m "
            "policy."
        ),
    )
    parser.add_argument(
        "--gap-wall-step",
        type=float,
        default=0.0,
        help=(
            "metres per update the wall tightens (0 = constant). 0.01 walks "
            "0.78 -> 0.60 in 18 updates, i.e. one stance adjustment per update; "
            "read ego/gap_m against it and halve the step if the round is "
            "ending more than a second before the horizon, because that is the "
            "wall firing on the position rather than on the transition."
        ),
    )
    parser.add_argument(
        "--opponent-jab-reach",
        type=float,
        default=0.26,
        help=(
            "how far, in metres, the sandbag's fist travels forward from its "
            "guard at full extension. 0.26 puts the glove across the gap the "
            "crouched pair actually holds (0.83 m between chests, a guard "
            "already ~0.25 m in front of each chest). Peak fist speed is "
            "1.5 * reach / 0.18 s, so 0.26 is 2.2 m/s and 0.50 is 4.2 -- read "
            "that against the 5 N*s the referee wants for a point in our own "
            "6.8 N*s punches, because it means this arm is a perturbation and "
            "a timing threat, not a scoring one: it will move our guard, not "
            "our scoreboard. Judge it on ego/conceded_round and "
            "ego/reward/taken_point together, and on whether the policy's "
            "answer to it is a real defence."
        ),
    )
    parser.add_argument(
        "--opponent-replay",
        type=_common.existing_path,
        default=None,
        help=(
            "path to a baked five-link table (.probe/bake755.py output) that "
            "the sandbag plays back instead of holding a pose. This is the "
            "only sandbag that moves: the crouch lowers the target and the jab "
            "moves one wrist, and measured, neither changed us (deep crouch "
            "left our pelvis at 0.691 with pitch +15.3 -- we leaned instead of "
            "squatting; the jab moved nothing in 127 columns). A target that "
            "never moves makes 'keep a glove on it' cheapest, and the policy "
            "buys that by shortening the arm (stroke 0.298 -> 0.254, elbow "
            "0.029 -> 0.016) -- an optimum that only exists against furniture. "
            "Requires --training-mode standing, and refuses a crouch or a jab "
            "alongside it: all three write the opponent's rows, and one writer "
            "per row is the only thing that keeps whose command won answerable."
        ),
    )
    parser.add_argument(
        "--opponent-replay-speed",
        type=float,
        default=1.0,
        help=(
            "playback rate of --opponent-replay (0.25-1.0). Delivery is the "
            "open question, not fidelity: the frozen tracker delivered 36%% of "
            "a crouch ask and refuses fast wrist rows, so 1.0x may arrive as a "
            "slow one. Half speed keeps the shape and halves the wrist speed, "
            "and ego/replay_drop against ego/opponent_pelvis_h is what tells "
            "'the flag did not arrive' from 'the tracker refused it'."
        ),
    )
    parser.add_argument(
        "--opponent-replay-lift",
        type=float,
        default=0.0,
        help=(
            "vertical offset, in metres, added to the replay's whole descent "
            "(0 = play it verbatim). Verbatim starts the sandbag at its own "
            "0.766 m stand and drops it 755's 10.9 cm, landing at 0.657 m mean "
            "-- which is 755's own 0.6569 m, to the millimetre, so 0 is 'same "
            "absolute height'. Positive raises the body, i.e. asks for a "
            "shallower squat. Measured: +0.068 delivered 0.725 (4.3 cm of the "
            "10.9, because it cancelled 60% of the ask before the tracker saw "
            "it), and 0 delivers 0.710 -- the tracker saturates near 0.70 and "
            "hands back half of anything deeper. If the body refuses the "
            "descent, that is the tracker's limit, not this number's."
        ),
    )
    parser.add_argument(
        "--opponent-joint-replay",
        type=_common.existing_path,
        default=None,
        help=(
            "path to a baked table that also carries 755's 29 joint angles, "
            "played straight into the opponent's PD targets. This bypasses the "
            "five-link reference and the frozen lower controller entirely: "
            "the tracker answered a 10.9 cm crouch with 5.6 cm because five "
            "points say nothing about the knee, and the recording already has "
            "the knee. Requires a table baked after the joint array existed "
            "(--opponent-replay tables do not have it), --training-mode "
            "standing, and no crouch/jab/five-link replay alongside it. Watch "
            "ego/opponent_pelvis_h: the angles do not move the root, so a "
            "pelvis that stays at 0.766 means the body did not sink under its "
            "own legs."
        ),
    )
    parser.add_argument(
        "--opponent-joint-replay-speed",
        type=float,
        default=1.0,
        help=(
            "playback rate of --opponent-joint-replay (0.25-1.0). Unlike the "
            "five-link replay there is no tracker to slow it down, so 1.0 is "
            "the recording's own 50 fps against the 20 ms control step; lower "
            "it only when the PD loop cannot follow the recorded speed."
        ),
    )
    parser.add_argument(
        "--eval-crouch",
        type=float,
        default=None,
        help=(
            "crouch depth for the eval opponent (default: same as "
            "--opponent-crouch). The readout only means something against the "
            "posture being trained: a standing anchor improves while the "
            "crouching one does not, and that gap is the whole point."
        ),
    )
    parser.add_argument(
        "--self-crouch",
        type=float,
        default=0.0,
        help=(
            "forbid our own reference pelvis from standing taller than this "
            "many metres below --self-crouch-base (0 = off). This is the "
            "posture *we* train inside, not one we show the opponent: it goes "
            "on the ego's 225D target as ``min(emitted, ground + base - "
            "depth)``. The clamp rather than the offset used by "
            "--opponent-crouch is the whole point -- the pelvis row of the "
            "action is a residual around the live pelvis, so an offset is a "
            "bid the policy can answer out of its own stance budget, while "
            "``min`` is a ceiling it cannot pass. The ceiling is measured "
            "from the floor, not from the live pelvis: a live-pelvis cap "
            "re-issues 'this far below where you are' every step and sinks "
            "until the legs bottom out. Read the delivered height off "
            "pelvis_h against the startup line's ``self_crouch_ceiling``. "
            "Requires --training-mode selfplay; 0.12-0.20 is the training "
            "range, past 0.20 the knee solution reads as a sit-down."
        ),
    )
    parser.add_argument(
        "--eval-self-crouch",
        type=float,
        default=None,
        help=(
            "self-crouch depth for the eval simulator (default: same as "
            "--self-crouch). Pass 0 to measure the same weights upright -- "
            "the control that says whether the capability transferred or the "
            "policy only works folded. Requires --eval-interval."
        ),
    )
    parser.add_argument(
        "--self-crouch-base",
        type=float,
        default=0.71,
        help=(
            "the pelvis height, above the floor, of this checkpoint's own "
            "stance -- the reference the depth is subtracted from. Read it "
            "off ``eval/pelvis_h`` for the policy being resumed (0.706 for "
            "the v23 weight); the reset pose is not it, that is the nominal "
            "0.80 the body settles down from. A value too high makes the "
            "depth a no-op instead of a squat, too low makes it a stand-up "
            "command, so the startup line prints ``self_crouch_ceiling`` and "
            "the readout has to agree with it."
        ),
    )
    parser.add_argument(
        "--self-crouch-back",
        type=float,
        default=0.0,
        help=(
            "with --self-crouch, also sit our reference pelvis this many "
            "metres back, away from the opponent, in the floor plane (0 = "
            "straight down). It is a horizontal wall only: it cannot buy a "
            "centimetre of height, and the run that added 0.12 m under a "
            "0.34 m ceiling reported the same pelvis as the run without it. "
            "The reason to try it is posture, not depth -- with the feet "
            "pinned, dropping straight down sends the knees forward and the "
            "torso after them, and hips back should let the knees fold under "
            "a torso that stays upright -- but that half has never been "
            "measured, so move it in its own run and read ``tilt_deg`` / "
            "``pitch_deg`` at a fixed ceiling, never together with a depth "
            "change. Past 0.15 the centre of mass leaves com_support's "
            "0.22 m free zone in the other direction."
        ),
    )
    parser.add_argument(
        "--push-scale",
        type=float,
        default=1.0,
        help=(
            "multiply the periodic shove impulse by this (1 = the recipe "
            "every archived run used, 0 = no shoves). The shove arrives every "
            "1-3 s per fighter with up to 0.5 m/s of linear and 0.5-0.78 "
            "rad/s of angular velocity, and it is applied in eval too, so it "
            "is the one disturbance that can make a fighter fall with nothing "
            "wrong with its boxing. Read the fall rate against it: at 2048 "
            "worlds there are ~1024 shoves per second, so fallen_fraction "
            "divided by that is the per-shove fall probability. 0 answers "
            "'does it fall on its own', 0.5 answers 'is the size the "
            "problem', 1 keeps the archived yardstick."
        ),
    )
    parser.add_argument(
        "--eval-push-scale",
        type=float,
        default=None,
        help=(
            "shove scale for the eval simulator (default: same as "
            "--push-scale). Pass 0 to measure balance with no disturbance at "
            "all; exchange is no longer comparable to an archived run at that "
            "point, so read it next to eval/resets, which is."
        ),
    )
    parser.add_argument(
        "--push-ramp",
        type=int,
        default=0,
        help=(
            "grow the shove from push-scale*push-floor up to push-scale in "
            "this many updates, counted from the update this run was resumed "
            "at (0 = constant, the archived recipe). Use it when the question "
            "is 'how big a shove can this body take' rather than 'can it "
            "box': a "
            "constant full-amplitude shove from step zero is an exam the "
            "fighter has never practised for, and its fall rate then measures "
            "the exam rather than the skill. The eval simulator is never "
            "ramped -- the readout has to stay on one yardstick."
        ),
    )
    parser.add_argument(
        "--push-floor",
        type=float,
        default=0.5,
        help=(
            "amplitude the ramp starts at, as a fraction of --push-scale "
            "(default 0.5). 0 makes the first updates shove-free, which is "
            "only useful as a control: with nothing pushing, the fall rate "
            "measures the policy's own balance and nothing else."
        ),
    )
    parser.add_argument(
        "--reset-lr",
        type=float,
        default=None,
        help=(
            "on resume, move every role's step to this rate. The KL "
            "controller is proportional, so against a frozen opponent -- "
            "where the policy converges and an update moves almost nothing "
            "-- it ratchets the rate up with nothing to push it back: 1.5e-4 "
            "to 9.2e-4 over 100 updates while KL stayed at 0.003. That number "
            "is baked into the checkpoint as the schedule, so unfreezing "
            "starts the run 6x above the step the same weights trained at. "
            "The value is explicit because config.learning_rate (1e-5) is "
            "only the initial value, not the operating point. Needs "
            "--resume."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="new empty training output directory",
    )
    parser.add_argument(
        "--updates",
        type=int,
        default=40000,
        help="Additional PPO iterations to run (default: 40000)",
    )
    parser.add_argument(
        "--device",
        default="cuda:0",
        help="PyTorch device after CUDA_VISIBLE_DEVICES remapping",
    )
    parser.add_argument("--num-envs", type=int)
    args = parser.parse_args(argv)
    if not (
        args.supervised_checkpoint
        or args.resume
        or args.prior_checkpoint
        or args.policy_checkpoint
    ).is_file():
        parser.error("Initialization must be a checkpoint file")
    if args.allow_resume_code_change and not args.resume:
        parser.error("--allow-resume-code-change requires --resume")
    if args.updates <= 0:
        parser.error("--updates must be positive")
    if args.opponent_pool_capacity < 2 or args.opponent_refresh_updates < 1:
        parser.error(
            "Opponent pool needs >=2 slots and a positive refresh interval"
        )
    if args.opponent_frozen:
        if args.training_mode != "selfplay":
            parser.error(
                "--opponent-frozen requires --training-mode selfplay"
            )
        if len(set(args.opponent_frozen)) != len(args.opponent_frozen):
            parser.error("--opponent-frozen repeats a checkpoint")
        if args.opponent_pool_capacity != 8 or (
            args.opponent_refresh_updates != 256
        ):
            print(
                "[args] --opponent-pool-capacity and "
                "--opponent-refresh-updates are ignored while the opponent "
                "is frozen",
                flush=True,
            )
    if args.eval_interval < 0 or args.eval_worlds < 1 or args.eval_steps < 1:
        parser.error("Eval needs a nonnegative interval and positive sizes")
    if args.eval_device and not (
        str(args.eval_device).startswith("cuda:")
        and str(args.eval_device)[5:].isdigit()
    ):
        # A bare "cuda" would resolve through torch.cuda.current_device() and
        # silently land back on the training GPU, which is the failure this
        # flag exists to avoid.
        parser.error("--eval-device must include an index, e.g. cuda:1")
    if args.entropy_coef is not None and args.entropy_coef < 0:
        parser.error("--entropy-coef must be nonnegative")
    if args.std_max < 0:
        parser.error("--std-max must be nonnegative (0 disables it)")
    if args.std_fixed < 0:
        parser.error("--std-fixed must be nonnegative (0 disables it)")
    if not 1.0 <= args.balance_exponent <= 8.0:
        parser.error(
            "--balance-exponent must lie in [1, 8]; below 1 the fall band is "
            "concave and charges more at 0.44 m than at 0.31 m"
        )
    if args.desired_kl is not None and not 0 < args.desired_kl < 10:
        parser.error("--desired-kl must lie in (0, 10)")
    if args.gamma is not None and not 0 < args.gamma <= 1:
        parser.error("--gamma must lie in (0, 1]")
    if args.gae_lambda is not None and not 0 <= args.gae_lambda <= 1:
        parser.error("--gae-lambda must lie in [0, 1]")
    if args.match_bonus < 0:
        parser.error("--match-bonus must be nonnegative (0 disables it)")
    if args.critic_warmup < 0:
        parser.error("--critic-warmup must be nonnegative")
    eval_crouch = (
        args.opponent_crouch if args.eval_crouch is None else args.eval_crouch
    )
    for flag, value in (
        ("--opponent-crouch", args.opponent_crouch),
        ("--eval-crouch", eval_crouch),
    ):
        # Keep in step with ``CrouchReference.LIMIT``. 0.20 is the largest
        # depth that still reads as a squat; past that it is a probe, and the
        # number worth reading is whether the pelvis actually follows.
        if not 0.0 <= value <= 0.60:
            parser.error(
                f"{flag} must lie in [0, 0.60] m; past 0.20 the knee solution "
                "stops reading as a squat, and past 0.60 the offset stops "
                "being a posture probe and starts being a fall command"
            )
    if not 0.0 <= args.opponent_crouch_back <= 0.15:
        parser.error(
            "--opponent-crouch-back must lie in [0, 0.15] m; past 0.15 the "
            "pelvis sits behind the heel line by more than a foot length and "
            "the squat turns into a step back"
        )
    if args.opponent_crouch_back and not args.opponent_crouch:
        parser.error(
            "--opponent-crouch-back has no meaning without --opponent-crouch"
        )
    if not 0.30 <= args.opponent_crouch_base <= 1.20:
        parser.error(
            "--opponent-crouch-base must lie in [0.30, 1.20] m: it is the "
            "opponent's standing pelvis height, and 0.30 is the fall line"
        )
    if args.self_jab_period:
        cycle = (
            args.self_jab_load
            + args.self_jab_extend
            + args.self_jab_hold
            + args.self_jab_retract
        )
        # The sandbag's [0.56, 5.0] window is not the question here. That one
        # is a floor on how often a knife can be waved at the policy; this one
        # is a floor on what a 0.02 s control loop can resolve. A 0.227 s
        # punch is 11.35 steps, and 0.12 s is 6 -- below that the trajectory
        # is a square wave the tracker cannot follow, and the run would be
        # measuring the tracker rather than the technique.
        if not 0.12 <= args.self_jab_period <= 1.0:
            parser.error(
                "--self-jab-period must lie in [0.12, 1.0] s: below 0.12 s "
                "the cycle is six control steps and the tracker, not the "
                "policy, sets the cadence; above 1 s the arm has stopped "
                "being a metronome and the reward already covers it"
            )
        if cycle > args.self_jab_period + 1e-6:
            parser.error(
                f"--self-jab-load + --self-jab-extend + --self-jab-hold + "
                f"--self-jab-retract is {cycle:.3f} s, longer than "
                f"--self-jab-period {args.self_jab_period:.3f} s: the arm "
                "would be asked to start the next punch before finishing this "
                "one. A sum that fills the period exactly is fine -- the "
                "load dwell is explicit, so there is nothing to reserve -- "
                "so cut a leg or raise the period by whatever the sum is over"
            )
        if not 0.05 <= args.self_jab_reach <= 0.35:
            parser.error(
                "--self-jab-reach must lie in [0.05, 0.35] m; 0.17 is the "
                "arm's shortening between 20 and 83 deg, and past 0.35 the "
                "cocked pose is behind the shoulder, which no elbow can reach "
                "without the body moving with it"
            )
        if args.training_mode != "standing":
            parser.error(
                "--self-jab-period requires --training-mode standing: in "
                "selfplay our wrist rows are the policy's own output, and a "
                "scripted arm on top of that is two controllers on one joint"
            )
    if args.opponent_jab_period:
        # Keep in step with ``JabReference.CYCLE``. A period shorter than one
        # punch never returns the arm to the guard, so the reference becomes a
        # permanently extended arm -- a push, not a jab, and one the policy
        # cannot lose to.
        if not 0.56 <= args.opponent_jab_period <= 5.0:
            parser.error(
                "--opponent-jab-period must lie in [0.56, 5.0] s: below 0.56 "
                "the arm never returns to the guard, and above 5 s the target "
                "has stopped moving (use 0 to say that)"
            )
        if not 0.05 <= args.opponent_jab_reach <= 0.60:
            parser.error(
                "--opponent-jab-reach must lie in [0.05, 0.60] m; past 0.60 "
                "the fist is beyond the arm's own length and the reference "
                "stops being a pose the tracker can reach"
            )
        if args.training_mode != "standing":
            parser.error(
                "--opponent-jab-period requires --training-mode standing: in "
                "selfplay the opponent's reference is its own policy output, "
                "and a scripted arm on top of that is two controllers on one "
                "joint"
            )
    if args.opponent_replay is not None:
        if args.training_mode != "standing":
            parser.error(
                "--opponent-replay requires --training-mode standing: in "
                "selfplay the opponent's reference is its own policy output, "
                "and a replay on top of that is two controllers on one joint"
            )
        # One writer per row. Each of these three owns the opponent's 225D
        # reference -- the crouch its pelvis row, the jab a wrist row, the
        # replay all five -- and letting two run would mean the later one
        # silently deletes the earlier one's work while the log still claims
        # both. That failure mode has no metric: the columns look like a
        # tracker refusing a command that was never delivered.
        for flag, value in (
            ("--opponent-crouch", args.opponent_crouch),
            ("--opponent-jab-period", args.opponent_jab_period),
        ):
            if value:
                parser.error(
                    f"{flag} contradicts --opponent-replay: both write the "
                    "opponent's reference rows and the replay would overwrite "
                    "the other's on every step. Run them as separate "
                    "experiments, or drop the flag to let the replay own the "
                    "whole body"
                )
        if not 0.25 <= args.opponent_replay_speed <= 1.0:
            parser.error(
                "--opponent-replay-speed must lie in [0.25, 1.0]: below a "
                "quarter speed the recording stops reading as a fighter and "
                "becomes a slowly drifting pose, which is the statue this "
                "flag exists to replace"
            )
        if not -0.10 <= args.opponent_replay_lift <= 0.20:
            parser.error(
                "--opponent-replay-lift must lie in [-0.10, 0.20] m: the "
                "recording descends 0.12 m, so a lift outside that range "
                "either puts the sandbag on the 0.30 m fall line or lifts it "
                "above its own stand, and both read as a broken replay rather "
                "than as a posture"
            )
        if not args.opponent_replay.exists():
            # ``existing_path`` already refuses a missing table at parse time;
            # kept as a guard because the path is also accepted by callers that
            # build the namespace directly.
            parser.error(
                f"--opponent-replay table is missing: {args.opponent_replay}"
            )
    if args.opponent_joint_replay is not None:
        if args.training_mode != "standing":
            parser.error(
                "--opponent-joint-replay requires --training-mode standing: in "
                "selfplay the opponent's body is its own policy, and writing "
                "joint targets on top of that is two controllers on one joint"
            )
        # This one bypasses the reference contract, so it cannot be combined
        # with anything that edits it -- not because the rows would clash
        # (there are no rows) but because the edits would be read by a tracker
        # whose output is then discarded. A crouch that is computed, fed to a
        # controller, and thrown away is worse than no crouch: it costs the run
        # and teaches nothing.
        if args.opponent_replay is not None:
            parser.error(
                "--opponent-joint-replay and --opponent-replay both drive the "
                "opponent; the joint replay replaces the tracker's output "
                "instead of editing its input, so the five-link replay's rows "
                "would be computed and then discarded"
            )
        for flag, value in (
            ("--opponent-crouch", args.opponent_crouch),
            ("--opponent-jab-period", args.opponent_jab_period),
        ):
            if value:
                parser.error(
                    f"{flag} contradicts --opponent-joint-replay: those edit "
                    "the five-link reference the tracker reads, and the joint "
                    "replay discards the tracker's answer"
                )
        if not 0.25 <= args.opponent_joint_replay_speed <= 1.0:
            parser.error(
                "--opponent-joint-replay-speed must lie in [0.25, 1.0]: below "
                "a quarter speed the recording stops reading as a fighter"
            )
        if not args.opponent_joint_replay.exists():
            parser.error(
                "--opponent-joint-replay table is missing: "
                f"{args.opponent_joint_replay}"
            )
    if args.spawn_gap:
        if not 0.30 <= args.spawn_gap <= 1.90:
            parser.error(
                "--spawn-gap must lie in [0.30, 1.90] m: 0.30 is the fall "
                "line and 1.90 is inside the 2.0 m spawn, which would make "
                "the flag a no-op that reads as a mistake"
            )
        if args.training_mode != "standing":
            parser.error(
                "--spawn-gap requires --training-mode standing: in selfplay "
                "the opponent's start pose is its own policy output, and "
                "writing its root at reset is not a placement of the drill"
            )
    if args.gap_wall:
        if not 0.55 <= args.gap_wall <= 1.30:
            parser.error(
                "--gap-wall must lie in [0.55, 1.30] m or be 0: below 0.55 it "
                "fires at the winner's own station and above 1.30 it never "
                "fires"
            )
        if args.spawn_gap and args.gap_wall <= args.spawn_gap:
            parser.error(
                "--gap-wall must be wider than --spawn-gap, otherwise every "
                "round ends on its first step"
            )
        if args.gap_wall_start is None:
            args.gap_wall_start = args.gap_wall
        if not args.gap_wall <= args.gap_wall_start <= 1.30:
            parser.error(
                "--gap-wall-start must lie between --gap-wall and 1.30 m: "
                "starting inside the target would tighten on the first "
                "update, and starting past 1.30 means the wall never fires "
                "until the schedule has already spent itself"
            )
        if args.gap_wall_step < 0.0:
            parser.error(
                "--gap-wall-step is metres per update and cannot be "
                "negative: the wall only ever tightens"
            )
        if args.training_mode != "standing":
            parser.error(
                "--gap-wall requires --training-mode standing: in selfplay "
                "the distance is the opponent's own choice, and ending the "
                "round for it is a rule neither fighter was trained under"
            )
    elif args.gap_wall_start is not None or args.gap_wall_step:
        parser.error(
            "--gap-wall-start / --gap-wall-step without --gap-wall would "
            "tighten a wall that is switched off, i.e. a curve on a chart "
            "that changes nothing"
        )
    if (
        args.opponent_crouch_mode == "clamp"
        and args.opponent_crouch
        and args.opponent_crouch_base - args.opponent_crouch < 0.30
    ):
        # Height-only referee rule (``evaluation/runtime/fall_rules.py``): both
        # fighters are checked against 0.30 m, the sandbag included. A ceiling
        # under the line is not a deep squat, it is a command that ends the
        # round on the first step -- and the policy would learn that a low
        # opponent is a free point rather than a target to hit.
        parser.error(
            f"--opponent-crouch {args.opponent_crouch} under "
            f"--opponent-crouch-base {args.opponent_crouch_base} puts the "
            f"opponent's ceiling at "
            f"{args.opponent_crouch_base - args.opponent_crouch:.3f} m, below "
            "the 0.30 m fall line"
        )
    # The 0.30 line is the referee's; this one is the legs'. FK on the same
    # URDF puts the deepest flat-foot squat at 0.496 m of pelvis (knee 1.812,
    # hip -0.940, ankle-pitch on its own lower limit), so a ceiling below that
    # asks the frozen tracker for a leg length it does not have. It answers
    # with a compromise measured at 0.58 m -- higher than the 0.50 the body
    # would have reached if the ceiling had been honest -- which is exactly the
    # "the pelvis barely moves" report this guard exists to prevent.
    from holoboxing.training.standing_reference import CrouchReference

    if (
        args.opponent_crouch_mode == "clamp"
        and args.opponent_crouch
        and args.opponent_crouch_base - args.opponent_crouch
        < CrouchReference.FOOT_FLOOR
    ):
        parser.error(
            f"--opponent-crouch {args.opponent_crouch} under "
            f"--opponent-crouch-base {args.opponent_crouch_base} puts the "
            f"opponent's ceiling at "
            f"{args.opponent_crouch_base - args.opponent_crouch:.3f} m, below "
            f"the {CrouchReference.FOOT_FLOOR:.3f} m the legs bottom out at "
            "with the sole flat; the tracker will deliver about a third of "
            "the ask and settle above the floor it could have reached. Ask "
            f"for {args.opponent_crouch_base - CrouchReference.FOOT_FLOOR:.3f}"
            " m instead"
        )
    if args.eval_crouch is not None and not args.eval_interval:
        parser.error("--eval-crouch requires --eval-interval")    # 0.30, not the 0.60 probe ceiling: the ceiling sits at base - depth, so
    # 0.30 leaves the pelvis at ~0.41 m, and below that the balance band --
    # charged from 0.45 down -- pays the policy to fight the reference instead
    # of holding a posture. The clamp is a wall, so depth is honest now: 0.12
    # means 12 cm, not "however far the legs get".
    if not 0.0 <= args.self_crouch <= 0.30:
        parser.error(
            "--self-crouch must lie in [0, 0.30] m; 0.12-0.20 is the training "
            "range, and past 0.30 the ego's own pelvis is inside the balance "
            "band, where the reward pays it to stand back up"
        )
    if not 0.30 <= args.self_crouch_base <= 1.20:
        parser.error(
            "--self-crouch-base must lie in [0.30, 1.20] m: it is the pelvis "
            "height of the stance the depth is measured from, and 0.30 is the "
            "fall line, not a stance"
        )
    if args.self_crouch and args.self_crouch_base - args.self_crouch < 0.30:
        # Not a style objection: 0.30 m is where the referee calls a fall, so
        # a ceiling under it is a command to be knocked out, and the run would
        # measure the reflex to stand up rather than the squat.
        parser.error(
            f"--self-crouch {args.self_crouch} under --self-crouch-base "
            f"{args.self_crouch_base} puts the ceiling at "
            f"{args.self_crouch_base - args.self_crouch:.3f} m, below the "
            "0.30 m fall line"
        )
    if args.self_crouch and args.training_mode == "paired":
        # Paired trains both roles from one set of weights, so role 0 crouching
        # alone is two tasks at once with no way for the actor to tell them
        # apart.
        #
        # ``standing`` used to be refused here too, on the argument that "the
        # warm-up replaces the whole reference every step, so a posture that
        # competes with that hold is not the run's posture". That is wrong:
        # ``WorldStandingReference.apply`` writes ``output[role_rows] = fixed``
        # with ``role_rows = slice(self.role, None, 2)`` and ``self.role`` is
        # 1, so the warm-up only ever overwrites the *opponent's* rows. Our
        # reference is the policy's own 225D output, decoded by
        # ``CommonLower.autonomous``, which is the same object
        # ``--self-crouch`` caps in self-play. A role-0 clamp therefore
        # composes with the hold instead of fighting it, and refusing it closed
        # the one drill that trains "box while squatting" against the same
        # crouching sandbag the run is being tested on.
        parser.error(
            "--self-crouch cannot be used with --training-mode paired: paired "
            "trains both roles from one set of weights, so role 0 crouching "
            "alone is not a posture the policy can hold"
        )
    if args.eval_self_crouch is not None:
        if not args.eval_interval:
            parser.error("--eval-self-crouch requires --eval-interval")
        if not 0.0 <= args.eval_self_crouch <= 0.30:
            parser.error("--eval-self-crouch must lie in [0, 0.30] m")
    if not 0.0 <= args.self_crouch_back <= 0.15:
        parser.error(
            "--self-crouch-back must lie in [0, 0.15] m; past 0.15 the centre "
            "of mass leaves com_support's 0.22 m free zone on the far side "
            "and the table charges the sit-back instead of the fall"
        )
    if args.self_crouch_back and not args.self_crouch:
        parser.error("--self-crouch-back has no meaning without --self-crouch")
    if not 0.0 <= args.push_scale <= 3.0:
        parser.error("--push-scale must lie in [0, 3]")
    if args.push_ramp < 0:
        parser.error("--push-ramp must be >= 0 updates")
    if not 0.0 <= args.push_floor <= 1.0:
        parser.error("--push-floor must lie in [0, 1]")
    if args.push_ramp and not args.push_scale:
        # A ramp from 0 to 0 never leaves the ground: it reads as a curriculum
        # in the log and is a no-op in the simulator.
        parser.error("--push-ramp has nothing to ramp with --push-scale 0")
    if args.eval_push_scale is not None:
        if not args.eval_interval:
            parser.error("--eval-push-scale requires --eval-interval")
        if not 0.0 <= args.eval_push_scale <= 3.0:
            parser.error("--eval-push-scale must lie in [0, 3]")
    if args.reset_lr is not None and not args.resume:
        parser.error("--reset-lr only applies to --resume")
    if args.pool_reset and not args.resume:
        parser.error("--pool-reset only applies to --resume")
    if args.pool_reset and args.opponent_frozen:
        parser.error("--pool-reset contradicts --opponent-frozen")
    if args.allow_mode_change and not args.resume:
        parser.error("--allow-mode-change only applies to --resume")
    if args.allow_mode_change and args.training_mode != "standing":
        # It opens exactly one direction. Accepting it in the other modes
        # would mean accepting it where the pool is still the opponent, which
        # is the case the gate exists to refuse.
        parser.error(
            "--allow-mode-change is only meaningful with "
            "--training-mode standing: it opens self-play -> standing, the "
            "direction that drops the opponent pool"
        )
    if not 1 <= args.critic_warmup_lr <= 1000:
        parser.error("--critic-warmup-lr must lie in [1, 1000]")
    if not 0 < args.shape_scale <= 1:
        parser.error(
            "--shape-scale must lie in (0, 1]; above 1 would raise the price "
            "of the hints, which is a different experiment"
        )
    if args.match_bonus > 0:
        # The penalty for not saying this is a run that looks like a failure:
        # the terminal term is weighted (1-gamma) like everything else, so at
        # 0.995 its contribution to the return is ~1e-6 of its face value.
        gamma = args.gamma if args.gamma is not None else 0.995
        if gamma < 0.999:
            parser.error(
                "--match-bonus does nothing at gamma < 0.999: the last step "
                "of a 3000-step round is discounted to ~1e-6. Pass --gamma "
                "0.9999 (and --critic-warmup)."
            )
    try:
        budget = budget_from_arguments(args, started_at=started_at)
    except ValueError as error:
        parser.error(str(error))
    config = (
        TrainConfig(**json.loads(args.config.read_text()))
        if args.config
        else TrainConfig()
    )
    changes = {
        k: v
        for k, v in {
            "num_envs": args.num_envs,
            "seed": args.seed,
            "entropy_coef": args.entropy_coef,
            "desired_kl": args.desired_kl,
            "gamma": args.gamma,
            "lam": args.gae_lambda,
        }.items()
        if v is not None
    }
    config = replace(config, **changes)
    args.num_envs, args.seed, args.action_dim = (
        config.num_envs,
        config.seed,
        config.action_dim,
    )
    from holoboxing.training.scripts.train_mujoco import train

    with budget.handle_signals():
        train(args, config, time_budget=budget)


if __name__ == "__main__":
    main()
