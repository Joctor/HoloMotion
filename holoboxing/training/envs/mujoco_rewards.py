"""Original sandbag reward functions with named MuJoCo state selections."""

from holoboxing.training.envs.entities import SceneEntityCfg
from holoboxing.training.tasks.combat.mdp import rewards
from holoboxing.training.tasks.combat.config.sandbag import (
    BODY_NAMES,
    JOINT_NAMES,
)


def entity(name, bodies=None):
    return SceneEntityCfg(
        name,
        body_names=bodies,
        body_ids=[BODY_NAMES.index(n) for n in bodies]
        if bodies
        else slice(None),
    )


def joint_limits(env, asset_cfg):
    data = env.scene[asset_cfg.name].data
    q, limits = data.joint_pos, data.soft_joint_pos_limits
    return (
        (limits[..., 0] - q).clamp_min(0) + (q - limits[..., 1]).clamp_min(0)
    ).sum(-1)


# Approach shaping has to retire or it outbids the scoreboard.
#
# Per-step weights are multiplied by the 0.02 s control period and paid on all
# 3000 steps of a round, so a weight of 2.0 on ``range`` is worth 120 reward for
# parking 0.88 m from the opponent for a full minute. A clean round of boxing
# lands maybe one point per second, and a point is worth 1.6, so parking was
# worth about twice as much as actually fighting. The walk in still has to be
# paid for first -- it is the only thing that works at 2 m -- so the attractor
# keeps full strength for the first 15 updates and is handed over to the
# scoring terms by update 45. It is now a floor, not a home: at 0.25 it was
# still worth 7.5 per round at update 257, which twelve soft punches match.
RANGE_HANDOVER = (15, 45)
# 0.25 -> 0.14 at the floor: the annealed range term was still paying 7.5/round
# at update 257, the largest single line of proximity income, and it is a pure
# "stand at the right distance" rate that says nothing about what the hands do
# there. The closing behaviour it bought is already in the checkpoint (gap
# 0.83 -> 0.74 m), so the money is better spent on the punch.
#
# 0.14 -> 0.30, because the 0.74 m that floor was priced against turned out to
# be a ceiling. Run 66 (press 3.0) and the press-8.0 run after it both park at
# 0.73-0.75 m while the winner fights at 0.576, and the arithmetic of that
# 18 cm is unforgiving: at 0.754 m a 0.75 m arm only lands fully extended, so
# every touch needs a full retract-and-fire cycle and contact time saturates at
# 0.27; at 0.576 the elbow keeps 0.18 m of slack and the same hand can re-fire
# in place, which is how blue 755 holds 0.88 of the round. The scoreboard
# already pays ~88/round for that jump, so this term is not here to buy it --
# it is the small, return-neutral nudge that tips a knife-edge basin the policy
# has not found on its own. Narrowing ``outer_sigma`` (0.50 -> 0.30) is the
# half that matters: at the old shape 0.754 m still scored 0.92 of the plateau,
# i.e. the term told the fighter it had already arrived.
#
# 0.30 -> 0.55 after that prediction was tested: 30 updates under 0.30 took the
# gap from 0.754 to 0.730 m and contact from 0.266 to 0.306, which is +0.017 of
# contact per centimetre of gap and extrapolates contact 0.45 to a gap of
# 0.644 -- inside half a centimetre of where blue 755 stands. So the aim point
# was right and the *rate* was the problem: -1.0 mm of gap per update needs 180
# updates to finish. 0.55 with a 0.20 outer sigma is 1.7x the pressure at the
# current 0.73 and 2.4x the slope over the remaining 12 cm, and it still pays
# 0.66 of the plateau at 0.754 (so it cannot be farmed by standing still).
RANGE_WEIGHT = (1.8, 0.55)

# The terms the referee also pays for, i.e. the ones that are the objective
# rather than a hint about how to reach it. ``shape_scale`` multiplies every
# *other* weight and nothing here: shrinking the shaping is an experiment in
# "how much of this policy is chasing the hints", and scaling the scoreboard
# alongside it would change the question to "how little do I care about
# boxing". ``ko_terminal`` and ``match_bonus`` are terminal results, not
# hints, so they sit on this side of the line.
SCORING_TERMS = frozenset(
    {"official_point", "taken_point", "ko_terminal", "match_bonus"}
)


def annealed(iteration, bounds, values):
    """Linear hand-over between two weights, clamped outside ``bounds``."""
    first, last = bounds
    if last <= first:
        return values[-1]
    t = min(max((iteration - first) / (last - first), 0.0), 1.0)
    return values[0] + (values[1] - values[0]) * t


def terms(
    agent,
    iteration=0,
    *,
    balance_exponent=4.0,
    shape_scale=1.0,
    match_bonus=0.0,
    match_scale=8.0,
):
    own = entity(agent)
    sensor = entity("contact_sensor_" + agent)
    if agent == "robot_B":
        return [
            (
                "stand_still",
                1.0,
                rewards.stand_still_reward,
                dict(asset_cfg=own),
            ),
            (
                "balance",
                1.0,
                rewards.balance_reward,
                dict(asset_cfg=own, upright_threshold=0.7, with_angular=True),
            ),
        ]
    # Weights are per second of reward: the environment multiplies every term by
    # the 0.02 s control period, so an event-style weight of 80 pays 1.6 per
    # scoring event and a bounded weight of 6.0 pays at most 6.0 per second.
    table = [
        # --- Official score: the only events the referee also pays for ---
        # 190 rather than 100: at update 257 the measured income split was
        # 17.5/round on the three *proximity rates* (range + guard + drive),
        # 9.1 on completed punches and 4.3 on points -- i.e. 52% of the money
        # paid for standing in the right place at 0.72 m/s and only 13% for
        # clearing the referee's gate. The impulse reading fell monotonically
        # from 1.50 to 1.24 N*s over those 43 updates while contact rose, which
        # is what a policy looks like when proximity is a rate and force is an
        # event: staying near pays every second, hitting hard pays once. 190
        # puts a point at 3.8 and a ten-point round at +38, five times the
        # whole proximity budget, so the cheapest way to the ceiling is now to
        # score rather than to loiter.
        #
        # 420 -> 255, fold_floor back to its identity. Run 4301-4320 paid the
        # fold 0.6-1.0 for twenty updates and `elbow_flex` went 0.010 -> 0.007:
        # sitting down. The reason is that a fold is not an action that can be
        # bought at this station -- at 0.672 m the shoulder-to-plate distance is
        # 0.34 m (`reach_m`), so a straight arm reaches and the elbow has no
        # reason to bend. The fold is a *property of* 0.575 m, not a lever that
        # gets us there, so the factor was a flat 40% tax on every point with no
        # differential in it. 255 = 190 x 2.04 / 1.52 keeps the realised price
        # at the station this run holds exactly where it was (387.6).
        #
        # 420 from 190, because the fold factor below multiplies every point by
        # 0.60-1.00 and the total paid out must not change with it: at the pose
        # this run actually holds (pgap 0.672, ``elbow_flex`` 0.01) the old
        # table paid 190 * (1 + 2.0 * 0.52) = 387.6 per point and the new one
        # pays 420 * 1.52 * 0.604 = 385.6, i.e. -0.5%. Scale is invisible to a
        # normalised advantage anyway; what is not invisible is the ratio to
        # the other terms, and holding the realised price fixed holds all ten
        # of those ratios where 4241-4300 left them. All the new money is the
        # 38% a folded arm collects from the same station.
        #
        # 430 once the distance premium is gone. With ``pocket_bonus=0`` the
        # point is a flat price again, and 430 is what 220 * (1 + 0.957) came
        # to at the 0.647 m station, so every other term in the table keeps the
        # ratio it was tuned against. The premium is gone because it is no
        # longer the only cursor for distance: ``--self-jab-reach`` puts the
        # guard beside the plate, and the station then follows from arm
        # geometry rather than from a cash prize for standing in a spot.
        (
            "official_point",
            430.0,
            rewards.rule_point_reward,
            dict(
                asset_cfg=own,
                # Priced on the event, not on the state: a point scored with the
                # pelvises 0.60 m apart pays 2x, one scored at 0.75 m or further
                # pays what it always did. This is the first term in the table
                # that is a function of the distance *at the moment of scoring*
                # rather than of the distance itself, which is why it cannot be
                # outbid or farmed the way ``range`` was (22 a round, 2.4% of
                # income, against 75 points a round for standing 7 cm further
                # back -- see ``rule_point_reward`` for that arithmetic).
                #
                # 2.0 -> 1.0 after run 4241-4300: at 2.0 the gap closed 7.3 cm
                # and contact rose 13%, but the raw point rate did not move
                # (0.21 vs 0.22) and 8.5 points per second of contact came back
                # where 10.4 went in -- the arm was paid to lengthen, not to
                # fold (``elbow_flex`` 0.14 -> 0.01). Half the bonus, and the
                # fold gets the rest of it below.
                # Folded guard, not folded hit, and a whole trajectory rather
                # than a price. Seven attempts to buy the station and the fold
                # through this table are on record (pocket 2.0 -> 1.0 -> 0, the
                # ramp -> the triangle, the fold tax, the cycle price, the
                # stroke price) and the ceiling never moved off 202 points:
                # a price is a bid the policy may decline, so it kept the body
                # it had and collected whatever the cheap version paid. The
                # distance premium is now zero, and the gait is being written
                # into the reference instead (``--self-jab-period``).
                pocket_bonus=0.0,
                # 255 -> 220 with the triangle below, so that the realised
                # price at 0.647 m -- the station of the best run on record --
                # is unchanged: 220 * (1 + 0.957) = 430.5 against the ramp's
                # 255 * 1.687 = 430.2. Scale is invisible to a normalised
                # advantage; the ratio to the other nine terms is not, so the
                # weight has to follow any change in the shape.
                #
                # Why a triangle: 4431-4470 held 0.60 m, collected the full
                # x2.0, and scored 152 a round against 202 at 0.647. A ramp
                # that is monotone in distance can only ever say "closer"; at
                # 0.60 the fist is 6.7 cm from the plate and the elbow is
                # locked, so "closer" stopped meaning "better" and the term
                # paid 50 points a round for the privilege. The apex sits at
                # 0.65 and the near edge at 0.58, which is the only way this
                # table can say "close, but not on top of him".
                pocket_peak_m=0.65,
                pocket_near_m=0.58,
                pocket_far_m=0.74,
                # Off, and kept as a parameter rather than deleted: the branch
                # is the only place in the table that prices an elbow, and the
                # next attempt (a guard that stays folded, not a hit made folded)
                # will want the same expression with a different reading of
                # ``elbow_flexion``. 4301-4320 is the evidence for leaving it at
                # 1.0: 20 updates of 0.6 moved the fold by -0.003.
                fold_floor=1.0,
            ),
        ),
        # -140: 2.8/point against 3.8 paid for a point scored, i.e. the table
        # breaks even when the exchange runs at 1:1.357 (0.737). Five prices
        # have now been tried on the real log and the useful quantity is not
        # the price but the *margin* between break-even and the exchange the
        # policy actually runs, because that margin is what the shaping pays:
        #
        #   price  break-even  measured exchange  margin     outcome
        #   -60    0.316       0.625              -98%       free lunch
        #   -120   0.632       0.44               +44%       passive
        #   -190   1.000       0.645              +55%       collapse
        #   -80    0.421       0.733              -43%       no defence
        #   -140   0.737       0.733              +0%        under test
        #
        # A margin of ~0 puts break-even just under what the policy can do, so
        # a small improvement turns the trade positive and a small regression
        # turns it negative. -120 sat 44% above the measured 0.44, which is
        # why 1851-1937 lost volume (touch 5.98% -> 3.44%) with conv unchanged
        # at 19.9 touch-steps per point: the technique held, the willingness
        # did not. -80 puts break-even at 0.421, 4% under the measured 0.44.
        # That is not a return to -60's free lunch -- -60 needed a 2x cushion
        # and got one. Do not read 1:1 (-190) as the goal: in self-play the
        # exchange only reaches 1.0 at convergence, because the opponent is
        # this policy's own history, so 1:1 pricing before convergence pays
        # the policy to stop punching, which is exactly what 704-953 did.
        #
        # The neighbouring prices, for reference:
        #
        #   -60  (1.2/pt, break-even 1:3.17) paid a 3.17:1 rate for a fight
        #        the policy was losing 1.6:1, so trading punches was
        #        profitable and task read +9.2/round while the referee had it
        #        behind on points.
        #   -190 (3.8/pt, break-even 1:1.00) assumed a 1:1 fight that this
        #        policy never reached. Over updates 704-953 it settled at
        #        1:1.55 and every punch was booked as a loss, so it did the
        #        only rational thing: volume fell 11.8 -> 5.2 per round,
        #        score fell 8.4 -> 3.9, conceded fell just 12.4 -> 9.7
        #        (elasticity 0.38 -- being hit tracks standing in range, not
        #        throwing), and task went from -24.7 to -49.0.
        #
        # At -80 the passive in-range state (range + guard + closing, about
        # 9.5/round with no punches) was worth about the same as an attacking
        # state at the 0.44 trade measured then, so the choice between them
        # was decided by the punching income rather than by the price of being
        # hit. That held for 900 updates and stopped holding: by 2600 the
        # exchange ran 0.733 over the pool, the margin was -43%, and trading
        # punches had become free money -- the price of being hit never
        # entered the objective at any state the policy visited.
        #
        # What that cost is visible in the eval columns, not in the exchange,
        # because the exchange is only the *ratio* of two offences. Splitting
        # every eval point of 1875-2600 by who fought whom:
        #
        #   ego   opp    scored  conceded  conceded / opponent's own score
        #   2400  2000   50.59   30.62     30.62 / 29.27 = 1.05
        #   2600  2000   54.54   29.39     29.39 / 29.27 = 1.00
        #   2600  2400   54.37   48.80     48.80 / 50.59 = 0.96
        #
        # Two readings, each self-consistent to 1%. Scoring is invariant to
        # the opponent (54.54 vs 54.37 for the same weights). Conceding is
        # whatever the opponent scores on his own terms, so the defensive
        # multiplier has been 1.00 for 900 updates -- no defensive skill was
        # ever acquired, at any price tried so far. The exchange therefore
        # only ever measured the opponent, and what it plateaued against
        # after 2400 was the ceiling of the *attack*: punch_max_mps 6.37
        # against a 6.0-6.2 control-bandwidth cap, conv 6.90 against a
        # cooldown floor of 5, touch_frac flat at 12.55% for 200 updates.
        # Defence is the one axis with nothing spent on it, which is why it
        # is the one being priced here.
        #
        # Break-even is set to the exchange the policy actually runs (0.733
        # over the pool), not to 1:1. In self-play the exchange only reaches
        # 1.0 at convergence, because the opponent is this policy's own
        # history, so 1:1 pricing before convergence pays the policy to stop
        # punching -- exactly what 704-953 did. That is why this is 0.737 and
        # not 1.000.
        #
        # Roll back to -110 if touch_frac drops more than 20% while conceded
        # stays put: that is the 1851-1937 signature (the technique held, the
        # willingness did not) and it means the policy is reacting to the
        # price, not to the risk. Keep it if conceded falls >10% with touch
        # flat; that is the one outcome that has never been observed.
        (
            "taken_point",
            -140.0,
            rewards.taken_point_penalty,
            dict(asset_cfg=own),
        ),
        # 8 -> 5, and the reading is now per hand rather than the best of the
        # pair. Two things move at once. The pedestal (see
        # ``impulse_progress_reward``) lifts what a hand at the measured 1.9
        # N*s is worth from 0.0996 to 0.374 of the cap -- 3.8x -- so keeping 8
        # would have raised the same behaviour from 2.4 to ~9/round. And
        # summing over hands doubles the ceiling, which 5 pulls back to
        # 600/round. Read the pair on the first metrics file: expect ~5-6/round
        # with the lead hand alone, up to ~11 if both work, and watch
        # ``impact_l_ns``/``impact_r_ns`` -- a ratio that stays near 9:1 means
        # the pedestal is not reaching the weak hand.
        (
            "impulse_progress",
            5.0,
            rewards.impulse_progress_reward,
            dict(asset_cfg=own, pedestal=0.15),
        ),
        # The one signal that separates a punch from a lean. See
        # ``landing_speed_reward``: contact-gated, per-hand, linear above
        # 1 m/s, full at 2.5 m/s. The speed is the last pre-impact value held
        # in a short memory, because a contact ends inside a single control
        # step and the contact frame only carries the rebound.
        # 15 -> 25 and the shape de-squared after 50 updates paid 0.67/round,
        # which back-solved to 1.46 m/s of arrival speed, and 25 was set to make
        # that pay 3.7. Wrong: 1504-1753 paid 15.9/round at 25 while touch_frac
        # went 0.029 -> 0.053, impact_ns 1.86 -> 1.75 and conceded 9.6 -> 15.1.
        # It was buying contact volume, not arrival speed. Two causes, both now
        # fixed in the function: the per-hand memory was shared between the two
        # robots, and the weight was sized from an unconfirmed speed. 25 -> 12,
        # and the shape is now summed over hands, so expect 4-8/round. The
        # check is the pair, not the income: rising income with falling
        # impact_ns means it is paying for touching.
        #
        # 4 -> 8. At 4 the term paid 2.5/round and touch_frac fell 0.0598 ->
        # 0.0344 over 1851-1937 while conv stayed at 19.9 touch-steps per
        # point and impact_ns *rose* 1.85 -> 1.88. Volume down, quality up,
        # conversion flat: the 4 was pricing punches out, not filtering bad
        # ones. 8 restores roughly 5/round, still inside the 4-8 design range
        # and far from the 15.9/round that 25 was paying when it bought
        # contact volume.
        # (The "roughly 5/round" above was an estimate at the old touch rate;
        # run 60 measured 34/round at contact_frac 0.20, because arrival speed
        # and duty both rose after the crouch clamp landed.)
        # 8 -> 2.8, together with the band 1.0/2.5 -> 0.25/0.90. Run 60 paid
        # this term 34/round against ``press``'s 4.5, i.e. 7.5x the term it is
        # supposed to feed, and it paid it for *poking*: the old floor of
        # 1.0 m/s is above blue 755's whole cadence (0.77 m/s mean, 529:3), so
        # the recorded winner would have earned zero from it while our 1.5 m/s
        # jabs earned 0.35 of the cap. The band now saturates where the winner
        # fights and the weight is divided by the same factor the band
        # multiplies the level by, so the money at today's behaviour is
        # unchanged and only the ranking moves. Check ``reward/landing_speed``
        # stays ~0.011/step; if it moves, the renormalisation is wrong.
        (
            "landing_speed",
            2.8,
            rewards.landing_speed_reward,
            dict(asset_cfg=own),
        ),
        # No ``second_hand`` term. Both inspected checkpoints (703, 953) fight
        # with the lead glove only, but the fix belongs in the readings, not in
        # a patch on top of them: a term over the *weaker* glove can only be
        # measured relative to the stronger one, is identically zero (and has
        # zero gradient) while that glove is still below its 0.5 N*s gate --
        # which is exactly where the dormant hand sits -- and its ceiling at
        # weight 30 was 1800/round, ninety times the scoreboard. Instead every
        # per-hand reading (impulse_progress, punch_drive, landing_speed) now
        # prices each glove on its own axis and adds the two, which is the same
        # structure the referee uses: per-hand threshold, per-hand cooldown.

        # 30 rather than 18. The payoff now carries a speed multiplier, and
        # the measured outbound speed at update 257 was 0.72 m/s, i.e. 0.29 of
        # ``speed_ref``. Keeping the old weight would have cut the punch income
        # from 9.1 to about 3/round for identical behaviour; 30 restores it to
        # roughly the same level while leaving the *gradient* on speed, so the
        # table is paying the same for the same behaviour and much more for a
        # faster one: 58 pushes at 0.72 m/s earn 5.5, 40 throws at 1.5 m/s earn
        # 9.4, 25 at 2.5 m/s earn 14.
        #
        # 30 -> 10 -> 18. At 10 the term paid 1.9/round because the punch count
        # had halved at the same time; 18 puts a throw at the same price as
        # before without re-opening the 30's problem, which was paying for the
        # gesture whether or not it landed.
        # 18 -> 6. This term pays for the out-and-back *shape* (leave at 0.45
        # m/s, retract 30% as hard as you went out), and the replay says the
        # shape is not what scores: the winning opponent throws at 0.57-0.77
        # m/s into a contact it keeps for 52 s, and our fighter completes the
        # shape but has 0.6 s of contact all round. Six keeps the arm moving
        # and stops the table from paying twice for a rhythm that competes with
        # ``press``.
        # 6 -> 40 and a cycle-length price, then 40 -> 8 and a stroke price.
        # ``pts_round`` is ``60 x contact_frac x eta``; eta is at 9.0 of a
        # possible 10 on the best run we have (4301-4320, 192 a round) and
        # contact is 0.35 against 755's 0.88. The clock version was run and it
        # bought nothing: 4351-4383 paid 129.7/round (7.2% of income) and the
        # per-hand scoring interval stayed at 690 ms while ``punch_mps`` fell
        # 1.52 -> 1.22. 130/40 = 3.24 effective cycles is ~16 completed round
        # trips out of 174 scoring events, i.e. it was paying sub-250 ms
        # twitches and the 158 real punches were slower than the 0.4 s window
        # and were never counted. A clock cannot be bought by pricing the
        # clock when geometry sets the clock: a 0.33 m excursion at 1.22 m/s
        # *is* the 550 ms round trip. So the price moves to the excursion
        # (``stroke_ref``/``stroke_floor``), which nothing has ever read, and
        # ``min_impact`` = the referee's own 5 N*s keeps the twitches that the
        # short-stroke ramp would otherwise reward from collecting anything.
        #
        # 8 -> 12, and the gate drops to 0. Run 4431-4466 settled the question
        # the excursion price was asked: completed cycles travel 0.171-0.179 m,
        # which *is* 755's 0.17 (0.746 -> 0.575 with the elbow at 83 deg). The
        # excursion was never the gap. The gap is that 152 scoring events a
        # round complete only 3-4 cycles -- the glove is welded to the plate
        # (``press_level`` 0.918, ``fist_gap`` 0.066) and the points are coming
        # from body sway, not from punches. So the term has to (a) count every
        # cycle including the ones it refuses, or the column lies; (b) read
        # speed at 1.6 m/s instead of 2.5, where the measured 1.13-1.22 has a
        # slope instead of a plateau; (c) refuse a twitch by *shape* (0.12 m
        # floor) rather than by an impulse gate that only 3% of cycles clear.
        # 12 x 152 x 0.52 = 949 against the point's ~1488: still a bonus, but
        # one big enough (64% vs the old 47% of a single term) to hold a slope.
        (
            "punch_cycle",
            12.0,
            rewards.complete_punch_reward,
            dict(
                asset_cfg=own,
                v_start_thresh=0.45,
                base_reward=1.0,
                retract_ratio=0.3,
                # 40, not 20: the punches that score are 690 ms apart, so the
                # old 400 ms window threw away every one of them and kept only
                # the twitches. 800 ms covers the population it is meant to
                # price.
                max_steps=40,
                min_dist=0.45,
                max_dist=1.15,
                scale=0.22,
                penalty_shift=1.3,
                reach_max=0.45,
                reach_min=0.24,
                throw_floor=0.15,
                impulse_share=0.75,
                impulse_soft=0.5,
                # Outbound speed at which a throw earns the whole payoff, and
                # the fraction a slow push still keeps. 2.5 m/s was the speed a
                # 1.7 kg arm needs to carry 5 N*s into a 20 ms window, and the
                # measured peak is 4.4-4.8 (``punch_max_mps``), so the ramp was
                # not unreachable -- but the *mean* is 1.13-1.22, and the
                # multiplier is read off that mean. At ref 2.5 it sits at 0.46
                # and the slope is 0.4 per m/s; at 1.6 -- 755's implied peak,
                # 0.17 m round trip in 215 ms -- the same fist reads 0.72 and
                # the slope is 0.63. Same physics, three times the gradient,
                # which is what a policy needs to buy cadence rather than force
                # (impulse is already 12 N*s against a 5 N*s gate).
                speed_ref=1.6,
                speed_floor=0.20,
                # Off. The clock is the consequence; see the block above.
                cycle_ref_steps=0,
                # A triangle now, not a ramp: 0.17 m (755's folded guard,
                # 0.746 -> 0.575 m) is the target, 0.30 m is the arm falling
                # back to the shoulder and pays nothing, and 0.12 m is a twitch
                # beside the plate and also pays nothing. The plateau is the
                # shape this is meant to buy; monotone-in-shortness was a price
                # on the twitch.
                stroke_ref=0.30,
                stroke_floor=0.17,
                stroke_min=0.12,
                # No impact gate. At 5.0 it cut the term from 141 a round to
                # 8.8 (only ~3% of cycles carry an impulse that large); at 2.0
                # it still only reached 14. The gate was doing the triangle's
                # job badly -- ``stroke_min`` refuses a twitch by shape, which
                # is the thing a twitch actually is, and the referee's 5 N*s is
                # already enforced by ``official_point``.
                min_impact=0.0,
                # Count every completed cycle, not only the paid ones, so
                # ``punch_stroke_m`` reports the population instead of the
                # three events that cleared the gate.
                record_all=True,
            ),
        ),
        # The referee's economics with the one variable the table was blind to.
        # One point per 5 N*s per hand per 20 ms, then a 200 ms per-hand block:
        # 250 N held is a point every 200 ms, so the score is a clock and the
        # clock is contact time. Both recorded matches say it to two decimals:
        # 105.1 s -> 529 points, 37.9 s -> 192, ratios 2.75 and 2.77.
        #
        # ``impulse_progress`` above already reads per step, so duration itself
        # was never unpaid. What was unpaid is *height*: our contacts were all
        # on the head (0.984-1.006 m, three of them, 0.6 s of contact all
        # round) while the trunk plate sat at 0.792 m, and a 0.10 m sphere pays
        # for one or two steps where a 0.17 x 0.12 m plate pays for 260. The 20
        # cm is the reason the duration never happens, so it is what has to be
        # in the reward.
        #
        # Note what ``load`` saturates on: the referee's own 5 N*s. An 884 N
        # spike and a 250 N lean pay the same. That is not a mistake in this
        # term, it is the rule book -- surplus impulse above the threshold is
        # consumed. So ``press`` prices *where the glove is* and *how often it
        # is there*, never how hard it swings. Two consequences worth writing
        # down because they are easy to get backwards:
        #
        # 1. It pays a glove parked on the plate many times over what the same
        #    N*s pays when it arrives as 20 ms pulses, because load is read per
        #    control step. That bias is deliberate here: the two replays show
        #    a glove that never leaves (blue 755's wrist stays 0.33-0.43 m from
        #    our trunk centre 96% of the round, oscillating +-0.07 m at 2.3 Hz),
        #    so "parked" is the measured style and pulsing out of it is what
        #    the table was paying for with punch_cycle/landing_speed.
        # 2. Points per contact-second are what the two sides differ on, not
        #    force. Blue 755: 529 / (0.88 x 60 s) = 10.0, i.e. both gloves at
        #    the 200 ms limit every time they touch. Run 66: 105 / (0.314 x 60)
        #    = 5.6, so 44% of its contact time is thrown away. More force
        #    cannot fix that; only staying on the plate can.
        #
        # 3.0 -> 8.0 after run 66 (u3910) delivered the height half (level 0.72,
        # fist_gap 0.12) and left the continuity half where it was: raw income
        # 0.056/step is 7.7% of the steps at full load, against ~20% for 755's
        # rhythm. At 8.0 that is 27/round today, ~192 for the winner's contact
        # fraction, 480 for a static two-hand 250 N lean -- still under the 400
        # the score itself pays, so it stays a shaping term and cannot become
        # the objective. Every newton above the 50 N floor is worth 1.7/round,
        # so saturating load from today's 65 N is worth ~320 -- more than the
        # 67 a fall costs, which is the only reason the lean should start.
        #
        # Read it with ``press_level`` and ``fist_gap_m``: income 0 with
        # ``fist_gap_m`` 0.20 means the ramp is working and the fighter will
        # not come down; ``press_level`` 1 with income still 0 means the hands
        # are level but not loaded, so the gap is distance, not height.
        # Floor 1.0 -> 0.20 N*s (50 N -> 10 N). The 1.0 gate was reasoning
        # about a *punch*: a glove parked in the air must not earn. The replay
        # shows the winner's force trace is not a parked glove and not a single
        # impact either -- it starts at 600-1000 N and decays through 455, 335,
        # 224, 159, 129, 103 N over the next 35 ms, i.e. four fifths of its
        # contact time lives *below* the old floor and earned nothing. Those
        # samples are also exactly the ones that keep the 20 ms scoring window
        # fed between cooldowns. Lowering the floor does not raise the ceiling
        # (5 N*s still caps it), so a lean cannot buy more than a point.
        (
            "press",
            8.0,
            rewards.press_reward,
            dict(
                asset_cfg=own,
                level_full_m=0.06,
                level_zero_m=0.30,
                impulse_floor=0.20,
                fold_floor=0.35,
            ),
        ),
        # ``fold_floor`` is a *split* of the 8.0 above, not a second payment of
        # it. A folded elbow keeps the whole weight; a locked one keeps 35%.
        # The first version of this put the same product in the table twice --
        # ``press`` at 8.0 plus an elbow-weighted copy at 8.0 -- and that is
        # only a price rise on the glove already on the plate: a folded press
        # would have been paid 16/s while a straight one stayed at 8/s, i.e.
        # the term would have doubled the money of the working behaviour
        # instead of moving money off the failing one. One term, one weight,
        # and the elbow decides how much of it a contact-second is worth.
        #
        # Why the elbow at all: run 68 closed the gap to 0.746 m and stopped
        # there, exactly the arm's length. At 0.746 m a 600 N pulse scored
        # level 0.95 x load 1.0 for a locked elbow -- the same money as blue
        # 755's 2.3 Hz re-fire off a 0.18 m slack elbow. Distance, height and
        # impulse were all in the table; elbow angle was not. Run 4241-4249
        # measured the fold at 2.4% of its ramp on every paid contact, so 0.35
        # costs the current technique 62% of its press income rather than all
        # of it -- the policy keeps scoring at 0.746 m while the gradient
        # (5.2/s of contact) points at the fold.
        #
        # It cannot be farmed by tucking the guard (``level * load`` still has
        # to be non-zero) or by leaning (the fold is read at the elbow joint,
        # not at the chest), and it is read on a directly actuated joint, so
        # unlike "step 1 cm closer" it has gradient in every state the policy
        # already visits.
        # ``punch_retract`` (25 -> 0) is not in the table any more. It paid for
        # pulling the hand back after a point, which is the behaviour that lost
        # 3:529: both winning opponents held contact for 52 s and 23 s per hand
        # and fell zero times. ``rewards.retract_after_score_reward`` is still
        # there if the question comes back.
        # --- Source terms: time as a unit, and the trunk as the engine ---
        # The two runs bracket the failure from both sides. 4241-4312 leaves
        # the plate to accelerate: stroke 0.279, duty 0.30, 176 points.
        # 4431-4466 welds the glove to the plate: stroke 0.171, ``press_level``
        # 0.918, ``fist_gap`` 0.066, 152 points -- duty is high and eta
        # collapsed, because a glove that does not travel delivers no impulse.
        # 755 is neither: stroke 0.10, duty 0.79, 529. It holds the plate *and*
        # delivers, because the force comes from 30 kg of trunk rocking at
        # 2.3 Hz, not from the glove's own travel.
        #
        # 20.0 pays a loaded second at 20/s. Against ``official_point`` at
        # 8.6/point and ~3 points/s at the current rhythm (26/s of punch
        # income), 20 is the first price in this table that can compete with
        # the event stream instead of decorating it: at duty 0.30 it is 360 a
        # round, at 755's 0.79 it is 948, and 4241-4312's whole contact-side
        # income today is 98.
        (
            "contact_hold",
            20.0,
            rewards.contact_hold_reward,
            dict(asset_cfg=own, contact_ns=1.0),
        ),
        # 10.0 rather than the 20 the duty term carries, because the two are
        # multiplicative in the behaviour they want (hold x pump) but additive
        # in the table: a parked glove collects the first and nothing of this
        # one, a shove collects this and little of that, and only the rocking
        # press collects both. At 0.55 m/s of trunk speed and a 190 ms
        # envelope the reading saturates around 0.6, so the ceiling here is
        # ~360 a round -- enough to make the parked-glove corner (4431) pay
        # less than the rocking one, not enough to buy a chase.
        (
            "pelvis_pump",
            10.0,
            rewards.pelvis_pump_reward,
            dict(
                asset_cfg=own,
                speed_ref=0.55,
                deadband=0.05,
                decay=0.90,
                near_m=0.34,
                far_m=0.46,
                load_floor=0.5,
            ),
        ),
        (
            "ko_terminal",
            3000.0,
            rewards.ko_terminal_reward,
            dict(asset_cfg=own),
        ),
        # --- Striking geometry ---
        # Sigma is the price of distance, and it was set too wide: at 0.55 the
        # proximity kernel still pays 51% for a fist thrown from 0.45 m, which
        # is precisely the half-extension comfort pose that produced 72
        # punches and no contact. At 0.40 the same 0.45 m throw pays 28% while
        # a 0.24 m one pays 70%, so the term now prefers arriving over
        # windmilling nearby, and the far field weakens from 0.16 to 0.03 at
        # 0.75 m where nothing can be hit anyway.
        #
        # Second reading, at iteration 182: this term alone paid 29.6 of the
        # 61.4 positive reward per round -- 48% of the whole table. Worse, it
        # could not tell "arrive" from "loiter": at sigma 0.40 and cap 3.0,
        # loitering 0.50 m out at 3 m/s paid 1.26 per second and arriving on
        # the chest at 1 m/s paid 1.22, a ratio of one. Backing off half a
        # metre and swinging faster cost the policy nothing, and over the last
        # 24 updates it bought +0.4 m/s of peak fist speed and paid for it with
        # contact (4.9% -> 4.5%), punch count (6.4 -> 5.9 per round), distance
        # (0.77 -> 0.83 m) and falls (0.31% -> 0.78% of steps).
        #
        # Sigma 0.32 and cap 6.0 make the same two poses pay 0.26 and 1.40, a
        # factor of 5.4: the far pose falls because the kernel is narrower, and
        # 3 m/s stops being a free maximum so a 6 m/s arrival is the only way
        # to buy the whole cap.
        #
        # Third reading, at update 257: the geometry is now right but the
        # *level* is not. With sigma 0.32 the term still paid 4.4/round as a
        # pure rate, and together with guard_shape and range the three
        # proximity rates came to 17.5 of 33.6 gross -- 52% of the table paid
        # for being in the right place, against 9.1 for actually throwing and
        # 4.3 for scoring. A rate for proximity and an event for force is
        # precisely the price list that makes a fighter stand at 0.74 m and
        # push at 0.72 m/s, which is what the log shows. Cut to 3.5: the rate
        # drops to 2.6/round and the same money moves onto the punch.
        # 3.5 -> 2.0 because the reading is now per hand and summed rather than
        # the best of the pair: the same behaviour pays the same, while the
        # guard hand closing on the target becomes a payment of its own instead
        # of being free. Ceiling 420 -> 240/round. An idle hand contributes
        # zero, so this cannot pay for merely holding a pose.
        (
            "punch_drive",
            1.0,
            rewards.punch_drive_reward,
            dict(asset_cfg=own, sigma=0.32, speed_cap=6.0),
        ),
        # 1.2 -> 0.7 for the same reason: 5.6/round of the gross was being paid
        # for keeping a fist near the torso at 0.6 m/s, i.e. for holding the
        # shadowboxing pose the previous 250 updates converged on. This is a
        # defensive shaping and it will be worth its old price again once there
        # is an opponent that punches back; today it is buy-in for the wrong
        # equilibrium.
        (
            "guard_shape",
            0.7,
            rewards.active_hit_shaping_reward,
            dict(
                asset_cfg=own,
                hit_body_names=["left_wrist_yaw_link", "right_wrist_yaw_link"],
                target_body_names=["torso_link"],
                sigma=0.32,
                vel_threshold=0.6,
                gate_temperature=10.0,
                gate_floor=0.25,
            ),
        ),
        # Retargeted from 0.88 to 0.80: the measured hitting distance is 0.81,
        # and a parked aim point *outside* where the punch has to be thrown is
        # a small but permanent headwind against closing the last centimetres.
        # At 0.80 the attractor sits at the actual striking range, still pulls
        # in from 0.95, and no longer pushes away at 0.81.
        #
        # 0.80 -> 0.66, inner sigma 0.14 -> 0.24: 0.81 was *our* distance. The
        # two winning opponents fight at 0.575 and 0.662, and a press at 0.88 m
        # of chest gap is not physically possible with a 0.75 m arm. At the old
        # shape the winner's own range (0.575) scored 0.26 of the plateau, i.e.
        # the term preferred the loser's spacing. 0.66/0.24 sits on the mean of
        # the two measured ranges and still charges crowding (0.60 m = 79%,
        # 0.45 m = 34%).
        #
        # 0.66 -> 0.61, outer 0.50 -> 0.30, inner 0.24 -> 0.20: 0.66 was the
        # *mean* of two winners 0.087 m apart, and sitting on the mean bought
        # neither geometry. The press needs the folded elbow, so the aim point
        # moves to the winner's 0.575 plus 0.035 of margin -- a target of 0.61
        # still pays the exact winning stance at 97% of the plateau. The outer
        # sigma is the half that actually matters: Cauchy with 0.50 pays 0.92
        # of the plateau at the 0.754 m we park at, so raising the weight alone
        # would have been money for the distance we already stand at. At 0.30
        # the same gap scores 0.81 and the 15 cm we want is worth a fifth of
        # the term.
        #
        # 0.30 -> 0.20 outer, weight floor 0.30 -> 0.55, after the shape above
        # was measured: 30 updates took contact up 0.017 per centimetre of gap
        # closed, so the aim point was right and only the rate was wrong
        # (-1.0 mm/update is 180 updates of work). 0.20 still leaves 0.66 of
        # the plateau at 0.754 -- nothing to farm by standing still -- and
        # makes the remaining 12 cm worth a third of the term instead of a
        # fifth.
        (
            "range",
            annealed(iteration, RANGE_HANDOVER, RANGE_WEIGHT),
            rewards.range_reward,
            dict(
                asset_cfg=own,
                target_distance=0.61,
                outer_sigma=0.20,
                inner_sigma=0.20,
            ),
        ),
        (
            "closing_distance",
            0.3,
            rewards.approach_reward,
            dict(asset_cfg=own, scale=1.0),
        ),
        # --- Fall prevention (official line is 0.30 m held for 3 s) ---
        # Both terms used to charge a standing tax rather than a danger
        # signal: at update 410 the lowest scoring body sits at 0.505 m and
        # the torso leans 16.4 deg, so a neutral boxing stance was billed
        # 5.8 (balance_margin) + 4.9 (upright) per round. Task reward net of
        # penalties therefore fell from 12.0 to 4.3 per round while gross
        # income rose from 41 to 50 -- the policy kept earning points and
        # kept paying them back for standing the way a boxer stands, which is
        # why 80% of the gradient had become AMP imitation. Both bands now
        # start where danger starts (0.45 m, 20 deg) and are steeper inside.
        (
            "balance_margin",
            -3.0,
            rewards.balance_margin_reward,
            dict(
                asset_cfg=own,
                safe_height=0.45,
                exponent=balance_exponent,
            ),
        ),
        # 20 -> 35 -> 58 forward / 20 back. Both winning opponents hold the
        # trunk at 53.6 and 58.4 deg for the whole round and never fall, so the
        # old band was charging 26/round for the stance that scores. 35 was
        # still 23 deg short of it: at 53.6 this term billed 0.226, i.e. 27 per
        # round, against the 28 that ``low_forward_guard`` pays for the same
        # pose -- a -27/+28 bracket that says nothing. 60 clears the top of the
        # measured winning range (58.4), so the forward slope starts where the
        # winning stance ends. The backward side is a *different* event and is charged
        # from 20 deg, because that is where the falls are: at the crossing
        # ``fall_lead_com_fwd_m`` is -0.32 m, i.e. the body goes over backwards.
        (
            "upright",
            -2.0,
            rewards.upright_reward,
            dict(asset_cfg=own, free_tilt_deg=60.0, free_back_deg=20.0),
        ),
        # The income side of the posture: until this existed, being low and
        # leaning forward was charged by the two terms above and paid by
        # nothing, so the equilibrium was 0.69 m at 16 deg -- a fighter whose
        # target sits 0.18 m under its own gloves. The measured opponent at
        # 0.51 m holds its target *inside* its guard, which is the asymmetry
        # the exchange log shows. Weight 0.35 x 0.02 x 3000 steps is at most
        # 21 per round, about a third of a scoring rate, so it can move a
        # stance without outbidding the points.
        #
        # Read it against ``balance_margin``: the height ramp saturates at 0.51
        # and the margin is free above 0.45, so the two are compatible at the
        # floor of the ramp and the margin wins below it. If a run instead
        # settles at 0.55 with points flat, the pose is being bought and not
        # used -- the guard factor is the half that makes it cost something.
        #
        # Two shapes were measured before this one. A Gaussian on the target
        # (sigma 0.05 at 0.51) logged 0.000 in every row of run 58 while the
        # policy stood at 0.713 m: 4 sigma out is 7e-8 reward, i.e. no gradient
        # and no movement in 52 updates. A ramp from ``stand_m`` down to
        # ``low_m`` pays from wherever the policy already is and saturates at
        # the target. ``push_off_rad`` is the no-fall gate: on the boxing URDF
        # the ankle has 0.11 rad spare at 0.556 m and 0.017 at 0.506, so a
        # squat paid in full at 0.51 is a squat that cannot stand back up.
        # Retargeted to the measured winner: 0.51/18 deg -> 0.60/40 deg, and
        # 0.35 -> 0.8. The old goal came from a scripted opponent that was set
        # from a guess; a winning policy on this body fights at 0.657 m / 53.6
        # deg (blue 755) and 0.525 m / 58.4 deg on tiptoe (blue 761), while we
        # settled at 0.713 / 15 deg. 0.51 is the flat-foot floor with 1 deg of
        # ankle left, so paying full price there was paying for a pose that
        # cannot stand back up -- the push_off gate now cuts that to a third.
        # 0.60 m keeps 0.24 rad of ankle, i.e. a squat with a way out.
        #
        # 0.35 -> 0.8: at 0.8 x 0.02 x 3000 the term is worth at most 48 per
        # round, against the ~26/round the old upright band charged for the
        # same lean. The pose has to be net positive or the cheapest answer is
        # still to stand up, which is what 0.69 m / 16 deg was.
        #
        # 0.8 -> 4.0 on the run-62 evidence. The parameterised band *worked*
        # -- 0.8 paid 4.5/round at the reached pose (0.692 m / 14.5 deg) and
        # 142/round at the winner's (0.657 / 53.6), so it is not the shape
        # that is wrong, it is that 4.5 buys nothing against a 370/round
        # contact term: over 45 updates pitch moved 13.0 -> 14.5 deg and
        # ``self_crouch_clamped`` went 0.733 -> 0.708, i.e. the cap is still
        # dragging 71% of the frames down and the policy is not asking for the
        # squat on its own. Raising the same shape x5 keeps every local
        # gradient and only changes which of the two poses is worth more:
        # 22.5/round where it stands now, 142 where the winner stands, against
        # 370 from touching. It is deliberately still below the contact term,
        # because the contact term is the game and this one is the stance that
        # makes the contact survivable.
        (
            "low_forward_guard",
            4.0,
            rewards.low_forward_guard_reward,
            dict(
                asset_cfg=own,
                low_m=0.60,
                stand_m=0.74,
                pitch_deg=40.0,
                guard_front_m=0.15,
                push_off_rad=0.05,
            ),
        ),
        # The same asymmetry as ``upright``, on the other balance quantity: the
        # dead zone is 0.30 m forward (a throw already produces 0.25, and the
        # winning press commits further) and 0.16 m backward, because the
        # measured fall crosses the line at -0.32 m -- 32 cm *behind* the
        # ankles. A symmetric 0.22 charged the press and passed the fall.
        (
            "com_support",
            -1.5,
            rewards.com_support_reward,
            dict(
                asset_cfg=own,
                free_forward_m=0.30,
                free_back_m=0.16,
                span=0.22,
                limit=1.0,
            ),
        ),
        (
            "com_drop",
            -0.3,
            rewards.com_drop_reward,
            dict(asset_cfg=own),
        ),
        # ``lean_back`` (weight 0.0) is gone. Its direction was right -- every
        # recorded fall crosses the line with the mass 0.32 m *behind* the
        # ankles, i.e. backwards -- but it billed 1.2/round out of 144 and only
        # over the last second before the body was already going down, which is
        # the same lateness that made ``fall_enter`` at -6000 move the fall rate
        # by nothing. The backward direction is charged by the narrow rear band
        # of ``upright`` and ``com_support`` instead. The function stays in
        # ``rewards.lean_back_penalty``.
        (
            "capture_step",
            # The one thing that has never been priced: where the foot lands.
            # Four rounds of raising the price of a fall changed it by nothing
            # (-1200 -> -6000 moved falls 0.0096 -> 0.0110), because a fall is
            # not a decision the policy is making at the moment it is charged.
            # The decision it makes 1.5 s earlier is where to put the foot, and
            # the measurement says it never puts one behind the mass: the
            # ankles are 0.32 m in front of the CoM at the crossing, against a
            # stance 0.32 m deep.
            #
            # Weight 1.0 is deliberately below the terms that score points:
            # at sigma 0.25 m and a mean error near 0.2 m this pays roughly
            # 10-20 per round against a round income of 144, so it shapes the
            # step rather than replacing the fight. Read
            # ``reward/capture_step`` after the first block: under 5 means the
            # feet are never near the capture point and the term is noise,
            # over 40 means it has become an income stream of its own and the
            # policy will start dancing for it.
            1.0,
            rewards.capture_step_reward,
            dict(asset_cfg=own, sigma=0.25),
        ),
        (
            "fall_enter",
            # One-shot, so it only fires on a real fall -- and it fires on the
            # step the robot goes below 0.30 m, which in this curriculum it
            # never gets up from. At -400 the whole event cost 8 reward against
            # a round that earns about 31, i.e. falling was a 1.6% expense and
            # the policy bought points with it: 0.061 falls per round (one in
            # sixteen) at update 158, each one a self-inflicted KO because the
            # opponent is a statue and cannot have caused it. -1200 makes the
            # event cost 24.
            #
            # -6000 was tried against the resumed run (income 144/round, so
            # -1200 was only an 8.8% expense) and it did nothing: the event
            # cost went from 6.6 to 28.4 per round and ``fallen_fraction``
            # moved 0.0096 -> 0.0110, with gap, points and exchange unchanged
            # to three digits. The reading is not "the price was still too
            # low", it is that this term arrives too late to say which step was
            # wrong: once the body is under 0.30 m there is no action left, and
            # a price on an unavoidable outcome is variance, not gradient.
            # Keep it at -1200 as the accounting of the event; the upstream
            # signal is ``capture_step`` below, which prices the step instead.
            -1200.0,
            rewards.fall_enter_penalty,
            dict(asset_cfg=own),
        ),
        # No get-up term. A reward here was the obvious next line -- the table
        # prices going down and not coming back -- and it is the wrong lever
        # for this body: the action is a 225D *standing* reference (pelvis and
        # four extremities, 5 frames ahead), and the lower controller is a
        # tracker trained to follow it from a support phase. There is no
        # segment in that representation for "plant a hand and push", so the
        # gradient has nowhere to land. ``fall_recovery`` in the log measures
        # exactly this: how often a fall ends without a knockout. If it ever
        # reads above zero the capability exists and a weight is worth adding;
        # while it is zero, the only affordable answer is not to fall.
        # --- Regularisers ---
        # chain_scale 0.05: the smoother must not be able to outbid a punch. At
        # 1.0 this term read -0.0092 per step while a fully saturated
        # punch_drive paid 0.05, so every arm gesture was a net loss and the
        # cheapest policy was the one that never threw a hand. At 0.1 the tax
        # still scaled with punch *rate*: over updates 669-704 the round
        # carried -11.0 in this term alone, i.e. the policy was paying an
        # 11/round toll on the very behaviour the table wants most, and
        # frequency is the one channel that is not saturated (point_impulse
        # already sits 49% above the gate). chain_scale multiplies the squared
        # delta, so 0.05 halves the *arm* share and leaves torso and legs
        # untouched -- the anti-jitter function where it matters (a lurch is
        # a fall) is unchanged. The new level shows up directly in the
        # action_rate_l2 line of the reward breakdown, so the arm share is
        # read off the log rather than assumed here.
        #
        # The discounted set is PUNCH_CHAIN_PARTS, i.e. arms plus waist_yaw.
        # waist_yaw is the torso rotation that throws the shoulder through the
        # punch, and it carries the largest action gain in the body (0.547
        # rad/unit vs 0.439 for the shoulder), so before this change one
        # radian of torso yaw cost 12.8x one radian of shoulder pitch once the
        # arm discount applied. waist_roll (the lean axis, no boxing use) and
        # waist_pitch (forward press, moves the CoM) stay at full rate.
        (
            "action_rate_l2",
            -0.03,
            rewards.custom_action_rate_l2,
            dict(asset_cfg=own, chain_scale=0.05),
        ),
        (
            "foot_slip_penalty",
            -0.05,
            rewards.foot_slip_penalty,
            dict(
                asset_cfg=own,
                sensor_cfg=entity(
                    sensor.name,
                    ["left_ankle_roll_link", "right_ankle_roll_link"],
                ),
                threshold=0.1,
            ),
        ),
        ("joint_limit", -2.0, joint_limits, dict(asset_cfg=own)),
        # Energy is charged on acceleration, so it is a second, much steeper
        # arm brake: a punch peaks around 500 rad/s^2 against a walking 45, a
        # 100x jump in a squared term. It is now restricted to waist_roll --
        # the one waist axis that has no use in boxing. waist_yaw is the
        # rotation that throws the shoulder into a punch and waist_pitch is
        # the forward press that reaches across the last 0.1 m of a 0.92 m
        # gap; both were being taxed at about -1.3e-3 per step, the second
        # largest brake in the whole table after the action rate. Tipping is
        # already caught twice over by ``upright`` and ``com_support``, so
        # nothing here needs to guard against it.
        (
            "energy_saving_penalty",
            -1e-6,
            rewards.energy_saving_penalty,
            dict(
                asset_cfg=own,
                distance_threshold=0.75,
                std=0.5,
                joint_names=[
                    n for n in JOINT_NAMES if "waist_roll" in n
                ],
            ),
        ),
    ]
    if match_bonus > 0:
        # Round units, not per-second units: the environment multiplies every
        # weight by the 0.02 s control period, so a one-shot bonus worth
        # ``match_bonus`` at saturation needs ``match_bonus / 0.02`` as its
        # weight. This is the convention ``ko_terminal`` already uses (3000
        # -> 60 per knockout); it is spelled out because this file mixes the
        # two units and the difference is exactly one factor of 50.
        table.append(
            (
                "match_bonus",
                match_bonus / 0.02,
                rewards.match_bonus_reward,
                dict(asset_cfg=own, scale=match_scale),
            )
        )
    if shape_scale == 1.0:
        return table
    # One multiplier for the hints, none for the scoreboard. See
    # ``SCORING_TERMS``: at 0.1 this asks whether the policy is carried by the
    # dense terms, which by update 3060 paid +50.7/round against a scoring net
    # of +48.6 -- the hints had grown to as much as the objective they were
    # meant to guide.
    return [
        (
            name,
            weight if name in SCORING_TERMS else weight * shape_scale,
            fn,
            params,
        )
        for name, weight, fn, params in table
    ]
