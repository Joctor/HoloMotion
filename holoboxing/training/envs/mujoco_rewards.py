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


def terminate_reward(env, asset_cfg, minimum_height):
    return rewards.terminate_reward(
        env,
        asset_cfg=asset_cfg,
        minimum_height=env.physics.floor_height + minimum_height,
    )


def terms(agent):
    own = entity(agent)
    sensor = entity("contact_sensor_" + agent)
    if agent == "robot_B":
        # The sandbag keeps its two terms: it is scenery, not a student.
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
    # ------------------------------------------------------------------
    # The 755 table. One design rule: every positive term is gated on
    # contact. The table this replaced paid 88% of its income for a pose
    # held in the air (guard 50.8, range 23.3, capture 17.9 per round), and
    # the policy collected all of it while fighting 1.75 m away. The winner
    # of both replays is in contact 88% of the round, so at that level the
    # pose and the contact are the same event; pricing them apart is what
    # let them come apart.
    #
    # Weights are per second (the env multiplies by dt=0.02). At the
    # winner's own rates -- 529 points, 105 s of contact, 105 ms cadence --
    # this pays roughly 106 / 36 / 63 / 8 per round, so the score is the
    # largest single item and no shaping term can outbid it.
    # ------------------------------------------------------------------
    return [
        (
            "official_point",
            10.0,
            rewards.official_point_reward,
            dict(asset_cfg=own),
        ),
        (
            "press",
            6.0,
            rewards.press_reward,
            dict(
                asset_cfg=own,
                level_full_m=0.06,
                level_zero_m=0.30,
                fold_floor=0.35,
                # Square root: measured contact is 0.25 N*s, which a linear
                # ramp reads as 1% and therefore multiplies every other
                # multiplier by ~0. See press_reward.
                curve=0.5,
            ),
        ),
        (
            "cadence",
            3.0,
            rewards.cadence_reward,
            dict(asset_cfg=own, target_s=0.105, sigma_s=0.045),
        ),
        (
            "contact_keep",
            1.0,
            rewards.contact_keep_reward,
            dict(asset_cfg=own),
        ),
        (
            "gap_hold",
            0.8,
            rewards.gap_hold_reward,
            # 0.655, not the replay's 0.549: ``gap_m`` measures torso centre to
            # torso centre, while the 0.549 in the replay is root(pelvis) to
            # root. The offset is +0.106 m and it is measurable -- spawn_gap
            # 0.549 puts `ego/gap_m` at 0.655 on the first iteration. Asking
            # for 0.549 on a trunk ruler made the target unreachable: at the
            # run's 0.698 the shape read 1 - 0.149/0.09 = 0, so this term paid
            # 5% of its ceiling while the fighter was already 4 cm from the
            # real distance.
            dict(asset_cfg=own, target_m=0.655, tol_m=0.09),
        ),
        (
            "strike_speed",
            0.6,
            rewards.strike_speed_reward,
            dict(asset_cfg=own, target_mps=0.77, sigma_mps=0.35),
        ),
        (
            "two_hands",
            0.4,
            rewards.two_hands_reward,
            dict(asset_cfg=own),
        ),
        # ---- safety floor: penalties only, no income -------------------
        (
            "upright",
            # The one positive term not gated on contact. A penalty says "not
            # here" and nothing else, so from 0.45 m up the body had no reason
            # to hold itself up; the 2026-12-03 run sank 0.735 -> 0.558 m in
            # nine updates with nothing pushing back. 0.02 per step is 60 a
            # round against the 500 a 755 round collects: enough to stand, not
            # enough to retire on. See upright_reward.
            1.0,
            rewards.upright_reward,
            dict(asset_cfg=own, zero_m=0.45, full_m=0.66),
        ),
        (
            "fall_penalty",
            # -20 per second is -0.4 per step on the ramp: the warning, not the
            # bill. At -200 it charged -5.23 per step against +0.0009 of
            # contact income -- a 5000:1 range inside one episode, which is why
            # value loss went 0.62 -> 397 and the policy stopped learning the
            # task and drifted back to its prior distance.
            -20.0,
            rewards.fall_penalty,
            dict(asset_cfg=own),
        ),
        (
            "ko_penalty",
            # The bill, paid once on the step the KO is confirmed (three
            # continuous seconds below 0.30 m, which already terminates the
            # episode). A terminal charge is a terminal value the critic can
            # represent; the same -200 spread over every fallen step was not.
            #
            # Weights in this table are per second and the env multiplies by
            # dt=0.02, so a one-step event needs its price divided by dt:
            # -10000 * 0.02 = -200, once.
            -10000.0,
            rewards.ko_penalty,
            dict(asset_cfg=own),
        ),
        (
            "joint_limit",
            -2.0,
            joint_limits,
            dict(asset_cfg=own),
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
        (
            "action_rate_l2",
            # -0.05 charged -0.0203 per step at the 2026-12-03 operating point,
            # against 0.0206 of gross contact income: a 99% tax, so the table
            # netted -0.0045 and the cheapest way to improve it was to move
            # less. -0.01 leaves the tax at 20% of income at that point and 13%
            # at the winner's own rates, which is what a smoother is for.
            -0.01,
            rewards.custom_action_rate_l2,
            dict(asset_cfg=own),
        ),
        (
            "energy_saving_penalty",
            -1e-5,
            rewards.energy_saving_penalty,
            dict(
                asset_cfg=own,
                distance_threshold=0.75,
                std=0.5,
                joint_names=[
                    n
                    for n in JOINT_NAMES
                    if any(
                        part in n
                        for part in ("waist", "shoulder", "elbow", "wrist")
                    )
                ],
            ),
        ),
    ]
