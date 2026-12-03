from __future__ import annotations
import math
from typing import List

import torch
from holoboxing.evaluation.runtime.fall_rules import (
    FALL_BODY_NAMES,
    FALL_HEIGHT_M,
)
from holoboxing.evaluation.runtime.impulse_hit_rules import THRESHOLD_NS
from holoboxing.training.envs.entities import SceneEntityCfg
from holoboxing.training.tasks.combat.config.sandbag import AGENTS
from holoboxing.training.tasks.combat.mdp.geometry import (
    quat_apply_wxyz as quat_apply,
    quat_conjugate_wxyz,
)

HANDS = ("left_wrist_yaw_link", "right_wrist_yaw_link")
STRIKE_TARGET = "torso_link"
# The joint that decides whether a squat can be pushed out of. The knee still
# has 1.2 rad of flexion at the deepest flat-foot pose and the ankle has
# 0.017, so on this body the ankle is the binding constraint and it is the one
# the recovery gate is read off.
ANKLE_PITCH = ("left_ankle_pitch_joint", "right_ankle_pitch_joint")
# Same order as ``HANDS`` (left first), so a per-hand quantity read off the
# elbow lines up column-for-column with ``press_level`` and ``impulse_of``.
ELBOW = ("left_elbow_joint", "right_elbow_joint")


def quat_apply_inverse(q, v):
    return quat_apply(quat_conjugate_wxyz(q), v)


def _contact_body_names(sensor):
    # Body ordering is fixed for the lifetime of each sensor.
    names = getattr(sensor, "_holoboxing_body_names", None)
    if names is None:
        names = tuple(sensor.body_names)
        sensor._holoboxing_body_names = names
    return names


def paired_contact_forces(env, attacker, defender, attacker_sensor, defender_sensor):
    """Use named wrist filters, never coincident unrelated net contacts."""
    sensors = env.scene.sensors
    force = sensors[f"contact_sensor_{defender}_torso"].data.force_matrix_w_history[
        :, :, 0
    ]
    if force.shape[2:] != (2, 3):
        raise ValueError("Expected paired wrist-to-torso force history")
    attack_sensor, defend_sensor = (
        sensors[attacker_sensor],
        sensors[defender_sensor],
    )
    attack = torch.zeros_like(attack_sensor.data.net_forces_w_history)
    defend = torch.zeros_like(defend_sensor.data.net_forces_w_history)
    for i, name in enumerate(("left_wrist_yaw_link", "right_wrist_yaw_link")):
        attack[:, :, _contact_body_names(attack_sensor).index(name)] = force[:, :, i]
    defend[:, :, _contact_body_names(defend_sensor).index("torso_link"), 2] = (
        force.norm(dim=-1).sum(dim=-1)
    )
    return attack, defend


# Sentinel for "this fist has not been anywhere near the opponent yet". A large
# finite number rather than inf, because the value is carried through
# torch.minimum and reset by assignment.
FAR_M = 1.0e3


def reset_punch_state(env, env_ids):
    for state in getattr(env, "punch_state", {}).values():
        for key, value in state.items():
            value[env_ids] = FAR_M if "closest" in key else 0


ARM_JOINT_PARTS = ("shoulder", "elbow", "wrist")

# The joints whose large deltas *are* the punch rather than a fault. The arm is
# obvious; ``waist_yaw`` joins it because it is the torso rotation that throws
# the shoulder into the punch, and because of how the action space is scaled:
# every joint's action is normalised by ``action_scale`` (0.25 * effort /
# (inertia * (2*pi*10)^2)), and waist_yaw carries the largest gain in the body
# at 0.547 rad per unit against 0.439 for the shoulder. So one radian of torso
# yaw costs 3.34 in the squared term while one radian of shoulder pitch costs
# 5.20 -- the waist is the *cheapest* joint in the body to move per radian,
# until the arm discount is applied, after which the same radian costs 0.26 on
# the shoulder and 3.34 on the waist, a 12.8x mispricing between two joints
# doing the same job.
#
# waist_roll and waist_pitch are deliberately left out. Roll is the lateral
# lean axis with no boxing use -- ``energy_saving_penalty`` already singles it
# out as the one waist axis to keep taxed. Pitch is the forward press, which
# moves the centre of mass toward the opponent's side of the support polygon
# and is paid for by ``range``; at -9/round for ``fall_enter`` the table does
# not need a second, cheaper route into a lean.
PUNCH_CHAIN_PARTS = (*ARM_JOINT_PARTS, "waist_yaw")


def custom_action_rate_l2(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    chain_scale: float = 1.0,
    chain_parts: tuple = PUNCH_CHAIN_PARTS,
) -> torch.Tensor:
    """Smoothness penalty, with the punch chain optionally exempted.

    A squared action delta charges the legs and the arm the same amount, but
    the two are not the same act. Legs only ever need to move smoothly: any
    large delta down there is a fall or a lurch, and it should cost. An arm
    that is being thrown cannot help producing a large delta -- going from
    guard to full extension inside 0.2 s *is* a large delta, and that is the
    whole point. Charging both at the same rate means the cheapest way to keep
    the penalty down is to never punch, which is exactly the failure this
    weight was producing: -0.0092 per step against a fully saturated
    ``punch_drive`` of 0.05, a 5:1 price on standing still.

    ``chain_scale`` discounts the joints named by ``chain_parts`` so that the
    gesture can be paid for by the striking terms without the smoother
    outbidding it. It is not zero because a jittering limb still costs real
    tracking quality and a kinetic penalty is a reasonable regulariser.
    ``chain_parts`` is a name-pattern list rather than a fixed constant so the
    caller decides where the chain ends -- see ``PUNCH_CHAIN_PARTS`` for why
    waist_yaw is in and waist_roll / waist_pitch are out.
    """
    action_manager = (
        env.action_managers[asset_cfg.name]
        if hasattr(env, "action_managers")
        else env.action_manager
    )
    delta = torch.square(action_manager.action - action_manager.prev_action)
    if chain_scale != 1.0:
        joints = env.scene[asset_cfg.name].joint_names
        chain = torch.tensor(
            [any(part in n for part in chain_parts) for n in joints],
            device=delta.device,
            dtype=torch.bool,
        )
        delta = delta * torch.where(chain, chain_scale, 1.0)
    return torch.sum(delta, dim=1)


def stand_still_reward(
    env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Penalty on XY-plane motion of the torso link (stand still)."""
    ego_agent = env.scene[asset_cfg.name]
    torso_idx = ego_agent.body_names.index("torso_link")
    lin_vel = ego_agent.data.body_vel_w[:, torso_idx][..., :3]
    vel_xy = lin_vel[..., :2]
    speed_sq = torch.sum(torch.square(vel_xy), dim=-1)
    # Negative reward proportional to squared speed in XY plane
    return -speed_sq


def offensive_hit_reward_punch(
    env,
    sensor_cfg1: SceneEntityCfg,
    sensor_cfg2: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    threshold: float = 1.0,
    vel_threshold: float = 1.0,
    relative_by_ego: bool = True,
) -> (
    torch.Tensor
):  # The relative-velocity threshold can be lower because base velocity is subtracted.
    """
    relative_by_ego: True use self torso velocity to compute relative velocity; False use opponent torso velocity to compute relative velocity.
    """
    ego_agent = env.scene[asset_cfg.name]
    opponent_agent = env.get_opponent(asset_cfg.name)

    net_contact_forces_ego, net_contact_forces_opponent = paired_contact_forces(
        env,
        asset_cfg.name,
        env.get_opponent_id(asset_cfg.name),
        sensor_cfg1.name,
        sensor_cfg2.name,
    )

    # --- 1. Get key link indices. ---
    # Confirm the names against your robot model; this assumes standard G1 naming.
    l_wrist_idx = ego_agent.body_names.index("left_wrist_yaw_link")
    r_wrist_idx = ego_agent.body_names.index("right_wrist_yaw_link")
    torso_idx = ego_agent.body_names.index("torso_link")

    # --- 2. Get positions and velocities. ---
    # [Batch, 3]
    ego_torso_vel = ego_agent.data.body_vel_w[:, torso_idx, :3]

    l_wrist_pos = ego_agent.data.body_pos_w[:, l_wrist_idx, :3]
    l_wrist_vel = ego_agent.data.body_vel_w[:, l_wrist_idx, :3]

    r_wrist_pos = ego_agent.data.body_pos_w[:, r_wrist_idx, :3]
    r_wrist_vel = ego_agent.data.body_vel_w[:, r_wrist_idx, :3]

    opp_torso_pos = opponent_agent.data.body_pos_w[:, torso_idx, :3]
    opp_torso_vel = opponent_agent.data.body_vel_w[:, torso_idx, :3]

    # --- 3. Compute pure punching velocity relative to the ego torso. ---
    # This filters out the robot's overall forward rushing velocity.
    # If the robot only walks forward in guard, l_wrist_vel and ego_torso_vel are nearly equal, so the result is close to 0.
    l_rel_vel = l_wrist_vel - ego_torso_vel
    r_rel_vel = r_wrist_vel - ego_torso_vel

    l_oprel_vel = opp_torso_vel - ego_torso_vel
    r_oprel_vel = opp_torso_vel - ego_torso_vel

    # --- 4. Get positions for all target body parts. ---
    # Use sensor_cfg2.body_names to get positions for all target body parts.
    # sensor_cfg2.body_names contains: ["right_hip_roll_link", "left_hip_roll_link", "torso_link", "pelvis"].
    opp_target_positions = []
    for body_name in sensor_cfg2.body_names:
        if body_name in opponent_agent.body_names:
            target_idx = opponent_agent.body_names.index(body_name)
            opp_target_positions.append(
                opponent_agent.data.body_pos_w[:, target_idx, :3]
            )

    if len(opp_target_positions) == 0:
        # Fallback: use torso if no target body parts were found.
        opp_target_positions = [opp_torso_pos]

    # Stack all target body-part positions: [num_targets, Batch, 3].
    opp_target_positions_tensor = torch.stack(
        opp_target_positions, dim=0
    )  # [num_targets, B, 3]

    # --- 5. Compute attack direction and effective speed for each target body part. ---
    # Compute direction vectors from each wrist to each target body part.
    # l_wrist_pos: [B, 3], opp_target_positions_tensor: [num_targets, B, 3]
    l_dir_vecs = opp_target_positions_tensor - l_wrist_pos.unsqueeze(
        0
    )  # [num_targets, B, 3]
    r_dir_vecs = opp_target_positions_tensor - r_wrist_pos.unsqueeze(
        0
    )  # [num_targets, B, 3]

    # Normalize direction vectors.
    l_dir_norms = l_dir_vecs / (
        torch.norm(l_dir_vecs, dim=-1, keepdim=True) + 1e-6
    )  # [num_targets, B, 3]
    r_dir_norms = r_dir_vecs / (
        torch.norm(r_dir_vecs, dim=-1, keepdim=True) + 1e-6
    )  # [num_targets, B, 3]

    # Compute effective attack speed for each target body part.
    # l_rel_vel: [B, 3], l_dir_norms: [num_targets, B, 3]
    l_effective_speeds = torch.sum(
        l_rel_vel.unsqueeze(0) * l_dir_norms, dim=-1
    )  # [num_targets, B]
    r_effective_speeds = torch.sum(
        r_rel_vel.unsqueeze(0) * r_dir_norms, dim=-1
    )  # [num_targets, B]

    l_op_effective_speeds = torch.sum(
        l_oprel_vel.unsqueeze(0) * l_dir_norms, dim=-1
    )  # [num_targets, B]
    r_op_effective_speeds = torch.sum(
        r_oprel_vel.unsqueeze(0) * r_dir_norms, dim=-1
    )  # [num_targets, B]

    # --- 6. Contact check. ---
    # Check each target body part separately for hits.
    # sensor_cfg2.body_ids should contain these body-part indices in the same order as body_names.
    is_opp_body_hit_list = []
    for body_id in sensor_cfg2.body_ids:
        is_hit = (
            torch.max(
                torch.norm(net_contact_forces_opponent[:, :, body_id], dim=-1),
                dim=1,
            )[0]
            > threshold
        )
        is_opp_body_hit_list.append(is_hit)

    # Convert the list to a tensor: [num_targets, B].
    is_opp_body_hit_tensor = torch.stack(
        is_opp_body_hit_list, dim=0
    )  # [num_targets, B]

    # Check whether own fists receive force.
    # sensor_cfg1.body_ids[0] = left_wrist, sensor_cfg1.body_ids[1] = right_wrist
    if len(sensor_cfg1.body_ids) >= 2:
        is_ego_lwrist_hit = (
            torch.max(
                torch.norm(
                    net_contact_forces_ego[:, :, sensor_cfg1.body_ids[0]],
                    dim=-1,
                ),
                dim=1,
            )[0]
            > threshold
        )
        is_ego_rwrist_hit = (
            torch.max(
                torch.norm(
                    net_contact_forces_ego[:, :, sensor_cfg1.body_ids[1]],
                    dim=-1,
                ),
                dim=1,
            )[0]
            > threshold
        )
    else:
        # Fallback if body_ids structure is different
        is_ego_lwrist_hit = torch.zeros(
            env.num_envs, device=env.device, dtype=torch.bool
        )
        is_ego_rwrist_hit = torch.zeros(
            env.num_envs, device=env.device, dtype=torch.bool
        )

    # --- 7. Perform the combined check separately for each target body part. ---
    # For each target body part, check: target hit, fist receives force, and effective speed toward the target is sufficient.
    # l_effective_speeds: [num_targets, B]
    # is_opp_body_hit_tensor: [num_targets, B]
    # is_ego_lwrist_hit: [B]
    # is_ego_rwrist_hit: [B]

    if relative_by_ego:
        # Check whether the left hand effectively hits each target body part.
        # l_effective_speeds[i]: [B] - effective speed from the left hand to target body part i.
        # is_opp_body_hit_tensor[i]: [B] - whether target body part i is hit.
        is_l_valid_hit_per_target = (
            is_opp_body_hit_tensor  # [num_targets, B] - whether each body part is hit.
            & is_ego_lwrist_hit.unsqueeze(
                0
            )  # [1, B] -> [num_targets, B] - whether the left hand receives force.
            & (
                l_effective_speeds > vel_threshold
            )  # [num_targets, B] - whether effective speed to each body part is sufficient.
        )  # [num_targets, B]

        # Check whether the right hand effectively hits each target body part.
        is_r_valid_hit_per_target = (
            is_opp_body_hit_tensor  # [num_targets, B]
            & is_ego_rwrist_hit.unsqueeze(0)  # [1, B] -> [num_targets, B]
            & (r_effective_speeds > vel_threshold)  # [num_targets, B]
        )  # [num_targets, B]
    else:
        # Use opponent-relative speed.
        is_l_valid_hit_per_target = (
            is_opp_body_hit_tensor
            & is_ego_lwrist_hit.unsqueeze(0)
            & (l_op_effective_speeds > vel_threshold)
        )  # [num_targets, B]

        is_r_valid_hit_per_target = (
            is_opp_body_hit_tensor
            & is_ego_rwrist_hit.unsqueeze(0)
            & (r_op_effective_speeds > vel_threshold)
        )  # [num_targets, B]

    # Score if any target body part is effectively hit by either hand.
    # First OR per body part across hands, then OR across all body parts.
    is_l_valid_hit = is_l_valid_hit_per_target.any(
        dim=0
    )  # [B] - whether the left hand effectively hits any body part.
    is_r_valid_hit = is_r_valid_hit_per_target.any(
        dim=0
    )  # [B] - whether the right hand effectively hits any body part.
    total_hit = (is_l_valid_hit | is_r_valid_hit).float()

    # if torch.any(total_hit > 0):
    #     idx = torch.argmax(total_hit)
    #     print(f"Hit! RelSpeed: {l_effective_speed[idx]:.2f}/{r_effective_speed[idx]:.2f}")

    return total_hit


def defensive_hit_penalty_punch(
    env,
    sensor_cfg1: SceneEntityCfg,
    sensor_cfg2: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    threshold: float = 1.0,
    vel_threshold: float = 1.0,
    relative_by_ego: bool = True,
) -> (
    torch.Tensor
):  # The relative-velocity threshold can be lower because base velocity is subtracted.
    """
    relative_by_ego: True use self torso velocity to compute relative velocity; False use opponent torso velocity to compute relative velocity.
    """
    ego_agent = env.scene[asset_cfg.name]
    opponent_agent = env.get_opponent(asset_cfg.name)

    net_contact_forces_opponent, net_contact_forces_ego = paired_contact_forces(
        env,
        env.get_opponent_id(asset_cfg.name),
        asset_cfg.name,
        sensor_cfg1.name,
        sensor_cfg2.name,
    )

    # --- 1. Get key link indices. ---
    # Confirm the names against your robot model; this assumes standard G1 naming.
    l_wrist_idx = ego_agent.body_names.index("left_wrist_yaw_link")
    r_wrist_idx = ego_agent.body_names.index("right_wrist_yaw_link")
    torso_idx = ego_agent.body_names.index("torso_link")

    # --- 2. Get positions and velocities. ---
    # [Batch, 3]
    opp_torso_vel = opponent_agent.data.body_vel_w[:, torso_idx, :3]

    l_wrist_pos = opponent_agent.data.body_pos_w[:, l_wrist_idx, :3]
    l_wrist_vel = opponent_agent.data.body_vel_w[:, l_wrist_idx, :3]

    r_wrist_pos = opponent_agent.data.body_pos_w[:, r_wrist_idx, :3]
    r_wrist_vel = opponent_agent.data.body_vel_w[:, r_wrist_idx, :3]

    ego_torso_pos = ego_agent.data.body_pos_w[:, torso_idx, :3]

    ego_torso_vel = ego_agent.data.body_vel_w[:, torso_idx, :3]

    # --- 3. Compute pure punching velocity relative to the opponent torso. ---
    # This filters out the robot's overall forward rushing velocity.
    # If the robot only walks forward in guard, l_wrist_vel and ego_torso_vel are nearly equal, so the result is close to 0.
    l_rel_vel = l_wrist_vel - opp_torso_vel
    r_rel_vel = r_wrist_vel - opp_torso_vel

    l_oprel_vel = opp_torso_vel - ego_torso_vel
    r_oprel_vel = opp_torso_vel - ego_torso_vel

    # --- 4. Compute attack direction from fist to ego torso. ---
    l_dir_vec = ego_torso_pos - l_wrist_pos
    r_dir_vec = ego_torso_pos - r_wrist_pos

    # Normalize direction vectors.
    l_dir_norm = l_dir_vec / (torch.norm(l_dir_vec, dim=-1, keepdim=True) + 1e-6)
    r_dir_norm = r_dir_vec / (torch.norm(r_dir_vec, dim=-1, keepdim=True) + 1e-6)
    # --- 5. Compute effective attack velocity by projection. ---
    # The dot product is large only when relative velocity points toward the opponent.
    # dim: [Batch]
    l_effective_speed = torch.sum(l_rel_vel * l_dir_norm, dim=-1)
    r_effective_speed = torch.sum(r_rel_vel * r_dir_norm, dim=-1)

    l_op_effective_speed = torch.sum(l_oprel_vel * l_dir_norm, dim=-1)
    r_op_effective_speed = torch.sum(r_oprel_vel * r_dir_norm, dim=-1)

    # --- 6. Contact check. ---
    # Check whether the ego torso and opponent fists receive force.
    is_ego_torso_hit = (
        torch.max(
            torch.norm(net_contact_forces_ego[:, :, sensor_cfg2.body_ids[2]], dim=-1),
            dim=1,
        )[0]
        > threshold
    )
    is_opp_rwrist_hit = (
        torch.max(
            torch.norm(
                net_contact_forces_opponent[:, :, sensor_cfg1.body_ids[3]],
                dim=-1,
            ),
            dim=1,
        )[0]
        > threshold
    )
    is_opp_lwrist_hit = (
        torch.max(
            torch.norm(
                net_contact_forces_opponent[:, :, sensor_cfg1.body_ids[2]],
                dim=-1,
            ),
            dim=1,
        )[0]
        > threshold
    )
    # --- 7. Combined check. ---
    # Criterion: ego is hit and the hand has explosive relative velocity toward ego.
    if relative_by_ego:
        is_l_valid_hit = (
            is_ego_torso_hit & is_opp_lwrist_hit & (l_effective_speed > vel_threshold)
        )
        is_r_valid_hit = (
            is_ego_torso_hit & is_opp_rwrist_hit & (r_effective_speed > vel_threshold)
        )
    else:
        is_l_valid_hit = (
            is_ego_torso_hit
            & is_opp_lwrist_hit
            & (l_op_effective_speed > vel_threshold)
        )
        is_r_valid_hit = (
            is_ego_torso_hit
            & is_opp_rwrist_hit
            & (r_op_effective_speed > vel_threshold)
        )

    total_hit = (is_l_valid_hit | is_r_valid_hit).float()

    # if torch.any(total_hit > 0):
    #     idx = torch.argmax(total_hit)
    #     print(f"Hit! RelSpeed: {l_effective_speed[idx]:.2f}/{r_effective_speed[idx]:.2f}")

    return total_hit


def balance_reward(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    upright_threshold: float = 0.7,
    with_angular: bool = False,
    is_ego: bool = True,
) -> torch.Tensor:
    """Balance reward for staying upright and stable."""
    if is_ego:
        ego_agent = env.scene[asset_cfg.name]
    else:
        ego_agent = env.get_opponent(asset_cfg.name)

    # Torso uprightness: dot product between the z axis and gravity direction.
    torso_idx = ego_agent.body_names.index("torso_link")
    torso_quat = ego_agent.data.body_quat_w[:, torso_idx]
    up_vector = torch.tensor([0, 0, 1], dtype=torch.float, device=env.device).repeat(
        torso_quat.shape[0], 1
    )

    # Extract orientation from the quaternion.
    torso_up = quat_apply(torso_quat, up_vector)
    uprightness = torso_up[:, 2]  # z component.

    # Upright reward.
    upright_reward = torch.where(
        uprightness > upright_threshold,
        uprightness,
        torch.zeros_like(uprightness),
    )

    # Stability reward; smaller angular velocity is better.
    torso_ang_vel = ego_agent.data.body_ang_vel_w[:, torso_idx]
    if with_angular:
        angular_vel_norm = torch.norm(torso_ang_vel, dim=-1)
        stability_reward = torch.exp(-angular_vel_norm)
        return upright_reward + stability_reward
    else:
        return upright_reward


def distance_penalty(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    min_dist: float = 1.5,
    max_dist: float = 2.0,
    scale: float = 0.075,
) -> torch.Tensor:
    ego_agent = env.scene[asset_cfg.name]
    opponent_agent = env.get_opponent(asset_cfg.name)
    torso_index = ego_agent.body_names.index("torso_link")
    ego_agent_torso_pos = ego_agent.data.body_pos_w[:, torso_index : torso_index + 1]
    opponent_agent_torso_pos = opponent_agent.data.body_pos_w[
        :, torso_index : torso_index + 1
    ]
    error = torch.sum(
        torch.square(ego_agent_torso_pos - opponent_agent_torso_pos), dim=-1
    )
    distance = torch.sqrt(error[..., :2])
    midpoint = (min_dist + max_dist) / 2.0
    sigmoid_input = (distance - midpoint) / scale
    reward = -torch.sigmoid(sigmoid_input)
    return reward.mean(-1)

    # return torch.clamp(projected_vel, max=2.0) NOTE fast vel towards opponent is not always good


def energy_saving_penalty(
    env,
    joint_names: List[str],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    distance_threshold: float = 0.7,
    std: float = 0.15,
) -> torch.Tensor:
    """Energy-saving penalty that encourages efficient energy use."""
    ego_agent = env.scene[asset_cfg.name]

    joint_acceleration = ego_agent.data.joint_acc[
        :, [ego_agent.joint_names.index(name) for name in joint_names]
    ]

    opp_agent = env.get_opponent(asset_cfg.name)

    ego_torso_idx = ego_agent.body_names.index("torso_link")
    opp_torso_idx = opp_agent.body_names.index("torso_link")
    distance_vec = (
        ego_agent.data.body_pos_w[:, ego_torso_idx]
        - opp_agent.data.body_pos_w[:, opp_torso_idx]
    )
    distance_vec[:, 2] = 0.0  # ignore z axis
    distance = torch.norm(distance_vec, dim=-1)  # N
    # import pdb; pdb.set_trace()
    k_distance = 1 - torch.exp(
        -((distance - distance_threshold).clip(min=0.0)) / (std**2)
    )
    return torch.sum(torch.square(joint_acceleration), dim=-1) * k_distance


# 1208: SMPL OLYMPIC REWARDS:
def facing_reward(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    target_body_name: str = "torso_link",
    sigma: float = 0.5,
) -> torch.Tensor:
    ego_agent = env.scene[asset_cfg.name]
    opponent_agent = env.get_opponent(asset_cfg.name)

    ego_root_pos = ego_agent.data.root_pos_w
    ego_root_quat = ego_agent.data.root_quat_w
    opponent_target_idx = opponent_agent.body_names.index(target_body_name)
    opponent_target_pos = opponent_agent.data.body_pos_w[:, opponent_target_idx]

    tar_dir_3d = opponent_target_pos - ego_root_pos
    tar_dir_3d[:, 2] = 0.0
    tar_dir_3d = torch.nn.functional.normalize(tar_dir_3d, dim=-1)
    tar_dir_local = quat_apply_inverse(ego_root_quat, tar_dir_3d)
    rew = torch.exp(-(1 - tar_dir_local[:, 0]) / sigma)
    return rew


def vel_reward(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    target_body_name: str = "torso_link",
    sigma: float = 0.25,
    tar_speed: float = 1.0,
) -> torch.Tensor:
    ego_agent = env.scene[asset_cfg.name]
    opponent_agent = env.get_opponent(asset_cfg.name)

    ego_root_pos = ego_agent.data.root_pos_w
    ego_root_vel = ego_agent.data.root_lin_vel_w
    opponent_target_idx = opponent_agent.body_names.index(target_body_name)
    opponent_target_pos = opponent_agent.data.body_pos_w[:, opponent_target_idx]

    tar_dir_2d = opponent_target_pos[..., :2] - ego_root_pos[..., :2]
    tar_dir_2d = torch.nn.functional.normalize(tar_dir_2d, dim=-1)

    tar_dir_speed = torch.sum(ego_root_vel[..., :2] * tar_dir_2d, dim=-1)

    speed_mask = tar_dir_speed <= 0
    target_vel_err = tar_speed - tar_dir_speed
    target_vel_err = torch.clamp_min(target_vel_err, min=0.0)
    rew = torch.exp(-torch.square(target_vel_err) / sigma)
    rew[speed_mask] = 0.0
    return rew


def strike_reward(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    sensor_cfg_ego: SceneEntityCfg = SceneEntityCfg("contact_sensor"),
    sensor_cfg_opponent: SceneEntityCfg = SceneEntityCfg("contact_sensor_opponent"),
    target_body_weights: list[float] = [1.0],
) -> torch.Tensor:
    ego = asset_cfg.name
    opponent = env.get_opponent_id(ego)
    forces = []
    for agent in (ego, opponent):
        force = env.scene.sensors[f"contact_sensor_{agent}_torso"].data.force_matrix_w
        if force.shape[1:] != (1, 2, 3):
            raise ValueError("Expected two filtered wrist-to-torso forces")
        forces.append(force[:, 0].sum(dim=1).norm(dim=-1))
    if len(target_body_weights) != 1:
        raise ValueError("The paired strike target is the torso")
    return (forces[1] - forces[0]) * target_body_weights[0]


def hit_reward(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    hit_body_names: list[str] = [
        "left_wrist_yaw_link",
        "right_wrist_yaw_link",
    ],
    target_body_names: list[str] = ["torso_link"],
    sigma: float = 1.0,
) -> torch.Tensor:
    """
    hand-target-dis
    """
    ego_agent = env.scene[asset_cfg.name]
    opponent_agent = env.get_opponent(asset_cfg.name)

    ego_body_ids = [ego_agent.body_names.index(name) for name in hit_body_names]
    target_body_ids = [
        opponent_agent.body_names.index(name) for name in target_body_names
    ]
    ego_wrist_pos = ego_agent.data.body_pos_w[:, ego_body_ids]  # [B, 2, 3]
    opponent_target_pos = opponent_agent.data.body_pos_w[
        :, target_body_ids
    ]  # [B, T, 3]

    hit_dist = ego_wrist_pos.unsqueeze(2) - opponent_target_pos.unsqueeze(
        1
    )  # [B, 2, T, 3]
    hit_dist = torch.norm(hit_dist, dim=-1).reshape(hit_dist.shape[0], -1)  # [B, 2*T]
    rew = torch.exp(-torch.mean(hit_dist, dim=-1) / sigma)
    return rew


def active_hit_shaping_reward(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    hit_body_names: list[str] = [
        "left_wrist_yaw_link",
        "right_wrist_yaw_link",
    ],
    target_body_names: list[str] = ["torso_link"],
    sigma: float = 1.0,
    vel_threshold: float = 0.8,
    gate_temperature: float = 10.0,
    gate_floor: float = 0.25,
) -> torch.Tensor:
    """Distance shaping gated by *self* punching speed towards the opponent.

    Motivation:
    In self-play, if the opponent actively approaches, a pure distance-based reward can
    become "free reward" for the learner even without taking meaningful actions. This
    function prevents that by requiring the agent's wrists to move towards the opponent
    target(s) with sufficient relative speed (w.r.t. the agent torso).

    Returns:
        reward: [B] in [0, 1] approximately.
    """
    ego_agent = env.scene[asset_cfg.name]
    opponent_agent = env.get_opponent(asset_cfg.name)

    torso_idx = ego_agent.body_names.index("torso_link")
    ego_torso_vel = ego_agent.data.body_vel_w[:, torso_idx, :3]  # [B, 3]

    ego_body_ids = [ego_agent.body_names.index(name) for name in hit_body_names]
    target_body_ids = [
        opponent_agent.body_names.index(name) for name in target_body_names
    ]

    wrist_pos = ego_agent.data.body_pos_w[:, ego_body_ids, :3]  # [B, H, 3]
    wrist_vel = (
        ego_agent.data.body_vel_w[:, ego_body_ids, :3] - ego_torso_vel[:, None, :]
    )

    targets_pos = opponent_agent.data.body_pos_w[:, target_body_ids, :3]  # [B, T, 3]

    # Vector from wrist -> target
    diff = targets_pos.unsqueeze(1) - wrist_pos.unsqueeze(2)  # [B, H, T, 3]
    dist = torch.norm(diff, dim=-1)  # [B, H, T]
    min_dist = torch.min(dist, dim=-1)[0]  # [B, H]

    dir_norm = diff / (torch.norm(diff, dim=-1, keepdim=True) + 1e-6)  # [B, H, T, 3]
    # Project wrist relative velocity onto directions towards targets
    proj_speed = torch.sum(wrist_vel.unsqueeze(2) * dir_norm, dim=-1)  # [B, H, T]
    best_proj_speed = torch.max(proj_speed, dim=-1)[0]  # [B, H]

    # Smooth gate: ~0 when speed below threshold, ~1 when above.
    gate = torch.sigmoid((best_proj_speed - vel_threshold) * gate_temperature)  # [B, H]
    # A gate with no floor makes the whole term identically zero at the start
    # of a run, which is where it is needed most: the policy has to already be
    # punching in order to earn anything for punching. With a floor the term
    # still pays for bringing the fist next to the torso at walking speed, so
    # the gesture can be discovered before it can be accelerated.
    gate = gate_floor + (1.0 - gate_floor) * gate

    # Distance shaping (per hand), gated by active punching motion.
    hand_reward = torch.exp(-min_dist / sigma) * gate  # [B, H]
    return hand_reward.mean(dim=-1)


def terminate_reward(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    minimum_height: float = 0.4,
) -> torch.Tensor:
    # Based on height:

    ego_agent = env.scene[asset_cfg.name]
    opponent_agent = env.get_opponent(asset_cfg.name)  #

    ego_fallen = ego_agent.data.root_pos_w[:, 2] < minimum_height
    opponent_fallen = opponent_agent.data.root_pos_w[:, 2] < minimum_height
    rew = opponent_fallen.float() - ego_fallen.float()
    return rew


def complete_punch_reward(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    max_steps: int = 40,
    v_start_thresh: float = 0.75,
    base_reward: float = 1.0,
    retract_ratio: float = 0.3,
    dist_rescale: bool = True,
    min_dist: float = 0.5,
    max_dist: float = 1.0,
    scale: float = 0.04,
    penalty_shift: float = 1.01,
    reach_max: float = 0.45,
    reach_min: float = 0.24,
    throw_floor: float = 0.15,
    impulse_share: float = 0.75,
    impulse_soft: float = 0.5,
    speed_ref: float = 2.5,
    speed_floor: float = 0.35,
    cycle_ref_steps: int = 0,
    stroke_ref: float = 0.0,
    stroke_floor: float = 0.0,
    stroke_min: float = 0.0,
    min_impact: float = 0.0,
    record_all: bool = False,
    # return_debug: bool = False,
    # ) -> torch.Tensor | tuple[torch.Tensor, dict]:
) -> torch.Tensor:
    """Sparse reward for completing a fast out-and-back punch (velocity-based).

    This version implements a speed-window definition (per hand) on the XY plane:

    - We compute XY radial velocity relative to torso:
      ``v_r_xy = dot((v_wrist_xy - v_torso_xy), r_hat_xy)``.
      Positive means moving away from torso (punching out), negative means
      moving towards torso (retracting).

    - Start: ``v_r_xy > v_start_thresh``.
    - During the same time window (<= ``max_steps`` after start), track
      ``max_pos_speed = max(v_r_xy)``.
    - Complete: first time we see retracting strong enough:
      ``(-v_r_xy) >= retract_ratio * max_pos_speed``.

    Reward is emitted once at completion step and then the hand state resets.

    The payoff is now dominated by the impulse the punch actually delivered.
    At iteration 182 the log read: 45 completed punches per round, a glove that
    reached 0.28 m from the opponent torso on most of them, and still only ~2
    points per round -- because the mean impact was 1-2 N*s against a 5 N*s
    gate. The distance ramp paid 0.16 for "the glove is touching", which is
    satisfied by resting the fist on the chest; the referee pays for force, and
    nothing in the table asked for force. The payoff is therefore

    ``throw_floor + (1 - throw_floor) * (share * impulse_level^2
                                        + (1 - share) * depth^2)``

    where ``impulse_level`` is a log ramp of the punch's peak 20 ms impulse
    between ``impulse_soft`` (0.5 N*s, a graze) and ``THRESHOLD_NS`` (5 N*s, the
    gate). Log rather than linear because the population sits at 1-2 N*s: a
    linear reading is nearly flat there, while the log ramp is steepest exactly
    in that band, so the first newton a fighter wins is worth as much as the
    last. ``impulse_share`` keeps a quarter on distance: closing is what the
    previous round bought, and a payoff blind to arrival would pay for swinging
    fast two metres away.

    The whole payoff is then multiplied by ``max_pos_speed / speed_ref``
    (clamped to ``speed_floor``). At update 257 the table paid 63 completed
    punches per round at a mean outbound speed of 0.72 m/s, because the cycle
    completes at 0.45 m/s and nothing above that threshold was worth anything.
    Impulse is mass times arrival speed, so the 5 N*s gate needs roughly 3 m/s,
    and the multiplier is the only term in the table that pays for the
    throwing speed itself rather than for its consequences.

    ``cycle_ref_steps`` adds the one clock this payoff never read: the cycle
    length. Contact fraction is ``2 * contact / cycle``, and run 4301-4320 --
    the best-scoring run on record, 192 points a round -- sits at
    ``contact_frac`` 0.35 against 755's 0.88. Both hands score there
    (``score_l`` 89, ``score_r`` 96), so it is not a one-handed fighter: it is
    a two-handed fighter whose completed cycle is 1.5-2x the winner's 215 ms
    (0.3-0.45 s, by this term's own completion count). The winner is not
    faster (0.77 m/s against our 1.36); its stroke is shorter, because the
    guard is held forward with the elbow at 83 deg instead of falling back to
    the shoulder -- which is the 0.746 -> 0.575 m shortening, 17 cm of arm
    travel that the winner never spends. Nothing in the table priced
    that difference, and ``punch_cycle`` was worth 20.6 a round (1.3% of
    income) at a 0.4 s window -- a window our own cycle times out of. Paying
    full below ``cycle_ref_steps`` and nothing at the window turns the term
    into the only price on cadence, and keeps the point (88% of income) as the
    thing it is a price on, not a competitor to it.

    ``cycle_ref_steps`` was tried and measured worthless, so it defaults off.
    Run 4351-4383 paid 129.7/round at weight 40 (7.2% of income) and the clock
    did not move: 174 scoring events a round is 690 ms per hand, exactly what
    it was before the term existed, while ``punch_mps`` *fell* 1.52 -> 1.22.
    The arithmetic says where that money went. 130/40 = 3.24 effective cycles,
    i.e. ~16 completed round trips at speed 0.49 and level 0.8, out of 174
    scoring events -- 9%. The other 158 are slower than the 0.4 s window and
    were never counted, so the term was paying a handful of sub-250 ms
    twitches beside the plate. A clock cannot be bought by pricing the clock
    when the clock is set by geometry.

    ``stroke_ref`` / ``stroke_floor`` price the geometry instead: the distance
    the fist actually travelled from the point it turned around to the plate,
    ``start_dist - closest``. This is the one variable in the 755 comparison
    that no term has ever read -- ``reach_m`` is logged but never paid, and
    ``guard_fwd_m`` prices where the glove *is*, not how far it goes. The
    winner's guard sits forward with the elbow at 83 deg so a punch costs 0.17
    m of travel; ours falls back to the shoulder and costs 0.33, which at 1.22
    m/s is the 550 ms round trip, which is the 690 ms per hand. Shortening the
    travel is the only way to make contact time hold more punches, and the
    price is on the event (a completed punch), not on the pose, so it cannot be
    farmed by standing in a squat.

    ``min_impact`` closes the one hole the stroke ramp opens: a 3 cm twitch at
    the plate has a *short* stroke and would collect the whole bonus. Set it to
    the referee's own gate and a completed punch pays nothing unless it was
    hard enough to score -- which is also what makes the term a price on the
    punches that already score rather than a second, unearned income.

    The payoff depends on how far the fist actually travelled. A hard gate on
    ``closest`` (the previous design, 0.45 m from the opponent's torso centre)
    turned out to be the single most profitable thing in the whole reward
    table to sit on: the arm is ~0.75 m from its own torso centre, so at a
    fighting gap of 0.81 m a fist parked 0.45 m short of the target is a
    comfortable half-extension -- 0.28 m of air in front of the glove -- and
    the log showed 2.4% of all world-steps completing a punch, about 72 of
    them per round and per world, against a mean impulse of 0.56% of the
    scoring threshold. The policy had learned to shadowbox at exactly the
    threshold and stop.

    So the reward is now a ramp in ``closest``: ``throw_floor`` for a throw
    that merely reached ``reach_max``, rising quadratically to 1.0 at
    ``reach_min``. Quadratic because the last 10 cm is the part that has to be
    bought -- force comes from arriving, and the arm only arrives if the
    shoulder and hip rotate behind it. ``throw_floor`` keeps a trickle on the
    motion itself so the behaviour cannot die out while the depth is learned.

    Notes:
    - ``guard_radius`` and ``min_extension`` are kept for backwards
      compatibility and debugging plots, but are not used in the completion
      condition in this speed-based definition.
    """

    device = env.device
    num_envs = env.num_envs

    ego_agent = env.scene[asset_cfg.name]

    torso_idx = ego_agent.body_names.index("torso_link")
    l_wrist_idx = ego_agent.body_names.index("left_wrist_yaw_link")
    r_wrist_idx = ego_agent.body_names.index("right_wrist_yaw_link")

    torso_pos = ego_agent.data.body_pos_w[:, torso_idx, :3]
    torso_vel = ego_agent.data.body_vel_w[:, torso_idx, :3]
    opponent_agent = env.get_opponent(asset_cfg.name)
    opponent_torso = opponent_agent.data.body_pos_w[:, torso_idx, :3]
    if dist_rescale:
        distance_pen = (
            distance_penalty(
                env,
                asset_cfg=asset_cfg,
                min_dist=min_dist,
                max_dist=max_dist,
                scale=scale,
            )
            + penalty_shift
        )

    l_pos = ego_agent.data.body_pos_w[:, l_wrist_idx, :3]
    l_vel = ego_agent.data.body_vel_w[:, l_wrist_idx, :3]
    r_pos = ego_agent.data.body_pos_w[:, r_wrist_idx, :3]
    r_vel = ego_agent.data.body_vel_w[:, r_wrist_idx, :3]

    # How close each fist actually got to the opponent torso. The completion
    # condition uses it twice: as a gate (``reach_max``) and as the payoff
    # depth, so a hand cycling back and forth in the air earns nothing.
    l_target_dist = (l_pos - opponent_torso).norm(dim=-1)
    r_target_dist = (r_pos - opponent_torso).norm(dim=-1)

    # Radial vectors (XY plane)
    l_vec = l_pos - torso_pos
    r_vec = r_pos - torso_pos
    l_vec_xy = l_vec[:, :2]
    r_vec_xy = r_vec[:, :2]

    # Unit radial directions (XY)
    l_dir_xy = l_vec_xy / (torch.norm(l_vec_xy, dim=-1, keepdim=True) + 1e-6)
    r_dir_xy = r_vec_xy / (torch.norm(r_vec_xy, dim=-1, keepdim=True) + 1e-6)

    # Radial velocity relative to torso on XY plane (remove body translation)
    l_rel_vel = l_vel - torso_vel
    r_rel_vel = r_vel - torso_vel
    l_rel_vel_xy = l_rel_vel[:, :2]
    r_rel_vel_xy = r_rel_vel[:, :2]
    l_radial_vel = torch.sum(l_rel_vel_xy * l_dir_xy, dim=-1)
    r_radial_vel = torch.sum(r_rel_vel_xy * r_dir_xy, dim=-1)

    if not hasattr(env, "punch_state"):
        env.punch_state = {}
    # setdefault on each key rather than only on the agent: punch_retract may
    # have created this dict first, and a partially populated state would make
    # ``closest`` a KeyError instead of a missing term.
    state = env.punch_state.setdefault(asset_cfg.name, {})
    state.setdefault(
        "phase", torch.zeros(num_envs, 2, device=device, dtype=torch.long)
    )
    state.setdefault(
        "steps", torch.zeros(num_envs, 2, device=device, dtype=torch.long)
    )
    state.setdefault("max_pos_speed", torch.zeros(num_envs, 2, device=device))
    state.setdefault(
        "closest", torch.full((num_envs, 2), FAR_M, device=device)
    )
    # Where the fist was when it turned around. The stroke of a punch is
    # ``start_dist - closest``, i.e. the travel that the *retract* gives back,
    # and it is read at completion -- not as a position, so a fighter cannot
    # collect it by holding the glove anywhere in particular.
    state.setdefault(
        "start_dist", torch.full((num_envs, 2), FAR_M, device=device)
    )
    # Peak 20 ms impulse seen from this hand while the punch was live. The
    # impact happens one or two steps before the retract that completes the
    # cycle, so the payoff has to be carried in the cycle state instead of read
    # off the current step, which by then is already back to zero.
    state.setdefault("impact", torch.zeros((num_envs, 2), device=device))
    phase, steps, max_pos_speed, closest, impact = (
        state["phase"],
        state["steps"],
        state["max_pos_speed"],
        state["closest"],
        state["impact"],
    )
    start_dist = state["start_dist"]

    # Helper to process one hand (index 0: left, 1: right)
    def _process_hand(
        radial_vel: torch.Tensor,
        hand_idx: int,
        target_dist: torch.Tensor,
        hand_impulse: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hand_phase = phase[:, hand_idx]
        hand_steps = steps[:, hand_idx]
        hand_max_pos = max_pos_speed[:, hand_idx]
        hand_closest = closest[:, hand_idx]
        hand_impact = impact[:, hand_idx]
        hand_start = start_dist[:, hand_idx]

        # Start: outward speed above threshold.
        start_mask = (hand_phase == 0) & (radial_vel > v_start_thresh)
        if start_mask.any():
            hand_phase[start_mask] = 1
            hand_steps[start_mask] = 0
            hand_max_pos[start_mask] = radial_vel[start_mask]
            hand_closest[start_mask] = target_dist[start_mask]
            hand_impact[start_mask] = hand_impulse[start_mask]
            hand_start[start_mask] = target_dist[start_mask]

        # Update active punches.
        active_mask = hand_phase == 1
        if active_mask.any():
            hand_steps[active_mask] += 1
            # Track maximal positive speed during the window.
            hand_max_pos[active_mask] = torch.maximum(
                hand_max_pos[active_mask], radial_vel[active_mask]
            )
            hand_closest[active_mask] = torch.minimum(
                hand_closest[active_mask], target_dist[active_mask]
            )
            hand_impact[active_mask] = torch.maximum(
                hand_impact[active_mask], hand_impulse[active_mask]
            )

        # Completion: strong enough retract (negative radial speed)
        # within the same time window, and the fist has to have arrived.
        # ``complete_mask`` is the cycle; ``success_mask`` is the cycle that
        # gets paid. They differ only by the impact gate, and the distinction
        # exists so the telemetry can count cycles the gate refuses -- without
        # that, ``punch_stroke_m`` reads only the few events that cleared the
        # gate and reports their excursion as if it were the population's.
        complete_mask = (
            active_mask
            & (radial_vel < 0.0)
            & ((-radial_vel) >= retract_ratio * hand_max_pos)
            & (hand_steps <= max_steps)
            & (hand_closest <= reach_max)
        )
        # And, when asked, it has to have landed. Without this the stroke ramp
        # below is a reward for twitching the glove 3 cm beside the plate: a
        # short stroke is exactly what a twitch has.
        success_mask = complete_mask
        if min_impact > 0.0:
            success_mask = complete_mask & (hand_impact >= min_impact)

        # Depth of the throw: 0 at ``reach_max`` (the old free lunch), 1 at
        # ``reach_min`` (glove on the torso). Squared so that the arm has to
        # keep working through the last stretch instead of coasting to the gate.
        depth = ((reach_max - hand_closest) / (reach_max - reach_min)).clamp(
            0.0, 1.0
        )
        # Impulse depth: how hard it landed, on the referee's own scale.
        impulse_level = (
            torch.log1p((hand_impact / impulse_soft).clamp_min(0.0))
            / math.log1p(THRESHOLD_NS / impulse_soft)
        ).clamp(0.0, 1.0)
        level = (
            impulse_share * impulse_level.square()
            + (1.0 - impulse_share) * depth.square()
        )
        # How hard the arm was actually thrown, independent of whether it
        # arrived. The cycle completes at ``v_start_thresh`` = 0.45 m/s, so a
        # 0.7 m/s push counts as a punch and used to be paid like one: the log
        # at update 257 has 63 completed punches per round, a mean outbound
        # speed of 0.72 m/s and 1.26 N*s per contact. Impulse is mass times
        # arrival speed, so a 5 N*s point needs about 3 m/s, and no version of
        # the payoff ever asked for it.
        #
        # The floor has to sit *below* the population or it is a constant, not
        # a slope. At 0.35 with ``speed_ref`` 2.5 it only starts paying above
        # 0.875 m/s, and every punch in the batch is thrown at 0.72 m/s, so the
        # multiplier was a flat 0.35 for all of them. At 0.20 the same batch
        # reads 0.29 and the slope is live from 0.5 m/s up.
        speed = (hand_max_pos / speed_ref).clamp(speed_floor, 1.0)

        # How long the cycle took, as a price rather than a gate. ``max_steps``
        # already throws away anything slower than the window, so a second hard
        # cut at 12 steps would pay exactly zero for every punch this policy
        # currently throws (0.3-0.45 s a cycle) and put the whole gradient
        # outside the distribution. This ramp instead pays full at
        # ``cycle_ref_steps`` and nothing at the timeout, so every 20 ms saved
        # is worth something at every cycle length the policy can actually
        # produce today: at 12 steps the price is 1.0, at 16 it is 0.5, and the
        # smooth slope is what tells the two apart.
        cycle = torch.ones_like(radial_vel)
        if 0 < cycle_ref_steps < max_steps:
            cycle = (
                (max_steps - hand_steps.float())
                / float(max_steps - cycle_ref_steps)
            ).clamp(0.0, 1.0)

        # How far the fist travelled to get here: from the point it turned
        # around to its closest approach. Paid on the event, so the only way to
        # collect it is to complete a punch that landed; a shorter stroke is
        # worth proportionally more because it is what buys the next punch.
        #
        # ``stroke_min`` turns the one-sided ramp into a triangle. The ramp is
        # monotone in shortness, and the shortest thing there is a twitch: a
        # 3 cm vibration beside the plate scores the full price, which is the
        # hole ``min_impact`` was printed to plug. A triangle says the target
        # instead -- 755 holds 0.17 m (0.746 -> 0.575, the elbow at 83 deg),
        # so below ``stroke_min`` (0.12) is noise and above ``stroke_ref``
        # (0.30) is the arm falling back to the shoulder. Measured: run
        # 4431-4466 completes at 0.171-0.179, i.e. already at the winner's
        # excursion, so what is left to buy here is the *shape*, not the length.
        stroke = (hand_start - hand_closest).clamp_min(0.0)
        stroke_weight = torch.ones_like(radial_vel)
        if stroke_floor < stroke_ref:
            fall = (
                (stroke_ref - stroke) / (stroke_ref - stroke_floor)
            ).clamp(0.0, 1.0)
            if stroke_min > 0.0:
                rise = (
                    (stroke - stroke_min) / (stroke_floor - stroke_min)
                ).clamp(0.0, 1.0)
                stroke_weight = rise * fall
            else:
                stroke_weight = fall

        reward = torch.zeros_like(radial_vel)
        if success_mask.any():
            reward[success_mask] = (
                base_reward
                * speed[success_mask]
                * (throw_floor + (1.0 - throw_floor) * level[success_mask])
                * cycle[success_mask]
                * stroke_weight[success_mask]
            )
            stroke_samples.append(stroke[success_mask].detach())

        # Telemetry samples the *cycle*, not the payment. Run 4431-4470 paid
        # 3-4 cycles a round out of 152 scoring events, and the column read
        # whatever those three happened to be: 0.171 m against a population
        # that is almost certainly twice that. ``record_all`` counts the
        # cycles the gate refuses, which is the only way the next run can tell
        # "the ramp is too soft" from "the fist already travels 17 cm".
        if record_all and complete_mask.any():
            extra = complete_mask & ~success_mask
            if extra.any():
                stroke_samples.append(stroke[extra].detach())

        # Timeouts: active too long without completion.
        timeout_mask = active_mask & (hand_steps > max_steps)

        # Reset state for finished (success or timeout) punches. A cycle that
        # completed but was refused by the gate resets too: leaving it active
        # would make it hang until the timeout and merge the next punch into it.
        reset_mask = complete_mask | timeout_mask
        if reset_mask.any():
            hand_phase[reset_mask] = 0
            hand_steps[reset_mask] = 0
            hand_max_pos[reset_mask] = 0.0
            hand_closest[reset_mask] = FAR_M
            hand_impact[reset_mask] = 0.0

        # Write back to global tensors.
        phase[:, hand_idx] = hand_phase
        steps[:, hand_idx] = hand_steps
        max_pos_speed[:, hand_idx] = hand_max_pos
        closest[:, hand_idx] = hand_closest
        impact[:, hand_idx] = hand_impact
        return reward, start_mask, success_mask

    window = env.scorer.impulse_of(_role(asset_cfg.name))
    stroke_samples: list[torch.Tensor] = []
    reward_l, l_start, l_complete = _process_hand(
        l_radial_vel, hand_idx=0, target_dist=l_target_dist, hand_impulse=window[:, 0]
    )
    reward_r, r_start, r_complete = _process_hand(
        r_radial_vel, hand_idx=1, target_dist=r_target_dist, hand_impulse=window[:, 1]
    )

    # Telemetry: how far a completed punch travelled. Printed because the two
    # constants of the stroke ramp below were chosen from an argument, not
    # from a measurement -- ``reach_m`` is shoulder-to-plate and says nothing
    # about the excursion, so without this column the next run cannot tell
    # "the ramp is too soft" from "the fist already travels 8 cm".
    if stroke_samples:
        sample = torch.cat(stroke_samples).mean()
        previous = getattr(env, "punch_stroke_ema", None)
        if previous is None or previous.shape != ():
            env.punch_stroke_ema = sample.detach().clone()
        else:
            env.punch_stroke_ema = 0.98 * previous + 0.02 * sample.detach()

    total_reward = reward_l + reward_r

    return total_reward * distance_pen if dist_rescale else total_reward


def _asset_body_ids_for_sensor(asset, sensor, body_ids):
    names = _contact_body_names(sensor)
    selected = (
        names[body_ids]
        if isinstance(body_ids, slice)
        else [names[index] for index in body_ids]
    )
    return [asset.body_names.index(name) for name in selected]


def foot_slip_penalty(
    env,
    asset_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    threshold: float,
) -> torch.Tensor:
    """Penalize foot planar (xy) slip when in contact with the ground"""
    asset = env.scene[asset_cfg.name]
    # extract the used quantities (to enable type-hinting)
    contact_sensor = env.scene.sensors[sensor_cfg.name]

    # check if contact force is above threshold
    net_contact_forces = contact_sensor.data.net_forces_w_history
    is_contact = (
        torch.max(
            torch.norm(net_contact_forces[:, :, sensor_cfg.body_ids], dim=-1),
            dim=1,
        )[0]
        > threshold
    )
    # Sensor and articulation body orders can differ after asset import.
    body_ids = _asset_body_ids_for_sensor(
        asset, contact_sensor, sensor_cfg.body_ids
    )
    foot_planar_velocity = torch.linalg.norm(
        asset.data.body_lin_vel_w[:, body_ids, :2], dim=2
    )

    reward = is_contact * foot_planar_velocity
    return torch.sum(reward, dim=1)


def foot_lift_reward(
    env,
    asset_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    contact_threshold: float = 0.5,
    min_height: float = 0.02,
    max_height: float = 0.3,
) -> torch.Tensor:
    """
    Reward lifting feet off the ground to encourage proper stepping.
    This helps prevent feet from dragging/sliding on the ground.

    Args:
        contact_threshold: Force threshold below which foot is considered lifted
        min_height: Minimum height above ground to get reward (meters)
        max_height: Height at which reward saturates (meters)
    """
    asset = env.scene[asset_cfg.name]
    contact_sensor = env.scene.sensors[sensor_cfg.name]

    # Check if foot is in contact with ground
    net_contact_forces = contact_sensor.data.net_forces_w_history
    # For each foot, check if contact force is below threshold (foot is lifted)
    # Shape: [B, num_feet] - True if foot is in contact
    is_contact = (
        torch.max(
            torch.norm(net_contact_forces[:, :, sensor_cfg.body_ids], dim=-1),
            dim=1,
        )[0]
        > contact_threshold
    )
    is_lifted = ~is_contact  # Foot is lifted when NOT in contact

    # Get foot positions (z coordinate is height above ground, assuming ground at z=0)
    body_ids = _asset_body_ids_for_sensor(
        asset, contact_sensor, sensor_cfg.body_ids
    )
    foot_positions = asset.data.body_pos_w[:, body_ids, :]
    foot_heights = foot_positions[:, :, 2]  # [B, num_feet]

    # Reward based on height when foot is lifted
    # Normalize height to [0, 1] range between min_height and max_height
    # Height below min_height gives 0 reward, height at max_height gives 1.0 reward
    height_above_min = torch.clamp(foot_heights - min_height, min=0.0)
    normalized_heights = torch.clamp(
        height_above_min / (max_height - min_height + 1e-6), min=0.0, max=1.0
    )

    # Only give reward when foot is lifted AND above min_height
    # This encourages lifting feet properly instead of dragging them
    height_reward = is_lifted.float() * normalized_heights

    # Sum rewards across all feet (both left and right ankle)
    return torch.sum(height_reward, dim=1)


# --- Competition-rule terms (impulse v6) ---------------------------------
# Everything below is keyed off the official RuleScorer so that training and
# the referee pay for exactly the same events.


def _role(agent: str) -> int:
    return AGENTS.index(agent)


def rule_point_reward(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    pocket_full_m: float = 0.60,
    pocket_zero_m: float = 0.75,
    pocket_bonus: float = 0.0,
    pocket_peak_m: float = 0.0,
    pocket_near_m: float = 0.58,
    pocket_far_m: float = 0.74,
    fold_floor: float = 1.0,
) -> torch.Tensor:
    """Points awarded this step by the official impulse gate, priced by distance.

    Blue 755 does not approach the plate -- it *lives* at 0.575 m (pelvis to
    pelvis) and fires from there every 215 ms. Ours lives at 0.750 m, which is
    the arm's own length: at that gap a straight elbow reaches the plate only
    by locking, a locked elbow has no return stroke, and the duty cycle is
    therefore capped at 0.31. Run 4241-4264 shows exactly that equilibrium
    surviving even a 0.58 m placement: the pair left the spawn at 0.4 m/s and
    was back at 0.750 m by update 18, paying for the 3 cm it kept with
    ``ankle_spare`` 0.279 -> 0.118.

    It is an *economic* choice, and the numbers say why. From 0.678 m (the round
    mean of the first update) it scored 100 points; from 0.750 m it scored 175.
    Standing further away is worth 75 points a round, and the only term that
    rewarded the distance itself was ``range`` -- 22 points, 2.4% of income,
    outbid 8:1. That is why 200 updates of range shaping moved the stance 1.6 cm.

    So the distance gets priced the one way it cannot be dodged: **on the event
    that the distance is supposed to produce.** A point scored with the pelvises
    0.60 m apart pays ``1 + pocket_bonus``; one scored at 0.75 m or further
    pays exactly what it always paid. Three properties follow, and they are the
    reason this is not another ``range``:

    * **It cannot be farmed by loitering.** It is a multiplier on points, and a
      point needs 5 N*s inside 20 ms. A glove parked 6 cm in front of the chest
      earns nothing, so the product structure ``press`` was built around is
      untouched.
    * **It is measured pelvis-to-pelvis, not chest-to-chest.** ``gap_m`` is
      torso-to-torso, and a torso can be moved 13 cm forward by pitching the
      waist -- which is exactly what this policy already does (``pitch_deg``
      31, ``ankle_spare`` 0.118). Pricing the torso gap would pay for leaning;
      the pelvis only moves by stepping. It is also the axis the replay was
      binned on (93% of that round was fought at 0.4-0.6 m pelvis-to-pelvis),
      so 0.60 here is the same 0.60 the winner was measured at.
    * **It has margin over the status quo at every point of the ramp.** The
      ramp starts exactly at the current station (0.75 -> zero bonus), so
      nothing that already works gets cheaper, and every centimetre inward
      raises the price of the punch that is being thrown anyway.

    **Run 4241-4300: the distance was bought, the score was not.** With
    ``pocket_bonus=2.0`` the gap did what it was paid to do -- pelvis-to-pelvis
    0.745 -> 0.672 m over 51 updates, still falling, and ``contact_frac``
    0.244 -> 0.332, 13% above the 0.294 the run without the bonus settles at.
    What did not move is the thing the money is denominated in: strip the
    multiplier back out (``official_point`` 0.43 / 2.04) and the raw point
    rate is 0.21, against the 0.22 it was before the bonus was switched on.
    ``pts_round`` sat at 165-169 for forty updates while the run without the
    bonus scored 179. The contact time gained and the conversion lost were the
    same number: points per second of contact fell 10.4 -> 8.5.

    The mechanism is one column, ``elbow_flex``. Closing that 7 cm did not
    buy a station, it spent the arm's travel: 0.14 -> 0.01 on the 0 -> 1 ramp,
    i.e. locked straight, while ``punch_mps`` fell 1.54 -> 1.37 and
    ``press``'s fold factor bottomed out on its floor. A straight arm at 0.672
    has no stroke left, so every "punch" is a lean and the referee's 5 N*s
    gate opens less often per second of contact the closer we stand. That is
    the opposite of 755: at 0.575 it keeps the elbow at 83 deg, so it holds
    17 cm of stroke *inside* the arm and re-fires in place every 215 ms.

    So the point price takes a second factor, the fold, and the pocket bonus
    is halved rather than removed -- the distance is worth keeping, it just is
    not worth buying at the price of the punch. ``fold_floor=1.0`` is the
    default, so every archived run keeps its exact arithmetic.

    **Run 4431-4470: the ramp pointed at a station that cannot punch.** With
    0.60 m full, the policy went there (pocket realised at 0.600, x2.0), and
    everything the bonus was supposed to buy went backwards: ``pts_round``
    202 -> 152, scoring events 202 -> 152, ``punch_mps`` 1.25 -> 1.14,
    ``eta`` 8.61 -> 7.08, ``press_level`` 0.956 -> 0.915, and
    ``ko_against_rate`` 0.005 -> 0.050. At 0.60 the chest is 6.7 cm from the
    plate (``fist_gap``), the elbow is locked (``elbow_flex`` 0.004) and there
    is nowhere to accelerate, so the extra 4.7 cm cost 50 points a round.
    A one-sided ramp cannot express "too close"; ``pocket_peak_m`` turns the
    price into a triangle with its apex at the station that actually won
    (0.647, 202 a round) and its near edge at 0.58.
    """
    points = env.scorer.step_points[_role(asset_cfg.name)]
    price = points
    if pocket_bonus:
        gap = pelvis_gap(env, asset_cfg.name)
        price = price * (
            1.0
            + pocket_bonus
            * pocket_weight(
                gap,
                pocket_full_m,
                pocket_zero_m,
                pocket_peak_m,
                pocket_near_m,
                pocket_far_m,
            )
        )
    if fold_floor < 1.0:
        # Mean over the two arms, not per hand: ``points`` is the pair's sum,
        # so a multiplier above it has to be the pair's average fold, or one
        # folded elbow beside one locked one would be paid as two folded.
        price = price * (
            fold_floor
            + (1.0 - fold_floor) * elbow_flexion(env, asset_cfg.name).mean(-1)
        )
    return price


def pocket_weight(
    gap: torch.Tensor,
    full_m: float = 0.60,
    zero_m: float = 0.75,
    peak_m: float = 0.0,
    near_m: float = 0.58,
    far_m: float = 0.74,
) -> torch.Tensor:
    """Where a gap sits on the station price curve, in [0, 1].

    One function, so the reward and the diagnostic column cannot disagree about
    what "inside the pocket" means.

    ``peak_m=0`` keeps the one-sided ramp this term was born with: full at
    ``full_m``, zero at ``zero_m``, linear between.

    ``peak_m>0`` switches to a triangle: full at ``peak_m``, zero at ``near_m``
    (too close) and at ``far_m`` (too far). The ramp is wrong in one direction
    the moment the policy takes it seriously. Run 4431-4470 had 0.60 m as full,
    pressed to it (pocket realised, x2.0, ``official_point`` 0.46) and paid for
    the last 4.7 cm with 25% of the score: 202 -> 152 a round, scoring events
    202 -> 152, ``punch_mps`` 1.25 -> 1.13, eta 8.61 -> 7.08, and a new
    ``ko_against_rate`` at 0.05. A one-sided ramp has no way to say "too
    close"; a triangle does, and 0.65 is where the best run on record stood
    (4364: 202 a round at 0.647).
    """
    if peak_m > 0.0:
        rise = ((gap - near_m) / max(peak_m - near_m, 1e-6)).clamp(0.0, 1.0)
        fall = ((far_m - gap) / max(far_m - peak_m, 1e-6)).clamp(0.0, 1.0)
        return rise * fall
    span = max(zero_m - full_m, 1e-6)
    return ((zero_m - gap) / span).clamp(0.0, 1.0)


def pelvis_gap(env, agent: str) -> torch.Tensor:
    """Horizontal pelvis-to-pelvis distance, metres.

    The distance that only a footstep changes. ``torso_gap`` is the distance a
    punch has to cross, but it is also the distance a waist pitch shortens, and
    this body already leans 31 deg to shorten it -- a reward written on the
    torso gap pays for exactly the lean that just drained the ankle.
    """
    ego_agent = env.scene[agent]
    opponent_agent = env.get_opponent(agent)
    pelvis_idx = ego_agent.body_names.index("pelvis")
    return (
        ego_agent.data.body_pos_w[:, pelvis_idx, :2]
        - opponent_agent.data.body_pos_w[:, pelvis_idx, :2]
    ).norm(dim=-1)


def taken_point_penalty(
    env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Points the opponent scored on this step (one point conceded each)."""
    return env.scorer.step_points[_role(env.get_opponent_id(asset_cfg.name))]


def landing_speed_reward(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    contact_ns: float = 0.5,
    slow: float = 0.25,
    fast: float = 0.90,
    power: float = 1.0,
    memory_steps: int = 3,
    decay: float = 0.7,
) -> torch.Tensor:
    """Arrival speed of the hand that is actually touching, in [0, 1].

    The gap this fills is the one the last 500 updates could not cross. Every
    contact is a collision at a mean of 1.9 N*s (``impact_ns``) and only 5% of
    them clear the referee's 5 N*s gate (``point_impulse_ns`` 7.0), and that
    5% barely moved across 500 updates: 18.8 touches per point at 954-1203 and
    19.8 at 1204-1453. So the table pays 9:1 for a hard landing over a tap
    (punch cycle 1.0 vs 0.52, impulse progress 1.0 vs 0.10, plus 3.8 for the
    point) and the policy still stands in a 1:2 exchange of taps, which means
    the missing thing is not the price of force but a *signal that separates
    force from leaning*.

    Every existing dense term fails that test:

    * ``impulse_progress`` reads the same 20 ms window the referee does, and a
      glove pressed into the torso holds ~100 N there -- 1.9 N*s, exactly the
      measured mean contact -- so a lean is indistinguishable from a jab and
      gets paid 0.10 of the cap.
    * ``punch_drive`` pays speed near the torso, which includes a fist orbiting
      half a metre short of anything (the windmill that got it cut to 3.5).
    * ``punch_cycle`` pays the throw-and-recover rhythm and is speed-scaled,
      but it is an *event* reward for the motion, blind to what happened.

    This one is gated on real contact and then reads the speed of the touching
    hand, so the two failure modes pay zero: a glove *parked* on the torso has
    speed ~0, and a windmill has no contact. Only a fist that arrives while it
    is arriving scores. ``punch_speed_by_hand`` also subtracts the torso
    velocity, so leaning (which drags both arms) cannot fake arrival speed.

    **Retargeted to the measured winner, which the old band paid nothing.**
    Blue 755 (529:3) arrived at **0.77 m/s** mean and 1.2-2.1 m/s peak,
    re-stroking every 216/227 ms; red's three scoring punches arrived at
    3.54 m/s. Against (slow 1.0, fast 2.5) the winner's entire cadence earned
    **exactly zero**, while a 1.5 m/s poke earned 0.35 of the cap. That is the
    same defect the two replays exposed in ``range``: the table was pricing the
    losing style and starving the winning one. It is also false to the
    referee, which counts *force over 20 ms*, not arrival speed -- the winner's
    5 N*s per stroke come from the trunk's mass behind the glove however slowly
    the glove travelled, and ``press`` already prices exactly that. So the band
    now saturates at 0.90 m/s, where the measured winning stroke is near full
    credit, and the weight is divided by the factor the band multiplies the
    level by (8 -> 2.8): today's behaviour keeps its money, only the ranking
    changes. The invariant to check is that ``reward/landing_speed`` stays near
    0.011/step while ``contact_frac`` and ``reward/press`` rise -- if the
    income moves instead, the renormalisation is wrong, not the band.

    **The speed is read from before the collision, not during it.** A contact
    lasts ~3 physics substeps (15 ms), i.e. less than one 20 ms control step,
    while ``body_vel_w`` is sampled at the end of the step. By the time the
    impulse window shows the contact, the collision has already absorbed and
    reversed the normal velocity: a 1.8 m/s jab reads ~1.3 m/s of total
    rebound speed and a negative normal component. Reading the contact frame
    directly would clamp half the samples to zero and then scale the reward by
    the rebound -- the same mistake the desktop reward-hacking branch made with
    ``tip_impact_speed``, where the term sat at raw 0.0025 for 108 updates and
    the policy never received a "be fast on arrival" gradient.

    So each hand carries a short memory of its last approach speed: it is
    refreshed with ``max(speed, memory * decay)`` on non-contact steps and
    *frozen* while touching, so the contact step reads the last pre-impact
    value. The memory decays over ``memory_steps`` and the payment is capped at
    ``memory_steps`` consecutive touching steps, so parking a glove on the
    torso buys at most a few steps of the speed it had when it arrived, then
    nothing.

    Linear in the speed (``power`` 1.0), not squared. The first 50 updates
    after this term went in paid 0.67/round, which back-solves to an arrival
    speed of 1.46 m/s: the whole distribution sits below the 2.5 m/s reference,
    so squaring it multiplies every sample by 0.09 and the term becomes
    pocket change against the 12/round action-rate tax. A square is the right
    shape once the distribution is already near the target and only the last
    band needs the money; while the whole distribution is in the low band,
    linear at least pays every +0.1 m/s the same. ``power`` stays a parameter
    so the shape can be restored once arrival speeds cluster above 2 m/s.

    ``fast`` used to be 2.5 m/s, the reference ``punch_cycle`` uses, on the
    argument that 2.5 is *not* enough to clear the gate on its own (2.5 m/s x
    1.7 kg x 100% transfer = 4.25 N*s, short of 5) so the arm still has to be
    taught to arrive fast. The premise survives -- speed alone never clears the
    gate -- but the number does not: it put the whole winning distribution
    below the floor. 0.90 is the saturation point, not a claim that 0.90
    arrives hard enough; crossing the gate still needs the trunk's mass behind
    the fist, which is the press problem, and ``press`` pays for it.

    Calibration, and it was wrong the first time. The 0.67/round of the first
    50 updates was back-solved to a 1.46 m/s arrival and the weight was set so
    that number would pay 3.7/round. What 1504-1753 actually paid was 15.9/round
    at 25, while ``touch_frac`` rose 0.029 -> 0.053, ``impact_ns`` fell 1.86 ->
    1.75 and conceded points rose 9.6 -> 15.1/round: the term was buying
    contact volume, not arrival speed. Two things were wrong and both are fixed
    here -- the memory was shared between the two robots (see the cache below),
    and 25 was set from a speed that the first run never confirmed. It is now
    12, and the check is not the income alone but the pair
    ``corr(income, impact_ns) > 0``: if the term pays more while delivered
    impulse falls, it is paying for touching. The gate pays ~20/round for the
    same punches, so 4-8/round is the whole budget this term may occupy.

    Run 60 (standing sandbag, clamp 0.656) broke that budget and made the
    defect visible: at weight 8 the term paid **34/round against press's 4.5**
    -- 7.5x the term it competes with -- while the fighter poked at
    ``contact_frac`` 0.20 and never held. An absolute budget in round-currency
    cannot survive the duty cycle changing 4x, so the budget is now stated as a
    *share*: this term may not be worth more than the press it is supposed to
    feed. At today's behaviour 30/304 points (10%), at 755's cadence 118/2010
    (6%) -- the share falls exactly when the fighter starts winning, which is
    the test to keep.
    """
    touching = env.scorer.impulse_of(_role(asset_cfg.name)) > contact_ns
    speed = punch_speed_by_hand(env, asset_cfg.name).clamp(min=0.0)

    # Per agent, not per env. ``terms()`` runs for both robots in the same
    # step, so a single attribute made the second call read the first robot's
    # memory: ``where(touching_B, memory_A, ...)`` froze A's value whenever B
    # touched (so it could not decay) and handed B a speed that may have been
    # A's. That both extends the freeze window and lets the faster robot's
    # approach pay for the slower one's contact, which is exactly the "pay for
    # touching" failure the 1504-1753 run showed: income 15.9/round against a
    # 3.7 budget, corr(income, touch_frac) = +0.96 while corr(income,
    # impact_ns) = -0.21.
    cache = getattr(env, "_landing_speed_cache", None)
    if cache is None:
        cache = {}
        env._landing_speed_cache = cache
    memory, age = cache.get(asset_cfg.name, (None, None))
    if memory is None or memory.shape != speed.shape:
        memory, age = torch.zeros_like(speed), torch.zeros_like(speed)
    age = torch.where(touching, age + 1.0, torch.zeros_like(age)).clamp(max=64.0)
    memory = torch.where(
        touching, memory, torch.maximum(speed, memory * decay)
    ).detach()
    cache[asset_cfg.name] = (memory, age.detach())

    level = ((memory - slow) / (fast - slow)).clamp(min=0.0, max=1.0)
    armed = touching & (age <= float(memory_steps))
    # Sum over hands, not max. Both the score gate and this term used to be
    # blind to which glove threw: the gate is ``impulse.amax`` over the pair
    # and the payoff was ``amax`` as well, so a fighter that only ever throws
    # with the lead hand collected the same shaping money as one that threw
    # with both and paid half the action-rate tax for it. The referee cools
    # each hand separately for 200 ms, so the second hand is worth a whole
    # second scoring channel -- it has to be priced as one. A dormant glove
    # contributes zero, so this change leaves a one-handed fighter's income
    # exactly where it is and only opens the option of a second one.
    return (level.pow(power) * armed).sum(dim=-1)


def impulse_progress_reward(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    threshold: float = THRESHOLD_NS,
    pedestal: float = 0.4,
) -> torch.Tensor:
    """Reward for the live 20 ms impulse window, per hand, steep at the gate.

    The sparse point reward only fires once the window clears 5 N*s, which is
    far too rare to learn from on its own when the warmup opponent barely
    moves. This term keeps a dense gradient alive and saturates at the scoring
    threshold so pressing harder than a point buys nothing extra.

    The convex body is the whole point. A *linear* reading was what produced
    the plateau at 3-4.5 N*s: at 4 N*s it already pays 80% of its cap, so the
    last 20% -- the only part that crosses the referee's gate -- was the
    cheapest 20% to skip. Cubed, 4 N*s is 51% and 5 N*s is 100%, so the
    marginal value of the final newton rises instead of flattening.

    Two changes turn that from a one-handed trap into a two-handed ladder.

    **Per hand, then summed.** The referee keeps a *separate* 200 ms cooldown
    per hand, so the second glove is a whole second scoring channel. Reducing
    over the pair with ``max`` before pricing threw that channel away: a
    fighter throwing only with the lead hand earned the same shaping money as
    one throwing with both. Now each hand is priced on its own reading and the
    two are added. A dormant hand contributes exactly zero, so this leaves a
    one-handed fighter's income where it was and only opens the second option.

    **A concave pedestal under the convex body.** Pricing each hand separately
    is not enough on its own, because the convex body starves the hand that is
    behind: its slope is ``L + 1.5 L^2``, which is 0.065 at the measured 0.3
    N*s of a dormant hand and 0.597 at the 1.9 N*s of the working one -- a
    9:1 gradient ratio *in favour of the hand that already works*. Additive
    shaping would then keep feeding the lead hand, i.e. reproduce the 703/953
    collapse with a larger bill. The pedestal ``(1+k) L / (L+k)`` is concave,
    so its slope is 1.46 at 0.3 N*s against 0.64 at 1.9 N*s: 2.3:1 the other
    way, which is what actually recruits the weak hand. The body still carries
    the gate (slope 1.57 at 5 N*s against 1.0 for a linear reading), so the
    last newton is still the most valuable one.

    ``k`` rather than ``sqrt`` on purpose: ``sqrt`` has infinite slope at zero,
    and zero is where a dormant hand spends every non-contact step, so the
    backward pass would carry inf through a term that is otherwise fine. The
    rational form is 0 at 0, 1 at 1, smooth, and its slope at zero is 2.4
    (the recruit component alone is 6.0) -- large enough to move a hand that
    has just touched, finite enough not to spike the update.
    """
    window = env.scorer.impulse_of(_role(asset_cfg.name))
    level = (window / threshold).clamp(min=0.0, max=1.0)
    body = 0.5 * level.square() + 0.5 * level.pow(3)
    knee = 0.2
    recruit = (1.0 + knee) * level / (level + knee)
    per_hand = pedestal * recruit + (1.0 - pedestal) * body
    return per_hand.sum(dim=-1)


def press_reward(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    level_full_m: float = 0.06,
    level_zero_m: float = 0.30,
    impulse_floor: float = 1.0,
    threshold: float = THRESHOLD_NS,
    fold_floor: float = 1.0,
) -> torch.Tensor:
    """Pay for *holding* a level glove on the trunk, per hand.

    This is the term the two replays asked for, and its shape comes from their
    arithmetic rather than from taste. The referee pays one point per 5 N*s of
    normal impulse per hand per 20 ms window, then blocks that hand for 200 ms.
    250 N of sustained pressure is therefore 5 N*s, i.e. a point every 200 ms,
    and the score is a clock:

        blue 755: 105.1 s of contact  ->  529 points
        blue 761:  37.9 s of contact  ->  192 points

    529/192 = 2.75 and 105.1/37.9 = 2.77. Points *are* contact-seconds times
    five. Our fighter's 884 N single punch (red, 0.76-1.69 s) is one point --
    the surplus impulse is consumed -- so the hardest hand in the match was
    worth 0.2 s of leaning on the other side of the ledger.

    Nothing in the table was a function of *where* the glove was. Note that
    ``impulse_progress`` is not the gap: it is read per control step, so it
    already prices duration, and it paid handsomely for the three head contacts
    of the recorded match. What it cannot see is that a head is a 0.10 m sphere
    and a trunk is a 0.17 x 0.12 m plate -- a glove that arrives 0.21 m high
    touches for one or two steps and leaves, and every one of those steps was
    paid in full. Duration is the *consequence* of height here, so height is
    the variable that has to be multiplied in, and ``press`` is that same
    money weighted by level. Its weight (8.0 since run 66) is above
    ``impulse_progress``'s 5.0 on purpose: that term pays for impulse arriving
    anywhere, this one only for impulse arriving at the plate, so their ratio
    is the price of aiming rather than a duplication. What ``press`` can never
    outbid is the score itself -- one full two-hand press of 200 ms is 3.2, and
    the point it produces pays 3.8.

    Priced for *continuity*, not for force: ``load`` saturates at the referee's
    own 5 N*s, so an 884 N spike and a 250 N lean pay the same, and because
    load is read per control step a glove parked on the plate collects several
    times what the same N*s collects as 20 ms pulses. Both replays show a
    parked glove -- blue 755's wrist stays 0.33-0.43 m from our trunk centre
    96% of the round, oscillating +-0.07 m at 2.3 Hz -- and the pair's real gap
    is points per contact-second: 10.0 for 755 (529 / (0.88 x 60 s), both
    gloves at the 200 ms limit) against 5.6 for run 66.

    Two multipliers, both ramps over the range the policy actually occupies:

    * ``level``: 1 inside 6 cm of the trunk's height, 0 at 30 cm. Measured on
      our own fighter at 0.21 m of error, so it pays 0.35 of the money today
      and keeps a real gradient. A kernel would pay 7e-8 and teach nothing --
      that is what run 58 was.
    * ``load``: 0 below 0.20 N*s (10 N), 1 at the referee's own 5 N*s. The
      floor exists so a glove parked in the air between the two bodies earns
      nothing; the ceiling so leaning harder than a point buys nothing. It was
      1.0 N*s (50 N) and that was one order of magnitude too high: the
      winner's measured force trace decays 600 -> 455 -> 335 -> 224 -> 159 ->
      129 -> 103 N inside 35 ms, so four fifths of the contact time it fought
      for sat below the gate and was paid zero. Lowering the floor pays
      contact *duration*, which is the one thing the replay says we lack.

    Summed over hands rather than maxed, because the referee keeps a separate
    200 ms cooldown per hand: the second glove is a whole second scoring
    channel, and blue 755 used it (269 left / 260 right against 73 / 119 for
    761, which is exactly the 2.75x points ratio).

    A third multiplier, ``fold``, and why it is inside this term rather than
    beside it. Run 68 closed the gap to 0.746 m and stopped -- the arm's own
    length -- and the one variable the table never read is the elbow angle:
    at 0.746 m a 600 N pulse scores ``level * load`` in full, i.e. the locked
    one-shot is paid exactly what blue 755's 2.3 Hz re-fire is paid. Pricing
    that separately, as a second copy of this product with weight 8.0, was a
    mistake worth naming: the same glove on the same plate would have been
    paid twice the moment it bent, which inflates the price of the thing that
    already works instead of moving money onto the thing that does not.

    So ``fold_floor`` splits the *existing* 8.0 instead of adding to it: a
    straight-arm press keeps ``fold_floor`` of the money and a folded one keeps
    all of it. 0.35 is chosen so the state the policy is in today is not
    bankrupted -- run 68's contacts fold the elbow by 2.4% of the ramp, so
    every contact step loses 62% of its press income and the gradient toward
    the fold starts at 5.2 per second of contact, not at zero. Full money
    requires the fold *and* the plate *and* the force, because this is still a
    product: tucking the guard earns nothing.
    """
    level = press_level(env, asset_cfg.name, level_full_m, level_zero_m)
    window = env.scorer.impulse_of(_role(asset_cfg.name))
    span = max(threshold - impulse_floor, 1e-6)
    load = ((window - impulse_floor) / span).clamp(0.0, 1.0)
    if fold_floor >= 1.0:
        return (level * load).sum(dim=-1)
    flex = elbow_flexion(env, asset_cfg.name)
    return (level * load * (fold_floor + (1.0 - fold_floor) * flex)).sum(dim=-1)


def elbow_flexion(
    env,
    agent: str,
    straight_rad: float = 0.35,
    folded_rad: float = 1.45,
) -> torch.Tensor:
    """How folded each elbow is, ``0`` straight -- ``1`` at the winner's fold.

    This is the one variable in the replay's mechanism that nothing in the
    table was a function of. Every term so far prices an *outcome* -- distance,
    height, impulse -- and the fighter can satisfy all three with a fully
    extended arm: at 0.746 m of chest gap a 0.75 m arm reaches the plate only
    by locking the elbow, and a locked elbow used to earn ``press`` in full
    (``level`` 0.95, ``load`` 1.0 on a 600 N pulse). That is the losing
    technique being paid the winner's money, and ``press``'s ``fold_floor`` is
    the split that closes it.

    The two ramp ends are geometry, not taste. With a 0.28 m upper arm and a
    0.47 m forearm-plus-glove, the shoulder-to-glove length is
    ``sqrt(a^2 + b^2 + 2ab cos(t))``, which is 0.746 m at t = 12 deg and
    0.575 m at t = 83 deg -- the two distances the table already knows. So
    0.35 rad (20 deg) is where "straight" ends and 1.45 rad (83 deg) is the
    winner's fold, and the ramp in between is the shortening that buys the
    re-fire in place. The joint itself runs -1.05 to 2.09 rad with a 25 N*m
    actuator, so both ends are comfortably inside what the body can hold.
    """
    ego_agent = env.scene[agent]
    ids = [ego_agent.joint_names.index(name) for name in ELBOW]
    span = max(folded_rad - straight_rad, 1e-6)
    return ((ego_agent.data.joint_pos[:, ids] - straight_rad) / span).clamp(
        0.0, 1.0
    )


def retract_after_score_reward(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    release_distance: float = 0.28,
    max_steps: int = 20,
) -> torch.Tensor:
    """Reward pulling a scoring hand back out of the torso after a point.

    **Switched off (weight 0).** The premise below -- that holding a fist on
    the torso pays only at the cooldown rate and is "only possible by leaning,
    which is what makes fighters fall" -- is contradicted by both recorded
    matches. Blue 755 held a glove on our trunk for 51.4 s with the right hand
    and 53.4 s with the left, scoring 529 points, and fell zero times; blue 761
    held 37.9 s in total and fell zero times. The holds are the *winning*
    behaviour, not the risky one, and the fighter that retracted (red, 3
    isolated head contacts in 1.7 s and then nothing for 58 s) lost 3:529.

    The function is kept because it is the only reader of ``scorer.scored`` and
    the next reader of that mask will want the same scaffolding; the weight is
    zero rather than the code deleted so that turning it back on stays a
    one-line experiment.

    Original note: the referee blocks a hand for 200 ms after it scores and the
    impulse window is only 20 ms wide, so a fist parked on the torso still pays
    -- but only at the cooldown rate.
    """
    if not hasattr(env, "punch_state"):
        env.punch_state = {}
    state = env.punch_state.setdefault(asset_cfg.name, {})
    if "retract_armed" not in state:
        state["retract_armed"] = torch.zeros(
            env.num_envs, 2, dtype=torch.bool, device=env.device
        )
        state["retract_steps"] = torch.zeros(
            env.num_envs, 2, dtype=torch.long, device=env.device
        )
    armed, steps = state["retract_armed"], state["retract_steps"]

    scored = env.scorer.scored[:, _role(asset_cfg.name)]
    armed.logical_or_(scored)
    steps.add_(1)
    steps[scored] = 0

    ego_agent = env.scene[asset_cfg.name]
    opponent_agent = env.get_opponent(asset_cfg.name)
    torso_idx = ego_agent.body_names.index(STRIKE_TARGET)
    hand_ids = [ego_agent.body_names.index(name) for name in HANDS]
    target = opponent_agent.data.body_pos_w[:, torso_idx, :3].unsqueeze(1)
    distance = (ego_agent.data.body_pos_w[:, hand_ids, :3] - target).norm(
        dim=-1
    )

    cleared = armed & (distance > release_distance) & (steps >= 1)
    expired = armed & (steps > max_steps)
    reward = cleared.sum(dim=-1).to(torch.float32)
    armed.logical_and_(~(cleared | expired))
    steps[cleared | expired] = 0
    return reward


def balance_margin_reward(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    safe_height: float = 0.45,
    exponent: float = 2.0,
) -> torch.Tensor:
    """Penalty on approaching the official 0.30 m fall line.

    The referee needs three continuous seconds below 0.30 m before it calls a
    KO, which with gamma=0.995 is far outside a 24-step credit horizon. A dense
    height margin is the only way the policy can learn the danger early.

    ``safe_height`` was 0.55, which sat above the lowest scoring body even in a
    neutral stance (0.505 m measured), so it charged 5.8 of task reward per
    round for standing normally. At 0.45 the margin is zero until a body
    actually drops, and the 0.15 m band down to the fall line makes the ramp
    four times steeper: 0.40 m already costs 20 per round instead of 2.5, so
    the term now reacts to danger rather than to posture.

    ``exponent`` exists because that same steepness is a posture tax again once
    a boxing crouch is on the table. With a square, sitting 5 cm lower (0.40 m)
    costs 20 per round while the points it saves are worth 1.6 each; the
    cheapest response is to stand up. A quartic charges 2.2 there and 102 at
    0.32 m against the square's 135, i.e. it keeps most of the wall but makes
    the top of the band nine times cheaper -- it separates "crouching" from
    "falling" instead of charging both at the same rate. Default 2.0 is the old
    shape.
    """
    agent = env.scene[asset_cfg.name]
    floor = env.physics.floor_height
    body_ids = [agent.body_names.index(name) for name in FALL_BODY_NAMES]
    height = agent.data.body_pos_w[:, body_ids, 2] - floor
    span = max(safe_height - FALL_HEIGHT_M, 1e-6)
    margin = ((safe_height - height).clamp_min(0.0) / span).pow(exponent)
    return margin.max(dim=-1).values


def upright_reward(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    free_tilt_deg: float = 60.0,
    free_back_deg: float = 20.0,
) -> torch.Tensor:
    """Penalty on torso tilt away from world up, past a free stance band.

    A boxing stance leans, and the previous version charged for the lean
    itself. At update 410 the mean torso tilt is 16.4 deg and this term is
    billing 4.9 of task reward per round for it -- on every step, whether or
    not a punch is being thrown. Measured against the rest of the table that
    is not a fall signal, it is a posture tax: task reward net of penalties
    fell from 12.0 to 4.3 per round while the raw income rose from 41 to 50,
    which is why 80% of the gradient was AMP imitation rather than boxing.

    The free band stops charging below 20 deg. A jab leans more than that and
    has to, while 60 deg still costs 0.44 per step (53 per round at weight
    -2.0), so the fall signal is untouched and only the standing tax is gone.

    Widened to 35 deg after the replay. The opponent that wins both recorded
    matches holds its trunk at 53.6-58.4 deg through the whole round and never
    falls, so 20 deg was not a fall band, it was a tax on the winning stance:
    at 54 deg this term billed (1-cos54) - (1-cos20) = 0.23, i.e. 26 per round
    at weight -2.0 and 0.02 s per step, on every step, for the pose that scores
    529 points. 35 deg leaves 19 deg of the old band, and the fall line is
    still charged by the same slope above it (45 deg costs 7.6/round, 60 deg
    costs 26).

    **Then made asymmetric, because the two directions are not the same
    failure.** 35 deg was still short of the pose it was widened for: at the
    measured 53.6 deg this term bills 0.226, i.e. 27 per round, while
    ``low_forward_guard`` pays 28 for the same pose at 0.657 m. The bracket is
    -27/+28, which is not a decision, it is noise -- the table spends 55/round
    to say nothing about the one posture the replays agree on. Two numbers
    settle which side the band belongs on:

    * the winners lean **forward** 53.6 deg (blue 755) and 58.4 deg (blue 761),
      hold it for a whole round and fall zero times;
    * every recorded fall goes **backward**: ``fall_lead_com_fwd_m`` reads
      -0.32 m at the crossing against +0.04 m in normal stepping, i.e. at the
      moment of no return the centre of mass is 32 cm *behind* the ankles, not
      in front of them. A trunk that went over the front would be leaning into
      its own punch, which is the direction the winner spends the round in
      without falling.

    So the band is 60 deg forward -- the top of the measured winning range is
    58.4, so this admits it with 1.6 deg to spare -- and 20 deg backward, where
    the falls actually are. The forward
    slope now starts where the winning stance ends instead of 23 deg inside it,
    and the backward side is charged four times harder than the old 35 deg
    symmetric band at the -39 deg that precedes a fall:

        pitch   old (35 free)   new (60 fwd / 20 back)
        +53.6   +0.226          +0.000
        +15.0    0.000           0.000
        -39.0   +0.042          +0.163

    Read it with ``ego/pitch_deg`` (signed, forward positive) and
    ``ego/fallen_fraction``: a run whose pitch sits at 40-55 with falls flat is
    the term doing its job, not the term being ignored.
    """
    agent = env.scene[asset_cfg.name]
    torso_idx = agent.body_names.index(STRIKE_TARGET)
    quat = agent.data.body_quat_w[:, torso_idx]
    up = torch.zeros_like(quat[:, :3])
    up[:, 2] = 1.0
    # Magnitude from the quaternion, sign from ``_posture``: the quaternion
    # gives the honest 3-D tilt (a sideways lean is not free either, and for a
    # narrow base it is the fatal one), while the sign is what separates the
    # winning direction from the falling one. Reading both from ``pitch_deg``
    # would let roll through for free; reading both from the quaternion cannot
    # tell +54 from -54.
    tilt = (1.0 - quat_apply(quat, up)[:, 2]).clamp_min(0.0)
    pitch = env._posture(asset_cfg.name)["pitch_deg"]
    free_deg = torch.where(
        pitch >= 0.0,
        torch.full_like(pitch, float(free_tilt_deg)),
        torch.full_like(pitch, float(free_back_deg)),
    )
    free = 1.0 - torch.cos(torch.deg2rad(free_deg))
    return (tilt - free).clamp_min(0.0)


def com_support_reward(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    free_forward_m: float = 0.30,
    free_back_m: float = 0.16,
    span: float = 0.22,
    limit: float = 1.0,
) -> torch.Tensor:
    """Penalty on the CoM running away from the ankle midpoint, past a dead zone.

    Measuring the offset from zero is not a balance criterion, it is a
    stand-still criterion. Walking and throwing both push the CoM 0.15-0.25 m
    ahead of the ankles, so with a 0.15 m scale both saturate the penalty at
    0.03/step while walking earns about 0.002/step of range reward. Net cost
    10:1, which is exactly why the warmup policy shuffled in at 0.07 m/s and
    never threw a punch.

    Falling is caught by two terms that do not look at this offset at all:
    ``balance_margin`` (body height dropping under 0.55 m) and ``upright``
    (torso tilt away from vertical). So this term only has to catch the
    over-committed lunge, hence the free zone.

    The dead zone is now *directional*, for the same reason ``upright`` is: the
    offset it measures has a sign in the body frame, and the two signs are
    different events. Pushing on an opponent is a forward commitment the
    opponent pushes back against -- the recorded winner spends the round with
    its trunk 53.6 deg forward and its gloves on a chest 0.576 m away, which
    puts its CoM ahead of its ankles by roughly the length of a shin. That is
    not a fall in progress; a fall in progress is the opposite sign, and the
    replays label it: ``fall_lead_com_fwd_m`` = -0.32 m at the crossing against
    +0.04 m in normal stepping. A symmetric 0.22 m dead zone therefore charged
    the press at the exact instant it was least dangerous and let the 0.32 m
    backward offset through at the instant it was fatal.

    So 0.30 m forward (above the 0.25 m a throw already produces, so the press
    is free) and 0.16 m backward (the crossing now reads 0.73 of the cap,
    against 0.21 with the old band). ``span`` unchanged, so the slope on the
    fall side is steeper for free: 0.06 m past the band costs 0.07 here
    against 0.00 before.
    """
    agent = env.scene[asset_cfg.name]
    feet = [
        agent.body_names.index(name)
        for name in ("left_ankle_roll_link", "right_ankle_roll_link")
    ]
    com = agent.data.root_com_w[..., :2]
    support = agent.data.body_pos_w[:, feet, :2].mean(dim=1)
    offset = com - support
    # Sign in the body frame: the arena is symmetric and the fighters circle,
    # so a world axis points backwards half the time (same reason
    # ``_posture`` measures pitch against the heading instead of world +x).
    heading = env._posture(asset_cfg.name)["heading"]
    along = offset[..., 0] * heading.cos() + offset[..., 1] * heading.sin()
    free = torch.where(
        along >= 0.0,
        torch.full_like(along, float(free_forward_m)),
        torch.full_like(along, float(free_back_m)),
    )
    excess = (offset.norm(dim=-1) - free).clamp_min(0.0)
    return (excess / span).square().clamp(max=limit)


def low_forward_guard_reward(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    low_m: float = 0.60,
    stand_m: float = 0.74,
    pitch_deg: float = 40.0,
    guard_front_m: float = 0.15,
    push_off_rad: float = 0.05,
) -> torch.Tensor:
    """Price the crouched, leaning-forward, hands-in-front posture.

    Until now the table only charged for being *low* (``balance_margin``) and
    for leaning (``upright``); nothing paid for it, so the equilibrium was a
    fighter at 0.69 m and 16 deg of lean, which is what the logs show and what
    the video shows being hit in the open trunk. Two facts make the naive
    version of this term wrong, and both are why it has three factors rather
    than one height kernel:

    * A crouch is only cheap to *reach* if it is cheap to *hold*, and it is
      not: with the square margin, 0.40 m costs 20 per round while the points
      it saves are worth 1.6 each, so the cheapest response is to stand up.
      That is a knob, not a reward problem -- ``--balance-exponent 4`` drops
      the same pose to 2.2 per round and separates "crouching" from
      "falling". This term is the income side of the same move.
    * Lowering the pelvis while the hands stay where they are does not protect
      the trunk, it uncovers it: the strike target is 4 cm above the pelvis,
      so a body that sinks 0.19 m under a stationary guard has moved its
      target 0.19 m *further* from its own gloves. That is exactly the
      asymmetry being fixed here (their target sits inside their guard, ours
      sits under it), so the guard factor is load-bearing, not decoration. It
      is scaled rather than gated -- ``0.35 + 0.65 * guard`` -- because a hard
      multiply would cut the height gradient to zero for every world that has
      not yet found the guard, i.e. all of them at the start.

    The "only if it does not fall" condition is a *same-step* quantity, and it
    is not the floor line. ``fallen`` is 0.3% of steps, and a round-end
    settlement of this income was tried and changed nothing: both arrive after
    the two seconds that decided the outcome. What is available on the step is
    whether the squat can still be pushed out of. On this body that is a joint
    angle, measured offline on the boxing URDF:

        pelvis 0.706 m   ankle_pitch -0.364   (neutral stance, 0.51 rad spare)
        pelvis 0.556 m   ankle_pitch -0.761   (0.11 rad left)
        pelvis 0.506 m   ankle_pitch -0.856   (0.017 rad left, i.e. 1 deg)
        pelvis 0.496 m   ankle_pitch -0.873   (at the limit, flat foot)

    The knee is not the constraint -- it still has 1.2 rad of flexion at the
    deepest pose -- so what "cannot get up" means here is the ankle, and the
    opponent this term is copying sits at 0.513 m with one degree of push-off,
    which is exactly why it cannot recover from anything. Paying full price at
    0.51 m pays for a pose that has already spent its recovery budget, so the
    gate multiplies by the share of ankle range still in hand. At 0.51 m that
    is about a third of the money, at 0.53 m all of it: the term still points
    down, it just stops paying for the last two centimetres, which are the ones
    that cannot be come back from.

    Read it off ``pelvis_h``, ``pitch_deg``, ``pts_round`` and ``fallen``.
    A pose reward that pays while points fall is a posture drill, not boxing.

    **Retargeted to 0.60 m and 40 deg** after the two recorded matches, because
    the goal was set from a scripted opponent that was itself set from a guess.
    What a *winning* policy does with this body, measured:

        blue 755    pelvis 0.657 [0.598, 0.801]   trunk 53.6 deg   waist 27.8
        blue 761    pelvis 0.525 [0.475, 0.801]   trunk 58.4 deg   waist 27.4
        red (us)    pelvis 0.706 -> 0.671         trunk  15 -> 26   waist 20 -> 26

    Two things follow. The lean is not 18 deg, it is 40-58 deg, and the free
    band of ``upright`` was the thing making 18 the equilibrium. And the height
    is not 0.51 m: 0.51 is the flat-foot floor with one degree of ankle left,
    which is why paying full price there was wrong to begin with. 0.60 m is
    where the ankle still has 0.24 rad (see the FK table above, interpolated
    between 0.556 and 0.706) and where blue 755 actually fights. Aiming at
    0.525 was considered and rejected: blue 761 reaches it with the heels up
    (flat-foot FK says its hip/knee/ankle put the pelvis at 0.376 m; the
    remaining 15 cm is foot pitch, joint sum -0.2 to -0.6 rad), so copying that
    exact number means copying a toe stance, and the toe stance is a separate
    decision with a smaller support polygon.

    ``stand_m`` 0.74 rather than 0.76: the ramp has to start above the state
    the policy is in or it has no gradient there, and the settled stance is
    0.713 m, not 0.773. At 0.74 it starts at 0.19 of the ramp -- small, but a
    slope, unlike the 7e-8 of run 58.
    """
    agent = env.scene[asset_cfg.name]
    # ``env._posture`` rather than a private copy of the same trigonometry:
    # the log and the reward have to read the same pelvis height and the same
    # signed pitch, or "pelvis_h fell to 0.51 while the term says it did not"
    # becomes another round of arguing with the metrics.
    posture = env._posture(asset_cfg.name)
    floor = env.physics.floor_height
    lowest = (
        agent.data.body_pos_w[
            :, [agent.body_names.index(n) for n in FALL_BODY_NAMES], 2
        ]
        - floor
    ).min(dim=-1).values
    above_floor = (lowest > FALL_HEIGHT_M).to(posture["pelvis_h"].dtype)
    # A ramp from the tallest stance the policy is seen in down to the target,
    # not a kernel centred on the target. The kernel version was measured: at
    # sigma 0.05 centred on 0.51, a body standing at 0.713 m sits 4 sigma out,
    # exp(-16.5) = 7e-8, and a term worth 1e-7 has no gradient either. Run 58
    # is the proof -- 52 updates, ``reward/low_forward_guard`` logged 0.000 in
    # every single row, pelvis 0.713 -> 0.714. The ramp is zero-gradient only
    # above the top of the measured range (0.773 at episode start, 0.713 once
    # settled), pays in proportion to how far down the body has come, and
    # saturates at ``low_m`` so it can never overpay for going deeper. Same
    # shape for the lean: the old term wanted 18 deg with sigma 10, which at
    # 7.7 deg of actual pitch is 0.35 of the way to nothing.
    drop = (
        (stand_m - posture["pelvis_h"]) / max(stand_m - low_m, 1e-6)
    ).clamp(0.0, 1.0)
    lean = (posture["pitch_deg"] / pitch_deg).clamp(0.0, 1.0)
    torso = agent.data.body_pos_w[:, agent.body_names.index(STRIKE_TARGET), :2]
    hands = agent.data.body_pos_w[
        :, [agent.body_names.index(n) for n in HANDS], :2
    ]
    cos, sin = posture["heading"].cos(), posture["heading"].sin()
    # Forward distance of each glove ahead of the fighter's own torso centre.
    # Both hands, minimum: one hand in front is a stance, two is a guard.
    forward = (
        (hands[..., 0] - torso[:, None, 0]) * cos[:, None]
        + (hands[..., 1] - torso[:, None, 1]) * sin[:, None]
    )
    guard = (forward / guard_front_m).clamp(0.0, 1.0).amin(dim=-1)
    # Recovery budget, read off the ankle rather than off the fall. ``q`` runs
    # toward its lower limit exactly as the pelvis goes down, so the remaining
    # range is the push-off left to stand up with, and it reaches zero on the
    # same geometry that turns a squat into a chair. The minimum of the two
    # ankles is the honest one: one foot with nothing left is enough to lose
    # the round, and it is what a deep asymmetric stance produces.
    ankles = [agent.joint_names.index(name) for name in ANKLE_PITCH]
    spare = agent.data.joint_pos[:, ankles] - (
        agent.data.soft_joint_pos_limits[:, ankles, 0]
    )
    push_off = (spare / push_off_rad).clamp(0.0, 1.0).amin(dim=-1)
    return above_floor * drop * lean * (0.35 + 0.65 * guard) * push_off


def lean_back_penalty(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    free: float = 0.06,
    span: float = 0.10,
    limit: float = 1.0,
) -> torch.Tensor:
    """Penalty on the centre of mass drifting *behind* the ankles.

    ``com_support`` above charges the offset's magnitude, so its dead zone has
    to be loose enough to let a boxer's forward lunge through -- punches push
    the CoM 0.15-0.25 m ahead of the feet, and the term is documented as a
    standing tax at anything tighter. 0.22 m is that compromise, and the cost
    of it is that the term never fires at all: the measured offset averages
    0.10 m and ``reward/com_support`` bills 1.4 per round, i.e. it is dead
    code.

    That leaves backward excursions unpriced. What is known is that the trunk
    rotates backwards before every fall in this run: ``fall_lead_pitch_deg``
    -37 to -45, with a foot 0.14-0.18 m in the air, an impulse of 1.1 N*s in
    the window (a point needs 5) and a capture point that climbs from 0.19 m
    two seconds out to 0.88 at the crossing. Nothing was hitting it -- and the
    falls are statistically independent of the shoves (21% inside 0.5 s against
    a 25% chance rate, 49% inside 1 s against 50%), so this is self-inflicted.
    What is *not* known is where the mass goes; the trunk rotating back is not
    the same statement, and a body whose hips run forward while the trunk rocks
    back looks like a forward fall on video and reads as a backward one here.

    Signing the term is what makes a tight dead zone affordable: leaning
    forward is free (the jab), only the other direction is charged.

    Measured from the *rear ankle*, not from the midpoint between the ankles.
    The stance is 0.32 m front to back, so a fighter carrying its weight on the
    back foot already sits 0.10-0.15 m behind that midpoint; a dead zone there
    fires on every ordinary weight shift and shoves the body forward, which is
    the one direction that has to stay free. Behind the rear ankle is outside
    the base under any stance, so the term cannot become a standing tax.
    ``free`` 0.06 m allows for the heel that sits behind the joint.

    The trunk angle is a different quantity, and this term must not be read off
    it. ``fall_lead_pitch_deg`` says the torso is *rotating* backwards; this
    says where the *mass* is. In a sit-down the two point opposite ways -- hips
    driving forward, trunk rocking back -- so the log carries
    ``fall_lead_com_fwd_m`` alongside to say which is happening. If this term
    bills nothing while the falls continue, the mass never leaves the base
    backwards, the body is going over forwards, and what is being charged here
    is the counter-rotation that was keeping it up.
    """
    agent = env.scene[asset_cfg.name]
    feet = [
        agent.body_names.index(name)
        for name in ("left_ankle_roll_link", "right_ankle_roll_link")
    ]
    ankles = agent.data.body_pos_w[:, feet, :2]
    # Same heading the posture columns use; a world-axis projection would mix
    # forward and lateral on half the worlds.
    heading = env._posture(asset_cfg.name)["heading"]
    cos, sin = heading.cos(), heading.sin()
    # The trailing ankle is the edge a backward fall crosses first, and unlike
    # the ankle midpoint it does not move when the fighter shifts its weight.
    # ``ankles`` is (N, foot, 2) while the heading is (N,), so the projection
    # has to broadcast over the foot axis explicitly.
    forward = cos[:, None] * ankles[..., 0] + sin[:, None] * ankles[..., 1]
    rear = forward.min(dim=-1).values
    com = agent.data.root_com_w[..., :2]
    com_fwd = cos * com[:, 0] + sin * com[:, 1]
    behind = (rear - free - com_fwd).clamp_min(0.0)
    return (behind / span).square().clamp(max=limit)


def capture_step_reward(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    sigma: float = 0.25,
    low: float = 0.02,
    high: float = 0.08,
) -> torch.Tensor:
    """Pay for putting a foot down on the capture point.

    Every fall in the resumed run measures the same thing: ``fall_lead_com_fwd_m``
    -0.32 m at the crossing against +0.04 m in normal stepping, so when the
    body crosses the fall line its ankles are 32 cm in front of its own centre
    of mass and no foot has ever gone back under it. Nothing in this table was
    watching where a foot lands -- ``foot_slip_penalty`` prices a sliding
    contact, ``action_rate_l2`` prices movement, and neither cares about the
    position that would have stopped the topple.

    The linear inverted pendulum says where that foot has to go: the capture
    point ``com + com_vel / sqrt(g/h)`` is the place a step has to reach for
    the body to stop there. So this pays ``exp(-(d/sigma)^2)`` on the distance
    from the foot being set down to that point, which is small only when the
    foot is where the mass is going.

    Two guards keep it from being farmable. The higher ankle is the one being
    placed -- comparing the two ankles rather than thresholding an absolute
    height avoids the few centimetres the ankle link sits above the floor even
    when the foot is flat. And the gate is 1 within ``low`` of the ground and 0
    above ``high``, so a foot held ten centimetres up earns nothing: hovering
    is not a step. A fighter already below the fall line earns nothing either,
    since a body on the floor would otherwise be paid for the leg it happens
    to be lying on.
    """
    agent = env.scene[asset_cfg.name]
    feet = [
        agent.body_names.index(name)
        for name in ("left_ankle_roll_link", "right_ankle_roll_link")
    ]
    ankles = agent.data.body_pos_w[:, feet, :2]
    heights = agent.data.body_pos_w[:, feet, 2]
    lift = (heights[:, 0] - heights[:, 1]).abs()
    swing = (heights[:, 0] >= heights[:, 1]).long()
    target = ankles[torch.arange(heights.shape[0], device=heights.device), swing]
    com = agent.data.root_com_w
    height = (com[:, 2] - env.physics.floor_height).clamp_min(0.10)
    omega = (9.81 / height).sqrt()
    dcm = com[:, :2] + agent.data.root_lin_vel_w[:, :2] / omega[:, None]
    error = (target - dcm).norm(dim=-1)
    gate = 1.0 - ((lift - low) / (high - low)).clamp(0.0, 1.0)
    alive = (env.fall_started[:, _role(asset_cfg.name)] < 0).to(heights.dtype)
    return torch.exp(-(error / sigma).square()) * gate * alive


def com_drop_reward(
    env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Penalty on downward centre of mass velocity; the precursor of a fall."""
    agent = env.scene[asset_cfg.name]
    return (-agent.data.root_lin_vel_w[:, 2]).clamp_min(0.0).square()


def fall_enter_penalty(
    env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """One-shot penalty the first time a fighter drops below the fall line."""
    return env.fall_entered[:, _role(asset_cfg.name)].to(torch.float32)


def ko_terminal_reward(
    env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Non-zero only on the step a knockout is confirmed for either fighter."""
    return env.ko_signal[:, _role(asset_cfg.name)]


def match_bonus_reward(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    scale: float = 8.0,
) -> torch.Tensor:
    """Terminal payoff for the *result* of the round, in [-1, 1] before weight.

    The dense table pays a rate -- ``190*0.02 = 3.8`` per point scored,
    ``140*0.02 = 2.8`` per point conceded -- and a rate has no preference
    between "both sides trade at 1:1" and "nobody scores at all", while the
    competition scores only the sign of the final difference. At
    ``gamma = 0.995`` the last point of a 60 s round is weighted
    ``0.995**2900 = 4.9e-7``, so a terminal term of any weight inside the
    dense table would have to be ~2e6 to matter. This is the term that makes
    the sign reachable: it fires once, on the step the round ends, and its
    weight is set in round units (see ``mujoco_rewards.terms``), so
    ``--match-bonus 80`` is worth 80 at saturation regardless of the 0.02
    control-period factor.

    ``tanh(net/scale)`` rather than ``net``: linear in the margin would pay
    for running up the score on an opponent already beaten, and the derivative
    at 0 is ``1/scale``, i.e. the term's marginal value of one point is
    ``W/scale``. ``scale = 8`` therefore matches ``W = 30`` to the 3.8 a point
    is already worth, and saturates around a 20-point lead.

    Zero everywhere except the final step of a round, including the
    timeout, so the bonus is the round's own score and not a running total.
    """
    role = _role(asset_cfg.name)
    net = env.scorer.points[role] - env.scorer.points[1 - role]
    return torch.tanh(net / scale) * env.round_over


def torso_gap(env, agent: str) -> torch.Tensor:
    """Horizontal torso-to-torso distance, the range a punch has to cross."""
    ego_agent = env.scene[agent]
    opponent_agent = env.get_opponent(agent)
    torso_idx = ego_agent.body_names.index(STRIKE_TARGET)
    return (
        ego_agent.data.body_pos_w[:, torso_idx, :2]
        - opponent_agent.data.body_pos_w[:, torso_idx, :2]
    ).norm(dim=-1)


def punch_drive_reward(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    sigma: float = 0.50,
    speed_cap: float = 2.5,
) -> torch.Tensor:
    """Pay for throwing a fist *fast* into the opponent's torso, in [0, 1].

    The referee only pays for 5 N*s inside a 20 ms window, i.e. about 250 N of
    average normal force. That is roughly a sixth of a real punch peak, so it is
    reachable -- but it is roughly 400x the impulse the current policy produces
    (about 0.013 N*s, a 0.65 N graze). Nothing in the reward ladder connected
    "hand resting on the chest" to "hand arriving at 2 m/s", and with a policy
    action std of 0.19 (about 10 mm of reference travel per step) a 0.4 m arm
    extension is a 40-sigma event: it cannot be found by exploration, only by
    following a gradient that keeps paying as the fist gets closer *and*
    faster.

    This is that gradient. It is the missing rung between the pure geometry of
    ``active_hit_shaping_reward`` (distance, speed-gated) and the impulse gate,
    and it is bounded so that oscillating the arm cannot farm it without bound:
    at full speed the whole per-step cap is one second of range shaping, and
    proximity only reaches 1.0 when the fist is on the torso.

    Priced per hand and summed, like ``impulse_progress_reward``: the referee
    cools each hand separately, so a guard hand that is closing on the target
    is a real second channel, and one hand contributes exactly zero when it is
    idle. The pair therefore spans [0, 2]; the weight carries that, not the
    shape.
    """
    ego_agent = env.scene[asset_cfg.name]
    opponent_agent = env.get_opponent(asset_cfg.name)
    torso_idx = ego_agent.body_names.index(STRIKE_TARGET)
    hand_ids = [ego_agent.body_names.index(name) for name in HANDS]

    # body_vel_w is [linear, angular]; a punch is judged against the *own*
    # torso so that simply walking forward earns nothing.
    own_torso_vel = ego_agent.data.body_vel_w[:, torso_idx, :3]
    wrist_pos = ego_agent.data.body_pos_w[:, hand_ids, :3]
    wrist_vel = (
        ego_agent.data.body_vel_w[:, hand_ids, :3] - own_torso_vel[:, None, :]
    )
    target = opponent_agent.data.body_pos_w[:, torso_idx, :3]
    target_vel = opponent_agent.data.body_vel_w[:, torso_idx, :3]

    diff = target[:, None, :] - wrist_pos  # [B, H, 3]
    distance = diff.norm(dim=-1)
    direction = diff / (distance.unsqueeze(-1) + 1e-6)
    closing = ((wrist_vel - target_vel[:, None, :]) * direction).sum(-1)
    proximity = torch.exp(-(distance / sigma).square())
    drive = closing.clamp(min=0.0, max=speed_cap) / speed_cap
    return (proximity * drive).sum(dim=-1)


def hand_reach(env, agent: str) -> torch.Tensor:
    """Closest fist to the opponent torso centre, in metres.

    The missing half of the range diagnosis. ``gap_m`` says how far the two
    chests are; this says whether the glove is anywhere near the target, and
    the two can disagree completely: a policy that steps in to 0.80 m and
    throws half-extension jabs reads as "in range" on the chest gap while the
    glove is still 0.45 m from anything it could hurt. Dividing this by the
    glove radius and the torso half-depth gives the actual air gap.
    """
    ego_agent = env.scene[agent]
    opponent_agent = env.get_opponent(agent)
    torso_idx = ego_agent.body_names.index(STRIKE_TARGET)
    hand_ids = [ego_agent.body_names.index(name) for name in HANDS]
    wrist_pos = ego_agent.data.body_pos_w[:, hand_ids, :3]
    target = opponent_agent.data.body_pos_w[:, torso_idx, :3]
    return (target[:, None, :] - wrist_pos).norm(dim=-1).amin(dim=-1)


def punch_speed_by_hand(env, agent: str) -> torch.Tensor:
    """Wrist closing speed towards the opponent torso, per hand, in m/s.

    Shape ``[worlds, hands]``. Kept per hand because the reward side needs the
    speed of the hand that is *actually touching*: the gloves are half a metre
    apart, so a max over both hands lets a right glove resting on the torso pay
    for a fast swing of the left arm.

    The own-torso velocity is subtracted so that leaning -- which drags both
    arms forward -- does not read as a punch.
    """
    ego_agent = env.scene[agent]
    opponent_agent = env.get_opponent(agent)
    torso_idx = ego_agent.body_names.index(STRIKE_TARGET)
    hand_ids = [ego_agent.body_names.index(name) for name in HANDS]
    own_torso_vel = ego_agent.data.body_vel_w[:, torso_idx, :3]
    wrist_pos = ego_agent.data.body_pos_w[:, hand_ids, :3]
    wrist_vel = (
        ego_agent.data.body_vel_w[:, hand_ids, :3] - own_torso_vel[:, None, :]
    )
    target = opponent_agent.data.body_pos_w[:, torso_idx, :3]
    target_vel = opponent_agent.data.body_vel_w[:, torso_idx, :3]
    diff = target[:, None, :] - wrist_pos
    distance = diff.norm(dim=-1)
    direction = diff / (distance.unsqueeze(-1) + 1e-6)
    closing = ((wrist_vel - target_vel[:, None, :]) * direction).sum(-1)
    return closing


def punch_speed(env, agent: str) -> torch.Tensor:
    """Best wrist closing speed towards the opponent torso, in m/s.

    Diagnostic only. The impulse log answers "did it hurt"; this answers "is
    the arm moving at all", and the two failure modes look identical in every
    other number. A 2 m/s fist that misses and a 0.05 m/s fist resting on the
    chest both read as zero impulse, but only one of them is worth waiting on.
    """
    return punch_speed_by_hand(env, agent).amax(dim=-1)


def guard_forward(env, agent: str) -> torch.Tensor:
    """Lead of the *lagging* glove ahead of the own torso centre, in metres.

    Telemetry for ``low_forward_guard``, whose payoff is multiplied by
    ``0.35 + 0.65 * clamp(lead / guard_front_m)``. That factor could not be
    read from the reward column at all: once the height ramp is at its top the
    product is zero no matter what the hands do, so "the term pays nothing"
    and "the gloves are not in front" looked identical for two runs. Logging
    the lead on its own makes the two separable, and the minimum rather than
    the mean is the honest one -- the term uses the lagging hand because one
    hand in front is a stance, two is a guard.
    """
    ego_agent = env.scene[agent]
    posture = env._posture(agent)
    torso = ego_agent.data.body_pos_w[
        :, ego_agent.body_names.index(STRIKE_TARGET), :2
    ]
    hands = ego_agent.data.body_pos_w[
        :, [ego_agent.body_names.index(n) for n in HANDS], :2
    ]
    cos, sin = posture["heading"].cos(), posture["heading"].sin()
    forward = (
        (hands[..., 0] - torso[:, None, 0]) * cos[:, None]
        + (hands[..., 1] - torso[:, None, 1]) * sin[:, None]
    )
    return forward.amin(dim=-1)


def ankle_spare(env, agent: str) -> torch.Tensor:
    """Push-off left in the tighter ankle, radians above its soft lower limit.

    Telemetry for the no-fall gate in ``low_forward_guard``. On the boxing URDF
    this reads 0.44 rad standing at 0.706 m, 0.11 at 0.556 and 0.02 at the
    flat-foot floor of 0.506, so it is the one number that says whether a
    squat can still be stood back up out of. Measured offline it was convincing;
    measured online it has never been printed, which is exactly how a gate
    worth a third of the money can quietly become a gate worth nothing.
    """
    ego_agent = env.scene[agent]
    ids = [ego_agent.joint_names.index(name) for name in ANKLE_PITCH]
    return (
        ego_agent.data.joint_pos[:, ids]
        - ego_agent.data.soft_joint_pos_limits[:, ids, 0]
    ).amin(dim=-1)


def fist_torso_gap(env, agent: str) -> torch.Tensor:
    """Vertical offset from each glove to the opponent's trunk centre, metres.

    Shape ``[worlds, hands]``. This is the "20 cm" the match replay is about,
    and it was not a number anywhere in the table, the log, or the reward:
    nothing in the code was a function of it.

    From ``match_01M8P83K49DADZ65TMY58WAYN5.hdf5`` (our fighter red, model
    728, against blue 755): red's five scoring contacts sat at 0.984-1.006 m
    because the head was the only thing at the height its glove travelled at,
    while blue's trunk sat at 0.792 m and its glove touched it 526 times in
    60 s. The gap is 0.21 m. Red's reach metric did not flag it -- ``reach_m``
    is dominated by the 0.60 m horizontal component, so 21 cm of vertical
    error is a 36% correction on a term already inside its tolerance band. The
    two bodies are not the same target either: a head is a 0.10 m sphere that
    moves, a trunk is a 0.17 x 0.12 m plate. Copying the opponent means getting
    the glove into the plate's plane, which is what this measures.
    """
    ego_agent = env.scene[agent]
    opponent_agent = env.get_opponent(agent)
    torso = opponent_agent.data.body_pos_w[
        :, opponent_agent.body_names.index(STRIKE_TARGET), 2
    ]
    hands = [ego_agent.body_names.index(name) for name in HANDS]
    return (ego_agent.data.body_pos_w[:, hands, 2] - torso[:, None]).abs()


def press_level(
    env,
    agent: str,
    level_full_m: float = 0.06,
    level_zero_m: float = 0.30,
) -> torch.Tensor:
    """How level each glove is with the opponent's trunk, in ``[0, 1]``.

    A ramp from ``level_zero_m`` (no money) to ``level_full_m`` (all of it),
    not a kernel on the target. The lesson of run 58 is paid for already: a
    Gaussian centred on a goal the policy is 4 sigma away from is worth
    ``exp(-16.5) = 7e-8`` and moves nothing in 52 updates. The measured gap is
    0.21 m, so the zero point has to sit *beyond* that or the new term starts
    life with the same dead gradient the old one died of; 0.30 m leaves 0.09 m
    of usable slope above the current state.
    """
    gap = fist_torso_gap(env, agent)
    span = max(level_zero_m - level_full_m, 1e-6)
    return ((level_zero_m - gap) / span).clamp(0.0, 1.0)


def range_reward(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    target_distance: float = 0.61,
    outer_sigma: float = 0.20,
    inner_sigma: float = 0.20,
) -> torch.Tensor:
    """Cauchy attractor on the torso gap at punching range.

    A stationary payoff at the right range is what pays for the walk in: pure
    closing-speed shaping is return-neutral, so idling and advancing score the
    same while walking in still costs balance and action-rate penalties.

    The kernel is Cauchy rather than Gaussian on purpose. The fighters spawn
    about 2.07 m apart, and a Gaussian with sigma 0.30 gives
    ``exp(-((2.07-0.88)/0.30)^2) = 3.4e-4`` there -- effectively no gradient, so
    for the first dozen updates nothing in the task reward pointed at the
    opponent and the approach was actually being driven by the AMP style term
    decaying away. Cauchy falls off polynomially: at 2.07 m it still carries a
    slope of about -0.10/m, which is a usable gradient over the whole runway.

    The kernel stays asymmetric -- inner falls off in 0.14 m against 0.50 m
    outside -- so crowding the opponent still costs immediately. That inner
    slope is the anti-leaning term: at this range a fist reaches the torso by
    extending the arm, not by pushing the chest forward.

    ``target_distance`` moved from 0.72 m to 0.88 m once the impulse telemetry
    became readable: fists already graze the opponent's torso at a mean gap of
    0.96 m, so 0.72 m is not striking range, it is clinch range. There the arm
    is folded and cannot accelerate, and the only way to keep the reward is to
    lean the chest into the opponent -- which scores penetration-recovery
    impulses and is exactly the behaviour that produces falls. Arm's length is
    where a jab can be thrown, so that is where the attractor belongs.

    Retargeted again, to 0.66 m, and the inner sigma widened from 0.14 to 0.24,
    because the 0.88 m reading came from *our* fighter and the winners of both
    recorded matches fight at 0.575 m and 0.662 m. The anti-crowding slope was
    priced against a jab; what actually wins this ruleset is a sustained press,
    and a press at 0.88 m of chest gap is geometrically impossible -- the arm
    is 0.75 m long. Charging 0.66 m at all with the old inner sigma would have
    billed the winning range as crowding: at 0.575 m the kernel falls to 0.26 of
    its peak, i.e. the term would pay the loser's distance and tax the winner's.
    0.24 keeps a slope (0.60 m costs 21% of the plateau) without banning the
    clinch the referee pays for.

    Retargeted a third time, to 0.61 m, and the *outer* sigma cut from 0.50 to
    0.30. The 0.66 m that this docstring used to defend was the arithmetic mean
    of 0.575 and 0.662, and a mean of two stances buys neither. Thirty updates
    of press-8.0 telemetry then showed where the fighter actually parks: a gap
    of 0.73-0.75 m, with the gloves at the right *height* 81% of the time
    (``press_level`` 0.809) and actually touching 27% of the time
    (``contact_frac`` 0.266). That pair has only one reading -- the fist hovers
    10-15 cm short of the plate -- and it is a geometry, not a habit: with a
    0.75 m arm and 0.754 m of chest gap every touch has to be fully extended,
    so no glove can stay on the plate and ``load`` is zero. At 0.576 m the
    elbow keeps 0.18 m of slack and the same hand re-fires in place, which is
    how blue 755 holds 0.88 of the round.

    The outer sigma is the half that was doing the damage. Cauchy with a 0.50 m
    scale scores ``1/(1+(0.144/0.50)^2) = 0.92`` of the plateau at 0.754 m, so
    the old shape told a parked fighter it had already arrived and no weight
    increase could have paid for the last 15 cm -- the term pays for a distance
    it does not distinguish. At 0.30 the same gap scores 0.81 and the approach
    to 0.61 is worth a fifth of the term, while 0.60 m (the crowding edge this
    term is supposed to charge) drops to 0.998 of the plateau and 0.45 m to
    0.61, i.e. the anti-lean slope survives.
    """
    offset = torso_gap(env, asset_cfg.name) - target_distance
    sigma = torch.where(
        offset >= 0,
        torch.full_like(offset, outer_sigma),
        torch.full_like(offset, inner_sigma),
    )
    return 1.0 / (1.0 + (offset / sigma).square())


def approach_reward(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    scale: float = 1.0,
) -> torch.Tensor:
    """Potential-based closing speed on the torso-to-torso distance.

    A plain "walk forward" reward pays every step, so a policy that paces back
    and forth collects it forever. Shaping on the *change* of distance is
    return-neutral for any closed loop, so retreating costs exactly what
    advancing earns and idling pays nothing.
    """
    if not hasattr(env, "punch_state"):
        env.punch_state = {}
    state = env.punch_state.setdefault(asset_cfg.name, {})
    if "approach_prev" not in state:
        state["approach_prev"] = torch.zeros(env.num_envs, device=env.device)
    previous = state["approach_prev"]

    distance = torso_gap(env, asset_cfg.name)
    # A zero sentinel means "no previous sample", e.g. the step after a reset.
    closing = torch.where(
        previous > 0,
        (previous - distance) / 0.02 * scale,
        torch.zeros_like(distance),
    )
    previous.copy_(distance)
    return closing.clamp(min=-1.0, max=1.0)



# --- Source terms: paying for time, and paying for the engine -------------
#
# The table has 24 terms and every one of them is an *event* price: a point
# crosses the gate, a punch completes, a fall starts, a point is conceded. The
# time between events is free. That is why ``punch_stroke`` and ``gap_m`` have
# flat gradients (-0.00009 and -0.00001 per update over 4280-4312): the only
# way to earn faster is to complete more events per second, and the number of
# events per second is set by the excursion, because a punch needs 0.75 m/s to
# start and 0.3x that to complete. A fighter who stays on the plate never
# starts a punch, so staying is unpaid.
#
# Two runs already bracket the problem from both sides:
#
#   4241-4312  stroke 0.279, duty 0.30, 176 points -- leaves the plate to
#              accelerate, so 70% of the round is air.
#   4431-4466  stroke 0.171, glove welded to the plate (``press_level`` 0.918,
#              ``fist_gap`` 0.066), 152 points -- duty is high and *eta*
#              collapsed, because a glove that does not move delivers no
#              impulse. Same score from the opposite corner.
#
# 755 is neither: stroke 0.10, duty 0.79, 529 points. It keeps the glove on
# the plate *and* keeps delivering force, because the force does not come from
# the glove's own travel -- it comes from 30 kg of trunk rocking at 2.3 Hz
# behind it. The two terms below are the two halves of that sentence, and
# neither is a monotone transform of anything already in the table:
#
#   ``contact_hold_reward``  changes the *unit* from event to second. It is
#       deliberately not multiplied by ``load``, which is the one thing that
#       separates it from ``press``: at the measured 0.92 N*s mean contact,
#       ``press`` pays (0.92-0.2)/4.8 = 15% of its weight and this pays 100%.
#       A glove resting on the plate therefore earns here and does not earn
#       there, which is exactly the gradient run 4431 needed and did not have.
#
#   ``pelvis_pump_reward``   changes the *source*. Nothing in the table reads
#       the trunk's velocity; ``press`` reads the force at the plate, so a
#       straight-arm shove and a body-driven press are the same number. This
#       reads ``|v_par|``, the trunk velocity projected on the line between
#       the two fighters, so a parked glove scores 0 and a rocking one scores.
#       Absolute value, not ``relu``: the retract half of the cycle is where
#       the next press gets its travel, and paying only the forward half
#       teaches a shove that ends when it hits something.
#
# Neither raises the price of an existing term, and neither touches a fall
# term. What keeps them from buying a fall is the gate: both are multiplied by
# a reach ramp, so they pay only while a glove is beside the plate.


def contact_hold_reward(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    contact_ns: float = 1.0,
) -> torch.Tensor:
    """Fraction of this step's hands that are loaded at the plate, in ``[0, 1]``.

    One point per hand per 5 N*s with a 200 ms cooldown is a *duty cycle*: the
    referee pays 5 times per second per hand for as long as the plate is
    covered, so the score is ``50 x (loaded hands) x P(impulse >= 5 | loaded)``
    and 755 runs it at 0.88 of the theoretical 600. Every term in this table
    prices the second factor; none prices the first, which is why a policy can
    be at 88% of the winner's *efficiency* and 33% of its score.

    ``contact_ns`` 1.0 is the same floor ``contact_keep`` uses and the same one
    the 755 replay was binned at: four fifths of the winner's contact samples
    sit below 5 N*s and still hold the plate, so a 5 N*s floor here would pay
    nothing for the behaviour that makes its duty 0.79. At 1.0 N*s (= 50 N
    mean over the 20 ms window) a glove that is merely resting does not
    qualify; one that is pressing does.

    Read with ``contact_frac``: this term is the *price*, that column is the
    *quantity*. If the price rises and the column does not, the gate is not
    what is missing.
    """
    window = env.scorer.impulse_of(_role(asset_cfg.name))
    loaded = (window >= contact_ns).to(torch.float32)
    return loaded.mean(dim=-1)


def pelvis_pump_reward(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    speed_ref: float = 0.55,
    deadband: float = 0.05,
    decay: float = 0.90,
    near_m: float = 0.34,
    far_m: float = 0.46,
    load_floor: float = 0.5,
) -> torch.Tensor:
    """Trunk speed along the fight line, paid only while a glove is loaded.

    The engine, measured where it lives. ``press`` is the force at the plate
    and cannot tell where it came from: a 600 N straight-arm jab and a 250 N
    lean into a folded guard are the same ``level x load``. The replay says
    they are different acts -- the winner's wrist travels 0.07 m relative to
    its own trunk while the trunk holds 53.6 deg and rocks at 2.3 Hz, so the
    hand is a contact pad and the pelvis/trunk is the crank.

    ``v_par`` is the trunk's world velocity projected on the unit vector from
    our trunk to theirs, i.e. it is *our* motion, not the rate at which the
    gap happens to be closing. The distinction matters the moment the opponent
    stops being a statue: ``-d(gap)/dt`` is positive when the opponent
    retreats and we stand still, and a table built on it pays for chasing,
    which is a long excursion and therefore the opposite of what this run is
    trying to buy.

    ``|v_par|`` rather than ``relu(v_par)`` because a pump is a cycle: the
    retract is where the next press gets its travel. Paying only the forward
    half leaves the policy the option of shoving once and then parking, which
    is the equilibrium 4241-4312 already sits in.

    Gates, in the order they bite:

    ``reach``   a ramp from ``far_m`` to ``near_m`` on the closest fist. Same
                reason ``low_forward_guard`` ramps from 0.74 m instead of the
                target: a hard contact flag has no slope in the state the
                policy occupies (70% of steps are air), so a term gated on it
                would be dead for most of the batch.
    ``load``    at least one hand at 0.5 N*s. A shake that never presses is
                not a pump, and this is what stops the term from buying one.

    ``speed_ref`` 0.55 m/s is the winner's trunk speed: 0.05 m of half-travel
    at 2.3 Hz is 0.72 m/s peak and 0.46 m/s mean, so 0.55 saturates just
    above the mean and refuses a chase. ``deadband`` 0.05 keeps stance sway
    out; ``decay`` 0.90 is a 190 ms time constant, one control cycle of the
    2.3 Hz rock, so the reading is the envelope of the cycle rather than its
    instantaneous phase.
    """
    name = asset_cfg.name
    agent = env.scene[name]
    opponent = env.get_opponent(name)
    own_idx = agent.body_names.index(STRIKE_TARGET)
    opp_idx = opponent.body_names.index(STRIKE_TARGET)
    self_xy = agent.data.body_pos_w[:, own_idx, :2]
    opp_xy = opponent.data.body_pos_w[:, opp_idx, :2]
    vel_xy = agent.data.body_vel_w[:, own_idx, :2]
    line = opp_xy - self_xy
    unit = line / (line.norm(dim=-1, keepdim=True) + 1e-6)
    v_par = (vel_xy * unit).sum(dim=-1)

    span = max(speed_ref - deadband, 1e-6)
    magnitude = ((v_par.abs() - deadband) / span).clamp(0.0, 1.0)

    if not hasattr(env, "punch_state"):
        env.punch_state = {}
    state = env.punch_state.setdefault(name, {})
    pump = state.get("pump")
    if pump is None or pump.shape != magnitude.shape:
        pump = torch.zeros_like(magnitude)
        state["pump"] = pump
    pump.mul_(decay).add_(magnitude, alpha=1.0 - decay)

    reach = hand_reach(env, name)
    near_gate = ((far_m - reach) / max(far_m - near_m, 1e-6)).clamp(0.0, 1.0)
    window = env.scorer.impulse_of(_role(name)).amax(dim=-1)
    loaded = (window >= load_floor).to(torch.float32)
    return pump * near_gate * loaded
