from __future__ import annotations
from typing import List

import torch
from holoboxing.evaluation.runtime.fall_rules import (
    FALL_BODY_NAMES,
    FALL_HEIGHT_M,
)
from holoboxing.training.envs.entities import SceneEntityCfg
from holoboxing.training.tasks.combat.config.sandbag import AGENTS
from holoboxing.training.tasks.combat.mdp.geometry import (
    quat_apply_wxyz as quat_apply,
    quat_conjugate_wxyz,
)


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


def reset_punch_state(env, env_ids):
    for state in getattr(env, "punch_state", {}).values():
        for value in state.values():
            value[env_ids] = 0


def custom_action_rate_l2(
    env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    action_manager = (
        env.action_managers[asset_cfg.name]
        if hasattr(env, "action_managers")
        else env.action_manager
    )
    return torch.sum(
        torch.square(action_manager.action - action_manager.prev_action), dim=1
    )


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
    if asset_cfg.name not in env.punch_state:
        env.punch_state[asset_cfg.name] = {
            "phase": torch.zeros(num_envs, 2, device=device, dtype=torch.long),
            "steps": torch.zeros(num_envs, 2, device=device, dtype=torch.long),
            "max_pos_speed": torch.zeros(num_envs, 2, device=device),
        }
    state = env.punch_state[asset_cfg.name]
    phase, steps, max_pos_speed = (
        state["phase"],
        state["steps"],
        state["max_pos_speed"],
    )

    # Helper to process one hand (index 0: left, 1: right)
    def _process_hand(
        radial_vel: torch.Tensor, hand_idx: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hand_phase = phase[:, hand_idx]
        hand_steps = steps[:, hand_idx]
        hand_max_pos = max_pos_speed[:, hand_idx]

        # Start: outward speed above threshold.
        start_mask = (hand_phase == 0) & (radial_vel > v_start_thresh)
        if start_mask.any():
            hand_phase[start_mask] = 1
            hand_steps[start_mask] = 0
            hand_max_pos[start_mask] = radial_vel[start_mask]

        # Update active punches.
        active_mask = hand_phase == 1
        if active_mask.any():
            hand_steps[active_mask] += 1
            # Track maximal positive speed during the window.
            hand_max_pos[active_mask] = torch.maximum(
                hand_max_pos[active_mask], radial_vel[active_mask]
            )

        # Completion: strong enough retract (negative radial speed)
        # within the same time window.
        success_mask = (
            active_mask
            & (radial_vel < 0.0)
            & ((-radial_vel) >= retract_ratio * hand_max_pos)
            & (hand_steps <= max_steps)
        )

        reward = torch.zeros_like(radial_vel)
        if success_mask.any():
            reward[success_mask] = base_reward

        # Timeouts: active too long without completion.
        timeout_mask = active_mask & (hand_steps > max_steps)

        # Reset state for finished (success or timeout) punches.
        reset_mask = success_mask | timeout_mask
        if reset_mask.any():
            hand_phase[reset_mask] = 0
            hand_steps[reset_mask] = 0
            hand_max_pos[reset_mask] = 0.0

        # Write back to global tensors.
        phase[:, hand_idx] = hand_phase
        steps[:, hand_idx] = hand_steps
        max_pos_speed[:, hand_idx] = hand_max_pos
        return reward, start_mask, success_mask

    reward_l, l_start, l_complete = _process_hand(l_radial_vel, hand_idx=0)
    reward_r, r_start, r_complete = _process_hand(r_radial_vel, hand_idx=1)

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


# =============================================================================
# 755 replication terms.
#
# Everything below reads ``env.scorer[agent]`` (see ``mdp/scoring.py``), which
# reproduces the referee's 20 ms / 5 N*s / 200 ms rule. The design rule for this
# block is one sentence: **no term pays for a pose that is not touching.**
#
# That rule is why the old table lost. ``low_forward_guard`` paid 50.8 per round
# for a guard held in the air, ``range`` paid 23.3 for a distance already
# reached, ``capture_step`` 17.9 for standing where it already stood -- 88% of
# the income was collectable without ever touching the opponent, and the policy
# collected it. The winner of both replays spends 88% of its time *in contact*,
# so at that level of play "posture" and "contact" are the same event; pricing
# them separately is what let the two come apart.
#
# The measured signature this block is built to reproduce (blue, match 1):
#   529 points / 60 s        median 105 ms between hits (p10 90, p90 130)
#   6.84 N*s per hit         0.77 m/s glove speed (pushing, not swinging)
#   105.1 s of contact       contact height 0.792 m, 526/529 on the trunk
#   0.549 m root gap         269 left / 260 right (both hands score)
#   53.9 deg trunk pitch     0.54-0.68 rad elbow swing, in anti-phase
# =============================================================================

FISTS = ("left_wrist_yaw_link", "right_wrist_yaw_link")
ELBOWS = ("left_elbow_joint", "right_elbow_joint")
TRUNK = "torso_link"


def _scorer(env, agent):
    scorer = getattr(env, "scorer", None)
    if scorer is None:
        raise RuntimeError(
            "env.scorer is missing: the 755 terms need the referee clock, "
            "see mdp/scoring.py and MujocoSandbagEnv.step"
        )
    return scorer[agent]


def _fist_and_trunk(env, agent):
    ego = env.scene[agent]
    other = env.get_opponent(agent)
    fists = [ego.body_names.index(n) for n in FISTS]
    trunk = ego.body_names.index(TRUNK)
    opp_trunk = other.body_names.index(TRUNK)
    return ego, other, fists, trunk, opp_trunk


def press_level(
    env,
    agent: str,
    full_m: float = 0.06,
    zero_m: float = 0.30,
) -> torch.Tensor:
    """How level each glove is against the opponent's trunk, ``[worlds, 2]``.

    1 inside 6 cm of the trunk's own height, 0 at 30 cm. The winner's contact
    height is 0.792 m against a trunk centre at ~0.805 m, i.e. 1.3 cm -- it is
    not aiming at a height, it is aiming at the plate. A glove 21 cm high
    touches a 0.10 m head for one step and leaves; that was the losing
    behaviour the old ``impulse_progress`` paid in full.
    """
    ego, other, fists, _, opp_trunk = _fist_and_trunk(env, agent)
    fist_z = ego.data.body_pos_w[:, fists, 2]
    trunk_z = other.data.body_pos_w[:, opp_trunk, 2].unsqueeze(-1)
    error = (fist_z - trunk_z).abs()
    span = max(zero_m - full_m, 1e-6)
    return ((zero_m - error) / span).clamp(0.0, 1.0)


def elbow_flexion(
    env,
    agent: str,
    straight_rad: float = 0.35,
    folded_rad: float = 1.45,
) -> torch.Tensor:
    """Elbow fold per hand, ``0`` straight, ``1`` at the winner's fold.

    The ramp ends are geometry, not taste. With a 0.28 m upper arm and a 0.47 m
    forearm-plus-glove the shoulder-to-glove reach is 0.746 m at 12 deg and
    0.575 m at 83 deg, so 0.35 rad is where "straight" ends and 1.45 rad is the
    fold the winner holds. The 0.17 m between those two lengths is exactly the
    per-punch stroke measured in the replay (0.139 / 0.115 m).

    The joint runs -1.05..2.09 rad on a 25 N*m actuator, so both ends are
    comfortable: this is a posture the body can hold, not a limit being pushed.
    """
    ego = env.scene[agent]
    ids = [ego.joint_names.index(n) for n in ELBOWS]
    q = ego.data.joint_pos[:, ids]
    span = max(folded_rad - straight_rad, 1e-6)
    return ((q - straight_rad) / span).clamp(0.0, 1.0)


def official_point_reward(
    env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Points the referee actually awarded this step, 0/1/2.

    The only term in the table that is not a proxy. Everything else here is a
    guess about what produces these; this is the thing itself, and it is why a
    run that games the rest of the table still cannot fake a score.
    """
    scorer = _scorer(env, asset_cfg.name)
    return scorer.scored.sum(-1).to(env.scene[asset_cfg.name].data.root_pos_w.dtype)


def press_reward(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    level_full_m: float = 0.06,
    level_zero_m: float = 0.30,
    fold_floor: float = 0.35,
    curve: float = 0.5,
) -> torch.Tensor:
    """Force on the plate, level, and folded -- the winner's contact per hand.

    ``load`` is the 20 ms window against the referee's own 5 N*s, so full money
    is exactly "one point's worth of force" and nothing above it pays more: a
    600 N spike and a 250 N lean are the same point, which is what makes
    *duration* the thing worth learning.

    ``curve=0.5`` exists because of a measurement, not a preference. Contact in
    the run this replaced read 0.25 N*s, i.e. 1% of a linear ramp, so ``level``
    (0.94) and ``fold`` (0.37) were both multiplying 0.01 and the term paid 1.1
    per round against a potential of 24000. A square root keeps 5 N*s as full
    money and makes 0.25 N*s worth 20%, so the gradient at the bottom -- where
    the policy stands -- is 19x steeper without changing what "full" means.

    ``fold`` splits this weight rather than adding to it: a straight arm keeps
    35%, a folded one all of it. Duplicating the product at a second weight was
    tried and is only a price rise on the glove already on the plate.
    """
    scorer = _scorer(env, asset_cfg.name)
    level = press_level(env, asset_cfg.name, level_full_m, level_zero_m)
    load = (scorer.impulse / max(scorer.threshold, 1e-6)).clamp(0.0, 1.0)
    if curve != 1.0:
        load = load.pow(curve)
    flex = elbow_flexion(env, asset_cfg.name)
    return (level * load * (fold_floor + (1.0 - fold_floor) * flex)).sum(-1)


def cadence_reward(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    target_s: float = 0.105,
    sigma_s: float = 0.045,
) -> torch.Tensor:
    """Pay for re-firing on the winner's clock, *either hand*, on the hit.

    This is the one term with no ancestor in the old table, and it is the whole
    difference between a glove parked on the plate and a glove that keeps
    hitting it. ``press`` prices force and duration; it cannot tell a 105 ms
    re-fire from a hand that never moved, because both hold the same 5 N*s.

    It reads the **pair** clock (``pair_interval``), not the per-hand one, and
    that is a correctness fix rather than a preference. The replay's 105 ms is
    the gap between consecutive hits by any hand -- 269 left against 260 right
    over 60 s is a fighter alternating gloves, not a single glove firing at
    9.6 Hz. The referee blocks *each hand* for 200 ms, so a per-hand rule can
    never go below 0.20 s: with the 45 ms window the best a single glove can
    read is exp(-4.5) = 1%, and four runs logged 0.0000 per step -- the term
    has never paid once. Read on the pair instead, 105 ms is reachable, and
    the only way to reach it is to alternate, because the hand that just
    scored is locked for ten steps. That makes this term the alternation
    dimension: it pays for the piston, and it cannot be farmed by one glove.

    At 50 Hz the achievable values around 105 ms are 0.10 s and 0.12 s; both
    read 0.99 and 0.90 inside a 45 ms window, so the target is a band rather
    than a point. A 210 ms same-hand rhythm reads 0.024 -- close to nothing,
    which is correct: that rhythm throws away half the referee's rate.

    Paid only on a hit, and only once. A fighter that lands nothing earns
    nothing here, so this is a multiplier on the scoring event, not a salary.
    """
    scorer = _scorer(env, asset_cfg.name)
    error = (scorer.pair_interval - target_s) / max(sigma_s, 1e-6)
    shape = torch.exp(-error * error)
    # ``pair_landed``, not ``any_scored``: the fighter's first score of the
    # round reads interval 0 s, which would be scored as the best possible
    # cadence. Gating on the first hit is what made the old column report
    # 20 ms while no hand had re-fired yet.
    return torch.where(
        scorer.pair_landed, shape, torch.zeros_like(shape)
    )


def contact_keep_reward(
    env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Per hand, per second, for staying on the opponent at all.

    The winner is in contact 105.1 s of a 60 s round -- 88% of the time, both
    hands, against 3.4% for the fighter it beat. This is the cheapest term in
    the table and the one the replay says matters most by duration alone: a
    glove that leaves the plate cannot score no matter how well it is aimed.

    The gate is 0.05 N*s (2.5 N of mean force), deliberately far below the
    referee's 5 N*s, so it pays *presence* rather than force and does not
    double-count ``press``.
    """
    scorer = _scorer(env, asset_cfg.name)
    return scorer.contact.sum(-1).to(scorer.points.dtype)


def gap_hold_reward(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    target_m: float = 0.549,
    tol_m: float = 0.09,
) -> torch.Tensor:
    """Pay for fighting at the winner's distance *while touching*.

    The replay's root gap is 0.549 m median and 93% of the round is fought
    between 0.4 and 0.6 m. The old ``range`` term paid for closing distance and
    kept paying after the distance was reached, which is a salary for standing
    still; this one pays only on contact steps, so a fighter that backs off to
    a comfortable arm's length collects nothing for it.

    ±9 cm is one glove width either side of the median: at 0.549 m a folded arm
    (0.575-0.66 m of reach) can press into the plate, and at 0.64 m it cannot
    fold without losing the target.
    """
    ego, other, _, trunk, opp_trunk = _fist_and_trunk(env, asset_cfg.name)
    gap = (
        ego.data.body_pos_w[:, trunk, :2]
        - other.data.body_pos_w[:, opp_trunk, :2]
    ).norm(dim=-1)
    shape = (1.0 - (gap - target_m).abs() / max(tol_m, 1e-6)).clamp(0.0, 1.0)
    touching = _scorer(env, asset_cfg.name).any_contact.to(shape.dtype)
    return shape * touching


def strike_speed_reward(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    target_mps: float = 0.77,
    sigma_mps: float = 0.35,
) -> torch.Tensor:
    """Pay for the *pushing* speed of a glove that is already touching.

    The number that surprised the replay: the winner's glove moves at 0.77 m/s,
    not at the 3.54 m/s of the fighter it beat. A 0.77 m/s glove with 600 N on
    it is leaning and re-firing; 3.54 m/s is a flying cross that lands one point
    and needs a second to come back. The old table's ``punch_mps`` ceiling
    reward pointed the wrong way -- at a fast single shot.

    Speed is only half of "push, do not swing", so the term is split in two:
    **how fast**, and **which way**. ``share`` is cos^2 between the glove's
    motion relative to the trunk and the trunk-to-opponent axis, clamped at 0,
    i.e. the fraction of that motion that travels into the other fighter. A
    glove dragging sideways across the plate at exactly 0.77 m/s now reads 0
    here, and a 0.35 m/s glove driving straight in reads 0.24 -- the direction
    is a separate dimension, and multiplying it in costs no new price.

    Relative to the ego trunk, so walking forward is not a punch. Measured on
    contact steps only; a glove in the air is priced by nothing here.
    """
    ego, other, fists, trunk, opp_trunk = _fist_and_trunk(env, asset_cfg.name)
    fist_v = ego.data.body_vel_w[:, fists, :3]
    trunk_v = ego.data.body_vel_w[:, trunk, :3].unsqueeze(-2)
    rel_v = fist_v - trunk_v
    speed = rel_v.norm(dim=-1)
    error = (speed - target_mps) / max(sigma_mps, 1e-6)
    shape = torch.exp(-error * error)

    axis = (
        other.data.body_pos_w[:, opp_trunk, :2]
        - ego.data.body_pos_w[:, trunk, :2]
    )
    axis = axis / axis.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    along = (rel_v[:, :, :2] * axis.unsqueeze(-2)).sum(-1)
    share = (along / speed.clamp_min(1e-6)).clamp_min(0.0).pow(2)
    return (
        shape * share * _scorer(env, asset_cfg.name).contact
    ).sum(-1)


def two_hands_reward(
    env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Pay on a hit for having two scoring channels, not one.

    The referee keeps a separate 200 ms cooldown per hand, so the second glove
    is a whole second channel, and the winner used it: 269 left against 260
    right, versus 73 / 119 for the fighter it beat. A one-handed fighter still
    earns its hits; it just does not earn this.
    """
    scorer = _scorer(env, asset_cfg.name)
    paid = scorer.any_scored.to(scorer.points.dtype)
    return scorer.balance() * paid


def fall_penalty(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    safe_m: float = 0.45,
) -> torch.Tensor:
    """Quadratic ramp from the 0.30 m fall line up to a safe height.

    The only penalty in the table that is a continuous function of the body,
    and it exists because the referee's KO needs three continuous seconds below
    0.30 m -- with a 24-step credit horizon that event is unreachable from the
    policy's own gradient. A ramp that starts where danger starts (0.45 m, the
    lowest scoring body in a normal stance is 0.505 m) gives the warning
    without taxing the crouch the winner actually holds (pelvis 0.657 m).

    Squared rather than linear: at 0.40 m it charges a quarter of full, so a
    fighter that dips for a moment is not billed like one that is going down,
    while the last 5 cm before the line is four times steeper than a ramp.
    """
    ego = env.scene[asset_cfg.name]
    floor = env.physics.floor_height
    ids = [ego.body_names.index(n) for n in FALL_BODY_NAMES]
    height = (ego.data.body_pos_w[:, ids, 2] - floor).amin(-1)
    span = max(safe_m - FALL_HEIGHT_M, 1e-6)
    return ((safe_m - height).clamp_min(0.0) / span).pow(2)


def upright_reward(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    zero_m: float = 0.45,
    full_m: float = 0.66,
) -> torch.Tensor:
    """The mirror of ``fall_penalty``: pay for the height it charges for.

    1.0 at the winner's own pelvis height (0.657 m), 0 at 0.45 m where the fall
    ramp starts.  Same body set, same floor, so the two terms cannot disagree
    about where the body is -- one prices being below the line, the other pays
    for being above it.

    This is the one positive term that is *not* gated on contact, and the
    exception is deliberate.  A penalty is a floor, not a posture: it can only
    say "not here", and where it says nothing (0.45 m and up) the body has no
    reason to hold itself up at all.  Without this term the run of 2026-12-03
    sank from 0.735 m to 0.558 m in nine updates with nothing pushing back,
    while the table's contact income was 0.001 per step -- four orders of
    magnitude below the fall ramp's variance, so no advantage could ever see
    it.

    The size is the argument against farming it: 0.02 per step at weight 1.0
    is 60 per round, against the 500 a 755 round collects.  It is a living
    only for a fighter that has given up fighting, and ``contact_keep`` alone
    (0.04 per step with both hands) already pays twice as much for touching.
    """
    ego = env.scene[asset_cfg.name]
    floor = env.physics.floor_height
    ids = [ego.body_names.index(n) for n in FALL_BODY_NAMES]
    height = (ego.data.body_pos_w[:, ids, 2] - floor).amin(-1)
    span = max(full_m - zero_m, 1e-6)
    return ((height - zero_m) / span).clamp(0.0, 1.0)


def ko_penalty(
    env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """One payment, on the step the KO is confirmed -- not one per step.

    ``fall_penalty`` is the warning; this is the bill.  They have to be priced
    apart because a per-step charge and a terminal charge are different
    signals.  Charging the whole thing per step put a 5000:1 dynamic range
    inside a single episode (measured: -5.23 per step against +0.0009 of
    contact income), and once the ratio reaches that, the critic fits the
    penalty and nothing else: value loss went 0.62 -> 397 while the policy
    walked from 0.69 m to 1.23 m of gap, i.e. it stopped learning the task and
    drifted back to its prior.

    ``confirmed_fall`` already terminates the episode on this step, so this
    fires exactly once per knockout and the critic can represent it as a
    terminal value instead of chasing it through every rollout step.
    """
    role = AGENTS.index(asset_cfg.name)
    return env.confirmed_fall[:, role].to(
        env.scene[asset_cfg.name].data.root_pos_w.dtype
    )
