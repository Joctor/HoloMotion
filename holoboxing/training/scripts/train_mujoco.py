"""Launch the existing PPO algorithm on competition XML physics."""

import json
from dataclasses import replace
from pathlib import Path

from holoboxing.data.contract import CompetitionAssets
from holoboxing.training.envs.mujoco_env import MujocoSandbagEnv
from holoboxing.training.resources import (
    load_neutral_reference,
    resolve_resources,
)
from holoboxing.training.rsl_rl.modules.amp import load_amp_motions
from holoboxing.training.rsl_rl.runners.on_policy_runner import (
    OnPolicyRunner,
    load_opponent_anchor,
    seed_everything,
)
from holoboxing.training.scripts.common import prepare, write_json


def eval_device_for(args):
    """Where the greedy evaluator's second simulator lives.

    It must not share a GPU with the trainer unless there is only one. Two
    resident simulator worlds double the persistent buffers, and mujoco_warp
    allocates its per-step collision scratch on the *active* device -- the
    ``epa_pr`` table sized by ``naccdmax`` is 1.1 GB at 2048 worlds -- so the
    trainer used to die with an out-of-memory that looked like its own
    footprint. A second GPU is preferred automatically; when there is only
    one, the evaluator shares it and ``eval_env.json`` records that, so a
    failure there is explainable instead of mysterious.
    """
    requested = str(getattr(args, "eval_device", "") or "")
    if requested:
        return requested
    import torch

    training = str(args.device)
    if not training.startswith("cuda"):
        return training
    if torch.cuda.device_count() < 2:
        return training
    index = torch.device(training).index or 0
    return "cuda:0" if index else "cuda:1"

def train(args, config, *, time_budget=None):
    seed_everything(config.seed)
    identity = prepare(args)
    assets = CompetitionAssets.load(args.assets)
    _, paths, _ = resolve_resources(args.assets, args.lower)
    reference = load_neutral_reference(
        paths["lower_onnx"], paths["arena_scene"]
    )
    policy, prior_records = None, None
    import torch

    from holoboxing.training.motion_prior import FORMAT as PRIOR_FORMAT
    from holoboxing.training.spherical_actor import (
        FORMAT as IMITATION_FORMAT,
        actor_from_prior,
        actor_from_state,
    )
    from holoboxing.training.spherical_rl import (
        FORMAT as LATENT_RL_FORMAT,
        SphericalActorCritic,
    )
    from holoboxing.training.supervised.training import load_supervised

    initialization = (
        args.resume
        or args.supervised_checkpoint
        or args.prior_checkpoint
        or args.policy_checkpoint
    )
    saved = torch.load(initialization, map_location="cpu", weights_only=False)
    if saved.get("format") in (
        PRIOR_FORMAT,
        IMITATION_FORMAT,
        LATENT_RL_FORMAT,
    ):
        if not args.config:
            config = replace(config, horizon_rho=0, init_noise_std=0.1)
        if saved["format"] == PRIOR_FORMAT:
            from holoboxing.training.supervised.data import Records

            prior_records = Records(args.amp_motions / "manifest.json")
            validation = Records(
                args.amp_motions / "manifest.json",
                split="validation",
                allow_empty=True,
            )
            actor = actor_from_prior(
                initialization, config, prior_records, validation
            )
        elif saved["format"] == IMITATION_FORMAT:
            actor, _, _ = load_supervised(initialization, config, reference)
        else:
            actor_state = {
                k.removeprefix("taskpolicy_ego."): v
                for k, v in saved["policy"].items()
                if k.startswith("taskpolicy_ego.")
            }
            actor = actor_from_state(actor_state, saved["policy_spec"], config)
        policy = SphericalActorCritic(actor, config)
        identity["frozen_representation"] = policy.policy_spec
    write_json(args.output / "config.json", config.to_dict())
    standing = None
    if args.training_mode == "standing":
        from holoboxing.training.standing_reference import (
            WorldStandingReference,
        )

        standing = WorldStandingReference(
            reference, config.num_envs, args.device
        )
    replay = None
    replay_path = getattr(args, "opponent_replay", None)
    if replay_path:
        from holoboxing.training.replay_table import load as load_replay
        from holoboxing.training.standing_reference import ReplayReference

        replay = ReplayReference(
            load_replay(replay_path),
            config.num_envs,
            args.device,
            role=1,
            speed=float(getattr(args, "opponent_replay_speed", 1.0) or 1.0),
            lift=float(getattr(args, "opponent_replay_lift", 0.0) or 0.0),
        )
    # The joint replay is a different table *and* a different class: it reads
    # the same file only if that file was baked with the joint array, and it
    # writes PD targets instead of reference rows. Built here rather than
    # inside the environment so a missing array fails before 2048 worlds are
    # spawned, which is where the five-link version used to fail too.
    joint_replay = None
    joint_path = getattr(args, "opponent_joint_replay", None)
    if joint_path:
        from holoboxing.training.replay_table import load as load_replay
        from holoboxing.training.standing_reference import JointReplay

        joint_replay = JointReplay(
            load_replay(joint_path),
            config.num_envs,
            args.device,
            speed=float(
                getattr(args, "opponent_joint_replay_speed", 1.0) or 1.0
            ),
        )
    env = MujocoSandbagEnv(
        assets,
        paths,
        config.num_envs,
        args.device,
        args.output / ".runtime",
        config.seed,
        standing_reference=standing,
        opponent_replay=replay,
        opponent_joint_replay=joint_replay,
        opponent_crouch=float(getattr(args, "opponent_crouch", 0.0) or 0.0),
        opponent_crouch_back=float(
            getattr(args, "opponent_crouch_back", 0.0) or 0.0
        ),
        opponent_crouch_mode=str(
            getattr(args, "opponent_crouch_mode", "offset") or "offset"
        ),
        opponent_crouch_base=float(
            getattr(args, "opponent_crouch_base", 0.71) or 0.71
        ),
        opponent_jab_period=float(
            getattr(args, "opponent_jab_period", 0.0) or 0.0
        ),
        opponent_jab_reach=float(
            getattr(args, "opponent_jab_reach", 0.26) or 0.26
        ),
        self_jab_period=float(getattr(args, "self_jab_period", 0.0) or 0.0),
        self_jab_reach=float(getattr(args, "self_jab_reach", 0.17) or 0.17),
        self_jab_extend=float(getattr(args, "self_jab_extend", 0.05) or 0.05),
        self_jab_hold=float(getattr(args, "self_jab_hold", 0.10) or 0.10),
        self_jab_retract=float(
            getattr(args, "self_jab_retract", 0.09) or 0.09
        ),
        self_jab_load=float(getattr(args, "self_jab_load", 0.06) or 0.0),
        spawn_gap=float(getattr(args, "spawn_gap", 0.0) or 0.0),
        gap_wall=float(getattr(args, "gap_wall", 0.0) or 0.0),
        gap_wall_start=getattr(args, "gap_wall_start", None),
        gap_wall_step=float(getattr(args, "gap_wall_step", 0.0) or 0.0),
        self_crouch=float(getattr(args, "self_crouch", 0.0) or 0.0),
        self_crouch_back=float(
            getattr(args, "self_crouch_back", 0.0) or 0.0
        ),
        self_crouch_base=float(
            getattr(args, "self_crouch_base", 0.71) or 0.71
        ),
        push_scale=float(getattr(args, "push_scale", 1.0)),
        push_ramp=int(getattr(args, "push_ramp", 0) or 0),
        push_floor=float(getattr(args, "push_floor", 0.5)),
        balance_exponent=float(getattr(args, "balance_exponent", 4.0) or 4.0),
        shaping_scale=float(getattr(args, "shape_scale", 1.0)),
        match_bonus=float(getattr(args, "match_bonus", 0.0)),
    )
    eval_crouch = getattr(args, "eval_crouch", None)
    eval_self_crouch = getattr(args, "eval_self_crouch", None)
    write_json(
        args.output / "opponent_crouch.json",
        {
            "training": env.opponent_crouch.depth,
            "mode": env.opponent_crouch.mode,
            "back": env.opponent_crouch.back,
            "base": env.opponent_crouch.base,
            # The height the clamp holds the opponent at, read from the floor.
            # Meaningless in offset mode (that mode has no ceiling, which is
            # exactly why it saturates) but recorded either way so a directory
            # always says which question the run asked.
            "ceiling_abs": env.opponent_crouch.base - env.opponent_crouch.depth,
            "eval": env.opponent_crouch.depth
            if eval_crouch is None
            else float(eval_crouch),
        },
    )
    # Separate file because the two depths answer different questions: the
    # opponent's is the threat being trained against, ours is the posture the
    # policy is being built inside. A run that changes one and not the other
    # is a different experiment, and the only place that survives is here --
    # unlike the opponent's, ours is enforced by a clamp on the ego's own
    # reference, so it is not recoverable from any metric afterwards.
    write_json(
        args.output / "self_crouch.json",
        {
            "training": env.self_crouch.depth,
            "mode": env.self_crouch.mode,
            "back": env.self_crouch.back,
            "base": env.self_crouch.base,
            "ceiling_abs": env.self_crouch.base - env.self_crouch.depth,
            "eval": env.self_crouch.depth
            if eval_self_crouch is None
            else float(eval_self_crouch),
        },
    )
    # In the log as well as the file: the posture is the one setting that
    # cannot be recovered from a metric afterwards, and a pasted log is what
    # a run gets diagnosed from.
    print(
        json.dumps(
            {
                "opponent_crouch": env.opponent_crouch.depth,
                # Offset vs clamp is the difference between "go this far below
                # where you are" (saturating, 70% then 56%) and "be no taller
                # than this" (honest). A delivered height read without this
                # number looks like a tracking failure in one mode and a
                # working posture in the other.
                "opponent_crouch_mode": env.opponent_crouch.mode,
                "opponent_crouch_back": env.opponent_crouch.back,
                "opponent_crouch_ceiling": round(
                    env.opponent_crouch.base - env.opponent_crouch.depth, 3
                ),
                "self_crouch": env.self_crouch.depth,
                "self_crouch_back": env.self_crouch.back,
                "self_crouch_mode": env.self_crouch.mode,
                # Half of the fall story: the shove recipe is fixed in code,
                # so this scalar is the only record of what the run actually
                # had to stand up against.
                "push_scale": env.push_scale,
                # Non-zero means the shove the run actually saw at the end is
                # `push_scale` but the one it learned on started at
                # `push_scale * push_floor`. A fall rate read against a ramped
                # run without this number is not comparable to a constant one.
                "push_ramp": env.push_ramp,
                "push_floor": env.push_floor,
                # The number to hold `ego/pelvis_h` against. If the readout
                # settles anywhere else, either the legs ran out of travel or
                # `--self-crouch-base` is not this checkpoint's stance.
                "self_crouch_ceiling": round(
                    env.self_crouch.base - env.self_crouch.depth, 3
                ),
                # Whether the target is a threat or a target. Not recoverable
                # from any metric afterwards: a jab that misses and a jab that
                # was never thrown both read as conceded_round 0.
                "opponent_jab_period": (
                    None if env.opponent_jab is None else env.opponent_jab.period
                ),
                "opponent_jab_reach": (
                    None if env.opponent_jab is None else env.opponent_jab.reach
                ),
                # The distance is the task, so it is logged beside the jab. A
                # null here with --spawn-gap on the command line means the flag
                # never reached the environment.
                "spawn_gap": env.spawn_gap or None,
                # Both ends of the schedule, because one number cannot say
                # whether "the wall did nothing" means it was never set, it was
                # set constant at the wrong place, or it was set to tighten and
                # spent itself before the run got going.
                "gap_wall": env.gap_wall_target or None,
                "gap_wall_start": env.gap_wall_start or None,
                "gap_wall_step": env.gap_wall_step or None,
                # Which recording the sandbag is playing, and how fast. The
                # table's identity cannot be recovered from a metric: a replay
                # at half speed looks exactly like a tracker that refused the
                # rows, and both look like "the sandbag still did nothing" if
                # only the score is read.
                "opponent_replay": (
                    None if replay is None else Path(replay_path).name
                ),
                "opponent_replay_frames": (
                    None if replay is None else replay.frames
                ),
                "opponent_replay_speed": (
                    None if replay is None else replay.speed
                ),
                "opponent_replay_lift": (
                    None if replay is None else replay.lift
                ),
                # Which body the sandbag is, not just which file: the joint
                # replay drives the legs directly, so its table must be one
                # baked with the 29-column array. Recording the mode here is
                # what makes "the pelvis did not sink" readable after the fact
                # -- in the joint mode it means the root never followed, in the
                # five-link mode it means the tracker refused.
                "opponent_joint_replay": (
                    None if joint_replay is None else Path(joint_path).name
                ),
                "opponent_joint_replay_frames": (
                    None if joint_replay is None else joint_replay.frames
                ),
                "opponent_joint_replay_speed": (
                    None if joint_replay is None else joint_replay.speed
                ),
            }
        ),
        flush=True,
    )
    # A second, smaller simulator for the greedy readout. It owns its physics
    # buffers, referees and episodes, so evaluating can never truncate or
    # perturb a training episode -- which is the whole reason it is not a pause
    # inside collect(). It is placed on another GPU when there is one, because
    # sharing a device with the trainer is what exhausts it (see
    # ``eval_device_for``). Built lazily and tolerated: if it does not fit in
    # GPU memory the run still trains, it just keeps the biased training
    # columns.
    eval_env = None
    if getattr(args, "eval_interval", 0) and args.training_mode == "selfplay":
        eval_device = eval_device_for(args)
        try:
            eval_env = MujocoSandbagEnv(
                assets,
                paths,
                args.eval_worlds,
                eval_device,
                args.output / ".runtime_eval",
                config.seed + 1,
                opponent_crouch=(
                    env.opponent_crouch.depth
                    if getattr(args, "eval_crouch", None) is None
                    else float(args.eval_crouch)
                ),
                # Only the depth may differ between trainer and readout; the
                # shape of the posture may not, or the two numbers are not
                # measuring the same opponent. Same rule as the ego's
                # sit-back below.
                opponent_crouch_back=env.opponent_crouch.back,
                opponent_crouch_mode=env.opponent_crouch.mode,
                opponent_crouch_base=env.opponent_crouch.base,
                # Default to the training posture: a readout that lets the
                # policy stand measures a fighter that will not exist in the
                # match it is being prepared for. Pass 0 explicitly to ask the
                # opposite question -- whether the crouch-built policy can
                # still box upright.
                self_crouch=(
                    env.self_crouch.depth
                    if getattr(args, "eval_self_crouch", None) is None
                    else float(args.eval_self_crouch)
                ),
                # The sit-back is part of the posture, not of the depth, so it
                # is never varied between trainer and readout.
                self_crouch_back=env.self_crouch.back,
                self_crouch_base=env.self_crouch.base,
                # The readout keeps the shove level by default, so exchange
                # stays on the same yardstick as every archived eval. Pass
                # --eval-push-scale 0 to ask the narrower question: does the
                # policy fall on its own, with nothing pushing it?
                push_scale=(
                    env.push_scale
                    if getattr(args, "eval_push_scale", None) is None
                    else float(args.eval_push_scale)
                ),
                # No ramp on the readout, ever: a yardstick that grows during
                # the run cannot be compared to the eval before it, and the
                # point of measuring at the full amplitude is to see what the
                # curriculum actually bought. ``push_ramp`` stays at its 0
                # default here on purpose.
                balance_exponent=float(
                    getattr(args, "balance_exponent", 4.0) or 4.0
                ),
                # Where the fight starts is part of the task, not of the
                # training schedule: a readout that lets the opponent stand at
                # the 2.0 m spawn measures a fight nobody will be offered.
                spawn_gap=env.spawn_gap,
                # The *final* wall, constant: a readout has to be measured
                # against one rule, or ``eval/*`` at update 20 is not
                # comparable with ``eval/*`` at update 40.
                gap_wall=env.gap_wall_target,
                # The eval readout ignores rewards, but ``terms`` is still
                # built every step, so it has to accept the same arguments.
                shaping_scale=float(getattr(args, "shape_scale", 1.0)),
                match_bonus=float(getattr(args, "match_bonus", 0.0)),
            )
            write_json(
                args.output / "eval_env.json",
                {
                    "available": True,
                    "device": str(eval_env.device),
                    "worlds": args.eval_worlds,
                    "training_device": str(env.device),
                    "shared_device": str(eval_env.device) == str(env.device),
                },
            )
            # One line, because "which GPU did the evaluator land on" is the
            # first question a memory failure asks and the log is the only
            # thing that survives the run.
            print(
                json.dumps(
                    {
                        "eval_device": str(eval_env.device),
                        "training_device": str(env.device),
                        "eval_worlds": args.eval_worlds,
                    }
                ),
                flush=True,
            )
        except Exception as error:  # noqa: BLE001
            write_json(
                args.output / "eval_env.json",
                {
                    "available": False,
                    "device": eval_device,
                    "reason": repr(error),
                },
            )
            eval_env = None
        finally:
            # Building the evaluator rebound Warp's global device; the trainer
            # has to own it again before collect() steps.
            env.select_warp()
    # The ruler. Without it every eval point fights whatever the pool happens
    # to hold, so ``eval/exchange`` mixes the learner's progress with the
    # pool's own: over v14 it ranged 0.75-1.97 across snapshots 13 to 113
    # updates old while points against any single opponent rose 13%. Loaded
    # before the runner so a mismatched file fails in the first second.
    anchor = None
    if getattr(args, "eval_anchor", None):
        anchor = load_opponent_anchor(args.eval_anchor)
        write_json(
            args.output / "eval_anchor.json",
            {
                "path": anchor["path"],
                "iteration": anchor["iteration"],
                "actor_tensors": len(anchor["actor"]),
                "normalizer_tensors": len(anchor["normalizer"]),
            },
        )
        print(
            json.dumps(
                {
                    "eval_anchor": anchor["path"],
                    "eval_anchor_iteration": anchor["iteration"],
                }
            ),
            flush=True,
        )
    frozen = None
    if getattr(args, "opponent_frozen", None):
        # One checkpoint per entry, sorted so the pool sees ascending labels.
        # Loading here rather than in the runner keeps every bad path a
        # first-second failure instead of a first-rollout one.
        frozen = [load_opponent_anchor(path) for path in args.opponent_frozen]
        frozen.sort(key=lambda item: item["iteration"])
        write_json(
            args.output / "opponent_frozen.json",
            [
                {"path": item["path"], "iteration": item["iteration"]}
                for item in frozen
            ],
        )
        print(
            json.dumps(
                {
                    "opponent_frozen": [
                        {
                            "path": item["path"],
                            "iteration": item["iteration"],
                        }
                        for item in frozen
                    ]
                }
            ),
            flush=True,
        )
    try:
        demo, motions = load_amp_motions(
            args.amp_motions,
            env.nominal,
            torch.zeros_like(env.nominal),
            device=args.device,
            resource_manifest_sha256=identity["resources"]["assets"],
        )
        identity["motions"] = motions
        write_json(
            args.output / "environment.json",
            {
                "physics": "mujoco-warp",
                "dt": 0.005,
                "control_dt": 0.02,
                "ordered_evaluation_physics": env.physics.ordered,
                "contact_parameters": "competition XML, no material randomization",
                "asset_identity": assets.identity(),
            },
        )
        runner = OnPolicyRunner(
            env,
            demo,
            reference,
            config,
            args.output,
            identity,
            policy=policy,
            training_mode=args.training_mode,
            opponent_pool_capacity=args.opponent_pool_capacity,
            opponent_refresh_updates=args.opponent_refresh_updates,
            opponent_frozen=frozen,
            eval_env=eval_env,
            eval_interval=getattr(args, "eval_interval", 0),
            eval_steps=getattr(args, "eval_steps", 480),
            std_max=float(getattr(args, "std_max", 0.0) or 0.0),
            std_fixed=float(getattr(args, "std_fixed", 0.0) or 0.0),
            critic_warmup=int(getattr(args, "critic_warmup", 0) or 0),
            critic_warmup_lr=float(
                getattr(args, "critic_warmup_lr", 20.0) or 20.0
            ),
            eval_anchor=anchor,
        )
        # One file that says what this run was optimising, because gamma, the
        # terminal bonus and the shaping scale are all outside ``config.json``
        # and none of them can be recovered from a metric afterwards. The
        # prices are read out of the table itself rather than copied, so this
        # cannot drift from ``mujoco_rewards.terms``; they are reported in
        # round units (weight x 0.02), i.e. what one event pays.
        from holoboxing.training.envs.mujoco_rewards import (
            SCORING_TERMS,
            terms as reward_terms,
        )
        from holoboxing.training.tasks.combat.config.sandbag import AGENTS

        objective = {
            "gamma": config.gamma,
            "gae_lambda": config.lam,
            "match_bonus": float(getattr(args, "match_bonus", 0.0)),
            "match_scale": 8.0,
            "shape_scale": float(getattr(args, "shape_scale", 1.0)),
            "critic_warmup": int(getattr(args, "critic_warmup", 0) or 0),
            "critic_warmup_lr": float(
                getattr(args, "critic_warmup_lr", 20.0) or 20.0
            ),
            "balance_exponent": float(
                getattr(args, "balance_exponent", 4.0) or 4.0
            ),
            "event_payoff": {
                name: round(weight * 0.02, 4)
                for name, weight, _, _ in reward_terms(
                    AGENTS[0],
                    0,
                    match_bonus=float(getattr(args, "match_bonus", 0.0)),
                )
                if name in SCORING_TERMS
            },
        }
        write_json(args.output / "objective.json", objective)
        print(json.dumps({"objective": objective}), flush=True)
        if args.resume:
            runner.resume(
                args.resume,
                allow_code_change=args.allow_resume_code_change,
                reset_pool=bool(getattr(args, "pool_reset", False)),
                allow_mode_change=bool(
                    getattr(args, "allow_mode_change", False)
                ),
            )
            write_json(args.output / "resume.json", runner.resume_source)
            if getattr(args, "reset_lr", None) is not None:
                before = dict(runner.algorithm.learning_rates)
                runner.algorithm.reset_learning_rate(float(args.reset_lr))
                print(
                    json.dumps(
                        {
                            "learning_rate_reset": {
                                "from": before,
                                "to": dict(runner.algorithm.learning_rates),
                            }
                        }
                    ),
                    flush=True,
                )
        elif args.supervised_checkpoint:
            runner.initialize_from_supervised(args.supervised_checkpoint)
        elif args.policy_checkpoint:
            runner.initialize_from_policy(args.policy_checkpoint)
        else:
            runner.initialize_from_prior(args.prior_checkpoint, prior_records)
        # Idempotent, and covers the paths above that do not go through
        # resume(): a pin must hold from the first rollout, not from the
        # second update.
        runner.pin_std()
        runner.policy.enable_actor_cuda_graphs()
        result = runner.learn(
            args.updates,
            save_interval=1024,
            extra_save_interval=5000,
            time_budget=time_budget,
        )
        write_json(
            args.output / "complete.json",
            {
                "updates_completed": runner.iteration,
                "training_result": result,
                "transitions_per_role": runner.transitions_per_role,
                "boxing_quality_verified": False,
            },
        )
    finally:
        if eval_env is not None:
            eval_env.close()
        env.close()
