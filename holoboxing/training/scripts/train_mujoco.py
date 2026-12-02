"""Launch the existing PPO algorithm on competition XML physics."""

import json
from dataclasses import replace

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



def announce_build():
    """Print which copy of the reward code this process actually imported.

    Written after two runs whose ``reward/low_forward_guard`` was read as
    "the term does nothing" when the true cause was that the running process
    had loaded a version of the file from before the term was rewritten. The
    repository is opened from more than one place -- an IDE buffer, a WSL
    mount, a desktop copy -- and a stale import is indistinguishable from a
    dead gradient in every column of the metrics file. So the build says
    what it is: path, size and mtime of the three files that define the
    posture terms, and a marker that changes when the shape of the term
    changes. If the printed path is not the file that was just edited, stop
    before spending forty minutes on the run.
    """
    import os
    import time

    from holoboxing.training import standing_reference
    from holoboxing.training.envs import mujoco_env, mujoco_rewards
    from holoboxing.training.tasks.combat.mdp import rewards

    text = open(rewards.__file__, encoding="utf-8").read()
    # The marker has to change whenever the *shape* of the posture/press terms
    # changes, because that is the part a stale import silently reverts.
    if "press_reward" in text:
        marker = "ramp+push_off+press" if "push_off" in text else "press-kernel"
    else:
        marker = "ramp+push_off" if "push_off" in text else "kernel-only"
    # The posture bands became direction-dependent (forward 60 / backward 20 for
    # ``upright``, 0.30 / 0.16 for ``com_support``). That is a change of *shape*,
    # not of weight, so it belongs in the marker: a process that imported the
    # old symmetric bands computes a different number at the same price, and
    # that is exactly the failure the marker exists to catch.
    if "free_back_deg" in text:
        marker += "+asym-band"
    # ``landing_speed`` saturated at 2.5 m/s until run 60 showed that blue 755
    # arrives at 0.77 and would have been paid zero, while a 1.5 m/s poke was
    # paid 0.35 -- the term priced the losing style. 0.90 is the new
    # saturation point, and a stale import silently restores the old one while
    # every other column still looks healthy.
    if "fast: float = 0.90" in text:
        marker += "+land0.9"
    if "            \"low_forward_guard\",\n            4.0," in open(
        mujoco_rewards.__file__, encoding="utf-8"
    ).read():
        # The weight, not the shape: run 62 showed the shape had the gradient
        # and 0.8 simply did not have the reach (4.5/round against a 370/round
        # contact term), so the number that changed is in the table.
        marker += "+lf4"
    # Run 66 (u3910) put the pelvis on the winner's 0.664 with the ramp
    # satisfied (level 0.72, gap 0.12) and the load still at 0.077 -- 65 N per
    # hand, the same 65 N it pressed at five runs ago. The height half was
    # done; the force half had no price. 3.0 -> 8.0 is that price, and a stale
    # table would quietly restore 3.0 while every other column looked fine.
    if "            \"press\",\n            8.0," in open(
        mujoco_rewards.__file__, encoding="utf-8"
    ).read():
        marker += "+press8"
    # Run 67 (press 8.0) held the gloves at trunk height 81% of the time and
    # touched 27%. ``range`` moved to 0.61 with a 0.30 outer sigma, and the
    # arithmetic that followed: 30 updates took the gap from 0.754 to 0.730 and
    # contact from 0.266 to 0.306, i.e. +0.017 of contact per centimetre, which
    # extrapolates 0.45 to a gap of 0.644 -- the geometry blue 755 actually
    # fights at. The direction is right and the rate (-1.0 mm/update) is the
    # problem, so the aim point stays and the *price* goes up: floor 0.30 ->
    # 0.55, outer sigma 0.30 -> 0.20.
    if "target_distance=0.61," in open(
        mujoco_rewards.__file__, encoding="utf-8"
    ).read():
        marker += "+range61"
    if "outer_sigma=0.20," in open(mujoco_rewards.__file__, encoding="utf-8").read():
        marker += "+outer20"
    # The closing bench is a *reference* behaviour, not a reward, so no column
    # in the log would reveal a stale import: the run would simply fight at the
    # old distance and every metric would look like "the idea did not work".
    # The marker reads the class out of the module that ships it.
    if "impulse_floor=0.20," in open(
        mujoco_rewards.__file__, encoding="utf-8"
    ).read():
        marker += "+prs02"
    if "class ClosingReference" in open(
        standing_reference.__file__, encoding="utf-8"
    ).read():
        marker += "+close"
    # ``fist_fold`` is the only term that reads a joint angle, so a stale import
    # of the reward module would leave it computing nothing while the table
    # still prints a weight of 8.0 -- two seconds of silence, then "the elbow
    # idea did not work" with no way to tell that from a dead term.
    if "            \"fist_fold\",\n            8.0," in open(
        mujoco_rewards.__file__, encoding="utf-8"
    ).read():
        marker += "+fold8"
    print(f"[build] posture/press terms: {marker}")
    # The weights live in the table, not in the functions, so a stale table is
    # the failure this print is for: the reward would compute the new shape at
    # the old price and every column would look like "the term is dead".
    for module in (rewards, mujoco_rewards, mujoco_env):
        path = module.__file__
        stamp = time.strftime(
            "%m-%d %H:%M", time.localtime(os.path.getmtime(path))
        )
        print(f"[build]   {os.path.getsize(path):7d} B  {stamp}  {path}")


def train(args, config, *, time_budget=None):
    seed_everything(config.seed)
    announce_build()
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
    env = MujocoSandbagEnv(
        assets,
        paths,
        config.num_envs,
        args.device,
        args.output / ".runtime",
        config.seed,
        standing_reference=standing,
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
        opponent_close=float(getattr(args, "opponent_close", 0.0) or 0.0),
        opponent_close_speed=float(
            getattr(args, "opponent_close_speed", 0.6) or 0.6
        ),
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
                # null here with --opponent-close on the command line means the
                # flag never reached the environment.
                "opponent_close": (
                    None
                    if env.opponent_close is None
                    else env.opponent_close.target
                ),
                "opponent_close_speed": (
                    None
                    if env.opponent_close is None
                    else env.opponent_close.speed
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
                # The closing bench is part of the task, not of the training
                # schedule: a readout that lets the opponent stand at the
                # spawn measures a fight nobody will be offered.
                opponent_close=(
                    0.0
                    if env.opponent_close is None
                    else env.opponent_close.target
                ),
                opponent_close_speed=(
                    0.6
                    if env.opponent_close is None
                    else env.opponent_close.speed
                ),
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
