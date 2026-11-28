# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# SPDX-License-Identifier: BSD-3-Clause
"""RoboStriker paired PPO/GAE/AMP recipe for joint C policies."""

import math
from contextlib import nullcontext

import torch
from torch import nn

from holoboxing.training.rsl_rl.modules.exploration import (
    GenericExplorationHistory,
)
from holoboxing.training.rsl_rl.storage.rollout_storage import (
    RolloutStorage,
)
from holoboxing.training.tasks.combat.config.sandbag import (
    AGENTS,
    CRITIC_DIM,
    ROLES,
)


def require_finite(value, context):
    checks = {}

    def describe(item, path="value"):
        if torch.is_tensor(item):
            invalid = ~torch.isfinite(item)
            if bool(invalid.any()):
                indices = invalid.nonzero()[:8].tolist()
                return [
                    f"{path}: shape={tuple(item.shape)}, "
                    f"invalid={int(invalid.sum())}, first_indices={indices}"
                ]
        elif isinstance(item, dict):
            return [
                detail
                for key, child in item.items()
                for detail in describe(child, f"{path}[{key!r}]")
            ]
        elif isinstance(item, (list, tuple)):
            return [
                detail
                for index, child in enumerate(item)
                for detail in describe(child, f"{path}[{index}]")
            ]
        elif isinstance(item, float) and not math.isfinite(item):
            return [f"{path}: {item!r}"]
        return []

    def collect(item):
        if torch.is_tensor(item):
            checks.setdefault(item.device, []).append(
                torch.isfinite(item).all()
            )
        elif isinstance(item, dict):
            for child in item.values():
                collect(child)
        elif isinstance(item, (list, tuple)):
            for child in item:
                collect(child)
        elif isinstance(item, float) and not math.isfinite(item):
            raise FloatingPointError(
                f"Nonfinite {context}: {'; '.join(describe(value)[:8])}"
            )

    collect(value)
    # Keep every check at the same update boundary, with one host wait per device.
    for flags in checks.values():
        valid = flags[0] if len(flags) == 1 else torch.stack(flags).all()
        if not bool(valid):
            raise FloatingPointError(
                f"Nonfinite {context}: {'; '.join(describe(value)[:8])}"
            )


def gaussian_kl(old_mean, old_std, mean, std):
    # No +1e-5 inside log: unchanged policies must have zero KL.
    return (
        torch.log(std / old_std)
        + (old_std.square() + (old_mean - mean).square())
        / (2.0 * std.square())
        - 0.5
    ).sum(-1)


def factors(law):
    return law.kl_factors() if hasattr(law, "kl_factors") else law


class PPO:
    def __init__(self, policy, amp, config, device, *, active_roles=ROLES):
        self.policy, self.amp, self.config = policy, amp, config
        self.active_roles = tuple(active_roles)
        if self.active_roles not in (ROLES, ("ego",)):
            raise ValueError("Expected paired learning or one ego learner")
        self.device = device
        self.optimizers = {
            role: torch.optim.Adam(
                policy.role_parameters(role), lr=config.learning_rate
            )
            for role in ROLES
        }
        self.learning_rates = dict.fromkeys(ROLES, config.learning_rate)
        self.histories = {
            role: GenericExplorationHistory(
                config.num_envs, device, config.actor_dim, policy.action_dim
            )
            for role in ROLES
        }
        shape = [policy.actor_storage_dim]
        self.storage = RolloutStorage(
            config.num_envs,
            config.num_steps_per_env,
            shape,
            [CRITIC_DIM],
            [policy.action_dim],
            device=device,
            active_roles=self.active_roles,
        )
        self.transition = RolloutStorage.Transition()
        self.last_parity = {}
        self.optimizer_steps = dict.fromkeys(ROLES, 0)
        # Subset of ``optimizer_steps`` in which the actor half of the role
        # received no gradient at all, i.e. the critic-only warm-up. Adam only
        # advances ``step`` for parameters that carry a gradient, so after a
        # warm-up the actor's moments sit exactly this many steps behind the
        # learner's progress -- forever, since ending the warm-up does not give
        # back the missed steps. The count is what lets a checkpoint state that
        # instead of having the strict Adam check fail every later save.
        self.frozen_steps = dict.fromkeys(ROLES, 0)
        # Not a config field on purpose: this is a schedule for the first few
        # updates of a run, not a property of the checkpoint, and putting it in
        # ``TrainConfig`` would make every earlier checkpoint unresumable.
        # While true the actor loss, the clipping term and the entropy bonus
        # are all dropped, so only the critic is fitted -- see ``_role_loss``.
        self.actor_frozen = False
        # Warm-up raises the optimiser step and the gradient ceiling, because
        # otherwise the critic cannot reach the new fixed point in the window.
        # Adam moves ~lr per coordinate per step regardless of how wrong the
        # residual is, so fitting a value of 50 from a value of 3 at 1.5e-4
        # takes tens of thousands of steps -- more than the whole previous
        # run. The step is restored bit-for-bit when the warm-up ends; it is
        # never persisted, so a checkpoint cannot inherit it.
        self._warmup_learning_rates = None
        self.grad_norm = None

    def set_warmup(self, frozen, *, lr_scale=20.0, grad_norm=1.0e4):
        """Start or end critic-only fitting. Idempotent, safe to call per update.

        Only the critic receives gradient while this is on (the actor loss is
        not in the objective at all), so raising the whole role optimiser's
        step cannot leak into the actor: there is nothing for it to step.
        """
        if frozen == self.actor_frozen:
            return
        self.actor_frozen = frozen
        if frozen:
            self._warmup_learning_rates = dict(self.learning_rates)
            # The multiplier is capped by the configured budget rather than
            # only by ``lr_scale``. A run resumed from a checkpoint whose rate
            # the KL controller had already walked up (6.6e-4 against a frozen
            # opponent, 1.8e-2 after 20x) would train above the ceiling the
            # config declares, and nothing downstream would report it: the
            # archived rate is the *unmultiplied* one, so the only place the
            # overshoot exists is the live parameter groups.
            ceiling = self.config.max_learning_rate
            for role in ROLES:
                self._set_rate(
                    role,
                    min(self._warmup_learning_rates[role] * lr_scale, ceiling),
                )
            self.grad_norm = grad_norm
        else:
            for role in ROLES:
                self._set_rate(role, self._warmup_learning_rates[role])
            self._warmup_learning_rates = None
            self.grad_norm = None

    def reset_learning_rate(self, rate):
        """Move the schedule onto an explicit rate, for every role.

        The KL controller is proportional, ``lr *= sqrt(desired/kl)``, which is
        correct against a moving opponent and degenerate against a frozen one:
        once the policy has converged to the best response, the gradient is
        small, one update moves the policy a short distance, KL reads far
        below target, and the controller raises the step. Nothing pushes back,
        because the quantity it regulates is genuinely small. Measured over
        100 updates against a frozen opponent the rate walked 1.5e-4 -> 6.6e-4
        and the next single update took it to 9.2e-4 (6.2x where the same
        weights had trained stably) while KL stayed at 0.003; the critic's loss
        went 7.6 -> 16.7 over that run with ``max_abs_log_ratio`` peaking at
        19.8 instead of 6.8.

        The rate is therefore an artefact of the previous opponent schedule,
        not a property of the weights, and unfreezing is exactly the moment it
        is stale. The target is passed in rather than read from the config:
        ``config.learning_rate`` is 1e-5, only the *initial* value, and the
        1.5e-4 this problem actually settles on is the controller's own fixed
        point -- resetting to the config would cut the step 15x, the opposite
        of the correction.
        """
        cfg = self.config
        if not cfg.min_learning_rate <= rate <= cfg.max_learning_rate:
            raise ValueError(
                f"Reset learning rate {rate} outside "
                f"[{cfg.min_learning_rate}, {cfg.max_learning_rate}]"
            )
        for role in ROLES:
            self._set_rate(role, rate)

    def _set_rate(self, role, lr):
        self.learning_rates[role] = lr
        for group in self.optimizers[role].param_groups:
            group["lr"] = lr

    def scheduled_learning_rates(self):
        """The rate the schedule is at, i.e. what a checkpoint must describe.

        While the critic-only warm-up runs, ``learning_rates`` -- and with it
        every parameter group -- holds the multiplied step. Archiving that
        number is not cosmetic: the next process restores it *as* the
        schedule, so the multiplier is applied on top of it (20x becomes
        400x), and a run resumed after the window trains at 20x with nothing
        in the log saying so. The multiplier is re-derived from
        ``--critic-warmup`` on resume, so the checkpoint gets the rate the
        warm-up was built on.
        """
        return dict(self._warmup_learning_rates or self.learning_rates)

    def begin_rollout(self):
        if self.storage.step:
            raise RuntimeError("Previous rollout has not been updated")
        for history in self.histories.values():
            history.begin_rollout()

    def reset_exploration(self, done=None):
        for history in self.histories.values():
            history.reset(done)

    @torch.no_grad()
    def act(self, observations, *, opponent_actions=None):
        actions = {} if opponent_actions is None else dict(opponent_actions)
        for role, agent in zip(ROLES, AGENTS, strict=True):
            if role not in self.active_roles:
                if agent not in actions:
                    raise ValueError(
                        "Inactive role requires an external action"
                    )
                continue
            if agent in actions:
                raise ValueError("Cannot override an active learner action")
            actor, critic = observations[agent]
            packed = (
                self.histories[role].pack(actor)
                if self.config.exploration_rho
                else actor
            )
            law = self.policy.distribution(role, packed)
            action = law.sample()
            logp = law.log_prob(action).sum(-1)
            distribution_factors = factors(law)
            base = self.policy.base_distributions[role]
            self.histories[role].record(actor, action, base.mean, base.stddev)
            values = {
                "actions": action,
                "values": self.policy.value(role, critic),
                "actions_log_prob": logp,
                "action_mean": distribution_factors.mean,
                "action_sigma": distribution_factors.stddev,
                "observations": packed,
                "privileged_observations": critic,
            }
            require_finite(values, f"{role} rollout")
            for name, value in values.items():
                setattr(self.transition, f"{name}_{role}", value.detach())
            actions[agent] = (
                self.policy.execute(role, action)
                if hasattr(self.policy, "execute")
                else action
            )
        return actions

    @torch.no_grad()
    def process_env_step(self, rewards, done, infos):
        require_finite({"rewards": rewards, "infos": infos}, "transition")
        if done.dtype != torch.bool or done.shape != (self.config.num_envs,):
            raise ValueError("Expected paired boolean done mask")
        invalid = infos.get("invalid_envs", torch.zeros_like(done))
        if invalid.dtype != torch.bool or invalid.shape != done.shape:
            raise ValueError("Expected paired boolean invalid mask")
        if bool((invalid & ~done).any()):
            raise ValueError("Invalid worlds must be reset before storage")
        self.transition.valid = ~invalid
        for role, agent in zip(ROLES, AGENTS, strict=True):
            if role not in self.active_roles:
                continue
            setattr(self.transition, f"rewards_{role}", rewards[agent])
            setattr(self.transition, f"dones_{role}", done)
            setattr(
                self.transition, f"amp_obs_{role}", infos[f"amp_obs_{role}"]
            )
        self.storage.add_transitions(self.transition)
        self.transition.clear()
        self.reset_exploration(done)

    @torch.no_grad()
    def compute_returns(self, observations):
        if self.storage.step != self.config.num_steps_per_env:
            raise ValueError("Cannot update a partial rollout")
        for role, agent in zip(ROLES, AGENTS, strict=True):
            if role not in self.active_roles:
                continue
            value = self.policy.value(role, observations[agent][1])
            self.storage.compute_returns(
                role, value, self.config.gamma, self.config.lam
            )

    @torch.no_grad()
    def check_collection_probabilities(self):
        """Fail before either optimizer runs; never rewrite saved probabilities."""
        self.last_parity = {}
        valid_indices = (
            self.storage.valid.flatten().nonzero().flatten()
            if self.storage.has_invalid
            else None
        )
        for role in self.active_roles:
            obs = getattr(self.storage, f"observations_{role}").flatten(0, 1)
            actions = getattr(self.storage, f"actions_{role}").flatten(0, 1)
            old_logp = getattr(
                self.storage, f"actions_log_prob_{role}"
            ).flatten()
            old_mean = getattr(self.storage, f"mu_{role}").flatten(0, 1)
            old_std = getattr(self.storage, f"sigma_{role}").flatten(0, 1)
            count = len(obs) if valid_indices is None else len(valid_indices)
            if not count:
                raise FloatingPointError("No valid transitions for PPO")
            maximum, kl_sum = 0.0, 0.0
            for start in range(0, count, self.config.actor_forward_rows):
                sl = slice(start, start + self.config.actor_forward_rows)
                if valid_indices is not None:
                    sl = valid_indices[sl]
                law = self.policy.distribution(role, obs[sl])
                logp = law.log_prob(actions[sl]).sum(-1)
                factor = factors(law)
                delta = logp - old_logp[sl]
                kl = gaussian_kl(
                    old_mean[sl], old_std[sl], factor.mean, factor.stddev
                )
                require_finite((delta, kl), "pre-update likelihood")
                maximum = max(maximum, delta.abs().max().item())
                kl_sum += kl.double().sum().item()
            self.last_parity[role] = {
                "max_abs_log_ratio": maximum,
                "mean_kl": kl_sum / count,
                "rows": count,
            }
        if any(
            record["max_abs_log_ratio"] > 0.1 or abs(record["mean_kl"]) > 0.001
            for record in self.last_parity.values()
        ):
            raise FloatingPointError(
                f"Pre-update probability mismatch: {self.last_parity}"
            )

    def adapt_learning_rate(self, role, kl):
        """One step of the KL controller, once per update.

        It used to live inside ``_role_loss``, i.e. it ran once per minibatch
        -- 5 epochs x 4 minibatches = 20 times per update -- and each run read
        the KL accumulated *so far in that update* against the pre-update
        policy. That reading is monotone in the number of optimizer steps
        already taken, so the same update demanded a smaller lr for its last
        minibatch than for its first, and the opposite of what the next update
        needed. The result was a two-cycle sawtooth: over updates 704-856 the
        lr visited 1.3e-6 .. 1.7e-4 (a 130x range) with a median step of 0.80
        relative, while ``max_abs_log_ratio`` climbed from 3.2 to 4.2 (a 66x
        importance ratio) and ``value`` swung by 2x.

        Read once per update, ``kl`` is the mean KL of the whole pass, which
        is the quantity the controller is meant to regulate: the distance one
        update moves the policy.

        The rule is proportional, ``lr *= sqrt(desired_kl / kl)``, and not the
        usual 1.5x ladder with a deadband, for a measured reason: over updates
        704-856 the mean KL sat between 0.0052 and 0.0171, i.e. *inside* the
        ladder's deadband [0.005, 0.02] on 100% of iterations. A deadband
        controller would therefore have frozen the lr at whatever the
        checkpoint happened to resume with, which is not control, it is a
        constant. The proportional form instead tracks the target: at KL 0.012
        it takes 9% off the step every update until KL lands on 0.01, and it
        keeps doing so when the curvature changes. The per-update change is
        clamped to [0.5, 2] and the step size to [min, max] so a single noisy
        estimate cannot move the lr by an order of magnitude.
        """
        cfg = self.config
        if not kl > 0:
            return
        lr = self.learning_rates[role]
        factor = (cfg.desired_kl / kl) ** 0.5
        factor = min(max(factor, 0.5), 2.0)
        lr = min(
            max(lr * factor, cfg.min_learning_rate), cfg.max_learning_rate
        )
        if lr == self.learning_rates[role]:
            return
        self._set_rate(role, lr)

    def _role_loss(self, role, batch):
        (
            obs,
            critic,
            action,
            old_value,
            advantage,
            returns,
            old_logp,
            old_mu,
            old_std,
        ) = batch
        require_finite(batch, f"{role} PPO batch")
        law = self.policy.distribution(role, obs)
        logp = law.log_prob(action).sum(-1)
        factor = factors(law)
        value = self.policy.value(role, critic)
        # Summed over 32 action dims, so the bonus is 32x the per-dim value and
        # is compared against a *mean* surrogate. At iteration 1203 the logged
        # entropy was -25.1 nats (sigma 0.11 rad per joint) and
        # coef*|entropy| = 0.038 against |surrogate| = 0.009: the term, not the
        # advantage, was setting sigma. sigma had then risen 0.065 -> 0.110
        # over 660 updates with R^2 0.99 while points per round stayed flat at
        # 5.1 +/- 1.7 (R^2 0.05) and the action-rate tax grew 8% (R^2 0.76) --
        # a policy getting more agitated, not better at boxing. 0.0004 puts the
        # bonus at ~1.1x the surrogate so the advantage has a vote; it is a
        # brake on the drift, not a reversal (sigma only stops rising).
        entropy = law.entropy().sum(-1).mean()
        cfg = self.config
        with torch.no_grad():
            kl = gaussian_kl(
                old_mu, old_std, factor.mean, factor.stddev
            ).mean()
            require_finite(kl, f"{role} adaptive KL")
        log_ratio = logp - old_logp.squeeze(-1)
        ratio = torch.exp(log_ratio)
        require_finite(ratio, f"{role} probability ratio")
        zero_ratios = int((ratio == 0).sum().item())
        if zero_ratios:
            raise FloatingPointError(
                f"{role} probability ratio underflow: {zero_ratios}/{ratio.numel()}, "
                f"KL={kl.item()}, min_log_ratio={log_ratio.min().item()}"
            )
        surrogate = -advantage.squeeze(-1) * ratio
        clipped = -advantage.squeeze(-1) * ratio.clamp(
            1 - cfg.clip_param, 1 + cfg.clip_param
        )
        surrogate_loss = torch.maximum(surrogate, clipped).mean()
        clipped_value = old_value + (value - old_value).clamp(
            -cfg.clip_param, cfg.clip_param
        )
        value_loss = torch.maximum(
            (value - returns).square(), (clipped_value - returns).square()
        ).mean()
        loss = (
            surrogate_loss
            + cfg.value_loss_coef * value_loss
            - cfg.entropy_coef * entropy
        )
        if self.actor_frozen:
            # Why freeze rather than just raise the critic's lr: an advantage
            # computed from an unfit critic is *biased*, not merely noisy, and
            # a large gamma is exactly the change that makes it unfit -- the
            # value fixed point scales with min(1/(1-gamma), 3000), so it moves
            # from ~3.4 to ~60-80 when gamma goes 0.995 -> 0.9999. While this
            # is on, only the critic is fitted, which is also why the entropy
            # term goes too: it is the other term that carries gradient into
            # the actor's own parameters, and without this it would keep
            # walking sigma while the actor is pinned.
            loss = cfg.value_loss_coef * value_loss
        require_finite((ratio, loss), f"{role} PPO loss")
        return loss, {
            "surrogate": surrogate_loss.item(),
            "value": value_loss.item(),
            "entropy": entropy.item(),
            "kl": kl.item(),
            "max_minibatch_kl": kl.item(),
            "clip_fraction": ((ratio - 1).abs() > cfg.clip_param)
            .float()
            .mean()
            .item(),
            "zero_ratio_count": zero_ratios,
            "max_abs_log_ratio": log_ratio.detach().abs().max().item(),
        }

    def update(self):
        self.check_collection_probabilities()
        metrics = {}
        cfg = self.config
        for batch in self.storage.mini_batch_generator(
            cfg.num_mini_batches, cfg.num_learning_epochs
        ):
            # Filtered minibatches no longer fit the fixed CUDA graph shape.
            with (
                nullcontext()
                if self.storage.has_invalid
                else self.policy.actor_graph_batch()
            ):
                losses = []
                for role, role_batch in zip(
                    self.active_roles, batch, strict=True
                ):
                    loss, record = self._role_loss(role, role_batch)
                    losses.append(loss)
                    self.optimizers[role].zero_grad(set_to_none=True)
                    for name, value in record.items():
                        key = f"{role}/{name}"
                        if name.startswith("max_"):
                            metrics[key] = max(metrics.get(key, value), value)
                        else:
                            metrics[key] = metrics.get(key, 0.0) + value
                sum(losses).backward()
            # Validate BOTH gradients before either optimizer changes parameters.
            limit = (
                cfg.max_grad_norm
                if self.grad_norm is None
                else self.grad_norm
            )
            for role in self.active_roles:
                parameters = self.policy.role_parameters(role)
                require_finite(
                    [p.grad for p in parameters], f"{role} gradients"
                )
                nn.utils.clip_grad_norm_(
                    parameters, limit, error_if_nonfinite=True
                )
            for role in self.active_roles:
                self.optimizers[role].step()
                self.optimizer_steps[role] += 1
                if self.actor_frozen:
                    self.frozen_steps[role] += 1
                require_finite(
                    (
                        self.policy.role_parameters(role),
                        self.optimizers[role].state,
                    ),
                    f"{role} optimizer state",
                )
        count = cfg.num_mini_batches * cfg.num_learning_epochs
        metrics = {
            name: value
            if name.split("/")[-1].startswith("max_")
            or name.endswith("zero_ratio_count")
            else value / count
            for name, value in metrics.items()
        }
        if not self.actor_frozen:
            # The KL rule reads the actor's own movement, which is identically
            # zero while the warm-up has the actor out of the objective. That
            # is not "the step is too small", so the rule must not see it:
            # its tolerance is exact (``if not kl > 0: return``), and one
            # update of float noise above zero would double a rate that is
            # already 20x over schedule, every update, until it hits the
            # ceiling. The warm-up's rate is a fixed multiple for a fixed
            # window, not a schedule.
            for role in self.active_roles:
                self.adapt_learning_rate(role, metrics[f"{role}/kl"])
        metrics.update(
            self.amp.update(
                self.storage.valid_flattened("amp_obs_ego"),
                self.storage.valid_flattened("amp_obs_opponent")
                if "opponent" in self.active_roles
                else None,
                count,
            )
        )
        self.storage.clear()
        return metrics
