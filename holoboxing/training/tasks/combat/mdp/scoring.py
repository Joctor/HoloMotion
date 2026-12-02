"""The referee's clock, rebuilt so the rewards can read it.

Every number the 755 replay produced is an output of one object: a score is a
20 ms window whose normal impulse clears 5 N*s, and the hand that scored is
then blocked for 200 ms. 529 points over 105.1 s of contact is that rule, not
a statistical summary of it.

Nothing here is a reward. The table in ``mujoco_rewards`` prices these outputs;
this module only decides what happened, which is the part that has to match the
official rules exactly -- a scoring rule that is 20% generous teaches a fighter
to throw 20% more punches than the match pays for.

Why the interval is tracked at all: the two replays fight at a median 105 ms
between hits, i.e. each hand re-fires every ~210 ms against the 200 ms cooldown.
That is a 2.3 Hz piston, and it is the one signature no reward term could see
before -- ``press`` prices the force of a contact, not the rate at which the
same contact is renewed. ``interval`` is what makes the difference between a
glove parked on the plate and a glove that keeps hitting it.
"""

from __future__ import annotations

import torch

from holoboxing.evaluation.runtime.impulse_hit_rules import (
    COOLDOWN_SECONDS,
    THRESHOLD_NS,
)


class HitScorer:
    """Per-role scorer: impulse window, per-hand cooldown, cadence.

    Shapes are ``[worlds, 2]`` for anything per hand, ``[worlds]`` for anything
    per fighter. ``hands`` is ordered ``(left, right)``, the same order as
    ``PAIRED_HANDS`` in the physics layer.
    """

    # A hand that has not landed for this many steps is "cold". 999 steps is
    # 20 s, longer than any interval the cadence term cares about, so a reset
    # world reads as "no rhythm yet" rather than as a 0 s interval, which would
    # be the best possible score.
    COLD = 999

    def __init__(
        self,
        worlds: int,
        device,
        *,
        threshold_ns: float = THRESHOLD_NS,
        cooldown_seconds: float = COOLDOWN_SECONDS,
        contact_ns: float = 0.05,
    ):
        self.worlds = int(worlds)
        self.device = device
        self.threshold = float(threshold_ns)
        # Held in seconds and converted with the env's own dt, so the scorer
        # cannot disagree with the referee if the control rate ever changes.
        self.cooldown_seconds = float(cooldown_seconds)
        self.cooldown_steps = 1
        # 0.05 N*s in one window is 2.5 N of mean force -- far below anything
        # the referee counts, but well above the numerical noise of a resting
        # contact. Contact *duration* is the thing the replay says we lack, so
        # this gate has to be low enough to see a leaning glove.
        self.contact_ns = float(contact_ns)

        self.impulse = torch.zeros(worlds, 2, device=device)
        self.contact = torch.zeros(worlds, 2, dtype=torch.bool, device=device)
        self.cooldown = torch.zeros(worlds, 2, dtype=torch.long, device=device)
        self.scored = torch.zeros(worlds, 2, dtype=torch.bool, device=device)
        self.points = torch.zeros(worlds, device=device)
        self.hand_hits = torch.zeros(worlds, 2, device=device)
        self.since_hit = torch.full(
            (worlds, 2), self.COLD, dtype=torch.long, device=device
        )
        # Seconds between the last two hits of this hand. Held, not averaged:
        # the cadence term reads it only on the step a hit lands, so a stale
        # value is exactly what should be there between hits.
        self.interval = torch.full((worlds, 2), 0.0, device=device)
        self.first_hit = torch.ones(worlds, 2, dtype=torch.bool, device=device)
        # A score whose hand had already landed: the only step on which
        # ``interval`` means anything. A first hit reads 0 s and would be
        # scored as a perfect cadence by mistake.
        self.landed = torch.zeros(worlds, 2, dtype=torch.bool, device=device)

    # ------------------------------------------------------------------ state
    def reset(self, ids=None):
        if ids is None:
            ids = slice(None)
        self.impulse[ids] = 0.0
        self.contact[ids] = False
        self.cooldown[ids] = 0
        self.scored[ids] = False
        self.points[ids] = 0.0
        self.hand_hits[ids] = 0.0
        self.since_hit[ids] = self.COLD
        self.interval[ids] = 0.0
        self.first_hit[ids] = True
        self.landed[ids] = False

    def step(self, force, dt: float):
        """Advance one control step. ``force`` is ``[worlds, 2, 3]`` in newtons.

        The caller passes the paired wrist-to-trunk force of *this* role, so the
        sign convention is already resolved: a positive reading is this
        fighter's glove on the opponent.
        """
        impulse = force.norm(dim=-1) * dt
        self.impulse = impulse
        self.contact = impulse > self.contact_ns
        self.cooldown_steps = max(1, round(self.cooldown_seconds / dt))

        ready = self.cooldown <= 0
        scored = ready & (impulse >= self.threshold)
        self.scored = scored

        self.points += scored.sum(-1).to(self.points.dtype)
        self.hand_hits += scored.to(self.hand_hits.dtype)

        # Cadence is measured on the hand that just landed, so a fighter that
        # alternates hands gets a 105 ms reading rather than 210 ms.
        # ``since_hit`` still holds the value from *before* this step, so the
        # interval is ``since_hit + 1`` steps: two hits five steps apart read
        # 0.10 s, not 0.08 s.
        elapsed = (self.since_hit + 1).to(impulse.dtype) * dt
        landed = scored & ~self.first_hit
        self.landed = landed
        self.interval = torch.where(landed, elapsed, self.interval)
        self.since_hit = torch.where(
            scored,
            torch.zeros_like(self.since_hit),
            (self.since_hit + 1).clamp_max(self.COLD),
        )
        self.first_hit = self.first_hit & ~scored
        self.cooldown = torch.where(
            scored,
            torch.full_like(self.cooldown, self.cooldown_steps),
            (self.cooldown - 1).clamp_min(0),
        )
        return self

    # --------------------------------------------------------------- readouts
    @property
    def any_contact(self):
        return self.contact.any(-1)

    @property
    def any_scored(self):
        return self.scored.any(-1)

    def balance(self):
        """1.0 when the two hands have landed equally, 0 when one does it all.

        ``min / mean`` rather than ``min / max``: with 269 against 260 the
        ratio is 0.97 either way, but a fighter at 20 against 0 should read 0,
        and ``min / mean`` gives that while ``min / max`` divides by zero.
        """
        total = self.hand_hits.sum(-1)
        minor = self.hand_hits.min(-1).values
        mean = total / 2.0
        return torch.where(
            total > 0.0, minor / mean.clamp_min(1e-6), torch.zeros_like(total)
        )
