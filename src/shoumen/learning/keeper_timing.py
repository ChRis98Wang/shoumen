"""One timing signal per Keeper commitment, using only policy-visible forecasts."""

from dataclasses import asdict, dataclass
from hashlib import sha256
from math import comb
from pathlib import Path

import torch

from shoumen.learning.front_pair import decode_midpoint_curves, midpoint_curve_tables
from shoumen.perception.ego_depth import EGO
from shoumen.perception.ego_fusion import FORECAST_STEPS
from shoumen.perception.relative_track import forecast_ready
from shoumen.ego_clock import PLANNER_HZ, PLANNER_PREPARATION_STEPS
from shoumen.timing import ACTION_STEPS, CONTROL_HZ, KEY_STEPS


@dataclass(frozen=True)
class TimingSettings:
    on_time_s: float = .5 / PLANNER_HZ
    sigma_s: float = .060
    saturation_s: float = .20
    transverse_scale_m: float = .30
    bonus: float = .20
    early_cost: float = .20
    late_cost: float = .08
    min_closing_mps: float = .50
    max_closing_mps: float = 12.


SETTINGS = TimingSettings()


def timing_identity():
    return dict(name="keeper-timing-v1", **asdict(SETTINGS),
                sha256=sha256(Path(__file__).read_bytes()).hexdigest())


class KeeperTiming:
    """Estimate key time minus ball arrival at the commanded front-midpoint X.

    The pre-commit pose is the nominal origin. The offset is not a measurement
    of where the feet ultimately landed. Negative errors mean an early key.
    """

    def __init__(self, device):
        # The predictor is time ordered (jump, sidestep, dive), unlike action IDs.
        self.horizons = torch.tensor(FORECAST_STEPS, device=device) / CONTROL_HZ
        self.slot = torch.tensor([0] + [FORECAST_STEPS.index(PLANNER_PREPARATION_STEPS + step)
                                        for step in KEY_STEPS[1:]], device=device)
        self.tables = midpoint_curve_tables(self.horizons)
        phases = [step / ACTION_STEPS for step in KEY_STEPS]
        self.weights = self.horizons.new_tensor(
            [[comb(4, i) * (1 - t)**(4 - i) * t**i for i in range(5)] for t in phases]
        )

    def _estimate(self, obs, actions):
        skill = actions[:, 0].long()
        _, points = decode_midpoint_curves(
            skill, actions[:, 1:13].reshape(-1, 4, 3), obs.new_zeros((len(obs), 2, 3)), tables=self.tables
        )
        target = (self.weights[skill, :, None] * points).sum(1)
        rows = obs[:, :186].unflatten(-1, (6, 31))[..., :4]
        old_age, age = rows[:, 2, :2].unbind(1)
        dt = old_age - age
        observed_speed = (rows[:, 0, 0] - rows[:, 1, 0]) / dt.clamp_min(.01)
        # All three GRU horizons already account for image age and preparation.
        # Use the whole 60 ms baseline rather than differentiating just 20 ms.
        xs = rows[:, 3:, 0]
        speed = (xs[:, 0] - xs[:, -1]) / (self.horizons[-1] - self.horizons[0])
        slot = self.slot[skill]
        forecast = rows[:, 3:, :3].gather(1, slot[:, None, None].expand(-1, 1, 3)).squeeze(1)
        error = (target[:, 0] - forecast[:, 0]) / speed.clamp_min(SETTINGS.min_closing_mps)
        # Permit rolling deceleration, but reject stale, receding, inconsistent
        # or already-passed estimates instead of turning misses into rewards.
        reliable = (
            (rows[..., 3] > .5).all(1) & rows.isfinite().all((1, 2))
            & (age >= 0) & (age <= EGO.max_age_s + 1e-6) & (dt > 0) & (dt <= .301)
            & (observed_speed > .2) & (observed_speed < SETTINGS.max_closing_mps)
            & (xs.diff(dim=1) < -.2 * self.horizons.diff()).all(1)
            & (speed >= SETTINGS.min_closing_mps) & (speed < SETTINGS.max_closing_mps)
            & (speed >= .25 * observed_speed) & (speed <= 1.75 * observed_speed)
            & (error < self.horizons[slot])
        )
        yz = (target[:, 1:] - forecast[:, 1:]) / SETTINGS.transverse_scale_m
        return reliable, error, yz.square().sum(1)

    @torch.no_grad()
    def shape_rollout(self, rollout, diagnostics):
        obs, actions, _, _, _, _, rewards, terminated, truncated, valid = rollout
        eligible = valid & forecast_ready(obs)
        commit = eligible & (actions[..., 0] != 0)
        # With fast shots the first two delivered images may already be too
        # late. Charge for delay only after a known wait in the same episode.
        # Do not guess across the first row of a rollout or an autoreset.
        waited = torch.zeros_like(valid)
        waited[1:] = (eligible & ~commit & ~terminated & ~truncated)[:-1]
        reliable, error, yz2 = self._estimate(obs[commit], actions[commit])
        # Misses across the goal cannot collect the full bonus by matching X.
        magnitude = error.abs()
        excess = (magnitude - SETTINGS.on_time_s) / (SETTINGS.saturation_s - SETTINGS.on_time_s)
        late_exempt = (error > SETTINGS.on_time_s + 1e-6) & ~waited[commit]
        cost = torch.where(error < 0, SETTINGS.early_cost, SETTINGS.late_cost)
        cost = cost.masked_fill(late_exempt, 0.)
        bonus = SETTINGS.bonus * (-.5 * ((error / SETTINGS.sigma_s).square() + yz2)).exp()
        delta = (bonus - cost * excess.clamp(0., 1.)).masked_fill(~reliable, 0.)
        rewards[commit] += delta

        diagnostics.setdefault("base_reward_mean", diagnostics["reward_mean"])
        diagnostics["reward_mean"] = float(rewards.masked_fill(~valid, 0.).sum() / valid.sum().clamp_min(1))
        signed = error.masked_fill(~reliable, 0.)
        threshold = SETTINGS.on_time_s + 1e-6
        scored = reliable.sum()
        denom = scored.clamp_min(1)
        count, early, late, exempt, bias, mae, mean = torch.stack((
            scored, (signed < -threshold).sum(), (signed > threshold).sum(),
            (late_exempt & reliable).sum(), signed.sum() * 1000 / denom, signed.abs().sum() * 1000 / denom, delta.sum() / denom,
        )).tolist()
        count, early, late = int(count), int(early), int(late)
        diagnostics["timing"] = dict(
            commits=len(error), scored=count, unscored=len(error) - count,
            early=early, on_time=count - early - late, late=late, late_exempt=int(exempt),
            key_minus_estimate_ms=bias if count else None, mean_abs_error_ms=mae if count else None,
            timing_reward=mean if count else None,
        )
