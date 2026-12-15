"""Huang et al. IV-A/B with a simulated global ball and a T1 toe-gap command."""

from isaaclab.utils.configclass import configclass

from shoumen.learning.grip_v2 import GRIP
from shoumen.learning.shot_reward import CATCH_V2
from shoumen.planner_modes import PAPER_REWARD, PRIVILEGED_BALL

from .planner_env import PlannerEnv, PlannerEnvCfg


@configclass
class PaperPlannerEnvCfg(PlannerEnvCfg):
    vision_mode: str = PRIVILEGED_BALL
    planner_reward: str = PAPER_REWARD
    calibration: str = ""
    paper_reward_per_control_scale: float = 1.0
    retention_bonus: float = 0.0
    goal_penalty: float = 0.0
    fall_penalty: float = 0.0


class PaperPlannerEnv(PlannerEnv):
    """30 Hz global XYZ, encoders, RPY and targets. Only the Planner acts at 10 Hz."""

    default_cfg_type = PaperPlannerEnvCfg

    def __init__(self, cfg=None, render_mode=None, **kwargs):
        cfg = (cfg or self.default_cfg_type()).copy()
        if (cfg.vision_mode != PRIVILEGED_BALL or cfg.planner_reward != PAPER_REWARD
                or cfg.allow_legacy_skills or cfg.calibration or getattr(cfg, "predictor_path", None)):
            raise ValueError("Paper Planner requires privileged-ball, paper and frozen Grip skills only")
        # The existing base constructor checks the frozen Grip interface under
        # catch_v2. Select its camera-free backend, then configure Eq. (4) below.
        cfg.vision_mode = "oracle"
        cfg.planner_reward = CATCH_V2
        super().__init__(cfg, render_mode, **kwargs)

    def _init_sim(self, render_mode=None, **kwargs):
        # The inherited non-catching branch uses planner_reward(...).total
        # at every control, with goal/fall terminations and one save per ball.
        self.catching = False
        self.cfg.vision_mode = PRIVILEGED_BALL
        self.cfg.planner_reward = PAPER_REWARD
        self.cfg.paper_reward_per_control_scale = 1.0
        self.cfg.retention_bonus = self.cfg.goal_penalty = self.cfg.fall_penalty = 0.0
        super()._init_sim(render_mode, **kwargs)

    def _run_control(self, acquire):
        # The RGB-D path only captures on every third control. Truth is available
        # at all three physical instants, including the first two within a decision.
        return super()._run_control(acquire=True)

    def _submit(self, action):
        eligible, commit = super()._submit(action)
        # Preserve the T1 preparation window independently of the reward profile.
        # Only the first non-stand action sets the curve, gap and start time.
        self.core._start.add_(commit.long() * GRIP.preparation_steps)
        return eligible, commit
