"""핑크랩 로터리 역진자의 강화학습 과제 (Isaac Lab, Direct 방식) + 실물과의 차이.

팔(base_to_arm)을 모터가 수평으로 돌리고, 팔 끝의 진자(arm_to_pendulum)는 모터 없이 자유롭게 돎.
정책은 팔의 각가속도만 정함. 매달린 진자를 흔들어 위로 세우고, 세운 채 버티는 것이 과제임.

이 파일은 고치지 않음. 실물과의 차이(지연 · 측정한 값 · 센서)는 my_gap.py 에 적음.
pendulum_rl 의 pendulum_env.py 에서 달라진 곳에는 "# sim2real" 표시가 있음.

    행동      a ∈ [-1, 1] → 팔 각가속도 150·a rad/s². 속도로 쌓고 ±5 rad/s 에서 자름
    팔 한계   ±125° 를 넘으면 정책의 명령 대신 반대쪽으로 최대 가속 (브레이크)
    진자 마찰 속도에 비례하는 마찰 + 방향만 따르는 마찰
    제어 주기 물리 700 Hz, 정책 58.33 Hz (물리 12번에 한 번)
"""
import math
import os

import torch

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg, ViewerCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass

import my_gap
import my_reward

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "model", "model_v3_nodisc.usd")

MAX_ACCEL = 150.0                 # 행동 1 의 팔 각가속도 [rad/s²]
MAX_ARM_SPEED = 5.0               # 팔 속도 한계 [rad/s]
ARM_RAIL = math.radians(125.0)    # 팔 각도 한계 [rad]
PENDULUM_INERTIA = my_reward.PENDULUM_INERTIA
VISCOUS = 0.60 * PENDULUM_INERTIA     # 속도에 비례하는 마찰 [N·m·s]
COULOMB = 2.50 * PENDULUM_INERTIA     # 방향만 따르는 마찰 [N·m]
ENCODER_STEP = 2.0 * math.pi / 4096       # sim2real: 진자 각도 센서의 눈금 (12비트) [rad]
ENCODER_NOISE = 0.004                     # sim2real: 진자 각도 센서의 잡음 [rad]
MOTOR_STEP = 2.0 * math.pi / 1600         # sim2real: 스텝모터의 한 스텝 [rad]
MAX_DELAY_STEPS = 48                      # sim2real: 기억해 둘 명령의 수 (48 / 700 = 69 ms 까지)

ROBOT_CFG = ArticulationCfg(
    prim_path="/World/envs/env_.*/Robot",
    spawn=sim_utils.UsdFileCfg(usd_path=MODEL),
    init_state=ArticulationCfg.InitialStateCfg(joint_pos={"base_to_arm": 0.0, "arm_to_pendulum": 0.0}),
    actuators={
        # 팔: 주어진 속도를 그대로 따라가는 구동기 (스텝모터). 힘의 한계는 모터의 유지 토크
        "motor": ImplicitActuatorCfg(joint_names_expr=["base_to_arm"], stiffness=0.0, damping=16414.0,
                                     effort_limit_sim=0.14, velocity_limit_sim=50.0),
        # 진자: 구동 없음. 마찰은 아래 _apply_action 에서 토크로 넣는다
        "pendulum": ImplicitActuatorCfg(joint_names_expr=["arm_to_pendulum"], stiffness=0.0, damping=0.0),
    },
)



@configclass
class PendulumEnvCfg(DirectRLEnvCfg):
    sim: SimulationCfg = SimulationCfg(dt=1.0 / 700.0, render_interval=12)
    decimation = 12                       # 700 / 12 = 58.33 Hz
    episode_length_s = 8.0
    action_space = 1
    observation_space = 6
    state_space = 0
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=4096, env_spacing=0.5, replicate_physics=True)
    robot: ArticulationCfg = ROBOT_CFG

    viewer = ViewerCfg(eye=(1.5, 1.5, 0.9), lookat=(0.0, 0.0, 0.1))

    start_hanging = False                 # True: 늘 아래로 매달린 채 시작 (재생 · 평가용)
    # sim2real: 실물과의 차이. 값은 my_gap.py 에서 가져옴. (가장 작은 값, 가장 큰 값) — 진자마다 하나씩 뽑음
    delay_range = (my_gap.DELAY_MS[0] / 1000.0, my_gap.DELAY_MS[1] / 1000.0)      # 명령의 지연 [s]
    accel_range = my_gap.ACCEL_GAIN       # 팔 각가속도의 배율
    viscous_range = my_gap.VISCOUS        # 속도에 비례하는 마찰의 배율
    coulomb_range = my_gap.COULOMB        # 방향만 따르는 마찰의 배율
    sensor_model = my_gap.SENSOR_MODEL    # True: 실물의 센서처럼 관측을 만듦
    # 보상의 가중치
    energy_weight = 0.5                   # 진자의 에너지가 "서서 멈춘 상태"와 다른 만큼
    arm_center_weight = 0.02              # 팔이 가운데에서 벗어난 만큼 [1/rad²]
    arm_speed_weight = 0.001              # 팔이 빠른 만큼
    action_rate_weight = 0.01             # 행동이 급하게 바뀐 만큼


class PendulumEnv(DirectRLEnv):
    cfg: PendulumEnvCfg

    def __init__(self, cfg: PendulumEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        self.arm = self.robot.find_joints("base_to_arm")[0][0]
        self.pendulum = self.robot.find_joints("arm_to_pendulum")[0][0]
        self.action = torch.zeros(self.num_envs, device=self.device)
        self.previous_action = torch.zeros_like(self.action)
        self.arm_speed_command = torch.zeros_like(self.action)
        # sim2real
        self.arm_angle_command = torch.zeros_like(self.action)              # 스텝 수로 센 팔 각도 (실물이 아는 팔 각도)
        self.accel_history = torch.zeros(self.num_envs, MAX_DELAY_STEPS, device=self.device)   # 최근 명령들
        self.delay_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.accel_gain = torch.ones(self.num_envs, device=self.device)
        self.viscous_scale = torch.ones(self.num_envs, device=self.device)
        self.coulomb_scale = torch.ones(self.num_envs, device=self.device)
        self.measured_angle = torch.zeros_like(self.action)                 # 센서가 직전에 읽은 진자 각도
        self.rows = torch.arange(self.num_envs, device=self.device)

    def _setup_scene(self):
        self.robot = Articulation(self.cfg.robot)
        self.scene.clone_environments(copy_from_source=False)
        self.scene.articulations["robot"] = self.robot
        ground = sim_utils.GroundPlaneCfg(color=(0.12, 0.12, 0.14))
        ground.func("/World/Ground", ground)
        light = sim_utils.DomeLightCfg(intensity=700.0)
        light.func("/World/Light", light)

    # ---- 행동 ----
    def _pre_physics_step(self, actions: torch.Tensor):
        self.previous_action = self.action
        self.action = actions.squeeze(-1).clamp(-1.0, 1.0)

    def _apply_action(self):
        """물리 한 번(1/700초)마다 불림."""
        self.accel_history = torch.roll(self.accel_history, 1, dims=1)      # sim2real: 명령을 한 칸씩 뒤로 밀고
        self.accel_history[:, 0] = self.action * MAX_ACCEL * self.accel_gain    # 맨 앞에 지금 명령을 적음
        accel = my_gap.delayed_command(self.accel_history, self.rows, self.delay_steps)        # my_gap.py 에서 채움
        arm_angle = self.robot.data.joint_pos[:, self.arm]
        accel = torch.where(arm_angle >= ARM_RAIL, torch.full_like(accel, -MAX_ACCEL), accel)     # 한계 밖: 브레이크
        accel = torch.where(arm_angle <= -ARM_RAIL, torch.full_like(accel, MAX_ACCEL), accel)
        self.arm_speed_command = (self.arm_speed_command + accel * self.physics_dt).clamp(-MAX_ARM_SPEED, MAX_ARM_SPEED)
        self.arm_angle_command = self.arm_angle_command + self.arm_speed_command * self.physics_dt      # sim2real
        self.robot.set_joint_velocity_target(self.arm_speed_command.unsqueeze(-1), joint_ids=[self.arm])
        speed = self.robot.data.joint_vel[:, self.pendulum]
        friction = -self.viscous_scale * VISCOUS * speed - self.coulomb_scale * COULOMB * torch.tanh(speed / 0.05)   # sim2real
        self.robot.set_joint_effort_target(friction.unsqueeze(-1), joint_ids=[self.pendulum])

    # ---- 관측 ----
    def upright_angle(self) -> torch.Tensor:
        """진자 각도. 0 = 똑바로 선 것, ±π = 아래로 매달린 것."""
        angle = self.robot.data.joint_pos[:, self.pendulum] - math.pi      # 관절 값 0 이 매달린 자세
        return torch.atan2(torch.sin(angle), torch.cos(angle))

    def _get_observations(self) -> dict:
        theta = self.upright_angle()
        arm_angle = self.robot.data.joint_pos[:, self.arm]
        arm_speed = self.robot.data.joint_vel[:, self.arm]
        pendulum_speed = self.robot.data.joint_vel[:, self.pendulum]
        if self.cfg.sensor_model:                            # sim2real: 실물의 센서처럼
            theta = my_gap.encoder(theta, ENCODER_STEP, ENCODER_NOISE)                 # 눈금 + 잡음
            difference = theta - self.measured_angle         # 속도 센서는 없음: 각도의 차이를 시간으로 나눔
            difference = torch.atan2(torch.sin(difference), torch.cos(difference))
            pendulum_speed = difference / self.step_dt
            self.measured_angle = theta
            arm_angle = torch.floor(self.arm_angle_command / MOTOR_STEP) * MOTOR_STEP   # 팔은 재지 않음: 보낸 스텝 수를 셈
            arm_speed = self.arm_speed_command
        observation = torch.stack([
            arm_angle,                                       # 팔 각도 [rad]
            torch.sin(theta), torch.cos(theta),              # 진자 각도 (한 바퀴 돌아도 값이 이어지게 sin, cos 로)
            arm_speed,                                       # 팔 속도 [rad/s]
            pendulum_speed,                                  # 진자 속도 [rad/s]
            self.action,                                     # 직전 행동
        ], dim=-1)
        return {"policy": observation}

    # ---- 보상 ----
    def _get_rewards(self) -> torch.Tensor:
        theta = self.upright_angle()
        speed = self.robot.data.joint_vel[:, self.pendulum]
        upright = my_reward.upright_score(theta)             # 섰으면 1, 매달렸으면 0
        energy = my_reward.energy(theta, speed)              # 서서 멈춤 0, 매달려 멈춤 -1
        arm_angle = self.robot.data.joint_pos[:, self.arm]
        arm_speed = self.robot.data.joint_vel[:, self.arm]
        self.extras["log"] = {"upright": ((1.0 + torch.cos(theta)) / 2.0).mean(), "energy_error": energy.abs().mean()}
        return (upright
                - self.cfg.energy_weight * energy.abs().clamp(max=2.0)
                - self.cfg.arm_center_weight * arm_angle ** 2
                - self.cfg.arm_speed_weight * arm_speed ** 2
                - self.cfg.action_rate_weight * (self.action - self.previous_action) ** 2)

    # ---- 끝 ----
    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        return torch.zeros_like(time_out), time_out        # 시간이 다 될 때만 끝남. 팔 한계는 브레이크가 막음

    # ---- 리셋 ----
    def _reset_idx(self, env_ids):
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        super()._reset_idx(env_ids)
        count = len(env_ids)
        position = torch.zeros(count, 2, device=self.device)
        velocity = torch.zeros(count, 2, device=self.device)
        if self.cfg.start_hanging:
            position[:, self.pendulum] = torch.empty(count, device=self.device).uniform_(-0.05, 0.05)
        else:                                             # 진자는 한 바퀴 어디서든, 팔은 ±57° 안에서 시작
            position[:, self.pendulum] = torch.empty(count, device=self.device).uniform_(-math.pi, math.pi)
            position[:, self.arm] = torch.empty(count, device=self.device).uniform_(-1.0, 1.0)
            velocity[:, self.pendulum] = torch.empty(count, device=self.device).uniform_(-1.0, 1.0)
        self.robot.write_joint_state_to_sim(position, velocity, env_ids=env_ids)
        self.action[env_ids] = 0.0
        self.previous_action[env_ids] = 0.0
        self.arm_speed_command[env_ids] = 0.0
        # sim2real: 실물과의 차이를 진자마다 새로 뽑음
        self.arm_angle_command[env_ids] = position[:, self.arm]
        self.accel_history[env_ids] = 0.0
        self.measured_angle[env_ids] = torch.atan2(torch.sin(position[:, self.pendulum] - math.pi),
                                                   torch.cos(position[:, self.pendulum] - math.pi))
        low, high = self.cfg.delay_range
        delay = torch.empty(count, device=self.device).uniform_(low, high)
        self.delay_steps[env_ids] = (delay / self.physics_dt).round().long().clamp(0, MAX_DELAY_STEPS - 1)
        for name, (low, high) in (("accel_gain", self.cfg.accel_range), ("viscous_scale", self.cfg.viscous_range),
                                  ("coulomb_scale", self.cfg.coulomb_range)):
            getattr(self, name)[env_ids] = torch.empty(count, device=self.device).uniform_(low, high)
