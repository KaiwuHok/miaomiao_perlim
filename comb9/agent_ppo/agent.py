#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors

Agent class for Gorge Chase PPO.
峡谷追猎 PPO Agent 主类。
"""

import torch

torch.set_num_threads(1)
torch.set_num_interop_threads(1)

import numpy as np
from kaiwudrl.interface.agent import BaseAgent

from agent_ppo.algorithm.algorithm import Algorithm
from agent_ppo.conf.conf import Config
from agent_ppo.feature.definition import ActData, ObsData
from agent_ppo.feature.preprocessor import Preprocessor
from agent_ppo.model.model import Model


def _planner_action_to_expert(a: int) -> int:
    """DIY 规划器动作与 PPO 动作空间对齐：16 维时保留 0~15；8 维时只保留移动方向 0~7。"""
    a = int(a)
    if Config.ACTION_NUM >= 16:
        return max(0, min(15, a))
    if a < 8:
        return a
    return a - 8


class Agent(BaseAgent):
    def __init__(self, agent_type="player", device=None, logger=None, monitor=None):
        torch.manual_seed(0)
        self.device = device
        self.model = Model(device).to(self.device)
        self.optimizer = torch.optim.Adam(
            params=self.model.parameters(),
            lr=Config.INIT_LEARNING_RATE_START,
            betas=(0.9, 0.999),
            eps=1e-8,
        )
        self.algorithm = Algorithm(self.model, self.optimizer, self.device, logger, monitor)
        self.preprocessor = Preprocessor()
        self.last_action = -1
        self.logger = logger
        self.monitor = monitor
        self._last_env_obs = None
        self._expert_planner = None
        self._current_step_no = 0
        super().__init__(agent_type, device, logger, monitor)

    def reset(self, env_obs=None):
        """Reset per-episode state.

        每局开始时重置状态。
        """
        self.preprocessor.reset()
        self.last_action = -1
        if Config.EXPERT_ENABLED:
            if self._expert_planner is None:
                from agent_diy.planner import PathfindingController

                self._expert_planner = PathfindingController()
            else:
                self._expert_planner.reset()

    def observation_process(self, env_obs):
        """Convert raw env_obs to ObsData and remain_info.

        将原始观测转换为 ObsData 和 remain_info。
        """
        self._last_env_obs = env_obs
        try:
            self._current_step_no = int(env_obs["observation"].get("step_no", 0) or 0)
        except Exception:
            self._current_step_no = 0
        feature, legal_action, reward = self.preprocessor.feature_process(env_obs, self.last_action)
        obs_data = ObsData(
            feature=list(feature),
            legal_action=legal_action,
        )
        remain_info = {"reward": reward}
        return obs_data, remain_info

    def predict(self, list_obs_data):
        """Stochastic inference for training (exploration).

        训练时随机采样动作（探索）。
        """
        feature = list_obs_data[0].feature
        legal_action = list_obs_data[0].legal_action

        expert_move = -1
        if Config.EXPERT_ENABLED and self._last_env_obs is not None:
            if self._expert_planner is None:
                from agent_diy.planner import PathfindingController

                self._expert_planner = PathfindingController()
            try:
                obs = self._last_env_obs["observation"]
                extra = self._last_env_obs.get("extra_info")
                raw = self._expert_planner.step(obs, extra)
                expert_move = _planner_action_to_expert(raw)
            except Exception as e:
                if self.logger:
                    self.logger.warning(f"[expert] planner failed: {e}")
                expert_move = -1

        # 若专家动作在当前 legal_action 掩码下非法（可能因为虚拟冷却），则不使用该专家动作做 BC
        if expert_move >= 0 and expert_move < len(legal_action):
            if float(legal_action[expert_move]) <= 0.5:
                expert_move = -1

        logits, value, prob = self._run_model(feature, legal_action, expert_move)

        action = self._legal_sample(prob, use_max=False)
        d_action = self._legal_sample(prob, use_max=True)

        return [
            ActData(
                action=[action],
                d_action=[d_action],
                prob=list(prob),
                value=value,
                expert_act=[float(expert_move)],
            )
        ]

    def exploit(self, env_obs):
        """Greedy inference for evaluation.

        评估时贪心选择动作（利用）。
        """
        obs_data, _ = self.observation_process(env_obs)
        act_data = self.predict([obs_data])
        return self.action_process(act_data[0], is_stochastic=False)

    def learn(self, list_sample_data):
        """Train the model.

        训练模型。
        """
        _, bc_coef = self._expert_schedule(self._current_step_no)
        self.algorithm.expert_bc_coef = bc_coef
        return self.algorithm.learn(list_sample_data)

    def save_model(self, path=None, id="1"):
        """Save model checkpoint.

        保存模型检查点。
        """
        model_file_path = f"{path}/model.ckpt-{str(id)}.pkl"
        state_dict_cpu = {k: v.clone().cpu() for k, v in self.model.state_dict().items()}
        torch.save(state_dict_cpu, model_file_path)
        self.logger.info(f"save model {model_file_path} successfully")

    def load_model(self, path=None, id="1"):
        """Load model checkpoint.

        加载模型检查点。
        """
        model_file_path = f"{path}/model.ckpt-{str(id)}.pkl"
        self.model.load_state_dict(torch.load(model_file_path, map_location=self.device))
        self.logger.info(f"load model {model_file_path} successfully")

    def action_process(self, act_data, is_stochastic=True):
        """Unpack ActData to int action and update last_action.

        解包 ActData 为 int 动作并记录 last_action。
        """
        action = act_data.action if is_stochastic else act_data.d_action
        self.last_action = int(action[0])
        return int(action[0])

    def _run_model(self, feature, legal_action, expert_move: int = -1):
        """Run model inference, return logits, value, prob.

        执行模型推理，返回 logits、value 和动作概率。
        """
        self.model.set_eval_mode()
        obs_tensor = torch.tensor(np.array([feature]), dtype=torch.float32).to(self.device)

        with torch.no_grad():
            logits, value = self.model(obs_tensor, inference=True)

        logits_np = logits.cpu().numpy()[0].copy()
        value_np = value.cpu().numpy()[0]

        legal_action_np = np.array(legal_action, dtype=np.float32)
        logits_bias, bc_coef = self._expert_schedule(self._current_step_no)
        self.algorithm.expert_bc_coef = bc_coef
        if (
            Config.EXPERT_ENABLED
            and logits_bias > 0
            and 0 <= expert_move < Config.ACTION_NUM
            and expert_move < len(legal_action_np)
            and legal_action_np[expert_move] > 0.5
        ):
            logits_np[expert_move] += float(logits_bias)

        prob = self._legal_soft_max(logits_np, legal_action_np)

        return logits_np, value_np, prob

    def _legal_soft_max(self, input_hidden, legal_action):
        """Softmax with legal action masking (numpy).

        合法动作掩码下的 softmax（numpy 版）。
        """
        _w, _e = 1e20, 1e-5
        tmp = input_hidden - _w * (1.0 - legal_action)
        tmp_max = np.max(tmp, keepdims=True)
        tmp = np.clip(tmp - tmp_max, -_w, 1)
        tmp = (np.exp(tmp) + _e) * legal_action
        return tmp / (np.sum(tmp, keepdims=True) * 1.00001)

    def _legal_sample(self, probs, use_max=False):
        """Sample action from probability distribution.

        按概率分布采样动作。
        """
        if use_max:
            return int(np.argmax(probs))
        return int(np.argmax(np.random.multinomial(1, probs, size=1)))

    def _expert_schedule(self, step_no: int):
        """按 step_no 动态调整专家 logit bias 与 BC 系数。"""
        if not Config.EXPERT_ENABLED:
            return 0.0, 0.0
        s = int(step_no)
        mid = int(getattr(Config, "EXPERT_SCHEDULE_MID_STEP", 350))
        late = int(getattr(Config, "EXPERT_SCHEDULE_LATE_STEP", 500))
        if s >= late:
            return (
                float(getattr(Config, "EXPERT_LOGITS_BIAS_LATE", Config.EXPERT_LOGITS_BIAS)),
                float(getattr(Config, "EXPERT_BC_COEF_LATE", Config.EXPERT_BC_COEF)),
            )
        if s >= mid:
            return (
                float(getattr(Config, "EXPERT_LOGITS_BIAS_MID", Config.EXPERT_LOGITS_BIAS)),
                float(getattr(Config, "EXPERT_BC_COEF_MID", Config.EXPERT_BC_COEF)),
            )
        return (
            float(getattr(Config, "EXPERT_LOGITS_BIAS_EARLY", Config.EXPERT_LOGITS_BIAS)),
            float(getattr(Config, "EXPERT_BC_COEF_EARLY", Config.EXPERT_BC_COEF)),
        )
