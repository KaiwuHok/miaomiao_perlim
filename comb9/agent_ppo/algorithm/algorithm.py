#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors

PPO algorithm implementation for Gorge Chase PPO.
峡谷追猎 PPO 算法实现。

损失组成：
  total_loss = vf_coef * value_loss + policy_loss - beta * entropy_loss

  - value_loss  : Clipped value function loss（裁剪价值函数损失）
  - policy_loss : PPO Clipped surrogate objective（PPO 裁剪替代目标）
  - entropy_loss: Action entropy regularization（动作熵正则化，鼓励探索）
"""

import os
import time

import torch
import torch.nn.functional as F
from agent_ppo.conf.conf import Config


class Algorithm:
    def __init__(self, model, optimizer, device=None, logger=None, monitor=None):
        self.device = device
        self.model = model
        self.optimizer = optimizer
        self.parameters = [p for pg in self.optimizer.param_groups for p in pg["params"]]
        self.logger = logger
        self.monitor = monitor

        self.label_size = Config.ACTION_NUM
        self.value_num = Config.VALUE_NUM
        self.var_beta = Config.BETA_START
        self.vf_coef = Config.VF_COEF
        self.clip_param = Config.CLIP_PARAM
        self.expert_bc_coef = float(getattr(Config, "EXPERT_BC_COEF", 0.0))

        self.last_report_monitor_time = 0
        self.train_step = 0

    def learn(self, list_sample_data):
        """Training entry: PPO update on a batch of SampleData.

        训练入口：对一批 SampleData 执行 PPO 更新。
        """
        obs = torch.stack([f.obs for f in list_sample_data]).to(self.device)
        legal_action = torch.stack([f.legal_action for f in list_sample_data]).to(self.device)
        act = torch.stack([f.act for f in list_sample_data]).to(self.device).view(-1, 1)
        old_prob = torch.stack([f.prob for f in list_sample_data]).to(self.device)
        reward = torch.stack([f.reward for f in list_sample_data]).to(self.device)
        advantage = torch.stack([f.advantage for f in list_sample_data]).to(self.device)
        old_value = torch.stack([f.value for f in list_sample_data]).to(self.device)
        reward_sum = torch.stack([f.reward_sum for f in list_sample_data]).to(self.device)
        step_no = torch.tensor([int(getattr(f, "step_no", 0)) for f in list_sample_data], dtype=torch.float32).to(self.device)

        expert_raw = None
        if self.expert_bc_coef > 0:
            expert_raw = torch.stack([f.expert_act for f in list_sample_data]).to(self.device).view(-1)
        expert_coef_vec = self._expert_bc_coef_vec(step_no)

        self.model.set_train_mode()
        self.optimizer.zero_grad()

        logits, value_pred = self.model(obs)

        total_loss, info_list = self._compute_loss(
            logits=logits,
            value_pred=value_pred,
            legal_action=legal_action,
            old_action=act,
            old_prob=old_prob,
            advantage=advantage,
            old_value=old_value,
            reward_sum=reward_sum,
            reward=reward,
            expert_raw=expert_raw,
            expert_coef_vec=expert_coef_vec,
        )

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.parameters, Config.GRAD_CLIP_RANGE)
        self.optimizer.step()
        self.train_step += 1

        now = time.time()
        if now - self.last_report_monitor_time >= 60:
            results = {
                "total_loss": round(total_loss.item(), 4),
                "value_loss": round(info_list[0].item(), 4),
                "policy_loss": round(info_list[1].item(), 4),
                "entropy_loss": round(info_list[2].item(), 4),
                "reward": round(reward.mean().item(), 4),
            }
            if len(info_list) > 3:
                results["bc_expert_loss"] = round(info_list[3].item(), 6)
                results["bc_coef_mean"] = round(float(expert_coef_vec.mean().item()), 4)
            self.logger.info(
                f"[train] total_loss:{results['total_loss']} "
                f"policy_loss:{results['policy_loss']} "
                f"value_loss:{results['value_loss']} "
                f"entropy:{results['entropy_loss']}"
                + (
                    f" bc_expert:{results['bc_expert_loss']}"
                    if len(info_list) > 3
                    else ""
                )
            )
            if self.monitor:
                self.monitor.put_data({os.getpid(): results})
            self.last_report_monitor_time = now

    def _compute_loss(
        self,
        logits,
        value_pred,
        legal_action,
        old_action,
        old_prob,
        advantage,
        old_value,
        reward_sum,
        reward,
        expert_raw=None,
        expert_coef_vec=None,
    ):
        """Compute standard PPO loss (policy + value + entropy).

        计算标准 PPO 损失（策略损失 + 价值损失 + 熵正则化）。
        """
        # Masked softmax / 合法动作掩码 softmax
        prob_dist = self._masked_softmax(logits, legal_action)

        # Policy loss (PPO Clip) / 策略损失
        one_hot = torch.nn.functional.one_hot(old_action[:, 0].long(), self.label_size).float()
        new_prob = (one_hot * prob_dist).sum(1, keepdim=True)
        old_action_prob = (one_hot * old_prob).sum(1, keepdim=True).clamp(1e-9)
        ratio = new_prob / old_action_prob
        adv = advantage.view(-1, 1)
        policy_loss1 = -ratio * adv
        policy_loss2 = -ratio.clamp(1 - self.clip_param, 1 + self.clip_param) * adv
        policy_loss = torch.maximum(policy_loss1, policy_loss2).mean()

        # Value loss (Clipped) / 价值损失
        vp = value_pred
        ov = old_value
        tdret = reward_sum
        value_clip = ov + (vp - ov).clamp(-self.clip_param, self.clip_param)
        value_loss = (
            0.5
            * torch.maximum(
                torch.square(tdret - vp),
                torch.square(tdret - value_clip),
            ).mean()
        )

        # Entropy loss / 熵损失
        entropy_loss = (-prob_dist * torch.log(prob_dist.clamp(1e-9, 1))).sum(1).mean()

        # Total loss / 总损失
        total_loss = self.vf_coef * value_loss + policy_loss - self.var_beta * entropy_loss
        # Entropy floor guard / 低熵护栏：熵过低时增加惩罚，避免过早塌缩
        entropy_floor = float(getattr(Config, "ENTROPY_FLOOR", 0.0))
        if entropy_floor > 0:
            floor_penalty = torch.relu(
                torch.tensor(entropy_floor, device=logits.device, dtype=logits.dtype)
                - entropy_loss
            )
            total_loss = total_loss + float(
                getattr(Config, "ENTROPY_FLOOR_COEF", 0.0)
            ) * floor_penalty

        bc_loss_tensor = torch.zeros(1, device=logits.device, dtype=logits.dtype).squeeze(0)
        if expert_raw is not None and expert_raw.numel() == prob_dist.shape[0]:
            mask = expert_raw >= 0
            if mask.any():
                idx = expert_raw.long().clamp(0, self.label_size - 1)
                oh = F.one_hot(idx, self.label_size).float()
                picked = (prob_dist * oh).sum(1)
                per_sample_loss = -torch.log(picked.clamp(1e-9))
                m = mask.float()
                coef = (
                    expert_coef_vec
                    if expert_coef_vec is not None
                    else torch.zeros_like(per_sample_loss)
                )
                weighted_loss = (per_sample_loss * m * coef).sum() / m.sum().clamp(min=1.0)
                bc_loss_tensor = weighted_loss
                total_loss = total_loss + weighted_loss

        out = [value_loss, policy_loss, entropy_loss]
        if expert_raw is not None and expert_coef_vec is not None and float(expert_coef_vec.max().item()) > 0:
            out.append(bc_loss_tensor)
        return total_loss, out

    @staticmethod
    def _expert_bc_coef_vec(step_no: torch.Tensor) -> torch.Tensor:
        """按 step_no 产生每个样本的专家 BC 系数。"""
        if not hasattr(Config, "EXPERT_BC_COEF_EARLY"):
            coef = float(getattr(Config, "EXPERT_BC_COEF", 0.0))
            return torch.ones_like(step_no) * coef

        mid = float(getattr(Config, "EXPERT_SCHEDULE_MID_STEP", 350))
        late = float(getattr(Config, "EXPERT_SCHEDULE_LATE_STEP", 500))
        c_early = float(getattr(Config, "EXPERT_BC_COEF_EARLY", Config.EXPERT_BC_COEF))
        c_mid = float(getattr(Config, "EXPERT_BC_COEF_MID", Config.EXPERT_BC_COEF))
        c_late = float(getattr(Config, "EXPERT_BC_COEF_LATE", Config.EXPERT_BC_COEF))
        return torch.where(
            step_no >= late,
            torch.full_like(step_no, c_late),
            torch.where(
                step_no >= mid,
                torch.full_like(step_no, c_mid),
                torch.full_like(step_no, c_early),
            ),
        )

    def _masked_softmax(self, logits, legal_action):
        """Softmax with legal action masking (suppress illegal actions).

        合法动作掩码下的 softmax（将非法动作概率压为极小值）。
        """
        label_max, _ = torch.max(logits * legal_action, dim=1, keepdim=True)
        label = logits - label_max
        label = label * legal_action
        label = label + 1e5 * (legal_action - 1)
        return torch.nn.functional.softmax(label, dim=1)
