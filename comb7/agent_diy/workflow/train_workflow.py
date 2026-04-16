#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
DIY 训练工作流：与 PPO 一致的环境循环 + 样本上报；每局结束立即推送监控（不依赖 60s 节流）。
"""

import os
import time

import numpy as np
from agent_diy.feature.definition import SampleData, sample_process
from tools.metrics_utils import get_training_metrics
from tools.train_env_conf_validate import read_usr_conf
from common_python.utils.workflow_disaster_recovery import handle_disaster_recovery


def _reward_from_step(env_reward):
    if isinstance(env_reward, dict):
        return float(env_reward.get("reward", 0.0))
    if env_reward is None:
        return 0.0
    return float(getattr(env_reward, "reward", 0.0))


def _legal_actions_array(legal_act):
    la = np.asarray(legal_act, dtype=np.float32).reshape(-1)
    if la.size < 16:
        la = np.pad(la, (0, 16 - la.size), constant_values=1.0)
    return la[:16].astype(np.float32)


def workflow(envs, agents, logger=None, monitor=None, *args, **kwargs):
    last_save_model_time = time.time()
    env = envs[0]
    agent = agents[0]

    usr_conf = read_usr_conf("agent_diy/conf/train_env_conf.toml", logger)
    if usr_conf is None:
        logger.error("usr_conf is None, please check agent_diy/conf/train_env_conf.toml")
        return

    episode_runner = EpisodeRunner(
        env=env,
        agent=agent,
        usr_conf=usr_conf,
        logger=logger,
        monitor=monitor,
    )

    while True:
        for g_data in episode_runner.run_episodes():
            agent.send_sample_data(g_data)
            g_data.clear()

            now = time.time()
            if now - last_save_model_time >= 1800:
                agent.save_model()
                last_save_model_time = now


class EpisodeRunner:
    def __init__(self, env, agent, usr_conf, logger, monitor):
        self.env = env
        self.agent = agent
        self.usr_conf = usr_conf
        self.logger = logger
        self.monitor = monitor
        self.episode_cnt = 0
        self.last_get_training_metrics_time = 0.0

    def run_episodes(self):
        while True:
            now = time.time()
            if now - self.last_get_training_metrics_time >= 60:
                training_metrics = get_training_metrics()
                self.last_get_training_metrics_time = now
                if training_metrics is not None:
                    self.logger.info(f"training_metrics is {training_metrics}")

            env_obs = self.env.reset(self.usr_conf)

            if handle_disaster_recovery(env_obs, self.logger):
                continue

            self.agent.reset(env_obs)
            self.agent.load_model(id="latest")

            obs_data, _remain_info = self.agent.observation_process(env_obs)

            collector = []
            self.episode_cnt += 1
            done = False
            step = 0
            total_reward = 0.0

            self.logger.info(f"[DIY] Episode {self.episode_cnt} start")

            while not done:
                act_data = self.agent.predict(list_obs_data=[obs_data])[0]
                act = self.agent.action_process(act_data)

                env_reward, env_obs = self.env.step(act)

                if handle_disaster_recovery(env_obs, self.logger):
                    break

                step_reward = _reward_from_step(env_reward)
                terminated = env_obs["terminated"]
                truncated = env_obs["truncated"]
                step += 1
                done = terminated or truncated

                _obs_data, _ = self.agent.observation_process(env_obs)

                reward = np.array([step_reward], dtype=np.float32)
                total_reward += float(step_reward)

                final_reward = np.zeros(1, dtype=np.float32)
                total_score = 0.0
                if done:
                    env_info = env_obs["observation"]["env_info"]
                    total_score = float(env_info.get("total_score", 0) or 0)

                    if terminated:
                        final_reward[0] = -10.0
                        result_str = "FAIL"
                    else:
                        final_reward[0] = 10.0
                        result_str = "WIN"

                    self.logger.info(
                        f"[DIY][GAMEOVER] episode:{self.episode_cnt} steps:{step} "
                        f"result:{result_str} sim_score:{total_score:.1f} "
                        f"total_reward:{total_reward:.3f}"
                    )

                frame = SampleData(
                    obs=np.array(obs_data.feature, dtype=np.float32),
                    legal_actions=_legal_actions_array(obs_data.legal_act),
                    actions=np.array([float(act)], dtype=np.float32),
                    probs=np.zeros(16, dtype=np.float32),
                    rewards=reward,
                    advantages=np.zeros(1, dtype=np.float32),
                    values=np.zeros(1, dtype=np.float32),
                    dones=np.array([float(done)], dtype=np.float32),
                )
                collector.append(frame)

                if done:
                    if collector:
                        collector[-1].rewards = collector[-1].rewards + final_reward

                    if self.monitor:
                        pred_cnt = float(getattr(self.agent, "_predict_succ_cnt", 0))
                        self.monitor.put_data(
                            {
                                os.getpid(): {
                                    "diy_episode_reward": round(
                                        total_reward + float(final_reward[0]), 4
                                    ),
                                    "diy_episode_steps": float(step),
                                    "diy_episode_cnt": float(self.episode_cnt),
                                    "diy_episode_score": round(total_score, 2),
                                    "diy_predict_cnt": pred_cnt,
                                }
                            }
                        )

                    if collector:
                        collector = sample_process(collector)
                        yield collector
                    break

                obs_data = _obs_data
