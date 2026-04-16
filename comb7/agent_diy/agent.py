#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors
规则策略：A* 几何路径 + 状态机重规划（收集 / buff 时间窗 / 逃离 / 闪现）。
"""


import os
import time

import numpy as np
from kaiwudrl.interface.agent import BaseAgent
from agent_diy.algorithm.algorithm import Algorithm
from agent_diy.conf.conf import Config
from agent_diy.feature.definition import ObsData, ActData
from agent_diy.planner import PathfindingController
from agent_diy.planner import obs_utils


class Agent(BaseAgent):
    def __init__(self, agent_type="player", device=None, logger=None, monitor=None):
        super().__init__(agent_type, device, logger, monitor)
        self.logger = logger
        self.monitor = monitor
        self.algorithm = Algorithm(device=device, logger=logger, monitor=monitor)
        self._planner = PathfindingController()
        self._planned_acts = []
        self._predict_succ_cnt = 0
        self._last_predict_monitor_time = 0.0

    def predict(self, list_obs_data):
        return self._return_planned_actions(list_obs_data)

    def exploit(self, list_obs_data):
        return self._return_planned_actions(list_obs_data)

    def _return_planned_actions(self, list_obs_data):
        out = []
        for i in range(len(list_obs_data)):
            a = self._planned_acts[i] if i < len(self._planned_acts) else 0
            out.append(ActData(act=int(a)))
        self._planned_acts.clear()
        self._predict_succ_cnt += len(list_obs_data)
        self._maybe_report_predict_metrics()
        return out

    def _maybe_report_predict_metrics(self):
        now = time.time()
        if self.monitor is None or now - self._last_predict_monitor_time < 60.0:
            return
        self.monitor.put_data(
            {os.getpid(): {"diy_predict_cnt": float(self._predict_succ_cnt)}}
        )
        self._last_predict_monitor_time = now

    def learn(self, list_sample_data):
        self.algorithm.learn(list_sample_data)

    def save_model(self, path=None, id="1"):
        pass

    def load_model(self, path=None, id="1"):
        pass

    def reset(self, env_obs=None):
        self._planner.reset()
        self._planned_acts.clear()

    def observation_process(self, env_obs, preprocessor=None, extra_info=None):
        """
        支持两种调用方式：
        1) 开悟框架传入整包 env_obs（含 observation / extra_info）；
        2) 直接传入 observation 子字典（与 preprocessor、extra_info 搭配）。
        """
        obs = env_obs
        ex = extra_info
        if isinstance(env_obs, dict) and "observation" in env_obs:
            obs = env_obs["observation"]
            ex = env_obs.get("extra_info", extra_info)

        act = self._planner.step(obs, ex)
        self._planned_acts.append(act)

        od = ObsData()
        od.feature = np.zeros(Config.FEATURE_VECTOR_SHAPE, dtype=np.float32)
        legal = obs_utils.get_legal_act(obs)
        od.legal_act = np.array(legal[:16], dtype=np.bool_)

        return od, {}

    def action_process(self, act_data):
        a = act_data.act
        if isinstance(a, (list, tuple, np.ndarray)):
            return int(np.asarray(a).reshape(-1)[0])
        return int(a)
