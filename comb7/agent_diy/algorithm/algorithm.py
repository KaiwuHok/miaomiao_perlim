#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
DIY 算法占位：无梯度更新时仍可向监控上报样本统计，供面板展示。
"""

from __future__ import annotations

import os
import time

import numpy as np


class Algorithm:
    """与 agent_diy/conf/monitor_builder.py 中指标名对齐。"""

    def __init__(self, device=None, logger=None, monitor=None):
        self.device = device
        self.logger = logger
        self.monitor = monitor
        self.train_step = 0
        self.last_report_monitor_time = 0.0

    def learn(self, list_sample_data):
        if not list_sample_data:
            return

        self.train_step += 1
        rewards = []
        dones = []

        for s in list_sample_data:
            r = getattr(s, "rewards", None)
            if r is not None:
                arr = np.asarray(r).reshape(-1)
                rewards.append(float(arr.mean()))
            d = getattr(s, "dones", None)
            if d is not None:
                arr = np.asarray(d).reshape(-1)
                dones.append(float(arr.mean()))

        now = time.time()
        if now - self.last_report_monitor_time < 60.0:
            return

        results = {
            "diy_avg_reward": round(float(np.mean(rewards)), 6) if rewards else 0.0,
            "diy_train_step": float(self.train_step),
            "diy_batch_size": float(len(list_sample_data)),
            "diy_done_ratio": round(float(np.mean(dones)), 6) if dones else 0.0,
        }
        if self.logger:
            self.logger.info(f"[diy_monitor] learn {results}")
        if self.monitor:
            self.monitor.put_data({os.getpid(): results})
        self.last_report_monitor_time = now
