#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
agent_diy 自定义监控：与 algorithm.py / agent.py 中 put_data 的字段名保持一致。
"""

from kaiwudrl.common.monitor.monitor_config_builder import MonitorConfigBuilder


def build_monitor():
    monitor = MonitorConfigBuilder()

    config_dict = (
        monitor.title("峡谷追猎-DIY")
        .add_group(
            group_name="DIY 算法指标",
            group_name_en="algorithm",
        )
        .add_panel(
            name="Batch平均奖励",
            name_en="diy_avg_reward",
            type="line",
            description="learn 批次内 rewards 均值",
        )
        .add_metric(
            metrics_name="diy_avg_reward",
            expr="avg(diy_avg_reward{})",
        )
        .end_panel()
        .add_panel(
            name="学习调用次数",
            name_en="diy_train_step",
            type="line",
            description="agent.learn 累计调用次数",
        )
        .add_metric(
            metrics_name="diy_train_step",
            expr="max(diy_train_step{})",
        )
        .end_panel()
        .add_panel(
            name="Batch样本数",
            name_en="diy_batch_size",
            type="line",
            description="单次 learn 的样本条数",
        )
        .add_metric(
            metrics_name="diy_batch_size",
            expr="avg(diy_batch_size{})",
        )
        .end_panel()
        .add_panel(
            name="Done比例",
            name_en="diy_done_ratio",
            type="line",
            description="批次内 dones 均值",
        )
        .add_metric(
            metrics_name="diy_done_ratio",
            expr="avg(diy_done_ratio{})",
        )
        .end_panel()
        .add_panel(
            name="预测累计次数",
            name_en="diy_predict_cnt",
            type="line",
            description="predict/exploit 累计步数（与基础指标 predict_succ_cnt 互补）",
        )
        .add_metric(
            metrics_name="diy_predict_cnt",
            expr="max(diy_predict_cnt{})",
        )
        .end_panel()
        .end_group()
        .add_group(
            group_name="DIY 对局",
            group_name_en="env",
        )
        .add_panel(
            name="局内累计回报",
            name_en="diy_episode_reward",
            type="line",
            description="单局 shaping+终局奖励之和（每局结束上报）",
        )
        .add_metric(
            metrics_name="diy_episode_reward",
            expr="avg(diy_episode_reward{})",
        )
        .end_panel()
        .add_panel(
            name="单局步数",
            name_en="diy_episode_steps",
            type="line",
        )
        .add_metric(
            metrics_name="diy_episode_steps",
            expr="avg(diy_episode_steps{})",
        )
        .end_panel()
        .add_panel(
            name="环境总分",
            name_en="diy_episode_score",
            type="line",
            description="env_info.total_score",
        )
        .add_metric(
            metrics_name="diy_episode_score",
            expr="avg(diy_episode_score{})",
        )
        .end_panel()
        .add_panel(
            name="已完成局数",
            name_en="diy_episode_cnt",
            type="line",
        )
        .add_metric(
            metrics_name="diy_episode_cnt",
            expr="max(diy_episode_cnt{})",
        )
        .end_panel()
        .end_group()
        .build()
    )
    return config_dict
