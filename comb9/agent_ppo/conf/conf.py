#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Configuration for Gorge Chase PPO.
与 preprocessor 特征维度一致：7+5+5+49+16+16+2=100
"""


class Config:

    # 7 hero+上下文, 5+5 双怪, 49=7×7 局部地图, 16 legal, 16 闪现机会, 2 进度
    FEATURES = [
        7,
        5,
        5,
        49,
        16,
        16,
        2,
    ]
    FEATURE_SPLIT_SHAPE = FEATURES
    FEATURE_LEN = sum(FEATURE_SPLIT_SHAPE)
    DIM_OF_OBSERVATION = FEATURE_LEN

    ACTION_NUM = 16

    VALUE_NUM = 1

    # ---------- 奖励塑形：450 前主动拉距+捡箱；不奖励「贴怪拉扯」；闪现仅奖有效脱身 ----------
    REWARD_SURVIVE_STEP = 0.014
    # 分阶段训练：0~400 箱子优先，400+ 生存优先
    REWARD_PHASE_SPLIT_STEP = 400
    REWARD_CHEST_PHASE1_MULT = 1.25
    REWARD_CHEST_PHASE2_MULT = 0.0
    REWARD_SURVIVE_PHASE2_BONUS = 0.03
    REWARD_BUFF_PHASE2_MULT = 1.35
    # 反等待/反遛怪：不位移与低效位移惩罚；主动脱离近威胁奖励
    REWARD_IDLE_STEP_PENALTY = -0.06
    REWARD_LOW_PROGRESS_PENALTY = -0.03
    # 400+ 更严格防站桩（含低位移）
    REWARD_IDLE_STEP_PENALTY_LATE = -0.04
    REWARD_LOW_PROGRESS_PENALTY_LATE = -0.025
    REWARD_IDLE_LATE_START = 400
    REWARD_NEAR_THREAT_ESCAPE_STEP = 0.0
    # 探索奖励：首次进入新网格给小奖励，降低重复跑旧线
    REWARD_EXPLORE_NEW_CELL = 0.006
    REWARD_EXPLORE_GRID_SIZE = 8
    # 全图横纵探索（DIY 控制器）
    EXPLORE_BAND_NUM = 8
    EXPLORE_OVERLAP_PENALTY_COEF = 1.4
    EXPLORE_SAFETY_BONUS_COEF = 0.7
    # 400+ 穿墙闪策略：500+ 仅允许穿墙闪；穿墙越厚奖励越高
    FLASH_WALL_POLICY_START = 1
    FLASH_WALL_STRICT_ONLY_START = 500
    FLASH_WALL_PREP_START = 480
    # 400+ 只允许穿墙闪（非穿墙闪强惩罚）
    FLASH_WALL_ONLY_START = 400
    # 训练侧：穿墙闪最小“估计厚度”（21x21 局部视野射线估计）
    FLASH_WALL_THICKNESS_MIN = 3
    REWARD_FLASH_WALL_THICKNESS_COEF = 0.035
    REWARD_FLASH_NON_WALL_PENALTY = -0.06
    REWARD_FLASH_NON_WALL_PENALTY_STRICT = -0.2
    # 穿墙闪失败返还（回退阶段：保留你之前的等价返还信号）
    REWARD_FLASH_REFUND_BONUS = 0.0

    # 虚拟冷却回退：禁用该模块，避免影响 legal_action 集合（先让报错消失）
    # 虚拟冷却在成功/失败后“额外”禁闪：
    # 环境 talent_cooldown 最小为 50（你无法设为 0），因此这里实现：
    # - 穿墙失败：额外禁闪 0（有效冷却≈50）
    # - 穿墙成功：额外禁闪 20（有效冷却≈70）
    VIRTUAL_FLASH_APPLY_START = 400
    VIRTUAL_FLASH_SUCCESS_CD = 20
    VIRTUAL_FLASH_FAIL_CD = 0
    # 前400也强调“穿墙闪”学习：穿墙奖更高，非穿墙罚更重
    REWARD_FLASH_WALL_THICKNESS_COEF_EARLY = 0.06
    REWARD_FLASH_NON_WALL_PENALTY_EARLY = -0.16
    REWARD_EARLY_PHASE_STEP = 450
    # 威胁桶变大（远离怪）；中近距时略加权，鼓励主动拉开而非贴脸拉扯
    REWARD_L2_BUCKET_DELTA_COEF = 0.22
    REWARD_L2_NEAR_THREAT_MAX = 3
    REWARD_L2_EARLY_PHASE_MULT = 1.0
    REWARD_PANIC_RETREAT_BONUS = 0.0
    # 关闭「满速怪每步奖」— 易诱发与怪周旋不捡箱
    REWARD_CHASE_PRESSURE_STEP = 0.0
    REWARD_SAFE_THREAT_FOR_TREASURE = 3
    REWARD_TREASURE_THREAT_SCALE_POWER = 0.85
    REWARD_DANGEROUS_PICKUP_PENALTY = 0.45
    REWARD_PER_TREASURE_COUNT = 2.85
    # 关闭 step_score / treasure_score 的差分项（与 delta_chest/生存奖励高度重复）
    REWARD_TREASURE_SCORE_COEF = 0.0
    REWARD_STEP_SCORE_COEF = 0.0
    REWARD_BUFF_ACTIVE_APPROACH_SCALE = 0.2
    REWARD_BUFF_TIME_GAIN_COEF = 0.014
    REWARD_BUFF_TIME_GAIN_MAX_ONCE = 8.0
    REWARD_BUFF_PICKUP_BONUS = 0.38
    REWARD_PRECISION_NEAR_BUCKET = 2
    REWARD_CHEST_PRECISION_MULT = 2.0
    REWARD_BUFF_PRECISION_MULT = 1.45
    REWARD_CHEST_BUCKET_APPROACH_COEF = 0.11
    # 捡箱后若干步内削弱「靠近宝箱」塑形，减少在原地空转
    REWARD_CHEST_POST_PICKUP_COOLDOWN_STEPS = 14
    REWARD_CHEST_POST_PICKUP_APPROACH_SCALE = 0.12
    REWARD_BUFF_BUCKET_APPROACH_COEF = 0.07
    # 闪现：默认负向，只在明显拉开威胁 / 贴墙脱身 / 穿箱时回补
    REWARD_FLASH_SPAM_BASE = -0.12
    REWARD_FLASH_GOOD_ESCAPE_DELTA = 0.18
    REWARD_FLASH_GOOD_ESCAPE_COEF = 0.38
    REWARD_FLASH_WALL_ADJ_THRESHOLD = 0.45
    REWARD_FLASH_WALL_ESCAPE_COEF = 0.22
    REWARD_FLASH_EARLY_PHASE_STEP = 300
    REWARD_FLASH_EARLY_WASTE_EXTRA = -0.18
    REWARD_FLASH_TREASURE_BONUS = 0.75
    # ---------- 约 500 步难度台阶：抬高「拿 buff + 活过 speedup」信号 ----------
    # 从该步起每步额外生存奖（鼓励价值函数看重 500 之后）
    REWARD_LATE_SURVIVE_START = 460
    REWARD_LATE_SURVIVE_BONUS = 0.02
    # 在窗口内首次拾取加速的额外奖（叠在 REWARD_BUFF_PICKUP_BONUS 上）
    REWARD_SPEEDUP_BUFF_WINDOW_START = 400
    REWARD_SPEEDUP_BUFF_WINDOW_END = 540
    REWARD_STRATEGIC_BUFF_PICKUP_BONUS = 0.62
    # 宝箱已清仍无 buff：每步小罚，逼在 speedup 前补加速
    REWARD_NO_BUFF_LATE_START = 430
    REWARD_NO_BUFF_LATE_PENALTY = -0.014
    # 宝箱已清、无 buff 时强化「靠近 buff 点」塑形
    REWARD_BUFF_RUSH_APPROACH_START = 400
    REWARD_BUFF_APPROACH_LATE_MULT = 1.48
    # 500+ 生存导向：吃到 buff 后 75 步内奖励“远离 buff 区域”以拉开战场
    REWARD_POST_BUFF_ESCAPE_START = 500
    REWARD_POST_BUFF_ESCAPE_WINDOW = 75
    REWARD_POST_BUFF_ESCAPE_DIST_DELTA_COEF = 0.045
    REWARD_POST_BUFF_ESCAPE_NEAR_PENALTY = -0.02
    REWARD_POST_BUFF_ESCAPE_NEAR_CHEB = 3

    # 怪物周围指数级惩罚：防溜怪
    # 使用 Chebyshev 距离（max(|dx|,|dz|)）做“同心圈”
    MONSTER_RING_MAX_DIST = 5
    MONSTER_NEAR_PENALTY_BASE = -0.01
    MONSTER_NEAR_PENALTY_EXP_BASE = 1.6
    # 500+ 更严格，减少高速追击下继续“绕圈拉扯”的可能
    MONSTER_NEAR_PENALTY_LATE_MULT = 1.5
    MONSTER_NEAR_PENALTY_LATE_START = 500

    # 反折返（防绕回/摆动）
    BACKTRACK_RECENT_STEPS = 8
    BACKTRACK_PENALTY = -0.02

    GAMMA = 0.99
    LAMDA = 0.95
    INIT_LEARNING_RATE_START = 0.0003
    # 熵系数上调：减缓前期熵塌缩
    BETA_START = 0.012
    # 低熵护栏：当平均熵低于阈值时，追加惩罚抑制过早确定性
    ENTROPY_FLOOR = 1.95
    ENTROPY_FLOOR_COEF = 0.16
    CLIP_PARAM = 0.2
    VF_COEF = 1.0
    GRAD_CLIP_RANGE = 0.5

    EXPERT_ENABLED = True
    EXPERT_LOGITS_BIAS = 6.0
    EXPERT_BC_COEF = 0.18
    # 专家引导分段调度：按 step_no 提升后程引导强度
    EXPERT_SCHEDULE_MID_STEP = 350
    EXPERT_SCHEDULE_LATE_STEP = 500
    EXPERT_LOGITS_BIAS_EARLY = 4.0
    EXPERT_LOGITS_BIAS_MID = 4.5
    EXPERT_LOGITS_BIAS_LATE = 7.5
    EXPERT_BC_COEF_EARLY = 0.10
    EXPERT_BC_COEF_MID = 0.12
    EXPERT_BC_COEF_LATE = 0.24

    # 穿墙闪后短时生存增益：鼓励“闪后持续拉开并存活”
    REWARD_FLASH_POST_SURVIVE_WINDOW = 6
    REWARD_FLASH_POST_SURVIVE_STEP_BONUS = 0.02
    REWARD_FLASH_POST_SURVIVE_STEP_BONUS_500P = 0.03
