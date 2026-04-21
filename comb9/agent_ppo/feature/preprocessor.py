#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
特征与奖励：对齐 observation 协议（step_no, frame_state, env_info, map_info, legal_act×16）。

- map_info：1=可通行，0=障碍物（英雄中心视野）；怪物/物件 hero_l2_distance 为 0–5 欧氏距离桶。
- 英雄 flash_cooldown：按「当前剩余冷却步数」归一化到 MAX_FLASH_CD（与 EnvInfo.flash_cooldown 配置值区分）。
- buff_remaining_time：加速剩余持续（协议常见 50 步量级）。
"""

from collections import deque

import numpy as np

from agent_ppo.conf.conf import Config

MAP_SIZE = 128.0
# 协议固定：怪物最大速度恒为 2，勿改
MAX_MONSTER_SPEED = 2.0
# 协议固定：闪现冷却归一化上界为 100 步，勿改
MAX_FLASH_CD = 100.0
MAX_BUFF_DURATION = 50.0
MAX_L2_BUCKET = 5.0
MAP_PATCH_HALF = 3
MAP_PATCH_SIDE = MAP_PATCH_HALF * 2 + 1


def _norm(v, v_max, v_min=0.0):
    v = float(np.clip(v, v_min, v_max))
    return (v - v_min) / (v_max - v_min) if (v_max - v_min) > 1e-6 else 0.0


def _g(obj, key, default=None):
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _euclidean_dist(ax, az, bx, bz):
    dx, dz = float(ax) - float(bx), float(az) - float(bz)
    return float(np.sqrt(dx * dx + dz * dz))


def _raw_dist_to_l2_bucket(d: float) -> int:
    if d < 30.0:
        return 0
    if d < 60.0:
        return 1
    if d < 90.0:
        return 2
    if d < 120.0:
        return 3
    if d < 150.0:
        return 4
    return 5


def _monster_l2_bucket(m, hero_pos) -> int:
    if m is None:
        return 5
    v = _g(m, "hero_l2_distance")
    if v is not None:
        try:
            return int(max(0, min(5, int(v))))
        except (TypeError, ValueError):
            pass
    mp = _g(m, "pos")
    if mp is None:
        return 5
    d = _euclidean_dist(_g(hero_pos, "x", 0), _g(hero_pos, "z", 0), _g(mp, "x", 0), _g(mp, "z", 0))
    return _raw_dist_to_l2_bucket(d)


def _monster_speed_raw(m) -> float:
    try:
        return float(_g(m, "speed", 0) or 0)
    except (TypeError, ValueError):
        return 0.0


def _cheb_dist(ax, az, bx, bz) -> float:
    """Chebyshev distance: max(|dx|,|dz|)，用于同心“圈”惩罚。"""
    return float(max(abs(float(ax) - float(bx)), abs(float(az) - float(bz))))


def _organ_nearest_chest_bucket(organs, hero_pos) -> int:
    best = 5
    for o in organs or []:
        if int(_g(o, "sub_type", 0) or 0) != 1:
            continue
        if int(_g(o, "status", 0) or 0) != 1:
            continue
        v = _g(o, "hero_l2_distance")
        if v is not None:
            try:
                b = int(max(0, min(5, int(v))))
            except (TypeError, ValueError):
                b = 5
        else:
            p = _g(o, "pos")
            if p is None:
                continue
            d = _euclidean_dist(
                _g(hero_pos, "x", 0), _g(hero_pos, "z", 0), _g(p, "x", 0), _g(p, "z", 0)
            )
            b = _raw_dist_to_l2_bucket(d)
        best = min(best, b)
    return best


def _organ_nearest_buff_bucket(organs, hero_pos) -> int:
    best = 5
    for o in organs or []:
        if int(_g(o, "sub_type", 0) or 0) != 2:
            continue
        if int(_g(o, "status", 0) or 0) != 1:
            continue
        v = _g(o, "hero_l2_distance")
        if v is not None:
            try:
                b = int(max(0, min(5, int(v))))
            except (TypeError, ValueError):
                b = 5
        else:
            p = _g(o, "pos")
            if p is None:
                continue
            d = _euclidean_dist(
                _g(hero_pos, "x", 0), _g(hero_pos, "z", 0), _g(p, "x", 0), _g(p, "z", 0)
            )
            b = _raw_dist_to_l2_bucket(d)
        best = min(best, b)
    return best


def _map_patch_obstacle(map_info, half: int = MAP_PATCH_HALF) -> np.ndarray:
    """中心 (cx,cy) 周围 (2*half+1)^2 格：障碍=1 可通=0。"""
    n = half * 2 + 1
    out = np.zeros(n * n, dtype=np.float32)
    if map_info is None or len(map_info) < 2 * half + 1:
        return out
    cx = len(map_info) // 2
    cy = len(map_info[0]) // 2
    idx = 0
    for dr in range(-half, half + 1):
        for dc in range(-half, half + 1):
            r, c = cx + dr, cy + dc
            if 0 <= r < len(map_info) and 0 <= c < len(map_info[0]):
                out[idx] = float(map_info[r][c] != 0)
            idx += 1
    return out


def _wall_adjacency_norm(map_info) -> float:
    if map_info is None or not map_info:
        return 0.0
    cx = len(map_info) // 2
    cy = len(map_info[0]) // 2
    cnt = 0
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        r, c = cx + dr, cy + dc
        if 0 <= r < len(map_info) and 0 <= c < len(map_info[0]):
            if map_info[r][c] != 0:
                cnt += 1
    return float(cnt) / 4.0


def _flash_wall_thickness_local(map_info, direction: int) -> int:
    """基于 21x21 局部视野估计闪现射线穿墙厚度（障碍格数量）。"""
    if map_info is None or not map_info:
        return 0
    h = len(map_info)
    w = len(map_info[0]) if h > 0 else 0
    if h <= 0 or w <= 0:
        return 0
    cx, cz = w // 2, h // 2
    dir_dx = (1, 1, 0, -1, -1, -1, 0, 1)
    dir_dz = (0, -1, -1, -1, 0, 1, 1, 1)
    if direction < 0 or direction > 7:
        return 0
    max_dist = 8 if direction % 2 == 1 else 10
    dx, dz = dir_dx[direction], dir_dz[direction]
    thick = 0
    for k in range(1, max_dist):
        x = cx + dx * k
        z = cz + dz * k
        if not (0 <= x < w and 0 <= z < h):
            break
        # 协议: 1=可通行, 0=障碍
        if int(map_info[z][x]) == 0:
            thick += 1
    return thick


def _flash_opportunity_features(map_info, threat_l2: int) -> np.ndarray:
    """16维闪现机会特征：8维穿墙厚度 + 8维粗略逃生增益。"""
    out = np.zeros(16, dtype=np.float32)
    for d in range(8):
        thick = float(_flash_wall_thickness_local(map_info, d))
        # 厚度归一：将 [0,5] 映射到 [0,1]
        out[d] = _norm(thick, 5.0)
        # 粗略逃生增益：墙越厚且威胁越近，越应优先考虑此方向闪现
        near = 1.0 - _norm(float(threat_l2), MAX_L2_BUCKET)
        out[8 + d] = float(np.clip(out[d] * (0.4 + 0.6 * near), 0.0, 1.0))
    return out


class Preprocessor:
    def __init__(self):
        self.reset()

    def reset(self):
        self.step_no = 0
        self.max_step = 200
        self._last_threat_l2_bucket = 3
        self._last_treasure_count = 0
        self._last_treasure_score = 0.0
        self._last_step_score = 0.0
        self._last_buff_remaining = 0
        self._last_nearest_chest_bucket = 5
        self._last_nearest_buff_bucket = 5
        self._chest_pickup_cooldown = 0
        self._last_hero_pos = None
        self._visited_cells = set()
        self._pos_trail = deque(maxlen=int(getattr(Config, "BACKTRACK_RECENT_STEPS", 8)))
        self._buff_sites = set()
        self._post_buff_escape_steps_left = 0
        self._post_buff_escape_anchor = None
        self._last_anchor_cheb = 0
        self._flash_post_survive_left = 0
        # 虚拟冷却：实现“穿墙成功禁闪 70 步，穿墙失败不禁闪”
        self._virtual_flash_cd = 0

    def feature_process(self, env_obs, last_action):
        observation = env_obs["observation"]
        frame_state = observation["frame_state"]
        env_info = observation["env_info"]
        map_info = observation["map_info"]
        legal_act_raw = _g(observation, "legal_act")
        if legal_act_raw is None:
            legal_act_raw = _g(observation, "legal_action")

        self.step_no = int(_g(observation, "step_no", 0) or 0)
        self.max_step = int(_g(env_info, "max_step", 200) or 200)

        hero = _g(frame_state, "heroes")
        if isinstance(hero, list) and hero:
            hero = hero[0]
        hero_pos = _g(hero, "pos") or {"x": 0, "z": 0}

        hero_x_norm = _norm(_g(hero_pos, "x", 0), MAP_SIZE)
        hero_z_norm = _norm(_g(hero_pos, "z", 0), MAP_SIZE)
        hero_x = int(_g(hero_pos, "x", 0) or 0)
        hero_z = int(_g(hero_pos, "z", 0) or 0)
        hero_cell = (hero_x, hero_z)
        # ---- 虚拟冷却更新（基于上一帧的闪现成败）----
        la = int(last_action)
        flash_cd_env = _g(hero, "flash_cooldown", 0)
        flash_thick_min = int(getattr(Config, "FLASH_WALL_THICKNESS_MIN", 3))
        v_apply_start = int(getattr(Config, "VIRTUAL_FLASH_APPLY_START", 0))
        v_success_cd = int(getattr(Config, "VIRTUAL_FLASH_SUCCESS_CD", 70))
        v_fail_cd = int(getattr(Config, "VIRTUAL_FLASH_FAIL_CD", 0))
        if la >= 8 and la < int(Config.ACTION_NUM):
            moved_last_flash = None
            if self._last_hero_pos is not None:
                lx, lz = self._last_hero_pos
                moved_last_flash = abs(hero_x - lx) + abs(hero_z - lz)
            wall_thickness_last = _flash_wall_thickness_local(map_info, la - 8)
            if self.step_no >= v_apply_start and moved_last_flash is not None:
                wall_ok = wall_thickness_last >= flash_thick_min
                moved_ok = moved_last_flash > 0
                self._virtual_flash_cd = int(v_success_cd if (wall_ok and moved_ok) else v_fail_cd)

        flash_cd_env_i = 0
        try:
            flash_cd_env_i = int(float(flash_cd_env or 0))
        except (TypeError, ValueError):
            flash_cd_env_i = 0
        # 特征中的“有效冷却”应反映：
        # 环境已经禁闪剩余 flash_cd_env_i + 我们额外禁闪剩余 _virtual_flash_cd
        effective_flash_cd = int(self._virtual_flash_cd) + int(flash_cd_env_i)
        flash_cd_norm = _norm(effective_flash_cd, MAX_FLASH_CD)
        buff_remain = int(float(_g(hero, "buff_remaining_time", 0) or 0))
        buff_remain_norm = _norm(buff_remain, MAX_BUFF_DURATION)

        monsters = frame_state.get("monsters", [])
        if monsters is None:
            monsters = []
        monster_feats = []
        l2_buckets = []
        max_m_speed = 0.0
        chase_pressure = 0.0
        for i in range(2):
            if i < len(monsters):
                m = monsters[i]
                in_view = float(_g(m, "is_in_view", 1))
                if in_view < 0.5 and _g(m, "hero_l2_distance") is None and _g(m, "pos") is None:
                    monster_feats.append(np.zeros(5, dtype=np.float32))
                    continue
                m_pos = _g(m, "pos") or {}
                bk = _monster_l2_bucket(m, hero_pos)
                l2_buckets.append(bk)
                spd = _monster_speed_raw(m)
                max_m_speed = max(max_m_speed, spd)
                if spd >= 2.0 - 1e-6:
                    chase_pressure = 1.0
                m_x_norm = _norm(_g(m_pos, "x", 0), MAP_SIZE)
                m_z_norm = _norm(_g(m_pos, "z", 0), MAP_SIZE)
                m_speed_norm = _norm(spd, MAX_MONSTER_SPEED)
                dist_norm = _norm(float(bk), MAX_L2_BUCKET)
                monster_feats.append(
                    np.array([in_view, m_x_norm, m_z_norm, m_speed_norm, dist_norm], dtype=np.float32)
                )
            else:
                monster_feats.append(np.zeros(5, dtype=np.float32))

        threat_l2 = min(l2_buckets) if l2_buckets else 5
        threat_norm = _norm(float(threat_l2), MAX_L2_BUCKET)
        wall_adj_norm = _wall_adjacency_norm(map_info)

        hero_feat = np.array(
            [
                hero_x_norm,
                hero_z_norm,
                flash_cd_norm,
                buff_remain_norm,
                threat_norm,
                wall_adj_norm,
                float(chase_pressure),
            ],
            dtype=np.float32,
        )

        map_feat = _map_patch_obstacle(map_info, MAP_PATCH_HALF)
        flash_opp_feat = _flash_opportunity_features(map_info, threat_l2)

        n_act = int(Config.ACTION_NUM)
        legal_action = [1] * n_act
        if isinstance(legal_act_raw, list) and legal_act_raw:
            if isinstance(legal_act_raw[0], bool) or isinstance(
                legal_act_raw[0], (np.bool_, np.integer)
            ):
                for j in range(min(n_act, len(legal_act_raw))):
                    legal_action[j] = int(bool(legal_act_raw[j]))
            else:
                valid_set = {int(a) for a in legal_act_raw if int(a) < n_act}
                legal_action = [1 if j in valid_set else 0 for j in range(n_act)]
        if sum(legal_action) == 0:
            legal_action = [1] * n_act

        # 训练侧硬约束：400+ 只能进行“穿墙闪”（穿墙厚度>0）。
        # 这里的穿墙厚度使用 21x21 局部视野估计，覆盖闪现最大射程内的障碍。
        flash_thick_min = int(getattr(Config, "FLASH_WALL_THICKNESS_MIN", 4))
        if self.step_no >= int(getattr(Config, "FLASH_WALL_ONLY_START", 400)) and map_info is not None:
            for d in range(8):
                act = 8 + d
                if act < n_act and legal_action[act] > 0.5:
                    thick = _flash_wall_thickness_local(map_info, d)
                    if thick < flash_thick_min:
                        legal_action[act] = 0
            if sum(legal_action) == 0:
                # 理论上移动动作总是可用；此处兜底避免数值/协议差异导致无合法动作。
                for j in range(8):
                    legal_action[j] = 1

        # 虚拟冷却：只要虚拟冷却>0，直接禁止所有闪现动作（8~15）
        if self._virtual_flash_cd > 0:
            for j in range(8, min(16, n_act)):
                legal_action[j] = 0

        step_norm = _norm(self.step_no, self.max_step)
        progress_feat = np.array([step_norm, step_norm], dtype=np.float32)

        feature = np.concatenate(
            [
                hero_feat,
                monster_feats[0],
                monster_feats[1],
                map_feat,
                np.array(legal_action, dtype=np.float32),
                flash_opp_feat,
                progress_feat,
            ]
        )

        organs = frame_state.get("organs") or []
        for o in organs:
            if int(_g(o, "sub_type", 0) or 0) == 2:
                p = _g(o, "pos")
                if p is not None:
                    self._buff_sites.add((int(_g(p, "x", 0) or 0), int(_g(p, "z", 0) or 0)))
        nearest_chest_b = _organ_nearest_chest_bucket(organs, hero_pos)
        nearest_buff_b = _organ_nearest_buff_bucket(organs, hero_pos)

        treasure_count = int(_g(hero, "treasure_collected_count", 0) or 0)
        treasure_score = float(_g(hero, "treasure_score", 0.0) or 0.0)
        step_score = float(_g(hero, "step_score", 0.0) or 0.0)

        total_treasure = int(_g(env_info, "total_treasure", 8) or 8)
        if total_treasure <= 0:
            total_treasure = 8
        chests_cleared = treasure_count >= total_treasure
        phase_split = int(getattr(Config, "REWARD_PHASE_SPLIT_STEP", 400))
        in_phase1 = self.step_no < phase_split

        r = float(Config.REWARD_SURVIVE_STEP)
        if not in_phase1:
            r += float(getattr(Config, "REWARD_SURVIVE_PHASE2_BONUS", 0.0))
        if self.step_no >= int(getattr(Config, "REWARD_LATE_SURVIVE_START", 460)):
            r += float(getattr(Config, "REWARD_LATE_SURVIVE_BONUS", 0))

        l2_delta = float(threat_l2 - self._last_threat_l2_bucket) / max(MAX_L2_BUCKET, 1.0)
        l2_coef = float(Config.REWARD_L2_BUCKET_DELTA_COEF)
        early_lim = int(getattr(Config, "REWARD_EARLY_PHASE_STEP", 450))
        if (
            self.step_no < early_lim
            and threat_l2 <= int(getattr(Config, "REWARD_L2_NEAR_THREAT_MAX", 3))
        ):
            l2_coef *= float(getattr(Config, "REWARD_L2_EARLY_PHASE_MULT", 1.0))
        r += l2_coef * l2_delta
        if (
            threat_l2 <= 2
            and l2_delta > 0
            and float(getattr(Config, "REWARD_PANIC_RETREAT_BONUS", 0)) > 0
        ):
            r += float(Config.REWARD_PANIC_RETREAT_BONUS) * l2_delta
        if threat_l2 <= 2 and l2_delta > 0:
            r += float(getattr(Config, "REWARD_NEAR_THREAT_ESCAPE_STEP", 0.0))

        if float(getattr(Config, "REWARD_CHASE_PRESSURE_STEP", 0)) > 0 and chase_pressure > 0.5:
            r += float(Config.REWARD_CHASE_PRESSURE_STEP)

        # 怪物周围指数级惩罚：越靠近内圈惩罚越重
        # 仅使用当前可用的 monster 坐标（若缺失则跳过该怪）
        hero_x_int, hero_z_int = int(hero_x), int(hero_z)
        min_cheb = None
        for m in monsters or []:
            mp = _g(m, "pos")
            if mp is None:
                continue
            mx = _g(mp, "x", None)
            mz = _g(mp, "z", None)
            if mx is None or mz is None:
                continue
            d = _cheb_dist(hero_x_int, hero_z_int, mx, mz)
            if min_cheb is None or d < min_cheb:
                min_cheb = d
        if min_cheb is not None:
            ring_max = int(getattr(Config, "MONSTER_RING_MAX_DIST", 5))
            # 超过圈外不惩罚：避免产生“永远固定负值”的副作用
            if float(min_cheb) <= float(ring_max):
                ring_level = max(0, ring_max - int(min_cheb))
                base = float(getattr(Config, "MONSTER_NEAR_PENALTY_BASE", -0.01))
                exp_base = float(getattr(Config, "MONSTER_NEAR_PENALTY_EXP_BASE", 1.6))
                penalty = base * (exp_base ** ring_level)
                late_start = int(getattr(Config, "MONSTER_NEAR_PENALTY_LATE_START", 500))
                mult = float(getattr(Config, "MONSTER_NEAR_PENALTY_LATE_MULT", 1.0))
                if self.step_no >= late_start:
                    penalty *= mult
                r += penalty

        delta_chest = 0
        if treasure_count > self._last_treasure_count:
            delta_chest = int(treasure_count - self._last_treasure_count)
            safe_t = float(Config.REWARD_SAFE_THREAT_FOR_TREASURE)
            scale = (
                min(1.0, float(threat_l2) / max(safe_t, 0.5))
                ** float(Config.REWARD_TREASURE_THREAT_SCALE_POWER)
            )
            if in_phase1:
                scale *= float(getattr(Config, "REWARD_CHEST_PHASE1_MULT", 1.0))
            else:
                scale *= float(getattr(Config, "REWARD_CHEST_PHASE2_MULT", 0.0))
            r += float(Config.REWARD_PER_TREASURE_COUNT) * float(delta_chest) * scale
            if threat_l2 <= 2:
                r -= float(Config.REWARD_DANGEROUS_PICKUP_PENALTY) * float(delta_chest)

        la = int(last_action)
        if la >= 8 and la < int(Config.ACTION_NUM):
            r += float(getattr(Config, "REWARD_FLASH_SPAM_BASE", -0.12))
            flash_dir = la - 8
            wall_thickness = _flash_wall_thickness_local(map_info, flash_dir)
            wall_policy_start = int(getattr(Config, "FLASH_WALL_POLICY_START", 400))
            strict_start = int(getattr(Config, "FLASH_WALL_STRICT_ONLY_START", 500))
            wall_only_start = int(getattr(Config, "FLASH_WALL_ONLY_START", 400))
            if self.step_no >= wall_policy_start:
                wall_coef = float(getattr(Config, "REWARD_FLASH_WALL_THICKNESS_COEF", 0.0))
                non_wall_pen = float(getattr(Config, "REWARD_FLASH_NON_WALL_PENALTY", -0.06))
                if self.step_no < wall_only_start:
                    wall_coef = float(getattr(Config, "REWARD_FLASH_WALL_THICKNESS_COEF_EARLY", wall_coef))
                    non_wall_pen = float(
                        getattr(Config, "REWARD_FLASH_NON_WALL_PENALTY_EARLY", non_wall_pen)
                    )
                if wall_thickness > 0:
                    r += wall_coef * float(wall_thickness)
                else:
                    if self.step_no >= strict_start:
                        r += float(
                            getattr(
                                Config,
                                "REWARD_FLASH_NON_WALL_PENALTY_STRICT",
                                -0.2,
                            )
                        )
                    else:
                        r += non_wall_pen
            good_d = float(getattr(Config, "REWARD_FLASH_GOOD_ESCAPE_DELTA", 0.18))
            if l2_delta >= good_d:
                r += float(Config.REWARD_FLASH_GOOD_ESCAPE_COEF) * l2_delta
            elif l2_delta > 0:
                r += 0.55 * float(Config.REWARD_FLASH_GOOD_ESCAPE_COEF) * l2_delta
            if (
                l2_delta > 0
                and wall_adj_norm
                >= float(getattr(Config, "REWARD_FLASH_WALL_ADJ_THRESHOLD", 0.45))
            ):
                r += float(Config.REWARD_FLASH_WALL_ESCAPE_COEF) * l2_delta
            early_flash_lim = int(getattr(Config, "REWARD_FLASH_EARLY_PHASE_STEP", 300))
            if self.step_no < early_flash_lim and l2_delta <= 0 and delta_chest <= 0:
                r += float(getattr(Config, "REWARD_FLASH_EARLY_WASTE_EXTRA", 0.0))
            # 穿墙闪后短时生存增益窗口：仅在穿墙且拉开怪距时激活。
            if wall_thickness > 0 and l2_delta > 0:
                self._flash_post_survive_left = int(
                    getattr(Config, "REWARD_FLASH_POST_SURVIVE_WINDOW", 0)
                )

            # 穿墙闪失败：训练侧等价“返还闪现”
            # 判定标准：当前帧相对上帧没有有效位移，或在 400+ 穿墙闪强约束下估计壁厚不足。
            flash_thick_min = int(getattr(Config, "FLASH_WALL_THICKNESS_MIN", 3))
            moved_last_flash = None
            if self._last_hero_pos is not None:
                lx, lz = self._last_hero_pos
                moved_last_flash = abs(hero_x - lx) + abs(hero_z - lz)
            fail_wall = self.step_no >= 400 and wall_thickness < flash_thick_min
            fail_moved = moved_last_flash is not None and moved_last_flash <= 0
            if fail_wall or fail_moved:
                r += float(getattr(Config, "REWARD_FLASH_REFUND_BONUS", 0.0))
        if la >= 8 and delta_chest > 0:
            r += float(Config.REWARD_FLASH_TREASURE_BONUS) * float(delta_chest)

        if self._flash_post_survive_left > 0:
            bonus = float(getattr(Config, "REWARD_FLASH_POST_SURVIVE_STEP_BONUS", 0.0))
            if self.step_no >= 500:
                bonus = float(getattr(Config, "REWARD_FLASH_POST_SURVIVE_STEP_BONUS_500P", bonus))
            r += bonus
            self._flash_post_survive_left -= 1

        # 反等待/反磨蹭：不位移或低位移都给小惩罚，避免等怪靠近再动
        if self._last_hero_pos is not None:
            lx, lz = self._last_hero_pos
            moved = abs(hero_x - lx) + abs(hero_z - lz)
            idle_late_start = int(getattr(Config, "REWARD_IDLE_LATE_START", 400))
            idle_pen = float(getattr(Config, "REWARD_IDLE_STEP_PENALTY", 0.0))
            low_prog_pen = float(getattr(Config, "REWARD_LOW_PROGRESS_PENALTY", 0.0))
            if self.step_no >= idle_late_start:
                idle_pen += float(getattr(Config, "REWARD_IDLE_STEP_PENALTY_LATE", 0.0))
                low_prog_pen += float(getattr(Config, "REWARD_LOW_PROGRESS_PENALTY_LATE", 0.0))
            if moved <= 0:
                r += idle_pen
            elif moved <= 1:
                r += low_prog_pen

        # 反折返：若当前格在“最近若干步”出现过，给小惩罚
        # 目的：减少沿同一条路回退/摆动。
        trail_list = list(self._pos_trail)
        if hero_cell in trail_list and len(trail_list) > 0:
            # 只在危险圈内（怪五格内）惩罚折返，避免误伤你想要的绕圈生存探索。
            ring_max = int(getattr(Config, "MONSTER_RING_MAX_DIST", 5))
            if min_cheb is not None and float(min_cheb) <= float(ring_max) and self.step_no >= 400:
                back_pen = float(getattr(Config, "BACKTRACK_PENALTY", -0.02))
                r += back_pen

        r += float(Config.REWARD_TREASURE_SCORE_COEF) * (
            treasure_score - self._last_treasure_score
        ) / 100.0
        r += float(Config.REWARD_STEP_SCORE_COEF) * (step_score - self._last_step_score)

        if buff_remain > self._last_buff_remaining:
            gain = float(buff_remain - self._last_buff_remaining)
            cap = float(getattr(Config, "REWARD_BUFF_TIME_GAIN_MAX_ONCE", MAX_BUFF_DURATION))
            gain = min(gain, cap)
            r += float(Config.REWARD_BUFF_TIME_GAIN_COEF) * gain
            if self._last_buff_remaining <= 0 and buff_remain > 0:
                r += float(Config.REWARD_BUFF_PICKUP_BONUS)
                ws = int(getattr(Config, "REWARD_SPEEDUP_BUFF_WINDOW_START", 400))
                we = int(getattr(Config, "REWARD_SPEEDUP_BUFF_WINDOW_END", 540))
                if ws <= self.step_no <= we:
                    r += float(getattr(Config, "REWARD_STRATEGIC_BUFF_PICKUP_BONUS", 0))
                # 记录“吃到 buff 的锚点”：优先使用已知 buff 点（buff1/buff2），否则退化为当前英雄格。
                self._post_buff_escape_steps_left = int(
                    getattr(Config, "REWARD_POST_BUFF_ESCAPE_WINDOW", 75)
                )
                if self._buff_sites:
                    ax, az = min(
                        self._buff_sites,
                        key=lambda c: max(abs(hero_x - c[0]), abs(hero_z - c[1])),
                    )
                    self._post_buff_escape_anchor = (int(ax), int(az))
                else:
                    self._post_buff_escape_anchor = (hero_x, hero_z)
                self._last_anchor_cheb = max(
                    abs(hero_x - self._post_buff_escape_anchor[0]),
                    abs(hero_z - self._post_buff_escape_anchor[1]),
                )

        # 500+ 生存导向：吃到 buff 后固定窗口内，奖励逐步远离 buff1/2 区域。
        escape_start = int(getattr(Config, "REWARD_POST_BUFF_ESCAPE_START", 500))
        if (
            self.step_no >= escape_start
            and self._post_buff_escape_steps_left > 0
            and self._post_buff_escape_anchor is not None
        ):
            ax, az = self._post_buff_escape_anchor
            cur_cheb = max(abs(hero_x - ax), abs(hero_z - az))
            delta_away = float(cur_cheb - self._last_anchor_cheb)
            r += (
                float(getattr(Config, "REWARD_POST_BUFF_ESCAPE_DIST_DELTA_COEF", 0.0))
                * delta_away
                / 10.0
            )
            near_th = int(getattr(Config, "REWARD_POST_BUFF_ESCAPE_NEAR_CHEB", 3))
            if cur_cheb <= near_th:
                r += float(getattr(Config, "REWARD_POST_BUFF_ESCAPE_NEAR_PENALTY", 0.0))
            self._last_anchor_cheb = cur_cheb
            self._post_buff_escape_steps_left -= 1

        if (
            self.step_no >= int(getattr(Config, "REWARD_NO_BUFF_LATE_START", 430))
            and buff_remain <= 0
            and chests_cleared
        ):
            r += float(getattr(Config, "REWARD_NO_BUFF_LATE_PENALTY", 0))

        buff_scale = 1.0
        if buff_remain > 5:
            buff_scale = float(Config.REWARD_BUFF_ACTIVE_APPROACH_SCALE)

        chest_mult = 1.0
        if nearest_chest_b <= int(Config.REWARD_PRECISION_NEAR_BUCKET):
            chest_mult = float(Config.REWARD_CHEST_PRECISION_MULT)
        buff_mult = 1.0
        if nearest_buff_b <= int(Config.REWARD_PRECISION_NEAR_BUCKET):
            buff_mult = float(Config.REWARD_BUFF_PRECISION_MULT)
        if not in_phase1:
            buff_mult *= float(getattr(Config, "REWARD_BUFF_PHASE2_MULT", 1.0))
        if (
            self.step_no < int(getattr(Config, "REWARD_EARLY_PHASE_STEP", 450))
            and buff_remain <= 0
            and threat_l2 <= 3
        ):
            buff_mult *= 1.12
        if (
            chests_cleared
            and buff_remain <= 0
            and self.step_no
            >= int(getattr(Config, "REWARD_BUFF_RUSH_APPROACH_START", 400))
        ):
            buff_mult *= float(getattr(Config, "REWARD_BUFF_APPROACH_LATE_MULT", 1.0))

        chest_approach_scale = 1.0
        if delta_chest > 0:
            # 本帧已计入捡箱奖：同步桶，避免 (last−nearest) 仍指向旧箱诱发绕圈
            self._last_nearest_chest_bucket = nearest_chest_b
            self._chest_pickup_cooldown = int(
                getattr(Config, "REWARD_CHEST_POST_PICKUP_COOLDOWN_STEPS", 14)
            )
            chest_approach_scale = 0.0
        elif self._chest_pickup_cooldown > 0:
            chest_approach_scale = float(
                getattr(Config, "REWARD_CHEST_POST_PICKUP_APPROACH_SCALE", 0.12)
            )
            self._chest_pickup_cooldown -= 1

        chest_mult_eff = 1.0 + (chest_mult - 1.0) * chest_approach_scale
        if not in_phase1:
            chest_approach_scale *= float(getattr(Config, "REWARD_CHEST_PHASE2_MULT", 0.0))
        r += (
            float(Config.REWARD_CHEST_BUCKET_APPROACH_COEF)
            * chest_mult_eff
            * chest_approach_scale
            * float(self._last_nearest_chest_bucket - nearest_chest_b)
            / max(MAX_L2_BUCKET, 1.0)
        )
        r += (
            float(Config.REWARD_BUFF_BUCKET_APPROACH_COEF)
            * buff_mult
            * buff_scale
            * float(self._last_nearest_buff_bucket - nearest_buff_b)
            / max(MAX_L2_BUCKET, 1.0)
        )

        # 探索奖励：首次进入新粗网格给小奖励，抑制反复跑旧路径
        g = int(getattr(Config, "REWARD_EXPLORE_GRID_SIZE", 8))
        g = max(2, g)
        cell = (hero_x // g, hero_z // g)
        if cell not in self._visited_cells:
            self._visited_cells.add(cell)
            r += float(getattr(Config, "REWARD_EXPLORE_NEW_CELL", 0.0))

        self._last_threat_l2_bucket = threat_l2
        self._last_treasure_count = treasure_count
        self._last_treasure_score = treasure_score
        self._last_step_score = step_score
        self._last_buff_remaining = buff_remain
        self._last_nearest_chest_bucket = nearest_chest_b
        self._last_nearest_buff_bucket = nearest_buff_b
        self._last_hero_pos = (hero_x, hero_z)

        # 更新最近轨迹（放在最后，避免本帧判断误伤）
        self._pos_trail.append(hero_cell)

        # 虚拟冷却倒计时：每步减 1（若为 0 则不变）
        if self._virtual_flash_cd > 0:
            self._virtual_flash_cd -= 1

        reward = [r]
        return feature, legal_action, reward
