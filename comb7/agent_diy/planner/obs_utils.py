# -*- coding: UTF-8 -*-
"""
从 observation（dict / 对象）中安全取值，字段与协议一致：

- observation: step_no, frame_state(FrameState), env_info(EnvInfo), map_info, legal_act[bool×16]
- FrameState: frame_no, heroes(HeroState), monsters(MonsterState[]), organs(OrganState[])
- HeroState: pos{x,z}, treasure_score, step_score, treasure_collected_count；训练侧另有 buff_remaining_time、
  flash 剩余冷却等字段时一并读取（协议 EnvInfo.flash_cooldown 为冷却「配置值」，勿与英雄当前剩余混淆）
- MonsterState: pos, start_pos, hero_l2_distance(0–5 桶), hero_relative_direction(0–8), speed, monster_interval
- OrganState: sub_type(1 宝箱/2 buff), config_id, status(1 可获取), pos, hero_l2_distance, hero_relative_direction
- EnvInfo: treasures_collected, total_treasure, monster_interval, buff_refresh_time, total_buff, max_step, …
- map_info: 1=可通行，0=障碍物（英雄中心视野栅格）
- legal_act: 0–7 移动，8–15 对应八向闪现
"""

import numpy as np


def _get(obj, key, default=None):
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def get_step_no(obs):
    return int(_get(obs, "step_no", 0) or 0)


def get_frame_state(obs, extra_info=None):
    fs = _get(obs, "frame_state")
    if fs is None and extra_info is not None:
        fs = _get(extra_info, "frame_state")
    return fs


def get_env_info(obs):
    return _get(obs, "env_info")


def get_map_info(obs):
    return _get(obs, "map_info")


def get_legal_act(obs):
    la = _get(obs, "legal_act")
    if la is None:
        la = _get(obs, "legal_action")
    if la is None:
        return [True] * 16
    if hasattr(la, "tolist"):
        la = la.tolist()
    if not la:
        return [True] * 16
    # 环境可能下发合法动作下标列表而非 bool 掩码
    if not isinstance(la[0], (bool, np.bool_)):
        valid = {int(x) for x in la if int(x) < 16}
        return [i in valid for i in range(16)]
    out = [bool(x) for x in la]
    while len(out) < 16:
        out.append(True)
    return out[:16]


def _listify(x):
    if x is None:
        return []
    if isinstance(x, (list, tuple)):
        return list(x)
    return list(x)


def hero_position(frame_state):
    if frame_state is None:
        return None, None
    heroes = _get(frame_state, "heroes")
    if heroes is None:
        return None, None
    if isinstance(heroes, dict):
        h0 = heroes
    else:
        heroes = _listify(heroes)
        if not heroes:
            return None, None
        h0 = heroes[0]
    pos = _get(h0, "pos")
    if pos is None:
        return None, None
    return int(_get(pos, "x", 0)), int(_get(pos, "z", 0))


def hero_buff_remaining(frame_state):
    """加速 buff 剩余持续步数，无则 0。"""
    if frame_state is None:
        return 0
    heroes = _get(frame_state, "heroes")
    if heroes is None:
        return 0
    if isinstance(heroes, dict):
        h0 = heroes
    else:
        heroes = _listify(heroes)
        if not heroes:
            return 0
        h0 = heroes[0]
    v = _get(h0, "buff_remaining_time", 0)
    try:
        return int(float(v or 0))
    except (TypeError, ValueError):
        return 0


def monster_positions(frame_state):
    if frame_state is None:
        return []
    monsters = _listify(_get(frame_state, "monsters"))
    out = []
    for m in monsters:
        pos = _get(m, "pos")
        if pos is None:
            continue
        out.append((int(_get(pos, "x", 0)), int(_get(pos, "z", 0))))
    return out


def monster_pos_and_spawn(frame_state):
    """每只怪 (当前格, 复活/出生格)；用于过滤贴怪或贴复活点的危险宝箱。"""
    if frame_state is None:
        return []
    monsters = _listify(_get(frame_state, "monsters"))
    out = []
    for m in monsters:
        pos = _get(m, "pos")
        if pos is None:
            continue
        px, pz = int(_get(pos, "x", 0)), int(_get(pos, "z", 0))
        sp = _get(m, "start_pos") or _get(m, "reborn_pos") or _get(m, "spawn_pos")
        if sp is None:
            sx, sz = px, pz
        else:
            sx, sz = int(_get(sp, "x", px)), int(_get(sp, "z", pz))
        out.append(((px, pz), (sx, sz)))
    return out


def organs(frame_state):
    if frame_state is None:
        return []
    return _listify(_get(frame_state, "organs"))


def organ_entries(frame_state):
    """OrganState → (sub_type, status, x, z, config_id)，与协议 OrganState 一致。"""
    rows = []
    for o in organs(frame_state):
        st = int(_get(o, "sub_type", 0) or 0)
        status = int(_get(o, "status", 0) or 0)
        pos = _get(o, "pos")
        if pos is None:
            continue
        cid = int(_get(o, "config_id", 0) or 0)
        rows.append(
            (
                st,
                status,
                int(_get(pos, "x", 0)),
                int(_get(pos, "z", 0)),
                cid,
            )
        )
    return rows


def env_int(env_info, key, default):
    if env_info is None:
        return default
    v = _get(env_info, key, default)
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


def resolve_monster_interval(env_info, frame_state, default: int = 300) -> int:
    """monster_interval：优先 EnvInfo；缺失或非正时取第一只怪的 MonsterState.monster_interval（协议）。"""
    if env_info is not None:
        v = _get(env_info, "monster_interval", None)
        if v is not None:
            try:
                iv = int(v)
                if iv > 0:
                    return iv
            except (TypeError, ValueError):
                pass
    monsters = _listify(_get(frame_state, "monsters") if frame_state else None)
    if monsters:
        v = _get(monsters[0], "monster_interval", None)
        if v is not None:
            try:
                iv = int(v)
                if iv > 0:
                    return iv
            except (TypeError, ValueError):
                pass
    return default


def resolve_total_treasure(env_info, default: int = 8) -> int:
    """EnvInfo.total_treasure：地图总宝箱数；缺失或非正时用 default。"""
    if env_info is None:
        return default
    v = _get(env_info, "total_treasure", None)
    if v is None:
        return default
    try:
        n = int(v)
        return n if n > 0 else default
    except (TypeError, ValueError):
        return default


def resolve_treasures_collected(env_info, frame_state, default: int = 0) -> int:
    """已收集宝箱数：优先 EnvInfo.treasures_collected，否则 HeroState.treasure_collected_count。"""
    if env_info is not None:
        v = _get(env_info, "treasures_collected", None)
        if v is not None:
            try:
                return max(0, int(v))
            except (TypeError, ValueError):
                pass
    heroes = _get(frame_state, "heroes") if frame_state else None
    if isinstance(heroes, dict):
        h0 = heroes
    else:
        hl = _listify(heroes)
        h0 = hl[0] if hl else None
    if h0 is None:
        return default
    v = _get(h0, "treasure_collected_count", default)
    try:
        return max(0, int(v))
    except (TypeError, ValueError):
        return default
