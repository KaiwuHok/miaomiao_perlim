# -*- coding: UTF-8 -*-
"""
状态机 + 每步重规划：风险代价 A*。
buff1_focus_start 前：优先捡箱，顺路可捡 buff（小绕路）；更早拉距撤退；300 步后第二只怪前后省闪、穿墙/拉开再闪。
buff1 窗口与之后逻辑不变（见各 Phase）。
"""
from __future__ import annotations

from collections import deque
from enum import Enum, auto
from typing import Callable, Dict, List, Optional, Set, Tuple

from agent_diy.planner import astar
from agent_diy.planner.astar import DIR_DX, DIR_DZ, flash_landing, path_min_monster_cheb
from agent_diy.planner import obs_utils
from agent_ppo.conf.conf import Config

Coord = Tuple[int, int]
MAP_SIZE = 128
VIEW_HALF = 10

# EnvInfo.total_treasure 缺失时的默认总宝箱数
DEFAULT_TOTAL_TREASURE = 8
# 分阶段策略：0~400 宝箱优先；400+ 生存优先
COLLECT_PHASE_END_STEP = 400
# 宝箱密度打分窗口（切比雪夫半径）
CHEST_DENSITY_RADIUS = 10
# 480+ 进入“优先拿任意可达 buff”窗口（与 env_info 可覆盖）
BUFF1_WINDOW_START = 480
BUFF1_WINDOW_END = 540
# COLLECT 下 buff 相对宝箱多走步数上限（双怪阶段更紧）
BUFF_DETOUR_SINGLE_MONSTER = 32
BUFF_DETOUR_DUAL_MONSTER = 20
# buff1 窗口前：仅顺路捡 buff，绕路更严
BUFF_DETOUR_EARLY_SINGLE = 10
BUFF_DETOUR_EARLY_DUAL = 6
# 接近 speedup 仍未清箱：略放宽顺路 buff
BUFF_DETOUR_EARLY_SINGLE_LATE = 14
BUFF_DETOUR_EARLY_DUAL_LATE = 9
BUFF_DETOUR_EARLY_LATE_FROM_STEP = 420
# 宝箱已齐、未到 buff1 窗口：从该步起优先导航拿加速（应对 ~500 speedup）
PRE_BUFF_SURVIVE_START = 400
BUFF_DISCOVER_START = 400
BUFF_DISCOVER_END = 500
# 宝箱与怪当前格 / 复活格 切比雪夫距离下限（过近视为危险箱，专家不优先捡）
CHEST_MIN_CHEB_TO_MONSTER = 5
CHEST_MIN_CHEB_TO_SPAWN = 3
CHEST_SPAWN_DANGER_RELAX_STEP = 100
# 风险 A* 危险惩罚系数
RISK_SCALE = 10.0
# 路径上任意格到怪的切比雪夫距离下限（2=不在即死 3×3 内）
PATH_MIN_MONSTER_CHEB = 2
RECENT_TRAIL_MAXLEN = 120
# 全图横纵探索：按 x/z 条带统计访问次数，优先去低访问交叉区
DEFAULT_EXPLORE_BAND_NUM = 8
# 500+：把最近轨迹视为临时禁区，强制换线/绕圈（对应怪物追踪近期路径）
POST_500_AVOID_START = 500
POST_500_AVOID_LEN = 50
POST_500_AVOID_RADIUS = 0


class Phase(Enum):
    COLLECT = auto()
    # 宝箱已齐且未到 buff1 窗口：只保命、不追加速点
    EARLY_SURVIVE = auto()
    # 480~540：安全前提下优先拿任意可达 buff
    GRAB_BUFF_WINDOW = auto()
    # 500+ 或窗口结束：buff1/buff2 交替拾取（利用 50 步持续与 ~200 步刷新错开刷生存分）
    BUFF_ROTATE = auto()
    FLEE = auto()


class PathfindingController:
    def __init__(self):
        self.reset()

    def reset(self):
        self._spawn: Optional[Coord] = None
        self._grid: List[List[int]] = [[-1] * MAP_SIZE for _ in range(MAP_SIZE)]
        self._monster_interval = 300
        self._monster_speedup = 500
        self._phase = Phase.COLLECT
        self._prev_step = -1
        # (x,z) -> 最近见到的 config_id，用于稳定区分 buff1 / buff2 刷新点
        self._buff_spawn_cells: Dict[Coord, int] = {}
        self._buff1_site: Optional[Coord] = None
        self._buff2_site: Optional[Coord] = None
        # 拾取后下一目标：True=优先 buff2，False=优先 buff1
        self._next_is_buff2 = False
        self._prev_buff_remain = 0
        self._buff1_start = BUFF1_WINDOW_START
        self._buff1_end = BUFF1_WINDOW_END
        self._recent_trail: deque[Coord] = deque(maxlen=RECENT_TRAIL_MAXLEN)
        self._explore_band_num = max(
            2, int(getattr(Config, "EXPLORE_BAND_NUM", DEFAULT_EXPLORE_BAND_NUM))
        )
        self._explore_overlap_penalty = float(
            getattr(Config, "EXPLORE_OVERLAP_PENALTY_COEF", 1.4)
        )
        self._explore_safety_bonus = float(
            getattr(Config, "EXPLORE_SAFETY_BONUS_COEF", 0.7)
        )
        self._x_band_visit: List[int] = [0] * self._explore_band_num
        self._z_band_visit: List[int] = [0] * self._explore_band_num
        self._cur_step_no = 0
        self._last_hero: Optional[Coord] = None
        self._stall_steps = 0

    def step(self, obs, extra_info=None) -> int:
        step_no = obs_utils.get_step_no(obs)
        if step_no == 0:
            self.reset()
        self._cur_step_no = int(step_no)

        frame_state = obs_utils.get_frame_state(obs, extra_info)
        env_info = obs_utils.get_env_info(obs)
        legal = obs_utils.get_legal_act(obs)
        if len(legal) < 16:
            legal = list(legal) + [False] * (16 - len(legal))

        hx, hz = obs_utils.hero_position(frame_state)
        if hx is None:
            return 0

        if self._spawn is None:
            self._spawn = (hx, hz)
        self._recent_trail.append((hx, hz))
        self._update_explore_bands(hx, hz)
        if self._last_hero == (hx, hz):
            self._stall_steps += 1
        else:
            self._stall_steps = 0
        self._last_hero = (hx, hz)

        self._monster_interval = obs_utils.resolve_monster_interval(
            env_info, frame_state, self._monster_interval
        )
        # 协议未列此键时保留默认（训练配置常见名 monster_speedup）
        self._monster_speedup = obs_utils.env_int(
            env_info, "monster_speedup", self._monster_speedup
        )
        chest_quota = obs_utils.resolve_total_treasure(
            env_info, DEFAULT_TOTAL_TREASURE
        )
        treasures_collected = obs_utils.resolve_treasures_collected(
            env_info, frame_state, 0
        )
        buff_remain = obs_utils.hero_buff_remaining(frame_state)
        prev_br = self._prev_buff_remain

        self._buff1_start = obs_utils.env_int(
            env_info, "buff1_focus_start", BUFF1_WINDOW_START
        )
        self._buff1_end = obs_utils.env_int(
            env_info, "buff1_focus_end", BUFF1_WINDOW_END
        )

        self._prev_step = step_no
        self._merge_map(obs_utils.get_map_info(obs), hx, hz)

        monsters = obs_utils.monster_positions(frame_state)
        monster_ps = obs_utils.monster_pos_and_spawn(frame_state)
        organs = obs_utils.organ_entries(frame_state)
        self._merge_buff_memory_from_organs(organs)

        chests_raw = [(x, z) for st, status, x, z, _ in organs if st == 1 and status == 1]
        chests = self._filter_safe_chests(chests_raw, monster_ps, step_no)
        buffs_avail = [(x, z) for st, status, x, z, _ in organs if st == 2 and status == 1]

        passable = self._passable_fn()
        forbidden = self._monster_forbidden(monsters)
        min_m = self._min_cheb_to_monsters((hx, hz), monsters)

        try:
            if buff_remain > 0 and prev_br <= 0:
                self._on_buff_pickup((hx, hz))

            flee_th = 3
            if step_no < self._buff1_start:
                flee_th = 4
            if min_m <= flee_th:
                self._phase = Phase.FLEE
            elif step_no < COLLECT_PHASE_END_STEP and treasures_collected < chest_quota:
                self._phase = Phase.COLLECT
            elif self._buff1_start <= step_no < self._buff1_end:
                self._phase = Phase.GRAB_BUFF_WINDOW
            elif step_no >= COLLECT_PHASE_END_STEP:
                self._phase = Phase.BUFF_ROTATE
            else:
                self._phase = Phase.EARLY_SURVIVE

            goal = self._pick_goal(
                (hx, hz),
                chests,
                buffs_avail,
                monsters,
                passable,
                forbidden,
                step_no,
                buff_remain,
                treasures_collected,
            )

            if goal is None:
                return self._fallback_action((hx, hz), monsters, legal, passable)

            path = self._route((hx, hz), goal, passable, forbidden, monsters)
            if not path or len(path) < 2:
                return self._fallback_action((hx, hz), monsters, legal, passable)

            walk_dir = astar.first_step_dir((hx, hz), path[1])
            if walk_dir is None:
                return self._fallback_action((hx, hz), monsters, legal, passable)

            # 反回退：避免下一步走回上一格（或最近一格）
            prev_pos: Optional[Coord] = None
            if len(self._recent_trail) >= 2:
                prev_pos = self._recent_trail[-2]
            if prev_pos is not None:
                nx, nz = hx + DIR_DX[walk_dir], hz + DIR_DZ[walk_dir]
                if (nx, nz) == prev_pos:
                    # 在不回退的前提下，优先选“更远离怪”的走法
                    best_d = None
                    best_s = -1e9
                    recent = set(list(self._recent_trail)[-POST_500_AVOID_LEN:])
                    for d in range(8):
                        if not legal[d]:
                            continue
                        mx, mz = hx + DIR_DX[d], hz + DIR_DZ[d]
                        if (mx, mz) == prev_pos:
                            continue
                        if not (0 <= mx < MAP_SIZE and 0 <= mz < MAP_SIZE):
                            continue
                        if not passable(mx, mz):
                            continue
                        if not self._diag_step_clear(hx, hz, mx, mz, passable):
                            continue
                        s = float(self._min_cheb_to_monsters((mx, mz), monsters))
                        if self._cur_step_no >= POST_500_AVOID_START and (mx, mz) in recent:
                            s -= 2.0
                        if s > best_s:
                            best_s = s
                            best_d = d
                    if best_d is not None:
                        walk_dir = int(best_d)

            act = self._maybe_flash(
                (hx, hz),
                goal,
                walk_dir,
                path,
                legal,
                passable,
                forbidden,
                monsters,
                min_m,
                step_no,
            )
            if not legal[act]:
                if legal[walk_dir]:
                    return walk_dir
                return self._first_legal_move(legal)
            # 500+ 且已拿到 buff 时，若连续停滞则强制走换线路径，避免站桩等怪。
            if step_no >= POST_500_AVOID_START and buff_remain > 0 and self._stall_steps >= 2:
                return self._fallback_action((hx, hz), monsters, legal, passable)
            return act
        finally:
            self._prev_buff_remain = buff_remain

    def _route(
        self,
        hero: Coord,
        goal: Coord,
        passable: Callable[[int, int], bool],
        forbidden: Set[Coord],
        monsters: List[Coord],
    ) -> List[Coord]:
        base_forbidden = forbidden
        if self._cur_step_no >= POST_500_AVOID_START and len(self._recent_trail) >= 4:
            base_forbidden = set(base_forbidden)
            # 最近轨迹禁行区：优先禁 last POST_550_AVOID_LEN 个点（可配置半径）
            avoid = list(self._recent_trail)[-POST_500_AVOID_LEN:]
            r = int(POST_500_AVOID_RADIUS)
            for x, z in avoid:
                if r <= 0:
                    if (x, z) != hero and (x, z) != goal:
                        base_forbidden.add((x, z))
                else:
                    for dx in range(-r, r + 1):
                        for dz in range(-r, r + 1):
                            nx, nz = x + dx, z + dz
                            if 0 <= nx < MAP_SIZE and 0 <= nz < MAP_SIZE:
                                if (nx, nz) != hero and (nx, nz) != goal:
                                    base_forbidden.add((nx, nz))

        p = astar.astar_risk(
            hero,
            goal,
            passable,
            base_forbidden,
            monsters,
            risk_scale=RISK_SCALE,
            size=MAP_SIZE,
        )
        # 如果因为禁行区导致不可达，自动放宽一次（减少避免长度）
        if not p and base_forbidden is not forbidden and self._cur_step_no >= POST_500_AVOID_START:
            relaxed = set(forbidden)
            avoid = list(self._recent_trail)[-max(10, POST_500_AVOID_LEN // 2) :]
            for x, z in avoid:
                if (x, z) != hero and (x, z) != goal:
                    relaxed.add((x, z))
            p = astar.astar_risk(
                hero,
                goal,
                passable,
                relaxed,
                monsters,
                risk_scale=RISK_SCALE,
                size=MAP_SIZE,
            )
        if p and path_min_monster_cheb(p, monsters) >= PATH_MIN_MONSTER_CHEB:
            return p
        p0 = astar.astar(hero, goal, passable, forbidden=base_forbidden, size=MAP_SIZE)
        if not p0 and base_forbidden is not forbidden and self._cur_step_no >= POST_500_AVOID_START:
            p0 = astar.astar(hero, goal, passable, forbidden=forbidden, size=MAP_SIZE)
        if p0 and path_min_monster_cheb(p0, monsters) >= PATH_MIN_MONSTER_CHEB:
            return p0
        return p if p else p0

    def _geo_steps(
        self,
        a: Coord,
        b: Coord,
        passable: Callable[[int, int], bool],
        forbidden: Set[Coord],
    ) -> Optional[int]:
        p = astar.astar(a, b, passable, forbidden=forbidden, size=MAP_SIZE)
        if not p:
            return None
        return len(p) - 1

    def _safe_route_len(
        self,
        hero: Coord,
        target: Coord,
        passable: Callable[[int, int], bool],
        forbidden: Set[Coord],
        monsters: List[Coord],
    ) -> Optional[int]:
        p = self._route(hero, target, passable, forbidden, monsters)
        if not p or len(p) < 2:
            return None
        if path_min_monster_cheb(p, monsters) < PATH_MIN_MONSTER_CHEB:
            return None
        return len(p) - 1

    def _route_overlap_recent(self, path: List[Coord]) -> int:
        """路径与近期轨迹重合度（越大越像在走回头路）。"""
        if not path or not self._recent_trail:
            return 0
        recent = set(self._recent_trail)
        return sum(1 for c in path if c in recent)

    def _band_idx(self, v: int) -> int:
        v = max(0, min(MAP_SIZE - 1, int(v)))
        b = int(v * self._explore_band_num / MAP_SIZE)
        return max(0, min(self._explore_band_num - 1, b))

    def _update_explore_bands(self, hx: int, hz: int) -> None:
        self._x_band_visit[self._band_idx(hx)] += 1
        self._z_band_visit[self._band_idx(hz)] += 1

    def _explore_goal(
        self,
        hero: Coord,
        passable: Callable[[int, int], bool],
        forbidden: Set[Coord],
        monsters: List[Coord],
    ) -> Optional[Coord]:
        """横向+纵向联合探索：优先访问次数最少的 x/z 条带交叉区域。"""
        if not self._x_band_visit or not self._z_band_visit:
            return None
        min_x = min(self._x_band_visit)
        min_z = min(self._z_band_visit)
        x_bands = [i for i, c in enumerate(self._x_band_visit) if c == min_x]
        z_bands = [i for i, c in enumerate(self._z_band_visit) if c == min_z]
        cand: List[Coord] = []
        band_w = max(1, MAP_SIZE // self._explore_band_num)
        half = max(2, band_w // 2)
        for xb in x_bands:
            cx = min(MAP_SIZE - 1, xb * band_w + half)
            for zb in z_bands:
                cz = min(MAP_SIZE - 1, zb * band_w + half)
                cand.append((cx, cz))

        best: Optional[Tuple[float, Coord]] = None
        for g in cand:
            p = self._route(hero, g, passable, forbidden, monsters)
            if not p or len(p) < 2:
                continue
            overlap = self._route_overlap_recent(p)
            safe_min = path_min_monster_cheb(p, monsters)
            score = (
                float(len(p))
                + self._explore_overlap_penalty * float(overlap)
                - self._explore_safety_bonus * float(safe_min)
            )
            item = (score, g)
            if best is None or item < best:
                best = item
        return best[1] if best else None

    def _merge_map(self, map_info, hx: int, hz: int):
        if map_info is None:
            return
        try:
            import numpy as np

            if hasattr(map_info, "shape"):
                arr = map_info
                h, w = int(arr.shape[0]), int(arr.shape[1])
                for lz in range(h):
                    for lx in range(w):
                        gx = hx + lx - VIEW_HALF
                        gz = hz + lz - VIEW_HALF
                        if 0 <= gx < MAP_SIZE and 0 <= gz < MAP_SIZE:
                            v = int(arr[lz, lx])
                            # 协议：1=可通行，0=障碍物
                            self._grid[gz][gx] = 1 if v == 1 else 0
                return
        except ImportError:
            pass

        rows = map_info
        for lz, row in enumerate(rows):
            for lx, cell in enumerate(row):
                gx = hx + lx - VIEW_HALF
                gz = hz + lz - VIEW_HALF
                if 0 <= gx < MAP_SIZE and 0 <= gz < MAP_SIZE:
                    v = int(cell)
                    # 协议 map_info：1=可通行，0=障碍物
                    self._grid[gz][gx] = 1 if v == 1 else 0

    def _passable_fn(self) -> Callable[[int, int], bool]:
        g = self._grid

        def fn(x: int, z: int) -> bool:
            if not (0 <= x < MAP_SIZE and 0 <= z < MAP_SIZE):
                return False
            c = g[z][x]
            if c == 0:
                return False
            return True

        return fn

    def _monster_forbidden(self, monsters: List[Coord]) -> Set[Coord]:
        bad: Set[Coord] = set()
        for mx, mz in monsters:
            for dx in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    nx, nz = mx + dx, mz + dz
                    if 0 <= nx < MAP_SIZE and 0 <= nz < MAP_SIZE:
                        bad.add((nx, nz))
        return bad

    @staticmethod
    def _min_cheb_to_monsters(pos: Coord, monsters: List[Coord]) -> int:
        if not monsters:
            return 99
        px, pz = pos
        return min(max(abs(px - mx), abs(pz - mz)) for mx, mz in monsters)

    @staticmethod
    def _cheb(a: Coord, b: Coord) -> int:
        return max(abs(a[0] - b[0]), abs(a[1] - b[1]))

    def _filter_safe_chests(
        self,
        chests: List[Coord],
        monster_ps: List[Tuple[Coord, Coord]],
        step_no: int,
    ) -> List[Coord]:
        if not chests or not monster_ps:
            return chests
        safe: List[Coord] = []
        for c in chests:
            bad = False
            for cur, sp in monster_ps:
                if self._cheb(c, cur) < CHEST_MIN_CHEB_TO_MONSTER:
                    bad = True
                    break
                if (
                    step_no < CHEST_SPAWN_DANGER_RELAX_STEP
                    and self._cheb(c, sp) <= CHEST_MIN_CHEB_TO_SPAWN
                ):
                    bad = True
                    break
            if not bad:
                safe.append(c)
        return safe if safe else chests

    def _chest_order(self, chests: List[Coord]) -> List[Coord]:
        if not chests or self._spawn is None:
            return sorted(chests)
        sx, sz = self._spawn

        def dist2(c):
            dx, dz = c[0] - sx, c[1] - sz
            return dx * dx + dz * dz

        return sorted(chests, key=dist2)

    def _chest_density_score(self, c: Coord, chests: List[Coord]) -> float:
        """局部宝箱密度分：半径内箱越多分越高。"""
        if not chests:
            return 0.0
        cx, cz = c
        cnt = 0
        for ox, oz in chests:
            if max(abs(cx - ox), abs(cz - oz)) <= CHEST_DENSITY_RADIUS:
                cnt += 1
        return float(cnt)

    def _merge_buff_memory_from_organs(self, organs: List[Tuple]) -> None:
        """记录所有见过的加速 organ 格子（刷新前若协议仍带坐标也会更新）。"""
        for st, _status, x, z, cid in organs:
            if int(st) != 2:
                continue
            c: Coord = (int(x), int(z))
            self._buff_spawn_cells[c] = int(cid)
        self._rebuild_buff1_buff2_sites()

    def _rebuild_buff1_buff2_sites(self) -> None:
        if not self._buff_spawn_cells:
            return
        pts = sorted(
            self._buff_spawn_cells.keys(),
            key=lambda p: (self._buff_spawn_cells[p], p[0], p[1]),
        )
        if len(pts) >= 2:
            self._buff1_site, self._buff2_site = pts[0], pts[1]
        else:
            self._buff1_site = pts[0]
            self._buff2_site = None

    def _on_buff_pickup(self, hero: Coord) -> None:
        """根据拾取位置推断下一优先目标（buff2 与 buff1 交替）。"""
        hx, hz = hero
        d1 = self._cheb(hero, self._buff1_site) if self._buff1_site else 99
        d2 = self._cheb(hero, self._buff2_site) if self._buff2_site else 99
        if d1 <= 2 and d1 <= d2:
            self._next_is_buff2 = True
        elif d2 <= 2:
            self._next_is_buff2 = False
        elif self._buff2_site is None:
            self._next_is_buff2 = False
        else:
            self._next_is_buff2 = not self._next_is_buff2

    def _early_survive_goal(
        self,
        hero: Coord,
        buffs_avail: List[Coord],
        buff_remain: int,
        monsters: List[Coord],
        passable: Callable[[int, int], bool],
        forbidden: Set[Coord],
        step_no: int,
    ) -> Optional[Coord]:
        # 400~500：若尚未识别到两个 buff 固定点，优先探索“可能出现 buff 的信息前沿”。
        if (
            BUFF_DISCOVER_START <= step_no <= BUFF_DISCOVER_END
            and len(self._buff_spawn_cells) < 2
        ):
            dg = self._discover_buff_frontier_goal(hero, passable, forbidden, monsters)
            if dg is not None:
                return dg

        if step_no >= PRE_BUFF_SURVIVE_START and buff_remain <= 0:
            bg = self._nearest_reachable_buff(
                hero, buffs_avail, passable, forbidden, monsters
            )
            if bg is not None:
                return bg
            if self._buff1_site is not None:
                if (
                    self._safe_route_len(
                        hero, self._buff1_site, passable, forbidden, monsters
                    )
                    is not None
                ):
                    return self._buff1_site
                p = self._route(hero, self._buff1_site, passable, forbidden, monsters)
                if p and len(p) > 1:
                    return self._buff1_site
        if monsters:
            return self._flee_goal(hero, monsters, passable, forbidden)
        return self._explore_goal(hero, passable, forbidden, monsters)

    def _goal_grab_buff1(
        self,
        hero: Coord,
        buffs_avail: List[Coord],
        buff_remain: int,
        monsters: List[Coord],
        passable: Callable[[int, int], bool],
        forbidden: Set[Coord],
    ) -> Optional[Coord]:
        # 进入窗口时，若还没确认 buff 点位，先做定向探索补全记忆。
        if len(self._buff_spawn_cells) < 2:
            dg = self._discover_buff_frontier_goal(hero, passable, forbidden, monsters)
            if dg is not None:
                return dg

        if buff_remain > 0:
            # 拿到任意 buff 后，直接预跑位到下一目标点
            return self._goal_buff_rotate(
                hero, buffs_avail, buff_remain, monsters, passable, forbidden
            )
        # 480+ 窗口：优先拿“任意可达 buff”，不绑定 buff1。
        bg = self._nearest_reachable_buff(
            hero, buffs_avail, passable, forbidden, monsters
        )
        if bg is not None:
            return bg
        # 若当前帧未观测到激活 buff，回退到记忆点位（buff1/buff2 任一可达即可）
        for site in (self._buff1_site, self._buff2_site):
            if site is None:
                continue
            if self._safe_route_len(hero, site, passable, forbidden, monsters) is not None:
                return site
            p = self._route(hero, site, passable, forbidden, monsters)
            if p and len(p) > 1:
                return site
        eg = self._explore_goal(hero, passable, forbidden, monsters)
        if eg is not None:
            return eg
        return self._flee_goal(hero, monsters, passable, forbidden)

    def _goal_buff_rotate(
        self,
        hero: Coord,
        buffs_avail: List[Coord],
        buff_remain: int,
        monsters: List[Coord],
        passable: Callable[[int, int], bool],
        forbidden: Set[Coord],
    ) -> Optional[Coord]:
        # 400+ 且身上已有 buff：优先跑“大环线”生存，不急着回 buff 点。
        if self._cur_step_no >= COLLECT_PHASE_END_STEP and buff_remain > 0:
            eg = self._explore_goal(hero, passable, forbidden, monsters)
            if eg is not None:
                return eg
            fg = self._flee_goal(hero, monsters, passable, forbidden)
            if fg is not None:
                return fg

        # 无论 buff 是否仍在持续，都优先朝「下一 buff 点」预跑位
        primary = self._buff2_site if self._next_is_buff2 else self._buff1_site
        secondary = self._buff1_site if self._next_is_buff2 else self._buff2_site
        best_target: Optional[Coord] = None
        best_score: Optional[float] = None
        for target in (primary, secondary):
            if target is None:
                continue
            p = self._route(hero, target, passable, forbidden, monsters)
            if not p or len(p) <= 1:
                continue
            overlap = self._route_overlap_recent(p)
            safe_min = path_min_monster_cheb(p, monsters)
            # 500+ 将最近 50 步经过区域视为高危：越重合惩罚越大。
            if self._cur_step_no >= POST_500_AVOID_START:
                overlap_pen = 2.4
                safety_gain = 1.2
            else:
                overlap_pen = 1.6
                safety_gain = 0.9
            # 更短、更安全、且更少重复旧路；倾向形成环形换线
            score = -float(len(p)) - overlap_pen * float(overlap) + safety_gain * float(safe_min)
            if best_target is None or best_score is None or score > best_score:
                best_target = target
                best_score = score
        if best_target is not None:
            return best_target

        bg = self._nearest_reachable_buff(
            hero, buffs_avail, passable, forbidden, monsters
        )
        if bg is not None:
            return bg
        return self._flee_goal(hero, monsters, passable, forbidden)

    def _discover_buff_frontier_goal(
        self,
        hero: Coord,
        passable: Callable[[int, int], bool],
        forbidden: Set[Coord],
        monsters: List[Coord],
    ) -> Optional[Coord]:
        """在已知可通行区中寻找“邻接未知区域”的前沿点，用于探索 buff 点位信息。"""
        hx, hz = hero
        candidates: List[Coord] = []
        # 稀疏扫描，降低开销
        for z in range(0, MAP_SIZE, 2):
            row = self._grid[z]
            for x in range(0, MAP_SIZE, 2):
                if row[x] != 1:
                    continue
                # 前沿定义：本格可通行，且 8 邻域存在未知格
                frontier = False
                for d in range(8):
                    nx, nz = x + DIR_DX[d], z + DIR_DZ[d]
                    if 0 <= nx < MAP_SIZE and 0 <= nz < MAP_SIZE:
                        if self._grid[nz][nx] == -1:
                            frontier = True
                            break
                if frontier:
                    candidates.append((x, z))

        if not candidates:
            return None

        best: Optional[Tuple[float, Coord]] = None
        recent = set(self._recent_trail)
        for g in candidates:
            if g == hero:
                continue
            p = self._route(hero, g, passable, forbidden, monsters)
            if not p or len(p) < 2:
                continue
            # 更偏好：路径可达 + 安全 + 不走回头路 + 有一定探索步长
            overlap = sum(1 for c in p if c in recent)
            safe_min = path_min_monster_cheb(p, monsters)
            score = (
                float(len(p)) * 0.7
                + float(overlap) * 1.6
                - float(safe_min) * 0.8
            )
            # 太近的前沿价值不高，容易抖动
            cheb = max(abs(g[0] - hx), abs(g[1] - hz))
            if cheb < 6:
                score += 3.0
            item = (score, g)
            if best is None or item < best:
                best = item
        return best[1] if best else None

    def _pick_goal(
        self,
        hero: Coord,
        chests: List[Coord],
        buffs_avail: List[Coord],
        monsters: List[Coord],
        passable: Callable[[int, int], bool],
        forbidden: Set[Coord],
        step_no: int,
        buff_remain: int,
        treasures_collected: int,
    ) -> Optional[Coord]:
        if self._phase == Phase.FLEE:
            return self._flee_goal(hero, monsters, passable, forbidden)

        if self._phase == Phase.COLLECT:
            if step_no < self._buff1_start:
                es, ed = BUFF_DETOUR_EARLY_SINGLE, BUFF_DETOUR_EARLY_DUAL
                if step_no >= BUFF_DETOUR_EARLY_LATE_FROM_STEP:
                    es, ed = BUFF_DETOUR_EARLY_SINGLE_LATE, BUFF_DETOUR_EARLY_DUAL_LATE
                return self._pick_collect_with_buff_detour(
                    hero,
                    chests,
                    buffs_avail,
                    monsters,
                    passable,
                    forbidden,
                    step_no,
                    buff_remain,
                    allow_buff=True,
                    buff_detour_single=es,
                    buff_detour_dual=ed,
                )
            return self._pick_collect_with_buff_detour(
                hero,
                chests,
                buffs_avail,
                monsters,
                passable,
                forbidden,
                step_no,
                buff_remain,
                allow_buff=False,
            )

        if self._phase == Phase.EARLY_SURVIVE:
            return self._early_survive_goal(
                hero,
                buffs_avail,
                buff_remain,
                monsters,
                passable,
                forbidden,
                step_no,
            )

        if self._phase == Phase.GRAB_BUFF_WINDOW:
            return self._goal_grab_buff1(
                hero, buffs_avail, buff_remain, monsters, passable, forbidden
            )

        return self._goal_buff_rotate(
            hero, buffs_avail, buff_remain, monsters, passable, forbidden
        )

    def _nearest_reachable_buff(
        self,
        hero: Coord,
        buffs: List[Coord],
        passable: Callable[[int, int], bool],
        forbidden: Set[Coord],
        monsters: List[Coord],
    ) -> Optional[Coord]:
        best: Optional[Tuple[int, Coord]] = None
        for b in buffs:
            plen = self._safe_route_len(hero, b, passable, forbidden, monsters)
            if plen is None:
                continue
            cand = (plen, b)
            if best is None or cand < best:
                best = cand
        return best[1] if best else None

    def _pick_collect_with_buff_detour(
        self,
        hero: Coord,
        chests: List[Coord],
        buffs: List[Coord],
        monsters: List[Coord],
        passable: Callable[[int, int], bool],
        forbidden: Set[Coord],
        step_no: int,
        buff_remain: int,
        allow_buff: bool = True,
        buff_detour_single: Optional[int] = None,
        buff_detour_dual: Optional[int] = None,
    ) -> Optional[Coord]:
        ordered = self._chest_order(chests)
        chest_goal: Optional[Coord] = None
        chest_len: Optional[int] = None
        chest_best_score: Optional[float] = None
        for c in ordered:
            plen = self._safe_route_len(hero, c, passable, forbidden, monsters)
            if plen is not None and plen > 0:
                if step_no < COLLECT_PHASE_END_STEP:
                    # Phase-1：安全前提下优先「高密度 + 近路」宝箱簇
                    density = self._chest_density_score(c, ordered)
                    score = density * 1.8 - float(plen) * 0.22
                    if (
                        chest_goal is None
                        or chest_best_score is None
                        or score > chest_best_score
                    ):
                        chest_goal = c
                        chest_len = plen
                        chest_best_score = score
                else:
                    chest_goal = c
                    chest_len = plen
                    break

        buff_goal: Optional[Coord] = None
        buff_len: Optional[int] = None
        if allow_buff and buffs and buff_remain <= 0:
            scored = []
            for b in buffs:
                g = self._geo_steps(hero, b, passable, forbidden)
                if g is not None:
                    scored.append((g, b))
            scored.sort(key=lambda t: t[0])
            for _, b in scored:
                plen = self._safe_route_len(hero, b, passable, forbidden, monsters)
                if plen is not None and plen > 0:
                    buff_goal = b
                    buff_len = plen
                    break

        if (
            buff_goal is not None
            and buff_len is not None
            and chest_goal is not None
            and chest_len is not None
        ):
            if buff_len <= chest_len:
                return buff_goal
            if buff_detour_single is not None and buff_detour_dual is not None:
                extra = (
                    buff_detour_single
                    if step_no < self._monster_interval
                    else buff_detour_dual
                )
            else:
                extra = (
                    BUFF_DETOUR_SINGLE_MONSTER
                    if step_no < self._monster_interval
                    else BUFF_DETOUR_DUAL_MONSTER
                )
            if buff_len <= chest_len + extra:
                return buff_goal
            return chest_goal

        if chest_goal is not None:
            return chest_goal
        if buff_goal is not None:
            return buff_goal

        for c in ordered:
            p = self._route(hero, c, passable, forbidden, monsters)
            if p and len(p) > 1:
                return c
        if allow_buff and buffs and buff_remain <= 0:
            for b in buffs:
                p = self._route(hero, b, passable, forbidden, monsters)
                if p and len(p) > 1:
                    return b

        eg = self._explore_goal(hero, passable, forbidden, monsters)
        if eg is not None:
            return eg
        return self._flee_goal(hero, monsters, passable, forbidden)

    def _flee_goal(
        self,
        hero: Coord,
        monsters: List[Coord],
        passable: Callable[[int, int], bool],
        forbidden: Set[Coord],
    ) -> Optional[Coord]:
        if not monsters:
            return None

        q = deque([(hero[0], hero[1], 0)])
        visited: Set[Coord] = {(hero[0], hero[1])}
        while q:
            x, z, dist = q.popleft()
            pos = (x, z)
            if self._min_cheb_to_monsters(pos, monsters) >= 5:
                return pos
            if dist >= 28:
                continue
            for d in range(8):
                nx, nz = x + DIR_DX[d], z + DIR_DZ[d]
                if not (0 <= nx < MAP_SIZE and 0 <= nz < MAP_SIZE):
                    continue
                if not passable(nx, nz):
                    continue
                nb = (nx, nz)
                if nb in forbidden:
                    continue
                if not self._diag_step_clear(x, z, nx, nz, passable):
                    continue
                if nb in visited:
                    continue
                visited.add(nb)
                q.append((nx, nz, dist + 1))
        return None

    @staticmethod
    def _flash_ray_crosses_blocked(
        hx: int,
        hz: int,
        land: Coord,
        walk_dir: int,
        passable: Callable[[int, int], bool],
    ) -> bool:
        """闪现射线上是否存在不可通行格（暗示越障/穿墙区）。"""
        dx, dz = DIR_DX[walk_dir], DIR_DZ[walk_dir]
        lx, lz = land
        dist = max(abs(lx - hx), abs(lz - hz))
        if dist <= 1:
            return False
        for k in range(1, dist):
            nx, nz = hx + dx * k, hz + dz * k
            if not (0 <= nx < MAP_SIZE and 0 <= nz < MAP_SIZE):
                return True
            if not passable(nx, nz):
                return True
        return False

    @staticmethod
    def _flash_wall_thickness(
        hx: int,
        hz: int,
        walk_dir: int,
        passable: Callable[[int, int], bool],
    ) -> int:
        """闪现射线上障碍厚度（障碍格计数）。"""
        max_dist = 8 if walk_dir % 2 == 1 else 10
        dx, dz = DIR_DX[walk_dir], DIR_DZ[walk_dir]
        thick = 0
        for k in range(1, max_dist):
            nx, nz = hx + dx * k, hz + dz * k
            if not (0 <= nx < MAP_SIZE and 0 <= nz < MAP_SIZE):
                break
            if not passable(nx, nz):
                thick += 1
        return thick

    @staticmethod
    def _near_wall(hx: int, hz: int, passable: Callable[[int, int], bool]) -> bool:
        for d in range(8):
            nx, nz = hx + DIR_DX[d], hz + DIR_DZ[d]
            if not (0 <= nx < MAP_SIZE and 0 <= nz < MAP_SIZE):
                return True
            if not passable(nx, nz):
                return True
        return False

    def _maybe_flash(
        self,
        hero: Coord,
        goal: Coord,
        walk_dir: int,
        path: List[Coord],
        legal: List[bool],
        passable: Callable[[int, int], bool],
        forbidden: Set[Coord],
        monsters: List[Coord],
        min_m: int,
        step_no: int,
    ) -> int:
        flash_act = 8 + walk_dir
        wall_policy_start = int(getattr(Config, "FLASH_WALL_POLICY_START", 400))
        strict_start = int(getattr(Config, "FLASH_WALL_STRICT_ONLY_START", 500))
        prep_start = int(getattr(Config, "FLASH_WALL_PREP_START", 480))
        flash_thick_min = int(getattr(Config, "FLASH_WALL_THICKNESS_MIN", 4))

        # 紧急闪现仅允许穿墙：近威胁时也必须 wall_thickness>0 才可闪。
        # 目标是在贴脸前优先执行“可拉开距离的穿墙闪”。
        if step_no >= wall_policy_start and min_m <= 2:
            hx, hz = hero
            best_emergency = None
            # 候选: (thickness, escape_gain, post_path_len, dir)
            for d in range(8):
                act = 8 + d
                if not legal[act]:
                    continue
                land = flash_landing(hx, hz, d, passable, MAP_SIZE)
                if land == hero or land in forbidden:
                    continue
                thick = self._flash_wall_thickness(hx, hz, d, passable)
                if thick < 1:
                    continue
                if step_no >= 400 and thick < flash_thick_min:
                    continue
                m0 = self._min_cheb_to_monsters(hero, monsters)
                m1 = self._min_cheb_to_monsters(land, monsters)
                esc = m1 - m0
                if esc < 1:
                    continue
                p_land = self._route(land, goal, passable, forbidden, monsters)
                plen = 1 + (len(p_land) - 1 if p_land else 999)
                cand = (thick, esc, -plen, d)
                if best_emergency is None or cand > best_emergency:
                    best_emergency = cand
            if best_emergency is not None:
                return 8 + best_emergency[3]

        if step_no >= wall_policy_start:
            hx, hz = hero
            near_wall = self._near_wall(hx, hz, passable)
            candidates: List[Tuple[int, int, Coord, int]] = []
            # 候选: (wall_thickness, path_len_after_flash, landing, dir)
            for d in range(8):
                act = 8 + d
                if not legal[act]:
                    continue
                land = flash_landing(hx, hz, d, passable, MAP_SIZE)
                if land == hero or land in forbidden:
                    continue
                thick = self._flash_wall_thickness(hx, hz, d, passable)
                # 用户策略要求：穿墙闪优先且仅允许穿墙闪
                if thick < 1:
                    continue
                if step_no >= 400 and thick < flash_thick_min:
                    continue
                p_land = self._route(land, goal, passable, forbidden, monsters)
                plen = 1 + (len(p_land) - 1 if p_land else 999)
                candidates.append((thick, plen, land, d))

            if candidates and (near_wall or step_no >= prep_start):
                # 先找最薄可穿墙，再在同厚度里选后续路更短的
                positive = [c for c in candidates if c[0] > 0]
                if positive:
                    # 厚度越大代表越“像穿墙换线”，同厚度时走后续路径更短的。
                    max_thick = max(c[0] for c in positive)
                    thick_best = [c for c in positive if c[0] == max_thick]
                    thick_best.sort(key=lambda x: x[1])
                    best_dir = thick_best[0][3]
                    return 8 + best_dir
                if step_no >= strict_start:
                    return walk_dir

        min_path = 3
        if min_m <= 2:
            min_path = 2
        elif step_no < 300 and min_m > 2:
            min_path = 4
        if len(path) < min_path:
            return walk_dir

        land = flash_landing(hero[0], hero[1], walk_dir, passable, MAP_SIZE)
        if land == hero:
            return walk_dir
        if land in forbidden:
            return walk_dir

        m0 = self._min_cheb_to_monsters(hero, monsters)
        m1 = self._min_cheb_to_monsters(land, monsters)
        escape_gain = m1 - m0
        crossed = self._flash_ray_crosses_blocked(
            hero[0], hero[1], land, walk_dir, passable
        )
        # 非穿墙闪一律不放行（满足你的约束）
        if not crossed:
            return walk_dir

        p_land = self._route(land, goal, passable, forbidden, monsters)
        len_walk = len(path) - 1
        len_flash = 1 + (len(p_land) - 1 if p_land else 999)

        dual = step_no >= self._monster_interval
        if step_no < 300:
            allow = (
                min_m <= 2
                or escape_gain >= 2
                or (crossed and escape_gain >= 1)
                or len_flash <= len_walk - 6
            )
        else:
            allow = (
                min_m <= 3
                or escape_gain >= 1
                or crossed
                or (dual and min_m <= 5)
                or len_flash <= len_walk - 4
            )
        if not allow:
            return walk_dir

        margin = 2
        if min_m <= 2:
            margin = 1
        if step_no >= 300 and dual:
            margin = 1
        if len_flash <= len_walk - margin:
            if step_no >= 400:
                cur_thick = self._flash_wall_thickness(hero[0], hero[1], walk_dir, passable)
                if cur_thick < flash_thick_min:
                    return walk_dir
            return flash_act
        return walk_dir

    def _fallback_action(
        self,
        hero: Coord,
        monsters: List[Coord],
        legal: List[bool],
        passable: Callable[[int, int], bool],
    ) -> int:
        hx, hz = hero
        flash_thick_min = int(getattr(Config, "FLASH_WALL_THICKNESS_MIN", 4))
        # 反站桩：若连续停滞，先尝试“可拉开距离的穿墙闪”强制换线。
        if self._stall_steps >= 2:
            best = None
            m0 = self._min_cheb_to_monsters((hx, hz), monsters)
            for d in range(8):
                act = 8 + d
                if not legal[act]:
                    continue
                land = flash_landing(hx, hz, d, passable, MAP_SIZE)
                if land == (hx, hz):
                    continue
                thick = self._flash_wall_thickness(hx, hz, d, passable)
                if thick < 1:
                    continue
                if self._cur_step_no >= 400 and thick < flash_thick_min:
                    continue
                m1 = self._min_cheb_to_monsters(land, monsters)
                esc = m1 - m0
                if esc < 1:
                    continue
                cand = (esc, thick, d)
                if best is None or cand > best:
                    best = cand
            if best is not None:
                return 8 + best[2]

        if not monsters:
            # 无怪时也主动探索：优先走向近期未走过的位置
            recent = set(self._recent_trail)
            best_d = None
            best_s = -10**9
            for d in range(8):
                if not legal[d]:
                    continue
                nx, nz = hx + DIR_DX[d], hz + DIR_DZ[d]
                if not (0 <= nx < MAP_SIZE and 0 <= nz < MAP_SIZE):
                    continue
                if not passable(nx, nz):
                    continue
                if not self._diag_step_clear(hx, hz, nx, nz, passable):
                    continue
                novelty = 1 if (nx, nz) not in recent else -1
                score = novelty * 10 + abs(nx - hx) + abs(nz - hz)
                if score > best_s:
                    best_s = score
                    best_d = d
            if best_d is not None:
                return best_d

        best_d = None
        best_s = -1e9
        recent = set(list(self._recent_trail)[-POST_500_AVOID_LEN:])
        for d in range(8):
            if not legal[d]:
                continue
            nx, nz = hx + DIR_DX[d], hz + DIR_DZ[d]
            if not (0 <= nx < MAP_SIZE and 0 <= nz < MAP_SIZE):
                continue
            if not passable(nx, nz):
                continue
            if not self._diag_step_clear(hx, hz, nx, nz, passable):
                continue
            s = float(self._min_cheb_to_monsters((nx, nz), monsters))
            # 500+ 时强烈规避近期走过区域，避免沿原路被追上。
            if self._cur_step_no >= POST_500_AVOID_START and (nx, nz) in recent:
                s -= 2.0
            if self._cur_step_no >= POST_500_AVOID_START and (nx, nz) not in recent:
                s += 0.8
            if s > best_s:
                best_s = s
                best_d = d
        if best_d is not None:
            return best_d
        return self._first_legal_move(legal)

    @staticmethod
    def _diag_step_clear(
        x0: int, z0: int, x1: int, z1: int, passable: Callable[[int, int], bool]
    ) -> bool:
        if x0 == x1 or z0 == z1:
            return True
        return passable(x1, z0) or passable(x0, z1)

    @staticmethod
    def _first_legal_move(legal: List[bool]) -> int:
        for d in range(16):
            if legal[d]:
                return d
        return 0
