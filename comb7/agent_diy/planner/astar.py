# -*- coding: UTF-8 -*-
"""八连通栅格 A*，代价：直线 1、斜向 √2（整数近似 10 / 14）。"""
from __future__ import annotations

import heapq
import math
from typing import Callable, List, Optional, Set, Tuple

Coord = Tuple[int, int]

# 动作 0-7：东、东北、北、西北、西、西南、南、东南（x 右为正，z 下为正）
DIR_DX = (1, 1, 0, -1, -1, -1, 0, 1)
DIR_DZ = (0, -1, -1, -1, 0, 1, 1, 1)
COST_ORTHO = 10
COST_DIAG = 14


def _octile_heuristic(ax: int, az: int, bx: int, bz: int) -> float:
    dx, dz = abs(ax - bx), abs(az - bz)
    if dx > dz:
        dx, dz = dz, dx
    return COST_DIAG * dx + COST_ORTHO * (dz - dx)


def astar(
    start: Coord,
    goal: Coord,
    passable: Callable[[int, int], bool],
    forbidden: Optional[Set[Coord]] = None,
    size: int = 128,
) -> List[Coord]:
    """
    从 start 到 goal 的最短路（含起点、终点）。不可达返回 []。
    forbidden：禁止踏入的格（如怪周围危险区）。
    """
    sx, sz = start
    gx, gz = goal
    if not (0 <= sx < size and 0 <= sz < size):
        return []
    if not (0 <= gx < size and 0 <= gz < size):
        return []
    if not passable(gx, gz):
        return []
    forbidden = forbidden or set()
    if start in forbidden or goal in forbidden:
        # 仍允许 goal 在 forbidden？通常不应；调用方负责
        pass

    if start == goal:
        return [start]

    def h(x: int, z: int) -> float:
        return _octile_heuristic(x, z, gx, gz)

    open_heap: List[Tuple[float, int, int, float]] = []
    heapq.heappush(open_heap, (h(sx, sz), sx, sz, 0.0))
    came: dict[Coord, Optional[Coord]] = {start: None}
    g_score: dict[Coord, float] = {start: 0.0}

    def diag_clear(x0: int, z0: int, x1: int, z1: int) -> bool:
        """斜向移动时两邻边至少一条可通行（与环境规则一致）。"""
        if x0 == x1 or z0 == z1:
            return True
        return passable(x1, z0) or passable(x0, z1)

    while open_heap:
        _, x, z, _ = heapq.heappop(open_heap)
        cur = (x, z)
        if cur == goal:
            path = [cur]
            p = came[cur]
            while p is not None:
                path.append(p)
                p = came[p]
            path.reverse()
            return path
        cg = g_score[cur]
        for d in range(8):
            nx, nz = x + DIR_DX[d], z + DIR_DZ[d]
            if not (0 <= nx < size and 0 <= nz < size):
                continue
            if not passable(nx, nz):
                continue
            if not diag_clear(x, z, nx, nz):
                continue
            nb = (nx, nz)
            if nb in forbidden:
                continue
            step_cost = COST_DIAG if d % 2 == 1 else COST_ORTHO
            ng = cg + step_cost
            if ng < g_score.get(nb, math.inf):
                came[nb] = cur
                g_score[nb] = ng
                f = ng + h(nx, nz)
                heapq.heappush(open_heap, (f, nx, nz, ng))

    return []


def _cell_danger(nx: int, nz: int, monsters: List[Coord], scale: float) -> float:
    """越靠近怪额外代价越大（切比雪夫距离 2 起惩罚）；≤1 应由 forbidden 挡掉。"""
    if not monsters:
        return 0.0
    m = min(max(abs(nx - mx), abs(nz - mz)) for mx, mz in monsters)
    if m <= 1:
        return scale * 50.0
    return float(max(0, 6 - m)) * scale


def astar_risk(
    start: Coord,
    goal: Coord,
    passable: Callable[[int, int], bool],
    forbidden: Optional[Set[Coord]],
    monsters: List[Coord],
    risk_scale: float = 10.0,
    size: int = 128,
) -> List[Coord]:
    """
    带风险代价的 A*：每步代价 = 几何步长 + 落脚点危险度。
    启发式仍用八向 octile（可非可纳，但便于绕开怪）。
    """
    sx, sz = start
    gx, gz = goal
    if not (0 <= sx < size and 0 <= sz < size):
        return []
    if not (0 <= gx < size and 0 <= gz < size):
        return []
    if not passable(gx, gz):
        return []
    forbidden = forbidden or set()
    if start == goal:
        return [start]

    def h(x: int, z: int) -> float:
        return _octile_heuristic(x, z, gx, gz)

    open_heap: List[Tuple[float, int, int, float]] = []
    heapq.heappush(open_heap, (h(sx, sz), sx, sz, 0.0))
    came: dict[Coord, Optional[Coord]] = {start: None}
    g_score: dict[Coord, float] = {start: 0.0}

    def diag_clear(x0: int, z0: int, x1: int, z1: int) -> bool:
        if x0 == x1 or z0 == z1:
            return True
        return passable(x1, z0) or passable(x0, z1)

    while open_heap:
        _, x, z, _ = heapq.heappop(open_heap)
        cur = (x, z)
        if cur == goal:
            path = [cur]
            p = came[cur]
            while p is not None:
                path.append(p)
                p = came[p]
            path.reverse()
            return path
        cg = g_score[cur]
        for d in range(8):
            nx, nz = x + DIR_DX[d], z + DIR_DZ[d]
            if not (0 <= nx < size and 0 <= nz < size):
                continue
            if not passable(nx, nz):
                continue
            if not diag_clear(x, z, nx, nz):
                continue
            nb = (nx, nz)
            if nb in forbidden:
                continue
            step_cost = (COST_DIAG if d % 2 == 1 else COST_ORTHO) + _cell_danger(
                nx, nz, monsters, risk_scale
            )
            ng = cg + step_cost
            if ng < g_score.get(nb, math.inf):
                came[nb] = cur
                g_score[nb] = ng
                f = ng + h(nx, nz)
                heapq.heappush(open_heap, (f, nx, nz, ng))

    return []


def path_min_monster_cheb(path: List[Coord], monsters: List[Coord]) -> int:
    """路径上各格到最近怪的切比雪夫距离的最小值；无怪返回 99。"""
    if not path or not monsters:
        return 99
    best = 99
    for x, z in path:
        m = min(max(abs(x - mx), abs(z - mz)) for mx, mz in monsters)
        best = min(best, m)
    return best


def first_step_dir(from_pos: Coord, to_pos: Coord) -> Optional[int]:
    """from_pos 走一步八邻接到 to_pos 的方向索引，若不相邻则 None。"""
    fx, fz = from_pos
    tx, tz = to_pos
    dx, dz = tx - fx, tz - fz
    for d in range(8):
        if DIR_DX[d] == dx and DIR_DZ[d] == dz:
            return d
    return None


def flash_landing(
    x: int,
    z: int,
    direction: int,
    passable: Callable[[int, int], bool],
    size: int = 128,
) -> Coord:
    """
    与环境一致：从远到近找最远可通行格；全不可通则返回原地。
    正交 10 格，斜向 8 格。
    """
    max_dist = 8 if direction % 2 == 1 else 10
    dx, dz = DIR_DX[direction], DIR_DZ[direction]
    last_clear: Coord = (x, z)
    for k in range(max_dist, 0, -1):
        nx, nz = x + dx * k, z + dz * k
        if 0 <= nx < size and 0 <= nz < size and passable(nx, nz):
            # 路径上宝箱环境会自动捡，这里只关心落脚点可走
            last_clear = (nx, nz)
            return last_clear
    return (x, z)
