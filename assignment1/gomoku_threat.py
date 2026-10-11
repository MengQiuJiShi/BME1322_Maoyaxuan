"""计算窗口线分数、L1/L2 结构图谱以及经过防守验证的 L2/L3 决胜点。

作者：Codex
创建日期：2026-09-28
"""

import logging
import math
from dataclasses import dataclass

if __package__:
    from .gomoku_board import EMPTY
    from .gomoku_forcing import find_forcing_moves
    from .gomoku_utility import evaluate_utility
else:
    from gomoku_board import EMPTY
    from gomoku_forcing import find_forcing_moves
    from gomoku_utility import evaluate_utility

logger = logging.getLogger(__name__)

Coordinate = tuple[int, int]
ThreatPair = tuple[Coordinate, Coordinate]
DEFAULT_DECAY = 0.5


@dataclass(frozen=True)
class LineEvaluation:
    """一条无敌子的线；坐标均为全局坐标，score=g**missing_count。"""

    coordinates: tuple[Coordinate, ...]
    missing_points: tuple[Coordinate, ...]
    score: float

    @property
    def missing_count(self) -> int:
        """返回距离填满 K 连还缺的己方棋子数。"""
        return len(self.missing_points)


@dataclass(frozen=True)
class WindowEvaluation:
    """一个 K×K 窗口的扫描结果；含敌子的线不进入 lines。"""

    origin: Coordinate
    lines: tuple[LineEvaluation, ...]
    discarded_lines: int

    @property
    def raw_score(self) -> float:
        """返回本窗口有效线分数之和；未归一化，可以大于 1。"""
        return sum(line.score for line in self.lines)


@dataclass(frozen=True)
class ThreatEvaluation:
    """指定棋手的窗口评分、结构图谱及假设下一手由该方行棋的战术结果。

    l1_points 是当前缺一个位置的决胜点集合。
    l2_pairs 的每项是 (落点, 新决胜点)，重复窗口和重复边已去重。
    这里的“新”排除初始 L1；图谱只描述线结构，实战应先检查终局。
    """

    player_id: int
    win_length: int
    decay: float
    windows: tuple[WindowEvaluation, ...]
    l1_points: frozenset[Coordinate]
    l2_pairs: tuple[ThreatPair, ...]
    l2_winning_points: frozenset[Coordinate] = frozenset()
    l3_points: frozenset[Coordinate] = frozenset()

    @property
    def l2_map(self) -> dict[Coordinate, frozenset[Coordinate]]:
        """按落点分组；一个落点对应的全部新决胜点都会保留。"""
        grouped: dict[Coordinate, set[Coordinate]] = {}
        for move, winning_point in self.l2_pairs:
            grouped.setdefault(move, set()).add(winning_point)
        return {move: frozenset(points) for move, points in grouped.items()}


def evaluate_threats(
    board: list[list[int]], player_id: int, win_length: int,
    g: float = DEFAULT_DECAY,
) -> ThreatEvaluation:
    """扫描全部重叠窗口，并模拟 L2 落点以重扫受影响窗口。

    Args:
        board: N×N 二维列表，使用 0/1/2 表示空位/黑棋/白棋，不会被修改。
        player_id: 被分析的一方，1 或 2；分析敌方时传入敌方编号。
        win_length: K，满足 3 <= K <= N。
        g: 有限衰减系数，0 < g < 1，默认 0.5。

    Returns:
        每窗口 2K+2 条线的筛选评分、去重 L1 和有向 L2 图谱。
        空线也遵循 g**K；完整己方连线分数为 1；含敌子的线作废。
        l2_winning_points/l3_points 分别为精确两步/三步强制获胜首步。
        原有 l2_pairs 仍只描述结构，不将窗口分数归一化为全局评价。

    Raises:
        TypeError: 棋盘或参数类型错误。
        ValueError: 棋盘、参数范围错误，或双方同时获胜。
    """
    try:
        evaluate_utility(board, player_id, win_length)
        if type(g) not in (int, float):
            raise TypeError("g 必须是数值。")
        if not 0 < g < 1 or not math.isfinite(g):
            raise ValueError("g 必须满足 0 < g < 1。")
        return _evaluate_windows(board, player_id, win_length, float(g))
    except (TypeError, ValueError):
        logger.exception("Threat evaluation failed")
        raise


def _evaluate_windows(
    board: list[list[int]], player_id: int, win_length: int, g: float,
) -> ThreatEvaluation:
    side = len(board) - win_length + 1
    windows = tuple(
        _scan_window(board, (row, col), player_id, win_length, g)
        for row in range(side) for col in range(side)
    )
    l1_points = frozenset(_points_with_deficit(windows, 1))
    candidates = _points_with_deficit(windows, 2)
    forcing = find_forcing_moves(board, player_id, win_length)
    result = ThreatEvaluation(
        player_id, win_length, g, windows, l1_points,
        _build_l2(board, candidates, l1_points, (player_id, win_length, g)),
        forcing.l2_points, forcing.l3_points,
    )
    logger.debug(
        "Threat scan completed; N=%d K=%d player=%d g=%.4f windows=%d "
        "L1_points=%d L2_candidates=%d L2_edges=%d",
        len(board), win_length, player_id, g, len(windows), len(l1_points),
        len(candidates), len(result.l2_pairs),
    )
    return result


def _window_lines(
    origin: Coordinate, win_length: int,
) -> tuple[tuple[Coordinate, ...], ...]:
    row, col = origin
    lines = [
        tuple((row + offset, col + index) for index in range(win_length))
        for offset in range(win_length)
    ]
    lines.extend(
        tuple((row + index, col + offset) for index in range(win_length))
        for offset in range(win_length)
    )
    lines.append(tuple((row + index, col + index) for index in range(win_length)))
    lines.append(tuple(
        (row + index, col + win_length - 1 - index) for index in range(win_length)
    ))
    return tuple(lines)


def _scan_window(
    board: list[list[int]], origin: Coordinate, player_id: int,
    win_length: int, g: float,
) -> WindowEvaluation:
    valid_lines = []
    discarded_lines = 0
    for coordinates in _window_lines(origin, win_length):
        if any(board[row][col] not in (EMPTY, player_id) for row, col in coordinates):
            discarded_lines += 1
            continue
        missing = tuple(
            (row, col) for row, col in coordinates if board[row][col] == EMPTY
        )
        valid_lines.append(LineEvaluation(coordinates, missing, g**len(missing)))
    return WindowEvaluation(origin, tuple(valid_lines), discarded_lines)


def _points_with_deficit(
    windows: tuple[WindowEvaluation, ...], deficit: int,
) -> set[Coordinate]:
    return {
        point
        for window in windows for line in window.lines
        if line.missing_count == deficit
        for point in line.missing_points
    }


def _affected_origins(
    move: Coordinate, board_size: int, win_length: int,
) -> tuple[Coordinate, ...]:
    row, col = move
    # 只有包含落点的窗口会变化；其左上角距落点最多 K-1 格。
    top_start = max(0, row - win_length + 1)
    top_stop = min(row, board_size - win_length) + 1
    left_start = max(0, col - win_length + 1)
    left_stop = min(col, board_size - win_length) + 1
    return tuple(
        (top, left)
        for top in range(top_start, top_stop)
        for left in range(left_start, left_stop)
    )


def _build_l2(
    board: list[list[int]], candidates: set[Coordinate],
    initial_l1: frozenset[Coordinate], parameters: tuple[int, int, float],
) -> tuple[ThreatPair, ...]:
    player_id, win_length, g = parameters
    working_board = [row.copy() for row in board]
    pairs = set()
    for move in sorted(candidates):
        row, col = move
        working_board[row][col] = player_id
        try:
            rescanned = tuple(
                _scan_window(working_board, origin, player_id, win_length, g)
                for origin in _affected_origins(move, len(board), win_length)
            )
            new_points = _points_with_deficit(rescanned, 1) - initial_l1
            pairs.update((move, point) for point in new_points)
        finally:
            working_board[row][col] = EMPTY
    return tuple(sorted(pairs))
