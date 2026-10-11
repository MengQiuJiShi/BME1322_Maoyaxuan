"""统计 L4..ceil(K/2)+1 的直线构造和破坏数量，不判定胜负。

作者：Codex
创建日期：2026-09-29
"""

import logging
from dataclasses import dataclass

if __package__:
    from .gomoku_lines import Coordinate, iter_k_lines
    from .gomoku_utility import evaluate_utility
else:
    from gomoku_lines import Coordinate, iter_k_lines
    from gomoku_utility import evaluate_utility

logger = logging.getLogger(__name__)
FIRST_LEVEL = 4


@dataclass(frozen=True)
class MoveImportance:
    """一个空点在某层构造/破坏的线路数；importance 为两者之和。"""

    move: Coordinate
    level: int
    build_count: int
    break_count: int

    @property
    def importance(self) -> int:
        """返回未归一化的重要性，不表示胜率。"""
        return self.build_count + self.break_count


@dataclass(frozen=True)
class PotentialEvaluation:
    """完整的分层空点统计；未出现的空点/层级计数为零。"""

    max_level: int
    move_levels: tuple[MoveImportance, ...]

    @property
    def move_importance(self) -> dict[Coordinate, int]:
        """返回各层数量之和；分层原始计数同时保留供后续设置权重。"""
        scores: dict[Coordinate, int] = {}
        for item in self.move_levels:
            scores[item.move] = scores.get(item.move, 0) + item.importance
        return scores


def evaluate_potential(
    board: list[list[int]], player_id: int, win_length: int,
) -> PotentialEvaluation:
    """统计每个空点能构造或破坏的 Lm 线路，不修改输入。

    m 从 4 到 ceil(K/2)+1，目标棋子数为 K-m+1。
    构造：落子后无敌子的 K 格线上恰有目标数量的己子。
    破坏：落子前无己子的 K 格线上恰有目标数量的敌子。
    同一物理线跨窗口去重；不同起点的 K 格线分别计数。
    终局返回空统计。已有成败由效用函数确定。
    """
    try:
        terminal = evaluate_utility(board, player_id, win_length)
        max_level = (win_length + 1) // 2 + 1
        if terminal != "Pass" or max_level < FIRST_LEVEL:
            return PotentialEvaluation(max_level, ())
        counts: dict[tuple[Coordinate, int], list[int]] = {}
        for line in iter_k_lines(len(board), win_length):
            own = sum(board[row][col] == player_id for row, col in line)
            enemy = sum(board[row][col] == 3 - player_id for row, col in line)
            if own and enemy:
                continue
            # 构造按落子后的子数归层，破坏按落子前的子数归层。
            build_level = win_length - own
            break_level = win_length - enemy + 1
            for row, col in line:
                if board[row][col] != 0:
                    continue
                if not enemy and FIRST_LEVEL <= build_level <= max_level:
                    counts.setdefault(((row, col), build_level), [0, 0])[0] += 1
                if not own and FIRST_LEVEL <= break_level <= max_level:
                    counts.setdefault(((row, col), break_level), [0, 0])[1] += 1
        records = tuple(
            MoveImportance(move, level, build, blocked)
            for (move, level), (build, blocked) in sorted(counts.items())
        )
        logger.debug("Potential scan completed; N=%d K=%d player=%d records=%d",
                     len(board), win_length, player_id, len(records))
        return PotentialEvaluation(max_level, records)
    except (TypeError, ValueError):
        logger.exception("Potential evaluation failed")
        raise

