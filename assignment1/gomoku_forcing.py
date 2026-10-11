"""精确判定至多三次己方落子内的强制获胜首步，包含所有防守应手。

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


@dataclass(frozen=True)
class ForcingMoves:
    """假设下一手由 player_id 行棋，按最小保证步数分为互斥的 L1/L2/L3。

    步数只计己方，包含当前落子。终局输入不返回可继续行棋的决胜点。
    未入集合仅表示三步以内不能保证赢，不表示整个对局必败。
    """

    l1_points: frozenset[Coordinate]
    l2_points: frozenset[Coordinate]
    l3_points: frozenset[Coordinate]


def find_forcing_moves(
    board: list[list[int]], player_id: int, win_length: int,
) -> ForcingMoves:
    """判定全部 L1/L2/L3 决胜点，不修改棋盘，不截断防守分支。

    以空位位集表示缺口。L3 检查我方首步后对手所有有效应手：
    对手既不能立即获胜，也不能通过制造反击使我方失去 L1/L2 胜法。
    使用位集更新替代重复递归生成完整棋盘，不依赖棋子数量推断轮次。
    """
    terminal = evaluate_utility(board, player_id, win_length)
    if terminal != "Pass":
        return ForcingMoves(frozenset(), frozenset(), frozenset())
    board_size = len(board)
    empties = sum(
        1 << (row * board_size + col)
        for row in range(board_size) for col in range(board_size)
        if board[row][col] == 0
    )
    own_masks = _hole_masks(board, player_id, win_length, 3)
    enemy_masks = _hole_masks(board, 3 - player_id, win_length, 2)
    l1_bits = _singletons(own_masks)
    l2_bits, l3_bits = 0, 0
    for move in _bits(empties & ~l1_bits):
        level = _classify_move(move, empties, own_masks, enemy_masks)
        if level == 2:
            l2_bits |= move
        elif level == 3:
            l3_bits |= move
    logger.debug("Forcing scan completed; N=%d K=%d player=%d L1=%d L2=%d L3=%d",
                 board_size, win_length, player_id, l1_bits.bit_count(),
                 l2_bits.bit_count(), l3_bits.bit_count())
    return ForcingMoves(*(
        frozenset(divmod(bit.bit_length() - 1, board_size) for bit in _bits(mask))
        for mask in (l1_bits, l2_bits, l3_bits)
    ))


def forcing_level_for_move(
    board: list[list[int]], player_id: int, win_length: int, move: Coordinate,
) -> int | None:
    """只核对一个落点的 L1/L2/L3；None 表示不能保证三步内获胜。"""
    terminal = evaluate_utility(board, player_id, win_length)
    if (not isinstance(move, tuple) or len(move) != 2
            or any(type(value) is not int for value in move)):
        raise TypeError("move 必须是两个整数的坐标元组。")
    row, col = move
    board_size = len(board)
    if not (0 <= row < board_size and 0 <= col < board_size):
        raise ValueError("move 超出棋盘范围。")
    if board[row][col] != 0:
        return None
    if terminal != "Pass":
        return None
    empties = sum(
        1 << (row * board_size + col)
        for row in range(board_size) for col in range(board_size)
        if board[row][col] == 0
    )
    return _classify_move(
        1 << (move[0] * board_size + move[1]), empties,
        _hole_masks(board, player_id, win_length, 3),
        _hole_masks(board, 3 - player_id, win_length, 2),
    )


def _classify_move(
    move: int, empties: int, own_masks: set[int], enemy_masks: set[int],
) -> int | None:
    if move & _singletons(own_masks):
        return 1
    own_after = {holes & ~move for holes in own_masks}
    enemy_after = {holes for holes in enemy_masks if not holes & move}
    if _singletons(enemy_after):
        return None
    if _singletons(own_after).bit_count() >= 2:
        return 2
    if _survives_all_replies(empties & ~move, own_after, enemy_after):
        return 3
    return None


def _hole_masks(
    board: list[list[int]], player_id: int, win_length: int, max_missing: int,
) -> set[int]:
    masks = set()
    board_size = len(board)
    for line in iter_k_lines(board_size, win_length):
        holes = 0
        for row, col in line:
            value = board[row][col]
            if value not in (0, player_id):
                break
            if value == 0:
                holes |= 1 << (row * board_size + col)
        else:
            if 1 <= holes.bit_count() <= max_missing:
                masks.add(holes)
    return masks


def _bits(mask: int):
    while mask:
        bit = mask & -mask
        yield bit
        mask ^= bit


def _singletons(masks: set[int]) -> int:
    result = 0
    for holes in masks:
        if holes.bit_count() == 1:
            result |= holes
    return result


def _two_hole_targets(masks: set[int]) -> dict[int, int]:
    targets: dict[int, int] = {}
    for holes in masks:
        if holes.bit_count() == 2:
            first = holes & -holes
            second = holes ^ first
            targets[first] = targets.get(first, 0) | second
            targets[second] = targets.get(second, 0) | first
    return targets


def _survives_all_replies(
    empties: int, own_masks: set[int], enemy_masks: set[int],
) -> bool:
    winning_bits = _singletons(own_masks)
    forks = {
        move: targets for move, targets in _two_hole_targets(own_masks).items()
        if targets.bit_count() >= 2
    }
    if not forks or not empties:
        return False
    # 三个及以上不同后续决胜点，只能通过占据首步点破坏这条双威胁路线。
    blockers = {
        move: move | (targets if targets.bit_count() == 2 else 0)
        for move, targets in forks.items()
    }
    common_blockers = empties
    for blocked_by in blockers.values():
        common_blockers &= blocked_by
    counterattacks = _two_hole_targets(enemy_masks)
    # 已有一个直接决胜点时，除封堵该点外的应手均让攻击方下一手直接获胜。
    replies = winning_bits if winning_bits else empties
    for reply in _bits(replies):
        enemy_wins_next = counterattacks.get(reply, 0)
        if enemy_wins_next.bit_count() >= 2:
            return False
        if enemy_wins_next:
            # 对手的单威胁必须被封堵，封堵点本身还必须制造己方双威胁。
            blocked_by = blockers.get(enemy_wins_next)
            if blocked_by is None or blocked_by & reply:
                return False
        elif common_blockers & reply:
            return False
    return True
