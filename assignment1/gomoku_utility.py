"""判断广义五子棋终局，并从指定玩家视角返回效用。

作者：Codex
创建日期：2026-09-28
"""

import logging
from typing import Literal

# 直接运行文件时没有包上下文，需要从同级目录导入。
if __package__:
    from .gomoku_board import BLACK, EMPTY, WHITE
else:
    from gomoku_board import BLACK, EMPTY, WHITE

logger = logging.getLogger(__name__)

DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))
MIN_WIN_LENGTH = 3


def evaluate_utility(
    board: list[list[int]], player_id: int, win_length: int
) -> Literal[-1, 0, 1, "Pass"]:
    """判断终局，并返回我方视角的效用；不会修改输入棋盘。

    Args:
        board: 非空 N × N 二维列表，元素为 0（空）、1（黑）、2（白）。
        player_id: 我方编号，1 为黑棋，2 为白棋，与当前行棋方无关。
        win_length: 获胜所需连珠数 K，满足 3 <= K <= N。

    Returns:
        我方连成 K 子及以上返回整数 1，对方连成返回整数 -1。
        棋盘已满且无人获胜返回整数 0，否则返回字符串 "Pass"。

    Raises:
        TypeError: 棋盘、棋子或参数类型错误。
        ValueError: 棋盘形状、棋子值或参数范围错误，或双方同时获胜。
            本函数不验证完整落子历史或双方棋子数量。
    """
    _validate_input(board, player_id, win_length)
    winners = _find_winners(board, win_length)
    if len(winners) > 1:
        raise ValueError("双方同时连珠，棋盘不是合法的对局状态。")
    if winners:
        value = 1 if player_id in winners else -1
        logger.debug("Terminal win; board_size=%d K=%d player=%d utility=%d",
                     len(board), win_length, player_id, value)
        return value

    # 最后一手可能同时填满棋盘并获胜，因此必须先检查胜负。
    if all(cell != EMPTY for row in board for cell in row):
        logger.debug("Terminal draw; board_size=%d K=%d utility=0",
                     len(board), win_length)
        return 0
    return "Pass"


def _validate_input(
    board: list[list[int]], player_id: int, win_length: int
) -> None:
    if not isinstance(board, list):
        raise TypeError("棋盘必须是二维列表。")
    if not board:
        raise ValueError("棋盘不能为空。")

    board_size = len(board)
    for row in board:
        if not isinstance(row, list):
            raise TypeError("棋盘的每一行必须是列表。")
        if len(row) != board_size:
            raise ValueError("棋盘必须是 N × N 的正方形。")
        for cell in row:
            if type(cell) is not int:
                raise TypeError("棋盘元素必须是整数。")
            if cell not in (EMPTY, BLACK, WHITE):
                raise ValueError("棋盘元素只能是 0、1 或 2。")

    if type(player_id) is not int or type(win_length) is not int:
        raise TypeError("玩家编号和连珠数必须是整数。")
    if player_id not in (BLACK, WHITE):
        raise ValueError("玩家编号必须为 1（黑棋）或 2（白棋）。")
    if not MIN_WIN_LENGTH <= win_length <= board_size:
        raise ValueError("连珠数必须满足 3 <= K <= 棋盘边长。")


def _find_winners(board: list[list[int]], win_length: int) -> set[int]:
    board_size = len(board)
    winners = set()
    for row in range(board_size):
        for col in range(board_size):
            player_id = board[row][col]
            if player_id == EMPTY:
                continue
            for row_step, col_step in DIRECTIONS:
                end_row = row + (win_length - 1) * row_step
                end_col = col + (win_length - 1) * col_step
                if not (0 <= end_row < board_size and 0 <= end_col < board_size):
                    continue

                # 长连中也包含长度为 K 的窗口，符合长连同样判胜的规则。
                if all(
                    board[row + offset * row_step][col + offset * col_step]
                    == player_id
                    for offset in range(win_length)
                ):
                    winners.add(player_id)
    return winners
