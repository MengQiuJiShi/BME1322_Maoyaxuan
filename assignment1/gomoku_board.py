"""保存五子棋棋盘，校验落子并交替行棋。

作者：Codex
创建日期：2026-09-28
"""

import logging

logger = logging.getLogger(__name__)

EMPTY = 0
BLACK = 1
WHITE = 2
DEFAULT_BOARD_SIZE = 15


class GomokuBoard:
    """使用二维列表保存棋盘，坐标从左上角的 (0, 0) 开始。

    新棋盘由黑棋先行。仅成功落子才切换行棋方。
    """

    def __init__(self, board_size: int = DEFAULT_BOARD_SIZE) -> None:
        """创建指定边长的空棋盘。

        Args:
            board_size: 棋盘边长，必须是正整数。

        Raises:
            TypeError: 边长不是整数，包括布尔值。
            ValueError: 边长不是正数。
        """
        if type(board_size) is not int:
            raise TypeError("棋盘边长必须是整数。")
        if board_size <= 0:
            raise ValueError("棋盘边长必须大于 0。")

        self._board_size = board_size
        self._board = [
            [EMPTY for _ in range(board_size)] for _ in range(board_size)
        ]
        self._current_player = BLACK
        logger.info("Board initialized; shape=(%d,%d) next_player=%d",
                    board_size, board_size, BLACK)


    @property
    def board(self) -> list[list[int]]:
        """返回棋盘副本，避免调用方绕过落子检查修改内部棋盘。"""
        return [row.copy() for row in self._board]


    @property
    def current_player(self) -> int:
        """返回当前应当落子的玩家编号：1 为黑棋，2 为白棋。"""
        return self._current_player


    def place_stone(
        self, move: tuple[int, int], player_id: int
    ) -> list[list[int]]:
        """校验并落下一枚棋子，返回更新后的二维列表副本。

        Args:
            move: 从 0 开始的 (row, col) 整数元组。
            player_id: 输入玩家的棋色编号，1 为黑棋，2 为白棋。

        Returns:
            更新后的棋盘，其中 0 为空位，1 为黑棋，2 为白棋。

        Raises:
            TypeError: 玩家编号、坐标类型或元组格式不正确。
            ValueError: 玩家编号无效、未轮到该玩家、坐标越界或位置被占用。
                校验失败不会改变棋盘或行棋方。
        """
        try:
            self._validate_player(player_id)
            self._validate_move(move)
        except (TypeError, ValueError):
            logger.exception(
                "Move rejected; board_size=%d current_player=%d",
                self._board_size, self._current_player,
            )
            raise

        row, col = move
        self._board[row][col] = player_id
        self._current_player = WHITE if player_id == BLACK else BLACK
        logger.debug("Move accepted; row=%d col=%d player=%d next_player=%d",
                     row, col, player_id, self._current_player)
        return self.board


    def _validate_player(self, player_id: int) -> None:
        if type(player_id) is not int:
            raise TypeError("玩家编号必须是整数。")
        if player_id not in (BLACK, WHITE):
            raise ValueError("玩家编号必须为 1（黑棋）或 2（白棋）。")
        if player_id != self._current_player:
            raise ValueError(f"当前轮到玩家 {self._current_player} 落子。")


    def _validate_move(self, move: tuple[int, int]) -> None:
        if not isinstance(move, tuple) or len(move) != 2:
            raise TypeError("落子坐标必须是包含两个整数的 (row, col) 元组。")

        row, col = move
        if type(row) is not int or type(col) is not int:
            raise TypeError("行、列坐标必须是整数。")
        if not (
            0 <= row < self._board_size and 0 <= col < self._board_size
        ):
            raise ValueError(
                f"坐标 {move} 越界，行、列范围为 0 到 {self._board_size - 1}。"
            )
        if self._board[row][col] != EMPTY:
            raise ValueError(f"位置 {move} 已有棋子，不能重复落子。")
