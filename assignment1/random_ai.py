"""协议 v1 的随机合法落子基线。

作者：Codex
创建日期：2026-09-29
"""

import random

NAME = "Random"


class GomokuAI:
    """每个实例使用独立随机源，便于实验固定种子。"""

    def __init__(self, player_id, board_size, win_length):
        """接收统一协议的配置。"""
        self.player_id = player_id
        self.board_size = board_size
        self.win_length = win_length
        self.random = random.Random()


    def get_move(self, board, last_opponent_move, time_limit):
        """均匀选择任意空位。"""
        return self.random.choice([(r, c) for r in range(self.board_size)
                                   for c in range(self.board_size) if board[r][c] == 0])
