"""棋局状态和终局管理，供 GUI、CLI 和实验共用。

作者：Codex
创建日期：2026-09-29
"""

from dataclasses import dataclass

if __package__:
    from .gomoku_board import GomokuBoard
    from .gomoku_utility import evaluate_utility
else:
    from gomoku_board import GomokuBoard
    from gomoku_utility import evaluate_utility


@dataclass(frozen=True)
class Turn:
    """一手合法落子及其思考时间。"""

    player: int
    move: tuple[int, int]
    elapsed_seconds: float


class GomokuGame:
    """黑先交替、至少 K 连即胜，无禁手；终局后拒绝继续落子。"""

    def __init__(self, board_size=15, win_length=5):
        """创建指定 N/K 的棋局。"""
        if (type(board_size) is not int or type(win_length) is not int
                or not 3 <= win_length <= board_size):
            raise ValueError("需要 3 <= K <= N。")
        self.board_size = board_size
        self.win_length = win_length
        self.position = GomokuBoard(board_size)
        self.history = []
        self.winner = None
        self.reason = ""


    @property
    def board(self):
        """返回只读用途的棋盘副本。"""
        return self.position.board


    @property
    def current_player(self):
        """当前棋色。"""
        return self.position.current_player


    @property
    def is_over(self):
        """winner=0 为和棋，None 为未结束。"""
        return self.winner is not None


    def play(self, move, elapsed_seconds=0.0):
        """校验落子，更新棋盘并判定终局；失败不改变棋局。"""
        if self.is_over:
            raise ValueError("棋局已结束，请开始新局。")
        player = self.current_player
        board = self.position.place_stone(move, player)
        self.history.append(Turn(player, move, elapsed_seconds))
        value = evaluate_utility(board, player, self.win_length)
        if value != "Pass":
            self.winner = player if value == 1 else 0
            self.reason = "连珠获胜" if self.winner else "棋盘已满，和棋"


    def forfeit(self, player, reason):
        """超时、异常或非法落子时判该方负。"""
        if not self.is_over:
            self.winner = 3 - player
            self.reason = reason
