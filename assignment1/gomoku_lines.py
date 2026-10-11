"""生成不重复的全局 K 连线，供战术证明和潜在线路分析复用。

作者：Codex
创建日期：2026-09-29
"""

from collections.abc import Iterator

DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))
Coordinate = tuple[int, int]


def iter_k_lines(
    board_size: int, win_length: int,
) -> Iterator[tuple[Coordinate, ...]]:
    """枚举所有方向的 K 格连续线，每条物理线一次；参数由调用方验证。"""
    for row in range(board_size):
        for col in range(board_size):
            for row_step, col_step in DIRECTIONS:
                end_row = row + (win_length - 1) * row_step
                end_col = col + (win_length - 1) * col_step
                if 0 <= end_row < board_size and 0 <= end_col < board_size:
                    yield tuple(
                        (row + offset * row_step, col + offset * col_step)
                        for offset in range(win_length)
                    )
