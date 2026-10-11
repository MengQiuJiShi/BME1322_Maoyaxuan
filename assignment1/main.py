"""游戏统一入口：默认 GUI，--cli 启动命令行。

作者：Codex
创建日期：2026-09-29
"""

import argparse
import math
import multiprocessing
from pathlib import Path

if __package__:
    from .logging_config import setup_logging
else:
    from logging_config import setup_logging


def main(argv=None):
    """解析 N/K、模式、AI 路径和限时，启动交互或自动对局。"""
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="广义五子棋 · Gomoku")
    parser.add_argument("--cli", action="store_true", help="命令行；默认 GUI")
    parser.add_argument("--board", type=int, default=15)
    parser.add_argument("--win", type=int, default=5)
    parser.add_argument("--time", type=float, default=5.0)
    parser.add_argument("--mode", choices=("hvh", "hva", "ava"), default="hva")
    parser.add_argument("--human", type=int, choices=(1, 2), default=1)
    parser.add_argument("--black", default=str(base / "gomoku_ai.py"))
    parser.add_argument("--white", default=str(base / "gomoku_ai.py"))
    parser.add_argument("--games", type=int, default=1)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--seed", type=int, default=20260929)
    parser.add_argument("--output", help="CLI 对局 JSON 路径")
    args = parser.parse_args(argv)
    if not 5 <= args.board <= 15 or not 3 <= args.win <= args.board:
        parser.error("需要 5 <= N <= 15 且 3 <= K <= N")
    if not math.isfinite(args.time) or args.time <= 0 or args.games < 1:
        parser.error("时限应为有限正数，对局数至少为 1")
    setup_logging("gomoku_game")
    if args.cli:
        if __package__:
            from .main_cli import run_cli
        else:
            from main_cli import run_cli
        return run_cli(args)
    if __package__:
        from .gui import launch_gui
    else:
        from gui import launch_gui
    launch_gui(args.board, args.win, args.time)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
