"""三种模式的命令行对局和可复用的 AI 比赛执行器。

作者：Codex
创建日期：2026-09-29
"""

import json
import sys
from dataclasses import asdict
from pathlib import Path

if __package__:
    from .ai_runner import AiFailure, AiWorker
    from .gomoku_game import GomokuGame
else:
    from ai_runner import AiFailure, AiWorker
    from gomoku_game import GomokuGame

BASE = Path(__file__).resolve().parent


def display(game):
    """CLI 棋盘输出属于交互界面，业务日志另走 logging。"""
    symbols = ".XO"
    rows = ["    " + " ".join(f"{col:2}" for col in range(game.board_size))]
    rows.extend(f"{row:2}  " + " ".join(f" {symbols[value]}" for value in values)
                for row, values in enumerate(game.board))
    sys.stdout.write("\n".join(rows) + "\n")


def run_match(size, length, limit, paths, *, humans=(), quiet=True,
              seed=0, options=None):
    """运行完整一局；超时/异常/非法落子均判负，返回可复盘记录。"""
    game = GomokuGame(size, length)
    workers = {}
    options = options or {}
    try:
        for side in (1, 2):
            if side not in humans:
                workers[side] = AiWorker(paths[side], side, size, length,
                                         seed + side, options.get(side))
        while not game.is_over:
            side = game.current_player
            if not quiet:
                display(game)
            if side in humans:
                try:
                    text = input(f"{'黑' if side == 1 else '白'}方 row col（q 退出）：")
                    if text.strip().lower() == "q":
                        game.forfeit(side, "玩家退出")
                        break
                    move = tuple(int(value) for value in text.replace(",", " ").split())
                    game.play(move)
                except (ValueError, TypeError) as exc:
                    sys.stdout.write(str(exc) + "\n")
                    continue
                except EOFError:
                    game.forfeit(side, "输入已结束")
            else:
                try:
                    last = game.history[-1].move if game.history else None
                    move, elapsed = workers[side].get_move(game.board, last, limit)
                    game.play(move, elapsed)
                except (AiFailure, ValueError, TypeError) as exc:
                    game.forfeit(side, str(exc))
        if not quiet:
            display(game)
        return {"board_size": size, "win_length": length, "time_limit": limit,
                "winner": game.winner, "reason": game.reason,
                "moves": [asdict(turn) for turn in game.history]}
    finally:
        for worker in workers.values():
            worker.close()


def run_cli(args):
    """按统一入口的参数运行，机机多局交换两个 AI 的先后手。"""
    humans = {1, 2} if args.mode == "hvh" else (
        {args.human} if args.mode == "hva" else set()
    )
    results = []
    for index in range(args.games):
        paths = {1: args.black, 2: args.white}
        if args.mode == "ava" and index % 2:
            paths = {1: args.white, 2: args.black}
        result = run_match(args.board, args.win, args.time, paths,
                           humans=humans, quiet=args.quiet, seed=args.seed + index)
        result["game"] = index + 1
        result["swapped"] = bool(args.mode == "ava" and index % 2)
        results.append(result)
        sys.stdout.write(f"局 {index + 1}: winner={result['winner']} "
                         f"moves={len(result['moves'])} {result['reason']}\n")
    if args.output:
        Path(args.output).write_text(json.dumps(results, ensure_ascii=False, indent=2),
                                    encoding="utf-8")
    return results


if __name__ == "__main__":
    if __package__:
        from .main import main
    else:
        from main import main
    main(["--cli", *sys.argv[1:]])
