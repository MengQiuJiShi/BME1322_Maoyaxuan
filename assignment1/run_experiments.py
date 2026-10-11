"""可复现实验：随机基线、自我对战和深度对比，保存逐手原始数据。

作者：Codex
创建日期：2026-09-29
"""

import argparse
import hashlib
import json
import logging
import math
import platform
from pathlib import Path

if __package__:
    from .logging_config import log_metric, setup_logging
    from .main_cli import run_match
else:
    from logging_config import log_metric, setup_logging
    from main_cli import run_match

logger = logging.getLogger(__name__)


def run_experiments(limit=5.0, random_games=40, output=None):
    """两组配置分别至少 20 局执黑、20 局执白对随机 AI，另含自弈与消融。"""
    base = Path(__file__).resolve().parent
    if not math.isfinite(limit) or limit <= 0:
        raise ValueError("time_limit must be finite and positive")
    if random_games < 40 or random_games % 2:
        raise ValueError("Use at least 40 games and an even game count")
    own, random = base / "gomoku_ai.py", base / "random_ai.py"
    destination = (Path(output) if output
                   else base.parent / "validation/experiments.json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    data = {"python": platform.python_version(), "platform": platform.platform(),
            "seed": 20261011, "time_limit": limit, "games": [],
            "ai_sha256": hashlib.sha256(own.read_bytes()).hexdigest(),
            "status": "running"}
    for size, length in ((9, 4), (15, 5)):
        for group, total in (("random", random_games), ("self", 4), ("depth", 6)):
            for index in range(total):
                first_side = 1 + index % 2
                paths = {1: own, 2: own}
                options = {}
                if group == "random":
                    paths[3 - first_side] = random
                if group == "depth":
                    options = {first_side: {"max_depth": 3},
                               3 - first_side: {"max_depth": 1}}
                result = run_match(size, length, limit, paths, quiet=True,
                                   seed=data["seed"] + index, options=options)
                result.update(group=group, first_side=first_side, index=index)
                data["games"].append(result)
                destination.write_text(json.dumps(data, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
                logger.info("Experiment game completed; N=%d K=%d group=%s game=%d/%d "
                            "winner=%s moves=%d outcome=%s", size, length, group,
                            index + 1, total, result["winner"], len(result["moves"]),
                            "win" if result["winner"] else "draw")
                log_metric("experiment_game", board_size=size, win_length=length,
                           group=group, index=index, winner=result["winner"],
                           moves=len(result["moves"]))
                if result["reason"] not in ("连珠获胜", "棋盘已满，和棋"):
                    data["status"] = "failed"
                    destination.write_text(json.dumps(data, ensure_ascii=False,
                                                      indent=2), encoding="utf-8")
                    raise RuntimeError("Experiment stopped on a protocol fault")
    data["status"] = "completed"
    destination.write_text(json.dumps(data, ensure_ascii=False, indent=2),
                           encoding="utf-8")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--time", type=float, default=5.0)
    parser.add_argument("--random-games", type=int, default=40)
    parser.add_argument("--output")
    args = parser.parse_args()
    setup_logging("assignment_experiments", enable_metrics=True)
    run_experiments(args.time, args.random_games, args.output)
