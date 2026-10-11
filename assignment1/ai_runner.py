"""隔离 AI 文件加载和调用，跨平台进程超时可终止。

作者：Codex
创建日期：2026-09-29
"""

import importlib.util
import logging
import multiprocessing
import sys
import time
import traceback
from pathlib import Path

logger = logging.getLogger(__name__)
STARTUP_TIMEOUT = 15.0


class AiFailure(RuntimeError):
    """AI 超时、崩溃或违反只读约定。"""


def load_ai(path, player, size, length):
    """按文件路径加载协议类；支持同目录辅助模块。"""
    path = Path(path).resolve()
    name = "gomoku_external_" + str(player)
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError("Cannot load AI file")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    sys.path.insert(0, str(path.parent))
    try:
        spec.loader.exec_module(module)
        return module.GomokuAI(player, size, length)
    finally:
        sys.path.pop(0)


def _serve(connection, path, player, size, length, seed, options):
    try:
        ai = load_ai(path, player, size, length)
        if seed is not None and hasattr(ai, "random"):
            ai.random.seed(seed)
        for key, value in options.items():
            setattr(ai, key, value)
        connection.send(("ready", None, 0.0))
        while True:
            request = connection.recv()
            if request is None:
                break
            board, last, limit = request
            before = [row.copy() for row in board]
            start = time.perf_counter()
            move = ai.get_move(board, last, limit)
            elapsed = time.perf_counter() - start
            if board != before:
                raise ValueError("AI modified the input board")
            connection.send(("move", move, elapsed))
    except (EOFError, BrokenPipeError):
        pass
    except Exception:
        # 外部插件可以抛出任意异常，边界统一转为判负并保留堆栈。
        try:
            connection.send(("error", traceback.format_exc(), 0.0))
        except (OSError, EOFError):
            pass
    finally:
        connection.close()


class AiWorker:
    """每局一个持久 AI 子进程，加载失败和超时均可判负。"""

    def __init__(self, path, player, size, length, seed=None, options=None):
        """启动子进程；构造与导入时间不计入 get_move 时限。"""
        context = multiprocessing.get_context("spawn")
        self.connection, child = context.Pipe()
        self.process = context.Process(target=_serve, args=(
            child, str(Path(path).resolve()), player, size, length, seed, options or {}
        ), daemon=True)
        self.process.start()
        child.close()
        self.is_ready = False


    def get_move(self, board, last, limit):
        """阻塞等待一次落子，超时结束子进程；供后台线程或 CLI 调用。"""
        try:
            if not self.is_ready:
                if not self.connection.poll(STARTUP_TIMEOUT):
                    raise AiFailure("AI 初始化超时")
                state, payload, _ = self.connection.recv()
                if state != "ready":
                    logger.error("AI initialization failed; traceback=%s", payload)
                    raise AiFailure("AI 初始化异常")
                self.is_ready = True
            self.connection.send((board, last, limit))
            if not self.connection.poll(limit):
                raise AiFailure("AI 超时")
            state, payload, elapsed = self.connection.recv()
            if state != "move":
                logger.error("AI execution failed; traceback=%s", payload)
                raise AiFailure("AI 运行异常或修改输入棋盘")
            if elapsed > limit:
                raise AiFailure("AI 超时")
            return payload, elapsed
        except (EOFError, OSError) as exc:
            raise AiFailure("AI 进程意外退出") from exc
        finally:
            if sys.exc_info()[0] is not None:
                self.close()


    def close(self):
        """结束进程并释放管道；可重复调用。"""
        if self.process.is_alive():
            self.process.terminate()
        self.process.join(timeout=0.2)
        self.connection.close()
