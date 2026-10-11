"""Tkinter 棋盘：人人、人机、机机对战与棋谱导出。

作者：Codex
创建日期：2026-09-29
"""

import json
import logging
import sys
import tkinter as tk
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

if __package__:
    from .ai_runner import AiFailure, AiWorker
    from .gomoku_game import GomokuGame
else:
    from ai_runner import AiFailure, AiWorker
    from gomoku_game import GomokuGame

BACKGROUND = "#f3f1eb"
INK = "#203c37"
MODES = ("人机对战", "人人对战", "机机对战")
BOARD_MARGIN = 36
logger = logging.getLogger(__name__)


class GomokuApp:
    """主线程绘图，后台线程等待独立 AI 进程，结果只在主线程落子。"""

    def __init__(self, root, board_size=15, win_length=5, time_limit=5.0):
        """创建界面并默认开始人执黑的对局。"""
        self.root = root
        self.root.tk.call("tk", "scaling", 1.25)
        self.root.title("连珠 · Gomoku")
        self.root.geometry("1050x790")
        self.root.minsize(880, 790)
        self.root.configure(bg=BACKGROUND)
        self.executor = ThreadPoolExecutor(max_workers=2)
        self.workers = {}
        self.future = None
        self.is_closed = False
        self.mode = tk.StringVar(value=MODES[0])
        self.human = tk.StringVar(value="黑棋 · 先手")
        self.size = tk.IntVar(value=board_size)
        self.length = tk.IntVar(value=win_length)
        self.limit = tk.DoubleVar(value=time_limit)
        self.status = tk.StringVar()
        self.detail = tk.StringVar()
        base = Path(__file__).resolve().parent
        self.paths = {1: tk.StringVar(value=str(base / "gomoku_ai.py")),
                      2: tk.StringVar(value=str(base / "gomoku_ai.py"))}
        self._layout()
        self.new_game()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.after(40, self._poll)


    def _layout(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TFrame", background=BACKGROUND)
        style.configure("TLabel", background=BACKGROUND, foreground=INK,
                        font=("Microsoft YaHei UI", 10))
        style.configure("TButton", padding=5, font=("Microsoft YaHei UI", 10))
        frame = ttk.Frame(self.root, padding=22)
        frame.pack(fill="both", expand=True)
        ttk.Label(frame, text="连珠  /  GOMOKU",
                  font=("Microsoft YaHei UI", 23, "bold"))\
            .pack(anchor="w")
        ttk.Label(frame, text="横、竖或斜向连成 K 子即胜 · 黑棋先行 · 坐标从 0 开始")\
            .pack(anchor="w", pady=(5, 18))
        body = ttk.Frame(frame)
        body.pack(fill="both", expand=True)
        self.canvas = tk.Canvas(body, bg="#dfbf88", highlightthickness=0)
        self.canvas.pack(side="left", fill="both", expand=True, padx=(0, 24))
        self.canvas.bind("<Configure>", lambda event: self.draw())
        self.canvas.bind("<Button-1>", self._click)
        panel = ttk.Frame(body, width=250)
        panel.pack(side="right", fill="y")
        panel.pack_propagate(False)
        ttk.Label(panel, textvariable=self.status,
                  font=("Microsoft YaHei UI", 15, "bold"),
                  wraplength=245).pack(anchor="w", pady=(4, 8))
        ttk.Label(panel, textvariable=self.detail, wraplength=245).pack(anchor="w")
        ttk.Separator(panel).pack(fill="x", pady=18)
        ttk.Label(panel, text="对局设置 · 新局时生效").pack(anchor="w", pady=(0, 8))
        ttk.Combobox(panel, textvariable=self.mode, values=MODES, state="readonly")\
            .pack(fill="x", pady=4)
        ttk.Combobox(panel, textvariable=self.human,
                     values=("黑棋 · 先手", "白棋 · 后手"), state="readonly")\
            .pack(fill="x", pady=4)
        for label, variable, lower, upper, increment in (
            ("棋盘边长 N", self.size, 5, 15, 1),
            ("连珠数 K", self.length, 3, 15, 1),
            ("AI 每步秒数", self.limit, 0.1, 30, 0.1),
        ):
            row = ttk.Frame(panel)
            row.pack(fill="x", pady=5)
            ttk.Label(row, text=label).pack(side="left")
            ttk.Spinbox(row, textvariable=variable, from_=lower, to=upper,
                        increment=increment, width=7).pack(side="right")
        for color, label in ((1, "黑方 AI"), (2, "白方 AI")):
            ttk.Label(panel, text=label).pack(anchor="w", pady=(10, 0))
            ttk.Entry(panel, textvariable=self.paths[color]).pack(fill="x", pady=3)
            ttk.Button(panel, text="选择 AI 文件…",
                       command=lambda side=color: self._choose_file(side))\
                .pack(fill="x")
        ttk.Button(panel, text="开始新局", command=self.new_game)\
            .pack(fill="x", pady=(18, 5))
        ttk.Button(panel, text="导出棋谱", command=self.export).pack(fill="x", pady=5)
        ttk.Label(panel, text="最后一手以红点标记\nAI 思考时请稍候", wraplength=245)\
            .pack(anchor="w", pady=14)


    def _choose_file(self, side):
        path = filedialog.askopenfilename(filetypes=[("Python AI", "*.py")])
        if path:
            self.paths[side].set(path)


    def new_game(self):
        """校验设置、释放旧 AI，并开始独立的新棋局。"""
        try:
            size, length, limit = self.size.get(), self.length.get(), self.limit.get()
            if not 5 <= size <= 15 or not 3 <= length <= size or not 0 < limit <= 30:
                raise ValueError("需要 5≤N≤15、3≤K≤N、0<秒数≤30。")
            game = GomokuGame(size, length)
        except (ValueError, tk.TclError) as exc:
            messagebox.showerror("设置有误", str(exc))
            return
        self._stop_workers()
        self.game = game
        self.game_limit = limit
        selected = self.mode.get()
        human_color = 1 if self.human.get().startswith("黑") else 2
        self.humans = {1, 2} if selected == MODES[1] else (
            {human_color} if selected == MODES[0] else set()
        )
        for side in {1, 2} - self.humans:
            self.workers[side] = AiWorker(self.paths[side].get(), side, size, length)
        self.draw()
        self._advance()


    def _geometry(self):
        size = self.game.board_size
        space = min(self.canvas.winfo_width(), self.canvas.winfo_height())
        step = max(1.0, (space - 2*BOARD_MARGIN) / (size - 1))
        left = (self.canvas.winfo_width() - step*(size - 1)) / 2
        top = (self.canvas.winfo_height() - step*(size - 1)) / 2
        return left, top, step


    def draw(self):
        """按窗口尺寸绘制网格、棋子、坐标和最后一手标记。"""
        if not hasattr(self, "game"):
            return
        self.canvas.delete("all")
        left, top, step = self._geometry()
        size = self.game.board_size
        end_x, end_y = left + (size - 1)*step, top + (size - 1)*step
        for index in range(size):
            x, y = left + index*step, top + index*step
            self.canvas.create_line(x, top, x, end_y, fill="#79613c")
            self.canvas.create_line(left, y, end_x, y, fill="#79613c")
            self.canvas.create_text(x, top - 19, text=str(index), fill="#604c32")
            self.canvas.create_text(left - 21, y, text=str(index), fill="#604c32")
        radius = step*0.41
        for row, values in enumerate(self.game.board):
            for col, player in enumerate(values):
                if not player:
                    continue
                x, y = left + col*step, top + row*step
                self.canvas.create_oval(x - radius, y - radius, x + radius, y + radius,
                                        fill="#202827" if player == 1 else "#faf8ef",
                                        outline="#141b19" if player == 1 else "#a89b84",
                                        width=1.5, tags="stone")
        if self.game.history:
            row, col = self.game.history[-1].move
            x, y = left + col*step, top + row*step
            self.canvas.create_oval(x - 3, y - 3, x + 3, y + 3,
                                    fill="#cc624b", outline="", tags="last_move")


    def _click(self, event):
        if self.game.is_over or self.game.current_player not in self.humans:
            return
        left, top, step = self._geometry()
        col, row = round((event.x - left)/step), round((event.y - top)/step)
        if (not 0 <= row < self.game.board_size or not 0 <= col < self.game.board_size
                or abs(event.x - left - col*step) > step*0.45
                or abs(event.y - top - row*step) > step*0.45):
            return
        if self.game.board[row][col]:
            self.detail.set("这里已有棋子，请选择空位。")
            return
        self.game.play((row, col))
        self.draw()
        self._advance()


    def _advance(self):
        if self.game.is_over:
            self.status.set("和棋" if self.game.winner == 0 else
                            ("黑棋获胜" if self.game.winner == 1 else "白棋获胜"))
            self.detail.set(f"{self.game.reason}\n共 {len(self.game.history)} 手")
            return
        side = self.game.current_player
        color = "黑棋" if side == 1 else "白棋"
        self.detail.set(f"第 {len(self.game.history) + 1} 手 · "
                        f"{self.game.board_size}×{self.game.board_size} · "
                        f"{self.game.win_length} 连珠")
        if side in self.humans:
            self.status.set(f"轮到{color}落子")
        else:
            self.status.set(f"{color} AI 思考中…")
            last = self.game.history[-1].move if self.game.history else None
            self.future = self.executor.submit(self.workers[side].get_move,
                                               self.game.board, last, self.game_limit)


    def _poll(self):
        if self.is_closed:
            return
        if self.future is not None and self.future.done():
            future, self.future = self.future, None
            try:
                move, elapsed = future.result()
                self.game.play(move, elapsed)
            except (AiFailure, ValueError, TypeError) as exc:
                self.game.forfeit(self.game.current_player, str(exc))
            self.draw()
            self._advance()
        self.root.after(40, self._poll)


    def export(self):
        """保存当前棋局配置、坐标、用时与结果为 JSON。"""
        path = filedialog.asksaveasfilename(defaultextension=".json",
                                          filetypes=[("棋谱", "*.json")])
        if path:
            data = {"board_size": self.game.board_size,
                    "win_length": self.game.win_length,
                    "winner": self.game.winner, "reason": self.game.reason,
                    "moves": [asdict(turn) for turn in self.game.history]}
            try:
                Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2),
                                      encoding="utf-8")
            except OSError as exc:
                logger.exception("Game export failed")
                messagebox.showerror("导出失败", str(exc))


    def _stop_workers(self):
        self.future = None
        for worker in self.workers.values():
            worker.close()
        self.workers.clear()


    def close(self):
        """关闭窗口并终止 AI，避免遗留后台进程。"""
        self.is_closed = True
        self._stop_workers()
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()


def configure_display():
    """Windows 上使用实际像素，避免高 DPI 下窗口与点击坐标缩放不一致。"""
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)


def launch_gui(board_size=15, win_length=5, time_limit=5.0):
    """独立 GUI 入口。"""
    configure_display()
    root = tk.Tk()
    GomokuApp(root, board_size, win_length, time_limit)
    root.mainloop()


if __name__ == "__main__":
    import multiprocessing
    if __package__:
        from .logging_config import setup_logging
    else:
        from logging_config import setup_logging
    multiprocessing.freeze_support()
    setup_logging("gomoku_gui")
    launch_gui()
