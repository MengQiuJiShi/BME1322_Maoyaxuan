"""双击启动 GUI，无控制台窗口。

作者：Codex
创建日期：2026-09-29
"""

import multiprocessing

from main import main

if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
