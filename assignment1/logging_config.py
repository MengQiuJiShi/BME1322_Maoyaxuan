"""集中配置带脱敏、滚动文件和结构化实验指标的项目日志。

作者：Codex
创建日期：2026-09-28
"""

import json
import logging
import re
import sys
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path

LOG_DIR = Path(__file__).resolve().parents[1] / "logs"
LOG_FORMAT = (
    "%(asctime)s | %(levelname)-8s | %(name)s:%(funcName)s:%(lineno)d | %(message)s"
)
MAX_LOG_BYTES = 100 * 1024 * 1024
LOG_BACKUPS = 5
METRICS_LOGGER_NAME = "gomoku.metrics"
HANDLER_PREFIX = "gomoku."


def redact_text(text: str) -> str:
    """隐去路径中的用户目录名；对消息、异常堆栈及 JSON 内容统一处理。"""
    text = re.sub(
        r"(?i)([a-z]:[\\/]+Users[\\/]+)[^\\/\r\n\"']+",
        r"\1[USER]", text,
    )
    return re.sub(r"(/(?:home|Users)/)[^/\r\n\"']+", r"\1[USER]", text)


class PrivacyFormatter(logging.Formatter):
    """格式化完成后脱敏，保证 traceback 中的路径同样受到处理。"""

    def format(self, record: logging.LogRecord) -> str:
        """返回不含用户目录名的日志文本。"""
        return redact_text(super().format(record))


class ColorFormatter(PrivacyFormatter):
    """仅在终端输出 ANSI 颜色；文件与重定向输出保持纯文本。"""

    def __init__(self, enable_color: bool) -> None:
        super().__init__(LOG_FORMAT)
        self.enable_color = enable_color


    def format(self, record: logging.LogRecord) -> str:
        """根据日志级别着色。"""
        message = super().format(record)
        if not self.enable_color:
            return message
        colors = {
            logging.DEBUG: "36", logging.INFO: "32", logging.WARNING: "33",
            logging.ERROR: "31", logging.CRITICAL: "35",
        }
        color = colors.get(record.levelno, "0")
        return f"\033[{color}m{message}\033[0m"


class MetricFormatter(logging.Formatter):
    """将单次实验指标保存成一行 JSON，使用显式字段表达单位。"""

    def format(self, record: logging.LogRecord) -> str:
        """附加记录时间及调用位置，保留指标的数值类型。"""
        data = dict(getattr(record, "metric", {}))
        recorded_at = datetime.fromtimestamp(record.created).astimezone().isoformat()
        data.update({
            "recorded_at": recorded_at,
            "level": record.levelname, "module": record.module,
            "function": record.funcName, "line": record.lineno,
            "event": record.getMessage(),
        })
        # 在 JSON 编码前脱敏，避免 Windows 路径的转义反斜杠损坏 JSON。
        return json.dumps(_redact_metric(data), ensure_ascii=False)


def _redact_metric(value: object) -> object:
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, dict):
        return {key: _redact_metric(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_redact_metric(item) for item in value]
    return value


def _close_project_handlers(logger: logging.Logger) -> None:
    for handler in list(logger.handlers):
        if (handler.name or "").startswith(HANDLER_PREFIX):
            logger.removeHandler(handler)
            handler.close()


def setup_logging(
    task_name: str, level: int = logging.INFO, enable_metrics: bool = False,
) -> Path:
    """在程序入口初始化一次日志，返回本次日志文件路径。

    控制台最低 INFO；文件默认 INFO，可传 DEBUG。反复调用会关闭旧的项目
    handler 后重新配置，不重复输出，也不删除宿主程序安装的 handler。
    文件统一位于项目根目录 logs/，不依赖运行时工作目录。
    """
    if not re.fullmatch(r"[a-z][a-z0-9_]*", task_name):
        raise ValueError("task_name must use lowercase snake_case")
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"{datetime.now():%Y%m%d_%H%M%S}_{task_name}"
    path = LOG_DIR / f"{stem}.log"
    root = logging.getLogger()
    _close_project_handlers(root)
    root.setLevel(level)

    # pythonw 启动的 GUI 没有 stderr；此时保留文件日志即可。
    console = (logging.StreamHandler() if sys.stderr is not None
               else logging.NullHandler())
    console.name = HANDLER_PREFIX + "console"
    console.setLevel(max(logging.INFO, level))
    console.setFormatter(ColorFormatter(bool(sys.stderr and sys.stderr.isatty())))
    root.addHandler(console)
    file_handler = _rotating_handler(path, HANDLER_PREFIX + "file", level)
    file_handler.setFormatter(PrivacyFormatter(LOG_FORMAT))
    root.addHandler(file_handler)

    metrics = logging.getLogger(METRICS_LOGGER_NAME)
    _close_project_handlers(metrics)
    metrics.propagate = False
    metrics.setLevel(logging.INFO)
    if enable_metrics:
        handler = _rotating_handler(
            LOG_DIR / f"{stem}_metrics.jsonl", HANDLER_PREFIX + "metrics", logging.INFO
        )
        handler.setFormatter(MetricFormatter())
        metrics.addHandler(handler)
    return path


def _rotating_handler(path: Path, name: str, level: int) -> RotatingFileHandler:
    handler = RotatingFileHandler(
        path, maxBytes=MAX_LOG_BYTES, backupCount=LOG_BACKUPS, encoding="utf-8"
    )
    handler.name = name
    handler.setLevel(level)
    return handler


def log_metric(event: str, **fields: object) -> None:
    """记录一条实验指标；入口需先开启 enable_metrics。"""
    logging.getLogger(METRICS_LOGGER_NAME).info(
        event, extra={"metric": fields}, stacklevel=2
    )
