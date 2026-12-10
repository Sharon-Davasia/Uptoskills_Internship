"""Session/app logging to a local file so runs can be audited after the fact."""
from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

from core import config

_LOGGER_NAME = "cctv_vision_ai"
_configured = False


def get_logger() -> logging.Logger:
    global _configured
    logger = logging.getLogger(_LOGGER_NAME)
    if _configured:
        return logger
    logger.setLevel(logging.INFO)
    try:
        config.LOG_DIR.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(config.LOG_DIR / "app.log", encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s"))
        logger.addHandler(fh)
    except Exception:
        pass
    logger.propagate = False
    _configured = True
    return logger


def log_run(module: str, run_id: str, status: str, detail: str = "") -> None:
    get_logger().info("%s | %s | %s | %s", module, run_id, status, detail)


def log_error(module: str, message: str) -> None:
    get_logger().error("%s | %s", module, message)


def tail_log(lines: int = 200) -> str:
    path = Path(config.LOG_DIR) / "app.log"
    if not path.exists():
        return ""
    try:
        content = path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(content[-lines:])
    except Exception as exc:
        return f"could not read log: {exc}"


def stamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log_exception(module: str, exc: BaseException) -> None:
    """Write the full traceback to the local log file only.

    The operator gets the unredacted detail on disk; the interface shows a
    sanitised message instead (see ``core.privacy``).
    """
    import traceback

    try:
        get_logger().error(
            "%s | %s: %s\n%s",
            module,
            type(exc).__name__,
            exc,
            "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)),
        )
    except Exception:
        pass
