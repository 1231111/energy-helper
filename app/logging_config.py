"""日志配置。"""

from __future__ import annotations

import logging
import sys


def ensure_utf8_stdio() -> None:
    """Windows 控制台强制 UTF-8，避免中文乱码。"""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def get_uvicorn_log_config() -> dict:
    """uvicorn 用的 dictConfig，确保 access / 业务日志都能打到控制台。"""
    return {
        "version": 1,
        "disable_existing_loggers": False,
        "formatters": {
            "default": {
                "format": "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                "datefmt": "%H:%M:%S",
            },
            "access": {
                "()": "uvicorn.logging.AccessFormatter",
                "fmt": '%(asctime)s [ACCESS] %(client_addr)s "%(request_line)s" %(status_code)s',
                "datefmt": "%H:%M:%S",
            },
        },
        "handlers": {
            "default": {
                "formatter": "default",
                "class": "logging.StreamHandler",
                "stream": "ext://sys.stdout",
            },
            "access": {
                "formatter": "access",
                "class": "logging.StreamHandler",
                "stream": "ext://sys.stdout",
            },
        },
        "root": {
            "level": "INFO",
            "handlers": ["default"],
        },
        "loggers": {
            "uvicorn": {
                "handlers": ["default"],
                "level": "INFO",
                "propagate": False,
            },
            "uvicorn.error": {
                "level": "INFO",
            },
            "uvicorn.access": {
                "handlers": ["access"],
                "level": "INFO",
                "propagate": False,
            },
            "httpx": {"level": "WARNING"},
            "httpcore": {"level": "WARNING"},
            "watchfiles": {"level": "WARNING"},
        },
    }


def setup_logging() -> None:
    """应用侧日志初始化（在 uvicorn 配置之后也可安全调用）。"""
    import os

    ensure_utf8_stdio()

    fmt = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    root = logging.getLogger()
    root.setLevel(logging.INFO)

    if not root.handlers:
        console = logging.StreamHandler(sys.stdout)
        console.setLevel(logging.INFO)
        console.setFormatter(fmt)
        root.addHandler(console)

    # 审计日志单独写文件
    audit_logger = logging.getLogger("audit")
    if not audit_logger.handlers:
        os.makedirs("logs", exist_ok=True)
        audit_fh = logging.FileHandler("logs/audit.log", encoding="utf-8")
        audit_fh.setLevel(logging.INFO)
        audit_fh.setFormatter(
            logging.Formatter("%(asctime)s %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
        )
        audit_logger.addHandler(audit_fh)
        audit_logger.setLevel(logging.INFO)
        audit_logger.propagate = True  # 同时打到控制台

    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("watchfiles").setLevel(logging.WARNING)
    logging.getLogger("uvicorn.access").setLevel(logging.INFO)

    logging.getLogger(__name__).info("日志系统已初始化")
