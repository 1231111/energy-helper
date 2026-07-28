"""数据库基础设施。"""

from __future__ import annotations

import logging
import re

from sqlmodel import Session, SQLModel, create_engine

from app.core.config import get_settings

logger = logging.getLogger(__name__)

_engine = None
_db_available = False
_db_error = ""


def is_db_available() -> bool:
    return _db_available


def db_error() -> str:
    return _db_error


def get_engine():
    global _engine
    if _engine is None:
        _engine = create_engine(
            get_settings().pg_dsn,
            echo=False,
            pool_pre_ping=True,
            connect_args={"connect_timeout": 3},
        )
    return _engine


def get_session() -> Session:
    if not _db_available:
        raise RuntimeError(_db_error or "PostgreSQL 不可用，请启动数据库后重试")
    return Session(get_engine())


def _precise_db_error(exc: BaseException) -> str:
    """从 SQLAlchemy/psycopg2 嵌套异常里抽出一行可读原因。"""
    settings = get_settings()
    target = f"{settings.pg_host}:{settings.pg_port}/{settings.pg_database}"

    # 优先用最底层驱动异常文案
    root = exc
    while root.__cause__ is not None:
        root = root.__cause__
    raw = str(root).strip() or str(exc).strip()

    # 只取第一行，去掉冗长堆栈说明
    first = raw.splitlines()[0].strip()
    # Connection refused
    if "Connection refused" in raw or "10061" in raw:
        return f"连不上 PostgreSQL（{target}）：端口无响应，服务未启动或未监听"
    if "password authentication failed" in raw.lower():
        return f"连不上 PostgreSQL（{target}）：用户名或密码错误"
    if "does not exist" in raw.lower() and "database" in raw.lower():
        return f"连不上 PostgreSQL（{target}）：数据库不存在"
    if "timeout" in raw.lower() or "timed out" in raw.lower():
        return f"连不上 PostgreSQL（{target}）：连接超时"
    # 压缩多余空白
    first = re.sub(r"\s+", " ", first)
    if len(first) > 160:
        first = first[:160] + "..."
    return f"连不上 PostgreSQL（{target}）：{first}"


def init_db() -> bool:
    """初始化表结构。失败只打一行精确原因，不抛异常、不刷 traceback。"""
    global _db_available, _db_error
    try:
        SQLModel.metadata.create_all(get_engine())
        _db_available = True
        _db_error = ""
        logger.info(
            "PostgreSQL 已连接: %s:%s/%s",
            get_settings().pg_host,
            get_settings().pg_port,
            get_settings().pg_database,
        )
        return True
    except Exception as exc:
        _db_available = False
        _db_error = _precise_db_error(exc)
        # 故意不传 exc_info，避免 SQLAlchemy 连环堆栈刷屏
        logger.error("%s | 指标/告警查询暂不可用，其他功能继续", _db_error)
        return False
