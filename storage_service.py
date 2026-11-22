import logging
import sqlite3
from contextlib import contextmanager
from collections.abc import Iterator

from config import DATABASE_PATH


logger = logging.getLogger(__name__)


class StorageError(RuntimeError):
    """本地持久化发生错误。"""


@contextmanager
def get_connection() -> Iterator[sqlite3.Connection]:
    connection: sqlite3.Connection | None = None
    try:
        connection = sqlite3.connect(str(DATABASE_PATH), timeout=10)
        connection.row_factory = sqlite3.Row
        yield connection
        connection.commit()
    except sqlite3.Error as error:
        if connection is not None:
            connection.rollback()
        logger.error("数据库连接失败: error_type=%s", type(error).__name__)
        raise StorageError("无法连接本地数据库") from error
    finally:
        if connection is not None:
            connection.close()


def initialize_database() -> None:
    try:
        with get_connection() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS histories (
                    user_id TEXT NOT NULL,
                    conversation_id TEXT NOT NULL,
                    messages_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (user_id, conversation_id)
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    user_id TEXT PRIMARY KEY,
                    memory_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
                """
            )


    except sqlite3.Error as error:
        logger.error("数据库初始化失败: error_type=%s", type(error).__name__)
        raise StorageError("无法初始化本地数据库") from error

    logger.info("数据库初始化完成")
