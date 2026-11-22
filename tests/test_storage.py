import sqlite3
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import storage_service


class StorageConnectionTests(unittest.TestCase):
    def test_success_commits_and_closes_connection(self):
        connection = Mock()
        with patch.object(
            storage_service.sqlite3,
            "connect",
            return_value=connection,
        ):
            with storage_service.get_connection() as opened:
                self.assertIs(opened, connection)

        connection.commit.assert_called_once_with()
        connection.rollback.assert_not_called()
        connection.close.assert_called_once_with()

    def test_sql_error_rolls_back_and_closes_connection(self):
        connection = Mock()
        connection.execute.side_effect = sqlite3.OperationalError("locked")
        with patch.object(
            storage_service.sqlite3,
            "connect",
            return_value=connection,
        ):
            with self.assertRaises(storage_service.StorageError):
                with storage_service.get_connection() as opened:
                    opened.execute("SELECT 1")

        connection.commit.assert_not_called()
        connection.rollback.assert_called_once_with()
        connection.close.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
