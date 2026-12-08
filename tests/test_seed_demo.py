import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import database.db as db
import database.seed_demo as seed_demo


class ClosingSQLiteConnection(sqlite3.Connection):
    def __exit__(self, exc_type, exc_value, traceback):
        try:
            return super().__exit__(exc_type, exc_value, traceback)
        finally:
            self.close()


def connection_factory(database_path):
    def connect():
        connection = sqlite3.connect(
            database_path,
            factory=ClosingSQLiteConnection,
        )
        connection.row_factory = sqlite3.Row
        return connection

    return connect


class SeedDemoTests(unittest.TestCase):
    def test_seed_preserves_user_records_and_existing_demo_state(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            database_path = Path(temp_dir) / "fiberwatch.db"
            connect = connection_factory(database_path)
            with patch.object(db, "DB_PATH", database_path), patch.object(
                db, "get_connection", connect
            ), patch.object(seed_demo, "get_connection", connect):
                db.init_database()

                user_records = (
                    ("Ceyda", "Regular diagnosis", "CUST-001", "ONT-001"),
                    ("Technician", "test result reviewed", "CUST-002", "ONT-002"),
                    ("Technician", "trial notes", "CUST-003", "ONT-003"),
                    ("Technician", "Regular diagnosis", "TEST-CUST-004", "ONT-004"),
                    ("Technician", "Regular diagnosis", "CUST-005", "TEST-ONT-005"),
                )
                user_record_ids = [
                    db.save_fault_record(
                        technician_name=technician_name,
                        customer_id=customer_id,
                        device_id=device_id,
                        extra_loss_db=1.0,
                        osnr_db=20.0,
                        q_db=18.0,
                        log10_pre_fec_ber=-10.0,
                        rx_power_dbm=-12.0,
                        predicted_class=0,
                        confidence=0.9,
                        notes=notes,
                    )
                    for technician_name, notes, customer_id, device_id in user_records
                ]
                saved_diagnosis_id = user_record_ids[0]
                self.assertTrue(
                    db.update_status_and_feedback(
                        record_id=saved_diagnosis_id,
                        status="Resolved",
                        is_prediction_correct="Yes",
                        feedback_by="Ceyda",
                        model_version="test-v1",
                    )
                )

                with db.get_connection() as connection:
                    demo_id = connection.execute(
                        "SELECT id FROM fault_records WHERE demo_key='demo-resolved-yes-01'"
                    ).fetchone()["id"]
                    connection.execute(
                        "UPDATE technician_feedback SET technician_notes=? WHERE fault_record_id=?",
                        ("User-edited demo feedback", demo_id),
                    )
                self.assertTrue(db.update_fault_status(demo_id, "In Progress"))

                db.init_database()

                with db.get_connection() as connection:
                    records = connection.execute(
                        "SELECT id, status FROM fault_records"
                    ).fetchall()
                    demo_count = connection.execute(
                        "SELECT COUNT(*) FROM fault_records WHERE demo_key IS NOT NULL"
                    ).fetchone()[0]
                    feedback_notes = connection.execute(
                        "SELECT technician_notes FROM technician_feedback WHERE fault_record_id=?",
                        (demo_id,),
                    ).fetchone()["technician_notes"]
                    saved_feedback = connection.execute(
                        "SELECT is_prediction_correct FROM technician_feedback WHERE fault_record_id=?",
                        (saved_diagnosis_id,),
                    ).fetchone()["is_prediction_correct"]

                records_by_id = {row["id"]: row["status"] for row in records}
                self.assertTrue(set(user_record_ids).issubset(records_by_id))
                self.assertEqual(demo_count, 4)
                self.assertEqual(records_by_id[demo_id], "In Progress")
                self.assertEqual(feedback_notes, "User-edited demo feedback")
                self.assertEqual(records_by_id[saved_diagnosis_id], "Resolved")
                self.assertEqual(saved_feedback, "Yes")

    def test_first_run_seeds_demo_records_and_feedback(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            database_path = Path(temp_dir) / "fiberwatch.db"
            connect = connection_factory(database_path)
            with patch.object(db, "DB_PATH", database_path), patch.object(
                db, "get_connection", connect
            ), patch.object(seed_demo, "get_connection", connect):
                db.init_database()
                db.init_database()

                with db.get_connection() as connection:
                    demo_count = connection.execute(
                        "SELECT COUNT(*) FROM fault_records WHERE demo_key IS NOT NULL"
                    ).fetchone()[0]
                    feedback_count = connection.execute(
                        """
                        SELECT COUNT(*)
                        FROM technician_feedback f
                        JOIN fault_records r ON r.id=f.fault_record_id
                        WHERE r.demo_key IS NOT NULL
                        """
                    ).fetchone()[0]

                self.assertEqual(demo_count, 4)
                self.assertEqual(feedback_count, 3)


if __name__ == "__main__":
    unittest.main()
