from pathlib import Path
import sqlite3
from config.features import FAULT_CLASSES, STATUSES


BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "database" / "fiberwatch.db"


def get_connection():
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def init_database():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS fault_records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,

            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

            technician_name TEXT,
            customer_id TEXT,
            device_id TEXT,

            extra_loss_db REAL NOT NULL,
            osnr_db REAL NOT NULL,
            q_db REAL NOT NULL,
            log10_pre_fec_ber REAL NOT NULL,
            rx_power_dbm REAL NOT NULL,

            predicted_class INTEGER NOT NULL,
            confidence REAL NOT NULL,

            status TEXT NOT NULL DEFAULT 'New',
            notes TEXT,

            technician_feedback TEXT NOT NULL DEFAULT 'Pending',
            technician_actual_class INTEGER,
            feedback_notes TEXT,
            technician_verified_at TIMESTAMP,
            demo_key TEXT
        )
        """
    )

    existing_columns = {
        row[1]
        for row in connection.execute("PRAGMA table_info(fault_records)").fetchall()
    }
    migrations = {
        "demo_key": "ALTER TABLE fault_records ADD COLUMN demo_key TEXT",
        "technician_feedback": "ALTER TABLE fault_records ADD COLUMN technician_feedback TEXT NOT NULL DEFAULT 'Pending'",
        "technician_actual_class": "ALTER TABLE fault_records ADD COLUMN technician_actual_class INTEGER",
        "feedback_notes": "ALTER TABLE fault_records ADD COLUMN feedback_notes TEXT",
        "technician_verified_at": "ALTER TABLE fault_records ADD COLUMN technician_verified_at TIMESTAMP",
    }
    for column_name, statement in migrations.items():
        if column_name not in existing_columns:
            cursor.execute(statement)

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS technician_feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            fault_record_id INTEGER NOT NULL,
            original_predicted_class INTEGER NOT NULL,
            actual_class INTEGER,
            is_prediction_correct TEXT NOT NULL,
            feedback_by TEXT NOT NULL,
            feedback_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            technician_notes TEXT,
            model_version TEXT NOT NULL,
            original_prediction_confidence REAL NOT NULL,
            verification_status TEXT NOT NULL,
            training_candidate INTEGER NOT NULL DEFAULT 0,
            FOREIGN KEY (fault_record_id) REFERENCES fault_records(id)
        )
        """
    )

    cursor.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_feedback_fault_record ON technician_feedback(fault_record_id)"
    )

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS verified_training_pool (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            feedback_id INTEGER NOT NULL UNIQUE,
            extra_loss_db REAL NOT NULL,
            osnr_db REAL NOT NULL,
            q_db REAL NOT NULL,
            log10_pre_fec_ber REAL NOT NULL,
            rx_power_dbm REAL NOT NULL,
            label INTEGER NOT NULL,
            model_version TEXT NOT NULL,
            added_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (feedback_id) REFERENCES technician_feedback(id)
        )
        """
    )

    connection.commit()
    connection.close()

    try:
        from database.seed_demo import seed_demo_data
        seed_demo_data()
    except ImportError:
        pass


def save_fault_record(
    technician_name,
    customer_id,
    device_id,
    extra_loss_db,
    osnr_db,
    q_db,
    log10_pre_fec_ber,
    rx_power_dbm,
    predicted_class,
    confidence,
    status="New",
    notes=None,
    demo_key=None,
):
    if status not in STATUSES:
        raise ValueError("Invalid record status")
    connection = get_connection()

    cursor = connection.cursor()

    cursor.execute(
        """
        INSERT INTO fault_records (
            technician_name,
            customer_id,
            device_id,
            extra_loss_db,
            osnr_db,
            q_db,
            log10_pre_fec_ber,
            rx_power_dbm,
            predicted_class,
            confidence,
            status,
            notes,
            demo_key
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            technician_name,
            customer_id,
            device_id,
            extra_loss_db,
            osnr_db,
            q_db,
            log10_pre_fec_ber,
            rx_power_dbm,
            predicted_class,
            confidence,
            status,
            notes,
            demo_key,
        ),
    )

    connection.commit()

    record_id = cursor.lastrowid

    connection.close()

    return record_id


if __name__ == "__main__":
    init_database()
    print("FiberWatch database initialized successfully.")

def update_fault_status(record_id, status):
    if status not in STATUSES:
        raise ValueError("Invalid record status")
    with get_connection() as connection:
        cursor = connection.execute("UPDATE fault_records SET status=? WHERE id=?", (status, record_id))
        return cursor.rowcount == 1


def update_status_and_feedback(
    record_id,
    status,
    is_prediction_correct,
    feedback_by,
    model_version,
    technician_notes=None,
    actual_class=None,
):
    if status not in STATUSES:
        raise ValueError("Invalid record status")
    if is_prediction_correct not in ("Yes", "No", "Uncertain"):
        raise ValueError("Invalid prediction feedback")

    with get_connection() as connection:
        record = connection.execute(
            """
            SELECT predicted_class, confidence
            FROM fault_records
            WHERE id=?
            """,
            (record_id,),
        ).fetchone()
        if record is None:
            return False

        original_predicted_class = int(record["predicted_class"])
        original_prediction_confidence = float(record["confidence"])

        if is_prediction_correct == "No":
            if actual_class is None:
                raise ValueError("Actual fault class is required")
            actual_class = int(actual_class)
            if actual_class not in FAULT_CLASSES:
                raise ValueError("Invalid actual fault class")
            legacy_feedback = "Corrected"
        elif is_prediction_correct == "Yes":
            actual_class = original_predicted_class
            legacy_feedback = "Confirmed"
        else:
            actual_class = None
            legacy_feedback = "Unverified"

        verification_status = (
            "Verified"
            if is_prediction_correct in ("Yes", "No")
            else "Uncertain"
        )
        training_candidate = 1 if verification_status == "Verified" else 0
        feedback_by = str(feedback_by).strip() or "Unknown Technician"

        connection.execute(
            "UPDATE fault_records SET status=?, technician_feedback=?, technician_actual_class=?, feedback_notes=?, technician_verified_at=CURRENT_TIMESTAMP WHERE id=?",
            (
                status,
                legacy_feedback,
                actual_class,
                technician_notes,
                record_id,
            ),
        )

        connection.execute(
            """
            INSERT INTO technician_feedback (
                fault_record_id,
                original_predicted_class,
                actual_class,
                is_prediction_correct,
                feedback_by,
                technician_notes,
                model_version,
                original_prediction_confidence,
                verification_status,
                training_candidate
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(fault_record_id) DO UPDATE SET
                original_predicted_class=excluded.original_predicted_class,
                actual_class=excluded.actual_class,
                is_prediction_correct=excluded.is_prediction_correct,
                feedback_by=excluded.feedback_by,
                technician_notes=excluded.technician_notes,
                model_version=excluded.model_version,
                original_prediction_confidence=excluded.original_prediction_confidence,
                verification_status=excluded.verification_status,
                training_candidate=excluded.training_candidate,
                feedback_at=CURRENT_TIMESTAMP
            """,
            (
                record_id,
                original_predicted_class,
                actual_class,
                is_prediction_correct,
                feedback_by,
                technician_notes,
                model_version,
                original_prediction_confidence,
                verification_status,
                training_candidate,
            ),
        )

        feedback_row = connection.execute(
            "SELECT id FROM technician_feedback WHERE fault_record_id=?",
            (record_id,),
        ).fetchone()

        if not training_candidate and feedback_row:
            connection.execute(
                "DELETE FROM verified_training_pool WHERE feedback_id=?",
                (feedback_row["id"],),
            )

        if training_candidate:
            measurements = connection.execute(
                """
                SELECT extra_loss_db, osnr_db, q_db,
                       log10_pre_fec_ber, rx_power_dbm
                FROM fault_records
                WHERE id=?
                """,
                (record_id,),
            ).fetchone()
            if measurements and feedback_row:
                connection.execute(
                    """
                    INSERT INTO verified_training_pool (
                        feedback_id,
                        extra_loss_db,
                        osnr_db,
                        q_db,
                        log10_pre_fec_ber,
                        rx_power_dbm,
                        label,
                        model_version
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(feedback_id) DO UPDATE SET
                        extra_loss_db=excluded.extra_loss_db,
                        osnr_db=excluded.osnr_db,
                        q_db=excluded.q_db,
                        log10_pre_fec_ber=excluded.log10_pre_fec_ber,
                        rx_power_dbm=excluded.rx_power_dbm,
                        label=excluded.label,
                        model_version=excluded.model_version,
                        added_at=CURRENT_TIMESTAMP
                    """,
                    (
                        feedback_row["id"],
                        measurements["extra_loss_db"],
                        measurements["osnr_db"],
                        measurements["q_db"],
                        measurements["log10_pre_fec_ber"],
                        measurements["rx_power_dbm"],
                        int(actual_class),
                        model_version,
                    ),
                )

        connection.commit()
        return True


def save_technician_feedback(
    record_id,
    feedback,
    actual_class,
    feedback_notes=None,
):
    valid_feedback = ("Pending", "Confirmed", "Corrected", "Unverified")
    if feedback not in valid_feedback:
        raise ValueError("Invalid technician feedback")
    if actual_class is not None:
        actual_class = int(actual_class)
        if actual_class not in FAULT_CLASSES:
            raise ValueError("Invalid technician fault class")

    with get_connection() as connection:
        cursor = connection.execute(
            """
            UPDATE fault_records
            SET technician_feedback=?,
                technician_actual_class=?,
                feedback_notes=?,
                technician_verified_at=CURRENT_TIMESTAMP
            WHERE id=?
            """,
            (feedback, actual_class, feedback_notes, record_id),
        )
        return cursor.rowcount == 1


def save_prediction_feedback(
    fault_record_id,
    original_predicted_class,
    is_prediction_correct,
    feedback_by,
    model_version,
    original_prediction_confidence,
    technician_notes=None,
    actual_class=None,
):
    valid_answers = ("Yes", "No", "Uncertain")
    if is_prediction_correct not in valid_answers:
        raise ValueError("Invalid prediction feedback")

    if is_prediction_correct == "No":
        if actual_class is None:
            raise ValueError("Actual fault class is required when prediction is incorrect")
        actual_class = int(actual_class)
        if actual_class not in FAULT_CLASSES:
            raise ValueError("Invalid actual fault class")
    elif is_prediction_correct == "Yes":
        actual_class = int(original_predicted_class)

    verification_status = (
        "Verified" if is_prediction_correct in ("Yes", "No") else "Uncertain"
    )
    training_candidate = 1 if verification_status == "Verified" else 0
    feedback_by = str(feedback_by).strip() or "Unknown Technician"

    with get_connection() as connection:
        cursor = connection.execute(
            """
            INSERT INTO technician_feedback (
                fault_record_id,
                original_predicted_class,
                actual_class,
                is_prediction_correct,
                feedback_by,
                technician_notes,
                model_version,
                original_prediction_confidence,
                verification_status,
                training_candidate
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(fault_record_id) DO UPDATE SET
                original_predicted_class=excluded.original_predicted_class,
                actual_class=excluded.actual_class,
                is_prediction_correct=excluded.is_prediction_correct,
                feedback_by=excluded.feedback_by,
                technician_notes=excluded.technician_notes,
                model_version=excluded.model_version,
                original_prediction_confidence=excluded.original_prediction_confidence,
                verification_status=excluded.verification_status,
                training_candidate=excluded.training_candidate,
                feedback_at=CURRENT_TIMESTAMP
            """,
            (
                fault_record_id,
                int(original_predicted_class),
                actual_class,
                is_prediction_correct,
                feedback_by,
                technician_notes,
                model_version,
                float(original_prediction_confidence),
                verification_status,
                training_candidate,
            ),
        )
        connection.commit()

        feedback_row = connection.execute(
            "SELECT id FROM technician_feedback WHERE fault_record_id=?",
            (fault_record_id,),
        ).fetchone()
        if not training_candidate and feedback_row:
            connection.execute(
                "DELETE FROM verified_training_pool WHERE feedback_id=?",
                (feedback_row["id"],),
            )
            connection.commit()

        if training_candidate:
            record = connection.execute(
                """
                SELECT r.extra_loss_db, r.osnr_db, r.q_db,
                       r.log10_pre_fec_ber, r.rx_power_dbm,
                       f.id AS feedback_id, f.model_version
                FROM fault_records r
                JOIN technician_feedback f ON f.fault_record_id = r.id
                WHERE r.id=?
                """,
                (fault_record_id,),
            ).fetchone()
            if record:
                connection.execute(
                    """
                    INSERT INTO verified_training_pool (
                        feedback_id,
                        extra_loss_db,
                        osnr_db,
                        q_db,
                        log10_pre_fec_ber,
                        rx_power_dbm,
                        label,
                        model_version
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(feedback_id) DO UPDATE SET
                        extra_loss_db=excluded.extra_loss_db,
                        osnr_db=excluded.osnr_db,
                        q_db=excluded.q_db,
                        log10_pre_fec_ber=excluded.log10_pre_fec_ber,
                        rx_power_dbm=excluded.rx_power_dbm,
                        label=excluded.label,
                        model_version=excluded.model_version,
                        added_at=CURRENT_TIMESTAMP
                    """,
                    (
                        record["feedback_id"],
                        record["extra_loss_db"],
                        record["osnr_db"],
                        record["q_db"],
                        record["log10_pre_fec_ber"],
                        record["rx_power_dbm"],
                        int(actual_class),
                        model_version,
                    ),
                )
                connection.commit()

        return cursor.rowcount >= 1


def get_feedback_records():
    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT
                f.id,
                f.fault_record_id,
                f.original_predicted_class,
                f.actual_class,
                f.is_prediction_correct,
                f.feedback_by,
                f.feedback_at,
                f.technician_notes,
                f.model_version,
                f.original_prediction_confidence,
                f.verification_status,
                f.training_candidate,
                r.extra_loss_db,
                r.osnr_db,
                r.q_db,
                r.log10_pre_fec_ber,
                r.rx_power_dbm
            FROM technician_feedback f
            JOIN fault_records r ON r.id = f.fault_record_id
            ORDER BY f.feedback_at DESC
            """
        ).fetchall()
        return [dict(row) for row in rows]


def get_training_feedback_candidates():
    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT
                extra_loss_db AS extra_loss_dB,
                osnr_db AS osnr_dB,
                q_db AS q_dB,
                log10_pre_fec_ber AS log10_pre_fec_ber,
                rx_power_dbm AS rx_power_dBm,
                label
            FROM verified_training_pool
            """
        ).fetchall()
        return [dict(row) for row in rows]
