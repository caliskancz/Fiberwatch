"""Idempotent demonstration data seeding for first-run GitHub clones."""

from database.db import (
    get_connection,
    save_fault_record,
    save_prediction_feedback,
)
from config.features import STATUSES


DEMO_RECORDS = (
    {
        "demo_key": "demo-new-01",
        "technician_name": "[Demo] Ayse Kaya",
        "customer_id": "DEMO-CUST-001",
        "device_id": "DEMO-ONT-101",
        "extra_loss_db": 2.1,
        "osnr_db": 18.4,
        "q_db": 16.8,
        "pre_fec_ber": 1.2e-10,
        "log10_pre_fec_ber": -9.92082,
        "rx_power_dbm": -14.2,
        "predicted_class": 0,
        "confidence": 0.884,
        "status": "New",
        "notes": "[DEMO] Measurement reviewed and awaiting field inspection.",
    },
    {
        "demo_key": "demo-in-progress-01",
        "technician_name": "[Demo] Mehmet Yildiz",
        "customer_id": "DEMO-CUST-002",
        "device_id": "DEMO-ONT-204",
        "extra_loss_db": 4.8,
        "osnr_db": 14.1,
        "q_db": 12.7,
        "pre_fec_ber": 8.5e-9,
        "log10_pre_fec_ber": -8.07058,
        "rx_power_dbm": -18.6,
        "predicted_class": 2,
        "confidence": 0.731,
        "status": "In Progress",
        "notes": "[DEMO] Further optical measurements are scheduled.",
    },
    {
        "demo_key": "demo-resolved-yes-01",
        "technician_name": "[Demo] Elif Demir",
        "customer_id": "DEMO-CUST-003",
        "device_id": "DEMO-ONT-318",
        "extra_loss_db": 1.4,
        "osnr_db": 22.6,
        "q_db": 20.1,
        "pre_fec_ber": 3.1e-12,
        "log10_pre_fec_ber": -11.50864,
        "rx_power_dbm": -11.8,
        "predicted_class": 1,
        "confidence": 0.956,
        "status": "Resolved",
        "notes": "[DEMO] Technician confirmed the model result after inspection.",
    },
    {
        "demo_key": "demo-closed-no-01",
        "technician_name": "[Demo] Can Aydin",
        "customer_id": "DEMO-CUST-004",
        "device_id": "DEMO-ONT-421",
        "extra_loss_db": 6.2,
        "osnr_db": 12.3,
        "q_db": 10.9,
        "pre_fec_ber": 2.4e-8,
        "log10_pre_fec_ber": -7.61979,
        "rx_power_dbm": -20.1,
        "predicted_class": 3,
        "confidence": 0.642,
        "status": "Closed",
        "notes": "[DEMO] Final field inspection completed and class corrected.",
    },
)


def purge_trial_records():
    """Remove only clearly identifiable previous trial/test records."""
    trial_technicians = (
        "aaa",
        "bbb",
        "Test Tekniker",
        "Workflow Test",
        "Ceyda",
    )

    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT id
            FROM fault_records
            WHERE LOWER(COALESCE(technician_name, '')) IN (
                'aaa', 'bbb', 'test tekniker', 'workflow test', 'ceyda'
            )
               OR LOWER(COALESCE(notes, '')) LIKE '%test%'
               OR LOWER(COALESCE(notes, '')) LIKE '%trial%'
               OR LOWER(COALESCE(customer_id, '')) LIKE 'test%'
               OR LOWER(COALESCE(device_id, '')) LIKE 'test%'
            """
        ).fetchall()

        record_ids = [row["id"] for row in rows]
        for record_id in record_ids:
            connection.execute(
                """
                DELETE FROM verified_training_pool
                WHERE feedback_id IN (
                    SELECT id FROM technician_feedback
                    WHERE fault_record_id=?
                )
                """,
                (record_id,),
            )
            connection.execute(
                "DELETE FROM technician_feedback WHERE fault_record_id=?",
                (record_id,),
            )
            connection.execute(
                "DELETE FROM fault_records WHERE id=?",
                (record_id,),
            )
        connection.commit()

    return len(record_ids)


def seed_demo_data():
    """Seed demo records once and keep them in sync without duplicates."""
    purge_trial_records()

    record_ids = {}
    with get_connection() as connection:
        existing = {
            row["demo_key"]: row["id"]
            for row in connection.execute(
                "SELECT id, demo_key FROM fault_records WHERE demo_key IS NOT NULL"
            ).fetchall()
        }

    for record in DEMO_RECORDS:
        demo_key = record["demo_key"]
        if demo_key in existing:
            record_ids[demo_key] = existing[demo_key]
            continue

        record_id = save_fault_record(
            technician_name=record["technician_name"],
            customer_id=record["customer_id"],
            device_id=record["device_id"],
            extra_loss_db=record["extra_loss_db"],
            osnr_db=record["osnr_db"],
            q_db=record["q_db"],
            log10_pre_fec_ber=record["log10_pre_fec_ber"],
            rx_power_dbm=record["rx_power_dbm"],
            predicted_class=record["predicted_class"],
            confidence=record["confidence"],
            status=record["status"],
            notes=record["notes"],
            demo_key=demo_key,
        )
        record_ids[demo_key] = record_id

    in_progress_id = record_ids["demo-in-progress-01"]
    resolved_id = record_ids["demo-resolved-yes-01"]
    closed_id = record_ids["demo-closed-no-01"]

    save_prediction_feedback(
        fault_record_id=resolved_id,
        original_predicted_class=1,
        is_prediction_correct="Yes",
        feedback_by="[Demo] Elif Demir",
        model_version="prototype-v2",
        original_prediction_confidence=0.956,
        technician_notes="[DEMO] Confirmed after field inspection.",
        actual_class=1,
    )

    save_prediction_feedback(
        fault_record_id=closed_id,
        original_predicted_class=3,
        is_prediction_correct="No",
        feedback_by="[Demo] Can Aydin",
        model_version="prototype-v2",
        original_prediction_confidence=0.642,
        technician_notes="[DEMO] Final inspection confirmed a different class.",
        actual_class=4,
    )

    save_prediction_feedback(
        fault_record_id=in_progress_id,
        original_predicted_class=2,
        is_prediction_correct="Uncertain",
        feedback_by="[Demo] Mehmet Yildiz",
        model_version="prototype-v2",
        original_prediction_confidence=0.731,
        technician_notes="[DEMO] Additional inspection is required.",
        actual_class=None,
    )

    with get_connection() as connection:
        existing_statuses = {
            row["status"]
            for row in connection.execute("SELECT status FROM fault_records").fetchall()
        }

    return {
        "seeded_statuses": sorted(existing_statuses),
        "demo_records": len(record_ids),
    }


if __name__ == "__main__":
    print(seed_demo_data())
