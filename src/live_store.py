
import json
import sqlite3
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATABASE_PATH = PROJECT_ROOT / "data" / "live" / "edgeops_live.db"


# --------------------------------------------------
# DATABASE CONNECTION
# --------------------------------------------------

def get_connection():
    """Create a connection to the live monitoring database."""

    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(
        DATABASE_PATH,
        timeout=30
    )

    connection.row_factory = sqlite3.Row
    return connection


# --------------------------------------------------
# DATABASE INITIALIZATION
# --------------------------------------------------

def initialize_database():
    """Initialize sensor readings and historical risk tables."""

    with get_connection() as connection:

        # Existing sensor readings table
        connection.execute("""
            CREATE TABLE IF NOT EXISTS machine_readings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_timestamp TEXT,
                received_at TEXT DEFAULT CURRENT_TIMESTAMP,

                machine_id TEXT NOT NULL,
                machine_type TEXT NOT NULL,

                air_temperature REAL,
                process_temperature REAL,
                rotational_speed REAL,
                torque REAL,
                tool_wear REAL,

                failure_probability REAL,
                model_threshold REAL,
                predicted_status TEXT,
                risk_level TEXT,

                shap_contributions TEXT,
                shap_base_value REAL,
                shap_reconstructed_probability REAL,
                shap_additivity_difference REAL
            )
        """)

        # New historical risk events table
        connection.execute("""
            CREATE TABLE IF NOT EXISTS risk_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,

                event_timestamp TEXT,
                recorded_at TEXT DEFAULT CURRENT_TIMESTAMP,

                machine_id TEXT NOT NULL,
                machine_type TEXT NOT NULL,

                previous_risk TEXT,
                current_risk TEXT NOT NULL,

                failure_probability REAL,
                model_threshold REAL,

                event_type TEXT NOT NULL,

                sensor_snapshot TEXT
            )
        """)

        # Indexes for faster historical queries
        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_readings_machine
            ON machine_readings(machine_id, id)
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_risk_events_machine
            ON risk_events(machine_id, id)
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_risk_events_level
            ON risk_events(current_risk)
        """)

        connection.commit()


# --------------------------------------------------
# SAVE SENSOR READING + PREDICTION
# --------------------------------------------------

def save_reading(reading, prediction, risk_level, explanation=None):
    """
    Save sensor data, prediction and SHAP explanation.

    Automatically records risk transitions when a machine
    changes between LOW, ELEVATED and HIGH.
    """

    contributions = None
    base_value = None
    reconstructed_probability = None
    additivity_difference = None

    if explanation:

        contributions = json.dumps(
            explanation.get("feature_contributions", [])
        )

        base_value = explanation.get("base_value")

        reconstructed_probability = explanation.get(
            "reconstructed_probability"
        )

        additivity_difference = explanation.get(
            "additivity_difference"
        )

    sensor_snapshot = {
        "air_temperature": reading["air_temperature"],
        "process_temperature": reading["process_temperature"],
        "rotational_speed": reading["rotational_speed"],
        "torque": reading["torque"],
        "tool_wear": reading["tool_wear"]
    }

    with get_connection() as connection:

        # Get the previous risk state for this machine
        previous_record = connection.execute("""
            SELECT risk_level
            FROM machine_readings
            WHERE machine_id = ?
            ORDER BY id DESC
            LIMIT 1
        """, (reading["machine_id"],)).fetchone()

        previous_risk = (
            previous_record["risk_level"]
            if previous_record
            else None
        )

        # Save the latest sensor reading
        connection.execute("""
            INSERT INTO machine_readings (
                event_timestamp,
                machine_id,
                machine_type,

                air_temperature,
                process_temperature,
                rotational_speed,
                torque,
                tool_wear,

                failure_probability,
                model_threshold,
                predicted_status,
                risk_level,

                shap_contributions,
                shap_base_value,
                shap_reconstructed_probability,
                shap_additivity_difference
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            reading.get("timestamp"),
            reading["machine_id"],
            reading["machine_type"],

            reading["air_temperature"],
            reading["process_temperature"],
            reading["rotational_speed"],
            reading["torque"],
            reading["tool_wear"],

            prediction["failure_probability"],
            prediction["threshold"],
            prediction["predicted_status"],
            risk_level,

            contributions,
            base_value,
            reconstructed_probability,
            additivity_difference
        ))

        # Record a transition only when the risk level changes
        if previous_risk != risk_level:

            if previous_risk is None:
                event_type = "INITIAL_STATUS"

            elif risk_level == "HIGH":
                event_type = "HIGH_RISK_ALERT"

            elif risk_level == "ELEVATED":
                event_type = "ELEVATED_RISK_ALERT"

            elif previous_risk in ("HIGH", "ELEVATED"):
                event_type = "RISK_RECOVERY"

            else:
                event_type = "RISK_TRANSITION"

            connection.execute("""
                INSERT INTO risk_events (
                    event_timestamp,
                    machine_id,
                    machine_type,

                    previous_risk,
                    current_risk,

                    failure_probability,
                    model_threshold,

                    event_type,
                    sensor_snapshot
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                reading.get("timestamp"),
                reading["machine_id"],
                reading["machine_type"],

                previous_risk,
                risk_level,

                prediction["failure_probability"],
                prediction["threshold"],

                event_type,
                json.dumps(sensor_snapshot)
            ))

        connection.commit()


# --------------------------------------------------
# READ RECENT SENSOR READINGS
# --------------------------------------------------

def get_recent_readings(limit=500):
    """Return the most recent sensor readings."""

    with get_connection() as connection:

        rows = connection.execute("""
            SELECT *
            FROM machine_readings
            ORDER BY id DESC
            LIMIT ?
        """, (limit,)).fetchall()

    return [dict(row) for row in rows]


# --------------------------------------------------
# DATABASE STATISTICS
# --------------------------------------------------

def get_database_stats():
    """Return basic live database statistics."""

    with get_connection() as connection:

        total = connection.execute(
            "SELECT COUNT(*) FROM machine_readings"
        ).fetchone()[0]

        machines = connection.execute(
            "SELECT COUNT(DISTINCT machine_id) FROM machine_readings"
        ).fetchone()[0]

        alerts = connection.execute("""
            SELECT COUNT(*)
            FROM machine_readings
            WHERE risk_level IN ('ELEVATED', 'HIGH')
        """).fetchone()[0]

        risk_events = connection.execute(
            "SELECT COUNT(*) FROM risk_events"
        ).fetchone()[0]

    return {
        "total_readings": total,
        "machines_monitored": machines,
        "risk_alerts": alerts,
        "risk_events": risk_events
    }


# --------------------------------------------------
# HISTORICAL RISK EVENTS
# --------------------------------------------------

def get_risk_history(limit=500):
    """Return historical risk transitions."""

    with get_connection() as connection:

        rows = connection.execute("""
            SELECT *
            FROM risk_events
            ORDER BY id DESC
            LIMIT ?
        """, (limit,)).fetchall()

    return [dict(row) for row in rows]


# --------------------------------------------------
# MACHINE-WISE RISK HISTORY
# --------------------------------------------------

def get_machine_risk_history(machine_id, limit=500):
    """Return risk transitions for a specific machine."""

    with get_connection() as connection:

        rows = connection.execute("""
            SELECT *
            FROM risk_events
            WHERE machine_id = ?
            ORDER BY id DESC
            LIMIT ?
        """, (machine_id, limit)).fetchall()

    return [dict(row) for row in rows]


# --------------------------------------------------
# ALERT HISTORY
# --------------------------------------------------

def get_alert_history(limit=500):
    """Return elevated and high-risk alert events."""

    with get_connection() as connection:

        rows = connection.execute("""
            SELECT *
            FROM risk_events
            WHERE event_type IN (
                'ELEVATED_RISK_ALERT',
                'HIGH_RISK_ALERT'
            )
            ORDER BY id DESC
            LIMIT ?
        """, (limit,)).fetchall()

    return [dict(row) for row in rows]


# --------------------------------------------------
# CURRENT MACHINE RISK
# --------------------------------------------------

def get_current_machine_risks():
    """Return the latest recorded risk state of each machine."""

    with get_connection() as connection:

        rows = connection.execute("""
            SELECT *
            FROM machine_readings AS readings
            WHERE id = (
                SELECT MAX(id)
                FROM machine_readings
                WHERE machine_id = readings.machine_id
            )
            ORDER BY machine_id
        """).fetchall()

    return [dict(row) for row in rows]
