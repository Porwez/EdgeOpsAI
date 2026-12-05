
import json
import logging
import os
import time

from kafka import KafkaConsumer
from kafka.errors import KafkaError

from src.predict import predict
from src.explainer import explain_prediction
from src.live_store import initialize_database, save_reading


# Configuration
KAFKA_BOOTSTRAP_SERVERS = os.getenv(
    "KAFKA_BOOTSTRAP_SERVERS", "kafka:9092"
)

KAFKA_TOPIC = "machine-sensor-data"
CONSUMER_GROUP = "edgeops-dashboard-consumer"

RISK_ALERT_THRESHOLD = 0.20

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)


def validate_reading(reading):
    """Check that all required sensor fields are present."""
    required_fields = [
        "machine_id",
        "machine_type",
        "air_temperature",
        "process_temperature",
        "rotational_speed",
        "torque",
        "tool_wear"
    ]

    missing = [
        field for field in required_fields
        if field not in reading
    ]

    if missing:
        raise ValueError(f"Missing sensor fields: {missing}")


def get_prediction(reading):
    """Run the existing XGBoost prediction pipeline."""
    return predict(
        air_temperature=reading["air_temperature"],
        process_temperature=reading["process_temperature"],
        rotational_speed=reading["rotational_speed"],
        torque=reading["torque"],
        tool_wear=reading["tool_wear"],
        machine_type=reading["machine_type"]
    )


def determine_risk(probability, model_threshold):
    """Classify operational risk separately from model classification."""

    if probability >= model_threshold:
        return "HIGH"

    if probability >= RISK_ALERT_THRESHOLD:
        return "ELEVATED"

    return "LOW"


def get_shap_explanation(reading, probability):
    """Run SHAP only when the operational risk threshold is reached."""

    if probability < RISK_ALERT_THRESHOLD:
        return None

    try:
        return explain_prediction(
            air_temperature=reading["air_temperature"],
            process_temperature=reading["process_temperature"],
            rotational_speed=reading["rotational_speed"],
            torque=reading["torque"],
            tool_wear=reading["tool_wear"],
            machine_type=reading["machine_type"]
        )

    except Exception:
        logger.exception("SHAP explanation failed")
        return None


def process_reading(reading):
    """Predict, assess risk, explain and save one event."""

    validate_reading(reading)

    prediction = get_prediction(reading)

    probability = prediction["failure_probability"]
    model_threshold = prediction["threshold"]

    risk_level = determine_risk(
        probability,
        model_threshold
    )

    explanation = get_shap_explanation(
        reading,
        probability
    )

    save_reading(
        reading=reading,
        prediction=prediction,
        risk_level=risk_level,
        explanation=explanation
    )

    logger.info(
        "Machine: %s | Type: %s | Failure Probability: %.2f%% | "
        "Model Threshold: %.2f%% | Status: %s | Risk: %s",
        reading["machine_id"],
        reading["machine_type"],
        probability * 100,
        model_threshold * 100,
        prediction["predicted_status"],
        risk_level
    )

    if risk_level in ("ELEVATED", "HIGH"):
        logger.warning(
            "RISK ALERT: Machine %s has %.2f%% predicted failure probability",
            reading["machine_id"],
            probability * 100
        )

    if explanation:
        logger.info("SHAP explanation saved for %s", reading["machine_id"])


def create_consumer():
    """Connect to Kafka with an independent consumer group."""

    return KafkaConsumer(
        KAFKA_TOPIC,
        bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
        group_id=CONSUMER_GROUP,
        auto_offset_reset="latest",
        enable_auto_commit=True,
        value_deserializer=lambda value: json.loads(
            value.decode("utf-8")
        ),
        request_timeout_ms=40000,
        session_timeout_ms=15000,
        heartbeat_interval_ms=5000,
        reconnect_backoff_ms=1000,
        reconnect_backoff_max_ms=10000
    )


def main():
    logger.info("Initializing live monitoring database...")
    initialize_database()

    logger.info("Connecting dashboard consumer to Kafka...")

    consumer = None

    while consumer is None:
        try:
            consumer = create_consumer()
            logger.info("Connected to Kafka topic: %s", KAFKA_TOPIC)

        except KafkaError:
            logger.exception("Kafka connection failed. Retrying in 5 seconds.")
            time.sleep(5)

    try:
        logger.info("EdgeOps AI live monitoring consumer started.")

        while True:
            records = consumer.poll(
                timeout_ms=1000,
                max_records=10
            )

            for partition_records in records.values():
                for message in partition_records:
                    try:
                        process_reading(message.value)

                        logger.info(
                            "Saved event | Partition: %s | Offset: %s",
                            message.partition,
                            message.offset
                        )

                    except Exception:
                        logger.exception("Failed to process sensor event")

    except KeyboardInterrupt:
        logger.info("Stopping dashboard consumer...")

    finally:
        if consumer is not None:
            consumer.close()

        logger.info("Dashboard consumer stopped.")


if __name__ == "__main__":
    main()
