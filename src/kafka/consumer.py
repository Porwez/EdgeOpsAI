
import json
import logging
import signal
import sys
import time
from pathlib import Path

from kafka import KafkaConsumer
from kafka.errors import KafkaError

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.predict import predict


# Kafka configuration
KAFKA_BOOTSTRAP_SERVERS = "kafka:9092"
KAFKA_TOPIC = "machine-sensor-data"
KAFKA_GROUP_ID = "edgeops-prediction-consumer"

# Logging configuration
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)

running = True


def stop_consumer(signum, frame):
    """Gracefully stop the consumer."""
    global running
    running = False
    logger.info("Shutdown signal received.")


def create_consumer():
    """Create Kafka consumer."""

    return KafkaConsumer(
        KAFKA_TOPIC,
        bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
        group_id=KAFKA_GROUP_ID,
        auto_offset_reset="latest",
        enable_auto_commit=True,
        value_deserializer=lambda value: json.loads(
            value.decode("utf-8")
        ),
        request_timeout_ms=40000,
        session_timeout_ms=15000,
        heartbeat_interval_ms=5000,
        reconnect_backoff_ms=1000,
        reconnect_backoff_max_ms=10000,
    )


def process_sensor_reading(reading):
    """Run XGBoost prediction on incoming sensor data."""

    required_fields = [
        "machine_id",
        "machine_type",
        "air_temperature",
        "process_temperature",
        "rotational_speed",
        "torque",
        "tool_wear",
    ]

    missing_fields = [
        field for field in required_fields
        if field not in reading
    ]

    if missing_fields:
        raise ValueError(
            f"Missing sensor fields: {missing_fields}"
        )

    result = predict(
        air_temperature=float(reading["air_temperature"]),
        process_temperature=float(reading["process_temperature"]),
        rotational_speed=float(reading["rotational_speed"]),
        torque=float(reading["torque"]),
        tool_wear=float(reading["tool_wear"]),
        machine_type=reading["machine_type"],
    )

    failure_probability = (
        result["failure_probability"] * 100
    )

    logger.info(
        "\n"
        "==================================================\n"
        "MACHINE HEALTH REPORT\n"
        "==================================================\n"
        "Machine ID          : %s\n"
        "Machine Type        : %s\n"
        "Air Temperature     : %s K\n"
        "Process Temperature : %s K\n"
        "Rotational Speed    : %s RPM\n"
        "Torque              : %s Nm\n"
        "Tool Wear           : %s min\n"
        "--------------------------------------------------\n"
        "Predicted Status    : %s\n"
        "Failure Probability : %.2f%%\n"
        "Decision Threshold : %.2f%%\n"
        "==================================================",
        reading["machine_id"],
        reading["machine_type"],
        reading["air_temperature"],
        reading["process_temperature"],
        reading["rotational_speed"],
        reading["torque"],
        reading["tool_wear"],
        result["predicted_status"],
        failure_probability,
        result["threshold"] * 100,
    )

    return result


def start_consumer():
    """Continuously consume and process Kafka sensor events."""

    consumer = None
    processed_count = 0
    failed_count = 0

    try:
        consumer = create_consumer()

        logger.info(
            "Connected to Kafka: %s",
            KAFKA_BOOTSTRAP_SERVERS,
        )

        logger.info("Subscribed to topic: %s", KAFKA_TOPIC)

        while running:

            try:
                records = consumer.poll(
                    timeout_ms=1000,
                    max_records=10,
                )

                for topic_partition, messages in records.items():

                    for message in messages:

                        if not running:
                            break

                        try:
                            process_sensor_reading(message.value)
                            processed_count += 1

                            logger.info(
                                "Processed event #%d | "
                                "Partition: %d | Offset: %d",
                                processed_count,
                                message.partition,
                                message.offset,
                            )

                        except (
                            KeyError,
                            TypeError,
                            ValueError,
                        ):
                            failed_count += 1
                            logger.exception(
                                "Invalid sensor event."
                            )

                        except Exception:
                            failed_count += 1
                            logger.exception(
                                "Prediction failed."
                            )

            except KafkaError:
                logger.exception("Kafka communication error.")
                time.sleep(2)

    except KeyboardInterrupt:
        logger.info("Consumer interrupted by user.")

    except Exception:
        logger.exception("Unable to initialize Kafka consumer.")

    finally:
        if consumer is not None:
            consumer.close()

        logger.info(
            "Consumer stopped. Processed: %d | Failed: %d",
            processed_count,
            failed_count,
        )


if __name__ == "__main__":
    signal.signal(signal.SIGINT, stop_consumer)
    signal.signal(signal.SIGTERM, stop_consumer)

    start_consumer()
