
import json
import logging
import os
import signal
import sys
from pathlib import Path

from kafka import KafkaProducer
from kafka.errors import KafkaError

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.iot.simulator import generate_sensor_data


KAFKA_BOOTSTRAP_SERVERS = os.getenv(
    "KAFKA_BOOTSTRAP_SERVERS",
    "localhost:9092"
)

KAFKA_TOPIC = "machine-sensor-data"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)

running = True


def stop_producer(signum, frame):
    """Gracefully stop the producer."""
    global running
    running = False
    logger.info("Shutdown signal received.")


def create_producer():
    """Create and return a Kafka producer."""

    return KafkaProducer(
        bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
        key_serializer=lambda key: key.encode("utf-8"),
        value_serializer=lambda value: json.dumps(value).encode("utf-8"),
        acks="all",
        retries=5,
        max_in_flight_requests_per_connection=1,
    )


def publish_sensor_data():
    """Continuously publish simulated sensor readings to Kafka."""

    producer = create_producer()

    logger.info("Connected to Kafka at %s", KAFKA_BOOTSTRAP_SERVERS)
    logger.info("Publishing messages to topic: %s", KAFKA_TOPIC)

    message_count = 0

    try:
        for reading in generate_sensor_data(interval=2):

            if not running:
                break

            machine_id = reading["machine_id"]

            future = producer.send(
                topic=KAFKA_TOPIC,
                key=machine_id,
                value=reading,
            )

            try:
                metadata = future.get(timeout=10)
                message_count += 1

                logger.info(
                    "Published event #%d | Machine: %s | "
                    "Partition: %s | Offset: %s",
                    message_count,
                    machine_id,
                    metadata.partition,
                    metadata.offset,
                )

            except KafkaError:
                logger.exception(
                    "Failed to publish reading for %s",
                    machine_id,
                )

    except KeyboardInterrupt:
        logger.info("Producer interrupted by user.")

    finally:
        producer.flush()
        producer.close()
        logger.info("Producer stopped. Total published: %d", message_count)


if __name__ == "__main__":
    signal.signal(signal.SIGINT, stop_producer)
    signal.signal(signal.SIGTERM, stop_producer)

    publish_sensor_data()
