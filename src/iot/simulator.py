
import random
import time
from datetime import datetime, timezone


class MachineSimulator:
    """
    Simulates industrial machine sensor readings.
    """

    def __init__(self, machine_id, machine_type="M"):
        self.machine_id = machine_id
        self.machine_type = machine_type

        self.air_temperature = 300.0
        self.process_temperature = 310.0
        self.rotational_speed = 1500.0
        self.torque = 40.0
        self.tool_wear = 100.0

    def generate_reading(self):
        """
        Generate one sensor reading with realistic variations.
        """

        self.air_temperature += random.uniform(-0.5, 0.5)
        self.process_temperature += random.uniform(-0.5, 0.5)

        self.rotational_speed += random.uniform(-30, 30)
        self.torque += random.uniform(-2, 2)

        self.tool_wear += random.uniform(0.0, 0.5)

        # Keep sensor readings within reasonable ranges.
        self.air_temperature = max(295, min(310, self.air_temperature))
        self.process_temperature = max(305, min(320, self.process_temperature))
        self.rotational_speed = max(1200, min(1800, self.rotational_speed))
        self.torque = max(20, min(70, self.torque))
        self.tool_wear = min(250, self.tool_wear)

        # Occasionally simulate abnormal operating conditions.
        if random.random() < 0.05:
            self.torque = random.uniform(60, 70)
            self.rotational_speed = random.uniform(1200, 1300)

        return {
            "machine_id": self.machine_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "machine_type": self.machine_type,
            "air_temperature": round(self.air_temperature, 2),
            "process_temperature": round(self.process_temperature, 2),
            "rotational_speed": round(self.rotational_speed, 2),
            "torque": round(self.torque, 2),
            "tool_wear": round(self.tool_wear, 2),
        }


def generate_sensor_data(interval=2):
    """
    Continuously generate readings from three machines.
    """

    machines = [
        MachineSimulator("MACHINE_001", "M"),
        MachineSimulator("MACHINE_002", "L"),
        MachineSimulator("MACHINE_003", "H"),
    ]

    while True:
        for machine in machines:
            yield machine.generate_reading()

        time.sleep(interval)


if __name__ == "__main__":
    for reading in generate_sensor_data():
        print(reading)
