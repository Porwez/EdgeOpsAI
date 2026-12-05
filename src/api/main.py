
import json
from src.llm.agent import ask_edgeops_structured
from fastapi import Query

from src.live_store import (
    get_current_machine_risks,
    get_recent_readings,
    get_alert_history,
    get_risk_history
)
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Literal
from src.explainer import explain_prediction


from src.predict import predict


# -----------------------------------------
# FASTAPI APPLICATION
# -----------------------------------------

app = FastAPI(
    title="EdgeOps AI API",
    description="AI-powered industrial predictive maintenance API",
    version="1.0.0"
)


# -----------------------------------------
# REQUEST VALIDATION
# -----------------------------------------

class MachineSensorInput(BaseModel):

    machine_id: str = Field(
        default="MACHINE_001",
        description="Unique machine identifier"
    )

    machine_type: Literal["L", "M", "H"]

    air_temperature: float = Field(
        ..., gt=0, description="Air temperature in Kelvin"
    )

    process_temperature: float = Field(
        ..., gt=0, description="Process temperature in Kelvin"
    )

    rotational_speed: float = Field(
        ..., gt=0, description="Rotational speed in RPM"
    )

    torque: float = Field(
        ..., gt=0, description="Torque in Nm"
    )

    tool_wear: float = Field(
        ..., ge=0, description="Tool wear in minutes"
    )
class AgentQuestion(BaseModel):
    question: str = Field(
        ...,
        min_length=3,
        max_length=2000,
        description="Question about machine health or maintenance"
    )

# -----------------------------------------
# HEALTH CHECK
# -----------------------------------------

@app.get("/")
def root():
    return {
        "project": "EdgeOps AI",
        "status": "running",
        "message": "Predictive Maintenance API is operational"
    }


@app.get("/health")
def health_check():
    return {"status": "healthy"}


# -----------------------------------------
# MACHINE FAILURE PREDICTION
# -----------------------------------------

@app.post("/predict")
def predict_failure(sensor: MachineSensorInput):

    try:

        result = predict(
            air_temperature=sensor.air_temperature,
            process_temperature=sensor.process_temperature,
            rotational_speed=sensor.rotational_speed,
            torque=sensor.torque,
            tool_wear=sensor.tool_wear,
            machine_type=sensor.machine_type
        )

        return {
            "machine_id": sensor.machine_id,
            "model": result["model_name"],
            "failure_probability": result["failure_probability"],
            "failure_probability_percent": round(
                result["failure_probability"] * 100, 2
            ),
            "model_threshold": result["threshold"],
            "predicted_status": result["predicted_status"],
            "input_sensors": result["input_summary"]
        }

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )
@app.post("/explain")
def explain_machine_failure(sensor: MachineSensorInput):
    try:
        result = explain_prediction(
            air_temperature=sensor.air_temperature,
            process_temperature=sensor.process_temperature,
            rotational_speed=sensor.rotational_speed,
            torque=sensor.torque,
            tool_wear=sensor.tool_wear,
            machine_type=sensor.machine_type
        )

        return {
            "machine_id": sensor.machine_id,
            "failure_probability": result["failure_probability"],
            "predicted_status": result["predicted_status"],
            "base_value": result["base_value"],
            "reconstructed_probability": result["reconstructed_probability"],
            "additivity_difference": result["additivity_difference"],
            "feature_contributions": result["feature_contributions"]
        }

    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))

def format_database_records(records):
    """Convert JSON strings stored in SQLite into Python objects."""
    formatted = []

    for record in records:
        item = dict(record)

        for field in ["shap_contributions", "sensor_snapshot"]:
            if item.get(field):
                try:
                    item[field] = json.loads(item[field])
                except (json.JSONDecodeError, TypeError):
                    pass

        formatted.append(item)

    return formatted


@app.get("/machines")
def get_machines():
    """Return the latest status of all monitored machines."""
    try:
        machines = get_current_machine_risks()

        return {
            "total_machines": len(machines),
            "machines": format_database_records(machines)
        }
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))


@app.get("/readings")
def get_sensor_readings(
    limit: int = Query(default=100, ge=1, le=2000)
):
    """Return recent machine sensor readings."""
    try:
        readings = get_recent_readings(limit)

        return {
            "total_readings": len(readings),
            "readings": format_database_records(readings)
        }
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))


@app.get("/alerts")
def get_machine_alerts(
    limit: int = Query(default=100, ge=1, le=2000)
):
    """Return historical machine risk alerts."""
    try:
        alerts = get_alert_history(limit)

        return {
            "total_alerts": len(alerts),
            "alerts": format_database_records(alerts)
        }
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))


@app.get("/risk-history")
def get_machine_risk_history(
    limit: int = Query(default=100, ge=1, le=2000)
):
    """Return historical machine risk transitions."""
    try:
        history = get_risk_history(limit)

        return {
            "total_events": len(history),
            "risk_history": format_database_records(history)
        }
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))


@app.post("/ask")
def ask_ai_agent(request: AgentQuestion):
    try:
        result = ask_edgeops_structured(request.question)

        return {
            "question": request.question,
            "answer": result["answer"],
            "sources": result["sources"],
            "agent": "Gemini + LangGraph",
            "status": "success"
        }

    except Exception as error:
        print(f"AI agent error: {error}")

        raise HTTPException(
            status_code=500,
            detail="AI agent could not process the request. Check API logs."
        )

@app.post("/machines/{machine_id}/ask")
def ask_about_machine(
    machine_id: str,
    request: AgentQuestion
):
    """
    Ask an AI question about a specific monitored machine.
    """

    try:
        # Check whether the machine exists.
        machines = get_current_machine_risks()

        machine_exists = any(
            item["machine_id"].upper() == machine_id.upper()
            for item in machines
        )

        if not machine_exists:
            raise HTTPException(
                status_code=404,
                detail={
                    "error": f"Machine {machine_id} not found.",
                    "available_machines": [
                        item["machine_id"] for item in machines
                    ]
                }
            )

        # Include the machine ID in the question so Gemini
        # knows which machine the user is asking about.
        question = (
            f"The user is asking about machine {machine_id}. "
            f"Use get_machine_health to retrieve its latest live data. "
            f"User question: {request.question}"
        )

        result = ask_edgeops_structured(question)

        return {
            "machine_id": machine_id,
            "question": request.question,
            "answer": result["answer"],
            "sources": result["sources"],
            "agent": "Gemini + LangGraph",
            "status": "success"
        }

    except HTTPException:
        raise

    except Exception as error:
        print(f"Machine AI error: {error}")

        raise HTTPException(
            status_code=500,
            detail="Machine AI analysis failed. Check API logs."
        )
