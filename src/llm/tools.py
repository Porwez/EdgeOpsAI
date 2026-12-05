
"""LangChain tools for EdgeOps AI."""
import json

from ..live_store import get_current_machine_risks
from typing import Literal

from langchain_core.tools import tool

from ..predict import predict
from ..explainer import explain_prediction
from ..rag.retriever import search_maintenance_knowledge


@tool
def predict_machine_failure(
    air_temperature: float,
    process_temperature: float,
    rotational_speed: float,
    torque: float,
    tool_wear: float,
    machine_type: Literal["L", "M", "H"],
) -> dict:
    """Predict industrial machine failure using the trained XGBoost model."""

    return predict(
        air_temperature=air_temperature,
        process_temperature=process_temperature,
        rotational_speed=rotational_speed,
        torque=torque,
        tool_wear=tool_wear,
        machine_type=machine_type,
    )


@tool
def explain_machine_prediction(
    air_temperature: float,
    process_temperature: float,
    rotational_speed: float,
    torque: float,
    tool_wear: float,
    machine_type: Literal["L", "M", "H"],
) -> dict:
    """Explain a machine failure prediction using SHAP feature contributions."""

    return explain_prediction(
        air_temperature=air_temperature,
        process_temperature=process_temperature,
        rotational_speed=rotational_speed,
        torque=torque,
        tool_wear=tool_wear,
        machine_type=machine_type,
    )


@tool
def search_maintenance_manuals(query: str) -> dict:
    """Search industrial maintenance manuals for relevant technical information.

    Use this tool for questions about bearing inspection, lubrication,
    condition monitoring, troubleshooting, bearing damage and maintenance
    procedures. Returns passages with source filenames and PDF page numbers.
    """

    return search_maintenance_knowledge(query=query, k=4)


@tool
def get_machine_health(machine_id: str) -> dict:
    """Retrieve the latest live sensor readings, failure prediction,
    risk level and SHAP explanation for a specific industrial machine."""

    if not machine_id or not machine_id.strip():
        return {"error": "Machine ID cannot be empty."}

    machines = get_current_machine_risks()

    machine = next(
        (
            item for item in machines
            if item["machine_id"].upper() == machine_id.strip().upper()
        ),
        None
    )

    if machine is None:
        return {
            "error": f"Machine {machine_id} was not found.",
            "available_machines": [
                item["machine_id"] for item in machines
            ]
        }

    result = dict(machine)

    # Convert stored SHAP JSON into structured data.
    if result.get("shap_contributions"):
        try:
            result["shap_contributions"] = json.loads(
                result["shap_contributions"]
            )
        except (json.JSONDecodeError, TypeError):
            result["shap_contributions"] = []

    return result

EDGEOPS_TOOLS = [
    predict_machine_failure,
    explain_machine_prediction,
    search_maintenance_manuals,
    get_machine_health,
]
