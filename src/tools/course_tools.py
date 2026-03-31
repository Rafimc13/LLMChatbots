from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


LAB_SCHEDULE = {
    "week 1": "Week 1 covers prompting basics, message roles, and a memory-enabled chatbot.",
    "week 2": "Week 2 covers tool calling, schema-first outputs, and validation of model responses.",
    "week 3": "Week 3 covers orchestrators, subagents, and retrieval-augmented generation.",
    "rag": "The RAG lab is introduced in week 3 after embeddings and similarity search are explained.",
    "tools": "The tool-calling lab is scheduled in week 2 and includes three local Python tools.",
}


DATASETS = {
    "retail": {
        "rows": 12000,
        "target": "forecast next-week demand",
        "features": ["store_id", "sku", "promo_flag", "week", "sales_units"],
    },
    "support": {
        "rows": 8500,
        "target": "classify support ticket priority",
        "features": ["ticket_text", "channel", "region", "customer_tier"],
    },
    "sensor": {
        "rows": 42000,
        "target": "detect machine anomalies",
        "features": ["temperature", "vibration", "pressure", "rpm"],
    },
}


HARDWARE_SPEEDUPS = {
    "cpu": 1.0,
    "t4": 3.0,
    "l4": 5.5,
    "a100": 14.0,
}


MODEL_COMPLEXITY = {
    "logistic regression": 1.0,
    "xgboost": 1.8,
    "bert-mini": 4.0,
    "bert-base": 7.0,
}


@dataclass(slots=True)
class LocalTool:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., str]

    def to_openai_tool(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


def get_lab_schedule(topic: str) -> str:
    """Return the course schedule entry for a requested topic or week."""
    normalized = topic.strip().lower()
    return LAB_SCHEDULE.get(
        normalized,
        "No exact schedule entry was found. Available keys: week 1, week 2, week 3, rag, tools.",
    )


def lookup_dataset(dataset_name: str) -> str:
    """Return a short profile for one of the teaching datasets."""
    normalized = dataset_name.strip().lower()
    dataset = DATASETS.get(normalized)
    if dataset is None:
        return "Dataset not found. Available datasets: retail, support, sensor."

    feature_list = ", ".join(dataset["features"])
    return (
        f"Dataset '{normalized}' has {dataset['rows']} rows, target '{dataset['target']}', "
        f"and features: {feature_list}."
    )


def estimate_training_time(model_name: str, dataset_rows: int, hardware: str) -> str:
    """Return a rough training estimate for common classroom model and hardware combinations."""
    normalized_model = model_name.strip().lower()
    normalized_hardware = hardware.strip().lower()
    complexity = MODEL_COMPLEXITY.get(normalized_model, 2.0)
    speedup = HARDWARE_SPEEDUPS.get(normalized_hardware, 1.0)
    minutes = max(1.0, (dataset_rows / 10000.0) * complexity * 8.0 / speedup)
    return (
        f"Estimated training time for {model_name} on {hardware} with {dataset_rows} rows is "
        f"about {minutes:.1f} minutes. This is a classroom estimate, not a benchmark."
    )


def build_course_tools() -> list[LocalTool]:
    return [
        LocalTool(
            name="get_lab_schedule",
            description="Look up the AI Data Factory lab schedule by week or topic.",
            parameters={
                "type": "object",
                "properties": {
                    "topic": {
                        "type": "string",
                        "description": "Week or topic, for example 'week 2' or 'rag'.",
                    }
                },
                "required": ["topic"],
                "additionalProperties": False,
            },
            handler=get_lab_schedule,
        ),
        LocalTool(
            name="lookup_dataset",
            description="Look up the size, target, and features of a teaching dataset.",
            parameters={
                "type": "object",
                "properties": {
                    "dataset_name": {
                        "type": "string",
                        "description": "Dataset name such as retail, support, or sensor.",
                    }
                },
                "required": ["dataset_name"],
                "additionalProperties": False,
            },
            handler=lookup_dataset,
        ),
        LocalTool(
            name="estimate_training_time",
            description="Estimate a rough classroom training time for a model, dataset size, and hardware.",
            parameters={
                "type": "object",
                "properties": {
                    "model_name": {
                        "type": "string",
                        "description": "Model family such as logistic regression, xgboost, bert-mini, or bert-base.",
                    },
                    "dataset_rows": {
                        "type": "integer",
                        "description": "Approximate number of training rows.",
                    },
                    "hardware": {
                        "type": "string",
                        "description": "Hardware label such as cpu, t4, l4, or a100.",
                    },
                },
                "required": ["model_name", "dataset_rows", "hardware"],
                "additionalProperties": False,
            },
            handler=estimate_training_time,
        ),
    ]
