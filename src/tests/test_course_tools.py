from __future__ import annotations

from src.tools.course_tools import (
    build_course_tools,
    estimate_training_time,
    get_lab_schedule,
    lookup_dataset,
)


def test_build_course_tools_returns_three_tools() -> None:
    tools = build_course_tools()

    assert len(tools) == 3
    assert [tool.name for tool in tools] == [
        "get_lab_schedule",
        "lookup_dataset",
        "estimate_training_time",
    ]


def test_get_lab_schedule_normalizes_input() -> None:
    result = get_lab_schedule("  WEEK 2 ")

    assert "tool calling" in result.lower()


def test_lookup_dataset_returns_known_dataset_profile() -> None:
    result = lookup_dataset("support")

    assert "8500" in result
    assert "ticket_text" in result


def test_lookup_dataset_returns_helpful_unknown_message() -> None:
    result = lookup_dataset("unknown")

    assert "Dataset not found" in result
    assert "retail" in result


def test_estimate_training_time_is_deterministic_and_bounded() -> None:
    result = estimate_training_time("bert-mini", 10000, "t4")

    assert "about 10.7 minutes" in result
    assert "classroom estimate" in result