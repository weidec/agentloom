"""Session plan memory and the explicit finish path."""

from __future__ import annotations

import json
from typing import Any

from .base import ToolContext, ToolResult

TODO_STATUSES = ("pending", "in_progress", "completed")


def update_todos(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    todos = [
        {"content": item["content"], "status": item["status"]}
        for item in args["todos"]
    ]
    note = args["note"] if "note" in args else ctx.session.todo_note
    ctx.session.set_todos(todos, note)
    return ToolResult(
        json.dumps(
            {"ok": True, "todos": ctx.session.todos, "note": ctx.session.todo_note},
            ensure_ascii=False,
            indent=2,
        )
    )


def get_todos(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    del args
    return ToolResult(
        json.dumps(
            {"todos": ctx.session.todos, "note": ctx.session.todo_note},
            ensure_ascii=False,
            indent=2,
        )
    )


def finish(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    del ctx
    return ToolResult(content=args["answer"], terminal=True)


TODO_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "todos": {
            "type": "array",
            "maxItems": 50,
            "items": {
                "type": "object",
                "properties": {
                    "content": {"type": "string", "minLength": 1, "maxLength": 500},
                    "status": {"type": "string", "enum": list(TODO_STATUSES)},
                },
                "required": ["content", "status"],
                "additionalProperties": False,
            },
        },
        "note": {
            "type": "string",
            "maxLength": 4000,
            "description": "Optional short working note. Omit to keep the existing note; send an empty string to clear it.",
        },
    },
    "required": ["todos"],
    "additionalProperties": False,
}


def control_tools():
    from .base import Tool

    return [
        Tool(
            name="update_todos",
            description=(
                "Replace the session's todo/plan list and optionally set a short working note. "
                "Use this for multi-step work so the plan survives context compaction and resume. "
                "Keep exactly one item in_progress when actively working on it."
            ),
            parameters=TODO_SCHEMA,
            handler=update_todos,
            mutating=False,
            tags=("planning",),
        ),
        Tool(
            name="get_todos",
            description="Read the current session todo list and working note.",
            parameters={"type": "object", "properties": {}, "additionalProperties": False},
            handler=get_todos,
            mutating=False,
            tags=("planning",),
        ),
        Tool(
            name="finish",
            description=(
                "Finish the run with a final answer. Use this instead of a plain final message when "
                "you want to end immediately; the answer is returned verbatim and never truncated."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "answer": {
                        "type": "string",
                        "minLength": 1,
                        "description": "The complete final answer for the user.",
                    }
                },
                "required": ["answer"],
                "additionalProperties": False,
            },
            handler=finish,
            mutating=False,
            tags=("control",),
        ),
    ]
