"""Example AgentLoom plugin: count words in one workspace text file.

Run from the repository root:
  python -m agentloom --plugin-dir examples/plugins --permission-mode safe \
      --base-url ... --model ... "Count the words in README.md with word_count."
"""

from __future__ import annotations

import json

from agentloom.tools import Tool, ToolError, ToolResult


def word_count(args, ctx):
    path = ctx.workspace.resolve(args["path"])
    if not path.is_file():
        raise ToolError(f"not a file: {args['path']!r}")
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ToolError(f"cannot read {args['path']!r} as UTF-8 text: {exc}") from exc
    return ToolResult(
        json.dumps(
            {"path": args["path"], "words": len(text.split()), "characters": len(text)},
            ensure_ascii=False,
        )
    )


def register(registry) -> None:
    registry.register(
        Tool(
            name="word_count",
            description="Count words and characters in one workspace text file.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Workspace-relative path to a UTF-8 text file.",
                    }
                },
                "required": ["path"],
                "additionalProperties": False,
            },
            handler=word_count,
            # This example only reads through the workspace boundary, so safe
            # mode allows it without an explicit --allow word_count.
            mutating=False,
            tags=("example", "read"),
        )
    )
