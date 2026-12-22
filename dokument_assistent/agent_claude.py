"""The agent loop for Anthropic Claude (set DOKU_PROVIDER=claude).

Same loop as agent_gemini.py, Claude's spelling: `stop_reason == "tool_use"`
means "run these tools"; results go back as `tool_result` blocks in a user turn.
"""
from __future__ import annotations

from datetime import date
from typing import Callable

import anthropic

from . import config
from .agent import MAX_STEPS, TOOLS, Answer, ToolBox, system_prompt, tool_result_text, user_turn
from .workspace import Workspace

CLAUDE_TOOLS = [{"name": t["name"], "description": t["description"], "input_schema": t["parameters"]} for t in TOOLS]


class ClaudeAgent:
    def __init__(self, workspace: Workspace, client: anthropic.Anthropic | None = None, model: str | None = None,
                 today: date | None = None):
        self.tools = ToolBox(workspace)
        self.model = model or config.CLAUDE_MODEL
        self.today = today or date.today()
        self.client = client or anthropic.Anthropic(max_retries=4)
        self.messages: list = []

    def reset(self) -> None:
        self.messages = []
        self.tools = ToolBox(self.tools.ws)

    def ask(self, question: str, on_event: Callable[[dict], None] | None = None) -> Answer:
        answer = Answer("", [], [])
        self.messages.append({"role": "user", "content": user_turn(question)})
        for step in range(1, MAX_STEPS + 1):
            msg = self.client.messages.create(model=self.model, max_tokens=4096, system=system_prompt(self.today),
                                              tools=CLAUDE_TOOLS, messages=self.messages)
            answer.input_tokens += msg.usage.input_tokens
            answer.output_tokens += msg.usage.output_tokens
            answer.stop_reason = msg.stop_reason
            self.messages.append({"role": "assistant", "content": msg.content})
            if msg.stop_reason == "tool_use":
                results = []
                for block in msg.content:
                    if block.type != "tool_use":
                        continue
                    event = {"type": "tool_call", "step": step, "name": block.name, "input": dict(block.input)}
                    answer.trace.append(event)
                    if on_event:
                        on_event(event)
                    try:
                        out = self.tools.run(block.name, dict(block.input))
                    except Exception as e:
                        out = {"error": f"{type(e).__name__}: {e}"}
                    results.append({"type": "tool_result", "tool_use_id": block.id, "content": tool_result_text(out)})
                self.messages.append({"role": "user", "content": results})
                continue
            text = "".join(b.text for b in msg.content if b.type == "text")
            answer.text, answer.citations = self.tools.render_with_citations(text)
            return answer
        answer.text, answer.stop_reason = f"Stopped after {MAX_STEPS} steps without an answer.", "max_steps"
        return answer
