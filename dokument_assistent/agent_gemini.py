"""The agent loop for Google Gemini (default provider, free tier).

We switch off the SDK's automatic function calling so the loop stays
visible: read `response.function_calls`, run the tools, send back
`function_response` parts, repeat. The model's whole `content` goes back
into the history, which keeps Gemini's hidden "thought signatures" intact.
"""
from __future__ import annotations

from datetime import date
from typing import Callable

from google import genai
from google.genai import types

from . import config
from .agent import MAX_STEPS, TOOLS, Answer, ToolBox, system_prompt, user_turn
from .workspace import Workspace

GEMINI_TOOLS = [types.Tool(function_declarations=[
    types.FunctionDeclaration(name=t["name"], description=t["description"], parameters_json_schema=t["parameters"])
    for t in TOOLS])]


class GeminiAgent:
    def __init__(self, workspace: Workspace, client: genai.Client | None = None, model: str | None = None,
                 today: date | None = None):
        self.tools = ToolBox(workspace)
        self.model = model or config.GEMINI_MODEL
        self.today = today or date.today()
        self.client = client or genai.Client(http_options=types.HttpOptions(retry_options=types.HttpRetryOptions(
            attempts=5, initial_delay=2.0, max_delay=60.0, http_status_codes=[429, 500, 503, 504])))
        self.contents: list[types.Content] = []

    def reset(self) -> None:
        self.contents = []
        self.tools = ToolBox(self.tools.ws)

    def ask(self, question: str, on_event: Callable[[dict], None] | None = None) -> Answer:
        answer = Answer("", [], [])

        def log(event: dict) -> None:
            answer.trace.append(event)
            if on_event:
                on_event(event)

        self.contents.append(types.Content(role="user", parts=[types.Part.from_text(text=user_turn(question))]))
        cfg = types.GenerateContentConfig(
            system_instruction=system_prompt(self.today), tools=GEMINI_TOOLS, temperature=0,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True))

        for step in range(1, MAX_STEPS + 1):
            response = self.client.models.generate_content(model=self.model, contents=self.contents, config=cfg)
            if response.usage_metadata:
                u = response.usage_metadata
                answer.input_tokens += u.prompt_token_count or 0
                answer.output_tokens += (u.candidates_token_count or 0) + (u.thoughts_token_count or 0)
            cand = response.candidates[0] if response.candidates else None
            if cand is None or cand.content is None:
                answer.stop_reason = str(getattr(cand, "finish_reason", None) or "blocked")
                answer.text = "The model returned no answer."
                return answer
            answer.stop_reason = str(cand.finish_reason)
            self.contents.append(cand.content)

            calls = response.function_calls or []
            if calls:
                parts = []
                for call in calls:
                    args = dict(call.args or {})
                    log({"type": "tool_call", "step": step, "name": call.name, "input": args})
                    try:
                        result = self.tools.run(call.name, args)
                    except Exception as e:
                        result = {"error": f"{type(e).__name__}: {e}"}
                    parts.append(types.Part.from_function_response(name=call.name, response=result))
                self.contents.append(types.Content(role="user", parts=parts))
                continue

            text = "".join(p.text for p in cand.content.parts or [] if p.text and not p.thought)
            answer.text, answer.citations = self.tools.render_with_citations(text)
            return answer

        answer.text, answer.stop_reason = f"Stopped after {MAX_STEPS} steps without an answer.", "max_steps"
        return answer
