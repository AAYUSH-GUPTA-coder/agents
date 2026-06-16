from rich.console import Console
from rich.markdown import Markdown
from dotenv import load_dotenv
from openai import OpenAI
import json
import os

load_dotenv(override=True)

# Two parallel lists: todos[i] is the task description, completed[i] is its done flag
todos = []
completed = []

# Google exposes a Gemini endpoint that is wire-compatible with the OpenAI API,
# so we can reuse the openai SDK by just swapping the base_url and api_key.
gemini = OpenAI(
    api_key=os.getenv("GOOGLE_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)


def show(text):
    # Rich can render markup like [green] and [strike]; fall back to plain print if it fails
    try:
        Console().print(Markdown(text))
    except Exception:
        print(text)


def get_todo_report() -> str:
    result = ""
    for index, todo in enumerate(todos):
        if completed[index]:
            # Completed todos are shown in green with strikethrough using Rich markup
            result += f"Todo #{index + 1}: [green][strike]{todo}[/strike][/green]\n"
        else:
            result += f"Todo #{index + 1}: {todo}\n"
    show(result)
    return result


def create_todos(descriptions: list[str]) -> str:
    # Append new items and matching False flags to keep both lists in sync
    todos.extend(descriptions)
    completed.extend([False] * len(descriptions))
    return get_todo_report()


def mark_complete(index: int, completion_notes: str) -> str:
    # index is 1-based (human-friendly), so subtract 1 for the 0-based list
    if 1 <= index <= len(todos):
        completed[index - 1] = True
    else:
        return "No todo at this index."
    Console().print(Markdown(completion_notes))
    return get_todo_report()


# # Quick smoke-test of the todo functions before the AI loop runs
# # todos, completed = [], []

# create_todos(["Buy groceries", "Finish extra lab", "Eat banana"])

# mark_complete(1, "bought")

# --- Tool schemas (OpenAI function-calling format) ---
# These JSON objects describe each tool's name, purpose, and parameters so the
# LLM knows what it can call and how to format the arguments.

create_todos_json = {
    "name": "create_todos",
    "description": "Add new todos from a list of descriptions and return the full list",
    "parameters": {
        "type": "object",
        "properties": {
            "descriptions": {
                "type": "array",
                "items": {"type": "string"},
                "title": "Descriptions",
            }
        },
        "required": ["descriptions"],
        "additionalProperties": False,
    },
}

mark_complete_json = {
    "name": "mark_complete",
    "description": "Mark complete the todo at the given position (starting from 1) and return the full list",
    "parameters": {
        "properties": {
            "index": {
                "description": "The 1-based index of the todo to mark as complete",
                "title": "Index",
                "type": "integer",
            },
            "completion_notes": {
                "description": "Notes about how you completed the todo in rich console markup",
                "title": "Completion Notes",
                "type": "string",
            },
        },
        "required": ["index", "completion_notes"],
        "type": "object",
        "additionalProperties": False,
    },
}

# Wrap schemas in the envelope format the OpenAI / Gemini /chat/completions endpoint expects
tools = [
    {"type": "function", "function": create_todos_json},
    {"type": "function", "function": mark_complete_json},
]


def handle_tool_calls(tool_calls):
    results = []
    for tool_call in tool_calls:
        tool_name = tool_call.function.name
        arguments = json.loads(tool_call.function.arguments)
        # Resolve the tool name to the actual Python function at runtime via globals()
        tool = globals().get(tool_name)
        result = tool(**arguments) if tool else {}
        # Each result must be a "tool" role message tied back to its call via tool_call_id
        results.append(
            {
                "role": "tool",
                "content": json.dumps(result),
                "tool_call_id": tool_call.id,
            }
        )
    return results


def loop(messages):
    # Agentic loop: keep calling the LLM until it stops requesting tools.
    # Pattern: send messages → LLM either calls a tool or gives a final answer.
    # If it calls tools, execute them, append results, and go again.
    done = False
    while not done:
        # response = openai.chat.completions.create(model="gpt-5.2", messages=messages, tools=tools, reasoning_effort="none")
        response = gemini.chat.completions.create(
            model="gemini-2.5-flash-lite",
            messages=messages,
            tools=tools,
            reasoning_effort="none",
        )
        finish_reason = response.choices[0].finish_reason
        if finish_reason == "tool_calls":
            # LLM wants to call one or more tools — execute them and feed results back
            message = response.choices[0].message
            tool_calls = message.tool_calls
            results = handle_tool_calls(tool_calls)
            messages.append(message)  # LLM's tool-call request
            messages.extend(results)  # our tool responses
        else:
            # finish_reason == "stop" (or similar) means the LLM is done with tools
            done = True
    show(response.choices[0].message.content)


# System prompt: instructs the LLM to use the todo tools for step-by-step planning
system_message = """
You are given a problem to solve, by using your todo tools to plan a list of steps, then carrying out each step in turn.
Now use the todo list tools, create a plan, carry out the steps, and reply with the solution.
If any quantity isn't provided in the question, then include a step to come up with a reasonable estimate.
Provide your solution in Rich console markup without code blocks.
Do not ask the user questions or clarification; respond only with the answer after using your tools.
"""

# The actual problem for the LLM to solve
user_message = """"
A train leaves Boston at 2:00 pm traveling 60 mph.
Another train leaves New York at 3:00 pm traveling 80 mph toward Boston.
When do they meet?
"""

messages = [
    {"role": "system", "content": system_message},
    {"role": "user", "content": user_message},
]

# Reset todo state from the smoke-test above, then run the agentic loop
todos, completed = [], []
loop(messages)
