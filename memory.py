from pathlib import Path
from textwrap import dedent

from openai import OpenAI
from pydantic import BaseModel

from config import MAX_TURNS, MODEL

REWRITE_RULES = dedent("""\
    You rewrite the user's latest question so it can be understood without the conversation.
    Use the conversation only to fill in what the question refers to.
    Do not answer the question. If it is already clear on its own, return it unchanged.
    Reply with the rewritten question only.""")


class Turn(BaseModel):
    """One question and the answer it got."""
    question: str
    answer: str


class History(BaseModel):
    """Wrapper so the history file is one JSON object."""
    turns: list[Turn]


def load_history(path: Path) -> list[Turn]:
    """Read saved turns, oldest first; empty list if there is no file yet."""
    if not path.exists():
        return []
    return History.model_validate_json(path.read_text(encoding="utf-8")).turns


def save_history(path: Path, turns: list[Turn]) -> None:
    """Write only the last MAX_TURNS turns to the file."""
    _ = path.write_text(
        History(turns=turns[-MAX_TURNS:]).model_dump_json(indent=2),
        encoding="utf-8")


def format_history(turns: list[Turn]) -> str:
    """Last MAX_TURNS turns as 'User: ... / Assistant: ...' lines."""
    return "\n".join(
        f"User: {turn.question}\nAssistant: {turn.answer}"
        for turn in turns[-MAX_TURNS:])


def rewrite_question(client: OpenAI, turns: list[Turn], question: str) -> str:
    """Turn a follow-up into a standalone question; no call when there is no history."""
    if not turns:
        return question
    response = client.responses.create(
        model=MODEL,
        instructions=REWRITE_RULES,
        input=(
            f"<conversation>\n{format_history(turns)}\n</conversation>\n\n"
            f"<question>\n{question}\n</question>"),
        temperature=0,
        max_output_tokens=60)
    return response.output_text.strip() or question
