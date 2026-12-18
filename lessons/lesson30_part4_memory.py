"""Lesson 30, part 4: chat memory + follow-up question rewriting, by hand.

Run:  python lessons\\lesson30_part4_memory.py
Needs nothing: no Postgres, no Ollama, no OpenAI.
"""
from pathlib import Path
from textwrap import dedent

from pydantic import BaseModel

# ---------------------------------------------------------------------------
# 1. Why: every model call forgets everything
# ---------------------------------------------------------------------------
# An OpenAI call is stateless: the model only sees what you send in THIS call.
# ChatGPT "remembers" because the app re-sends the conversation every time.
#
# For RAG there is a second problem: the SEARCH also sees only the question.
#
#   You:  How often should the coffee machine be descaled?
#   Bot:  Descale it every month.
#   You:  How do I do that?
#
# "How do I do that?" measured on your chunks:
#   best cosine 0.583  (< 0.70)
#   best BM25   0      (every word is a stopword)
#   -> "I don't know", although the answer (hold the CLEAN button) is in page 2.
#
# Sending the history to the answer model does not help: the search runs
# first and already found nothing.

# ---------------------------------------------------------------------------
# 2. The fix: rewrite the follow-up into a standalone question
# ---------------------------------------------------------------------------
# Before searching, one small model call turns the follow-up into a question
# that makes sense alone:
#
#   "How do I do that?"  +  conversation  ->  "How do I descale the coffee machine?"
#
# Then search + answer run exactly as before, on the rewritten question.
# Nothing in answer.py changes. Memory is one extra step IN FRONT of it.
#
# No history yet (first question)? Skip the call: there is nothing to fill in.

REWRITE_RULES = dedent("""\
    You rewrite the user's latest question so it can be understood without the conversation.
    Use the conversation only to fill in what the question refers to.
    Do not answer the question. If it is already clear on its own, return it unchanged.
    Reply with the rewritten question only.""")

# "Do not answer" matters: without it, models tend to answer from the history.
# "Return it unchanged" matters: a standalone question must not get mangled.
#
# Why gpt-4.1-mini and not local llama3.2:3b? Measured on 7 follow-ups,
# llama got 4 right. It turned "Where do I book it?" into "Who books a work
# trip?" and rewrote a question that was already standalone into a different
# one. A wrong rewrite searches for the wrong thing. The rewrite call is tiny
# (about 150 tokens), so the cost is small.

# ---------------------------------------------------------------------------
# 3. One turn of the conversation, and the whole history as JSON
# ---------------------------------------------------------------------------
# Same pattern as TestCase / TestSet in Lesson 28: one model for an item,
# one wrapper model for the file. The wrapper exists because
# model_validate_json reads ONE object, and a file {"turns": [...]} is one object.


class Turn(BaseModel):
    question: str
    answer: str


class History(BaseModel):
    turns: list[Turn]


print("== 3. save and load ==")
demo_file = Path(__file__).parent / "demo_history.json"
turns = [Turn(question="How often should the coffee machine be descaled?", answer="Descale it every month.")]

# model_dump_json (Lesson 20): object -> JSON text. indent=2 makes it readable.
_ = demo_file.write_text(History(turns=turns).model_dump_json(indent=2), encoding="utf-8")
print(demo_file.read_text(encoding="utf-8"))
# {
#   "turns": [
#     {
#       "question": "How often should the coffee machine be descaled?",
#       "answer": "Descale it every month."
#     }
#   ]
# }

# model_validate_json (Lesson 20): JSON text -> checked, typed object.
loaded = History.model_validate_json(demo_file.read_text(encoding="utf-8")).turns
print(type(loaded[0]).__name__, loaded[0].answer)        # Turn Descale it every month.

# Path.exists() -> bool. The very first chat has no file yet: start with [].
demo_file.unlink()                                        # unlink = delete the file
print(demo_file.exists())                                 # False

# ---------------------------------------------------------------------------
# 4. A window, not the whole past: turns[-MAX_TURNS:]
# ---------------------------------------------------------------------------
# A negative slice counts from the end: [-3:] = the last 3 items (fewer if
# the list is shorter, no error).
# Why limit? Every turn you send costs tokens, and old turns are rarely
# what a follow-up refers to. Old topics can even confuse the rewrite.

print("\n== 4. window ==")
MAX_TURNS = 3
many = [Turn(question=f"q{n}", answer=f"a{n}") for n in range(1, 6)]
print([turn.question for turn in many[-MAX_TURNS:]])     # ['q3', 'q4', 'q5']
print([turn.question for turn in many[:1][-MAX_TURNS:]]) # ['q1']

# ---------------------------------------------------------------------------
# 5. Formatting the history for the prompt
# ---------------------------------------------------------------------------

print("\n== 5. prompt ==")
history_text = "\n".join(f"User: {turn.question}\nAssistant: {turn.answer}" for turn in turns[-MAX_TURNS:])
prompt = f"<conversation>\n{history_text}\n</conversation>\n\n<question>\nHow do I do that?\n</question>"
print(prompt)
# <conversation>
# User: How often should the coffee machine be descaled?
# Assistant: Descale it every month.
# </conversation>
#
# <question>
# How do I do that?
# </question>
#
# Same tag idea as <context> in Lesson 25: the model sees clearly which part
# is old conversation and which part is the question to rewrite.

# ---------------------------------------------------------------------------
# 6. Store the REWRITTEN question in the history
# ---------------------------------------------------------------------------
# After the bot answers, append Turn(question=standalone, answer=...).
# Storing "How do I descale the coffee machine?" instead of "How do I do that?"
# keeps every stored turn understandable on its own, so the next rewrite has
# clean material, and the saved file still makes sense when you read it later.

# ---------------------------------------------------------------------------
# 7. Inheritance with pydantic: a test case WITH history
# ---------------------------------------------------------------------------
# class Child(Parent) = Java "class Child extends Parent". The child gets all
# parent fields and adds its own. Because a FollowUpCase IS a TestCase,
# retrieval_hit and answer_ok (which take a TestCase) accept it unchanged.

print("\n== 7. inheritance ==")


class TestCase(BaseModel):
    question: str
    source: str | None
    must_contain: list[str]


class FollowUpCase(TestCase):
    history: list[Turn]


case = FollowUpCase(question="How do I do that?", source="coffee_machine.pdf (page 2)",
                    must_contain=["CLEAN"], history=turns)
print(isinstance(case, TestCase), case.question, len(case.history))   # True How do I do that? 1

# ---------------------------------------------------------------------------
# 8. The chat loop: input(), break, continue
# ---------------------------------------------------------------------------
# input("You: ") waits for a line and returns it as str (without the Enter).
# break    -> leave the while loop (quit).
# continue -> skip the rest of this round, ask again (empty line, reset).
# Ctrl+C raises KeyboardInterrupt; Ctrl+Z+Enter on Windows raises EOFError.
# Catching both lets the loop end quietly instead of a traceback.
#
# Shape (not run here):
#
#   while True:
#       try:
#           question = input("\nYou: ").strip()
#       except (EOFError, KeyboardInterrupt):
#           break
#       if not question:
#           continue
#       if question.lower() in ("quit", "exit"):
#           break
#       ...
