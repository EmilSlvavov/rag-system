import openai
from dotenv import load_dotenv
from openai import OpenAI

from answer import ask
from config import ENV_FILE, HISTORY_FILE
from ingest import prepare
from memory import Turn, load_history, rewrite_question, save_history


def main() -> None:
    """Chat about the documents; follow-ups are rewritten and the history survives restarts."""
    _ = load_dotenv(ENV_FILE)
    index, keywords = prepare()
    client = OpenAI(timeout=30)
    turns = load_history(HISTORY_FILE)
    print(f"Ask about your documents ({len(turns)} earlier turns loaded). Commands: reset, quit.")
    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question:
            continue
        if question.lower() in ("quit", "exit"):
            break
        if question.lower() == "reset":
            turns = []
            save_history(HISTORY_FILE, turns)
            print("History cleared.")
            continue
        try:
            standalone = rewrite_question(client, turns, question)
            if standalone != question:
                print(f"(searching for: {standalone})")
            answer = ask(client, index, keywords, standalone)
        except openai.OpenAIError as e:
            print(f"Error: {e}")
            continue
        print(f"Bot: {answer.text}")
        if answer.sources:
            print(f"Sources: {', '.join(answer.sources)}")
        turns.append(Turn(question=standalone, answer=answer.text))
        save_history(HISTORY_FILE, turns)


if __name__ == "__main__":
    main()
