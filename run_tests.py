import openai
from dotenv import load_dotenv
from openai import OpenAI

from answer import ask
from config import ENV_FILE, FOLLOWUP_FILE, TEST_FILE
from ingest import prepare
from memory import rewrite_question
from scoring import (
    CaseResult,
    answer_ok,
    load_cases,
    load_followups,
    result_line,
    retrieval_hit,
    summary,
)


def main() -> None:
    """Sync documents, run the test set and the follow-up set, and print both results."""
    print("=== RAG system test run ===")
    _ = load_dotenv(ENV_FILE)
    cases = load_cases(TEST_FILE)
    followup_cases = load_followups(FOLLOWUP_FILE)
    index, keywords = prepare()
    try:
        client = OpenAI(timeout=30)
        results: list[CaseResult] = []
        for case in cases:
            answer = ask(client, index, keywords, case.question)
            result = CaseResult(
                question=case.question,
                hit=retrieval_hit(case, answer.sources),
                ok=answer_ok(case, answer.text),
                answer=answer.text)
            print(result_line(result))
            if not result.ok:
                print(f"      got: {result.answer}")
            results.append(result)
        print(summary(results))

        print("\n=== Follow-up questions ===")
        followups: list[CaseResult] = []
        for case in followup_cases:
            standalone = rewrite_question(client, case.history, case.question)
            answer = ask(client, index, keywords, standalone)
            result = CaseResult(
                question=case.question,
                hit=retrieval_hit(case, answer.sources),
                ok=answer_ok(case, answer.text),
                answer=answer.text)
            print(result_line(result))
            print(f"      rewritten: {standalone}")
            if not result.ok:
                print(f"      got: {result.answer}")
            followups.append(result)
        print(summary(followups))
    except openai.OpenAIError as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main()
