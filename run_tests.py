import openai
from dotenv import load_dotenv
from openai import OpenAI

from answer import ask
from config import DOCS_DIR, ENV_FILE, TEST_FILE, make_index
from ingest import load_chunks, make_nodes, sync
from loading import empty_pdfs, load_folder, to_documents
from scoring import (
    CaseResult,
    answer_ok,
    load_cases,
    result_line,
    retrieval_hit,
    summary,
)


def main() -> None:
    """Sync the documents with Postgres, load chunks for keyword search, run the test set, and print the results."""
    print("=== RAG system test run ===")
    _ = load_dotenv(ENV_FILE)
    cases = load_cases(TEST_FILE)
    for name in empty_pdfs(DOCS_DIR):
        print(f"Skipped {name} (no text).")
    index = make_index()
    sections = load_folder(DOCS_DIR)
    nodes = make_nodes(to_documents(sections))
    added, removed = sync(index, nodes, dict(sections))
    print(f"Chunks: {len(nodes)} ({added} added, {removed} removed)")
    chunks = load_chunks()
    results: list[CaseResult] = []
    try:
        client = OpenAI(timeout=30)
        for case in cases:
            answer = ask(client, index, chunks, case.question)
            result = CaseResult(
                question=case.question,
                hit=retrieval_hit(case, answer.sources),
                ok=answer_ok(case, answer.text),
                answer=answer.text)
            print(result_line(result))
            if not result.ok:
                print(f"      got: {result.answer}")
            results.append(result)
    except openai.OpenAIError as e:
        print(f"Error: {e}")
        return
    print(summary(results))


if __name__ == "__main__":
    main()
