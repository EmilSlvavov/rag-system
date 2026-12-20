from concurrent.futures import ThreadPoolExecutor
from textwrap import dedent

from llama_index.core.schema import BaseNode
from openai import OpenAI

from config import CONTEXT_MODEL, OLLAMA_URL, WORKERS

CONTEXT_RULES = dedent("""\
    You get a page inside <page> tags and chunk inside <chunk> tags.
    Write ONE short sentence saying what the chunk is about and where it sits in the page.
    Reply with that sentence only, nothing else.
""")


def local_client() -> OpenAI:
    """OpenAI client pointed at local Ollama, with a dummy key."""
    return OpenAI(base_url=f"{OLLAMA_URL}/v1", api_key="ollama")


def chunk_context(client: OpenAI, page: str, chunk: str) -> str:
    """Ask local llama for one sentence placing chunk within its page."""
    response = client.responses.create(
        model=CONTEXT_MODEL,
        instructions=CONTEXT_RULES,
        input=f"<page>\n{page}\n</page>\n<chunk>\n{chunk}\n</chunk>",
        max_output_tokens=60,
        temperature=0)
    answer = response.output_text.strip()
    if not answer:
        return ""
    return answer.splitlines()[0]


def add_context(client: OpenAI, nodes: list[BaseNode], pages: dict[str, str]) -> None:
    """Store a context sentence in each node's metadata, asking llama for WORKERS of them at a time."""
    all_pages: list[str] = []
    all_chunks: list[str] = []
    for node in nodes:
        source = str(node.metadata["source"])
        page = pages[source]
        chunk = node.get_content()
        all_pages.append(page)
        all_chunks.append(chunk)
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        context = list(pool.map(chunk_context, [client]*len(nodes), all_pages, all_chunks))
    for node, sentence in zip(nodes, context):
        if sentence:
            node.metadata["context"] = sentence

