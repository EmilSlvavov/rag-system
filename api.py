from collections.abc import AsyncGenerator, Iterable
from contextlib import asynccontextmanager
from functools import cache

import openai
from fastapi import FastAPI, HTTPException
from llama_index.core import VectorStoreIndex
from openai import OpenAI
from pydantic import BaseModel, Field

from answer import Answer, ask, ask_stream
from hybrid import KeywordIndex
from ingest import prepare


class AskRequest(BaseModel):
    """The JSON a caller sends to /ask."""
    question: str = Field(min_length=1, max_length=1000)


@cache
def resources() -> tuple[OpenAI, VectorStoreIndex, KeywordIndex]:
    """Load the documents and the OpenAI client once; later calls reuse them."""
    index, keywords = prepare()
    return OpenAI(timeout=30), index, keywords


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncGenerator[None]:
    """Load everything before the first request."""
    _ = resources()
    yield


app = FastAPI(lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, str]:
    """Tell callers that the service is ready."""
    return {"status": "ok"}


@app.post("/ask")
def ask_documents(request: AskRequest) -> Answer:
    """Answer one question from the documents."""
    client, index, keywords = resources()
    try:
        return ask(client, index, keywords, request.question)
    except openai.OpenAIError as e:
        raise HTTPException(status_code=502, detail="The AI model did not answer.") from e


@app.post("/ask/stream")
def stream_answer(request: AskRequest) -> Iterable[Answer]:
    """Answer one question, sending each piece as soon as OpenAI writes it."""
    client, index, keywords = resources()
    try:
        yield from ask_stream(client, index, keywords, request.question)
    except openai.OpenAIError:
        yield Answer(text="\nThe AI model did not answer.", sources=[])
