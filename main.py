import logging
import os
from contextlib import asynccontextmanager
from hashlib import sha256

from fastapi import FastAPI, HTTPException
from openai import AsyncOpenAI, OpenAIError
from pydantic import BaseModel, Field
from redis.asyncio import Redis
from redis.exceptions import RedisError

logger = logging.getLogger(__name__)


class Question(BaseModel):
    prompt: str = Field(min_length=1, max_length=32000, pattern=r"\S")


class Answer(BaseModel):
    answer: str
    cached: bool


@asynccontextmanager
async def lifespan(app: FastAPI):
    ttl = int(os.getenv("CACHE_TTL_SECONDS", "3600"))
    if ttl <= 0:
        raise ValueError("CACHE_TTL_SECONDS must be positive")
    if not os.getenv("OPENAI_API_KEY", "").strip():
        raise ValueError("OPENAI_API_KEY is required")

    app.state.ttl = ttl
    app.state.model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    app.state.metrics = {"cache_hits": 0, "llm_calls": 0, "redis_errors": 0}
    async with Redis.from_url(
        os.getenv("REDIS_URL", "redis://localhost:6379/0"),
        decode_responses=True,
        socket_connect_timeout=0.5,
        socket_timeout=0.5,
    ) as cache, AsyncOpenAI(timeout=30, max_retries=0) as client:
        app.state.cache = cache
        app.state.client = client
        yield


app = FastAPI(title="LLM Redis Cache", lifespan=lifespan)


def redis_error(operation: str, error: Exception) -> None:
    app.state.metrics["redis_errors"] += 1
    logger.warning("Redis %s failed: %s", operation, type(error).__name__)


async def ask_llm(prompt: str) -> str:
    app.state.metrics["llm_calls"] += 1
    try:
        result = await app.state.client.chat.completions.create(
            model=app.state.model, messages=[{"role": "user", "content": prompt}]
        )
    except OpenAIError as error:
        logger.error("OpenAI request failed: %s", type(error).__name__)
        raise HTTPException(502, "Ошибка обращения к модели") from error

    choice = result.choices[0] if result.choices else None
    if choice is not None and choice.finish_reason != "stop":
        raise HTTPException(502, "Модель не завершила ответ")
    answer = choice.message.content if choice else None
    if not answer or not answer.strip():
        raise HTTPException(502, "Модель не вернула текст ответа")
    return answer


@app.post("/ask")
async def ask(question: Question) -> Answer:
    prompt = question.prompt
    digest = sha256(prompt.encode()).hexdigest()
    key = f"llm:{app.state.model}:{digest}"
    cache = app.state.cache
    try:
        cached = await cache.get(key)
    except (RedisError, UnicodeDecodeError) as error:
        redis_error("GET", error)
        return Answer(answer=await ask_llm(prompt), cached=False)

    if cached is not None:
        app.state.metrics["cache_hits"] += 1
        return Answer(answer=cached, cached=True)

    answer = await ask_llm(prompt)
    try:
        await cache.set(key, answer, ex=app.state.ttl)
    except RedisError as error:
        redis_error("SET", error)
    return Answer(answer=answer, cached=False)


@app.get("/metrics")
async def metrics() -> dict[str, int]:
    return app.state.metrics
