import json
import os
import time
import unittest
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import httpx
from fastapi.testclient import TestClient
from openai import AsyncOpenAI
from redis.exceptions import TimeoutError as RedisTimeout

from main import app


class CacheTest(unittest.TestCase):
    def setUp(self):
        self.prompt = f"Что такое Redis? {uuid4()}"
        self.requests = []
        self.status = 200
        self.choices = None
        self.enterContext(patch.dict(os.environ, {
            "OPENAI_API_KEY": "test-only", "CACHE_TTL_SECONDS": "2",
        }))
        self.enterContext(patch("main.AsyncOpenAI", self.make_client))

    def make_client(self, **kwargs):
        transport = httpx.MockTransport(self.openai_response)
        return AsyncOpenAI(http_client=httpx.AsyncClient(transport=transport), **kwargs)

    def openai_response(self, request):
        self.requests.append(json.loads(request.content))
        if self.status != 200:
            return httpx.Response(self.status, json={"error": {"message": "test"}})
        choices = self.choices
        if choices is None:
            choices = [{
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": f"Ответ {len(self.requests)}"},
            }]
        return httpx.Response(200, json={"choices": choices})

    def ask(self, client, prompt=None):
        return client.post("/ask", json={"prompt": self.prompt if prompt is None else prompt})

    def test_hit_different_prompt_and_expiry(self):
        with TestClient(app) as client:
            self.assertEqual(self.ask(client).json(), {"answer": "Ответ 1", "cached": False})
            self.assertEqual(self.ask(client).json(), {"answer": "Ответ 1", "cached": True})
            self.assertEqual(self.requests[0]["messages"], [{"role": "user", "content": self.prompt}])
            self.assertEqual(self.ask(client, self.prompt + "!").json()["answer"], "Ответ 2")
            time.sleep(2.1)
            self.assertEqual(self.ask(client).json(), {"answer": "Ответ 3", "cached": False})
            self.assertEqual(client.get("/metrics").json(), {
                "cache_hits": 1, "llm_calls": 3, "redis_errors": 0,
            })

    def test_redis_unavailable(self):
        os.environ["REDIS_URL"] = "redis://127.0.0.1:1/0"
        with TestClient(app) as client, self.assertLogs("main", "WARNING") as logs:
            self.assertEqual(self.ask(client).json(), {"answer": "Ответ 1", "cached": False})
            self.assertIn("Redis GET failed", logs.output[0])
            self.assertEqual(client.get("/metrics").json(), {
                "cache_hits": 0, "llm_calls": 1, "redis_errors": 1,
            })

    def test_write_error_keeps_answer(self):
        with TestClient(app) as client, self.assertLogs("main", "WARNING") as logs:
            with patch.object(app.state.cache, "set", AsyncMock(side_effect=RedisTimeout)):
                self.assertEqual(self.ask(client).json(), {"answer": "Ответ 1", "cached": False})
            self.assertIn("Redis SET failed", logs.output[0])
            self.assertEqual(client.get("/metrics").json()["redis_errors"], 1)
            self.assertEqual(self.ask(client).json()["answer"], "Ответ 2")

    def test_model_error_not_cached(self):
        with TestClient(app) as client:
            self.status = 429
            with self.assertLogs("main", "ERROR"):
                self.assertEqual(self.ask(client).status_code, 502)
            self.status = 200
            self.assertEqual(self.ask(client).json(), {"answer": "Ответ 2", "cached": False})
            self.assertEqual(client.get("/metrics").json()["llm_calls"], 2)

    def test_empty_response_not_cached(self):
        with TestClient(app) as client:
            self.choices = []
            self.assertEqual(self.ask(client).status_code, 502)
            self.choices = [{"finish_reason": "stop", "message": {"role": "assistant", "content": "  "}}]
            self.assertEqual(self.ask(client).status_code, 502)
            self.choices = None
            self.assertEqual(self.ask(client).json(), {"answer": "Ответ 3", "cached": False})

    def test_truncated_response_not_cached(self):
        with TestClient(app) as client:
            self.choices = [{
                "finish_reason": "length",
                "message": {"role": "assistant", "content": "Первое действие —"},
            }]
            self.assertEqual(self.ask(client).status_code, 502)
            self.choices = None
            self.assertEqual(self.ask(client).json(), {"answer": "Ответ 2", "cached": False})
            self.assertEqual(self.ask(client).json(), {"answer": "Ответ 2", "cached": True})
            self.assertEqual(client.get("/metrics").json(), {
                "cache_hits": 1, "llm_calls": 2, "redis_errors": 0,
            })

    def test_cache_isolated_by_model(self):
        for model, answer, cached in [
            ("a", "Ответ 1", False),
            ("b", "Ответ 2", False),
            ("a", "Ответ 1", True),
        ]:
            os.environ["OPENAI_MODEL"] = model
            with TestClient(app) as client:
                self.assertEqual(self.ask(client).json(), {"answer": answer, "cached": cached})
        self.assertEqual([request["model"] for request in self.requests], ["a", "b"])

    def test_invalid_prompt(self):
        with TestClient(app) as client:
            self.assertEqual(self.ask(client, "").status_code, 422)
            self.assertEqual(self.ask(client, "  \n").status_code, 422)
            self.assertFalse(self.requests)

    def test_ttl_must_be_positive(self):
        os.environ["CACHE_TTL_SECONDS"] = "0"
        with self.assertRaisesRegex(ValueError, "CACHE_TTL_SECONDS"), TestClient(app):
            self.fail("Zero TTL should prevent startup")


if __name__ == "__main__":
    unittest.main(verbosity=2)
