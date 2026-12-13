import os
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from customer_support_llm.inference.vllm_client import (  # noqa: E402
    VLLMError,
    VLLMSettings,
    ask,
    build_messages,
    list_models,
)
from customer_support_llm.prompts import SYSTEM_PROMPT  # noqa: E402
from fake_vllm_server import FakeVLLMServer  # noqa: E402


class BuildMessagesTests(unittest.TestCase):
    def test_system_prompt_then_question(self) -> None:
        messages = build_messages("where is my order")

        self.assertEqual(messages[0], {"role": "system", "content": SYSTEM_PROMPT})
        self.assertEqual(messages[-1], {"role": "user", "content": "where is my order"})
        self.assertEqual(len(messages), 2)

    def test_only_the_last_exchanges_are_kept(self) -> None:
        history = []
        for turn in range(4):
            history.append({"role": "user", "content": f"question {turn}"})
            history.append({"role": "assistant", "content": f"answer {turn}"})

        messages = build_messages("new question", history, max_history_turns=2)

        contents = [message["content"] for message in messages[1:]]
        self.assertEqual(
            contents,
            ["question 2", "answer 2", "question 3", "answer 3", "new question"],
        )
        self.assertEqual(len(build_messages("q", history, max_history_turns=0)), 2)


class SettingsTests(unittest.TestCase):
    def test_settings_come_from_environment(self) -> None:
        environment = {
            "VLLM_BASE_URL": "http://vllm:8000/v1/",
            "VLLM_MODEL": "my-adapter",
            "VLLM_API_KEY": "test-key",
        }
        with mock.patch.dict(os.environ, environment):
            settings = VLLMSettings.from_env()

        self.assertEqual(settings.base_url, "http://vllm:8000/v1")
        self.assertEqual(settings.model, "my-adapter")
        self.assertEqual(settings.headers(), {"Authorization": "Bearer test-key"})
        self.assertEqual(VLLMSettings().headers(), {})


class FakeServerTests(unittest.TestCase):
    def test_ask_sends_openai_request_and_returns_answer(self) -> None:
        with FakeVLLMServer(reply="  Go to Order History.  ") as server:
            settings = VLLMSettings(base_url=server.base_url)
            reply = ask("where is my order", settings=settings, temperature=0, max_tokens=50)

        self.assertEqual(reply, "Go to Order History.")
        body = server.requests[0]
        self.assertEqual(body["model"], "ecomassist")
        self.assertEqual(body["temperature"], 0)
        self.assertEqual(body["max_tokens"], 50)
        self.assertEqual(body["messages"][-1]["content"], "where is my order")

    def test_list_models(self) -> None:
        with FakeVLLMServer() as server:
            models = list_models(VLLMSettings(base_url=server.base_url))

        self.assertIn("ecomassist", models)

    def test_unknown_model_gives_readable_error(self) -> None:
        with FakeVLLMServer() as server:
            settings = VLLMSettings(base_url=server.base_url, model="missing")
            with self.assertRaises(VLLMError) as context:
                ask("hello", settings=settings)

        self.assertIn("404", str(context.exception))

    def test_server_down_gives_readable_error(self) -> None:
        settings = VLLMSettings(base_url="http://127.0.0.1:9/v1", timeout=2)

        with self.assertRaises(VLLMError):
            ask("hello", settings=settings)
        with self.assertRaises(VLLMError):
            list_models(settings)


if __name__ == "__main__":
    unittest.main()
