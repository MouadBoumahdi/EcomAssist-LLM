import os
import sys
import unittest
from pathlib import Path
from unittest import mock

from streamlit.testing.v1 import AppTest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fake_vllm_server import FakeVLLMServer  # noqa: E402

APP_FILE = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


class StreamlitAppTests(unittest.TestCase):
    def run_app(self, base_url):
        # The app reads these variables at every rerun, so keep them for the whole test.
        environment = {"VLLM_BASE_URL": base_url, "VLLM_MODEL": "ecomassist"}
        patcher = mock.patch.dict(os.environ, environment)
        patcher.start()
        self.addCleanup(patcher.stop)
        app = AppTest.from_file(APP_FILE, default_timeout=30)
        app.run()
        return app

    def test_question_gets_answer_from_vllm(self) -> None:
        with FakeVLLMServer(reply="You can track it in {{Order History}}.") as server:
            app = self.run_app(server.base_url)
            self.assertEqual(len(app.sidebar.success), 1)

            app.chat_input[0].set_value("Where is my order?").run()

        self.assertEqual(len(app.exception), 0)
        messages = app.chat_message
        self.assertEqual(len(messages), 2)
        self.assertEqual(messages[0].name, "user")
        self.assertEqual(messages[1].markdown[0].value, "You can track it in {{Order History}}.")

    def test_example_button_asks_the_question(self) -> None:
        with FakeVLLMServer() as server:
            app = self.run_app(server.base_url)
            app.button(key="example_0").click().run()

        self.assertEqual(server.requests[0]["messages"][-1]["content"], "How can I track my order?")
        self.assertEqual(len(app.chat_message), 2)
        # The example buttons disappear once the conversation has started.
        self.assertNotIn("example_0", [button.key for button in app.button])

    def test_server_down_shows_error_instead_of_crashing(self) -> None:
        app = self.run_app("http://127.0.0.1:9/v1")
        self.assertEqual(len(app.sidebar.error), 1)

        app.chat_input[0].set_value("Hello").run()

        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.chat_message), 0)
        self.assertEqual(len(app.main.error), 1)


if __name__ == "__main__":
    unittest.main()
