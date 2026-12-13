"""A tiny fake of the vLLM OpenAI-compatible server, for offline tests."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class FakeVLLMServer:
    """Answers /v1/models and /v1/chat/completions like vLLM does."""

    def __init__(self, model="ecomassist", reply="You can track your order here."):
        self.model = model
        self.reply = reply
        self.requests = []  # the JSON bodies received, to check them in tests
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass  # keep the test output clean

            def send_json(self, status, body):
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if self.path == "/v1/models":
                    self.send_json(200, {"data": [{"id": "base"}, {"id": server.model}]})
                else:
                    self.send_json(404, {"error": "not found"})

            def do_POST(self):
                length = int(self.headers["Content-Length"])
                body = json.loads(self.rfile.read(length))
                server.requests.append(body)
                if body.get("model") != server.model:
                    self.send_json(404, {"error": f"model {body.get('model')} not found"})
                    return
                self.send_json(
                    200,
                    {"choices": [{"message": {"role": "assistant", "content": server.reply}}]},
                )

        self._http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base_url = f"http://127.0.0.1:{self._http.server_port}/v1"
        self._thread = threading.Thread(target=self._http.serve_forever, daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._http.shutdown()
        self._http.server_close()
