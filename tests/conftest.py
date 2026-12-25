import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from riskbrief import data

COMPANY = {"company": "Acme", "cik": "7", "country": "Netherlands", "part": "test"}
RISKS = {
    "2024": """Item 1A. Risk Factors
Risks Related to Our Business
We depend on a few customers.
Our largest customer accounted for 15% of our sales in 2023. The loss of this customer would reduce our sales.
A pandemic could close our factories.
The COVID-19 pandemic closed two of our factories for several weeks and could return in another wave.
We rely on suppliers of rare metals.
We buy rare metals from two suppliers in Chile. A strike at a mine could stop our production lines.""",
    "2025": """Item 1A. Risk Factors
Risks Related to Our Business
We depend on a few customers.
Our largest customer accounted for 18% of our sales in 2024. The loss of this customer would reduce our sales.
New tariffs could raise the price of our imports.
The government announced tariffs of 25% on imported steel, and we import most of the steel that we need.
We rely on suppliers of rare metals.
We buy rare metals from two suppliers in Chile. A strike at a mine could stop our production lines. In March,
one of these suppliers filed for bankruptcy and closed its smelter.""",
}
DISCUSSION = """Item 7. Management's Discussion
Net sales
In millions 2024 2023
Net sales $ 1,250.4 $ 1,100.2
Net sales rose 13.7% to $1,250.4 million in 2024 because of higher prices and more orders."""


@pytest.fixture
def acme(monkeypatch):
    """A company with two short reports."""
    row = COMPANY | {"reports": {y: {"accession": f"0000000007-{y[2:]}-000001"} for y in RISKS}}
    monkeypatch.setattr(data, "companies", lambda: {"Acme": row})
    monkeypatch.setattr(
        data,
        "report",
        lambda _, year: dict.fromkeys(data.SECTIONS, "") | {"1A": RISKS[str(year)], "7": DISCUSSION},
    )
    return "Acme"


@pytest.fixture
def server(monkeypatch, tmp_path):
    """A fake provider that speaks both APIs and remembers what it was sent."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            path = self.path.partition("?")[0]
            key = self.headers["x-api-key"] or self.headers["Authorization"].removeprefix("Bearer ")
            fake.seen.append((path, key, body))
            text = fake.output if isinstance(fake.output, str) else json.dumps(fake.output)
            message = {"role": "assistant", "content": text}
            reply = {
                "/v1/chat/completions": {
                    "id": "x",
                    "object": "chat.completion",
                    "created": 0,
                    "model": "m",
                    "choices": [{"index": 0, "finish_reason": fake.stop or "stop", "message": message}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                },
                "/v1/messages": {
                    "id": "msg",
                    "type": "message",
                    "role": "assistant",
                    "model": "m",
                    "content": [{"type": "text", "text": text}],
                    "stop_reason": fake.stop or "end_turn",
                    "stop_sequence": None,
                    "usage": {"input_tokens": 10, "output_tokens": 5},
                },
            }[path]
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(reply).encode())

        def log_message(self, *_):
            pass

    fake = HTTPServer(("127.0.0.1", 0), Handler)
    fake.seen, fake.stop, fake.output = [], None, {"sentences": []}
    fake.url = f"http://127.0.0.1:{fake.server_port}"
    threading.Thread(target=fake.serve_forever, daemon=True).start()
    monkeypatch.chdir(tmp_path)  # no .env here
    for name in ("LLM_PROVIDER", "LLM_MODEL", "OPENAI_BASE_URL", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    monkeypatch.setenv("OLLAMA_BASE_URL", fake.url + "/v1")
    yield fake
    fake.shutdown()
    fake.server_close()
