import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

from core.connection import ConnectionHandler
from core.providers.llm.openai.openai import LLMProvider


class FakeStream:
    def __init__(self, content):
        self._chunks = [
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(
                            content=content,
                            tool_calls=None,
                        )
                    )
                ]
            )
        ]

    def __iter__(self):
        return iter(self._chunks)

    def close(self):
        return None


class ConcurrentCompletions:
    def __init__(self):
        self.barrier = threading.Barrier(2)
        self.lock = threading.Lock()
        self.requests = []

    def create(self, **kwargs):
        request_headers = dict(kwargs.get("extra_headers", {}))
        self.barrier.wait(timeout=2)
        with self.lock:
            self.requests.append(request_headers)
        return FakeStream(request_headers["X-Session-Id"])


class RecordingCompletions:
    def __init__(self):
        self.requests = []

    def create(self, **kwargs):
        request_headers = dict(kwargs.get("extra_headers", {}))
        self.requests.append(request_headers)
        return FakeStream(request_headers["X-Session-Id"])


def make_provider(completions):
    provider = LLMProvider.__new__(LLMProvider)
    provider.model_name = "jarvis"
    provider.base_url = "http://jarvis.invalid/v1"
    provider.max_tokens = None
    provider.temperature = None
    provider.top_p = None
    provider.frequency_penalty = None
    provider.client = SimpleNamespace(
        chat=SimpleNamespace(completions=completions)
    )
    return provider


def make_connection(provider, device_id, session_id, room_id=None):
    connection = ConnectionHandler.__new__(ConnectionHandler)
    connection.config = {
        "selected_module": {"LLM": "JarvisLLM"},
        "LLM": {"JarvisLLM": {"type": "openai"}},
    }
    connection.llm = provider
    connection.device_id = device_id
    connection.headers = {"device-id": device_id}
    connection.session_id = session_id
    connection.trusted_room_id = room_id
    return connection


class JarvisLLMHeaderContractTests(unittest.TestCase):
    def test_plain_streaming_request_carries_connection_identity(self):
        completions = RecordingCompletions()
        provider = make_provider(completions)
        connection = make_connection(
            provider,
            "device-alpha",
            "session-alpha",
        )

        result = "".join(
            provider.response(
                connection.session_id,
                [{"role": "user", "content": "test"}],
                **connection._jarvis_llm_request_kwargs(),
            )
        )

        self.assertEqual(result, "session-alpha")
        self.assertEqual(
            completions.requests,
            [
                {
                    "X-Device-Id": "device-alpha",
                    "device-id": "device-alpha",
                    "X-Session-Id": "session-alpha",
                }
            ],
        )

    def test_two_concurrent_connections_do_not_share_request_headers(self):
        completions = ConcurrentCompletions()
        provider = make_provider(completions)
        first = make_connection(
            provider,
            "device-alpha",
            "session-alpha",
            "room-alpha",
        )
        second = make_connection(
            provider,
            "device-beta",
            "session-beta",
            "room-beta",
        )

        def call_jarvis(connection):
            response = provider.response_with_functions(
                connection.session_id,
                [{"role": "user", "content": "test"}],
                functions=[],
                **connection._jarvis_llm_request_kwargs(),
            )
            return "".join(content for content, _ in response)

        with ThreadPoolExecutor(max_workers=2) as executor:
            results = list(executor.map(call_jarvis, (first, second)))

        self.assertCountEqual(results, ["session-alpha", "session-beta"])
        self.assertCountEqual(
            completions.requests,
            [
                {
                    "X-Device-Id": "device-alpha",
                    "device-id": "device-alpha",
                    "X-Session-Id": "session-alpha",
                    "X-Room-Id": "room-alpha",
                },
                {
                    "X-Device-Id": "device-beta",
                    "device-id": "device-beta",
                    "X-Session-Id": "session-beta",
                    "X-Room-Id": "room-beta",
                },
            ],
        )

    def test_other_llm_modules_do_not_receive_connection_identity(self):
        provider = make_provider(ConcurrentCompletions())
        connection = make_connection(
            provider,
            "device-alpha",
            "session-alpha",
        )
        connection.config["selected_module"]["LLM"] = "CloudLLM"
        connection.config["LLM"]["CloudLLM"] = {
            "type": "openai",
            "forward_connection_identity": True,
        }

        self.assertEqual(connection._jarvis_llm_request_kwargs(), {})

    def test_jarvis_module_requires_provider_identity_header_capability(self):
        provider = make_provider(ConcurrentCompletions())
        provider.supports_connection_identity_headers = False
        connection = make_connection(
            provider,
            "device-alpha",
            "session-alpha",
        )

        self.assertEqual(connection._jarvis_llm_request_kwargs(), {})

    def test_untrusted_room_header_is_not_forwarded(self):
        provider = make_provider(ConcurrentCompletions())
        connection = make_connection(
            provider,
            "device-alpha",
            "session-alpha",
        )
        connection.headers["x-room-id"] = "client-supplied-room"

        request_headers = connection._jarvis_llm_request_kwargs()[
            "request_headers"
        ]

        self.assertNotIn("X-Room-Id", request_headers)


if __name__ == "__main__":
    unittest.main()
