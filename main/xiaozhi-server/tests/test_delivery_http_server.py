import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

from aiohttp.test_utils import TestClient, TestServer

from core.delivery import ConnectionRegistry, DeliveryService
from core.delivery_http_server import (
    DeliveryHttpServer,
    validate_private_bind_host,
)
from tests.test_delivery import FakeConnection


API_KEY = "test-delivery-key-0123456789abcdef"


def payload(
    delivery_id="delivery-http-1",
    target_device_id="device-http-1",
    text="Task complete",
    expires_at=None,
):
    if expires_at is None:
        expires_at = datetime.now(timezone.utc) + timedelta(minutes=1)
    return {
        "deliveryId": delivery_id,
        "targetDeviceId": target_device_id,
        "text": text,
        "expiresAt": expires_at.isoformat(),
        "priority": "normal",
    }


class DeliveryHttpServerTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.registry = ConnectionRegistry()
        self.service = DeliveryService(
            self.registry,
            ack_timeout=0.2,
            tts_ready_timeout=0.05,
        )
        self.http_server = DeliveryHttpServer(
            self.service,
            api_key=API_KEY,
        )
        self.client = TestClient(TestServer(self.http_server.create_app()))
        await self.client.start_server()

    async def asyncTearDown(self):
        await self.client.close()
        await self.service.close()

    def auth_headers(self):
        return {"Authorization": f"Bearer {API_KEY}"}

    async def test_missing_or_invalid_bearer_is_rejected(self):
        missing = await self.client.post(
            "/internal/v1/delivery/tts",
            json=payload(),
        )
        invalid = await self.client.post(
            "/internal/v1/delivery/tts",
            json=payload(),
            headers={"Authorization": "Bearer wrong-key"},
        )

        self.assertEqual(missing.status, 401)
        self.assertEqual(invalid.status, 401)

    async def test_offline_device_returns_offline(self):
        response = await self.client.post(
            "/internal/v1/delivery/tts",
            json=payload(),
            headers=self.auth_headers(),
        )
        body = await response.json()

        self.assertEqual(response.status, 404)
        self.assertEqual(body["status"], "offline")

    async def test_accepts_online_device_and_exposes_status(self):
        connection = FakeConnection()
        await self.registry.register("device-http-1", connection)

        response = await self.client.post(
            "/internal/v1/delivery/tts",
            json=payload(),
            headers=self.auth_headers(),
        )
        body = await response.json()
        status_response = await self.client.get(
            "/internal/v1/delivery/tts/delivery-http-1",
            headers=self.auth_headers(),
        )
        status_body = await status_response.json()

        self.assertEqual(response.status, 202)
        self.assertEqual(body["status"], "accepted")
        self.assertEqual(status_response.status, 200)
        self.assertEqual(status_body["status"], "accepted")
        self.assertNotIn("text", status_body)
        self.assertNotIn("targetDeviceId", status_body)

    async def test_idempotent_post_keeps_progress_in_status_endpoint(self):
        connection = FakeConnection()
        await self.registry.register("device-http-1", connection)
        request_payload = payload()
        accepted_response = await self.client.post(
            "/internal/v1/delivery/tts",
            json=request_payload,
            headers=self.auth_headers(),
        )
        accepted_body = await accepted_response.json()
        await self.service.mark_dispatched(
            connection,
            accepted_body.get("sentenceId"),
        )

        retry_response = await self.client.post(
            "/internal/v1/delivery/tts",
            json=request_payload,
            headers=self.auth_headers(),
        )
        retry_body = await retry_response.json()
        status_response = await self.client.get(
            "/internal/v1/delivery/tts/delivery-http-1",
            headers=self.auth_headers(),
        )
        status_body = await status_response.json()

        self.assertEqual(retry_response.status, 202)
        self.assertEqual(retry_body["status"], "accepted")
        self.assertEqual(status_body["status"], "dispatched")

    async def test_expired_request_returns_expired(self):
        response = await self.client.post(
            "/internal/v1/delivery/tts",
            json=payload(
                expires_at=datetime.now(timezone.utc) - timedelta(seconds=1)
            ),
            headers=self.auth_headers(),
        )
        body = await response.json()

        self.assertEqual(response.status, 410)
        self.assertEqual(body["status"], "expired")

    async def test_rejects_long_text_and_extra_fields(self):
        long_text_response = await self.client.post(
            "/internal/v1/delivery/tts",
            json=payload(text="x" * 501),
            headers=self.auth_headers(),
        )
        extra_payload = payload(delivery_id="delivery-http-2")
        extra_payload["callbackUrl"] = "http://example.test/"
        extra_field_response = await self.client.post(
            "/internal/v1/delivery/tts",
            json=extra_payload,
            headers=self.auth_headers(),
        )

        self.assertEqual(long_text_response.status, 400)
        self.assertEqual(extra_field_response.status, 400)

    async def test_rejects_non_string_priority(self):
        invalid = payload(delivery_id="delivery-http-priority")
        invalid["priority"] = ["high"]
        response = await self.client.post(
            "/internal/v1/delivery/tts",
            json=invalid,
            headers=self.auth_headers(),
        )

        self.assertEqual(response.status, 400)

    async def test_rejects_oversized_json_body(self):
        oversized = payload(delivery_id="delivery-http-large")
        oversized["text"] = "x" * 9000
        response = await self.client.post(
            "/internal/v1/delivery/tts",
            json=oversized,
            headers=self.auth_headers(),
        )
        self.assertEqual(response.status, 413)

    async def test_conflicting_delivery_id_returns_failed(self):
        connection = FakeConnection()
        await self.registry.register("device-http-1", connection)
        accepted = await self.client.post(
            "/internal/v1/delivery/tts",
            json=payload(text="First message"),
            headers=self.auth_headers(),
        )
        conflict = await self.client.post(
            "/internal/v1/delivery/tts",
            json=payload(text="Different message"),
            headers=self.auth_headers(),
        )
        conflict_body = await conflict.json()

        self.assertEqual(accepted.status, 202)
        self.assertEqual(conflict.status, 409)
        self.assertEqual(conflict_body["status"], "failed")
        self.assertEqual(conflict_body["reason"], "delivery_id_conflict")

    async def test_status_query_also_requires_authentication(self):
        response = await self.client.get(
            "/internal/v1/delivery/tts/delivery-http-1"
        )
        self.assertEqual(response.status, 401)

    def test_rejects_public_and_wildcard_bind_hosts(self):
        for host in ("0.0.0.0", "::", "8.8.8.8"):
            with self.subTest(host=host):
                with self.assertRaises(ValueError):
                    validate_private_bind_host(host)

        self.assertEqual(validate_private_bind_host("127.0.0.1"), "127.0.0.1")
        self.assertEqual(
            validate_private_bind_host("10.23.45.67"),
            "10.23.45.67",
        )

    def test_rejects_short_api_key(self):
        with self.assertRaises(ValueError):
            DeliveryHttpServer(self.service, api_key="too-short")

    def test_environment_configuration_defaults_to_loopback(self):
        with patch.dict(
            "os.environ",
            {"JARVIS_DELIVERY_API_KEY": API_KEY},
            clear=True,
        ):
            server = DeliveryHttpServer.from_environment(self.service)

        self.assertIsNotNone(server)
        self.assertEqual(server.host, "127.0.0.1")
        self.assertEqual(server.port, 8004)

    def test_environment_configuration_rejects_public_bind(self):
        with patch.dict(
            "os.environ",
            {
                "JARVIS_DELIVERY_API_KEY": API_KEY,
                "JARVIS_DELIVERY_HOST": "0.0.0.0",
            },
            clear=True,
        ):
            with self.assertRaises(ValueError):
                DeliveryHttpServer.from_environment(self.service)


if __name__ == "__main__":
    unittest.main()
