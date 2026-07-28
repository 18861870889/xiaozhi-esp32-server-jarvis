import asyncio
import json
import queue
import threading
import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import Mock

from core.delivery import (
    DELIVERY_ACCEPTED,
    DELIVERY_BUSY,
    DELIVERY_DELIVERED_INFERRED,
    DELIVERY_DISPATCHED,
    DELIVERY_EXPIRED,
    DELIVERY_FAILED,
    DELIVERY_OFFLINE,
    ConnectionRegistry,
    DeliveryService,
    DeliveryTracker,
    parse_delivery_request,
)
from core.handle.sendAudioHandle import sendAudioMessage
from core.handle.textHandler.listenMessageHandler import ListenTextMessageHandler
from core.providers.tts.dto.dto import ContentType, SentenceType, TTSMessageDTO


class NullLogger:
    def bind(self, **kwargs):
        return self

    def info(self, *args, **kwargs):
        return None

    def debug(self, *args, **kwargs):
        return None

    def warning(self, *args, **kwargs):
        return None

    def error(self, *args, **kwargs):
        return None


class FakeWebSocket:
    def __init__(self):
        self.closed = False
        self.messages = []

    async def send(self, message):
        self.messages.append(message)


class FakeTTS:
    def __init__(self):
        self.conn = None
        self.tts_text_queue = queue.Queue()
        self.tts_audio_queue = queue.Queue()
        self.tts_audio_first_sentence = True
        self.stored_text = {}

    def store_tts_text(self, sentence_id, text):
        self.stored_text[sentence_id] = text

    def tts_one_sentence(
        self,
        conn,
        content_type,
        content_detail=None,
        content_file=None,
        sentence_id=None,
    ):
        self.tts_text_queue.put(
            TTSMessageDTO(
                sentence_id=sentence_id,
                sentence_type=SentenceType.MIDDLE,
                content_type=content_type,
                content_detail=content_detail,
                content_file=content_file,
            )
        )


class FakeConnection:
    def __init__(self):
        self.websocket = FakeWebSocket()
        self.stop_event = threading.Event()
        self.tts_ready_event = asyncio.Event()
        self.tts = FakeTTS()
        self.tts.conn = self
        self.tts_ready_event.set()
        self.client_is_speaking = False
        self.client_have_voice = False
        self.client_abort = False
        self.client_listen_mode = "auto"
        self.sentence_id = None
        self.session_id = "test-session"
        self.calling = False
        self.close_after_chat = False
        self.config = {"enable_stop_tts_notify": False}
        self.logger = NullLogger()
        self.server = None
        self.chat = Mock()
        self.reset_count = 0

    def clearSpeakStatus(self):
        self.client_is_speaking = False

    def reset_audio_states(self):
        self.reset_count += 1


def future_request(
    delivery_id="delivery-1",
    target_device_id="device-1",
    text="Task complete",
    expires_in_seconds=60,
):
    expires_at = datetime.now(timezone.utc) + timedelta(
        seconds=expires_in_seconds
    )
    return parse_delivery_request(
        {
            "deliveryId": delivery_id,
            "targetDeviceId": target_device_id,
            "text": text,
            "expiresAt": expires_at.isoformat(),
            "priority": "normal",
        }
    )


class ConnectionRegistryTests(unittest.IsolatedAsyncioTestCase):
    async def test_old_connection_cannot_unregister_replacement(self):
        registry = ConnectionRegistry()
        old_connection = object()
        new_connection = object()

        self.assertIsNone(await registry.register("device-1", old_connection))
        self.assertIs(
            await registry.register("device-1", new_connection),
            old_connection,
        )

        self.assertFalse(await registry.unregister("device-1", old_connection))
        self.assertIs(await registry.get("device-1"), new_connection)
        self.assertTrue(await registry.unregister("device-1", new_connection))
        self.assertIsNone(await registry.get("device-1"))

    async def test_old_delivery_cannot_release_new_claim(self):
        registry = ConnectionRegistry()
        connection = object()
        await registry.register("device-1", connection)
        self.assertEqual(
            await registry.claim("device-1", connection, "delivery-new"),
            DELIVERY_ACCEPTED,
        )

        released = await registry.release_connection(
            connection,
            expected_delivery_id="delivery-old",
        )

        self.assertIsNone(released)
        self.assertTrue(
            await registry.owns_claim(
                "device-1",
                connection,
                "delivery-new",
            )
        )


class BusyDuringClaimRegistry(ConnectionRegistry):
    async def claim(self, device_id, connection, delivery_id):
        connection.client_have_voice = True
        return await super().claim(device_id, connection, delivery_id)


class InterruptingTracker(DeliveryTracker):
    def __init__(self):
        super().__init__()
        self.on_accepted = None

    async def record(self, request, status, **kwargs):
        result = await super().record(request, status, **kwargs)
        if status == DELIVERY_ACCEPTED and self.on_accepted is not None:
            callback = self.on_accepted
            self.on_accepted = None
            await callback()
        return result


class DeliveryServiceTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.registry = ConnectionRegistry()
        self.service = DeliveryService(
            self.registry,
            ack_timeout=0.2,
            tts_ready_timeout=0.05,
        )

    async def asyncTearDown(self):
        await self.service.close()

    async def test_offline_device_returns_offline(self):
        result = await self.service.deliver(future_request())
        self.assertEqual(result.status, DELIVERY_OFFLINE)
        self.assertEqual(result.reason, "device_offline")

    async def test_busy_device_does_not_enqueue(self):
        connection = FakeConnection()
        connection.client_is_speaking = True
        await self.registry.register("device-1", connection)

        result = await self.service.deliver(future_request())

        self.assertEqual(result.status, DELIVERY_BUSY)
        self.assertTrue(connection.tts.tts_text_queue.empty())
        connection.chat.assert_not_called()

    async def test_active_device_call_is_busy(self):
        connection = FakeConnection()
        connection.calling = True
        await self.registry.register("device-1", connection)

        result = await self.service.deliver(future_request())

        self.assertEqual(result.status, DELIVERY_BUSY)
        self.assertTrue(connection.tts.tts_text_queue.empty())

    async def test_connection_becoming_busy_during_claim_is_rejected(self):
        registry = BusyDuringClaimRegistry()
        service = DeliveryService(registry)
        self.addAsyncCleanup(service.close)
        connection = FakeConnection()
        await registry.register("device-1", connection)

        result = await service.deliver(future_request())

        self.assertEqual(result.status, DELIVERY_BUSY)
        self.assertEqual(result.reason, "device_became_busy")
        self.assertTrue(connection.tts.tts_text_queue.empty())

    async def test_connection_becoming_busy_while_tts_initializes_is_rejected(self):
        connection = FakeConnection()
        connection.tts.conn = None
        connection.tts_ready_event.clear()
        await self.registry.register("device-1", connection)

        delivery_task = asyncio.create_task(
            self.service.deliver(future_request())
        )
        await asyncio.sleep(0)
        connection.client_have_voice = True
        connection.tts.conn = connection
        connection.tts_ready_event.set()
        result = await delivery_task

        self.assertEqual(result.status, DELIVERY_BUSY)
        self.assertEqual(result.reason, "device_became_busy")
        self.assertTrue(connection.tts.tts_text_queue.empty())

    async def test_tts_not_ready_returns_failed(self):
        connection = FakeConnection()
        connection.tts = None
        connection.tts_ready_event.clear()
        await self.registry.register("device-1", connection)

        result = await self.service.deliver(future_request())

        self.assertEqual(result.status, DELIVERY_FAILED)
        self.assertEqual(result.reason, "tts_enqueue_failed")
        connection.chat.assert_not_called()

        replacement = FakeConnection()
        await self.registry.register("device-1", replacement)
        retry = await self.service.deliver(
            future_request(delivery_id="delivery-retry")
        )
        self.assertEqual(retry.status, DELIVERY_ACCEPTED)

    async def test_delivery_reuses_tts_queue_without_calling_llm(self):
        connection = FakeConnection()
        await self.registry.register("device-1", connection)

        result = await self.service.deliver(future_request(text="Hello Jarvis"))

        self.assertEqual(result.status, DELIVERY_ACCEPTED)
        self.assertEqual(connection.tts.stored_text[result.sentence_id], "Hello Jarvis")
        messages = [
            connection.tts.tts_text_queue.get_nowait()
            for _ in range(connection.tts.tts_text_queue.qsize())
        ]
        self.assertEqual(
            [message.sentence_type for message in messages],
            [SentenceType.FIRST, SentenceType.MIDDLE, SentenceType.LAST],
        )
        self.assertEqual(messages[1].content_type, ContentType.TEXT)
        self.assertEqual(messages[1].content_detail, "Hello Jarvis")
        connection.chat.assert_not_called()
        self.assertEqual(
            json.loads(connection.websocket.messages[0])["state"],
            "start",
        )

    async def test_production_hooks_track_dispatch_and_inferred_delivery(self):
        connection = FakeConnection()
        connection.server = SimpleNamespace(delivery_service=self.service)
        await self.registry.register("device-1", connection)
        accepted = await self.service.deliver(future_request())

        await sendAudioMessage(
            connection,
            SentenceType.LAST,
            [],
            None,
            None,
        )
        dispatched = await self.service.get_status("delivery-1")
        self.assertEqual(dispatched.status, DELIVERY_DISPATCHED)

        await ListenTextMessageHandler().handle(
            connection,
            {"type": "listen", "state": "start"},
        )
        delivered = await self.service.get_status("delivery-1")
        self.assertEqual(delivered.status, DELIVERY_DELIVERED_INFERRED)
        self.assertEqual(delivered.reason, "listen_resumed_after_tts_stop")
        self.assertEqual(connection.reset_count, 1)

    async def test_listen_start_before_dispatch_does_not_infer_delivery(self):
        connection = FakeConnection()
        connection.server = SimpleNamespace(delivery_service=self.service)
        await self.registry.register("device-1", connection)
        await self.service.deliver(future_request())

        await ListenTextMessageHandler().handle(
            connection,
            {"type": "listen", "state": "start"},
        )
        record = await self.service.get_status("delivery-1")

        self.assertEqual(record.status, DELIVERY_ACCEPTED)

    async def test_manual_listen_start_does_not_infer_delivery(self):
        connection = FakeConnection()
        connection.client_listen_mode = "manual"
        connection.server = SimpleNamespace(delivery_service=self.service)
        await self.registry.register("device-1", connection)
        await self.service.deliver(future_request())
        await sendAudioMessage(
            connection,
            SentenceType.LAST,
            [],
            None,
            None,
        )

        await ListenTextMessageHandler().handle(
            connection,
            {"type": "listen", "state": "start"},
        )
        record = await self.service.get_status("delivery-1")
        next_delivery = await self.service.deliver(
            future_request(delivery_id="delivery-2")
        )

        self.assertEqual(record.status, DELIVERY_DISPATCHED)
        self.assertEqual(record.reason, "manual_mode_no_ack")
        self.assertEqual(next_delivery.status, DELIVERY_ACCEPTED)

    async def test_failure_before_tts_binding_releases_claim(self):
        connection = FakeConnection()
        connection.tts.conn = None
        connection.tts_ready_event.clear()
        await self.registry.register("device-1", connection)

        first_task = asyncio.create_task(
            self.service.deliver(future_request())
        )
        await asyncio.sleep(0)
        await self.service.mark_connection_failed(
            connection,
            "client_aborted",
        )
        connection.tts.conn = connection
        connection.tts_ready_event.set()
        first = await first_task
        retry = await self.service.deliver(
            future_request(delivery_id="delivery-retry")
        )

        self.assertEqual(first.status, DELIVERY_FAILED)
        self.assertEqual(first.reason, "delivery_claim_lost")
        self.assertEqual(retry.status, DELIVERY_ACCEPTED)

    async def test_cancelled_delivery_releases_pre_binding_claim(self):
        connection = FakeConnection()
        connection.tts.conn = None
        connection.tts_ready_event.clear()
        await self.registry.register("device-1", connection)

        delivery_task = asyncio.create_task(
            self.service.deliver(future_request())
        )
        await asyncio.sleep(0)
        delivery_task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await delivery_task
        connection.tts.conn = connection
        connection.tts_ready_event.set()
        retry = await self.service.deliver(
            future_request(delivery_id="delivery-retry")
        )

        self.assertEqual(retry.status, DELIVERY_ACCEPTED)

    async def test_abort_during_acceptance_cannot_enqueue_after_claim_loss(self):
        tracker = InterruptingTracker()
        service = DeliveryService(self.registry, tracker=tracker)
        self.addAsyncCleanup(service.close)
        connection = FakeConnection()
        await self.registry.register("device-1", connection)
        tracker.on_accepted = lambda: service.mark_connection_failed(
            connection,
            "client_aborted",
        )

        result = await service.deliver(future_request())

        self.assertEqual(result.status, DELIVERY_FAILED)
        self.assertEqual(result.reason, "delivery_claim_lost")
        self.assertTrue(connection.tts.tts_text_queue.empty())
        self.assertFalse(
            await self.registry.owns_claim(
                "device-1",
                connection,
                "delivery-1",
            )
        )

    async def test_reconnect_fails_old_delivery_without_removing_new_connection(self):
        old_connection = FakeConnection()
        new_connection = FakeConnection()
        await self.registry.register("device-1", old_connection)
        accepted = await self.service.deliver(future_request())
        self.assertEqual(accepted.status, DELIVERY_ACCEPTED)

        replaced = await self.registry.register("device-1", new_connection)
        await self.service.mark_connection_failed(replaced, "connection_replaced")
        self.assertFalse(
            await self.registry.unregister("device-1", old_connection)
        )

        record = await self.service.get_status("delivery-1")
        self.assertEqual(record.status, DELIVERY_FAILED)
        self.assertEqual(record.reason, "connection_replaced")
        self.assertIs(await self.registry.get("device-1"), new_connection)

    async def test_same_delivery_id_is_idempotent_while_accepted(self):
        connection = FakeConnection()
        await self.registry.register("device-1", connection)
        request = future_request()

        first = await self.service.deliver(request)
        queued_after_first = connection.tts.tts_text_queue.qsize()
        second = await self.service.deliver(request)

        self.assertEqual(first.status, DELIVERY_ACCEPTED)
        self.assertEqual(second.status, DELIVERY_ACCEPTED)
        self.assertEqual(
            connection.tts.tts_text_queue.qsize(),
            queued_after_first,
        )

    async def test_same_delivery_id_with_different_payload_is_rejected(self):
        connection = FakeConnection()
        await self.registry.register("device-1", connection)

        await self.service.deliver(future_request(text="First message"))
        conflict = await self.service.deliver(
            future_request(text="Different message")
        )

        self.assertEqual(conflict.status, DELIVERY_FAILED)
        self.assertEqual(conflict.reason, "delivery_id_conflict")

    async def test_concurrent_identical_delivery_is_enqueued_once(self):
        connection = FakeConnection()
        connection.tts.conn = None
        connection.tts_ready_event.clear()
        await self.registry.register("device-1", connection)
        request = future_request()

        first_task = asyncio.create_task(self.service.deliver(request))
        await asyncio.sleep(0)
        second_task = asyncio.create_task(self.service.deliver(request))
        await asyncio.sleep(0)
        connection.tts.conn = connection
        connection.tts_ready_event.set()
        first, second = await asyncio.gather(first_task, second_task)

        self.assertEqual(first.status, DELIVERY_ACCEPTED)
        self.assertEqual(second.status, DELIVERY_ACCEPTED)
        self.assertEqual(connection.tts.tts_text_queue.qsize(), 3)

    async def test_concurrent_conflicting_delivery_id_is_rejected(self):
        connection = FakeConnection()
        connection.tts.conn = None
        connection.tts_ready_event.clear()
        await self.registry.register("device-1", connection)

        first_task = asyncio.create_task(
            self.service.deliver(future_request(text="First message"))
        )
        await asyncio.sleep(0)
        conflict = await self.service.deliver(
            future_request(text="Different message")
        )
        connection.tts.conn = connection
        connection.tts_ready_event.set()
        first = await first_task

        self.assertEqual(first.status, DELIVERY_ACCEPTED)
        self.assertEqual(conflict.status, DELIVERY_FAILED)
        self.assertEqual(conflict.reason, "delivery_id_conflict")
        stored = await self.service.get_status("delivery-1")
        self.assertEqual(stored.status, DELIVERY_ACCEPTED)

    async def test_dispatch_timeout_fails_delivery_and_releases_connection(self):
        service = DeliveryService(
            self.registry,
            dispatch_timeout=0.01,
            ack_timeout=0.2,
        )
        self.addAsyncCleanup(service.close)
        connection = FakeConnection()
        await self.registry.register("device-1", connection)

        accepted = await service.deliver(future_request())
        await asyncio.sleep(0.03)
        timed_out = await service.get_status("delivery-1")
        connection.client_is_speaking = False
        retry = await service.deliver(
            future_request(delivery_id="delivery-retry")
        )

        self.assertEqual(accepted.status, DELIVERY_ACCEPTED)
        self.assertEqual(timed_out.status, DELIVERY_FAILED)
        self.assertEqual(timed_out.reason, "tts_dispatch_timeout")
        self.assertEqual(retry.status, DELIVERY_ACCEPTED)

    async def test_expiry_before_dispatch_uses_expired_status(self):
        service = DeliveryService(
            self.registry,
            dispatch_timeout=0.2,
            ack_timeout=0.2,
        )
        self.addAsyncCleanup(service.close)
        connection = FakeConnection()
        await self.registry.register("device-1", connection)

        accepted = await service.deliver(
            future_request(expires_in_seconds=0.01)
        )
        await asyncio.sleep(0.03)
        expired = await service.get_status("delivery-1")

        self.assertEqual(accepted.status, DELIVERY_ACCEPTED)
        self.assertEqual(expired.status, DELIVERY_EXPIRED)
        self.assertEqual(expired.reason, "expired_before_dispatch")

    async def test_ack_timeout_keeps_dispatched_status_and_releases_connection(self):
        service = DeliveryService(
            self.registry,
            dispatch_timeout=0.2,
            ack_timeout=0.01,
        )
        self.addAsyncCleanup(service.close)
        connection = FakeConnection()
        await self.registry.register("device-1", connection)

        accepted = await service.deliver(future_request())
        await service.mark_dispatched(connection, accepted.sentence_id)
        await asyncio.sleep(0.03)
        after_timeout = await service.get_status("delivery-1")
        connection.client_is_speaking = False
        retry = await service.deliver(
            future_request(delivery_id="delivery-retry")
        )

        self.assertEqual(after_timeout.status, DELIVERY_DISPATCHED)
        self.assertEqual(after_timeout.reason, "listen_ack_timeout")
        self.assertEqual(retry.status, DELIVERY_ACCEPTED)

    async def test_late_ack_after_timeout_cannot_complete_new_delivery(self):
        service = DeliveryService(
            self.registry,
            dispatch_timeout=0.2,
            ack_timeout=0.01,
        )
        self.addAsyncCleanup(service.close)
        connection = FakeConnection()
        connection.server = SimpleNamespace(delivery_service=service)
        await self.registry.register("device-1", connection)

        first = await service.deliver(future_request())
        await service.mark_dispatched(connection, first.sentence_id)
        await asyncio.sleep(0.03)
        connection.client_is_speaking = False
        second = await service.deliver(
            future_request(delivery_id="delivery-2")
        )
        await service.mark_dispatched(connection, second.sentence_id)
        await ListenTextMessageHandler().handle(
            connection,
            {"type": "listen", "state": "start"},
        )
        second_status = await service.get_status("delivery-2")

        self.assertEqual(second_status.status, DELIVERY_DISPATCHED)

    async def test_late_ack_after_abort_cannot_complete_new_delivery(self):
        connection = FakeConnection()
        connection.server = SimpleNamespace(delivery_service=self.service)
        await self.registry.register("device-1", connection)

        await self.service.deliver(future_request())
        await self.service.mark_connection_failed(
            connection,
            "client_aborted",
        )
        connection.client_is_speaking = False
        connection.client_abort = False
        second = await self.service.deliver(
            future_request(delivery_id="delivery-2")
        )
        await self.service.mark_dispatched(connection, second.sentence_id)
        await ListenTextMessageHandler().handle(
            connection,
            {"type": "listen", "state": "start"},
        )
        second_status = await self.service.get_status("delivery-2")

        self.assertEqual(second_status.status, DELIVERY_DISPATCHED)

    async def test_idle_listen_barrier_restores_inferred_ack_for_later_delivery(self):
        service = DeliveryService(
            self.registry,
            dispatch_timeout=0.2,
            ack_timeout=0.01,
        )
        self.addAsyncCleanup(service.close)
        connection = FakeConnection()
        connection.server = SimpleNamespace(delivery_service=service)
        await self.registry.register("device-1", connection)

        first = await service.deliver(future_request())
        await service.mark_dispatched(connection, first.sentence_id)
        await asyncio.sleep(0.03)
        connection.client_is_speaking = False

        await ListenTextMessageHandler().handle(
            connection,
            {"type": "listen", "state": "start"},
        )
        first_after_barrier = await service.get_status("delivery-1")

        second = await service.deliver(
            future_request(delivery_id="delivery-2")
        )
        await service.mark_dispatched(connection, second.sentence_id)
        await ListenTextMessageHandler().handle(
            connection,
            {"type": "listen", "state": "start"},
        )
        second_after_ack = await service.get_status("delivery-2")

        self.assertEqual(first_after_barrier.status, DELIVERY_DISPATCHED)
        self.assertEqual(first_after_barrier.reason, "listen_ack_timeout")
        self.assertEqual(
            second_after_ack.status,
            DELIVERY_DELIVERED_INFERRED,
        )

    async def test_replaced_connection_does_not_receive_old_connection_ack(self):
        service = DeliveryService(
            self.registry,
            dispatch_timeout=0.2,
            ack_timeout=0.01,
        )
        self.addAsyncCleanup(service.close)
        old_connection = FakeConnection()
        old_connection.server = SimpleNamespace(delivery_service=service)
        await self.registry.register("device-1", old_connection)

        first = await service.deliver(future_request())
        await service.mark_dispatched(old_connection, first.sentence_id)
        await asyncio.sleep(0.03)

        new_connection = FakeConnection()
        new_connection.server = SimpleNamespace(delivery_service=service)
        replaced = await self.registry.register("device-1", new_connection)
        await service.mark_connection_failed(replaced, "connection_replaced")
        second = await service.deliver(
            future_request(delivery_id="delivery-2")
        )
        await service.mark_dispatched(new_connection, second.sentence_id)

        await ListenTextMessageHandler().handle(
            old_connection,
            {"type": "listen", "state": "start"},
        )
        second_after_old_ack = await service.get_status("delivery-2")
        await ListenTextMessageHandler().handle(
            new_connection,
            {"type": "listen", "state": "start"},
        )
        second_after_new_ack = await service.get_status("delivery-2")

        self.assertEqual(
            second_after_old_ack.status,
            DELIVERY_DISPATCHED,
        )
        self.assertEqual(
            second_after_new_ack.status,
            DELIVERY_DELIVERED_INFERRED,
        )


class DeliveryTrackerTests(unittest.IsolatedAsyncioTestCase):
    async def test_terminal_delivered_state_cannot_regress_to_failed(self):
        tracker = DeliveryTracker()
        request = future_request()
        await tracker.record(request, DELIVERY_ACCEPTED, sentence_id="sentence-1")
        await tracker.transition(request.delivery_id, DELIVERY_DISPATCHED)
        await tracker.transition(
            request.delivery_id,
            DELIVERY_DELIVERED_INFERRED,
        )

        result = await tracker.transition(
            request.delivery_id,
            DELIVERY_FAILED,
            reason="late_disconnect",
        )

        self.assertEqual(result.status, DELIVERY_DELIVERED_INFERRED)
        self.assertIsNone(result.reason)

    async def test_ack_timed_out_dispatched_records_are_evicted(self):
        tracker = DeliveryTracker(max_records=2)
        requests = [
            future_request(delivery_id=f"delivery-{index}")
            for index in range(3)
        ]
        for request in requests:
            await tracker.record(request, DELIVERY_ACCEPTED)
            await tracker.transition(request.delivery_id, DELIVERY_DISPATCHED)
            await tracker.transition(
                request.delivery_id,
                DELIVERY_DISPATCHED,
                reason="listen_ack_timeout",
            )

        self.assertIsNone(await tracker.get("delivery-0"))
        self.assertIsNotNone(await tracker.get("delivery-1"))
        self.assertIsNotNone(await tracker.get("delivery-2"))


if __name__ == "__main__":
    unittest.main()
