from __future__ import annotations

import asyncio
import hashlib
import json
import re
import uuid
import weakref
from collections import OrderedDict
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from typing import Any, Callable

from core.handle.sendAudioHandle import send_tts_message
from core.providers.tts.dto.dto import ContentType, SentenceType, TTSMessageDTO


DELIVERY_ACCEPTED = "accepted"
DELIVERY_BUSY = "busy"
DELIVERY_OFFLINE = "offline"
DELIVERY_EXPIRED = "expired"
DELIVERY_FAILED = "failed"
DELIVERY_DISPATCHED = "dispatched"
DELIVERY_DELIVERED_INFERRED = "delivered_inferred"

MAX_DELIVERY_ID_CHARS = 128
MAX_DEVICE_ID_CHARS = 128
MAX_TTS_TEXT_CHARS = 500
MAX_TTS_TEXT_BYTES = 2000
MAX_DELIVERY_TTL = timedelta(minutes=10)

_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
_ALLOWED_TRANSITIONS = {
    DELIVERY_ACCEPTED: {
        DELIVERY_BUSY,
        DELIVERY_DISPATCHED,
        DELIVERY_FAILED,
        DELIVERY_EXPIRED,
    },
    DELIVERY_BUSY: {
        DELIVERY_ACCEPTED,
        DELIVERY_BUSY,
        DELIVERY_OFFLINE,
        DELIVERY_EXPIRED,
        DELIVERY_FAILED,
    },
    DELIVERY_OFFLINE: {
        DELIVERY_ACCEPTED,
        DELIVERY_BUSY,
        DELIVERY_OFFLINE,
        DELIVERY_EXPIRED,
        DELIVERY_FAILED,
    },
    DELIVERY_FAILED: {
        DELIVERY_ACCEPTED,
        DELIVERY_BUSY,
        DELIVERY_OFFLINE,
        DELIVERY_EXPIRED,
        DELIVERY_FAILED,
    },
    DELIVERY_DISPATCHED: {
        DELIVERY_DELIVERED_INFERRED,
        DELIVERY_FAILED,
        DELIVERY_EXPIRED,
    },
    DELIVERY_DELIVERED_INFERRED: set(),
    DELIVERY_EXPIRED: set(),
}


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _isoformat_utc(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def is_valid_delivery_id(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) <= MAX_DELIVERY_ID_CHARS
        and _ID_PATTERN.fullmatch(value) is not None
    )


class DeliveryValidationError(ValueError):
    pass


@dataclass(frozen=True)
class DeliveryRequest:
    delivery_id: str
    target_device_id: str
    text: str
    expires_at: datetime
    priority: str
    fingerprint: str


@dataclass
class DeliveryRecord:
    delivery_id: str
    fingerprint: str
    status: str
    created_at: datetime
    updated_at: datetime
    expires_at: datetime
    reason: str | None = None
    sentence_id: str | None = None

    def public_dict(self) -> dict[str, Any]:
        result = {
            "deliveryId": self.delivery_id,
            "status": self.status,
            "createdAt": _isoformat_utc(self.created_at),
            "updatedAt": _isoformat_utc(self.updated_at),
            "expiresAt": _isoformat_utc(self.expires_at),
        }
        if self.reason:
            result["reason"] = self.reason
        return result


@dataclass
class ConnectionSlot:
    connection: Any
    active_delivery_id: str | None = None


@dataclass(frozen=True)
class DeliveryBinding:
    device_id: str
    delivery_id: str
    sentence_id: str


def parse_delivery_request(
    payload: Any,
    *,
    now: datetime | None = None,
) -> DeliveryRequest:
    if not isinstance(payload, dict):
        raise DeliveryValidationError("request body must be a JSON object")

    allowed_keys = {
        "deliveryId",
        "targetDeviceId",
        "text",
        "expiresAt",
        "priority",
    }
    required_keys = {"deliveryId", "targetDeviceId", "text", "expiresAt"}
    extra_keys = set(payload) - allowed_keys
    missing_keys = required_keys - set(payload)
    if extra_keys:
        raise DeliveryValidationError("request contains unsupported fields")
    if missing_keys:
        raise DeliveryValidationError("request is missing required fields")

    delivery_id = payload["deliveryId"]
    target_device_id = payload["targetDeviceId"]
    text = payload["text"]
    expires_at_raw = payload["expiresAt"]
    priority = payload.get("priority", "normal")

    if not is_valid_delivery_id(delivery_id):
        raise DeliveryValidationError("deliveryId has an invalid format")
    if (
        not isinstance(target_device_id, str)
        or len(target_device_id) > MAX_DEVICE_ID_CHARS
        or not _ID_PATTERN.fullmatch(target_device_id)
    ):
        raise DeliveryValidationError("targetDeviceId has an invalid format")
    if not isinstance(text, str):
        raise DeliveryValidationError("text must be a string")
    normalized_text = text.strip()
    if not normalized_text:
        raise DeliveryValidationError("text must not be empty")
    if len(normalized_text) > MAX_TTS_TEXT_CHARS:
        raise DeliveryValidationError("text is too long")
    if len(normalized_text.encode("utf-8")) > MAX_TTS_TEXT_BYTES:
        raise DeliveryValidationError("text is too large")
    if not isinstance(priority, str) or priority not in {"normal", "high"}:
        raise DeliveryValidationError("priority must be normal or high")
    if not isinstance(expires_at_raw, str):
        raise DeliveryValidationError("expiresAt must be an ISO-8601 string")

    try:
        expires_at = datetime.fromisoformat(expires_at_raw.replace("Z", "+00:00"))
    except ValueError as exc:
        raise DeliveryValidationError("expiresAt has an invalid format") from exc
    if expires_at.tzinfo is None:
        raise DeliveryValidationError("expiresAt must include a timezone")
    expires_at = expires_at.astimezone(timezone.utc)

    current_time = now or utc_now()
    if current_time.tzinfo is None:
        current_time = current_time.replace(tzinfo=timezone.utc)
    current_time = current_time.astimezone(timezone.utc)
    if expires_at - current_time > MAX_DELIVERY_TTL:
        raise DeliveryValidationError("expiresAt exceeds the maximum TTL")

    fingerprint_payload = {
        "deliveryId": delivery_id,
        "targetDeviceId": target_device_id,
        "text": normalized_text,
        "expiresAt": _isoformat_utc(expires_at),
        "priority": priority,
    }
    fingerprint = hashlib.sha256(
        json.dumps(
            fingerprint_payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()

    return DeliveryRequest(
        delivery_id=delivery_id,
        target_device_id=target_device_id,
        text=normalized_text,
        expires_at=expires_at,
        priority=priority,
        fingerprint=fingerprint,
    )


class ConnectionRegistry:
    def __init__(self):
        self._slots: dict[str, ConnectionSlot] = {}
        self._lock = asyncio.Lock()

    async def register(self, device_id: str, connection: Any) -> Any | None:
        async with self._lock:
            previous = self._slots.get(device_id)
            self._slots[device_id] = ConnectionSlot(connection=connection)
            return previous.connection if previous else None

    async def unregister(self, device_id: str, connection: Any) -> bool:
        async with self._lock:
            current = self._slots.get(device_id)
            if current is None or current.connection is not connection:
                return False
            del self._slots[device_id]
            return True

    async def get(self, device_id: str) -> Any | None:
        async with self._lock:
            slot = self._slots.get(device_id)
            return slot.connection if slot else None

    async def claim(
        self,
        device_id: str,
        connection: Any,
        delivery_id: str,
    ) -> str:
        async with self._lock:
            slot = self._slots.get(device_id)
            if slot is None or slot.connection is not connection:
                return DELIVERY_OFFLINE
            if slot.active_delivery_id is not None:
                return DELIVERY_BUSY
            slot.active_delivery_id = delivery_id
            return DELIVERY_ACCEPTED

    async def release(
        self,
        device_id: str,
        connection: Any,
        delivery_id: str,
    ) -> bool:
        async with self._lock:
            slot = self._slots.get(device_id)
            if (
                slot is None
                or slot.connection is not connection
                or slot.active_delivery_id != delivery_id
            ):
                return False
            slot.active_delivery_id = None
            return True

    async def owns_claim(
        self,
        device_id: str,
        connection: Any,
        delivery_id: str,
    ) -> bool:
        async with self._lock:
            slot = self._slots.get(device_id)
            return bool(
                slot is not None
                and slot.connection is connection
                and slot.active_delivery_id == delivery_id
            )

    async def has_active_delivery(self, connection: Any) -> bool:
        async with self._lock:
            return any(
                slot.connection is connection
                and slot.active_delivery_id is not None
                for slot in self._slots.values()
            )

    async def release_connection(
        self,
        connection: Any,
        expected_delivery_id: str | None = None,
    ) -> tuple[str, str] | None:
        async with self._lock:
            for device_id, slot in self._slots.items():
                if (
                    slot.connection is connection
                    and slot.active_delivery_id is not None
                    and (
                        expected_delivery_id is None
                        or slot.active_delivery_id == expected_delivery_id
                    )
                ):
                    delivery_id = slot.active_delivery_id
                    slot.active_delivery_id = None
                    return device_id, delivery_id
            return None


class DeliveryTracker:
    def __init__(
        self,
        *,
        clock: Callable[[], datetime] = utc_now,
        max_records: int = 1000,
    ):
        self._clock = clock
        self._max_records = max_records
        self._records: OrderedDict[str, DeliveryRecord] = OrderedDict()
        self._lock = asyncio.Lock()

    async def get(self, delivery_id: str) -> DeliveryRecord | None:
        async with self._lock:
            record = self._records.get(delivery_id)
            return replace(record) if record else None

    async def record(
        self,
        request: DeliveryRequest,
        status: str,
        *,
        reason: str | None = None,
        sentence_id: str | None = None,
    ) -> DeliveryRecord:
        async with self._lock:
            now = self._clock()
            existing = self._records.get(request.delivery_id)
            if existing is None:
                record = DeliveryRecord(
                    delivery_id=request.delivery_id,
                    fingerprint=request.fingerprint,
                    status=status,
                    created_at=now,
                    updated_at=now,
                    expires_at=request.expires_at,
                    reason=reason,
                    sentence_id=sentence_id,
                )
                self._records[request.delivery_id] = record
            else:
                if existing.fingerprint != request.fingerprint:
                    return replace(existing)
                if existing.status != status:
                    allowed = _ALLOWED_TRANSITIONS.get(existing.status, set())
                    if status not in allowed:
                        return replace(existing)
                existing.status = status
                existing.updated_at = now
                existing.reason = reason
                if sentence_id is not None:
                    existing.sentence_id = sentence_id
                record = existing
                self._records.move_to_end(request.delivery_id)

            self._prune_locked()
            return replace(record)

    async def transition(
        self,
        delivery_id: str,
        status: str,
        *,
        reason: str | None = None,
    ) -> DeliveryRecord | None:
        async with self._lock:
            record = self._records.get(delivery_id)
            if record is None:
                return None
            if record.status == status:
                if reason is not None and reason != record.reason:
                    record.reason = reason
                    record.updated_at = self._clock()
                    self._records.move_to_end(delivery_id)
                    self._prune_locked()
                return replace(record)
            allowed = _ALLOWED_TRANSITIONS.get(record.status, set())
            if status not in allowed:
                return replace(record)
            record.status = status
            record.updated_at = self._clock()
            record.reason = reason
            self._records.move_to_end(delivery_id)
            self._prune_locked()
            return replace(record)

    def _prune_locked(self) -> None:
        while len(self._records) > self._max_records:
            evicted = False
            for delivery_id, candidate in self._records.items():
                is_active = candidate.status == DELIVERY_ACCEPTED or (
                    candidate.status == DELIVERY_DISPATCHED
                    and candidate.reason is None
                )
                if not is_active:
                    del self._records[delivery_id]
                    evicted = True
                    break
            if not evicted:
                break


class DeliveryService:
    def __init__(
        self,
        registry: ConnectionRegistry | None = None,
        tracker: DeliveryTracker | None = None,
        *,
        clock: Callable[[], datetime] = utc_now,
        tts_ready_timeout: float = 3.0,
        dispatch_timeout: float = 180.0,
        ack_timeout: float = 15.0,
    ):
        self.registry = registry or ConnectionRegistry()
        self.tracker = tracker or DeliveryTracker(clock=clock)
        self._clock = clock
        self._tts_ready_timeout = tts_ready_timeout
        self._dispatch_timeout = dispatch_timeout
        self._ack_timeout = ack_timeout
        self._bindings: dict[int, DeliveryBinding] = {}
        self._watchdogs: dict[str, asyncio.Task] = {}
        self._inflight: dict[
            str,
            tuple[str, asyncio.Future[DeliveryRecord]],
        ] = {}
        self._inferred_ack_disabled: weakref.WeakSet[Any] = weakref.WeakSet()
        self._lock = asyncio.Lock()

    async def deliver(self, request: DeliveryRequest) -> DeliveryRecord:
        async with self._lock:
            inflight = self._inflight.get(request.delivery_id)
            if inflight is None:
                result_future = asyncio.get_running_loop().create_future()
                self._inflight[request.delivery_id] = (
                    request.fingerprint,
                    result_future,
                )
                is_leader = True
            else:
                inflight_fingerprint, result_future = inflight
                if inflight_fingerprint != request.fingerprint:
                    return self._conflict_record(request)
                is_leader = False

        if not is_leader:
            return replace(await asyncio.shield(result_future))

        try:
            result = await self._deliver_once(request)
        except BaseException:
            async with self._lock:
                current = self._inflight.get(request.delivery_id)
                if current is not None and current[1] is result_future:
                    self._inflight.pop(request.delivery_id, None)
                if not result_future.done():
                    result_future.cancel()
            raise

        async with self._lock:
            current = self._inflight.get(request.delivery_id)
            if current is not None and current[1] is result_future:
                self._inflight.pop(request.delivery_id, None)
            if not result_future.done():
                result_future.set_result(replace(result))
        return result

    async def _deliver_once(self, request: DeliveryRequest) -> DeliveryRecord:
        now = self._clock()
        existing = await self.tracker.get(request.delivery_id)
        if existing is not None:
            if existing.fingerprint != request.fingerprint:
                return self._conflict_record(request, now=now)
            if existing.status in {
                DELIVERY_ACCEPTED,
                DELIVERY_DISPATCHED,
                DELIVERY_DELIVERED_INFERRED,
                DELIVERY_EXPIRED,
            }:
                return existing

        if request.expires_at <= now:
            return await self.tracker.record(
                request,
                DELIVERY_EXPIRED,
                reason="expired_before_delivery",
            )

        connection = await self.registry.get(request.target_device_id)
        if connection is None or not self._connection_is_open(connection):
            return await self.tracker.record(
                request,
                DELIVERY_OFFLINE,
                reason="device_offline",
            )
        if self._connection_is_busy(connection):
            return await self.tracker.record(
                request,
                DELIVERY_BUSY,
                reason="device_busy",
            )

        claim_status = await self.registry.claim(
            request.target_device_id,
            connection,
            request.delivery_id,
        )
        if claim_status != DELIVERY_ACCEPTED:
            return await self.tracker.record(
                request,
                claim_status,
                reason="device_busy" if claim_status == DELIVERY_BUSY else "device_offline",
            )
        if self._connection_is_busy(connection):
            await self.registry.release(
                request.target_device_id,
                connection,
                request.delivery_id,
            )
            return await self.tracker.record(
                request,
                DELIVERY_BUSY,
                reason="device_became_busy",
            )

        try:
            await self._wait_for_tts(connection)
            if not await self.registry.owns_claim(
                request.target_device_id,
                connection,
                request.delivery_id,
            ):
                return await self.tracker.record(
                    request,
                    DELIVERY_FAILED,
                    reason="delivery_claim_lost",
                )
            if request.expires_at <= self._clock():
                await self.registry.release(
                    request.target_device_id,
                    connection,
                    request.delivery_id,
                )
                return await self.tracker.record(
                    request,
                    DELIVERY_EXPIRED,
                    reason="expired_before_enqueue",
                )

            current_connection = await self.registry.get(request.target_device_id)
            if current_connection is not connection:
                await self.registry.release(
                    request.target_device_id,
                    connection,
                    request.delivery_id,
                )
                return await self.tracker.record(
                    request,
                    DELIVERY_OFFLINE,
                    reason="connection_replaced",
                )
            if self._connection_is_busy(connection):
                await self.registry.release(
                    request.target_device_id,
                    connection,
                    request.delivery_id,
                )
                return await self.tracker.record(
                    request,
                    DELIVERY_BUSY,
                    reason="device_became_busy",
                )
            if not await self.registry.owns_claim(
                request.target_device_id,
                connection,
                request.delivery_id,
            ):
                return await self.tracker.record(
                    request,
                    DELIVERY_FAILED,
                    reason="delivery_claim_lost",
                )
            if self._connection_is_busy(connection):
                await self.registry.release(
                    request.target_device_id,
                    connection,
                    request.delivery_id,
                )
                return await self.tracker.record(
                    request,
                    DELIVERY_BUSY,
                    reason="device_became_busy",
                )

            sentence_id = uuid.uuid4().hex
            binding = DeliveryBinding(
                device_id=request.target_device_id,
                delivery_id=request.delivery_id,
                sentence_id=sentence_id,
            )
            self._bindings[id(connection)] = binding
            connection.client_abort = False
            connection.client_is_speaking = True
            connection.sentence_id = sentence_id

            record = await self.tracker.record(
                request,
                DELIVERY_ACCEPTED,
                sentence_id=sentence_id,
            )
            current_binding = await self._get_binding(connection)
            owns_claim = await self.registry.owns_claim(
                request.target_device_id,
                connection,
                request.delivery_id,
            )
            if current_binding != binding or not owns_claim:
                await self._finish_binding(
                    connection,
                    status=DELIVERY_FAILED,
                    reason="delivery_claim_lost",
                    expected_delivery_id=request.delivery_id,
                )
                return await self.tracker.record(
                    request,
                    DELIVERY_FAILED,
                    reason="delivery_claim_lost",
                )

            connection.tts.store_tts_text(sentence_id, request.text)

            await send_tts_message(connection, "start")
            connection.tts.tts_text_queue.put(
                TTSMessageDTO(
                    sentence_id=sentence_id,
                    sentence_type=SentenceType.FIRST,
                    content_type=ContentType.ACTION,
                )
            )
            connection.tts.tts_one_sentence(
                connection,
                ContentType.TEXT,
                content_detail=request.text,
                sentence_id=sentence_id,
            )
            connection.tts.tts_text_queue.put(
                TTSMessageDTO(
                    sentence_id=sentence_id,
                    sentence_type=SentenceType.LAST,
                    content_type=ContentType.ACTION,
                )
            )
            self._schedule_dispatch_watchdog(connection, request)
            return record
        except asyncio.CancelledError:
            await self._disable_inferred_ack_if_bound(connection)
            await asyncio.shield(
                self._finish_binding(
                    connection,
                    status=DELIVERY_FAILED,
                    reason="delivery_request_cancelled",
                    expected_delivery_id=request.delivery_id,
                )
            )
            await asyncio.shield(
                self.registry.release(
                    request.target_device_id,
                    connection,
                    request.delivery_id,
                )
            )
            raise
        except Exception:
            await self._disable_inferred_ack_if_bound(connection)
            if getattr(connection, "client_is_speaking", False):
                try:
                    await send_tts_message(connection, "stop")
                except Exception:
                    pass
                connection.client_is_speaking = False
            await self._finish_binding(
                connection,
                status=DELIVERY_FAILED,
                reason="tts_enqueue_failed",
                expected_delivery_id=request.delivery_id,
            )
            await self.registry.release(
                request.target_device_id,
                connection,
                request.delivery_id,
            )
            return await self.tracker.record(
                request,
                DELIVERY_FAILED,
                reason="tts_enqueue_failed",
            )

    def _conflict_record(
        self,
        request: DeliveryRequest,
        *,
        now: datetime | None = None,
    ) -> DeliveryRecord:
        timestamp = now or self._clock()
        return DeliveryRecord(
            delivery_id=request.delivery_id,
            fingerprint=request.fingerprint,
            status=DELIVERY_FAILED,
            created_at=timestamp,
            updated_at=timestamp,
            expires_at=request.expires_at,
            reason="delivery_id_conflict",
        )

    async def get_status(self, delivery_id: str) -> DeliveryRecord | None:
        return await self.tracker.get(delivery_id)

    async def mark_dispatched(self, connection: Any, sentence_id: str | None) -> None:
        binding = await self._get_binding(connection)
        effective_sentence_id = sentence_id or getattr(
            connection,
            "sentence_id",
            None,
        )
        if binding is None or effective_sentence_id != binding.sentence_id:
            return
        record = await self.tracker.transition(
            binding.delivery_id,
            DELIVERY_DISPATCHED,
        )
        if record is not None and record.status == DELIVERY_DISPATCHED:
            if getattr(connection, "client_listen_mode", None) == "manual":
                await self._finish_binding(
                    connection,
                    status=DELIVERY_DISPATCHED,
                    reason="manual_mode_no_ack",
                    expected_delivery_id=binding.delivery_id,
                )
            else:
                self._schedule_ack_watchdog(
                    connection,
                    binding,
                    record.expires_at,
                )

    async def mark_delivered_inferred(self, connection: Any) -> None:
        binding = await self._get_binding(connection)
        if connection in self._inferred_ack_disabled:
            if binding is None and not await self.registry.has_active_delivery(
                connection
            ):
                self._inferred_ack_disabled.discard(connection)
            return
        if binding is None:
            return
        if getattr(connection, "client_listen_mode", None) == "manual":
            return
        record = await self.tracker.get(binding.delivery_id)
        if record is None or record.status != DELIVERY_DISPATCHED:
            return
        await self._finish_binding(
            connection,
            status=DELIVERY_DELIVERED_INFERRED,
            reason="listen_resumed_after_tts_stop",
            expected_delivery_id=binding.delivery_id,
        )

    async def mark_connection_failed(self, connection: Any, reason: str) -> None:
        if reason == "client_aborted":
            await self._disable_inferred_ack_if_bound(connection)
        await self._finish_binding(
            connection,
            status=DELIVERY_FAILED,
            reason=reason,
        )

    async def close(self) -> None:
        tasks = list(self._watchdogs.values())
        self._watchdogs.clear()
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _wait_for_tts(self, connection: Any) -> None:
        tts = getattr(connection, "tts", None)
        if tts is not None and getattr(tts, "conn", None) is connection:
            return
        ready_event = getattr(connection, "tts_ready_event", None)
        if ready_event is None:
            if tts is None:
                raise RuntimeError("TTS is not ready")
            return
        await asyncio.wait_for(ready_event.wait(), timeout=self._tts_ready_timeout)
        if getattr(connection, "tts", None) is None:
            raise RuntimeError("TTS is not ready")

    @staticmethod
    def _connection_is_open(connection: Any) -> bool:
        stop_event = getattr(connection, "stop_event", None)
        if stop_event is not None and stop_event.is_set():
            return False
        websocket = getattr(connection, "websocket", None)
        if websocket is None:
            return False
        if getattr(websocket, "closed", False):
            return False
        state = getattr(websocket, "state", None)
        if state is not None and getattr(state, "name", "") == "CLOSED":
            return False
        return True

    @staticmethod
    def _connection_is_busy(connection: Any) -> bool:
        return bool(
            getattr(connection, "client_is_speaking", False)
            or getattr(connection, "client_have_voice", False)
            or getattr(connection, "client_abort", False)
            or getattr(connection, "calling", False)
            or getattr(connection, "incoming_call", None) is not None
            or getattr(connection, "need_bind", False)
        )

    async def _get_binding(self, connection: Any) -> DeliveryBinding | None:
        async with self._lock:
            return self._bindings.get(id(connection))

    async def _disable_inferred_ack_if_bound(self, connection: Any) -> None:
        if getattr(connection, "client_listen_mode", None) == "manual":
            return
        if await self._get_binding(connection) is not None:
            self._inferred_ack_disabled.add(connection)

    async def _finish_binding(
        self,
        connection: Any,
        *,
        status: str,
        reason: str | None,
        expected_delivery_id: str | None = None,
    ) -> None:
        async with self._lock:
            binding = self._bindings.get(id(connection))
            if (
                binding is not None
                and expected_delivery_id is not None
                and binding.delivery_id != expected_delivery_id
            ):
                binding = None
            elif binding is not None:
                self._bindings.pop(id(connection), None)
        if binding is None:
            released = await self.registry.release_connection(
                connection,
                expected_delivery_id,
            )
            if released is not None:
                _, delivery_id = released
                await self.tracker.transition(
                    delivery_id,
                    status,
                    reason=reason,
                )
            return

        watchdog = self._watchdogs.pop(binding.delivery_id, None)
        current_task = asyncio.current_task()
        if watchdog is not None and watchdog is not current_task:
            watchdog.cancel()

        await self.tracker.transition(
            binding.delivery_id,
            status,
            reason=reason,
        )
        await self.registry.release(
            binding.device_id,
            connection,
            binding.delivery_id,
        )

    def _schedule_dispatch_watchdog(
        self,
        connection: Any,
        request: DeliveryRequest,
    ) -> None:
        async def watchdog():
            try:
                remaining_ttl = max(
                    0.0,
                    (request.expires_at - self._clock()).total_seconds(),
                )
                await asyncio.sleep(min(self._dispatch_timeout, remaining_ttl))
                record = await self.tracker.get(request.delivery_id)
                if record is None:
                    await self._finish_binding(
                        connection,
                        status=DELIVERY_FAILED,
                        reason="delivery_record_missing",
                        expected_delivery_id=request.delivery_id,
                    )
                    return
                if record.status == DELIVERY_ACCEPTED:
                    expired = request.expires_at <= self._clock()
                    self._inferred_ack_disabled.add(connection)
                    await self._finish_binding(
                        connection,
                        status=(
                            DELIVERY_EXPIRED
                            if expired
                            else DELIVERY_FAILED
                        ),
                        reason=(
                            "expired_before_dispatch"
                            if expired
                            else "tts_dispatch_timeout"
                        ),
                        expected_delivery_id=request.delivery_id,
                    )
            finally:
                current_task = asyncio.current_task()
                if self._watchdogs.get(request.delivery_id) is current_task:
                    self._watchdogs.pop(request.delivery_id, None)

        self._replace_watchdog(request.delivery_id, watchdog())

    def _schedule_ack_watchdog(
        self,
        connection: Any,
        binding: DeliveryBinding,
        expires_at: datetime,
    ) -> None:
        async def watchdog():
            try:
                remaining_ttl = max(
                    0.0,
                    (expires_at - self._clock()).total_seconds(),
                )
                await asyncio.sleep(min(self._ack_timeout, remaining_ttl))
                record = await self.tracker.get(binding.delivery_id)
                if record is None or record.status != DELIVERY_DISPATCHED:
                    return
                self._inferred_ack_disabled.add(connection)
                await self.tracker.transition(
                    binding.delivery_id,
                    DELIVERY_DISPATCHED,
                    reason="listen_ack_timeout",
                )
                async with self._lock:
                    current = self._bindings.get(id(connection))
                    if current != binding:
                        return
                    self._bindings.pop(id(connection), None)
                await self.registry.release(
                    binding.device_id,
                    connection,
                    binding.delivery_id,
                )
            finally:
                current_task = asyncio.current_task()
                if self._watchdogs.get(binding.delivery_id) is current_task:
                    self._watchdogs.pop(binding.delivery_id, None)

        self._replace_watchdog(binding.delivery_id, watchdog())

    def _replace_watchdog(
        self,
        delivery_id: str,
        coroutine,
    ) -> None:
        existing = self._watchdogs.pop(delivery_id, None)
        if existing is not None:
            existing.cancel()
        self._watchdogs[delivery_id] = asyncio.create_task(coroutine)
