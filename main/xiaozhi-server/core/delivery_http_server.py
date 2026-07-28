from __future__ import annotations

import asyncio
import hmac
import ipaddress
import os
from typing import Any

from aiohttp import web

from core.delivery import (
    DELIVERY_ACCEPTED,
    DELIVERY_BUSY,
    DELIVERY_DELIVERED_INFERRED,
    DELIVERY_DISPATCHED,
    DELIVERY_EXPIRED,
    DELIVERY_FAILED,
    DELIVERY_OFFLINE,
    DeliveryService,
    DeliveryValidationError,
    is_valid_delivery_id,
    parse_delivery_request,
)


DELIVERY_API_KEY_ENV = "JARVIS_DELIVERY_API_KEY"
DELIVERY_HOST_ENV = "JARVIS_DELIVERY_HOST"
DELIVERY_PORT_ENV = "JARVIS_DELIVERY_PORT"
DEFAULT_DELIVERY_HOST = "127.0.0.1"
DEFAULT_DELIVERY_PORT = 8004
MIN_API_KEY_CHARS = 32

_HTTP_STATUS_BY_DELIVERY_STATUS = {
    DELIVERY_ACCEPTED: 202,
    DELIVERY_BUSY: 409,
    DELIVERY_OFFLINE: 404,
    DELIVERY_EXPIRED: 410,
    DELIVERY_FAILED: 503,
    DELIVERY_DISPATCHED: 200,
    DELIVERY_DELIVERED_INFERRED: 200,
}


def validate_private_bind_host(host: str) -> str:
    try:
        address = ipaddress.ip_address(host)
    except ValueError as exc:
        raise ValueError("delivery host must be an IP address") from exc
    if address.is_unspecified or address.is_multicast or address.is_global:
        raise ValueError("delivery host must be loopback or private")
    if not (address.is_loopback or address.is_private):
        raise ValueError("delivery host must be loopback or private")
    return host


def parse_delivery_port(value: str | int) -> int:
    try:
        port = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("delivery port must be an integer") from exc
    if port < 1 or port > 65535:
        raise ValueError("delivery port is out of range")
    return port


class DeliveryHttpServer:
    def __init__(
        self,
        service: DeliveryService,
        *,
        api_key: str,
        host: str = DEFAULT_DELIVERY_HOST,
        port: int = DEFAULT_DELIVERY_PORT,
        logger: Any = None,
    ):
        if (
            not isinstance(api_key, str)
            or not api_key.isascii()
            or len(api_key) < MIN_API_KEY_CHARS
        ):
            raise ValueError("delivery API key must contain at least 32 characters")
        self.service = service
        self.api_key = api_key
        self.host = validate_private_bind_host(host)
        self.port = parse_delivery_port(port)
        self.logger = logger
        self._runner: web.AppRunner | None = None

    @classmethod
    def from_environment(
        cls,
        service: DeliveryService,
        *,
        logger: Any = None,
    ) -> "DeliveryHttpServer | None":
        api_key = os.getenv(DELIVERY_API_KEY_ENV)
        if not api_key:
            return None
        return cls(
            service,
            api_key=api_key,
            host=os.getenv(DELIVERY_HOST_ENV, DEFAULT_DELIVERY_HOST),
            port=parse_delivery_port(
                os.getenv(DELIVERY_PORT_ENV, str(DEFAULT_DELIVERY_PORT))
            ),
            logger=logger,
        )

    def create_app(self) -> web.Application:
        app = web.Application(
            middlewares=[self._auth_middleware],
            client_max_size=8192,
        )
        app.add_routes(
            [
                web.post("/internal/v1/delivery/tts", self.handle_post),
                web.get(
                    "/internal/v1/delivery/tts/{delivery_id}",
                    self.handle_get,
                ),
            ]
        )
        return app

    async def start(self) -> None:
        self._runner = web.AppRunner(self.create_app())
        await self._runner.setup()
        site = web.TCPSite(self._runner, self.host, self.port)
        await site.start()
        if self.logger is not None:
            self.logger.bind(tag=__name__).info(
                f"Jarvis delivery API listening on {self.host}:{self.port}"
            )
        try:
            await asyncio.Future()
        finally:
            await self.close()

    async def close(self) -> None:
        runner = self._runner
        self._runner = None
        if runner is not None:
            await runner.cleanup()

    @web.middleware
    async def _auth_middleware(self, request: web.Request, handler):
        authorization = request.headers.get("Authorization", "")
        expected = f"Bearer {self.api_key}"
        if not authorization.isascii() or not hmac.compare_digest(
            authorization,
            expected,
        ):
            return web.json_response(
                {"status": DELIVERY_FAILED, "reason": "unauthorized"},
                status=401,
            )
        return await handler(request)

    async def handle_post(self, request: web.Request) -> web.Response:
        if request.content_type != "application/json":
            return web.json_response(
                {"status": DELIVERY_FAILED, "reason": "invalid_content_type"},
                status=415,
            )
        try:
            payload = await request.json()
        except web.HTTPRequestEntityTooLarge:
            raise
        except Exception:
            return web.json_response(
                {"status": DELIVERY_FAILED, "reason": "invalid_json"},
                status=400,
            )
        try:
            delivery_request = parse_delivery_request(payload)
        except DeliveryValidationError as exc:
            return web.json_response(
                {"status": DELIVERY_FAILED, "reason": str(exc)},
                status=400,
            )

        record = await self.service.deliver(delivery_request)
        response_body = record.public_dict()
        response_status = record.status
        if response_status in {
            DELIVERY_DISPATCHED,
            DELIVERY_DELIVERED_INFERRED,
        }:
            response_status = DELIVERY_ACCEPTED
            response_body["status"] = DELIVERY_ACCEPTED
            response_body.pop("reason", None)

        status = _HTTP_STATUS_BY_DELIVERY_STATUS.get(response_status, 503)
        if record.reason == "delivery_id_conflict":
            status = 409
        return web.json_response(
            response_body,
            status=status,
        )

    async def handle_get(self, request: web.Request) -> web.Response:
        delivery_id = request.match_info["delivery_id"]
        if not is_valid_delivery_id(delivery_id):
            return web.json_response(
                {"status": DELIVERY_FAILED, "reason": "invalid_delivery_id"},
                status=400,
            )
        record = await self.service.get_status(delivery_id)
        if record is None:
            return web.json_response(
                {
                    "deliveryId": delivery_id,
                    "status": DELIVERY_FAILED,
                    "reason": "not_found",
                },
                status=404,
            )
        return web.json_response(record.public_dict())
