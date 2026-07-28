# Jarvis Delivery Router M0: Xiaozhi server adapter

This adapter lets Jarvis enqueue a short TTS message on an already connected
Xiaozhi/StackChan connection. It reuses the existing Xiaozhi TTS queues and
does not invoke the configured LLM.

## Security defaults

The internal API is disabled unless `JARVIS_DELIVERY_API_KEY` is set. Generate
a dedicated key instead of reusing any LLM, Home Assistant, or Xiaozhi secret:

```bash
export JARVIS_DELIVERY_API_KEY="$(openssl rand -hex 32)"
```

The listener defaults to `127.0.0.1:8004`:

```bash
export JARVIS_DELIVERY_HOST=127.0.0.1
export JARVIS_DELIVERY_PORT=8004
```

For a local container bridge, `JARVIS_DELIVERY_HOST` may be set to the host's
specific private bridge address. The server rejects wildcard, multicast, and
public bind addresses, including `0.0.0.0`, `::`, and public IPs.

Restart `app.py` after changing these variables. Never put the key in a tracked
configuration file.

## Enqueue TTS

```http
POST /internal/v1/delivery/tts
Authorization: Bearer <dedicated-delivery-key>
Content-Type: application/json
```

```json
{
  "deliveryId": "task-123",
  "targetDeviceId": "opaque-device-id",
  "text": "任务已经完成",
  "expiresAt": "2026-07-28T12:00:00Z",
  "priority": "normal"
}
```

Rules:

- Only the five documented fields are accepted.
- `deliveryId` and `targetDeviceId` are limited to 128 safe identifier
  characters.
- `text` is limited to 500 Unicode characters and 2000 UTF-8 bytes.
- `expiresAt` must be timezone-aware and no more than 10 minutes in the future.
- `priority` is `normal` or `high`.
- Repeating an accepted `deliveryId` with the same payload is idempotent.
- Repeating a request that has already progressed still returns `accepted`;
  query the status endpoint for its current delivery state.
- Reusing a `deliveryId` with a different payload is rejected.

POST outcomes:

| HTTP | status | Meaning |
|---:|---|---|
| 202 | `accepted` | The message was added to the connection's TTS queue. |
| 409 | `busy` | The device is speaking, hearing voice, or already has an active delivery. |
| 404 | `offline` | No current connection exists for the target device. |
| 410 | `expired` | The message expired before it could be queued. |
| 503 | `failed` | TTS was unavailable or enqueueing failed. |

Invalid JSON, unsupported fields, invalid identifiers, excessive TTL, and
oversized text are rejected before they reach the TTS queue.

## Delivery status

```http
GET /internal/v1/delivery/tts/{deliveryId}
Authorization: Bearer <dedicated-delivery-key>
```

The status progresses as follows:

```text
accepted -> dispatched -> delivered_inferred
```

- `dispatched` means the server drained its outbound audio queue and wrote the
  Xiaozhi `tts.stop` message to the WebSocket.
- `delivered_inferred` means the same connection subsequently sent
  `listen:start`. Current Xiaozhi firmware sends this after local playback has
  drained in automatic listening mode.
- Manual listening mode releases the delivery after dispatch and keeps the
  status at `dispatched` with reason `manual_mode_no_ack`; it does not infer
  delivery from `listen:start`.
- If automatic mode does not return `listen:start` within the ACK window, the
  status remains `dispatched` with reason `listen_ack_timeout`.
- After an ACK timeout or interrupted playback, inferred ACK is disabled for
  that connection. A `listen:start` received while another delivery is active
  is ignored and does not clear the guard. The next `listen:start` received
  with no active delivery clears the guard but never acknowledges a delivery;
  only a later delivery can use inferred ACK again.
- Disconnect, replacement, abort, or enqueue failure changes a non-terminal
  delivery to `failed`.

Status responses intentionally omit device identifiers and TTS text.

## Jarvis LLM connection identity

When `JarvisLLM` is selected, each OpenAI-compatible request carries a fresh
request-local header map with `X-Device-Id`, `device-id`, and `X-Session-Id`.
`X-Room-Id` is included only when the room came from the server-side
`trusted_device_rooms` map or an explicitly trusted connection attribute.
The shared OpenAI client is never mutated, and other LLM providers do not
receive these headers. Forwarding requires both the selected module name
`JarvisLLM` and the provider's explicit identity-header capability marker;
`forward_connection_identity` cannot opt another provider into identity
forwarding.

## M0 boundaries

- Only currently connected devices can receive a message.
- Status is held in process memory and is reset when Xiaozhi Server restarts.
- `delivered_inferred` is a high-confidence inference, not a firmware ACK with
  a correlation ID.
- No StackChan firmware changes are required for M0.
- A future verified ACK requires a firmware protocol extension carrying
  `deliveryId` after playback completes.

## Tests

From `main/xiaozhi-server`:

```bash
PYTHONPATH=. .venv/bin/python -m unittest discover \
  -s tests -p 'test_delivery*.py' -v
PYTHONPATH=. .venv/bin/python -m unittest -v \
  tests.test_jarvis_llm_headers
```
