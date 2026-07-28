import unittest

from core.utils.util import summarize_headers_for_log


class HeaderLogSanitizationTests(unittest.TestCase):
    def test_credentials_and_private_identifiers_are_not_logged_verbatim(self):
        headers = {
            "Authorization": "Bearer private-access-token",
            "Cookie": "session=private-cookie",
            "X-Api-Key": "private-api-key",
            "X-Custom-Token": "private-custom-token",
            "Device-Id": "AA:BB:CC:DD:EE:FF",
            "Client-Id": "private-client-id",
            "X-Session-Id": "private-session-id",
            "X-Room-Id": "private-room-id",
            "X-Real-Ip": "192.0.2.10",
            "User-Agent": "StackChan/1.0",
            "Upgrade": "websocket",
            "Connection": "Upgrade",
            "Sec-WebSocket-Version": "13",
            "Sec-WebSocket-Extensions": "permessage-deflate",
            "X-Unrecognized": "must-not-be-logged",
        }
        original_headers = dict(headers)

        summary = summarize_headers_for_log(headers)
        rendered_summary = repr(summary)

        for private_value in (
            "private-access-token",
            "private-cookie",
            "private-api-key",
            "private-custom-token",
            "AA:BB:CC:DD:EE:FF",
            "private-client-id",
            "private-session-id",
            "private-room-id",
            "192.0.2.10",
            "must-not-be-logged",
        ):
            self.assertNotIn(private_value, rendered_summary)

        self.assertEqual(summary["authorization"], "<redacted>")
        self.assertEqual(summary["cookie"], "<redacted>")
        self.assertEqual(summary["x-api-key"], "<redacted>")
        self.assertEqual(summary["x-custom-token"], "<redacted>")
        self.assertEqual(summary["device-id"], "<redacted-id>")
        self.assertEqual(summary["client-id"], "<redacted-id>")
        self.assertEqual(summary["x-session-id"], "<redacted-id>")
        self.assertEqual(summary["x-room-id"], "<redacted-id>")
        self.assertEqual(summary["x-real-ip"], "<redacted>")
        self.assertNotIn("x-unrecognized", summary)
        self.assertEqual(headers, original_headers)

    def test_protocol_and_user_agent_fields_remain_diagnostic(self):
        summary = summarize_headers_for_log(
            {
                "User-Agent": "StackChan/1.0",
                "Upgrade": "websocket",
                "Connection": "Upgrade",
                "Sec-WebSocket-Version": "13",
                "Sec-WebSocket-Extensions": "permessage-deflate",
                "Sec-WebSocket-Key": "private-handshake-key",
                "Sec-WebSocket-Protocol": "private-subprotocol-token",
            }
        )

        self.assertEqual(summary["user-agent"], "StackChan/1.0")
        self.assertEqual(summary["upgrade"], "websocket")
        self.assertEqual(summary["connection"], "Upgrade")
        self.assertEqual(summary["sec-websocket-version"], "13")
        self.assertEqual(
            summary["sec-websocket-extensions"],
            "permessage-deflate",
        )
        self.assertEqual(summary["sec-websocket-key"], "<redacted>")
        self.assertEqual(summary["sec-websocket-protocol"], "<redacted>")

    def test_mac_addresses_are_scrubbed_even_from_loggable_values(self):
        summary = summarize_headers_for_log(
            {"User-Agent": "StackChan/1.0 AA-BB-CC-DD-EE-FF"}
        )

        self.assertEqual(
            summary["user-agent"],
            "StackChan/1.0 <redacted-id>",
        )

    def test_ip_addresses_are_scrubbed_even_from_loggable_values(self):
        summary = summarize_headers_for_log(
            {
                "User-Agent": (
                    "StackChan/1.0 via 192.0.2.10 and [2001:db8::1]"
                )
            }
        )

        self.assertEqual(
            summary["user-agent"],
            (
                "StackChan/1.0 via <redacted-ip> and "
                "<redacted-ip>"
            ),
        )


if __name__ == "__main__":
    unittest.main()
