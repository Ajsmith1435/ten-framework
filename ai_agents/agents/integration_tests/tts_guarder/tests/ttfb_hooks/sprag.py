"""Sprag conversation.item.create text and nonempty response audio deltas."""

import json

from .base import ConnectionObserver


class SpragObserver(ConnectionObserver):
    def text_context(self, raw, request_id):
        # session.update and response.create are control frames, never text.
        message = json.loads(raw)
        if message.get("type") != "conversation.item.create":
            return None
        content = message.get("item", {}).get("content", [])
        if any(part.get("text", "").strip() for part in content):
            # One response is in flight per session.
            return request_id
        return None

    def audio_context(self, raw):
        message = json.loads(raw)
        if message.get("type") == "response.output_audio.delta" and message.get(
            "delta"
        ):
            return self.active_context
        return None
