# Sprag Chorus TTS extension design

`sprag_tts_python` speaks TEN text with Sprag Chorus over
`wss://api.sprag.ai/v1/audio/speech`. It extends `AsyncTTS2BaseExtension`.

## Why the WebSocket

An agent's reply arrives sentence by sentence. The socket is opened and
configured at startup, so a sentence costs one message and not a new HTTPS
request. Model and voice are fixed per session, which matches a TEN node.

## Flow

1. `on_start` opens a session: `session.update` with the voice, `audio/pcm` and
   the sample rate, then wait for `session.updated`.
2. Each text chunk is `conversation.item.create` plus `response.create`. Its
   audio deltas are forwarded as they arrive, until `response.done`.
3. Chunks of one request are spoken in order, in one `tts_audio_start` /
   `tts_audio_end` pair.

## Decisions

**Flush closes the session.** Sprag has `response.cancel`, but audio already on
the wire still arrives after it. Closing the socket means no late audio can
reach the next request. A new session opens at once, while the LLM is still
working on its reply.

**Text is resent only if the server never started it.** That is the case when an
idle session died unnoticed. A partly spoken text is not repeated; its request
ends with reason `ERROR`.

**A refusal is final.** 400, 401, 402, 403, 404, 422 and refused settings are
fatal. Nothing dials again afterwards: not the next request, a flush or the
idle reconnect.

**Everything else is retried, within limits.** Connecting is tried three times,
with backoff or `Retry-After` up to 2 s, because a caller is waiting. If that
fails, the request fails as non-fatal and the next one starts fresh.

**Counting.** Audio duration is computed from the bytes sent to TEN, summed
before dividing. The event interval runs from `tts_audio_start` to
`tts_audio_end` on a monotonic clock.

## Outside the extension

The guarder has a TTFB hook (`ttfb_hooks/sprag.py`), which times the first text
sent to the first nonempty audio delta on the wire.

## Not included

Word timestamps. Sprag can return them once a response is finished; adding them
also needs a subtitle alignment hook in the guarder.
