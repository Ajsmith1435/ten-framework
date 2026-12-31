# Sprag Turns extension design

`sprag_turns_python` ends the caller's turn from their audio, using Sprag's
turn model over `wss://api.sprag.ai/v1/turns`. It takes the place of
`ten_turn_detection` in a graph and keeps that node's message contract.

## Contract

| Direction | Message | Same as `ten_turn_detection` |
| --- | --- | --- |
| in | `text_data` from `main_control`, for every ASR result | yes |
| in | `flush` from `main_control`, acknowledged only | yes |
| in | `pcm_frame`, 16 kHz mono PCM16 | new, required |
| in | `agent_text`, what the agent last said | new, optional |
| out | `flush` on the first words of a turn (barge-in) | yes |
| out | `text_data`, non-final while the turn is open, final when it ends | yes |
| out | `asr_finalize`, when a turn ends with unconfirmed words | new, optional |

The audio is split at `agora_rtc`, the source, and not after
`streamid_adapter`.

## Parts

- `turns_client.py` owns the socket: connect, settings, audio, reconnect.
- `turn_gate.py` is pure logic: transcripts and turn events in, actions out.
- `extension.py` runs both through one queue, so inputs are handled in order.

## Decisions

**Two streams have to agree.** The model hears the end of a turn before the ASR
has confirmed the last words. A turn whose words are all confirmed is sent at
once. Otherwise the extension asks the ASR to finalize and waits up to
`transcript_timeout_ms` (800 ms), then sends what it has. A late final for text
that was already sent is not sent again.

**Barge-in follows words, not sound.** `turn.started` alone does not interrupt
the agent, because it can be a cough. The first final, or two interim
characters, does. This is the rule `ten_turn_detection` uses.

**It fails open.** Without a session, each final transcript is its own turn. A
Sprag outage costs turn quality, not the call.

**What is retried.** 429, 5xx, `model_at_capacity`, `model_not_running`, close
1011 and 1013, and network errors are retried without limit, with backoff from
0.5 s to 30 s, or `Retry-After` when it is longer. 400, 401, 402, 403, 404, 422
and refused settings end the client for the rest of the call.

**Audio is bounded.** At most the latest 8 seconds wait for a socket.

## Not included

- `turn.eager_end`, for starting the LLM early. `main_control` has no way to
  drop a speculative reply.
- Resampling. Other audio formats turn the model off, with an error in the log.

## Known limit

While the socket is healthy, the end of a turn relies on the server, which ends
it after `eot_timeout_ms` of silence at the latest. The extension has no timer
of its own for a server that stays connected but stops sending events.
