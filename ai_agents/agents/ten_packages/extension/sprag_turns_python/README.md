# Sprag Turns extension

End-of-turn detection with [Sprag Turns](https://sprag.ai/models/sprag-turns).
The model listens to the caller's audio and knows what the agent last said, so
it can tell a pause from the end of a turn.

It uses the same messages as `ten_turn_detection`, so it can take that node's
place in a graph. It also needs the caller's audio.

## How it works

1. `pcm_frame` audio is streamed to Sprag (`wss://api.sprag.ai/v1/turns`).
2. `text_data` transcripts are held while the caller's turn is open. The first
   words of a turn send `flush`, which interrupts the agent. The text so far is
   sent on as non-final `text_data`.
3. When the model ends the turn, the whole turn is sent as one final
   `text_data`. If its last words are not confirmed yet, `asr_finalize` is sent
   and the turn waits for them, up to `transcript_timeout_ms`.

If Sprag is unreachable or rejects the session, each final transcript is sent
on as its own turn, so the agent keeps answering. Dropped or refused-for-now
sessions (429, 503, no capacity) reconnect in the background, honouring
`Retry-After`. A bad key, no credit or a refused setting is not retried.

## Messages

| Direction | Name | Purpose |
| --- | --- | --- |
| in | `pcm_frame` | Caller audio: 16 kHz, mono, 16-bit PCM |
| in | `text_data` | Transcripts: `text`, `is_final`, `metadata` |
| in | `agent_text` | Optional: `text` the agent last said, as context |
| out | `text_data` | The turn so far, then the finished turn |
| out | `flush` (cmd) | The caller started speaking |
| out | `asr_finalize` | Connect to the ASR to get its last words sooner |

Audio in any other format is not resampled; it turns the model off, with an
error in the log.

## Configuration

Set `SPRAG_API_KEY` ([API keys](https://sprag.ai/app/api-keys)).

| Property | Default | Description |
| --- | --- | --- |
| `params.api_key` | `${env:SPRAG_API_KEY}` | Sprag API key |
| `params.url` | Sprag's endpoint | Turns WebSocket URL |
| `params.model` | `sprag-turns` | Turn model |
| `params.eot_threshold` | `0.65` | Probability that ends the turn, 0 to 1 |
| `params.min_silence_ms` | `200` | Silence needed before the model can end it |
| `params.eot_timeout_ms` | `3000` | Silence that ends the turn regardless |
| `transcript_timeout_ms` | `800` | Wait for the last words of an ended turn |
| `fallback_timeout_ms` | `1500` | Wait when a transcript has no model turn |

Raise `eot_threshold` or `eot_timeout_ms` for callers who pause a lot.

## Graph

`examples/voice-assistant-with-turn-detection` has a complete graph,
`voice_assistant_sprag_turns`. The node must be named `turn_detection`, because
`main_control` sends to that name. The parts specific to this extension:

```json
{
  "nodes": [
    {
      "type": "extension",
      "name": "turn_detection",
      "addon": "sprag_turns_python",
      "extension_group": "default",
      "property": {"params": {"api_key": "${env:SPRAG_API_KEY|}"}}
    }
  ],
  "connections": [
    {
      "extension": "agora_rtc",
      "audio_frame": [
        {
          "name": "pcm_frame",
          "dest": [
            {"extension": "streamid_adapter"},
            {"extension": "turn_detection"}
          ]
        }
      ]
    },
    {
      "extension": "turn_detection",
      "cmd": [{"name": "flush", "dest": [{"extension": "main_control"}]}],
      "data": [
        {"name": "text_data", "dest": [{"extension": "main_control"}]},
        {"name": "asr_finalize", "dest": [{"extension": "stt"}]}
      ]
    }
  ]
}
```

## Testing

The tests run against a local WebSocket server and need no key. From
`ai_agents/`:

```bash
task test-extension EXTENSION=agents/ten_packages/extension/sprag_turns_python
```
