# Sprag Chorus TTS extension

Text to speech with [Sprag Chorus](https://sprag.ai/models/chorus), streamed
over Sprag's speech WebSocket (`wss://api.sprag.ai/v1/audio/speech`).

Each TEN text chunk is spoken as one Sprag response, in order, on a session
that is opened when the extension starts. Audio is forwarded as it arrives.

## Configuration

Set `SPRAG_API_KEY` ([API keys](https://sprag.ai/app/api-keys)).

| Property | Default | Description |
| --- | --- | --- |
| `params.api_key` | `${env:SPRAG_API_KEY}` | Sprag API key |
| `params.model` | `chorus` | Speech model |
| `params.voice` | `wade` | A [voice preset](https://sprag.ai/docs/tts/voices/presets) |
| `params.sample_rate` | `24000` | Output rate; Chorus is used at 24 kHz only |
| `params.url` | Sprag's endpoint | Speech WebSocket URL; a top-level `url` wins |
| `params.connect_timeout_sec` | `10` | Time to open and configure a session |
| `params.receive_timeout_sec` | `10` | Longest wait between server events |
| `dump`, `dump_path` | `false`, `/tmp` | Write each request's PCM to a file |

Any other key in `params` is sent as a Sprag session field.

```json
{
  "type": "extension",
  "name": "tts",
  "addon": "sprag_tts_python",
  "extension_group": "tts",
  "property": {
    "params": {
      "api_key": "${env:SPRAG_API_KEY}",
      "voice": "wade"
    }
  }
}
```

The `voice_assistant_sprag_tts` graph in `examples/voice-assistant` uses it.

## Behavior

- **Output**: 24 kHz mono signed 16-bit PCM. Word timestamps are not provided.
- **Flush**: a started response is not relied on to stop, so `tts_flush` closes
  the session and opens a new one. No audio follows `tts_flush_end`.
- **Dropped connection**: a text the server never started is sent again once.
  A partly spoken text is not repeated; its request ends with reason `ERROR`.
- **Errors**: a rejected API key, unknown model or refused session setting (such
  as an unknown voice) is fatal. Other failures are non-fatal, and the next text
  opens a new session. Connecting is tried three times.

## Testing

The extension's own tests run against a local WebSocket server and need no key.
From `ai_agents/`:

```bash
task test-extension EXTENSION=agents/ten_packages/extension/sprag_tts_python
```

The guarder calls Sprag and needs `SPRAG_API_KEY` in `ai_agents/.env`. Both
audio-setting configs use 24 kHz, so its sample rate comparison is turned off:

```bash
ENABLE_SAMPLE_RATE=False task tts-guarder-test EXTENSION=sprag_tts_python
```
