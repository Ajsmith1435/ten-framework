# Sprag SPEV decision extension

Typed decisions about a conversation with [Sprag SPEV](https://sprag.ai/models/spev).
Ask yes/no, multiple-choice or score questions about text, the caller's audio,
or both, and get probabilities back. It does not generate chat responses.

The commands and results follow the same pattern as `typesafe_jev_python`.

## `decision_evaluate`

```json
{
  "request_id": "turn-1",
  "state": "The agent asked: small or large?",
  "audio_last_ms": 5000,
  "questions": {
    "answered": {
      "type": "predicate",
      "instructions": "Did the caller choose a size?"
    },
    "size": {
      "type": "choice",
      "instructions": "Which size did the caller choose?",
      "choices": [
        {"value": "small"},
        {"value": "large", "description": "Also \"the big one\"."}
      ]
    }
  }
}
```

| Field | Description |
| --- | --- |
| `request_id` | Required, unique among requests in flight |
| `state` | Required: text, or an object or array sent as JSON |
| `questions` | Required, keyed by name. Each needs `type` and `instructions`; its other fields go to Sprag unchanged. See the [Decisions API](https://sprag.ai/docs/decisions/api) |
| `audio_last_ms` | Optional: also judge this much of the caller's latest audio |
| `input_audio` | Optional: judge this clip instead, `{"data": "<base64>", "format": "wav"}` |

Ask several questions about the same evidence in one command. A successful
result:

```json
{
  "request_id": "turn-1",
  "model": "spev",
  "answers": {
    "answered": {"type": "predicate", "probability": 0.97},
    "size": {"type": "choice", "choice": "large", "confidence": 0.94}
  },
  "usage": {},
  "latency_ms": 180
}
```

`answers` holds each answer as Sprag returned it (shortened here).

An error result has `request_id` and one `error_code`: `invalid_request`,
`duplicate_request_id`, `not_configured`, `no_audio`, `authentication_failed`,
`rate_limited`, `timeout`, `cancelled`, `provider_error`, `unknown_command` or
`internal_error`. Requests are not retried. Results and logs never include the
API key, and the extension does not log `state` or audio.

## `abort`

`{"request_id": "turn-1"}` cancels a request in flight. The result has a
`cancelled` boolean, and the cancelled request returns `cancelled` as its error.

## Caller audio

To use `audio_last_ms`, connect the caller's audio (mono 16-bit PCM). Only the
latest `audio_buffer_ms` is kept, in memory.

```json
{
  "nodes": [
    {
      "type": "extension",
      "name": "spev",
      "addon": "sprag_spev_python",
      "extension_group": "default",
      "property": {"params": {"api_key": "${env:SPRAG_API_KEY|}"}}
    }
  ],
  "connections": [
    {
      "extension": "streamid_adapter",
      "audio_frame": [
        {
          "name": "pcm_frame",
          "dest": [{"extension": "stt"}, {"extension": "spev"}]
        }
      ]
    }
  ]
}
```

## Configuration

Set `SPRAG_API_KEY` ([API keys](https://sprag.ai/app/api-keys)).

| Property | Default | Description |
| --- | --- | --- |
| `params.api_key` | `${env:SPRAG_API_KEY}` | Sprag API key |
| `params.base_url` | `https://api.sprag.ai/v1` | API base URL |
| `params.model` | `spev` | Decision model |
| `params.timeout_ms` | `2500` | Deadline for a whole request |
| `audio_buffer_ms` | `30000` | Caller audio to keep, up to 60000; `0` keeps none |

## Testing

The tests use a mock transport and need no key. From `ai_agents/`:

```bash
task test-extension EXTENSION=agents/ten_packages/extension/sprag_spev_python
```
