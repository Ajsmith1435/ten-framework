# Sprag ASR extension (skeleton)

Speech to text with Sprag Rhythm 2.0. **It does not transcribe yet**: Rhythm 2.0
is not live, so starting the extension reports one fatal error and nothing
connects.

## In place

- Package, addon, manifest and configuration (`params.api_key`, `params.model`,
  `params.language`, `params.url`), with the key kept out of logs.
- `protocol.py`: the messages of the realtime socket that Rhythm uses today
  (`wss://api.sprag.ai/v1/audio/transcriptions`), as a starting point.

## To do when Rhythm 2.0 is live

- Confirm the endpoint, model id and every message in `protocol.py`.
- Confirm who ends a turn. The skeleton turns server turn detection off and
  plans to commit on `asr_finalize`.
- Client, reconnects, results, finalize, audio timeline, metrics and dump, to
  the rules in `docs/ai/L1/L2/asr_plugin_design_review.md`.
- Test suites for connection status, reconnect lifecycle and audio timeline,
  the guarder configs, and a full guarder run.
