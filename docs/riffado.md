# Riffado and Plaud integration

Riffado syncs recordings from Plaud and can send their audio to a custom
transcription provider. This service is that provider; it does not talk to
Plaud directly, require Plaud credentials, or generate summaries itself.

## Provider settings

Create a custom OpenAI-compatible audio transcription provider in Riffado:

| Field | Example |
| --- | --- |
| Name | `deskscribe` |
| Base URL | `http://deskscribe.transcription.svc.cluster.local/v1` |
| API key | Your deployment's `deskscribe-api` Secret, field `api_key` |
| Transcription model | `vibevoice-asr` or `nemotron-3.5-transcribe` |

The example URL works when Riffado is in the same cluster. A Riffado deployment
outside Kubernetes needs a reachable, protected endpoint instead of that
ClusterIP DNS name. Set this provider as the default transcription provider.

To retain Plaud's output too, use Riffado's **keep both** transcript mode and
prefer the Riffado transcript. Enhancement/summarization can use a separate LLM
provider; deskscribe supplies transcription and speaker labels, not summaries.

## Why the exact model name matters

The tested Riffado v0.6.4 custom-provider path requests `verbose_json` and saves
its `text` field. Segment metadata alone would not preserve speaker labels in
that saved text. The adapter embeds both labels and timestamps directly:

```text
[00:00:03] Speaker 1
Let's begin.

[00:00:06] Speaker 2
I have the notes ready.
```

That Riffado version also treats model names containing `diarize` as an
OpenAI-specific diarization path, with its own chunking behavior. Neither
deskscribe model ID contains `diarize`, so this service owns long-file chunking
and speaker matching. Recheck this behavior when upgrading Riffado.

To compare models, change the provider's model ID and re-transcribe the same
recordings. Only one model runs at a time, and switching needs no redeploy.

## Long recordings and interruptions

Send the complete recording to the provider. Its internal chunking is independent
of Plaud's recording length. Speaker labels remain anonymous and are scoped to
one recording; they do not identify a person across different recordings.

Configure Riffado's `WHISPER_REQUEST_TIMEOUT_MS` to allow sufficiently long
requests. The reference integration used `21600000` (six hours). Set any reverse
proxy timeout consistently. Do not expect browser disconnects, scale-downs, or
node outages to resume automatically: this is a synchronous provider, not a
durable transcription queue.

## Observed v0.6.4 upload limitation

The tested deployment advertised a 500 MiB manual-upload limit, but its Next.js
middleware cut request bodies off at 10 MiB. That is separate from the provider's
1 GiB limit. Plaud sync downloads audio server-side and bypasses the manual-upload
route. A compressed two-hour Opus fixture exercised the normal Riffado provider
path and saved the returned speaker-aware transcript successfully.

## API scope

The API implements the subset needed for this integration:

- `GET /health`: unauthenticated liveness and a busy flag.
- `GET /v1/models`: authenticated list of the image's installed models.
- `POST /v1/audio/transcriptions`: authenticated multipart upload; required `file`
  and `model`, optional `response_format` (`json`, `verbose_json`, or `text`).

The optional `language` field is echoed into response metadata; it does not
force a recognition language. Absent a hint, the current adapter reports `en`;
that value is not a reliable automatic language-detection result. Recognition
itself uses each model's own multilingual behavior. This is not a complete
implementation of every OpenAI audio endpoint or option.
