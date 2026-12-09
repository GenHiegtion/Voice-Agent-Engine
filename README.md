# VoiceAgent Engine

Realtime voice module that joins STT, LLM and TTS into one bilingual (Vietnamese–English)
voice pipeline, built on [Pipecat](https://github.com/pipecat-ai/pipecat) 1.14. It plugs into
a host application; the conversation logic shipped today is a language lesson.

The module sits between the user's browser and the team's model servers. It:

- streams audio both ways with the browser over WebRTC (echo cancellation, Opus, barge-in): through a [Daily](https://daily.co) room in production (`POST /start`), or peer-to-peer with SmallWebRTC for local development (`POST /api/offer`);
- decides when a user turn starts and ends (push-to-talk by default, VAD optional) and can lock the mic while the bot speaks;
- picks the right STT model for what the session is waiting for, scores pronunciation in parallel, and notices when the user switches to Vietnamese;
- splits the LLM output into `<vi>` / `<en>` segments, speaks each one with the right voice, and sends two-colour subtitles;
- holds a spoken conversation (scenario role-play or free chat) through the team's LLM module, which writes every reply;
- runs a 5-step lesson (PPP: warm-up, presentation, practice, production, wrap-up) as a state machine with Pipecat Flows, where code (not the LLM) decides when a step is passed.

It does **not** contain any model. STT, pronunciation scoring and TTS are served from [Modal](https://modal.com) web endpoints, and the bot's replies come from the LLM module on Railway. Out of scope: the CMS, the error book / SRS, data storage (everything goes through the main backend's API) and authentication (the module only receives a session token signed by the main backend).

## Status

This is a working skeleton:

| Part | State |
| --- | --- |
| Pipeline, turn taking, mic lock, language routing, lesson flow, HTTP signalling | Implemented and unit-tested |
| LLM module | Connected (`VA_LLM_BASE_URL`, `VA_LLM_API_KEY`): conversation sessions send each learner turn to it and speak the streamed answer (`adapters/conversation.py`, `processors/conversation_turns.py`). Tested against the module running locally offline |
| Lesson flow LLM | The PPP lesson flow (`mode: "lesson"`) still expects an OpenAI-compatible endpoint with tool calling (Pipecat Flows), which the LLM module is not |
| STT, pronunciation scoring (speech service), TTS (voice-cloning service) | Real clients in `adapters/model_clients.py`, used when the URL is set; fakes otherwise. STT and TTS wake and answer on the live servers; a full turn needs a learner the deployed LLM module knows |
| Pipeline test tools | `scripts/pipeline_smoke.py` (one turn without a browser) and the `/client` page (push-to-talk, subtitles) |
| Lesson loading, session token check, per-turn logging, checkpoints, quick-action buttons, `set_vi_level`, Examiner | Not started (see [Roadmap](#roadmap)) |

With the fakes, STT returns an empty transcript and TTS plays a beep whose length follows the sentence (330 Hz for Vietnamese, 440 Hz for English). You can connect a client and hear the bot's turns, but the user is not understood yet.

## Requirements

- Python 3.12 (see `.python-version`)
- [uv](https://docs.astral.sh/uv/) 0.12+
- The LLM module and the API key it issued to this voice bot
- Optionally, the team's STT / pronunciation / TTS endpoints on Modal

## Quick start

```bash
uv sync                      # create .venv and install locked dependencies
cp .env.example .env         # then set the VA_LLM_* values
uv run voiceagent-engine     # serves on http://0.0.0.0:7860
curl localhost:7860/health   # {"status":"ok","active_sessions":0,"max_sessions":4}
```

The server refuses to start if the configuration is incomplete or inconsistent (no LLM URL or key, a Modal URL set for a service whose real client does not exist yet, half a Modal token), so it fails at startup instead of inside every session.

## Configuration

All settings are environment variables with the `VA_` prefix, read from the process environment or `.env` (see `config/settings.py`; `.env.example` lists the common ones). An empty value (`VA_STT_MODAL_KEY=`) counts as not set.

| Variable | Default | Meaning |
| --- | --- | --- |
| `VA_HOST` / `VA_PORT` | `0.0.0.0` / `7860` | HTTP server address. In the Docker image, the host's `PORT` (set by Railway) takes precedence over `VA_PORT` |
| `VA_LOG_LEVEL` | `INFO` | Log level of this package (Pipecat logs through loguru separately) |
| `VA_MAX_SESSIONS` | `4` | Concurrent sessions per process; new sessions get `503` when full |
| `VA_CORS_ORIGINS` | `*` | Browser origins allowed to call `/start` and `/api/offer`, comma-separated. Set it to the web app's origin in production |
| `VA_DAILY_API_KEY` | — | Daily API key; `POST /start` creates a room per session with it. Without it `/start` answers `503` |
| `VA_DAILY_ROOM_EXP_HOURS` | `1.0` | Lifetime of each room and its token |
| `VA_DAILY_ROOM_GEO` | — | Region of the rooms, e.g. `ap-southeast-1` for users in Vietnam (Daily picks if unset) |
| `VA_CLIENT_JOIN_TIMEOUT_S` | `60.0` | End a session whose browser has not joined after this long, freeing its slot |
| `VA_LLM_BASE_URL` | — (required) | Root URL of the LLM module (the public `*.up.railway.app` domain, no `/v1`) |
| `VA_LLM_API_KEY` | — (required) | The key the LLM module issued to this voice bot, sent as `X-API-Key` |
| `VA_LLM_MODEL` | `default` | Model name the gateway expects |
| `VA_LLM_REQUEST_TIMEOUT_S` | `10.0` | Per-request timeout before Pipecat retries |
| `VA_LLM_RETRY_ON_TIMEOUT` | `true` | Retry once on timeout. Connection errors are retried by the OpenAI client |
| `VA_STT_URL` | — | Base URL of the speech service; the client calls `POST /stt?language=en\|vi\|auto` |
| `VA_PRON_URL` | — | Base URL of the speech service (usually the same); the client calls `POST /assess?target=...` |
| `VA_TTS_URL` | — | Base URL of the voice-cloning TTS service; the client calls `POST /clone` (NDJSON-streamed PCM, or a whole WAV for slowed-down segments) |
| `VA_STT_API_KEY`, `VA_PRON_API_KEY`, `VA_TTS_API_KEY` | — | The server's own API key, sent as `X-API-Key` (for example the speech service's `API_KEY`) |
| `VA_TTS_REF_AUDIO` | — | Default voice: a reference clip (1–30 s, any format ffmpeg reads, at most 4.5 MB), as a file path or an `http(s)` URL downloaded once at startup (e.g. a clip in object storage, for a hosted engine). Required when `VA_TTS_URL` is set; used for sessions that bring no voice of their own |
| `VA_TTS_REF_TEXT` | — | Leave unset for Voice Cloning. The exact words spoken in the clip, sent as `prompt_text`, switch the TTS service to Ultimate Cloning (continuation from the clip) |
| `VA_STT_MODAL_KEY` / `VA_STT_MODAL_SECRET`, `VA_PRON_MODAL_KEY` / `VA_PRON_MODAL_SECRET`, `VA_TTS_MODAL_KEY` / `VA_TTS_MODAL_SECRET` | — | Proxy auth token of the Modal workspace that owns each endpoint (each endpoint may be in a different account), sent as `Modal-Key` / `Modal-Secret`. Set both of a pair or neither |
| `VA_MODEL_CONNECT_TIMEOUT_S` | `5.0` | Connect timeout for Modal requests |
| `VA_MODEL_REQUEST_TIMEOUT_S` | `15.0` | Default total timeout for Modal requests (stricter per-call limits such as `VA_PRON_TIMEOUT_S` still apply) |
| `VA_WARMUP_ON_OFFER` | `true` | Wake every configured Modal endpoint and the LLM when a new session starts (`/start` or `/api/offer`) |
| `VA_WARMUP_TIMEOUT_S` | `180.0` | How long a wake-up request may wait for a cold start (a GPU TTS container takes about 100 s) |
| `VA_KEEP_WARM_INTERVAL_S` | `15.0` | During a session, ping every Modal endpoint idle for this long, so its container is not scaled down while the user thinks. Keep it below the shortest scale-down window (30 s for TTS); `0` turns it off |
| `VA_WARMUP_MIN_INTERVAL_S` | `30.0` | Minimum time between two wake-ups (several users joining at once trigger one) |
| `VA_TTS_SAMPLE_RATE` | `48000` | Output sample rate. Must be `48000` when `VA_TTS_URL` is set (the TTS service's output; checked at startup) |
| `VA_SLOW_SPEECH_RATE` | `0.75` | Speed for `<en slow>` segments and the "say it slowly" action |
| `VA_INPUT_MODE` | `ptt` | `ptt` (push-to-talk) or `vad` (Silero VAD + Smart Turn) |
| `VA_PTT_TAIL_S` | `0.25` | Audio kept after the talk button is released, so the last sound isn't cut |
| `VA_MIC_UNLOCK_DEBOUNCE_S` | `0.3` | Silence from the bot before the mic reopens |
| `VA_USER_TURN_STOP_TIMEOUT_S` | `8.0` | Max wait for a transcript after the turn ends |
| `VA_STT_TTFB_TIMEOUT_S` | `6.0` | STT time-to-first-byte timeout (scoring is slower than plain STT) |
| `VA_PRON_TIMEOUT_S` | `4.0` | Give up on pronunciation scoring after this; the turn continues unscored |
| `VA_FILLER_DELAY_S` | `0.8` | If scoring takes longer, the bot says a filler sentence once |
| `VA_FILLER_TEXT` | `Để mình nghe lại nhé.` | The filler sentence (Vietnamese, pre-synthesized in the background at session start) |

## Connecting the team's services

| Service | Provided by | How this module reaches it |
| --- | --- | --- |
| Web app + main API | Host application | Production: `VITE_BOT_URL=https://<bot host>/start` (Daily). Local: `VITE_BOT_URL=http://localhost:7860/api/offer` (SmallWebRTC). It sends no push-to-talk messages, so run with `VA_INPUT_MODE=vad`. Its `requestData` starts a conversation: `scenario` (a scenario id; none means free chat) and `level` (CEFR) are passed to the LLM module; `ui_lang` and `pace` are not read yet |
| STT + pronunciation | Speech service | `VA_STT_URL` / `VA_PRON_URL` (+ `VA_*_API_KEY` if its `API_KEY` is set) |
| TTS | Voice-cloning service | `VA_TTS_URL`, `VA_TTS_REF_AUDIO`, `VA_TTS_SAMPLE_RATE=48000`. One request per container: a second simultaneous session starts another container |
| LLM | LLM module (Railway) | `VA_LLM_BASE_URL`, `VA_LLM_API_KEY` |

## Checks

```bash
scripts/check.sh            # lockfile, ruff lint, ruff format check, unit tests
scripts/check.sh --fix      # apply ruff fixes and formatting first
scripts/check.sh --all      # also run tests marked @pytest.mark.integration
```

The script runs every step even after a failure, prints a summary, and exits non-zero if anything failed. When it exits (even on failure or Ctrl+C) it deletes `__pycache__`, `.pytest_cache`, `.ruff_cache`, `*.egg-info`, `build/` and `dist/` from the project; `.venv` is kept. Pytest is also configured never to write `.pytest_cache` (`addopts = "-p no:cacheprovider"`).

## Testing the whole pipeline

Two tools run STT → LLM module → TTS against the services in `.env`. A deployed LLM module only knows the host application's learners, so it refuses the demo user (`user_not_found`). There, give a `session_id` the host backend opened, or (from the script only) a learner id from the host; the demo user works with a module running locally.

**Without a browser** (`scripts/pipeline_smoke.py`): wakes every service, opens a session and speaks the bot's opening turn, transcribes a learner clip, sends it as a turn and speaks the reply. It logs what the bot said, the mistakes it noted, and the time of each stage, including the time from the end of the learner's speech to the first bot audio. The WAV files go to `--out`.

```bash
uv run python scripts/pipeline_smoke.py --user-id <learner id> --level A2         # synthesizes the learner's sentence with TTS
uv run python scripts/pipeline_smoke.py --session-id <id> --input me.wav          # joins a session, your own 16-bit WAV
uv run python scripts/pipeline_smoke.py --say "I go to school yesterday." --no-opening --user-id <learner id>
```

**In a browser** (`GET /client`): start the engine, open <http://localhost:7860/client> (or `https://<engine host>/client` for a hosted engine), pick the transport (Daily through `/start`, which needs `VA_DAILY_API_KEY`, or SmallWebRTC through `/api/offer`, which only works on a local engine), fill in the session id (or scenario and level), press **Connect**, then hold the talk button or Space while you speak. The page plays the bot, shows your transcript, the bot's subtitles coloured by language, noted mistakes and the mic lock. It loads the Pipecat client SDK (client, SmallWebRTC and Daily transports) from esm.sh, at the versions the host web app uses.

```bash
uv run voiceagent-engine                       # push-to-talk (VA_INPUT_MODE=ptt in .env)
VA_INPUT_MODE=vad uv run voiceagent-engine     # hands-free, as the host web app connects today
```

Allow the microphone when the browser asks; `localhost` counts as a secure origin, another host needs HTTPS. Use headphones in `vad` mode, so the bot does not hear itself.

## Architecture

### Session kinds

The client's request data (`requestData` / `body`) picks the session:

| `mode` | Session |
| --- | --- |
| `stt` | Listen only (dictation): transcripts go back to the client |
| `lesson` | The PPP lesson flow below (needs an OpenAI-compatible LLM with tool calling) |
| anything else | A conversation whose turns the LLM module writes |

### Conversation pipeline (LLM module)

```text
transport.input ─► MicGate ─► TurnSTTService ─► user aggregator ─► ConversationTurnProcessor
                                                                            │
transport.output ◄──────────── BilingualTTSService ◄────────────────────────┘
```

The LLM module keeps the persona, prompts, safety check and conversation history; the engine only sends the learner's words and speaks what comes back.

1. When the client connects, `ConversationTurnProcessor` opens a session (`POST /sessions`: `persona_id` (the request's, else the first of `GET /personas`), mode `scenario` with `scenario_id`, or `free_chat`, and the learner's CEFR level), or joins the one the request names in `session_id`, then runs the opening turn (no text): the bot speaks first.
2. Each learner turn (the user aggregator's `LLMContextFrame`) becomes `POST /sessions/{id}/turns` with the transcript. The answer streams as Server-Sent Events: each `segment` (already split into `vi` / `en`, maybe `slow`) is spoken right away and sent as a `subtitle`; `board` and `mistake` go to the client; `terminal: end_lesson` ends the session once the goodbye is spoken.
3. Barge-in cancels the turn: the engine reports the last segment it sent to TTS (`.../delivered`), then closes the stream, so the module's history keeps only what the learner heard (that last segment may have been cut off mid-way).
4. A failed turn (the module is down, or every model provider is) says a short apology; the learner can speak again.
5. When the session ends, a session the engine opened is closed (`POST /sessions/{id}/end`); one the host backend opened is left to the host.

**Who the learner is.** The request is not authenticated yet (see Roadmap), and the engine's key may act for any learner, so the engine never takes a `user_id` from the client. In production the host backend opens the session for the signed-in learner (with its own key) and the client passes the `session_id`; without one, the engine opens a session for the demo user `voice-demo` (accepted by the module's local server; a production deployment needs a real user, hence a `session_id`). The LLM module currently opens sessions on its text channel, since its voice prompt is not written yet.

### Lesson pipeline

Each lesson session is one linear Pipecat pipeline:

```text
transport.input ─► MicGate ─► TurnSTTService ─► TranscriptAnnotator ─► user aggregator
                                                                              │
transport.output ◄─ BilingualTTSService ◄─ LangTagParser ◄─ LLM (Pipecat Flows) ◄┘
       │
       └─► assistant aggregator
```

The worker prepends an `RTVIProcessor` automatically; it exchanges events with the client.

`TurnContext` (`session/turn_context.py`) is the single source of truth for the exercise in progress: mode (`OPEN` / `REPEAT` / `QUESTION`), model sentence, attempts, best score, finished items, mic-lock switch, input mode, learner level and Vietnamese level. The flow's tools, `MicGate`, the STT service and the annotator all read or write it.

### Components

| Component | File | Role |
| --- | --- | --- |
| `MicGate` | `processors/mic_gate.py` | Sits before STT. Turns `ptt_start` / `ptt_end` into the VAD frames `SegmentedSTTService` cuts audio on, plus proposed turn frames that `ExternalUserTurnStrategies` resolves (and interrupts the bot on). Drops learner audio during the greeting, and, when the lock is on, while the bot speaks. Sends `mic_state` |
| `TurnSTTService` | `services/turn_stt.py` | `SegmentedSTTService` subclass over one multilingual STT model. `OPEN`: one auto-detect call. `REPEAT`: a call forced to English, an auto-detect call and pronunciation scoring, in parallel. `QUESTION`: a verbatim call forced to English and an auto-detect call. Then decides whether the learner actually spoke Vietnamese. Says the filler when scoring is slow |
| `TranscriptAnnotator` | `processors/transcript_annotator.py` | Rewrites the transcript into a structured line for the LLM, counts scored attempts, sends `assessment` |
| `LessonFlow` | `flows/lesson_flow.py` | Builds one Flows node per lesson step, implements the lesson tools, decides when a step is passed, and moves on by itself when attempts run out |
| `LangTagParser` | `processors/lang_tag_parser.py` | Streaming parser for `<vi>`, `<en>`, `<en slow>` (handles tags split across tokens). Emits one text frame per sentence or closed tag, with the language in `text_type`, and a `subtitle` event |
| `BilingualTTSService` | `services/bilingual_tts.py` | Speaks each segment through the multilingual TTS model, passing the segment's language (cache first). Re-wraps spoken text in its tag, so the LLM context keeps the format the LLM must produce |
| `AudioCache` | `services/audio_cache.py` | Pre-synthesized audio for model sentences and the filler, keyed by language + normalized text + speed |
| Pure logic | `core/` | Tag parser, Vietnamese-turn detection, pass criteria, annotation formatting. No Pipecat or I/O imports |

### Lines the LLM receives for learner turns

```text
[REPEAT target="I have three books." heard="I have three book." accuracy=62 weak="books:/s/" attempt=2/3]
[REPEAT target="I have three books." heard="I have three book." accuracy=58 attempt=3/3 final=true]
[REPEAT target="I have three books." heard="I have three books." accuracy=unavailable attempt=2/3]
[QUESTION expected="past simple" heard="Yesterday I go to the market." low_conf="market"]
[OPEN heard="Cô ơi, chữ books đọc sao ạ?" during=REPEAT]
```

`low_conf` lists words the STT was unsure about, so the LLM does not "correct" a recognition error. Only scored `REPEAT` attempts count towards the limit; a question in Vietnamese or a failed scoring call does not.

### One practice turn

1. The LLM says a short Vietnamese lead-in and calls `ask_repeat(item_id="s1")`. It never writes the model sentence itself.
2. The handler looks the sentence up in the lesson, updates `TurnContext`, shows it on the board and has the bot read it from the cache. The LLM does not run again.
3. `MicGate` keeps the mic locked until the bot has been silent for the debounce time, then sends `mic_state: unlocked`.
4. The learner holds the talk button and speaks. The STT keeps a rolling 1 s buffer as pre-roll; after release `MicGate` waits `VA_PTT_TAIL_S` before ending the turn.
5. `TurnSTTService` runs an English-forced STT call, an auto-detect STT call and scoring in parallel, with a filler if scoring takes longer than `VA_FILLER_DELAY_S`.
6. `TranscriptAnnotator` writes the `[REPEAT ...]` line, counts the attempt and sends `assessment`.
7. The LLM praises, corrects 1–2 errors, or calls `next_step`.
8. `next_step` advances only when every item of the step is passed or out of attempts. Items that ran out are recorded as mistakes automatically.

**Vietnamese detection.** Low English STT confidence is deliberately *not* a signal: learners who mispronounce get low confidence too, and those are exactly the turns that need scoring. A turn counts as Vietnamese when the auto-detect call reports Vietnamese (or its transcript has enough Vietnamese-only letters), **and**, in `REPEAT`, the English-forced transcript is not similar to the model sentence (character-level similarity below 0.5). These thresholds in `core/language_detect.py` are placeholders, to be tuned on real recordings.

### Lesson flow and tools

| Phase | Tools offered to the LLM |
| --- | --- |
| Warm-up, Presentation | `show_board`, `next_step` |
| Practice (mic lock on) | `ask_repeat`, `show_board`, `record_mistake`, `next_step` |
| Production | `ask_question`, `show_board`, `record_mistake`, `next_step` |
| Wrap-up | `end_lesson` (goes to a goodbye node that ends the session) |

- `ask_repeat(item_id, focus_words, target_text?)` restricts `item_id` to the step's items (JSON-schema `enum`). `target_text` is only for a sentence outside the list, and it is spoken without the cache.
- Asking the same item again does not reset its attempts, so a learner cannot get extra tries by asking a question in between.
- **Forced progress:** when the last attempt is used (`final=true`) and the LLM's reply ends without `next_step`, the flow waits 1 s, then either tells the LLM to start the next item or moves to the next step itself.
- Prompts live in `flows/prompts.py` and are versioned (`PROMPT_VERSION`), so tag-format error rates can be compared between versions.

## Client protocol

Use `@pipecat-ai/client-js` (or the React SDK): `DailyTransport` with `startBotAndConnect({endpoint: '<host>/start', requestData: {transport: 'daily', createDailyRoom: true, body}})`, or `SmallWebRTCTransport` with `/api/offer` for local development.

Request data (`body` for `/start`, `request_data` for `/api/offer`) read by conversation sessions: `session_id` (a session the host backend opened in the LLM module; recommended), or, to let the engine open one, `scenario` (scenario id; omitted = free chat), `level` (`A1`–`C2`) and `persona_id` (default: the first published one). `mode` picks the session kind (see [Session kinds](#session-kinds)).

| Endpoint | Purpose |
| --- | --- |
| `POST /start` | Body `{transport: "daily", createDailyRoom: true, body: {...}}` → `{dailyRoom, dailyToken, sessionId}`; the bot joins the room and the browser joins with the token. Errors: `400 unsupported_transport`, `503 daily_not_configured` / `capacity_exceeded`, `502 daily_unavailable` |
| `POST /api/offer` | SDP offer → answer (`{sdp, type, pc_id}`). Body: `{sdp, type, pc_id?, restart_pc?, request_data?}`. `503 {"error": {"code": "capacity_exceeded", ...}}` when all session slots are taken |
| `PATCH /api/offer` | Trickled ICE candidates: `{pc_id, candidates: [{candidate, sdp_mid, sdp_mline_index}]}` |
| `GET /health` | `{status, active_sessions, max_sessions}` |
| `GET /client` | Development test page (see [Testing the whole pipeline](#testing-the-whole-pipeline)) |

The `/start` and `/api/offer` bodies and answer shapes are fixed by the Pipecat client SDK, which is why they do not use the service's error envelope for success responses.

**Client → server** (`sendClientMessage(type, data)`):

| Type | Data | Status |
| --- | --- | --- |
| `ptt_start` / `ptt_end` | — | Implemented. Send on button press / release; ignored while the mic is locked or in `vad` mode |
| `quick_action` | `{action: repeat \| slow \| explain_vi \| hint \| translate}` | Planned |
| `set_vi_level` | `{level: many \| medium \| few \| none}` | Planned |
| `report_issue` | `{segment_id, reason}` | Planned |

**Server → client** (`onServerMessage`, payload `data.type` selects the event; models in `rtvi/messages.py`):

| Type | Fields | Sent by |
| --- | --- | --- |
| `subtitle` | `segment_id, lang, text, slow` | `LangTagParser`, once per spoken segment, before its audio |
| `board` | `text, ipa, highlights, note` | `show_board`, `ask_repeat` |
| `assessment` | `target, words[{word, score, error}], accuracy, attempt` | `TranscriptAnnotator` after each scored attempt |
| `lesson_state` | `phase, step_id, progress` | On session start and every step change |
| `mic_state` | `locked, reason` (`greeting`, `bot_speaking`, `your_turn`) | `MicGate`. Disable the talk button while `locked` is true |
| `mistake` | `kind, original, corrected, explanation` | `ConversationTurnProcessor`, when the LLM module notes a mistake in a conversation |

Use `subtitle` for captions rather than RTVI's built-in bot-text events: the built-in ones contain the language tags.

## Project layout

```text
.
├── pyproject.toml                 dependencies (pipecat-ai pinned to 1.14.*), ruff and pytest config
├── Dockerfile, .dockerignore      container image (uv, locked dependencies, non-root)
├── railway.json                   Railway build and healthcheck
├── uv.lock
├── .env.example
├── scripts/check.sh               all checks + cache cleanup
├── scripts/tts_smoke.py           TTS alone: a few sentences to WAV
├── scripts/pipeline_smoke.py      one turn through STT, the LLM module and TTS
├── src/voiceagent_engine/
│   ├── app.py                     FastAPI app, session limiter, `voiceagent-engine` entrypoint
│   ├── static/client.html         the /client test page
│   ├── bot.py                     builds and runs the pipeline for one session
│   ├── config/settings.py         VA_* settings (pydantic-settings)
│   ├── core/                      pure logic: models, tag_parser, language_detect, criteria, annotation
│   ├── session/                   turn_context, lesson data model, demo_lesson
│   ├── adapters/                  base.py (Protocols, AdapterError), http.py (shared Modal transport), conversation.py (LLM module client),
│   │                              warmup.py (wake-ups, keep-warm), voice.py (reference voice clips), factory.py (real vs fake per service), fakes.py
│   ├── services/                  turn_stt, bilingual_tts, audio_cache, llm
│   ├── processors/                mic_gate, lang_tag_parser, transcript_annotator, conversation_turns
│   ├── flows/                     lesson_flow, prompts
│   └── rtvi/messages.py           event models
└── tests/                         mirrors src/
```

Team conventions (structure, style, error handling, secrets, testing) are in `.agents/`.

## Development

### Wiring a real model server

`adapters/base.py` defines the interfaces the pipeline depends on:

```python
class SttClient(Protocol):
    async def transcribe(
        self, audio_wav: bytes, *, language: Lang | None = None, verbatim: bool = False
    ) -> SttResult: ...


class PronClient(Protocol):
    async def assess(self, audio_wav: bytes, *, reference: str) -> PronResult: ...


class TtsClient(Protocol):
    def stream(self, text: str, *, lang: Lang, speed: float = 1.0) -> AsyncIterator[bytes]: ...
```

`adapters/http.py` (`ModelHttp`) already handles everything that is the same for every Modal endpoint: each endpoint's own `Modal-Key` / `Modal-Secret` headers (the token travels with the `ModelEndpoint`, since each endpoint may belong to a different Modal account), connect and request timeouts, one retry on connection errors and 502/503/504 (a starting container; read timeouts are not retried), redirects, streaming, and mapping every failure to `AdapterError`. One instance is shared by all sessions in the process. A real client therefore only maps requests and responses:

```python
class ModalSttClient:
    def __init__(self, http: ModelHttp, endpoint: ModelEndpoint) -> None:
        self._http, self._endpoint = http, endpoint  # endpoint = settings.model_endpoint("stt")

    async def transcribe(
        self, audio_wav: bytes, *, language: Lang | None = None, verbatim: bool = False
    ) -> SttResult:
        response = await self._http.post(self._endpoint, content=audio_wav, params={...})
        return SttResult(...)  # map the server's JSON here
```

To add one:

1. Implement the Protocol in a new module under `adapters/` (e.g. `modal_stt.py`), using `ModelHttp.post` (JSON or audio in, JSON out) or `ModelHttp.stream` (TTS audio out).
2. Let `AdapterError` propagate. Callers already recover from it: an unscored turn, live TTS instead of the cache.
3. In `adapters/factory.py`, exclude the service from `check_config()` and construct the client in `build_clients()` from `settings.model_endpoint("<name>")` when its URL is set. Services without a URL keep using the fake, so they can be wired one at a time.
4. Add a contract test marked `@pytest.mark.integration` that calls the real endpoint.

What the pipeline expects from each server:

- **STT:** one multilingual model, one call per complete utterance (WAV, 16-bit mono). Accepts an optional language (`en`, or none for auto-detection) and a `verbatim` option. Returns `text`, detected `lang`, utterance `confidence`, and per-word confidence. If the model cannot be forced to a language, the auto-detect result is used for both calls and one of them can be dropped.
- **Pronunciation:** returns an overall `accuracy` (0–100) and a per-word `score` with an optional `error` label.
- **TTS:** one multilingual voice-cloning model. Each request carries the text, its language (`vi` / `en`) and a reference voice clip, so one session keeps one voice in both languages. It streams PCM16 mono at `VA_TTS_SAMPLE_RATE` and must stop generating when the client disconnects (barge-in cancels the stream). A `speed` other than 1 is only honoured for whole-file requests. A lesson can bring its own clip (uploaded by an admin, as `Lesson.voice`); `VA_TTS_REF_AUDIO` is the fallback.

### Tests

- `tests/` mirrors `src/`. Unit tests use the fakes and Pipecat's `pipecat.tests.utils.run_test`.
- Mark slow or real-connection tests with `@pytest.mark.integration`; `scripts/check.sh` skips them unless `--all` is given.
- `tests/services/test_bilingual_tts.py` also guards a Pipecat internal this design relies on: `run_tts` runs inside `process_frame` for the frame being processed, which is what makes per-segment language routing race-free. Run it after every Pipecat upgrade.

### Upgrading Pipecat

Pipecat changes its API often. Keep the minor version pinned (`pipecat-ai==1.14.*`). Upgrade only for a concrete reason, after reading the changelog, and only if `scripts/check.sh --all` passes.

## Deployment notes

### Model servers on Modal

- **One URL per feature.** A `fastapi_endpoint` function gets its own `https://<workspace>--<app>-<function>.modal.run` URL. For an `asgi_app` with several routes, set the URL to the app and pass the route as `path=` in the client.
- **Authentication.** Deploy endpoints with `requires_proxy_auth=True`. A proxy token belongs to one workspace, so STT and TTS living in two different Modal accounts need two tokens: create one in each workspace (`modal workspace proxy-tokens` or the dashboard) and set `VA_STT_MODAL_KEY` / `VA_STT_MODAL_SECRET` and `VA_TTS_MODAL_KEY` / `VA_TTS_MODAL_SECRET` (and the `PRON` pair if scoring is protected too). Without a token an endpoint is public.
- **Cold starts.** Containers scale to zero. To hide most of the start-up time, the engine sends a `GET` to every configured endpoint as soon as a new WebRTC offer arrives (`VA_WARMUP_ON_OFFER`). The wake-up carries the endpoint's token, since Modal rejects unauthenticated requests before starting a container. Any response from the app, even `404` or `405`, counts as awake, so endpoints need no special health route; `401` / `403` is logged as a token problem. For predictable latency during busy hours, keep containers warm on the Modal side (`min_containers`, a longer `scaledown_window`). Audio-cache pre-synthesis runs in the background, so a cold TTS container never blocks a session from starting.
- **TTS** must stream audio as it is generated (NDJSON lines, flushed one by one) and stop when the client disconnects.
- **Keep-warm.** A container is scaled down after a short idle window (30 s for TTS), and the next sentence would wait for a cold start. While a session runs, the engine pings each endpoint that has been idle for `VA_KEEP_WARM_INTERVAL_S`. It never pings an endpoint that is busy, since with one request per container a ping during synthesis could start a second container. Containers keep running (and billing) for the whole lesson, then scale down once the last lesson ends.

### LLM module

- Set `VA_LLM_BASE_URL` to the module's root (its routes are `/sessions`, `/personas`, ...), without `/v1`.
- On Railway, use the public domain: a sleeping service is not woken by `*.railway.internal` traffic.
- It is woken together with the Modal endpoints when a new session starts (`VA_WARMUP_ON_OFFER`).

### Hosting this engine

With Daily (`/start`) the bot connects out to Daily's servers like any client, so the host needs no inbound UDP and no TURN server: any host that keeps a long-running process works (Modal, Railway, Fly, a VPS). Put it in the same region as the model servers and the Daily rooms (`VA_DAILY_ROOM_GEO`).

SmallWebRTC (`/api/offer`) is peer-to-peer over UDP, so it is for local development; users behind strict NATs would need a TURN server.

### Railway

The repo builds with its `Dockerfile` (`railway.json` sets the builder and the `/health` healthcheck). The image listens on the `PORT` Railway assigns.

1. In the project that holds the LLM module: **New → GitHub Repo**, this repo, branch `main`. Every push to `main` redeploys.
2. **Settings:** region close to the model servers (the TTS endpoint is called several times per turn); turn **Serverless** (app sleeping) off, since a Daily session keeps no HTTP traffic going; **Networking → Generate Domain**.
3. **Variables:** everything from `.env` except `VA_HOST` and `VA_PORT`, with `VA_TTS_REF_AUDIO` as a URL (the file on your machine is not in the image), plus `VA_DAILY_API_KEY`, `VA_DAILY_ROOM_GEO` (`ap-southeast-1` for users in Vietnam), `VA_CORS_ORIGINS` (the web app's origin) and `VA_INPUT_MODE` (`vad` unless the web app sends push-to-talk). Keep `VA_MAX_SESSIONS` low while requests are not authenticated (see Roadmap).
4. **Check:** `GET https://<domain>/health`, then `https://<domain>/client` with the Daily transport and a session id. Point the web app's bot URL at `https://<domain>/start`.

A bad configuration stops the engine at startup with the reason in the deploy logs (for example a clip URL that answers `403`).

## Roadmap

1. Test the real clients against the live servers with a known learner; `verbatim` STT; load each lesson's voice clip from the main backend.
2. A full-pipeline test with a scripted LLM, to check that the filler `TTSSpeakFrame` passes the user aggregator and the transcript that follows is not dropped.
3. Load the lesson session, persona and recent mistakes from the main backend; verify the session token in `request_data`.
4. `SessionRecorder`: per-turn transcript, scores and per-stage latency to the main backend; checkpoints for reconnecting at the right step.
5. Quick actions, `set_vi_level`, the background Examiner for `QUESTION` turns, the end-of-lesson report.
6. Behaviour evals (~50 scenarios), load test (sessions per machine), TURN server, Safari/iOS.
