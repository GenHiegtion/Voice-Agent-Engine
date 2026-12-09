import asyncio

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    Frame,
    InputAudioRawFrame,
    ProposedUserStartedSpeakingFrame,
    ProposedUserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frameworks.rtvi.frames import RTVIClientMessageFrame, RTVIServerMessageFrame
from pipecat.tests.utils import SleepFrame, run_test

from voiceagent_engine.processors.mic_gate import MicGate
from voiceagent_engine.session.turn_context import InputMode, TurnContext

SETTLE = SleepFrame(sleep=0.05)


def audio() -> InputAudioRawFrame:
    return InputAudioRawFrame(audio=b"\x00\x00" * 160, sample_rate=16000, num_channels=1)


def ptt(kind: str) -> RTVIClientMessageFrame:
    return RTVIClientMessageFrame(msg_id="1", type=kind, data=None)


def gate(turn: TurnContext | None = None) -> MicGate:
    return MicGate(turn=turn or TurnContext(), ptt_tail_s=0.01, unlock_debounce_s=0.01)


def greeting() -> list[Frame]:
    return [BotStartedSpeakingFrame(), BotStoppedSpeakingFrame(), SETTLE]


def of_type(frames: list[Frame], cls: type) -> list[Frame]:
    return [f for f in frames if isinstance(f, cls)]


def mic_states(frames: list[Frame]) -> list[bool]:
    return [f.data["locked"] for f in of_type(frames, RTVIServerMessageFrame)]


async def test_audio_dropped_until_greeting_finished() -> None:
    down, _ = await run_test(gate(), frames_to_send=[audio(), *greeting(), audio()])
    assert len(of_type(down, InputAudioRawFrame)) == 1
    assert mic_states(down) == [False]


async def test_ptt_press_and_release_emit_turn_frames_after_tail() -> None:
    down, _ = await run_test(
        gate(), frames_to_send=[*greeting(), ptt("ptt_start"), audio(), ptt("ptt_end"), SETTLE]
    )
    kinds = [
        type(f)
        for f in down
        if isinstance(
            f,
            (
                VADUserStartedSpeakingFrame,
                ProposedUserStartedSpeakingFrame,
                VADUserStoppedSpeakingFrame,
                ProposedUserStoppedSpeakingFrame,
            ),
        )
    ]
    assert kinds == [
        VADUserStartedSpeakingFrame,
        ProposedUserStartedSpeakingFrame,
        VADUserStoppedSpeakingFrame,
        ProposedUserStoppedSpeakingFrame,
    ]
    assert not of_type(down, RTVIClientMessageFrame)


async def test_lock_while_bot_speaks_drops_audio_and_ignores_ptt_while_bot_speaks() -> None:
    turn = TurnContext(lock_while_bot_speaks=True)
    down, _ = await run_test(
        gate(turn),
        frames_to_send=[*greeting(), BotStartedSpeakingFrame(), audio(), ptt("ptt_start")],
    )
    assert not of_type(down, InputAudioRawFrame)
    assert not of_type(down, VADUserStartedSpeakingFrame)
    # unlocked after greeting, locked when bot speaks, reminded on the ignored press
    assert mic_states(down) == [False, True, True]


async def test_without_lock_while_bot_speaks_bot_speech_does_not_lock() -> None:
    down, _ = await run_test(
        gate(), frames_to_send=[*greeting(), BotStartedSpeakingFrame(), audio()]
    )
    assert len(of_type(down, InputAudioRawFrame)) == 1


async def test_vad_mode_ignores_ptt_messages() -> None:
    turn = TurnContext(input_mode=InputMode.VAD)
    down, _ = await run_test(gate(turn), frames_to_send=[*greeting(), ptt("ptt_start")])
    assert not of_type(down, VADUserStartedSpeakingFrame)


async def test_skip_greeting_opens_the_mic_without_bot_speech() -> None:
    mic = gate()

    async def join_without_greeting() -> None:
        await asyncio.sleep(0.02)  # after the pipeline has started, as on client connect
        await mic.skip_greeting()

    task = asyncio.create_task(join_without_greeting())
    down, _ = await run_test(mic, frames_to_send=[audio(), SleepFrame(sleep=0.05), audio(), SETTLE])
    await task
    assert len(of_type(down, InputAudioRawFrame)) == 1  # the audio before the mic opened is dropped
    assert mic_states(down) == [False]
