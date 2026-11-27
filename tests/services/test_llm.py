from voiceagent_engine.services.llm import SESSION_START_USER_MESSAGE, ensure_conversation_message


def test_instruction_only_request_gets_a_user_turn() -> None:
    messages = [{"role": "system", "content": "s"}, {"role": "developer", "content": "Greet."}]
    out = ensure_conversation_message(messages)
    assert out[:2] == messages
    assert out[-1] == {"role": "user", "content": SESSION_START_USER_MESSAGE}


def test_request_with_conversation_is_unchanged() -> None:
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "hi"}]
    assert ensure_conversation_message(messages) == messages


class _Stream:
    def __init__(self, chunks):
        self._chunks = chunks
        self.closed = False

    async def __aiter__(self):
        for c in self._chunks:
            yield c

    async def close(self):
        self.closed = True


def _tool_chunk(call_id, name, args):
    from openai.types.chat.chat_completion_chunk import (
        ChatCompletionChunk,
        Choice,
        ChoiceDelta,
        ChoiceDeltaToolCall,
        ChoiceDeltaToolCallFunction,
    )

    call = ChoiceDeltaToolCall.model_construct(
        index=None,
        id=call_id,
        type="function",
        function=ChoiceDeltaToolCallFunction(name=name, arguments=args),
    )
    return ChatCompletionChunk(
        id="c",
        created=0,
        model="m",
        object="chat.completion.chunk",
        choices=[Choice(index=0, delta=ChoiceDelta.model_construct(tool_calls=[call]))],
    )


async def test_tool_call_index_is_filled_per_call_id() -> None:
    from voiceagent_engine.services.llm import ToolCallIndexFixer

    stream = _Stream([_tool_chunk("a", "next_step", "{}"), _tool_chunk("b", "ask_repeat", "{}")])
    fixer = ToolCallIndexFixer(stream)
    indexes = [c.choices[0].delta.tool_calls[0].index async for c in fixer]
    await fixer.close()
    assert indexes == [0, 1]
    assert stream.closed
