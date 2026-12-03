"""Lesson flow: builds Pipecat Flows nodes from lesson steps and runs the lesson tools.

Principle: the LLM *asks* to move on (next_step); code decides using TurnContext and
the step's criteria; when attempts run out and the LLM does not ask, code moves on.
"""

import asyncio
import logging
from dataclasses import dataclass
from typing import Any

from pipecat.flows import NO_RESPONSE, FlowArgs, FlowManager, FlowsFunctionSchema, NodeConfig
from pipecat.frames.frames import LLMMessagesAppendFrame, TTSSpeakFrame

from voiceagent_engine.core.criteria import Verdict
from voiceagent_engine.core.language_detect import normalize_words
from voiceagent_engine.core.models import Lang
from voiceagent_engine.flows import prompts
from voiceagent_engine.rtvi.messages import BoardEvent, LessonStateEvent, server_message
from voiceagent_engine.session.lesson import Lesson, LessonStep, Phase
from voiceagent_engine.session.turn_context import TurnContext

logger = logging.getLogger(__name__)

FORCED_ADVANCE_GRACE_S = 1.0
FREE_ITEM_PREFIX = "free:"


@dataclass(frozen=True)
class MistakeRecord:
    """A mistake to be turned into a review card by the main backend."""

    step_id: str
    type: str
    original: str
    corrected: str
    explanation_vi: str


class LessonFlow:
    """Owns the lesson position, node construction and tool handlers for one session."""

    def __init__(self, *, lesson: Lesson, turn: TurnContext) -> None:
        """Start at the first step of the lesson."""
        self._lesson = lesson
        self._turn = turn
        self._step = lesson.first_step()
        self._recorded_items: set[str] = set()
        self._forced_task: asyncio.Task | None = None
        self.mistakes: list[MistakeRecord] = []

    @property
    def step(self) -> LessonStep:
        """The step the learner is currently on."""
        return self._step

    def initial_node(self) -> NodeConfig:
        """Node to pass to ``FlowManager.initialize``."""
        self._enter_step(self._step)
        return self.build_node(self._step)

    # Nodes

    def build_node(self, step: LessonStep) -> NodeConfig:
        """Flows node for a lesson step."""
        items = "\n".join(f"- {item.item_id}: {item.text}" for item in step.items) or "-"
        task = prompts.PHASE_TASKS[step.phase].format(
            goal=step.goal, items=items, expected=step.expected_structure or "-"
        )
        return NodeConfig(
            name=step.step_id,
            role_message=prompts.role_message(
                learner_level=self._turn.learner_level, vi_level=self._turn.vi_level
            ),
            task_messages=[{"role": "developer", "content": task}],
            functions=self._functions_for(step),
        )

    def _goodbye_node(self) -> NodeConfig:
        return NodeConfig(
            name="goodbye",
            task_messages=[{"role": "developer", "content": prompts.GOODBYE_TASK}],
            functions=[],
            post_actions=[{"type": "end_conversation"}],
        )

    def _functions_for(self, step: LessonStep) -> list[FlowsFunctionSchema]:
        board = self._schema_show_board()
        by_phase = {
            Phase.WARMUP: [board, self._schema_next_step()],
            Phase.PRESENT: [board, self._schema_next_step()],
            Phase.PRACTICE: [
                self._schema_ask_repeat(step),
                board,
                self._schema_record_mistake(),
                self._schema_next_step(),
            ],
            Phase.PRODUCE: [
                self._schema_ask_question(),
                board,
                self._schema_record_mistake(),
                self._schema_next_step(),
            ],
            Phase.WRAPUP: [self._schema_end_lesson()],
        }
        return by_phase[step.phase]

    def _enter_step(self, step: LessonStep) -> None:
        """Reset exercise state synchronously, before the new node's LLM call."""
        self._step = step
        self._recorded_items.clear()
        self._turn.reset_for_node(lock_while_bot_speaks=step.phase is Phase.PRACTICE)

    def lesson_state_event(self) -> LessonStateEvent:
        """Progress event for the current step."""
        index = [s.step_id for s in self._lesson.steps].index(self._step.step_id)
        return LessonStateEvent(
            phase=self._step.phase,
            step_id=self._step.step_id,
            progress=index / len(self._lesson.steps),
        )

    async def _transition(self, flow_manager: FlowManager) -> NodeConfig:
        """Move to the next step (or goodbye) and announce it to the client."""
        next_step = self._lesson.step_after(self._step.step_id)
        if next_step is None:
            return self._goodbye_node()
        self._enter_step(next_step)
        await flow_manager.worker.queue_frame(server_message(self.lesson_state_event()))
        return self.build_node(next_step)

    # Tool: ask_repeat

    def _schema_ask_repeat(self, step: LessonStep) -> FlowsFunctionSchema:
        return FlowsFunctionSchema(
            name="ask_repeat",
            description=(
                "Ask the learner to repeat a model sentence. The system reads the sentence "
                "aloud and shows it on the board, then waits for the learner."
            ),
            properties={
                "item_id": {"type": "string", "enum": [item.item_id for item in step.items]},
                "target_text": {
                    "type": "string",
                    "description": "Only for a sentence outside the item list.",
                },
                "focus_words": {"type": "array", "items": {"type": "string"}},
            },
            required=[],
            handler=self.ask_repeat,
        )

    async def ask_repeat(self, args: FlowArgs, flow_manager: FlowManager) -> tuple[Any, Any]:
        """Set REPEAT mode, show the board and read the model sentence from code."""
        item = self._step.item(str(args.get("item_id", "")))
        if item is not None:
            item_id, text, ipa = item.item_id, item.text, item.ipa
        elif free_text := str(args.get("target_text", "")).strip():
            item_id, text, ipa = (
                FREE_ITEM_PREFIX + " ".join(normalize_words(free_text)),
                free_text,
                None,
            )
        else:
            return {"status": "error", "error": "unknown item_id and no target_text"}, None

        self._turn.start_repeat(item_id, text, self._step.criteria)
        focus = [str(word) for word in args.get("focus_words", [])]
        board = BoardEvent(text=text, ipa=ipa, highlights=focus)
        await flow_manager.worker.queue_frame(server_message(board))
        await flow_manager.worker.queue_frame(TTSSpeakFrame(text, text_type=Lang.EN))
        result = {
            "status": "waiting_for_learner",
            "item_id": item_id,
            "attempt": self._turn.attempts,
            "max_attempts": self._turn.criteria.max_attempts,
        }
        return result, NO_RESPONSE

    # Tool: ask_question

    def _schema_ask_question(self) -> FlowsFunctionSchema:
        return FlowsFunctionSchema(
            name="ask_question",
            description="Call right after asking the learner a question, to wait for the answer.",
            properties={
                "question": {"type": "string"},
                "expected_structure": {"type": "string"},
            },
            required=["question"],
            handler=self.ask_question,
        )

    async def ask_question(self, args: FlowArgs, flow_manager: FlowManager) -> tuple[Any, Any]:
        """Set QUESTION mode."""
        expected = args.get("expected_structure") or self._step.expected_structure
        self._turn.start_question(expected)
        return {"status": "waiting_for_learner"}, NO_RESPONSE

    # Tool: show_board

    def _schema_show_board(self) -> FlowsFunctionSchema:
        return FlowsFunctionSchema(
            name="show_board",
            description="Show text on the board (examples, IPA, highlighted words, a note).",
            properties={
                "text": {"type": "string"},
                "ipa": {"type": "string"},
                "highlights": {"type": "array", "items": {"type": "string"}},
                "note": {"type": "string"},
            },
            required=["text"],
            handler=self.show_board,
        )

    async def show_board(self, args: FlowArgs, flow_manager: FlowManager) -> tuple[Any, Any]:
        """Push a board event to the client."""
        board = BoardEvent(
            text=str(args["text"]),
            ipa=args.get("ipa"),
            highlights=[str(word) for word in args.get("highlights", [])],
            note=args.get("note"),
        )
        await flow_manager.worker.queue_frame(server_message(board))
        return {"status": "shown"}, NO_RESPONSE

    # Tool: record_mistake

    def _schema_record_mistake(self) -> FlowsFunctionSchema:
        return FlowsFunctionSchema(
            name="record_mistake",
            description="Save a learner mistake for later review.",
            properties={
                "type": {"type": "string", "enum": ["pronunciation", "grammar", "vocabulary"]},
                "original": {"type": "string"},
                "corrected": {"type": "string"},
                "explanation_vi": {"type": "string"},
            },
            required=["type", "original", "corrected", "explanation_vi"],
            handler=self.record_mistake,
        )

    async def record_mistake(self, args: FlowArgs, flow_manager: FlowManager) -> tuple[Any, Any]:
        """Store a mistake (sent to the main backend once that client exists)."""
        self._save_mistake(
            MistakeRecord(
                step_id=self._step.step_id,
                type=str(args["type"]),
                original=str(args["original"]),
                corrected=str(args["corrected"]),
                explanation_vi=str(args["explanation_vi"]),
            )
        )
        return {"status": "recorded"}, NO_RESPONSE

    def _save_mistake(self, mistake: MistakeRecord) -> None:
        # TODO(backend): POST to the main backend's error-book API.
        self.mistakes.append(mistake)
        logger.info("Recorded %s mistake in step %s", mistake.type, mistake.step_id)

    def _record_exhausted_items(self) -> None:
        """Auto-record items whose attempts ran out without passing."""
        for item_id, verdict in self._turn.completed_items.items():
            if verdict is not Verdict.EXHAUSTED or item_id in self._recorded_items:
                continue
            self._recorded_items.add(item_id)
            item = self._step.item(item_id)
            text = item.text if item else item_id.removeprefix(FREE_ITEM_PREFIX)
            self._save_mistake(
                MistakeRecord(
                    step_id=self._step.step_id,
                    type="pronunciation",
                    original=text,
                    corrected=text,
                    explanation_vi="Hết lượt luyện mà chưa đạt.",
                )
            )

    # Tool: next_step

    def _schema_next_step(self) -> FlowsFunctionSchema:
        return FlowsFunctionSchema(
            name="next_step",
            description="Ask to move to the next lesson step. The system may refuse.",
            properties={"reason": {"type": "string"}},
            required=["reason"],
            handler=self.next_step,
        )

    def remaining_items(self) -> list[str]:
        """Practice items of the current step not yet passed or exhausted."""
        return [i.item_id for i in self._step.items if i.item_id not in self._turn.completed_items]

    async def next_step(self, args: FlowArgs, flow_manager: FlowManager) -> tuple[Any, Any]:
        """Advance only when every item of the step is passed or out of attempts."""
        self._record_exhausted_items()
        if remaining := self.remaining_items():
            reason = f"items not finished: {', '.join(remaining)}"
            return {"status": "refused", "reason": reason}, None
        self._turn.must_advance = False
        node = await self._transition(flow_manager)
        return {"status": "advanced", "to": node.get("name")}, node

    # Tool: end_lesson

    def _schema_end_lesson(self) -> FlowsFunctionSchema:
        return FlowsFunctionSchema(
            name="end_lesson",
            description="End the lesson after the wrap-up.",
            properties={"reason": {"type": "string"}},
            required=[],
            handler=self.end_lesson,
        )

    async def end_lesson(self, args: FlowArgs, flow_manager: FlowManager) -> tuple[Any, Any]:
        """Go to the goodbye node, which ends the conversation after speaking."""
        # TODO(backend): trigger the end-of-lesson report.
        logger.info("Lesson %s ending: %s", self._lesson.lesson_id, args.get("reason", ""))
        return {"status": "ending"}, self._goodbye_node()

    # Forced progress

    async def on_assistant_turn_stopped(self, flow_manager: FlowManager) -> None:
        """If the final attempt was used and the LLM did not call next_step, move on anyway."""
        if not self._turn.must_advance or self._forced_task is not None:
            return
        step_id = self._step.step_id
        self._forced_task = asyncio.create_task(self._force_progress(flow_manager, step_id))

    async def _force_progress(self, flow_manager: FlowManager, step_id: str) -> None:
        try:
            # Give a next_step call that is already in flight time to land first.
            await asyncio.sleep(FORCED_ADVANCE_GRACE_S)
            if not self._turn.must_advance or self._step.step_id != step_id:
                return
            self._turn.must_advance = False
            self._record_exhausted_items()
            if remaining := self.remaining_items():
                logger.info("Forcing move to item %s in step %s", remaining[0], step_id)
                done = self._turn.item_id or "?"
                message = prompts.FORCE_NEXT_ITEM.format(done=done, next_item=remaining[0])
                await flow_manager.worker.queue_frame(
                    LLMMessagesAppendFrame(
                        messages=[{"role": "developer", "content": message}], run_llm=True
                    )
                )
            else:
                logger.info("Forcing transition out of step %s", step_id)
                await flow_manager.set_node_from_config(await self._transition(flow_manager))
        finally:
            self._forced_task = None
