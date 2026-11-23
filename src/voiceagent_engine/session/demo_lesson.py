"""Hard-coded sample lesson used until lessons are loaded from the main backend."""

from voiceagent_engine.core.criteria import PassCriteria
from voiceagent_engine.session.lesson import Lesson, LessonStep, Phase, PracticeItem


def demo_lesson() -> Lesson:
    """A short plural-nouns lesson covering all five phases."""
    return Lesson(
        lesson_id="demo-plural-s",
        title="Plural nouns: final /s/ and /z/",
        steps=(
            LessonStep(
                step_id="warmup",
                phase=Phase.WARMUP,
                goal="Greet the learner and ask what they have in their bag.",
            ),
            LessonStep(
                step_id="present",
                phase=Phase.PRESENT,
                goal="Explain that plural nouns end with /s/ or /z/ and show two examples.",
            ),
            LessonStep(
                step_id="practice",
                phase=Phase.PRACTICE,
                goal="The learner repeats each model sentence with a clear final sound.",
                items=(
                    PracticeItem("s1", "I have three books.", "/aɪ hæv θriː bʊks/"),
                    PracticeItem("s2", "She has two cats.", "/ʃiː hæz tuː kæts/"),
                ),
                criteria=PassCriteria(min_accuracy=70, max_attempts=3),
            ),
            LessonStep(
                step_id="produce",
                phase=Phase.PRODUCE,
                goal="Ask the learner what they have at home, answered with plural nouns.",
                expected_structure="I have + number + plural noun",
            ),
            LessonStep(
                step_id="wrapup",
                phase=Phase.WRAPUP,
                goal="Summarise what the learner did well and one thing to practise.",
            ),
        ),
    )
