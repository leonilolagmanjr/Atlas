"""Answer generation preserves the user's language (Phase 9)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reasoning.answer_generator import AnswerGenerator, _LANGUAGE_DIRECTIVE


class _CapturingAsk:
    def __init__(self) -> None:
        self.user_prompts: list[str] = []

    def __call__(self, *, system_prompt: str, user_prompt: str) -> str:
        self.user_prompts.append(user_prompt)
        return "ok"


class LanguagePreservationTests(unittest.TestCase):
    def test_call_appends_language_directive(self):
        ask = _CapturingAsk()
        generator = AnswerGenerator(ask=ask)
        generator._call(system_prompt="s", user_prompt="Who is Bart Simpson?")
        self.assertIn(_LANGUAGE_DIRECTIVE, ask.user_prompts[0])

    def test_stream_appends_language_directive(self):
        ask = _CapturingAsk()
        generator = AnswerGenerator(ask=ask)
        generator.stream(system_prompt="s", user_prompt="Wer ist Bart Simpson?")
        self.assertIn(_LANGUAGE_DIRECTIVE, ask.user_prompts[0])


if __name__ == "__main__":  # pragma: no cover
    unittest.main()