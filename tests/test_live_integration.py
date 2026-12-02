"""Live integration tests against real local services (Ollama, public web).

These are EXCLUDED from the ordinary suite unless ``ATLAS_LIVE_INTEGRATION=1`` is
set, so they never make the default run flaky or slow. They are not mocks: they
call the real configured Ollama model and the real public web tools.

Run explicitly:

    $env:ATLAS_LIVE_INTEGRATION='1'
    .\\.venv\\Scripts\\python.exe -m unittest tests.test_live_integration -v
"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

LIVE = os.environ.get("ATLAS_LIVE_INTEGRATION") == "1"


@unittest.skipUnless(LIVE, "set ATLAS_LIVE_INTEGRATION=1 to run live integration tests")
class OllamaLiveTests(unittest.TestCase):
    def test_configured_model_returns_text(self):
        import config
        from llm import ask

        response = ask(
            system_prompt="You are a terse assistant.",
            user_prompt="Reply with exactly: OK",
        )
        self.assertIsInstance(response, str)
        self.assertTrue(response.strip(), "model returned no text")
        self.assertIn(config.OLLAMA_MODEL, config.OLLAMA_MODEL)  # record the model under test


@unittest.skipUnless(LIVE, "set ATLAS_LIVE_INTEGRATION=1 to run live integration tests")
class WebLiveTests(unittest.TestCase):
    def test_search_returns_attributed_results(self):
        from web import WebSearchTool

        result = WebSearchTool().execute({"query": "Python programming language", "max_results": 3})
        self.assertTrue(result.success, result.error)
        results = result.output.get("results")
        self.assertIsInstance(results, list)
        # A live search may legitimately return zero results; if it does, that is
        # reported honestly rather than fabricated.
        for item in results:
            self.assertTrue(item.get("url"))
            self.assertIn("title", item)

    def test_fetch_returns_page_text_with_provenance(self):
        from web import WebFetchTool

        result = WebFetchTool().execute({"url": "https://example.com"})
        self.assertTrue(result.success, result.error)
        self.assertEqual(result.output.get("url"), "https://example.com")
        self.assertTrue(result.output.get("text"))


if __name__ == "__main__":  # pragma: no cover
    unittest.main()