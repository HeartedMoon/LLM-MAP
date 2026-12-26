"""Offline regression tests. No real credentials or network calls."""
import ast
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest
from core.llm_client import chat_complete

ROOT = Path(__file__).resolve().parents[1]


def fake_client():
    def create(**kwargs):
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="OK"))])

    return SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
    )


class ApiKeys(unittest.TestCase):
    def test_streamlit_sessions_and_request_keys(self):
        # Streamlit runs the same sidebar gate as app.py, followed by a fake model call.
        script = """
from core.api_key_ui import require_visitor_key
from core.llm_client import chat_complete
key = require_visitor_key()
chat_complete("mock", 0, [], api_key=key)
"""
        env_key = "fake-existing-server-value"
        with patch.dict(os.environ, {"OPENAI_API_KEY": env_key}), patch("core.llm_client.OpenAI") as sdk:
            sdk.return_value.__enter__.return_value = fake_client()
            a = AppTest.from_string(script)
            a.session_state["user_api_key"] = "fake-legacy"
            a.run()
            b = AppTest.from_string(script).run()
            self.assertNotIn("user_api_key", a.session_state)
            self.assertFalse(a.exception or b.exception)
            sdk.assert_not_called()

            for tab, value in ((a, "fake-visitor-A"), (b, "fake-visitor-B")):
                tab.text_input[0].set_value(value)
                tab.button[0].click().run()
                self.assertFalse(tab.exception)
                sdk.assert_called_with(api_key=value)

            a.button[0].click().run()
            self.assertFalse(a.exception)
            self.assertEqual(a.text_input[0].value, "")
            self.assertEqual(sdk.call_count, 2)
            b.run()
            sdk.assert_called_with(api_key="fake-visitor-B")

            a.text_input[0].set_value("fake-visitor-A-replacement")
            a.button[0].click().run()
            self.assertFalse(a.exception)
            self.assertEqual(
                [c.kwargs["api_key"] for c in sdk.call_args_list],
                ["fake-visitor-A", "fake-visitor-B", "fake-visitor-B", "fake-visitor-A-replacement"],
            )
            self.assertEqual(os.environ["OPENAI_API_KEY"], env_key)

    def test_missing_key_and_provider_error(self):
        with patch("core.llm_client.OpenAI") as sdk:
            with self.assertRaises(ValueError):
                chat_complete("mock", 0, [], api_key="")
            sdk.assert_not_called()
            sdk.side_effect = RuntimeError("provider response with fake key fragment")
            response = chat_complete("mock", 0, [], api_key="fake-visitor-A")
            self.assertNotIn("fake key", response)

    def test_all_web_model_and_embedding_calls_explicitly_supply_key(self):
        key_users = {
            "build_rag_ctx_and_log", "build_vectorstore", "OpenAIEmbeddings", "OpenAI",
            "chat_complete", "extract_variables", "run_with_role", "run_no_role",
            "_extract_purpose", "extract_agent_and_purpose", "generate_role",
            "refine_query_with_llm", "load_or_propose_schema", "_llm_propose_schema_text",
        }
        for name in ("app.py", "core/rag.py", "core/orchestrator.py", "core/llm_client.py",
                     "core/query_refiner.py", "core/dyn_schema.py", "core/variable_agent.py"):
            source = (ROOT / name).read_text(encoding="utf-8")
            self.assertNotIn("OPENAI_API_KEY", source)
            for node in ast.walk(ast.parse(source)):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in key_users:
                    self.assertTrue(any(k.arg == "api_key" for k in node.keywords), (name, node.lineno))


if __name__ == "__main__":
    unittest.main()
