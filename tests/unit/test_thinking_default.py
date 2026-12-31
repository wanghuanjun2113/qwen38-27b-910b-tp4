"""Compare the actual chat template and the engine's reasoning state."""

import os
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

from qweninfer.api.protocol import chat_options, validate
from qweninfer.api.server import MODEL, Service, prepare_tools
from qweninfer.models.qwen38.frontend import Frontend

CHAT = "/v1/chat/completions"
MESSAGES = [{"role": "user", "content": "What is 17 + 25?"}]
TOOLS = [
    {
        "type": "function",
        "function": {"name": "calculate", "parameters": {"type": "object"}},
    }
]


class ThinkingDefault(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.front = Frontend(Path(os.environ.get("MODEL_DIR", "/model")))
        cls.services = {
            mode: Service(
                SimpleNamespace(pages=1025, width=32, chunk=1024, enable_thinking=mode),
                None,
                cls.front,
            )
            for mode in (False, True)
        }

    def test_template_and_parser_resolve_the_same_mode(self):
        for default, service in self.services.items():
            for kind in (
                {},
                {"tools": TOOLS},
                {"tools": TOOLS, "tool_choice": "required"},
                {"response_format": {"type": "json_object"}},
            ):
                for params, expected in (
                    ({}, default),
                    ({"thinking_token_budget": 7}, default),
                    ({"include_reasoning": True}, default),
                    ({"enable_reasoning_parser": True}, default),
                    ({"chat_template_kwargs": {"preserve_thinking": True}}, default),
                    ({"chat_template_kwargs": {"enable_thinking": True}}, True),
                    ({"chat_template_kwargs": {"enable_thinking": False}}, False),
                    ({"chat_template_kwargs": {"reasoning_effort": "low"}}, True),
                    ({"reasoning_effort": "none"}, False),
                    ({"reasoning_effort": "low", "include_reasoning": False}, True),
                    ({"reasoning_effort": "high"}, True),
                ):
                    with self.subTest(default=default, kind=kind, params=params):
                        body = dict(messages=MESSAGES, **kind, **params)
                        saved = deepcopy(body)
                        validate(body, CHAT, MODEL)
                        wire = chat_options(body)
                        reference = dict(
                            wire,
                            chat_template_kwargs={
                                **wire.get("chat_template_kwargs", {}),
                                "enable_thinking": expected,
                            },
                        )
                        ids, _, policy, _, thinking = service.prepare(wire)
                        self.assertEqual(ids, prepare_tools(self.front, reference)[0])
                        self.assertIs(thinking, expected)
                        if policy is not None:
                            self.assertIs(policy.thinking, expected)
                        self.assertEqual(body, saved)

    def test_top_level_switch_overrides_other_settings(self):
        for default, service in self.services.items():
            for enabled in (False, True):
                for effort in (None, "none", "low"):
                    for template in (
                        {},
                        {"enable_thinking": not enabled},
                        {"enable_thinking": not enabled, "reasoning_effort": "medium"},
                    ):
                        body = dict(
                            messages=MESSAGES,
                            enable_thinking=enabled,
                            chat_template_kwargs=template,
                        )
                        if effort is not None:
                            body["reasoning_effort"] = effort
                        with self.subTest(
                            default=default,
                            enabled=enabled,
                            effort=effort,
                            template=template,
                        ):
                            saved = deepcopy(body)
                            validate(body, CHAT, MODEL)
                            wire = chat_options(body)
                            ids, _, _, _, thinking = service.prepare(wire)
                            self.assertIs(thinking, enabled)
                            resolved = {"enable_thinking": enabled}
                            if enabled and (
                                effort == "low" or "reasoning_effort" in template
                            ):
                                resolved["reasoning_effort"] = (
                                    "low" if effort == "low" else "medium"
                                )
                            self.assertEqual(
                                ids,
                                self.front.prompt(
                                    dict(
                                        messages=MESSAGES, chat_template_kwargs=resolved
                                    )
                                )[0],
                            )
                            self.assertEqual(body, saved)

    def test_top_level_switch_rejects_invalid_values_and_wrong_endpoint(self):
        for value in (None, 0, 1, "false", [], {}):
            with self.assertRaises(ValueError):
                validate(dict(messages=MESSAGES, enable_thinking=value), CHAT, MODEL)
        for other in (
            {"reasoning_effort": "invalid"},
            {"chat_template_kwargs": {"enable_thinking": 1}},
            {"chat_template_kwargs": {"reasoning_effort": "none"}},
        ):
            with self.assertRaises(ValueError):
                validate(
                    dict(messages=MESSAGES, enable_thinking=True, **other), CHAT, MODEL
                )
        for endpoint in ("/v1/completions", "/tokenize"):
            with self.assertRaises(ValueError):
                validate(dict(prompt=[1], enable_thinking=True), endpoint, MODEL)

    def test_no_generation_prompt_and_plain_completions(self):
        for service in self.services.values():
            tokens, _, _, _, thinking = service.prepare(
                {"messages": MESSAGES, "add_generation_prompt": False}
            )
            self.assertFalse(thinking)
            self.assertFalse(
                self.front.tokens.decode(tokens, skip_special_tokens=False).endswith(
                    "<think>\n"
                )
            )
            ids, _, _, _, thinking = service.prepare({"prompt": [3, 4, 5]})
            self.assertEqual(ids, [3, 4, 5])
            self.assertFalse(thinking)

    def test_mixed_requests_do_not_leak_overrides(self):
        for default, service in self.services.items():
            before = service.prepare({"messages": MESSAGES})
            other = service.prepare(
                {
                    "messages": MESSAGES,
                    "chat_template_kwargs": {"enable_thinking": not default},
                }
            )
            after = service.prepare({"messages": MESSAGES})
            self.assertEqual(before[0], after[0])
            self.assertNotEqual(before[0], other[0])
            self.assertIs(after[-1], default)
