import copy
import json
import random
import unittest

from helpers import SYSTEM, anthropic_request, openai_request, with_date
from sova_prefix_stabilizer import Rules, find_volatile_spans, missing_text, render, stabilize
from sova_prefix_stabilizer.simulate import generate_sessions, to_anthropic, to_openai
from sova_prefix_stabilizer.stabilize import _strings

OFF = Rules(sort_tools=False, canonical_tool_json=False, hoist=False, move_volatile_system=False,
            normalize_whitespace=False)


def edge_requests():
    """Requests in both formats, including the edge cases."""
    image_part = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
    image_block = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}
    out = [
        ("openai", openai_request()),
        ("openai", openai_request(last="user")),
        ("openai", openai_request(system=None)),
        ("openai", openai_request(tools=None)),
        ("openai", openai_request(tools=())),
        ("openai", {"model": "m", "messages": []}),
        ("openai", {"model": "m", "messages": [{"role": "system", "content": SYSTEM}]}),
        ("openai", {"model": "m"}),
        ("openai", {"model": "m", "messages": [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
            {"role": "user", "content": [{"type": "text", "text": "What is this?"}, image_part]}]}),
        ("openai", {"model": "m", "messages": [
            {"role": "system", "content": "Current date: 2026-12-12"},
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": ""}]}),
        ("anthropic", anthropic_request()),
        ("anthropic", anthropic_request(as_blocks=True)),
        ("anthropic", anthropic_request(prefill=True)),
        ("anthropic", anthropic_request(system=None)),
        ("anthropic", anthropic_request(tools=None)),
        ("anthropic", {"model": "m", "system": SYSTEM, "messages": []}),
        ("anthropic", {"model": "m", "system": [
            {"type": "text", "text": "Stable rules."},
            {"type": "text", "text": "Current date: 2026-12-12", "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": [image_block]}]}),
    ]
    for call in generate_sessions(seed=7, sessions=1)[:6]:
        out += [("openai", to_openai(call)), ("anthropic", to_anthropic(call))]
    return out


def turn_view(request):
    return [message.get("role") for message in request.get("messages", [])]


class TransformTests(unittest.TestCase):
    def test_openai_moves_volatile_lines_to_latest_user_turn(self):
        request = openai_request()
        before = copy.deepcopy(request)
        out, report = stabilize(request, provider="openai")
        self.assertEqual(request, before, "input must not change")
        system = out["messages"][0]["content"]
        self.assertNotIn("2026-12-12T10:00:03Z", system)
        self.assertNotIn("Session ID", system)
        self.assertNotIn("abc1234", system)
        self.assertIn("Read files before you edit them.\nRun the tests you touched.", system)
        user = out["messages"][1]["content"]
        self.assertTrue(user.startswith("Fix the cache trim bug.\n\n<context_update>"))
        self.assertIn("Current date: 2026-12-12T10:00:03Z", user)
        self.assertEqual([m["kind"] for m in report.moved], ["labelled_line", "env_block", "git_status"])
        self.assertTrue(all(m["from"] == "messages[0]" and m["to"] == "messages[1]" for m in report.moved))

    def test_tools_are_sorted_and_canonical(self):
        out, report = stabilize(openai_request(reverse=("grep",)), provider="openai")
        self.assertEqual([t["function"]["name"] for t in out["tools"]], ["grep", "read_file", "run_shell"])
        self.assertEqual(report.tool_order["before"], ["read_file", "grep", "run_shell"])
        for tool in out["tools"]:
            text = json.dumps(tool)
            self.assertEqual(text, json.dumps(tool, sort_keys=True))
        self.assertEqual(list(out)[:3], ["model", "tools", "messages"])

    def test_shuffled_tools_and_new_dates_give_identical_stable_prefix(self):
        for provider, build in (("openai", openai_request), ("anthropic", anthropic_request)):
            names = ["read_file", "grep", "run_shell", "edit_file", "list_dir"]
            prefixes = set()
            for seed in range(5):
                order = names[:]
                random.Random(seed).shuffle(order)
                request = with_date(build(tools=order, reverse=tuple(order[:seed % 3])),
                                    f"2026-12-1{seed}T0{seed}:00:00Z", provider)
                out, _ = stabilize(request, provider=provider)
                rendered = render(out, provider=provider)
                first_message = next(s for s in rendered.segments if s[2].startswith("messages")
                                     and not (provider == "openai" and s[2] == "messages[0]"))
                prefixes.add(rendered.text[:first_message[0]])
            with self.subTest(provider=provider):
                self.assertEqual(len(prefixes), 1)

    def test_anthropic_tool_result_turn_gets_a_text_block(self):
        out, report = stabilize(anthropic_request(as_blocks=True), provider="anthropic")
        last = out["messages"][-1]["content"]
        self.assertEqual(last[0]["type"], "tool_result")
        self.assertEqual(last[-1]["type"], "text")
        self.assertIn("Session ID: 3f2a8c1e", last[-1]["text"])
        self.assertEqual(report.moved[0]["to"], "messages[2].content[1]")
        self.assertEqual(out["system"][0]["cache_control"], {"type": "ephemeral"})

    def test_anthropic_cache_control_follows_the_last_tool(self):
        out, report = stabilize(anthropic_request(tools=("run_shell", "grep", "read_file")), provider="anthropic")
        self.assertEqual([t["name"] for t in out["tools"]], ["grep", "read_file", "run_shell"])
        self.assertEqual([("cache_control" in t) for t in out["tools"]], [False, False, True])
        self.assertTrue(any("cache_control moved" in note for note in report.notes))

    def test_emptied_system_block_is_removed_and_its_marker_kept(self):
        request = {"model": "m", "system": [
            {"type": "text", "text": "Stable rules."},
            {"type": "text", "text": "Current date: 2026-12-12", "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": "hi"}]}
        out, report = stabilize(request, provider="anthropic")
        self.assertEqual(out["system"], [{"type": "text", "text": "Stable rules.",
                                          "cache_control": {"type": "ephemeral"}}])
        self.assertEqual(report.removed_empty, ["system[1]"])
        self.assertIn("Current date: 2026-12-12", out["messages"][0]["content"])

    def test_emptied_openai_system_message_is_removed(self):
        request = {"model": "m", "messages": [
            {"role": "system", "content": "Current date: 2026-12-12"},
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "hi"}]}
        out, report = stabilize(request, provider="openai")
        self.assertEqual(turn_view(out), ["system", "user"])
        self.assertEqual(report.removed_empty, ["messages[0]"])
        self.assertEqual(report.moved[0]["to"], "messages[1]")

    def test_tail_placement(self):
        out, report = stabilize(openai_request(), provider="openai", rules=Rules(placement="tail"))
        self.assertEqual(turn_view(out), ["system", "user", "assistant", "tool", "user"])
        self.assertTrue(out["messages"][-1]["content"].startswith("<context_update>"))
        self.assertEqual(out["messages"][1]["content"], "Fix the cache trim bug.")
        self.assertTrue(any("added a user turn" in note for note in report.notes))
        out, _ = stabilize(anthropic_request(prefill=True), provider="anthropic", rules={"placement": "tail"})
        self.assertEqual(out["messages"][-1], {"role": "assistant", "content": "Here is"})
        self.assertEqual(out["messages"][-2]["content"][-1]["type"], "text")

    def test_no_user_turn_leaves_volatile_lines_in_place(self):
        for provider, request in (("openai", {"model": "m", "messages": [{"role": "system", "content": SYSTEM}]}),
                                  ("anthropic", {"model": "m", "system": SYSTEM, "messages": []})):
            out, report = stabilize(request, provider=provider)
            with self.subTest(provider=provider):
                self.assertIn("Current date: 2026-12-12T10:00:03Z", json.dumps(out))
                self.assertEqual(report.moved, [])
                self.assertTrue(any("left in place" in note for note in report.notes))

    def test_each_transform_can_be_switched_off(self):
        request = openai_request(tools=("run_shell", "grep"), reverse=("grep",))
        out, report = stabilize(request, provider="openai", rules=OFF)
        self.assertEqual(out, request)
        self.assertEqual(list(out), list(request))
        self.assertFalse(report.changed)
        cases = {
            "sort_tools": lambda o: [t["function"]["name"] for t in o["tools"]] == ["grep", "run_shell"],
            "canonical_tool_json": lambda o: list(o["tools"][1]["function"]["parameters"]) == ["properties", "required", "type"],
            "hoist": lambda o: list(o)[:2] == ["model", "tools"],
            "move_volatile_system": lambda o: "Current date" not in o["messages"][0]["content"],
            "normalize_whitespace": lambda o: "them.   " not in o["messages"][0]["content"],
        }
        for name, check in cases.items():
            with self.subTest(transform=name):
                single = Rules(**{**OFF.to_dict(), name: True})
                out, _ = stabilize(request, provider="openai", rules=single)
                self.assertTrue(check(out))

    def test_caller_message_patterns_move_marked_blocks(self):
        rules = Rules(message_patterns=(r"<reminder>[\s\S]*?</reminder>",))
        request = {"model": "m", "messages": [
            {"role": "user", "content": "<reminder>Date: 2026-12-12</reminder>\nFix the bug."},
            {"role": "assistant", "content": "<reminder>kept</reminder> Looking."},
            {"role": "user", "content": "<reminder>only this</reminder>"},
            {"role": "user", "content": "Go on."}]}
        out, report = stabilize(request, provider="openai", rules=rules)
        self.assertEqual(out["messages"][0]["content"], "Fix the bug.")
        self.assertEqual(out["messages"][1]["content"], "<reminder>kept</reminder> Looking.")
        self.assertEqual(out["messages"][2]["content"], "<reminder>only this</reminder>")
        self.assertIn("<reminder>Date: 2026-12-12</reminder>", out["messages"][3]["content"])
        self.assertTrue(any("would empty the turn" in note for note in report.notes))
        again, second = stabilize(out, provider="openai", rules=rules)
        self.assertEqual(again, out)

    def test_bad_arguments(self):
        with self.assertRaises(ValueError):
            stabilize({}, provider="gemini")
        with self.assertRaises(ValueError):
            Rules(placement="middle")
        with self.assertRaises(TypeError):
            stabilize([], provider="openai")
        with self.assertRaises(TypeError):
            stabilize({}, provider="openai", rules="strict")


class PropertyTests(unittest.TestCase):
    def test_deterministic(self):
        for provider, request in edge_requests():
            with self.subTest(provider=provider):
                first = stabilize(request, provider=provider)
                second = stabilize(copy.deepcopy(request), provider=provider)
                self.assertEqual(json.dumps(first[0]), json.dumps(second[0]))
                self.assertEqual(first[1].to_dict(), second[1].to_dict())

    def test_idempotent(self):
        for rules in (Rules(), Rules(placement="tail")):
            for provider, request in edge_requests():
                with self.subTest(provider=provider, placement=rules.placement):
                    once, _ = stabilize(request, provider=provider, rules=rules)
                    twice, report = stabilize(once, provider=provider, rules=rules)
                    self.assertEqual(json.dumps(twice), json.dumps(once))
                    self.assertFalse(report.changed, report.to_dict())

    def test_information_is_preserved(self):
        for rules in (Rules(), Rules(placement="tail")):
            for provider, request in edge_requests():
                with self.subTest(provider=provider, placement=rules.placement):
                    out, report = stabilize(request, provider=provider, rules=rules)
                    self.assertEqual(missing_text(request, out, report), [])
                    output = "\n".join(_strings(out))
                    for text in _strings(request):
                        for span in find_volatile_spans(text):
                            self.assertIn(span.text, output)

    def test_turns_are_never_reordered(self):
        for provider, request in edge_requests():
            with self.subTest(provider=provider):
                out, report = stabilize(request, provider=provider)
                removed = {int(p.split("[")[1].rstrip("]")) for p in report.removed_empty if p.startswith("messages")}
                kept = [m for i, m in enumerate(request.get("messages", [])) if i not in removed]
                self.assertEqual(turn_view({"messages": kept}), turn_view(out))
                targets = {m["to"].split(".")[0] for m in report.moved}
                for index, (old, new) in enumerate(zip(kept, out.get("messages", []))):
                    if f"messages[{index}]" in targets or old.get("role") in ("system", "developer"):
                        continue
                    self.assertEqual(old, new)


if __name__ == "__main__":
    unittest.main()
