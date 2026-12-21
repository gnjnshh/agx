"""Regression tests for Remy split-turn hydration, MCP relay/cancel guards, and subagent prompt rules."""

from __future__ import annotations

import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import agx_cli as ga  # noqa: E402
import interactive_support as isup  # noqa: E402
import mcp_relay_agent as mra  # noqa: E402
import mcp_server as ms  # noqa: E402


class RemyHydrationTests(unittest.TestCase):
    def _make_turn(
        self,
        req_id: str,
        resp_id: str,
        user_text: str = "",
        assistant_text: str = "",
        thoughts: list[str] | None = None,
        prompts: list[dict] | None = None,
    ) -> dict:
        return {
            "requestId": req_id,
            "responseId": resp_id,
            "user_text": user_text,
            "assistant_text": assistant_text,
            "display_text": assistant_text,
            "thoughts": list(thoughts or []),
            "interactive_prompts": list(prompts or []),
        }

    def test_remy_split_turn_midflight_promotes_unsolicited_turn_and_overwrites_ids(self) -> None:
        t1 = self._make_turn("r_1", "rc_1", "OpenHack vs RTEX", "Working on it...")
        t2_empty = self._make_turn("r_2", "rc_2", "Give final breakdown", "", thoughts=["Tracking subagents"])
        t3_done = self._make_turn("r_3", "rc_3", "", "Final 19k breakdown report", thoughts=["Drafting report"])

        poll_calls = 0

        def fake_fetch(cid, state, cookie_str, *, limit=3, timeout=15):
            nonlocal poll_calls
            poll_calls += 1
            self.assertGreaterEqual(limit, 8)
            if poll_calls == 1:
                return [t1, t2_empty]
            return [t1, t2_empty, t3_done]

        summary = {
            "conversationId": "c_remy",
            "requestId": "r_2",
            "responseId": "rc_2",
            "text": "",
            "phases": ["STREAMING"],
            "errors": [],
            "thoughts": [],
            "interactive_prompts": [],
        }
        state: dict = {"last_conversation": {"conversationId": "c_remy", "parentRequestId": "r_2", "parentResponseId": "rc_2"}}
        frames: list[dict] = []

        with (
            mock.patch.object(isup, "fetch_conversation_turns", side_effect=fake_fetch),
            mock.patch.object(ga, "_persist_state_for_target") as persist_mock,
            mock.patch("time.sleep", return_value=None),
        ):
            out = isup.hydrate_summary_interactive_prompts(
                summary,
                state,
                "cookie=1",
                persist_conversation=True,
                wait_for_completion_seconds=30.0,
                on_frame=lambda snap, _raw: frames.append(snap),
            )

        self.assertEqual(poll_calls, 2)
        self.assertEqual(out["text"], "Final 19k breakdown report")
        self.assertEqual(out["display_text"], "Final 19k breakdown report")
        self.assertEqual(out["requestId"], "r_3")
        self.assertEqual(out["responseId"], "rc_3")
        self.assertEqual(out["phases"][-1], "COMPLETED")
        self.assertEqual(out["thoughts"], ["Tracking subagents", "Drafting report"])
        self.assertEqual(state["last_conversation"]["parentRequestId"], "r_3")
        self.assertEqual(state["last_conversation"]["parentResponseId"], "rc_3")
        persist_mock.assert_called_once()
        # First midflight frame must not leak visible text prematurely
        self.assertEqual(frames[0]["text"], "")
        self.assertEqual(frames[0]["phase"], "STREAMING")
        # Final promoted frame carries the completed answer
        self.assertEqual(frames[-1]["text"], "Final 19k breakdown report")
        self.assertEqual(frames[-1]["phase"], "COMPLETED")

    def test_remy_split_turn_persist_false_does_not_touch_disk_state(self) -> None:
        t2_empty = self._make_turn("r_2", "rc_2", "Follow-up", "")
        t3_done = self._make_turn("r_3", "rc_3", "", "Complete answer")
        summary = {
            "conversationId": "c_remy",
            "requestId": "r_2",
            "responseId": "rc_2",
            "text": "",
            "phases": ["COMPLETED"],
            "errors": [],
            "thoughts": [],
            "interactive_prompts": [],
        }
        state: dict = {"last_conversation": {"conversationId": "c_old", "parentRequestId": "r_old", "parentResponseId": "rc_old"}}

        with (
            mock.patch.object(isup, "fetch_conversation_turns", return_value=[t2_empty, t3_done]),
            mock.patch.object(ga, "_persist_state_for_target") as persist_mock,
        ):
            out = isup.hydrate_summary_interactive_prompts(
                summary,
                state,
                "cookie=1",
                persist_conversation=False,
                wait_for_completion_seconds=0.0,
            )

        self.assertEqual(out["text"], "Complete answer")
        self.assertEqual(out["requestId"], "r_3")
        self.assertEqual(out["responseId"], "rc_3")
        persist_mock.assert_not_called()
        self.assertEqual(state["last_conversation"]["conversationId"], "c_old")

    def test_handed_off_empty_turn_polls_until_unsolicited_turn_arrives(self) -> None:
        t2_empty = self._make_turn("r_2", "rc_2", "Run research", "")
        t3_done = self._make_turn("r_3", "rc_3", "", "Handed off result")
        calls = 0

        def fake_fetch(cid, state, cookie_str, *, limit=3, timeout=15):
            nonlocal calls
            calls += 1
            return [t2_empty] if calls == 1 else [t2_empty, t3_done]

        summary = {
            "conversationId": "c_ho",
            "requestId": "r_2",
            "responseId": "rc_2",
            "text": "",
            "phases": ["HANDED_OFF"],
            "errors": [],
            "thoughts": [],
            "interactive_prompts": [],
        }

        with (
            mock.patch.object(isup, "fetch_conversation_turns", side_effect=fake_fetch),
            mock.patch("time.sleep", return_value=None),
        ):
            out = isup.hydrate_summary_interactive_prompts(
                summary,
                {},
                "cookie=1",
                persist_conversation=False,
                wait_for_completion_seconds=30.0,
            )

        self.assertEqual(calls, 2)
        self.assertEqual(out["text"], "Handed off result")
        self.assertEqual(out["requestId"], "r_3")
        self.assertEqual(out["responseId"], "rc_3")
        self.assertEqual(out["phases"][-1], "COMPLETED")

    def test_multi_hop_unsolicited_chain_and_thought_merge(self) -> None:
        t2 = self._make_turn("r_2", "rc_2", "Prompt", "", thoughts=["t2"])
        t3 = self._make_turn("r_3", "rc_3", "", "", thoughts=["t3"])
        t4 = self._make_turn("r_4", "rc_4", "", "Final hop 4", thoughts=["t4"])
        summary = {
            "conversationId": "c_hop",
            "requestId": "r_2",
            "responseId": "rc_2",
            "text": "",
            "phases": ["COMPLETED"],
            "errors": [],
            "thoughts": [],
            "interactive_prompts": [],
        }

        with mock.patch.object(isup, "fetch_conversation_turns", return_value=[t2, t3, t4]):
            out = isup.hydrate_summary_interactive_prompts(
                summary, {}, "cookie=1", persist_conversation=False, wait_for_completion_seconds=0.0
            )

        self.assertEqual(out["text"], "Final hop 4")
        self.assertEqual(out["requestId"], "r_4")
        self.assertEqual(out["responseId"], "rc_4")
        self.assertEqual(out["thoughts"], ["t2", "t3", "t4"])

    def test_strict_user_turn_boundary_blocks_promotion(self) -> None:
        t2_empty = self._make_turn("r_2", "rc_2", "First prompt", "")
        t3_other_user = self._make_turn("r_3", "rc_3", "Unrelated question", "Other answer")
        summary = {
            "conversationId": "c_bound",
            "requestId": "r_2",
            "responseId": "rc_2",
            "text": "",
            "phases": ["COMPLETED"],
            "errors": [],
            "thoughts": [],
            "interactive_prompts": [],
        }

        with mock.patch.object(isup, "fetch_conversation_turns", return_value=[t2_empty, t3_other_user]):
            out = isup.hydrate_summary_interactive_prompts(
                summary, {}, "cookie=1", persist_conversation=False, wait_for_completion_seconds=0.0
            )

        self.assertEqual(out["text"], "")
        self.assertEqual(out["requestId"], "r_2")
        self.assertEqual(out["responseId"], "rc_2")

    def test_blocking_cards_and_generate_widget_invariants(self) -> None:
        card = {"kind": "action_card", "title": "Confirm"}
        # Card on base turn: must NOT promote to later turn
        t2_card = self._make_turn("r_2", "rc_2", "Run cmd", "", prompts=[card])
        t3_later = self._make_turn("r_3", "rc_3", "", "Later text")
        s1 = {
            "conversationId": "c_card",
            "requestId": "r_2",
            "responseId": "rc_2",
            "text": "",
            "phases": ["REQUIRES_CLIENT_ACTION"],
            "errors": [],
            "thoughts": [],
            "interactive_prompts": [],
        }
        with mock.patch.object(isup, "fetch_conversation_turns", return_value=[t2_card, t3_later]):
            out1 = isup.hydrate_summary_interactive_prompts(s1, {}, "cookie=1", persist_conversation=False)
        self.assertEqual(out1["requestId"], "r_2")
        self.assertEqual(out1["responseId"], "rc_2")
        self.assertEqual(out1["interactive_prompts"][0]["kind"], "action_card")

        # Card on unsolicited Turn 3: promotes Turn 3 AND updates IDs
        t2_empty = self._make_turn("r_2", "rc_2", "Run cmd", "")
        t3_card = self._make_turn("r_3", "rc_3", "", "", prompts=[card])
        s2 = {
            "conversationId": "c_card2",
            "requestId": "r_2",
            "responseId": "rc_2",
            "text": "",
            "phases": ["STREAMING"],
            "errors": [],
            "thoughts": [],
            "interactive_prompts": [],
        }
        with mock.patch.object(isup, "fetch_conversation_turns", return_value=[t2_empty, t3_card]):
            out2 = isup.hydrate_summary_interactive_prompts(
                s2, {}, "cookie=1", persist_conversation=False, wait_for_completion_seconds=10.0
            )
        self.assertEqual(out2["requestId"], "r_3")
        self.assertEqual(out2["responseId"], "rc_3")
        self.assertEqual(out2["interactive_prompts"][0]["kind"], "action_card")

        # GenerateWidget on base turn: hydrates base turn without jumping
        gw_stub = "<GenerateWidget>placeholder</GenerateWidget>"
        gw_full = "<div>Hydrated widget</div>"
        t2_gw = self._make_turn("r_2", "rc_2", "Show widget", gw_full)
        s3 = {
            "conversationId": "c_gw",
            "requestId": "r_2",
            "responseId": "rc_2",
            "text": gw_stub,
            "phases": ["COMPLETED"],
            "errors": [],
            "thoughts": [],
            "interactive_prompts": [],
        }
        with mock.patch.object(isup, "fetch_conversation_turns", return_value=[t2_gw, t3_later]):
            out3 = isup.hydrate_summary_interactive_prompts(s3, {}, "cookie=1", persist_conversation=False)
        self.assertEqual(out3["text"], gw_full)
        self.assertEqual(out3["requestId"], "r_2")
        self.assertEqual(out3["responseId"], "rc_2")

    def test_normal_gfe_cutoff_without_split_turn(self) -> None:
        t2_pending = self._make_turn("r_2", "rc_2", "Long query", "", thoughts=["thinking"])
        t2_done = self._make_turn("r_2", "rc_2", "Long query", "Recovered after GFE cutoff", thoughts=["thinking"])
        calls = 0

        def fake_fetch(cid, state, cookie_str, *, limit=3, timeout=15):
            nonlocal calls
            calls += 1
            return [t2_pending] if calls == 1 else [t2_done]

        summary = {
            "conversationId": "c_gfe",
            "requestId": "r_2",
            "responseId": "rc_2",
            "text": "",
            "phases": ["STREAMING"],
            "errors": [],
            "thoughts": [],
            "interactive_prompts": [],
        }
        with (
            mock.patch.object(isup, "fetch_conversation_turns", side_effect=fake_fetch),
            mock.patch("time.sleep", return_value=None),
        ):
            out = isup.hydrate_summary_interactive_prompts(
                summary, {}, "cookie=1", persist_conversation=False, wait_for_completion_seconds=30.0
            )
        self.assertEqual(calls, 2)
        self.assertEqual(out["text"], "Recovered after GFE cutoff")
        self.assertEqual(out["requestId"], "r_2")
        self.assertEqual(out["responseId"], "rc_2")
        self.assertEqual(out["phases"][-1], "COMPLETED")

    def test_promoted_turn_with_empty_response_id_clears_stale_response_id(self) -> None:
        t2_empty = self._make_turn("r_2", "rc_2", "Prompt", "")
        t3_no_resp = self._make_turn("r_3", "", "", "Answer without rc")
        summary = {
            "conversationId": "c_clear",
            "requestId": "r_2",
            "responseId": "rc_2",
            "text": "",
            "phases": ["COMPLETED"],
            "errors": [],
            "thoughts": [],
            "interactive_prompts": [],
        }
        state = {"last_conversation": {"conversationId": "c_clear", "parentRequestId": "r_2", "parentResponseId": "rc_2"}}
        with (
            mock.patch.object(isup, "fetch_conversation_turns", return_value=[t2_empty, t3_no_resp]),
            mock.patch.object(ga, "_persist_state_for_target"),
        ):
            out = isup.hydrate_summary_interactive_prompts(summary, state, "cookie=1", persist_conversation=True)
        self.assertEqual(out["requestId"], "r_3")
        self.assertEqual(out["responseId"], "")
        self.assertEqual(state["last_conversation"]["parentRequestId"], "r_3")
        self.assertEqual(state["last_conversation"]["parentResponseId"], "")


class McpRelayAndCancelGuardTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._orig_base = ga.BASE_DIR
        ga.BASE_DIR = Path(self._tmp.name)

    def tearDown(self) -> None:
        ga.BASE_DIR = self._orig_base
        self._tmp.cleanup()

    def test_task_cancel_does_not_overwrite_completed_task(self) -> None:
        tid = "gt_1797843915_deadbeef"
        task = {
            "task_id": tid,
            "status": "completed",
            "worker_token": "tok_keep",
            "relay_session_key": "sess_a",
            "relay_generation": "gen1",
            "conversation_id": "c_123",
            "parent_request_id": "r_3",
            "parent_response_id": "rc_3",
            "display_text": "Full 19k report",
            "rounds": [{"round": 1, "status": "completed"}],
        }
        with ms._task_flock(tid):
            ms._write_task_unlocked(tid, task)
        with ms._relay_flock("sess_a") as sk:
            rel = ms._read_relay_unlocked(sk)
            rel["last_task_id"] = tid
            rel["context_generation"] = "gen1"
            ms._write_relay_unlocked(sk, rel)

        res = ms._tool_task_cancel({"task_id": tid})
        self.assertTrue(res["already_terminal"])
        self.assertEqual(res["status"], "completed")
        self.assertFalse(res["signal_sent"])

        after = ms._read_task_unlocked(tid)
        self.assertEqual(after["status"], "completed")
        self.assertEqual(after["worker_token"], "tok_keep")
        self.assertEqual(after["display_text"], "Full 19k report")

        rel_after = ms._read_relay_unlocked("sess_a")
        self.assertEqual(rel_after["parent_request_id"], "r_3")
        self.assertEqual(rel_after["parent_response_id"], "rc_3")

    def test_apply_task_to_relay_blocks_stale_and_failed_tasks(self) -> None:
        rel = {
            "last_task_id": "gt_200_newtask1",
            "context_generation": "gen1",
            "conversation_id": "c_1",
            "parent_request_id": "r_new",
            "parent_response_id": "rc_new",
            "turn_count": 2,
            "last_synced_marker": "gt_200_newtask1:1:completed",
        }
        older_task = {
            "task_id": "gt_100_oldtask1",
            "status": "completed",
            "relay_generation": "gen1",
            "conversation_id": "c_1",
            "parent_request_id": "r_old",
            "parent_response_id": "rc_old",
            "rounds": [{"round": 1}],
        }
        failed_current = {
            "task_id": "gt_200_newtask1",
            "status": "failed",
            "relay_generation": "gen1",
            "conversation_id": "c_bad",
            "parent_request_id": "r_bad",
            "parent_response_id": "rc_bad",
            "rounds": [{"round": 1}],
        }
        self.assertFalse(ms._apply_task_to_relay_unlocked(rel, older_task))
        self.assertFalse(ms._apply_task_to_relay_unlocked(rel, failed_current))
        self.assertEqual(rel["parent_request_id"], "r_new")
        self.assertEqual(rel["conversation_id"], "c_1")
        self.assertEqual(rel["turn_count"], 2)

    def test_execute_task_round_stays_completed_if_relay_sync_raises(self) -> None:
        tid = "gt_1797843915_syncfail"
        tok = "tok_123"
        task = {
            "task_id": tid,
            "status": "running",
            "worker_token": tok,
            "relay_session_key": "sess_sync",
            "conversation_id": "c_1",
            "parent_request_id": "r_1",
            "parent_response_id": "rc_1",
            "pending_request": {"prompt": "hi", "model": "neon", "effort": "high", "feature_mode": "remy", "timeout": 60},
            "rounds": [],
        }
        with ms._task_flock(tid):
            ms._write_task_unlocked(tid, task)

        fake_result = {
            "ok": True,
            "cancelled": False,
            "timed_out": False,
            "elapsed": 1.2,
            "summary": {
                "conversationId": "c_1",
                "requestId": "r_2",
                "responseId": "rc_2",
                "text": "Success body",
                "display_text": "Success body",
                "thoughts": [],
                "status_updates": [],
                "interactive_prompts": [],
                "errors": [],
                "modelAttributionName": "Neon (pro)",
                "thinkingLevel": "THINKING_LEVEL_EXTENDED",
            },
            "meta": {"feature_key": "remy"},
        }
        with (
            mock.patch.object(ms, "_load_auth_or_auto_refresh", return_value=({"logged_in": True}, "cookie=1")),
            mock.patch.object(ga, "stream_gemini_turn_pooled", return_value=fake_result),
            mock.patch.object(ms, "_sync_relay_from_completed_task", side_effect=OSError("locked")),
        ):
            rc = ms._execute_task_round(tid, tok, cancel_event=threading.Event())

        self.assertEqual(rc, 0)
        saved = ms._read_task_unlocked(tid)
        self.assertEqual(saved["status"], "completed")
        self.assertEqual(saved["display_text"], "Success body")

    def test_conversation_read_defaults_and_total_chars(self) -> None:
        long_text = "x" * 10000
        fake_resolved = {
            "conversation_id": "c_read",
            "title": "Demo",
            "source": "direct_id",
            "parent_request_id": "r_1",
            "parent_response_id": "rc_1",
            "turns": [
                {
                    "requestId": "r_1",
                    "responseId": "rc_1",
                    "user_text": "u",
                    "assistant_text": long_text,
                    "display_text": long_text,
                    "interactive_prompts": [],
                }
            ],
        }
        with (
            mock.patch.object(ms, "_load_auth_or_auto_refresh", return_value=({"logged_in": True}, "cookie=1")),
            mock.patch.object(isup, "resolve_conversation_target", return_value=fake_resolved),
        ):
            res = ms._tool_conversation_read({"conversation": "c_read"})
        t0 = res["turns"][0]
        self.assertEqual(t0["assistant_total_chars"], 10000)
        self.assertFalse(t0["assistant_truncated"])
        self.assertEqual(len(t0["assistant_text"]), 10000)

        schema = next(t for t in ms.TOOL_DEFINITIONS if t["name"] == "agx_conversation_read")
        prop = schema["inputSchema"]["properties"]["max_chars_per_turn"]
        self.assertEqual(prop["default"], 16000)
        self.assertEqual(prop["maximum"], 60000)

    def test_public_task_view_truncation_hint_and_relay_receipt(self) -> None:
        big = "a" * 20000
        task = {
            "task_id": "gt_1797843915_bigtext1",
            "status": "completed",
            "conversation_id": "c_big",
            "pending_request": {"model": "neon", "effort": "high", "feature_mode": "remy"},
            "display_text": big,
            "rounds": [],
        }
        view = ms._public_task_view(task, max_text_chars=16000)
        self.assertTrue(view["text_truncated"])
        self.assertIn("agx_task_status(task_id='gt_1797843915_bigtext1', wait_seconds=0, max_text_chars=60000)", view["display_text"])
        self.assertNotIn("agx_conversation_read", view["display_text"])
        self.assertIn("[AGX-RELAY-RECEIPT | model=neon | effort=high | task_id=gt_1797843915_bigtext1 | remote_conv=c_big]", view["relay_receipt"])

        relay_schema = next(t for t in ms.TOOL_DEFINITIONS if t["name"] == "agx_relay_chat")
        self.assertIn("max_text_chars", relay_schema["inputSchema"]["properties"])
        self.assertIn("45", relay_schema["description"])

    def test_subagent_body_has_loop_guards_and_preserves_pr21_receipt(self) -> None:
        body_agy = mra._build_subagent_body("neon", "high", "Neon (High)", target="antigravity")
        self.assertIn('"max_text_chars": 60000', body_agy)
        self.assertIn('call_mcp_tool(ServerName="agx-relay_gemini", ToolName="agx_task_status"', body_agy)
        self.assertIn('"max_chars_per_turn": 60000', body_agy)
        self.assertIn("Truncation Recovery", body_agy)
        self.assertIn("No Cancel-and-Resend", body_agy)
        self.assertIn("Remy Async Preamble", body_agy)
        self.assertIn("NO SILENT FALLBACK", body_agy)
        self.assertIn("AGX-RELAY-RECEIPT", body_agy)

        body_claude = mra._build_subagent_body("neon", "high", "Neon (High)", target="claude")
        self.assertIn("max_text_chars=60000", body_claude)
        self.assertIn("max_chars_per_turn=60000", body_claude)
        self.assertIn("Truncation Recovery", body_claude)
        self.assertIn("No Cancel-and-Resend", body_claude)
        self.assertIn("NO SILENT FALLBACK", body_claude)
        self.assertIn("AGX-RELAY-RECEIPT", body_claude)

    def test_handed_off_thought_only_does_not_emit_on_frame_and_widget_stub_waits(self) -> None:
        t2_empty = {
            "requestId": "r_2",
            "responseId": "rc_2",
            "user_text": "Research",
            "assistant_text": "",
            "display_text": "",
            "thoughts": ["queued"],
            "interactive_prompts": [],
        }
        t3_stub = {
            "requestId": "r_3",
            "responseId": "rc_3",
            "user_text": "",
            "assistant_text": "<GenerateWidget>stub</GenerateWidget>",
            "display_text": "<GenerateWidget>stub</GenerateWidget>",
            "thoughts": ["building widget"],
            "interactive_prompts": [],
        }
        t3_hydrated = {
            "requestId": "r_3",
            "responseId": "rc_3",
            "user_text": "",
            "assistant_text": "<div>Ready</div>",
            "display_text": "<div>Ready</div>",
            "thoughts": ["done"],
            "interactive_prompts": [],
        }
        t4_trailing_empty = {
            "requestId": "r_4",
            "responseId": "rc_4",
            "user_text": "",
            "assistant_text": "",
            "display_text": "",
            "thoughts": ["should not leak"],
            "interactive_prompts": [],
        }
        calls = 0

        def fake_fetch(cid, state, cookie_str, *, limit=3, timeout=15):
            nonlocal calls
            calls += 1
            if calls == 1:
                return [t2_empty, t3_stub]
            return [t2_empty, t3_hydrated, t4_trailing_empty]

        summary = {
            "conversationId": "c_ho_guard",
            "requestId": "r_2",
            "responseId": "rc_2",
            "text": "",
            "phases": ["HANDED_OFF"],
            "errors": [],
            "thoughts": [],
            "interactive_prompts": [],
        }
        frames: list[dict] = []
        with (
            mock.patch.object(isup, "fetch_conversation_turns", side_effect=fake_fetch),
            mock.patch("time.sleep", return_value=None),
        ):
            out = isup.hydrate_summary_interactive_prompts(
                summary,
                {},
                "cookie=1",
                persist_conversation=False,
                wait_for_completion_seconds=30.0,
                on_frame=lambda snap, _raw: frames.append(snap),
            )
        self.assertEqual(calls, 2)
        self.assertEqual(out["text"], "<div>Ready</div>")
        self.assertEqual(out["requestId"], "r_3")
        self.assertEqual(out["responseId"], "rc_3")
        self.assertTrue(out.get("_turn_promoted"))
        self.assertNotIn("should not leak", out["thoughts"])
        # No thought-only frame emitted during HANDED_OFF wait; only the completed frame!
        self.assertEqual(len(frames), 1)
        self.assertEqual(frames[0]["phase"], "COMPLETED")
        self.assertEqual(frames[0]["text"], "<div>Ready</div>")

    def test_apply_task_to_relay_enforces_round_monotonicity(self) -> None:
        rel = {
            "last_task_id": "gt_200_same",
            "context_generation": "gen1",
            "conversation_id": "c_1",
            "parent_request_id": "r_round2",
            "parent_response_id": "rc_round2",
            "turn_count": 2,
            "last_synced_marker": "gt_200_same:2:completed",
            "last_synced_rounds": 2,
        }
        stale_round1 = {
            "task_id": "gt_200_same",
            "status": "completed",
            "relay_generation": "gen1",
            "conversation_id": "c_1",
            "parent_request_id": "r_round1",
            "parent_response_id": "rc_round1",
            "rounds": [{"round": 1}],
        }
        self.assertFalse(ms._apply_task_to_relay_unlocked(rel, stale_round1))
        self.assertEqual(rel["parent_request_id"], "r_round2")
        self.assertEqual(rel["turn_count"], 2)


if __name__ == "__main__":
    unittest.main()
