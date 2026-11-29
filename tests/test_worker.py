"""Which Langfuse turns the worker hands to the dreamer."""
import contextlib
import io
import json
import logging
import os
import sys
import unittest
from unittest import mock

import env_fixture  # noqa: F401

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "dreamer"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "service"))
import jsonlog  # noqa: E402
import worker  # noqa: E402


def row(**md):
    meta = {"amul.schema_version": "turn.v1", "amul.service": "amul-oan-api", "amul.persona": "farmer",
            "amul.outcome": "success", "amul.pipeline": "webapp", "amul.farmer_id": "9876543210", **md}
    return {"id": "t1", "timestamp": "2026-11-04T10:00:00Z", "sessionId": "s1", "userId": "9876543210",
            "input": "my cow has fever", "output": "give it water", "metadata": meta}


class EligibleTest(unittest.TestCase):
    def test_farmer_turn_is_kept(self):
        self.assertEqual(worker.eligible(row())[0], "9876543210")

    def test_rejected_turns(self):
        for md in ({"amul.persona": "doctor"}, {"amul.outcome": "moderation_rejected"},
                   {"amul.pipeline": "telephony"}, {"amul.farmer_id": None}, {"amul.farmer_id": "1111111111"}):
            self.assertIsNone(worker.eligible(row(**md)), md)
        other_user = row()
        other_user["userId"] = "9123456780"
        self.assertIsNone(worker.eligible(other_user))

    def test_int_farmer_id_as_langfuse_stores_it(self):
        self.assertEqual(worker.eligible(row(**{"amul.farmer_id": 9876543210}))[0], "9876543210")

    def test_signed_in_voice_is_kept(self):
        self.assertIsNotNone(worker.eligible(row(**{"amul.pipeline": "telephony", "amul.signed_in": True})))


class AllowlistTest(unittest.TestCase):
    def run_cycle(self, allowlist, rows):
        dream = mock.Mock(return_value=0)
        with mock.patch.object(worker, "ALLOWLIST", allowlist), \
                mock.patch.object(worker, "read_mark", return_value=None), \
                mock.patch.object(worker, "write_mark"), \
                mock.patch.object(worker.lf, "LangfuseRO") as ro, \
                mock.patch.object(worker.dreamer, "dream", dream), \
                contextlib.redirect_stdout(io.StringIO()):
            # Langfuse's userId filter is an exact match.
            ro.return_value.traces.side_effect = lambda start, stop, **kw: [
                r for r in rows if "userId" not in kw or r["userId"] == kw["userId"]]
            worker.cycle()
        return ro.return_value.traces, dream

    def test_empty_list_reads_and_writes_nothing(self):
        traces, dream = self.run_cycle(set(), [row()])
        traces.assert_not_called()
        dream.assert_not_called()

    def test_list_is_read_per_farmer(self):
        traces, dream = self.run_cycle({"9876543210"}, [row()])
        self.assertEqual({c.kwargs["userId"][-10:] for c in traces.call_args_list}, {"9876543210"})
        self.assertEqual(list(dream.call_args.args[0]), ["9876543210"])

    def test_listed_farmer_is_found_under_every_user_id_form(self):
        for user_id in ("9876543210", "+919876543210", "919876543210"):
            rec = row()
            rec["userId"] = user_id
            _, dream = self.run_cycle({"9876543210"}, [rec])
            self.assertEqual(list(dream.call_args.args[0]), ["9876543210"], user_id)

    def test_row_outside_the_list_is_dropped_even_if_langfuse_returns_it(self):
        with mock.patch.object(worker, "read_turns", return_value=[row()]):
            _, dream = self.run_cycle({"9123456780"}, [])
        dream.assert_not_called()

    def test_list_parsing(self):
        self.assertEqual(worker._parse_allowlist(""), set())
        self.assertEqual(worker._parse_allowlist(" , all"), set())
        self.assertEqual(worker._parse_allowlist("*"), {"*"})
        self.assertEqual(worker._parse_allowlist("+91 98765 43210,9123456780"), {"9876543210", "9123456780"})

    def test_star_is_everyone(self):
        traces, dream = self.run_cycle({"*"}, [row()])
        self.assertNotIn("userId", traces.call_args.kwargs)
        self.assertEqual(list(dream.call_args.args[0]), ["9876543210"])


class QuietLogTest(unittest.TestCase):
    """The log is JSON lines with counts and error classes only: no farmer id, no text."""

    def run_cycle(self, dream, level=logging.WARNING, log_content=False):
        out = io.StringIO()
        handler = logging.StreamHandler(out)
        handler.setFormatter(jsonlog.JsonFormatter("amul-memory-worker"))
        root = logging.getLogger()
        saved = root.handlers[:], root.level
        root.handlers[:] = [handler]
        root.setLevel(level)
        try:
            with mock.patch.object(worker, "LOG_CONTENT", log_content), \
                    mock.patch.object(worker, "ALLOWLIST", {"*"}), \
                    mock.patch.object(worker, "read_mark", return_value=None), \
                    mock.patch.object(worker, "write_mark"), \
                    mock.patch.object(worker.lf, "LangfuseRO") as ro, \
                    mock.patch.object(worker.dreamer, "dream", side_effect=dream), \
                    contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                ro.return_value.traces.return_value = [row()]
                worker.cycle()
        finally:
            root.handlers[:] = saved[0]
            root.setLevel(saved[1])
        return out.getvalue()

    @staticmethod
    def chatty(queues, args):
        print("headline: cow Gauri got Ceftriaxone")
        print("note: farmer worried", file=sys.stderr)
        return 1

    def test_healthy_cycle_is_silent_at_warning(self):
        self.assertEqual(self.run_cycle(self.chatty), "")

    def test_info_keeps_counts_only(self):
        log = self.run_cycle(self.chatty, level=logging.DEBUG)
        events = [json.loads(line) for line in log.splitlines()]
        self.assertEqual([e["event"] for e in events], ["farmer_done", "cycle_done"])
        self.assertEqual((events[1]["level"], events[1]["ok"], events[1]["written"]), ("info", 1, 1))
        for word in ("Gauri", "worried", "3210"):
            self.assertNotIn(word, log)

    def test_failed_farmer_is_one_warning_without_text_or_id(self):
        def dream(queues, args):
            raise ValueError("LLM said: cow Gauri got Ceftriaxone, farmer 9876543210")
        log = self.run_cycle(dream)
        events = [json.loads(line) for line in log.splitlines()]
        self.assertEqual([(e["event"], e["level"]) for e in events],
                         [("farmer_failed", "warn"), ("cycle_done", "warn")])
        self.assertEqual(events[0]["error_type"], "ValueError")
        self.assertEqual(events[1]["failed"], 1)
        for word in ("Gauri", "3210", "Traceback"):
            self.assertNotIn(word, log)

    def test_slow_cycle_warns(self):
        with mock.patch.object(worker, "SLOW_CYCLE", -1):
            log = self.run_cycle(self.chatty)
        self.assertEqual([json.loads(line)["event"] for line in log.splitlines()], ["cycle_slow"])

    def test_content_log_needs_debug(self):
        self.assertIn("Gauri", self.run_cycle(self.chatty, level=logging.DEBUG, log_content=True))
        self.assertNotIn("Gauri", self.run_cycle(self.chatty, log_content=True))


if __name__ == "__main__":
    unittest.main()
