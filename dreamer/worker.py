"""Periodic memory writer. The only state is one high-water mark, kept in Qdrant.

Each cycle reads farmer turns from Langfuse between the mark and now minus
MEMORY_SETTLE_SECONDS (so a conversation in progress is left for the next cycle), runs
the dreamer once per farmer over their new turns, then moves the mark forward. One
worker, one window at a time: no queue, no leases.

A farmer whose run fails is logged and skipped; the mark still advances, so that
window is not retried for them.

Logs are JSON lines (service/jsonlog.py), never with a farmer id or any text. At the
prod level (warning) a healthy cycle prints nothing; a cycle with failed farmers, a
cycle slower than MEMORY_SLOW_CYCLE_SECONDS, a failed farmer and a failed cycle do.

  python worker.py            # loop every MEMORY_SCAN_INTERVAL_SECONDS
  python worker.py --once     # one cycle (cron, manual runs)
  python worker.py --once --dry-run   # decide, write nothing, leave the mark alone
"""
import argparse
import contextlib
import datetime as dt
import io
import logging
import os
import re
import sys
import time
import traceback
import uuid
from types import SimpleNamespace

import requests

import dreamer
import jsonlog
import lf
from runtime_config import qdrant_headers, required

log = logging.getLogger("amul-memory-worker")

QDRANT_URL = required("QDRANT_URL").rstrip("/")
STATE_COLLECTION = os.getenv("MEMORY_WORKER_STATE_COLLECTION", "amul_memory_worker_state")
STATE_POINT = str(uuid.uuid5(uuid.NAMESPACE_URL, "amul-memory-worker:high-water-mark"))
SETTLE = dt.timedelta(seconds=int(os.getenv("MEMORY_SETTLE_SECONDS", str(40 * 60))))
INTERVAL = int(os.getenv("MEMORY_SCAN_INTERVAL_SECONDS", str(30 * 60)))
FIRST_LOOKBACK = dt.timedelta(seconds=int(os.getenv("MEMORY_FIRST_LOOKBACK_SECONDS", str(24 * 3600))))
SLOW_CYCLE = float(os.getenv("MEMORY_SLOW_CYCLE_SECONDS", "1500"))
# Who gets memory written: comma-separated phones, or * for every eligible farmer.
# Empty or unset is nobody.
def _parse_allowlist(value):
    entries = {"*" if p.strip() == "*" else re.sub(r"\D", "", p)[-10:] for p in value.split(",")}
    return entries - {""}


ALLOWLIST = _parse_allowlist(os.getenv("MEMORY_FARMER_ALLOWLIST", ""))
# The bot writes userId as the caller gave it, and Langfuse filters on the exact string.
USER_ID_FORMS = ("{}", "+91{}", "91{}")
# Off: the dreamer's own output (headlines, notes, LLM replies, error text) is discarded,
# and the log keeps only counts. Prod runs with it off. On only counts with LOG_LEVEL=debug
# (dev): content never rides on a warning or error line.
LOG_CONTENT = os.getenv("MEMORY_LOG_CONTENT", "false").strip().lower() in {"1", "true", "yes", "on"}


def _ms(since):
    return int((time.monotonic() - since) * 1000)


def _qdrant(method, path, body=None):
    r = requests.request(method, f"{QDRANT_URL}{path}", json=body, timeout=30,
                         headers=qdrant_headers(f"{QDRANT_URL}{path}"))
    r.raise_for_status()
    return r.json()


def read_mark():
    try:
        got = _qdrant("POST", f"/collections/{STATE_COLLECTION}/points",
                      {"ids": [STATE_POINT], "with_payload": True})["result"]
    except requests.HTTPError as exc:
        if exc.response is not None and exc.response.status_code == 404:
            _qdrant("PUT", f"/collections/{STATE_COLLECTION}", {"vectors": {"size": 1, "distance": "Dot"}})
            return None
        raise
    return dt.datetime.fromisoformat(got[0]["payload"]["mark"]) if got else None


def write_mark(mark):
    _qdrant("PUT", f"/collections/{STATE_COLLECTION}/points?wait=true", {"points": [
        {"id": STATE_POINT, "vector": [0.0], "payload": {"mark": mark.isoformat()}}]})


def _phone(value):
    # Langfuse metadata carries amul.farmer_id as an int, userId as a string.
    digits = re.sub(r"\D", "", str(value)) if isinstance(value, (str, int)) and not isinstance(value, bool) else ""
    return digits[-10:] if len(digits) >= 10 and len(set(digits[-10:])) > 1 else None


def eligible(row):
    """(farmer_id, turn) for a successful farmer turn.v1 trace, else None.

    Voice turns count only when the caller was signed in; the farmer id must match the
    trace's userId.
    """
    md = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    pipeline = md.get("amul.pipeline")
    if (md.get("amul.schema_version") != lf.TURN_SCHEMA_VERSION or md.get("amul.service") != "amul-oan-api"
            or md.get("amul.persona") != "farmer" or md.get("amul.outcome") != "success"
            or pipeline not in ("webapp", "whatsapp", "telephony")):
        return None
    if pipeline == "telephony" and str(md.get("amul.signed_in")).lower() != "true":
        return None
    farmer = _phone(md.get("amul.farmer_id"))
    query, answer = row.get("input"), row.get("output")
    if (not farmer or _phone(row.get("userId")) != farmer
            or not isinstance(query, str) or not query.strip()
            or not isinstance(answer, str) or not answer.strip()):
        return None
    return farmer, {"trace_id": row["id"], "ts": row.get("timestamp"), "session_id": row.get("sessionId"),
                    "query": query.strip(), "answer": answer.strip()}


def read_turns(start, stop):
    """A short list is read farmer by farmer, so Langfuse never scans all of prod for it."""
    reader = lf.LangfuseRO()
    if "*" in ALLOWLIST:
        return reader.traces(start, stop, name=lf.TURN_TRACE_NAME)
    return [row for phone in sorted(ALLOWLIST) for form in USER_ID_FORMS
            for row in reader.traces(start, stop, name=lf.TURN_TRACE_NAME, userId=form.format(phone))]


@contextlib.contextmanager
def _discard():
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        yield


def cycle(dry_run=False):
    began = time.monotonic()
    now = dt.datetime.now(dt.timezone.utc)
    start = read_mark() or now - FIRST_LOOKBACK
    stop = now - SETTLE
    if stop <= start:
        log.info("nothing settled since the mark", extra={"event": "cycle_skipped", "outcome": "success"})
        return
    rows = read_turns(start, stop)
    turns = {}
    for row in rows:
        hit = eligible(row)
        if hit and ("*" in ALLOWLIST or hit[0] in ALLOWLIST):
            turns.setdefault(hit[0], {})[hit[1]["trace_id"]] = hit[1]
    args = SimpleNamespace(dry_run=dry_run, pipeline=False, no_headline_pass=False,
                           no_consolidate=False, no_profile_pass=False)
    content = LOG_CONTENT and log.isEnabledFor(logging.DEBUG)
    failed = total_written = 0
    for farmer, by_id in turns.items():
        ordered = sorted(by_id.values(), key=lambda t: t["ts"] or "")
        sink = contextlib.nullcontext() if content else _discard()
        t0 = time.monotonic()
        try:
            with sink:
                written = dreamer.dream({farmer: dreamer.chunk_turns(ordered)}, args)
            total_written += written
            log.debug("farmer done", extra={"event": "farmer_done", "outcome": "success", "turns": len(ordered),
                                            "written": written, "duration_ms": _ms(t0)})
        except Exception as exc:  # noqa: BLE001 - one farmer must not stop the others
            failed += 1
            if content:
                traceback.print_exc(file=sys.stdout)
            log.warning("farmer skipped: dreamer run failed", extra={
                "event": "farmer_failed", "outcome": "error", "turns": len(ordered), "duration_ms": _ms(t0),
                **jsonlog.error_fields(exc)})
    if not dry_run:
        write_mark(stop)
    duration_ms = _ms(began)
    counts = {"traces": len(rows), "eligible": sum(len(t) for t in turns.values()), "farmers": len(turns),
              "ok": len(turns) - failed, "failed": failed, "written": total_written, "duration_ms": duration_ms}
    log.log(logging.WARNING if failed else logging.INFO,
            "cycle done with failed farmers" if failed else "cycle done",
            extra={"event": "cycle_done", "outcome": "partial" if failed else "success", **counts})
    if duration_ms > SLOW_CYCLE * 1000:
        log.warning("cycle slower than MEMORY_SLOW_CYCLE_SECONDS", extra={
            "event": "cycle_slow", "outcome": "success", **counts})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    jsonlog.setup("amul-memory-worker")
    while True:
        began = time.monotonic()
        try:
            cycle(dry_run=args.dry_run)
        except Exception as exc:  # noqa: BLE001 - Langfuse/Qdrant blips: retry next cycle, mark unchanged
            log.error("cycle failed, mark unchanged", extra={
                "event": "cycle_failed", "outcome": "error", "duration_ms": _ms(began),
                **jsonlog.error_fields(exc)})
        if args.once:
            return
        time.sleep(INTERVAL)


if __name__ == "__main__":
    main()
