"""One JSON object per log line on stdout, shared by the memory API and the worker.

Callers log counts, durations, outcomes and error classes. Never a farmer id, phone,
memory text or turn text: farmer id is the phone number. Exceptions are logged by class
and code location only, because their messages can carry LLM replies, notes or URLs
with a phone in the path.

LOG_LEVEL (default warning) picks the threshold; prod runs at warning, dev sets info.
ENVIRONMENT (production / dev, as amul-oan-api names it) fills the env field.
"""
import contextvars
import datetime as dt
import json
import logging
import os
import re
import sys
import traceback

# request_id / turn_id of the request being served, when the caller sent them.
ids = contextvars.ContextVar("log_ids", default={})

_LONG_DIGITS = re.compile(r"\d{7,}")
_STD = set(vars(logging.makeLogRecord({}))) | {"message", "asctime", "color_message"}


def error_fields(exc):
    """error_type, fingerprint and a one-line stack for exc, without its message."""
    frames = traceback.extract_tb(exc.__traceback__)
    # Where it failed in our code, not inside a library: the stable part of the fingerprint.
    ours = [f for f in frames if "site-packages" not in f.filename and not f.filename.startswith(sys.base_prefix)]
    last = (ours or frames or [None])[-1]
    status = getattr(getattr(exc, "response", None), "status_code", None)
    where = f"{os.path.basename(last.filename)}:{last.name}" if last else "?"
    return {
        "error_type": type(exc).__name__,
        "fingerprint": f"{type(exc).__name__}{f':{status}' if status else ''}@{where}",
        "stack": " | ".join(f"{os.path.basename(f.filename)}:{f.lineno} {f.name}" for f in frames),
    }


class JsonFormatter(logging.Formatter):
    def __init__(self, service):
        super().__init__()
        self.service = service
        env = os.getenv("ENVIRONMENT", "dev").strip().lower()
        self.env = {"production": "prod", "development": "dev"}.get(env, env)

    def format(self, record):
        out = {
            "ts": dt.datetime.fromtimestamp(record.created, dt.timezone.utc).isoformat(timespec="milliseconds")
                  .replace("+00:00", "Z"),
            "level": {"WARNING": "warn", "CRITICAL": "error"}.get(record.levelname, record.levelname.lower()),
            "service": self.service,
            "env": self.env,
            "event": getattr(record, "event", None) or record.name,
            # Library messages can carry a URL with a phone in the path: no long digit runs.
            "msg": _LONG_DIGITS.sub("<n>", record.getMessage()),
            **ids.get(),
        }
        out.update({k: v for k, v in vars(record).items() if k not in _STD and v is not None})
        if record.exc_info and record.exc_info[1] is not None:
            out.update({k: v for k, v in error_fields(record.exc_info[1]).items() if k not in out})
        return json.dumps(out, ensure_ascii=False, default=str)


def setup(service):
    """Route the root logger (and uvicorn's) through one JSON handler on stdout."""
    level = os.getenv("LOG_LEVEL", "warning").strip().upper() or "WARNING"
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter(service))
    handler.setLevel(level)  # uvicorn's loggers set their own INFO level; this caps them too
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level)
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        lg = logging.getLogger(name)
        # uvicorn turns the access log off by leaving it no handler and no propagation: keep it off.
        if lg.handlers or lg.propagate:
            lg.handlers[:] = []
            lg.propagate = True
    # Request lines from these name the URL, and memory API paths carry the phone.
    for name in ("httpx", "httpcore", "urllib3", "openai"):
        logging.getLogger(name).setLevel(max(logging.WARNING, root.level))
