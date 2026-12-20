# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Complete private-KV event record for offline replay (CVMSERVE_KV_EVENT_LOG).

Version 1 of the event format in docs/c2-kv-trace.md of the CVMServe
repository. Every trace line of one engine start carries a consecutive
``seq``. The number is taken and the line is written under one lock that the
API server and the engine core share, so console order is sequence order.
Records hold identifiers, page numbers and generations, never prompts or KV.
"""

import fcntl
import itertools
import json
import os
import signal
import sys
import threading
import uuid

ENABLED = os.environ.get("CVMSERVE_KV_EVENT_LOG") == "1"
STATE = os.environ.get("CVMSERVE_KV_EVENT_LOG_STATE", "/dev/shm/cvmserve-kv-event-log")
VERSION = 1
_TAG = "CVMSERVE_TRACE "
_SIGNALS = (signal.SIGTERM, signal.SIGINT)
_thread = threading.Lock()
_file = None  # (process ID, descriptor of STATE): flock is per open description.
_ids = itertools.count(1)
_pending = []  # (request ID, op) uploaded and not yet completed on the device.


def _descriptor():
    global _file
    if _file is None or _file[0] != os.getpid():
        _file = (os.getpid(), os.open(STATE, os.O_RDWR | os.O_CREAT, 0o600))
    return _file[1]


def _print(record):
    # One write of the whole line: a pipe keeps it apart from other writers'.
    sys.stdout.write(_TAG + json.dumps(record) + "\n")
    sys.stdout.flush()


def write(event, fields, boundary=None):
    """Number one record and print it. Every trace line goes through here.

    STATE holds ``<epoch> <next seq> <open|closed>``. A record outside an open
    epoch is printed without a number, which a reader reports.
    """
    blocked = signal.pthread_sigmask(signal.SIG_BLOCK, _SIGNALS)
    try:
        with _thread:
            fd = _descriptor()
            fcntl.flock(fd, fcntl.LOCK_EX)
            try:
                state = os.pread(fd, 128, 0).decode().split()
                if boundary == "begin":
                    epoch, seq = uuid.uuid4().hex, 0
                    fields = dict(epoch=epoch, version=VERSION, **fields)
                elif len(state) != 3 or state[2] != "open":
                    if boundary != "end":
                        _print({"event": event, **fields})
                    return
                else:
                    epoch, seq = state[0], int(state[1])
                    if boundary == "end":
                        fields = dict(epoch=epoch, **fields)
                _print({"event": event, "seq": seq, **fields})
                status = "closed" if boundary == "end" else "open"
                os.pwrite(fd, f"{epoch} {seq + 1} {status}".ljust(127).encode(), 0)
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, blocked)


def begin(layers):
    """Open this engine start's epoch. ``layers`` is what a page clearing covers."""
    write("trace_begin", {"layers": layers}, "begin")


def end():
    """Close the open epoch, from either process; later calls do nothing.

    The API server calls this before it stops the engine core, which it may
    kill before the core's own shutdown runs.
    """
    write("trace_end", {}, "end")


def entry():
    """A prefix-cache entry name that is never used again in this epoch."""
    return f"e{next(_ids)}"


def unpublished():
    """A name for a hit that no single published entry covers; a reader reports it."""
    return f"unpublished-{next(_ids)}"


def upload(request_id):
    """Name one block-table upload and expect its completion."""
    op = f"u{next(_ids)}"
    _pending.append((request_id, op))
    return op


def gpu_complete(synchronize):
    """Record each pending upload as complete after the device has finished.

    ``synchronize`` must return only when the device finished the work that
    used the uploaded tables.
    """
    if not _pending:
        return
    synchronize()
    done = _pending.copy()
    _pending.clear()
    for request_id, op in done:
        write("private_gpu_complete", {"request_id": request_id, "op": op})
