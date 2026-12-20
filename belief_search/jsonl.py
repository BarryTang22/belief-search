"""JSONL files that a run appends to and resumes from, or replaces as a whole."""

import contextlib
import json
import os
import secrets


def read_records(path: str):
    """Yield the records of a JSONL file, skipping a line cut short by a crash."""
    with open(path) as f:
        for line in f:
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def repair_tail(path: str) -> None:
    """End a file on a record boundary before more records are appended.

    An interrupted run can leave the last record cut short or without its line
    break. Appending after either would join two records on one line and lose
    both, so the first is dropped (its example runs again) and the second completed.
    """
    with open(path, "rb+") as f:
        data = f.read()
        tail = data[data.rfind(b"\n") + 1:]
        if not tail:
            return
        try:
            json.loads(tail)
            f.write(b"\n")
        except ValueError:
            f.truncate(len(data) - len(tail))


@contextlib.contextmanager
def replace_file(path: str):
    """Open a file for writing that takes the place of `path` when the block ends.

    It is created under a new name beside `path`, so no existing file is ever
    opened for writing, and it is removed again if the block fails: an
    interrupted run leaves an earlier `path` as it was.
    """
    staged = f"{path}.{secrets.token_hex(4)}.tmp"
    f = open(staged, "x")
    try:
        with f:
            yield f
        os.replace(staged, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.remove(staged)
        raise
