"""Records and the steps that turn one into dataset rows.

A record is a plain dict describing one captured function. read_records() makes it from a line of the capture's
records.jsonl and its recording, then the steps run in order, each taking a record and returning (or, for chunk,
yielding) records:

    disassemble -> crop -> chunk

Nothing here knows how a capture is stored (that is capture.py) or about splits and deduplication (dataset.py).
"""

import bisect
import json
import re
from functools import lru_cache
from pathlib import Path

import click
from capstone import CS_ARCH_ARM, CS_MODE_THUMB, Cs

from zapdos_dataset.capture import Capture

KEYS = ("digest", "project", "path", "name", "sample", "instructions")
RECORDS = "records.jsonl"


def read_jsonl(path):
    """The lines of a records jsonl, in order: {"digest", "project", "path", "name", "sample", "instructions"}, where
    "sample" is the function's C source and "instructions" its static instruction count."""
    lines = []
    with open(path) as file:
        for number, line in enumerate(file, 1):
            if not line.strip():
                continue

            try:
                entry = json.loads(line)
            except json.JSONDecodeError as error:
                raise click.ClickException(f"{path}:{number}: not JSON ({error})")

            missing = [key for key in KEYS if key not in entry] if isinstance(entry, dict) else list(KEYS)
            if missing:
                raise click.ClickException(f"{path}:{number}: missing {', '.join(missing)}")

            lines.append(entry)

    return lines


def read_records(capture_paths):
    """One record per captured function, over all captures in order.

    Each capture directory holds its functions' records.jsonl, line n describing function n (the order func_capture
    recorded them in). Ids run on across captures: the second capture's start after the first one's last, and so on."""
    first = 1
    for path in map(Path, capture_paths):
        capture = Capture(path)
        if not capture.annotated:
            raise click.ClickException(f"{path} is not annotated: run func_annotate on it first")

        lines = read_jsonl(path / RECORDS)
        if len(lines) != len(capture):
            raise click.ClickException(f"{path} holds {len(capture)} functions but its {RECORDS} {len(lines)}")

        for recording in capture:
            line = lines[recording.number - 1]
            yield {
                "id": first + recording.number - 1,
                "source": line["sample"],
                "digest": line["digest"],
                "project": line["project"],
                "path": line["path"],
                "name": line["name"],
                "num_instructions": line["instructions"],
                "trace": recording.trace,
                "std": recording.std,
                "opcodes": recording.opcodes,
                "sizes": recording.sizes,
                "addresses": recording.addresses,
                "starts": recording.starts,
            }

        first += len(lines)


DISASSEMBLER = Cs(CS_ARCH_ARM, CS_MODE_THUMB)


@lru_cache(maxsize=None)
def decode(opcode, size):
    """The disassembly of one Thumb instruction, immediates replaced by #imm."""
    code = int(opcode).to_bytes(4, "little")[:size]
    instruction = next(DISASSEMBLER.disasm(code, 0))
    text = f"{instruction.mnemonic} {instruction.op_str}".strip()

    return re.sub(r"#-?(0x)?[0-9a-f]+", "#imm", text)


def disassemble(record):
    """Replace the opcodes and sizes by the instructions' text."""
    record = dict(record)
    opcodes, sizes = record.pop("opcodes"), record.pop("sizes")
    record["instructions"] = [decode(opcode, size) for opcode, size in zip(opcodes, sizes)]

    return record


def target_span(instructions, addresses):
    """The instructions [a, b) of the called function itself, without the harness around the call.

    The window runs from the trigger-high store in `entry` to the trigger-low store after the call returns, so it
    also holds the call's argument setup, the `bl` and the trigger-low code. The function returns to the address
    right after that `bl` (a 4-byte instruction): b is the last instruction at such a return address, and a follows
    the last `bl` at that address minus 4 before it. a is the function's first instruction, b the first one after its
    return, so starts[b] is where the return (including the branch back) ends; callees run in between are kept.
    None if there is no such call, e.g. for a function declared always_inline, whose code the compiler merged into the
    harness."""
    for b in range(len(instructions) - 1, 0, -1):
        call = addresses[b] - 4
        calls = [j for j in range(b) if addresses[j] == call and instructions[j].startswith("bl ")]
        if calls:
            if instructions[b - 1].startswith(("pop", "bx")):
                return calls[-1] + 1, b

            break

    return None


def crop(record):
    """Crop to the called function, from its first instruction to the end of its return: its instructions, their
    "timestamps" (start samples relative to the crop) and the cropped trace and std. None if the function was inlined
    into the harness, so there is nothing to crop to."""
    record = dict(record)
    addresses, starts = record.pop("addresses"), record.pop("starts")
    span = target_span(record["instructions"], addresses)
    if span is None:
        return None

    a, b = span
    lo, hi = starts[a], starts[b]
    record["instructions"] = record["instructions"][a:b]
    record["timestamps"] = [start - lo for start in starts[a:b]]
    record["trace"], record["std"] = record["trace"][lo:hi], record["std"][lo:hi]
    record["num_samples"] = hi - lo

    return record


def cuts(timestamps, n, chunk_size):
    """Chunk boundaries from 0 to n: each the latest instruction start at most chunk_size after the previous one."""
    edges, bounds = [*timestamps, n], [0]
    while bounds[-1] < n:
        cut = edges[bisect.bisect_right(edges, bounds[-1] + chunk_size) - 1]
        if cut <= bounds[-1]:
            raise click.ClickException(f"an instruction at sample {bounds[-1]} runs longer than {chunk_size} samples")

        bounds.append(cut)

    return bounds


def chunk(record, chunk_size):
    """Cut into chunks of at most chunk_size samples, only at instruction starts (0: one chunk, the whole function).

    A chunk gets exactly the instructions that start in it, with "timestamps" relative to its first sample, and adds
    "chunk" (its index within the function) and "offset" (its first sample in the function's crop)."""
    timestamps, n = record["timestamps"], record["num_samples"]
    bounds = cuts(timestamps, n, chunk_size) if chunk_size else [0, n]
    for k, (lo, hi) in enumerate(zip(bounds, bounds[1:])):
        first, last = bisect.bisect_left(timestamps, lo), bisect.bisect_left(timestamps, hi)
        yield {
            **record,
            "trace": record["trace"][lo:hi],
            "std": record["std"][lo:hi],
            "num_samples": hi - lo,
            "instructions": record["instructions"][first:last],
            "timestamps": [t - lo for t in timestamps[first:last]],
            "chunk": k,
            "offset": lo,
        }


def process_record(record, chunk_size):
    """All steps for one record: the rows it becomes (none if the function was inlined)."""
    record = crop(disassemble(record))
    if record is None:
        return

    yield from chunk(record, chunk_size)
