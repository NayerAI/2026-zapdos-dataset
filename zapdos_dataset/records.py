"""Process records."""

import bisect
import json
import re
from functools import lru_cache
from pathlib import Path

import click
from capstone import CS_ARCH_ARM, CS_MODE_THUMB, Cs

from zapdos_dataset.capture import Capture

KEYS = ("digest", "project", "path", "name", "sample", "instructions")
RECORDS = "samples.jsonl"


def read_jsonl(path):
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


@lru_cache(maxsize=None)
def read_lines(path):
    """The lines of a records jsonl, read once per process."""
    return read_jsonl(path)


def shard_jobs(capture_paths):
    """One (capture_path, shard_index, first_id) per shard, over all captures in order."""
    jobs = []
    first = 1
    for path in map(Path, capture_paths):
        capture = Capture(path)
        if not capture.annotated:
            raise click.ClickException(f"{path} is not annotated: run func_annotate on it first")

        lines = read_lines(str(path / RECORDS))
        if len(lines) != len(capture):
            raise click.ClickException(f"{path} holds {len(capture)} functions but its {RECORDS} {len(lines)}")

        for shard_index in range(capture.num_shards):
            jobs.append((str(path), shard_index, first))

        first += len(lines)

    return jobs


def read_shard(capture_path, shard_index, first):
    """One record per function of one shard."""
    path = Path(capture_path)
    capture = Capture(path)
    lines = read_lines(str(path / RECORDS))
    for recording in capture.recordings(shard_index):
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


def crop_instructions(instructions, addresses):
    """Crop instructions to target function and callees only. Returns span."""
    for b in range(len(instructions) - 1, 0, -1):
        call = addresses[b] - 4
        calls = [j for j in range(b) if addresses[j] == call and instructions[j].startswith("bl ")]
        if calls:
            if instructions[b - 1].startswith(("pop", "bx")):
                return calls[-1] + 1, b

            break

    return None


def crop(record):
    """Crop to the called function from its first instruction to the end of its return."""
    record = dict(record)
    addresses = record.pop("addresses")
    starts = record.pop("starts")
    span = crop_instructions(record["instructions"], addresses)
    if span is None:
        return None

    a, b = span
    lo = starts[a]
    hi = starts[b]
    record["instructions"] = record["instructions"][a:b]
    record["timestamps"] = [start - lo for start in starts[a:b]]
    record["trace"] = record["trace"][lo:hi]
    record["std"] = record["std"][lo:hi]
    record["num_samples"] = hi - lo

    return record


def cuts(timestamps, n, chunk_size):
    """Chunk boundaries."""
    edges = [*timestamps, n]
    bounds = [0]
    while bounds[-1] < n:
        cut = edges[bisect.bisect_right(edges, bounds[-1] + chunk_size) - 1]
        if cut <= bounds[-1]:
            raise click.ClickException(f"an instruction at sample {bounds[-1]} runs longer than {chunk_size} samples")

        bounds.append(cut)

    return bounds


def chunk(record, chunk_size):
    """Cut into chunks of at most chunk_size."""
    timestamps = record["timestamps"]
    n = record["num_samples"]
    bounds = cuts(timestamps, n, chunk_size) if chunk_size else [0, n]
    for k, (lo, hi) in enumerate(zip(bounds, bounds[1:])):
        first = bisect.bisect_left(timestamps, lo)
        last = bisect.bisect_left(timestamps, hi)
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
    record = disassemble(record)
    record = crop(record)
    if record is None:
        return

    chunks = chunk(record, chunk_size)
    yield from chunks
