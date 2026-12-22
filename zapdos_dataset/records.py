"""Process records."""

import bisect
import json
import math
import random
import re
from functools import lru_cache
from pathlib import Path

import click
import numpy as np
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


def read_shard(capture_path, shard_index, first, traces=True):
    """One record per function of one shard, with empty traces without traces."""
    path = Path(capture_path)
    capture = Capture(path)
    lines = read_lines(str(path / RECORDS))
    for recording in capture.recordings(shard_index, traces):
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
            "cycles": recording.cycles,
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
    cycles = record.pop("cycles")
    span = crop_instructions(record["instructions"], addresses)
    if span is None:
        return None

    a, b = span
    lo = starts[a]
    hi = starts[b]
    record["instructions"] = record["instructions"][a:b]
    record["timestamps"] = [start - lo for start in starts[a:b]]
    record["cycles"] = [cycle - cycles[a] for cycle in cycles[a:b]]
    record["num_cycles"] = cycles[b] - cycles[a]
    record["trace"] = record["trace"][lo:hi]
    record["std"] = record["std"][lo:hi]
    record["num_samples"] = hi - lo

    return record


def chunk(record, chunk_cycles, context_cycles, random_offset):
    """Cut every chunk_cycles cycles, with context_cycles more on both sides of the trace (zeros outside the function).

    An instruction belongs to the chunk in which it starts, wherever the cuts fall. With random_offset, the first chunk
    starts up to chunk_cycles - 1 cycles before the function."""
    record = dict(record)
    cycles = record.pop("cycles")
    num_cycles = record.pop("num_cycles")
    size = chunk_cycles or num_cycles
    start = -random.Random(record["id"]).randrange(size) if random_offset and chunk_cycles else 0

    samples_per_cycle = record["num_samples"] / num_cycles
    context = round(context_cycles * samples_per_cycle)
    padding = context + math.ceil(size * samples_per_cycle)
    trace = np.pad(record["trace"], padding)
    std = np.pad(record["std"], padding)
    for k, cycle in enumerate(range(start, num_cycles, size)):
        lo = round(cycle * samples_per_cycle)
        hi = round((cycle + size) * samples_per_cycle)
        first = bisect.bisect_left(cycles, cycle)
        last = bisect.bisect_left(cycles, cycle + size)
        window = slice(padding + lo - context, padding + hi + context)
        yield {
            **record,
            "trace": trace[window],
            "std": std[window],
            "num_samples": hi - lo,
            "instructions": record["instructions"][first:last],
            "timestamps": [t - lo for t in record["timestamps"][first:last]],
            "chunk": k,
            "offset": lo,
        }


def process_record(record, chunk_cycles, context_cycles, random_offset):
    """All steps for one record: the rows it becomes (none if the function was inlined)."""
    record = disassemble(record)
    record = crop(record)
    if record is None:
        return

    chunks = chunk(record, chunk_cycles, context_cycles, random_offset)
    yield from chunks
