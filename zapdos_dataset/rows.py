"""Our rows from a capture's recordings: disassembled, cropped to the called function and joined with the samples.

capture.py reads the recordings; nothing here knows how they are stored."""
import re
from functools import lru_cache

import click
from capstone import CS_ARCH_ARM, CS_MODE_THUMB, Cs

from zapdos_dataset.capture import Capture

DISASSEMBLER = Cs(CS_ARCH_ARM, CS_MODE_THUMB)


@lru_cache(maxsize=None)
def decode(opcode, size):
    """The disassembly of one Thumb instruction, immediates replaced by #imm."""
    code = int(opcode).to_bytes(4, "little")[:size]
    instruction = next(DISASSEMBLER.disasm(code, 0))
    text = f"{instruction.mnemonic} {instruction.op_str}".strip()
    return re.sub(r"#-?(0x)?[0-9a-f]+", "#imm", text)


def target_span(texts, addresses):
    """The instructions [a, b) of the called function itself, without the harness around the call.

    The window runs from the trigger-high store in `entry` to the trigger-low store after the call returns, so it
    also holds the call's argument setup, the `bl` and the trigger-low code. The function returns to the address
    right after that `bl` (a 4-byte instruction): b is the last instruction at such a return address, and a follows
    the last `bl` at that address minus 4 before it. a is the function's first instruction, b the first one after its
    return, so samples[b] is where the return (including the branch back) ends; callees run in between are kept.
    None if there is no such call, e.g. for a function declared always_inline, whose code the compiler merged into the
    harness."""
    for b in range(len(texts) - 1, 0, -1):
        call = addresses[b] - 4
        calls = [j for j in range(b) if addresses[j] == call and texts[j].startswith("bl ")]
        if calls:
            if texts[b - 1].startswith(("pop", "bx")):
                return calls[-1] + 1, b
            break
    return None


def crop(recording):
    """The recording cropped to the called function, from its first instruction to the end of its return: its
    instructions, where they start (relative to the crop), and the cropped trace and std. None if it was inlined."""
    texts = [decode(opcode, size) for opcode, size in zip(recording.opcodes, recording.sizes)]
    span = target_span(texts, recording.addresses)
    if span is None:
        return None
    a, b = span
    lo, hi = recording.samples[a], recording.samples[b]
    return texts[a:b], [t - lo for t in recording.samples[a:b]], recording.trace[lo:hi], recording.std[lo:hi]


def row(recording, sample, function_id):
    """One dataset row: a cropped recording and its function's line of the samples jsonl. None if it was inlined."""
    cropped = crop(recording)
    if cropped is None:
        return None
    instructions, timestamps, trace, std = cropped
    return {
        "id": function_id,
        "trace": trace,
        "std": std,
        "source": sample["sample"],
        "digest": sample["digest"],
        "project": sample["project"],
        "path": sample["path"],
        "name": sample["name"],
        "num_instructions": sample["instructions"],
        "num_samples": len(trace),
        "instructions": instructions,
        "timestamps": timestamps,
        "cycles": recording.pulse_cycles,
    }


def check_annotated(path):
    if not Capture(path).annotated:
        raise click.ClickException(f"{path} is not annotated: run func_annotate on it first")


def process_jobs(jobs, captures):
    """The rows of the given shards, in order.

    jobs are (capture index, shard index) pairs into captures, a list of (capture path, its samples, the id of its first
    function). Function n of a capture is line n of its samples and gets id first + n - 1, so the ids of several
    captures don't collide."""
    for c, s in jobs:
        path, samples, first = captures[c]
        for recording in Capture(path).recordings(s):
            if recording.number > len(samples):
                raise click.ClickException(f"{path} has function {recording.number}, its samples only {len(samples)}")
            result = row(recording, samples[recording.number - 1], first + recording.number - 1)
            if result is None:
                print(f"[!] skipping function {recording.number} of {path}: no call to it in the window (inlined into "
                      "the harness)")
                continue
            yield result
