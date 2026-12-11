"""One row per captured function of an annotated scakit capture (zarr, after func_annotate)."""
import re
from functools import lru_cache

import click
import numpy as np
import zarr
from capstone import CS_ARCH_ARM, CS_MODE_THUMB, Cs

DISASSEMBLER = Cs(CS_ARCH_ARM, CS_MODE_THUMB)


@lru_cache(maxsize=None)
def decode(opcode, size):
    """The disassembly of one Thumb instruction, immediates replaced by #imm."""
    code = int(opcode).to_bytes(4, "little")[:size]
    instruction = next(DISASSEMBLER.disasm(code, 0))
    text = f"{instruction.mnemonic} {instruction.op_str}".strip()
    return re.sub(r"#-?(0x)?[0-9a-f]+", "#imm", text)


class Shard:
    """A capture shard's per-function and per-instruction arrays, read from zarr once (the traces stay on disk)."""

    def __init__(self, group):
        self.traces = group["traces"]
        self.traces_std = group["traces_std"]
        self.func_offsets = group["func_offsets"][:]
        self.func_exit_sample = group["func_exit_sample"][:]
        self.func_pulse_cycles = group["func_pulse_cycles"][:]
        self.instr_offsets = group["instr_offsets"][:]
        self.instr_opcode = group["instr_opcode"][:]
        self.instr_size = group["instr_size"][:]
        self.instr_sample = group["instr_sample"][:]
        self.instr_blob_off = group["instr_blob_off"][:].astype(np.int64)

    def __len__(self):
        return len(self.func_exit_sample)

    def instructions(self, i, start):
        """func_annotate's executed instructions of function i, their samples relative to start, and addresses."""
        lo, hi = self.instr_offsets[i], self.instr_offsets[i + 1]
        texts = [decode(int(o), int(s)) for o, s in zip(self.instr_opcode[lo:hi], self.instr_size[lo:hi])]
        return texts, (self.instr_sample[lo:hi] - start).tolist(), self.instr_blob_off[lo:hi].tolist()


def target_span(texts, addresses):
    """The instructions [a, b) of the called function itself, without the harness around the call.

    The window runs from the trigger-high store in `entry` to the trigger-low store after the call returns, so it
    also holds the call's argument setup, the `bl` and the trigger-low code. The function returns to the address
    right after that `bl` (a 4-byte instruction): b is the last instruction at such a return address, and a follows
    the last `bl` at that address minus 4 before it. a is the function's first instruction, b the first one after its
    return, so timestamps[b] is where the return (including the branch back) ends; callees run in between are kept.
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


def check_annotated(src):
    if "instr_offsets" not in zarr.open_group(src, mode="r")["shard_00"]:
        raise click.ClickException(f"{src} is not annotated: run func_annotate on it first")


def process_jobs(jobs, captures):
    """One row per function: the mean and standard deviation over its repetitions in volts, cropped to the called
    function itself, from its first instruction to the end of its return (target_span).

    jobs are (capture index, shard index) pairs into captures, a list of (capture path, its jsonl records, the id of
    its first function). Function n of a capture gets id first + n - 1, so the ids of several captures don't collide."""
    for c, s in jobs:
        src, records, first = captures[c]
        root = zarr.open_group(src, mode="r")
        channel = root.attrs["scope"]["channels"][0]
        adc_min = root.attrs["adc_mincount"]
        adc_max = root.attrs["adc_maxcount"]
        volts_per_count = 2 * channel["range"] / (adc_max - adc_min)
        shard_size = root.attrs["shard_size"]

        # The capture aligns every function's trace so that it starts at the same sample.
        start = round(root.attrs["alignment"]["rise_sample"])

        shard = Shard(root[f"shard_{s:02d}"])

        for i in range(len(shard)):
            number = s * shard_size + i + 1
            if number > len(records):
                raise click.ClickException(f"{src} has function {number}, its jsonl only {len(records)}")
            record = records[number - 1]

            texts, timestamps, addresses = shard.instructions(i, start)
            span = target_span(texts, addresses)
            if span is None:
                print(f"[!] skipping function {number} of {src}: no call to it in the window (inlined into the "
                      "harness)")
                continue
            a, b = span
            base = int(shard.func_offsets[i]) + start
            lo, hi = base + timestamps[a], base + timestamps[b]
            texts = texts[a:b]
            timestamps = [t - timestamps[a] for t in timestamps[a:b]]

            mean = shard.traces[lo:hi].astype(np.float64)
            std = shard.traces_std[lo:hi].astype(np.float64)

            trace = ((mean - adc_min) * volts_per_count - channel["range"] - channel["offset"]).astype(np.float32)
            std = (std * volts_per_count).astype(np.float32)

            yield {
                "id": first + number - 1,
                "trace": trace,
                "std": std,
                "source": record["sample"],
                "digest": record["digest"],
                "project": record["project"],
                "path": record["path"],
                "name": record["name"],
                "num_instructions": record["instructions"],
                "num_samples": len(trace),
                "instructions": texts,
                "timestamps": timestamps,
                "cycles": int(shard.func_pulse_cycles[i]),
            }
