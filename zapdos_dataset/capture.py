"""Reading an annotated scakit function capture (zarr, after func_annotate).

Only the storage format lives here: where a function's samples and instructions are, and how ADC counts become volts.
What we make of a recording (joining it with its jsonl line, disassembly, cropping, chunking) is in records.py.

Layout: the capture has `num_shards` groups `shard_00`, `shard_01`, ..., each holding up to `shard_size` functions.
Function n of the capture (counted from 1) is function (n - 1) % shard_size of shard (n - 1) // shard_size. Per shard:

    traces, traces_std    all functions' mean and std, in ADC counts, one after the other
    func_offsets          where each function starts in traces
    func_exit_sample      where its window ends, relative to its start
    func_pulse_cycles     the trigger pulse's length in device cycles
    instr_offsets         CSR index: function i's instructions are instr_*[instr_offsets[i]:instr_offsets[i + 1]]
    instr_opcode, instr_size, instr_sample, instr_blob_off   per executed instruction: its encoding, its length in
                          bytes, the sample it starts at (relative to the function's start) and its address
"""

import math
from dataclasses import dataclass

import numpy as np
import zarr


@dataclass
class Recording:
    """One function's recording: its trigger window from the rising edge to its exit, and its executed instructions.

    trace and std are in volts. starts are the samples the instructions start at, relative to the window's first
    sample."""

    number: int  # the function's number in the capture, from 1
    trace: np.ndarray  # float32
    std: np.ndarray  # float32
    opcodes: list[int]
    sizes: list[int]
    starts: list[int]
    addresses: list[int]
    pulse_cycles: int


class TraceReader:
    """Reads slices of a zarr array and keeps the last blocks, so consecutive functions do not decompress them again."""

    def __init__(self, array):
        self.array = array
        self.start = 0
        self.samples = array[:0]

    def read(self, lo, hi):
        if lo < self.start or hi > self.start + len(self.samples):
            size = self.array.chunks[0]
            self.start = lo // size * size
            self.samples = self.array[self.start:math.ceil(hi / size) * size]

        return self.samples[lo - self.start:hi - self.start]


class Shard:
    """A shard's index arrays, each read from zarr once: they are stored as one chunk each, so slicing them function by
    function would decompress the whole array every time. The traces stay on disk and are read block by block."""

    def __init__(self, group):
        self.traces = TraceReader(group["traces"])
        self.traces_std = TraceReader(group["traces_std"])
        self.func_offsets = group["func_offsets"][:]
        self.func_exit_sample = group["func_exit_sample"][:]
        self.func_pulse_cycles = group["func_pulse_cycles"][:]
        self.instr_offsets = group["instr_offsets"][:]
        self.instr_opcode = group["instr_opcode"][:]
        self.instr_size = group["instr_size"][:]
        self.instr_sample = group["instr_sample"][:]
        self.instr_blob_off = group["instr_blob_off"][:]

    def __len__(self):
        return len(self.func_exit_sample)


class Capture:
    def __init__(self, path):
        self.path = path
        self.root = zarr.open_group(path, mode="r")
        self.attrs = dict(self.root.attrs)
        self.num_shards = self.attrs["num_shards"]
        self.shard_size = self.attrs["shard_size"]

        channel = self.attrs["scope"]["channels"][0]
        self._range = channel["range"]
        self._offset = channel["offset"]
        self._adc_min = self.attrs["adc_mincount"]
        self._volts_per_count = 2 * channel["range"] / (self.attrs["adc_maxcount"] - self._adc_min)

        # The capture aligns every function's trace so that its trigger rises at the same sample.
        self._rise = round(self.attrs["alignment"]["rise_sample"])

    @property
    def annotated(self):
        return "instr_offsets" in self.root["shard_00"]

    def volts(self, counts):
        return (
            (counts.astype(np.float64) - self._adc_min) * self._volts_per_count - self._range - self._offset
        ).astype(np.float32)

    def __len__(self):
        """How many functions the capture holds."""
        return sum(self.root[f"shard_{s:02d}"]["func_exit_sample"].shape[0] for s in range(self.num_shards))

    def __iter__(self):
        """All recordings, in order."""
        for s in range(self.num_shards):
            yield from self.recordings(s)

    def recordings(self, shard_index):
        """The recordings of one shard, in order."""
        shard = Shard(self.root[f"shard_{shard_index:02d}"])
        for i in range(len(shard)):
            begin = int(shard.func_offsets[i])
            lo, hi = begin + self._rise, begin + int(shard.func_exit_sample[i])
            first, last = shard.instr_offsets[i], shard.instr_offsets[i + 1]
            yield Recording(
                number=shard_index * self.shard_size + i + 1,
                trace=self.volts(shard.traces.read(lo, hi)),
                std=(shard.traces_std.read(lo, hi).astype(np.float64) * self._volts_per_count).astype(np.float32),
                opcodes=shard.instr_opcode[first:last].tolist(),
                sizes=shard.instr_size[first:last].tolist(),
                starts=(shard.instr_sample[first:last] - self._rise).tolist(),
                addresses=shard.instr_blob_off[first:last].astype(np.int64).tolist(),
                pulse_cycles=int(shard.func_pulse_cycles[i]),
            )
