import functools
import json
import math
import re
import uuid

import click
import numpy as np
import zarr
from collections import defaultdict

from capstone import CS_AC_WRITE, CS_ARCH_ARM, CS_MODE_THUMB, Cs
from capstone.arm import ARM_OP_REG
from datasets import Dataset, DatasetDict, DatasetInfo
from sklearn.model_selection import GroupShuffleSplit


def number_of_projects(size, total):
    """A size below 1 is a fraction of the projects (rounded up, so a nonzero one takes at least one), a larger one a
    project count."""
    if size < 1:
        return math.ceil(size * total)

    return int(size)


def take(rows, projects, count, seed):
    """Split rows into those of count randomly chosen whole projects and the rest."""
    if count == 0:
        return np.array([], dtype=int), rows

    splitter = GroupShuffleSplit(n_splits=1, test_size=count, random_state=seed)
    rest, taken = next(splitter.split(rows, groups=projects[rows]))

    return rows[taken], rows[rest]


def split(dataset, validation, test, seed):
    """Split by project into "train", "validation" and "test", each kept in capture order."""
    projects = np.array(dataset["project"])
    total = len(set(projects))

    n_test = number_of_projects(test, total)
    n_validation = number_of_projects(validation, total)

    if n_test + n_validation >= total:
        raise click.ClickException(f"--validation ({n_validation}) and --test ({n_test}) leave none of the {total} "
                                   "projects to train on")

    test_rows, rest = take(np.arange(len(projects)), projects, n_test, seed)
    validation_rows, train_rows = take(rest, projects, n_validation, seed)

    splits = {"train": train_rows, "validation": validation_rows, "test": test_rows}
    for name, rows in splits.items():
        click.echo(f"{name}: {len(rows)} rows, {len(set(projects[rows]))} projects", err=True)

    return DatasetDict({name: dataset.select(sorted(rows.tolist())) for name, rows in splits.items()})


KEYS = ("digest", "project", "path", "name", "sample", "instructions")


def functions(path):
    """The functions' records, in id order: a jsonl of {"digest", "project", "path", "name", "sample", "instructions"}."""
    records = []
    with open(path) as file:
        for number, line in enumerate(file, 1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise click.ClickException(f"{path}:{number}: not JSON ({error})")

            missing = [key for key in KEYS if key not in record] if isinstance(record, dict) else list(KEYS)
            if missing:
                raise click.ClickException(f"{path}:{number}: missing {', '.join(missing)}")

            records.append(record)

    return records


class Shard:
    """A capture shard's annotation arrays, each read (and decompressed) once: they are stored as one chunk each, so
    slicing the zarr arrays function by function would decompress the whole array every time."""

    def __init__(self, group):
        self.group = group
        self.arrays = {}

    def __contains__(self, name):
        return name in self.group

    def __getitem__(self, name):
        if name not in self.arrays:
            self.arrays[name] = self.group[name][:]
        return self.arrays[name]

    @property
    def path(self):
        return self.group.path


# func_annotate's instr_regs_after columns: r0-r12, sp, lr, pc.
REGISTER_INDEX = {**{f"r{n}": n for n in range(13)}, "sb": 9, "sl": 10, "fp": 11, "ip": 12, "sp": 13, "lr": 14,
                  "pc": 15}

_disassembler = Cs(CS_ARCH_ARM, CS_MODE_THUMB)
_disassembler.detail = True


@functools.lru_cache(maxsize=None)
def decode(opcode, size):
    """An instruction's text, with immediates as #imm, and the registers it writes as explicit operands (indices into
    REGISTER_INDEX, in operand order, without pc: a branch's target is no data)."""
    code = int(opcode).to_bytes(4, "little")[:size]
    instruction = next(_disassembler.disasm(code, 0))
    text = f"{instruction.mnemonic} {instruction.op_str}".strip()
    written = tuple(REGISTER_INDEX[instruction.reg_name(operand.reg)] for operand in instruction.operands
                    if operand.type == ARM_OP_REG and operand.access & CS_AC_WRITE
                    and instruction.reg_name(operand.reg) != "pc")
    return re.sub(r"#-?(0x)?[0-9a-f]+", "#imm", text), written


def instructions(shard, i, start):
    """func_annotate's executed instructions of function i, and the samples they start at relative to start."""
    lo = shard["instr_offsets"][i]
    hi = shard["instr_offsets"][i + 1]
    opcodes = shard["instr_opcode"][lo:hi]
    sizes = shard["instr_size"][lo:hi]
    samples = shard["instr_sample"][lo:hi]

    texts = [decode(int(opcode), int(size))[0] for opcode, size in zip(opcodes, sizes)]
    timestamps = (samples - start).tolist()

    return texts, timestamps


def values(shard, i):
    """What each instruction of function i computed (func_annotate --values): the values it writes, i.e. its written
    registers after it (in operand order) and then the data it stores, their summed Hamming weight (-1 if it writes
    nothing, as cmp or a branch), and its memory accesses as [address, size, value, is_write]."""
    lo = int(shard["instr_offsets"][i])
    hi = int(shard["instr_offsets"][i + 1])
    regs = shard["instr_regs_after"][lo:hi]
    mem_instr = shard["mem_instr"]
    first, last = np.searchsorted(mem_instr, [lo, hi])
    accesses = defaultdict(list)
    for k in range(first, last):
        accesses[int(mem_instr[k]) - lo].append([int(shard["mem_addr"][k]), int(shard["mem_size"][k]),
                                                 int(shard["mem_value"][k]), int(bool(shard["mem_write"][k]))])

    written, weights, memory = [], [], []
    for k, (opcode, size) in enumerate(zip(shard["instr_opcode"][lo:hi], shard["instr_size"][lo:hi])):
        own = accesses.get(k, [])
        data = [int(regs[k, r]) for r in decode(int(opcode), int(size))[1]] + [v for _, _, v, w in own if w]
        written.append(data)
        weights.append(sum(bin(v).count("1") for v in data) if data else -1)
        memory.append(own)
    return written, weights, memory


def target_span(shard, i, texts):
    """The instructions [a, b) of the called function itself, without the harness around the call.

    The window runs from the trigger-high store in `entry` to the trigger-low store after the call returns, so it
    also holds the call's argument setup, the `bl` and the trigger-low code. The function returns to the address
    right after that `bl` (a 4-byte instruction): b is the last instruction at such a return address, and a follows
    the last `bl` at that address minus 4 before it. a is the function's first instruction, b the first one after its
    return, so timestamps[b] is where the return (including the branch back) ends. None if there is no such call,
    e.g. for a function declared always_inline, whose code the compiler merged into the harness."""
    lo = shard["instr_offsets"][i]
    hi = shard["instr_offsets"][i + 1]
    addresses = shard["instr_blob_off"][lo:hi].astype(np.int64).tolist()

    for b in range(len(texts) - 1, 0, -1):
        call = addresses[b] - 4
        if any(addresses[j] == call and texts[j].startswith("bl ") for j in range(b)):
            a = max(j for j in range(b) if addresses[j] == call and texts[j].startswith("bl ")) + 1
            if texts[b - 1].startswith(("pop", "bx")):
                return a, b
            break
    return None  # no call in the window: the compiler inlined the function into the harness


def rows(jobs, captures, function_only=False, select=None):
    """One row per function: the mean and standard deviation over its repetitions in volts, cropped to the function.

    jobs are (capture index, shard index) pairs into captures, a list of (capture path, its jsonl records). With select
    (digest -> id), only functions whose digest it holds are kept, and their id is select's instead of the capture's."""
    for c, s in jobs:
        src, records = captures[c]
        root = zarr.open_group(src, mode="r")
        channel = root.attrs["scope"]["channels"][0]
        adc_min = root.attrs["adc_mincount"]
        adc_max = root.attrs["adc_maxcount"]
        volts_per_count = 2 * channel["range"] / (adc_max - adc_min)

        # The capture aligns every function's trace so that it starts at the same sample.
        start = round(root.attrs["alignment"]["rise_sample"])

        shard = Shard(root[f"shard_{s:02d}"])
        offsets = shard["func_offsets"]
        ends = shard["func_exit_sample"]

        for i in range(len(ends)):
            capture_id = s * root.attrs["shard_size"] + i + 1
            if capture_id > len(records):
                raise click.ClickException(f"{src} has function {capture_id}, its jsonl only {len(records)}")
            record = records[capture_id - 1]
            function_id = capture_id
            if select is not None:
                if record["digest"] not in select:
                    continue
                function_id = select[record["digest"]]

            lo = int(offsets[i]) + start
            hi = int(offsets[i]) + int(ends[i])

            texts = timestamps = computed = None
            if "instr_offsets" in shard:
                texts, timestamps = instructions(shard, i, start)
                if "instr_regs_after" in shard:
                    computed = values(shard, i)
                if function_only:
                    span = target_span(shard, i, texts)
                    if span is None:
                        print(f"[!] skipping function {capture_id} of {src}: no call to it "
                              f"in the window (inlined into the harness)")
                        continue
                    a, b = span
                    lo, hi = int(offsets[i]) + start + timestamps[a], int(offsets[i]) + start + timestamps[b]
                    texts = texts[a:b]
                    timestamps = [t - timestamps[a] for t in timestamps[a:b]]
                    if computed is not None:
                        computed = tuple(column[a:b] for column in computed)

            mean = shard.group["traces"][lo:hi].astype(np.float64)
            std = shard.group["traces_std"][lo:hi].astype(np.float64)

            trace = ((mean - adc_min) * volts_per_count - channel["range"] - channel["offset"]).astype(np.float32)
            std = (std * volts_per_count).astype(np.float32)

            row = {
                "id": function_id,
                "trace": trace,
                "std": std,
                "source": record["sample"],
                "digest": record["digest"],
                "project": record["project"],
                "path": record["path"],
                "name": record["name"],
                "num_instructions": record["instructions"],
                "num_samples": len(trace),
            }

            if texts is not None:
                row["instructions"], row["timestamps"] = texts, timestamps
            if computed is not None:
                row["values"], row["hamming_weights"], row["memory"] = computed
                row["cycles"] = int(shard["func_pulse_cycles"][i])

            yield row


def build(srcs, jsonls, function_only=False, select=None, num_proc=None):
    """The functions of one or more captures (each with its own jsonl, in id order) as one dataset, optionally only
    those in select (digest -> id); built in parallel over the captures' shards with num_proc."""
    captures, attrs, seen = [], [], {}
    for src, jsonl in zip(srcs, jsonls):
        root = zarr.open_group(src, mode="r")
        if function_only and "instr_offsets" not in root["shard_00"]:
            raise click.ClickException(f"--function-only needs an annotated capture (func_annotate): {src}")
        records = functions(jsonl)
        if select is not None:
            for record in records:
                if record["digest"] in select:
                    if record["digest"] in seen:
                        raise click.ClickException(f"{record['digest']} is in both {seen[record['digest']]} and "
                                                   f"{src}; select it from one capture only")
                    seen[record["digest"]] = src
        captures.append((src, records))
        attrs.append(dict(root.attrs))
    if select is not None and len(seen) != len(select):
        click.echo(f"[!] {len(select) - len(seen)} selected functions are in none of the captures", err=True)

    jobs = []
    for c, (src, records) in enumerate(captures):
        root = zarr.open_group(src, mode="r")
        size = root.attrs["shard_size"]
        for s in range(root.attrs["num_shards"]):
            # A worker whose shards yield no row cannot infer the schema, so leave out shards with nothing selected.
            if select is None or any(r["digest"] in select for r in records[s * size:(s + 1) * size]):
                jobs.append((c, s))
    return Dataset.from_generator(
        rows,
        gen_kwargs={"jobs": jobs, "captures": tuple(captures), "function_only": function_only, "select": select},
        num_proc=num_proc,
        fingerprint=uuid.uuid4().hex,  # never reuse a cached build of an earlier capture
        info=DatasetInfo(description=json.dumps(attrs[0] if len(attrs) == 1 else attrs)),
    )


@click.command()
@click.argument("srcs", nargs=-1, required=True)
@click.argument("dst")
@click.option("--functions", required=True, multiple=True, type=click.Path(exists=True, dir_okay=False),
              help='The captured functions, one {"digest", "project", "path", "name", "sample", "instructions"} per line '
                   "in id order. Once per capture, in the captures' order.")
@click.option("--select", type=click.Path(exists=True, dir_okay=False),
              help="Keep only the functions whose digest is in this jsonl, and number them by its lines (so functions "
                   "of several captures get one id space).")
@click.option("--num-proc", type=int, default=None, help="Build in parallel over the captures' shards.")
@click.option("--validation", default=0.1, show_default=True, help="Validation projects: <1 a fraction, >=1 a count.")
@click.option("--test", default=0.1, show_default=True, help="Test projects: <1 a fraction, >=1 a count.")
@click.option("--seed", default=42, show_default=True, help="Seed of the projects' shuffle.")
@click.option("--function-only", is_flag=True,
              help="Crop each row to the called function itself, from its first instruction to the end of its return, "
                   "leaving out the call setup and the trigger code of the harness.")
def main(srcs, dst, functions, select, num_proc, validation, test, seed, function_only):
    if len(functions) != len(srcs):
        raise click.ClickException(f"{len(srcs)} capture(s) but {len(functions)} --functions; give one per capture")
    selected = None
    if select:
        selected = {record["digest"]: number for number, record in enumerate(globals()["functions"](select), 1)}
    dataset = build(srcs, functions, function_only, selected, num_proc)
    if selected is not None:
        dataset = dataset.sort("id")
    splits = split(dataset, validation, test, seed)
    splits.save_to_disk(dst, num_shards={name: 1 for name, rows in splits.items() if len(rows) == 0} or None)


if __name__ == "__main__":
    main()
