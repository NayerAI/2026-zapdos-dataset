"""Cut each row into chunks of at most max_samples samples, only at instruction starts.

A chunk gets exactly the instructions that start in it, with "timestamps" relative to the chunk's first sample. Each
chunk carries its row's "project" as "group" and adds "chunk" (its index) and "offset" (its first sample in the
function's trace); "trace" and "std" are cut, "cycles" (the whole pulse's) is dropped.
"""
import click
import numpy as np
from datasets import Dataset, DatasetInfo


def cuts(timestamps, n, max_samples):
    """Chunk boundaries from 0 to n: each the latest instruction start at most max_samples after the previous one."""
    edges, bounds = np.array([*timestamps, n]), [0]
    while bounds[-1] < n:
        cut = edges[np.searchsorted(edges, bounds[-1] + max_samples, side="right") - 1]
        if cut <= bounds[-1]:
            raise click.ClickException(f"an instruction at sample {bounds[-1]} runs longer than {max_samples} samples")
        bounds.append(int(cut))
    return bounds


def chunks(dataset, max_samples, rows=None):
    for row in dataset if rows is None else (dataset[i] for part in rows for i in part):
        timestamps, n = np.array(row["timestamps"]), row["num_samples"]
        bounds = cuts(timestamps, n, max_samples)
        owner = np.searchsorted(bounds, timestamps, side="right") - 1  # the chunk each instruction starts in
        for k, (lo, hi) in enumerate(zip(bounds, bounds[1:])):
            mine = owner == k
            chunk = {**row, "trace": row["trace"][lo:hi], "num_samples": hi - lo, "chunk": k, "offset": lo,
                     "instructions": [ins for ins, m in zip(row["instructions"], mine) if m],
                     "timestamps": (timestamps[mine] - lo).tolist()}
            if "std" in row:
                chunk["std"] = row["std"][lo:hi]
            chunk.pop("cycles", None)
            chunk["group"] = chunk.pop("project")
            yield chunk


def chunk_split(split, max_samples, workers=None):
    """The chunks of one split, in row order, cut in parallel by up to workers processes."""
    info = DatasetInfo(description=split.info.description)
    if len(split) == 0:
        return split.remove_columns(["cycles"]).rename_column("project", "group") \
            .map(lambda b: {"chunk": [], "offset": []}, batched=True)
    if not workers or workers <= 1 or len(split) <= 1:
        return Dataset.from_generator(chunks, gen_kwargs={"dataset": split, "max_samples": max_samples}, info=info)
    parts = [part.tolist() for part in np.array_split(np.arange(len(split)), min(workers, len(split)))]
    return Dataset.from_generator(chunks, gen_kwargs={"dataset": split, "max_samples": max_samples, "rows": parts},
                                  num_proc=len(parts), info=info)
