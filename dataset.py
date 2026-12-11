"""Build a zapdos training dataset from one or more annotated scakit function captures.

    python dataset.py CAPTURE... DST --functions FUNCTIONS.jsonl ... [options]

Steps, in order:

1. Rows: one row per captured function, its mean trace and standard deviation in volts, cropped to the called function
   itself (from its first instruction to the end of its return, callees included), with the disassembled instructions
   and the samples they start at. Each capture needs its own --functions jsonl, given in the same order as the captures.
2. Split by project into "train", "validation" and "test", so all functions of a project land in the same split:
   either fixed lists (--validation-projects / --test-projects, the rest is train) or seeded random projects
   (scikit-learn's GroupShuffleSplit, sized by --validation / --test).
3. Chunks: each row is cut into chunks of at most --max-samples samples, only at instruction starts, each split on its own.
4. Optionally (--max-count) cap how often one instruction sequence appears among the chunks of a split.

See README.md for the columns and examples.
"""
import json
import uuid
from pathlib import Path

import click
import zarr
from datasets import Dataset, DatasetDict, DatasetInfo

from zapdos_dataset.chunks import chunk_split
from zapdos_dataset.deduplicate import deduplicate
from zapdos_dataset.functions import read_functions
from zapdos_dataset.rows import check_annotated, rows
from zapdos_dataset.splits import read_projects, split


def build(srcs, jsonls, num_proc):
    """The unchunked rows of one or more captures (each with its own jsonl, in id order) as one dataset, built in
    parallel over the captures' shards. Ids run on from one capture to the next: those of the second capture start
    after the last line of the first one's jsonl, and so on, so an id is the function's line in the jsonls' concatenation."""
    captures, attrs, jobs, first = [], [], [], 1
    for c, (src, jsonl) in enumerate(zip(srcs, jsonls)):
        check_annotated(src)
        records = read_functions(jsonl)
        root = zarr.open_group(src, mode="r")
        captures.append((src, tuple(records), first))
        attrs.append(dict(root.attrs))
        jobs += [(c, s) for s in range(root.attrs["num_shards"])]
        first += len(records)

    return Dataset.from_generator(
        rows,
        gen_kwargs={"jobs": jobs, "captures": tuple(captures)},
        num_proc=min(num_proc, len(jobs)) if num_proc and num_proc > 1 else None,
        fingerprint=uuid.uuid4().hex,  # never reuse a cached build of an earlier capture
        info=DatasetInfo(description=json.dumps(attrs[0] if len(attrs) == 1 else attrs)),
    )


@click.command()
@click.argument("paths", nargs=-1, required=True, metavar="CAPTURE... DST")
@click.option("--functions", "jsonls", multiple=True, required=True, type=click.Path(exists=True, dir_okay=False),
              help='The functions of a capture, one {"digest", "project", "path", "name", "sample", "instructions"} '
                   "per line in id order. Give one per capture, in the captures' order.")
@click.option("--validation", default=0.1, show_default=True,
              help="Random validation projects: <1 a fraction, >=1 a count. Ignored with --validation-projects.")
@click.option("--test", default=0.1, show_default=True,
              help="Random test projects: <1 a fraction, >=1 a count. Ignored with --test-projects.")
@click.option("--validation-projects", help="Fixed validation projects: comma-separated, or a file with one per line.")
@click.option("--test-projects", help="Fixed test projects: comma-separated, or a file with one per line.")
@click.option("--seed", default=42, show_default=True, help="Seed of the projects' shuffle and of --max-count's choice.")
@click.option("--max-samples", default=4000, show_default=True,
              help="Most samples in a chunk; 0 keeps every function whole.")
@click.option("--max-count", type=int, default=None,
              help="Most chunks kept per instruction sequence and split (default: keep all).")
@click.option("--dedup-splits", default="train,validation,test", show_default=True,
              help="Splits --max-count applies to (comma-separated).")
@click.option("--num-proc", type=int, default=None, help="Processes: building (one capture shard each) and chunking.")
def main(paths, jsonls, validation, test, validation_projects, test_projects, seed, max_samples, max_count,
         dedup_splits, num_proc):
    """Build the dataset from CAPTURE... into DST (the last path)."""
    if len(paths) < 2:
        raise click.UsageError("give at least one capture and the output directory")
    *srcs, dst = paths
    if len(jsonls) != len(srcs):
        raise click.UsageError(f"{len(srcs)} capture(s) but {len(jsonls)} --functions: give one per capture")
    if Path(dst).exists():
        raise click.ClickException(f"'{dst}' exists; pick a new output path")

    dataset = build(srcs, jsonls, num_proc)
    click.echo(f"rows: {len(dataset)} functions from {len(srcs)} capture(s)", err=True)

    splits = split(dataset, validation, test, seed,
                   validation_projects=read_projects(validation_projects),
                   test_projects=read_projects(test_projects))

    if max_samples:
        splits = DatasetDict({name: chunk_split(rows, max_samples, num_proc) for name, rows in splits.items()})

    if max_count is not None:
        splits, stats = deduplicate(splits, max_count, seed, [s for s in dedup_splits.split(",") if s])
        Path(dst).parent.mkdir(parents=True, exist_ok=True)
        Path(str(Path(dst)) + ".dedup-stats.json").write_text(json.dumps(stats, indent=1, default=str))

    splits.save_to_disk(dst, num_shards={name: 1 for name, rows in splits.items() if len(rows) == 0} or None)
    click.echo(f"wrote {dst}: " + ", ".join(f"{name} {len(rows)}" for name, rows in splits.items()), err=True)


if __name__ == "__main__":
    main()
