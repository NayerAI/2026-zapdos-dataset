"""Build a zapdos dataset based on power trace recordings."""

import json
import re
import uuid
import random
import collections
from pathlib import Path

import click
import multiprocess as mp
from datasets import Dataset, DatasetDict, DatasetInfo
from ftst import tqdm

from zapdos_dataset.capture import Capture
from zapdos_dataset.records import RECORDS, process_record, read_jsonl, read_shard, shard_jobs


def deduplicate_chunks(keys, max_count, seed=0):
    order = list(range(len(keys)))
    random.Random(seed).shuffle(order)

    counts = collections.Counter()
    kept = []
    for index in order:
        if counts[keys[index]] < max_count:
            counts[keys[index]] += 1
            kept.append(index)

    return sorted(kept)


def deduplicate(dataset, max_count, names):
    """Keep at most max_count rows per instruction sequence within each split, so train duplicates never crowd out validation or test rows."""
    columns = dataset.select_columns(["instructions", "capture_split"])
    keys = {name: [] for name in names}
    indices = {name: [] for name in names}
    index = 0
    for batch in columns.iter(batch_size=10000):
        for sequence, name in zip(batch["instructions"], batch["capture_split"]):
            keys[name].append("\n".join(sequence))
            indices[name].append(index)
            index += 1

    kept = []
    for name in names:
        kept.extend(indices[name][k] for k in deduplicate_chunks(keys[name], max_count))

    return dataset.select(sorted(kept))


SPLITS = ("train", "validation", "test")


LABELS = ("id", "chunk", "project", "instructions", "capture_split")


def yield_records(jobs, capture_splits, chunk_cycles, context_cycles, kept=None):
    """The rows of kept (chunks per function id), or without it only the LABELS of all rows, which needs no traces."""
    worker = mp.current_process()._identity[0] if mp.current_process()._identity else 1
    for capture_path, shard_index, first in jobs:
        path = Path(capture_path)
        name = capture_splits[capture_path]
        records = tqdm(
            read_shard(capture_path, shard_index, first, traces=kept is not None),
            total=Capture(path).root[f"shard_{shard_index:02d}"]["func_exit_sample"].shape[0],
            desc=f"{path.name} shard_{shard_index:02d}",
            unit="fn",
            position=worker,
            leave=False,
        )
        for record in records:
            for row in process_record(record, chunk_cycles, context_cycles, random_offset=name == "train"):
                row["capture_split"] = name
                if kept is None:
                    yield {key: row[key] for key in LABELS}
                elif row["chunk"] in kept[row["id"]]:
                    yield row


def find_captures(path: Path):
    """The capture subdirectories of a directory, ordered by the first line they hold (capture_A-B), then by name."""

    def key(capture):
        numbers = re.findall(r"\d+", capture.name)
        return (int(numbers[0]) if numbers else -1, capture.name)

    captures = sorted((sub for sub in path.iterdir() if (sub / "zarr.json").is_file()), key=key)
    if not captures:
        raise click.ClickException(f"{path} holds no capture subdirectories")
    return tuple(captures)


def read_projects(path: Path):
    data = path.read_text()
    lines = data.splitlines()
    projects = {line.strip() for line in lines if line.strip()}
    return projects


def drop_held_out(dataset, held_out):
    """Make sure there are no projects from val or test in train."""
    keep = [
        index
        for index, (project, name) in enumerate(zip(dataset["project"], dataset["capture_split"]))
        if not (name == "train" and project in held_out)
    ]
    return dataset.select(keep)


def check_captures(captures, validation_projects, test_projects):
    """Before any processing: every listed project has functions in its split's captures, and those captures hold no other project."""
    both = validation_projects & test_projects
    if both:
        raise click.ClickException(f"in both the validation and the test projects: {', '.join(sorted(both))}")

    for name, wanted in {"validation": validation_projects, "test": test_projects}.items():
        found = {line["project"] for path in captures[name] for line in read_jsonl(path / RECORDS)}
        missing = wanted - found
        if missing:
            raise click.ClickException(f"{name} projects without functions in their captures: {', '.join(sorted(missing))}")
        unlisted = found - wanted
        if unlisted:
            raise click.ClickException(f"{name} captures hold unlisted projects: {', '.join(sorted(unlisted))}")


def warn_lost(dataset, listed, stage):
    """Warn about listed validation or test projects that have no rows left after a stage."""
    found = collections.defaultdict(set)
    for project, name in zip(dataset["project"], dataset["capture_split"]):
        found[name].add(project)

    for name, wanted in listed.items():
        lost = wanted - found[name]
        if lost:
            click.echo(f"Warning: {name} projects without rows {stage}: {', '.join(sorted(lost))}", err=True)


def split(dataset, names):
    indices = {name: [] for name in names}
    for index, name in enumerate(dataset["capture_split"]):
        indices[name].append(index)

    return DatasetDict({name: dataset.select(indices[name]).remove_columns("capture_split") for name in names})


def check_options(train_path, validation_path, validation_projects_path, test_projects_path):
    """Either all of train, validation and their project lists, or only a test path for a test-only dataset."""
    full = (train_path, validation_path, validation_projects_path, test_projects_path)
    if all(option is not None for option in full):
        return SPLITS
    if all(option is None for option in full):
        return ("test",)
    raise click.ClickException(
        "give --train-path, --validation-path, --validation-projects and --test-projects together, "
        "or only --test-path for a test-only dataset"
    )


@click.command()
@click.option(
    "--train-path",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Directory whose subdirectories are the annotated train captures. Leave out, with the validation options, for a test-only dataset.",
)
@click.option(
    "--validation-path",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Directory whose subdirectories are the annotated validation captures.",
)
@click.option(
    "--test-path",
    required=True,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Directory whose subdirectories are the annotated test captures.",
)
@click.option(
    "--output-path",
    required=True,
    type=click.Path(path_type=Path),
    help="Where to save the dataset.",
)
@click.option(
    "--validation-projects",
    "validation_projects_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="File with validation projects. One per line. Not used for a test-only dataset.",
)
@click.option(
    "--test-projects",
    "test_projects_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="File with test projects. One per line. Not used for a test-only dataset.",
)
@click.option(
    "--chunk-cycles",
    default=32,
    show_default=True,
    help="Device cycles in a chunk. 0 keeps every function whole. Train chunks start at a random cycle per function.",
)
@click.option(
    "--context-cycles",
    default=0,
    show_default=True,
    help="Device cycles of context on each side of a chunk's trace. Their instructions are not in the chunk.",
)
@click.option(
    "--max-count",
    type=int,
    default=None,
    help="Only keep <max-count> duplicates of each instruction sequence.",
)
@click.option(
    "--num-proc",
    type=int,
    default=mp.cpu_count(),
    help="Processes reading the capture shards in parallel. Default: all cores.",
)
def main(
    train_path: Path|None,
    validation_path: Path|None,
    test_path: Path,
    output_path: Path,
    validation_projects_path: Path|None,
    test_projects_path: Path|None,
    chunk_cycles: int,
    context_cycles: int,
    max_count: int|None,
    num_proc: int,
):
    if output_path.exists():
        raise click.ClickException(f"{output_path} already exists")

    names = check_options(train_path, validation_path, validation_projects_path, test_projects_path)
    paths = {"train": train_path, "validation": validation_path, "test": test_path}
    captures = {name: find_captures(paths[name]) for name in names}
    listed = {}
    if "train" in names:
        listed = {"validation": read_projects(validation_projects_path), "test": read_projects(test_projects_path)}
        check_captures(captures, listed["validation"], listed["test"])
    capture_paths = tuple(path for name in names for path in captures[name])
    capture_splits = tuple(name for name in names for _ in captures[name])
    for name in names:
        click.echo(f"{len(captures[name])} {name} capture(s)", err=True)

    # First only the labels, to choose the rows before any trace is written
    options = {
        "jobs": shard_jobs(capture_paths),
        "capture_splits": dict(zip(map(str, capture_paths), capture_splits)),
        "chunk_cycles": chunk_cycles,
        "context_cycles": context_cycles,
    }
    num_proc = min(num_proc, len(options["jobs"]))
    dataset = Dataset.from_generator(
        yield_records, gen_kwargs=options, num_proc=num_proc, fingerprint=uuid.uuid4().hex
    )
    click.echo(f"{len(dataset)} records from {len(capture_paths)} capture(s)", err=True)

    if "train" in names:
        before = len(dataset)
        dataset = drop_held_out(dataset, listed["validation"] | listed["test"])
        dropped = before - len(dataset)
        click.echo(f"{len(dataset)} records after dropping {dropped} of validation or test projects from train", err=True)
        warn_lost(dataset, listed, "after cropping (all their functions were inlined)")

    if max_count is not None:
        dataset = deduplicate(dataset, max_count, names)
        click.echo(f"{len(dataset)} records after keeping at most {max_count} duplicate instruction sequences per split", err=True)
        warn_lost(dataset, listed, "after deduplication")

    kept = collections.defaultdict(set)
    for index, number in zip(dataset["id"], dataset["chunk"]):
        kept[index].add(number)

    attrs = [Capture(capture_path).attrs for capture_path in capture_paths]
    dataset = Dataset.from_generator(
        yield_records,
        gen_kwargs={**options, "kept": kept},
        num_proc=num_proc,
        fingerprint=uuid.uuid4().hex,
        info=DatasetInfo(description=json.dumps(attrs[0] if len(attrs) == 1 else attrs)),
    )

    splits = split(dataset, names)
    splits = splits.rename_column("project", "group")

    splits.save_to_disk(
        output_path,
        num_shards={name: 1 for name, records in splits.items() if len(records) == 0} or None,
    )
    click.echo(f"wrote {output_path}: " + ", ".join(f"{name} {len(records)}" for name, records in splits.items()), err=True)


if __name__ == "__main__":
    main()
