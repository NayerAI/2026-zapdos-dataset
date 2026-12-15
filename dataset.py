"""Build a zapdos dataset based on power trace recordings."""

import json
import re
import uuid
import random
import collections
import multiprocessing as mp
from functools import partial
from pathlib import Path

import click
from datasets import Dataset, DatasetDict, DatasetInfo
from ftst import tqdm

from zapdos_dataset.capture import Capture
from zapdos_dataset.records import process_record, read_shard, shard_jobs


def deduplicate_chunks(instructions, max_count, seed=0):
    keys = ["\n".join(sequence) for sequence in instructions]
    order = list(range(len(keys)))
    random.Random(seed).shuffle(order)

    counts = collections.Counter()
    kept = []
    for index in order:
        if counts[keys[index]] < max_count:
            counts[keys[index]] += 1
            kept.append(index)

    return sorted(kept)


def deduplicate(dataset, max_count):
    instructions = (
        sequence
        for batch in dataset.select_columns(["instructions"]).iter(batch_size=10000)
        for sequence in batch["instructions"]
    )

    return dataset.select(deduplicate_chunks(instructions, max_count))


SPLITS = ("train", "validation", "test")


def process_shard(job, chunk_size, capture_splits):
    capture_path, shard_index, first = job
    path = Path(capture_path)
    total = Capture(path).root[f"shard_{shard_index:02d}"]["func_exit_sample"].shape[0]
    worker = mp.current_process()._identity[0] if mp.current_process()._identity else 1
    records = tqdm(
        read_shard(capture_path, shard_index, first),
        total=total,
        desc=f"{path.name} shard_{shard_index:02d}",
        unit="fn",
        position=worker,
        leave=False,
    )
    rows = []
    for record in records:
        for row in process_record(record, chunk_size):
            row["capture_split"] = capture_splits[capture_path]
            rows.append(row)
    return rows


def yield_records(capture_paths, capture_splits, chunk_size, num_proc):
    jobs = shard_jobs(capture_paths)
    process = partial(process_shard, chunk_size=chunk_size, capture_splits=dict(zip(capture_paths, capture_splits)))
    with mp.Pool(num_proc) as pool:
        results = pool.imap(process, jobs)
        for rows in tqdm(results, total=len(jobs), desc="Process dataset", unit="shard", position=0):
            yield from rows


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


def split(dataset, validation_projects, test_projects):
    both = validation_projects & test_projects
    if both:
        raise click.ClickException(f"in both the validation and the test projects: {', '.join(sorted(both))}")

    listed = {"validation": validation_projects, "test": test_projects}
    projects = dataset["project"]
    capture_splits = dataset["capture_split"]

    for name, wanted in listed.items():
        found = {project for project, other in zip(projects, capture_splits) if other == name}
        missing = wanted - found
        if missing:
            raise click.ClickException(f"{name} projects without rows in their captures: {', '.join(sorted(missing))}")
        unlisted = found - wanted
        if unlisted:
            raise click.ClickException(f"{name} captures hold unlisted projects: {', '.join(sorted(unlisted))}")

    indices = {name: [] for name in SPLITS}
    for index, name in enumerate(capture_splits):
        indices[name].append(index)

    return DatasetDict({name: dataset.select(indices[name]).remove_columns("capture_split") for name in SPLITS})


@click.command()
@click.option(
    "--train-path",
    required=True,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Directory whose subdirectories are the annotated train captures.",
)
@click.option(
    "--validation-path",
    required=True,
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
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="File with validation projects. One per line.",
)
@click.option(
    "--test-projects",
    "test_projects_path",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="File with test projects. One per line.",
)
@click.option(
    "--chunk-size",
    default=4000,
    show_default=True,
    help="Samples in a chunk. 0 keeps every function whole.",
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
    default=None,
    help="Processes reading the capture shards in parallel. Default: all cores.",
)
def main(
    train_path: Path,
    validation_path: Path,
    test_path: Path,
    output_path: Path,
    validation_projects_path: Path,
    test_projects_path: Path,
    chunk_size: int,
    max_count: int|None,
    num_proc: int|None,
):
    if output_path.exists():
        raise click.ClickException(f"{output_path} already exists")

    validation_projects = read_projects(validation_projects_path)
    test_projects = read_projects(test_projects_path)

    captures = {name: find_captures(path) for name, path in zip(SPLITS, (train_path, validation_path, test_path))}
    capture_paths = tuple(path for name in SPLITS for path in captures[name])
    capture_splits = tuple(name for name in SPLITS for _ in captures[name])
    for name in SPLITS:
        click.echo(f"{len(captures[name])} {name} capture(s)", err=True)

    attrs = [Capture(capture_path).attrs for capture_path in capture_paths]
    dataset = Dataset.from_generator(
        yield_records,
        gen_kwargs={
            "capture_paths": tuple(map(str, capture_paths)),
            "capture_splits": capture_splits,
            "chunk_size": chunk_size,
            "num_proc": num_proc,
        },
        fingerprint=uuid.uuid4().hex,
        info=DatasetInfo(description=json.dumps(attrs[0] if len(attrs) == 1 else attrs)),
    )
    click.echo(f"{len(dataset)} records from {len(capture_paths)} capture(s)", err=True)

    before = len(dataset)
    dataset = drop_held_out(dataset, validation_projects | test_projects)
    dropped = before - len(dataset)
    click.echo(f"{len(dataset)} records after dropping {dropped} of validation or test projects from train", err=True)

    if max_count is not None:
        dataset = deduplicate(dataset, max_count)
        click.echo(f"{len(dataset)} records after keeping at most {max_count} duplicate instruction sequences", err=True)

    splits = split(dataset, validation_projects, test_projects)
    splits = splits.rename_column("project", "group")

    splits.save_to_disk(
        output_path,
        num_shards={name: 1 for name, records in splits.items() if len(records) == 0} or None,
    )
    click.echo(f"wrote {output_path}: " + ", ".join(f"{name} {len(records)}" for name, records in splits.items()), err=True)


if __name__ == "__main__":
    main()
