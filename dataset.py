"""Build a zapdos dataset based on power trace recordings."""

import json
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


def process_shard(job, chunk_size):
    capture_path, shard_index, first = job
    rows = []
    for record in read_shard(capture_path, shard_index, first):
        rows.extend(process_record(record, chunk_size))
    return rows


def yield_records(capture_paths, chunk_size, num_proc):
    jobs = shard_jobs(capture_paths)
    with mp.Pool(num_proc) as pool:
        results = pool.imap(partial(process_shard, chunk_size=chunk_size), jobs)
        for rows in tqdm(results, total=len(jobs), desc="Process dataset"):
            yield from rows


def read_projects(path: Path):
    data = path.read_text()
    lines = data.splitlines()
    projects = {line.strip() for line in lines if line.strip()}
    return projects


def split(dataset, validation_projects, test_projects):
    both = validation_projects & test_projects
    if both:
        raise click.ClickException(f"in both the validation and the test projects: {', '.join(sorted(both))}")

    missing = (validation_projects | test_projects) - set(dataset.unique("project"))
    if missing:
        raise click.ClickException(f"listed projects without any rows: {', '.join(sorted(missing))}")

    names = []
    for project in dataset["project"]:
        if project in validation_projects:
            names.append("validation")
        elif project in test_projects:
            names.append("test")
        else:
            names.append("train")

    return DatasetDict(
        {
            name: dataset.select([index for index, other in enumerate(names) if other == name])
            for name in ("train", "validation", "test")
        }
    )


@click.command()
@click.option(
    "--capture-path",
    "capture_paths",
    multiple=True,
    required=True,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Annotated capture holding its records.jsonl. Repeat for several captures.",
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
    capture_paths: tuple[Path, ...],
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

    attrs = [Capture(capture_path).attrs for capture_path in capture_paths]
    dataset = Dataset.from_generator(
        yield_records,
        gen_kwargs={"capture_paths": tuple(map(str, capture_paths)), "chunk_size": chunk_size, "num_proc": num_proc},
        fingerprint=uuid.uuid4().hex,
        info=DatasetInfo(description=json.dumps(attrs[0] if len(attrs) == 1 else attrs)),
    )
    click.echo(f"{len(dataset)} records from {len(capture_paths)} capture(s)", err=True)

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
