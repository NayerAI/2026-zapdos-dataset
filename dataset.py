"""Build a zapdos dataset based on power trace recordings."""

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

KEYS = ("digest", "project", "path", "name", "sample", "instructions")


def read_samples(path):
    samples = []

    with open(path) as file:
        for number, line in enumerate(file, 1):
            if not line.strip():
                continue

            try:
                sample = json.loads(line)
            except json.JSONDecodeError as error:
                raise click.ClickException(f"{path}:{number}: not JSON ({error})")

            missing = [key for key in KEYS if key not in sample] if isinstance(sample, dict) else list(KEYS)
            if missing:
                raise click.ClickException(f"{path}:{number}: missing {', '.join(missing)}")

            samples.append(sample)

    return samples


def build_dataset(capture_paths, num_proc):
    captures = []
    attrs = []
    jobs = []
    first = 1
    for capture_path in capture_paths:
        check_annotated(capture_path)
        sample_path = capture_path / "samples.jsonl"
        samples = read_samples(jsonl)
        root = zarr.open_group(capture_path, mode="r")
        captures.append((capture_path, tuple(samples), first))
        attrs.append(dict(root.attrs))
        jobs += [(c, s) for s in range(root.attrs["num_shards"])]
        first += len(records)

    return Dataset.from_generator(
        rows,
        gen_kwargs={"jobs": jobs, "captures": tuple(captures)},
        num_proc=min(num_proc, len(jobs)) if num_proc and num_proc > 1 else None,
        fingerprint=uuid.uuid4().hex,
        info=DatasetInfo(description=json.dumps(attrs[0] if len(attrs) == 1 else attrs)),
    )


def process_sample(sample):
    sample = disassemble(sample)
    sample = crop(sample)
    sample = chunk(sample)
    return sample


def yield_samples(capture_paths):
    for capture_path in capture_paths:
        check_annotated(capture_path)
        sample_path = capture_path / "samples.jsonl"
        samples = read_samples(jsonl)
        # TODO Do zarr stuff here
        yield sample


@click.command()
@click.option(
    "--capture-path",
    "capture_paths",
    multiple=True,
    required=True,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
)
@click.option(
    "--output-path",
    required=True,
    type=click.Path(exts=False, path_type=Path),
    help="File with validation projects. One per line.",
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
    "--seed",
    default=1337,
    show_default=True,
)
@click.option(
    "--chunk-size",
    default=4000,
    show_default=True,
    help="Samples in a chunk.",
)
@click.option(
    "--max-count",
    type=int,
    default=None,
    help="Only keep <max-count> duplicates of each instruction sequence.",
)
@click.option(
    "--dedup-splits",
    default="train,validation,test",
    show_default=True,
    help="Splits --max-count applies to (comma-separated)."
)
@click.option(
    "--num-proc",
    type=int,
    default=None,
)
def main(
    capture_paths: Path,
    output_path: Path,
    validation_projects_path: Path,
    test_projects_path: Path,
    seed: int,
    chunk_size: int,
    max_count: int|None,
    dedup_splits: str,
    num_proc: int|None,
):
    samples = collect_samples(capture_paths)
    num_proc = min(num_proc, len(jobs)) if num_proc and num_proc > 1 else None
    dataset = Dataset.from_generator(
        process_sample,
        samples,
        num_proc=num_proc,
        fingerprint=uuid.uuid4().hex,
        info=DatasetInfo(description=json.dumps(attrs[0] if len(attrs) == 1 else attrs)),
    )

    # TODO: Do deduplication here
    seen = set()
    dataset = dataset.filter(...)

    # TODO: Somewhere where it fits, use the names from validation_projects and test_projects to create the splits


    #dataset = build_dataset(capture_paths, num_proc)
    #click.echo(f"rows: {len(dataset)} functions from {len(srcs)} capture(s)", err=True)

    #splits = split(dataset, validation, test, seed,
    #               validation_projects=read_projects(validation_projects),
    #               test_projects=read_projects(test_projects))

    #if chunk_size:
    #    splits = DatasetDict({name: chunk_split(rows, chunk_size, num_proc) for name, rows in splits.items()})

    #if max_count is not None:
    #    splits, stats = deduplicate(splits, max_count, seed, [s for s in dedup_splits.split(",") if s])
    #    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    #    Path(str(Path(dst)) + ".dedup-stats.json").write_text(json.dumps(stats, indent=1, default=str))

    #splits.save_to_disk(dst, num_shards={name: 1 for name, rows in splits.items() if len(rows) == 0} or None)
    #click.echo(f"wrote {dst}: " + ", ".join(f"{name} {len(rows)}" for name, rows in splits.items()), err=True)


if __name__ == "__main__":
    main()
