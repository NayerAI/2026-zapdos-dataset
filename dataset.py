"""Build a zapdos dataset from power trace recordings.

    python dataset.py --capture-path CAPTURE [--capture-path CAPTURE ...] --output-path DST \
        --validation-projects validation.txt --test-projects test.txt [--chunk-size 4000] [--max-count N]

Each capture directory is an annotated scakit capture holding its records.jsonl (line n: function n). The pipeline:

1. read_records: one record per captured function, over all captures (zapdos_dataset/records.py, capture.py)
2. per record: disassemble -> crop -> chunk, so one record becomes one or more rows
3. deduplicate: at most --max-count rows per instruction sequence, over the whole dataset
4. split by project: the listed validation and test projects, train gets the rest; "project" is saved as "group"
"""
import json
import uuid
from pathlib import Path

import click
from datasets import Dataset, DatasetDict, DatasetInfo

from zapdos_dataset.capture import Capture
from zapdos_dataset.deduplicate import deduplicate
from zapdos_dataset.records import process_record, read_records


def rows(capture_paths, chunk_size):
    for record in read_records(capture_paths):
        yield from process_record(record, chunk_size)


def read_projects(path):
    """The projects listed in a file, one per line (blank lines and # comments ignored)."""
    names = [line.split("#", 1)[0].strip() for line in Path(path).read_text().splitlines()]
    return {name for name in names if name}


def split(dataset, validation_projects, test_projects):
    """Train, validation and test by project: the listed ones, train the rest. Each keeps the rows' order."""
    both = validation_projects & test_projects
    if both:
        raise click.ClickException(f"in both the validation and the test projects: {', '.join(sorted(both))}")
    present = set(dataset.unique("project"))
    missing = (validation_projects | test_projects) - present
    if missing:
        raise click.ClickException(f"listed projects without any rows: {', '.join(sorted(missing))}")

    projects = dataset["project"]
    names = ["validation" if p in validation_projects else "test" if p in test_projects else "train" for p in projects]
    return DatasetDict({name: dataset.select([i for i, n in enumerate(names) if n == name])
                        for name in ("train", "validation", "test")})


@click.command()
@click.option("--capture-path", "capture_paths", multiple=True, required=True,
              type=click.Path(exists=True, file_okay=False, path_type=Path),
              help="An annotated capture holding its records.jsonl. Repeat for several captures.")
@click.option("--output-path", required=True, type=click.Path(path_type=Path), help="Where to save the dataset.")
@click.option("--validation-projects", "validation_projects_path", required=True,
              type=click.Path(exists=True, dir_okay=False, path_type=Path),
              help="File with validation projects. One per line.")
@click.option("--test-projects", "test_projects_path", required=True,
              type=click.Path(exists=True, dir_okay=False, path_type=Path),
              help="File with test projects. One per line.")
@click.option("--chunk-size", default=4000, show_default=True,
              help="Most samples in a chunk; 0 keeps every function whole.")
@click.option("--max-count", type=int, default=None,
              help="Keep at most this many rows with the same instruction sequence (default: all).")
def main(capture_paths, output_path, validation_projects_path, test_projects_path, chunk_size, max_count):
    if output_path.exists():
        raise click.ClickException(f"{output_path} exists; pick a new output path")
    validation_projects = read_projects(validation_projects_path)
    test_projects = read_projects(test_projects_path)

    attrs = [Capture(path).attrs for path in capture_paths]
    dataset = Dataset.from_generator(
        rows,
        gen_kwargs={"capture_paths": tuple(map(str, capture_paths)), "chunk_size": chunk_size},
        fingerprint=uuid.uuid4().hex,  # never reuse a cached build of an earlier capture
        info=DatasetInfo(description=json.dumps(attrs[0] if len(attrs) == 1 else attrs)),
    )
    click.echo(f"{len(dataset)} rows from {len(capture_paths)} capture(s)", err=True)

    if max_count is not None:
        dataset = deduplicate(dataset, max_count)
        click.echo(f"{len(dataset)} rows after keeping at most {max_count} per instruction sequence", err=True)

    splits = split(dataset, validation_projects, test_projects).rename_column("project", "group")
    splits.save_to_disk(output_path, num_shards={name: 1 for name, part in splits.items() if len(part) == 0} or None)
    click.echo(f"wrote {output_path}: " + ", ".join(f"{name} {len(part)}" for name, part in splits.items()), err=True)


if __name__ == "__main__":
    main()
