import math
from pathlib import Path

import click
import numpy as np
from datasets import DatasetDict
from sklearn.model_selection import GroupShuffleSplit


def read_projects(value):
    """A fixed project list: a file with one project per line, or comma-separated names. None if not given."""
    if value is None:
        return None
    path = Path(value)
    names = path.read_text().splitlines() if path.is_file() else value.split(",")
    return [name.strip() for name in names if name.strip() and not name.strip().startswith("#")]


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


def fixed(rows, projects, names, option):
    """Split rows into those of the listed projects and the rest."""
    unknown = sorted(set(names) - set(projects[rows]))
    if unknown:
        raise click.ClickException(f"{option}: no functions of {', '.join(unknown)} (left to split)")
    mine = np.isin(projects[rows], names)
    return rows[mine], rows[~mine]


def split(dataset, validation, test, seed, validation_projects=None, test_projects=None):
    """Split by project into "train", "validation" and "test", each kept in row order.

    A fixed list of projects (validation_projects / test_projects) takes exactly those projects; otherwise the split
    gets randomly chosen projects, sized by validation / test. Train gets the rest."""
    projects = np.array(dataset["project"])
    total = len(set(projects))
    rows = np.arange(len(projects))

    if validation_projects and test_projects and set(validation_projects) & set(test_projects):
        raise click.ClickException("--validation-projects and --test-projects share "
                                   + ", ".join(sorted(set(validation_projects) & set(test_projects))))

    # The fixed lists first, so the random choice only draws from the projects they leave.
    if test_projects:
        test_rows, rows = fixed(rows, projects, test_projects, "--test-projects")
    if validation_projects:
        validation_rows, rows = fixed(rows, projects, validation_projects, "--validation-projects")

    if not test_projects:
        n_test = number_of_projects(test, total)
        n_validation = 0 if validation_projects else number_of_projects(validation, total)
        if n_test + n_validation >= len(set(projects[rows])):
            raise click.ClickException(f"--validation ({n_validation}) and --test ({n_test}) leave none of the "
                                       f"{len(set(projects[rows]))} projects to train on")
        test_rows, rows = take(rows, projects, n_test, seed)
    if not validation_projects:
        n_validation = number_of_projects(validation, total)
        if n_validation >= len(set(projects[rows])):
            raise click.ClickException(f"--validation ({n_validation}) leaves none of the "
                                       f"{len(set(projects[rows]))} projects to train on")
        validation_rows, rows = take(rows, projects, n_validation, seed)
    train_rows = rows

    if len(train_rows) == 0:
        raise click.ClickException("no projects left to train on")

    splits = {"train": train_rows, "validation": validation_rows, "test": test_rows}
    for name, part in splits.items():
        click.echo(f"{name}: {len(part)} rows, {len(set(projects[part]))} projects", err=True)

    return DatasetDict({name: dataset.select(sorted(part.tolist())) for name, part in splits.items()})
