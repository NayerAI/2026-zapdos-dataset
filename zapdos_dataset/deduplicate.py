"""Cap how often one instruction sequence appears among the rows."""

import collections


def keep(instructions, max_count):
    """Indices of the rows to keep: of each exact instruction sequence, its first max_count occurrences, in order."""
    counts = collections.Counter()
    kept = []
    for index, sequence in enumerate(instructions):
        key = "\n".join(sequence)
        if counts[key] < max_count:
            counts[key] += 1
            kept.append(index)

    return kept


def deduplicate(dataset, max_count):
    """The dataset with at most max_count rows per instruction sequence, in the original order."""
    instructions = (
        sequence
        for batch in dataset.select_columns(["instructions"]).iter(batch_size=10000)
        for sequence in batch["instructions"]
    )

    return dataset.select(keep(instructions, max_count))
