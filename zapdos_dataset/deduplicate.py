"""Cap how often one instruction sequence appears among the chunks of a split.

Chunks are grouped per split by their exact "instructions" sequence (immediates already #imm). Of a sequence that
appears more than max_count times, a seeded random sample of max_count copies is kept; all other chunks are kept as
they are, in their original order.
"""
import collections
import hashlib
import random

import click
from datasets import DatasetDict

STATS_CAPS = (1, 3, 10, 30, 100)


def sequence_keys(split):
    """Per chunk: a digest of its instruction sequence, its function id and its project."""
    project = "group" if "group" in split.column_names else "project"
    meta = split.select_columns(["instructions", "id", project])
    keys, functions, projects = [], [], []
    for batch in meta.iter(batch_size=10000):
        keys += [hashlib.md5("\n".join(i).encode()).hexdigest() for i in batch["instructions"]]
        functions += batch["id"]
        projects += batch[project]
    return keys, functions, projects


def keep(keys, max_count, seed):
    """Indices of the chunks kept at max_count, in order: a seeded random sample of each repeated sequence."""
    rng = random.Random(seed)
    groups = collections.defaultdict(list)
    for row, key in enumerate(keys):
        groups[key].append(row)
    kept = []
    for key in sorted(groups):
        rows = groups[key]
        kept += rows if len(rows) <= max_count else rng.sample(rows, max_count)
    return sorted(kept)


def split_stats(split, keys, functions, projects, caps, seed, top=10):
    counts = collections.Counter(keys)
    names = split["name"] if "name" in split.column_names else [str(f) for f in functions]
    out = {"chunks": len(keys), "distinct_sequences": len(counts), "functions": len(set(functions)),
           "projects": len(set(projects)), "caps": {}}
    for cap in caps:
        rows = keep(keys, cap, seed)
        out["caps"][cap] = {"chunks": len(rows), "functions": len({functions[r] for r in rows}),
                            "projects": len({projects[r] for r in rows})}
    first = {}
    for row, key in enumerate(keys):
        first.setdefault(key, row)
    out["top"] = []
    for key, count in counts.most_common(top):
        where = collections.Counter((projects[r], names[r]) for r, k in enumerate(keys) if k == key)
        out["top"].append({"count": count, "instructions": split[first[key]]["instructions"],
                           "functions": len(where), "projects": len({p for p, _ in where}),
                           "from": [f"{p}/{n} x{c}" for (p, n), c in where.most_common(5)]})
    return out


def print_stats(name, s):
    click.echo(f"== {name}: {s['chunks']} chunks, {s['distinct_sequences']} distinct sequences, "
               f"{s['functions']} functions, {s['projects']} projects", err=True)
    for cap, c in s["caps"].items():
        share = c["chunks"] / s["chunks"] if s["chunks"] else 0
        click.echo(f"   at most {cap:>3} per sequence: {c['chunks']:>8} chunks ({share:.1%}), "
                   f"{c['functions']} functions, {c['projects']} projects", err=True)
    for t in s["top"]:
        text = " ; ".join(t["instructions"])
        click.echo(f"   x{t['count']:<7} {len(t['instructions'])} instr, {t['functions']} functions / "
                   f"{t['projects']} projects, e.g. {', '.join(t['from'][:3])}: {text[:110]}", err=True)


def deduplicate(dataset, max_count, seed, splits):
    """The dataset with at most max_count chunks per instruction sequence in each of splits, and the statistics."""
    caps = tuple(sorted({*STATS_CAPS, max_count}))
    stats, out = {"seed": seed, "max_count": max_count, "splits": {}}, {}
    for name, split in dataset.items():
        if name not in splits or len(split) == 0:
            out[name] = split
            continue
        keys, functions, projects = sequence_keys(split)
        stats["splits"][name] = split_stats(split, keys, functions, projects, caps, seed)
        print_stats(name, stats["splits"][name])
        out[name] = split.select(keep(keys, max_count, seed))
    return DatasetDict(out), stats
