"""Cap how often one instruction sequence appears in a chunked zapdos dataset (zapdos-split output).

Chunks are grouped per split by their exact "instructions" sequence (the disassembly as zapdos-functions writes it,
immediates already #imm; finer than the training targets, which also drop the memory operands' registers). Of a
sequence that appears more than --max-count times, a random sample of --max-count copies is kept (fixed --seed).
All other chunks are kept as they are, in their original order.

    zapdos-deduplicate my-dataset-split/ my-dataset-dedup/ --max-count 10
    zapdos-deduplicate my-dataset-split/ --stats-only                     # caps 1/3/10/30/100, nothing written
    zapdos-deduplicate my-dataset-split/ my-dataset-dedup/ --splits train  # validation and test copied unchanged

Next to the output (or at --stats with --stats-only) goes a JSON of the statistics printed.
"""
import collections
import hashlib
import json
import random
from pathlib import Path

import click
from datasets import DatasetDict, load_from_disk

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
    """Indices of the chunks kept at --max-count, in order: a seeded random sample of each repeated sequence."""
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
               f"{s['functions']} functions, {s['projects']} projects")
    for cap, c in s["caps"].items():
        click.echo(f"   at most {cap:>3} per sequence: {c['chunks']:>8} chunks ({c['chunks'] / s['chunks']:.1%}), "
                   f"{c['functions']} functions, {c['projects']} projects")
    for t in s["top"]:
        text = " ; ".join(t["instructions"])
        click.echo(f"   x{t['count']:<7} {len(t['instructions'])} instr, {t['functions']} functions / "
                   f"{t['projects']} projects, e.g. {', '.join(t['from'][:3])}: {text[:110]}")


@click.command()
@click.argument("src", type=click.Path(exists=True, file_okay=False))
@click.argument("dst", required=False)
@click.option("--max-count", default=10, show_default=True, help="Most chunks kept per instruction sequence.")
@click.option("--splits", default="train,validation,test", show_default=True,
              help="Splits to deduplicate (comma-separated); the others are copied unchanged.")
@click.option("--seed", default=42, show_default=True, help="Seed of the random choice of kept copies.")
@click.option("--stats-only", is_flag=True, help=f"Only print statistics at caps {'/'.join(map(str, STATS_CAPS))}.")
@click.option("--stats", "stats_path", type=click.Path(dir_okay=False), help="Where to write the statistics JSON.")
def main(src, dst, max_count, splits, seed, stats_only, stats_path):
    dataset = load_from_disk(src)
    if not isinstance(dataset, DatasetDict):
        raise click.ClickException("expected a dataset split into train/validation/test")
    if "chunk" not in next(iter(dataset.values())).column_names:
        click.echo("[!] no 'chunk' column: this does not look like zapdos-split output", err=True)
    wanted = [s for s in splits.split(",") if s in dataset]
    if not stats_only:
        if not dst:
            raise click.ClickException("DST is required unless --stats-only")
        if Path(dst).exists():
            raise click.ClickException(f"'{dst}' exists; pick a new output path")

    caps = STATS_CAPS if stats_only else tuple(sorted({*STATS_CAPS, max_count}))
    stats, out = {"src": str(Path(src).resolve()), "seed": seed, "max_count": max_count, "splits": {}}, {}
    for name, split in dataset.items():
        if name not in wanted:
            out[name] = split
            continue
        keys, functions, projects = sequence_keys(split)
        stats["splits"][name] = split_stats(split, keys, functions, projects, caps, seed)
        print_stats(name, stats["splits"][name])
        if not stats_only:
            out[name] = split.select(keep(keys, max_count, seed))

    if not stats_only:
        DatasetDict(out).save_to_disk(dst)
        stats_path = stats_path or str(Path(dst).with_name(Path(dst).name + ".dedup-stats.json"))
        click.echo(f"wrote {dst}: " + ", ".join(f"{n} {len(s)}" for n, s in out.items()))
    if stats_path:
        Path(stats_path).write_text(json.dumps(stats, indent=1, default=str))
        click.echo(f"statistics: {stats_path}")


if __name__ == "__main__":
    main()
