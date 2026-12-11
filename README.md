# zapdos-dataset

`dataset.py` turns one or more annotated scakit function captures (zarr, after `func_annotate`) into a chunked Hugging
Face dataset split by project into "train", "validation" and "test". It replaces zapdos-functions, zapdos-split
(2026-zapdos-splitting) and zapdos-deduplicate; its helpers are in `zapdos_dataset/`.

    uv sync   # or: pip install "git+https://github.com/NayerAI/2026-zapdos-dataset.git@main" (installs `zapdos-dataset`)
    uv run dataset.py CAPTURE DST --functions functions.jsonl
    uv run dataset.py PART1 PART2 DST --functions part1.jsonl --functions part2.jsonl --num-proc 16
    uv run dataset.py CAPTURE DST --functions functions.jsonl --test-projects test.txt --validation-projects a,b

## Steps

1. **Rows.** One row per captured function: the mean trace and its standard deviation in volts, cropped to the called
   function itself, from its first instruction to the end of its return (callees included, the harness's call setup and
   trigger code left out). A function the compiler inlined into the harness has no call to crop to and is skipped.
   Give each capture its own `--functions` jsonl, in the captures' order; line n of it is the capture's function n:

       {"digest": "76e5...", "project": "android-vuln", "path": "CVE-2015-3636/.../InterfaceInit.c", "name": "bcm_usb_endpoint_dir_out", "sample": "#include <stddef.h>\n...", "instructions": 28}

   Ids run on across captures: the second capture's functions start after the last line of the first jsonl, and so
   on, so a row's "id" is its function's line in the jsonls concatenated. `--num-proc` builds the captures' shards in
   parallel.

2. **Split by project**, so all functions of a project land in the same split. Either fixed lists,
   `--test-projects` / `--validation-projects` (comma-separated names, or a file with one project per line, `#` for
   comments), or seeded random projects (scikit-learn's `GroupShuffleSplit`, `--seed`) sized by `--test` /
   `--validation`: below 1 a fraction of all projects, rounded up, 1 or more a project count (by default 10% each).
   The two can be mixed, e.g. a fixed test list and a random validation set drawn from the other projects. Train gets
   the rest.

3. **Chunks** of at most `--max-samples` samples (default 4000; 0 keeps functions whole), cut only at instruction
   starts, each split on its own, in parallel with `--num-proc`. A chunk gets exactly the instructions that start in
   it, with "timestamps" relative to its first sample.

4. **Deduplicate** (optional, `--max-count N`): per split, of an instruction sequence that appears in more than N
   chunks keep a seeded random sample of N (`--dedup-splits` picks the splits). Statistics are printed and written
   next to the output as `DST.dedup-stats.json`.

## Columns

"id", "trace" and "std" (float32 volts), "source" (the function's C sample), "digest", "group" (its project), "path",
"name", "num_instructions" (the jsonl's static count), "num_samples", "instructions" (Thumb disassembly, immediates as
`#imm`), "timestamps", "chunk" (the chunk's index within its function) and "offset" (its first sample in the function's
trace). With `--max-samples 0` the rows stay whole, keep "project" and "cycles" (the trigger pulse's cycles) and have
no "chunk" or "offset".
