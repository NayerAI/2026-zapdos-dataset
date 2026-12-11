# zapdos-dataset

`dataset.py` turns annotated scakit function captures (zarr, after `func_annotate`) into a chunked Hugging Face dataset
split by project into "train", "validation" and "test".

    uv sync
    uv run dataset.py --capture-path CAPTURE --output-path DST \
        --validation-projects validation.txt --test-projects test.txt
    uv run dataset.py --capture-path PART1 --capture-path PART2 --output-path DST \
        --validation-projects validation.txt --test-projects test.txt --chunk-size 4000 --max-count 10

Each capture directory must hold its `records.jsonl`: line n describes the capture's function n, in the order
func_capture recorded them (for a resumed capture, the run's ready.jsonl):

    {"digest": "76e5...", "project": "android-vuln", "path": "CVE-2015-3636/.../InterfaceInit.c", "name": "bcm_usb_endpoint_dir_out", "sample": "#include <stddef.h>\n...", "instructions": 28}

The project files list one project per line (`#` starts a comment).

## Pipeline

1. **Read** (`zapdos_dataset/records.py`, `read_records`): one record, a plain dict, per captured function: its
   records.jsonl line joined with its recording (`zapdos_dataset/capture.py`, the only code that knows the zarr
   layout). Ids run on across captures, so the second capture's start after the first one's last.
2. **Per record**: `disassemble` (Thumb, immediates as `#imm`) → `crop` to the called function, from its first
   instruction to the end of its return (callees included; a function inlined into the harness is dropped) → `chunk`
   into pieces of at most `--chunk-size` samples (default 4000, 0 keeps functions whole), cut only at instruction
   starts.
3. **Deduplicate** (with `--max-count N`): keep the first N rows of each exact instruction sequence, over the whole
   dataset before the split.
4. **Split** by project: the listed validation and test projects, train gets the rest.

## Columns

"id", "trace" and "std" (float32 volts), "source" (the function's C code), "digest", "group" (its project), "path",
"name", "num_instructions" (the jsonl's static count), "num_samples", "instructions", "timestamps" (where each
instruction starts, relative to the chunk), "chunk" (the chunk's index within its function) and "offset" (its first
sample in the function's crop).
