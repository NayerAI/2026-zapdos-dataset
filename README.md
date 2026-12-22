# zapdos-dataset

`dataset.py` turns annotated scakit function captures, each holding its `samples.jsonl`, into a chunked Hugging Face dataset with train, validation and test splits. Each split comes from the capture subdirectories of its own directory. Rows of validation or test projects found in train captures are dropped, and `--max-count` caps duplicate instruction sequences within each split.

Functions are cut every `--chunk-cycles` cycles, wherever the instructions fall, and an instruction belongs to the chunk in which it starts. In train, each function's first cut is shifted by a random number of cycles. `--context-cycles` adds the trace around the chunk on both sides (zeros outside the function) without its instructions; `num_samples` is the length without this context.

    uv sync
    uv run dataset.py --train-path recordings/train --validation-path recordings/validation \
        --test-path recordings/test --output-path DST \
        --validation-projects validation.txt --test-projects test.txt --chunk-cycles 32 --context-cycles 32 --max-count 10 --num-proc 16

For a test-only dataset, give only `--test-path`. The dataset then holds a single `test` split, and no project lists are needed:

    uv run dataset.py --test-path recordings/crypto --output-path DST --chunk-cycles 32 --context-cycles 32 --num-proc 16
