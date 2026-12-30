# zapdos-dataset

`dataset.py` turns annotated scakit function captures, each holding its `samples.jsonl`, into a chunked Hugging Face dataset with train, validation and test splits. Each split comes from the capture subdirectories of its own directory. Rows of validation or test projects found in train captures are dropped, and `--max-count` caps duplicate instruction sequences within train and validation. Test functions stay complete.

Functions are cut every `--chunk-size` samples at cycle starts, which are found in the trace. In train, the first cut is random. An instruction belongs to the chunk in which it starts. `--context` adds samples of the trace on both sides of a chunk, zeros outside the function.

    uv sync
    uv run dataset.py --train-path recordings/train --validation-path recordings/validation \
        --test-path recordings/test --output-path DST \
        --validation-projects validation.txt --test-projects test.txt --chunk-size 4000 --context 4000 --max-count 10 --num-proc 16

For a test-only dataset, give only `--test-path`. The dataset then holds a single `test` split, and no project lists are needed:

    uv run dataset.py --test-path recordings/crypto --output-path DST --chunk-size 4000 --context 4000 --num-proc 16
