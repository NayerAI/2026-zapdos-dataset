# zapdos-dataset

`dataset.py` turns annotated scakit function captures, each holding its `samples.jsonl`, into a chunked Hugging Face dataset with train, validation and test splits. Each split comes from the capture subdirectories of its own directory. Rows of validation or test projects found in train captures are dropped, and `--max-count` caps duplicate instruction sequences within each split.

    uv sync
    uv run dataset.py --train-path recordings/train --validation-path recordings/validation \
        --test-path recordings/test --output-path DST \
        --validation-projects validation.txt --test-projects test.txt --chunk-size 4000 --max-count 10 --num-proc 16
