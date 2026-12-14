# zapdos-dataset

`dataset.py` turns annotated scakit function captures, each holding its `samples.jsonl`, into a chunked Hugging Face dataset with train, validation and test splits. Each split comes from its own captures. Rows of validation or test projects found in train captures are dropped.

    uv sync
    uv run dataset.py --train-capture TRAIN1 --train-capture TRAIN2 \
        --validation-capture VALIDATION --test-capture TEST --output-path DST \
        --validation-projects validation.txt --test-projects test.txt --chunk-size 4000 --max-count 10 --num-proc 16
