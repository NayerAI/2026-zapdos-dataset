# zapdos-dataset

`dataset.py` turns annotated scakit function captures, each holding its `records.jsonl`, into a chunked Hugging Face dataset split by project into train, validation and test.

    uv sync
    uv run dataset.py --capture-path CAPTURE1 --capture-path CAPTURE2 --output-path DST \
        --validation-projects validation.txt --test-projects test.txt --chunk-size 4000 --max-count 10 --num-proc 16
