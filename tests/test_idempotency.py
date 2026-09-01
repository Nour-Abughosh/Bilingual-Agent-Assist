import json

from Ingestion.ingest import OUTPUT_PATH, main


def test_running_the_pipeline_twice_gives_the_same_output():
    records_run1 = main()
    output_run1 = json.loads(OUTPUT_PATH.read_text(encoding="utf-8"))

    records_run2 = main()
    output_run2 = json.loads(OUTPUT_PATH.read_text(encoding="utf-8"))

    assert len(records_run1) == len(records_run2)
    assert output_run1 == output_run2

    ids_run2 = [r["id"] for r in records_run2]
    assert len(ids_run2) == len(set(ids_run2)), "duplicate ids after a second run"
