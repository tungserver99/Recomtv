import pandas as pd

from recsys_vnpt.batch_runner import _content_freshness_audit


def test_content_freshness_audit_counts_catalog_and_emitted_slots():
    contents = pd.DataFrame({
        "content_id": ["a", "b", "c", "future", "invalid"],
        "publish_date": ["2025-02-20", "2025-02-16", "2025-01-22", "2025-02-21", "bad"],
    })
    report = _content_freshness_audit(
        contents,
        "p1|r1,1#a$1#b; r2,1#a\np2|r1,1#c\n",
        "2025-02-20T23:59:10",
    )
    assert report["eligible_1d_contents"] == 1
    assert report["eligible_7d_contents"] == 2
    assert report["eligible_30d_contents"] == 3
    assert report["output_7d_unique_contents"] == 2
    assert report["output_7d_slots"] == 3
    assert report["output_7d_profiles"] == 1
    assert report["publish_date_missing_or_invalid"] == 1
