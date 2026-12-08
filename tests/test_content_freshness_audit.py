import pandas as pd

import recsys_vnpt.batch_runner as batch_runner


def test_content_freshness_audit_counts_catalog_and_emitted_slots():
    contents = pd.DataFrame({
        "content_id": ["a", "b", "c", "future", "invalid"],
        "publish_date": ["2025-02-20", "2025-02-16", "2025-01-22", "2025-02-21", "bad"],
    })
    report = batch_runner._content_freshness_audit(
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


def test_content_freshness_audit_streams_emitted_slots_without_materializing_a_frame(monkeypatch):
    contents = pd.DataFrame(
        {
            "content_id": ["a", "b", "c", "future", "invalid"],
            "publish_date": ["2025-02-20", "2025-02-16", "2025-01-22", "2025-02-21", "bad"],
            "content_family": ["movie", "movie", "clip", "music", "music"],
        }
    )
    original_dataframe = pd.DataFrame

    def reject_emitted_frame(data=None, *args, **kwargs):
        if isinstance(data, list) and (not data or isinstance(data[0], tuple)):
            raise AssertionError("audit materialized emitted output rows")
        return original_dataframe(data, *args, **kwargs)

    monkeypatch.setattr(batch_runner.pd, "DataFrame", reject_emitted_frame)
    report = batch_runner._content_freshness_audit(
        contents,
        "p1|r1,1#a$1#b; r2,1#a\np2|r1,1#c\np3|r1,1#future$1#invalid\n",
        "2025-02-20T23:59:10",
    )

    assert report["output_1d_slots"] == 2
    assert report["output_7d_slots"] == 3
    assert report["output_30d_slots"] == 4
    assert report["output_profiles_total"] == 3
    assert report["output_slots_total"] == 6
    assert report["output_1d_profile_coverage"] == 1 / 3
    assert report["output_7d_profile_coverage"] == 1 / 3
    assert report["output_30d_profile_coverage"] == 2 / 3
    assert report["eligible_movie_1d_contents"] == 1
    assert report["eligible_movie_7d_contents"] == 2
    assert report["eligible_clip_30d_contents"] == 1
    assert report["eligible_music_30d_contents"] == 0
    assert report["output_movie_unique_contents"] == 2
    assert report["output_movie_slots"] == 3
    assert report["output_movie_profiles"] == 1
    assert report["output_clip_unique_contents"] == 1
    assert report["output_clip_slots"] == 1
    assert report["output_music_unique_contents"] == 2
    assert report["output_music_slots"] == 2
    assert report["output_music_profiles"] == 1
