import pandas as pd

from recsys_vnpt.retrieval import consumed_content_ids_by_policy


def test_family_policy_blocks_movie_clip_and_only_recent_music():
    history = pd.DataFrame({
        "profile_id": ["p", "p", "p", "p"],
        "content_id": ["movie", "clip", "music_recent", "music_old"],
        "create_date": [
            "2025-02-10T00:00:00", "2024-01-01T00:00:00", "2025-02-19T23:59:11", "2025-02-18T23:58:10"
        ],
    })
    contents = pd.DataFrame({
        "content_id": ["movie", "clip", "music_recent", "music_old"],
        "content_family": ["movie", "clip", "music", "music"],
    })
    blocked = consumed_content_ids_by_policy(
        history, contents, "2025-02-20T23:59:10", policy="by_family", music_cooldown_hours=24
    )
    assert blocked["p"] == {"movie", "clip", "music_recent"}


def test_legacy_consumed_policy_keeps_every_loaded_event_excluded():
    history = pd.DataFrame({"profile_id": ["p"], "content_id": ["old_music"]})
    blocked = consumed_content_ids_by_policy(history, pd.DataFrame(), None)
    assert blocked == {"p": {"old_music"}}
