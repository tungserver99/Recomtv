import pandas as pd
from scipy import sparse

from recsys_vnpt.content_scorer import ContentScope, build_history_context
from recsys_vnpt.retrieval import ProfileHistoryIndex
from recsys_vnpt.rule_scorer import history_features, rule_history


def test_profile_history_index_returns_requested_profiles_in_input_order_stably():
    history = pd.DataFrame(
        {
            "profile_id": ["p2", "p1", "p2", "p3", "p1"],
            "content_id": ["b1", "a1", "b2", "c1", "a2"],
            "event": [1, 2, 3, 4, 5],
        }
    )

    indexed = ProfileHistoryIndex.build(history)

    selected = indexed.select(history, ["p1", "missing", "p2"])

    assert selected[["profile_id", "content_id", "event"]].to_dict("records") == [
        {"profile_id": "p1", "content_id": "a1", "event": 2},
        {"profile_id": "p1", "content_id": "a2", "event": 5},
        {"profile_id": "p2", "content_id": "b1", "event": 1},
        {"profile_id": "p2", "content_id": "b2", "event": 3},
    ]
    assert history["event"].tolist() == [1, 2, 3, 4, 5]


def test_profile_history_index_returns_empty_frame_for_profiles_without_history():
    history = pd.DataFrame({"profile_id": ["p1"], "content_id": ["a"]})

    selected = ProfileHistoryIndex.build(history).select(history, ["p2"])

    assert selected.empty
    assert selected.columns.tolist() == history.columns.tolist()


def test_indexed_rule_history_features_match_full_history_features():
    interactions = pd.DataFrame(
        {
            "profile_id": ["p2", "p1", "p2", "p1", "p3"],
            "content_id": ["c2", "c1", "c3", "c4", "c1"],
            "create_date": pd.to_datetime(
                ["2025-01-02", "2025-01-01", "2025-01-03", "2025-01-04", "2025-01-02"]
            ),
            "duration": [20.0, 10.0, 30.0, 40.0, 50.0],
        }
    )
    membership = pd.DataFrame(
        {"content_id": ["c1", "c2", "c3", "c4"], "rule_id": ["1", "1", "2", "2"]}
    )
    rules = pd.DataFrame(
        {
            "rule_id": ["1", "2"],
            "rule_index": [0, 1],
            "rule_catalog_contents": [2, 2],
        }
    )
    prepared = rule_history(interactions, pd.Timestamp("2025-01-05"), membership)
    indexed = ProfileHistoryIndex.build(prepared[0])
    profiles = pd.Series(["p1", "p2"])

    reference = history_features(
        interactions, pd.Timestamp("2025-01-05"), profiles, membership, rules, prepared
    )
    actual = history_features(
        interactions,
        pd.Timestamp("2025-01-05"),
        profiles,
        membership,
        rules,
        prepared,
        profile_history_index=indexed,
    )

    pd.testing.assert_frame_equal(actual, reference)


def test_indexed_content_context_matches_full_scan():
    interactions = pd.DataFrame(
        {
            "profile_id": ["p2", "p1", "p2", "p1"],
            "content_id": ["c2", "c1", "c1", "c2"],
            "create_date": pd.to_datetime(
                ["2025-01-02", "2025-01-01", "2025-01-03", "2025-01-04"]
            ),
        }
    )
    scope = ContentScope(
        contents=pd.DataFrame(
            {"family_index": [0, 1], "category_index": [0, 1]}
        ),
        index={"c1": 0, "c2": 1},
        contents_by_rule={},
        rules_by_content={},
        tag_matrix=sparse.csr_matrix([[1.0], [1.0]], dtype="float32"),
        tag_idf=[],
        tag_norm=[],
    )
    profiles = pd.Series(["p1", "p2"])

    full_scan = build_history_context(
        profiles, interactions, pd.Timestamp("2025-01-03"), scope
    )
    indexed = build_history_context(
        profiles,
        interactions,
        pd.Timestamp("2025-01-03"),
        scope,
        profile_history_index=ProfileHistoryIndex.build(interactions),
    )

    assert full_scan.profile_index == indexed.profile_index
    assert (full_scan.user_tags != indexed.user_tags).nnz == 0
    assert (full_scan.family_affinity != indexed.family_affinity).nnz == 0
    assert (full_scan.category_affinity != indexed.category_affinity).nnz == 0
    assert full_scan.events.tolist() == indexed.events.tolist()
    assert full_scan.unique_contents.tolist() == indexed.unique_contents.tolist()
