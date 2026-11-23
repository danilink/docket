import math

import pytest

from docket.embeddings import cosine, margin, nearest


def test_a_vector_is_identical_to_itself() -> None:
    assert cosine((0.6, 0.8), (0.6, 0.8)) == pytest.approx(1.0)


def test_orthogonal_vectors_have_nothing_in_common() -> None:
    assert cosine((1.0, 0.0), (0.0, 1.0)) == pytest.approx(0.0)


def test_the_length_of_a_vector_does_not_matter() -> None:
    assert cosine((1.0, 1.0), (3.0, 3.0)) == pytest.approx(1.0)


def test_a_zero_vector_is_similar_to_nothing() -> None:
    assert cosine((0.0, 0.0), (1.0, 0.0)) == 0.0


def test_nearest_ranks_the_candidates_by_similarity() -> None:
    query = (1.0, 0.0)
    candidates = {
        "far": (0.0, 1.0),
        "close": (math.cos(0.1), math.sin(0.1)),
        "closer": (math.cos(0.05), math.sin(0.05)),
    }

    ranked = nearest(query, candidates, k=2)

    assert [name for name, _ in ranked] == ["closer", "close"]


def test_the_margin_is_how_far_ahead_the_first_is() -> None:
    assert margin([("screw-m6", 0.894), ("nut-m6", 0.876)]) == pytest.approx(0.018)


def test_with_one_candidate_there_is_no_margin() -> None:
    assert margin([("washer-8", 0.777)]) is None
