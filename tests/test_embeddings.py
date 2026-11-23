import math

import pytest

from docket.embeddings import cosine, nearest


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
