from collections.abc import Sequence

import pytest

from docket.catalog import CatalogItem, embedding_text
from docket.documents import Sku
from docket.llm import CallFailure, Unavailable
from docket.matching import (
    CatalogMatcher,
    Matched,
    MatchQuality,
    MatchRule,
    Unsure,
    best_rule,
    decide_hybrid,
    decide_match,
    evaluate_matching,
    index_catalog,
    match_quality,
    match_text,
    recall_at_k,
)
from tests.doubles import MemoryStore, TableEmbedder

NUT = CatalogItem(sku=Sku("nut-m6"), description="Tuerca hexagonal M6")
SCREW = CatalogItem(sku=Sku("screw-m6"), description="Tornillo hexagonal M6")
TABLE = {
    embedding_text(NUT): (1.0, 0.0),
    embedding_text(SCREW): (0.0, 1.0),
    "tuerca M6": (0.9, 0.1),
}


async def test_indexing_embeds_the_text_of_every_article_in_one_call() -> None:
    embedder = TableEmbedder(TABLE)
    store = MemoryStore()

    assert await index_catalog([NUT, SCREW], embedder, store, model="m") == 2
    assert embedder.calls == [(embedding_text(NUT), embedding_text(SCREW))]
    assert set(store.rows) == {("nut-m6", "m"), ("screw-m6", "m")}


async def test_a_text_is_matched_with_the_nearest_articles() -> None:
    embedder = TableEmbedder(TABLE)
    store = MemoryStore()
    await index_catalog([NUT, SCREW], embedder, store, model="m")

    ranked = await match_text("tuerca M6", embedder, store, model="m", k=2)

    assert isinstance(ranked, list)
    assert [sku for sku, _ in ranked] == ["nut-m6", "screw-m6"]


class DownEmbedder:
    async def embed(self, texts: Sequence[str]) -> CallFailure:
        return Unavailable("connection: refused")


async def test_an_embedder_that_is_down_indexes_nothing() -> None:
    store = MemoryStore()

    assert await index_catalog([NUT], DownEmbedder(), store, model="m") == Unavailable(
        "connection: refused"
    )
    assert store.rows == {}


async def test_an_embedder_that_is_down_matches_nothing() -> None:
    result = await match_text("tuerca M6", DownEmbedder(), MemoryStore(), model="m")

    assert result == Unavailable("connection: refused")


async def test_indexing_again_only_embeds_the_articles_whose_text_changed() -> None:
    embedder = TableEmbedder(TABLE)
    store = MemoryStore()
    await index_catalog([NUT, SCREW], embedder, store, model="m")
    renamed = CatalogItem(sku=Sku("screw-m6"), description="Tornillo hexagonal M6 x 20")

    await index_catalog([NUT, renamed], embedder, store, model="m")

    assert embedder.calls[-1] == (embedding_text(renamed),)


async def test_another_model_embeds_every_article_again() -> None:
    embedder = TableEmbedder(TABLE)
    store = MemoryStore()
    await index_catalog([NUT, SCREW], embedder, store, model="old")

    await index_catalog([NUT, SCREW], embedder, store, model="new")

    assert embedder.calls[-1] == (embedding_text(NUT), embedding_text(SCREW))


async def test_nothing_changed_nothing_is_embedded() -> None:
    embedder = TableEmbedder(TABLE)
    store = MemoryStore()
    await index_catalog([NUT], embedder, store, model="m")

    await index_catalog([NUT], embedder, store, model="m")

    assert len(embedder.calls) == 1


def test_a_first_place_ahead_by_the_margin_is_a_match() -> None:
    ranked = [(Sku("nut-m6"), 0.79), (Sku("screw-m6"), 0.74)]

    assert decide_match(ranked, MatchRule(min_margin=0.04)) == Matched(Sku("nut-m6"), 0.79)


def test_a_first_place_by_a_hair_is_unsure() -> None:
    ranked = [(Sku("screw-m8"), 0.651), (Sku("nut-m8"), 0.650)]

    assert decide_match(ranked, MatchRule(min_margin=0.04)) == Unsure(tuple(ranked))


def test_a_first_place_too_far_from_everything_is_unsure() -> None:
    ranked = [(Sku("tape-ptfe"), 0.62), (Sku("glue-ca"), 0.50)]

    assert isinstance(decide_match(ranked, MatchRule(min_similarity=0.7)), Unsure)


def test_with_nothing_to_compare_nothing_matches() -> None:
    assert decide_match([], MatchRule()) == Unsure(())


def test_a_lone_candidate_has_no_margin_to_trust() -> None:
    assert isinstance(decide_match([(Sku("nut-m6"), 0.9)], MatchRule(min_margin=0.04)), Unsure)


def test_the_quality_of_a_rule_counts_what_it_lets_through() -> None:
    nut, screw = Sku("nut-m6"), Sku("screw-m6")
    quality = match_quality(
        [
            (Matched(nut, 0.8), nut),
            (Matched(screw, 0.8), nut),
            (Matched(screw, 0.7), None),
            (Unsure(()), nut),
        ]
    )

    assert quality == MatchQuality(right=1, wrong=2, unsure=1)


def test_the_best_rule_lets_no_wrong_match_through_and_most_right_ones() -> None:
    measured = [
        (MatchRule(min_margin=0.0), MatchQuality(right=10, wrong=9, unsure=0)),
        (MatchRule(min_margin=0.04), MatchQuality(right=9, wrong=0, unsure=10)),
        (MatchRule(min_margin=0.05), MatchQuality(right=8, wrong=0, unsure=11)),
        (MatchRule(min_similarity=0.6, min_margin=0.04), MatchQuality(right=9, wrong=0, unsure=10)),
    ]

    assert best_rule(measured) == MatchRule(min_margin=0.04)


def test_with_no_rule_free_of_wrong_matches_there_is_none() -> None:
    assert best_rule([(MatchRule(), MatchQuality(right=10, wrong=1, unsure=0))]) is None


CATALOG_SKUS = [Sku(sku) for sku in ("washer-6", "washer-8", "nut-m6", "screw-m6")]


def test_a_misread_sku_is_matched_by_its_letters_when_the_embedding_is_unsure() -> None:
    ranked = [(Sku("washer-6"), 0.63), (Sku("washer-8"), 0.62)]

    decision = decide_hybrid("washer-b", ranked, CATALOG_SKUS, MatchRule(min_margin=0.04))

    assert decision == Matched(Sku("washer-8"), 0.75, method="lexical")


def test_a_description_is_matched_by_its_meaning() -> None:
    ranked = [(Sku("nut-m6"), 0.79), (Sku("screw-m6"), 0.74)]

    decision = decide_hybrid("tuerca M6", ranked, CATALOG_SKUS, MatchRule(min_margin=0.04))

    assert decision == Matched(Sku("nut-m6"), 0.79)


def test_a_sku_with_no_clear_neighbour_is_left_to_the_embedding() -> None:
    ranked = [(Sku("washer-6"), 0.70), (Sku("washer-8"), 0.69)]

    decision = decide_hybrid("washer-9", ranked, CATALOG_SKUS, MatchRule(min_margin=0.04))

    assert isinstance(decision, Unsure)


def test_a_sku_written_another_way_is_matched_by_its_letters() -> None:
    ranked = [(Sku("washer-8"), 0.70), (Sku("washer-6"), 0.69)]

    decision = decide_hybrid("WASHER 8", ranked, CATALOG_SKUS, MatchRule(min_margin=0.04))

    assert decision == Matched(Sku("washer-8"), 1.0, method="lexical")


def test_an_evaluation_counts_the_decisions_and_bounds_the_wrong_ones() -> None:
    decided = [
        (Matched(Sku("nut-m6"), 0.9), Sku("nut-m6")),
        (Unsure(()), Sku("screw-m6")),
        (Unsure(()), None),
    ]

    evaluation = evaluate_matching(decided)

    assert evaluation.quality == MatchQuality(right=1, wrong=0, unsure=2)
    assert evaluation.wrong.hits == 0
    assert evaluation.wrong.high == pytest.approx(0.561, abs=0.001)


def test_recall_at_k_counts_the_answers_among_the_first_candidates() -> None:
    rankings = [
        [(Sku("nut-m6"), 0.8), (Sku("nut-m8"), 0.7)],
        [(Sku("nut-m6"), 0.8), (Sku("screw-m6"), 0.7)],
        [(Sku("glue-ca"), 0.6), (Sku("rivet-4"), 0.5)],
        [(Sku("hinge-60"), 0.6), (Sku("hinge-80"), 0.5)],
    ]
    answers = [Sku("nut-m6"), Sku("screw-m6"), Sku("screw-m6"), None]

    assert recall_at_k(rankings, answers, k=1).hits == 1
    found = recall_at_k(rankings, answers, k=2)
    assert (found.hits, found.total) == (2, 3)


async def test_the_catalog_matcher_knows_its_skus_and_matches_the_others() -> None:
    store = MemoryStore()
    embedder = TableEmbedder({**TABLE, "nut-m8": (0.7, 0.3)})
    await index_catalog([NUT, SCREW], embedder, store, model="m")
    matcher = CatalogMatcher(embedder, store, frozenset({NUT.sku, SCREW.sku}), "m")

    assert matcher.knows(Sku("nut-m6")) and not matcher.knows(Sku("nut-mb"))
    assert await matcher.match("NUT-M6") == Matched(Sku("nut-m6"), 1.0, method="lexical")


async def test_the_catalog_matcher_passes_on_a_failed_embedding() -> None:
    matcher = CatalogMatcher(DownEmbedder(), MemoryStore(), frozenset({NUT.sku}), "m")

    assert await matcher.match("nut-mb") == Unavailable("connection: refused")
