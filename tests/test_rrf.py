import pytest

from search import rrf


def test_single_ranking_keeps_order():
    assert [i for i, _ in rrf([[3, 1, 2]])] == [3, 1, 2]


def test_scores_use_k_60():
    scores = dict(rrf([[10, 20]]))
    assert scores[10] == pytest.approx(1 / 61)
    assert scores[20] == pytest.approx(1 / 62)


def test_item_in_both_lists_wins():
    fused = rrf([[1, 2, 3], [4, 2, 5]])
    assert fused[0][0] == 2
    assert fused[0][1] == pytest.approx(1 / 62 + 1 / 62)


def test_ties_broken_by_id():
    # 7 and 9 are rank 1 in separate lists -> equal score
    assert [i for i, _ in rrf([[9], [7]])] == [7, 9]


def test_empty():
    assert rrf([[], []]) == []
