import pytest

from eval.metrics import cited_pages, hit_at_k, is_refusal, reciprocal_rank


@pytest.mark.parametrize(
    ("retrieved", "gold", "k", "expected"),
    [
        ([3, 7, 9], [3], 1, True),
        ([7, 3, 9], [3], 1, False),
        ([7, 3, 9], [3], 3, True),
        ([7, 8, 9], [3], 3, False),
        ([7, 8, 9], [], 3, False),
        ([7, 8, 9], [1, 9], 3, True),
    ],
)
def test_hit_at_k(retrieved, gold, k, expected):
    assert hit_at_k(retrieved, gold, k) is expected


@pytest.mark.parametrize(
    ("retrieved", "gold", "expected"),
    [([3, 7], [3], 1.0), ([7, 3], [3], 0.5), ([1, 2, 3, 4, 9], [9], 0.2), ([1, 2], [9], 0.0), ([5, 5], [5], 1.0)],
)
def test_reciprocal_rank(retrieved, gold, expected):
    assert reciprocal_rank(retrieved, gold) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("He earns ten thousand a year (p. 14).", {14}),
        ("Facts (p. 3, 5) and more (p. 12).", {3, 5, 12}),
        ("See (pp. 199–201).", {199, 200, 201}),
        ("See (pp. 3-4).", {3, 4}),
        ("Both (p. 189 and 355).", {189, 355}),
        ("No citation here, but 2 numbers 10.", set()),
    ],
)
def test_cited_pages(answer, expected):
    assert cited_pages(answer) == expected


def test_is_refusal_handles_curly_apostrophe():
    assert is_refusal("I don’t know based on this document.")
    assert is_refusal("I don't know based on this document.")
    assert not is_refusal("He earns ten thousand a year (p. 14).")
