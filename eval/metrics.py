"""Scoring helpers for the evaluation. Pure functions, no I/O."""

import re

REFUSAL = "i don't know based on this document"

# (p. 3) · (p. 3, 5) · (pp. 3–4) · (p. 3 and 7)
_CITATION = re.compile(r"\bpp?\.\s*(\d+(?:\s*(?:[-–,]|and)\s*\d+)*)")


def hit_at_k(retrieved_pages: list[int], gold_pages: list[int], k: int) -> bool:
    """True if any of the top-k retrieved chunks comes from a gold page."""
    return any(p in gold_pages for p in retrieved_pages[:k])


def reciprocal_rank(retrieved_pages: list[int], gold_pages: list[int]) -> float:
    """1 / rank of the first gold page (1 = best), 0 if none was retrieved."""
    for rank, page in enumerate(retrieved_pages, start=1):
        if page in gold_pages:
            return 1 / rank
    return 0.0


def cited_pages(answer: str) -> set[int]:
    """Page numbers the answer cites, ranges expanded: 'pp. 3–5' -> {3, 4, 5}."""
    pages = set()
    for group in _CITATION.findall(answer):
        for part in re.split(r",|and", group):
            nums = [int(n) for n in re.findall(r"\d+", part)]
            if len(nums) == 2:
                pages.update(range(nums[0], nums[1] + 1))
            else:
                pages.update(nums)
    return pages


def is_refusal(answer: str) -> bool:
    return REFUSAL in answer.replace("’", "'").lower()
