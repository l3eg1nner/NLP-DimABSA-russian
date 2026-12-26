"""Voting over several answers of a model (self-consistency)."""
from __future__ import annotations

from statistics import mean


def vote(
    samples: list[list[tuple]],
    threshold: int | None = None,
    *,
    one_vote_per_sample: bool = True,
    ignore_case: bool = True,
) -> list[tuple]:
    """Keep the tuples of one sentence that receive at least `threshold` votes; average their VA.

    samples: one list of tuples per answer. An empty answer must be passed too (as []),
        otherwise the default threshold len(samples)//2+1 is too low.
    one_vote_per_sample: a key repeated within an answer does not vote again, the first occurrence is used.
        False counts every occurrence as a separate vote (this is how the merge works in nchellwig).
    ignore_case: compare keys case-insensitively, as the official scorer does: votes for different
        spellings are added up, the spelling seen first is returned.
        False reproduces the voting of nchellwig.
    """
    if not samples:
        raise ValueError("At least one answer is required")
    if threshold is None:
        threshold = len(samples) // 2 + 1
    if threshold < 1:
        raise ValueError("threshold must be at least 1")

    votes: dict[tuple, list[tuple]] = {}
    for sample in samples:
        seen = set()
        for t in sample:
            key = tuple(x.lower() for x in t[:-2]) if ignore_case else t[:-2]
            if one_vote_per_sample:
                if key in seen:
                    continue
                seen.add(key)
            votes.setdefault(key, []).append(t)
    # statistics.mean accumulates no error: otherwise means such as 7.125 round to hundredths
    # differently from the published files.
    return [
        ts[0][:-2] + (mean(t[-2] for t in ts), mean(t[-1] for t in ts))
        for ts in votes.values()
        if len(ts) >= threshold
    ]
