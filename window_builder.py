# Sliding window builder
# - Creates sub-conversation chunks
# - Deduplication + filtering


from __future__ import annotations
from typing import List, Tuple
import hashlib
import re

ACK_ONLY = re.compile(r"^(ok(ay)?|thanks?|thx|👍+|👎+|\.)+$", re.I)

def normalize_text(s: str) -> str:
    s = " ".join((s or "").strip().lower().split())
    s = s.strip('"\'')

    # collapse long emoji/ack streaks to one token
    if ACK_ONLY.match(s):
        return s.split()[0]
    return s

def join_window_text(turns: List[str]) -> str:
    return " | ".join(normalize_text(t) for t in turns if (t or "").strip())

def should_keep_window(turns: List[str], min_turns: int = 2, min_chars: int = 20) -> bool:
    if len(turns) < min_turns:
        return False
    joined = join_window_text(turns)
    if len(joined) < min_chars:
        return False
    if ACK_ONLY.match(joined.replace(" | ", " ")):
        return False
    return True

def window_key(turns: List[str]) -> str:
    """Stable key used for dedupe + vector id hash."""
    joined = join_window_text(turns)
    return hashlib.sha1(joined.encode("utf-8")).hexdigest()[:12]

def windows_ending_at(
    turns: List[str],
    end_idx: int,
    min_size: int = 2,
    max_size: int = 4,
) -> List[Tuple[int, int, List[str]]]:
    """
    Build windows that all end at `end_idx`, sizes in [min_size, max_size].
    Returns list of (start_idx, end_idx, turns_slice_texts)
    """
    out = []
    n = len(turns)
    assert 0 <= end_idx < n
    for size in range(min_size, max_size + 1):
        start = end_idx - size + 1
        if start < 0:
            continue
        slice_turns = turns[start : end_idx + 1]
        out.append((start, end_idx, slice_turns))
    return out
