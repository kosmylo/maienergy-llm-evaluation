from __future__ import annotations


def _lcs_len(a: list[str], b: list[str]) -> int:
    # DP-based LCS; O(nm) but fine for short QA
    n, m = len(a), len(b)
    dp = [0] * (m + 1)
    for i in range(1, n + 1):
        prev = 0
        for j in range(1, m + 1):
            tmp = dp[j]
            if a[i - 1] == b[j - 1]:
                dp[j] = prev + 1
            else:
                dp[j] = max(dp[j], dp[j - 1])
            prev = tmp
    return dp[m]


def rouge_l_fscore(pred: str, ref: str, alpha: float = 0.5) -> float:
    a = (pred or "").split()
    b = (ref or "").split()
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    lcs = _lcs_len(a, b)
    prec = lcs / len(a)
    rec = lcs / len(b)
    if prec + rec == 0:
        return 0.0
    return (1 + alpha**2) * prec * rec / (rec + alpha**2 * prec)