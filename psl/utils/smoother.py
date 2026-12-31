"""Majority-vote smoother: a word is output only when it wins >= min_votes of the last window."""
from collections import Counter, deque


class PredictionSmoother:
    """Example: sm = PredictionSmoother(); word = sm.update(label, conf)  # None until stable"""

    def __init__(self, window=10, min_votes=7, min_conf=0.70, idle_label="none"):
        self.window, self.min_votes = window, min_votes
        self.min_conf, self.idle_label = min_conf, idle_label
        self.buffer = deque(maxlen=window)

    def update(self, label, conf):
        """Push one frame (use (None, 0.0) for no hand). Returns stable label or None."""
        self.buffer.append(label if (label is not None and conf >= self.min_conf) else None)
        votes = Counter(v for v in self.buffer if v is not None)
        if not votes:
            return None
        best, count = votes.most_common(1)[0]
        if count >= self.min_votes and best != self.idle_label:
            return best
        return None

    def reset(self):
        self.buffer.clear()
