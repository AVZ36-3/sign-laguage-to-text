"""SentenceBuilder: IDLE -> CANDIDATE -> COMMITTED -> WAIT_RELEASE state machine."""


class SentenceBuilder:
    IDLE, CANDIDATE, WAIT_RELEASE = "IDLE", "CANDIDATE", "WAIT_RELEASE"

    def __init__(self, hold_seconds=1.0, release_frames=5, max_gap_frames=2):
        self.hold_seconds, self.release_frames = hold_seconds, release_frames
        self.max_gap_frames = max_gap_frames
        self.words, self.last_committed = [], None
        self._reset_state()
        self._new_word = None

    def _reset_state(self):
        self.state, self._cand, self._start, self._gap, self._none = self.IDLE, None, 0.0, 0, 0

    def update(self, label, now):
        """Feed the stable label (or None) each frame; `now` is passed in so tests can fake time."""
        if self.state == self.IDLE:
            if label is not None:
                self.state, self._cand, self._start, self._gap = self.CANDIDATE, label, now, 0
        elif self.state == self.CANDIDATE:
            if label == self._cand:
                self._gap = 0
                if now - self._start >= self.hold_seconds:
                    self.words.append(self._cand)
                    self.last_committed = self._new_word = self._cand
                    self.state, self._none = self.WAIT_RELEASE, 0
            elif label is None:
                self._gap += 1
                if self._gap > self.max_gap_frames:
                    self._reset_state()
            else:
                self._cand, self._start, self._gap = label, now, 0
        else:  # WAIT_RELEASE
            if label == self._cand:
                self._none = 0
            elif label is None:
                self._none += 1
                if self._none >= self.release_frames:
                    self._reset_state()
            else:
                self.state, self._cand, self._start, self._gap = self.CANDIDATE, label, now, 0
        return self.text

    @property
    def text(self):
        s = " ".join(w.replace("_", " ") for w in self.words)
        return s[:1].upper() + s[1:]

    def pop_new_word(self):
        """Newest committed word exactly once (for auto-speak), else None."""
        w, self._new_word = self._new_word, None
        return w

    def clear(self):
        self.words.clear(); self.last_committed = self._new_word = None; self._reset_state()

    def undo(self):
        if self.words:
            self.words.pop()
            self.last_committed = self.words[-1] if self.words else None
