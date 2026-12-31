"""Fake model so the UI can be built before the real one exists."""


class StubClassifier:
    def predict(self, x):
        return ("hello", 0.90)
