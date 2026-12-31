from interface.sentence_builder import SentenceBuilder


def hold(sb, label, t0, secs=1.5, step=0.1):
    t = t0
    while t < t0 + secs:
        sb.update(label, t); t += step
    return t


def release(sb, t, frames=6):
    for _ in range(frames):
        sb.update(None, t); t += 0.1
    return t


def test_hold_adds_word_once():
    sb = SentenceBuilder(); hold(sb, "hello", 0)
    assert sb.words == ["hello"] and sb.text == "Hello"


def test_no_duplicate_without_release():
    sb = SentenceBuilder(); t = hold(sb, "hello", 0); hold(sb, "hello", t, 3)
    assert sb.words == ["hello"]


def test_release_then_hold_adds_again():
    sb = SentenceBuilder(); t = hold(sb, "hello", 0); t = release(sb, t); hold(sb, "hello", t)
    assert sb.words == ["hello", "hello"]


def test_flicker_adds_nothing():
    sb = SentenceBuilder()
    for i in range(40):
        sb.update(["a", "b"][i % 2], i * 0.1)
    assert sb.words == []


def test_gap_tolerated():
    sb = SentenceBuilder()
    for i in range(15):
        sb.update(None if i == 5 else "yes", i * 0.1)
    assert sb.words == ["yes"]
