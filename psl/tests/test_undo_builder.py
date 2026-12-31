from interface.sentence_builder import SentenceBuilder


def test_undo_updates_last_committed():
    sb = SentenceBuilder()
    sb.words.extend(["hello", "water"]); sb.last_committed = "water"
    sb.undo()
    assert sb.words == ["hello"] and sb.last_committed == "hello"
    sb.undo()
    assert sb.words == [] and sb.last_committed is None
