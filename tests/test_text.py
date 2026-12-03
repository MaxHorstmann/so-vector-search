from embed import embed_text, strip_html
from ingest import parse_tags


def test_strip_html_tags_entities_whitespace():
    raw = "<p>Use <code>a &lt; b</code> &amp; more</p>\n<pre><code>x = 1\n\ny = 2</code></pre>"
    assert strip_html(raw) == "Use a < b & more x = 1 y = 2"


def test_strip_html_separates_adjacent_blocks():
    assert strip_html("<p>one</p><p>two</p>") == "one two"


def test_strip_html_empty():
    assert strip_html("") == ""


def test_embed_text_truncates_body():
    t = embed_text("Title", "x" * 5000)
    assert t.startswith("Title. xxx")
    assert len(t) < 1100


def test_parse_tags():
    assert parse_tags("|python|pandas|") == ["python", "pandas"]
    assert parse_tags("") == []
