from docshell_r1.tools import tableish_text_to_markdown


def test_tableish_text_to_markdown():
    text = "Year  Value\n2024  10\n2025  12"
    md = tableish_text_to_markdown(text)
    assert "|" in md
    assert "2024" in md
