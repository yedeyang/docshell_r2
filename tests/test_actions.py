from docshell_r1.actions import ActionParser, action


def test_action_roundtrip():
    call = action("SEARCH_TEXT", "hello", 3)
    parsed = ActionParser().parse(call)
    assert parsed.name == "SEARCH_TEXT"
    assert parsed.args == ("hello", 3)
    assert parsed.to_call() == "SEARCH_TEXT('hello', 3)"


def test_action_kwargs():
    parsed = ActionParser().parse("FINAL('answer', ['p1'], confidence=0.7, unanswerable=False)")
    assert parsed.name == "FINAL"
    assert parsed.args == ("answer", ["p1"])
    assert parsed.kwargs["confidence"] == 0.7
    assert parsed.kwargs["unanswerable"] is False


def test_new_workspace_actions_parse():
    for call in [
        "LIST_DIR('pages')",
        "READ_FILE('overview.md', 1, 10)",
        "GREP('accuracy', 'pages')",
        "WRITE_FILE('scratch/a.py', 'print(1)')",
        "RUN_PYTHON_FILE('scratch/a.py')",
        "MAKE_NOTE('fact', ['p1'])",
        "VERIFY_COMPLETENESS('q', ['p1'])",
        "ABSTAIN('not found', ['p1'])",
        "LIST_VISUALS(page_id=1, kind='figure')",
        "VISUAL_SEARCH('Eiffel Tower', top_k=3)",
        "READ_VISUAL('p0001_page')",
        "MAKE_CONTACT_SHEET(['p0001_page'], cols=1)",
        "TABLE_FACT_SEARCH('Cladder')",
        "READ_TABLE_FACTS('table_001')",
        "VERIFY_MMLONG_FINAL('q', '42', 'Int', ['p1'], ['p0001_page'])",
    ]:
        assert ActionParser().parse(call).name
