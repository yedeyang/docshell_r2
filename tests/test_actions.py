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
    ]:
        assert ActionParser().parse(call).name
