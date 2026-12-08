from __future__ import annotations

from linker.config import load_dotenv


def test_dotenv_sets_unset_keys_and_ignores_comments(tmp_path, monkeypatch):
    monkeypatch.delenv("LINKER_LLM_API_KEY", raising=False)
    path = tmp_path / ".env"
    path.write_text(
        "# a comment\n"
        "\n"
        "LINKER_LLM_API_KEY=abc123\n"
        "QUOTED='with spaces'\n"
        "DOUBLE=\"dq\"\n"
        "NOEQUALS\n"
    )
    load_dotenv(path)
    import os

    assert os.environ["LINKER_LLM_API_KEY"] == "abc123"
    assert os.environ["QUOTED"] == "with spaces"
    assert os.environ["DOUBLE"] == "dq"
    monkeypatch.delenv("LINKER_LLM_API_KEY", raising=False)
    monkeypatch.delenv("QUOTED", raising=False)
    monkeypatch.delenv("DOUBLE", raising=False)


def test_real_environment_wins_over_the_file(tmp_path, monkeypatch):
    monkeypatch.setenv("LINKER_LLM_API_KEY", "from-shell")
    path = tmp_path / ".env"
    path.write_text("LINKER_LLM_API_KEY=from-file\n")
    load_dotenv(path)
    import os

    assert os.environ["LINKER_LLM_API_KEY"] == "from-shell"


def test_missing_file_is_not_an_error(tmp_path):
    load_dotenv(tmp_path / "nope.env")  # no exception
