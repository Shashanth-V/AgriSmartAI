import os

from agrismart import config


def test_env_file_handles_notepad_quirks(tmp_path, monkeypatch):
    for key in ("AGRI_A", "AGRI_B", "AGRI_C", "AGRI_EMPTY"):
        monkeypatch.delenv(key, raising=False)
    # Notepad: UTF-8 BOM and a .txt extension; users add quotes, spaces and 'export'.
    (tmp_path / ".env.txt").write_text('# comment\nAGRI_A = "one"\nexport AGRI_B=two\nAGRI_C=\'three\'\nAGRI_EMPTY=\n',
                                       encoding="utf-8-sig")
    assert config.load_env_file(tmp_path) == tmp_path / ".env.txt"
    assert (os.environ["AGRI_A"], os.environ["AGRI_B"], os.environ["AGRI_C"]) == ("one", "two", "three")
    assert "AGRI_EMPTY" not in os.environ


def test_real_environment_wins(tmp_path, monkeypatch):
    monkeypatch.setenv("AGRI_A", "from-env")
    (tmp_path / ".env").write_text("AGRI_A=from-file\n")
    config.load_env_file(tmp_path)
    assert os.environ["AGRI_A"] == "from-env"


def test_missing_env_file_is_fine(tmp_path):
    assert config.load_env_file(tmp_path) is None
