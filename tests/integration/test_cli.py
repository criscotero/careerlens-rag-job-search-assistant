"""The command-line interface.

`cli.py` had 0% coverage, and it is the first thing a user runs. That gap was
hiding a real defect: `careerlens index` imported from `scripts/`, which is not
a package, so it only worked when the working directory happened to be the
repository root. The installed entry point died with
`ModuleNotFoundError: No module named 'scripts'` anywhere else.

These run the CLI in-process through `main(argv)` rather than by spawning a
subprocess, which keeps them fast, but the import-path regression is checked
explicitly.
"""

from __future__ import annotations

import pytest

from careerlens.cli import main

pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
def _offline(monkeypatch: pytest.MonkeyPatch) -> None:
    """No credentials, no network, in every CLI test."""
    monkeypatch.setenv("CAREERLENS_LLM__PROVIDER", "fake")
    from careerlens.config import get_settings

    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


class TestArgumentParsing:
    def test_no_command_is_an_error(self) -> None:
        with pytest.raises(SystemExit) as excinfo:
            main([])
        assert excinfo.value.code != 0

    def test_version_flag(self, capsys: pytest.CaptureFixture[str]) -> None:
        with pytest.raises(SystemExit) as excinfo:
            main(["--version"])
        assert excinfo.value.code == 0
        assert "careerlens" in capsys.readouterr().out

    def test_unknown_command_is_rejected(self) -> None:
        with pytest.raises(SystemExit):
            main(["teleport"])


class TestImportPortability:
    """The regression that motivated this file.

    `careerlens index` must not depend on the working directory. Importing
    `careerlens.cli` and reaching its index handler has to work with the
    repository root absent from `sys.path`.
    """

    def test_cli_does_not_import_the_scripts_directory(self) -> None:
        import inspect

        import careerlens.cli as cli_module

        source = inspect.getsource(cli_module)
        assert "from scripts" not in source
        assert "import scripts" not in source

    def test_index_handler_is_importable_without_cwd_on_syspath(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path
    ) -> None:  # type: ignore[no-untyped-def]
        import sys

        # Simulate running from an unrelated directory.
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(
            sys, "path", [p for p in sys.path if p not in ("", ".", str(tmp_path))]
        )

        from careerlens.cli import _index

        assert callable(_index)

    def test_the_script_delegates_to_the_library(self) -> None:
        """One implementation, two entry points.

        If `scripts/build_index.py` grew its own copy, the two would drift.
        """
        import inspect
        from pathlib import Path

        source = Path("scripts/build_index.py").read_text(encoding="utf-8")
        assert "from careerlens.cli import _index" in source
        # And the real work must live in the library, not the script.
        assert "build_index(" in inspect.getsource(
            __import__("careerlens.cli", fromlist=["_index"])._index
        )


class TestConfigCommand:
    def test_prints_the_resolved_configuration(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert main(["config"]) == 0
        out = capsys.readouterr().out
        for field in ("provider", "fingerprint", "embedder", "budget", "auth"):
            assert field in out

    def test_never_prints_a_secret(
        self, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "sk-super-secret-value")
        from careerlens.config import get_settings

        get_settings.cache_clear()

        main(["config"])
        assert "sk-super-secret-value" not in capsys.readouterr().out


class TestDoctorCommand:
    def test_reports_each_check(self, capsys: pytest.CaptureFixture[str]) -> None:
        exit_code = main(["doctor"])
        out = capsys.readouterr().out
        for section in ("Configuration", "Prompts", "Index", "Evaluation assets"):
            assert section in out
        assert exit_code in (0, 1)

    def test_missing_index_is_reported_with_a_remedy(
        self,
        capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch,
        tmp_path,
    ) -> None:  # type: ignore[no-untyped-def]
        """The whole point of `doctor`: say what to do about it."""
        monkeypatch.setenv("CAREERLENS_INDEX_DIR", str(tmp_path / "absent"))
        from careerlens.config import get_settings

        get_settings.cache_clear()

        exit_code = main(["doctor"])
        out = capsys.readouterr().out
        assert exit_code == 1
        assert "FAIL" in out
        assert "make index" in out

    def test_missing_credential_names_the_variable(
        self, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CAREERLENS_LLM__PROVIDER", "openai")
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        from careerlens.config import get_settings

        get_settings.cache_clear()

        main(["doctor"])
        out = capsys.readouterr().out
        assert "OPENAI_API_KEY" in out


class TestSearchCommand:
    """Requires the built index, which `make index` produces."""

    def test_returns_ranked_postings(self, capsys: pytest.CaptureFixture[str]) -> None:
        from careerlens.config import get_settings
        from careerlens.retrieval.indexing import index_exists

        if not index_exists(get_settings()):
            pytest.skip("no index built; run `make index`")

        assert main(["search", "site reliability engineer", "--top-k", "3"]) == 0
        out = capsys.readouterr().out
        assert "job-" in out
        assert "postings in" in out

    def test_unanswerable_query_says_so(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """The relevance floor, visible from the command line."""
        from careerlens.config import get_settings
        from careerlens.retrieval.indexing import index_exists

        if not index_exists(get_settings()):
            pytest.skip("no index built; run `make index`")

        assert main(["search", "underwater welding certification required"]) == 0
        assert "No postings matched" in capsys.readouterr().out


class TestErrorHandling:
    def test_domain_errors_become_a_message_not_a_traceback(
        self,
        capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch,
        tmp_path,
    ) -> None:  # type: ignore[no-untyped-def]
        monkeypatch.setenv("CAREERLENS_INDEX_DIR", str(tmp_path / "absent"))
        from careerlens.config import get_settings

        get_settings.cache_clear()

        assert main(["search", "engineer"]) == 1
        captured = capsys.readouterr()
        assert "error:" in captured.err
        assert "Traceback" not in captured.err
