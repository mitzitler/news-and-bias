import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "gdelt_tag_audit.py"
spec = importlib.util.spec_from_file_location("gdelt_tag_audit", SCRIPT)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


@pytest.fixture
def old_reports(tmp_path, monkeypatch):
    """Point the audit at tmp_path and seed it with reports from an earlier good run."""
    monkeypatch.setattr(audit, "ROOT", tmp_path)
    out = tmp_path / "gdelt_tag_audit"
    out.with_suffix(".csv").write_text("tag,articles\nNATURAL_DISASTER_FLOOD,12\n")
    out.with_suffix(".md").write_text("# GDELT disaster tag audit\n")
    return out


def run_audit(monkeypatch, out, *args):
    monkeypatch.setattr(sys, "argv", ["gdelt_tag_audit.py", "--out", str(out), *args])
    audit.main()


def test_failed_downloads_leave_old_reports(monkeypatch, old_reports):
    monkeypatch.setattr(audit, "fetch", lambda url, cache: None)
    with pytest.raises(SystemExit, match="reports left unchanged"):
        run_audit(monkeypatch, old_reports, "--files", "3")
    assert old_reports.with_suffix(".csv").read_text().startswith("tag,articles")
    assert old_reports.with_suffix(".md").read_text() == "# GDELT disaster tag audit\n"


def test_zero_files_is_rejected(monkeypatch, old_reports):
    with pytest.raises(SystemExit):
        run_audit(monkeypatch, old_reports, "--files", "0")
    assert old_reports.with_suffix(".csv").read_text().startswith("tag,articles")
