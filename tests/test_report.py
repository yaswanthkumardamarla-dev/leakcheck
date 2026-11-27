import json

import pytest

from leakcheck import cli
from leakcheck.pii import generate
from leakcheck.report import Run, build, parse_setting
from leakcheck.score import score_record, summarize


def test_parse_setting_reads_new_and_old_keys():
    assert parse_setting("defense=noise:0.5,steps=20,beam=1") == ("noise:0.5", 20, 1)
    assert parse_setting("steps=50,beam=1") == ("none", 50, 1)


@pytest.fixture
def run_dir(tmp_path):
    """A small finished run: no defense gives back the text; noise:1 gives back only the first name."""
    records = generate(30, seed=3)
    guesses = {
        "defense=none,steps=20,beam=1": [r.text for r in records],
        "defense=noise:1,steps=20,beam=1": [f"something about {r.fields[0].parts[0]} <script>x</script>"
                                            if r.fields[0].kind == "name" else "nothing" for r in records],
    }
    raw = tmp_path / "raw" / "tiny"
    raw.mkdir(parents=True)
    lines, settings = [], {}
    for key, gs in guesses.items():
        for record, guess in zip(records, gs):
            lines.append(json.dumps({"setting": key, "domain": record.domain, "text": record.text,
                                     "fields": [{"kind": f.kind, "value": f.value, "parts": list(f.parts)} for f in record.fields],
                                     "guess": guess, "levels": [fr.level for fr in score_record(record, guess)]}))
        settings[key] = {**summarize(records, gs), "seconds": 1.0}
    (raw / "guesses.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    summary = {"config": {"records": 30, "name": "tiny", "leakcheck_version": "test"},
               "environment": {"device": "cpu", "gpu": None},
               "utility": {"none": {"ndcg@10": 0.5, "vs_none": 1.0}, "noise:1": {"ndcg@10": 0.45, "vs_none": 0.9}},
               "utility_benchmark": {"name": "SciFact", "docs": 10, "queries": 5},
               "settings": settings}
    path = tmp_path / "tiny.json"
    path.write_text(json.dumps(summary), encoding="utf-8")
    return path


def test_report_has_every_section_and_escapes_guesses(run_dir):
    html = build(Run(run_dir))
    for heading in ("What leaks", "What stops it", "What survives the noise", "Examples", "How this was measured"):
        assert heading in html
    assert "100.0%" in html  # every record leaked something with no defense
    assert "Noise 1" in html and "90%" in html  # the defense row and its search quality
    assert "<script>x</script>" not in html and "&lt;script&gt;x&lt;/script&gt;" in html


def test_report_works_without_raw_guesses(run_dir):
    (run_dir.parent / "raw" / "tiny" / "guesses.jsonl").unlink()
    html = build(Run(run_dir))
    assert "What leaks" in html and "Examples" not in html


def test_cli_report_writes_html(run_dir, capsys):
    cli.main(["report", str(run_dir)])
    assert run_dir.with_suffix(".html").read_text(encoding="utf-8").startswith("<!DOCTYPE html>")


def test_cli_help_and_unknown_command(capsys):
    cli.main([])
    assert "commands:" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="unknown command"):
        cli.main(["frobnicate"])
