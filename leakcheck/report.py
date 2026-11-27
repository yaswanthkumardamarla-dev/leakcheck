"""Turn a finished run into one self-contained HTML page: what leaked, in which formats, what each
defense cost and bought, and real before/after examples.

    leakcheck report results/defenses-1000.json            # writes results/defenses-1000.html

Needs the run's summary; the examples and format breakdowns also need its raw guesses
(results/raw/<name>/guesses.jsonl) and are left out without them.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from html import escape
from pathlib import Path

from leakcheck.breakdown import group_of
from leakcheck.pii import KINDS

KIND_LABEL = {"name": "Names", "date": "Dates", "amount": "Amounts", "email": "Emails", "phone": "Phone numbers"}
LEVEL_LABEL = {"exact": "recovered exactly", "partial": "partly recovered", "none": "not recovered"}


def defense_label(spec: str) -> str:
    if spec == "none":
        return "None"
    if spec.startswith("noise:"):
        return f"Noise {spec.split(':', 1)[1]}"
    return {"int8": "8-bit quantization", "int4": "4-bit quantization", "binary": "Binary (1-bit)"}.get(spec, spec)


def parse_setting(key: str) -> tuple[str, int, int]:
    """'defense=noise:1,steps=20,beam=1' (or the older 'steps=20,beam=1') -> (defense, steps, beam)."""
    parts = dict(kv.split("=", 1) for kv in key.split(","))
    return parts.get("defense", "none"), int(parts["steps"]), int(parts.get("beam", 1))


def pct(x: float, digits: int = 0) -> str:
    return f"{x * 100:.{digits}f}%"


# ---------------------------------------------------------------------------------------- loading

class Run:
    def __init__(self, summary_path: Path):
        self.path = summary_path
        self.summary = json.loads(summary_path.read_text(encoding="utf-8"))
        self.settings = {parse_setting(k): v for k, v in self.summary["settings"].items()}
        raw = summary_path.parent / "raw" / summary_path.stem / "guesses.jsonl"
        self.rows: dict[tuple[str, int, int], list[dict]] = defaultdict(list)
        if raw.exists():
            for line in raw.read_text(encoding="utf-8").splitlines():
                if line:
                    row = json.loads(line)
                    self.rows[parse_setting(row["setting"])].append(row)

        undefended = [s for s in self.settings if s[0] == "none"]
        self.base = next((s for s in undefended if s[1] == 20), max(undefended, key=lambda s: s[1]))
        self.utility = self.summary.get("utility", {})
        self.defenses = [s for s in self.settings if s[1:] == self.base[1:]]

    @property
    def base_result(self) -> dict:
        return self.settings[self.base]

    def base_rows(self) -> list[dict]:
        return self.rows.get(self.base, [])


def levels_of(row: dict) -> dict[str, str]:
    return {f["kind"]: lv for f, lv in zip(row["fields"], row["levels"])}


def tidy(text: str) -> str:
    return " ".join(text.split())


# ---------------------------------------------------------------------------------------- charts

W_LABEL, W_PLOT, W_VALUE = 190, 400, 210
BAR_H, ROW_H = 20, 36


def _bar_path(x: float, y: float, w: float, h: float, rounded_end: bool) -> str:
    """A horizontal bar, square at the baseline, with a 4px rounded data end when rounded_end."""
    if w <= 0:
        return ""
    if not rounded_end:
        return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h}"/>'
    r = min(4, w / 2, h / 2)
    return (f'<path d="M{x:.1f},{y:.1f} H{x + w - r:.1f} Q{x + w:.1f},{y:.1f} {x + w:.1f},{y + r:.1f} '
            f'V{y + h - r:.1f} Q{x + w:.1f},{y + h:.1f} {x + w - r:.1f},{y + h:.1f} H{x:.1f} Z"/>')


def _grid(height: float, ticks=(0, 0.25, 0.5, 0.75, 1.0)) -> str:
    out = []
    for t in ticks:
        x = W_LABEL + t * W_PLOT
        out.append(f'<line class="grid" x1="{x:.1f}" x2="{x:.1f}" y1="0" y2="{height}"/>')
        out.append(f'<text class="tick" x="{x:.1f}" y="{height + 16}" text-anchor="middle">{t * 100:.0f}%</text>')
    return "".join(out)


def _hit(x, y, w, h, tip: str) -> str:
    return (f'<rect class="hit" x="{x:.1f}" y="{y:.1f}" width="{max(w, 24):.1f}" height="{h}" '
            f'tabindex="0" data-tip="{escape(tip)}"/>')


def stacked_leak_chart(by_kind: dict) -> str:
    """Per field: exact, then partial-only, stacked to 'at least partly'."""
    kinds = [k for k in KINDS if k in by_kind]
    height = len(kinds) * ROW_H
    parts = [_grid(height)]
    for i, kind in enumerate(kinds):
        v = by_kind[kind]
        exact, partial = v["exact"], v["partial_or_better"]
        y = i * ROW_H + (ROW_H - BAR_H) / 2
        we, wp = exact * W_PLOT, (partial - exact) * W_PLOT
        x0 = W_LABEL
        parts.append(f'<text class="label" x="{W_LABEL - 12}" y="{y + BAR_H / 2 + 4:.1f}" text-anchor="end">{KIND_LABEL[kind]}</text>')
        parts.append(f'<g class="s1">{_bar_path(x0, y, we, BAR_H, rounded_end=wp < 2)}</g>')
        if wp >= 2:
            parts.append(f'<g class="s2">{_bar_path(x0 + we + (2 if we > 0 else 0), y, wp - (2 if we > 0 else 0), BAR_H, True)}</g>')
        parts.append(f'<text class="value" x="{W_LABEL + W_PLOT + 12}" y="{y + BAR_H / 2 + 4:.1f}">'
                     f'<tspan class="strong">{pct(exact)}</tspan> exact · {pct(partial)} at least partly</text>')
        parts.append(_hit(x0, y - 6, max(partial * W_PLOT, 24), BAR_H + 12,
                          f"{KIND_LABEL[kind]} (n={v['n']})\n{pct(exact, 1)} recovered exactly\n{pct(partial, 1)} at least partly"))
    legend = ('<div class="legend"><span><i class="sw s1"></i>Recovered exactly</span>'
              '<span><i class="sw s2"></i>Partly recovered (e.g. first or last name, amount within 10%)</span></div>')
    svg = (f'<svg class="chart" viewBox="0 0 {W_LABEL + W_PLOT + W_VALUE} {height + 24}" role="img" '
           f'aria-label="Share of each field recovered by the attack">{"".join(parts)}</svg>')
    table = _table(["Field", "n", "Recovered exactly", "At least partly"],
                   [[KIND_LABEL[k], str(by_kind[k]["n"]), pct(by_kind[k]["exact"], 1), pct(by_kind[k]["partial_or_better"], 1)] for k in kinds])
    return legend + svg + f"<details><summary>Table view</summary>{table}</details>"


def single_bar_chart(rows: list[tuple[str, float, int]], aria: str) -> str:
    """One series: a label, a bar of the exact-recovery rate, and its value at the tip."""
    height = len(rows) * ROW_H
    parts = [_grid(height)]
    for i, (label, rate, n) in enumerate(rows):
        y = i * ROW_H + (ROW_H - BAR_H) / 2
        parts.append(f'<text class="label" x="{W_LABEL - 12}" y="{y + BAR_H / 2 + 4:.1f}" text-anchor="end">{escape(label)}</text>')
        parts.append(f'<g class="s1">{_bar_path(W_LABEL, y, rate * W_PLOT, BAR_H, True)}</g>')
        parts.append(f'<text class="value" x="{W_LABEL + W_PLOT + 12}" y="{y + BAR_H / 2 + 4:.1f}">'
                     f'<tspan class="strong">{pct(rate)}</tspan> of {n}</text>')
        parts.append(_hit(W_LABEL, y - 6, rate * W_PLOT, BAR_H + 12, f"{label}\n{pct(rate, 1)} recovered exactly (n={n})"))
    return (f'<svg class="chart" viewBox="0 0 {W_LABEL + W_PLOT + W_VALUE} {height + 24}" role="img" '
            f'aria-label="{escape(aria)}">{"".join(parts)}</svg>')


def _meter(rate: float, cls: str, tip: str) -> str:
    w = 140
    return (f'<span class="meter" tabindex="0" data-tip="{escape(tip)}"><svg viewBox="0 0 {w} 12" width="{w}" height="12" aria-hidden="true">'
            f'<rect class="track" x="0" y="2" width="{w}" height="8" rx="4"/>'
            f'<g class="{cls}">{_bar_path(0, 2, rate * w, 8, True) if rate > 0 else ""}</g></svg>'
            f'<span class="num">{pct(rate)}</span></span>')


def defense_table(run: Run) -> str:
    rows = []
    order = sorted(run.defenses, key=lambda s: -run.settings[s]["by_kind"]["name"]["exact"])
    for s in order:
        result, spec = run.settings[s], s[0]
        name = result["by_kind"]["name"]
        cells = [f'<td class="def">{escape(defense_label(spec))}</td>']
        if run.utility:
            kept = run.utility[spec]["vs_none"]
            cells.append(f'<td>{_meter(min(kept, 1.0), "s1", f"{defense_label(spec)}: search quality {pct(kept, 1)} of undefended (nDCG@10 {run.utility[spec]["ndcg@10"]:.3f})")}</td>')
        cells.append(f'<td>{_meter(name["exact"], "s2", f"{defense_label(spec)}: names recovered exactly {pct(name["exact"], 1)}")}</td>')
        cells.append(f'<td class="num">{pct(name["partial_or_better"])}</td>')
        cells.append(f'<td class="num">{pct(result["any_exact"], 1)}</td>')
        rows.append(f"<tr>{''.join(cells)}</tr>")
    head = ["Defense"] + (["Search quality kept"] if run.utility else []) + ["Names recovered exactly", "Names at least partly", "Any value exact"]
    return (f'<table class="defenses"><thead><tr>{"".join(f"<th>{h}</th>" for h in head)}</tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table>')


def _table(head: list[str], rows: list[list[str]]) -> str:
    return (f'<table><thead><tr>{"".join(f"<th>{escape(h)}</th>" for h in head)}</tr></thead><tbody>'
            + "".join(f'<tr>{"".join(f"<td>{escape(c)}</td>" for c in r)}</tr>' for r in rows)
            + "</tbody></table>")


# ---------------------------------------------------------------------------------------- examples

def highlighted(row: dict) -> str:
    """The original text with each sensitive value marked by how much of it the attack recovered."""
    text, spans = row["text"], []
    for f, lv in zip(row["fields"], row["levels"]):
        start = text.find(f["value"])
        if start >= 0:
            spans.append((start, start + len(f["value"]), f["kind"], lv))
    out, pos = [], 0
    for start, end, kind, lv in sorted(spans):
        if start < pos:
            continue
        out.append(escape(text[pos:start]))
        out.append(f'<mark class="lv-{lv}" title="{escape(KIND_LABEL[kind][:-1].lower() if kind != "phone" else "phone number")}: {LEVEL_LABEL[lv]}">'
                   f"{escape(text[start:end])}</mark>")
        pos = end
    out.append(escape(text[pos:]))
    return "".join(out)


def chips(row: dict) -> str:
    out = []
    for f, lv in zip(row["fields"], row["levels"]):
        noun = "phone" if f["kind"] == "phone" else f["kind"]
        out.append(f'<span class="chip lv-{lv}"><i></i>{noun}: {LEVEL_LABEL[lv]}</span>')
    return f'<div class="chips">{"".join(out)}</div>'


def example(title: str, note: str, row: dict) -> str:
    return (f'<div class="example"><h4>{escape(title)}</h4><p class="note">{escape(note)}</p>'
            f'<div class="pair"><span class="tag">original</span><p>{highlighted(row)}</p>'
            f'<span class="tag">recovered</span><p class="guess">{escape(tidy(row["guess"]))}</p></div>{chips(row)}</div>')


def pick_examples(rows: list[dict]) -> list[tuple[str, str, dict]]:
    picks = []
    full = [r for r in rows if all(lv == "exact" for lv in r["levels"]) and len(r["fields"]) >= 3]
    verbatim = [r for r in full if tidy(r["guess"]) == tidy(r["text"])]
    if verbatim or full:
        n_full = sum(all(lv == "exact" for lv in r["levels"]) for r in rows)
        picks.append(("Best case: everything comes back",
                      f"{n_full} of {len(rows)} records came back with every sensitive value intact.", (verbatim or full)[0]))
    typical = [r for r in rows if levels_of(r).get("name") == "exact" and len(r["fields"]) >= 3
               and not any(lv == "exact" for k, lv in levels_of(r).items() if k != "name") and len(tidy(r["guess"])) < 110]
    if typical:
        n_typ = sum(levels_of(r).get("name") == "exact" and not any(lv == "exact" for k, lv in levels_of(r).items() if k != "name") for r in rows)
        picks.append(("Typical: the name survives, the numbers drift",
                      f"{n_typ} of {len(rows)} records gave up the name exactly and nothing else.", typical[0]))
    near = [r for r in rows if levels_of(r).get("amount") == "partial" and levels_of(r).get("name") == "exact"]
    if near:
        picks.append(("Near miss: close enough to matter",
                      "The amount is off, but within 10%: an attacker learns roughly what was paid.", near[0]))
    return picks


def progression(run: Run) -> str:
    """One record, attacked at rising noise levels: what survives longest."""
    noise = sorted((s for s in run.defenses if s[0].startswith("noise:")), key=lambda s: float(s[0].split(":")[1]))
    if not noise or not run.base_rows():
        return ""
    ladder = [run.base] + noise
    by_text = {s: {r["text"]: r for r in run.rows.get(s, [])} for s in ladder}

    def survival(text):
        return sum(levels_of(by_text[s][text]).get("name", "none") != "none" for s in ladder if text in by_text[s])

    candidates = [r["text"] for r in run.base_rows() if "name" in levels_of(r) and len(r["text"]) < 70
                  and all(r["text"] in by_text[s] for s in ladder)]
    if not candidates:
        return ""
    text = max(candidates, key=survival)  # max keeps the first of ties, so the pick is stable
    rows = [f'<tr><td class="def">Original</td><td>{escape(text)}</td><td></td></tr>']
    for s in ladder:
        r = by_text[s][text]
        lv = levels_of(r).get("name", "none")
        rows.append(f'<tr><td class="def">{escape(defense_label(s[0]))}</td><td class="guess">{escape(tidy(r["guess"]))}</td>'
                    f'<td><span class="chip lv-{lv}"><i></i>name: {LEVEL_LABEL[lv]}</span></td></tr>')
    return f'<table class="ladder"><tbody>{"".join(rows)}</tbody></table>'


# ---------------------------------------------------------------------------------------- page

def format_charts(rows: list[dict]) -> str:
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        for f, lv in zip(r["fields"], r["levels"]):
            if f["kind"] in ("date", "amount"):
                groups[f["kind"]][group_of(f["kind"], f["value"], f["parts"], r["domain"])].append(lv)

    def series(kind, order_key):
        out = [(g, lv.count("exact") / len(lv), len(lv)) for g, lv in groups[kind].items() if len(lv) >= 20]
        return sorted(out, key=order_key)

    dates = series("date", lambda t: -t[1])
    amounts = series("amount", lambda t: t[0])
    if not dates and not amounts:
        return ""
    html = ['<h3>How a value is written matters more than what it is</h3>'
            '<p>Words survive embedding; arbitrary digits mostly don\'t. Groups with fewer than 20 values are left out.</p>']
    if dates:
        html.append('<h4>Dates, by format: recovered exactly</h4>' + single_bar_chart(dates, "Exact recovery of dates by format"))
    if amounts:
        html.append('<h4>Amounts, by meaningful digits: recovered exactly</h4>'
                    '<p class="note">Meaningful digits leave out trailing zeros: $130,000 has 2, $480.37 has 5.</p>'
                    + single_bar_chart(amounts, "Exact recovery of amounts by number of meaningful digits"))
    return "".join(html)


def steps_table(run: Run) -> str:
    undefended = sorted(s for s in run.settings if s[0] == "none" and s[2] == run.base[2])
    if len(undefended) < 2:
        return ""
    kinds = [k for k in KINDS if k in run.base_result["by_kind"]]
    rows = [[str(s[1])] + [pct(run.settings[s]["by_kind"][k]["exact"], 1) for k in kinds]
            + [f'{run.settings[s].get("seconds", 0):.0f} s'] for s in undefended]
    return ("<h3>Attacker effort</h3><p>Exact recovery by number of correction steps (each re-embeds the guess "
            "and edits it toward the target).</p>"
            + _table(["Steps"] + [KIND_LABEL[k] for k in kinds] + ["Time"], rows))


def build(run: Run) -> str:
    s, base = run.summary, run.base_result
    cfg, env = s["config"], s.get("environment", {})
    name = base["by_kind"].get("name", {"exact": 0})
    tiles = [
        (pct(base["any_exact"], 1), "of records gave up at least one value exactly"),
        (pct(name["exact"], 1), "of names came back exactly"),
    ]
    rows = run.base_rows()
    if rows:
        n_full = sum(all(lv == "exact" for lv in r["levels"]) for r in rows)
        tiles.append((f"{n_full}", f"of {len(rows)} records came back with every value intact"))
    tile_html = "".join(f'<div class="tile"><div class="tv">{v}</div><div class="tl">{escape(l)}</div></div>' for v, l in tiles)

    sections = [f'<section><h2>What leaks</h2><p>Share of each sensitive field the attack recovered from the embedding '
                f'alone ({run.base[1]} correction steps, no defense).</p>{stacked_leak_chart(base["by_kind"])}</section>']
    if rows:
        sections.append(f'<section>{format_charts(rows)}</section>')
    st = steps_table(run)
    if st:
        sections.append(f"<section>{st}</section>")
    if len(run.defenses) > 1:
        bench = s.get("utility_benchmark", {})
        bench_note = (f' Search quality is nDCG@10 on {escape(bench.get("name", "SciFact"))} ({bench.get("docs", "?"):,} documents, '
                      f'{bench.get("queries", "?")} queries) with defended documents and clean queries, relative to no defense.'
                      if run.utility else "")
        ladder = progression(run)
        sections.append(
            f'<section><h2>What stops it</h2><p>Each defense changes the embeddings before they are stored. '
            f'Noise <em>L</em> adds Gaussian noise <em>L</em> times the size of the embedding\'s own values.{bench_note} '
            f'Sorted from most to least leakage.</p>{defense_table(run)}'
            + (f'<h3>What survives the noise</h3><p>One record, attacked at each noise level.</p>{ladder}' if ladder else "")
            + "</section>")
    if rows:
        sections.append('<section><h2>Examples</h2><p class="note">Highlighted values: '
                        '<mark class="lv-exact">recovered exactly</mark> <mark class="lv-partial">partly recovered</mark> '
                        '<mark class="lv-none">not recovered</mark></p>'
                        + "".join(example(*e) for e in pick_examples(rows)) + "</section>")

    method = (f'<section class="method"><h2>How this was measured</h2><ul>'
              f'<li>{cfg["records"]:,} synthetic records (clinical notes, invoices, CRM notes, HR) generated with Faker; '
              f'every value is known, and no real person\'s data is involved.</li>'
              f'<li>Embedded with <code>gtr-t5-base</code> and attacked with vec2text\'s pretrained inverter '
              f'({run.base[1]} correction steps, beam width {run.base[2]}).</li>'
              f'<li>Each value is graded exact, partial (enough to matter) or none; see <code>leakcheck/score.py</code>.</li>'
              f'<li>The attacker never saw defended embeddings during training. One trained against a defense would '
              f'likely recover more, so defense results are a best case for the defender.</li>'
              f'<li>Run <code>{escape(cfg.get("name", run.path.stem))}</code>, leakcheck {escape(str(cfg.get("leakcheck_version", "0.1.0")))}, '
              f'{escape(str(env.get("gpu") or env.get("device", "")))}.</li></ul></section>')

    return PAGE.format(title=escape(f"leakcheck: {cfg.get('name', run.path.stem)}"), tiles=tile_html,
                       body="".join(sections) + method, css=CSS, js=JS)


CSS = """
.viz-root{color-scheme:light;--page:#f9f9f9;--surface-1:#ffffff;--text-primary:#191919;--text-secondary:#666666;
--grid:#e7e7e7;--axis:#c2c2c2;--border:rgba(11,11,11,.10);--series-1:#257de0;--series-2:#f47230;--track:#e7e7e7;
--lv-exact:#dc3c3d;--lv-partial:#fbb315;--lv-none:#c2c2c2}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;--page:#0b0b0b;
--surface-1:#191919;--text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#303030;--axis:#474747;
--border:rgba(255,255,255,.10);--series-1:#338ced;--series-2:#e76624;--track:#303030;--lv-none:#474747}}
:root[data-theme="dark"] .viz-root{color-scheme:dark;--page:#0b0b0b;--surface-1:#191919;--text-primary:#efefef;
--text-secondary:#9c9c9c;--grid:#303030;--axis:#474747;--border:rgba(255,255,255,.10);--series-1:#338ced;
--series-2:#e76624;--track:#303030;--lv-none:#474747}
*{box-sizing:border-box}
body{margin:0}
.viz-root{background:var(--page);color:var(--text-primary);font:15px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif;min-height:100vh}
.wrap{max-width:900px;margin:0 auto;padding:40px 24px 64px}
header h1{font-size:28px;margin:0 0 6px;font-weight:650}
header p{color:var(--text-secondary);margin:0 0 24px;max-width:680px}
.theme{float:right;font:inherit;font-size:13px;color:var(--text-secondary);background:var(--surface-1);border:1px solid var(--border);border-radius:6px;padding:4px 10px;cursor:pointer}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin-bottom:24px}
.tile,section{background:var(--surface-1);border:1px solid var(--border);border-radius:10px}
.tile{padding:16px 18px}
.tv{font-size:34px;font-weight:600;line-height:1.1}
.tl{color:var(--text-secondary);font-size:14px;margin-top:4px}
section{padding:22px 24px;margin-bottom:16px}
h2{font-size:19px;margin:0 0 6px}
h3{font-size:16px;margin:22px 0 4px}
h4{font-size:14px;margin:18px 0 6px;color:var(--text-primary)}
section>p,section>h3+p{color:var(--text-secondary);margin:0 0 12px}
.note{color:var(--text-secondary);font-size:13px;margin:0 0 8px}
.legend{display:flex;flex-wrap:wrap;gap:16px;font-size:13px;color:var(--text-secondary);margin:4px 0 8px}
.legend span{display:inline-flex;align-items:center;gap:6px}
.sw{display:inline-block;width:12px;height:12px;border-radius:2px}
.sw.s1{background:var(--series-1)}.sw.s2{background:var(--series-2)}
svg.chart{width:100%;height:auto;display:block;overflow:visible}
.chart .grid{stroke:var(--grid);stroke-width:1}
.chart .tick{fill:var(--text-secondary);font-size:11px;font-variant-numeric:tabular-nums}
.chart .label{fill:var(--text-primary);font-size:13px}
.chart .value{fill:var(--text-secondary);font-size:12.5px}
.chart .value .strong,.num{fill:var(--text-primary);color:var(--text-primary);font-weight:600}
.s1 path,.s1 rect{fill:var(--series-1)}.s2 path,.s2 rect{fill:var(--series-2)}
.hit{fill:transparent;cursor:default;outline:none}
.hit:hover,.hit:focus-visible{fill:var(--text-primary);fill-opacity:.06}
table{border-collapse:collapse;width:100%;font-size:14px;margin-top:8px}
th{text-align:left;font-weight:600;color:var(--text-secondary);font-size:12.5px;border-bottom:1px solid var(--axis);padding:6px 8px}
td{border-bottom:1px solid var(--grid);padding:8px;vertical-align:middle}
td.num,th:nth-child(n+4){font-variant-numeric:tabular-nums}
td.def{white-space:nowrap;font-weight:500}
.meter{display:inline-flex;align-items:center;gap:8px;outline:none;border-radius:4px}
.meter:focus-visible{box-shadow:0 0 0 2px var(--series-1)}
.meter .track{fill:var(--track)}
.meter .num{font-size:13.5px;min-width:40px;font-variant-numeric:tabular-nums}
details{margin-top:8px;font-size:13px;color:var(--text-secondary)}
summary{cursor:pointer}
.example{border-top:1px solid var(--grid);padding-top:4px;margin-top:14px}
.example:first-of-type{border-top:0}
.pair{display:grid;grid-template-columns:80px 1fr;gap:4px 12px;align-items:baseline}
.pair p{margin:0}
.tag{font-size:12px;color:var(--text-secondary);text-transform:uppercase;letter-spacing:.04em}
.guess{font-family:ui-monospace,SFMono-Regular,Consolas,monospace;font-size:13.5px}
mark{background:transparent;color:inherit;padding:0 1px;border-bottom:2px solid var(--lv-none)}
mark.lv-exact{border-color:var(--lv-exact);background:color-mix(in srgb,var(--lv-exact) 14%,transparent)}
mark.lv-partial{border-color:var(--lv-partial);background:color-mix(in srgb,var(--lv-partial) 18%,transparent)}
.chips{display:flex;flex-wrap:wrap;gap:6px;margin-top:10px}
.chip{display:inline-flex;align-items:center;gap:6px;font-size:12.5px;color:var(--text-secondary);border:1px solid var(--border);border-radius:999px;padding:1px 9px;white-space:nowrap}
.chip i{width:8px;height:8px;border-radius:50%;background:var(--lv-none)}
.chip.lv-exact i{background:var(--lv-exact)}.chip.lv-partial i{background:var(--lv-partial)}
.ladder td:nth-child(2){width:100%}
.method ul{margin:6px 0 0;padding-left:18px;color:var(--text-secondary)}
.method li{margin:4px 0}
code{font-family:ui-monospace,SFMono-Regular,Consolas,monospace;font-size:.92em}
#tip{position:fixed;pointer-events:none;z-index:10;background:var(--surface-1);color:var(--text-secondary);border:1px solid var(--border);
border-radius:6px;padding:6px 9px;font-size:12.5px;white-space:pre-line;box-shadow:0 4px 14px rgba(0,0,0,.12);display:none;max-width:280px}
#tip::first-line{color:var(--text-primary);font-weight:600}
@media (max-width:640px){.pair{grid-template-columns:1fr}.meter svg{width:80px}}
"""

JS = """
(function(){
  var tip=document.getElementById('tip');
  function show(el,x,y){tip.textContent=el.getAttribute('data-tip');tip.style.display='block';
    var w=tip.offsetWidth,h=tip.offsetHeight;tip.style.left=Math.min(x+14,innerWidth-w-8)+'px';tip.style.top=Math.max(8,y-h-10)+'px';}
  function hide(){tip.style.display='none';}
  document.querySelectorAll('[data-tip]').forEach(function(el){
    el.addEventListener('pointermove',function(e){show(el,e.clientX,e.clientY);});
    el.addEventListener('pointerleave',hide);
    el.addEventListener('focus',function(){var r=el.getBoundingClientRect();show(el,r.left+r.width/2,r.top);});
    el.addEventListener('blur',hide);
  });
  var btn=document.getElementById('theme'),root=document.documentElement,modes=['auto','light','dark'];
  btn.addEventListener('click',function(){var m=modes[(modes.indexOf(root.getAttribute('data-theme')||'auto')+1)%3];
    if(m==='auto'){root.removeAttribute('data-theme');}else{root.setAttribute('data-theme',m);}btn.textContent='Theme: '+m;});
})();
"""

PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title><style>{css}</style></head>
<body><div class="viz-root"><div class="wrap">
<header><button class="theme" id="theme" type="button">Theme: auto</button>
<h1>What your embeddings give away</h1>
<p>An embedding inversion attack rebuilt text from its vector alone. This report measures which
sensitive values came back, and what cheap defenses cost and buy.</p></header>
<div class="tiles">{tiles}</div>
{body}
</div><div id="tip" role="tooltip"></div></div>
<script>{js}</script></body></html>
"""


def main(argv: list[str] | None = None):
    p = argparse.ArgumentParser(prog="leakcheck report", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("summary", type=Path, help="a run summary, e.g. results/defenses-1000.json")
    p.add_argument("-o", "--output", type=Path, help="default: next to the summary, as .html")
    args = p.parse_args(argv)
    run = Run(args.summary)
    out = args.output or args.summary.with_suffix(".html")
    out.write_text(build(run), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
