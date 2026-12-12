"""Self-contained HTML report (no JavaScript, no external assets): readable by a manager,
checkable by an engineer."""
from __future__ import annotations

import html

VARIANT_LABEL = {
    "original": "Original benchmark (FAQ wording)",
    "reworded": "Reworded (same meaning, other words)",
    "real_user": "Real-user style (informal, own situation)",
    "ablation": "Key official terms removed",
}

CSS = """
:root{--bg:#f7f7f5;--surface:#ffffff;--text:#191919;--muted:#666666;--grid:#e4e4e4;--series:#257de0;
--good:#0a7d1f;--bad:#c62f30;--warn:#9a6700;font-family:system-ui,-apple-system,'Segoe UI',Roboto,sans-serif}
@media (prefers-color-scheme:dark){:root{--bg:#111111;--surface:#191919;--text:#efefef;--muted:#9c9c9c;
--grid:#333333;--series:#338ced;--good:#3ccf55;--bad:#eb6263;--warn:#e0a82e}}
body{margin:0;background:var(--bg);color:var(--text);line-height:1.5}
main{max-width:980px;margin:0 auto;padding:40px 24px 80px}
h1{font-size:28px;margin:0 0 4px}h2{font-size:20px;margin:40px 0 8px}h3{font-size:16px;margin:24px 0 8px}
.sub{color:var(--muted);margin:0 0 24px}
.card{background:var(--surface);border:1px solid var(--grid);border-radius:10px;padding:20px 24px;margin:16px 0}
.hero{display:flex;gap:32px;flex-wrap:wrap;align-items:flex-end}
.hero .n{font-size:44px;font-weight:700;line-height:1}.hero .l{color:var(--muted);font-size:14px}
.arrow{font-size:28px;color:var(--muted)}
table{border-collapse:collapse;width:100%;font-size:14px}
th,td{text-align:left;padding:6px 10px;border-bottom:1px solid var(--grid);vertical-align:top}
th{color:var(--muted);font-weight:600}td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
.go{color:var(--good);font-weight:700}.nogo{color:var(--bad);font-weight:700}.warn{color:var(--warn);font-weight:700}
.muted{color:var(--muted)}code{font-size:12px;word-break:break-all}
svg text{fill:var(--text);font-size:13px}svg .axis{fill:var(--muted);font-size:12px}
svg .bar{fill:var(--series)}svg .grid{stroke:var(--grid)}
"""


def _pct(x) -> str:
    return "–" if x is None else f"{100 * x:.1f}%"


def _e(s) -> str:
    return html.escape(str(s))


def _bar_path(x0: float, y: float, w: float, h: float, r: float = 4) -> str:
    """Horizontal bar anchored at x0, rounded only at the data end."""
    if w <= 0:
        return ""
    r = min(r, w, h / 2)
    x1 = x0 + w
    return (f"M{x0},{y} H{x1 - r} Q{x1},{y} {x1},{y + r} V{y + h - r} Q{x1},{y + h} {x1 - r},{y + h} "
            f"H{x0} Z")


def bar_chart(rows: list[tuple[str, float, tuple[float, float]]], title: str) -> str:
    label_w, chart_w, bar_h, gap = 300, 520, 22, 14
    height = len(rows) * (bar_h + gap) + 30
    parts = [f'<svg role="img" aria-label="{_e(title)}" viewBox="0 0 {label_w + chart_w + 70} {height}" '
             f'width="100%" style="max-width:{label_w + chart_w + 70}px">']
    for t in (0, 0.25, 0.5, 0.75, 1.0):
        x = label_w + t * chart_w
        parts.append(f'<line class="grid" x1="{x}" x2="{x}" y1="0" y2="{height - 22}"/>')
        parts.append(f'<text class="axis" x="{x}" y="{height - 6}" text-anchor="middle">{int(t * 100)}%</text>')
    for i, (label, value, ci) in enumerate(rows):
        y = i * (bar_h + gap) + 4
        w = max(0.0, value) * chart_w
        parts.append(f'<text x="{label_w - 10}" y="{y + bar_h / 2 + 4}" text-anchor="end">{_e(label)}</text>')
        parts.append(f'<path class="bar" d="{_bar_path(label_w, y, w, bar_h)}"><title>{_e(label)}: '
                     f'{_pct(value)} (95% CI {_pct(ci[0])}–{_pct(ci[1])})</title></path>')
        parts.append(f'<text x="{label_w + w + 8}" y="{y + bar_h / 2 + 4}">{_pct(value)}</text>')
    parts.append("</svg>")
    return "".join(parts)


def render_report(s: dict) -> str:
    m = s["meta"]
    primary = m["primary_retriever"]
    realistic = m["realistic_variant"]
    ret = s["retrieval"][primary]
    out = [f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
           f"<meta name='viewport' content='width=device-width,initial-scale=1'>"
           f"<title>RAG Reality Check – {_e(m['corpus'])}</title><style>{CSS}</style></head><body><main>"]
    out.append("<h1>RAG Reality Check</h1>")
    out.append(f"<p class='sub'>{_e(m['corpus'])} · {m['documents']} documents · {m['chunks']} chunks · "
               f"{m.get('questions_scored', m['questions'])} questions scored · retriever <b>{_e(primary)}</b> · {_e(m['created'])}</p>")

    # Headline
    orig = ret["original"]["hit@5"]
    out.append("<div class='card'><div class='hero'>")
    out.append(f"<div><div class='n'>{_pct(orig)}</div><div class='l'>hit@5 on the original benchmark</div></div>")
    if realistic:
        real = ret[realistic]["hit@5"]
        out.append(f"<div class='arrow'>→</div><div><div class='n'>{_pct(real)}</div>"
                   f"<div class='l'>hit@5 on {_e(VARIANT_LABEL.get(realistic, realistic).lower())}</div></div>")
    out.append("</div>")
    if realistic:
        drop = orig - real
        out.append(f"<p>The benchmark over-states retrieval quality by <b>{100 * drop:.1f} percentage points</b> "
                   f"once questions stop copying the answer's wording. "
                   f"{_pct(s['leakage']['original'].get('share_flagged'))} of the original questions are flagged "
                   f"as lexically leaky.</p>")
    out.append("</div>")

    # Retrieval by variant
    out.append("<h2>Retrieval quality by question style</h2>")
    out.append("<p class='muted'>Same documents, same answers; only the way the question is phrased changes. "
               "Hover a bar for its 95% confidence interval.</p>")
    for rname, per in s["retrieval"].items():
        rows = [(VARIANT_LABEL.get(v, v), per[v]["hit@5"], per[v]["hit@5_ci"]) for v in m["variants"]]
        out.append(f"<div class='card'><h3>{_e(rname)} · hit@5</h3>{bar_chart(rows, f'{rname} hit@5 by variant')}</div>")
    out.append("<div class='card'><table><tr><th>Retriever</th><th>Question style</th><th class='num'>n</th>"
               "<th class='num'>hit@1</th><th class='num'>hit@5</th><th class='num'>hit@10</th>"
               "<th class='num'>MRR</th><th class='num'>term overlap</th></tr>")
    for rname, per in s["retrieval"].items():
        for v in m["variants"]:
            r = per[v]
            lk = s["leakage"][v].get("mean_term_overlap")
            out.append(f"<tr><td>{_e(rname)}</td><td>{_e(VARIANT_LABEL.get(v, v))}</td><td class='num'>{r['n']}</td>"
                       f"<td class='num'>{_pct(r['hit@1'])}</td><td class='num'>{_pct(r['hit@5'])}</td>"
                       f"<td class='num'>{_pct(r['hit@10'])}</td><td class='num'>{r['mrr']:.3f}</td>"
                       f"<td class='num'>{_pct(lk)}</td></tr>")
    out.append("</table></div>")

    # Leakage
    out.append("<h2>Leakage: does the benchmark measure understanding or string matching?</h2>")
    lo = s["leakage"]["original"]
    out.append(f"<div class='card'><p>On average <b>{_pct(lo['mean_term_overlap'])}</b> of a question's content words "
               f"appear in its own answer; <b>{_pct(lo['share_overlap_ge_0.8'])}</b> of questions share 80% or more. "
               f"A question is <i>flagged</i> when ≥60% of its words, or a run of 4+ consecutive words, "
               f"appear in the answer.</p><table><tr><th>Retriever</th><th>Questions</th>"
               f"<th class='num'>n</th><th class='num'>hit@5</th></tr>")
    for rname, st in s["stratified"].items():
        for g, label in (("leaky", "Flagged as leaky"), ("clean", "Not flagged")):
            out.append(f"<tr><td>{_e(rname)}</td><td>{label}</td><td class='num'>{st[g]['n']}</td>"
                       f"<td class='num'>{_pct(st[g]['hit@5'])}</td></tr>")
    out.append("</table></div>")

    if s["examples"]:
        out.append("<h3>Found with the original wording, lost with realistic wording</h3>"
                   "<div class='card'><table><tr><th>Original question</th><th class='num'>overlap</th>"
                   "<th>Realistic version</th><th class='num'>rank before → after</th></tr>")
        for ex in s["examples"]:
            after = ex["rank_realistic"] if ex["rank_realistic"] else "not in top 10"
            out.append(f"<tr><td>{_e(ex['original'])}</td><td class='num'>{_pct(ex['overlap'])}</td>"
                       f"<td>{_e(ex['realistic'])}</td><td class='num'>{ex['rank_original']} → {after}</td></tr>")
        out.append("</table></div>")

    # Comparisons
    if s["comparisons"]:
        out.append("<h2>Pre-registered comparison</h2>")
        for c in s["comparisons"]:
            cls = "go" if c["decision"] == "GO" else "nogo"
            out.append(f"<div class='card'><p><span class='{cls}'>{c['decision']}</span> · {_e(c['name'])}: "
                       f"{_e(c['candidate'])} vs {_e(c['baseline'])} on <i>{_e(c['variant'])}</i> questions, "
                       f"{_e(c['metric'])}.</p><table>"
                       f"<tr><td>Baseline</td><td class='num'>{_pct(c['baseline_score'])}</td></tr>"
                       f"<tr><td>Candidate</td><td class='num'>{_pct(c['candidate_score'])}</td></tr>"
                       f"<tr><td>Difference (95% CI)</td><td class='num'>{100 * c['delta']:+.1f} pp "
                       f"({100 * c['delta_ci'][0]:+.1f} to {100 * c['delta_ci'][1]:+.1f})</td></tr>"
                       f"<tr><td>{_e(c['test'])} p-value</td><td class='num'>{c['p_value']:.4f}</td></tr>"
                       f"<tr><td>Rule (fixed in advance)</td><td class='num'>p &lt; {c['alpha']} and gain ≥ "
                       f"{100 * c['min_improvement']:.1f} pp</td></tr></table>")
            if c["reasons"]:
                out.append(f"<p class='muted'>Why not GO: {_e('; '.join(c['reasons']))}</p>")
            if c.get("prereg_sha256"):
                out.append(f"<p class='muted'>Decision rule SHA-256: <code>{_e(c['prereg_sha256'])}</code></p>")
            out.append("</div>")

    # Calibration
    cal = s.get("calibration")
    if cal and "kappa" in cal:
        cls = {"trusted": "go", "use with care": "warn"}.get(cal["verdict"], "nogo")
        out.append("<h2>Can the LLM judge be trusted?</h2>")
        cf = cal["confusion"]
        out.append(f"<div class='card'><p>Judge verdict: <span class='{cls}'>{_e(cal['verdict'].upper())}</span> · "
                   f"Cohen's κ = <b>{cal['kappa']:.2f}</b> (95% CI {cal['kappa_ci'][0]:.2f}–{cal['kappa_ci'][1]:.2f}) "
                   f"against {cal['n']} human labels; threshold {cal['threshold']}.</p>"
                   f"<table><tr><th></th><th class='num'>Human PASS</th><th class='num'>Human FAIL</th></tr>"
                   f"<tr><td>Judge PASS</td><td class='num'>{cf['both_pass']}</td><td class='num'>{cf['judge_pass_human_fail']}</td></tr>"
                   f"<tr><td>Judge FAIL</td><td class='num'>{cf['judge_fail_human_pass']}</td><td class='num'>{cf['both_fail']}</td></tr></table>"
                   f"<p>Judge pass rate {_pct(cal['judge_pass_rate'])} vs human {_pct(cal['human_pass_rate'])} "
                   f"(leniency {100 * cal['leniency']:+.1f} pp).</p></div>")

    # Method
    out.append("<h2>Method &amp; reproducibility</h2><div class='card'><ul>"
               "<li><b>hit@k</b>: share of questions where a chunk from the correct document is in the top k.</li>"
               "<li><b>Confidence intervals</b>: Wilson for hit rates, bootstrap for MRR and κ.</li>"
               "<li><b>Key official terms removed</b> drops the 2 most specific words a question shares with its answer "
               "(e.g. 'huurtoeslag'), like a citizen who doesn't know the official term. A stress test, not a natural "
               "question; the LLM variants (reworded, real-user) are the realistic estimate.</li>"
               "<li>Document titles are not indexed: in FAQ corpora the title <i>is</i> the question.</li>"
               + (f"<li><b>Meaning check</b>: every LLM rewrite was checked by a second model "
                  f"({_e(m.get('check_model'))}). Share kept per style: "
                  + ", ".join(f"{_e(k)} {_pct(v)}" for k, v in (m.get('meaning_kept') or {}).items())
                  + f". All styles are scored on the same {m.get('questions_scored')} of {m['questions']} questions "
                  f"whose rewrites all passed, so the comparison is paired.</li>" if m.get("meaning_kept") else "")
               + f"<li>Chunking: ~{m['chunk_words']} words. Seed {m['seed']}. Chat model: {_e(m['chat_model'] or 'none (offline)')}. "
               f"Embedding model: {_e(m['embed_model'] or 'none')}.</li>"
               f"<li>Generated by {_e(m['tool'])}. Every LLM call is cached, so re-running reproduces this report.</li>"
               "</ul></div></main></body></html>")
    return "".join(out)
