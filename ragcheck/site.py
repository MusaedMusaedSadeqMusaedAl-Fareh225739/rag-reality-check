"""Build the public project page (docs/index.html, served by GitHub Pages) from audit results.

All numbers on the page come from summary.json / leakage.jsonl / items.jsonl, so the page
can never drift from the audit it describes.
"""
from __future__ import annotations

import json
from pathlib import Path

from .corpus import chunk_corpus, load_documents, read_jsonl
from .leakage import gold_texts
from .testset import TestItem
from .text import STOPWORDS, content_terms, stem

DEFAULT_REPO = "https://github.com/MusaedMusaedSadeqMusaedAl-Fareh225739/rag-reality-check"
DEFAULT_SITE = "https://www.alfareh.nl/"


def _copied_words(question: str, gold: str) -> list[int]:
    """Indexes of words in `question` (split on spaces) that also occur in the answer."""
    terms = set(content_terms(gold))
    idx = []
    for i, word in enumerate(question.split()):
        core = word.strip("?.,!:;()\"'").lower()
        if core and core not in STOPWORDS and stem(core) in terms:
            idx.append(i)
    return idx


def build_site_data(run_dir: str | Path, corpus: str | Path, repo_url: str, site_url: str) -> dict:
    run = Path(run_dir)
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    docs = load_documents(corpus)
    chunks = chunk_corpus(docs, max_words=summary["meta"]["chunk_words"])
    items = [TestItem(**r) for r in read_jsonl(run / "items.jsonl")]
    originals = {i.id: i for i in items if i.variant == "original"}
    golds = gold_texts(list(originals.values()), chunks)

    squares = [{"q": r["question"], "o": r["term_overlap"], "f": r["flagged"]}
               for r in read_jsonl(run / "leakage.jsonl") if r["variant"] == "original"]

    meta = summary["meta"]
    realistic = meta["realistic_variant"]
    examples = []
    by_src = {i.question: i for i in originals.values()}
    for ex in summary["examples"]:
        src = by_src.get(ex["original"])
        if not src:
            continue
        examples.append({**ex, "copied": _copied_words(ex["original"], golds[src.id])})

    return {"meta": meta, "retrieval": summary["retrieval"], "leakage": summary["leakage"],
            "stratified": summary["stratified"], "comparisons": summary["comparisons"],
            "calibration": summary.get("calibration"), "examples": examples, "squares": squares,
            "realistic": realistic, "repo": repo_url, "site": site_url}


def render_site(data: dict) -> str:
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    return TEMPLATE.replace("__DATA__", payload).replace("__REPO__", data["repo"]).replace("__SITE__", data["site"])


def build_site(run_dir: str, corpus: str, out: str, repo_url: str = DEFAULT_REPO,
               site_url: str = DEFAULT_SITE) -> Path:
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_site(build_site_data(run_dir, corpus, repo_url, site_url)), encoding="utf-8")
    return path


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RAG Reality Check: does your RAG work on real questions?</title>
<meta name="description" content="An open-source audit that shows how much of a RAG benchmark score comes from questions copying their own answers.">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wdth,wght@12..96,75..100,400..800&family=Source+Serif+4:ital,opsz,wght@0,8..60,400..600;1,8..60,400&display=swap" rel="stylesheet">
<style>
:root{
  --paper:#F3F5F6; --sheet:#FFFFFF; --ink:#18202B; --slate:#5A6573; --rule:#D3D9DE;
  --mark:#FFE35A; --drop:#C7362B; --bar:#2D5BD3; --go:#1E7a3C;
  --display:"Bricolage Grotesque", "Segoe UI", system-ui, sans-serif;
  --body:"Source Serif 4", Georgia, "Times New Roman", serif;
  --measure:62ch;
}
*{box-sizing:border-box}
html{background:var(--paper);color:var(--ink)}
body{margin:0;font-family:var(--body);font-size:1.125rem;line-height:1.65;font-optical-sizing:auto}
a{color:var(--ink);text-decoration-thickness:1px;text-underline-offset:3px}
a:hover{text-decoration-thickness:2px}
:focus-visible{outline:3px solid var(--bar);outline-offset:3px;border-radius:2px}
.wrap{max-width:1120px;margin:0 auto;padding:0 28px}

/* top bar */
.top{display:flex;justify-content:space-between;align-items:center;padding:22px 0;font-family:var(--display);font-size:1rem}
.top b{font-weight:700;letter-spacing:-.01em}
.top nav{display:flex;gap:22px}
.top nav a{text-decoration:none;color:var(--slate)}
.top nav a:hover{color:var(--ink)}

/* hero */
.hero{padding:56px 0 24px}
h1{font-family:var(--display);font-weight:740;font-stretch:90%;font-size:clamp(2.7rem,7vw,5.8rem);
   line-height:.98;letter-spacing:-.022em;margin:0;max-width:15ch}
h1 .line{display:block}
h1 .lost{color:var(--drop)}
.lede{max-width:var(--measure);font-size:1.3rem;line-height:1.55;color:#2c3643;margin:28px 0 0}

/* specimen */
.specimen{margin:56px 0 0;background:var(--sheet);border:1px solid var(--rule);border-radius:4px;
          display:grid;grid-template-columns:1fr 1fr}
.side{padding:34px 36px 30px}
.side + .side{border-left:1px solid var(--rule)}
.who{font-family:var(--display);font-size:.95rem;color:var(--slate);margin:0 0 14px}
.q{font-family:var(--display);font-weight:560;font-size:clamp(1.5rem,2.6vw,2.15rem);line-height:1.22;
   letter-spacing:-.015em;margin:0;min-height:3.7em}
.q .w{position:relative;z-index:0}
.q .hl{background-image:linear-gradient(100deg,transparent 0 2%,var(--mark) 3% 97%,transparent 98%);
       background-repeat:no-repeat;background-position:0 62%;background-size:0% 58%;
       animation:sweep .55s cubic-bezier(.3,.7,.3,1) forwards}
@keyframes sweep{to{background-size:100% 58%}}
.rank{display:inline-flex;align-items:baseline;gap:8px;margin-top:22px;font-family:var(--display);font-size:1.05rem}
.rank strong{font-size:1.6rem;font-weight:720;letter-spacing:-.02em}
.rank.lost strong{color:var(--drop)}
.spec-foot{grid-column:1 / -1;display:flex;justify-content:space-between;align-items:center;gap:16px;
           border-top:1px solid var(--rule);padding:14px 36px;font-family:var(--display);font-size:.95rem;color:var(--slate)}
.key{display:inline-flex;align-items:center;gap:8px}
.key i{display:inline-block;width:26px;height:12px;background:var(--mark);border-radius:2px}
button{font:inherit;font-family:var(--display);cursor:pointer}
.next{background:var(--ink);color:#fff;border:0;border-radius:999px;padding:9px 18px;font-size:.95rem}
.next:hover{background:#2b3747}

/* sections */
section{padding:96px 0 0}
h2{font-family:var(--display);font-weight:700;font-stretch:88%;font-size:clamp(1.9rem,3.6vw,2.9rem);
   line-height:1.05;letter-spacing:-.025em;margin:0 0 18px;max-width:22ch}
.prose{max-width:var(--measure)}
.prose p{margin:0 0 1em}
.muted{color:var(--slate)}

/* chart */
.panels{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr));gap:28px;margin-top:36px}
.panel{background:var(--sheet);border:1px solid var(--rule);border-radius:4px;padding:26px 28px 18px}
.panel h3{font-family:var(--display);font-weight:640;font-size:1.15rem;margin:0 0 4px;letter-spacing:-.01em}
.panel .sub{font-size:.95rem;color:var(--slate);margin:0 0 18px}
.row{display:grid;grid-template-columns:minmax(120px,40%) 1fr;gap:14px;align-items:center;padding:7px 0}
.row .lab{font-family:var(--display);font-size:.98rem;line-height:1.25}
.track{position:relative;height:26px}
.track .b{position:absolute;left:0;top:3px;height:20px;background:var(--bar);border-radius:0 4px 4px 0;min-width:2px}
.track .v{position:absolute;top:2px;font-family:var(--display);font-weight:650;font-size:1rem;
          font-variant-numeric:tabular-nums;padding-left:8px;white-space:nowrap}
.row.first .b{background:var(--slate)}
.tip{position:fixed;pointer-events:none;background:var(--ink);color:#fff;font-family:var(--display);font-size:.9rem;
     line-height:1.35;padding:9px 12px;border-radius:4px;max-width:340px;opacity:0;transition:opacity .12s;z-index:10}
.tip.on{opacity:1}
table.data{border-collapse:collapse;width:100%;font-family:var(--display);font-size:.95rem;margin-top:14px}
table.data th,table.data td{text-align:left;padding:7px 10px;border-bottom:1px solid var(--rule)}
table.data td.n,table.data th.n{text-align:right;font-variant-numeric:tabular-nums}
details{margin-top:18px}
summary{font-family:var(--display);cursor:pointer;color:var(--slate)}

/* waffle */
.leak{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.05fr);gap:56px;align-items:start;margin-top:8px}
.big{font-family:var(--display);font-weight:780;font-stretch:80%;font-size:clamp(4rem,9vw,7.4rem);line-height:.9;
     letter-spacing:-.04em;margin:8px 0 14px}
.waffle{display:grid;grid-template-columns:repeat(20,1fr);gap:3px;background:var(--sheet);border:1px solid var(--rule);
        border-radius:4px;padding:14px}
.waffle span{aspect-ratio:1;background:#E4E8EB;border-radius:2px}
.waffle span.f{background:var(--mark);box-shadow:inset 0 0 0 1px rgba(24,32,43,.18)}
.waffle span:hover{outline:2px solid var(--ink);outline-offset:1px}
.legend{display:flex;gap:22px;font-family:var(--display);font-size:.95rem;margin-top:12px;color:var(--slate)}
.legend i{display:inline-block;width:12px;height:12px;border-radius:2px;margin-right:7px;vertical-align:-1px}
.split{font-family:var(--display);margin-top:26px;border-top:1px solid var(--rule)}
.split div{display:flex;justify-content:space-between;padding:10px 0;border-bottom:1px solid var(--rule)}
.split b{font-weight:680;font-variant-numeric:tabular-nums}

/* decision */
.decision{display:grid;grid-template-columns:auto 1fr;gap:40px;align-items:center;background:var(--sheet);
          border:1px solid var(--rule);border-left:6px solid var(--go);border-radius:4px;padding:30px 34px;margin-top:30px}
.decision.nogo{border-left-color:var(--drop)}
.verdict{font-family:var(--display);font-weight:800;font-stretch:78%;font-size:4.2rem;line-height:1;letter-spacing:-.03em;color:var(--go)}
.decision.nogo .verdict{color:var(--drop)}
.decision dl{display:grid;grid-template-columns:auto 1fr;gap:6px 22px;margin:0;font-family:var(--display);font-size:1rem}
.decision dt{color:var(--slate)}
.decision dd{margin:0;font-variant-numeric:tabular-nums}

/* checks */
.checks{margin-top:30px;border-top:2px solid var(--ink)}
.check{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.3fr);gap:40px;padding:24px 0;border-bottom:1px solid var(--rule)}
.check h3{font-family:var(--display);font-weight:640;font-size:1.3rem;line-height:1.25;margin:0;letter-spacing:-.01em}
.check p{margin:0}

/* run */
pre{background:var(--ink);color:#E9EEF2;border-radius:4px;padding:22px 24px;overflow-x:auto;font-size:.92rem;line-height:1.6;
    font-family:ui-monospace,"Cascadia Code",Consolas,monospace;margin:26px 0 0}
pre .c{color:#93A0AE}
.cta{display:flex;flex-wrap:wrap;gap:14px;margin-top:30px}
.btn{display:inline-block;font-family:var(--display);font-weight:600;text-decoration:none;border-radius:999px;padding:13px 24px;font-size:1.02rem}
.btn.primary{background:var(--ink);color:#fff}
.btn.primary:hover{background:#2b3747}
.btn.ghost{border:1.5px solid var(--ink)}
.btn.ghost:hover{background:var(--sheet)}

footer{margin-top:110px;border-top:1px solid var(--rule);padding:30px 0 50px;font-family:var(--display);font-size:.95rem;color:var(--slate)}
footer p{margin:0 0 6px;max-width:80ch}

@media (max-width:820px){
  .specimen,.leak,.check{grid-template-columns:1fr}
  .top nav a[href="#findings"]{display:none}
  .side + .side{border-left:0;border-top:1px solid var(--rule)}
  .side{padding:26px 22px}
  .spec-foot{padding:14px 22px;flex-wrap:wrap}
  .leak{gap:28px}
  .check{gap:8px}
  .decision{grid-template-columns:1fr;gap:16px}
  section{padding-top:72px}
  .top nav{gap:14px}
}
@media (prefers-reduced-motion:reduce){
  .q .hl{animation:none;background-size:100% 58%}
  .tip{transition:none}
}
</style>
</head>
<body>
<div class="wrap">
  <header class="top">
    <b>RAG Reality Check</b>
    <nav aria-label="Project links"><a href="#findings">Findings</a><a href="#run">Run it</a><a href="__REPO__">GitHub</a></nav>
  </header>

  <main>
    <div class="hero">
      <h1 id="headline"></h1>
      <p class="lede" id="lede"></p>

      <figure class="specimen" aria-live="polite">
        <div class="side">
          <p class="who">The benchmark asks</p>
          <p class="q" id="q-orig"></p>
          <div class="rank" id="r-orig"></div>
        </div>
        <div class="side">
          <p class="who" id="who-real">A citizen asks</p>
          <p class="q" id="q-real"></p>
          <div class="rank lost" id="r-real"></div>
        </div>
        <figcaption class="spec-foot">
          <span class="key"><i aria-hidden="true"></i>Highlighted words appear word-for-word in the answer page</span>
          <span><span id="counter"></span>&ensp;<button class="next" id="next" type="button">Show another example</button></span>
        </figcaption>
      </figure>
    </div>

    <section id="findings" aria-labelledby="h-styles">
      <h2 id="h-styles">Same documents. Same answers. Only the wording changes.</h2>
      <div class="prose"><p id="styles-intro"></p></div>
      <div class="panels" id="panels"></div>
      <details><summary>Show the numbers as a table</summary><div id="table"></div></details>
    </section>

    <section aria-labelledby="h-leak">
      <div class="leak">
        <div>
          <h2 id="h-leak">Most benchmark questions copy their own answer.</h2>
          <p class="big" id="leak-big"></p>
          <div class="prose"><p id="leak-text"></p></div>
          <div class="split" id="split"></div>
        </div>
        <div>
          <div class="waffle" id="waffle" role="img"></div>
          <div class="legend"><span><i style="background:var(--mark)"></i><span id="lg-f"></span></span>
            <span><i style="background:#E4E8EB"></i><span id="lg-c"></span></span></div>
          <p class="muted" style="font-size:.95rem;margin-top:10px">One square per question. Hover to read it.</p>
        </div>
      </div>
    </section>

    <section id="decision-sec" aria-labelledby="h-dec" hidden>
      <h2 id="h-dec">A decision rule, written down before the results.</h2>
      <div class="prose"><p>Teams often try a new set-up, see a higher number and ship it. Here the rule is fixed first and its fingerprint is printed in the report, so nobody can move the goalposts afterwards.</p></div>
      <div id="decision"></div>
    </section>

    <section id="judge-sec" aria-labelledby="h-judge" hidden>
      <h2 id="h-judge">Can the AI grader be trusted?</h2>
      <div class="prose" id="judge"></div>
    </section>

    <section aria-labelledby="h-checks">
      <h2 id="h-checks">Four questions most RAG evaluations skip</h2>
      <div class="checks">
        <div class="check"><h3>Is the benchmark testing understanding or string matching?</h3>
          <p>Measures how many of each question's words appear in its own answer, and compares scores on copied and clean questions.</p></div>
        <div class="check"><h3>Does it still work when people ask in their own words?</h3>
          <p>Rewrites every question three ways: without the official key terms, reworded, and as an ordinary citizen would type it. A second model rejects any rewrite that changes the meaning.</p></div>
        <div class="check"><h3>Is the new set-up really better?</h3>
          <p>Compares two retrieval set-ups on the same questions with an exact McNemar test and a decision rule fixed in advance: GO or NO-GO.</p></div>
        <div class="check"><h3>Can the AI grader be trusted?</h3>
          <p>Exports a blind sheet for a person to label, then measures agreement with the grader (Cohen's kappa). A grader that disagrees with people shouldn't report quality.</p></div>
      </div>
    </section>

    <section id="run" aria-labelledby="h-run">
      <h2 id="h-run">Run it on your own system</h2>
      <div class="prose"><p>Works offline, or with any OpenAI-compatible model: Ollama, vLLM, llama.cpp or a hosted API. These results ran on one laptop GPU with open-weight models, so no documents left the machine.</p></div>
<pre><code><span class="c"># install</span>
pip install git+__REPO__

<span class="c"># audit a corpus: one JSON line per document (id, title, text)</span>
ragcheck audit --corpus docs.jsonl --variants ablation,reworded,real_user \
  --retrievers bm25,hybrid --prereg rule.yaml

<span class="c"># open out/report.html</span></code></pre>
      <div class="cta">
        <a class="btn primary" href="__REPO__">Read the code on GitHub</a>
        <a class="btn ghost" href="__SITE__">Ask about a 5-day RAG audit</a>
      </div>
    </section>
  </main>

  <footer>
    <p>Built by Musaed Al-Fareh, AI engineer in the Netherlands. Open source under the MIT licence.</p>
    <p id="foot-data"></p>
    <p>Demo data: vraag-en-antwoord pages from rijksoverheid.nl, published under CC0. This project is independent and not affiliated with the Dutch government.</p>
  </footer>
</div>
<div class="tip" id="tip" role="tooltip"></div>

<script type="application/json" id="data">__DATA__</script>
<script>
(function(){
const D = JSON.parse(document.getElementById('data').textContent);
const M = D.meta, P = M.primary_retriever, R = D.realistic;
const pct = x => x == null ? '–' : (100*x).toFixed(1).replace('.0','') + '%';
const esc = s => String(s).replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const LABEL = {original:'Benchmark wording', ablation:'Official key terms removed',
               reworded:'Reworded, same meaning', real_user:'Asked like a citizen'};
const RNAME = {bm25:'Keyword search (BM25)', dense:'Embedding search', hybrid:'Hybrid search (keywords + embeddings)'};
const $ = id => document.getElementById(id);

// headline
const ret = D.retrieval[P];
const orig = ret.original['hit@5'], real = R ? ret[R]['hit@5'] : null;
$('headline').innerHTML = '<span class="line">The benchmark<br>said ' + pct(orig) + '.</span>' +
  (R ? '<span class="line lost">' + (R==='ablation' ? 'Without the jargon:<br>' : 'Real questions:<br>') + pct(real) + '.</span>' : '');
$('lede').textContent = 'An audit of a search system over ' + M.documents + ' Dutch government Q&A pages. ' +
  'The standard benchmark finds the right page in the top 5 almost every time, because its questions reuse the answer’s own words. ' +
  (R === 'ablation' ? 'Remove just the two official key terms each question shares with its answer, and the score falls to ' + pct(real) + '.'
   : R ? 'Ask the same things the way people do, and the score falls to ' + pct(real) + '.' : '');

// specimen
const ex = D.examples; let k = 0;
function words(q, copied, animate){
  const set = new Set(copied); let n = 0;
  return q.split(' ').map((w,i) => {
    if (!set.has(i)) return esc(w);
    const m = w.match(/^(.*?)([?.,!:;]*)$/);
    return '<span class="w hl" style="animation-delay:' + (animate ? 0.25 + 0.18*(n++) : 0) + 's">' + esc(m[1]) + '</span>' + esc(m[2]);
  }).join(' ');
}
function rank(r){ return r ? '<span>Found at</span><strong>#' + r + '</strong>' : '<strong>Not found</strong><span>in the top 10</span>'; }
function show(i, animate){
  const e = ex[i];
  $('q-orig').innerHTML = words(e.original, e.copied, animate);
  $('r-orig').innerHTML = rank(e.rank_original);
  $('q-real').textContent = e.realistic;
  $('r-real').innerHTML = rank(e.rank_realistic);
  $('r-real').classList.toggle('lost', !e.rank_realistic || e.rank_realistic > 5);
  $('counter').textContent = (i+1) + ' of ' + ex.length;
}
if (ex.length){
  $('who-real').textContent = R === 'ablation' ? 'Without the official key terms' : 'A citizen asks';
  show(0, true);
  $('next').onclick = () => { k = (k+1) % ex.length; show(k, true); };
  if (ex.length < 2) $('next').hidden = true;
} else { document.querySelector('.specimen').hidden = true; }

// tooltip
const tip = $('tip');
function tipOn(ev, html){ tip.innerHTML = html; tip.classList.add('on'); tipMove(ev); }
function tipMove(ev){ const x = Math.min(ev.clientX + 14, innerWidth - 360); tip.style.left = x + 'px'; tip.style.top = (ev.clientY + 16) + 'px'; }
function tipOff(){ tip.classList.remove('on'); }

// bars
$('styles-intro').textContent = 'Each bar is the share of ' + M.questions_scored + ' questions where the right page lands in the top 5 results (hit@5). ' +
  'The grey bar is what a typical benchmark reports; the blue bars are the same questions phrased differently.';
let panels = '', rows = '';
for (const [rn, per] of Object.entries(D.retrieval)){
  panels += '<div class="panel"><h3>' + esc(RNAME[rn] || rn) + '</h3><p class="sub">Right page in the top 5</p>';
  M.variants.forEach((v,i) => {
    const s = per[v], w = (100*s['hit@5']).toFixed(1);
    panels += '<div class="row' + (i===0?' first':'') + '" data-tip="' + esc(LABEL[v]||v) + ': ' + pct(s['hit@5']) +
      '<br>95% interval ' + pct(s['hit@5_ci'][0]) + ' to ' + pct(s['hit@5_ci'][1]) + '<br>' + s.n + ' questions">' +
      '<span class="lab">' + esc(LABEL[v]||v) + '</span><span class="track"><span class="b" style="width:' + w + '%"></span>' +
      '<span class="v" style="left:' + w + '%">' + pct(s['hit@5']) + '</span></span></div>';
    rows += '<tr><td>' + esc(RNAME[rn]||rn) + '</td><td>' + esc(LABEL[v]||v) + '</td><td class="n">' + pct(s['hit@1']) +
      '</td><td class="n">' + pct(s['hit@5']) + '</td><td class="n">' + pct(s['hit@10']) + '</td><td class="n">' + s.mrr.toFixed(3) + '</td></tr>';
  });
  panels += '</div>';
}
$('panels').innerHTML = panels;
$('table').innerHTML = '<table class="data"><tr><th>Search</th><th>Question style</th><th class="n">hit@1</th><th class="n">hit@5</th><th class="n">hit@10</th><th class="n">MRR</th></tr>' + rows + '</table>';
document.querySelectorAll('.row').forEach(r => {
  r.addEventListener('mouseenter', e => tipOn(e, r.dataset.tip));
  r.addEventListener('mousemove', tipMove); r.addEventListener('mouseleave', tipOff);
});

// leakage
const L = D.leakage.original, sq = D.squares, nf = sq.filter(s => s.f).length;
$('leak-big').textContent = pct(L.share_flagged);
$('leak-text').textContent = 'of the ' + sq.length + ' benchmark questions share most of their words, or a run of four words or more, with the page that answers them. ' +
  'On average ' + pct(L.mean_term_overlap) + ' of a question’s words can be found in its answer. The search engine only has to match strings.';
const st = D.stratified[P];
$('split').innerHTML = '<div><span>Copied questions, found in top 5</span><b>' + pct(st.leaky['hit@5']) + '</b></div>' +
  '<div><span>Clean questions, found in top 5</span><b>' + pct(st.clean['hit@5']) + '</b></div>';
$('lg-f').textContent = nf + ' copy their answer';
$('lg-c').textContent = (sq.length - nf) + ' don’t';
const W = $('waffle');
W.setAttribute('aria-label', nf + ' of ' + sq.length + ' questions copy wording from their answer');
W.innerHTML = sq.slice().sort((a,b) => b.f - a.f || b.o - a.o).map((s,i) =>
  '<span class="' + (s.f?'f':'') + '" data-i="' + i + '"></span>').join('');
const sorted = sq.slice().sort((a,b) => b.f - a.f || b.o - a.o);
W.addEventListener('mousemove', e => {
  const i = e.target.dataset && e.target.dataset.i; if (i == null) return tipOff();
  const s = sorted[+i];
  tipOn(e, esc(s.q) + '<br><span style="opacity:.75">' + pct(s.o) + ' of its words appear in its answer</span>');
});
W.addEventListener('mouseleave', tipOff);

// decision
if (D.comparisons && D.comparisons.length){
  const c = D.comparisons[0], go = c.decision === 'GO';
  $('decision-sec').hidden = false;
  $('decision').innerHTML = '<div class="decision' + (go?'':' nogo') + '"><div class="verdict">' + (go?'GO':'NO-GO') + '</div><dl>' +
    '<dt>Question</dt><dd>' + esc(RNAME[c.candidate]||c.candidate) + ' instead of ' + esc(RNAME[c.baseline]||c.baseline) + ', on questions in the style \u201c' + esc((LABEL[c.variant]||c.variant).toLowerCase()) + '\u201d</dd>' +
    '<dt>Rule</dt><dd>Gain of at least ' + (100*c.min_improvement).toFixed(0) + ' points and p &lt; ' + c.alpha + '</dd>' +
    '<dt>Result</dt><dd>' + pct(c.baseline_score) + ' → ' + pct(c.candidate_score) + ' (' + (c.delta>=0?'+':'') + (100*c.delta).toFixed(1) + ' points, 95% interval ' +
      (100*c.delta_ci[0]).toFixed(1) + ' to ' + (100*c.delta_ci[1]).toFixed(1) + ')</dd>' +
    '<dt>Test</dt><dd>Exact McNemar, p ' + (c.p_value < 0.0001 ? '&lt; 0.0001' : '= ' + c.p_value.toFixed(4)) + ', ' + c.n + ' paired questions</dd>' +
    '</dl></div>';
}

// judge
const J = D.calibration;
if (J && J.kappa != null){
  $('judge-sec').hidden = false;
  $('judge').innerHTML = '<p>The AI grader agreed with a person on ' + pct(J.agreement) + ' of ' + J.n + ' answers. Agreement corrected for chance (Cohen’s kappa) is <b>' +
    J.kappa.toFixed(2) + '</b>, so the grader is <b>' + esc(J.verdict) + '</b>. It passes ' + pct(J.judge_pass_rate) + ' of answers where the person passes ' + pct(J.human_pass_rate) + '.</p>';
}

$('foot-data').textContent = 'Generated by ' + M.tool + ' on ' + M.created + '. ' + M.documents + ' documents, ' + M.chunks + ' chunks' +
  (M.chat_model ? ', questions rewritten by ' + M.chat_model + ' and checked by ' + M.check_model : '') + (M.embed_model ? ', embeddings by ' + M.embed_model : '') + '.';
})();
</script>
</body>
</html>
"""
