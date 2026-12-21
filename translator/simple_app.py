"""simple_app.py - a small web interface (no install needed) for the translator. Standard library only.

Run from any folder:   python3 translator/simple_app.py
It opens http://localhost:8000 in your browser. Stop it with Ctrl + C.

Type an English sentence and press Translate: the page shows the French translation
and every step of the pipeline (clean + spelling, word by word, LM, rules).
The "Show results" button runs the same evaluation as evaluate.py.
"""

import io
import json
import webbrowser
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from translate import (english_rules, english_tokens, lm_pick, pos_of, translate,
                       translate_word_by_word, DICTIONARY)
from evaluate import evaluate_all

HOST = "127.0.0.1"
EXAMPLES = ["I don't like the mlk.", "I sit on the bank of the river", "I go to the bank.",
            "The children eat delicious bananas", "my mother is happy", "I hate ducks",
            "Natural Language Processing", "The girl has a big red car"]


def translation_steps(sentence):
    """Everything the page shows for one sentence.  # LAB02-04"""
    tokens = english_tokens(sentence)
    log = io.StringIO()
    with redirect_stdout(log):                       # keep the LM's explanation lines
        with_lm = lm_pick(english_rules(tokens), verbose=True)
    lm_lines = [line.strip() for line in log.getvalue().splitlines() if line.strip()]
    return {
        "english": sentence,
        "tokens": tokens,
        "pos": [f"{t}/{pos_of(t)}" for t in tokens],
        "word_by_word": translate_word_by_word(sentence),
        "with_lm": with_lm,
        "lm_choices": lm_lines,
        "final": translate(sentence),
        "unknown": [t for t in tokens if pos_of(t) == "not in dictionary"],
    }


def results_summary():
    """Accuracy and perplexity, as in evaluate.py.  # LAB04"""
    r = evaluate_all()
    def wrong(rows):
        return [{"english": e, "output": o[2], "reference": ref}
                for e, ref, o in rows if o[2].lower() != ref.lower()]
    return {
        "accuracy": r["accuracy"], "new_accuracy": r["new_accuracy"],
        "perplexity": {str(k): v for k, v in r["perplexity"].items()},
        "exact": len(r["rows"]) - len(wrong(r["rows"])), "total": len(r["rows"]),
        "new_exact": len(r["new_rows"]) - len(wrong(r["new_rows"])), "new_total": len(r["new_rows"]),
        "new_wrong": wrong(r["new_rows"]),
        "v2_accuracy": r["v2_accuracy"], "v2_exact": len(r["v2_rows"]) - len(wrong(r["v2_rows"])),
        "v2_total": len(r["v2_rows"]),
        "ds_accuracy": r["ds_accuracy"], "ds_exact": len(r["ds_rows"]) - len(wrong(r["ds_rows"])),
        "ds_total": len(r["ds_rows"]),
    }


PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>English to French translator</title>
<style>
  :root { --bg:#f6f7fb; --card:#ffffff; --text:#1d2433; --muted:#5d6678; --line:#e1e5ee;
          --accent:#2f5bd3; --accent-text:#ffffff; --good:#1f8a4c; --warn:#b4531a; --code:#f0f2f7; }
  @media (prefers-color-scheme: dark) {
    :root { --bg:#14171f; --card:#1d212c; --text:#e8ebf2; --muted:#a1a9ba; --line:#2e3442;
            --accent:#7c9cff; --accent-text:#0d1020; --good:#5fd394; --warn:#ffad73; --code:#262b38; }
  }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--bg); color:var(--text);
         font:16px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
  main { max-width: 860px; margin: 0 auto; padding: 32px 16px 64px; }
  h1 { font-size: 1.6rem; margin: 0 0 4px; }
  .sub { color: var(--muted); margin: 0 0 24px; }
  .card { background: var(--card); border: 1px solid var(--line); border-radius: 12px; padding: 20px; margin-bottom: 16px; }
  .row { display: flex; gap: 8px; flex-wrap: wrap; }
  input[type=text] { flex: 1 1 320px; min-width: 0; font-size: 1.05rem; padding: 12px 14px; border-radius: 8px;
         border: 1px solid var(--line); background: var(--bg); color: var(--text); }
  button { font-size: 1rem; padding: 12px 18px; border-radius: 8px; border: 0; cursor: pointer;
           background: var(--accent); color: var(--accent-text); font-weight: 600; }
  button.ghost { background: transparent; color: var(--accent); border: 1px solid var(--line); font-weight: 500; padding: 6px 12px; font-size: .9rem; }
  .chips { margin-top: 12px; }
  .label { color: var(--muted); font-size: .85rem; text-transform: uppercase; letter-spacing: .04em; margin-bottom: 4px; }
  .final { font-size: 1.7rem; font-weight: 600; margin: 4px 0 0; overflow-wrap: anywhere; }
  .warn { color: var(--warn); margin-top: 8px; font-size: .95rem; }
  ol.steps { padding-left: 20px; margin: 0; }
  ol.steps li { margin-bottom: 14px; }
  .step-title { font-weight: 600; }
  code, .mono { font-family: ui-monospace, Menlo, monospace; font-size: .92rem; background: var(--code);
         padding: 2px 6px; border-radius: 6px; overflow-wrap: anywhere; }
  .mono { display: block; padding: 8px 10px; margin-top: 4px; white-space: pre-wrap; }
  table { border-collapse: collapse; width: 100%; font-size: .95rem; }
  th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--line); vertical-align: top; }
  th.num, td.num { text-align: right; font-variant-numeric: tabular-nums; }
  .table-wrap { overflow-x: auto; }
  .good { color: var(--good); font-weight: 600; }
  .hidden { display: none; }
  footer.team { margin-top: 24px; background: var(--card); border: 1px solid var(--line); border-radius: 12px;
                padding: 20px; text-align: center; }
  .tf-kicker { color: var(--muted); font-size: .78rem; letter-spacing: .1em; text-transform: uppercase; margin-bottom: 12px; }
  .tf-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 8px; }
  .tf-member { display: flex; align-items: center; gap: 10px; padding: 8px 12px; border-radius: 10px;
               background: var(--bg); font-weight: 600; text-align: left; }
  .tf-avatar { flex: none; width: 32px; height: 32px; border-radius: 50%; display: grid; place-items: center;
               background: var(--accent); color: var(--accent-text); font-size: .75rem; font-weight: 700; }
  .tf-staff { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 8px; margin-top: 12px; }
  .tf-role { padding: 10px 12px; border-radius: 10px; border: 1px dashed var(--line); }
  .tf-role small { display: block; color: var(--muted); font-size: .72rem; letter-spacing: .06em; text-transform: uppercase; }
  .tf-faculty { margin-top: 14px; color: var(--muted); font-size: .9rem; }
  .tf-version { display: inline-block; margin-top: 10px; padding: 2px 12px; border-radius: 999px;
                border: 1px solid var(--line); color: var(--muted); font-size: .75rem; }
</style>
</head>
<body>
<main>
  <h1>English → French translator</h1>
  <p class="sub">Cleaning + spelling fix (LAB02, LAB03) → dictionary → bigram language model (LAB04) → regex rules (LAB03)</p>

  <div class="card">
    <form id="form" class="row">
      <input id="sentence" type="text" autocomplete="off" placeholder="Type a short English sentence"
             value="I don't like the mlk." aria-label="English sentence">
      <button type="submit">Translate</button>
    </form>
    <div class="chips row" id="examples"></div>
  </div>

  <div class="card hidden" id="result">
    <div class="label">French</div>
    <p class="final" id="final"></p>
    <div class="warn hidden" id="unknown"></div>
  </div>

  <div class="card hidden" id="steps-card">
    <div class="label">How it got there</div>
    <ol class="steps" id="steps"></ol>
  </div>

  <div class="card">
    <div class="row" style="justify-content:space-between;align-items:center">
      <div><div class="label" style="margin:0">Evaluation</div>Same numbers as <code>evaluate.py</code></div>
      <button class="ghost" id="results-btn" type="button">Show results</button>
    </div>
    <div id="results"></div>
  </div>

  <footer class="team">
    <div class="tf-kicker">Project team</div>
    <div class="tf-grid">
      <div class="tf-member"><span class="tf-avatar">AA</span>Ahmed Ayman</div>
      <div class="tf-member"><span class="tf-avatar">OM</span>Omar Mohamed</div>
      <div class="tf-member"><span class="tf-avatar">MW</span>Mariam Waleed</div>
      <div class="tf-member"><span class="tf-avatar">AN</span>Aya Nor el-deen</div>
    </div>
    <div class="tf-staff">
      <div class="tf-role"><small>Supervisor</small><b>Dr. Fatma Gadelrab</b></div>
      <div class="tf-role"><small>Assistant Lecturer</small><b>Badr Gamal</b></div>
    </div>
    <div class="tf-faculty">Faculty of Computers and Artificial Intelligence · Matrouh University</div>
    <span class="tf-version">With Dataset - V3</span>
  </footer>
</main>
<script>
const EXAMPLES = __EXAMPLES__;
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));

for (const ex of EXAMPLES) {
  const b = document.createElement("button");
  b.type = "button"; b.className = "ghost"; b.textContent = ex;
  b.onclick = () => { $("sentence").value = ex; run(); };
  $("examples").appendChild(b);
}

async function run() {
  const sentence = $("sentence").value;
  const res = await fetch("/translate", {method: "POST", body: JSON.stringify({sentence})});
  const d = await res.json();
  $("result").classList.remove("hidden");
  $("final").textContent = d.final || "(nothing to translate)";
  const unk = $("unknown");
  if (d.unknown.length) {
    unk.textContent = "Not in the dictionary, shown as [word?]: " + d.unknown.join(", ");
    unk.classList.remove("hidden");
  } else unk.classList.add("hidden");
  const lm = d.lm_choices.length
    ? '<span class="mono">' + d.lm_choices.map(esc).join("\\n") + "</span>"
    : " <span style='color:var(--muted)'>(every word had one candidate)</span>";
  $("steps").innerHTML = `
    <li><div class="step-title">Clean + spelling fix</div><code>${esc(d.tokens.join(" "))}</code></li>
    <li><div class="step-title">POS tags from the dictionary</div><code>${esc(d.pos.join("  "))}</code></li>
    <li><div class="step-title">Word by word (baseline)</div><code>${esc(d.word_by_word)}</code></li>
    <li><div class="step-title">Bigram LM picks the candidates</div><code>${esc(d.with_lm)}</code>${lm}</li>
    <li><div class="step-title">Regex rules (order, agreement, articles, ne…pas, elision)</div><code>${esc(d.final)}</code></li>`;
  $("steps-card").classList.remove("hidden");
}

$("form").onsubmit = e => { e.preventDefault(); run(); };

$("results-btn").onclick = async () => {
  $("results").innerHTML = "<p>Running…</p>";
  const r = await (await fetch("/results")).json();
  const names = Object.keys(r.accuracy);
  const rows = names.map(n => `<tr><td>${esc(n)}</td><td class="num">${r.accuracy[n].toFixed(1)} %</td>
                                 <td class="num">${r.new_accuracy[n].toFixed(1)} %</td>
                                 <td class="num">${r.v2_accuracy[n].toFixed(1)} %</td>
                                 <td class="num">${r.ds_accuracy[n].toFixed(1)} %</td></tr>`).join("");
  const wrong = r.new_wrong.map(w => `<tr><td>${esc(w.english)}</td><td>${esc(w.output)}</td><td>${esc(w.reference)}</td></tr>`).join("");
  $("results").innerHTML = `
    <div class="table-wrap" style="margin-top:12px"><table>
      <tr><th>Version</th><th class="num">Test set (${r.total})</th><th class="num">Fresh set (${r.new_total})</th><th class="num">New words (${r.v2_total})</th><th class="num">50k dataset (${r.ds_total})</th></tr>
      ${rows}
      <tr><td>Exact sentences</td><td class="num good">${r.exact} / ${r.total}</td><td class="num good">${r.new_exact} / ${r.new_total}</td><td class="num good">${r.v2_exact} / ${r.v2_total}</td><td class="num good">${r.ds_exact} / ${r.ds_total}</td></tr>
    </table></div>
    <p>LM perplexity on held-out French: k = 1.0 → <b>${r.perplexity["1.0"].toFixed(2)}</b>,
       k = 0.1 → <b>${r.perplexity["0.1"].toFixed(2)}</b> (lower is better)</p>
    <div class="label">Fresh-set sentences it gets wrong</div>
    <div class="table-wrap"><table><tr><th>English</th><th>Output</th><th>Reference</th></tr>${wrong}</table></div>`;
};

run();
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def _send(self, body, content_type):
        data = body.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/results":
            self._send(json.dumps(results_summary()), "application/json")
        elif self.path in ("/", "/index.html"):
            self._send(PAGE.replace("__EXAMPLES__", json.dumps(EXAMPLES)), "text/html; charset=utf-8")
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/translate":
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", 0))
        try:
            sentence = str(json.loads(self.rfile.read(length) or b"{}").get("sentence", ""))[:500]
        except ValueError:
            sentence = ""
        self._send(json.dumps(translation_steps(sentence)), "application/json")

    def log_message(self, *args):          # keep the Terminal quiet
        pass


def main(port=8000):
    for p in range(port, port + 20):       # use the next port if 8000 is busy
        try:
            server = ThreadingHTTPServer((HOST, p), Handler)
            break
        except OSError:
            continue
    else:
        raise SystemExit("No free port between 8000 and 8019.")
    url = f"http://localhost:{p}"
    print(f"Translator running at {url}  ({len(DICTIONARY)} English words)")
    print("Opening your browser. Press Ctrl + C here to stop.")
    webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
