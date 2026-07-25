"""
export_html.py -- turn a trained tokenizer into ONE self-contained HTML file
that tokenizes live in the browser, with no server and no dependencies.

    python -m cleave.export_html            # trains on the built-in corpus
    # -> writes cleave_tokenizer.html you can open or host anywhere (static)

The exported page embeds the learned merges as JSON and reimplements encode in
a few lines of JavaScript (the same "apply the earliest-learned merge present"
loop as the Python encoder). This is the ultimate "deploy anywhere": a single
file, hostable on any static server or opened straight from disk.
"""

from __future__ import annotations

import json

from .bpe import BPETokenizer
from .corpus import SAMPLE_CORPUS


def build_html(tok):
    """Return a complete HTML document string for the given trained tokenizer."""
    # Export merges as [a, b, new_id]; the JS rebuilds vocab bytes by replaying.
    merges = [[a, b, nid] for (a, b), nid in tok.merges.items()]
    payload = json.dumps({"merges": merges, "specials": tok.specials,
                          "merge_base": tok._merge_base}, ensure_ascii=False)
    return _TEMPLATE.replace("/*__DATA__*/", payload)


# The design: this page is about the atomic units of text, so the aesthetic is a
# precision instrument, not a document. Ink-blue ground, paper text, and a single
# warm signal color for token boundaries. Monospace throughout, because we are
# looking at the machine's view of language. The signature element is the live
# token strip: text you type resolves into discrete, numbered tiles.
_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Cleave — byte-level tokenizer</title>
<style>
  :root{
    --ink:#0f1b2d; --ink2:#16263d; --paper:#eef2f6; --muted:#8aa0bb;
    --line:#28405e; --signal:#f4a259; --signal2:#6bd0c4; --ok:#7ee0a8;
  }
  *{box-sizing:border-box}
  html,body{margin:0}
  body{
    background:var(--ink); color:var(--paper);
    font:15px/1.55 ui-monospace,"SF Mono",Menlo,Consolas,monospace;
    -webkit-font-smoothing:antialiased; padding:0 20px 80px;
  }
  header{max-width:960px;margin:0 auto;padding:34px 0 20px;border-bottom:1px solid var(--line)}
  .brand{display:flex;align-items:baseline;gap:14px}
  h1{font-size:30px;letter-spacing:-.5px;margin:0;font-weight:700}
  h1 .c{color:var(--signal)}
  .tag{color:#9db2cc;font-size:13px}
  .sub{color:#7f97b4;font-size:13px;margin-top:8px;max-width:70ch}
  main{max-width:960px;margin:0 auto}
  .panel{background:var(--ink2);border:1px solid var(--line);border-radius:10px;
    padding:16px;margin-top:22px}
  label.h{display:block;font-size:11px;letter-spacing:.14em;text-transform:uppercase;
    color:#8fa6c2;margin-bottom:9px}
  textarea{width:100%;min-height:120px;resize:vertical;background:#0c1626;
    color:var(--paper);border:1px solid var(--line);border-radius:8px;padding:12px;
    font:inherit;line-height:1.5}
  textarea:focus{outline:2px solid var(--signal);outline-offset:0;border-color:transparent}
  /* the signature: the live token strip */
  .strip{display:flex;flex-wrap:wrap;gap:3px;line-height:1.9}
  .tok{position:relative;padding:2px 1px;border-radius:3px;
    background:rgba(244,162,89,.14);box-shadow:inset 0 -2px 0 rgba(244,162,89,.5);
    white-space:pre;cursor:default}
  .tok:nth-child(2n){background:rgba(107,208,196,.13);box-shadow:inset 0 -2px 0 rgba(107,208,196,.5)}
  .tok:hover{background:var(--signal);color:#0c1626;box-shadow:none}
  .tok .ws{opacity:.35}
  .tok .tip{display:none;position:absolute;left:0;bottom:calc(100% + 6px);z-index:5;
    background:#05213a;border:1px solid var(--signal);color:var(--paper);
    padding:5px 8px;border-radius:6px;white-space:nowrap;font-size:12px;
    box-shadow:0 6px 20px rgba(0,0,0,.45)}
  .tok:hover .tip{display:block}
  .stats{display:flex;flex-wrap:wrap;gap:22px;margin-top:6px}
  .stat .n{font-size:26px;font-weight:700;color:#fff}
  .stat .n.sig{color:var(--signal)}
  .stat .l{font-size:11px;letter-spacing:.12em;text-transform:uppercase;color:#8fa6c2}
  table{border-collapse:collapse;width:100%;margin-top:4px;font-size:13px}
  td,th{text-align:left;padding:6px 10px;border-bottom:1px solid var(--line)}
  th{color:#8fa6c2;font-weight:600;font-size:11px;letter-spacing:.1em;text-transform:uppercase}
  td.r,th.r{text-align:right}
  .note{color:#7f97b4;font-size:12px;margin-top:10px}
  .foot{max-width:960px;margin:26px auto 0;color:#6f88a6;font-size:12px;
    border-top:1px solid var(--line);padding-top:14px}
  @media (max-width:560px){
    body{padding:0 14px 60px} h1{font-size:24px}
    .stats{gap:16px} .stat .n{font-size:22px}
  }
  @media (prefers-reduced-motion:reduce){*{transition:none!important}}
</style>
</head>
<body>
<header>
  <div class="brand">
    <h1><span class="c">/</span>cleave</h1>
    <span class="tag">byte-level BPE · runs entirely in your browser</span>
  </div>
  <div class="sub">Type below to watch text cleave into tokens — the integers a
    language model actually reads. Hover any tile for its id. Nothing is sent
    anywhere; the whole tokenizer is embedded in this one file.</div>
</header>

<main>
  <div class="panel">
    <label class="h" for="in">Input text</label>
    <textarea id="in" spellcheck="false">The model reads tokens, not text. café 🚀 {"count": 42}</textarea>
  </div>

  <div class="panel">
    <label class="h">Token strip</label>
    <div id="strip" class="strip"></div>
    <div class="note" id="legend"></div>
  </div>

  <div class="panel">
    <label class="h">Counts</label>
    <div class="stats">
      <div class="stat"><div class="n sig" id="s_tok">0</div><div class="l">tokens</div></div>
      <div class="stat"><div class="n" id="s_char">0</div><div class="l">characters</div></div>
      <div class="stat"><div class="n" id="s_byte">0</div><div class="l">bytes</div></div>
      <div class="stat"><div class="n" id="s_bpt">0</div><div class="l">bytes / token</div></div>
    </div>
  </div>

  <div class="panel">
    <label class="h">Illustrative input cost</label>
    <table>
      <thead><tr><th>price point</th><th class="r">$ / 1M tokens</th><th class="r">this text</th></tr></thead>
      <tbody id="cost"></tbody>
    </table>
    <div class="note">Reference numbers only — not live prices, shown to give a
      sense of scale. Cost is just token count × rate.</div>
  </div>
</main>

<div class="foot">Cleave — a from-scratch byte-level BPE tokenizer. Lossless by
  construction: decode(encode(text)) returns text exactly, for any Unicode.</div>

<script>
const DATA = /*__DATA__*/;
const PRICES = [["budget", 0.15], ["mid", 3.00], ["frontier", 15.00]];

// ---- rebuild vocab (id -> byte array) by replaying merges in id order ----
const vocab = {};
for (let i = 0; i < 256; i++) vocab[i] = [i];
DATA.merges.slice().sort((a,b)=>a[2]-b[2]).forEach(([a,b,nid]) => {
  vocab[nid] = vocab[a].concat(vocab[b]);
});
const rank = new Map(DATA.merges.map(([a,b,nid]) => [a+","+b, nid]));
const specialById = {};
for (const [s,i] of Object.entries(DATA.specials)) specialById[i] = s;

// ---- pre-tokenizer: a JS port of the Python regex (unicode-aware) ----
const PAT = /'(?:[sdmt]|ll|ve|re)| ?[\p{L}\p{N}_]+| ?[^\s\p{L}\p{N}_]+|\s+/gu;
const enc = new TextEncoder();
const dec = new TextDecoder();

function bpePiece(bytes){
  let seq = Array.from(bytes);
  while (seq.length >= 2){
    // find the present pair with the lowest (earliest) merge rank
    let best = null, bestRank = Infinity;
    for (let i = 0; i < seq.length - 1; i++){
      const r = rank.get(seq[i]+","+seq[i+1]);
      if (r !== undefined && r < bestRank){ bestRank = r; best = i; }
    }
    if (best === null) break;
    const a = seq[best], b = seq[best+1], nid = rank.get(a+","+b);
    const out = [];
    for (let i = 0; i < seq.length; ){
      if (i < seq.length-1 && seq[i]===a && seq[i+1]===b){ out.push(nid); i+=2; }
      else { out.push(seq[i]); i++; }
    }
    seq = out;
  }
  return seq;
}

function encode(text){
  // split on specials first (longest name first)
  const names = Object.keys(DATA.specials).sort((a,b)=>b.length-a.length);
  let parts = [text];
  if (names.length){
    const re = new RegExp("(" + names.map(escapeRe).join("|") + ")");
    parts = text.split(re).filter(x => x !== "");
  }
  const ids = [];
  for (const part of parts){
    if (part in DATA.specials){ ids.push(DATA.specials[part]); continue; }
    for (const m of part.matchAll(PAT)){
      ids.push(...bpePiece(enc.encode(m[0])));
    }
  }
  return ids;
}
function escapeRe(s){ return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"); }

function tokenBytes(id){ return id in specialById ? Array.from(enc.encode(specialById[id])) : vocab[id]; }
function tokenText(id){ return dec.decode(new Uint8Array(tokenBytes(id))); }

// ---- render ----
function render(){
  const text = document.getElementById("in").value;
  const ids = encode(text);
  const strip = document.getElementById("strip");
  strip.innerHTML = "";
  ids.forEach(id => {
    const span = document.createElement("span");
    span.className = "tok";
    let t = tokenText(id);
    // make whitespace visible
    const shown = t.replace(/ /g,"·").replace(/\n/g,"⏎").replace(/\t/g,"⇥");
    span.innerHTML = "<span class='ws'>" + escapeHtml(shown) + "</span>" +
                     "<span class='tip'>id " + id + " · " + tokenBytes(id).length + " bytes</span>";
    strip.appendChild(span);
  });

  const bytes = enc.encode(text).length;
  set("s_tok", ids.length);
  set("s_char", [...text].length);
  set("s_byte", bytes);
  set("s_bpt", ids.length ? (bytes/ids.length).toFixed(2) : "0");

  const cost = document.getElementById("cost");
  cost.innerHTML = "";
  PRICES.forEach(([label, per]) => {
    const tr = document.createElement("tr");
    const dollars = (ids.length/1e6*per);
    tr.innerHTML = "<td>"+label+"</td><td class='r'>$"+per.toFixed(2)+
      "</td><td class='r'>$"+dollars.toFixed(6)+"</td>";
    cost.appendChild(tr);
  });

  // verify the lossless property live and report it in the legend
  const back = new Uint8Array([].concat(...ids.map(tokenBytes)));
  const lossless = dec.decode(back) === text;
  document.getElementById("legend").innerHTML =
    ids.length + " tokens · alternating colors mark boundaries · " +
    (lossless ? "<span style='color:var(--ok)'>✓ round-trips losslessly</span>"
              : "<span style='color:#f2a'>round-trip mismatch</span>");
}
function set(id,v){ document.getElementById(id).textContent = v; }
function escapeHtml(s){ return s.replace(/[&<>]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;'}[c])); }

document.getElementById("in").addEventListener("input", render);
render();
</script>
</body>
</html>
"""


def main():
    tok = BPETokenizer(special_tokens=["<|endoftext|>"])
    print("training tokenizer on built-in corpus (vocab 512)...")
    tok.train(SAMPLE_CORPUS, vocab_size=512)
    html = build_html(tok)
    out = "cleave_tokenizer.html"
    with open(out, "w", encoding="utf-8") as f:
        f.write(html)
    kb = len(html.encode("utf-8")) / 1024
    print(f"wrote {out} ({kb:.0f} KB, self-contained, no server needed)")
    return out


if __name__ == "__main__":
    main()
