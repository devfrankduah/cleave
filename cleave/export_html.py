"""
export_html.py: turn a trained tokenizer into ONE self-contained HTML file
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
from .gpt2 import GPT2Tokenizer


def build_html(tok):
    """Return a complete HTML document string for the given trained tokenizer."""
    if isinstance(tok, GPT2Tokenizer):
        raise TypeError("the page splits text the way cleave does, so it can't show GPT-2's tokens")
    # Export merges as [a, b, new_id]; the JS rebuilds vocab bytes by replaying.
    merges = [[a, b, nid] for (a, b), nid in tok.merges.items()]
    payload = json.dumps({"merges": merges, "specials": tok.specials,
                          "merge_base": tok._merge_base}, ensure_ascii=False)
    return _TEMPLATE.replace("/*__DATA__*/", payload)


# The design: this page is about the atomic units of text, so it reads as a
# precision instrument on a clean white ground. A sans display face frames the
# page; monospace carries the token data (ids, bytes, tiles); a single blue
# accent marks token boundaries. The signature element is the live token strip:
# text you type resolves into discrete, hoverable tiles that reveal their ids.
_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Cleave, byte-level tokenizer</title>
<style>
  :root{
    --bg:#ffffff; --sub:#f5f5f7; --inset:#fafafa;
    --ink:#1d1d1f; --ink2:#48484a; --muted:#86868b;
    --line:#d2d2d7; --line2:#e8e8ed;
    --accent:#0071e3; --accent-press:#0060c0; --accent-tint:rgba(0,113,227,.10);
    --good:#1a7f4b; --bad:#c0392b;
    --mono:ui-monospace,"SF Mono",SFMono-Regular,Menlo,Consolas,monospace;
    --sans:-apple-system,BlinkMacSystemFont,"SF Pro Display","SF Pro Text","Helvetica Neue",Arial,sans-serif;
    --maxw:960px;
  }
  *{box-sizing:border-box}
  html{-webkit-text-size-adjust:100%}
  body{margin:0;background:var(--bg);color:var(--ink);font-family:var(--sans);
       font-size:17px;line-height:1.5;-webkit-font-smoothing:antialiased;text-rendering:optimizeLegibility}

  /* sticky, blurred nav */
  .nav{position:sticky;top:0;z-index:20;display:flex;align-items:center;gap:12px;
       padding:13px clamp(18px,5vw,40px);
       background:rgba(255,255,255,.72);backdrop-filter:saturate(180%) blur(20px);
       -webkit-backdrop-filter:saturate(180%) blur(20px);border-bottom:1px solid var(--line2)}
  .wordmark{display:flex;align-items:center;gap:9px;font-weight:600;font-size:19px;letter-spacing:-.012em}
  .wordmark .mark{color:var(--accent);display:inline-flex;align-items:center}
  .tagline{color:var(--muted);font-size:14px;margin-left:auto}

  main{max-width:var(--maxw);margin:0 auto;padding:0 clamp(18px,5vw,40px) 96px}

  /* hero: open with the thesis */
  .hero{padding:clamp(48px,8vw,88px) 0 clamp(6px,2vw,14px);max-width:720px}
  .eyebrow{font-size:14px;font-weight:600;color:var(--accent);margin:0 0 18px}
  h1{font-size:clamp(2.3rem,5.6vw,3.6rem);line-height:1.06;letter-spacing:-.025em;font-weight:600;margin:0 0 20px}
  .lede{font-size:clamp(1.08rem,2vw,1.28rem);line-height:1.45;color:var(--ink2);margin:0;max-width:62ch;font-weight:400}

  .panel{background:var(--sub);border-radius:18px;padding:clamp(18px,2.6vw,26px);margin-top:20px}
  label.h{display:block;font-size:12px;letter-spacing:.02em;color:var(--muted);font-weight:600;margin-bottom:12px}
  textarea{width:100%;min-height:120px;resize:vertical;background:var(--bg);color:var(--ink);
    border:1px solid var(--line);border-radius:12px;padding:14px;
    font-family:var(--mono);font-size:15px;line-height:1.6;transition:border-color .15s ease,box-shadow .15s ease}
  textarea:hover{border-color:var(--muted)}
  textarea:focus{outline:none;border-color:var(--accent);box-shadow:0 0 0 3px var(--accent-tint)}

  /* the signature: the live token strip */
  .strip{display:flex;flex-wrap:wrap;gap:4px;line-height:2;font-family:var(--mono);font-size:15px}
  .tok{position:relative;padding:3px 3px;border-radius:5px;font-family:var(--mono);
    background:var(--accent-tint);box-shadow:inset 0 -2px 0 rgba(0,113,227,.45);
    white-space:pre;cursor:default;transition:background .1s ease}
  .tok:nth-child(2n){background:rgba(29,29,31,.055);box-shadow:inset 0 -2px 0 rgba(29,29,31,.26)}
  .tok:hover{background:var(--accent);color:#fff;box-shadow:none}
  .tok .ws{color:var(--muted)}
  .tok:hover .ws{color:rgba(255,255,255,.75)}
  .tok .tip{display:none;position:absolute;left:0;bottom:calc(100% + 7px);z-index:5;
    background:var(--ink);border:1px solid var(--ink);color:#fff;
    padding:6px 9px;border-radius:8px;white-space:nowrap;font-size:12px;font-family:var(--mono);
    box-shadow:0 8px 24px rgba(0,0,0,.18)}
  .tok:hover .tip{display:block}
  .note{color:var(--muted);font-size:13px;margin-top:12px;line-height:1.5}

  /* counts: hairline-divided stat grid */
  .stats{display:grid;grid-template-columns:repeat(4,1fr);gap:1px;margin-top:2px;
    background:var(--line2);border:1px solid var(--line2);border-radius:14px;overflow:hidden}
  .stat{background:var(--bg);padding:18px 20px}
  .stat .n{font-size:clamp(24px,3.4vw,30px);font-weight:600;font-family:var(--sans);letter-spacing:-.02em;color:var(--ink)}
  .stat .n.accent{color:var(--accent)}
  .stat .l{font-size:12px;color:var(--muted);margin-top:6px;font-weight:500}

  table{border-collapse:collapse;width:100%;margin-top:2px;font-size:14px;font-family:var(--mono)}
  td,th{text-align:left;padding:9px 8px;border-bottom:1px solid var(--line2)}
  tr:last-child td{border-bottom:none}
  th{color:var(--muted);font-weight:600;font-size:11px;letter-spacing:.04em;text-transform:uppercase;font-family:var(--sans)}
  td.r,th.r{text-align:right}

  .foot{color:var(--muted);font-size:13px;margin-top:28px;padding-top:24px;
    border-top:1px solid var(--line2);line-height:1.65;max-width:74ch}

  @media (max-width:640px){
    .tagline{display:none}
    .stats{grid-template-columns:repeat(2,1fr)}
  }
  @media (prefers-reduced-motion:reduce){*{transition:none!important}}
</style>
</head>
<body>
<nav class="nav">
  <span class="wordmark"><span class="mark"><svg width="15" height="15" viewBox="0 0 16 16" fill="currentColor" aria-hidden="true"><rect x="2" y="3" width="4.6" height="10" rx="1.3"/><rect x="9.4" y="3" width="4.6" height="10" rx="1.3"/></svg></span> cleave</span>
  <span class="tagline">Byte-level BPE, entirely in your browser</span>
</nav>
<main>
  <section class="hero">
    <p class="eyebrow">Byte-level BPE tokenizer</p>
    <h1>See your text the way a model does.</h1>
    <p class="lede">A language model never reads text: it reads token ids, the integers that byte-pair encoding splits your text into. Type below and watch it cleave into tokens, then hover any tile for its id. Nothing is sent anywhere; the whole tokenizer is embedded in this one file.</p>
  </section>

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
      <div class="stat"><div class="n accent" id="s_tok">0</div><div class="l">tokens</div></div>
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
    <div class="note">Reference numbers only, not live prices, shown to give a
      sense of scale. Cost is just token count × rate.</div>
  </div>

  <footer class="foot">Cleave is a from-scratch byte-level BPE tokenizer. Lossless by
    construction: decode(encode(text)) returns the text exactly, for any valid Unicode text.</footer>
</main>

<script>
const DATA = /*__DATA__*/;
const PRICES = [["budget", 0.15], ["mid", 3.00], ["frontier", 15.00]];
const CHECK = '<svg width="12" height="12" viewBox="0 0 14 14" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" style="vertical-align:-1px;margin-right:4px"><path d="M2.5 7.5 6 11l5.5-7.5"/></svg>';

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
// Whitespace is spelled out to match Python's \s exactly. JavaScript's \s also
// matches U+FEFF and misses U+001C to U+001F and U+0085, which would cut text
// into different pieces, and so different ids, than the Python encoder.
const WS = "\\t\\n\\v\\f\\r\\x1c-\\x20\\x85\\xa0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000";
const PAT = new RegExp("'(?:[sdmt]|ll|ve|re)| ?[\\p{L}\\p{N}_]+| ?[^" + WS +
                       "\\p{L}\\p{N}_]+|[" + WS + "]+", "gu");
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
    if (names.includes(part)){ ids.push(DATA.specials[part]); continue; }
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
    (lossless ? "<span style='color:var(--good)'>" + CHECK + "round-trips losslessly</span>"
              : "<span style='color:var(--bad)'>round-trip mismatch</span>");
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
