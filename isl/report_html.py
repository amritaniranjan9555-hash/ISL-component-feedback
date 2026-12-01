"""Self-contained HTML report for one attempt (inline CSS, images embedded)."""

import base64
import html
from pathlib import Path

from .feedback import LABELS, ORDER

CSS = """
:root{--bg:#fbfbf9;--fg:#1d1d1b;--muted:#6b6b66;--card:#ffffff;--line:#e4e2dc;
--close:#2e7d4f;--within:#8a6d1a;--outside:#b23b2e;--na:#7a7a7a}
@media (prefers-color-scheme:dark){:root{--bg:#161614;--fg:#ecebe6;--muted:#a3a29b;--card:#1f1f1c;
--line:#34332f;--close:#6cc492;--within:#e0bf62;--outside:#f08a7c;--na:#9a9a9a}}
body{background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif;margin:0;padding:24px 16px}
main{max-width:920px;margin:auto}
h1{font-size:1.5rem;margin:0 0 4px}h2{font-size:1.15rem;margin:28px 0 8px}
.meta{color:var(--muted);font-size:.9rem}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px;margin:12px 0}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:10px}
.comp{border:1px solid var(--line);border-radius:8px;padding:10px 12px}
.comp h3{margin:0 0 4px;font-size:1rem}
.badge{display:inline-block;font-size:.75rem;font-weight:600;padding:1px 8px;border-radius:99px;border:1px solid currentColor}
.close{color:var(--close)}.within{color:var(--within)}.outside{color:var(--outside)}.na{color:var(--na)}
.num{font-variant-numeric:tabular-nums;color:var(--muted);font-size:.85rem}
ul{margin:6px 0 0 18px;padding:0}li{margin:2px 0}
.note{border-left:3px solid var(--outside);padding:6px 10px;margin:6px 0}
.tbl{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:.85rem}
td,th{border-bottom:1px solid var(--line);padding:4px 6px;text-align:left}
img{max-width:100%;border:1px solid var(--line);border-radius:6px;background:#fff}
.small{font-size:.85rem;color:var(--muted)}
"""


def _img(path):
    data = base64.b64encode(Path(path).read_bytes()).decode()
    return f'<img alt="{html.escape(Path(path).name)}" src="data:image/png;base64,{data}">'


def _fmt(x, nd=3):
    return "–" if x is None else f"{x:.{nd}f}"


def render_html(result, fb, figures):
    e = html.escape
    out = [f"<title>ISL feedback – {e(result['sign'])}</title><style>{CSS}</style><main>",
           f"<h1>Feedback: “{e(result['sign'])}”</h1>",
           f"<div class='meta'>Input: {e(result['input'])} · Reference bank: {e(result['bank'])}</div>"]
    if fb["capture_notes"]:
        out.append("<h2>Recording notes</h2>")
        out += [f"<div class='note'>{e(n)}</div>" for n in fb["capture_notes"]]
    for hand, h in result["hands"].items():
        out.append(f"<h2>{e(hand.capitalize())} hand ({e(h['role'])}) – compared with "
                   f"{h['n_usable_references']} reference recordings"
                   f"{' (this recording itself excluded)' if h['self_excluded'] else ''}</h2><div class='grid'>")
        items = {i["component"]: i for i in fb["hands"][hand]["components"]}
        for c in ORDER:
            s, item = h["components"][c], items[c]
            cls = s["band"] if s["status"] == "assessed" else "na"
            badge = s["band"] if s["status"] == "assessed" else s["status"].replace("_", " ")
            body = (f"<p>{e(item['message'])}</p>" + ("<ul>" + "".join(f"<li>{e(x)}</li>" for x in item["hints"])
                                                       + "</ul>" if item["hints"] else "")
                    if item["message"] else f"<p class='small'>{e(item['not_assessed'])}</p>")
            out.append(f"<div class='comp'><h3>{e(LABELS[c].capitalize())} "
                       f"<span class='badge {cls}'>{e(badge)}</span></h3>{body}"
                       f"<div class='num'>distance {_fmt(s['distance'])} · typical {_fmt(s['typical'])} · "
                       f"fence {_fmt(s['upper_fence'])} {e(s['unit'])}<br>reference percentile "
                       f"{_fmt(s['reference_percentile'], 0)}</div></div>")
        out.append("</div>")
    if figures:
        out.append("<h2>Figures</h2>")
        for title, p in figures:
            out.append(f"<div class='card'><div class='small'>{e(title)}</div>{_img(p)}</div>")
    out.append("""<h2>How these results are calculated</h2><div class='card small'>
<p><b>Distance</b>: for each component, the attempt is aligned with every reference recording by
Dynamic Time Warping (so signing speed does not matter) and the average per-frame mismatch is
measured. The value shown is the median over the references.</p>
<p><b>Typical / fence</b>: the same median distance computed for each reference recording against
the other references. <i>Typical</i> is its median; <i>fence</i> is Q3 + 1.5×IQR, the upper end of
the normal spread among correct recordings. <b>Bands</b>: close ≤ typical &lt; within ≤ fence &lt; outside.</p>
<p><b>Reference percentile</b>: the share of reference recordings that are at least as far from the
other references as this attempt. It is <b>not</b> an accuracy, probability or confidence value.</p>
<p>The cut-offs are <b>provisional</b>: about 19 reference recordings, signer identities unknown, and
the system has not yet been evaluated on independent learner recordings.</p></div></main>""")
    return "\n".join(out)
