"""Build the site's search index and agent map from the published pages.

Reads pages.json, opens each page's index.html, and writes:
  search-index.json  every page, section (deep link) and glossary term, for the home page search
  llms.txt           a markdown map of all pages and their sections, for agents and LLM tools
Run after adding or changing any page:  python scripts/build_index.py
"""
import html, json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SITE = "https://ylnhari.github.io/ml-scratchpad/"
CATS = json.loads((ROOT / "categories.json").read_text(encoding="utf-8"))
CAT_IDS = [c["id"] for c in CATS]

def text(fragment):
    fragment = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", fragment, flags=re.S)
    fragment = re.sub(r"<[^>]+>", " ", fragment)
    return re.sub(r"\s+", " ", html.unescape(fragment)).replace("¶", "").strip()

def clip(s, n=320):
    return s if len(s) <= n else s[: s.rfind(" ", 0, n)] + " …"

def interactive(src):
    out = []
    for m in re.finditer(r'<section id="([^"]+)"[^>]*>(.*?)</section>', src, flags=re.S):
        sid, body = m.group(1), m.group(2)
        h2 = re.search(r"<h2[^>]*>(.*?)</h2>", body, flags=re.S)
        if not h2 or sid in ("next", "next-vllm", "sources", "x-glossary", "glossary"):
            continue
        num = re.search(r'<span class="(?:n|number)">([^<]+)</span>', body)
        cap = re.search(r'<ul class="cap[^"]*">(.*?)</ul>', body, flags=re.S) or re.search(r'<p class="cap">(.*?)</p>', body, flags=re.S) or re.search(r'<p class="intro">(.*?)</p>', body, flags=re.S)
        out.append({"type": "section", "id": sid, "num": text(num.group(1)) if num else "",
                    "heading": text(h2.group(1)), "text": clip(text(cap.group(1)) if cap else "", 1000)})
    for m in re.finditer(r'<div class="gl-i" id="([^"]+)"><dt>(.*?)</dt><dd>(.*?)</dd>', src, flags=re.S):
        out.append({"type": "term", "id": m.group(1), "heading": text(m.group(2)), "text": clip(text(m.group(3)), 220)})
    return out

def notebook(src):
    out, heads = [], list(re.finditer(r'<h([123]) id="([^"]+)"[^>]*>(.*?)</h\1>', src, flags=re.S))
    for i, m in enumerate(heads):
        if m.group(1) == "1" and i == 0:
            continue
        end = heads[i + 1].start() if i + 1 < len(heads) else len(src)
        para = re.search(r"<p>(.*?)</p>", src[m.end():end], flags=re.S)
        out.append({"type": "section", "id": m.group(2), "num": "", "heading": text(m.group(3)),
                    "text": clip(text(para.group(1)) if para else "", 600)})
    return out

def main():
    pages = json.loads((ROOT / "pages.json").read_text(encoding="utf-8"))
    index, problems = [], []
    md = ["# ylnhari / ml-scratchpad", "", "> Visual explainers and executed notebooks on LLMs: training, inference, serving, retrieval (RAG), GPUs and number formats. Each page is self-contained HTML; sections have stable #anchors.", "",
                              f"Search all sections and terms: {SITE}?q=<words>  ·  Machine-readable index: {SITE}search-index.json", ""]
    for p in pages:
        if p.get("category") not in CAT_IDS:
            problems.append(f'{p["path"]}: category "{p.get("category")}" not in categories.json')
        f = ROOT / p["path"] / "index.html"
        if not f.exists():
            problems.append(f"{p['path']}: index.html missing"); continue
        src = f.read_text(encoding="utf-8")
        items = interactive(src) if p["kind"] == "interactive" else notebook(src)
        p["sections"] = sum(1 for x in items if x["type"] == "section")
        index.append({"type": "page", "path": p["path"], "heading": p["title"], "text": p["desc"],
                      "tags": p["tags"], "keywords": p.get("keywords", []), "category": p.get("category"), "kind": p["kind"]})
        for x in items:
            x["path"] = p["path"]
            index.append(x)
    if problems:
        sys.exit("\n".join(problems))
    for c in CATS:
        md += [f"## {c['title']}", "", c["desc"], ""]
        for p in [p for p in pages if p.get("category") == c["id"]]:
            md.append(f"- [{p['title']}]({SITE}{p['path']}) ({p['kind']}): {p['desc']}")
            for x in [x for x in index if x.get("path") == p["path"] and x["type"] == "section"]:
                md.append(f"  - [{(x['num'] + ' ') if x['num'] else ''}{x['heading']}]({SITE}{p['path']}#{x['id']})")
        md.append("")
    (ROOT / "search-index.json").write_text(json.dumps(index, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    (ROOT / "llms.txt").write_text("\n".join(md), encoding="utf-8")
    n = {t: sum(1 for x in index if x["type"] == t) for t in ("page", "section", "term")}
    print(f"search-index.json: {n['page']} pages, {n['section']} sections, {n['term']} terms; llms.txt written")

if __name__ == "__main__":
    main()
