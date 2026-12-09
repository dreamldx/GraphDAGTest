"""解析并对比抽取结果。

用法: uv run analyze_extraction.py                  # 对比 experiments/out_*.jsonl
      uv run analyze_extraction.py --show 123456   # 查看某篇文章解析出的实体/关系
"""
import argparse
import glob
import json
import os
import re
from collections import Counter

REC = re.compile(r'^\(\s*"(entity|relationship)"\s*<\|>(.*)\)\s*$', re.S)
CJK = re.compile(r"[㐀-鿿]")


def parse(content):
    ents, rels, bad = [], [], 0
    body = content.replace("<|COMPLETE|>", "")
    # 模型常用换行而非 ## 分隔记录:两者都当分隔符,不以 "(" 开头的行并入上一条
    chunks = []
    for line in body.replace("##", "\n").split("\n"):
        line = line.strip()
        if not line:
            continue
        if line.startswith("(") or not chunks:
            chunks.append(line)
        else:
            chunks[-1] += " " + line
    for chunk in chunks:
        m = REC.match(chunk)
        if not m:
            bad += 1
            continue
        f = [x.strip() for x in m.group(2).split("<|>")]
        if m.group(1) == "entity" and len(f) == 3:
            ents.append(dict(name=f[0], type=f[1].lower(), desc=f[2]))
        elif m.group(1) == "relationship" and len(f) == 4:
            try:
                s = float(f[3])
            except ValueError:
                s = None
            rels.append(dict(src=f[0], tgt=f[1], desc=f[2], strength=s))
        elif m.group(1) == "relationship" and len(f) == 3 and re.search(r"\|\s*\d+$", f[2]):
            # 模型把强度前的 <|> 写成了单个 |:恢复,但标记为"格式偏差"
            desc, s = f[2].rsplit("|", 1)
            rels.append(dict(src=f[0], tgt=f[1], desc=desc.strip(), strength=float(s), recovered=True))
        else:
            bad += 1
    return ents, rels, bad, "<|COMPLETE|>" in content


def load(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def summarize(path, docs):
    recs = load(path)
    ok = [r for r in recs if r.get("content") and not r.get("error")]
    err = len(recs) - len(ok)
    n = len(ok)
    if not n:
        print(f"{path}: 没有成功记录(失败 {err})")
        return
    strict_clean = recov = clean = ents_n = rels_n = bad_n = dangling = dup = cjk_names = bad_strength = trunc = 0
    types = Counter()
    pt = ct = 0
    cost = lat = 0.0
    per1k = []
    for r in ok:
        ents, rels, bad, complete = parse(r["content"])
        names = [e["name"] for e in ents]
        nameset = set(names)
        ents_n += len(ents)
        rels_n += len(rels)
        bad_n += bad
        dup += len(names) - len(nameset)
        cjk_names += sum(bool(CJK.search(x)) for x in names)
        dangling += sum(1 for x in rels if x["src"] not in nameset or x["tgt"] not in nameset)
        bad_strength += sum(1 for x in rels if x["strength"] is None or not 0 <= x["strength"] <= 10)
        types.update(e["type"] for e in ents)
        nrec = sum(1 for x in rels if x.get("recovered"))
        recov += nrec
        clean += bool(ents) and complete and bad == 0
        strict_clean += bool(ents) and complete and bad == 0 and nrec == 0
        trunc += r.get("finish_reason") == "length"
        u = r.get("usage") or {}
        pt += u.get("prompt_tokens") or 0
        ct += u.get("completion_tokens") or 0
        cost += u.get("cost") or 0
        lat += r.get("latency") or 0
        L = (docs.get(r["id"]) or {}).get("text_length")
        if L:
            per1k.append(len(ents) / L * 1000)
    v = os.path.basename(path)[4:-6]
    print(f"\n=== 变体 {v}  ({path}) ===")
    print(f"成功 {n}  请求失败 {err}  被截断(finish=length) {trunc}")
    print(f"严格干净率      {strict_clean / n:.0%}   (有实体 + 有 COMPLETE + 无畸形 + 无需恢复,即 GraphRAG 能原样解析)")
    print(f"宽松干净率      {clean / n:.0%}   (允许恢复单竖线分隔符)")
    print(f"畸形/已恢复记录 {bad_n} / {recov}")
    print(f"每篇实体 / 关系  {ents_n / n:.1f} / {rels_n / n:.1f}")
    print(f"每千字实体数    {sum(per1k) / max(len(per1k), 1):.2f}")
    print(f"关系端点不在实体表里  {dangling}/{rels_n}  ({dangling / max(rels_n, 1):.0%})")
    print(f"关系强度非法/缺失     {bad_strength}/{rels_n}")
    print(f"同篇内重名实体  {dup}")
    print(f"实体名含汉字    {cjk_names}/{ents_n}  ({cjk_names / max(ents_n, 1):.0%})")
    print(f"实体类型分布    {dict(types.most_common(8))}")
    print(f"平均 token      in {pt / n:.0f}  out {ct / n:.0f}   总费用 ${cost:.5f}  (每篇 ${cost / n:.5f})")
    print(f"平均延迟        {lat / n:.1f}s")


def show(doc_id, files, docs):
    d = docs.get(doc_id)
    if d:
        print(f"[{d.get('site')}] {d['title']}\n{d['url']}\n")
    for p in files:
        for r in load(p):
            if r["id"] == doc_id:
                print(f"----- 变体 {r['variant']} | provider={r.get('provider')} -----")
                if r.get("error"):
                    print("ERROR:", r["error"])
                    continue
                ents, rels, bad, complete = parse(r["content"])
                print(f"实体 {len(ents)}  关系 {len(rels)}  畸形 {bad}  COMPLETE={complete}")
                for e in ents:
                    print(f"  ({e['type']}) {e['name']}: {e['desc'][:90]}")
                for x in rels:
                    print(f"  {x['src']} -> {x['tgt']} [{x['strength']}] {x['desc'][:80]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="experiments")
    ap.add_argument("--sample", default=os.path.join("experiments", "sample_zh.jsonl"))
    ap.add_argument("--show")
    a = ap.parse_args()
    docs = {}
    if os.path.exists(a.sample):
        docs = {d["id"]: d for d in map(json.loads, open(a.sample, encoding="utf-8"))}
    files = sorted(glob.glob(os.path.join(a.dir, "out_*.jsonl")))
    if not files:
        raise SystemExit("没有找到 out_*.jsonl")
    if a.show:
        show(a.show, files, docs)
    else:
        for p in files:
            summarize(p, docs)


if __name__ == "__main__":
    main()
