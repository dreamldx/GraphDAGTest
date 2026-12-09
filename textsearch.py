"""原文关键词检索: 在全部文章正文里找关键词,返回命中统计和上下文摘录(KWIC)。

关键词以"概念组"传入,每组是同一概念的不同写法(繁/简/别名),如 [["鄭麗文","郑丽文"],["習近平","习近平"]]。
检索策略(逐步放宽):
  1) 先要求"每个概念组都出现";
  2) 命中少于 MIN_POOL 篇时,丢掉**最常见(最没有区分度)**的概念组再试,直到命中足够或只剩一个概念;
  3) 把放宽过程(每个被丢掉的概念单独出现多少篇、全部概念同时出现多少篇)交给回答模型,
     这样"某个条件在资料里并不同时成立"这种信息不会被悄悄丢掉。
摘录时,多个概念同时出现的文章优先取它们靠得最近的那一段;并按媒体限制摘录数量,避免被单一媒体占满。
"""
import json
import os
import re
from collections import Counter

import pyarrow as pa
import pyarrow.parquet as pq

MIN_POOL = 5


def load_texts(gdir="graph", sample=os.path.join("experiments", "full_zh.jsonl")):
    """正文缓存在 graph/texts.parquet;不存在时从抽样 jsonl 生成。"""
    p = os.path.join(gdir, "texts.parquet")
    if not os.path.exists(p):
        ids, txt = [], []
        for line in open(sample, encoding="utf-8"):
            d = json.loads(line)
            ids.append(d["id"])
            txt.append(d["text"])
        pq.write_table(pa.table({"id": ids, "text": txt}), p, compression="zstd")
    t = pq.read_table(p).to_pydict()
    return dict(zip(t["id"], t["text"]))


def clean_groups(groups):
    """去掉过短/重复的写法;合并写法完全重叠的概念组。"""
    out = []
    for g in groups:
        vs = []
        for v in g:
            v = (v or "").strip()
            if len(v) >= 2 and v not in vs:
                vs.append(v)
        if vs and not any(set(vs) & set(o) for o in out):
            out.append(vs)
    return out


def _snippet(text, pats, win):
    t = re.sub(r"\s+", " ", text)
    pos = [[m.start() for m in p.finditer(t)][:40] for p in pats]
    present = [(i, p) for i, p in enumerate(pos) if p]
    if not present:
        return ""
    start = end = None
    if len(present) >= 2:  # 取两个概念靠得最近的一对
        best = None
        for a in present[0][1]:
            for b in present[1][1]:
                d = abs(a - b)
                if best is None or d < best[0]:
                    best = (d, min(a, b), max(a, b))
        if best[0] <= 260:
            start, end = max(0, best[1] - 50), min(len(t), best[2] + 70)
    if start is None:  # 否则围绕出现次数最少(最有区分度)的概念的第一次出现
        i, p = min(present, key=lambda z: len(z[1]))
        start, end = max(0, p[0] - win), min(len(t), p[0] + win + 20)
    s = t[start:end]
    return ("…" if start > 0 else "") + s + ("…" if end < len(t) else "")


def search(groups, texts, docs, max_snips=24, win=90, min_pool=MIN_POOL):
    groups = clean_groups(groups)
    if not groups:
        return None
    pats = [re.compile("|".join(re.escape(v) for v in g)) for g in groups]
    hits = {}  # doc_id -> [各概念组命中次数]
    for did, t in texts.items():
        h = [len(p.findall(t)) if any(v in t for v in g) else 0 for g, p in zip(groups, pats)]
        if any(h):
            hits[did] = h
    group_docs = [sum(1 for h in hits.values() if h[i]) for i in range(len(groups))]
    active = list(range(len(groups)))
    full_pool = sum(1 for h in hits.values() if all(h))  # 全部概念同时出现的篇数
    dropped = []
    while True:
        pool = [d for d, h in hits.items() if all(h[i] for i in active)]
        if len(pool) >= min_pool or len(active) == 1:
            break
        worst = max(active, key=lambda i: group_docs[i])  # 最常见 = 最没有区分度
        active.remove(worst)
        dropped.append(worst)
    res = {"groups": groups, "active": active, "dropped": dropped, "group_docs": group_docs,
           "full_pool": full_pool, "n_pool": len(pool), "dates": {}, "sites": [], "items": []}
    if not pool:
        return res
    pool.sort(key=lambda d: -sum(hits[d][i] for i in active))
    res["dates"] = dict(sorted(Counter(docs.get(d, {}).get("publish_date") for d in pool).items(),
                               key=lambda kv: kv[0] or ""))
    res["sites"] = Counter(docs.get(d, {}).get("site") for d in pool).most_common(6)
    apats = [pats[i] for i in active]
    cap = max(2, max_snips // 3)
    per = Counter()
    # 摘录顺序: 相关度排序与"日期最新优先"交替,保证既有最相关的、也有最新进展(如事件的最新数字)
    newest = sorted(pool, key=lambda d: docs.get(d, {}).get("publish_date") or "", reverse=True)
    order, seen = [], set()
    for a_, b_ in zip(pool, newest):
        for d in (a_, b_):
            if d not in seen:
                seen.add(d)
                order.append(d)
    for did in order:
        s = docs.get(did, {}).get("site")
        if per[s] >= cap:
            continue
        sn = _snippet(texts[did], apats, win)
        if sn:
            per[s] += 1
            res["items"].append((did, sn, sum(hits[did])))
        if len(res["items"]) >= max_snips:
            break
    return res


def describe(res):
    """一行摘要,用于终端显示。"""
    names = ["/".join(g) for g in res["groups"]]
    s = f"概念={names} 单独篇数={res['group_docs']} 全部同时出现={res['full_pool']}篇"
    if res["dropped"]:
        s += f";放宽:去掉{[names[i] for i in res['dropped']]}"
    return s + f" -> 命中 {res['n_pool']} 篇, 摘录 {len(res['items'])} 条"


def format_context(res, docs):
    """返回 (上下文文本, 来源列表),摘录编号为 [T#]。"""
    if not res or not res["items"]:
        return "", []
    names = ["/".join(g) for g in res["groups"]]
    lines = ["## 原文關鍵詞檢索",
             "檢索概念(每個概念含繁/簡/別名寫法)及其各自單獨出現的文章數: "
             + "; ".join(f"「{n}」={c}篇" for n, c in zip(names, res["group_docs"]))]
    if res["dropped"]:
        kept = "、".join(f"「{names[i]}」" for i in res["active"])
        drop = "、".join(f"「{names[i]}」" for i in res["dropped"])
        lines.append(f"**全部概念同時出現的文章只有 {res['full_pool']} 篇**(過少)。為取得內容,放寬條件:"
                     f"去掉較常見的 {drop},改為只要求同時出現 {kept},命中 {res['n_pool']} 篇。"
                     f"注意:去掉的條件在這些文章中**不一定成立**,不能當作已被證實。")
    else:
        lines.append(f"同時含全部概念的文章共 {res['n_pool']} 篇。")
    lines += ["發佈日期分佈: " + ", ".join(f"{(k or '?')[5:]}:{v}" for k, v in res["dates"].items()),
              "媒體分佈(前6): " + ", ".join(f"{k}:{v}" for k, v in res["sites"]),
              f"以下是其中 {len(res['items'])} 篇的原文摘錄(已按媒體分散取樣,並非全部):"]
    srcs = []
    for i, (did, sn, _) in enumerate(res["items"], 1):
        lines.append(f"[T{i}] {sn}")
        m = docs.get(did, {})
        srcs.append(f"[T{i}] {m.get('title', '')[:50]} | {m.get('site', '')} | {m.get('publish_date', '')} | {m.get('url', '')}")
    return "\n".join(lines), srcs
