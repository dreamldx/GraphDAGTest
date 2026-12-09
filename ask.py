"""基于抽取出的知识图谱回答问题(检索 + LLM)。

流程: 1) LLM 把问题解析成: 实体(含繁体写法/别名) + 原文关键词(每个概念带繁简变体)
      2) 图谱检索: 在实体表里匹配,收集相关关系,多实体时额外找直接关系和共同邻居   [S#]
      3) 原文检索: 在全部正文里按关键词找文章,给出命中统计和上下文摘录              [T#]
      4) 两类证据合并,让 LLM 仅依据资料作答并标注来源(原文与抽取结果冲突时以原文为准)

用法: uv run ask.py "鄭麗文和習近平什麼關係"
      uv run ask.py "支援团队是什么" --mode text   # 只用原文检索(适合通用词、没被抽成实体的内容)
      uv run ask.py "美国和伊朗是什么关系" --show-context
      uv run ask.py "..." --dry-run                # 只检索、不调用回答模型
"""
import argparse
import json
import os
import re
from collections import Counter, defaultdict

import pyarrow.parquet as pq

import llm
import textsearch

GRAPH = "graph"


def load_graph(gdir):
    docs = {r["id"]: r for r in pq.read_table(os.path.join(gdir, "docs.parquet")).to_pylist()}
    ents = pq.read_table(os.path.join(gdir, "entities.parquet")).to_pydict()
    rels = pq.read_table(os.path.join(gdir, "relationships.parquet")).to_pydict()
    ent = defaultdict(lambda: {"docs": set(), "types": Counter(), "descs": []})
    for d, n, t, ds in zip(ents["doc_id"], ents["name"], ents["type"], ents["desc"]):
        e = ent[n]
        e["docs"].add(d)
        e["types"][t] += 1
        if len(e["descs"]) < 6:
            e["descs"].append((d, ds))
    adj = defaultdict(list)  # name -> [(other, doc, desc, strength)]
    for d, s, t, ds, st in zip(rels["doc_id"], rels["src"], rels["tgt"], rels["desc"], rels["strength"]):
        adj[s].append((t, d, ds, st, "out"))
        adj[t].append((s, d, ds, st, "in"))
    return docs, ent, adj


EXTRACT_SYS = (
    "你是检索助手。把用户问题转成两类检索条件。\n"
    "1) entities: 需要在新闻知识图谱里查询的实体(人物、组织、地点、事件、产品等)。图谱实体名主要是繁體中文(台灣、港澳媒體用字),"
    "如『川普』『特朗普』是同一人的不同译法。每个实体给出最常见的繁體写法 name,以及别名/其他写法 aliases(简称、全称、另一种译名)。"
    "没有明确实体就给空数组。\n"
    "2) keywords: 用于在新闻原文里做字面检索的关键概念。每个概念是一组写法(繁體、简体、常见别名),"
    "如 [[\"支援團隊\",\"支援团队\"]]。只放最能区分问题主题的 1~3 个概念,不要放“是什么/怎么回事/有关系吗”之类的功能词;"
    "每个写法至少 2 个字。每个概念必须同时给出**最短的核心名称**(去掉“台风/公司/事件/案”等后缀,如『辛樂克颱風』要同时给『辛樂克』),"
    "因为原文常只写核心名称。\n"
    "只输出 JSON,格式: {\"entities\": [{\"name\": \"...\", \"aliases\": [\"...\"]}], \"keywords\": [[\"...\", \"...\"]]}。不要输出其他文字。")


def extract_query(question, model, log):
    """返回 (实体列表, 关键词概念组, 原始输出)。"""
    out, usage, prov = llm.chat(
        [{"role": "system", "content": EXTRACT_SYS}, {"role": "user", "content": question}],
        model=model, max_tokens=500)
    log(usage, prov, "问题解析")
    m = re.search(r"\{.*\}", out, re.S)
    try:
        j = json.loads(m.group(0))
    except Exception:
        return [], [], out
    ents = [(x["name"], list(x.get("aliases") or [])) for x in (j.get("entities") or []) if x.get("name")]
    kws = [[v for v in g if isinstance(v, str)] for g in (j.get("keywords") or []) if isinstance(g, list)]
    return ents, kws, out


def match_entities(names, ent, per_name=3, min_docs=3):
    """给定一组候选写法,返回匹配到的图谱实体: 精确匹配优先;一个都没有时按包含关系补充高频实体。"""
    hit = {c: len(ent[c]["docs"]) for c in names if c in ent}
    if not hit:
        cands = [(n, len(e["docs"])) for n, e in ent.items()
                 if len(e["docs"]) >= min_docs
                 and any(len(x) >= 2 and (x in n or n in x) for x in names)]
        for n, k in sorted(cands, key=lambda z: -z[1])[:per_name]:
            hit[n] = k
    return hit


def build_context(groups, ent, adj, docs, max_rel=25):
    """groups: [(显示名, {图谱实体名: 文章数})]。返回 (上下文文本, 来源列表)。"""
    src_ids, src_no = [], {}

    def cite(doc):
        if doc not in src_no:
            src_no[doc] = len(src_ids) + 1
            src_ids.append(doc)
        return f"[S{src_no[doc]}]"

    def agg_pairs(center, only=None):
        """聚合 center 的邻接关系,按(邻居)聚合。"""
        by = defaultdict(list)
        for other, d, ds, st, _ in adj.get(center, []):
            if only is None or other in only:
                by[other].append((d, ds, st or 0))
        return by

    lines = []
    all_names = {n for _, g in groups for n in g}
    # 1) 实体描述
    for label, g in groups:
        for n in sorted(g, key=lambda x: -g[x])[:4]:
            e = ent[n]
            t = e["types"].most_common(1)[0][0]
            ds = sorted({x[1] for x in e["descs"]}, key=len, reverse=True)[:2]
            lines.append(f"[實體] {n} ({t}, 出現於 {len(e['docs'])} 篇): " + " / ".join(x[:160] for x in ds))
    # 2) 不同查询实体之间的直接关系
    if len(groups) >= 2:
        direct = []
        for i, (_, gi) in enumerate(groups):
            for j, (_, gj) in enumerate(groups):
                if i >= j:
                    continue
                for a in gi:
                    for other, items in agg_pairs(a, set(gj)).items():
                        direct.append((a, other, items))
        direct.sort(key=lambda z: (-len(z[2]), -max(x[2] for x in z[2])))
        lines.append("\n## 查询实体之间的直接关系" + ("(無)" if not direct else ""))
        for a, b, items in direct[:15]:
            n_items = len(items)
            items = sorted(items, key=lambda x: -x[2])[:2]
            lines.append(f"- {a} — {b} (共 {n_items} 條抽取記錄; 強度≤{max(x[2] for x in items):.0f}): "
                         + " | ".join(f"{x[1][:150]} {cite(x[0])}" for x in items))
        # 共同邻居
        nb = []
        for i, (_, gi) in enumerate(groups):
            for j, (_, gj) in enumerate(groups):
                if i >= j:
                    continue
                ni, nj = defaultdict(list), defaultdict(list)
                for a in gi:
                    for o, items in agg_pairs(a).items():
                        ni[o] += items
                for b in gj:
                    for o, items in agg_pairs(b).items():
                        nj[o] += items
                for o in set(ni) & set(nj):
                    if o in all_names:
                        continue
                    nb.append((o, ni[o], nj[o]))
        nb.sort(key=lambda z: -(min(len(z[1]), len(z[2])) * 10 + len(z[1]) + len(z[2])))
        lines.append("\n## 共同鄰居(間接連結,僅表示兩者各自與同一對象有關,不等於彼此有關)" + ("(無)" if not nb else ""))
        for o, a_items, b_items in nb[:10]:
            x = max(a_items, key=lambda z: z[2]); y = max(b_items, key=lambda z: z[2])
            lines.append(f"- {o}: 與前者 — {x[1][:110]} {cite(x[0])}; 與後者 — {y[1][:110]} {cite(y[0])}")
    # 3) 各实体最相关的关系
    for label, g in groups:
        pool = defaultdict(list)
        for n in g:
            for other, items in agg_pairs(n).items():
                if other in all_names and len(groups) >= 2 and other not in g:
                    continue  # 已在直接关系里列出
                pool[(n, other)] += items
        ranked = sorted(pool.items(), key=lambda kv: (-len(kv[1]), -max(x[2] for x in kv[1])))[:max_rel]
        lines.append(f"\n## 「{label}」相關關係(依出現篇數排序)")
        for (n, other), items in ranked:
            n_items = len(items)
            items = sorted(items, key=lambda x: -x[2])[:2]
            lines.append(f"- {n} — {other} (共 {n_items} 條抽取記錄): "
                         + " | ".join(f"{x[1][:140]} {cite(x[0])}" for x in items))
    srcs = []
    for i, d in enumerate(src_ids, 1):
        m = docs.get(d, {})
        srcs.append(f"[S{i}] {m.get('title', '')[:50]} | {m.get('site', '')} | {m.get('publish_date', '')} | {m.get('url', '')}")
    return "\n".join(lines), srcs


ANSWER_SYS = (
    "你是新闻问答助手。资料来自 2026 年 4 月 1–10 日的中文新闻,有两类证据:\n"
    "- [S#]: 用 LLM 从新闻中抽取出的实体关系(描述多为英文),是单篇新闻的抽取结果,可能有误或遗漏;\n"
    "- [T#]: 新闻**原文摘录**(按关键词检索得到),比抽取的关系更可靠,开头附有命中篇数、日期和媒体分布。\n"
    "要求:\n"
    "1. 只依据给出的资料作答。必须使用简体中文回答(即使资料是繁体或英文),关键结论后标注来源编号,如 [S3] 或 [T2]。\n"
    "2. 两类证据冲突时以原文摘录 [T#] 为准;只有关系没有摘录时,说明证据仅来自抽取结果。\n"
    "3. 区分“直接证据”和“间接连结”:共同邻居只说明两者各自与同一对象有关,不能当作两者有关系的证据。\n"
    "4. 资料中没有证据时,明确说“资料中没有找到”,不要用背景知识编造;若用到常识,必须标明“(常识,非资料所得)”。\n"
    "5. 若词语在不同文章里含义不同(如“支援团队”),要分别说明每种含义和各自的来源,不要只讲一种;"
    "利用命中篇数说明各含义的普遍程度。\n"
    "6. 证据只来自 1–2 篇文章时,要明确说明样本很小、可能不具代表性;命中篇数多于摘录数时,说明摘录只是其中一部分。\n"
    "7. 若证据来自某人的自述或表态(而不是报道方陈述的事实),要写明是谁说的。\n"
    "8. 若原文检索提示“全部概念同时出现的文章过少、已放宽条件”,说明问题里被去掉的那部分(如年份、人名)在资料中没有得到证实:"
    "回答的**第一句话**必须指出这一点并纠正问题中不成立的前提(例如“资料中没有 2025 年的提名,相关报道都是 2026 年的……”),"
    "不要默默把问题改写成别的问题再回答。\n"
    "9. 简洁,先给结论,再列依据。")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--model", default=llm.DEFAULT_MODEL)
    ap.add_argument("--graph-dir", default=GRAPH)
    ap.add_argument("--mode", choices=["hybrid", "graph", "text"], default="hybrid",
                    help="hybrid=图谱关系+原文检索(默认); graph=只用图谱; text=只用原文关键词检索")
    ap.add_argument("--snippets", type=int, default=24, help="原文摘录条数上限")
    ap.add_argument("--show-context", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--max-rel", type=int, default=25)
    a = ap.parse_args()

    total = {"cost": 0.0}

    def log(usage, prov, what):
        c = usage.get("cost") or 0
        total["cost"] += c
        print(f"  ({what}: {a.model} @ {prov}, in={usage.get('prompt_tokens')} out={usage.get('completion_tokens')} ${c:.5f})")

    docs, ent, adj = load_graph(a.graph_dir)
    cands, kws, raw = extract_query(a.question, a.model, log)
    if not cands and not kws:
        raise SystemExit(f"没能从问题里解析出实体或关键词。模型输出: {raw[:200]}")

    # 1) 图谱检索
    ctx, srcs = "", []
    if a.mode in ("hybrid", "graph"):
        groups = []
        for name, aliases in cands:
            hit = match_entities([name] + aliases, ent)
            if hit:
                groups.append((name, hit))
            print(f"实体「{name}」别名 {aliases} -> 图谱匹配: {hit or '無'}")
        if groups:
            ctx, srcs = build_context(groups, ent, adj, docs, a.max_rel)
    # 2) 原文关键词检索(没给关键词时,退回用实体名及别名)
    tctx, tsrcs = "", []
    if a.mode in ("hybrid", "text"):
        # 概念 = 图谱实体(含别名) + LLM 给的关键词;检索会自动丢掉最常见的概念来放宽
        groups_kw = [[n] + al for n, al in cands] + kws
        res = textsearch.search(groups_kw, textsearch.load_texts(a.graph_dir), docs, max_snips=a.snippets)
        if res:
            print("原文检索 " + textsearch.describe(res))
            tctx, tsrcs = textsearch.format_context(res, docs)
    if not ctx and not tctx:
        raise SystemExit("图谱和原文里都没有找到相关内容。")

    parts = []
    if ctx:
        parts.append("【圖譜抽取的關係 [S#]】\n" + ctx)
    if tctx:
        parts.append("【原文檢索 [T#]】\n" + tctx)
    context = "\n\n".join(parts)
    all_srcs = srcs + tsrcs
    if a.show_context or a.dry_run:
        print("\n===== 检索上下文 =====\n" + context + "\n\n===== 来源 =====\n" + "\n".join(all_srcs))
    if a.dry_run:
        return
    out, usage, prov = llm.chat(
        [{"role": "system", "content": ANSWER_SYS},
         {"role": "user", "content": f"問題: {a.question}\n\n資料:\n{context}\n\n來源:\n" + "\n".join(all_srcs)
                                     + "\n\n请用简体中文作答(资料是繁体也要转成简体),并遵守系统提示中的全部要求。"}],
        model=a.model, max_tokens=1500)
    log(usage, prov, "回答")
    print("\n===== 回答 =====\n" + out)
    print("\n===== 来源 =====\n" + "\n".join(all_srcs))
    print(f"\n本次查询总费用 ${total['cost']:.5f}")


if __name__ == "__main__":
    main()
