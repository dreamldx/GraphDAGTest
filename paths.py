"""在知识图谱里找"恰好 3 跳"的间接关系,并生成证据上下文供不同 LLM 作答。

  uv run paths.py find                       # 找候选(A 与 B 最短路径恰为 3 跳)
  uv run paths.py ctx  A B --out ctx.txt     # 生成 A→B 的 3 跳路径证据上下文
  uv run paths.py ask  A B [--model M]       # 用 LLM 基于该上下文回答

过滤规则: 边需出现在 >=2 篇不同文章;枢纽实体(邻居数>300)和地点类实体不能作为路径中间节点,
否则几乎任意两个实体都能经"台灣/美國"连上,没有意义。
"""
import argparse
import os
import sys
from collections import Counter, defaultdict

import pyarrow.parquet as pq

import llm

MIN_DOCS = 2
HUB_DEG = 300


def load(gdir="graph"):
    docs = {r["id"]: r for r in pq.read_table(os.path.join(gdir, "docs.parquet")).to_pylist()}
    en = pq.read_table(os.path.join(gdir, "entities.parquet")).to_pydict()
    ndocs, types = defaultdict(set), defaultdict(Counter)
    for d, n, t in zip(en["doc_id"], en["name"], en["type"]):
        ndocs[n].add(d)
        types[n][t] += 1
    rl = pq.read_table(os.path.join(gdir, "relationships.parquet")).to_pydict()
    edges = defaultdict(list)
    for d, s, t, ds, st in zip(rl["doc_id"], rl["src"], rl["tgt"], rl["desc"], rl["strength"]):
        edges[(s, t) if s < t else (t, s)].append((d, ds, st or 0, s, t))
    adj = defaultdict(dict)
    for (a, b), L in edges.items():
        k = len({x[0] for x in L})
        if k >= MIN_DOCS:
            adj[a][b] = k
            adj[b][a] = k
    typ = {n: c.most_common(1)[0][0] for n, c in types.items()}
    hubs = {n for n, nb in adj.items() if len(nb) > HUB_DEG}
    return docs, ndocs, typ, edges, adj, hubs


def usable(n, typ, hubs):
    return n not in hubs and typ.get(n) != "location"


def paths3(A, adj, typ, hubs):
    """返回 {B: [(x, y)]}: 最短路径恰为 3 的 B(在过滤后的图里)。"""
    ok = lambda n: usable(n, typ, hubs)
    n1 = {x for x in adj.get(A, {}) if ok(x)}
    n2 = {}
    for x in n1:
        for y in adj[x]:
            if y != A and y not in n1 and ok(y):
                n2.setdefault(y, []).append(x)
    seen = {A} | n1 | set(n2)
    out = defaultdict(list)
    for y, xs in n2.items():
        for b in adj[y]:
            if b not in seen and ok(b):
                for x in xs:
                    out[b].append((x, y))
    return out


def edge_ev(edges, a, b, k=2):
    key = (a, b) if a < b else (b, a)
    L = sorted(edges[key], key=lambda x: -x[2])
    seen, res = set(), []
    for x in L:
        if x[0] not in seen:
            seen.add(x[0])
            res.append(x)
        if len(res) >= k:
            break
    return res


def cmd_find(a):
    docs, ndocs, typ, edges, adj, hubs = load(a.graph_dir)
    print(f"枢纽实体 {len(hubs)} 个(邻居>{HUB_DEG}),如: {sorted(hubs, key=lambda n: -len(adj[n]))[:8]}")
    people = [n for n in adj if typ.get(n) in a.a_type.split(",") and a.min_a <= len(ndocs[n]) <= a.max_a and usable(n, typ, hubs)]
    people.sort(key=lambda n: -len(ndocs[n]))
    cands = []
    for A in people[:a.scan]:
        for B, pl in paths3(A, adj, typ, hubs).items():
            if typ.get(B) not in a.b_type.split(",") or len(ndocs[B]) < a.min_b:
                continue
            ws = [min(adj[A][x], adj[x][y], adj[y][B]) for x, y in pl]
            if a.min_w <= max(ws) <= a.max_w and 1 <= len(pl) <= a.max_paths:
                best = max(zip(ws, pl), key=lambda z: z[0])
                cands.append((best[0], len(pl), A, B, best[1]))
    cands.sort(key=lambda z: (-z[0], z[1]))
    print(f"{'A':10s}{'B':14s}{'B类型':14s}{'路径数':>5s}{'最弱边篇数':>7s}  最强路径")
    shown = 0
    seen_pairs = set()
    for w, n, A, B, (x, y) in cands:
        if (B, A) in seen_pairs:
            continue
        seen_pairs.add((A, B))
        print(f"{A:10s}{B:14s}{typ[B]:14s}{n:5d}{w:7d}  {A} — {x} — {y} — {B}")
        shown += 1
        if shown >= a.top:
            break


def build_ctx(A, B, a):
    docs, ndocs, typ, edges, adj, hubs = load(a.graph_dir)
    pl = paths3(A, adj, typ, hubs).get(B, [])
    if not pl:
        raise SystemExit(f"在过滤后的图里,{A} 与 {B} 之间没有恰为 3 跳的路径")
    ranked = sorted(pl, key=lambda p: (-min(adj[A][p[0]], adj[p[0]][p[1]], adj[p[1]][B]),
                                        -(adj[A][p[0]] + adj[p[0]][p[1]] + adj[p[1]][B])))[:a.paths]
    src, cites = [], {}

    def cite(d):
        if d not in cites:
            src.append(d)
            cites[d] = len(src)
        return f"[S{cites[d]}]"

    lines = [f"## 實體\n- {A} ({typ.get(A)}, 出現於 {len(ndocs[A])} 篇)\n- {B} ({typ.get(B)}, 出現於 {len(ndocs[B])} 篇)",
             f"\n## 說明\n在知識圖譜中 {A} 與 {B} 之間**沒有直接關係,也沒有兩跳路徑**;最短連結為三跳,共 {len(pl)} 條,以下列出最強的 {len(ranked)} 條。"
             "每一跳為一條實體關係(至少在 2 篇不同文章中出現過)。"]
    for i, (x, y) in enumerate(ranked, 1):
        chain = [A, x, y, B]
        lines.append(f"\n### 路徑 {i}: {A} — {x} — {y} — {B}")
        for u, v in zip(chain, chain[1:]):
            ev = edge_ev(edges, u, v)
            lines.append(f"- {u} — {v} (共 {adj[u][v]} 篇文章): " +
                         " | ".join(f"{e[1][:170]} {cite(e[0])}" for e in ev))
    srcs = [f"[S{i}] {docs[d]['title'][:50]} | {docs[d]['site']} | {docs[d]['publish_date']} | {docs[d]['url']}"
            for i, d in enumerate(src, 1)]
    return "\n".join(lines), srcs, (len(pl))


PATH_SYS = (
    "你是新闻知识图谱问答助手。下面的“上下文”是从 2026 年 4 月的中文新闻中用 LLM 抽取出的实体关系链(描述多为英文),每条带来源编号 [S#]。\n"
    "两个目标实体之间没有直接报道,只能通过 3 跳的中间实体连结。\n"
    "要求:\n"
    "1. 只依据上下文作答,必须用简体中文,关键结论后标注来源编号。\n"
    "2. 先用一句话概括两者之间的连结方式,再逐跳说明依据。\n"
    "3. 明确指出最弱的一环,并说明:三跳间接连结只表示两者通过其他对象相关联,不等于它们彼此有直接关系或相互影响。\n"
    "4. 上下文没有的信息不要补充;若用常识,必须标明“(常识,非资料所得)”。\n"
    "5. 简洁。")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["find", "ctx", "ask"])
    ap.add_argument("A", nargs="?")
    ap.add_argument("B", nargs="?")
    ap.add_argument("--graph-dir", default="graph")
    ap.add_argument("--paths", type=int, default=4)
    ap.add_argument("--out")
    ap.add_argument("--model", default=llm.DEFAULT_MODEL)
    ap.add_argument("--min-a", type=int, default=40)
    ap.add_argument("--max-a", type=int, default=400)
    ap.add_argument("--min-b", type=int, default=20)
    ap.add_argument("--min-w", type=int, default=3)
    ap.add_argument("--max-paths", type=int, default=12)
    ap.add_argument("--max-w", type=int, default=10**9, help="最强路径的最弱边不超过此篇数(找弱证据)")
    ap.add_argument("--a-type", default="person")
    ap.add_argument("--b-type", default="person,organization,event")
    ap.add_argument("--scan", type=int, default=150)
    ap.add_argument("--top", type=int, default=25)
    a = ap.parse_args()
    if a.cmd == "find":
        return cmd_find(a)
    ctx, srcs, n = build_ctx(a.A, a.B, a)
    full = ctx + "\n\n## 來源\n" + "\n".join(srcs)
    if a.cmd == "ctx":
        if a.out:
            open(a.out, "w", encoding="utf-8").write(full)
            print(f"已写入 {a.out} ({len(full)} 字符, 共 {n} 条三跳路径)")
        else:
            print(full)
        return
    q = f"問題: {a.A} 與 {a.B} 之間有什麼關係?\n\n上下文:\n{full}"
    out, usage, prov = llm.chat([{"role": "system", "content": PATH_SYS}, {"role": "user", "content": q}],
                                model=a.model, max_tokens=1500)
    print(out)
    print(f"\n({a.model} @ {prov}, in={usage.get('prompt_tokens')} out={usage.get('completion_tokens')} ${usage.get('cost') or 0:.5f})")


if __name__ == "__main__":
    main()
