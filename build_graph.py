"""把全量抽取的原始响应整理成表(parquet),供 ask.py 查询。

输出 graph/ 目录:
  docs.parquet           文章元数据(id, site, title, url, publish_date)
  entities.parquet       每篇文章中的实体(doc_id, name, type, desc)
  relationships.parquet  每篇文章中的关系(doc_id, src, tgt, desc, strength)
清洗: 类型去掉尖括号并转小写;丢掉端点不在该文实体表里的关系和自环。

用法: uv run build_graph.py
"""
import argparse
import json
import os

import pyarrow as pa
import pyarrow.parquet as pq

from analyze_extraction import parse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", default=os.path.join("experiments", "full_zh.jsonl"))
    ap.add_argument("--out", default=os.path.join("experiments", "full", "out_B.jsonl"))
    ap.add_argument("--graph-dir", default="graph")
    a = ap.parse_args()
    os.makedirs(a.graph_dir, exist_ok=True)

    docs = {}
    for l in open(a.sample, encoding="utf-8"):
        d = json.loads(l)
        docs[d["id"]] = {k: d.get(k) for k in ("id", "site", "title", "url", "publish_date")}

    E, R = [], []
    n_dangling = n_self = 0
    for l in open(a.out, encoding="utf-8"):
        r = json.loads(l)
        if not r.get("content") or r.get("error"):
            continue
        ents, rels, _, _ = parse(r["content"])
        names = {x["name"] for x in ents}
        for x in ents:
            E.append((r["id"], x["name"], x["type"].strip("<> ").lower(), x["desc"]))
        for x in rels:
            if x["src"] not in names or x["tgt"] not in names:
                n_dangling += 1
                continue
            if x["src"] == x["tgt"]:
                n_self += 1
                continue
            R.append((r["id"], x["src"], x["tgt"], x["desc"], x["strength"]))

    def write(name, cols, rows):
        t = pa.table({c: [row[i] for row in rows] for i, c in enumerate(cols)})
        pq.write_table(t, os.path.join(a.graph_dir, name), compression="zstd")

    write("docs.parquet", ["id", "site", "title", "url", "publish_date"],
          [tuple(d[k] for k in ("id", "site", "title", "url", "publish_date")) for d in docs.values()])
    write("entities.parquet", ["doc_id", "name", "type", "desc"], E)
    write("relationships.parquet", ["doc_id", "src", "tgt", "desc", "strength"], R)
    print(f"文章 {len(docs)}  实体行 {len(E)}  关系行 {len(R)}  "
          f"(丢弃悬空关系 {n_dangling}, 自环 {n_self}) -> {a.graph_dir}/")


if __name__ == "__main__":
    main()
