"""从高质量中文文章中按媒体分层抽样,写成 jsonl。

用法: uv run make_sample.py -n 50 --seed 42 -o experiments/sample_zh.jsonl
"""
import argparse
import glob
import json
import os
import random
from collections import Counter, defaultdict

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ZH = ["zho", "cmn", "yue", "wuu", "hak", "nan", "gan", "lzh"]
EXCLUDE = {"nike.com.cn", "wam.ae"}  # 商品页 / 低质量
SLD = {"com", "net", "org", "gov", "edu", "co"}


def family(host):
    """把子域名合并到媒体主域名,如 ent.ltn.com.tw -> ltn.com.tw。"""
    p = (host or "").lower().split(".")
    if len(p) >= 3 and p[-2] in SLD:
        return ".".join(p[-3:])
    return ".".join(p[-2:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-d", "--dir", default=os.path.join("data", "year=2026", "month=04"))
    ap.add_argument("-n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-len", type=int, default=500)
    ap.add_argument("--max-len", type=int, default=6000, help="排除过长文章(控制成本)")
    ap.add_argument("--min-site-docs", type=int, default=100, help="站点最少文章数")
    ap.add_argument("-o", "--out", default=os.path.join("experiments", "sample_zh.jsonl"))
    ap.add_argument("--all", action="store_true",
                    help="全量:不限站点文章数、不限单站上限、max-len 放宽到 12000,按站点聚合输出")
    a = ap.parse_args()
    if a.all:
        a.min_site_docs, a.max_len, a.n = 0, 12000, 10**9

    cols = ["text_xxhash64", "url", "url_hostname", "title", "author", "publish_date",
            "text", "text_length", "language_iso639_3", "language_score"]
    pool = defaultdict(list)
    seen, dup = set(), 0  # 正文哈希去重
    for f in sorted(glob.glob(os.path.join(a.dir, "*.parquet"))):
        t = pq.read_table(f, columns=cols)
        m = pc.and_(
            pc.and_(pc.is_in(t["language_iso639_3"], value_set=pa.array(ZH)),
                    pc.greater_equal(t["language_score"], 0.9)),
            pc.and_(pc.greater_equal(t["text_length"], a.min_len),
                    pc.less_equal(t["text_length"], a.max_len))).fill_null(False)
        for r in t.filter(m).to_pylist():
            fam = family(r["url_hostname"])
            if fam in EXCLUDE:
                continue
            if r["text_xxhash64"] in seen:
                dup += 1
                continue
            seen.add(r["text_xxhash64"])
            pool[fam].append(r)
    total = sum(len(v) for v in pool.values())
    print(f"候选: {total} 篇, {len(pool)} 个媒体(已按正文哈希去掉 {dup} 篇重复)")

    # 只保留文章数足够多的站点(基本是新闻媒体),长尾的企业/产品页不要
    kept = {k: v for k, v in pool.items() if len(v) >= a.min_site_docs}
    print(f"保留文章数 >= {a.min_site_docs} 的媒体: {len(kept)} 个, "
          f"{sum(len(v) for v in kept.values())} 篇")
    flat = [(fam, r) for fam, v in kept.items() for r in v]
    rnd = random.Random(a.seed)
    rnd.shuffle(flat)  # 按文章数加权的随机抽样
    cap = 10**9 if a.all else max(3, a.n // 5)  # 单媒体上限,避免被头部媒体占满
    picked, per = [], Counter()
    for fam, r in flat:
        if len(picked) >= a.n:
            break
        if per[fam] < cap:
            picked.append((fam, r))
            per[fam] += 1
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        for fam, r in picked:
            fh.write(json.dumps({
                "id": str(r["text_xxhash64"]), "site": fam, "url": r["url"],
                "title": r["title"], "author": r["author"], "publish_date": r["publish_date"],
                "text": r["text"], "text_length": r["text_length"]}, ensure_ascii=False) + "\n")
    print(f"已写入 {len(picked)} 篇 -> {a.out}")
    for fam, c in per.most_common():
        print(f"  {fam:24s}{c}")
    print(f"总字符数 {sum(r['text_length'] for _, r in picked)}")


if __name__ == "__main__":
    main()
