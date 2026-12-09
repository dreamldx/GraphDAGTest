"""查看 parquet 数据内容。

用法:
  uv run inspect_parquet.py                      # 汇总所有文件(行数/大小)
  uv run inspect_parquet.py -f 0 -n 3            # 查看第0个文件前3条记录
  uv run inspect_parquet.py -f 0 -r 1 --text-len 4000   # 只看第0个文件的第1条记录
  uv run inspect_parquet.py -f 0 --schema        # 仅看 schema
  uv run inspect_parquet.py --stats              # 全量统计(语言/站点/文本长度)
  uv run inspect_parquet.py -p path/to/x.parquet -n 2 --text-len 800
"""
import argparse
import glob
import os
from collections import Counter

import pyarrow.compute as pc
import pyarrow.parquet as pq

DEFAULT_DIR = os.path.join("data", "year=2026", "month=04")


def trunc(v, n):
    s = str(v)
    return s if len(s) <= n else s[:n] + f"... [共{len(s)}字符]"


def summary(files):
    total = 0
    for i, f in enumerate(files):
        m = pq.ParquetFile(f).metadata
        total += m.num_rows
        print(f"[{i:2d}] {os.path.basename(f)}  行数={m.num_rows:6d}  "
              f"row_groups={m.num_row_groups}  {os.path.getsize(f)/1e6:.1f}MB")
    print(f"\n共 {len(files)} 个文件, {total} 行")


def read_slice(pf, start, n):
    """读取从第 start 行开始的 n 行(按批读取,不加载整个文件)。"""
    rows, pos = [], 0
    for batch in pf.iter_batches(batch_size=1000):
        end = pos + batch.num_rows
        if end > start:
            lo = max(start - pos, 0)
            rows += batch.slice(lo, n - len(rows)).to_pylist()
            if len(rows) >= n:
                break
        pos = end
    return rows


def show_rows(path, n, text_len, start=0):
    pf = pq.ParquetFile(path)
    total = pf.metadata.num_rows
    print(f"文件: {path}\n行数: {total}\n")
    if start >= total:
        raise SystemExit(f"--row {start} 超出范围 (0~{total - 1})")
    for i, row in enumerate(read_slice(pf, start, n), start):
        print(f"{'=' * 20} 记录 {i} {'=' * 20}")
        for k, v in row.items():
            print(f"{k:24s}: {trunc(v, text_len if k == 'text' else 200)}")
        print()


def stats(files):
    lang, site, tld = Counter(), Counter(), Counter()
    n = 0
    total_len = 0
    min_date = max_date = None
    for f in files:
        t = pq.read_table(f, columns=["language_short", "sitename", "url_tld",
                                       "text_length", "publish_date"])
        d = t.to_pydict()
        lang.update(d["language_short"])
        site.update(d["sitename"])
        tld.update(d["url_tld"])
        n += t.num_rows
        total_len += sum(x or 0 for x in d["text_length"])
        for x in d["publish_date"]:
            if x:
                min_date = x if min_date is None or x < min_date else min_date
                max_date = x if max_date is None or x > max_date else max_date
    print(f"总行数: {n}\n平均文本长度: {total_len / max(n, 1):.0f} 字符")
    print(f"publish_date 范围: {min_date} ~ {max_date}")
    for name, c in (("语言", lang), ("域名后缀", tld), ("站点", site)):
        print(f"\nTop 10 {name}:")
        for k, v in c.most_common(10):
            print(f"  {str(k):30s} {v}")


def by_site(files, top, clean):
    """按站点统计文章数、平均长度、有作者/有描述占比。clean=只统计 eng/score>=0.9/len>=500。"""
    cols = ["sitename", "url_hostname", "text_length", "author", "description",
            "language_iso639_3", "language_score"]
    agg = {}  # site -> [n, sum_len, with_author, with_desc]
    total = 0
    for f in files:
        t = pq.read_table(f, columns=cols)
        if clean:
            m = pc.and_(pc.and_(pc.equal(t["language_iso639_3"], "eng"),
                                pc.greater_equal(t["language_score"], 0.9)),
                        pc.greater_equal(t["text_length"], 500)).fill_null(False)
            t = t.filter(m)
        d = t.to_pydict()
        for site, host, ln, au, de in zip(d["sitename"], d["url_hostname"], d["text_length"],
                                          d["author"], d["description"]):
            r = agg.setdefault(site or host or "(未知)", [0, 0, 0, 0])
            r[0] += 1
            r[1] += ln or 0
            r[2] += bool(au)
            r[3] += bool(de)
            total += 1
    rows = sorted(agg.items(), key=lambda kv: -kv[1][0])
    print(f"范围: {'高质量英文(eng, score>=0.9, len>=500)' if clean else '全部'}  "
          f"文章 {total}  站点 {len(rows)}\n")
    print(f"{'站点':36s}{'文章数':>9s}{'占比':>8s}{'累计':>8s}{'均长':>8s}{'有作者':>8s}{'有描述':>8s}")
    cum = 0
    for site, (n, sl, au, de) in rows[:top]:
        cum += n
        print(f"{site[:34]:36s}{n:9d}{n/total:8.1%}{cum/total:8.1%}{sl/n:8.0f}{au/n:8.0%}{de/n:8.0%}")
    one = sum(1 for _, v in rows if v[0] == 1)
    print(f"\n只有 1 篇的站点: {one} ({one/len(rows):.0%})")


def main():
    ap = argparse.ArgumentParser(description="查看 parquet 内容")
    ap.add_argument("-d", "--dir", default=DEFAULT_DIR, help="parquet 目录")
    ap.add_argument("-p", "--path", help="直接指定单个 parquet 文件")
    ap.add_argument("-f", "--file", type=int, help="目录中文件序号")
    ap.add_argument("-r", "--row", type=int, help="起始记录序号(配合 -n,默认只看这一条)")
    ap.add_argument("-n", "--rows", type=int, default=None, help="显示记录数")
    ap.add_argument("--text-len", type=int, default=None,
                    help="text 字段截断长度(默认500;使用 -r 时默认不截断)")
    ap.add_argument("--schema", action="store_true", help="仅显示 schema")
    ap.add_argument("--stats", action="store_true", help="全量统计")
    ap.add_argument("--by-site", type=int, nargs="?", const=30, metavar="TOP",
                    help="按站点统计,显示前 TOP 个(默认30)")
    ap.add_argument("--clean", action="store_true",
                    help="配合 --by-site:只统计 eng 且 score>=0.9 且 len>=500 的文章")
    a = ap.parse_args()

    files = [a.path] if a.path else sorted(glob.glob(os.path.join(a.dir, "*.parquet")))
    if not files:
        raise SystemExit(f"未找到 parquet 文件: {a.dir}")

    if a.by_site:
        by_site(files, a.by_site, a.clean)
    elif a.stats:
        stats(files)
    elif a.schema:
        print(pq.ParquetFile(files[a.file or 0]).schema_arrow)
    elif a.path or a.file is not None:
        n = a.rows if a.rows is not None else (1 if a.row is not None else 3)
        text_len = a.text_len if a.text_len is not None else (10**9 if a.row is not None else 500)
        show_rows(files[a.file or 0], n, text_len, a.row or 0)
    else:
        summary(files)


if __name__ == "__main__":
    main()
