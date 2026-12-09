"""用 OpenRouter 上的 LLM 对样本做实体/关系抽取,原始响应逐条落盘(支持断点续跑)。

密钥: 环境变量 OPENROUTER_API_KEY,或项目根目录 .env 文件。
用法: uv run run_extraction.py --variant A -n 3          # 先试 3 篇
      uv run run_extraction.py --variant B --concurrency 8
"""
import argparse
import asyncio
import json
import os
import random
import time

import httpx

URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL = "deepseek/deepseek-v4.1-flash-1017"
ENTITY_TYPES = "person, organization, location, event, product"
MAX_TEXT_CHARS = 12000


def load_key():
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key and os.path.exists(".env"):
        for line in open(".env", encoding="utf-8"):
            if line.strip().startswith("OPENROUTER_API_KEY="):
                key = line.split("=", 1)[1].strip().strip('"').strip("'")
    if not key:
        raise SystemExit("未找到 OPENROUTER_API_KEY(环境变量或 .env 文件)")
    return key


def build_prompt(variant, text):
    tpl = open(os.path.join("prompts", f"extract_{variant}.txt"), encoding="utf-8").read()
    # 先替换实体类型,再替换正文,避免正文里恰好含占位符
    return tpl.replace("{entity_types}", ENTITY_TYPES).replace("{input_text}", text[:MAX_TEXT_CHARS])


def done_ids(path):
    s = set()
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("content") and not r.get("error"):
                s.add(r["id"])
    return s


async def call(client, key, args, doc, sem, fout, lock, stats):
    payload = {
        "model": args.model,
        "messages": [{"role": "user", "content": build_prompt(args.variant, doc["text"])}],
        "temperature": 0,
        "max_tokens": args.max_tokens,
        "usage": {"include": True},
    }
    if args.provider == "price":
        payload["provider"] = {"sort": "price"}  # 在可用提供商中选最便宜的
    elif args.provider != "none":
        payload["provider"] = {"order": [args.provider], "allow_fallbacks": False}
    if args.reasoning == "off":
        payload["reasoning"] = {"enabled": False}
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    rec = {"id": doc["id"], "variant": args.variant, "model": args.model, "site": doc.get("site")}
    async with sem:
        if args.max_cost and stats["cost"] >= args.max_cost:
            stats["skipped"] += 1  # 费用已达上限:不再发请求,也不落盘,下次可续跑
            return
        for attempt in range(6):
            t0 = time.time()
            try:
                r = await client.post(URL, headers=headers, json=payload)
                if r.status_code in (429, 500, 502, 503, 504):
                    raise httpx.HTTPStatusError(f"{r.status_code}", request=r.request, response=r)
                j = r.json()
                if r.status_code != 200 or "error" in j:
                    rec["error"] = f"{r.status_code} {json.dumps(j.get('error', j), ensure_ascii=False)[:500]}"
                    break
                ch = j["choices"][0]
                rec.update(content=ch["message"].get("content"), finish_reason=ch.get("finish_reason"),
                           usage=j.get("usage"), provider=j.get("provider"),
                           latency=round(time.time() - t0, 2))
                rec.pop("error", None)
                break
            except (httpx.HTTPError, ValueError, KeyError) as e:
                rec["error"] = f"{type(e).__name__}: {e}"
                await asyncio.sleep(min(2 ** attempt, 30) + random.random())
    async with lock:
        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fout.flush()
        stats["n"] += 1
        stats["err"] += bool(rec.get("error"))
        u = rec.get("usage") or {}
        stats["cost"] += u.get("cost") or 0
        if stats["n"] % args.log_every and not rec.get("error"):
            return
        print(f"[{stats['n']}/{stats['total']}] ${stats['cost']:.4f} {doc['id']} "
              f"{'ERR ' + rec['error'][:80] if rec.get('error') else 'ok'} "
              f"in={u.get('prompt_tokens')} out={u.get('completion_tokens')} cost={u.get('cost')}")


async def main_async(args):
    key = load_key()
    docs = [json.loads(l) for l in open(args.sample, encoding="utf-8")]
    if args.n:
        docs = docs[:args.n]
    out = os.path.join(args.out_dir, f"out_{args.variant}.jsonl")
    os.makedirs(args.out_dir, exist_ok=True)
    skip = done_ids(out)
    todo = [d for d in docs if d["id"] not in skip]
    print(f"变体 {args.variant} | 模型 {args.model} | 待处理 {len(todo)} / {len(docs)}(已完成 {len(skip)})")
    stats = {"n": 0, "err": 0, "cost": 0.0, "total": len(todo), "skipped": 0}
    sem, lock = asyncio.Semaphore(args.concurrency), asyncio.Lock()
    async with httpx.AsyncClient(timeout=httpx.Timeout(240.0)) as client:
        with open(out, "a", encoding="utf-8") as fout:
            await asyncio.gather(*[call(client, key, args, d, sem, fout, lock, stats) for d in todo])
    print(f"完成 {stats['n']} 条, 失败 {stats['err']}, 费用 ${stats['cost']:.5f} -> {out}")
    if stats["skipped"]:
        print(f"!! 费用达到上限 ${args.max_cost},跳过了 {stats['skipped']} 条;重新运行同一命令可续跑")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", default=os.path.join("experiments", "sample_zh.jsonl"))
    ap.add_argument("--variant", default="A", choices=["A", "B"])
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("-n", type=int, default=0, help="只处理前 n 篇(0=全部)")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=6000)
    ap.add_argument("--reasoning", default="off", choices=["off", "default"],
                    help="off=关闭思考(省输出 token);default=不传该参数")
    ap.add_argument("--provider", default="price",
                    help="price=按价格排序选最便宜;none=OpenRouter 默认路由;其他=指定提供商名(如 'Sail Research')")
    ap.add_argument("--log-every", type=int, default=1, help="每 N 条打印一次进度(出错总会打印)")
    ap.add_argument("--max-cost", type=float, default=0, help="费用上限(美元),0=不限")
    ap.add_argument("--out-dir", default="experiments")
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
