"""OpenRouter 同步调用封装(查询用)。"""
import time

import httpx

from run_extraction import URL, load_key

DEFAULT_MODEL = "deepseek/deepseek-v3.2"


def chat(messages, model=DEFAULT_MODEL, max_tokens=1500, temperature=0.0,
         reasoning_off=True, provider="price"):
    """返回 (content, usage, provider)。"""
    key = load_key()
    payload = {"model": model, "messages": messages, "temperature": temperature,
               "max_tokens": max_tokens, "usage": {"include": True}}
    if provider == "price":
        payload["provider"] = {"sort": "price"}
    elif provider != "none":
        payload["provider"] = {"order": [provider], "allow_fallbacks": False}
    if reasoning_off:
        payload["reasoning"] = {"enabled": False}
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    last = None
    for attempt in range(5):
        try:
            r = httpx.post(URL, headers=headers, json=payload, timeout=180)
            if r.status_code in (429, 500, 502, 503, 504):
                last = f"{r.status_code}"
                time.sleep(2 ** attempt)
                continue
            j = r.json()
            if r.status_code == 400 and "reasoning" in payload:
                payload.pop("reasoning")  # 该模型/提供商不支持关闭思考:去掉再试
                last = f"400 {j.get('error')}"
                continue
            if r.status_code != 200 or "error" in j:
                raise RuntimeError(f"{r.status_code} {j.get('error', j)}")
            return j["choices"][0]["message"].get("content") or "", j.get("usage") or {}, j.get("provider")
        except httpx.HTTPError as e:
            last = repr(e)
            time.sleep(2 ** attempt)
    raise RuntimeError(f"调用失败: {last}")
