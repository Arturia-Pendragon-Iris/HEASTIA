import hashlib
import json
import re
import time

import requests


class LLM:
    def __init__(self, base_url, model, temperature=0.0, enable_thinking=False, timeout=600):
        self.base_url, self.model, self.temperature = base_url.rstrip("/"), model, temperature
        self.enable_thinking, self.timeout = enable_thinking, timeout
        r = requests.get(f"{self.base_url}/models", timeout=30)
        r.raise_for_status()
        if not any(m["id"] == model for m in r.json()["data"]):
            raise RuntimeError(f"model {model} is not served at {self.base_url}")
        self.model_id = model

    @staticmethod
    def prompt_hash(system, user):
        return hashlib.sha256((system + "\n---\n" + user).encode("utf-8")).hexdigest()[:12]

    def chat(self, system, user, json_schema=None, max_tokens=2048):
        body = dict(model=self.model, messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                    temperature=self.temperature, max_tokens=max_tokens, seed=0,
                    chat_template_kwargs={"enable_thinking": self.enable_thinking})
        if json_schema is not None:
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "out", "schema": json_schema}}
        t = time.time()
        r = requests.post(f"{self.base_url}/chat/completions", json=body, timeout=self.timeout)
        r.raise_for_status()
        js = r.json()
        msg = js["choices"][0]["message"]
        text = re.sub(r"<think>.*?</think>", "", msg.get("content") or "", flags=re.S).strip()
        return dict(text=text, n_tokens=js.get("usage", {}).get("completion_tokens"), seconds=round(time.time() - t, 2),
                    prompt_hash=self.prompt_hash(system, user), finish=js["choices"][0].get("finish_reason"))

    def chat_json(self, system, user, json_schema, **kw):
        r = self.chat(system, user, json_schema=json_schema, **kw)
        r["json"] = None
        try:
            r["json"] = json.loads(r["text"])
        except Exception:
            m = re.search(r"\{.*\}", r["text"], flags=re.S)
            try:
                r["json"] = json.loads(m.group(0)) if m else None
            except Exception:
                r["json"] = None
        return r
