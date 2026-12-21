import json
import sys

import requests
from requests.adapters import HTTPAdapter

# One pooled session for every client: agents create a fresh OllamaClient per
# request and multi-call strategies hit Ollama many times per query, so reusing
# keep-alive connections avoids a TCP handshake on every LLM call. The pool is
# sized for arena mode, which runs all agents concurrently.
_SESSION = requests.Session()
_SESSION.mount("http://", HTTPAdapter(pool_connections=4, pool_maxsize=32))
_SESSION.mount("https://", HTTPAdapter(pool_connections=4, pool_maxsize=32))


class OllamaClient:
    def __init__(self, model="gemma3:latest", base_url=None, think=None):
        if base_url is None:
            from agent_reasoning.config import get_ollama_host

            base_url = get_ollama_host()
        self.model = model
        self.base_url = base_url
        self.think = think  # None = model default, False = disable thinking

    def generate(
        self,
        prompt,
        system=None,
        stream=True,
        temperature=0.7,
        top_k=40,
        top_p=0.9,
        num_predict=2048,
        stop=None,
        timeout=120,
    ):
        url = f"{self.base_url}/api/generate"
        data = {
            "model": self.model,
            "prompt": prompt,
            "stream": stream,
            # Ollama only honours sampling parameters (and stop sequences)
            # inside "options"; top-level copies are silently ignored.
            "options": {
                "temperature": temperature,
                "top_k": top_k,
                "top_p": top_p,
                "num_predict": num_predict,
            },
        }
        if stop:
            data["options"]["stop"] = stop
        if system:
            data["system"] = system
        if self.think is not None:
            data["think"] = self.think

        try:
            response = _SESSION.post(url, json=data, stream=stream, timeout=timeout)
            try:
                response.raise_for_status()

                if stream:
                    lines = response.iter_lines()
                    for line in lines:
                        if line:
                            body = json.loads(line)
                            if "response" in body:
                                yield body["response"]
                            if body.get("done", False):
                                # Read to the end of the chunked body so the
                                # connection goes back to the pool for reuse.
                                for _ in lines:
                                    pass
                                break
                else:
                    body = response.json()
                    yield body.get("response", "")
            finally:
                # Release the connection even when the caller stops iterating early.
                response.close()

        except requests.exceptions.RequestException as e:
            error_msg = f"[OllamaClient] Error communicating with Ollama (model={self.model}): {e}"
            print(error_msg, file=sys.stderr)
            yield (
                f"Error: Could not reach Ollama model '{self.model}'. "
                "Please check the model is available (ollama list)."
            )


class OpenAIClient:
    """OpenAI-compatible chat client (strata / vLLM / llama.cpp server / Ollama OpenAI mode).

    Implements the same generator interface as OllamaClient so every agent can
    swap backends without changes. Reads backend/base_url/api_key from config
    when not supplied explicitly.
    """

    def __init__(self, model="gpt-4o-mini", base_url=None, api_key=None,
                 reasoning_effort=None):
        if base_url is None or api_key is None:
            from agent_reasoning.config import get_openai_config
            cfg = get_openai_config()
            base_url = base_url or cfg.get("base_url")
            api_key = api_key if api_key is not None else cfg.get("api_key", "")
        self.model = model
        self.base_url = (base_url or "http://localhost:8000/v1").rstrip("/")
        self.api_key = api_key or ""
        self.reasoning_effort = reasoning_effort

    def generate(
        self,
        prompt,
        system=None,
        stream=False,
        temperature=0.7,
        top_k=40,
        top_p=0.9,
        num_predict=2048,
        stop=None,
        timeout=120,
    ):
        url = f"{self.base_url}/chat/completions"
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": num_predict,
            "temperature": temperature,
        }
        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort
        if stop:
            payload["stop"] = stop

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        try:
            response = _SESSION.post(url, json=payload, headers=headers,
                                     stream=stream, timeout=timeout)
            try:
                response.raise_for_status()
                if stream:
                    import json as _json
                    for line in response.iter_lines():
                        if not line:
                            continue
                        text = line.decode("utf-8", "replace") if isinstance(line, bytes) else line
                        if not text.startswith("data:"):
                            continue
                        data = text[5:].strip()
                        if data == "[DONE]":
                            break
                        try:
                            chunk = _json.loads(data)
                        except Exception:
                            continue
                        delta = chunk.get("choices", [{}])[0].get("delta", {})
                        if delta.get("content"):
                            yield delta["content"]
                else:
                    body = response.json()
                    content = body.get("choices", [{}])[0].get("message", {}).get("content", "")
                    yield content
            finally:
                response.close()
        except Exception as e:
            print(f"[OpenAIClient] Error: {e}", file=sys.stderr)
            yield f"Error: Could not reach OpenAI-compatible model '{self.model}'."


def create_client(model=None, base_url=None, backend=None):
    """Factory: pick OllamaClient or OpenAIClient from config/argument."""
    from agent_reasoning.config import load_config
    cfg = load_config()
    backend = backend or cfg.get("backend", "ollama")
    if backend == "openai":
        oc = cfg.get("openai", {})
        return OpenAIClient(
            model=model or oc.get("model", "gpt-4o-mini"),
            base_url=base_url or oc.get("base_url"),
            api_key=oc.get("api_key"),
            reasoning_effort=oc.get("reasoning_effort"),
        )
    return OllamaClient(model=model or "gemma3:latest", base_url=base_url)
