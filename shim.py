#!/usr/bin/env python3
"""
Ollama-to-Strata API Shim
Translates Ollama REST endpoints (/api/tags, /api/version, /api/show, /api/chat, /api/generate)
into Strata's OpenAI-compatible API (/v1/chat/completions, /v1/models).
Supports CORS Private Network Access (PNA) for Android WebView / PWA / browser clients.
Supports bi-directional tool calling for agents (Zed, Open WebUI, etc.) across streaming and non-streaming modes.
Supports multi-backend load balancing, multi-turn conversation cache affinity, and automatic failover across Strix Halo peers (e.g. llama + alpaca).
"""

import argparse
import asyncio
import datetime
import hashlib
import json
import logging
import os
import sys
import time
from typing import Any, AsyncGenerator, Dict, List, Optional, Tuple

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("ollama-shim")

STRATA_BASE_URL = os.environ.get("STRATA_BASE_URL", "http://127.0.0.1:8081").rstrip("/")
STRATA_PEERS_ENV = os.environ.get("STRATA_PEERS", "")
DEFAULT_MODEL = os.environ.get("DEFAULT_MODEL", "qwen4-35b-a3b-uncensored-ad-q6_k")
HEALTH_CHECK_INTERVAL_S = float(os.environ.get("SHIM_HEALTH_INTERVAL", "15.0"))
HEALTH_CHECK_TIMEOUT_S = float(os.environ.get("SHIM_HEALTH_TIMEOUT", "5.0"))
AFFINITY_TTL_S = float(os.environ.get("SHIM_AFFINITY_TTL", "3600.0"))
MAX_AFFINITY_ENTRIES = 512


def format_exc(exc: BaseException) -> str:
    """Return a non-empty error description, falling back to exception class name."""
    msg = str(exc).strip()
    return msg if msg else type(exc).__name__


def parse_peer_urls(base_url: str, peers_env: str) -> List[str]:
    """Build deduplicated ordered list of backend URLs (primary first)."""
    urls: List[str] = []
    if peers_env.strip():
        for raw in peers_env.split(","):
            u = raw.strip().rstrip("/")
            if u and u not in urls:
                urls.append(u)
    primary = base_url.strip().rstrip("/")
    if primary and primary not in urls:
        urls.insert(0, primary)
    return urls or ["http://127.0.0.1:8081"]


class BackendNode:
    def __init__(self, url: str, is_primary: bool = False):
        self.url = url.rstrip("/")
        self.is_primary = is_primary
        self.healthy: bool = True
        self.in_flight: int = 0
        self.total_requests: int = 0
        self.total_errors: int = 0
        self.total_failovers_to: int = 0
        self.last_check_ts: float = 0.0
        self.last_latency_ms: Optional[float] = None
        self.last_error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "url": self.url,
            "is_primary": self.is_primary,
            "healthy": self.healthy,
            "in_flight": self.in_flight,
            "total_requests": self.total_requests,
            "total_errors": self.total_errors,
            "total_failovers_to": self.total_failovers_to,
            "last_latency_ms": round(self.last_latency_ms, 2) if self.last_latency_ms is not None else None,
            "last_check_ts": self.last_check_ts,
            "last_error": self.last_error,
        }


class BackendPool:
    """Manages one or more Strata / OpenAI-compatible backends with conversation affinity, least-connections routing, and automatic failover."""

    def __init__(self, urls: List[str], affinity_ttl_s: float = AFFINITY_TTL_S):
        self.nodes: List[BackendNode] = [
            BackendNode(u, is_primary=(i == 0)) for i, u in enumerate(urls)
        ]
        self.affinity_ttl_s = affinity_ttl_s
        # signature -> (backend_url, timestamp)
        self._affinity_map: Dict[str, Tuple[str, float]] = {}
        self._rr_counter: int = 0

    def configure_urls(self, urls: List[str]) -> None:
        self.nodes = [BackendNode(u, is_primary=(i == 0)) for i, u in enumerate(urls)]
        self._affinity_map.clear()
        self._rr_counter = 0

    def get_node(self, url: str) -> Optional[BackendNode]:
        for n in self.nodes:
            if n.url == url:
                return n
        return None

    @staticmethod
    def compute_conversation_key(messages: Optional[List[Dict[str, Any]]]) -> Optional[str]:
        """Compute a stable hash from the conversation root (system + first user message) to preserve Strata's multi-turn KV cache."""
        if not messages or not isinstance(messages, list):
            return None
        # Only use conversation affinity for multi-turn sessions (>1 message) or sessions with system+user context
        parts: List[str] = []
        sys_len = 0
        user_seen = False
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            role = msg.get("role", "")
            content = msg.get("content") or ""
            if not isinstance(content, str):
                try:
                    content = json.dumps(content, sort_keys=True)
                except Exception:
                    content = str(content)
            if role == "system" and not user_seen:
                sys_len = len(content)
                parts.append(f"sys:{content[:1024]}")
            elif role == "user" and not user_seen:
                # For single-turn [system, user] calls with a large shared system prompt (>= 256 chars),
                # key affinity on the shared system prompt so sequential calls reuse the pinned prefix cache
                # while concurrent calls automatically spill over to idle peers.
                if not (len(messages) == 2 and sys_len >= 256):
                    parts.append(f"usr:{content[:1024]}")
                user_seen = True
                break
        if not user_seen:
            return None
        raw = "|".join(parts).encode("utf-8", "ignore")
        return hashlib.sha256(raw).hexdigest()[:24]

    def _prune_affinity(self, now: float) -> None:
        expired = [k for k, (_, ts) in self._affinity_map.items() if now - ts > self.affinity_ttl_s]
        for k in expired:
            self._affinity_map.pop(k, None)
        if len(self._affinity_map) > MAX_AFFINITY_ENTRIES:
            oldest = sorted(self._affinity_map.items(), key=lambda kv: kv[1][1])[: len(self._affinity_map) - MAX_AFFINITY_ENTRIES]
            for k, _ in oldest:
                self._affinity_map.pop(k, None)

    def select_candidates(
        self,
        messages: Optional[List[Dict[str, Any]]] = None,
        prefer_peer: Optional[str] = None,
    ) -> Tuple[List[BackendNode], Optional[str]]:
        """
        Return ordered list of candidate BackendNodes to try, plus optional conversation key.
        Routing policy:
          1. If prefer_peer header/param matches a configured node, try it first.
          2. If a multi-turn conversation key already has an affinity binding to a healthy node
             (and that node isn't overloaded while another healthy node is completely idle), use it.
          3. Otherwise, among healthy nodes, choose the one with the fewest in_flight requests.
             Ties at in_flight == 0 prefer the primary (local) node; ties at in_flight > 0 rotate round-robin.
          4. Append any remaining nodes (healthy first, then unhealthy as last-resort retry).
        """
        now = time.time()
        self._prune_affinity(now)
        conv_key = self.compute_conversation_key(messages)
        is_multi_turn = bool(messages and len(messages) > 2)

        chosen_first: Optional[BackendNode] = None

        if prefer_peer:
            pref_clean = prefer_peer.strip().rstrip("/")
            for n in self.nodes:
                if n.url == pref_clean or pref_clean in n.url:
                    chosen_first = n
                    break

        if chosen_first is None and conv_key and conv_key in self._affinity_map:
            aff_url, _ = self._affinity_map[conv_key]
            aff_node = self.get_node(aff_url)
            if aff_node and aff_node.healthy:
                # Keep affinity for multi-turn KV cache reuse unless aff_node is heavily queued and a peer is idle
                idle_healthy_peers = [n for n in self.nodes if n.healthy and n.in_flight == 0 and n.url != aff_node.url]
                if is_multi_turn or aff_node.in_flight == 0 or not idle_healthy_peers:
                    chosen_first = aff_node

        healthy_nodes = [n for n in self.nodes if n.healthy]
        unhealthy_nodes = [n for n in self.nodes if not n.healthy]

        if chosen_first is None:
            pool = healthy_nodes if healthy_nodes else self.nodes
            min_flight = min(n.in_flight for n in pool)
            least_loaded = [n for n in pool if n.in_flight == min_flight]
            if len(least_loaded) == 1:
                chosen_first = least_loaded[0]
            elif min_flight == 0 and any(n.is_primary for n in least_loaded):
                chosen_first = next(n for n in least_loaded if n.is_primary)
            else:
                # If concurrent requests are in flight across all nodes, rotate round-robin across least-loaded peers.
                idx = self._rr_counter % len(least_loaded)
                self._rr_counter += 1
                chosen_first = least_loaded[idx]

        ordered: List[BackendNode] = [chosen_first]
        for n in healthy_nodes:
            if n.url != chosen_first.url:
                ordered.append(n)
        for n in unhealthy_nodes:
            if n.url != chosen_first.url:
                ordered.append(n)

        return ordered, conv_key

    def record_affinity(self, conv_key: Optional[str], node: BackendNode) -> None:
        if conv_key:
            self._affinity_map[conv_key] = (node.url, time.time())

    def status_dict(self) -> Dict[str, Any]:
        return {
            "backends": [n.to_dict() for n in self.nodes],
            "active_affinity_sessions": len(self._affinity_map),
        }


backend_pool = BackendPool(parse_peer_urls(STRATA_BASE_URL, STRATA_PEERS_ENV))

app = FastAPI(title="Ollama-to-Strata Shim")

# Enable full CORS including Private Network Access (PNA)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    allow_private_network=True,
)


@app.middleware("http")
async def add_pna_and_cors_headers(request: Request, call_next):
    # Handle user putting path like /v1/chat/completions as base URL:
    # If path starts with /v1/chat/completions/api/... rewrite to /api/...
    path = request.url.path
    if path.startswith("/v1/chat/completions/api/") or path.startswith("/v1/chat/completions/v1/") or path.startswith("/v1/chat/completions/models"):
        sub = path[len("/v1/chat/completions"):]
        logger.info(f"Rewriting path from {path} to {sub}")
        request.scope["path"] = sub
    elif path == "/v1/chat/completions/":
        request.scope["path"] = "/v1/chat/completions"

    if request.method == "OPTIONS":
        headers = {
            "Access-Control-Allow-Origin": request.headers.get("origin", "*"),
            "Access-Control-Allow-Methods": "GET, POST, PUT, DELETE, OPTIONS, HEAD",
            "Access-Control-Allow-Headers": request.headers.get("access-control-request-headers", "*"),
            "Access-Control-Allow-Credentials": "true",
            "Access-Control-Allow-Private-Network": "true",
            "Access-Control-Max-Age": "86400",
        }
        return Response(status_code=204, headers=headers)

    response = await call_next(request)
    response.headers["Access-Control-Allow-Origin"] = request.headers.get("origin", "*")
    response.headers["Access-Control-Allow-Credentials"] = "true"
    response.headers["Access-Control-Allow-Private-Network"] = "true"
    return response


http_client = httpx.AsyncClient(timeout=httpx.Timeout(600.0, connect=5.0))
_health_task: Optional[asyncio.Task] = None


async def probe_backend(node: BackendNode) -> bool:
    t0 = time.time()
    try:
        r = await http_client.get(f"{node.url}/v1/models", timeout=HEALTH_CHECK_TIMEOUT_S)
        node.last_check_ts = time.time()
        if r.status_code == 200:
            node.last_latency_ms = (time.time() - t0) * 1000.0
            if not node.healthy:
                logger.info(f"Backend recovered and marked healthy: {node.url} ({node.last_latency_ms:.1f} ms)")
            node.healthy = True
            node.last_error = None
            return True
        else:
            node.healthy = False
            node.last_error = f"HTTP {r.status_code}"
            return False
    except Exception as e:
        node.last_check_ts = time.time()
        err_msg = format_exc(e)
        if node.healthy:
            logger.warning(f"Backend health check failed for {node.url}: {err_msg}")
        node.healthy = False
        node.last_error = err_msg
        return False


async def health_check_loop():
    while True:
        try:
            await asyncio.gather(*(probe_backend(n) for n in backend_pool.nodes))
        except Exception as e:
            logger.debug(f"Health loop error: {e}")
        await asyncio.sleep(HEALTH_CHECK_INTERVAL_S)


@app.on_event("startup")
async def startup():
    global _health_task
    await asyncio.gather(*(probe_backend(n) for n in backend_pool.nodes))
    _health_task = asyncio.create_task(health_check_loop())


@app.on_event("shutdown")
async def shutdown():
    global _health_task
    if _health_task:
        _health_task.cancel()
    await http_client.aclose()


def now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


async def get_strata_models() -> List[str]:
    candidates, _ = backend_pool.select_candidates()
    for node in candidates:
        try:
            r = await http_client.get(f"{node.url}/v1/models", timeout=HEALTH_CHECK_TIMEOUT_S)
            if r.status_code == 200:
                node.healthy = True
                data = r.json()
                return [m["id"] for m in data.get("data", [])]
        except Exception as e:
            err_msg = format_exc(e)
            node.healthy = False
            node.last_error = err_msg
            logger.warning(f"Failed to fetch models from Strata ({node.url}): {err_msg}")
    return [DEFAULT_MODEL]


def build_model_entry(name: str) -> Dict[str, Any]:
    return {
        "name": name,
        "model": name,
        "modified_at": now_iso(),
        "size": 54131170816,
        "digest": "qwen4adq6k",
        "details": {
            "parent_model": "",
            "format": "gguf",
            "family": "qwen2",
            "families": ["qwen2"],
            "parameter_size": "35B-A3B",
            "quantization_level": "Q6_K",
        },
    }


@app.get("/")
@app.head("/")
async def root():
    return PlainTextResponse("Ollama is running\n")


@app.post("/")
async def root_post(req: Request):
    return await passthrough_to_strata("POST", "v1/chat/completions", req)


@app.get("/api/version")
async def api_version():
    return {"version": "0.4.0"}


@app.get("/api/backends")
@app.get("/health")
async def api_backends():
    return backend_pool.status_dict()


@app.get("/api/tags")
async def api_tags():
    active_models = await get_strata_models()
    model_names = set()
    for m in active_models:
        model_names.add(m)
        model_names.add(f"{m}:latest")
    # Common aliases
    model_names.add("qwen2.5-coder:32b")
    model_names.add("qwen2.5-coder:latest")
    model_names.add("qwen:latest")
    model_names.add("default:latest")

    return {"models": [build_model_entry(m) for m in sorted(model_names)]}


@app.get("/api/ps")
async def api_ps():
    active_models = await get_strata_models()
    res = []
    for m in active_models:
        entry = build_model_entry(f"{m}:latest")
        entry["expires_at"] = "2099-01-01T00:00:00Z"
        entry["size_vram"] = 54131170816
        res.append(entry)
    return {"models": res}


@app.post("/api/show")
async def api_show(req: Request):
    body = await req.json() if (await req.body()) else {}
    name = body.get("name") or body.get("model") or DEFAULT_MODEL
    return {
        "license": "Apache-2.0",
        "modelfile": f"# Modelfile for {name}\nFROM {DEFAULT_MODEL}\n",
        "parameters": 'stop "<|im_start|>"\nstop "<|im_end|>"',
        "template": (
            "{{ if .System }}<|im_start|>system\n{{ .System }}<|im_end|>\n{{ end }}"
            "{{ if .Tools }}<|im_start|>system\n# Tools\n{{ .Tools }}<|im_end|>\n{{ end }}"
            "{{ if .Prompt }}<|im_start|>user\n{{ .Prompt }}<|im_end|>\n{{ end }}"
            "<|im_start|>assistant\n{{ .Response }}<|im_end|>"
        ),
        "details": {
            "parent_model": "",
            "format": "gguf",
            "family": "qwen2",
            "families": ["qwen2"],
            "parameter_size": "35B-A3B",
            "quantization_level": "Q6_K",
        },
        "capabilities": ["tools", "thinking", "vision"],
    }


def translate_options_to_openai(options: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    kw: Dict[str, Any] = {}
    if not options or not isinstance(options, dict):
        return kw
    if "temperature" in options:
        kw["temperature"] = options["temperature"]
    if "top_p" in options:
        kw["top_p"] = options["top_p"]
    if "num_predict" in options:
        kw["max_tokens"] = options["num_predict"]
    elif "max_tokens" in options:
        kw["max_tokens"] = options["max_tokens"]
    if "stop" in options:
        kw["stop"] = options["stop"]
    if "seed" in options:
        kw["seed"] = options["seed"]
    if "presence_penalty" in options:
        kw["presence_penalty"] = options["presence_penalty"]
    if "frequency_penalty" in options:
        kw["frequency_penalty"] = options["frequency_penalty"]
    return kw


def ollama_request_to_openai(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Translate Ollama /api/chat payload (including tools & tool history) to OpenAI format."""
    oa_messages: List[Dict[str, Any]] = []
    pending_tool_ids: List[str] = []
    tool_name_to_ids: Dict[str, List[str]] = {}
    call_counter = 0

    for msg in payload.get("messages", []):
        role = msg.get("role")
        content = msg.get("content", "")

        if role == "assistant" and msg.get("tool_calls"):
            oa_tool_calls = []
            for tc in msg["tool_calls"]:
                fn = tc.get("function", {})
                fn_name = fn.get("name", "")
                args = fn.get("arguments", {})
                if not isinstance(args, str):
                    try:
                        args_str = json.dumps(args)
                    except Exception:
                        args_str = str(args)
                else:
                    args_str = args

                tc_id = tc.get("id") or f"call_{call_counter}"
                call_counter += 1
                pending_tool_ids.append(tc_id)
                if fn_name:
                    tool_name_to_ids.setdefault(fn_name, []).append(tc_id)

                oa_tool_calls.append({
                    "id": tc_id,
                    "type": "function",
                    "function": {
                        "name": fn_name,
                        "arguments": args_str,
                    },
                })

            oa_messages.append({
                "role": "assistant",
                "content": content if content else None,
                "tool_calls": oa_tool_calls,
            })

        elif role == "tool":
            # Correlate tool result message to an assistant tool_call_id
            tc_id = msg.get("tool_call_id")
            tool_name = msg.get("tool_name")
            if not tc_id:
                if tool_name and tool_name_to_ids.get(tool_name):
                    tc_id = tool_name_to_ids[tool_name].pop(0)
                    if tc_id in pending_tool_ids:
                        pending_tool_ids.remove(tc_id)
                elif pending_tool_ids:
                    tc_id = pending_tool_ids.pop(0)
                else:
                    tc_id = f"call_{call_counter}"
                    call_counter += 1

            content_val = msg.get("content", "")
            if not isinstance(content_val, str):
                try:
                    content_str = json.dumps(content_val)
                except Exception:
                    content_str = str(content_val)
            else:
                content_str = content_val

            oa_messages.append({
                "role": "tool",
                "tool_call_id": tc_id,
                "content": content_str,
            })

        else:
            oa_messages.append({"role": role, "content": content})

    oa_payload: Dict[str, Any] = {
        "model": DEFAULT_MODEL,
        "messages": oa_messages,
        "stream": payload.get("stream", True),
        **translate_options_to_openai(payload.get("options")),
    }

    if payload.get("tools"):
        oa_payload["tools"] = payload["tools"]
    if payload.get("tool_choice") is not None:
        oa_payload["tool_choice"] = payload["tool_choice"]

    return oa_payload


def openai_tool_calls_to_ollama(oa_tool_calls: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Convert OpenAI tool_calls list into Ollama's parsed-dict tool_calls format."""
    ollama_calls = []
    for tc in oa_tool_calls:
        fn = tc.get("function", {})
        raw_args = fn.get("arguments", "{}")
        if isinstance(raw_args, str):
            try:
                parsed_args = json.loads(raw_args) if raw_args.strip() else {}
            except json.JSONDecodeError:
                parsed_args = {"_raw": raw_args}
        elif isinstance(raw_args, dict):
            parsed_args = raw_args
        else:
            parsed_args = {"_raw": str(raw_args)}

        call_entry: Dict[str, Any] = {
            "function": {
                "name": fn.get("name", ""),
                "arguments": parsed_args,
            }
        }
        if tc.get("id"):
            call_entry["id"] = tc["id"]
        ollama_calls.append(call_entry)
    return ollama_calls


async def post_with_failover(
    path: str,
    json_payload: Dict[str, Any],
    candidates: List[BackendNode],
    conv_key: Optional[str] = None,
) -> Tuple[httpx.Response, BackendNode]:
    """Execute a non-streaming POST across candidate nodes with in-flight tracking and automatic failover."""
    last_exc: Optional[Exception] = None
    last_resp: Optional[httpx.Response] = None

    for attempt_idx, node in enumerate(candidates):
        node.in_flight += 1
        node.total_requests += 1
        if attempt_idx > 0:
            node.total_failovers_to += 1
        try:
            resp = await http_client.post(f"{node.url}/{path}", json=json_payload)
            if resp.status_code < 500:
                node.healthy = True
                node.last_error = None
                backend_pool.record_affinity(conv_key, node)
                return resp, node
            else:
                node.total_errors += 1
                node.last_error = f"HTTP {resp.status_code}"
                last_resp = resp
                logger.warning(f"Backend {node.url} returned {resp.status_code}, failing over if peer available...")
        except Exception as e:
            err_msg = format_exc(e)
            node.healthy = False
            node.total_errors += 1
            node.last_error = err_msg
            last_exc = e
            logger.warning(f"Backend {node.url} failed ({err_msg}), failing over if peer available...")
        finally:
            node.in_flight = max(0, node.in_flight - 1)

    if last_resp is not None:
        return last_resp, candidates[-1]
    raise HTTPException(
        status_code=502,
        detail=f"All inference backends unavailable: {format_exc(last_exc) if last_exc else 'no backends configured'}",
    )


@app.post("/api/chat")
async def api_chat(req: Request):
    data = await req.json()
    model = data.get("model") or DEFAULT_MODEL
    stream = data.get("stream", True)
    openai_payload = ollama_request_to_openai(data)
    prefer_peer = req.headers.get("x-strata-peer")
    candidates, conv_key = backend_pool.select_candidates(
        openai_payload.get("messages"), prefer_peer=prefer_peer
    )

    t0 = time.time()
    num_tools = len(openai_payload.get("tools", []))
    logger.info(
        f"POST /api/chat model={model} stream={stream} msgs={len(openai_payload.get('messages', []))} "
        f"tools={num_tools} target={candidates[0].url}"
    )

    if not stream:
        resp, used_node = await post_with_failover(
            "v1/chat/completions", openai_payload, candidates, conv_key=conv_key
        )
        if resp.status_code != 200:
            return Response(
                content=resp.content,
                status_code=resp.status_code,
                media_type="application/json",
                headers={"X-Strata-Backend": used_node.url},
            )
        res_json = resp.json()
        choice = res_json.get("choices", [{}])[0]
        msg = choice.get("message", {})
        usage = res_json.get("usage", {})
        duration_ns = int((time.time() - t0) * 1e9)

        ollama_resp: Dict[str, Any] = {
            "model": model,
            "created_at": now_iso(),
            "message": {
                "role": "assistant",
                "content": msg.get("content") or "",
            },
            "done": True,
            "total_duration": duration_ns,
            "load_duration": 0,
            "prompt_eval_count": usage.get("prompt_tokens", 0),
            "eval_count": usage.get("completion_tokens", 0),
        }
        if msg.get("reasoning_content"):
            ollama_resp["message"]["thinking"] = msg["reasoning_content"]
        if msg.get("tool_calls"):
            ollama_resp["message"]["tool_calls"] = openai_tool_calls_to_ollama(msg["tool_calls"])
        return JSONResponse(ollama_resp, headers={"X-Strata-Backend": used_node.url})

    # Streaming mode with connection-level failover before first chunk is emitted
    async def chat_stream_generator() -> AsyncGenerator[bytes, None]:
        total_prompt_tokens = 0
        total_completion_tokens = 0
        accumulated_calls: Dict[int, Dict[str, str]] = {}

        def flush_tool_calls() -> Optional[bytes]:
            if not accumulated_calls:
                return None
            ordered = [
                {
                    "id": accumulated_calls[i]["id"],
                    "type": "function",
                    "function": {
                        "name": accumulated_calls[i]["name"],
                        "arguments": accumulated_calls[i]["arguments"],
                    },
                }
                for i in sorted(accumulated_calls.keys())
            ]
            accumulated_calls.clear()
            item = {
                "model": model,
                "created_at": now_iso(),
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": openai_tool_calls_to_ollama(ordered),
                },
                "done": False,
            }
            return json.dumps(item).encode("utf-8") + b"\n"

        last_err: Optional[Exception] = None
        for attempt_idx, node in enumerate(candidates):
            node.in_flight += 1
            node.total_requests += 1
            if attempt_idx > 0:
                node.total_failovers_to += 1
            emitted_any = False
            try:
                async with http_client.stream(
                    "POST",
                    f"{node.url}/v1/chat/completions",
                    json=openai_payload,
                ) as r:
                    if r.status_code >= 500 and attempt_idx < len(candidates) - 1:
                        node.total_errors += 1
                        node.last_error = f"HTTP {r.status_code}"
                        logger.warning(f"Stream backend {node.url} returned {r.status_code}, failing over...")
                        continue

                    node.healthy = True
                    node.last_error = None
                    backend_pool.record_affinity(conv_key, node)

                    async for line in r.aiter_lines():
                        if not line or not line.startswith("data: "):
                            continue
                        data_str = line[6:].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data_str)
                            choices = chunk.get("choices", [])
                            choice = choices[0] if choices else {}
                            delta = choice.get("delta", {})
                            finish_reason = choice.get("finish_reason")
                            usage = chunk.get("usage")
                            if usage:
                                total_prompt_tokens = usage.get("prompt_tokens", total_prompt_tokens)
                                total_completion_tokens = usage.get("completion_tokens", total_completion_tokens)

                            content_delta = delta.get("content")
                            reasoning_delta = delta.get("reasoning_content")

                            if content_delta or reasoning_delta:
                                item = {
                                    "model": model,
                                    "created_at": now_iso(),
                                    "message": {
                                        "role": "assistant",
                                        "content": content_delta or "",
                                    },
                                    "done": False,
                                }
                                if reasoning_delta:
                                    item["message"]["thinking"] = reasoning_delta
                                emitted_any = True
                                yield json.dumps(item).encode("utf-8") + b"\n"

                            for tc_delta in delta.get("tool_calls", []):
                                idx = tc_delta.get("index", 0)
                                entry = accumulated_calls.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                                if tc_delta.get("id"):
                                    entry["id"] = tc_delta["id"]
                                fn_delta = tc_delta.get("function", {})
                                if fn_delta.get("name"):
                                    entry["name"] += fn_delta["name"]
                                if fn_delta.get("arguments"):
                                    entry["arguments"] += fn_delta["arguments"]

                            if finish_reason in ("tool_calls", "stop"):
                                flushed = flush_tool_calls()
                                if flushed:
                                    emitted_any = True
                                    yield flushed

                        except Exception as e:
                            logger.debug(f"Chunk decode error: {e}")

                    # Stream completed cleanly on this node
                    break

            except Exception as e:
                err_msg = format_exc(e)
                node.healthy = False
                node.total_errors += 1
                node.last_error = err_msg
                last_err = e
                if not emitted_any and attempt_idx < len(candidates) - 1:
                    logger.warning(f"Stream connect failed on {node.url} ({err_msg}), failing over to next peer...")
                    continue
                logger.error(f"Stream error on {node.url}: {err_msg}")
                yield (json.dumps({"error": err_msg, "done": True}) + "\n").encode("utf-8")
                return
            finally:
                node.in_flight = max(0, node.in_flight - 1)
        else:
            if last_err:
                err_msg = format_exc(last_err)
                logger.error(f"All chat stream backends failed: {err_msg}")
                yield (json.dumps({"error": err_msg, "done": True}) + "\n").encode("utf-8")
                return

        flushed = flush_tool_calls()
        if flushed:
            yield flushed

        duration_ns = int((time.time() - t0) * 1e9)
        final_item = {
            "model": model,
            "created_at": now_iso(),
            "message": {
                "role": "assistant",
                "content": "",
            },
            "done": True,
            "total_duration": duration_ns,
            "load_duration": 0,
            "prompt_eval_count": total_prompt_tokens,
            "eval_count": total_completion_tokens,
        }
        yield json.dumps(final_item).encode("utf-8") + b"\n"

    return StreamingResponse(
        chat_stream_generator(),
        media_type="application/x-ndjson",
        headers={"X-Strata-Backend": candidates[0].url},
    )


@app.post("/api/generate")
async def api_generate(req: Request):
    data = await req.json()
    model = data.get("model") or DEFAULT_MODEL
    prompt = data.get("prompt", "")
    system = data.get("system", "")
    stream = data.get("stream", True)
    options = data.get("options", {})

    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    openai_payload = {
        "model": DEFAULT_MODEL,
        "messages": messages,
        "stream": stream,
        **translate_options_to_openai(options),
    }

    prefer_peer = req.headers.get("x-strata-peer")
    candidates, conv_key = backend_pool.select_candidates(messages, prefer_peer=prefer_peer)

    t0 = time.time()
    logger.info(
        f"POST /api/generate model={model} stream={stream} prompt_len={len(prompt)} target={candidates[0].url}"
    )

    if not stream:
        resp, used_node = await post_with_failover(
            "v1/chat/completions", openai_payload, candidates, conv_key=conv_key
        )
        if resp.status_code != 200:
            return Response(
                content=resp.content,
                status_code=resp.status_code,
                media_type="application/json",
                headers={"X-Strata-Backend": used_node.url},
            )
        res_json = resp.json()
        choice = res_json.get("choices", [{}])[0]
        msg = choice.get("message", {})
        usage = res_json.get("usage", {})
        duration_ns = int((time.time() - t0) * 1e9)

        ollama_resp = {
            "model": model,
            "created_at": now_iso(),
            "response": msg.get("content") or "",
            "done": True,
            "total_duration": duration_ns,
            "load_duration": 0,
            "prompt_eval_count": usage.get("prompt_tokens", 0),
            "eval_count": usage.get("completion_tokens", 0),
        }
        if msg.get("reasoning_content"):
            ollama_resp["thinking"] = msg["reasoning_content"]
        return JSONResponse(ollama_resp, headers={"X-Strata-Backend": used_node.url})

    # Streaming mode with connection-level failover
    async def gen_stream_generator() -> AsyncGenerator[bytes, None]:
        total_prompt_tokens = 0
        total_completion_tokens = 0
        last_err: Optional[Exception] = None

        for attempt_idx, node in enumerate(candidates):
            node.in_flight += 1
            node.total_requests += 1
            if attempt_idx > 0:
                node.total_failovers_to += 1
            emitted_any = False
            try:
                async with http_client.stream(
                    "POST",
                    f"{node.url}/v1/chat/completions",
                    json=openai_payload,
                ) as r:
                    if r.status_code >= 500 and attempt_idx < len(candidates) - 1:
                        node.total_errors += 1
                        node.last_error = f"HTTP {r.status_code}"
                        logger.warning(f"Stream backend {node.url} returned {r.status_code}, failing over...")
                        continue

                    node.healthy = True
                    node.last_error = None
                    backend_pool.record_affinity(conv_key, node)

                    async for line in r.aiter_lines():
                        if not line or not line.startswith("data: "):
                            continue
                        data_str = line[6:].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data_str)
                            choice = chunk.get("choices", [{}])[0]
                            delta = choice.get("delta", {})
                            usage = chunk.get("usage")
                            if usage:
                                total_prompt_tokens = usage.get("prompt_tokens", total_prompt_tokens)
                                total_completion_tokens = usage.get("completion_tokens", total_completion_tokens)

                            content_delta = delta.get("content")
                            reasoning_delta = delta.get("reasoning_content")

                            if content_delta or reasoning_delta:
                                item = {
                                    "model": model,
                                    "created_at": now_iso(),
                                    "response": content_delta or "",
                                    "done": False,
                                }
                                if reasoning_delta:
                                    item["thinking"] = reasoning_delta
                                emitted_any = True
                                yield json.dumps(item).encode("utf-8") + b"\n"
                        except Exception as e:
                            logger.debug(f"Chunk decode error: {e}")

                    break

            except Exception as e:
                err_msg = format_exc(e)
                node.healthy = False
                node.total_errors += 1
                node.last_error = err_msg
                last_err = e
                if not emitted_any and attempt_idx < len(candidates) - 1:
                    logger.warning(f"Stream connect failed on {node.url} ({err_msg}), failing over to next peer...")
                    continue
                logger.error(f"Generate stream error on {node.url}: {err_msg}")
                yield (json.dumps({"error": err_msg, "done": True}) + "\n").encode("utf-8")
                return
            finally:
                node.in_flight = max(0, node.in_flight - 1)
        else:
            if last_err:
                err_msg = format_exc(last_err)
                logger.error(f"All generate stream backends failed: {err_msg}")
                yield (json.dumps({"error": err_msg, "done": True}) + "\n").encode("utf-8")
                return

        duration_ns = int((time.time() - t0) * 1e9)
        final_item = {
            "model": model,
            "created_at": now_iso(),
            "response": "",
            "done": True,
            "total_duration": duration_ns,
            "load_duration": 0,
            "prompt_eval_count": total_prompt_tokens,
            "eval_count": total_completion_tokens,
        }
        yield json.dumps(final_item).encode("utf-8") + b"\n"

    return StreamingResponse(
        gen_stream_generator(),
        media_type="application/x-ndjson",
        headers={"X-Strata-Backend": candidates[0].url},
    )


# Common endpoint aliases for clients querying root-level routes
@app.get("/models")
async def get_models_alias(req: Request):
    return await passthrough_to_strata("GET", "models", req)


@app.api_route("/chat/completions", methods=["POST", "OPTIONS"])
async def chat_completions_alias(req: Request):
    return await passthrough_to_strata(req.method, "v1/chat/completions", req)


# Pass-through for /v1/*
@app.api_route("/v1/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "OPTIONS", "HEAD"])
async def passthrough_v1(req: Request, path: str):
    return await passthrough_to_strata(req.method, f"v1/{path}", req)


def optimize_openai_passthrough_payload(body_json: Dict[str, Any]) -> bool:
    """
    Optimize OpenAI /v1/chat/completions requests for Strata when not explicitly set by the client:
      1. Structured output requests (response_format json_schema/json_object) without explicit reasoning
         controls default to reasoning_effort='none' to avoid burning thousands of thinking tokens on
         short JSON classification/extraction tasks.
      2. Single-turn [system, user] requests with a shared system prompt (>= 256 chars) automatically
         set strata_prefix={'messages': 1} so Strata pins and reuses the system prompt KV cache across
         independent calls without polluting or spilling the conversation cache.
    """
    if not isinstance(body_json, dict):
        return False
    modified = False

    resp_fmt = body_json.get("response_format")
    if isinstance(resp_fmt, dict) and resp_fmt.get("type") in ("json_schema", "json_object"):
        if (
            "reasoning_effort" not in body_json
            and "reasoning" not in body_json
            and "chat_template_kwargs" not in body_json
        ):
            body_json["reasoning_effort"] = "none"
            modified = True

    messages = body_json.get("messages")
    if (
        isinstance(messages, list)
        and len(messages) == 2
        and isinstance(messages[0], dict)
        and isinstance(messages[1], dict)
        and messages[0].get("role") == "system"
        and messages[1].get("role") == "user"
        and "strata_prefix" not in body_json
    ):
        sys_content = messages[0].get("content") or ""
        if isinstance(sys_content, str) and len(sys_content) >= 256:
            body_json["strata_prefix"] = {"messages": 1}
            modified = True

    return modified


async def passthrough_to_strata(method: str, path: str, req: Optional[Request] = None):
    headers = dict(req.headers) if req else {}
    headers.pop("host", None)
    prefer_peer = headers.pop("x-strata-peer", None)
    content = (await req.body()) if req else b""
    params = req.query_params if req else {}

    messages: Optional[List[Dict[str, Any]]] = None
    body_json: Optional[Dict[str, Any]] = None
    if method == "POST" and content:
        try:
            body_json = json.loads(content)
            if isinstance(body_json, dict):
                if path.endswith("chat/completions") and optimize_openai_passthrough_payload(body_json):
                    content = json.dumps(body_json).encode("utf-8")
                    for h_key in list(headers.keys()):
                        if h_key.lower() == "content-length":
                            headers.pop(h_key, None)
                messages = body_json.get("messages")
        except Exception:
            body_json = None

    candidates, conv_key = backend_pool.select_candidates(messages, prefer_peer=prefer_peer)

    # Strata streaming support for direct /v1/chat/completions requests
    if method == "POST" and isinstance(body_json, dict) and body_json.get("stream"):
        async def sse_generator():
            last_err: Optional[Exception] = None
            for attempt_idx, node in enumerate(candidates):
                node.in_flight += 1
                node.total_requests += 1
                if attempt_idx > 0:
                    node.total_failovers_to += 1
                emitted_any = False
                try:
                    async with http_client.stream(
                        method, f"{node.url}/{path}", headers=headers, json=body_json, params=params
                    ) as r:
                        if r.status_code >= 500 and attempt_idx < len(candidates) - 1:
                            node.total_errors += 1
                            node.last_error = f"HTTP {r.status_code}"
                            logger.warning(f"SSE backend {node.url} returned {r.status_code}, failing over...")
                            continue
                        node.healthy = True
                        node.last_error = None
                        backend_pool.record_affinity(conv_key, node)
                        async for chunk in r.aiter_raw():
                            emitted_any = True
                            yield chunk
                        break
                except Exception as e:
                    err_msg = format_exc(e)
                    node.healthy = False
                    node.total_errors += 1
                    node.last_error = err_msg
                    last_err = e
                    if not emitted_any and attempt_idx < len(candidates) - 1:
                        logger.warning(f"SSE connect failed on {node.url} ({err_msg}), failing over...")
                        continue
                    logger.error(f"SSE stream error on {node.url}: {err_msg}")
                    err_payload = json.dumps({"error": {"message": err_msg, "type": "bad_gateway", "code": 502}})
                    yield f"data: {err_payload}\n\ndata: [DONE]\n\n".encode("utf-8")
                    return
                finally:
                    node.in_flight = max(0, node.in_flight - 1)
            else:
                if last_err:
                    err_msg = format_exc(last_err)
                    logger.error(f"All SSE backends failed: {err_msg}")
                    err_payload = json.dumps({"error": {"message": err_msg, "type": "bad_gateway", "code": 502}})
                    yield f"data: {err_payload}\n\ndata: [DONE]\n\n".encode("utf-8")
                    return

        return StreamingResponse(
            sse_generator(),
            media_type="text/event-stream",
            headers={"X-Strata-Backend": candidates[0].url},
        )

    last_exc: Optional[Exception] = None
    last_resp: Optional[httpx.Response] = None
    used_node = candidates[0]
    for attempt_idx, node in enumerate(candidates):
        node.in_flight += 1
        node.total_requests += 1
        if attempt_idx > 0:
            node.total_failovers_to += 1
        try:
            resp = await http_client.request(
                method,
                f"{node.url}/{path}",
                headers=headers,
                content=content,
                params=params,
            )
            used_node = node
            if resp.status_code < 500:
                node.healthy = True
                node.last_error = None
                backend_pool.record_affinity(conv_key, node)
                return Response(
                    content=resp.content,
                    status_code=resp.status_code,
                    media_type=resp.headers.get("content-type"),
                    headers={"X-Strata-Backend": node.url},
                )
            else:
                node.total_errors += 1
                node.last_error = f"HTTP {resp.status_code}"
                last_resp = resp
                logger.warning(f"Passthrough backend {node.url} returned {resp.status_code}, failing over...")
        except Exception as e:
            err_msg = format_exc(e)
            node.healthy = False
            node.total_errors += 1
            node.last_error = err_msg
            last_exc = e
            logger.warning(f"Passthrough backend {node.url} failed ({err_msg}), failing over...")
        finally:
            node.in_flight = max(0, node.in_flight - 1)

    if last_resp is not None:
        return Response(
            content=last_resp.content,
            status_code=last_resp.status_code,
            media_type=last_resp.headers.get("content-type"),
            headers={"X-Strata-Backend": used_node.url},
        )
    return JSONResponse(
        status_code=502,
        content={
            "error": {
                "message": f"All inference backends unavailable: {format_exc(last_exc) if last_exc else 'no backends configured'}",
                "type": "bad_gateway",
                "code": 502,
            }
        },
    )


def main():
    parser = argparse.ArgumentParser(description="Ollama-to-Strata API Shim")
    parser.add_argument("--host", default=os.environ.get("SHIM_HOST", "0.0.0.0"), help="Host to bind (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=int(os.environ.get("SHIM_PORT", 11434)), help="Port to bind (default: 11434)")
    parser.add_argument(
        "--peers",
        default=os.environ.get("STRATA_PEERS", ""),
        help="Comma-separated list of Strata backend URLs (e.g. http://127.0.0.1:8081,http://100.69.69.40:8081)",
    )
    args = parser.parse_args()

    peer_urls = parse_peer_urls(STRATA_BASE_URL, args.peers)
    backend_pool.configure_urls(peer_urls)

    logger.info(f"Starting Ollama Shim on {args.host}:{args.port} -> Strata backends: {', '.join(peer_urls)}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
