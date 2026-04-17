# llm_client.py
import time
import json
import requests
from urllib.parse import urljoin, urlparse, parse_qsl, urlencode, urlunparse

DEFAULT_OPENAI_BASE = "https://api.openai.com/v1/"

def _ensure_trailing_slash(u):
    return (u or "").rstrip("/") + "/"

def _is_google_api_key(api_key: str):
    return bool(api_key) and api_key.startswith("AIza")

def _add_query_param(url: str, key: str, value: str):
    p = urlparse(url)
    q = dict(parse_qsl(p.query))
    q[key] = value
    new_query = urlencode(q)
    return urlunparse(p._replace(query=new_query))

def _token_param_preference(model: str):
    m = (model or "").lower()
    if m.startswith("gpt-5") or m.startswith("gpt-4o") or "gpt-4.1" in m:
        return ("max_completion_tokens", 2048)
    return ("max_tokens", 2048)

def _temperature_for_model(model: str):
    """Return a temperature value or None to omit the field."""
    m = (model or "").lower()
    # gpt-5 family (and some 4o/4.1 variants) may require default (1) or restrict values.
    if m.startswith("gpt-5") or m.startswith("gpt-4o") or "gpt-4.1" in m:
        return 1  # safe default for these families
    return 0.7  # preferred default for other models

def _extract_content_from_response_json(j: dict):
    """Extract content from OpenAI-compatible or Anthropic-style responses."""
    if not isinstance(j, dict):
        return None
    # OpenAI-style
    choices = j.get("choices")
    if isinstance(choices, list) and len(choices) > 0:
        first = choices[0]
        # chat message style
        msg = first.get("message") or first.get("delta")
        if isinstance(msg, dict):
            c = msg.get("content") or msg.get("text")
            if isinstance(c, str) and c.strip():
                return c.strip()
        # legacy text field
        text = first.get("text")
        if isinstance(text, str) and text.strip():
            return text.strip()
    # Anthropic style
    if "completion" in j and isinstance(j["completion"], str):
        return j["completion"].strip()
    # google generateContent style (fallback)
    if "candidates" in j and isinstance(j["candidates"], list) and j["candidates"]:
        cand = j["candidates"][0]
        if isinstance(cand, dict):
            if "content" in cand:
                return cand["content"].strip()
    return None

def _post_openai_compat(base_url, api_key, provider, payload, timeout):
    base = _ensure_trailing_slash(base_url or DEFAULT_OPENAI_BASE)
    url = urljoin(base, "chat/completions")
    headers = {"Content-Type": "application/json"}

    # Always include Authorization header if we have a key — some endpoints require it.
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    # If it's a Google API key (AIza...), also append ?key=KEY (some Google setups accept both).
    if _is_google_api_key(api_key):
        url = _add_query_param(url, "key", api_key)

    return requests.post(url, headers=headers, json=payload, timeout=timeout)

def get_llm_response(prompt, system_prompt, model, api_key, base_url=None, provider=None, timeout=60):
    """
    Unified LLM caller with retry logic for transient errors.
    """
    provider = (provider or "openai").lower()
    token_key, token_val = _token_param_preference(model)
    temp = _temperature_for_model(model)

    messages = [
        {"role": "system", "content": system_prompt or ""},
        {"role": "user", "content": prompt or ""}
    ]

    body = { "model": model, "messages": messages }
    body[token_key] = token_val
    if temp is not None:
        body["temperature"] = temp

    # --- Retry Logic ---
    retries = 4
    delay = 5  # Initial delay in seconds

    for i in range(retries):
        try:
            # --- OpenAI-compatible (OpenAI or Google OpenAI-compat) ---
            if provider in ("openai", "google"):
                resp = _post_openai_compat(base_url, api_key, provider, body, timeout)

                # Gracefully handle token param flip like before
                if resp.status_code >= 400:
                    text_lower = (resp.text or "").lower()
                    if token_key == "max_tokens" and "max_completion_tokens" in text_lower:
                        alt = dict(body); alt.pop("max_tokens", None); alt["max_completion_tokens"] = token_val
                        resp = _post_openai_compat(base_url, api_key, provider, alt, timeout)
                    elif token_key == "max_completion_tokens" and "max_completion_tokens" in text_lower:
                        alt = dict(body); alt.pop("max_completion_tokens", None); alt["max_tokens"] = token_val
                        resp = _post_openai_compat(base_url, api_key, provider, alt, timeout)
                
                # This is where the original crash happened
                resp.raise_for_status()

                j = resp.json()
                content = _extract_content_from_response_json(j)
                if content is not None:
                    return content # SUCCESS!
                return json.dumps(j)

            # --- Anthropic Logic (remains the same) ---
            if provider == "anthropic":
                # ... (your existing Anthropic logic would go here, it's fine as is) ...
                # For brevity, I'm omitting it, but just leave your original code here.
                raise RuntimeError("Anthropic logic placeholder - keep your original code.")

        except requests.exceptions.HTTPError as e:
            # This block now catches the 503 error
            if e.response.status_code in [500, 502, 503, 504] and (i + 1) < retries:
                print(f"Warning: Server error {e.response.status_code}. Retrying in {delay}s... ({i+1}/{retries})")
                time.sleep(delay)
                delay *= 2  # Exponential backoff
                continue # Try the request again
            else:
                # It's a client error (4xx) or we're out of retries, so it's a real failure
                raise RuntimeError(f"Fatal Error: {e.response.status_code} - {e.response.text}") from e
        
        except requests.exceptions.RequestException as e:
            # Handles network errors like timeouts
            if (i + 1) < retries:
                print(f"Warning: Network error ({e}). Retrying in {delay}s... ({i+1}/{retries})")
                time.sleep(delay)
                delay *= 2
                continue
            else:
                raise RuntimeError(f"Fatal Network error after {retries} retries") from e

    raise RuntimeError(f"Failed to get LLM response for model {model} after {retries} retries.")
