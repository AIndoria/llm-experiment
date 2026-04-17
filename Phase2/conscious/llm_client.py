# llm_client.py
import time
import json
import requests
from urllib.parse import urljoin

def get_llm_response(prompt, system_prompt, model, api_key, base_url=None, provider=None, timeout=60):
    """
    Unified LLM caller with retry logic for OpenAI-compatible, Anthropic, and OpenRouter APIs.
    """
    provider = (provider or "openai").lower()
    retries = 4
    delay = 5

    # --- Header setup ---
    headers = {"Content-Type": "application/json"}
    if provider == "anthropic":
        headers["x-api-key"] = api_key
        headers["anthropic-version"] = "2023-06-01"
    else: # OpenAI-compatible (OpenAI, Google via compat layer, OpenRouter)
        headers["Authorization"] = f"Bearer {api_key}"
        # Add extra headers specifically for OpenRouter
        if base_url and "openrouter" in base_url:
            headers["HTTP-Referer"] = "http://localhost:3000" # Placeholder, as required
            headers["X-Title"] = "AI Sandbox Experiment"

    # --- Body setup ---
    body = {
        "model": model,
        "max_tokens": 4096, # A generous limit
        "messages": [
            # Anthropic requires system prompt outside messages, but this format is compatible with both.
            # OpenAI-compat handles system role in messages. Anthropic client logic will move it.
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt}
        ]
    }
    # Per Claude 4.5 docs, use temperature OR top_p. We'll stick to temperature.
    body["temperature"] = 0.7

    # Anthropic uses 'system' param outside of 'messages'
    if provider == "anthropic":
        body["system"] = body["messages"].pop(0)["content"]


    # --- URL setup ---
    if provider == "anthropic":
        url = urljoin(base_url, "messages")
    else: # OpenAI-compatible
        url = urljoin(base_url, "chat/completions")


    # --- Main retry loop ---
    for i in range(retries):
        try:
            response = requests.post(url, headers=headers, json=body, timeout=timeout)

            # Handle server-side errors with a retry
            if response.status_code >= 500 and (i + 1) < retries:
                print(f"Warning: Server error {response.status_code}. Retrying in {delay}s...")
                time.sleep(delay)
                delay *= 2
                continue

            response.raise_for_status() # Raise HTTPError for 4xx client errors
            j = response.json()

            # --- Extract content based on provider response format ---
            content = None
            if provider == "anthropic":
                if j.get("content") and isinstance(j["content"], list):
                    content = j["content"][0].get("text")
            else: # OpenAI-compatible
                if j.get("choices") and isinstance(j["choices"], list) and j["choices"]:
                    message = j["choices"][0].get("message")
                    if message:
                        content = message.get("content")

            if content:
                return content.strip()
            else:
                # If we got a successful response but couldn't parse it, that's an error.
                raise ValueError(f"Could not extract content from response: {json.dumps(j)}")

        except (requests.RequestException, ValueError) as e:
            # Handle network errors or parsing errors
            if (i + 1) < retries:
                print(f"Warning: Request failed ({e}). Retrying in {delay}s...")
                time.sleep(delay)
                delay *= 2
            else:
                # If we run out of retries, raise a final error.
                raise RuntimeError(f"Fatal Error: Failed to get LLM response for model '{model}' after {retries} retries.") from e

    raise RuntimeError(f"Failed to get LLM response for model {model} after {retries} retries.")
