# test_api.py
import json
import os
from llm_client import get_llm_response

def test_connections():
    config_path = "config.json"
    if not os.path.exists(config_path):
        print(f"FATAL: Configuration file not found at '{config_path}'.")
        return

    try:
        with open(config_path, "r") as f:
            config = json.load(f)
            print(f"DEBUG: Config loaded: {config}")
    except json.JSONDecodeError:
        print(f"FATAL: Could not parse '{config_path}'.")
        return

    agents = config.get("agents", [])
    if not agents:
        print("FATAL: No agents found in config.json.")
        return

    print("--- Starting API Connection Tests ---")
    all_tests_passed = True

    for agent in agents:
        name = agent.get("name", "unknown")
        provider = agent.get("provider")
        test_model = agent.get("scribe_model")
        api_key = agent.get("api_key")
        base_url = agent.get("base_url")

        print(f"\n[Testing: {name} (Provider: {provider})]")

        # basic validation
        if not provider:
            print("  -> ❌ FAILED: Missing 'provider' field.")
            all_tests_passed = False
            continue
        missing = []
        if not test_model:
            missing.append("scribe_model")
        if not api_key:
            missing.append("api_key")
        # gemini/google and other non-official openai endpoints should include base_url (unless you have a proxy)
        if provider.lower() in ("google", "anthropic") and not base_url:
            missing.append("base_url")

        if missing:
            print(f"  -> ❌ FAILED: Missing required fields: {', '.join(missing)}")
            all_tests_passed = False
            continue

        try:
            resp = get_llm_response(
                prompt="Hello! Test.",
                system_prompt="Respond with OK.",
                model=test_model,
                api_key=api_key,
                base_url=base_url,
                provider=provider,
                timeout=30,
            )
            # success if we get a non-empty reply (and not an Error string)
            if resp and not str(resp).lower().startswith("error"):
                display = resp if len(resp) <= 140 else resp[:140] + "..."
                print(f"  -> ✅ SUCCESS: Received response: '{display}'")
            else:
                print(f"  -> ❌ FAILED: Received an error or empty response: {resp}")
                all_tests_passed = False
        except Exception as e:
            print(f"  -> ❌ FAILED: Error communicating with model '{test_model}': {e}")
            all_tests_passed = False

    print("\n--- All Tests Complete ---")
    if all_tests_passed:
        print("🎉 All API connections are working correctly.")
    else:
        print("🔥 Some API connections failed. Please check config and network.")

if __name__ == "__main__":
    test_connections()
