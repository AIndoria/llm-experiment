# orchestrator.py (FINAL, RESILIENT VERSION)
import json
import time
import os
import requests
import argparse
from urllib.parse import urljoin
from agent import Agent

def log_externally(url, log_data):
    if not url: return
    try:
        log_url = urljoin(url, 'log')
        requests.post(log_url, json=log_data, timeout=10)
    except requests.RequestException as e:
        print(f"Warning: Failed to send log to external server. Error: {e}")

# --- NEW: Per-Agent State Management ---
def save_agent_state(agent_name, last_output):
    """Saves the last turn output for a specific agent."""
    state_file = f"state_{agent_name}.json"
    with open(state_file, 'w') as f:
        json.dump({"last_turn_output": last_output}, f)

def load_agent_state(agent_name):
    """Loads the last turn output for a specific agent."""
    state_file = f"state_{agent_name}.json"
    try:
        if os.path.exists(state_file):
            with open(state_file, 'r') as f:
                state = json.load(f)
                return state.get("last_turn_output")
    except (IOError, json.JSONDecodeError) as e:
        print(f"Warning: Could not load state from {state_file}. Error: {e}")
    return "This is the very first turn. No previous output."
# ----------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Run an orchestrator for a specific AI agent.")
    parser.add_argument('--agent', required=True, help="The name of the agent to run (must match config.json).")
    args = parser.parse_args()
    
    agent_name = args.agent
    print(f"--- Initializing Orchestrator for agent: {agent_name} ---")

    try:
        with open('config.json', 'r') as f: config = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError) as e:
        print(f"FATAL: Error with config.json: {e}"); return

    agent_config = next((agent for agent in config['agents'] if agent['name'] == agent_name), None)
    if not agent_config:
        print(f"FATAL: Agent '{agent_name}' not found in config.json."); return
    
    log_server_url = config.get("log_server_url")
    tick_server_url = urljoin(log_server_url, "/get-turn") if log_server_url else None
    if not tick_server_url:
        print("FATAL: log_server_url is not defined."); return

    agent = Agent(agent_config, config.get('max_raw_turns', 10), config.get('turns_to_summarize', 5))
    
    # --- MODIFIED: Load state from file ---
    last_turn_output = load_agent_state(agent_name)
    print(f"--- Starting Simulation Loop for {agent_name} ---")

    try:
        wait_time = 5; max_wait_time = 60
        while True:
            # ... (polling logic is unchanged) ...
            try:
                response = requests.post(tick_server_url, json={"agent_name": agent.name}, timeout=15)
                response.raise_for_status()
                turn_data = response.json()
            except requests.RequestException as e:
                print(f"Warning: Could not contact tick server ({e}). Retrying in {wait_time}s...")
                time.sleep(wait_time); wait_time = min(wait_time * 2, max_wait_time); continue

            if turn_data.get("proceed"):
                wait_time = 5
                world_tick = turn_data.get("world_tick")
                print(f"--- It's our turn! (World Tick: {world_tick}) ---")
                
                log_entry, turn_output, _ = agent.take_turn(world_tick, last_turn_output)
                
                # --- ATOMIC STATE UPDATE ---
                last_turn_output = turn_output
                save_agent_state(agent_name, last_turn_output) # Save state immediately after update
                # -------------------------

                with open(agent.memory_file, 'a') as f: f.write(log_entry)
                
                log_externally(log_server_url, {
                    "world_tick": world_tick, "agent_name": agent.name, "log_content": log_entry
                })
                print(f"--- Completed Turn {world_tick} for {agent.name}. Waiting for next turn signal. ---")
            else:
                # ... (waiting logic is unchanged) ...
                sleep_duration = turn_data.get('retry_after', wait_time)
                print(f"Not our turn. {turn_data.get('message', '')}. Waiting {sleep_duration}s.")
                time.sleep(sleep_duration)
                if 'retry_after' not in turn_data:
                    wait_time = min(wait_time * 2, max_wait_time)
    
    except KeyboardInterrupt:
        print(f"\n--- Simulation for {agent_name} stopped by user. Exiting. ---")
    except Exception as e:
        print(f"\n--- An unexpected error occurred in {agent_name}'s orchestrator: {e} ---")
        import traceback; traceback.print_exc()

if __name__ == "__main__":
    main()