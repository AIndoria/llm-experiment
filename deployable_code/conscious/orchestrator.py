import json
import time
import os
import requests # Import the requests library
from agent import Agent

def save_state(world_tick, agents, last_turn_outputs):
    """Saves the simulation state to a file."""
    state = {
        'world_tick': world_tick,
        'last_turn_outputs': last_turn_outputs,
        'agent_turn_counts': {agent.name: agent.turn_count for agent in agents}
    }
    with open('state.json', 'w') as f:
        json.dump(state, f, indent=2)
    print("--- Simulation state saved. ---")

def log_externally(url, log_data):
    """Sends a log entry to the external logging server."""
    if not url:
        return # Do nothing if URL is not configured
    try:
        requests.post(url, json=log_data, timeout=5)
        print(f"Successfully sent log to external server for turn {log_data.get('world_tick')}")
    except requests.RequestException as e:
        print(f"Warning: Failed to send log to external server. Error: {e}")

def determine_turn_delay(actions: list) -> int:
    """Calculates a delay based on the commands being run."""
    if not isinstance(actions, list):
        return 10  # Default to low cost if format is unexpected

    # Using sets for slightly faster lookups
    high_cost_commands = {'apt', 'apt-get', 'sudo', 'make', 'gcc', 'dpkg', 'git'}
    medium_cost_commands = {'touch', 'mkdir', 'mv', 'cp', 'rm', 'python', 'nano'}

    for command in actions:
        # Check if the command string is not empty
        if not command.strip():
            continue
        
        # Get the first word of the command, which is the program being executed
        program = command.strip().split()[0]
        
        if program in high_cost_commands:
            return 240  # High cost, exit immediately

    # If no high-cost commands were found, now check for medium-cost ones
    for command in actions:
        if not command.strip():
            continue
            
        program = command.strip().split()[0]
        
        if program in medium_cost_commands:
            return 45   # Medium cost, exit immediately

    return 10       # Default to low cost if no matches were found

def main():
    """Main function to run the multi-agent simulation."""
    print("--- Initializing Multi-Agent Orchestrator ---")

    # 1. Load Configuration
    try:
        with open('config.json', 'r') as f:
            config = json.load(f)
    except FileNotFoundError:
        print("FATAL: config.json not found. Please copy config.json.example and fill in your API keys.")
        return
    except json.JSONDecodeError:
        print("FATAL: config.json is not valid JSON.")
        return

    log_server_url = config.get("log_server_url", None)
    agent_configs = config.get('agents', [])
    max_raw_turns = config.get('max_raw_turns', 10)
    turns_to_summarize = config.get('turns_to_summarize', 5)
    # turn_delay = config.get('turn_delay_seconds', 240)

    if not agent_configs:
        print("FATAL: No agents defined in config.json.")
        return

    # 2. Initialize Agents
    # Pass the starting turn count directly to each agent's constructor
    # 2. Load state first
    if os.path.exists('state.json'):
        print("--- Found existing state.json, attempting to resume. ---")
        with open('state.json', 'r') as f:
            state = json.load(f)
        world_tick = state.get('world_tick', 0)
        last_turn_outputs = state.get('last_turn_outputs', {})
        agent_turn_counts = state.get('agent_turn_counts', {})
    else:
        print("--- No state.json found, starting a new simulation. ---")
        world_tick = 0
        last_turn_outputs = {conf['name']: "This is the very first turn. No previous output." for conf in agent_configs}
        agent_turn_counts = {}

    # 3. Initialize Agents with loaded turn counts
    agents = [Agent(conf, max_raw_turns, turns_to_summarize, agent_turn_counts.get(conf['name'], 0)) for conf in agent_configs]
    print(f"Initialized {len(agents)} agents: {[agent.name for agent in agents]}")
   # else:
    #    print("--- No state.json found, starting a new simulation. ---")
    #    world_tick = 0
    #    last_turn_outputs = {conf['name']: "This is the very first turn. No previous output." for conf in agent_configs}
    print("\n--- Starting Simulation Loop ---")
    try:
        while True:
            # Increment tick at the beginning of the loop
            world_tick += 1
            
            # Determine which agent's turn it is
            current_agent_index = (world_tick - 1) % len(agents)
            current_agent = agents[current_agent_index]
            
            # Agent takes its turn
            # This is the core action of the loop
            log_entry, turn_output, actions = current_agent.take_turn(world_tick, last_turn_outputs[current_agent.name])
            
            # --- ATOMIC STATE UPDATE ---
            # Update the outputs dictionary with the result of the turn that just happened
            last_turn_outputs[current_agent.name] = turn_output
            
            # Append the detailed log entry to the agent's memory file
            with open(current_agent.memory_file, 'a') as f:
                f.write(log_entry)
            
            # Send the log entry to the external server
            external_log_payload = {
                "world_tick": world_tick,
                "agent_name": current_agent.name,
                "log_content": log_entry
            }
            log_externally(log_server_url, external_log_payload)

            # Save the complete, consistent state AFTER all updates for this tick are done
            save_state(world_tick, agents, last_turn_outputs)

            # --- PACING AND OUTPUT ---
            # Check if a full cycle of all agents is complete
            if world_tick % len(agents) == 0:
                CYCLE_DELAY = 120 # 2 minutes
                print(f"--- Completed Full Cycle {world_tick // len(agents)}. Waiting for {CYCLE_DELAY} seconds. ---")
                time.sleep(CYCLE_DELAY)
            else:
                print(f"--- Completed Turn {world_tick} for {current_agent.name}. ---")

    except KeyboardInterrupt:
        print("\n--- Simulation stopped by user. Exiting. ---")
    except Exception as e:
        print(f"\n--- An unexpected error occurred: {e} ---")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    # Ensure the script is run with sufficient permissions to manage user processes
    if os.geteuid() != 0:
        print("Warning: This script should ideally be run as root to properly manage agent user processes.")
        # You might still proceed, but 'su' or user permissions could fail.
    
    main()

