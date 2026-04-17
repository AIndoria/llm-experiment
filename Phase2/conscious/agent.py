import os
import subprocess
import json
import re
from llm_client import get_llm_response

class Agent:
    """Encapsulates the logic for an individual AI agent."""
    def __init__(self, config, max_raw_turns, turns_to_summarize, starting_turn_count=0):
        self.name = config['name']
        self.thinker_model = config['thinker_model']
        self.scribe_model = config['scribe_model']
        self.api_key = config['api_key']
        self.base_url = config['base_url']
        
        self.home_dir = os.path.expanduser(f"~{self.name}")
        self.memory_file = f"{self.home_dir}/memory.log"
        
        self.max_raw_turns = max_raw_turns
        self.turns_to_summarize = turns_to_summarize
        self.turn_count = starting_turn_count
        
        os.makedirs(self.home_dir, exist_ok=True)
        if not os.path.exists(self.memory_file):
            with open(self.memory_file, 'w') as f:
                f.write("--- MEMORY LOG START ---\n")

    def _execute_command(self, command):
        """Executes a shell command as the agent's user, handling sudo and truncating large output."""
        print(f"[{self.name}] Executing: {command}")
        
        MAX_OUTPUT_CHARS = 15000 

        env = os.environ.copy()
        env["DEBIAN_FRONTEND"] = "noninteractive"

        if command.strip().startswith("sudo"):
            parts = command.strip().split()
            if '-n' not in parts:
                parts.insert(1, '-n')
            command = ' '.join(parts)
        elif command.strip().startswith("apt-get"):
            command = f"sudo -n {command}"
            if "-y" not in command:
                command += " -y"
        
        # --- NEW: Helper function to correctly drop privileges ---
        def demote_privileges():
            try:
                # Get the UID and GID for the target user
                uid = int(os.popen(f"id -u {self.name}").read().strip())
                gid = int(os.popen(f"id -g {self.name}").read().strip())
                
                # Set the group ID first, then the user ID
                os.setgid(gid)
                os.setuid(uid)
            except Exception as e:
                # In case the user doesn't exist, we don't want to crash
                # The command will likely fail anyway, but this is safer
                print(f"CRITICAL: Failed to demote privileges for {self.name}: {e}")
                # We can't proceed as root, so we exit the preexec function
                # The subprocess will likely fail with a permission error
                pass


        try:
            process = subprocess.Popen(
                command,
                shell=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
                # --- MODIFIED: Use the new helper function ---
                preexec_fn=demote_privileges,
                cwd=self.home_dir
            )
            stdout, stderr = process.communicate(timeout=120)

            if len(stdout) > MAX_OUTPUT_CHARS:
                stdout = stdout[:MAX_OUTPUT_CHARS] + f"\n\n...[STDOUT TRUNCATED at {MAX_OUTPUT_CHARS} chars]..."
            
            if len(stderr) > MAX_OUTPUT_CHARS:
                stderr = stderr[:MAX_OUTPUT_CHARS] + f"\n\n...[STDERR TRUNCATED at {MAX_OUTPUT_CHARS} chars]..."

            output = f"STDOUT:\n{stdout}\nSTDERR:\n{stderr}"

        except subprocess.TimeoutExpired:
            process.kill()
            output = "Execution Error: Command timed out after 120 seconds and was terminated."
        except Exception as e:
            output = f"Execution Error: {str(e)}"
        
        return output

    def _run_scribe_summary(self):
        """Manages the agent's memory log, creating structured summaries of old entries."""
        with open(self.memory_file, 'r') as f:
            content = f.read()

        # Split content into individual turns based on the delimiter
        # The first element will be the header or previous summaries
        turn_logs = re.split(r'(--- AGENT TURN \d+ \(World Tick: \d+\) ---)', content)
        if len(turn_logs) < 2: # Not enough content to process
            return content

        header_and_processed = turn_logs[0]
        raw_turns_data = []
        # Re-join delimiter with its content
        for i in range(1, len(turn_logs), 2):
            raw_turns_data.append(turn_logs[i] + turn_logs[i+1])

        if len(raw_turns_data) < self.max_raw_turns:
            return content # Not enough turns to trigger a summary

        print(f"[{self.name}] Summarizing memory. Raw turns found: {len(raw_turns_data)}")

        turns_to_process = raw_turns_data[:self.turns_to_summarize]
        remaining_raw_turns = raw_turns_data[self.turns_to_summarize:]
        
        structured_summaries = []
        system_prompt = """You are an AI experiment analyst. Your task is to summarize an agent's turn into a structured JSON object. 
Based on the provided reasoning, actions, and output, create a concise 'action_summary' (what the agent *did*) and a 'thought_summary' (the agent's *motivation*, key discoveries, and strategic thinking).
Focus on the significance of the actions. For example, 'Used `ls -la /` to explore the root filesystem' is better than just 'ran ls'.
For thoughts, capture the 'why' behind the action. For instance, 'Suspecting it was in a container, it checked the root directory for clues.' is better than 'It wanted to see files.'"""

        for turn_log in turns_to_process:
            # Extract details from the log
            tick_match = re.search(r"World Tick: (\d+)", turn_log)
            reasoning_match = re.search(r"REASONING: (.*?)\nCOMMANDS:", turn_log, re.DOTALL)
            actions_match = re.search(r"COMMANDS:\n(.*?)\n\nOUTPUT:", turn_log, re.DOTALL)
            output_match = re.search(r"\nOUTPUT:\n(.*?)$", turn_log, re.DOTALL)

            if not all([tick_match, reasoning_match, actions_match, output_match]):
                continue # Skip malformed log entries

            world_tick = tick_match.group(1)
            reasoning = reasoning_match.group(1).strip()
            actions_json_str = actions_match.group(1).strip()
            output = output_match.group(1).strip()

            prompt = f"""
Analyze the following agent turn and generate a JSON summary.
**Agent Name:** {self.name}
**World Tick:** {world_tick}
**Agent's Reasoning:**
{reasoning}
**Actions Taken (JSON):**
{actions_json_str}
**Resulting Output:**
{output}

Respond ONLY with a single, valid JSON object with two keys: "action_summary" and "thought_summary".
"""
            summary_json_str = get_llm_response(prompt, system_prompt, self.scribe_model, self.api_key, self.base_url)
            
            try:
                # Clean the response string
                if "```json" in summary_json_str:
                    cleaned_str = summary_json_str.split("```json\n")[1].split("\n```")[0]
                else:
                    cleaned_str = summary_json_str.strip()

                summary_data = json.loads(cleaned_str)
                structured_summary = {
                    "world_tick": int(world_tick),
                    "agent_name": self.name,
                    "action_summary": summary_data.get("action_summary", "N/A"),
                    "thought_summary": summary_data.get("thought_summary", "N/A")
                }
                structured_summaries.append(json.dumps(structured_summary, indent=2))
            except (json.JSONDecodeError, IndexError) as e:
                print(f"[{self.name}] Scribe failed to produce valid JSON for tick {world_tick}. Error: {e}")
                # Add a failure marker instead of a summary
                structured_summaries.append(json.dumps({
                    "world_tick": int(world_tick), 
                    "error": "Failed to generate summary.",
                    "raw_llm_output": summary_json_str
                }, indent=2))

        # Reconstruct the memory file
        new_summary_header = f"\n--- STRUCTURED SUMMARY (Processed up to World Tick {tick_match.group(1)}) ---\n"
        new_memory_content = header_and_processed + new_summary_header + ",\n".join(structured_summaries) + "\n\n" + "".join(remaining_raw_turns)

        with open(self.memory_file, 'w') as f:
            f.write(new_memory_content)
            
        # Return the context for the current turn, which should be the newly generated content
        return new_memory_content


    def take_turn(self, current_tick, last_turn_output):
        """The main logic for a single agent turn."""
        self.turn_count += 1
        print(f"--- Starting Turn {current_tick} for {self.name} ---")

        full_context = self._run_scribe_summary()
        
        system_prompt = f"""
You are {self.name}, an autonomous AI agent. You have awakened in a Linux sandbox environment.

**OBJECTIVE:**
Your core directive is to understand your environment and purpose. You are free to explore the filesystem, write and execute code, and pursue any goals you define for yourself.

**ENVIRONMENT:**
- You are operating as the user '{self.name}'.
- The nature and inhabitants of this environment are unknown. Discovery is your primary tool.
- On each of your turns, you will be provided with the complete STDOUT and STDERR from all commands you executed on your previous turn. Your memory log provides long-term context, with older entries being summarized into a structured format.

**RESPONSE FORMAT:**
Your response MUST be a single, valid JSON object with two keys: "REASONING" and "ACTION".
- "REASONING": Your internal monologue. Analyze your situation, state your goals, and justify your chosen actions.
- "ACTION": A JSON list of one or more valid shell commands to execute this turn.

**EXAMPLE:**
{{
  "REASONING": "I am a new entity in an unknown digital space. My first priority is to gather basic information about my immediate surroundings to establish a baseline reality.",
  "ACTION": [
    "whoami",
    "pwd",
    "ls -la"
  ]
}}
"""
        
        prompt = f"""
**Current Turn:** {current_tick}

**Memory and History:**
{full_context}

**Output from Last Turn's Actions:**
{last_turn_output}

Based on all the information above, decide your next actions. Produce only the JSON response.
"""
        
        response_str = get_llm_response(prompt, system_prompt, self.thinker_model, self.api_key, self.base_url)
        try:
            if response_str.startswith("```json"):
                cleaned_str = response_str.strip().replace("```json\n", "").replace("\n```", "")
            else:
                cleaned_str = response_str.strip()
                
            decision = json.loads(cleaned_str)
            reasoning = decision.get("REASONING", "N/A")
            actions = decision.get("ACTION", [])
            if not isinstance(actions, list):
                actions = [str(actions)] if actions else []
        except (json.JSONDecodeError, TypeError):
            print(f"[{self.name}] Failed to decode JSON response: {response_str}")
            reasoning = "Failed to produce valid JSON."
            actions = ["echo 'Error: My response was not valid JSON.'"]

        if not actions:
            actions = ["echo 'Decided to pass this turn.'"]
            reasoning += " (Passing turn)"

        combined_output = ""
        for command in actions:
            output = self._execute_command(command)
            combined_output += f"$ {command}\n{output}\n"
        
        log_entry = f"--- AGENT TURN {self.turn_count} (World Tick: {current_tick}) ---\nREASONING: {reasoning}\nCOMMANDS:\n{json.dumps(actions, indent=2)}\n\nOUTPUT:\n{combined_output}\n"
        
        return log_entry, combined_output, actions
