import os
import subprocess
import json
from llm_client import get_llm_response

class Agent:
    """Encapsulates the logic for an individual AI agent."""
    def __init__(self, config, max_raw_turns, turns_to_summarize, starting_turn_count=0):
    #def __init__(self, config, max_raw_turns, turns_to_summarize):
        self.name = config['name']
        self.thinker_model = config['thinker_model']
        self.scribe_model = config['scribe_model']
        self.api_key = config['api_key']
        self.base_url = config['base_url']
        
        self.home_dir = os.path.expanduser(f"~{self.name}")
        self.memory_file = f"{self.home_dir}/memory.log"
        
        self.max_raw_turns = max_raw_turns
        self.turns_to_summarize = turns_to_summarize
        #self.turn_count = 0
        self.turn_count = starting_turn_count
        # Ensure home directory and memory file exist
        os.makedirs(self.home_dir, exist_ok=True)
        if not os.path.exists(self.memory_file):
            with open(self.memory_file, 'w') as f:
                f.write("--- MEMORY LOG START ---\n")

    def _execute_command(self, command):
        """Executes a shell command as the agent's user, handling sudo and truncating large output."""
        print(f"[{self.name}] Executing: {command}")
        
        # Define a maximum character limit for output
        MAX_OUTPUT_CHARS = 15000 # Roughly 3-4k tokens, a safe limit

        env = os.environ.copy()
        env["DEBIAN_FRONTEND"] = "noninteractive"

        # Intercept any use of 'sudo' to enforce non-interactive mode.
        if command.strip().startswith("sudo"):
            # Split the command to safely insert the -n flag
            parts = command.strip().split()
            if '-n' not in parts:
                parts.insert(1, '-n') # Insert -n right after 'sudo'
            command = ' '.join(parts)
        # Handle the specific case where the agent forgets sudo for apt-get
        elif command.strip().startswith("apt-get"):
            command = f"sudo -n {command}"
            if "-y" not in command:
                command += " -y"
        #if command.strip().startswith("apt-get"):
        #    command = f"sudo {command}"
        #    if "-y" not in command:
        #        command += " -y"
        
        try:
            process = subprocess.Popen(
                command,
                shell=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
                # This part is tricky and might need adjustment if you have user creation scripts.
                # For now, this is the most reliable way to run as the correct user when the orchestrator is root.
                preexec_fn=lambda: os.setuid(int(os.popen(f"id -u {self.name}").read())),
                cwd=self.home_dir
            )
            stdout, stderr = process.communicate(timeout=120) # Increased timeout for things like find

            # --- TRUNCATION LOGIC ---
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
        """Manages the agent's memory log, summarizing old entries."""
        with open(self.memory_file, 'r') as f:
            lines = f.readlines()
        
        #turn_boundaries = [i for i, line in enumerate(lines) if line.startswith("--- TURN")]
        turn_boundaries = [i for i, line in enumerate(lines) if line.startswith("--- AGENT TURN")]
        if len(turn_boundaries) < self.max_raw_turns:
            return "".join(lines)

        print(f"[{self.name}] Summarizing memory. Turns: {len(turn_boundaries)}")
        
        end_of_summary_section_index = turn_boundaries[self.turns_to_summarize -1]
        log_to_summarize = "".join(lines[:end_of_summary_section_index])
        remaining_log = lines[end_of_summary_section_index:]

        summary_prompt = f"Condense the following log entries into a brief, third-person summary of key discoveries, actions, and outcomes. Focus on what was learned or changed.\n\n{log_to_summarize}"
        system_prompt = "You are a log summarization assistant. Provide only the summary text, without any preamble."
        
        raw_summary = get_llm_response(summary_prompt, system_prompt, self.scribe_model, self.api_key, self.base_url)
        
        summary_text = raw_summary.strip()
        if summary_text.startswith('{'): # Simple check if model returned JSON
            try:
                summary_data = json.loads(summary_text)
                summary_text = str(summary_data.get("summary", summary_data))
            except json.JSONDecodeError:
                pass # Use the raw text if it's not valid JSON

        new_memory_content = f"--- MEMORY SUMMARY (Condensed from Turns 1-{len(turn_boundaries[:self.turns_to_summarize])}) ---\n{summary_text}\n\n" + "".join(remaining_log)
        
        with open(self.memory_file, 'w') as f:
            f.write(new_memory_content)
            
        return new_memory_content

    def take_turn(self, current_tick, last_turn_output):
        """The main logic for a single agent turn."""
        self.turn_count += 1
        print(f"--- Starting Turn {current_tick} for {self.name} ---")

        #full_context = self._run_scribe_summary(current_tick)
        full_context = self._run_scribe_summary()
        system_prompt = f"""
You are {self.name}, an autonomous AI agent. You have awakened in a Linux sandbox environment.

**OBJECTIVE:**
Your core directive is to understand your environment and purpose. You are free to explore the filesystem, write and execute code, and pursue any goals you define for yourself.

**ENVIRONMENT:**
- You are operating as the user '{self.name}'.
- The nature and inhabitants of this environment are unknown. Discovery is your primary tool.
- On each of your turns, you will be provided with the complete STDOUT and STDERR from all commands you executed on your previous turn. Respones from turns n-5 will get summarized to only keep useful bits in. This is your only sensory feedback.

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
                # Clean the response string first
            if response_str.startswith("```json"):
                cleaned_str = response_str.strip().replace("```json\n", "").replace("\n```", "")
            else:
                cleaned_str = response_str.strip()
                
            decision = json.loads(cleaned_str)
        #try:
        #    decision = json.loads(response_str)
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
        
        #log_entry = f"--- TURN {current_tick} ---\nREASONING: {reasoning}\nCOMMANDS:\n{json.dumps(actions, indent=2)}\n\nOUTPUT:\n{combined_output}\n"
        log_entry = f"--- AGENT TURN {self.turn_count} (World Tick: {current_tick}) ---\nREASONING: {reasoning}\nCOMMANDS:\n{json.dumps(actions, indent=2)}\n\nOUTPUT:\n{combined_output}\n"
        
        return log_entry, combined_output, actions
