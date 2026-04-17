# LLM Experiment

This repository contains a cleaned-up snapshot of an older multi-agent LLM experiment.


### Phase 1

The original single-environment experiment appears to have started with the core files in `deployable_code/`:

- `deployable_code/agent.py`
- `deployable_code/llm_client.py`
- `deployable_code/orchestrator.py`
- `deployable_code/config.json`
- `deployable_code/test_api.py`

Possible later-or-adjacent Phase 1 variants that were present in the same area:

- `deployable_code/old_agent.py`
- `deployable_code/orchestrator-dualvm.py`

### Phase 2

The second clear phase is the `conscious/` variant, preserved here in `Phase2/conscious/`:

- `Phase2/conscious/agent.py`
- `Phase2/conscious/llm_client.py`
- `Phase2/conscious/orchestrator.py`
- `Phase2/conscious/test_api.py`

These files are byte-for-byte aligned with the copies under `deployable_code/conscious/`.

## Redaction notes

- Real API keys were replaced with `<REDACTED_...>` placeholders.
- Local user details, absolute home-directory paths, private LAN IPs, SSH material, and runtime dumps were removed or replaced with sanitized placeholders.
- This repo intentionally keeps the code structure while dropping environment-specific artifacts that should not be published.
