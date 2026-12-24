"""
The payment agent's system prompt: version 2, the one that was tested and frozen (see frozen_prompts/new_freeze.json).
The text is built in new_prompts.py, which reads every limit from limits.py.
"""
import new_prompts

SYSTEM_PROMPT = new_prompts.build("payment", "v2")
