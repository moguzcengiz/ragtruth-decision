"""The fixed prompt around the state and schema. No vLLM imports (the parity test uses it).

Default: Gemma 4's native turns, as gemma_template.py trains with.
Override with decision_prompt.json next to joint_head_config.json, or $DECISION_PROMPT (a path):
  {"prefix": "...{system}...", "suffix": "..."}   ({system} = Clef's SYSTEM_PROMPT)
"""
import json
import os
from pathlib import Path

GEMMA = {
    "prefix": "<bos><|turn>system\n{system}<turn|>\n<|turn>user\nSTATE:\n",
    "suffix": "\n<turn|>\n<|turn>model\nJOINT SCHEMA DECISIONS:",
}
FILE = "decision_prompt.json"


def load_prompt(model_dir: str, system_prompt: str) -> tuple[str, str]:
    path = os.environ.get("DECISION_PROMPT") or Path(model_dir) / FILE
    config = json.loads(Path(path).read_text()) if Path(path).is_file() else GEMMA
    return config["prefix"].format(system=system_prompt), config["suffix"]
