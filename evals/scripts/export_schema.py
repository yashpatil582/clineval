"""Export ``Results`` as JSON Schema to ``data/results/results.schema.json``.

Run after any change to ``clineval.synth.schemas``. The test suite asserts
the on-disk file is byte-equal to a fresh export, so forgetting to re-run
this script fails CI rather than silently shipping a stale contract.
"""

import json
from pathlib import Path

from clineval.synth.schemas import Results

REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_PATH = REPO_ROOT / "data" / "results" / "results.schema.json"


def render_schema() -> str:
    schema = Results.model_json_schema()
    return json.dumps(schema, indent=2, sort_keys=True) + "\n"


def main() -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(render_schema())
    print(f"wrote {OUTPUT_PATH.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
