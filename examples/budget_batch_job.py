"""Budget an offline job: what would these prompts cost on demand vs. through a batch API?

Each line of the JSONL file is an object with a "prompt" and an optional
"max_output_tokens" (the worst case you are willing to pay for).

    python examples/budget_batch_job.py examples/prompts.jsonl
    python examples/budget_batch_job.py examples/prompts.jsonl -m claude-haiku-5-5 -o 300
"""

from __future__ import annotations

import argparse
import json
from decimal import Decimal
from pathlib import Path

from llm_cost import UnknownModelError, estimate_cost, estimate_tokens

DEFAULT_MODELS = ["claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"]


def load_requests(path: Path, default_output: int) -> list[tuple[int, int]]:
    """Return (input tokens, output tokens) for every request in the file."""
    requests = []
    # Split on "\n" only: splitlines() would also break on U+2028 inside JSON strings.
    for lineno, line in enumerate(path.read_text(encoding="utf-8").split("\n"), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{lineno}: invalid JSON: {exc.msg}") from None
        if not isinstance(record, dict) or not isinstance(record.get("prompt"), str):
            raise ValueError(f"{path}:{lineno}: expected an object with a 'prompt' string")
        output = record.get("max_output_tokens", default_output)
        if isinstance(output, bool) or not isinstance(output, int) or output < 0:
            raise ValueError(f"{path}:{lineno}: 'max_output_tokens' must be a non-negative integer")
        requests.append((estimate_tokens(record["prompt"]), output))
    return requests


def budget(requests: list[tuple[int, int]], model: str, batch: bool) -> Decimal:
    return sum((estimate_cost(model, i, o, batch=batch).total for i, o in requests), Decimal(0))


def _non_negative(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must not be negative")
    return number


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("file", type=Path)
    parser.add_argument("-m", "--model", action="append", help="model to price (repeatable)")
    parser.add_argument("-o", "--output-tokens", type=_non_negative, default=500)
    args = parser.parse_args(argv)
    models = args.model or DEFAULT_MODELS

    try:
        requests = load_requests(args.file, args.output_tokens)
        rows = [(m, budget(requests, m, False), budget(requests, m, True)) for m in models]
    except (OSError, ValueError, UnknownModelError) as exc:
        parser.exit(1, f"error: {exc}\n")
    total_in = sum(i for i, _ in requests)
    total_out = sum(o for _, o in requests)
    print(f"{len(requests)} requests, ~{total_in:,} input / {total_out:,} output tokens\n")
    print(f"{'model':<20}{'on demand':>12}{'batch':>12}")
    for model, on_demand, batch in rows:
        print(f"{model:<20}{f'${on_demand:,.4f}':>12}{f'${batch:,.4f}':>12}")


if __name__ == "__main__":
    main()
