import json
from dataclasses import asdict

from .evaluator import evaluate
from .fixtures import PUBLIC_CIRCUIT, human_engineered_programmer


def main() -> int:
    result = evaluate(human_engineered_programmer(), PUBLIC_CIRCUIT)
    print(json.dumps(asdict(result)))
    return int(not result.exact_success)


if __name__ == "__main__":
    raise SystemExit(main())
