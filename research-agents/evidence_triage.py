"""Evidence triage agent for research claims.

Run `python3 evidence_triage.py --demo` for an example, or pass a JSON
array of evidence records on stdin. Run tests with `--test`.

Records describe evidence supplied by the operator. The agent does not fetch
sources or verify claims. Scores prioritize human review and do not measure
truth. Required fields: claim, source, kind, stance. Optional boolean fields:
primary, held_out, cost_matched, replicated. Stance is supports, challenges,
or mixed. Kind is experiment, review, interview, or forecast.
"""
import argparse
import json
import sys
import unittest

KINDS = {"experiment", "review", "interview", "forecast"}
STANCES = {"supports", "challenges", "mixed"}
FLAGS = ("primary", "held_out", "cost_matched", "replicated")


def validate(record):
    if not isinstance(record, dict):
        raise ValueError("each record must be an object")
    for key in ("claim", "source", "kind", "stance"):
        if not isinstance(record.get(key), str) or not record[key].strip():
            raise ValueError(f"{key} must be a nonempty string")
    if record["kind"] not in KINDS or record["stance"] not in STANCES:
        raise ValueError("unknown kind or stance")
    for key in FLAGS:
        if key in record and not isinstance(record[key], bool):
            raise ValueError(f"{key} must be a boolean")


def review(record):
    """Return an explainable review priority and missing checks."""
    validate(record)
    missing = []
    if record["kind"] != "experiment":
        missing.append("seek an empirical test")
    for key in FLAGS:
        if not record.get(key, False):
            missing.append("check " + key.replace("_", " "))
    # Prioritize challenges and incomplete evidence for human examination.
    priority = len(missing) + (2 if record["stance"] == "challenges" else 0)
    return {"claim": record["claim"], "source": record["source"],
            "stance": record["stance"], "priority": priority, "next_checks": missing}


def triage(records):
    if not isinstance(records, list):
        raise ValueError("input must be a JSON array")
    results = [review(record) for record in records]
    return sorted(results, key=lambda item: (-item["priority"], item["claim"], item["source"]))


def demo():
    return [
        {"claim": "Memory improves adaptation", "source": "synthetic study A",
         "kind": "experiment", "stance": "supports", "primary": True,
         "held_out": True, "cost_matched": True, "replicated": False},
        {"claim": "Memory improves adaptation", "source": "synthetic interview B",
         "kind": "interview", "stance": "challenges"},
    ]


class TriageTests(unittest.TestCase):
    def test_priority_and_explanations(self):
        result = triage(demo())
        self.assertEqual(result[0]["source"], "synthetic interview B")
        self.assertIn("seek an empirical test", result[0]["next_checks"])
        self.assertEqual(result[1]["next_checks"], ["check replicated"])

    def test_validation(self):
        for invalid in ({}, {"claim": "x"}, dict(demo()[0], primary="yes")):
            with self.assertRaises(ValueError):
                review(invalid)
        with self.assertRaises(ValueError):
            triage({})

    def test_determinism(self):
        self.assertEqual(triage(demo()), triage(list(reversed(demo()))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--demo", action="store_true")
    mode.add_argument("--test", action="store_true")
    args = parser.parse_args()
    if args.test:
        unittest.main(argv=[sys.argv[0]])
        return
    try:
        records = demo() if args.demo else json.load(sys.stdin)
        print(json.dumps(triage(records), indent=2))
    except (ValueError, TypeError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
