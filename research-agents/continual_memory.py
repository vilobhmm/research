"""Evaluate a bounded-memory agent on sequential classification tasks.

Run `python3 continual_memory.py --demo` or provide JSONL on stdin.
Each event has a string key and a string label. The agent predicts from
past feedback before seeing the current label. --test runs unit tests.

This is a synthetic exact-key memory baseline, not a language model or
an estimate of generalization to unseen keys.
"""
import argparse
from collections import OrderedDict
import json
import sys
import unittest


class MemoryAgent:
    """Remember the latest observed label for up to capacity keys."""

    def __init__(self, capacity):
        if not isinstance(capacity, int) or isinstance(capacity, bool) or capacity < 0:
            raise ValueError("capacity must be a nonnegative integer")
        self.capacity = capacity
        self.memory = OrderedDict()

    def predict(self, key):
        if key not in self.memory:
            return None
        self.memory.move_to_end(key)
        return self.memory[key]

    def observe(self, key, label):
        if not self.capacity:
            return
        self.memory[key] = label
        self.memory.move_to_end(key)
        while len(self.memory) > self.capacity:
            self.memory.popitem(last=False)

    def reset(self):
        self.memory.clear()


def evaluate(events, capacity, reset_at=()):
    """Score before updating. Reset indices refer to zero-based event positions."""
    agent = MemoryAgent(capacity)
    resets = set(reset_at)
    if any(type(i) is not int or i < 0 for i in resets):
        raise ValueError("reset positions must be nonnegative integers")
    correct = hits = total = 0
    for index, event in enumerate(events):
        if not isinstance(event, dict) or any(
            not isinstance(event.get(k), str) or not event[k] for k in ("key", "label")
        ):
            raise ValueError(f"event {index} needs nonempty key and label strings")
        if index in resets:
            agent.reset()
        prediction = agent.predict(event["key"])
        hits += prediction is not None
        correct += prediction == event["label"]
        total += 1
        agent.observe(event["key"], event["label"])
    return {"capacity": capacity, "events": total, "correct": correct,
            "memory_hits": hits, "accuracy": correct / total if total else None,
            "stored_keys": len(agent.memory)}


def demo():
    pairs = [("a", "red"), ("b", "blue"), ("a", "red"), ("c", "green"),
             ("b", "blue"), ("a", "yellow"), ("a", "yellow"), ("b", "blue")]
    return [{"key": key, "label": label} for key, label in pairs]


class MemoryTests(unittest.TestCase):
    def test_predict_before_observe(self):
        result = evaluate([{"key": "a", "label": "x"}] * 2, 1)
        self.assertEqual(result["correct"], 1)
        self.assertEqual(result["memory_hits"], 1)

    def test_eviction_and_reset(self):
        events = [{"key": k, "label": k} for k in "ababa"]
        self.assertEqual(evaluate(events, 1)["correct"], 0)
        self.assertEqual(evaluate(events, 2)["correct"], 3)
        self.assertEqual(evaluate(events, 2, [2])["correct"], 1)

    def test_changed_label(self):
        events = [{"key": "a", "label": x} for x in "xyy"]
        self.assertEqual(evaluate(events, 1)["correct"], 1)

    def test_empty_and_invalid(self):
        self.assertIsNone(evaluate([], 0)["accuracy"])
        with self.assertRaises(ValueError):
            MemoryAgent(-1)
        with self.assertRaises(ValueError):
            evaluate([{"key": "x"}], 1)
        with self.assertRaises(ValueError):
            evaluate([], 1, [-1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--capacities", default="0,1,3")
    parser.add_argument("--reset-at", default="", help="comma-separated zero-based event indices")
    args = parser.parse_args()
    if args.test:
        unittest.main(argv=[sys.argv[0]])
        return
    try:
        events = demo() if args.demo else [json.loads(line) for line in sys.stdin if line.strip()]
        capacities = [int(x) for x in args.capacities.split(",")]
        resets = [int(x) for x in args.reset_at.split(",") if x]
        print(json.dumps([evaluate(events, c, resets) for c in capacities], indent=2))
    except (ValueError, TypeError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
