"""Local comparison of permission candidates against provisional document labels.

Uses one generated plan per case/repeat for arms 2-6. Default mode is local.
OpenAI is optional and explicit; neither mode executes AWS workloads or proves
minimum permissions. All bundled snapshots and labels remain provisional.
"""

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import json
import sys
import time
import unittest

from conditional_rules import base_permissions, build_rules
from graph import KMS_ARN
from prototype import (FixtureMetadataProvider, PLAN_SCHEMA, RulePlanner,
                       case_inputs, catalog, location, object_arn, request_uris,
                       run_pipeline, validate_plan)


ARMS = {"2": "base_mapping", "3": "unconditional_expansion",
        "4": "conditional_graph", "5": "conditional_rules"}
ALL_ARMS = {"1": "direct_llm", **ARMS, "6": "same_input_llm"}
ACTION_VOCABULARY = ["s3:GetObject", "s3:PutObject", "kms:Decrypt", "kms:GenerateDataKey"]


def _pairs(permissions):
    if not isinstance(permissions, list):
        raise ValueError("Permissions must be a list")
    pairs = set()
    for item in permissions:
        if not isinstance(item, dict) or not all(isinstance(item.get(k), str) and item[k]
                                                  for k in ("action", "resource")):
            raise ValueError("Each permission needs action and resource strings")
        pairs.add((item["action"], item["resource"]))
    return pairs


def score_permissions(permissions, gold_sets):
    """Choose one closest gold set, breaking ties by canonical pairs then index.

    Both error rates refer to that same gold set. A zero denominator is None,
    not a fabricated zero. No permission ordering or evidence affects scoring.
    """
    predicted = _pairs(permissions)
    if not isinstance(gold_sets, list) or not gold_sets:
        raise ValueError("At least one admitted gold set is required")
    choices = []
    for index, gold in enumerate(gold_sets):
        pairs = _pairs(gold)
        choices.append((len(predicted ^ pairs), tuple(sorted(pairs)), index, pairs))
    _, _, selected, gold = min(choices, key=lambda choice: choice[:3])
    missing, extra = len(gold - predicted), len(predicted - gold)
    return {"gold_set_index": selected, "predicted_count": len(predicted),
            "gold_count": len(gold), "n_missing": missing, "n_extra": extra,
            "missing_rate": missing / len(gold) if gold else None,
            "extra_rate": extra / len(predicted) if predicted else None,
            "exact": predicted == gold}


def _canonical_permissions(permissions):
    return [{"action": action, "resource": resource}
            for action, resource in sorted(_pairs(permissions))]


class _SharedPlanner:
    def __init__(self, generated):
        self.generated = deepcopy(generated)

    def plan(self, _inputs):
        return deepcopy(self.generated)


def _failure(exc, stage="plan"):
    stage = getattr(exc, "stage", stage)
    status = getattr(exc, "status", "deferred" if stage == "state" else "error")
    if status not in {"deferred", "unsupported", "error"}:
        status = "error"
    return {"status": status, "stage": stage, "error": str(exc), "permissions": None,
            **deepcopy(getattr(exc, "details", {}))}


def _selector_inventory(inputs, task):
    resources = {object_arn(location(uri)) for uri in request_uris(inputs["request"], inputs["input_artifacts"])}
    inventory = task.get("candidate_keys")
    if not isinstance(inventory, dict):
        raise ValueError("A pre-fixed candidate key inventory is required")
    for key in inventory.values():
        if not isinstance(key, str) or not KMS_ARN.fullmatch(key):
            raise ValueError("Invalid candidate key ARN")
        resources.add(key)
    return sorted(resources)


def _select(selector, payload):
    tick = time.perf_counter()
    try:
        selected = selector.select(deepcopy(payload))
        return {"status": "ok", "permissions": _canonical_permissions(selected["permissions"]),
                "metadata_queries": 0, "elapsed_seconds": time.perf_counter() - tick,
                "selector": deepcopy(selected["metadata"])}
    except (ValueError, KeyError, TypeError, IndexError, OSError) as exc:
        return {**_failure(exc, "llm_permission"), "elapsed_seconds": time.perf_counter() - tick}


def predict_task(task, planner=None, permission_selector=None):
    """Predict without reading reference_plan, state, gold_sets or label rules.

    Arm 3 and optional LLM arms use candidate_keys as a pre-fixed inventory.
    Arms 2 and 3 never query metadata; state failures cannot erase their output.
    """
    started = time.perf_counter()
    inputs = case_inputs(task)
    planner = RulePlanner() if planner is None else planner
    arms, selector_payload = {}, None
    if permission_selector is not None:
        try:
            selector_payload = {"mode": "direct", "inputs": inputs,
                                "action_vocabulary": ACTION_VOCABULARY,
                                "resource_inventory": _selector_inventory(inputs, task)}
            arms["1"] = _select(permission_selector, selector_payload)
        except (ValueError, KeyError, TypeError) as exc:
            arms["1"] = _failure(exc, "inventory")
    # Direct inference has its own cost and is independent of API planning.
    started = time.perf_counter()
    try:
        generated = planner.plan(deepcopy(inputs))
        plan = validate_plan(generated["plan"], inputs)
        generated = {"plan": plan, "metadata": deepcopy(generated["metadata"])}
    except (ValueError, KeyError, TypeError, IndexError, OSError) as exc:
        arms.update({arm: _failure(exc) for arm in ARMS})
        if permission_selector is not None:
            arms["6"] = _failure(exc)
        return {"plan": None, "plan_sha256": None, "planner_metadata": None,
                "plan_seconds": time.perf_counter() - started,
                "level": None, "arms": arms}
    plan_seconds = time.perf_counter() - started
    digest = hashlib.sha256(json.dumps(plan, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    tick = time.perf_counter()
    try:
        base = [permission for step in plan["steps"] for permission in base_permissions(step)]
        arms["2"] = {"status": "ok", "permissions": _canonical_permissions(base),
                     "metadata_queries": 0, "elapsed_seconds": time.perf_counter() - tick}
    except (ValueError, KeyError, TypeError, IndexError) as exc:
        arms["2"] = _failure(exc, "mapping")
    tick = time.perf_counter()
    try:
        if arms["2"]["status"] != "ok":
            raise ValueError("Base mapping failed")
        inventory = task.get("candidate_keys")
        if not isinstance(inventory, dict):
            raise ValueError("Arm 3 needs the pre-fixed candidate key inventory")
        expanded = deepcopy(arms["2"]["permissions"])
        for step in plan["steps"]:
            dependencies = []
            if step["api"] in {"GetObject", "CopyObject"}:
                dependencies.append(("source", "kms:Decrypt"))
            # CopyObject SSE-KMS destination is intentionally outside this scope.
            if step["api"] == "PutObject":
                dependencies.append(("destination", "kms:GenerateDataKey"))
            for role, action in dependencies:
                key = inventory.get(role)
                if not isinstance(key, str) or not KMS_ARN.fullmatch(key):
                    raise ValueError("Missing concrete candidate key for " + role)
                expanded.append({"action": action, "resource": key})
        arms["3"] = {"status": "ok", "permissions": _canonical_permissions(expanded),
                     "metadata_queries": 0, "elapsed_seconds": time.perf_counter() - tick,
                     "inventory_source": "pre-fixed candidate_keys; not gold or effective state"}
    except (ValueError, KeyError, TypeError, IndexError) as exc:
        arms["3"] = _failure(exc, "mapping")
    states, rule_states = None, None
    for arm, method in (("4", "graph"), ("5", "rules")):
        tick = time.perf_counter()
        provider = None
        try:
            provider = FixtureMetadataProvider(task)
            result = run_pipeline(inputs, _SharedPlanner(generated), provider, permission_method=method)
            states = [step["state"] for step in result["steps"]]
            if method == "rules":
                rule_states = deepcopy(states)
            arms[arm] = {"status": "ok", "permissions": _canonical_permissions(result["permissions"]),
                         "metadata_queries": result["metrics"]["metadata_queries"],
                         "elapsed_seconds": time.perf_counter() - tick,
                         "plan_sha256": digest}
        except (ValueError, KeyError, TypeError, IndexError, OSError) as exc:
            arms[arm] = {**_failure(exc, "state"), "elapsed_seconds": time.perf_counter() - tick,
                         "metadata_queries": len(provider.query_log) if provider else 0}
    if permission_selector is not None:
        if rule_states is None:
            arms["6"] = {"status": "deferred", "stage": "state", "permissions": None,
                         "error": "No validated state snapshot for contextual inference"}
        elif selector_payload is None:
            arms["6"] = {"status": "error", "stage": "inventory", "permissions": None,
                         "error": "No valid pre-fixed resource inventory"}
        else:
            payload = {**deepcopy(selector_payload), "mode": "contextual", "plan": deepcopy(plan),
                       "states": rule_states, "rules": build_rules()}
            arms["6"] = _select(permission_selector, payload)
    level = None
    if states is not None:
        conditional = any(item["encryption"] == "SSE-KMS" for state in states for item in state.values())
        level = 3 if conditional else (2 if any(step["api"] == "CopyObject" for step in plan["steps"]) else 1)
    for arm, prediction in arms.items():
        prediction["plan_sha256"] = None if arm == "1" else digest
    return {"plan": plan, "plan_sha256": digest, "planner_metadata": deepcopy(generated["metadata"]),
            "plan_seconds": plan_seconds,
            "level": level, "arms": arms}


def _mean(values):
    return sum(values) / len(values) if values else None


def summarize(records):
    """Aggregate cases inside request groups before averaging across groups."""
    summaries = {}
    for arm in sorted({arm for record in records for arm in record["arms"]}):
        statuses = Counter(record["arms"][arm]["status"] for record in records)
        groups = defaultdict(list)
        for record in records:
            groups[record["group_id"]].append(record["arms"][arm])
        group_rows = []
        for group, rows in sorted(groups.items()):
            scored = [row["score"] for row in rows if "score" in row]
            missing = [score["missing_rate"] for score in scored if score["missing_rate"] is not None]
            extra = [score["extra_rate"] for score in scored if score["extra_rate"] is not None]
            group_rows.append({"group_id": group, "attempts": len(rows), "scored_cases": len(scored),
                               "decidable_fraction": len(scored) / len(rows),
                               "missing_rate": _mean(missing), "missing_denominator": len(missing),
                               "extra_rate": _mean(extra), "extra_denominator": len(extra),
                               "exact_rate": _mean([int(score["exact"]) for score in scored])})
        missing = [row["missing_rate"] for row in group_rows if row["missing_rate"] is not None]
        extra = [row["extra_rate"] for row in group_rows if row["extra_rate"] is not None]
        exact = [row["exact_rate"] for row in group_rows if row["exact_rate"] is not None]
        summaries[arm] = {"name": ALL_ARMS[arm], "attempts": len(records), "request_groups": len(groups),
                          "statuses": {status: statuses[status] for status in ("ok", "deferred", "unsupported", "error")},
                          "decidable_fraction": statuses["ok"] / len(records) if records else None,
                          "group_mean_missing_rate": _mean(missing), "missing_group_denominator": len(missing),
                          "group_mean_extra_rate": _mean(extra), "extra_group_denominator": len(extra),
                          "group_mean_exact_rate": _mean(exact), "exact_group_denominator": len(exact),
                          "groups": group_rows}
    return summaries


def run_evaluation(split="dev", include_eval=False, planner="rules", model=None, repetitions=1):
    if split not in {"dev", "eval"}:
        raise ValueError("split must be dev or eval")
    if split == "eval" and not include_eval:
        raise ValueError("Evaluation cases require explicit --include-eval functional access")
    if planner not in {"rules", "openai"}:
        raise ValueError("planner must be rules or openai")
    if not isinstance(repetitions, int) or isinstance(repetitions, bool) or not 1 <= repetitions <= 10:
        raise ValueError("repetitions must be between 1 and 10")
    if planner == "openai":
        from integrations import OpenAIPlanner, OpenAIPermissionSelector
        plan_provider = OpenAIPlanner(model, PLAN_SCHEMA)
        selector = OpenAIPermissionSelector(model)
    else:
        plan_provider, selector = RulePlanner(), None
    tasks = [task for task in catalog(include_eval) if task["split"] == split]
    # Finish predictions before opening any gold sets for scoring.
    predicted = [(task, repeat, predict_task(task, plan_provider, selector))
                 for repeat in range(1, repetitions + 1) for task in tasks]
    records = []
    for task, repeat, prediction in predicted:
        for arm in prediction["arms"].values():
            if arm["status"] == "ok":
                arm["score"] = score_permissions(arm["permissions"], task["gold_sets"])
        records.append({"id": task["id"], "group_id": task["group_id"], "repeat": repeat, **prediction})
    return {"schema_version": 1,
            "mode": "offline_functional_pilot" if planner == "rules" else "llm_provisional_fixture_experiment",
            "split": split, "planner": "local_rules" if planner == "rules" else "openai",
            "model": getattr(plan_provider, "model", None), "state_source": "synthetic_fixture",
            "label_status": "document_based_provisional", "independent_unit": "request_group",
            "repetitions": repetitions, "workload_execution": False, "aws_execution_verified": False,
            "minimality_verified": False, "workload_success_rate": None,
            "plan_accuracy": None, "plan_review_status": "semantic plan correctness requires separate review",
            "limitations": ["Not an independent AWS correctness oracle; local mode has no real LLM calls",
                            "Deterministic repeats and encryption variants are not independent samples",
                            "No statistical equivalence, confidence or security-effect claim"],
            "skipped_arms": ({"1": "Requires direct permission inference by an actual LLM",
                              "6": "Requires identical-input permission inference by an actual LLM"}
                             if selector is None else {}),
            "summary": summarize(records), "records": records}


class EvaluationTests(unittest.TestCase):
    def test_scoring_one_gold_and_deterministic_tie(self):
        a = {"action": "s3:GetObject", "resource": "a"}
        b = {"action": "s3:GetObject", "resource": "b"}
        score = score_permissions([a, b], [[b], [a]])
        self.assertEqual(score["gold_set_index"], 1)
        self.assertEqual((score["n_missing"], score["n_extra"]), (0, 1))
        self.assertEqual(score["extra_rate"], .5)
        score = score_permissions([], [[a]])
        self.assertEqual(score["missing_rate"], 1)
        self.assertIsNone(score["extra_rate"])
        score = score_permissions([a], [[]])
        self.assertIsNone(score["missing_rate"])
        self.assertEqual(score["extra_rate"], 1)

    def test_shared_plan_and_no_oracle_prediction(self):
        task = deepcopy(catalog()[0])
        class CountingPlanner:
            count = 0
            def plan(self, inputs):
                self.count += 1
                return RulePlanner().plan(inputs)
        planner = CountingPlanner()
        first = predict_task(task, planner)
        self.assertEqual(planner.count, 1)
        self.assertEqual({row["plan_sha256"] for row in first["arms"].values()}, {first["plan_sha256"]})
        task["state"] = task["reference_plan"] = task["gold_sets"] = "poison"
        second = predict_task(task)
        for arm in ARMS:
            self.assertEqual(first["arms"][arm]["permissions"], second["arms"][arm]["permissions"])
        self.assertEqual(first["plan"], second["plan"])

    def test_state_failure_preserves_baselines(self):
        task = deepcopy(catalog()[0])
        for item in task["observations"].values():
            if "head_object" in item:
                item["head_object"]["ServerSideEncryption"] = None
            else:
                item["bucket_default_encryption"]["SSEAlgorithm"] = None
        result = predict_task(task)
        self.assertEqual(result["arms"]["2"]["status"], "ok")
        self.assertEqual(result["arms"]["3"]["status"], "ok")
        for arm in ("4", "5"):
            self.assertEqual(result["arms"][arm]["status"], "deferred")
            self.assertIsNone(result["arms"][arm]["permissions"])

    def test_groups_and_levels(self):
        result = run_evaluation()
        self.assertEqual(len(result["records"]), 10)
        self.assertEqual(result["summary"]["5"]["request_groups"], 5)
        self.assertEqual(result["summary"]["5"]["statuses"]["ok"], 10)
        self.assertEqual({row["level"] for row in result["records"]}, {1, 2, 3})
        self.assertIsNone(result["workload_success_rate"])
        self.assertEqual(set(result["skipped_arms"]), {"1", "6"})
        for row in result["records"]:
            self.assertEqual(row["arms"]["4"]["permissions"], row["arms"]["5"]["permissions"])

    def test_eval_opt_in(self):
        with self.assertRaises(ValueError):
            run_evaluation("eval")

    def test_model_payloads_without_oracle_and_direct_survives_plan_failure(self):
        task = deepcopy(catalog()[0])
        class Selector:
            def __init__(self):
                self.payloads = []
            def select(self, payload):
                self.payloads.append(payload)
                return {"permissions": [], "metadata": {"provider": "mock", "usage": None}}
        selector = Selector()
        task["reference_plan"] = task["gold_sets"] = task["state"] = "oracle-poison"
        predicted = predict_task(task, permission_selector=selector)
        self.assertEqual(set(predicted["arms"]), set(ALL_ARMS))
        self.assertEqual([p["mode"] for p in selector.payloads], ["direct", "contextual"])
        direct, contextual = selector.payloads
        self.assertEqual(set(direct), {"mode", "inputs", "action_vocabulary", "resource_inventory"})
        self.assertEqual(set(contextual), set(direct) | {"plan", "states", "rules"})
        self.assertNotIn("oracle-poison", json.dumps(selector.payloads))
        self.assertEqual(contextual["plan"], predicted["plan"])
        self.assertIsNone(predicted["arms"]["1"]["plan_sha256"])
        self.assertEqual(predicted["arms"]["6"]["plan_sha256"], predicted["plan_sha256"])
        class BadPlanner:
            def plan(self, _inputs):
                raise ValueError("bad plan")
        selector = Selector()
        failed = predict_task(task, BadPlanner(), selector)
        self.assertEqual(failed["arms"]["1"]["status"], "ok")
        self.assertEqual(failed["arms"]["6"]["status"], "error")
        self.assertEqual(len(selector.payloads), 1)


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=("dev", "eval"), default="dev")
    parser.add_argument("--include-eval", action="store_true")
    parser.add_argument("--planner", choices=("rules", "openai"), default="rules")
    parser.add_argument("--model")
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(EvaluationTests)
        return 0 if unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() else 1
    try:
        print(json.dumps(run_evaluation(args.split, args.include_eval, args.planner,
                                        args.model, args.repetitions), ensure_ascii=False, indent=2))
        return 0
    except (ValueError, OSError) as exc:
        print(json.dumps({"status": "error", "error": str(exc)}, ensure_ascii=False))
        return 1


if __name__ == "__main__":
    sys.exit(main())
