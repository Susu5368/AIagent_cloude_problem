"""State-based S3/KMS permission rules, independent of the graph implementation.

The caller supplies fresh, effective resource state and verifies that customer
managed KMS keys are enabled symmetric keys in the expected account/region.
This module determines requirement candidates; it never queries AWS, grants
permissions, or claims that identity/key/resource policies permit execution.
"""

import argparse
from copy import deepcopy
import json
import re
import sys
import unittest


CHECKED_ON = "2026-12-29"
VERSION = "s3-kms-rules-v1"
SOURCES = {
    "mapping": "https://docs.aws.amazon.com/AmazonS3/latest/userguide/using-with-s3-policy-actions.html",
    "kms": "https://docs.aws.amazon.com/AmazonS3/latest/userguide/UsingKMSEncryption.html",
    "copy": "https://docs.aws.amazon.com/AmazonS3/latest/API/API_CopyObject.html",
}
ROLES = {"GetObject": ["source"], "PutObject": ["destination"],
         "CopyObject": ["source", "destination"]}
S3_ARN = re.compile(r"arn:aws:s3:::([a-z0-9][a-z0-9.-]{1,61}[a-z0-9])/([^\r\n*?]+)\Z")
KMS_ARN = re.compile(r"arn:aws:kms:([a-z]{2}(?:-[a-z]+)+-\d):([0-9]{12}):key/"
                     r"([0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12})\Z")
_EXPECTED = {
    "GetObject": {"base": {("get.read", "s3:GetObject", "source.arn")},
                  "rules": {("read.kms", "kms:Decrypt", "source.kms_key_arn")}},
    "PutObject": {"base": {("put.write", "s3:PutObject", "destination.arn")},
                  "rules": {("write.kms", "kms:GenerateDataKey", "destination.kms_key_arn")}},
    "CopyObject": {"base": {("copy.read", "s3:GetObject", "source.arn"),
                            ("copy.write", "s3:PutObject", "destination.arn")},
                   "rules": {("read.kms", "kms:Decrypt", "source.kms_key_arn")}},
}


def _rule(rule_id, action, resource, reason, document="mapping", condition=None):
    return {"id": rule_id, "action": action, "resource": resource,
            "condition": condition, "reason": reason, "source_url": SOURCES[document],
            "section": "Object operations and permissions" if document == "mapping" else "Permissions",
            "checked_on": CHECKED_ON}


def build_rules():
    """Return a fresh JSON-serializable, versioned API/base/condition rule table."""
    read = _rule("read.kms", "kms:Decrypt", "source.kms_key_arn",
                 "An SSE-KMS source requires decrypt permission on its observed KMS key.",
                 "kms", {"path": "source.encryption", "equals": "SSE-KMS"})
    write = _rule("write.kms", "kms:GenerateDataKey", "destination.kms_key_arn",
                  "A single-part SSE-KMS PutObject requires a data key on its effective KMS key.",
                  "kms", {"path": "destination.encryption", "equals": "SSE-KMS"})
    rules = {
        "schema_version": 1,
        "metadata": {
            "version": VERSION, "checked_on": CHECKED_ON,
            "verification": "official_document_rules; not validated by live AWS execution",
            "scope": ["General purpose S3 buckets; same account and region",
                      "Current object versions; single-part operations; CopyObject <= 5 GB",
                      "SSE-S3 or SSE-KMS with customer-managed symmetric KMS key ARN",
                      "CopyObject destination SSE-S3 only",
                      "No ACL, tags, Object Lock, checksum mode, Bucket Keys, DSSE-KMS or SSE-C"],
        },
        "apis": {
            "GetObject": {"roles": ["source"], "base": [
                _rule("get.read", "s3:GetObject", "source.arn", "Read the current source object.")],
                "rules": [deepcopy(read)]},
            "PutObject": {"roles": ["destination"], "base": [
                _rule("put.write", "s3:PutObject", "destination.arn", "Write the destination object.")],
                "rules": [write]},
            "CopyObject": {"roles": ["source", "destination"], "base": [
                _rule("copy.read", "s3:GetObject", "source.arn", "CopyObject reads its source object.", "copy"),
                _rule("copy.write", "s3:PutObject", "destination.arn", "CopyObject writes its destination object.", "copy")],
                "rules": [deepcopy(read)]},
        },
    }
    validate_rules(rules)
    return rules


def validate_rules(rules):
    """Reject missing or altered mappings instead of silently under-scoping them.

    This version intentionally supports only the documented seed vocabulary.
    Adding a new operation/condition requires an explicit schema/scope revision.
    """
    if not isinstance(rules, dict) or set(rules) != {"schema_version", "metadata", "apis"} or rules["schema_version"] != 1:
        raise ValueError("Expected conditional rule schema_version 1")
    metadata = rules["metadata"]
    if not isinstance(metadata, dict) or metadata.get("version") != VERSION or metadata.get("checked_on") != CHECKED_ON:
        raise ValueError("Unsupported rule version or provenance date")
    apis = rules["apis"]
    if not isinstance(apis, dict) or set(apis) != set(ROLES):
        raise ValueError("Rule table must define exactly the three supported APIs")
    for api, entry in apis.items():
        if not isinstance(entry, dict) or set(entry) != {"roles", "base", "rules"} or entry["roles"] != ROLES[api]:
            raise ValueError("Invalid API rule definition: " + api)
        seen = set()
        for group in ("base", "rules"):
            items = entry[group]
            if not isinstance(items, list):
                raise ValueError("API base/rules entries must be lists")
            actual = set()
            for rule in items:
                expected_fields = {"id", "action", "resource", "condition", "reason", "source_url", "section", "checked_on"}
                if not isinstance(rule, dict) or set(rule) != expected_fields:
                    raise ValueError("Invalid rule fields")
                if not all(isinstance(rule[field], str) and rule[field] for field in expected_fields - {"condition"}):
                    raise ValueError("Rule fields and provenance must be nonempty strings")
                if rule["id"] in seen:
                    raise ValueError("Duplicate rule id in API: " + rule["id"])
                seen.add(rule["id"])
                actual.add((rule["id"], rule["action"], rule["resource"]))
                if group == "base":
                    if rule["condition"] is not None:
                        raise ValueError("Base permission must not depend on unobserved state")
                else:
                    role = rule["resource"].split(".")[0]
                    if rule["condition"] != {"path": role + ".encryption", "equals": "SSE-KMS"}:
                        raise ValueError("Unsupported conditional predicate")
                if rule["source_url"] not in SOURCES.values() or rule["checked_on"] != CHECKED_ON:
                    raise ValueError("Unrecognized document source or provenance date")
            if actual != _EXPECTED[api][group]:
                raise ValueError("Missing or unsupported " + api + " " + group + " permissions")
    return rules


def _entry(api, rules):
    if not isinstance(api, str) or api not in ROLES:
        raise ValueError("Unsupported API: " + str(api))
    table = build_rules() if rules is None else validate_rules(rules)
    return table["apis"][api]


def _object_arn(arn):
    match = S3_ARN.fullmatch(arn) if isinstance(arn, str) else None
    if (not match or match[1].endswith("--x-s3") or ".." in match[1]
            or any(label.startswith("-") or label.endswith("-") for label in match[1].split("."))
            or re.fullmatch(r"\d+\.\d+\.\d+\.\d+", match[1])
            or len(match[2].encode("utf-8")) > 1024
            or any(ord(char) < 32 or ord(char) == 127 for char in match[2])):
        raise ValueError("Expected a concrete general purpose S3 object ARN")
    return arn


def validate_state(api, state):
    """Validate effective state; key management and freshness are caller duties."""
    if not isinstance(api, str) or api not in ROLES:
        raise ValueError("Unsupported API: " + str(api))
    if not isinstance(state, dict) or set(state) != set(ROLES[api]):
        raise ValueError("State must contain exactly the API's source/destination roles")
    locations = set()
    for role in ROLES[api]:
        item = state[role]
        if not isinstance(item, dict) or set(item) - {"arn", "encryption", "kms_key_arn"}:
            raise ValueError(role + ": unsupported state fields")
        _object_arn(item.get("arn"))
        algorithm = item.get("encryption")
        if algorithm not in ("SSE-S3", "SSE-KMS"):
            raise ValueError(role + ": encryption must be known (SSE-S3 or SSE-KMS)")
        if algorithm == "SSE-KMS":
            key = item.get("kms_key_arn")
            match = KMS_ARN.fullmatch(key) if isinstance(key, str) else None
            if not match:
                raise ValueError(role + ": SSE-KMS needs a concrete customer-managed KMS key ARN")
            locations.add(match.group(1, 2))
        elif item.get("kms_key_arn") is not None:
            raise ValueError(role + ": SSE-S3 must not carry a KMS key ARN")
    if len(locations) > 1:
        raise ValueError("This version requires KMS keys in the same account and region")
    if api == "CopyObject" and state["destination"]["encryption"] != "SSE-S3":
        raise ValueError("CopyObject destination SSE-KMS is outside the verified rule scope")
    return state


def _lookup(state, binding):
    role, field = binding.split(".")
    try:
        return state[role][field]
    except (KeyError, TypeError) as exc:
        raise ValueError("Cannot bind observed resource: " + binding) from exc


def _source(rule):
    return {"url": rule["source_url"], "section": rule["section"], "checked_on": rule["checked_on"]}


def base_permissions(step, rules=None):
    """Bind API base permissions to request objects without querying state.

    Full SDK/request validation belongs to the planner boundary; this helper
    rejects unsupported parameters and encryption options rather than guessing.
    """
    if not isinstance(step, dict) or set(step) - {"step_id", "api", "parameters"}:
        raise ValueError("Expected a supported API plan step")
    api, params = step.get("api"), step.get("parameters")
    entry = _entry(api, rules)
    if not isinstance(params, dict):
        raise ValueError("Plan step needs SDK parameters")
    allowed = {"Bucket", "Key"}
    if api == "CopyObject":
        allowed.add("CopySource")
    if api == "PutObject":
        allowed.add("Body")
    if api != "GetObject":
        allowed.update({"ServerSideEncryption", "SSEKMSKeyId"})
    params = {key: value for key, value in params.items() if value is not None}
    if set(params) - allowed:
        raise ValueError("Unsupported SDK parameters for " + api)
    algorithm, key = params.get("ServerSideEncryption"), params.get("SSEKMSKeyId")
    if algorithm is not None and algorithm not in ("AES256", "aws:kms"):
        raise ValueError("Unsupported requested encryption")
    if algorithm == "aws:kms" and (not isinstance(key, str) or not KMS_ARN.fullmatch(key)):
        raise ValueError("Explicit SSE-KMS request requires a concrete key ARN")
    if key is not None and algorithm != "aws:kms":
        raise ValueError("KMS key requires an explicit SSE-KMS option")
    if api == "CopyObject" and algorithm == "aws:kms":
        raise ValueError("CopyObject destination SSE-KMS is outside the verified rule scope")
    result = []
    for rule in entry["base"]:
        role = rule["resource"].split(".")[0]
        coordinates = params.get("CopySource") if api == "CopyObject" and role == "source" else params
        if not isinstance(coordinates, dict) or not all(isinstance(coordinates.get(k), str) for k in ("Bucket", "Key")):
            raise ValueError("Every object binding needs Bucket and Key")
        if coordinates is not params and set(coordinates) != {"Bucket", "Key"}:
            raise ValueError("CopySource must contain exactly Bucket and Key")
        arn = _object_arn("arn:aws:s3:::" + coordinates["Bucket"] + "/" + coordinates["Key"])
        result.append({"action": rule["action"], "resource": arn, "rule_id": rule["id"]})
    return result


def resolve_rules(api, state, rules=None):
    """Apply a flat condition table once; bind KMS actions only to observed keys."""
    entry = _entry(api, rules)
    validate_state(api, state)
    permissions, evaluations = {}, []
    base_by_role = {rule["resource"].split(".")[0]: rule for rule in entry["base"]}
    for rule in entry["base"] + entry["rules"]:
        condition = rule["condition"]
        observed = None if condition is None else _lookup(state, condition["path"])
        applies = condition is None or observed == condition["equals"]
        audit = {"rule_id": rule["id"], "status": "included" if applies else "not_applicable"}
        if condition is not None:
            audit["condition"] = {"path": condition["path"], "expected": condition["equals"], "observed": observed}
        evaluations.append(audit)
        if not applies:
            continue
        identity = rule["action"], _lookup(state, rule["resource"])
        item = permissions.setdefault(identity, {"action": identity[0], "resource": identity[1], "evidence": []})
        explaining = [rule]
        if condition is not None:
            explaining.insert(0, base_by_role[rule["resource"].split(".")[0]])
        evidence = {"rule_ids": [r["id"] for r in explaining],
                    "reasons": [r["reason"] for r in explaining],
                    "sources": [_source(r) for r in explaining],
                    "resource_binding": rule["resource"], "observed_condition": deepcopy(audit.get("condition"))}
        item["evidence"].append(evidence)
    return {"api": api, "verification": "document_rule_candidates_only; no AWS execution",
            "permissions": [permissions[key] for key in sorted(permissions)], "evaluations": evaluations}


class ConditionalRuleTests(unittest.TestCase):
    def setUp(self):
        self.source = {"arn": "arn:aws:s3:::research-source/report.txt", "encryption": "SSE-S3"}
        self.destination = {"arn": "arn:aws:s3:::research-target/archive.txt", "encryption": "SSE-S3"}
        self.key = "arn:aws:kms:ap-northeast-2:111122223333:key/11111111-1111-4111-8111-111111111111"
        self.other_key = self.key.replace("11111111-1111-4111-8111-111111111111", "22222222-2222-4222-8222-222222222222")

    def pairs(self, api, state):
        return {(p["action"], p["resource"]) for p in resolve_rules(api, state)["permissions"]}

    def test_level_one_and_two_base_permissions(self):
        self.assertEqual(self.pairs("GetObject", {"source": self.source}), {("s3:GetObject", self.source["arn"])})
        self.assertEqual(self.pairs("PutObject", {"destination": self.destination}), {("s3:PutObject", self.destination["arn"])})
        self.assertEqual(self.pairs("CopyObject", {"source": self.source, "destination": self.destination}),
                         {("s3:GetObject", self.source["arn"]), ("s3:PutObject", self.destination["arn"])})

    def test_level_three_state_pair_and_exact_observed_key(self):
        for api in ("GetObject", "CopyObject"):
            with self.subTest(api=api):
                state = {"source": deepcopy(self.source)}
                if api == "CopyObject":
                    state["destination"] = self.destination
                plain = self.pairs(api, state)
                for key in (self.key, self.other_key):
                    state["source"].update(encryption="SSE-KMS", kms_key_arn=key)
                    self.assertEqual(self.pairs(api, state), plain | {("kms:Decrypt", key)})

    def test_write_key_and_action_are_distinct_from_read(self):
        destination = {**self.destination, "encryption": "SSE-KMS", "kms_key_arn": self.other_key}
        self.assertEqual(self.pairs("PutObject", {"destination": destination}),
                         {("s3:PutObject", destination["arn"]), ("kms:GenerateDataKey", self.other_key)})

    def test_evidence_and_rejected_condition_are_preserved(self):
        plain = resolve_rules("GetObject", {"source": self.source})
        excluded = next(e for e in plain["evaluations"] if e["rule_id"] == "read.kms")
        self.assertEqual(excluded["status"], "not_applicable")
        encrypted = {**self.source, "encryption": "SSE-KMS", "kms_key_arn": self.key}
        output = resolve_rules("GetObject", {"source": encrypted})
        permission = next(p for p in output["permissions"] if p["action"] == "kms:Decrypt")
        evidence = permission["evidence"][0]
        self.assertEqual(evidence["rule_ids"], ["get.read", "read.kms"])
        self.assertEqual(evidence["observed_condition"]["observed"], "SSE-KMS")
        self.assertEqual(evidence["sources"][-1]["url"], SOURCES["kms"])

    def test_unknown_missing_and_wildcard_state_rejected(self):
        for updates in ({"encryption": None}, {"encryption": "DSSE-KMS"}, {"encryption": []},
                        {"encryption": "SSE-KMS"}, {"arn": "arn:aws:s3:::research-source/*"},
                        {"arn": "arn:aws:s3:::research-source"}, {"arn": "arn:aws:s3:::research-source/f\x00"},
                        {"encryption": "SSE-KMS", "kms_key_arn": self.key.replace("key/", "alias/")},
                        {"encryption": "SSE-S3", "kms_key_arn": self.key}):
            with self.subTest(updates=updates), self.assertRaises(ValueError):
                resolve_rules("GetObject", {"source": {**self.source, **updates}})

    def test_unsupported_api_roles_and_copy_destination_rejected(self):
        for api, state in (("DeleteObject", {"source": self.source}), ("GetObject", {}),
                           ("GetObject", {"source": self.source, "destination": self.destination}),
                           ("CopyObject", {"source": self.source, "destination": {
                               **self.destination, "encryption": "SSE-KMS", "kms_key_arn": self.key}})):
            with self.subTest(api=api, state=state), self.assertRaises(ValueError):
                resolve_rules(api, state)

    def test_rule_corruption_never_drops_required_permissions(self):
        for mutation in ("remove_base", "remove_condition", "action", "resource", "predicate", "duplicate", "source"):
            rules = build_rules()
            entry = rules["apis"]["GetObject"]
            if mutation == "remove_base":
                entry["base"].clear()
            elif mutation == "remove_condition":
                entry["rules"].clear()
            elif mutation == "duplicate":
                entry["rules"].append(deepcopy(entry["rules"][0]))
            elif mutation == "predicate":
                entry["rules"][0]["condition"]["equals"] = "SSE-S3"
            else:
                field, value = {"action": ("action", "kms:*"), "resource": ("resource", "destination.kms_key_arn"),
                                "source": ("source_url", "https://example.com/unreviewed")}[mutation]
                entry["rules"][0][field] = value
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                resolve_rules("GetObject", {"source": self.source}, rules)

    def test_base_mapping_needs_only_request_objects(self):
        step = {"step_id": "1", "api": "CopyObject", "parameters": {
            "Bucket": "research-target", "Key": "archive.txt",
            "CopySource": {"Bucket": "research-source", "Key": "report.txt"}}}
        self.assertEqual({(p["action"], p["resource"]) for p in base_permissions(step)},
                         {("s3:GetObject", self.source["arn"]), ("s3:PutObject", self.destination["arn"])})
        step["parameters"]["Action"] = "s3:*"
        with self.assertRaises(ValueError):
            base_permissions(step)

    def test_serialization_fresh_builds_and_input_immutability(self):
        rules = build_rules()
        self.assertEqual(json.loads(json.dumps(rules)), rules)
        state = {"source": {**self.source, "encryption": "SSE-KMS", "kms_key_arn": self.key}}
        before = deepcopy(state)
        result = resolve_rules("GetObject", state, rules)
        result["permissions"].clear()
        self.assertEqual(state, before)
        rules["apis"]["GetObject"]["base"].clear()
        self.assertEqual(len(resolve_rules("GetObject", state)["permissions"]), 2)

    def test_resolution_needs_no_graph_module_or_data_files(self):
        from unittest.mock import patch
        with patch.dict(sys.modules, {"graph": None, "dataset": None}), \
                patch("builtins.open", side_effect=AssertionError("Rule evaluation must not read external files")):
            self.assertEqual(self.pairs("GetObject", {"source": self.source}),
                             {("s3:GetObject", self.source["arn"])})


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--show-rules", action="store_true", help="print the versioned rule table")
    mode.add_argument("--self-test", action="store_true", help="run offline rule checks")
    args = parser.parse_args(argv)
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(ConditionalRuleTests)
        return 0 if unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() else 1
    print(json.dumps(build_rules(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
