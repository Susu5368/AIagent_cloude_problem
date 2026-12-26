"""Build a small, document-backed S3/KMS permission dependency graph.

Local verification only; this is neither an AWS authorization evaluator nor a
natural-language planner. Call resolve(graph, "CopyObject", state) with:
{"source": {"arn": "arn:aws:s3:::research-source/reports/annual.pdf",
            "encryption": "SSE-KMS", "kms_key_arn": "arn:aws:kms:...:key/..."},
 "destination": {"arn": "arn:aws:s3:::research-target/archive/annual.pdf",
                 "encryption": "SSE-S3"}}
State must already reflect actual object encryption and the destination's
effective request/default encryption. No AWS metadata is queried here.
"""

import argparse
from collections import deque
from copy import deepcopy
import json
from pathlib import Path
import re
import sys
import unittest


CHECKED_ON = "2026-12-25"
SOURCES = {
    "mapping": "https://docs.aws.amazon.com/AmazonS3/latest/userguide/using-with-s3-policy-actions.html",
    "kms": "https://docs.aws.amazon.com/AmazonS3/latest/userguide/UsingKMSEncryption.html",
    "copy": "https://docs.aws.amazon.com/AmazonS3/latest/API/API_CopyObject.html",
}
BINDINGS = {"source.arn", "destination.arn", "source.kms_key_arn", "destination.kms_key_arn"}
OPERATIONS = {"GetObject": ["source"], "PutObject": ["destination"],
              "CopyObject": ["source", "destination"]}
S3_ARN = re.compile(r"arn:aws:s3:::([a-z0-9][a-z0-9.-]{1,61}[a-z0-9])/([^\r\n*?]+)\Z")
KMS_ARN = re.compile(r"arn:aws:kms:([a-z]{2}(?:-[a-z]+)+-\d):([0-9]{12}):key/"
                     r"([0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12})\Z")


def build_graph():
    """Return a fresh serializable seed graph; all rules retain their sources."""
    nodes = [{"id": "api:" + api, "kind": "api", "api": api, "roles": roles[:]}
             for api, roles in OPERATIONS.items()]
    permissions = [
        ("read", "s3:GetObject", "source.arn"),
        ("write", "s3:PutObject", "destination.arn"),
        ("decrypt", "kms:Decrypt", "source.kms_key_arn"),
        ("data_key", "kms:GenerateDataKey", "destination.kms_key_arn"),
    ]
    nodes += [{"id": "permission:" + name, "kind": "permission", "action": action,
               "binding": binding} for name, action, binding in permissions]
    edges = []

    def rule(rule_id, start, end, reason, document="mapping", condition=None):
        edges.append({"id": rule_id, "source": start, "target": "permission:" + end,
                      "relation": "conditional" if condition else "required",
                      "condition": condition, "reason": reason,
                      "source_url": SOURCES[document],
                      "section": "Object operations and permissions" if document == "mapping" else "Permissions",
                      "checked_on": CHECKED_ON})

    rule("get.read", "api:GetObject", "read", "Read the current source object.")
    rule("put.write", "api:PutObject", "write", "Write the destination object.")
    rule("copy.read", "api:CopyObject", "read", "CopyObject reads its source object.", "copy")
    rule("copy.write", "api:CopyObject", "write", "CopyObject writes its destination object.", "copy")
    rule("read.kms", "permission:read", "decrypt", "Reading an SSE-KMS source requires its KMS key.",
         "kms", {"path": "source.encryption", "equals": "SSE-KMS"})
    rule("write.kms", "permission:write", "data_key", "A single-part SSE-KMS PutObject needs a data key.",
         "kms", {"path": "destination.encryption", "equals": "SSE-KMS"})
    graph = {
        "schema_version": 1,
        "metadata": {
            "title": "Conditional S3/KMS permission dependency seed graph",
            "checked_on": CHECKED_ON,
            "verification": "official_document_checked; not validated by live AWS execution",
            "sources": SOURCES.copy(),
            "scope": ["General purpose S3 buckets; same account and region",
                      "Current object versions; single-part operations; CopyObject <= 5 GB",
                      "SSE-S3 or SSE-KMS with customer-managed symmetric KMS key ARN",
                      "CopyObject destination SSE-S3 only in this seed",
                      "No ACL, tags, Object Lock, checksum mode, Bucket Keys, DSSE-KMS or SSE-C"],
            "limitations": ["Caller must verify scope assumptions and supply fresh effective state",
                            "Unknown state is rejected, never treated as SSE-S3",
                            "Required action/resource pairs do not prove effective AWS access",
                            "IAM policies, key policies, boundaries, SCPs and explicit denies require later validation"],
        },
        "nodes": nodes, "edges": edges,
    }
    validate_graph(graph)
    return graph


def validate_graph(graph):
    """Reject malformed identifiers, dangling rules and unsupported predicates."""
    if not isinstance(graph, dict) or graph.get("schema_version") != 1:
        raise ValueError("Expected graph schema_version 1")
    nodes, edges = graph.get("nodes"), graph.get("edges")
    if not isinstance(nodes, list) or not isinstance(edges, list):
        raise ValueError("Graph nodes and edges must be lists")
    node_map = {}
    apis = set()
    for node in nodes:
        if not isinstance(node, dict) or not isinstance(node.get("id"), str) or not node["id"]:
            raise ValueError("Each node needs a nonempty string id")
        if node["id"] in node_map:
            raise ValueError("Duplicate node id: " + node["id"])
        node_map[node["id"]] = node
        if node.get("kind") == "api":
            api = node.get("api")
            if not isinstance(api, str) or api not in OPERATIONS or api in apis or node.get("roles") != OPERATIONS[api]:
                raise ValueError("Invalid or duplicate API definition")
            apis.add(api)
        elif node.get("kind") == "permission":
            action, binding = node.get("action"), node.get("binding")
            if not isinstance(action, str) or not re.fullmatch(r"(?:s3|kms):[A-Za-z]+", action):
                raise ValueError("Invalid permission action")
            if not isinstance(binding, str) or binding not in BINDINGS or (action.startswith("kms:") != binding.endswith("kms_key_arn")):
                raise ValueError("Permission action and resource binding disagree")
        else:
            raise ValueError("Unknown node kind")
    if apis != set(OPERATIONS):
        raise ValueError("Graph must define all three supported APIs")
    edge_ids = set()
    for edge in edges:
        if not isinstance(edge, dict) or not isinstance(edge.get("id"), str) or not edge["id"]:
            raise ValueError("Each edge needs a nonempty string id")
        if edge["id"] in edge_ids:
            raise ValueError("Duplicate edge id: " + edge["id"])
        edge_ids.add(edge["id"])
        if edge.get("source") not in node_map or edge.get("target") not in node_map:
            raise ValueError("Dangling edge: " + edge["id"])
        if node_map[edge["target"]]["kind"] != "permission":
            raise ValueError("Rules must point to permission nodes")
        if edge.get("relation") == "required":
            if edge.get("condition") is not None:
                raise ValueError("Required edges cannot carry a condition")
        elif edge.get("relation") == "conditional":
            condition = edge.get("condition")
            if not isinstance(condition, dict) or set(condition) != {"path", "equals"}:
                raise ValueError("Conditional edges need path and equals")
            if not isinstance(condition["path"], str) or condition["path"] not in {"source.encryption", "destination.encryption"} or condition["equals"] != "SSE-KMS":
                raise ValueError("Unsupported condition")
        else:
            raise ValueError("Unknown edge relation")
        for field in ("reason", "source_url", "section", "checked_on"):
            if not isinstance(edge.get(field), str) or not edge[field]:
                raise ValueError("Missing rule provenance: " + field)
        if edge["source_url"] not in SOURCES.values() or edge["checked_on"] != CHECKED_ON:
            raise ValueError("Unrecognized document or verification date")
    base_mappings = {(node_map[e["source"]]["api"], node_map[e["target"]]["action"],
                      node_map[e["target"]]["binding"])
                     for e in edges if e["relation"] == "required" and node_map[e["source"]]["kind"] == "api"}
    expected = {("GetObject", "s3:GetObject", "source.arn"),
                ("PutObject", "s3:PutObject", "destination.arn"),
                ("CopyObject", "s3:GetObject", "source.arn"),
                ("CopyObject", "s3:PutObject", "destination.arn")}
    if not expected <= base_mappings:
        raise ValueError("Graph is missing a required base API permission mapping")
    return graph


def _validate_state(api, state):
    if not isinstance(api, str) or api not in OPERATIONS:
        raise ValueError("Unsupported API: " + str(api))
    if not isinstance(state, dict) or set(state) != set(OPERATIONS[api]):
        raise ValueError("State must contain exactly these roles: " + ", ".join(OPERATIONS[api]))
    kms_locations = set()
    for role in OPERATIONS[api]:
        item = state[role]
        if not isinstance(item, dict) or set(item) - {"arn", "encryption", "kms_key_arn"}:
            raise ValueError(role + ": unsupported state fields")
        arn, encryption = item.get("arn"), item.get("encryption")
        match = S3_ARN.fullmatch(arn) if isinstance(arn, str) else None
        if not match or match[1].endswith("--x-s3"):
            raise ValueError(role + ": expected a concrete general purpose S3 object ARN")
        if not isinstance(encryption, str) or encryption not in {"SSE-S3", "SSE-KMS"}:
            raise ValueError(role + ": encryption must be known (SSE-S3 or SSE-KMS)")
        if encryption == "SSE-KMS":
            key = item.get("kms_key_arn")
            key_match = KMS_ARN.fullmatch(key) if isinstance(key, str) else None
            if not key_match:
                raise ValueError(role + ": SSE-KMS requires a concrete customer-managed KMS key ARN")
            kms_locations.add(key_match.group(1, 2))
        elif item.get("kms_key_arn") is not None:
            raise ValueError(role + ": SSE-S3 must not carry a KMS key ARN")
    if len(kms_locations) > 1:
        raise ValueError("This seed requires KMS keys in the same account and region")
    if api == "CopyObject" and state["destination"]["encryption"] != "SSE-S3":
        raise ValueError("CopyObject destination SSE-KMS is outside this seed; verify its additional rules first")


def _lookup(state, path):
    role, field = path.split(".")
    if role not in state or field not in state[role]:
        raise ValueError("Cannot resolve state binding: " + path)
    return state[role][field]


def resolve(graph, api, state):
    """Verify applicable edges locally; retain action/resource identity and reasons.

    Evidence records encountered acyclic rule paths, not every possible path.
    The result is a requirement candidate, never a claim of effective access.
    """
    validate_graph(graph)
    _validate_state(api, state)
    nodes = {node["id"]: node for node in graph["nodes"]}
    outgoing = {}
    for edge in graph["edges"]:
        outgoing.setdefault(edge["source"], []).append(edge)
    start = next(node["id"] for node in graph["nodes"] if node.get("api") == api)
    pending = deque([(start, [], [], {start})])
    visited, permissions, audit = set(), {}, []
    while pending:
        current, rule_ids, reasons, ancestors = pending.popleft()
        if current in visited:
            continue
        visited.add(current)
        for edge in outgoing.get(current, []):
            condition = edge["condition"]
            applies = condition is None or _lookup(state, condition["path"]) == condition["equals"]
            entry = {"rule_id": edge["id"], "status": "included" if applies else "not_applicable"}
            audit.append(entry)
            if not applies:
                continue
            target = edge["target"]
            if target in ancestors:
                entry["status"] = "cycle_ignored"
                continue
            node = nodes[target]
            identity = (node["action"], _lookup(state, node["binding"]))
            path, explanation = rule_ids + [edge["id"]], reasons + [edge["reason"]]
            permission = permissions.setdefault(identity, {"action": identity[0], "resource": identity[1], "evidence": []})
            evidence = {"rule_ids": path, "reasons": explanation}
            if evidence not in permission["evidence"]:
                permission["evidence"].append(evidence)
            pending.append((target, path, explanation, ancestors | {target}))
    return {"api": api, "verification": "offline_rule_check_only",
            "permissions": [permissions[key] for key in sorted(permissions)], "evaluations": audit}


def demo_state():
    return {"source": {"arn": "arn:aws:s3:::research-source/reports/annual.pdf", "encryption": "SSE-KMS",
                       "kms_key_arn": "arn:aws:kms:ap-northeast-2:123456789012:key/11111111-1111-4111-8111-111111111111"},
            "destination": {"arn": "arn:aws:s3:::research-target/archive/annual.pdf", "encryption": "SSE-S3"}}


class GraphTests(unittest.TestCase):
    def setUp(self):
        self.graph, self.state = build_graph(), demo_state()

    def actions(self, api, state):
        return {p["action"] for p in resolve(self.graph, api, state)["permissions"]}

    def test_copy_binding_and_provenance(self):
        result = resolve(self.graph, "CopyObject", self.state)
        actual = {(p["action"], p["resource"]) for p in result["permissions"]}
        self.assertEqual(actual, {("s3:GetObject", self.state["source"]["arn"]),
                                  ("s3:PutObject", self.state["destination"]["arn"]),
                                  ("kms:Decrypt", self.state["source"]["kms_key_arn"])})
        self.assertTrue(all(p["evidence"][0]["rule_ids"] for p in result["permissions"]))
        self.assertIn({"rule_id": "write.kms", "status": "not_applicable"}, result["evaluations"])

    def test_read_conditions(self):
        state = {"source": self.state["source"]}
        self.assertEqual(self.actions("GetObject", state), {"s3:GetObject", "kms:Decrypt"})
        state["source"] = {"arn": self.state["source"]["arn"], "encryption": "SSE-S3"}
        self.assertEqual(self.actions("GetObject", state), {"s3:GetObject"})

    def test_write_conditions(self):
        state = {"destination": self.state["destination"]}
        self.assertEqual(self.actions("PutObject", state), {"s3:PutObject"})
        state["destination"].update(encryption="SSE-KMS", kms_key_arn=self.state["source"]["kms_key_arn"])
        result = resolve(self.graph, "PutObject", state)
        self.assertEqual({p["action"] for p in result["permissions"]}, {"s3:PutObject", "kms:GenerateDataKey"})
        self.assertEqual(next(p["resource"] for p in result["permissions"] if p["action"].startswith("kms:")), state["destination"]["kms_key_arn"])

    def test_unknown_state_and_invalid_resources(self):
        mutations = [("encryption", None), ("encryption", "DSSE-KMS"), ("kms_key_arn", None),
                     ("kms_key_arn", "arn:aws:kms:ap-northeast-2:123456789012:alias/example"),
                     ("arn", "arn:aws:s3:::research-source/*"), ("arn", "arn:aws:s3:::research-source")]
        for field, value in mutations:
            with self.subTest(field=field, value=value):
                state = deepcopy(self.state)
                state["source"][field] = value
                with self.assertRaises(ValueError):
                    resolve(self.graph, "CopyObject", state)

    def test_unsupported_inputs(self):
        with self.assertRaises(ValueError):
            resolve(self.graph, "DeleteObject", self.state)
        with self.assertRaises(ValueError):
            resolve(self.graph, "CopyObject", {"source": self.state["source"]})
        self.state["destination"].update(encryption="SSE-KMS", kms_key_arn=self.state["source"]["kms_key_arn"])
        with self.assertRaises(ValueError):
            resolve(self.graph, "CopyObject", self.state)

    def test_graph_rejects_dangling_and_duplicates(self):
        for change in ("dangling", "node", "edge", "predicate"):
            with self.subTest(change=change):
                graph = deepcopy(self.graph)
                if change == "dangling":
                    graph["edges"][0]["target"] = "missing"
                elif change == "node":
                    graph["nodes"].append(deepcopy(graph["nodes"][0]))
                elif change == "edge":
                    graph["edges"].append(deepcopy(graph["edges"][0]))
                else:
                    graph["edges"][-1]["condition"]["path"] = "unknown.encryption"
                with self.assertRaises(ValueError):
                    validate_graph(graph)

    def test_missing_base_mappings_are_rejected(self):
        for index in range(4):
            with self.subTest(missing_rule=self.graph["edges"][index]["id"]):
                graph = deepcopy(self.graph)
                del graph["edges"][index]
                with self.assertRaises(ValueError):
                    validate_graph(graph)
        self.graph["edges"].clear()
        with self.assertRaises(ValueError):
            resolve(self.graph, "GetObject", {"source": self.state["source"]})

    def test_cycle_and_convergent_paths(self):
        duplicate = deepcopy(self.graph["edges"][4])
        duplicate.update(id="extra.path", source="permission:write")
        cycle = deepcopy(self.graph["edges"][0])
        cycle.update(id="cycle", source="permission:decrypt", target="permission:read")
        self.graph["edges"].extend([duplicate, cycle])
        result = resolve(self.graph, "CopyObject", self.state)
        self.assertEqual(len(result["permissions"]), 3)
        decrypt = next(p for p in result["permissions"] if p["action"] == "kms:Decrypt")
        self.assertEqual(len(decrypt["evidence"]), 2)
        self.assertIn({"rule_id": "cycle", "status": "cycle_ignored"}, result["evaluations"])

    def test_serialization_and_independent_builds(self):
        self.assertEqual(json.loads(json.dumps(self.graph)), self.graph)
        self.graph["edges"].clear()
        self.graph["nodes"][0]["roles"].clear()
        self.assertEqual(len(build_graph()["edges"]), 6)
        self.assertEqual(build_graph()["nodes"][0]["roles"], ["source"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--output", metavar="PATH", help="graph JSON destination (default: graph.json; - for stdout)")
    mode.add_argument("--demo", action="store_true", help="print offline CopyObject verification; create no file")
    mode.add_argument("--self-test", action="store_true", help="run inline checks; create no file")
    args = parser.parse_args(argv)
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(GraphTests)
        return 0 if unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() else 1
    graph = build_graph()
    payload = resolve(graph, "CopyObject", demo_state()) if args.demo else graph
    content = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    if args.demo or args.output == "-":
        print(content, end="")
    else:
        output = Path(args.output or "graph.json")
        output.write_text(content, encoding="utf-8")
        print(f"Built {len(graph['nodes'])} nodes, {len(graph['edges'])} edges -> {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
