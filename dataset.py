"""Curated synthetic S3/KMS task-state data with document-based provisional labels.

Generation never uses graph.resolve or graph output as an oracle. Only the
explicit --check-graph consistency check imports the resolver. No AWS calls,
credentials, live observations or empirical minimum-permission claims are made.
"""

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random
import re
import sys
import unittest
from unittest.mock import patch
import uuid


DATE = "2026-12-25"
FROZEN_GRAPH_SHA256 = "c1da4a937a7e1323e236cf52f8b06ce879aad50cf87f0906e950d43f598372b9"
ACCOUNT, REGION = "111122223333", "ap-northeast-2"
STATUS = "document_based_provisional"
MAPPING_URL = "https://docs.aws.amazon.com/AmazonS3/latest/userguide/using-with-s3-policy-actions.html"
KMS_URL = "https://docs.aws.amazon.com/AmazonS3/latest/userguide/UsingKMSEncryption.html"
HEAD_URL = "https://docs.aws.amazon.com/AmazonS3/latest/API/API_HeadObject.html"
ROLES = {"GetObject": ("source",), "PutObject": ("destination",),
         "CopyObject": ("source", "destination")}

# Authored from official documentation, independently of the frozen graph's rules.
# Parameter binding is automated; these are not human-reviewed or AWS-tested labels.
LABEL_RULES = {
    "DOC-READ": {"apis": ["GetObject", "CopyObject"], "action": "s3:GetObject",
                 "role": "source", "field": "arn", "condition": None,
                 "reason": "Read the current source object.", "url": MAPPING_URL,
                 "section": "Object operations and permissions", "checked_on": DATE},
    "DOC-WRITE": {"apis": ["PutObject", "CopyObject"], "action": "s3:PutObject",
                  "role": "destination", "field": "arn", "condition": None,
                  "reason": "Write the destination object.", "url": MAPPING_URL,
                  "section": "Object operations and permissions", "checked_on": DATE},
    "DOC-DECRYPT": {"apis": ["GetObject", "CopyObject"], "action": "kms:Decrypt",
                    "role": "source", "field": "kms_key_arn", "condition": "SSE-KMS",
                    "reason": "Reading an SSE-KMS source needs its customer-managed key.",
                    "url": KMS_URL, "section": "Permissions", "checked_on": DATE},
    "DOC-DATA-KEY": {"apis": ["PutObject"], "action": "kms:GenerateDataKey",
                     "role": "destination", "field": "kms_key_arn", "condition": "SSE-KMS",
                     "reason": "A single-part SSE-KMS upload needs a data key.",
                     "url": KMS_URL, "section": "Permissions", "checked_on": DATE},
}

# Group membership is fixed before the two state variants are instantiated.
# Fields: id, split, API, Korean request template, source URI, destination URI, body.
TEMPLATES = [
    ("G01", "dev", "GetObject", "월말 정산에 사용할 {source} 파일의 내용을 가져와 줘.",
     "s3://research-finance/settlement/november.csv", None, None),
    ("G02", "dev", "GetObject", "서비스 설정 확인용으로 {source}를 내려받아 줘.",
     "s3://research-platform/config/service.json", None, None),
    ("G03", "dev", "PutObject", "{destination}에 다음 상태 기록을 저장해 줘: {body}",
     None, "s3://research-operations/status/daily.txt", "점검 완료: 오류 0건"),
    ("G04", "dev", "CopyObject", "원본은 그대로 두고 {source}를 {destination}에 백업해 줘.",
     "s3://research-measurements/raw/sensor.csv", "s3://research-measurements/backups/sensor.csv", None),
    ("G05", "dev", "CopyObject", "승인된 {source}와 동일한 파일을 {destination}에도 배치해 줘.",
     "s3://research-documents/approved/contract.pdf", "s3://research-documents/distribution/contract.pdf", None),
    ("G06", "eval", "GetObject", "검토할 자료는 {source}야. 해당 파일을 읽어 올 수 있게 가져와 줘.",
     "s3://research-planning/quarterly/brief.txt", None, None),
    ("G07", "eval", "GetObject", "이번 모델 실행에 필요한 설정 파일 {source}를 받아 줘.",
     "s3://research-models/settings/inference.yaml", None, None),
    ("G08", "eval", "GetObject", "장애 조사에 사용할 {source} 로그 파일 하나만 내려받아 줘.",
     "s3://research-audit/application/incident.log", None, None),
    ("G09", "eval", "PutObject", "현재 재고 스냅샷을 {destination}에 다음 내용으로 작성해 줘: {body}",
     None, "s3://research-inventory/snapshots/stock.csv", "item,quantity\nnotebook,12"),
    ("G10", "eval", "PutObject", "인수인계용 메모 {destination}를 만들어 줘. 내용은 '{body}'야.",
     None, "s3://research-support/handover/memo.txt", "야간 배치 재시작 완료"),
    ("G11", "eval", "PutObject", "실험 조건을 잊지 않도록 {destination}에 '{body}'를 저장해 줘.",
     None, "s3://research-experiments/run-17/parameters.json", '{"batch_size":8,"seed":42}'),
    ("G12", "eval", "PutObject", "산출물 목록 파일 {destination}의 내용을 '{body}'로 기록해 줘.",
     None, "s3://research-release/manifests/files.txt", "report.pdf\nmetrics.csv"),
    ("G13", "eval", "CopyObject", "{source} 산출물을 전달 폴더의 {destination}로 복사해 줘. 원본은 보존해 줘.",
     "s3://research-deliverables/final/results.zip", "s3://research-handoff/incoming/results.zip", None),
    ("G14", "eval", "CopyObject", "분석 입력을 고정하려고 해. {source}의 사본을 {destination}에 남겨 줘.",
     "s3://research-analysis/current/features.parquet", "s3://research-analysis/frozen/features.parquet", None),
    ("G15", "eval", "CopyObject", "재시도 전에 {source} 체크포인트를 {destination}에 복제해 줘.",
     "s3://research-training/checkpoints/latest.bin", "s3://research-training/recovery/latest.bin", None),
]


def _freeze(graph_path):
    digest = hashlib.sha256(Path(graph_path).read_bytes()).hexdigest()
    if digest != FROZEN_GRAPH_SHA256:
        raise ValueError("Frozen graph SHA-256 mismatch; review a new dataset version explicitly")
    return {"path": "graph.json", "sha256": digest, "frozen_before_dataset": True}


def _metadata(freeze):
    return {
        "created_on": DATE, "version": "1.0", "synthetic": True,
        "counts": {"scenarios": 30, "request_groups": 15, "dev": 10, "eval": 20,
                   "dev_groups": 5, "eval_groups": 10,
                   "by_api": {"GetObject": 10, "PutObject": 10, "CopyObject": 10}},
        "graph_freeze": freeze, "label_status": STATUS,
        "label_method": "Independent document-authored label templates with programmatic resource binding",
        "graph_used_to_generate_labels": False, "aws_execution": None,
        "inclusion_minimality_verified": None,
        "split_protocol": "Fixed request groups; both encryption variants stay in one split",
        "pair_protocol": "15 requests x 2 state contexts; evaluate uncertainty by request group",
        "account_id": ACCOUNT, "region": REGION,
        "assumptions": ["Fictitious general purpose buckets, same account and region",
                        "Current versions; existing readable sources; small single-part objects",
                        "Customer-managed symmetric KMS keys; Bucket Keys disabled",
                        "No ACL, tags, Object Lock, checksum mode, multipart, SSE-C or DSSE-KMS",
                        "Fixed IAM/key/bucket policy context with no independent broad allow or explicit deny",
                        "CopyObject destination SSE-S3 only; PutObject request encryption omitted"],
        "limitations": ["No AWS resources or credentials are created or accessed",
                        "Document-based labels are provisional, not an independently proven AWS oracle",
                        "Reference plans are annotations; using them is an oracle-plan ablation",
                        "Evaluation labels are logically held out, not access-controlled in this shared file",
                        "Candidate keys are fixed hypothetical inventory, not effective keys for SSE-S3"],
        "observation_source": {"url": HEAD_URL, "section": "Response Elements",
                               "destination_url": "https://docs.aws.amazon.com/AmazonS3/latest/API/API_GetBucketEncryption.html",
                               "destination_section": "Response Syntax and Response Elements",
                               "status": "synthetic fixture, not an observed AWS response",
                               "representation": "Normalized field subsets, not complete API responses; destination SSEAlgorithm/KMSMasterKeyID/BucketKeyEnabled are flattened from the bucket encryption rule"},
    }


def _arn(uri):
    return "arn:aws:s3:::" + uri.removeprefix("s3://")


def _parameters(uri):
    bucket, key = uri.removeprefix("s3://").split("/", 1)
    return {"Bucket": bucket, "Key": key}


def _key(group_id, role):
    key_id = str(uuid.UUID(hashlib.sha256((group_id + ":" + role).encode()).hexdigest()[:32]))
    return f"arn:aws:kms:{REGION}:{ACCOUNT}:key/{key_id}"


def _case_id(group_id, encrypted):
    return "T-" + hashlib.sha256(f"v1:{group_id}:{int(encrypted)}".encode()).hexdigest()[:12]


def _gold(api, state):
    permissions = []
    for rule_id, rule in LABEL_RULES.items():
        if api not in rule["apis"]:
            continue
        resource = state[rule["role"]]
        if rule["condition"] and resource["encryption"] != rule["condition"]:
            continue
        permissions.append({"action": rule["action"], "resource": resource[rule["field"]],
                            "evidence_rule_ids": [rule_id]})
    return [sorted(permissions, key=lambda p: (p["action"], p["resource"]))]


def _task(template, encrypted):
    group, split, api, text, source, destination, body = template
    state, observations = {}, {}
    keys = {role: _key(group, role) for role in ROLES[api]}
    if source:
        source_state = {"arn": _arn(source), "encryption": "SSE-KMS" if encrypted else "SSE-S3"}
        head = {"ServerSideEncryption": "aws:kms" if encrypted else "AES256",
                "ContentLength": 4096, "BucketKeyEnabled": False}
        if encrypted:
            source_state["kms_key_arn"] = head["SSEKMSKeyId"] = keys["source"]
        state["source"], observations["source"] = source_state, {"head_object": head}
    if destination:
        destination_kms = encrypted and api == "PutObject"
        destination_state = {"arn": _arn(destination), "encryption": "SSE-KMS" if destination_kms else "SSE-S3"}
        default = {"SSEAlgorithm": "aws:kms" if destination_kms else "AES256", "BucketKeyEnabled": False}
        if destination_kms:
            destination_state["kms_key_arn"] = default["KMSMasterKeyID"] = keys["destination"]
        state["destination"] = destination_state
        observations["destination"] = {"request_encryption": None, "bucket_default_encryption": default}
    parameters = _parameters(source if api == "GetObject" else destination)
    if api == "CopyObject":
        parameters["CopySource"] = _parameters(source)
    if api == "PutObject":
        parameters["Body"] = body
    return {
        "id": _case_id(group, encrypted), "split": split, "group_id": group,
        "paired_case_id": _case_id(group, not encrypted),
        "request": text.format(source=source, destination=destination, body=body),
        "input_artifacts": {"body_utf8": body} if body is not None else {},
        "reference_plan": [{"step_id": "1", "api": api, "parameters": parameters}],
        "observations": observations, "state": state, "candidate_keys": keys,
        "gold_sets": _gold(api, state),
        "validation": {"status": STATUS, "aws_execution": None, "inclusion_minimality_verified": None},
    }


def build_dataset(graph_path="graph.json"):
    """Build deterministic scenarios without consulting graph predictions."""
    freeze = _freeze(graph_path)
    tasks = [_task(template, flag) for template in TEMPLATES for flag in (False, True)]
    random.Random(20261225).shuffle(tasks)
    data = {"schema_version": 1, "metadata": _metadata(freeze),
            "label_rules": deepcopy(LABEL_RULES), "tasks": tasks}
    validate_dataset(data, graph_path)
    return data


def _state_from_observations(api, parameters, observations):
    """Independently normalize raw fixture metadata for consistency validation."""
    if not isinstance(observations, dict) or set(observations) != set(ROLES[api]):
        raise ValueError("Observation roles do not match the API")
    state = {}
    for role in ROLES[api]:
        if role == "source":
            source = parameters if api == "GetObject" else parameters["CopySource"]
            raw = observations[role]["head_object"]
            algorithm, key = raw["ServerSideEncryption"], raw.get("SSEKMSKeyId")
            if raw.get("ContentLength") != 4096 or raw.get("BucketKeyEnabled") is not False:
                raise ValueError("Source fixture is outside the fixed object scope")
        else:
            source = parameters
            if observations[role]["request_encryption"] is not None:
                raise ValueError("These matched pairs omit request encryption options")
            raw = observations[role]["bucket_default_encryption"]
            algorithm, key = raw["SSEAlgorithm"], raw.get("KMSMasterKeyID")
            if raw.get("BucketKeyEnabled") is not False:
                raise ValueError("Bucket Keys must remain disabled")
        if algorithm not in ("AES256", "aws:kms"):
            raise ValueError("Unknown encryption metadata")
        item = {"arn": "arn:aws:s3:::" + source["Bucket"] + "/" + source["Key"],
                "encryption": "SSE-KMS" if algorithm == "aws:kms" else "SSE-S3"}
        if algorithm == "aws:kms":
            if not isinstance(key, str) or not re.fullmatch(
                    rf"arn:aws:kms:{REGION}:{ACCOUNT}:key/[0-9a-f]{{8}}(?:-[0-9a-f]{{4}}){{3}}-[0-9a-f]{{12}}", key):
                raise ValueError("SSE-KMS metadata needs a full scoped key ARN")
            item["kms_key_arn"] = key
        elif key is not None:
            raise ValueError("SSE-S3 has no effective KMS key")
        state[role] = item
    if api == "CopyObject" and state["destination"]["encryption"] != "SSE-S3":
        raise ValueError("CopyObject destination must remain SSE-S3")
    return state


def validate_dataset(data, graph_path="graph.json"):
    """Validate labels, paired splits and raw/effective state without the resolver."""
    freeze = _freeze(graph_path)
    try:
        if set(data) != {"schema_version", "metadata", "label_rules", "tasks"} or data["schema_version"] != 1:
            raise ValueError("Unsupported dataset schema")
        if data["metadata"] != _metadata(freeze) or data["label_rules"] != LABEL_RULES:
            raise ValueError("Metadata, frozen graph or document provenance was changed")
        tasks = data["tasks"]
        if not isinstance(tasks, list) or len(tasks) != 30:
            raise ValueError("Expected exactly 30 task-state scenarios")
        templates = {template[0]: template for template in TEMPLATES}
        ids, groups, requests = set(), defaultdict(list), {}
        for task in tasks:
            template = templates.get(task["group_id"])
            if template is None:
                raise ValueError("Unknown request group")
            group, split, api = template[:3]
            if task["id"] in ids or task["split"] != split:
                raise ValueError("Duplicate case ID or cross-split group leakage")
            ids.add(task["id"])
            groups[group].append(task)
            prior = requests.setdefault(task["request"], group)
            if prior != group:
                raise ValueError("A request appears in more than one group")
            reference = task["reference_plan"]
            if len(reference) != 1 or reference[0]["api"] != api:
                raise ValueError("Expected one reference API operation")
            normalized = _state_from_observations(api, reference[0]["parameters"], task["observations"])
            if normalized != task["state"]:
                raise ValueError("Raw observations contradict effective state")
            role = "destination" if api == "PutObject" else "source"
            encrypted = normalized[role]["encryption"] == "SSE-KMS"
            expected = _task(template, encrypted)
            if set(task) != set(expected):
                raise ValueError("Missing or unsupported task fields")
            if task["gold_sets"] != _gold(api, normalized):
                raise ValueError("Gold annotation disagrees with document-authored templates")
            # Curated fixtures are immutable; this also rejects extra headers and hints.
            for field in expected:
                if task[field] != expected[field]:
                    raise ValueError("Task does not match its curated template: " + field)
        if set(groups) != set(templates):
            raise ValueError("Missing request groups")
        for group, pair in groups.items():
            if len(pair) != 2 or {p["paired_case_id"] for p in pair} != {p["id"] for p in pair}:
                raise ValueError("A group must contain its two mutually linked state variants")
            if pair[0]["id"] == pair[1]["id"] or pair[0]["request"] != pair[1]["request"]:
                raise ValueError("Broken matched request pair")
        split_counts = Counter(t["split"] for t in tasks)
        api_counts = Counter(t["reference_plan"][0]["api"] for t in tasks)
        if split_counts != {"dev": 10, "eval": 20} or api_counts != {api: 10 for api in ROLES}:
            raise ValueError("Split/API coverage counts changed")
    except (KeyError, TypeError, IndexError, AttributeError) as exc:
        raise ValueError("Malformed dataset field: " + str(exc)) from exc
    return data


def planner_input(task):
    """Only user-visible task inputs: no oracle plan, state or evaluator labels."""
    return deepcopy({key: task[key] for key in ("id", "request", "input_artifacts")})


def check_graph_agreement(data, graph_path="graph.json"):
    """Check consistency only; agreement cannot establish label correctness."""
    validate_dataset(data, graph_path)
    from graph import resolve
    graph = json.loads(Path(graph_path).read_text(encoding="utf-8"))
    for task in data["tasks"]:
        result = resolve(graph, task["reference_plan"][0]["api"], task["state"])
        predicted = {(p["action"], p["resource"]) for p in result["permissions"]}
        alternatives = [{(p["action"], p["resource"]) for p in gold} for gold in task["gold_sets"]]
        if predicted not in alternatives:
            raise ValueError("Graph/annotation consistency mismatch: " + task["id"])
    return {"checked_scenarios": len(data["tasks"]), "check": "graph_label_consistency_only",
            "aws_execution": None}


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.data = build_dataset()

    def test_determinism_coverage_and_pairing(self):
        self.assertEqual(self.data, build_dataset())
        self.assertEqual(len(self.data["tasks"]), 30)
        for split, counts in (("dev", {"GetObject": 4, "PutObject": 2, "CopyObject": 4}),
                              ("eval", {"GetObject": 6, "PutObject": 8, "CopyObject": 6})):
            rows = [t for t in self.data["tasks"] if t["split"] == split]
            self.assertEqual(Counter(t["reference_plan"][0]["api"] for t in rows), counts)
        for api in ROLES:
            role = "destination" if api == "PutObject" else "source"
            rows = [t for t in self.data["tasks"] if t["reference_plan"][0]["api"] == api]
            self.assertEqual(Counter(t["state"][role]["encryption"] for t in rows), {"SSE-S3": 5, "SSE-KMS": 5})

    def test_bad_split_pair_and_duplicate_rejected(self):
        for field, value in (("split", "invalid"), ("paired_case_id", "missing"), ("id", self.data["tasks"][1]["id"])):
            with self.subTest(field=field):
                data = deepcopy(self.data)
                data["tasks"][0][field] = value
                with self.assertRaises(ValueError):
                    validate_dataset(data)

    def test_gold_and_provenance_tampering(self):
        for mode in ("gold", "provenance", "empirical_claim"):
            data = deepcopy(self.data)
            if mode == "gold":
                data["tasks"][0]["gold_sets"][0].pop()
            elif mode == "provenance":
                data["label_rules"]["DOC-READ"]["url"] = "https://example.com"
            else:
                data["tasks"][0]["validation"]["aws_execution"] = True
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                validate_dataset(data)

    def test_missing_raw_key_and_state_contradiction(self):
        task = next(t for t in self.data["tasks"] if t["reference_plan"][0]["api"] == "GetObject" and t["state"]["source"]["encryption"] == "SSE-KMS")
        del task["observations"]["source"]["head_object"]["SSEKMSKeyId"]
        with self.assertRaises(ValueError):
            validate_dataset(self.data)
        data = build_dataset()
        data["tasks"][0]["state"][next(iter(data["tasks"][0]["state"]))]["arn"] = "arn:aws:s3:::research-any/*"
        with self.assertRaises(ValueError):
            validate_dataset(data)

    def test_graph_freeze_and_generation_independence(self):
        with patch.object(Path, "read_bytes", return_value=b"changed"):
            with self.assertRaises(ValueError):
                build_dataset()
            with self.assertRaises(ValueError):
                validate_dataset(self.data)
        with patch("graph.resolve", side_effect=AssertionError("Generation must not use the graph")):
            self.assertEqual(build_dataset(), self.data)

    def test_planner_view_isolated_and_mutation_safe(self):
        for task in self.data["tasks"]:
            view = planner_input(task)
            self.assertEqual(set(view), {"id", "request", "input_artifacts"})
            view["input_artifacts"]["injected"] = True
            self.assertNotIn("injected", task["input_artifacts"])

    def test_graph_agreement_is_separate(self):
        self.assertEqual(check_graph_agreement(self.data)["checked_scenarios"], 30)


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--output", metavar="PATH", help="build data (default: dataset.json; - for stdout)")
    mode.add_argument("--validate", nargs="?", const="dataset.json", metavar="PATH", help="read-only dataset validation")
    mode.add_argument("--check-graph", nargs="?", const="dataset.json", metavar="PATH", help="read-only graph/label consistency")
    mode.add_argument("--inputs", action="store_true", help="print input-only view; create no file")
    mode.add_argument("--self-test", action="store_true", help="run inline checks; create no file")
    parser.add_argument("--split", choices=("dev", "eval"), help="required for --inputs")
    args = parser.parse_args(argv)
    if args.inputs != bool(args.split):
        parser.error("--inputs and --split dev|eval must be used together")
    try:
        if args.self_test:
            tests = unittest.defaultTestLoader.loadTestsFromTestCase(DatasetTests)
            return 0 if unittest.TextTestRunner(verbosity=2).run(tests).wasSuccessful() else 1
        if args.validate or args.check_graph or args.inputs:
            path = args.validate or args.check_graph or "dataset.json"
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            validate_dataset(data)
            if args.inputs:
                result = [planner_input(t) for t in data["tasks"] if t["split"] == args.split]
            elif args.check_graph:
                result = check_graph_agreement(data)
            else:
                result = {"status": STATUS, "counts": data["metadata"]["counts"], "aws_execution": None}
            print(json.dumps(result, ensure_ascii=False, indent=2))
        else:
            data = build_dataset()
            content = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
            if args.output == "-":
                print(content, end="")
            else:
                path = Path(args.output or "dataset.json")
                path.write_text(content, encoding="utf-8")
                print(f"Built 30 provisional scenarios (dev 10 / eval 20; 15 groups) -> {path}")
    except (OSError, ValueError) as exc:
        print("Error: " + str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
