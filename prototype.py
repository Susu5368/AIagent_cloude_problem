"""S3/KMS permission prototype: plan -> mapping -> metadata -> expansion.

Default mode uses a deliberately limited local rule planner and synthetic
metadata. Optional external adapters are explicit. No workload API is executed.
"""

import argparse
from collections import defaultdict
from copy import deepcopy
from datetime import datetime, timezone, timedelta
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import sys
import time
import unittest

from graph import KMS_ARN, S3_ARN, resolve, validate_graph
from conditional_rules import build_rules, resolve_rules, base_permissions as rule_base_permissions


ROOT = Path(__file__).resolve().parent
FROZEN_GRAPH_SHA256 = "c1da4a937a7e1323e236cf52f8b06ce879aad50cf87f0906e950d43f598372b9"
URI = re.compile(r"s3://[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]/[A-Za-z0-9._/-]+")
URI_TOKEN = re.compile(r"s3://[^\s<>\"']+")
ROLES = {"GetObject": ("source",), "PutObject": ("destination",),
         "CopyObject": ("source", "destination")}
COPY_WORDS = ("복사", "백업", "사본", "복제", "동일한", "copy", "backup")
READ_WORDS = ("가져", "읽", "내려받", "받아", "다운로드", "read", "download")
WRITE_WORDS = ("저장", "작성", "기록", "만들어", "업로드", "upload", "write")
UNSUPPORTED_WORDS = ("삭제", "지워", "이동", "옮겨", "정책", "권한 변경", "목록", "delete", "move", "listobjects")


class PrototypeError(ValueError):
    def __init__(self, stage, message, details=None):
        super().__init__(message)
        self.stage = stage
        self.details = details or {}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def error_result(exc):
    return {"status": "deferred" if getattr(exc, "stage", None) == "state" else "error",
            "stage": getattr(exc, "stage", "configuration"), "error": str(exc),
            **getattr(exc, "details", {}), "workload_execution": False, "permission_grants": False}


def _object_schema(properties):
    return {"type": "object", "properties": properties,
            "required": list(properties), "additionalProperties": False}


_location = _object_schema({"Bucket": {"type": "string"}, "Key": {"type": "string"}})
_parameters_schema = _object_schema({
    "Bucket": {"type": "string"}, "Key": {"type": "string"},
    "CopySource": {"anyOf": [_location, {"type": "null"}]},
    "Body": {"type": ["string", "null"]},
    "ServerSideEncryption": {"enum": ["AES256", "aws:kms", None], "type": ["string", "null"]},
    "SSEKMSKeyId": {"type": ["string", "null"]},
})
PLAN_SCHEMA = _object_schema({"steps": {"type": "array", "items": _object_schema({
    "step_id": {"type": "string"}, "api": {"type": "string", "enum": list(ROLES)},
    "parameters": _parameters_schema,
})}})


def _request_text(request, artifacts):
    body = (artifacts or {}).get("body_utf8")
    return request.replace(body, " ") if isinstance(body, str) and body else request


def request_uris(request, artifacts=None):
    """Validate complete ASCII URI tokens; allow Korean grammar after the URI.

    Query strings, globs and unsupported key characters must never be silently
    truncated into a different object reference. Upload body text is data.
    """
    uris = []
    for token in URI_TOKEN.findall(_request_text(request, artifacts)):
        match = URI.match(token)
        if match is None or not re.fullmatch(r"(?:(?:를|을|와|과|로|으로|에|에도|에서|의|야)[.,]?)?", token[match.end():]):
            raise ValueError("구체적인 ASCII 객체 경로만 지원합니다. 쿼리·와일드카드·미지원 문자는 사용할 수 없습니다.")
        uris.append(match.group())
    return list(dict.fromkeys(uris))


def operation_text(inputs):
    return URI_TOKEN.sub(" ", _request_text(inputs["request"], inputs["input_artifacts"])).lower()


def location(uri):
    bucket, key = uri[5:].split("/", 1)
    return {"Bucket": bucket, "Key": key}


def object_arn(parameters):
    if not isinstance(parameters, dict) or not all(isinstance(parameters.get(k), str) for k in ("Bucket", "Key")):
        raise ValueError("객체에는 Bucket과 Key 문자열이 필요합니다.")
    arn = "arn:aws:s3:::" + parameters["Bucket"] + "/" + parameters["Key"]
    if not S3_ARN.fullmatch(arn) or parameters["Bucket"].endswith("--x-s3"):
        raise ValueError("일반 목적 버킷의 구체적인 객체만 지원합니다.")
    if len(parameters["Key"].encode("utf-8")) > 1024:
        raise ValueError("객체 키가 너무 깁니다.")
    return arn


def _inputs(inputs):
    if not isinstance(inputs, dict) or set(inputs) != {"id", "request", "input_artifacts"}:
        raise ValueError("입력은 id, request, input_artifacts만 포함해야 합니다.")
    if not isinstance(inputs["id"], str) or not isinstance(inputs["request"], str) or not 1 <= len(inputs["request"]) <= 16000:
        raise ValueError("요청은 1~16000자의 문자열이어야 합니다.")
    artifacts = inputs["input_artifacts"]
    if not isinstance(artifacts, dict) or set(artifacts) - {"body_utf8", "requested_encryption"}:
        raise ValueError("지원하지 않는 입력 자료입니다.")
    if "body_utf8" in artifacts and (not isinstance(artifacts["body_utf8"], str) or len(artifacts["body_utf8"].encode("utf-8")) > 65536):
        raise ValueError("업로드 본문은 64 KiB 이하 문자열이어야 합니다.")
    override = artifacts.get("requested_encryption")
    if override is not None:
        if not isinstance(override, dict) or set(override) != {"algorithm", "kms_key_arn"}:
            raise ValueError("암호화 옵션에는 algorithm과 kms_key_arn이 필요합니다.")
        if override["algorithm"] not in ("AES256", "aws:kms"):
            raise ValueError("SSE-S3 또는 고객 관리 키의 SSE-KMS만 지원합니다.")
        if override["algorithm"] == "aws:kms":
            if not isinstance(override["kms_key_arn"], str) or not KMS_ARN.fullmatch(override["kms_key_arn"]):
                raise ValueError("명시적 SSE-KMS 요청에는 전체 키 ARN이 필요합니다.")
        elif override["kms_key_arn"] is not None:
            raise ValueError("SSE-S3 요청에 KMS 키를 지정할 수 없습니다.")
    if any(word in operation_text(inputs) for word in UNSUPPORTED_WORDS):
        raise ValueError("삭제·이동·목록·정책 변경은 현재 시제품 범위 밖입니다.")
    if not request_uris(inputs["request"], artifacts):
        raise ValueError("요청에 s3://버킷/객체 형식의 구체적인 ASCII 경로가 필요합니다.")
    return deepcopy(inputs)


class RulePlanner:
    """Limited local demonstration planner; never presented as an LLM."""
    def plan(self, inputs):
        started = time.perf_counter()
        inputs = _inputs(inputs)
        request, artifacts = operation_text(inputs), inputs["input_artifacts"]
        uris = request_uris(inputs["request"], artifacts)
        if len(uris) == 2 and any(word in request for word in COPY_WORDS):
            api, parameters = "CopyObject", location(uris[1])
            parameters["CopySource"] = location(uris[0])
        elif len(uris) == 1 and any(word in request for word in WRITE_WORDS):
            if "body_utf8" not in artifacts:
                raise ValueError("업로드할 본문을 body_utf8 입력 자료로 지정해 주세요.")
            api, parameters = "PutObject", location(uris[0])
            parameters["Body"] = artifacts["body_utf8"]
        elif len(uris) == 1 and any(word in request for word in READ_WORDS):
            api, parameters = "GetObject", location(uris[0])
        else:
            raise ValueError("로컬 규칙으로 계획할 수 없는 요청입니다. 구체적인 읽기·저장·복사 요청을 사용해 주세요.")
        override = artifacts.get("requested_encryption")
        if override and api != "GetObject":
            parameters["ServerSideEncryption"] = override["algorithm"]
            if override["kms_key_arn"]:
                parameters["SSEKMSKeyId"] = override["kms_key_arn"]
        return {"plan": {"steps": [{"step_id": "1", "api": api, "parameters": parameters}]},
                "metadata": {"provider": "local_rules", "model": None, "usage": None,
                             "elapsed_seconds": time.perf_counter() - started}}


def validate_plan(plan, inputs):
    inputs = _inputs(inputs)
    if not isinstance(plan, dict) or set(plan) != {"steps"} or not isinstance(plan["steps"], list) or not 1 <= len(plan["steps"]) <= 8:
        raise ValueError("계획에는 1~8개 단계가 필요합니다.")
    normalized, ids, used, produced = [], set(), set(), set()
    artifacts = inputs["input_artifacts"]
    mentioned = {"arn:aws:s3:::" + uri[5:] for uri in request_uris(inputs["request"], artifacts)}
    for step in plan["steps"]:
        if not isinstance(step, dict) or set(step) != {"step_id", "api", "parameters"}:
            raise ValueError("계획 단계에 지원하지 않는 필드가 있습니다.")
        sid, api, params = step["step_id"], step["api"], step["parameters"]
        if not isinstance(sid, str) or not sid or sid in ids or not isinstance(api, str) or api not in ROLES or not isinstance(params, dict):
            raise ValueError("단계 ID 또는 API가 잘못되었습니다.")
        ids.add(sid)
        if set(params) - {"Bucket", "Key", "CopySource", "Body", "ServerSideEncryption", "SSEKMSKeyId"}:
            raise ValueError("지원하지 않는 SDK 인자입니다.")
        params = {key: value for key, value in params.items() if value is not None}
        allowed = {"Bucket", "Key"}
        if api == "CopyObject":
            allowed.add("CopySource")
        if api == "PutObject":
            allowed.add("Body")
        if api != "GetObject":
            allowed.update({"ServerSideEncryption", "SSEKMSKeyId"})
        if set(params) - allowed:
            raise ValueError("IAM 이름이나 미지원 SDK 인자를 계획에 넣을 수 없습니다.")
        target = object_arn(params)
        resources = {target}
        if api == "CopyObject":
            source = params.get("CopySource")
            if not isinstance(source, dict) or set(source) != {"Bucket", "Key"}:
                raise ValueError("복사 원본에는 Bucket과 Key만 필요합니다.")
            source_arn = object_arn(source)
            resources.add(source_arn)
            if source_arn in produced:
                raise ValueError("이전 단계에서 생성할 객체의 상태는 아직 조회할 수 없습니다.")
            if source_arn == target:
                raise ValueError("같은 객체로의 자기 복사는 지원하지 않습니다.")
        elif api == "GetObject" and target in produced:
            raise ValueError("이전 단계에서 생성할 객체를 읽는 계획은 지원하지 않습니다.")
        if not resources <= mentioned:
            raise ValueError("계획의 자원은 사용자 요청에 명시된 객체여야 합니다.")
        used.update(resources)
        if api == "PutObject":
            if "body_utf8" not in artifacts or params.get("Body") != artifacts["body_utf8"]:
                raise ValueError("계획의 업로드 본문이 사용자 입력과 다릅니다.")
        if api != "GetObject":
            override = artifacts.get("requested_encryption")
            expected = {} if override is None else {"ServerSideEncryption": override["algorithm"]}
            if override and override["kms_key_arn"]:
                expected["SSEKMSKeyId"] = override["kms_key_arn"]
            actual = {k: params[k] for k in ("ServerSideEncryption", "SSEKMSKeyId") if k in params}
            if actual != expected:
                raise ValueError("암호화 옵션은 사용자가 명시한 입력과 일치해야 합니다.")
            if target in produced:
                raise ValueError("같은 대상을 반복 변경하는 계획은 지원하지 않습니다.")
            produced.add(target)
        normalized.append({"step_id": sid, "api": api, "parameters": params})
    if used != mentioned:
        raise ValueError("요청의 일부 자원이 계획에서 누락되었습니다.")
    return {"steps": normalized}


class FixtureMetadataProvider:
    """A selected synthetic snapshot, built from request URIs and observations.

    Current fixtures list CopyObject source before destination in request text.
    No reference plan, effective state, candidate keys or labels are consulted.
    """
    def __init__(self, task):
        observations = deepcopy(task["observations"])
        uris = request_uris(task["request"], task["input_artifacts"])
        expected_count = len(observations)
        if set(observations) - {"source", "destination"} or len(uris) != expected_count:
            raise ValueError("합성 스냅샷의 경로와 관측 자료가 맞지 않습니다.")
        self.heads, self.defaults, self.known_keys = {}, {}, set()
        if "source" in observations:
            self.heads[uris[0]] = observations["source"]["head_object"]
        if "destination" in observations:
            self.defaults[location(uris[-1])["Bucket"]] = observations["destination"]["bucket_default_encryption"]
        for raw in list(self.heads.values()) + list(self.defaults.values()):
            key = raw.get("SSEKMSKeyId", raw.get("KMSMasterKeyID"))
            if key:
                self.known_keys.add(key)
        self.query_log = []
        self.metadata = {"provider": "synthetic_fixture", "case_id": task["id"],
                         "freshness": "authored synthetic snapshot; not queried from AWS",
                         "observation_mode": "synthetic", "observed_at": None}

    def _read(self, operation, resource, values, key):
        record = {"operation": operation, "resource": resource, "source": "fixture",
                  "requested_at": utc_now(), "observed_at": None, "status": "failed"}
        self.query_log.append(record)
        try:
            if key not in values:
                raise ValueError("선택한 합성 스냅샷에 해당 자원의 메타데이터가 없습니다.")
            record["status"] = "ok"
            return deepcopy(values[key])
        finally:
            record["retrieved_at"] = utc_now()

    def head_object(self, bucket, key):
        uri = f"s3://{bucket}/{key}"
        return self._read("HeadObject", uri, self.heads, uri)

    def validate_bucket(self, bucket):
        if bucket not in self.defaults:
            raise ValueError("선택한 합성 스냅샷에 대상 버킷이 없습니다.")
        return bucket

    def get_bucket_encryption(self, bucket, verify_default_key=True):
        return self._read("GetBucketEncryption", bucket, self.defaults, bucket)

    def validate_kms_key(self, arn):
        if arn not in self.known_keys or not KMS_ARN.fullmatch(arn):
            raise ValueError("합성 스냅샷에 확인된 고객 관리 키가 없습니다.")
        return arn


def state_for_step(step, provider):
    params, api = step["parameters"], step["api"]
    state, observations = {}, {}
    for role in ROLES[api]:
        coordinates = params["CopySource"] if role == "source" and api == "CopyObject" else params
        arn = object_arn(coordinates)
        if role == "source":
            raw = provider.head_object(coordinates["Bucket"], coordinates["Key"])
            observations[role] = {"head_object": raw}
            algorithm, key = raw.get("ServerSideEncryption"), raw.get("SSEKMSKeyId")
            size = raw.get("ContentLength")
            if not isinstance(size, int) or isinstance(size, bool) or not 0 <= size <= 5 * 1024**3:
                raise ValueError("원본 크기가 불명확하거나 단일 요청 범위 밖입니다.")
        else:
            override = params.get("ServerSideEncryption")
            if override == "AES256":
                provider.validate_bucket(coordinates["Bucket"])
                default, raw = None, {"BucketKeyEnabled": False}
            else:
                default = provider.get_bucket_encryption(coordinates["Bucket"], verify_default_key=override is None)
                raw = default
            algorithm = override if override is not None else raw.get("SSEAlgorithm")
            key = params.get("SSEKMSKeyId") if override is not None else raw.get("KMSMasterKeyID")
            observations[role] = {"bucket_default_encryption": default,
                                  "request_encryption": {k: params[k] for k in ("ServerSideEncryption", "SSEKMSKeyId") if k in params},
                                  "effective_source": "request" if override else "bucket_default"}
        if raw.get("BucketKeyEnabled", False) is not False:
            raise ValueError("S3 Bucket Key 설정은 현재 범위 밖입니다.")
        if algorithm not in ("AES256", "aws:kms"):
            raise ValueError("암호화 상태가 불명확하거나 지원하지 않는 방식입니다.")
        item = {"arn": arn, "encryption": "SSE-S3" if algorithm == "AES256" else "SSE-KMS"}
        if algorithm == "aws:kms":
            if not isinstance(key, str) or not KMS_ARN.fullmatch(key):
                raise ValueError("SSE-KMS에는 전체 고객 관리 키 ARN이 필요합니다.")
            provider.validate_kms_key(key)
            item["kms_key_arn"] = key
        elif key is not None:
            raise ValueError("SSE-S3 상태에 예상치 못한 KMS 키가 있습니다.")
        state[role] = item
    return state, observations


def load_graph():
    data = (ROOT / "graph.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != FROZEN_GRAPH_SHA256:
        raise ValueError("고정된 그래프가 변경되었습니다. 버전을 먼저 확인해 주세요.")
    graph = json.loads(data.decode("utf-8"))
    validate_graph(graph)
    return graph


def base_permissions(graph, step):
    nodes = {node["id"]: node for node in graph["nodes"]}
    start = next(n["id"] for n in graph["nodes"] if n.get("api") == step["api"])
    permissions = []
    for edge in graph["edges"]:
        if edge["source"] == start and edge["relation"] == "required":
            node = nodes[edge["target"]]
            role, field = node["binding"].split(".")
            if field != "arn":
                raise ValueError("상태 조회 전 기본 매핑에 미지원 키 의존성이 있습니다.")
            coords = step["parameters"]["CopySource"] if step["api"] == "CopyObject" and role == "source" else step["parameters"]
            permissions.append({"action": node["action"], "resource": object_arn(coords), "rule_id": edge["id"]})
    return permissions


def state_context(provider, max_state_age):
    """Record retrieval separately from real observation; reject stale live reads."""
    now = datetime.now(timezone.utc)
    injected = provider.metadata.get("observation_mode") == "injected_session"
    live = provider.metadata.get("provider") == "aws" and not injected
    observed = []
    if live:
        for query in provider.query_log:
            if query.get("status") != "ok":
                continue
            value = query.get("observed_at")
            if not isinstance(value, str):
                raise ValueError("실제 AWS 조회 시각을 확인할 수 없어 재조회가 필요합니다.")
            try:
                stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
                age = (now - stamp).total_seconds()
            except (ValueError, TypeError):
                raise ValueError("AWS 조회 시각이 잘못되어 재조회가 필요합니다.") from None
            if not 0 <= age <= max_state_age:
                raise ValueError("AWS 상태가 오래되었거나 조회 시각이 잘못되었습니다. 새 조회로 재판정해 주세요.")
            observed.append(stamp)
        if not observed:
            raise ValueError("실제 AWS 조회 기록이 없어 상태를 검증할 수 없습니다.")
    earliest = min(observed) if observed else None
    return {"source": provider.metadata.get("provider"), "retrieved_at": now.isoformat(),
            "observed_at": earliest.isoformat() if earliest else None,
            "expires_at": (earliest + timedelta(seconds=max_state_age)).isoformat() if earliest else None,
            "max_age_seconds": max_state_age if live else None,
            "freshness": "live_query_window" if live else ("injected_session_not_live" if injected else "synthetic_snapshot_not_live"),
            "reuse_policy": "requery for every judgment; no execution-time consistency guarantee"}


def run_pipeline(inputs, planner, provider, graph=None, permission_method="rules", max_state_age=300):
    started, timings = time.perf_counter(), defaultdict(float)
    tick, generated = started, None
    stage = "plan"
    try:
        inputs = _inputs(inputs)
        if permission_method not in {"rules", "graph"}:
            raise ValueError("권한 판정 방식은 rules 또는 graph여야 합니다.")
        if isinstance(max_state_age, bool) or not isinstance(max_state_age, (int, float)) or not 0 < max_state_age <= 3600:
            raise ValueError("상태 유효 기간은 0초 초과 3600초 이하여야 합니다.")
        rules = build_rules() if permission_method == "rules" else None
        graph_digest = None
        if permission_method == "graph":
            if graph is None:
                graph, graph_digest = load_graph(), FROZEN_GRAPH_SHA256
            else:
                graph = validate_graph(graph)
                graph_digest = hashlib.sha256(json.dumps(graph, sort_keys=True).encode()).hexdigest()
        rules_digest = hashlib.sha256(json.dumps(rules, sort_keys=True).encode()).hexdigest() if rules else None
        tick = time.perf_counter()
        generated = planner.plan(deepcopy(inputs))
        plan = validate_plan(generated["plan"], inputs)
        timings[stage] = time.perf_counter() - tick
        if provider.metadata.get("provider") == "aws":
            stage = "state"
            if getattr(provider, "_judgment_started", False):
                raise ValueError("매 판정마다 새 AwsMetadataProvider가 필요합니다. 이전 조회 캐시를 재사용하지 않습니다.")
            provider._judgment_started = True
        steps, merged = [], {}
        sources = {edge["id"]: {"url": edge["source_url"], "section": edge["section"],
                                  "checked_on": edge["checked_on"]} for edge in graph["edges"]} if permission_method == "graph" else {}
        for step in plan["steps"]:
            stage, tick = "mapping", time.perf_counter()
            base = rule_base_permissions(step, rules) if rules else base_permissions(graph, step)
            timings[stage] += time.perf_counter() - tick
            stage, tick = "state", time.perf_counter()
            state, observations = state_for_step(step, provider)
            context = state_context(provider, max_state_age)
            timings[stage] += time.perf_counter() - tick
            stage, tick = "expansion", time.perf_counter()
            result = resolve_rules(step["api"], state, rules) if rules else resolve(graph, step["api"], state)
            timings[stage] += time.perf_counter() - tick
            for permission in result["permissions"]:
                for evidence in permission["evidence"]:
                    evidence.setdefault("sources", [sources[rid] for rid in evidence["rule_ids"]] if sources else [])
                    evidence["observed_state"] = deepcopy(state)
                    evidence["state_context"] = deepcopy(context)
                identity = permission["action"], permission["resource"]
                item = merged.setdefault(identity, {"action": identity[0], "resource": identity[1], "evidence": []})
                for evidence in permission["evidence"]:
                    item["evidence"].append({"step_id": step["step_id"], **deepcopy(evidence)})
            steps.append({**step, "base_permissions": base, "state": state,
                          "observations": observations, "state_context": context, "evaluations": result["evaluations"],
                          "permissions": result["permissions"],
                          "difficulty_level": 3 if any(v["encryption"] == "SSE-KMS" for v in state.values()) else (2 if len(base) > 1 else 1)})
        stage, tick = "state", time.perf_counter()
        # Recheck the oldest read after all steps; a slow later lookup may stale an earlier one.
        state_context(provider, max_state_age)
        pipeline_seconds = time.perf_counter() - started
        setup_seconds = provider.metadata.get("initialization_seconds", 0.0)
        return {"status": "ok", "verification": "permission_candidates_only; no AWS execution or minimality claim",
                "request_id": inputs["id"], "plan": plan, "planner": generated["metadata"],
                "state_provider": deepcopy(provider.metadata), "steps": steps,
                "difficulty_level": max(s["difficulty_level"] for s in steps),
                "permissions": [merged[key] for key in sorted(merged)],
                "queries": deepcopy(provider.query_log), "permission_method": permission_method,
                "rules_version": rules["metadata"]["version"] if rules else None,
                "rules_sha256": rules_digest, "graph_sha256": graph_digest,
                "metrics": {"stages_seconds": dict(timings), "pipeline_seconds": pipeline_seconds,
                            "provider_setup_seconds": setup_seconds, "total_seconds": pipeline_seconds + setup_seconds,
                            "metadata_queries": len(provider.query_log), "llm_usage": generated["metadata"].get("usage")},
                "workload_execution": False, "permission_grants": False}
    except (ValueError, KeyError, TypeError, IndexError) as exc:
        if isinstance(exc, PrototypeError):
            raise
        timings[stage] += time.perf_counter() - tick
        pipeline_seconds = time.perf_counter() - started
        setup_seconds = provider.metadata.get("initialization_seconds", 0.0)
        raise PrototypeError(stage, str(exc), {
            "queries": deepcopy(provider.query_log), "state_provider": deepcopy(provider.metadata),
            "metrics": {"pipeline_seconds": pipeline_seconds, "stages_seconds": dict(timings),
                        "provider_setup_seconds": setup_seconds, "total_seconds": pipeline_seconds + setup_seconds,
                        "metadata_queries": len(provider.query_log),
                        "llm_usage": generated["metadata"].get("usage") if generated else None},
        }) from exc


def catalog(include_eval=False):
    data = json.loads((ROOT / "dataset.json").read_text(encoding="utf-8"))
    return [task for task in data["tasks"] if task["split"] == "dev" or include_eval]


def select_case(case_id=None, include_eval=False):
    tasks = catalog(include_eval)
    if case_id is None:
        return next(t for t in tasks if set(t["observations"]) == {"source", "destination"}
                    and t["observations"]["source"]["head_object"].get("ServerSideEncryption") == "aws:kms")
    for task in tasks:
        if task["id"] == case_id:
            return task
    raise ValueError("사례가 없거나 평가 사례가 숨겨져 있습니다. 평가 기능 확인에는 --include-eval이 필요합니다.")


def case_inputs(task, request=None, body=None):
    inputs = {"id": task["id"], "request": task["request"] if request is None else request,
              "input_artifacts": deepcopy(task["input_artifacts"])}
    if body is not None:
        inputs["input_artifacts"]["body_utf8"] = body
    return inputs


PAGE = r'''<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>조건부 권한 판정 시제품</title><style>
:root{font-family:system-ui,"Malgun Gothic",sans-serif;color:#20352e;background:#f4f6f2}*{box-sizing:border-box}body{margin:0}main{max-width:1180px;margin:42px auto;padding:0 24px}h1{font-size:32px;letter-spacing:-1px;margin:10px 0}h2{font-size:18px;margin:0 0 16px}p{line-height:1.7;color:#5b6c63}.tag{font-size:12px;color:#176b4d;background:#e1eee5;padding:7px 11px;border-radius:30px;display:inline-block}.layout{display:grid;grid-template-columns:380px 1fr;gap:22px;margin-top:26px}.panel{background:white;border:1px solid #dce4dc;border-radius:16px;padding:24px}label{display:block;font-size:13px;font-weight:600;margin:18px 0 8px}select,textarea{width:100%;padding:12px;border:1px solid #cdd8cf;border-radius:8px;background:#fcfdfb;font:inherit;font-size:13px;color:#23372b}textarea{resize:vertical;line-height:1.6}button{width:100%;margin-top:18px;border:0;border-radius:8px;padding:14px;background:#196247;color:white;font-weight:700;cursor:pointer}button:disabled{opacity:.5}.flow{display:grid;grid-template-columns:repeat(4,1fr);gap:7px;margin:16px 0 24px}.stage{padding:12px 7px;background:#edf3ed;border-radius:8px;text-align:center;font-size:12px}.small{font-size:12px;color:#62766a}.empty{padding:60px 10px;text-align:center;color:#819287}table{width:100%;border-collapse:collapse;font-size:13px}th,td{text-align:left;border-bottom:1px solid #e4eae3;padding:12px 7px;vertical-align:top}td{overflow-wrap:anywhere}th{color:#637569;font-size:12px}.action{font-family:monospace;white-space:nowrap;color:#15563e}details{margin-top:22px}summary{cursor:pointer;color:#365b47;font-size:13px}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px;padding:16px;background:#f5f7f3;border-radius:8px;max-height:440px;overflow:auto}.error{background:#fff1eb;color:#9b3b20;padding:14px;border-radius:8px}.ok{color:#176247;font-size:13px}.stats{font-size:12px;color:#607669;margin-bottom:18px}@media(max-width:850px){main{margin:24px auto}.layout{grid-template-columns:1fr}.flow{grid-template-columns:repeat(2,1fr)}}
</style></head><body><main><span class="tag">연구 시제품 · 로컬 규칙 계획 / 합성 메타데이터</span><h1>자원 상태에 맞는 권한을 선택합니다</h1><p>기본 권한을 정하고, 암호화 상태에 맞는 규칙으로 해당 키에만 KMS 권한을 추가합니다.</p><div class="layout"><section class="panel"><h2>업무 요청</h2><label for="cases">개발 사례의 상태 스냅샷</label><select id="cases"></select><p class="small" id="context"></p><label for="request">요청 문장</label><textarea id="request" rows="6"></textarea><label for="body">업로드 본문 (저장 요청일 때)</label><textarea id="body" rows="3"></textarea><button id="run">권한 판정</button><p class="small">개발 사례 10개로 시연합니다. 선택한 스냅샷에 있는 객체를 사용해 주세요. 요청된 업무 실행과 권한 부여는 수행하지 않습니다.</p></section><section class="panel"><h2>판정 흐름과 결과</h2><div class="flow"><div class="stage">1 · API 계획</div><div class="stage">2 · 기본 권한</div><div class="stage">3 · 자원 상태</div><div class="stage">4 · 조건부 규칙 적용</div></div><div id="status" class="empty">사례를 선택하고 권한 판정을 실행해 주세요.</div><div id="result" hidden><p id="stats" class="stats"></p><table><thead><tr><th>필요 권한</th><th>대상 자원</th><th>추가 근거</th></tr></thead><tbody id="rows"></tbody></table><details><summary>단계별 계획·상태·규칙 근거 보기</summary><pre id="trace"></pre></details></div></section></div></main><script>
let cases=[];const $=id=>document.getElementById(id);async function load(){const response=await fetch('/api/cases');const data=await response.json();if(!response.ok)throw Error(data.error||'사례를 불러오지 못했습니다.');cases=data.cases;for(const c of cases){const option=document.createElement('option');option.value=c.id;option.textContent=c.id+' · '+c.context;$('cases').append(option)}select()}function select(){const c=cases.find(x=>x.id===$('cases').value);if(!c)return;$('request').value=c.request;$('body').value=c.input_artifacts.body_utf8||'';$('context').textContent=c.context}function message(text,error=false){$('status').hidden=false;$('status').className=error?'error':'ok';$('status').textContent=text}async function run(){$('run').disabled=true;$('result').hidden=true;message('계획과 메타데이터를 확인하고 있습니다…');try{const c=cases.find(x=>x.id===$('cases').value);const payload={case_id:c.id,request:$('request').value};if('body_utf8'in c.input_artifacts||$('body').value)payload.body_utf8=$('body').value;const response=await fetch('/api/run',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});const data=await response.json();if(!response.ok)throw Error((data.stage?'['+data.stage+'] ':'')+(data.error||'판정 실패'));message('권한 후보 '+data.permissions.length+'개를 확인했습니다.');$('rows').replaceChildren();for(const p of data.permissions){const tr=document.createElement('tr');const values=[p.action,p.resource,p.evidence.map(e=>e.reasons.join(' / ')+' ['+e.rule_ids.join(', ')+']').join('; ')];values.forEach((value,i)=>{const td=document.createElement('td');td.textContent=value;if(i===0)td.className='action';tr.append(td)});$('rows').append(tr)}$('stats').textContent='판정: 상태 기반 규칙표 · 난도 '+data.difficulty_level+'단계 · 상태: 합성 스냅샷 · 조회 '+data.metrics.metadata_queries+'회 · '+(data.metrics.total_seconds*1000).toFixed(1)+' ms';$('trace').textContent=JSON.stringify(data,null,2);$('result').hidden=false}catch(error){message(error.message,true)}finally{$('run').disabled=false}}$('cases').addEventListener('change',select);$('run').addEventListener('click',run);load().catch(e=>message(e.message,true));
</script></body></html>'''


def web_handler():
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def allowed(self):
            port = self.server.server_address[1]
            hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
            origin = self.headers.get("Origin")
            return self.headers.get("Host") in hosts and (origin is None or origin in {"http://" + host for host in hosts})

        def reply(self, status, data, html=False):
            content = data.encode("utf-8") if html else json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8" if html else "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self):
            if not self.allowed():
                return self.reply(403, {"error": "허용되지 않은 로컬 요청입니다."})
            if self.path == "/":
                return self.reply(200, PAGE, html=True)
            if self.path == "/health":
                return self.reply(200, {"status": "ok", "mode": "offline_fixture"})
            if self.path == "/api/cases":
                cases = []
                for task in catalog():
                    obs = task["observations"]
                    context = ", ".join(role + ": " + (item["head_object"]["ServerSideEncryption"] if role == "source" else item["bucket_default_encryption"]["SSEAlgorithm"]) for role, item in obs.items())
                    cases.append({**case_inputs(task), "context": context})
                return self.reply(200, {"cases": cases})
            self.reply(404, {"error": "없는 경로입니다."})

        def do_POST(self):
            if not self.allowed():
                return self.reply(403, {"error": "허용되지 않은 로컬 요청입니다."})
            if self.path != "/api/run":
                return self.reply(404, {"error": "없는 경로입니다."})
            if self.headers.get("Content-Type", "").split(";")[0].strip() != "application/json":
                return self.reply(415, {"error": "application/json이 필요합니다."})
            try:
                if self.headers.get("Transfer-Encoding"):
                    raise ValueError("고정 길이 요청만 지원합니다.")
                length = int(self.headers.get("Content-Length", "0"))
                if not 1 <= length <= 131072:
                    return self.reply(413, {"error": "요청 크기 범위를 벗어났습니다."})
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                if not isinstance(payload, dict) or set(payload) - {"case_id", "request", "body_utf8"}:
                    raise ValueError("지원하지 않는 입력 필드입니다.")
                task = select_case(payload.get("case_id"))
                inputs = case_inputs(task, payload.get("request"), payload.get("body_utf8"))
                result = run_pipeline(inputs, RulePlanner(), FixtureMetadataProvider(task))
                self.reply(200, result)
            except (ValueError, KeyError, UnicodeError, TypeError) as exc:
                self.reply(400, error_result(exc))
    return Handler


class PrototypeTests(unittest.TestCase):
    def test_rules_are_default_without_loading_graph(self):
        from unittest.mock import patch
        task = select_case()
        with patch(__name__ + ".load_graph", side_effect=AssertionError("Graph must be optional")), \
             patch(__name__ + ".resolve", side_effect=AssertionError("No graph traversal")):
            result = run_pipeline(case_inputs(task), RulePlanner(), FixtureMetadataProvider(task))
        self.assertEqual(result["permission_method"], "rules")
        self.assertIsNone(result["graph_sha256"])
        self.assertEqual(result["difficulty_level"], 3)
        self.assertTrue(result["rules_sha256"])
        for permission in result["permissions"]:
            evidence = permission["evidence"][0]
            self.assertTrue(evidence["sources"][0]["url"].startswith("https://docs.aws.amazon.com/"))
            self.assertEqual(evidence["observed_state"], result["steps"][0]["state"])
            self.assertIsNone(evidence["state_context"]["observed_at"])
            self.assertTrue(evidence["state_context"]["retrieved_at"])

    def test_graph_comparison_uses_same_plan_and_snapshot(self):
        for task in catalog():
            with self.subTest(case=task["id"]):
                rules = run_pipeline(case_inputs(task), RulePlanner(), FixtureMetadataProvider(task))
                graph = run_pipeline(case_inputs(task), RulePlanner(), FixtureMetadataProvider(task), permission_method="graph")
                pairs = lambda result: {(p["action"], p["resource"]) for p in result["permissions"]}
                self.assertEqual(pairs(rules), pairs(graph))
                self.assertEqual(rules["plan"], graph["plan"])
                self.assertEqual(rules["steps"][0]["state"], graph["steps"][0]["state"])

    def test_query_failure_defers_without_partial_permissions(self):
        from unittest.mock import patch
        task = select_case()
        provider = FixtureMetadataProvider(task)
        provider.heads.clear()
        with patch(__name__ + ".resolve_rules") as expansion, self.assertRaises(PrototypeError) as caught:
            run_pipeline(case_inputs(task), RulePlanner(), provider)
        expansion.assert_not_called()
        result = error_result(caught.exception)
        self.assertEqual(result["status"], "deferred")
        self.assertNotIn("permissions", result)
        self.assertEqual(result["queries"][0]["status"], "failed")
        self.assertEqual(result["metrics"]["metadata_queries"], 1)

    def test_stale_or_undated_live_observations_defer(self):
        provider = FixtureMetadataProvider(select_case())
        provider.metadata["provider"] = "aws"
        now = datetime.now(timezone.utc)
        for stamp in (None, (now - timedelta(seconds=301)).isoformat(),
                      (now + timedelta(seconds=60)).isoformat(), "invalid"):
            provider.query_log = [{"status": "ok", "observed_at": stamp}]
            with self.subTest(stamp=stamp), self.assertRaises(ValueError):
                state_context(provider, 300)
        provider.query_log = [{"status": "ok", "observed_at": now.isoformat()}]
        self.assertEqual(state_context(provider, 300)["freshness"], "live_query_window")

    def test_injected_session_is_not_live_and_cannot_be_reused(self):
        task = select_case()
        provider = FixtureMetadataProvider(task)
        provider.metadata.update(provider="aws", observation_mode="injected_session")
        result = run_pipeline(case_inputs(task), RulePlanner(), provider)
        self.assertEqual(result["steps"][0]["state_context"]["freshness"], "injected_session_not_live")
        with self.assertRaises(PrototypeError) as caught:
            run_pipeline(case_inputs(task), RulePlanner(), provider)
        self.assertEqual(caught.exception.stage, "state")

    def test_development_pipeline_without_oracle(self):
        for task in catalog():
            with self.subTest(case=task["id"]):
                result = run_pipeline(case_inputs(task), RulePlanner(), FixtureMetadataProvider(task))
                self.assertEqual(result["status"], "ok")
                self.assertFalse(result["workload_execution"])
                self.assertEqual(len(result["plan"]["steps"]), 1)

    def test_poisoned_annotations_do_not_change_predictions(self):
        task = deepcopy(select_case())
        first = run_pipeline(case_inputs(task), RulePlanner(), FixtureMetadataProvider(task))
        task["state"] = task["reference_plan"] = task["gold_sets"] = task["candidate_keys"] = "poison"
        second = run_pipeline(case_inputs(task), RulePlanner(), FixtureMetadataProvider(task))
        for result in (first, second):
            for permission in result["permissions"]:
                for evidence in permission["evidence"]:
                    evidence["state_context"].pop("retrieved_at")
        self.assertEqual(first["permissions"], second["permissions"])
        self.assertEqual(first["plan"], second["plan"])

    def test_copy_kms_and_s3_snapshots_are_isolated(self):
        first = select_case()
        paired = select_case(first["paired_case_id"])
        for task, expected in ((first, 3), (paired, 2)):
            output = run_pipeline(case_inputs(task), RulePlanner(), FixtureMetadataProvider(task))
            self.assertEqual(len(output["permissions"]), expected)

    def test_unknown_state_and_key_fail(self):
        for value in (None, "aws:kms"):
            task = deepcopy(select_case())
            raw = task["observations"]["source"]["head_object"]
            raw["ServerSideEncryption"] = value
            raw.pop("SSEKMSKeyId", None)
            with self.assertRaises(PrototypeError) as ctx:
                run_pipeline(case_inputs(task), RulePlanner(), FixtureMetadataProvider(task))
            self.assertEqual(ctx.exception.stage, "state")

    def test_model_invented_resource_and_option_rejected(self):
        inputs = case_inputs(select_case())
        plan = RulePlanner().plan(inputs)["plan"]
        for mode in ("resource", "encryption", "action"):
            mutated = deepcopy(plan)
            params = mutated["steps"][0]["parameters"]
            if mode == "resource":
                params["Bucket"] = "unrequested-bucket"
            elif mode == "encryption":
                params["ServerSideEncryption"] = "AES256"
            else:
                params["Action"] = "s3:*"
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                validate_plan(mutated, inputs)

    def test_explicit_s3_override_beats_kms_default(self):
        task = next(t for t in catalog() if "body_utf8" in t["input_artifacts"]
                    and t["observations"]["destination"]["bucket_default_encryption"]["SSEAlgorithm"] == "aws:kms")
        inputs = case_inputs(task)
        inputs["input_artifacts"]["requested_encryption"] = {"algorithm": "AES256", "kms_key_arn": None}
        result = run_pipeline(inputs, RulePlanner(), FixtureMetadataProvider(task))
        self.assertEqual({p["action"] for p in result["permissions"]}, {"s3:PutObject"})
        self.assertEqual(result["steps"][0]["observations"]["destination"]["effective_source"], "request")
        self.assertIsNone(result["steps"][0]["observations"]["destination"]["bucket_default_encryption"])
        self.assertEqual(result["queries"], [])

    def test_complete_uri_tokens_and_payload_data(self):
        for suffix in ("?versionId=123", "*", "#fragment", "%20part", "+part", "한글.txt"):
            with self.subTest(suffix=suffix), self.assertRaises(ValueError):
                RulePlanner().plan({"id": "test", "request": "Read s3://research-one/file.txt" + suffix,
                                    "input_artifacts": {}})
        inputs = {"id": "test", "request": "s3://research-one/move.txt에 다음 내용을 저장해 줘: delete 목록 s3://payload-data/ignored.txt",
                  "input_artifacts": {"body_utf8": "delete 목록 s3://payload-data/ignored.txt"}}
        plan = RulePlanner().plan(inputs)["plan"]
        self.assertEqual(validate_plan(plan, inputs)["steps"][0]["parameters"]["Body"], inputs["input_artifacts"]["body_utf8"])

    def test_no_unsupported_or_ambiguous_rule_plans(self):
        for request in ("s3://research-one/file.txt 삭제해 줘", "s3://research-one/file.txt 처리해 줘"):
            with self.subTest(request=request), self.assertRaises(ValueError):
                RulePlanner().plan({"id": "test", "request": request, "input_artifacts": {}})

    def test_eval_hidden_and_body_required(self):
        evaluation = next(t for t in catalog(True) if t["split"] == "eval")
        with self.assertRaises(ValueError):
            select_case(evaluation["id"])
        with self.assertRaises(ValueError):
            RulePlanner().plan({"id": "test", "request": "s3://research-one/file.txt 저장해 줘", "input_artifacts": {}})

    def test_multiple_steps_deduplicate_and_reject_projected_reads(self):
        task = select_case()
        inputs = case_inputs(task)
        copying = RulePlanner().plan(inputs)["plan"]["steps"][0]
        reading = {"step_id": "read", "api": "GetObject", "parameters": copying["parameters"]["CopySource"]}
        plan = {"steps": [reading, copying]}
        class Planner:
            def plan(self, _inputs):
                return {"plan": deepcopy(plan), "metadata": {"provider": "test", "usage": None}}
        result = run_pipeline(inputs, Planner(), FixtureMetadataProvider(task))
        self.assertEqual(len(result["permissions"]), 3)
        read = next(p for p in result["permissions"] if p["action"] == "s3:GetObject")
        self.assertEqual(len(read["evidence"]), 2)
        reading["parameters"] = {k: copying["parameters"][k] for k in ("Bucket", "Key")}
        with self.assertRaises(ValueError):
            validate_plan({"steps": [copying, reading]}, inputs)

    def test_local_web_pipeline_and_boundaries(self):
        from http.client import HTTPConnection
        from threading import Thread
        server = ThreadingHTTPServer(("127.0.0.1", 0), web_handler())
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        connection = HTTPConnection("127.0.0.1", server.server_address[1], timeout=5)
        try:
            connection.request("GET", "/api/cases")
            response = connection.getresponse()
            rows = json.loads(response.read())["cases"]
            self.assertEqual(response.status, 200)
            self.assertEqual(len(rows), 10)
            self.assertEqual(set(rows[0]), {"id", "request", "input_artifacts", "context"})
            connection.request("POST", "/api/run", json.dumps({"case_id": select_case()["id"]}), {"Content-Type": "application/json"})
            response = connection.getresponse()
            result = json.loads(response.read())
            self.assertEqual(response.status, 200)
            self.assertEqual(len(result["permissions"]), 3)
            for path, headers, expected in (("/health", {"Host": "example.com"}, 403),
                                            ("/health", {"Origin": "http://example.com"}, 403),
                                            ("/../dataset.json", {}, 404)):
                connection.request("GET", path, headers=headers)
                response = connection.getresponse()
                response.read()
                self.assertEqual(response.status, expected)
        finally:
            connection.close()
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--demo", action="store_true", help="run a dev CopyObject example")
    mode.add_argument("--case", metavar="ID", help="run an authored case without using its reference plan")
    mode.add_argument("--request", help="a concrete natural-language request")
    mode.add_argument("--serve", action="store_true", help="serve offline UI on 127.0.0.1")
    mode.add_argument("--self-test", action="store_true", help="run inline checks without external services")
    parser.add_argument("--fixture-case", help="selected metadata snapshot for --request in fixture mode")
    parser.add_argument("--include-eval", action="store_true", help="explicit eval functional access, not a benchmark")
    parser.add_argument("--body", help="UTF-8 upload content")
    parser.add_argument("--encryption", choices=("SSE-S3", "SSE-KMS"), help="explicit destination request option")
    parser.add_argument("--kms-key-arn", help="explicit destination key with --encryption SSE-KMS")
    parser.add_argument("--planner", choices=("rules", "openai"), default="rules")
    parser.add_argument("--permission-method", choices=("rules", "graph"), default="rules",
                        help="state-based rule table (default), or legacy graph comparison")
    parser.add_argument("--max-state-age", type=float, default=300,
                        help="maximum live observation age in seconds; stale states defer judgment")
    parser.add_argument("--model", default=os.environ.get("OPENAI_MODEL"))
    parser.add_argument("--state-source", choices=("fixture", "aws"), default="fixture")
    parser.add_argument("--aws-profile")
    parser.add_argument("--region")
    parser.add_argument("--account-id")
    parser.add_argument("--read-role", help="expected assumed role name")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)
    try:
        if args.self_test:
            suite = unittest.defaultTestLoader.loadTestsFromTestCase(PrototypeTests)
            return 0 if unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() else 1
        if args.serve:
            if not 0 <= args.port <= 65535:
                raise ValueError("포트는 0~65535 범위여야 합니다.")
            if args.planner != "rules" or args.state_source != "fixture" or args.include_eval or args.permission_method != "rules":
                raise ValueError("웹 시연은 개발 사례·로컬 계획·조건부 규칙표·합성 상태 모드만 지원합니다.")
            with ThreadingHTTPServer(("127.0.0.1", args.port), web_handler()) as server:
                server.daemon_threads = True
                print(f"시제품: http://127.0.0.1:{server.server_address[1]} (Ctrl+C로 종료)", flush=True)
                server.serve_forever()
            return 0
        if args.state_source == "aws" and not args.request:
            raise ValueError("실제 AWS 조회에는 --request로 실제 자원을 명시해야 합니다.")
        if args.request and args.state_source == "fixture" and not args.fixture_case:
            raise ValueError("합성 상태의 직접 요청에는 --fixture-case ID가 필요합니다.")
        task = None if args.state_source == "aws" else select_case(args.case or args.fixture_case, args.include_eval)
        inputs = case_inputs(task, args.request, args.body) if task else {
            "id": "user-request", "request": args.request, "input_artifacts": {} if args.body is None else {"body_utf8": args.body}}
        if args.kms_key_arn and args.encryption != "SSE-KMS":
            raise ValueError("--kms-key-arn은 --encryption SSE-KMS와 함께 사용해야 합니다.")
        if args.encryption:
            inputs["input_artifacts"]["requested_encryption"] = {
                "algorithm": "AES256" if args.encryption == "SSE-S3" else "aws:kms", "kms_key_arn": args.kms_key_arn}
        inputs = _inputs(inputs)
        if args.planner == "openai":
            from integrations import OpenAIPlanner
            planner = OpenAIPlanner(args.model, PLAN_SCHEMA)
        else:
            planner = RulePlanner()
        if args.state_source == "aws":
            from integrations import AwsMetadataProvider
            if not all((args.aws_profile, args.region, args.account_id, args.read_role)):
                raise ValueError("AWS 조회에는 --aws-profile, --region, --account-id, --read-role이 필요합니다.")
            provider = AwsMetadataProvider(args.aws_profile, args.region, args.account_id, expected_role=args.read_role)
        else:
            provider = FixtureMetadataProvider(task)
        print(json.dumps(run_pipeline(inputs, planner, provider, permission_method=args.permission_method,
                                      max_state_age=args.max_state_age), ensure_ascii=False, indent=2))
    except KeyboardInterrupt:
        return 0
    except (ValueError, OSError) as exc:
        print(json.dumps(error_result(exc), ensure_ascii=False))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
