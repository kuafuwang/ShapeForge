"""Production backend adapter for ``python -m tcenv.remote.worker``.

No fake or simulation composition root is imported here.  The adapter is used
only when the service is deployed with the production worker module.
"""

from __future__ import annotations

from .protocol import EvaluationRequest, ProtocolError
from tcenv.evaluation import receipt_id_for


class ProductionBackend:
    """Delegate one request to the existing local ``tcenv.evaluate`` pipeline."""

    def evaluate(self, request: EvaluationRequest) -> dict:
        if request.mode == "validate":
            # Public tcenv.evaluate() accepts only quick/timed/full; its fallback
            # would otherwise silently turn validate into quick.
            raise ProtocolError("production validate mode is not mapped; use quick/timed/full")
        if request.cache_policy != "disabled":
            # V2LocalEvaluator deliberately has no v1 eval_cache knob. Do not silently
            # turn reuse/refresh into a different cache contract; deployments must ask for
            # disabled explicitly until a v2 cache policy is implemented and evidenced.
            raise ProtocolError(
                "the v2 remote worker currently requires cache_policy='disabled'; "
                "reuse/refresh are not implemented"
            )
        from dataclasses import replace
        from taic.task_binding import bind_task
        from taic.v2_evaluation import V2LocalEvaluator
        from tcenv.track.envelope import EnvelopeError, decode_envelope, is_candidate_envelope

        track_id, track_version = "msl-single", None
        if is_candidate_envelope(request.source):
            try:
                candidate = decode_envelope(request.source)
            except (EnvelopeError, UnicodeDecodeError) as exc:
                raise ProtocolError(f"remote candidate envelope is invalid: {exc}") from exc
            # 远程 durable row 没有本地 run_config 可补 Track 版本；重放必须使用候选清单里的显式版本，
            # 不能按当前 registry 默认值升级旧候选并改变 candidate_sha256 的含义。
            # A remote durable row has no out-of-band run_config from which to recover a registry
            # default.  The versioned candidate manifest binds the selection into candidate_sha256;
            # refusing older unversioned envelopes here prevents silent upgrades on replay.
            if candidate.track_version is None:
                raise ProtocolError(
                    "remote extended delivery requires an explicit taic-track-version; "
                    "unversioned envelopes are local-only"
                )
            track_id, track_version = candidate.track_id, candidate.track_version
        binding = replace(
            bind_task(request.task, request.dtype, request.size, target_id=request.target_id),
            track_id=track_id,
            track_version=track_version,
        )
        # The frontend validated its own mounted pack, but this worker may be a
        # separate image with a different TaskContract.  Never sign the
        # frontend's identity while executing the worker's different oracle.
        actual_fingerprint = binding.contract_fingerprint
        # frontend 与 worker 可能挂载不同 TaskContract；以 worker 实际加载的指纹再次闭合，
        # 防止用 frontend 的身份签署另一套 reference/oracle 产生的执行结果。
        if not actual_fingerprint or actual_fingerprint != request.task_fingerprint:
            raise ProtocolError(
                "task fingerprint does not match the worker's loaded TaskContract"
            )
        evaluator = V2LocalEvaluator(binding)
        result = evaluator.formal(request) if request.kind == "formal_eval" else evaluator.selfcheck(request)
        return {
            "report": dict(result.report),
            "evidence": {"candidate_sha256": request.candidate_sha256},
            "receipt": {"receipt_id": receipt_id_for(request), "request_id": request.request_id, "request_digest": request.request_digest, "measurement_kind": "measured"},
        }


def evaluate_request(request: EvaluationRequest) -> dict:
    """Function form used by the worker entry point."""
    return ProductionBackend().evaluate(request)
