"""Offline D2 physical-instance identity, service mutex and recovery tests."""

from __future__ import annotations

import sqlite3
import subprocess
import sys
import threading
import time
from dataclasses import replace

import pytest

from tcenv.remote import contracts
from tcenv.remote.job_store import JobStore
from tcenv.remote.job_types import JobError
from tcenv.remote.physical_resources import (
    PhysicalResourceBusy,
    PhysicalResourceLease,
    physical_service_resource,
    validate_engine_resource,
    validate_physical_service_layout,
)

from ..support.job_engine import (
    NPU_FEATURES,
    NPU_TOKEN,
    npu_capabilities,
    npu_engine,
    npu_expected_identities,
    npu_features,
    npu_get,
    npu_grant,
    npu_identity,
    npu_request,
    npu_submit,
    wait_state,
)
from ..support.vendor_sim.ledger import VendorLedger
from ..support.vendor_sim.vendor_a import FakeVendorAController, build_execution


def _resource(state_dir, lease_root, *, identity=None, generation="1"):
    return physical_service_resource(
        identity or npu_identity(), build_execution(generation),
        state_dir=state_dir, lease_root=lease_root,
    )


def test_service_layout_separates_profile_instance_store_and_mutex(tmp_path):
    identity = npu_identity()
    first = _resource(tmp_path / "state-a", tmp_path / "leases", identity=identity)
    second = _resource(tmp_path / "state-b", tmp_path / "leases", identity=identity)
    validate_physical_service_layout((first, second))
    assert first.target_id == identity.target_id
    assert first.instance.instance_id == identity.device_id
    assert first.target_id != first.instance.instance_id
    assert first.lease_file == second.lease_file
    assert first.state_dir != second.state_dir

    with pytest.raises(ValueError, match="two lease files"):
        validate_physical_service_layout((
            first, _resource(tmp_path / "state-c", tmp_path / "other-leases", identity=identity),
        ))
    with pytest.raises(ValueError, match="share one JobStore"):
        validate_physical_service_layout((first, first))
    with pytest.raises(ValueError, match="conflicting physical instances"):
        validate_physical_service_layout((
            first,
            _resource(
                tmp_path / "state-other", tmp_path / "leases",
                identity=replace(identity, device_id="sim-npu-device-other"),
            ),
        ))
    with pytest.raises(ValueError, match="device group differs"):
        validate_engine_resource(
            _resource(tmp_path / "state-d", tmp_path / "leases", generation="2"),
            identity=identity, execution=build_execution("1"), state_dir=tmp_path / "state-d",
        )


def test_physical_lease_excludes_another_frontend_and_recovers_on_release(tmp_path):
    resource = _resource(tmp_path / "state", tmp_path / "leases")
    first = resource.lease()
    second = resource.lease()
    first.acquire()
    with pytest.raises(PhysicalResourceBusy):
        second.acquire()
    first.release()
    second.acquire()
    second.release()


def test_job_engine_holds_the_physical_lease_for_attempt_probe_and_restart(tmp_path):
    from ..support.job_engine import npu_engine

    state = tmp_path / "state"
    ledger = tmp_path / "ledger.json"
    resource = _resource(state, tmp_path / "leases")
    validate_physical_service_layout((resource,))
    controller = FakeVendorAController(ledger)
    engine = npu_engine(
        state, ledger_path=ledger, controller=controller,
        physical_resource=resource,
    )
    blocker = resource.lease()
    request = npu_request("physical-lease-request", source=b"OK")
    try:
        capability = npu_capabilities(engine)
        blocker.acquire()
        accepted = engine.submit(
            request=request, expected=engine.expected_identities,
            capability_id=capability.capability_id,
            required_features=list(npu_features(engine.contract)), grant_token=NPU_TOKEN,
        )
        assert accepted.state in {"accepted", "queued"}
        time.sleep(0.2)
        queued = npu_get(engine, request)
        assert queued.state in {"accepted", "queued"}
        assert queued.current_attempt is not None
        assert queued.current_attempt.state == "queued"
        with pytest.raises(JobError, match="another frontend") as busy:
            npu_capabilities(engine)
        assert busy.value.retryable is True

        blocker.release()
        completed = wait_state(engine, request, {"completed"}, token=NPU_TOKEN)
        attempt_id = completed.current_attempt.attempt_id
        assert completed.result is not None
        assert completed.result.provenance["measurement_kind"] == "simulated"
        assert completed.result.provenance["publication_allowed"] is False
    finally:
        blocker.release()
        engine.close(wait=5)

    # Restart reconstructs the same physical service and replays the durable result;
    # it does not silently execute another attempt or migrate the job to another group.
    restarted = npu_engine(
        state, ledger_path=ledger, controller=controller,
        physical_resource=resource,
    )
    try:
        replayed = npu_get(restarted, request)
        assert replayed.state == "completed"
        assert replayed.current_attempt.attempt_id == attempt_id
        assert replayed.result is not None
        assert replayed.result.provenance["evaluator_epoch"] == engine.expected_identities.evaluator.evaluator_epoch
    finally:
        restarted.close(wait=5)


class _CountingController(FakeVendorAController):
    """Count device entry points and optionally hold reconcile at a test event."""

    def __init__(self, ledger_path, *, entered=None, release=None, exited=None, gate=None, **kwargs):
        super().__init__(ledger_path, **kwargs)
        self.calls = {"cancel": 0, "reconcile": 0, "probe": 0}
        self.reconcile_attempts = []
        self.entered = entered
        self.release = release
        self.exited = exited
        self.gate = gate

    def cancel(self, attempt_id, lease_fence):
        self.calls["cancel"] += 1
        return super().cancel(attempt_id, lease_fence)

    def probe(self, profile):
        self.calls["probe"] += 1
        return super().probe(profile)

    def reconcile(self, attempt_id, lease_fence):
        self.calls["reconcile"] += 1
        self.reconcile_attempts.append((attempt_id, lease_fence))
        try:
            if self.entered is not None and (self.gate is None or self.gate.is_set()):
                self.entered.set()
                if not self.release.wait(timeout=5):
                    raise TimeoutError("test did not release the blocked reconcile")
            return super().reconcile(attempt_id, lease_fence)
        finally:
            if self.exited is not None:
                self.exited.set()


def _wait_for_quarantine(engine, request, *, timeout=5):
    """Wait on the engine's observable commit, not on a guessed timing delay."""

    with engine._condition:
        found = engine._condition.wait_for(
            lambda: engine.store._job_by_id(request.request_id).quarantined,
            timeout=timeout,
        )
    snapshot = npu_get(engine, request)
    assert found and snapshot.quarantined, (
        f"job was not quarantined: state={snapshot.state}, failure={snapshot.failure}"
    )
    return snapshot


def _wait_for_attempt_release(engine, *, timeout=5):
    # The last real owner clears the flag, releases the parked flock and
    # notifies while holding this condition. Reacquiring it proves all three.
    with engine._device_condition:
        assert engine._device_condition.wait_for(
            lambda: (
                not engine._device_attempt_active
                and not engine._device_owner_inflight
                and engine._physical_parked_lease is None
            ),
            timeout=timeout,
        ), "the last owner did not release the parked attempt"


def _stop_scheduler(engine, *, timeout=5):
    """Stop and join the scheduler without closing its still-needed store."""

    engine._stop.set()
    engine._wake()
    with engine._device_condition:
        engine._device_condition.notify_all()
    scheduler = engine._scheduler
    scheduler.join(timeout=timeout)
    assert not scheduler.is_alive(), "scheduler survived a deterministic stop"
    return scheduler


def _track_device_threads(monkeypatch):
    """Retain real controller threads so every gated test can join them."""

    threads = []
    real_start = threading.Thread.start

    def record_start(thread, *args, **kwargs):
        if thread.name.startswith("device-"):
            threads.append(thread)
        return real_start(thread, *args, **kwargs)

    monkeypatch.setattr(threading.Thread, "start", record_start)
    return threads


def _join_test_threads(threads):
    for thread in threads:
        thread.join(timeout=5)
    assert all(not thread.is_alive() for thread in threads), "a test controller thread survived cleanup"


def _start_engine_async(state, ledger_path, controller, **options):
    """Bound constructor assertions without stranding a failed implementation."""

    outcome = {}

    def construct():
        try:
            outcome["engine"] = npu_engine(
                state, ledger_path=ledger_path, controller=controller, **options,
            )
        except BaseException as exc:  # noqa: BLE001 - asserted by the test
            outcome["error"] = exc

    thread = threading.Thread(target=construct, name="test-engine-constructor")
    thread.start()
    return thread, outcome


def _seed_durable_running_attempt(state, ledger_path, request):
    """Create a same-generation running attempt whose worker has already exited."""

    expected = npu_expected_identities()
    identity = npu_identity()
    execution = build_execution()
    provenance = identity.external_provenance(
        execution_protocol_version="3",
        api_contract_id=contracts.NPU_SOURCE_API_CONTRACT_ID,
        evidence_contract_id=contracts.NPU_SOURCE_EVIDENCE_CONTRACT_ID,
        npu_execution=execution.to_dict(),
    )
    store = JobStore(state, contract=contracts.NPU_SOURCE_DIALECT)
    try:
        store.register_grant(npu_grant())
        capability = store.get_capabilities(
            grant_token=NPU_TOKEN, client_nonce="a" * 32,
            expected=expected.evaluator.to_dict(), expected_identities=expected,
            provenance=provenance,
            api_contract_ids=[contracts.NPU_SOURCE_API_CONTRACT_ID],
            evidence_contract_ids=[contracts.NPU_SOURCE_EVIDENCE_CONTRACT_ID],
            required_features=list(NPU_FEATURES),
            supported_features=frozenset(NPU_FEATURES),
        )
        _snapshot, created = store.submit(
            request=request, request_digest=request.request_digest, expected=expected,
            provenance=provenance, capability_id=capability.capability_id,
            required_features=list(NPU_FEATURES), grant_token=NPU_TOKEN,
        )
        assert created
        store.enqueue_accepted(request.request_id)
        attempt = store._job_by_id(request.request_id).current_attempt
        assert attempt is not None
        assert attempt.device_binding == execution.device_group.to_dict()
    finally:
        store.close()

    gone = subprocess.Popen([sys.executable, "-c", "pass"])
    gone.wait(timeout=5)
    connection = sqlite3.connect(state / "jobs.sqlite3")
    try:
        connection.execute(
            "UPDATE attempts SET state='running',started_at_ms=1,worker_pid=?,worker_pgid=?,"
            "worker_start_token='' WHERE attempt_id=?",
            (gone.pid, gone.pid, attempt.attempt_id),
        )
        connection.execute(
            "UPDATE jobs SET state='running' WHERE request_id=?", (request.request_id,),
        )
        connection.commit()
    finally:
        connection.close()
    group = execution.device_group
    VendorLedger(ledger_path).record_resource(
        attempt_id=attempt.attempt_id, lease_fence=attempt.lease_fence,
        device_group_id=group.device_group_id, vendor_id=group.vendor_id,
        profile_digest=group.profile_digest, topology_digest=group.topology_digest,
        resource_generation=group.resource_generation,
        kind="module", detail={"format": "ELF/SIMT"},
    )
    return attempt


def test_abort_timeout_keeps_attempt_and_physical_lease_until_reconcile_returns(tmp_path):
    state = tmp_path / "state"
    ledger = tmp_path / "ledger.json"
    resource = _resource(state, tmp_path / "leases")
    entered = threading.Event()
    release = threading.Event()
    exited = threading.Event()
    controller = _CountingController(
        ledger, entered=entered, release=release, exited=exited,
    )
    engine = None
    competitor = resource.lease()
    try:
        engine = npu_engine(
            state, ledger_path=ledger, controller=controller,
            worker_env={"TCENV_VENDOR_A_ABORT_AFTER_LAUNCH": "1"},
            physical_resource=resource, device_call_timeout_s=0.05,
        )
        request = npu_request("physical-abort-reconcile", source=b"OK")
        npu_submit(engine, request)
        assert entered.wait(timeout=5), "cleanup never entered controller.reconcile"
        snapshot = _wait_for_quarantine(engine, request)
        assert snapshot.state == "running"
        assert "did not return within" in snapshot.recovery_error

        # Rendezvous after the scheduler finally has transferred its FD to the
        # engine. An implementation that releases early, or one that waits here
        # for the controller Event, cannot satisfy this deterministic predicate.
        with engine._device_condition:
            assert engine._device_condition.wait_for(
                lambda: engine._physical_parked_lease is not None,
                timeout=5,
            ), "scheduler did not park the timed-out attempt lease"

        # The RPC wait is over and the timeout is durable, but the real controller
        # call is still inside reconcile. Neither ownership mechanism may drop.
        assert not release.is_set()
        assert engine._device_attempt_active is True
        with pytest.raises(PhysicalResourceBusy):
            competitor.acquire()
        probe_calls = controller.calls["probe"]
        with pytest.raises(JobError, match="executing an attempt|device probe"):
            npu_capabilities(engine)
        assert controller.calls["probe"] == probe_calls
        assert not release.is_set()

        release.set()
        assert exited.wait(timeout=5), "controller.reconcile did not return"
        _wait_for_attempt_release(engine)
        _stop_scheduler(engine)
        competitor.acquire()
        competitor.release()
        npu_capabilities(engine)
        assert controller.calls["probe"] == probe_calls + 1
    finally:
        release.set()
        competitor.release()
        if engine is not None:
            engine.close(wait=5)
        if entered.is_set():
            assert exited.wait(timeout=5), "a reconcile thread survived test cleanup"


def test_recovery_and_operator_release_fail_closed_while_another_frontend_holds_lease(
    tmp_path, monkeypatch,
):
    state = tmp_path / "state"
    ledger = tmp_path / "ledger.json"
    resource = _resource(state, tmp_path / "leases")
    request = npu_request("physical-startup-recovery", source=b"OK")
    attempt = _seed_durable_running_attempt(state, ledger, request)
    controller = _CountingController(ledger, release_supported=False)
    blocker = resource.lease()
    failed_engine = None
    restarted = None

    scheduler_starts = []
    real_start = threading.Thread.start

    def record_scheduler_start(thread, *args, **kwargs):
        if thread.name == "tcenv-external-jobs":
            scheduler_starts.append(thread)
        return real_start(thread, *args, **kwargs)

    monkeypatch.setattr(threading.Thread, "start", record_scheduler_start)
    try:
        blocker.acquire()
        with pytest.raises(JobError) as busy:
            failed_engine = npu_engine(
                state, ledger_path=ledger, controller=controller,
                physical_resource=resource,
            )
        assert busy.value.code == "failed_precondition"
        assert busy.value.retryable is True
        assert "another frontend" in str(busy.value)
        assert "recovery was not attempted" in str(busy.value)
        assert controller.calls == {"cancel": 0, "reconcile": 0, "probe": 0}
        assert controller.reconcile_attempts == []
        assert scheduler_starts == []

        # Once the other frontend releases the flock, startup reconciles the
        # original attempt. The fake controller initially withholds proof so the
        # same durable job also exercises the operator-release cleanup entry.
        blocker.release()
        restarted = npu_engine(
            state, ledger_path=ledger, controller=controller,
            physical_resource=resource,
        )
        assert len(scheduler_starts) == 1
        quarantined = npu_get(restarted, request)
        assert quarantined.state == "running" and quarantined.quarantined
        assert quarantined.current_attempt.attempt_id == attempt.attempt_id
        assert controller.reconcile_attempts == [(attempt.attempt_id, attempt.lease_fence)]

        # The idle scheduler also takes the same non-blocking flock on each
        # claim pass. Stop/join it before acquiring the blocker so this test
        # measures operator recovery, not a scheduler/blocker scheduling race.
        _stop_scheduler(restarted)
        blocker.acquire()
        calls_before = dict(controller.calls)
        with pytest.raises(JobError) as operator_busy:
            restarted.release_quarantine(request.request_id)
        assert operator_busy.value.code == "failed_precondition"
        assert operator_busy.value.retryable is True
        assert "another frontend" in str(operator_busy.value)
        assert "recovery was not attempted" in str(operator_busy.value)
        assert controller.calls == calls_before
        assert controller.reconcile_attempts == [(attempt.attempt_id, attempt.lease_fence)]

        blocker.release()
        controller.release_supported = True
        released = restarted.release_quarantine(request.request_id)
        assert released.state == "interrupted"
        assert released.quarantined is False
        assert released.current_attempt.attempt_id == attempt.attempt_id
        assert controller.reconcile_attempts == [
            (attempt.attempt_id, attempt.lease_fence),
            (attempt.attempt_id, attempt.lease_fence),
        ]
        assert controller.calls["cancel"] == 0
        assert controller.calls["probe"] == 0
    finally:
        blocker.release()
        if failed_engine is not None:
            failed_engine.close(wait=5)
        if restarted is not None:
            restarted.close(wait=5)


def test_legacy_hung_startup_reconcile_does_not_block_constructor_or_close(
    tmp_path, monkeypatch,
):
    state = tmp_path / "state"
    ledger = tmp_path / "ledger.json"
    request = npu_request("legacy-startup-reconcile-timeout", source=b"OK")
    _seed_durable_running_attempt(state, ledger, request)
    entered = threading.Event()
    release = threading.Event()
    exited = threading.Event()
    controller = _CountingController(ledger, entered=entered, release=release, exited=exited)
    controller_threads = _track_device_threads(monkeypatch)
    constructor, outcome = _start_engine_async(
        state, ledger, controller, device_call_timeout_s=0.05,
    )
    engine = None
    try:
        assert entered.wait(timeout=1), "startup reconcile never entered the controller"
        constructor.join(timeout=1)
        assert not constructor.is_alive(), "legacy constructor waited for the owner Event"
        assert "error" not in outcome, outcome.get("error")
        engine = outcome["engine"]
        snapshot = npu_get(engine, request)
        assert snapshot.state == "running" and snapshot.quarantined
        assert "did not return within" in snapshot.recovery_error
        assert engine.close_error is not None, "the cleanup hazard was hidden"

        scheduler = engine._scheduler
        started = time.monotonic()
        # False here is the durable cleanup hazard, not a live scheduler/store.
        assert engine.close(wait=0.6) is False
        assert time.monotonic() - started < 1.0
        assert engine.closed is True
        assert not scheduler.is_alive()
        assert engine.close_error is not None
        assert not exited.is_set(), "reconcile returned before the test released it"
    finally:
        release.set()
        constructor.join(timeout=5)
        if engine is None:
            engine = outcome.get("engine")
        if engine is not None:
            engine.close(wait=5)
            engine._scheduler.join(timeout=5)
            assert not engine._scheduler.is_alive()
        _join_test_threads(controller_threads)


def test_physical_hung_startup_reconcile_returns_bounded_and_parks_until_owner_returns(
    tmp_path, monkeypatch,
):
    state = tmp_path / "state"
    ledger = tmp_path / "ledger.json"
    resource = _resource(state, tmp_path / "leases")
    request = npu_request("physical-startup-reconcile-timeout", source=b"OK")
    _seed_durable_running_attempt(state, ledger, request)
    entered = threading.Event()
    release = threading.Event()
    exited = threading.Event()
    controller = _CountingController(ledger, entered=entered, release=release, exited=exited)
    controller_threads = _track_device_threads(monkeypatch)
    competitor = resource.lease()
    constructor, outcome = _start_engine_async(
        state, ledger, controller, physical_resource=resource,
        device_call_timeout_s=0.05,
    )
    engine = None
    try:
        assert entered.wait(timeout=1), "startup reconcile never entered the controller"
        constructor.join(timeout=1)
        assert not constructor.is_alive(), "physical constructor waited for the owner Event"
        assert "error" not in outcome, outcome.get("error")
        engine = outcome["engine"]
        snapshot = npu_get(engine, request)
        assert snapshot.state == "running" and snapshot.quarantined
        assert "did not return within" in snapshot.recovery_error
        with engine._device_condition:
            assert engine._physical_parked_lease is not None
            assert engine._device_attempt_active is True
            assert engine._device_owner_inflight == 1

        # Both another frontend and this engine's probe remain excluded after
        # the constructor's RPC wait has returned.
        with pytest.raises(PhysicalResourceBusy):
            competitor.acquire()
        probe_calls = controller.calls["probe"]
        with pytest.raises(JobError, match="executing an attempt|device probe"):
            npu_capabilities(engine)
        assert controller.calls["probe"] == probe_calls
        assert not exited.is_set()

        release.set()
        assert exited.wait(timeout=5), "controller.reconcile did not return"
        _wait_for_attempt_release(engine)

        # An idle scheduler also participates in the flock. Stop/join it before
        # asserting the cross-frontend handoff instead of relying on a race/sleep.
        _stop_scheduler(engine)
        competitor.acquire()
        competitor.release()
        npu_capabilities(engine)
        assert controller.calls["probe"] == probe_calls + 1
    finally:
        release.set()
        competitor.release()
        constructor.join(timeout=5)
        if engine is None:
            engine = outcome.get("engine")
        if engine is not None:
            engine.close(wait=5)
            engine._scheduler.join(timeout=5)
            assert not engine._scheduler.is_alive()
        _join_test_threads(controller_threads)


def test_physical_release_quarantine_is_bounded_and_late_return_does_not_release_job(
    tmp_path, monkeypatch,
):
    state = tmp_path / "state"
    ledger = tmp_path / "ledger.json"
    resource = _resource(state, tmp_path / "leases")
    request = npu_request("physical-operator-reconcile-timeout", source=b"OK")
    attempt = _seed_durable_running_attempt(state, ledger, request)
    entered = threading.Event()
    release = threading.Event()
    exited = threading.Event()
    gate = threading.Event()
    controller = _CountingController(
        ledger, entered=entered, release=release, exited=exited, gate=gate,
        release_supported=False,
    )
    controller_threads = _track_device_threads(monkeypatch)
    competitor = resource.lease()
    engine = None
    operator = None
    try:
        # The initial, ungated reconcile establishes a quarantined running job.
        engine = npu_engine(
            state, ledger_path=ledger, controller=controller,
            physical_resource=resource, device_call_timeout_s=0.05,
        )
        assert npu_get(engine, request).quarantined
        _stop_scheduler(engine)

        gate.set()
        outcome = {}

        def release_job():
            try:
                outcome["snapshot"] = engine.release_quarantine(request.request_id)
            except BaseException as exc:  # noqa: BLE001 - asserted by the test
                outcome["error"] = exc

        operator = threading.Thread(target=release_job, name="test-operator-release")
        operator.start()
        assert entered.wait(timeout=1), "operator reconcile never entered the controller"
        operator.join(timeout=1)
        assert not operator.is_alive(), "release_quarantine waited for the owner Event"
        assert "error" not in outcome, outcome.get("error")
        snapshot = outcome["snapshot"]
        assert snapshot.state == "running" and snapshot.quarantined
        assert "did not return within" in snapshot.recovery_error
        assert engine.close_error is not None
        with engine._device_condition:
            assert engine._physical_parked_lease is not None
            assert engine._device_attempt_active is True
        with pytest.raises(PhysicalResourceBusy):
            competitor.acquire()

        # A late successful controller return only unparks the FD. The RPC that
        # already timed out does not retroactively turn the job into interrupted.
        release.set()
        assert exited.wait(timeout=5)
        _wait_for_attempt_release(engine)
        still_quarantined = npu_get(engine, request)
        assert still_quarantined.state == "running" and still_quarantined.quarantined
        competitor.acquire()
        competitor.release()

        gate.clear()
        controller.release_supported = True
        released = engine.release_quarantine(request.request_id)
        assert released.state == "interrupted" and not released.quarantined
        assert released.current_attempt.attempt_id == attempt.attempt_id
        assert controller.reconcile_attempts == [
            (attempt.attempt_id, attempt.lease_fence),
            (attempt.attempt_id, attempt.lease_fence),
            (attempt.attempt_id, attempt.lease_fence),
        ]
    finally:
        release.set()
        competitor.release()
        if operator is not None:
            operator.join(timeout=5)
            assert not operator.is_alive()
        if engine is not None:
            engine.close(wait=5)
            engine._scheduler.join(timeout=5)
            assert not engine._scheduler.is_alive()
        _join_test_threads(controller_threads)


def test_physical_parked_attempt_stops_scheduler_and_close_without_releasing_early(
    tmp_path, monkeypatch,
):
    state = tmp_path / "state"
    ledger = tmp_path / "ledger.json"
    resource = _resource(state, tmp_path / "leases")
    entered = threading.Event()
    release = threading.Event()
    exited = threading.Event()
    controller = _CountingController(ledger, entered=entered, release=release, exited=exited)
    controller_threads = _track_device_threads(monkeypatch)
    competitor = resource.lease()
    engine = None
    try:
        engine = npu_engine(
            state, ledger_path=ledger, controller=controller,
            worker_env={"TCENV_VENDOR_A_ABORT_AFTER_LAUNCH": "1"},
            physical_resource=resource, device_call_timeout_s=0.05,
        )
        request = npu_request("physical-close-with-parked-owner", source=b"OK")
        npu_submit(engine, request)
        assert entered.wait(timeout=5), "cleanup never entered controller.reconcile"
        _wait_for_quarantine(engine, request)
        scheduler = engine._scheduler
        with engine._device_condition:
            assert engine._device_condition.wait_for(
                lambda: engine._physical_parked_lease is not None,
                timeout=5,
            ), "scheduler finally did not park the attempt lease"

        started = time.monotonic()
        assert engine.close(wait=0.6) is False, "the cleanup hazard must remain visible"
        assert time.monotonic() - started < 1.0
        assert engine.closed is True, "store close did not complete after scheduler stop"
        assert not scheduler.is_alive()
        assert engine.close_error is not None
        assert not exited.is_set()
        # Closing the state store does not release or otherwise touch the parked
        # FD. The real controller thread remains the only owner that can end it.
        assert engine._device_attempt_active is True
        with pytest.raises(PhysicalResourceBusy):
            competitor.acquire()

        release.set()
        assert exited.wait(timeout=5)
        _wait_for_attempt_release(engine)
        competitor.acquire()
        competitor.release()
    finally:
        release.set()
        competitor.release()
        if engine is not None:
            engine.close(wait=5)
            engine._scheduler.join(timeout=5)
            assert not engine._scheduler.is_alive()
        _join_test_threads(controller_threads)
