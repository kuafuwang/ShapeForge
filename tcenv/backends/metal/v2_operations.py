"""Metal's authoritative TAIC v2 operations behind one frozen Track adapter.

This module only delegates to the existing Metal screen/preflight/portfolio/confirmation
implementations.  It does not duplicate their correctness, timing, freshness or publication
semantics.  Imports stay inside calls so selecting another backend never imports Metal.
"""

from __future__ import annotations

import re
from typing import Any

from tcenv.device_identity import LocalDeviceIdentity


class MetalV2SubmissionOperations:
    backend_id = "metal"
    measurement_kind = "measured"
    publication_allowed = True

    def __init__(self, spec) -> None:
        self.spec = spec
        self.track_id = spec.track_id
        self.track_version = int(spec.track_version)

    def local_identity(self, target_id: str) -> LocalDeviceIdentity:
        # Compatibility decision: the existing local Metal single-instance path keeps its old
        # target alias and epoch.  A future probed instance must use a new epoch, not rewrite this.
        return LocalDeviceIdentity.legacy_target(target_id)

    def presentation(self, binding):
        return binding.presentation()

    def system_prompt(self, binding, *, use_tools: bool, target_id: str) -> str:
        from taic.prompts import system_prompt_v2

        return system_prompt_v2(binding, use_tools=use_tools, target_id=target_id)

    def guidance_fingerprint(self, *parts: str) -> str:
        from .search_candidate import guidance_fingerprint

        return guidance_fingerprint(*parts)

    def has_candidate_declaration(self, source: str) -> bool:
        return re.search(r"\bkernel\s+void\b", source) is not None

    def screen(self, source: str):
        from .screen import screen_v2_source

        return screen_v2_source(source)

    def preflight(self, contract, source: str, *, target):
        from .search_candidate import preflight_submission

        return preflight_submission(
            contract, source, target=target,
            track_id=self.track_id, track_version=self.track_version,
        )

    def evaluate(
        self, locator, source: str, *, target, mode: str, seed: int,
        reps: int, cases, batch_submission: str,
    ):
        from .search_candidate import evaluate_candidate

        return evaluate_candidate(
            locator, source, target=target, mode=mode, seed=seed, reps=reps, cases=cases,
            track_id=self.track_id, track_version=self.track_version,
            batch_submission=batch_submission,
        )

    def confirmation_expected(self, locator, source: str, *, target, batch_submission: str) -> dict:
        if self.spec.is_dsl:
            from tcenv.contract_errors import UnsupportedContractCapability
            from tcenv.track.tilelang_confirmation import TILELANG_CONFIRMATION_TRACK_VERSION

            if self.track_version != TILELANG_CONFIRMATION_TRACK_VERSION:
                raise UnsupportedContractCapability(
                    f"track {self.track_id}/{self.track_version}: fresh DSL confirmation is not the "
                    "MSL portfolio expected path; only TileLang /3 enters the MT6 route"
                )
        from tcenv.portfolio.candidate import project_provider

        from .portfolio_confirmation import _resolved
        from .portfolio_confirmation import confirmation_expected as rebuild_expected
        from .search_candidate import domain_for, portfolio_for_submission

        contract = locator.load()
        plan, authority = domain_for(contract, target)
        _candidate, portfolio = portfolio_for_submission(
            source, plan, authority=authority,
            track_id=self.track_id, track_version=self.track_version,
        )
        provider = portfolio.variants[0]
        projection = project_provider(
            portfolio, provider, authority=authority,
            track_version=self.track_version, track_id=self.track_id,
        )
        resolved = _resolved(contract, projection, target)
        return rebuild_expected(
            contract, projection, resolved, locator=locator, target_id=target.id,
            batch_submission=batch_submission,
        )

    def usage_for(self, contract) -> str:
        from .search_candidate import usage_for

        return usage_for(contract)

    def confirm(
        self, locator, source: str, *, target, guidance_digest: str,
        master_seed, batch_submission: str,
    ) -> dict:
        from .search_candidate import confirm_candidate

        return confirm_candidate(
            locator, source, target=target, guidance_digest=guidance_digest,
            master_seed=master_seed, track_id=self.track_id, track_version=self.track_version,
            batch_submission=batch_submission,
        )

    def activation_expectation(self, *, locator, freeze, validation, document):
        from .portfolio_confirmation import activation_expectation

        return activation_expectation(
            locator=locator, freeze=freeze, validation=validation, document=document,
            track_id=self.track_id, track_version=self.track_version,
        )

    def paired_capability(self) -> dict:
        return {"backend": "metal", "supported": True, "reason": ""}

    def compare_runners(self, runner_a, runner_b, **kwargs):
        from .paired_compare import compare_runners

        return compare_runners(runner_a, runner_b, **kwargs)

    def compare_sources(self, *, target, path_a=None, path_b=None, binder=None, **kwargs):
        from .paired_compare import compare_for_backend

        return compare_for_backend(
            "metal", path_a=path_a, path_b=path_b, binder=binder,
            target_id=getattr(target, "id", str(target)),
            track_id=self.track_id, track_version=self.track_version,
            **kwargs,
        )

    def compare_paths(self, *, target, path_a, path_b, binder=None, **kwargs):
        from .paired_compare import compare_paths

        return compare_paths(
            path_a, path_b, binder=binder, target_id=getattr(target, "id", str(target)),
            track_id=self.track_id, track_version=self.track_version, **kwargs,
        )


__all__ = ["MetalV2SubmissionOperations"]
