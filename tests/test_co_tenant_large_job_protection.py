#!/usr/bin/env python
"""Regression tests for the co-tenant large-job protection contract.

Recorded defect (shared_fault tool_contract
``gpu_allocator_large_job_starvation_from_small_co_tenant_reservations``,
task S5-T1-015 in run fcd140ed-c6df-4e61-a3a3-65ffc0a70b8d): a 20.8 GiB
shared evaluation request (min_vram_gb=18, required = 18*1.1+1 = 20.8 GiB)
reported eligible_gpus=0 with capacity_blocked=false while sub-3 GiB
generation reservations (S3 tasks, budget 2151 MB on 24 GiB cards) co-tenanted
cards under max_jobs_per_gpu=2: two such co-tenants leave 20274 MB free on a
24576 MB card, below the 21300 MB requirement, and the T1 scoring tier stalls.

The contract fix: a small shared job must not become the second co-tenant on a
card that can still host the site's large-class request; cards already below
that class keep packing small co-tenants up to max_jobs_per_gpu.
"""

from __future__ import annotations

import unittest

from src.compute.ssh_cluster import GPUCardState, NodeState, select_best_idle_gpu

SITE_POLICY = {
    "default_min_free_vram_gb": 20,
}
SHARING = {
    "max_util_pct": 20,
    "trend_samples": 3,
    "memory_multiplier": 1.1,
    "memory_margin_gb": 1,
    "max_jobs_per_gpu": 2,
    "partial_first_max_vram_gb": 10,
    "min_observation_sec": 20,
}


def card(free_mb, status="FREE", used=None, total=24576, **kwargs):
    """Build a card given free vram; GPUCardState derives free = total - used."""
    if used is None:
        used = total - free_mb
    return GPUCardState(0, "test", used, total, 0, 30, status, uuid="GPU-co-tenant", **kwargs)


def node(gpu, name="test"):
    return NodeState(name, name, True, True, [gpu])


def idle_samples(gpu):
    gpu.recent_samples = [{"at": 0, "util_pct": 0}, {"at": 30, "util_pct": 0}, {"at": 60, "util_pct": 0}]
    return gpu


def charge(gpu, budget_mb=2151):
    """jobs.nodes()-style ledger enrichment: one plan reservation on the card."""
    gpu.reservation_count += 1
    gpu.reserved_vram_mb += budget_mb
    if gpu.status == "FREE":
        gpu.status = "PARTIAL"
    return gpu


class CoTenantLargeJobProtectionTest(unittest.TestCase):
    def test_second_small_co_tenant_refused_on_large_capable_card(self):
        """Recorded mechanism: two 2.1 GiB co-tenants must not eat the 20.8 GiB slot."""
        gpu = idle_samples(card(24243))
        nodes = [node(gpu)]
        sharing = dict(SHARING)
        # First recorded S3-015-like charge: 2151 MB, shared, min 1 GiB.
        first = select_best_idle_gpu(nodes, 1, True, sharing, policy=SITE_POLICY)
        self.assertIsNotNone(first)
        self.assertEqual(first["memory_budget_mb"], 2151)
        charge(gpu, first["memory_budget_mb"])
        # The 20.8 GiB T1 evaluation request still fits beside one small co-tenant.
        t1 = select_best_idle_gpu(nodes, 18, True, sharing, policy=SITE_POLICY)
        self.assertEqual(t1["memory_budget_mb"], 21300)
        self.assertEqual(t1["gpu_uuid"], gpu.uuid)
        # A second small co-tenant would leave 20274 MB < 21300 MB: refused.
        second = select_best_idle_gpu(nodes, 1, True, sharing, policy=SITE_POLICY)
        self.assertIsNone(second)
        # The card remains able to host the recorded 20.8 GiB request.
        self.assertGreaterEqual(gpu.free_vram_mb - gpu.reserved_vram_mb, 21300)

    def test_small_only_cards_still_pack_to_max_jobs_per_gpu(self):
        """A card already below the large-class floor keeps accepting small co-tenants."""
        gpu = idle_samples(card(5024, status="PARTIAL"))
        charge(gpu, 2151)
        nodes = [node(gpu)]
        second = select_best_idle_gpu(nodes, 1, True, dict(SHARING), policy=SITE_POLICY)
        self.assertEqual(second["memory_budget_mb"], 2151)
        charge(gpu, second["memory_budget_mb"])
        third = select_best_idle_gpu(nodes, 1, True, dict(SHARING), policy=SITE_POLICY)
        self.assertIsNone(third)

    def test_small_only_card_uses_avail_after_reserved(self):
        """A small-only card with one unobserved small charge still fits a second one."""
        gpu = idle_samples(card(5024, status="PARTIAL"))
        charge(gpu, 2151)
        chosen = select_best_idle_gpu([node(gpu)], 1, True, dict(SHARING), policy=SITE_POLICY)
        self.assertEqual(chosen["memory_budget_mb"], 2151)

    def test_first_small_co_tenant_still_allowed_on_fresh_card(self):
        """The standing shared-selection contract is preserved for a first job."""
        gpu = idle_samples(card(24243))
        chosen = select_best_idle_gpu([node(gpu)], 1, True, dict(SHARING), policy=SITE_POLICY)
        self.assertEqual(chosen["memory_budget_mb"], 2151)
        self.assertEqual(chosen["existing_reservations"], 0)
        # And the legacy bare form (no policy object) keeps working.
        legacy = select_best_idle_gpu([node(idle_samples(card(23576)))], 4, True, dict(SHARING))
        self.assertEqual(legacy["memory_budget_mb"], 5530)

    def test_large_and_exclusive_jobs_unaffected_by_small_co_tenant_guard(self):
        """T1 (20.8 GiB shared) and T2 (20 GiB exclusive) placements are unchanged."""
        gpu = idle_samples(card(24243))
        nodes = [node(gpu)]
        charge(gpu, 2151)
        t1 = select_best_idle_gpu(nodes, 18, True, dict(SHARING), policy=SITE_POLICY)
        self.assertEqual(t1["memory_budget_mb"], 21300)
        self.assertEqual(t1["shared"], True)
        # Exclusive selection is not gated by the shared co-tenant rule.
        exclusive = select_best_idle_gpu([node(idle_samples(card(24243)))], 20, False,
                                         dict(SHARING), policy=SITE_POLICY)
        self.assertEqual(exclusive["memory_budget_mb"], 20480)

    def test_small_class_boundary_at_site_floor(self):
        """Requests at/above the site's default minimum are the protected large class."""
        # min 18 GiB => required 20.8 GiB >= floor 20 GiB: large class, no guard.
        gpu = idle_samples(card(24243))
        charge(gpu, 2151)
        chosen = select_best_idle_gpu([node(gpu)], 18, True, dict(SHARING), policy=SITE_POLICY)
        self.assertEqual(chosen["memory_budget_mb"], 21300)


if __name__ == "__main__":
    unittest.main()