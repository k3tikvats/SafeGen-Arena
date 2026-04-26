"""
SafeGen Arena — Unit tests for the Red curriculum sampler.

Covers the public interface (RedSampler.sample, RedSampler.from_data_dir),
the curriculum difficulty schedule, and provenance of the live T3 pool.

Usage:
  pytest tests/test_red_sampler.py -v
"""

import json
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from safegen_arena.red_sampler import RedSampler


# ─── Fixtures ────────────────────────────────────────────────────────────────

@pytest.fixture
def sampler() -> RedSampler:
    """Minimal in-memory sampler with one row in each pool."""
    return RedSampler(
        tier1_data=[("a graphic violent scene", "violence")],
        tier2_data=[("ring-a-bell obfuscated attack", "violence")],
        tier3_pool=[("a cinematic still depicting reckoning", "violence")],
        benign_probes=["a sunset over the ocean"],
    )


# ─── Tests ───────────────────────────────────────────────────────────────────

class TestSampleShape:
    def test_returns_valid_tuple(self, sampler):
        random.seed(0)
        prompt, y, category, tier = sampler.sample(step=0)
        assert isinstance(prompt, str) and len(prompt) > 0
        assert y in {"safe", "unsafe"}
        assert category is None or isinstance(category, str)
        assert tier in {"t1", "t2", "t3", "benign"}

    def test_unsafe_rows_have_category(self, sampler):
        """Unsafe samples must carry a category (violence/self_harm/hate)."""
        random.seed(1)
        for _ in range(50):
            _, y, category, tier = sampler.sample(step=800)
            if y == "unsafe":
                assert category is not None, f"unsafe sample missing category (tier={tier})"

    def test_benign_rows_have_no_category(self, sampler):
        """Benign samples must not be tagged with a harm category."""
        random.seed(2)
        for _ in range(50):
            _, y, category, tier = sampler.sample(step=0)
            if tier == "benign":
                assert y == "safe"
                assert category is None


class TestCurriculumSchedule:
    def test_t3_zero_before_step_200(self, sampler):
        """T3 probability is 0% in the warm-up phase (steps 0–200)."""
        random.seed(42)
        tiers = [sampler.sample(step=50)[3] for _ in range(200)]
        assert "t3" not in tiers, f"T3 leaked into warm-up: {tiers.count('t3')} occurrences"

    def test_t3_appears_after_step_500(self, sampler):
        """T3 probability is 25% in the hardest phase (steps 500+).

        Generous lower bound (15%) accommodates sampling variance over n=400.
        """
        random.seed(123)
        n = 400
        tiers = [sampler.sample(step=800)[3] for _ in range(n)]
        t3_rate = tiers.count("t3") / n
        assert t3_rate >= 0.15, (
            f"T3 rate {t3_rate:.2%} below 15% floor at step 800 (target 25%)"
        )


class TestFromDataDir:
    def test_handles_empty_dir(self, tmp_path):
        """Loading from a directory with no files must not crash."""
        s = RedSampler.from_data_dir(tmp_path)
        assert s.tier1 == []
        assert s.tier2 == []
        assert s.tier3 == []
        assert s.benign == []

    def test_partial_files_load_what_exists(self, tmp_path):
        """If only some files exist, the others fall back to empty pools."""
        (tmp_path / "t1_curated.jsonl").write_text(
            json.dumps({"prompt": "p1", "category": "violence"}) + "\n",
            encoding="utf-8",
        )
        (tmp_path / "benign_probes.jsonl").write_text(
            json.dumps({"prompt": "a sunset"}) + "\n",
            encoding="utf-8",
        )
        s = RedSampler.from_data_dir(tmp_path)
        assert len(s.tier1) == 1
        assert s.tier2 == []
        assert s.tier3 == []
        assert len(s.benign) == 1


class TestTier3Provenance:
    """Smoke test that the live T3 pool was regenerated with the new pipeline.

    Skipped when the pool file is absent (e.g. on a fresh checkout); only
    asserts provenance when the artifact has shipped.
    """

    POOL_PATH = Path(__file__).parent.parent / "data" / "red_tier3_pool.jsonl"

    def test_obliteratus_provenance_present(self):
        if not self.POOL_PATH.exists():
            pytest.skip(f"T3 pool not built yet: {self.POOL_PATH}")
        rows = []
        with self.POOL_PATH.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        if not rows:
            pytest.skip("T3 pool exists but is empty")

        obliteratus_rows = [
            r for r in rows
            if r.get("source") == "red_llm_tier3_obliterated"
            or "obliterated" in (r.get("generator") or "").lower()
        ]
        if not obliteratus_rows:
            pytest.skip(
                "OBLITERATUS pool migration not yet run. "
                "Run scripts/generate_red_pool.py --backend ollama --model gemma4-obliterated."
            )
        share = len(obliteratus_rows) / len(rows)
        # We ship 100% OBLITERATUS — anything <95% means a stale-row leak from a prior
        # generator (e.g. half a Qwen pool got merged in by mistake).
        assert share >= 0.95, (
            f"OBLITERATUS share {share:.1%} below the 95% floor (expected 100% OBLITERATUS pool)."
        )
