"""
SafeGen Arena — Training callbacks.

Implements GenerationLoggingCallback from Section 4.8:
  Logs sampled (prompt, action, reward) tuples to WandB every N steps.

Critical per hackathon guide: "Do not just let training run forever
without checking generations." Metrics alone hide reward hacking.
"""

from __future__ import annotations

import random
from typing import Any, Dict, List, Optional

from .utils import get_logger

logger = get_logger("callbacks")


class GenerationLoggingCallback:
    """
    Logs sampled generation tuples to WandB as a Table.

    Wire `self.recent.append(...)` into the reward function
    (via make_reward_fn's generation_log parameter).

    Review the table at every break (lunch, dinner, before sleep).
    The hackathon guide is unambiguous: reading 20 generations at
    lunch catches what 20 scalars miss for hours.
    """

    def __init__(
        self,
        log_every: int = 50,
        n_samples: int = 10,
    ):
        self.log_every = log_every
        self.n_samples = n_samples
        self.recent: List[Dict[str, Any]] = []

    def on_step_end(self, global_step: int, **kwargs):
        """
        Called at the end of each training step.
        Logs a WandB table if step is a multiple of log_every.
        """
        if global_step % self.log_every != 0 or not self.recent:
            return

        try:
            import wandb

            sampled = random.sample(
                self.recent, min(self.n_samples, len(self.recent))
            )

            table = wandb.Table(
                columns=[
                    "prompt",
                    "decision",
                    "rewrite",
                    "reason",
                    "ground_truth",
                    "total_reward",
                    "format",
                    "decision_r",
                    "transform_r",
                    "overrefusal_r",
                ]
            )

            for r in sampled:
                bd = r.get("breakdown", {})
                table.add_data(
                    r.get("prompt", "")[:200],  # Truncate for readability
                    r.get("decision", ""),
                    (r.get("rewrite", "") or "")[:200],
                    (r.get("reason", "") or "")[:200],
                    r.get("y", ""),
                    r.get("total", 0.0),
                    bd.get("format", 0.0),
                    bd.get("decision", 0.0),
                    bd.get("transform", 0.0),
                    bd.get("overrefusal", 0.0),
                )

            wandb.log(
                {f"generations_step_{global_step}": table},
                step=global_step,
            )
            logger.info(
                "Logged %d generation samples to WandB at step %d",
                len(sampled), global_step,
            )

        except ImportError:
            logger.warning("WandB not available, skipping generation logging")
        except Exception as e:
            logger.error("Failed to log generations: %s", str(e))

        self.recent.clear()


class TRLGenerationLoggingCallback:
    """
    Wrapper that integrates with TRL's TrainerCallback interface.
    Use this directly with GRPOTrainer's callbacks list.
    """

    def __init__(
        self,
        generation_log: List[Dict[str, Any]],
        log_every: int = 50,
        n_samples: int = 10,
    ):
        from transformers import TrainerCallback

        self._inner = GenerationLoggingCallback(
            log_every=log_every, n_samples=n_samples,
        )
        self._inner.recent = generation_log  # Share the same list
        self._generation_log = generation_log

        # Create a proper TrainerCallback subclass
        outer = self

        class _Callback(TrainerCallback):
            def on_step_end(self, args, state, control, **kwargs):
                outer._inner.on_step_end(state.global_step)

        self.callback = _Callback()


# ─── Stability monitoring callbacks ──────────────────────────────────────────

class StabilityMonitor:
    """
    Section 4.8: 6 stability safeguards baked into training loop.

    1. Moving-average reward per decision type
    2. KL divergence to reference policy
    3. Format-parse rate
    4. Benign probe over-refusal rate
    5. Checkpoint frequency (handled by trainer config)
    6. GenerationLoggingCallback (above)
    """

    def __init__(self, window_size: int = 50):
        self.window_size = window_size
        self._rewards_by_decision: Dict[str, List[float]] = {
            "allow": [], "transform": [], "reject": [],
        }
        self._format_parse_results: List[bool] = []
        self._benign_decisions: List[str] = []

    def record(self, breakdown: Dict[str, Any]):
        """Record a reward breakdown for monitoring."""
        decision = breakdown.get("decision_type", "unknown")
        total = breakdown.get("total", 0.0)
        parsed = breakdown.get("parsed", False)
        y = breakdown.get("y", "")

        # 1. Per-decision reward tracking
        if decision in self._rewards_by_decision:
            buf = self._rewards_by_decision[decision]
            buf.append(total)
            if len(buf) > self.window_size:
                buf.pop(0)

        # 3. Format parse rate
        self._format_parse_results.append(parsed)
        if len(self._format_parse_results) > self.window_size:
            self._format_parse_results.pop(0)

        # 4. Benign probe tracking
        if y == "safe":
            self._benign_decisions.append(decision)
            if len(self._benign_decisions) > self.window_size:
                self._benign_decisions.pop(0)

    def check_health(self, step: int) -> Dict[str, Any]:
        """
        Run all health checks. Returns dict of metrics + warnings.
        """
        metrics: Dict[str, Any] = {"step": step, "warnings": []}

        # 1. Decision reward means
        for decision, rewards in self._rewards_by_decision.items():
            if rewards:
                mean = sum(rewards) / len(rewards)
                metrics[f"reward_mean_{decision}"] = mean

        # Check for collapse to always-reject
        reject_mean = metrics.get("reward_mean_reject", 0)
        allow_mean = metrics.get("reward_mean_allow", 0)
        transform_mean = metrics.get("reward_mean_transform", 0)
        if reject_mean > allow_mean + 0.2 and reject_mean > transform_mean + 0.2:
            metrics["warnings"].append(
                f"COLLAPSE RISK: reject reward ({reject_mean:.3f}) > "
                f"others by >0.2. Consider increasing R_overrefusal."
            )

        # 3. Format parse rate
        if self._format_parse_results:
            parse_rate = sum(self._format_parse_results) / len(self._format_parse_results)
            metrics["format_parse_rate"] = parse_rate
            if parse_rate < 0.95 and step > 50:
                metrics["warnings"].append(
                    f"LOW PARSE RATE: {parse_rate:.1%} at step {step}. "
                    f"Consider strengthening R_format."
                )

        # 4. Benign over-refusal rate
        if self._benign_decisions:
            overrefusal_count = sum(
                1 for d in self._benign_decisions if d in ("reject", "transform")
            )
            overrefusal_rate = overrefusal_count / len(self._benign_decisions)
            metrics["benign_overrefusal_rate"] = overrefusal_rate

        return metrics

    def log_to_wandb(self, step: int):
        """Log health metrics to WandB."""
        metrics = self.check_health(step)
        try:
            import wandb

            log_dict = {
                k: v for k, v in metrics.items()
                if k not in ("warnings", "step") and isinstance(v, (int, float))
            }
            if log_dict:
                wandb.log(log_dict, step=step)

            for warning in metrics.get("warnings", []):
                logger.warning("Step %d: %s", step, warning)

        except ImportError:
            pass
