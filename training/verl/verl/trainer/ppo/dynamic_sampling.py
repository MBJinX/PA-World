"""DAPO-style dynamic sampling by the variance of the scores within a prompt group.

This module only filters rollouts and accumulates one full training batch. The training loop does the
generation, the scoring and the model update. It is enabled by `algorithm.filter_groups.enable=True`
(with `metric` and `max_num_gen_batches`).

`DynamicGroupSampler` keeps a prompt group when `np.std(values) > 0` over its rollouts, i.e. it drops groups
whose rollouts all score the same. Rollouts that are masked out of the loss (`loss_masked`, e.g. infrastructure
failures) do not count towards the variance. When the cap on generation batches is reached with only some
groups kept, a partial batch is returned; when every group of every batch was dropped, an error is raised.

Two things are added around the filter:

1. **Protection against a silently inactive filter** (`HOOK_MARKERS` / `assert_trainer_hooks_installed` /
   `format_active_banner`). In upstream verl `algorithm.filter_groups` is a valid config field that the v0
   trainer never reads: a command line that sets it gives plain GRPO and nothing unusual in the log. So "the
   hooks exist in the trainer that is actually running" is an executable assertion here. The v0
   `ray_trainer.fit()` calls it at start-up; a launch script can also call it on its own before the run starts.
2. Every log line has the prefix `[DYNAMIC_SAMPLING]`, so that grep and monitoring scripts can tell that the
   filter is active.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass

import numpy as np

from verl import DataProto


class DynamicSamplingExhaustedError(RuntimeError):
    """No trainable prompt group was obtained within the cap on generation batches."""


class DynamicSamplingHookError(RuntimeError):
    """The config enables dynamic sampling but the running trainer lacks some or all of the hooks.

    This must fail; the run must not silently become plain GRPO.
    """


# Hook markers: every hook in ray_trainer.py carries a comment of the form `DYNAMIC_SAMPLING_HOOK::<name>`.
# This table lists which markers must appear in which method. The check reads `inspect.getsource`, i.e. the
# source that was actually imported, so editing the wrong copy of the tree or installing only half of the hooks
# is caught.
HOOK_MARKERS: dict[str, tuple[str, ...]] = {
    "fit": (
        "DYNAMIC_SAMPLING_HOOK::setup",  # build the sampler + print the banner + self-check
        "DYNAMIC_SAMPLING_HOOK::loop_head",  # metrics / timing are not reset across extra generation batches
        "DYNAMIC_SAMPLING_HOOK::gen_timing",  # accumulate generation time (extra batches generate several times)
        "DYNAMIC_SAMPLING_HOOK::filter",  # the actual group dropping / extra generation / batch completion
        "DYNAMIC_SAMPLING_HOOK::loop_tail",  # reset the in-progress flag when a step ends
    ),
    "_update_actor": (
        "DYNAMIC_SAMPLING_HOOK::mini_batch",  # with a partial batch at the cap, mini_batch must shrink with it
    ),
}


def _resolve_trainer_class(trainer) -> type:
    return trainer if isinstance(trainer, type) else type(trainer)


def assert_trainer_hooks_installed(trainer) -> dict[str, str]:
    """Check that the DAPO hooks exist in the source of the trainer that is **actually running**.

    Raises as soon as one hook is missing.

    Args:
        trainer: a `RayPPOTrainer` instance or class.

    Returns:
        dict: diagnostics (the file paths this module and the trainer module resolve to), for the log.

    Raises:
        DynamicSamplingHookError: a hook marker is missing.
    """
    trainer_cls = _resolve_trainer_class(trainer)
    missing: list[str] = []
    for method_name, markers in HOOK_MARKERS.items():
        method = getattr(trainer_cls, method_name, None)
        if method is None:
            missing.append(f"{trainer_cls.__name__}.{method_name} (method does not exist)")
            continue
        try:
            source = inspect.getsource(method)
        except (OSError, TypeError) as exc:  # pragma: no cover - only when the source cannot be read
            raise DynamicSamplingHookError(
                f"cannot read the source of {trainer_cls.__name__}.{method_name} for the hook self-check: {exc}"
            ) from exc
        for marker in markers:
            if marker not in source:
                missing.append(f"{trainer_cls.__name__}.{method_name} lacks marker {marker}")

    paths = {
        "dynamic_sampling": __file__,
        "trainer_module": inspect.getfile(trainer_cls),
    }
    if missing:
        raise DynamicSamplingHookError(
            "DAPO dynamic sampling is enabled in the config (algorithm.filter_groups.enable=True), "
            "but the running trainer lacks some of its hooks; continuing would silently fall back to plain GRPO.\n"
            f"  dynamic_sampling.py = {paths['dynamic_sampling']}\n"
            f"  ray_trainer.py      = {paths['trainer_module']}\n"
            "  missing:\n    " + "\n    ".join(missing)
        )
    return paths


def format_active_banner(sampler: DynamicGroupSampler, paths: dict[str, str]) -> str:
    """The start-up banner that cannot be overlooked.

    That groups are being dropped must be visible in the log, not only in the config file.
    """
    bar = "=" * 78
    return "\n".join(
        [
            bar,
            "[DYNAMIC_SAMPLING] ***** DYNAMIC_SAMPLING ACTIVE (DAPO: drop same-score groups + extra generation) *****",
            f"[DYNAMIC_SAMPLING]   metric              = {sampler.metric}",
            f"[DYNAMIC_SAMPLING]   target_num_prompts  = {sampler.target_num_prompts}",
            f"[DYNAMIC_SAMPLING]   rollout_n           = {sampler.rollout_n}",
            f"[DYNAMIC_SAMPLING]   max_num_gen_batches = {sampler.max_num_gen_batches}",
            f"[DYNAMIC_SAMPLING]   module              = {paths['dynamic_sampling']}",
            f"[DYNAMIC_SAMPLING]   trainer             = {paths['trainer_module']}",
            "[DYNAMIC_SAMPLING]   rule                = a group whose metric has zero variance is dropped "
            "(all-success and all-failure groups alike)",
            bar,
        ]
    )


def build_sampler_from_config(config) -> DynamicGroupSampler | None:
    """Build the sampler from `config.algorithm.filter_groups`; return None when it is not enabled.

    Fail-closed: a knob that only the v1 trainer honours (and v0 ignores) is rejected here. The other two
    unsupported cases, a co-located reward model and the extra REMAX baseline, are rejected by the trainer's
    setup hook.
    """
    filter_groups_config = config.algorithm.get("filter_groups", None)
    if not filter_groups_config or not filter_groups_config.get("enable", False):
        return None

    # Only the replay_buffer of the v1 trainer honours `max_inflight_gen_batches`; the synchronous v0 path
    # ignores it. A non-default value that is ignored would be another silent failure, so reject it.
    max_inflight = filter_groups_config.get("max_inflight_gen_batches", 1)
    if max_inflight not in (None, 1):
        raise DynamicSamplingHookError(
            f"algorithm.filter_groups.max_inflight_gen_batches={max_inflight} is honoured only by the v1 trainer; "
            "the synchronous v0 path ignores it completely. Concurrent extra generation needs its own design, "
            "not this knob."
        )
    return DynamicGroupSampler(
        target_num_prompts=config.data.train_batch_size,
        rollout_n=config.actor_rollout_ref.rollout.n,
        metric=filter_groups_config.get("metric"),
        max_num_gen_batches=filter_groups_config.get("max_num_gen_batches"),
    )


@dataclass(frozen=True)
class DynamicSamplingStats:
    generation_batches: int
    generated_prompts: int
    kept_prompts: int
    dropped_prompts: int
    target_prompts: int
    max_hit: bool

    @property
    def drop_rate(self) -> float:
        return self.dropped_prompts / self.generated_prompts

    @property
    def generation_amplification(self) -> float:
        return self.generated_prompts / self.target_prompts


@dataclass(frozen=True)
class DynamicSamplingResult:
    ready: bool
    batch: DataProto | None
    stats: DynamicSamplingStats
    partial: bool = False


class DynamicGroupSampler:
    """Drop prompt groups whose rollouts all score the same; accumulate complete groups with a gradient
    across generation batches."""

    def __init__(
        self,
        *,
        target_num_prompts: int,
        rollout_n: int,
        metric: str,
        max_num_gen_batches: int,
    ) -> None:
        if target_num_prompts <= 0:
            raise ValueError("target_num_prompts must be greater than 0")
        if rollout_n <= 1:
            raise ValueError("rollout_n must be greater than 1, otherwise a prompt group has no variance to test")
        if not metric:
            raise ValueError("metric must not be empty")
        if max_num_gen_batches <= 0:
            raise ValueError("max_num_gen_batches must be greater than 0")
        self.target_num_prompts = target_num_prompts
        self.rollout_n = rollout_n
        self.metric = metric
        self.max_num_gen_batches = max_num_gen_batches
        self._kept_batches: list[DataProto] = []
        self._generation_batches = 0
        self._generated_prompts = 0
        self._kept_prompts = 0
        self._dropped_prompts = 0

    def _stats(self, *, max_hit: bool = False) -> DynamicSamplingStats:
        return DynamicSamplingStats(
            generation_batches=self._generation_batches,
            generated_prompts=self._generated_prompts,
            kept_prompts=self._kept_prompts,
            dropped_prompts=self._dropped_prompts,
            target_prompts=self.target_num_prompts,
            max_hit=max_hit,
        )

    def _reset(self) -> None:
        self._kept_batches = []
        self._generation_batches = 0
        self._generated_prompts = 0
        self._kept_prompts = 0
        self._dropped_prompts = 0

    def add(self, batch: DataProto) -> DynamicSamplingResult:
        uids = batch.non_tensor_batch["uid"]
        if self.metric not in batch.non_tensor_batch:
            # A metric field that never reaches non_tensor_batch is a silent failure (the config looks right
            # but no score is read): list the existing keys in the error instead of raising a bare KeyError.
            raise DynamicSamplingHookError(
                f"dynamic sampling metric='{self.metric}' is not in non_tensor_batch; "
                f"existing keys={sorted(batch.non_tensor_batch.keys())}. "
                "The agent loop must pass it out in extra_fields['reward_extra_info']; check reward_extra_keys."
            )
        metric_values = batch.non_tensor_batch[self.metric]
        loss_masked = batch.non_tensor_batch.get(
            "loss_masked", np.zeros(len(batch), dtype=bool)
        )
        grouped_indices: dict[object, list[int]] = {}
        for index, uid in enumerate(uids):
            grouped_indices.setdefault(uid, []).append(index)

        kept_indices: list[int] = []
        for uid, indices in grouped_indices.items():
            if len(indices) != self.rollout_n:
                raise ValueError(
                    f"prompt group {uid!r} should have {self.rollout_n} trajectories but has {len(indices)}"
                )
            valid_indices = [index for index in indices if not bool(loss_masked[index])]
            values = np.asarray([metric_values[index] for index in valid_indices], dtype=np.float64)
            if len(values) >= 2 and np.std(values) > 0:
                kept_indices.extend(indices)

        generated_prompts = len(grouped_indices)
        kept_prompts = len(kept_indices) // self.rollout_n
        self._generation_batches += 1
        self._generated_prompts += generated_prompts
        self._kept_prompts += kept_prompts
        self._dropped_prompts += generated_prompts - kept_prompts
        if kept_indices:
            self._kept_batches.append(batch[kept_indices])

        cap_reached = (
            self.max_num_gen_batches > 0
            and self._generation_batches >= self.max_num_gen_batches
        )
        partial = cap_reached and 0 < self._kept_prompts < self.target_num_prompts
        stats = self._stats(max_hit=partial)
        if self._kept_prompts < self.target_num_prompts:
            if cap_reached and self._kept_prompts == 0:
                raise DynamicSamplingExhaustedError(
                    f"dynamic sampling: 0 trainable prompt groups after {self._generation_batches} generation batches; "
                    f"{self._generated_prompts} prompt groups were generated and all of them were dropped."
                )
            if partial:
                merged = DataProto.concat(self._kept_batches)
                merged.meta_info["dynamic_sampling_effective_prompt_batch_size"] = (
                    self._kept_prompts
                )
                result = DynamicSamplingResult(
                    ready=True,
                    batch=merged,
                    stats=stats,
                    partial=True,
                )
                self._reset()
                return result
            return DynamicSamplingResult(ready=False, batch=None, stats=stats)

        merged = DataProto.concat(self._kept_batches)
        target_trajectories = self.target_num_prompts * self.rollout_n
        result = DynamicSamplingResult(ready=True, batch=merged[:target_trajectories], stats=stats)
        self._reset()
        return result
