# Changes to verl in this copy

This directory is a copy of [verl](https://github.com/volcengine/verl) (Apache-2.0, see `LICENSE` and
`Notice.txt`), taken at commit `e9618406de5bad40041d7612554e465ec2003ec1` (version 0.9.0.dev). It is here so that
the training runs reported in `docs/results.md` can be repeated with the trainer they used.

1161 files are identical to that commit. Ten files are changed and two are added; they are listed below. To see
the changes line by line, check out the commit above from the verl repository and run `diff -ru` against this
directory.

Every change is off until its switch is set, except the two marked "always on", which do not alter the behaviour
of upstream configurations.

## Memory: training a 27B model on 8 GPUs with 80 GB each

| File | Change | Switch |
|---|---|---|
| `verl/models/transformers/dense_common.py`, `verl/models/transformers/qwen3_5.py` | The chunk size of the fused linear layer for PPO was fixed at 512. With a vocabulary of 248,320 tokens each chunk holds several `[chunk, vocab]` float32 tensors, about 2.4 GB at the peak of the backward pass. The chunk size can now be set; 128 brings the peak to about 0.6 GB for the same amount of computation. | `VERL_FUSED_LINEAR_CHUNK_SIZE` (default 512, upstream behaviour) |
| `verl/workers/engine/fsdp/transformer_impl.py` | Upstream synchronises FSDP gradients once per mini-batch and keeps the unsharded gradients until then, which for a 27B model is tens of GB on every GPU. With the switch on, gradients are synchronised after every micro-batch. The sum is the same up to floating-point order. | `VERL_GRAD_SYNC_EVERY_MICROBATCH=1` |
| `verl/workers/engine/base.py`, `verl/workers/engine/fsdp/transformer_impl.py` | With optimizer offload, upstream keeps the optimizer state on the GPU for the whole update phase (27.5 GB per GPU for AdamW on a 27B model). With the switch on, the state is moved to the GPU just before `optimizer.step()` and back right after it. | `VERL_LAZY_OPTIMIZER_LOAD=1` (needs `optimizer_offload=True`) |

## Sampling

| File | Change | Switch |
|---|---|---|
| `verl/trainer/ppo/dynamic_sampling.py` (new), `verl/trainer/ppo/ray_trainer.py` | Dynamic sampling. A group of rollouts of one task in which every rollout gets the same score has zero advantage. Such groups are dropped and further batches are generated until the training batch is full or the cap on generation batches is reached. Upstream accepts `algorithm.filter_groups` in the configuration, but the v0 trainer never reads it. With the option on, the trainer checks at start-up that every hook is present in the source that is actually running and prints a banner; the mini-batch size follows the number of groups kept; generation time is summed over the extra batches; the vLLM replicas stay awake until the batch is complete. Metrics are logged under `train/dynamic_sampling/`. | `algorithm.filter_groups.enable=True`, with `.metric` and `.max_num_gen_batches` |
| `verl/trainer/ppo/core_algos.py` | GRPO: a floor under the standard deviation of a group, so that a group with one outlier among near-identical scores does not produce very large advantages. With the floor on, a group whose scores are all equal gets advantage 0. | `algorithm.grpo_std_floor`, or `PA_GRPO_STD_FLOOR` / `VERL_GRPO_STD_FLOOR` (default 0: upstream behaviour) |
| `verl/trainer/ppo/core_algos.py` | `agg_loss`: the divisor is clamped to at least 1, so a batch whose loss mask is entirely zero gives 0 instead of NaN. | always on |

## Resuming

| File | Change | Switch |
|---|---|---|
| `verl/utils/torch_functional.py`, `verl/workers/engine/fsdp/transformer_impl.py`, `tests/utils/test_reconcile_resume_lr_on_cpu.py` (new) | When a run resumes from a checkpoint, the optimizer and scheduler state silently restore the learning rate that was in force when the checkpoint was written, overriding the one in the new configuration. `reconcile_resume_lr` makes the configured value win: it rewrites the base learning rate and recomputes the current one from the scheduler's progress. Optimizer moments and step counts are untouched. When the two values agree nothing happens. A line starting with `[RESUME_LR_RECONCILED]` is printed when a value was changed. | on by default; `VERL_RESUME_KEEP_CKPT_LR=1` restores the upstream behaviour |

## Hooks for recipes

| File | Change | Switch |
|---|---|---|
| `verl/trainer/main_ppo_v0.py` | Modules named in an environment variable are imported in the driver process before the trainer is built. The recipe uses it to register its advantage estimator and its per-environment metrics (`pa_mix.driver_hooks`). | `VERL_IMPORT_MODULES=<module>[,<module>...]` |
| `verl/trainer/ppo/ray_trainer.py` | An advantage estimator receives `non_tensor_batch`, `batch` and `meta_info` when its signature declares them. Upstream passed the first two to the `gdpo` estimator only, by name; `gdpo` declares both, so it is served as before, and no other built-in estimator declares any of the three. | always on |
| `verl/trainer/ppo/ray_trainer.py` | The current training step is handed to the rollout as a per-sample field `global_steps`, so that an agent loop can record it. The field is removed again before the batch is used for training. | always on |
| `verl/experimental/agent_loop/agent_loop.py` | An agent loop may return per-turn rewards (`step_reward_pos`, `step_reward_val` in its extra fields); they are then written at those token positions instead of one score at the last token. The recipe in this repository does not use it. | only when an agent loop returns those fields |

`.gitignore` gains one line (`tensorboard_log/`).
