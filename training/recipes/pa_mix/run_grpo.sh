#!/usr/bin/env bash
# GRPO training with verl on PA-World environment servers (recipe pa_mix).
#
# What the script does:
#   - it launches the trainer of verl (verl.trainer.main_ppo) on one node
#   - rollouts are generated with vLLM (async mode): the agent loop pa_mix_agent (configs/agent_loop.yaml) runs
#     multi-turn episodes against the environment servers over HTTP; the workers get the server table as
#     PA_ENV_SERVERS
#   - the advantage estimator is pa_grpo, a custom estimator: GRPO that keeps invalid samples out of the group
#     statistics. VERL_IMPORT_MODULES=pa_mix.driver_hooks registers it on the driver side, together with training
#     metrics grouped by environment
#   - the initial prompt contains all tool schemas (about 8.15k tokens measured on WorkBench), so
#     rollout.prompt_length is set to CTX_BUDGET
#   - the run is written to OUT, by default $OUT_ROOT/<run kind>_think_<on|off>_seed<seed>/run with
#     OUT_ROOT = <repository root>/runs/train: train.log, launch_params.txt, checkpoints/ and the per-episode
#     records pa_rollout_dump/attempt_<ATTEMPT>/. This is the layout that training/tools/health_check.py --seg <name>
#     and training/tools/train_stats.py --seg <name> resolve
#
# What must exist before it is called:
#   1. the environment servers are running (started with pa_mix/launch_env_servers.py) and their server table is in
#      SERVERS_FILE
#   2. TRAIN_FILES is a parquet made by pa_mix/prepare_data.py (VAL_FILES defaults to TRAIN_FILES)
#   3. MODEL is a local model directory
#   4. GPUS lists the GPUs of the run
#
# Usage:
#   smoke run : RUN_KIND=smoke GPUS=0,1,2,3 MODEL=... SERVERS_FILE=... TRAIN_FILES=... bash $0
#   formal run:                GPUS=0,1,2,3 MODEL=... SERVERS_FILE=... TRAIN_FILES=... VAL_FILES=... SEED=3042 bash $0
#   check the parameters without launching: DRY_RUN=1 ... (all checks below run, including the health probe of the
#     environment servers; the script exits before the trainer is started)
# A smoke run defaults to 2 steps of batch 4 × n 4, saves no checkpoint, and raises when an environment cannot be
# opened (a formal run masks such a sample).
set -uo pipefail

GPUS=${GPUS:?'GPUS must be set, e.g. 0,1,2,3'}
SERVERS_FILE=${SERVERS_FILE:?'SERVERS_FILE must be set: server table of the environment servers (json/yaml)'}
TRAIN_FILES=${TRAIN_FILES:?'TRAIN_FILES must be set: parquet made by prepare_data.py'}
VAL_FILES=${VAL_FILES:-$TRAIN_FILES}
SEED=${SEED:-3042}
RUN_KIND=${RUN_KIND:-formal}
THINKING=${THINKING:-off}
ATTEMPT=${ATTEMPT:-1}

# ---- paths ----
PA_WORLD=${PA_WORLD:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd -P)}
VERL=${VERL:-$PA_WORLD/training/verl}
RECIPES=${RECIPES:-$PA_WORLD/training/recipes}
ENVS_PY=${ENVS_PY:-$PA_WORLD}                 # the directory that contains pa_envs/: the repository root
PYTHON=${PYTHON:-python}
MODEL=${MODEL:?'MODEL must be set: local directory of the model to train'}
OUT_ROOT=${OUT_ROOT:-$PA_WORLD/runs/train}
EXP_PREFIX=${EXP_PREFIX:-pa_mix}        # prefix of the experiment name

# ---- defaults. All defaults from here to the hard checks are those of a 4-GPU run of a 4B model (Qwen3.5-4B,
# thinking off). Other models override them through the environment; the per-model values are documented in
# training/README.md ----
# FSDP param / optimizer offload. False in the 4B runs; the 27B model (Qwen3.8-27B) sets True, otherwise the
# optimizer state does not fit on 8×80G
OFFLOAD=${OFFLOAD:-False}
case "$OFFLOAD" in True|False) ;; *) echo "FATAL: OFFLOAD must be True|False, got $OFFLOAD" >&2; exit 2 ;; esac
# Qwen3.5-35B-A3B (a mixture-of-experts model) needs FSDP2 + offload_policy with the fused kernels off
FSDP_STRATEGY=${FSDP_STRATEGY:-fsdp}
FUSED_KERNELS=${FUSED_KERNELS:-True}
case "$FSDP_STRATEGY" in fsdp|fsdp2) ;; *) echo "FATAL: FSDP_STRATEGY must be fsdp|fsdp2, got $FSDP_STRATEGY" >&2; exit 2 ;; esac
case "$FUSED_KERNELS" in True|False) ;; *) echo "FATAL: FUSED_KERNELS must be True|False" >&2; exit 2 ;; esac
EXTRA_ARGS=()
if [ "$FSDP_STRATEGY" = fsdp2 ]; then
  # with fsdp2, offload goes through CPUOffloadPolicy (parameters / gradients / optimizer state stay on the CPU and
  # the step runs on the CPU); it cannot be combined with the param/optimizer_offload of fsdp1
  OFFLOAD_POLICY=${OFFLOAD_POLICY:-True}
  [ "$OFFLOAD" = False ] || { echo "FATAL: with FSDP_STRATEGY=fsdp2 OFFLOAD must be False (use OFFLOAD_POLICY instead)" >&2; exit 2; }
  [ "$OFFLOAD_POLICY" = True ] && [ "$FUSED_KERNELS" = True ] && { echo "FATAL: fsdp2 + offload_policy cannot be combined with fused kernels (lm_head stays on the CPU); set FUSED_KERNELS=False" >&2; exit 2; }
  EXTRA_ARGS+=(actor_rollout_ref.actor.fsdp_config.offload_policy=$OFFLOAD_POLICY actor_rollout_ref.ref.fsdp_config.offload_policy=$OFFLOAD_POLICY)
fi
# (actor_rollout_ref.rollout.calculate_log_probs, which records the vLLM log-probabilities at sampling time, is True
#  in the default configuration of verl; training/rollout_probs_diff_* in train.log comes from it. To write them per
#  sample as well, set PA_LOGP_AUDIT_DIR; see pa_mix/logp_audit.py)
AGENT_CFG=$RECIPES/pa_mix/configs/agent_loop.yaml

# ---- sizes and budgets (same defaults: 4 GPUs, 4B model, thinking off) ----
NEED_GPUS=${NEED_GPUS:-4}; TP=${TP:-1}; SP=${SP:-2}   # GPUS must list exactly NEED_GPUS GPUs (an 8-GPU run sets NEED_GPUS=8)
MAX_TURNS=${MAX_TURNS:-50}
PER_TURN_TOKENS=${PER_TURN_TOKENS:-2048}
MAX_PROMPT=${MAX_PROMPT:-4096}            # only used by the over-length filter of the placeholder prompt in the parquet and by the MAX_SEQ hard check
MAX_RESP=${MAX_RESP:-28672}
CTX_BUDGET=${CTX_BUDGET:-32768}
PPO_MAX_TOKEN=${PPO_MAX_TOKEN:-16896}
LOGP_MAX_TOKEN=${LOGP_MAX_TOKEN:-16896}
LR=${LR:-1e-6}
VLLM_UTIL=${VLLM_UTIL:-0.55}              # with 0.9 a smoke run ran out of GPU memory (the cumem allocation of vLLM failed after the rollout)
VLLM_MAX_NUM_SEQS=${VLLM_MAX_NUM_SEQS:-32}
MAX_TOOL_RESPONSE_CHARS=${MAX_TOOL_RESPONSE_CHARS:-8000}
ADV_ESTIMATOR=${ADV_ESTIMATOR:-pa_grpo}
case "$RUN_KIND" in
  formal) BATCH=${BATCH:-25}; ROLLOUT_N=${ROLLOUT_N:-8}; STEPS=${STEPS:-50}; SAVE_FREQ=${SAVE_FREQ:-5} ;;
  smoke)  BATCH=${BATCH:-4};  ROLLOUT_N=${ROLLOUT_N:-4}; STEPS=${STEPS:-2};  SAVE_FREQ=-1 ;;   # a smoke run needs ≥2 steps: weight synchronisation is only verified at step 2
  *) echo "FATAL: RUN_KIND must be formal|smoke" >&2; exit 2 ;;
esac
TEST_FREQ=${TEST_FREQ:--1}
VAL_BEFORE_TRAIN=${VAL_BEFORE_TRAIN:-False}

case "$THINKING" in
  off) THINK_ARGS=('+data.apply_chat_template_kwargs.enable_thinking=False') ;;
  on)  THINK_ARGS=(); echo "[warning] the length budgets were not calibrated for thinking mode in this domain; use the readings for calibration only" ;;
  *) echo "FATAL: THINKING must be off|on" >&2; exit 2 ;;
esac

# ---- hard checks ----
IFS=, read -r -a gpu_array <<< "$GPUS"
[ "${#gpu_array[@]}" -eq "$NEED_GPUS" ] || { echo "FATAL: exactly $NEED_GPUS GPUs are required, got ${#gpu_array[@]} ($GPUS)" >&2; exit 2; }
[ $(( NEED_GPUS % TP )) -eq 0 ] && [ $(( NEED_GPUS % SP )) -eq 0 ] || { echo "FATAL: the number of GPUs must be divisible by TP and by SP" >&2; exit 2; }
MAX_SEQ=$((MAX_PROMPT + MAX_RESP))
[ $((PPO_MAX_TOKEN * SP)) -ge "$CTX_BUDGET" ] || { echo "FATAL: ppo_max_token×SP < CTX_BUDGET (a single sequence does not fit)" >&2; exit 2; }
[ $((LOGP_MAX_TOKEN * SP)) -ge "$CTX_BUDGET" ] || { echo "FATAL: logp_max_token×SP < CTX_BUDGET" >&2; exit 2; }
[ "$CTX_BUDGET" -ge "$MAX_SEQ" ] || { echo "FATAL: CTX_BUDGET < max_prompt+max_response" >&2; exit 2; }
[ $((PER_TURN_TOKENS * 8)) -le "$MAX_RESP" ] || { echo "FATAL: per_turn×8 > max_response (lesson of an earlier run: 18.65% hit the response limit)" >&2; exit 2; }
if [ "$SAVE_FREQ" -gt 0 ] && [ "${SAVE_GATE:-1}" = "1" ]; then   # SAVE_GATE=0 skips this check (a run that saves only its last step, SAVE_FREQ=STEPS)
  for k in 5 15 25 35 45 50; do
    [ "$k" -le "$STEPS" ] || continue
    [ $((k % SAVE_FREQ)) -eq 0 ] || { echo "FATAL: save_freq=$SAVE_FREQ does not save the checkpoint to keep at step $k" >&2; exit 2; }
  done
fi
[ -d "$MODEL" ] || { echo "FATAL: model directory does not exist: $MODEL" >&2; exit 2; }
for f in $TRAIN_FILES $VAL_FILES "$SERVERS_FILE" "$AGENT_CFG"; do
  [ -s "$f" ] || { echo "FATAL: file is missing or empty: $f" >&2; exit 2; }
done

OUT=${OUT:-$OUT_ROOT/${RUN_KIND}_think_${THINKING}_seed${SEED}/run}
# The trainer is started from training/verl (see the cd below), so paths that were given relative to the caller's
# directory are made absolute here
abs_path() { case "$1" in /*) printf '%s\n' "$1" ;; *) if [ -e "$1" ]; then printf '%s\n' "$PWD/$1"; else printf '%s\n' "$1"; fi ;; esac; }
TRAIN_FILES=$(abs_path "$TRAIN_FILES"); VAL_FILES=$(abs_path "$VAL_FILES")
SERVERS_FILE=$(abs_path "$SERVERS_FILE"); MODEL=$(abs_path "$MODEL")
case "$OUT" in /*) ;; *) OUT="$PWD/$OUT" ;; esac
DUMP_DIR="$OUT/pa_rollout_dump/attempt_${ATTEMPT}"
mkdir -p "$OUT" "$DUMP_DIR"

unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY 2>/dev/null || true
# Inherited variables that break the run: with them setuptools cannot find distutils (the TaskRunner dies when it
# starts vLLM), and vllm tries to import modelscope, which is not installed
unset VLLM_USE_MODELSCOPE LMDEPLOY_USE_MODELSCOPE MODELSCOPE_CACHE SETUPTOOLS_USE_DISTUTILS 2>/dev/null || true
export VLLM_USE_MODELSCOPE=False VLLM_WORKER_MULTIPROC_METHOD=spawn
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline WANDB_DIR="$OUT"
export RAY_TMPDIR="/tmp/rpa_${SEED}_${RUN_KIND}" TORCHINDUCTOR_CACHE_DIR="/tmp/ipa_${SEED}_${RUN_KIND}" VLLM_CACHE_ROOT="/tmp/vpa_${SEED}_${RUN_KIND}"
mkdir -p "$RAY_TMPDIR" "$TORCHINDUCTOR_CACHE_DIR" "$VLLM_CACHE_ROOT"
export FLA_DISABLE_BACKEND_DISPATCH=${FLA_DISABLE_BACKEND_DISPATCH:-1}
export VERL_GRAD_SYNC_EVERY_MICROBATCH=${VERL_GRAD_SYNC_EVERY_MICROBATCH:-1}
export VERL_FUSED_LINEAR_CHUNK_SIZE=${VERL_FUSED_LINEAR_CHUNK_SIZE:-128}
# The optimizer state is on the GPU only briefly around the step (our patch to verl, see
# training/verl/verl/workers/engine/base.py). Default 0 = the original behaviour of verl; the 27B model sets 1,
# otherwise the AdamW state (27.5 GB per GPU) stays on the GPU for the whole update phase and step 2 runs out of
# memory
export VERL_LAZY_OPTIMIZER_LOAD=${VERL_LAZY_OPTIMIZER_LOAD:-0}
unset PYTORCH_CUDA_ALLOC_CONF 2>/dev/null || true

# ---- check which source tree runs (the tree that is edited is not necessarily the tree that is imported) ----
export PYTHONPATH="$VERL:$RECIPES:$ENVS_PY:${PYTHONPATH:-}"
runtime=$("$PYTHON" -c 'import verl, pa_mix.pa_agent_loop as a, pa_envs.client as c; print(verl.__file__); print(a.__file__); print(c.__file__)') \
  || { echo "FATAL: import failed (verl / pa_mix / pa_envs)" >&2; exit 2; }
printf '%s\n' "$runtime" > "$OUT/runtime_tree.txt"
printf '%s\n' "$runtime" | grep -qF "$VERL/verl/__init__.py" || { echo "FATAL: the imported verl is not the copy of this repository: $runtime" >&2; exit 2; }
printf '%s\n' "$runtime" | grep -qF "$RECIPES/pa_mix/pa_agent_loop.py" || { echo "FATAL: the imported pa_mix is not the copy of this repository: $runtime" >&2; exit 2; }

# ---- health probe of the environment servers: every server in the server table must answer /health ----
"$PYTHON" - "$SERVERS_FILE" <<'PY' || exit 2
import os, sys
os.environ["PA_ENV_SERVERS"] = sys.argv[1]
from pa_mix.pa_common import resolve_servers
from pa_envs.client import EnvClient
bad = []
for env, urls in resolve_servers().items():
    for u in urls:
        try:
            h = EnvClient(u, timeout=10, retries=0).health()[0]
            assert h["env"] == env, f"the server at {u} runs {h['env']}, not {env}"
        except Exception as e:  # noqa: BLE001
            bad.append(f"{env} {u}: {e}")
    print(f"[health probe] {env}: {len(urls)} servers")
if bad:
    print("FATAL: environment servers not reachable:\n  " + "\n  ".join(bad), file=sys.stderr)
    sys.exit(2)
PY

EXPERIMENT="${EXP_PREFIX}_${RUN_KIND}_think_${THINKING}_${ADV_ESTIMATOR}_seed${SEED}"
{
  echo "=============================================="
  echo " $EXPERIMENT  $(date '+%F %T')"
  echo " model=$MODEL offload=$OFFLOAD lazy_optimizer_load=$VERL_LAZY_OPTIMIZER_LOAD"
  [ "${#EXTRA_ARGS[@]}" -gt 0 ] && echo " strategy=$FSDP_STRATEGY fused_kernels=$FUSED_KERNELS extra_args=${EXTRA_ARGS[*]}"
  echo " gpus=$GPUS TP=$TP SP=$SP  batch=$BATCH × n=$ROLLOUT_N  steps=$STEPS save_freq=$SAVE_FREQ  adv_estimator=$ADV_ESTIMATOR"
  echo " max_turns=$MAX_TURNS per_turn=$PER_TURN_TOKENS resp=$MAX_RESP ctx=$CTX_BUDGET ppo_tok=$PPO_MAX_TOKEN(×SP=$((PPO_MAX_TOKEN*SP)))"
  echo " vLLM util=$VLLM_UTIL max_num_seqs=$VLLM_MAX_NUM_SEQS  thinking=$THINKING"
  echo " train=$TRAIN_FILES  val=$VAL_FILES  servers=$SERVERS_FILE"
  echo " output=$OUT"
  echo "=============================================="
} | tee "$OUT/launch_params.txt"
cp "$SERVERS_FILE" "$OUT/servers_snapshot" 2>/dev/null || true

# Optional settings of the recipe (fields of PAMixConfig: preference training, reward coefficients and others). A
# variable is passed to the workers and recorded in launch_params.txt only when it is set; when it is unset nothing
# is passed and the recipe uses its own default
PREF_RE=()
for v in PA_PREF_PROFILE_FILE PA_PREF_CONSENT PA_PREF_MAX_CONSENTS PA_PREF_TASK_AWARE PA_PREF_VIOLATION_PENALTY \
         PA_PREF_PENALIZE_HIDDEN PA_PREF_PENALTY_DIMS PA_EXTRA_WRITE_PENALTY PA_EXTRA_WRITE_CAP PA_IDLE_PENALTY \
         PA_RESTRAINT_ACT_PENALTY PA_RESTRAINT_HOLD_BONUS PA_REWARD_FLOOR PA_SYSTEM_PROMPT_MODE \
         PA_REPEAT_ERR_PENALTY PA_REPEAT_ERR_CAP PA_EMPTY_ARG_ERR_PENALTY PA_EMPTY_ARG_ERR_CAP PA_PARSE_ERR_PENALTY PA_PARSE_ERR_CAP \
         PA_MAX_TURNS_ZERO_REWARD PA_MAX_TURNS_PENALTY PA_EMPTY_WAIT_PENALTY PA_EMPTY_WAIT_CAP PA_EMPTY_WAIT_POLL PA_EMPTY_WAIT_MINUTES_ONLY PA_GRPO_STD_FLOOR \
         PA_CTX_MODE PA_CTX_TRIGGER_FRAC PA_CTX_TRIGGER_TOKENS PA_CTX_KEEP_RECENT PA_CTX_MIN_CHARS PA_CTX_EMIT \
         PA_TURNS_RULE PA_TURNS_MIN PA_TURNS_PER_GOLD PA_TURNS_PLUS PA_SEG_RESERVE_TURNS PA_MAX_PARALLEL_CALLS \
         PA_LIVE_TEXT_WITH_WAIT PA_LIVE_OUT_CLIP PA_LIVE_SYSTEM_PROMPT_MODE PA_LIVE_TURNS_RULE PA_PROGRESS_REWARD PA_OPEN_FULL_WAIT_S \
         PA_LOGP_AUDIT_DIR PA_DUMP_TRACE PA_TOOL_ALIAS_P PA_TOOL_ALIAS_SEMANTIC_FRAC PA_TOOL_ALIAS_PARAM_P PA_TOOL_ALIAS_SEED; do
  if [ -n "${!v:-}" ]; then PREF_RE+=("+ray_kwargs.ray_init.runtime_env.env_vars.$v=\"${!v}\""); echo " $v=${!v}" | tee -a "$OUT/launch_params.txt"; fi
done

# Switches for stable training / against drift. The defaults turn them off (no KL loss, constant learning rate, no
# dynamic sampling); enable them as needed
USE_KL_LOSS=${USE_KL_LOSS:-False}
KL_LOSS_COEF=${KL_LOSS_COEF:-0.0}
KL_LOSS_TYPE=${KL_LOSS_TYPE:-low_var_kl}
LOSS_AGG_MODE=${LOSS_AGG_MODE:-token-mean}
LR_SCHEDULER_TYPE=${LR_SCHEDULER_TYPE:-constant}
MIN_LR_RATIO=${MIN_LR_RATIO:-0.0}
DYNAMIC_SAMPLING=${DYNAMIC_SAMPLING:-False}
DYNAMIC_SAMPLING_METRIC=${DYNAMIC_SAMPLING_METRIC:-pa_task_success}
DYNAMIC_SAMPLING_MAX_GEN_BATCHES=${DYNAMIC_SAMPLING_MAX_GEN_BATCHES:-4}
DS_ARGS=()
if [ "$DYNAMIC_SAMPLING" = "True" ] || [ "$DYNAMIC_SAMPLING" = "true" ] || [ "$DYNAMIC_SAMPLING" = "1" ]; then
  DS_ARGS+=(
    algorithm.filter_groups.enable=True
    "algorithm.filter_groups.metric=$DYNAMIC_SAMPLING_METRIC"
    "algorithm.filter_groups.max_num_gen_batches=$DYNAMIC_SAMPLING_MAX_GEN_BATCHES"
  )
fi
echo " kl=$USE_KL_LOSS($KL_LOSS_COEF/$KL_LOSS_TYPE) loss_agg=$LOSS_AGG_MODE lr_sched=$LR_SCHEDULER_TYPE(min=$MIN_LR_RATIO) dynamic_sampling=$DYNAMIC_SAMPLING($DYNAMIC_SAMPLING_METRIC)" | tee -a "$OUT/launch_params.txt"

if [ "${DRY_RUN:-0}" = "1" ]; then echo "[DRY_RUN] parameters and hard checks all passed; training not launched"; exit 0; fi

cd "$VERL" || exit 2
set +e
RE=+ray_kwargs.ray_init.runtime_env.env_vars
ROLLOUT_NAME=vllm CUDA_VISIBLE_DEVICES="$GPUS" "$PYTHON" -m verl.trainer.main_ppo \
  $RE.PYTHONPATH="$VERL:$RECIPES:$ENVS_PY" \
  "$RE.VERL_IMPORT_MODULES=\"pa_mix.driver_hooks\"" \
  $RE.VLLM_WORKER_MULTIPROC_METHOD=spawn \
  "$RE.VLLM_USE_MODELSCOPE=\"False\"" \
  $RE.PA_ENV_SERVERS="$SERVERS_FILE" \
  "$RE.PA_MAX_TURNS=\"$MAX_TURNS\"" \
  "$RE.PA_PER_TURN_TOKENS=\"$PER_TURN_TOKENS\"" \
  "$RE.PA_CTX_BUDGET=\"$CTX_BUDGET\"" \
  "$RE.PA_MAX_TOOL_RESPONSE_CHARS=\"$MAX_TOOL_RESPONSE_CHARS\"" \
  "$RE.PA_INFRA_MASK=\"1\"" \
  "$RE.PA_OPEN_FAIL_MODE=\"$([ "$RUN_KIND" = smoke ] && echo raise || echo mask)\"" \
  "$RE.PA_EXPECT_VERL=\"$VERL\"" \
  $RE.PA_ROLLOUT_DUMP="$DUMP_DIR" \
  $RE.TORCHINDUCTOR_CACHE_DIR="$TORCHINDUCTOR_CACHE_DIR" \
  $RE.VLLM_CACHE_ROOT="$VLLM_CACHE_ROOT" \
  "$RE.FLA_DISABLE_BACKEND_DISPATCH=\"$FLA_DISABLE_BACKEND_DISPATCH\"" \
  "$RE.VERL_GRAD_SYNC_EVERY_MICROBATCH=\"$VERL_GRAD_SYNC_EVERY_MICROBATCH\"" \
  "$RE.VERL_FUSED_LINEAR_CHUNK_SIZE=\"$VERL_FUSED_LINEAR_CHUNK_SIZE\"" \
  "$RE.VERL_LAZY_OPTIMIZER_LOAD=\"$VERL_LAZY_OPTIMIZER_LOAD\"" \
  "${PREF_RE[@]}" \
  $RE.WANDB_MODE=offline \
  $RE.WANDB_DIR="$OUT" \
  "$RE.HF_HUB_OFFLINE=\"1\"" \
  "$RE.TRANSFORMERS_OFFLINE=\"1\"" \
  trainer.use_v1=False \
  algorithm.adv_estimator="$ADV_ESTIMATOR" \
  algorithm.norm_adv_by_std_in_grpo=${NORM_ADV_BY_STD:-True} \
  algorithm.use_kl_in_reward=False \
  algorithm.rollout_correction.rollout_is=null \
  algorithm.rollout_correction.rollout_rs=null \
  algorithm.rollout_correction.bypass_mode=false \
  "${DS_ARGS[@]}" \
  data.train_files="$TRAIN_FILES" \
  data.val_files="$VAL_FILES" \
  data.train_batch_size=$BATCH \
  data.val_batch_size=${VAL_BATCH:-null} \
  data.max_prompt_length=$MAX_PROMPT \
  data.max_response_length=$MAX_RESP \
  data.return_raw_chat=True \
  data.shuffle=True \
  data.seed=$SEED \
  data.filter_overlong_prompts=True \
  "${THINK_ARGS[@]}" \
  actor_rollout_ref.model.path="$MODEL" \
  actor_rollout_ref.actor.optim.lr=$LR \
  actor_rollout_ref.actor.optim.lr_scheduler_type=$LR_SCHEDULER_TYPE \
  actor_rollout_ref.actor.optim.min_lr_ratio=$MIN_LR_RATIO \
  actor_rollout_ref.actor.use_kl_loss=$USE_KL_LOSS \
  actor_rollout_ref.actor.kl_loss_coef=$KL_LOSS_COEF \
  actor_rollout_ref.actor.kl_loss_type=$KL_LOSS_TYPE \
  actor_rollout_ref.actor.loss_agg_mode=$LOSS_AGG_MODE \
  actor_rollout_ref.actor.policy_loss.loss_mode=vanilla \
  actor_rollout_ref.actor.ppo_mini_batch_size=$BATCH \
  actor_rollout_ref.actor.ulysses_sequence_parallel_size=$SP \
  actor_rollout_ref.actor.entropy_from_logits_with_chunking=True \
  actor_rollout_ref.actor.entropy_checkpointing=True \
  actor_rollout_ref.actor.use_dynamic_bsz=True \
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$PPO_MAX_TOKEN \
  actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
  actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=$LOGP_MAX_TOKEN \
  actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
  actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=$LOGP_MAX_TOKEN \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.model.use_fused_kernels=$FUSED_KERNELS \
  actor_rollout_ref.actor.strategy=$FSDP_STRATEGY \
  actor_rollout_ref.actor.fsdp_config.param_offload=$OFFLOAD \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=$OFFLOAD \
  actor_rollout_ref.ref.fsdp_config.param_offload=$OFFLOAD \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.mode=async \
  actor_rollout_ref.rollout.n=$ROLLOUT_N \
  +actor_rollout_ref.rollout.engine_kwargs.vllm.seed=$SEED \
  actor_rollout_ref.rollout.temperature=1.0 \
  actor_rollout_ref.rollout.top_p=1.0 \
  actor_rollout_ref.rollout.top_k=-1 \
  actor_rollout_ref.rollout.val_kwargs.temperature=0 \
  actor_rollout_ref.rollout.val_kwargs.n=1 \
  actor_rollout_ref.rollout.max_model_len=$CTX_BUDGET \
  actor_rollout_ref.rollout.prompt_length=$CTX_BUDGET \
  actor_rollout_ref.rollout.max_num_seqs=$VLLM_MAX_NUM_SEQS \
  actor_rollout_ref.rollout.gpu_memory_utilization=$VLLM_UTIL \
  actor_rollout_ref.rollout.multi_stage_wake_up=True \
  actor_rollout_ref.rollout.tensor_model_parallel_size=$TP \
  actor_rollout_ref.rollout.agent.agent_loop_config_path="$AGENT_CFG" \
  actor_rollout_ref.rollout.agent.default_agent_loop=pa_mix_agent \
  trainer.logger='["console","tensorboard"]' \
  trainer.project_name=pa_world_pa_mix \
  trainer.experiment_name="$EXPERIMENT" \
  trainer.n_gpus_per_node=$NEED_GPUS \
  trainer.nnodes=1 \
  trainer.total_training_steps=$STEPS \
  trainer.total_epochs=${TOTAL_EPOCHS:-100} \
  trainer.save_freq=$SAVE_FREQ \
  trainer.test_freq=$TEST_FREQ \
  trainer.val_before_train=$VAL_BEFORE_TRAIN \
  trainer.log_val_generations=${LOG_VAL_GENERATIONS:-8} \
  trainer.default_local_dir="$OUT/checkpoints" \
  trainer.rollout_data_dir="$OUT/rollout_dump" \
  "${EXTRA_ARGS[@]}" \
  > "$OUT/train.log" 2>&1
rc=$?
set -e
echo "[$(date '+%F %T')] $EXPERIMENT exit code rc=$rc (log $OUT/train.log, per-trajectory dump $DUMP_DIR)"
exit $rc
