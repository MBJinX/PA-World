"""Imported in the TaskRunner (driver) process through `VERL_IMPORT_MODULES=pa_mix.driver_hooks`.

Importing it is enough: it registers the pa_grpo advantage estimator and adds the per-environment metrics
pa_env/<env>/* to the training metrics.
When `PA_LOGP_AUDIT_DIR` is set it also installs the per-sample log-probability audit (rollout against training,
pa_mix.logp_audit); when it is not set, nothing is installed.
"""

from pa_mix.logp_audit import install_logp_audit
from pa_mix.pa_reward import install_driver_hooks

install_driver_hooks()
install_logp_audit()
