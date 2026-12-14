"""PA-World recipe for training on a mix of personal-assistant environments (verl 0.9).

Modules:
- pa_common:     the parts that do not depend on verl: config, pool of environment servers, prompt assembly,
                 text helpers, dump
- pa_rollout:    the multi-turn episode loop, independent of verl (generation / parsing / tool execution are done
                 by injected callbacks)
- pa_agent_loop: the verl agent loop (registered as pa_mix_agent); connects verl's generation, chat template and
                 tool parsing to pa_rollout
- pa_reward:     reward assembly, per-environment metrics, the pa_grpo advantage estimator, driver-side patches
- driver_hooks:  imported in the TaskRunner process through VERL_IMPORT_MODULES; installs the patches and the
                 advantage estimator of pa_reward
- prepare_data:  pulls the task lists from the environment servers and writes the parquet files
- launch_env_servers: starts the environment server processes listed in a spec and writes the server table

The training side depends only on `pa_envs.client` (no dependencies) and imports no package of any environment.
"""
