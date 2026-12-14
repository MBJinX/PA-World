# Protocol v3: one setting for training and evaluation

All numbers we report were produced with the same interaction protocol on both sides (RL rollouts and evaluation).
The values live in one file, [`pa_envs/protocol_v3.env`](../pa_envs/protocol_v3.env), read by
`pa_envs.protocol.load_protocol("v3")`. Changing any value means defining a new protocol (v4), never editing v3.

| key | v3 value | meaning |
|---|---|---|
| `PA_POOL_TOOLS` | `task` | tool list is cut per task: the five standard apps + apps the task uses, at most 40 tools |
| `PA_MAX_TOOL_RESPONSE_CHARS` | 8000 | longer tool outputs are cut in the middle |
| `PA_MAX_PARALLEL_CALLS` | 8 | tool calls beyond 8 in one assistant turn are not executed and return an error |
| `PA_PER_TURN_TOKENS` | 2048 | generation budget per assistant turn |
| `PA_LIVE_TURNS_RULE` | `gold_wake` | turn budget of an event-driven task = max(30, 2 x (reference tool calls + wake-ups) + 10) |
| `PA_LIVE_TEXT_WITH_WAIT` | `drop` | text written next to `wait` / `set_wakeup` in the same message is **not** delivered to the user; to talk to the user, call `send_message_to_user` or reply with plain text |
| `PA_LIVE_SYSTEM_PROMPT_MODE` | `env` | event-driven tasks use the system prompt that comes with the task |
| `PA_CTX_MODE` | `clear_tool` | context management: when the prompt reaches 75% of the window, tool outputs older than the 5 most recent and longer than 200 characters are replaced by a one-line placeholder |
| `PA_EVAL_WINDOW` | 65536 | evaluation context window (tokens). If the next turn does not fit, the episode stops as `over_ctx` and counts as a failure |
| `PA_EVAL_TEMPERATURE` | 0.7 | sampling temperature at evaluation (RL rollouts used 1.0) |
| `PA_THINKING` | `off` | thinking mode off on both sides (`chat_template_kwargs.enable_thinking = false`) |

Scoring rules:

* An episode scores 1 only if every check passes ("done, and nothing done wrong"); otherwise 0.
* Errors (endpoint failure, environment exception) and context overflow count as failures and stay in the
  denominator; report their counts separately.
* Before comparing two numbers, make sure both were produced with the same protocol and the same thinking switch.
  (We once lost two conclusions because the baseline ran with thinking off and the trained model with thinking on.)

What `python -m pa_envs.cli eval` changes on request: `--window` (if your server has a smaller context, e.g. 32768;
report it), `--temperature`, and `--no-template-kwargs` (drops `chat_template_kwargs` for endpoints that reject it;
then thinking is whatever your endpoint defaults to - report it).
