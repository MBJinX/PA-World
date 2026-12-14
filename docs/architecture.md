# PA-World architecture and task sources

A PA-World episode has its own clock, scheduled events and application state. A trainer can run several episodes at once and advance each one independently. Model calls happen on the agent side. The simulator runs the apps, delivers scripted events and evaluates the result in code.

[Open the full diagram](assets/environment-and-tasks.svg)

![The HTTP session interface, environment workers and sources of training tasks in both stages](assets/environment-and-tasks.svg)

## Follow one interruption

At 10:36, Jun postpones a meetup. The assistant has already sent four invitations, created a calendar entry and notified Liam. The postponement arrives in the same simulated minute as the last text. Their order in the event stream matters.

1. The driver sends the assistant's tool calls to its session. Each call reads or updates that episode's state.
2. After processing the assistant's reply, the driver polls for events. While the assistant is idle, the clock can advance to the next wake-up. Here, the next observation changes the task.
3. The agent removes the event, emails each of the four speakers and updates Liam. The original messages stay in the sent folder. Unrelated requests for restaurant and shift coverage remain active.
4. At the end of the episode, the rule-based verifier checks the resulting state and the timing and content of actions. A partial fix can fail even if the final answer sounds correct.

See the [recorded day](https://mbjinx.github.io/PA-World/showcase/?episode=live_interrupt_d4_9000_pub) and the [interaction protocol](protocol_v3.md).

## Worker boundary

Each environment can run in its own process with its own Python dependencies. A JSON client routes requests to the appropriate worker. An adapter implements the session interface so a new app can share the training loop. The five base apps from [Meta ARE](https://github.com/facebookresearch/meta-agents-research-environments) cover email, calendar, messaging, contacts and files. Plugins can schedule delayed responses such as a restaurant counteroffer.

| Operation | Purpose |
| --- | --- |
| `POST /sessions` | Start an episode from a task and return its initial observation. |
| `POST /sessions/<sid>/call` | Apply a tool call and return a result or an error. |
| `POST /sessions/<sid>/live/poll` | Advance the simulated conversation and collect new events. |
| `POST /sessions/<sid>/verify` | End the run and evaluate the recorded behavior. |
| `snapshot`, `restore`, `fork` | Save a point or continue from it where the adapter supports branching. |

The [session contract](../SPEC.md) describes endpoint fields, optional capabilities, time limits and plugin requirements.

## Where the tasks came from

**Stage 1.** Seven of nine event-driven families supplied training examples. Bills and refunds and focus time were held out as entire families. The training mix also included single-turn tool use and external multi-step tasks from LegoEnv, Automation-Pro and the official AppWorld training split. Every 20 steps, a rule-based process adjusted difficulty.

**Stage 2.** External training tasks were removed. The initial pool combined 120 multi-day tasks and 490 tasks on model-authored mini-apps. Fixed Pool drew all 80 tasks per round from this pool. Mixed-Evolving drew 64 from the pool and 16 new tasks informed by training failures. A candidate with both successes and failures across four trials received priority. The four internal evaluation suites and AppWorld were kept separate from task generation.

The authoring model works between training rounds. It can write new apps and prompts, but each candidate must still clear the checks in the [authoring guide](authoring.md). These include running the reference solution, testing a no-op, preserving required checks, and verifying that omitted actions, wrong parameters and invalid final states fail while valid shorter solutions pass.

See [training instructions](../training/README.md) and [results and evaluation settings](results.md) for the full comparison.
