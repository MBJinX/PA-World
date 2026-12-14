""""A stretch of days": event-driven personal-assistant environments.

A classic episode is "the user says one thing, the assistant makes a series of calls, done": the world is frozen
within the episode, only the user can wake the assistant, the assistant has no channel to contact the user on its
own, and every tool returns immediately. This package wraps a session around an `are_evolve` environment instance
(the adapter, the existing tasks and the existing code paths are untouched) and turns an episode into a continuous
stretch of days in the life of one person:

    runtime.LiveSession   simulated clock (every tool call costs a little simulated time), event table (pure data;
                          an event fires at a given time or "after the k-th call to a kind of tool"), three kinds of
                          wake-up (user message / event notification / interruption), the `wait` action, a log of
                          unprompted messages, tools with late results (reservations, jobs for a scripted helper),
                          snapshot / restore / fork (including clock and event table)
    judge.judge           final-state comparison (goal reached + no_collateral, reusing are_pa.verifier) + checkpoints
                          at given times + checks on messages to the user (told in time what must be told, kept quiet
                          when it must not disturb, key facts correct) + checks on job states; rules only, no LLM
    tasks                 task generator: hand-written thread templates + a world built by code, difficulty knobs,
                          dynamic and static-control versions generated in pairs
    reference             reference-policy replay, no-op, counter-example construction (self-check)
    registry              three registration points (apps / event kinds / checks) and app versions; built-in plugins
                          live in plugins/, development toys in dev/ (for development only; not used for training or
                          in the sealed test sets). See PLUGINS.md in this directory for how to add one

Use it only inside the ARE virtual environment (it depends on adapters.are / evolve.are_evolve_env).
"""

from .runtime import LiveSession, LIVE_TOOL_FAMILIES  # noqa: F401
from .judge import judge  # noqa: F401
