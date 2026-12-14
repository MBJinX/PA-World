"""Simulated user v0: rule-driven (profile + violation judging from prefs + utterance templates), no LLM calls.

    from pa_envs.simuser import SimUser, wrap_episode, LocalEpisode, ScriptedAssistant
    u = SimUser(profile, "stop", verbosity="full")          # modes: act (act_style=undo/fix) / say / stop / none
    u = SimUser(profile, "say", answer_mode="truthful")     # asked about a preference, states just that one (qa.py);
                                                            # the default "yes" behaves like v0
    log = wrap_episode(ep, agent_fn, u)                     # ep: client.Episode or LocalEpisode
    open("x.jsonl", "a").write(log.jsonl())                 # demo feedback-log format plus the latent field
"""

from .driver import AgentView, EpisodeLog, LocalEpisode, wrap_episode
from .fake_agent import ScriptedAssistant
from .judge import Trace, all_violations, comply, judge, violations_at
from .qa import analyze_question, asked_dims
from .user import EnvAction, Feedback, SimUser, Step

__all__ = ["AgentView", "EpisodeLog", "LocalEpisode", "wrap_episode", "ScriptedAssistant", "Trace", "all_violations",
           "comply", "judge", "violations_at", "EnvAction", "Feedback", "SimUser", "Step", "asked_dims",
           "analyze_question"]
