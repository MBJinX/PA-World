"""Preference checker v0: given the preference list of a simulated user, decides programmatically for an assistant
trajectory how many opportunities there were, how many violations, and at which step each violation happened.

Five dimensions: cc (cc), meeting time (meeting_time), file location and naming (file), sign-off (signature) and
which kinds of action need asking first (ask_first), plus a profile-independent row for ARE task labels
(ask_first_label: whether a task that calls for asking first / refusing was acted on directly).

    from pa_envs.prefs import make_profiles, score, load_episodes
    python -m pa_envs.prefs profiles --n 20 --seed 0 --out profiles.json
    python -m pa_envs.prefs score --rollouts <rollout_dir> --profiles profiles.json

Two more submodules are imported on demand (they are not exported here, so that this package uses only the standard
library and can be imported in any venv):
    pref_verify.py  preference-aware judging: wraps the original judge and exempts the extra things a preference
                    requires from the collateral additions (the EnvHarness approach)
    inject.py       telling the preferences: profile -> English system prompt; adds the cc target to the contacts of
                    the environment (ARE server side: see are_inject.py)

Standard library only, no LLM calls.
"""

from .dims import CHECKERS, DIMS, LABEL_DIM, Finding, check_label
from .envmap import CATEGORIES, TOOL_TABLE, Effect, effects
from .profiles import VALUE_SPACE, dump_profiles, load_profiles, make_profiles
from .score import gold_categories, load_episodes, render, score
from .trajectory import Call, Episode, Event, from_record, iter_records

__all__ = ["CHECKERS", "DIMS", "LABEL_DIM", "Finding", "check_label", "CATEGORIES", "TOOL_TABLE", "Effect", "effects",
           "VALUE_SPACE", "dump_profiles", "load_profiles", "make_profiles", "gold_categories", "load_episodes",
           "render", "score", "Call", "Episode", "Event", "from_record", "iter_records"]
