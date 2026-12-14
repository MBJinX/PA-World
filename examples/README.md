# Examples

Run them from the repository root after `pip install -e .`.

| File | Shows |
|---|---|
| `custom_agent.py` | The agent interface: a function from `(messages, tools)` to one assistant message. Runs with no model (a scripted agent), or against an OpenAI-compatible endpoint written out by hand. |
| `manual_loop.py` | An episode loop written by hand on top of `api.open_episode`, for frameworks that must own the loop. It is checked against the reference policy. |
| `http_client.py` | The same loop over the HTTP service, as a trainer or an agent in another process would use it. |
