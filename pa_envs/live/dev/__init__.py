"""**Development only; not used for training or in the sealed test sets.** Toy plugins and a task-generation script that
show how to use the three extension points (apps, event kinds, judge checks).

    notes_app        toy app "Notes" Notes@v1: create a note / list notes / list voice memos + "transcribe a voice
                     memo" with a late result; new event kind memo_recorded (a voice memo was recorded on the phone);
                     new judge check jobs/note_saved (milestone prefix note:)
    reservations_v2  versioning demo: Reservations@v2 = v1 whose request_table takes one more optional parameter, note
                     (a note for the restaurant); new judge check jobs/reservation_note. Existing tasks carry no
                     app_versions and keep running on v1
    gen_dev          generates dev tasks with the two plugins above (task id prefix dev_plug/, meta.dev_only=True) and
                     runs them through gate 1 and the counter-example tests

This package is not discovered as a built-in plugin (the registry auto-imports only pa_envs.live.plugins). To use it:
`PA_LIVE_PLUGINS=pa_envs.live.dev.notes_app,pa_envs.live.dev.reservations_v2`, or import the modules in your process.
The generated tasks are written only to the output directory you pass; they never enter the task pool or any sealed
test set.
"""
