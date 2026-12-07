# Replay the Werkzeug-derived example

Run python case-replay/replay_case.py from the package root. The replay uses Python's standard library and runs the two saved test programs against each saved version in its own temporary directory.

The original is a constructed component with eight rules taken from Werkzeug and a default supplied by the study. The four resulting edits come from the two coding models under the code-only and lifecycle settings. Only the five component modules and the public and extra test programs are needed for this replay. The two test programs exercise all three caller modules. In Qwen's lifecycle result the old lookup file remains on disk, even though the shared module now defines the lookup and the callers receive the original answers. The score for the controlled study checks that source changed and that both test programs passed. The runner prints the presence of the old file separately.
