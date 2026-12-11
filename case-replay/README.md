# Replay the Werkzeug-derived example

Run `python case-replay/replay_case.py` from the package root. The replay uses Python's standard library and runs the public tests and spec-guided boundary checks against the original module and each saved model edit in an isolated temporary directory.

The original module implements an eight-rule lookup plus a default fallback derived from Werkzeug. The four saved edits compare the two evaluation models under the **Ordinary** (code and task only) and **RefactorSeal** (specification-guided verification and rule-attributed feedback) settings. Both models pass the two public tests under **Ordinary** while silently dropping `parse_etags`, whereas **RefactorSeal** preserves all eight lookup branches across every caller. (In Qwen's earlier saved edit, the legacy lookup file remains on disk while callers route through the shared module; the replay prints legacy-file presence separately.)
