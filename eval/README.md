# Evaluation

Protocol: spec §6 Step 0 and Step 19. **No results are recorded here yet** — the datasets (EgoSchema, NExT-QA),
the pinned claude-video baseline and a pinned Claude model ID are not part of this repository.

- Baseline: add `bradautomates/claude-video` as a submodule at `eval/vendor/claude-video`; record the SHA here.
- Pinned Claude model for all methods: _TBD_ (temperature 0, same prompt template).
- `methods.py` — uniform / claude_video / video-sense and ablations. `run_egoschema.py`, `run_nextqa.py` — runners
  (write `eval/results/<method>_<dataset>.csv`). `compare.py` — accuracy with bootstrap CIs and the go/no-go rule.
  `chart.py` — accuracy vs tokens. `run_fixtures.py` — fixture expectations (needs ffmpeg + models).
- Router set: `router_questions.jsonl` (seed rows only; extend to ~200).
