# Release checklist (v0.1.0)

- [ ] `python tools/sync_version.py 0.1.0`; CHANGELOG updated
- [ ] GitHub release `models-v1` assets match `models.json` checksums (CI `verify-models`)
- [ ] README top section complete (pitch, 15 s demo GIF, accuracy-vs-tokens chart, install, examples, privacy, licenses)
- [ ] Tag `v0.1.0`; release notes include the benchmark table
- [ ] Clean-machine test (fresh macOS user + Ubuntu VM): `/plugin marketplace add causalmachines/video-sense`, `/plugin install video-sense@video-sense`, `/video-sense F3.mp4 why did the payment fail?`; setup ≤ 3 min
- [ ] Codex install via `.codex-plugin`; `npx skills` install copies only `skills/video-sense/`
