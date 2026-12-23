#!/usr/bin/env python3
"""video-sense CLI: index a video once, pick the frames a question needs within a token budget, print a report."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import runtime  # noqa: E402
from blocks.types import Pick, Plan, VSExit, mmss  # noqa: E402


def log(msg: str) -> None:
    runtime.log(msg)


def _time_arg(s: str) -> float:
    from blocks.timeparse import parse_time
    try:
        return parse_time(s)
    except ValueError:
        raise argparse.ArgumentTypeError(f"bad time: {s!r}") from None


def parse_args(argv: list[str]) -> argparse.Namespace:
    from blocks.params import MAX_CANDS
    p = argparse.ArgumentParser(prog="video_sense.py", description=__doc__)
    p.add_argument("source", metavar="SOURCE", help="local video file or URL")
    p.add_argument("--question", default="")
    p.add_argument("--plan", default=None, help="plan JSON or @path")
    p.add_argument("--persona", choices=["generic", "developer", "student", "egocentric", "surveillance"], default=None)
    p.add_argument("--budget", type=int, default=None)
    p.add_argument("--detail", choices=["normal", "high"], default="normal")
    p.add_argument("--start", type=_time_arg, default=None)
    p.add_argument("--end", type=_time_arg, default=None)
    p.add_argument("--zoom", default=None, help="TIME or event:N")
    p.add_argument("--model", choices=["siglip-b16", "mobileclip2-s2"], default=None)
    p.add_argument("--transcript", choices=["auto", "off"], default=None)
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--max-candidates", type=int, default=MAX_CANDS)
    p.add_argument("--json", action="store_true")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--debug", action="store_true")
    try:
        a = p.parse_args(argv)
    except SystemExit as e:
        raise VSExit(2, "invalid arguments") if e.code not in (0, None) else e
    if a.budget is not None and not 200 <= a.budget <= 20000:
        raise VSExit(2, "--budget must be between 200 and 20000")
    if a.start is not None and a.end is not None and a.start >= a.end:
        raise VSExit(2, "--start must be before --end")
    return a


# --- stdlib-only fallback (§5.9 row 1) ------------------------------------------------------

def stdlib_select(path: Path, info: dict, budget: int) -> list[Pick]:
    """Scene-change + dense candidates, thinned evenly to fit the budget (no numpy)."""
    from blocks.budget import tier_tokens
    dur = info["duration"]
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostdin", "-loglevel", "info", "-i", str(path), "-vf",
                        "select='gt(scene,0.20)',showinfo", "-f", "null", "-"], capture_output=True, encoding="utf-8", errors="replace")
    import re
    scenes = [float(x) for x in re.findall(r"pts_time:\s*(-?[0-9.]+)", r.stderr)]
    dense = [i * 1.0 for i in range(int(dur) + 1) if i < dur]
    times = sorted(set([round(t, 2) for t in scenes if 0 <= t < dur] + dense))
    k = max(1, budget // tier_tokens("M", info["width"], info["height"]))
    if len(times) > k:
        times = [times[round(i * (len(times) - 1) / max(1, k - 1))] for i in range(k)] if k > 1 else [times[len(times) // 2]]
    return [Pick(t=t, event=0, tier="M", role="coverage", why="evenly thinned candidate", score=0.0) for t in sorted(set(times))]


def run_stdlib(args, path: Path, label: str, cfg: dict) -> int:
    from blocks import extract as ex, pack as pk, probe as pr, report as rp
    from blocks.budget import tier_tokens
    info = pr.probe(path)
    budget = args.budget or cfg["budget"]
    plan = Plan(intent="summary", budget_tokens=budget, source="fallback")
    picks, notes = pk.pack(stdlib_select(path, info, budget), plan, info["width"], info["height"])
    out = Path(args.out_dir) if args.out_dir else Path.home() / ".cache/video-sense/out/stdlib" / ex.new_run_id()
    notes += ex.extract(path, picks, out, lambda p: None, info["width"], info["height"])
    notes.insert(0, "question-aware mode off: run setup")
    if args.persona and args.persona != "generic":
        notes.insert(1, "persona ignored in question-aware-off mode")
    toks = sum(tier_tokens(p.tier, info["width"], info["height"]) for p in picks)
    rep = rp.build(label, info, False, 0.0, plan, {"level": "low", "top_z": 0.0}, picks, toks, [], notes, [], False, json_mode=args.json)
    print(json.dumps(rep, ensure_ascii=False, indent=1) if args.json else rep, end="" if not args.json else "\n")
    return 0


# --- full pipeline ------------------------------------------------------------------------------

def get_media(src, cfg, args) -> tuple[Path, str, str, dict | None]:
    """Return (media_path, key, label, url_ctx). For URLs: metadata first so a cached index skips the download."""
    from blocks import cache as cc
    if src.kind == "local":
        return src.path, cc.make_key(src.path), src.path.name, None
    meta = subprocess.run(["yt-dlp", "--no-warnings", "--no-playlist", "--dump-single-json", "--skip-download", "--", src.url],
                          capture_output=True, encoding="utf-8", errors="replace")
    if meta.returncode != 0:
        raise VSExit(3, "download failed: " + runtime.diagnostic(meta.stderr, 300))
    try:
        info = json.loads(meta.stdout)
        key = cc.url_key(str(info.get("extractor_key") or info.get("extractor") or "url"), str(info["id"]))
    except (ValueError, KeyError):
        import hashlib
        key = hashlib.sha1(src.url.strip().encode()).hexdigest()[:16]
    media_dir = cc.cache_root() / "media" / key
    existing = sorted(media_dir.glob("media.*")) if media_dir.exists() else []
    ctx = None
    if not existing:
        import download as dl
        try:
            ctx = dl.download_url(src.url, media_dir / "run", cookies_file=cfg["cookies_file"] or None,
                                  cookies_from_browser=cfg["cookies_from_browser"] or None)
            vp = Path(ctx["video_path"])
            dst = media_dir / ("media" + vp.suffix)
            os.replace(vp, dst)
            existing = [dst]
            try:
                caps = dl.fetch_captions(src.url, media_dir / "run", sub_lang=cfg["sub_lang"],
                                         cookies_file=cfg["cookies_file"] or None, cookies_from_browser=cfg["cookies_from_browser"] or None)
                ctx = {"subtitle_path": caps.get("subtitle_path")} if caps.get("subtitle_path") else {}
                if ctx.get("subtitle_path"):
                    sp = Path(ctx["subtitle_path"])
                    keep = media_dir / ("captions" + sp.suffix)
                    os.replace(sp, keep)
                    ctx["subtitle_path"] = str(keep)
            except SystemExit:
                ctx = {}
        except SystemExit as e:
            raise VSExit(3, f"download failed: {e}") from None
    else:
        cap = next(iter(media_dir.glob("captions.*")), None)
        ctx = {"subtitle_path": str(cap)} if cap else {}
    return existing[0], key, info.get("title") or src.url, ctx


def select_frames(idx, plan: Plan, args, cfg, sem_model: str, notes: list[str], zoom_target: float | None, pipe, persona):
    """Run routing → relevance → strategy → pack. Returns (picks, confidence, ctx_events)."""
    from blocks import embed_sem, personas, relevance, strategies as st, transcript_boost as tb
    from blocks.budget import tier_tokens
    from blocks.pack import pack
    w, h = idx.meta["width"], idx.meta["height"]
    mf = None
    if idx.fast is not None:
        from blocks.segment import mean_fast
        mf = mean_fast(idx.events, idx.fast)

    def run_one(sub: Plan, budget: int):
        probes = sub.probes
        emb = embed_sem.embed_texts(probes, sem_model) if pipe.match and probes and idx.sem is not None else None
        if probes and idx.sem is not None and emb is None and pipe.match:
            notes.append("no visual relevance")
        scores = tb.seg_scores(idx.transcript, args.question, probes) if idx.transcript else []
        tb.event_boost(idx.events, idx.transcript, scores) if idx.transcript else None
        rel = relevance.score(idx.events, idx.sem, idx.sem_rows, emb)
        k_hint = max(1, budget // tier_tokens("M", w, h))
        c = st.Ctx(idx.events, idx.cands, idx.sharp, idx.duration, mf, rel, sub, k_hint, idx.transcript, scores)
        if sub.intent in persona.own_intents:
            thumbs = [idx.thumb(i) for i in range(len(idx.cands))]
            picks = personas.SELECTORS[persona.name](c, thumbs, persona)
        else:
            picks = st.run_strategy(c, zoom_target)
        if pipe.resize in ("small", "full"):
            for p in picks:
                p.tier = "S" if pipe.resize == "small" else "L"
        notes.extend(n for n in c.notes if n not in notes)
        return picks, rel

    if plan.intent == "multi":
        merged: list[Pick] = []
        rel = None
        per = max(200, plan.budget_tokens // max(1, len(plan.sub_plans)))
        for sub in plan.sub_plans:
            sub.budget_tokens, sub.detail = per, plan.detail if sub.detail == "normal" else sub.detail
            picks, rel_i = run_one(sub, per)
            kept, pn = pack(picks, sub, w, h, per)
            notes.extend(pn)
            merged += kept
            rel = rel if rel is not None and rel.top_z >= rel_i.top_z else rel_i
        merged.sort(key=lambda p: (-p.score, p.t))
        final: list[Pick] = []
        for p in merged:
            if all(abs(p.t - q.t) >= 1.0 for q in final):
                final.append(p)
        return sorted(final, key=lambda p: p.t), rel
    picks, rel = run_one(plan, plan.budget_tokens)
    kept, pn = pack(picks, plan, w, h)
    notes.extend(pn)
    return kept, rel


def run_full(args, src, cfg) -> int:
    from blocks import cache as cc, embed_sem, followup, models, personas, relevance, router, report as rp, extract as ex
    from blocks.budget import pick_tokens
    sem_model = args.model or cfg["model"]
    cc.cleanup(cfg)
    persona = personas.get(router.persona_name(args))
    args.persona = persona.name
    from blocks import pipeline
    raw_pipeline, intents = router.pipeline_request(args)
    pipe = pipeline.build(persona, raw_pipeline, intents, router.NEEDS_PROBES)
    args.effective_persona, args.match = pipe.persona, pipe.match
    if persona.budget:
        cfg = {**cfg, "budget": persona.budget}
    media, key, label, url_ctx = get_media(src, cfg, args)
    from blocks.types import VSExit as _E
    from config import choose_accelerator
    from blocks import probe as _probe
    span = (_probe.probe(media)["duration"] if args.end is None else args.end) - (args.start or 0.0)
    cfg = {**cfg, "accelerator": choose_accelerator(span, persona.text_check)}
    k2 = cc.persona_key(cc.window_key(key, args.start, args.end), pipe.persona)
    idx = cc.load_or_build(media, k2, cfg, args, sem_model, str(media), url_ctx)
    notes: list[str] = list(idx.notes) + list(pipe.notes)
    if pipe.match and idx.sem is None and "no visual relevance" not in notes:
        notes.append("no visual relevance")
    if pipe.segment and idx.fast is None and "events approximated" not in notes:
        notes.append("events approximated")
    last = followup.load_last_answer(idx.dir)
    dur = idx.duration
    zoom_target = None
    if args.zoom:
        args_plan = Plan(intent="followup", source="fallback", budget_tokens=args.budget or cfg["budget"], detail="high")
        plan = args_plan
        z = args.zoom
        if z.lower().startswith("event:"):
            try:
                ev = idx.events[int(z.split(":", 1)[1])]
            except (ValueError, IndexError):
                raise VSExit(2, "--zoom event:N out of range") from None
            from blocks import strategies as st
            mini = st.Ctx(idx.events, idx.cands, idx.sharp, dur, None, relevance.Rel(), plan, 1)
            zoom_target = idx.cands[st.best_frame(mini, ev, "sharp")].t
        else:
            try:
                zoom_target = _time_arg(z)
            except argparse.ArgumentTypeError:
                raise VSExit(2, f"bad --zoom value: {z}") from None
    else:
        plan = router.route(args, dur, last is not None, cfg["budget"])
        if plan.intent == "followup":
            zoom_target = followup.target_time(last)
    if persona.budget and not args.budget:
        plan.budget_tokens = persona.budget
    if pipe.resize == "full":
        plan.detail = "high"
    if persona.detail:
        plan.detail = persona.detail
    notes += plan.notes
    picks, rel = select_frames(idx, plan, args, cfg, sem_model, notes, zoom_target, pipe, persona)
    w, h = idx.meta["width"], idx.meta["height"]
    if pipe.persona.text_check:
        from blocks import textfit
        picks, text_notes = textfit.fit(media, picks, plan.budget_tokens, w, h)
        notes += text_notes
    out_dir = Path(args.out_dir) if args.out_dir else cc.cache_root() / "out" / k2 / ex.new_run_id()
    notes += ex.extract(media, picks, out_dir, lambda p: idx.thumb(min(range(len(idx.cands)), key=lambda i: abs(idx.cands[i].t - p.t))), w, h)
    toks = sum(pick_tokens(p, w, h) for p in picks)
    followup.save_last_answer(idx.dir, plan, picks)
    privacy = False
    flag = cc.cache_root() / ".privacy_shown"
    if src.kind == "local" and not flag.exists():
        privacy = True
        try:
            flag.parent.mkdir(parents=True, exist_ok=True)
            flag.write_text("1")
        except OSError:
            pass
    tr_lines = []
    if idx.transcript:
        from blocks import transcript_boost as tb
        sc = tb.seg_scores(idx.transcript, args.question, plan.probes)
        n_lines = persona.transcript_lines
        from blocks.subs import unroll
        spoken = unroll(idx.transcript)
        if persona.name == "developer" or (persona.name == "student" and plan.intent in persona.own_intents):
            tr_lines = spoken[:n_lines]                  # steps and notes need what was said, not only matches
        elif plan.intent in ("summary", "speech", "steps") or not any(sc):
            tr_lines = spoken[:n_lines] if plan.intent in ("summary", "speech") else []
        else:
            tr_lines = [s for s, v in zip(idx.transcript, sc) if v > 0][:n_lines]
    conf = {"level": rel.confidence if rel else "low", "top_z": rel.top_z if rel else 0.0}
    if conf["level"] == "low" and plan.intent in persona.own_intents:
        conf["level"] = "n/a (selected by screen changes)"
    if not pipe.match and plan.intent not in persona.own_intents:
        conf["level"] = "n/a (no query matching)"
    if conf["level"] == "low" and plan.intent in router.NEEDS_PROBES and "low confidence" not in " ".join(notes):
        notes.append("low confidence — no strong visual match; consider --zoom or different probes")
    notes = list(dict.fromkeys(notes))
    rep = rp.build(label, {"duration": dur, "width": w, "height": h}, idx.cached, idx.build_s, plan, conf, picks, toks,
                   idx.events, notes, tr_lines, pipe.match and idx.sem is not None, privacy, json_mode=args.json, persona=persona,
                   pipeline=pipe.describe())
    if args.debug:
        (out_dir / "debug.json").write_text(json.dumps({"plan": rp.plan_dict(plan), "events": [e.__dict__ for e in idx.events],
                                                        "notes": notes}, default=str, indent=1), encoding="utf-8")
    sys.stdout.write((json.dumps(rep, ensure_ascii=False, indent=1) + "\n") if args.json else rep)
    return 0


def main(argv: list[str] | None = None) -> int:
    runtime.configure_stdio()
    try:
        args = parse_args(sys.argv[1:] if argv is None else argv)
        from blocks.source import resolve
        src = resolve(args.source)
        from config import ConfigError, get_config
        try:
            cfg = get_config()
        except ConfigError as e:
            raise VSExit(2, str(e)) from None
        import shutil
        if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
            raise VSExit(5, "ffmpeg/ffprobe not found; run: python3 setup.py --install")
        ready = runtime.ensure(reexec=os.environ.get("VIDEO_SENSE_NO_REEXEC") != "1")
        have_np = False
        try:
            import numpy  # noqa: F401
            import PIL  # noqa: F401
            have_np = True
        except ImportError:
            pass
        if os.environ.get("VIDEO_SENSE_FORCE_STDLIB") == "1" or not (ready or have_np):
            if src.kind != "local":
                raise VSExit(5, "setup incomplete: run python3 setup.py --install")
            return run_stdlib(args, src.path, src.path.name, cfg)
        return run_full(args, src, cfg)
    except VSExit as e:
        log(e.msg)
        return e.code
    except SystemExit as e:
        if e.code in (0, None):
            return 0
        log(str(e.code))
        return 2 if isinstance(e.code, int) else 3


if __name__ == "__main__":
    sys.exit(main())
