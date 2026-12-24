#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["mlx-lm>=0.32"]
# ///
"""Offline evaluation harness for the live-repl shader editor LLM.

Runs the same prompt as the browser page (repl/ai-prompt.json) through a local
MLX model, then grades every case in cases.json:

  extract  -> the fenced fsharp block, exactly as repl/ReplHost.fs does
  compile  -> `dotnet fable repl/Repl.fsproj -o <out>` on repl/ReplShader.fs
  build    -> node imports the compiled ReplShader.js and calls build()/host()
  check    -> case regexes on the normalized F# body (natural cases only need
              a changed, compiling, building shader)

Usage:
  uv run tools/ai-eval/eval.py --model mlx-community/Qwen3.5-0.8B-MLX-bf16 --thinking off
  uv run tools/ai-eval/eval.py --model ... --thinking on --max-tokens 3072
  uv run tools/ai-eval/eval.py --cases freq_9,tint_red --limit 3
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROMPT_FILE = ROOT / "repl" / "ai-prompt.json"
BASE_SHADER = ROOT / "repl" / "ReplShader.fs"
REPL_PROJ = ROOT / "repl" / "Repl.fsproj"
OUT_DIR = Path(__file__).resolve().parent / ".out"
CASES_FILE = Path(__file__).with_name("cases.json")
RESULTS_DIR = Path(__file__).with_name("results")


# --- prompt / reply helpers, mirrored from repl/ReplHost.fs -----------------


def load_prompt() -> dict:
    return json.loads(PROMPT_FILE.read_text())


def split_header(source: str) -> tuple[str, str]:
    lines = source.replace("\r\n", "\n").split("\n")
    i = 0
    while i < len(lines) and (lines[i].strip().startswith("//") or lines[i].strip() == ""):
        i += 1
    header = "" if i == 0 else "\n".join(lines[:i])
    body = "" if i >= len(lines) else "\n".join(lines[i:])
    return header, body


def user_prompt(template: str, body: str, request: str) -> str:
    return template.replace("{{request}}", request).replace("{{code}}", body.rstrip())


def extract_code(reply: str) -> str:
    r = reply.replace("\r\n", "\n")
    close_think = r.rfind("</think>")
    if close_think >= 0:
        r = r[close_think + 8 :]
    start = r.find("```")
    if start < 0:
        return r.strip() + "\n"
    line_end = r.find("\n", start)
    if line_end < 0:
        return r.strip() + "\n"
    close = r.find("```", line_end + 1)
    code = r[line_end + 1 :] if close < 0 else r[line_end + 1 : close]
    return code.strip() + "\n"


def with_header(header: str, code: str) -> str:
    trimmed = code.lstrip()
    if header and trimmed.startswith("module ReplShader"):
        return header.rstrip() + "\n\n" + trimmed
    return code


def normalize(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


# --- loop detection ---------------------------------------------------------


def has_loop(text: str) -> bool:
    """A 60-char window repeated 3+ times means the model is stuck in a loop."""
    tail = text[-8000:]
    if len(tail) < 200:
        return False
    for i in range(0, len(tail) - 60, 20):
        w = tail[i : i + 60]
        if len(w.strip()) < 40:
            continue
        if tail.count(w) >= 3:
            return True
    return False


# --- compile + build --------------------------------------------------------


def compile_and_build(header: str, code: str, base_source: str) -> dict:
    candidate = with_header(header, code)
    BASE_SHADER.write_text(candidate)
    try:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        for stale in OUT_DIR.glob("ReplShader.js*"):
            stale.unlink()
        p = subprocess.run(
            ["dotnet", "fable", str(REPL_PROJ), "-o", str(OUT_DIR), "--noCache"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=240,
            check=False,
        )
        if p.returncode != 0:
            return {"ok": False, "stage": "compile", "log": (p.stdout + p.stderr)[-2000:]}
    finally:
        BASE_SHADER.write_text(base_source)

    js = OUT_DIR / "ReplShader.js"
    if not js.exists():
        return {"ok": False, "stage": "compile", "log": "fable exited 0 but ReplShader.js is missing"}
    script = (
        f"import({json.dumps(js.resolve().as_uri())}).then(m => {{"
        " const w = m.build(); const h = m.host();"
        " console.log(JSON.stringify({wgsl: w, host: h}));"
        "}).catch(e => { console.error(e && e.stack || String(e)); process.exit(1); })"
    )
    r = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if r.returncode != 0:
        return {"ok": False, "stage": "build", "log": r.stderr[-2000:]}
    data = json.loads(r.stdout)
    return {"ok": True, "wgsl": data["wgsl"], "host": data["host"]}


# --- generation -------------------------------------------------------------


def run_model(model, tokenizer, prompt_text: str, max_tokens: int, temp: float):
    from mlx_lm import stream_generate
    from mlx_lm.sample_utils import make_sampler

    sampler = make_sampler(temp=temp)
    parts: list[str] = []
    tokens = 0
    finish = None
    t0 = time.time()
    loop = False
    for resp in stream_generate(model, tokenizer, prompt_text, max_tokens=max_tokens, sampler=sampler):
        if resp.text:
            parts.append(resp.text)
        tokens = resp.generation_tokens
        finish = resp.finish_reason
        text = "".join(parts)
        # Stop early once a loop is clearly under way and no code block started.
        if "```" not in text and len(text) > 400 and has_loop(text):
            loop = True
            break
    text = "".join(parts)
    if not loop and has_loop(text):
        loop = True
    return {
        "text": text,
        "tokens": tokens,
        "finish": finish,
        "seconds": round(time.time() - t0, 1),
        "loop": loop,
    }


# --- grading ----------------------------------------------------------------


def grade(case: dict, reply: str, base_body: str, header: str, base_source: str) -> dict:
    res = {"id": case["id"], "request": case["request"]}
    code = extract_code(reply)
    if "let shader" not in code:
        res["status"] = "no_code"
        return res
    res["changed"] = normalize(code) != normalize(base_body)
    if not res["changed"]:
        res["status"] = "unchanged"
        return res
    cb = compile_and_build(header, code, base_source)
    if not cb["ok"]:
        res["status"] = cb["stage"] + "_fail"
        res["log"] = cb["log"]
        return res
    res["wgsl_len"] = len(cb["wgsl"])
    res["code"] = code
    if case.get("natural"):
        res["status"] = "pass"
        return res
    n = normalize(code)
    for pat in case.get("must", []):
        if not re.search(pat, n):
            res["status"] = "check_fail"
            res["failed"] = "must: " + pat
            return res
    for pat in case.get("must_not", []):
        if re.search(pat, n):
            res["status"] = "check_fail"
            res["failed"] = "must_not: " + pat
            return res
    res["status"] = "pass"
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="mlx-community/Qwen3.5-0.8B-MLX-bf16")
    ap.add_argument("--thinking", choices=["on", "off"], default="off")
    ap.add_argument("--max-tokens", type=int, default=2500)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--cases", default="", help="comma-separated case ids (default: all)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N cases")
    ap.add_argument("--out", default="", help="results json path")
    args = ap.parse_args()

    cases = json.loads(CASES_FILE.read_text())
    if args.cases:
        wanted = {c.strip() for c in args.cases.split(",") if c.strip()}
        cases = [c for c in cases if c["id"] in wanted]
    if args.limit:
        cases = cases[: args.limit]

    prompt = load_prompt()
    base_source = BASE_SHADER.read_text()
    header, base_body = split_header(base_source)
    thinking = args.thinking == "on"

    from mlx_lm import load

    print(f"loading {args.model} ...", flush=True)
    t0 = time.time()
    model, tokenizer = load(args.model)
    print(f"loaded in {time.time() - t0:.1f}s; {len(cases)} cases, thinking={args.thinking}", flush=True)

    rows = []
    for i, case in enumerate(cases, 1):
        user = user_prompt(prompt["user"], base_body, case["request"])
        messages = [
            {"role": "system", "content": prompt["system"]},
            {"role": "user", "content": user},
        ]
        prompt_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=thinking
        )
        gen = run_model(model, tokenizer, prompt_text, args.max_tokens, args.temp)
        res = grade(case, gen["text"], base_body, header, base_source)
        res.update(
            {
                "tokens": gen["tokens"],
                "finish": gen["finish"],
                "seconds": gen["seconds"],
                "loop": gen["loop"],
                "reply": gen["text"],
            }
        )
        rows.append(res)
        extra = f" loop={gen['loop']}" if gen["loop"] else ""
        if res.get("failed"):
            extra += " " + res["failed"][:80]
        print(
            f"[{i:2d}/{len(cases)}] {res['id']:<20} {res['status']:<12} "
            f"{gen['tokens']:>4} tok {gen['seconds']:>5.1f}s{extra}",
            flush=True,
        )

    passed = sum(1 for r in rows if r["status"] == "pass")
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    print(f"\npass {passed}/{len(rows)}  " + "  ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    print(f"loops: {sum(1 for r in rows if r.get('loop'))}  tokens: {sum(r['tokens'] for r in rows)}")

    RESULTS_DIR.mkdir(exist_ok=True)
    if args.out:
        out = Path(args.out)
    else:
        slug = re.sub(r"[^A-Za-z0-9]+", "-", args.model).strip("-")
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        out = RESULTS_DIR / f"{slug}-think{args.thinking}-{stamp}.json"
    out.write_text(json.dumps({"model": args.model, "thinking": args.thinking, "rows": rows}, indent=1))
    print(f"results: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
