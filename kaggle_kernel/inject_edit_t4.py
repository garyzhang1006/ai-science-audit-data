#!/usr/bin/env python3
"""Kaggle T4 kernel: run the injection edit jobs through open-weight models.

Input:  jobs.jsonl uploaded as a Kaggle dataset (from pipeline/inject.py --make-jobs).
Output: edits.jsonl in /kaggle/working, one {"job_id", "model", "edited"} per line.
Push with:  python3 -m kaggle kernels push  (accelerator NvidiaTeslaT4; see
kernel-metadata.json). Resumable: reruns skip job_ids already in edits.jsonl.

Models: three small instruction-tuned open weights that fit a T4 in 4-bit.
Known Kaggle traps handled per house notes: Xet disabled, device_map={"":0},
chat template applied with tokenize=False, one model verified before the loop.
"""
import json, os, gc, subprocess, sys
from pathlib import Path

os.environ["HF_HUB_DISABLE_XET"] = "1"

# Kaggle's base image ships a bitsandbytes too old for 4-bit quantization with
# current transformers (it raises "requires bitsandbytes>=0.46.1" at load time,
# which fails every model). Install before torch/transformers are imported.
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U",
                "bitsandbytes>=0.46.1"], check=False)

# Ordered so that unfinished work runs first: a resumed session skips whatever
# is already in edits.jsonl, so Qwen is a no-op, Mistral has ~26 jobs left from
# the 12-h session cut, and Phi is the full 1,500.
#
# Phi-3.5-mini-instruct replaces Llama-3.1-8B as the third model. Llama is a
# gated HF repo and this kernel has no HF token, so it never loaded; Phi is
# ungated and comes from a third provider (Microsoft), which is what the
# paper's three-model / multi-provider claim actually requires. Llama is kept
# last so that adding an HF token as a Kaggle secret later tops it up without
# redoing anything else.
MODELS = [
    "Qwen/Qwen2.5-7B-Instruct",
    "mistralai/Mistral-7B-Instruct-v0.3",
    "microsoft/Phi-3.5-mini-instruct",
    "meta-llama/Llama-3.1-8B-Instruct",      # needs HF token with Llama access
]
JOBS = Path("/kaggle/input/estimator-audit-jobs/jobs.jsonl")
OUT = Path("/kaggle/working/edits.jsonl")
MAX_NEW = 400


def load_model(name):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(name)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(name, quantization_config=bnb,
                                                 device_map={"": 0})
    return tok, model


def generate(tok, model, prompt):
    import torch
    msgs = [{"role": "user", "content": prompt}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt", truncation=True, max_length=2048).to(model.device)
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=MAX_NEW, do_sample=False,
                             pad_token_id=tok.eos_token_id)
    return tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def main():
    jobs = [json.loads(l) for l in open(JOBS)]
    done = set()
    prior = JOBS.parent / "edits.jsonl"   # partial output re-uploaded by the roundtrip driver
    if prior.exists():
        with open(OUT, "a") as fh:
            for l in open(prior):
                r = json.loads(l)
                if (r["model"], r["job_id"]) not in done:
                    fh.write(l if l.endswith("\n") else l + "\n")
                    done.add((r["model"], r["job_id"]))
    if OUT.exists():
        for l in open(OUT):
            r = json.loads(l)
            done.add((r["model"], r["job_id"]))
    print(f"jobs={len(jobs)} already-done={len(done)}", flush=True)
    for name in MODELS:
        short = name.split("/")[1].split("-")[0].lower()
        todo = [j for j in jobs if (short, j["job_id"]) not in done]
        if not todo:
            print(f"[skip] {short}", flush=True)
            continue
        try:
            tok, model = load_model(name)
        except Exception as e:
            print(f"[FAIL-LOAD] {name}: {e}", flush=True)
            continue
        probe = generate(tok, model, todo[0]["prompt"])
        assert len(probe.split()) > 20, f"{name} probe output too short: {probe[:80]}"
        print(f"[probe-ok] {short}: {probe[:60]}...", flush=True)
        with open(OUT, "a") as fh:
            for k, j in enumerate(todo):
                try:
                    edited = generate(tok, model, j["prompt"])
                    fh.write(json.dumps({"job_id": j["job_id"], "model": short,
                                         "edited": edited}) + "\n")
                except Exception as e:
                    print(f"[FAIL] {short} {j['job_id']}: {e}", flush=True)
                if k % 50 == 0:
                    fh.flush()
                    print(f"[{short}] {k}/{len(todo)}", flush=True)
        del model, tok
        gc.collect()
        import torch
        torch.cuda.empty_cache()
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
