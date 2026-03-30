"""Multi-seed experiment: run standard + DG at 3 seeds for error bars.

Seeds: 1337 (already done), 42, 7
Each run: 2000 steps at 393K batch, aot_eager
Total: 4 runs × ~100 min = ~7 hours
"""
import os, sys, shutil, time, gc
os.chdir("/home/david/projects/parameter-golf")

import torch
_orig_compile = torch.compile
def patched_compile(model, **kwargs):
    kwargs["backend"] = "aot_eager"
    kwargs.pop("fullgraph", None)
    kwargs.pop("dynamic", None)
    return _orig_compile(model, **kwargs)
torch.compile = patched_compile

BASE_ENV = {
    "TRAIN_BATCH_TOKENS": "393216",
    "TRAIN_SEQ_LEN": "1024",
    "MAX_WALLCLOCK_SECONDS": "18000",
    "ITERATIONS": "2000",
}

SEEDS = [42, 7]  # 1337 already done
VARIANTS = ["standard", "dg"]


def run(name, seed, variant):
    print(f"\n{'='*60}")
    print(f"EXPERIMENT: {name} (seed={seed}, variant={variant})")
    print(f"{'='*60}\n", flush=True)

    gc.collect()
    torch.cuda.empty_cache()

    for k, v in BASE_ENV.items():
        os.environ[k] = v
    os.environ["SEED"] = str(seed)
    os.environ["ATTN_VARIANT"] = variant

    source = open("train_gpt_dg.py").read()
    globs = {"__name__": "__main__", "__file__": "train_gpt_dg.py"}
    try:
        exec(source, globs)
    except SystemExit:
        pass
    except Exception as e:
        print(f"FAILED: {e}")
        import traceback
        traceback.print_exc()
        return

    out_name = f"final_model_{name}.pt"
    if os.path.exists("final_model.pt"):
        shutil.copy("final_model.pt", out_name)
        print(f"Saved: {out_name}")


if __name__ == "__main__":
    start = time.time()

    for seed in SEEDS:
        for variant in VARIANTS:
            name = f"{variant}_seed{seed}"
            run(name, seed, variant)

    elapsed = time.time() - start
    print(f"\n{'='*60}")
    print(f"MULTI-SEED EXPERIMENTS DONE in {elapsed/3600:.1f} hours")
    print(f"{'='*60}")
