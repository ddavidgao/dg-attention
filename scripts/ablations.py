"""Overnight ablation suite on RTX 5080 with aot_eager backend.

Runs 3 experiments sequentially (~6 hours total):
1. Constant alpha=0.5 (2000 steps, ~100 min) — does uniform differential work?
2. Constant alpha=1.0 (2000 steps, ~100 min) — does pure differential everywhere work?
3. DG linear schedule (5000 steps, ~250 min) — does the advantage grow past 2000 steps?
"""
import os, sys, shutil, time
os.chdir("/home/david/projects/parameter-golf")

# Back up current checkpoint
if os.path.exists("final_model.pt") and not os.path.exists("final_model_std_matched.pt"):
    shutil.copy("final_model.pt", "final_model_std_matched.pt")

# Patch torch.compile to use aot_eager
import torch
_orig_compile = torch.compile
def patched_compile(model, **kwargs):
    kwargs["backend"] = "aot_eager"
    kwargs.pop("fullgraph", None)
    kwargs.pop("dynamic", None)
    return _orig_compile(model, **kwargs)
torch.compile = patched_compile

BASE_ENV = {
    "SEED": "1337",
    "TRAIN_BATCH_TOKENS": "393216",
    "TRAIN_SEQ_LEN": "1024",
    "MAX_WALLCLOCK_SECONDS": "18000",
    "ATTN_VARIANT": "dg",
}


def run_dg_with_alpha(name, alpha_val, iterations):
    print(f"\n{'='*60}")
    print(f"EXPERIMENT: {name} (alpha={alpha_val}, {iterations} steps)")
    print(f"{'='*60}\n")

    for k, v in BASE_ENV.items():
        os.environ[k] = v
    os.environ["ITERATIONS"] = str(iterations)

    source = open("train_gpt_dg.py").read()

    if alpha_val is not None:
        # Override depth schedule with constant alpha
        raw_mix = 1.0 - alpha_val
        source = source.replace(
            "self.raw_mix = 1.0 - (layer_idx / max(num_layers - 1, 1))",
            f"self.raw_mix = {raw_mix}  # PATCHED: constant alpha={alpha_val}"
        )
        if raw_mix < 0.01:
            source = source.replace(
                "self.pure_raw = (self.raw_mix >= 0.99)",
                "self.pure_raw = False"
            )
            source = source.replace(
                "self.pure_diff = (self.raw_mix <= 0.01)",
                "self.pure_diff = True"
            )
        elif raw_mix > 0.99:
            source = source.replace(
                "self.pure_raw = (self.raw_mix >= 0.99)",
                "self.pure_raw = True"
            )
            source = source.replace(
                "self.pure_diff = (self.raw_mix <= 0.01)",
                "self.pure_diff = False"
            )
        else:
            source = source.replace(
                "self.pure_raw = (self.raw_mix >= 0.99)",
                "self.pure_raw = False"
            )
            source = source.replace(
                "self.pure_diff = (self.raw_mix <= 0.01)",
                "self.pure_diff = False"
            )
    # else: use original linear schedule

    globs = {"__name__": "__main__", "__file__": "train_gpt_dg.py"}
    try:
        exec(source, globs)
    except SystemExit:
        pass
    except Exception as e:
        print(f"FAILED: {e}")
        import traceback
        traceback.print_exc()

    out_name = f"final_model_{name}.pt"
    if os.path.exists("final_model.pt"):
        shutil.copy("final_model.pt", out_name)
        sz = os.path.getsize(out_name) / 1e6
        print(f"Saved: {out_name} ({sz:.1f} MB)")


if __name__ == "__main__":
    start = time.time()

    # 1. Constant alpha=0.5 (2000 steps)
    run_dg_with_alpha("const_alpha05", alpha_val=0.5, iterations=2000)

    # 2. Constant alpha=1.0 (2000 steps)
    run_dg_with_alpha("const_alpha10", alpha_val=1.0, iterations=2000)

    # 3. DG linear schedule, long run (5000 steps)
    run_dg_with_alpha("dg_linear_5k", alpha_val=None, iterations=5000)

    elapsed = time.time() - start
    print(f"\n{'='*60}")
    print(f"ALL EXPERIMENTS DONE in {elapsed/3600:.1f} hours")
    print(f"Checkpoints saved: final_model_const_alpha05.pt")
    print(f"                   final_model_const_alpha10.pt")
    print(f"                   final_model_dg_linear_5k.pt")
    print(f"{'='*60}")
