"""Scale experiments: test DG vs standard at multiple model sizes.

Runs after overnight ablations finish. Tests 3 scales:
1. Current: 11L x 512d (~26M params) — baseline, already have results
2. Medium:  16L x 512d (~38M params)
3. Large:   11L x 768d (~55M params, smaller batch to fit)

For each scale: train standard 2000 steps, then DG 2000 steps.
~6-8 hours total.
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
    "SEED": "1337",
    "TRAIN_SEQ_LEN": "1024",
    "MAX_WALLCLOCK_SECONDS": "18000",
}


def run_experiment(name, env_overrides, source_patch=None):
    """Run a single training experiment."""
    print(f"\n{'='*60}")
    print(f"EXPERIMENT: {name}")
    print(f"  Config: {env_overrides}")
    print(f"{'='*60}\n", flush=True)

    # Clean GPU memory
    gc.collect()
    torch.cuda.empty_cache()

    for k, v in BASE_ENV.items():
        os.environ[k] = v
    for k, v in env_overrides.items():
        os.environ[k] = str(v)

    source = open("train_gpt_dg.py").read()
    if source_patch:
        for old, new in source_patch:
            source = source.replace(old, new)

    globs = {"__name__": "__main__", "__file__": "train_gpt_dg.py"}
    try:
        exec(source, globs)
    except SystemExit:
        pass
    except Exception as e:
        print(f"FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False

    out_name = f"final_model_{name}.pt"
    if os.path.exists("final_model.pt"):
        shutil.copy("final_model.pt", out_name)
        sz = os.path.getsize(out_name) / 1e6
        print(f"Saved: {out_name} ({sz:.1f} MB)")
        return True
    return False


def run_scale(scale_name, num_layers, model_dim, batch_tokens):
    """Run standard + DG at a given scale."""
    n_heads = model_dim // 64
    n_kv = max(n_heads // 2, 1)

    common = {
        "ITERATIONS": "2000",
        "NUM_LAYERS": num_layers,
        "MODEL_DIM": model_dim,
        "NUM_HEADS": n_heads,
        "NUM_KV_HEADS": n_kv,
        "TRAIN_BATCH_TOKENS": batch_tokens,
    }

    # Standard attention
    std_env = {**common, "ATTN_VARIANT": "standard"}
    ok = run_experiment(f"std_{scale_name}", std_env)
    if not ok:
        print(f"Standard {scale_name} FAILED — skipping DG at this scale")
        return

    # DG attention
    dg_env = {**common, "ATTN_VARIANT": "dg"}
    run_experiment(f"dg_{scale_name}", dg_env)


if __name__ == "__main__":
    start = time.time()

    # First: quick VRAM test to see what fits
    print("=" * 60)
    print("VRAM PROBE: testing what fits before committing")
    print("=" * 60, flush=True)

    import importlib.util
    spec = importlib.util.spec_from_file_location("tg", "train_gpt_dg.py")
    tg = importlib.util.module_from_spec(spec)
    sys.modules["tg"] = tg
    spec.loader.exec_module(tg)
    GPT = tg.GPT

    probe_configs = [
        ("16L_512d", 16, 512, 393216),
        ("11L_768d", 11, 768, 262144),
    ]

    viable = []
    for pname, nl, dim, bt in probe_configs:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        nh = dim // 64
        nkv = max(nh // 2, 1)
        try:
            m = GPT(
                vocab_size=1024, num_layers=nl, model_dim=dim,
                num_heads=nh, num_kv_heads=nkv, mlp_mult=3.0,
                tie_embeddings=True, tied_embed_init_std=0.005,
                logit_softcap=30.0, rope_base=10000.0, qk_gain_init=1.5,
                bigram_vocab_size=2048, bigram_dim=128, attn_variant="dg",
            ).cuda()
            params = sum(p.numel() for p in m.parameters())
            bs = bt // 1024
            x = torch.randint(0, 1024, (bs, 1024), device="cuda")
            y = torch.randint(0, 1024, (bs, 1024), device="cuda")
            loss = m(x, y)
            loss.backward()
            peak = torch.cuda.max_memory_allocated() / 1024**3
            print(f"  {pname}: {params/1e6:.1f}M params, peak={peak:.1f}GB — FITS")
            viable.append((pname, nl, dim, bt))
            del m, loss, x, y
        except torch.cuda.OutOfMemoryError:
            print(f"  {pname}: OOM — trying smaller batch")
            del m
            torch.cuda.empty_cache()
            # Try with half batch
            bt2 = bt // 2
            try:
                m = GPT(
                    vocab_size=1024, num_layers=nl, model_dim=dim,
                    num_heads=nh, num_kv_heads=nkv, mlp_mult=3.0,
                    tie_embeddings=True, tied_embed_init_std=0.005,
                    logit_softcap=30.0, rope_base=10000.0, qk_gain_init=1.5,
                    bigram_vocab_size=2048, bigram_dim=128, attn_variant="dg",
                ).cuda()
                params = sum(p.numel() for p in m.parameters())
                bs2 = bt2 // 1024
                x = torch.randint(0, 1024, (bs2, 1024), device="cuda")
                y = torch.randint(0, 1024, (bs2, 1024), device="cuda")
                loss = m(x, y)
                loss.backward()
                peak = torch.cuda.max_memory_allocated() / 1024**3
                print(f"  {pname}: {params/1e6:.1f}M params, batch={bt2}, peak={peak:.1f}GB — FITS (reduced batch)")
                viable.append((pname, nl, dim, bt2))
                del m, loss, x, y
            except torch.cuda.OutOfMemoryError:
                print(f"  {pname}: still OOM at batch={bt2} — SKIP")
                del m
        except Exception as e:
            print(f"  {pname}: ERROR {e}")
        torch.cuda.empty_cache()
        gc.collect()

    # Clean up probe models
    if "tg" in sys.modules:
        del sys.modules["tg"]
    gc.collect()
    torch.cuda.empty_cache()

    print(f"\nViable configs: {[v[0] for v in viable]}")
    print(f"Running {len(viable)} scale experiments (standard + DG each)\n", flush=True)

    # Run experiments
    for pname, nl, dim, bt in viable:
        run_scale(pname, nl, dim, bt)

    elapsed = time.time() - start
    print(f"\n{'='*60}")
    print(f"ALL SCALE EXPERIMENTS DONE in {elapsed/3600:.1f} hours")
    print(f"{'='*60}")

    # Summary
    print("\nCheckpoints saved:")
    for f in sorted(os.listdir(".")):
        if f.startswith("final_model_") and f.endswith(".pt"):
            sz = os.path.getsize(f) / 1e6
            print(f"  {f} ({sz:.1f} MB)")
