### CELL 1: Setup ###

!git clone https://github.com/ddavidgao/parameter-golf.git
%cd parameter-golf
!git show c7311ad:records/track_non_record_16mb/2026-03-23_DGAttention_DavidGao/train_gpt.py > train_gpt_dg.py
!pip install sentencepiece huggingface_hub numpy -q

### END CELL 1 ###
### CELL 2: Download data and train tokenizer (takes ~5-10 min) ###

!python data/download_hf_docs_and_tokenize.py --output-root data

### END CELL 2 ###
### CELL 3: Train standard attention 2000 steps ###

!ITERATIONS=2000 ATTN_VARIANT=standard SEED=1337 TRAIN_BATCH_TOKENS=524288 TRAIN_SEQ_LEN=1024 python train_gpt_dg.py

### END CELL 3 ###
### CELL 4: Measure variance ratio on standard checkpoint ###

import sys, os, torch, torch.nn.functional as F, importlib.util

os.chdir("/content/parameter-golf")
spec = importlib.util.spec_from_file_location("tg", "train_gpt_dg.py")
tg = importlib.util.module_from_spec(spec)
sys.modules["tg"] = tg
spec.loader.exec_module(tg)
GPT = tg.GPT

device = "cuda"

def measure(model, label, vocab_size):
    model = model.to(device).eval()
    proj_name = "c_v" if hasattr(model.blocks[0].attn, "c_v") else "c_payload"
    layer_outputs = {}
    hooks = []
    for i, block in enumerate(model.blocks):
        proj = getattr(block.attn, proj_name, None)
        if proj:
            def make_hook(idx):
                def hook_fn(m, inp, out):
                    layer_outputs[idx] = out.detach()
                return hook_fn
            hooks.append(proj.register_forward_hook(make_hook(i)))
    torch.manual_seed(42)
    x = torch.randint(0, vocab_size, (8, 512), device=device)
    y = torch.randint(0, vocab_size, (8, 512), device=device)
    with torch.no_grad():
        model(x, y)
    for h in hooks:
        h.remove()
    num_layers = len(model.blocks)
    print(f"\n  [{label}] {proj_name}, {len(layer_outputs)} layers")
    print(f"  {'L':>3} | {'alpha':>5} | {'r_l':>8} | {'norm_ratio':>10}")
    print(f"  " + "-" * 38)
    r_values = []
    for idx in sorted(layer_outputs.keys()):
        p = layer_outputs[idx].float()
        prev = torch.cat([torch.zeros_like(p[:, :1]), p[:, :-1]], dim=1)
        diff = p - prev
        r = diff.var().item() / p.var().item()
        nr = diff.norm(dim=-1).mean().item() / p.norm(dim=-1).mean().item()
        alpha = idx / max(num_layers - 1, 1)
        r_values.append(r)
        print(f"  {idx:>3} | {alpha:>5.2f} | {r:>8.4f} | {nr:>10.4f}")
    print(f"  Range: [{min(r_values):.4f}, {max(r_values):.4f}]")
    return r_values

def build(variant):
    return GPT(
        vocab_size=1024, num_layers=11, model_dim=512,
        num_heads=8, num_kv_heads=4, mlp_mult=3.0,
        tie_embeddings=True, tied_embed_init_std=0.005,
        logit_softcap=30.0, rope_base=10000.0, qk_gain_init=1.5,
        bigram_vocab_size=2048, bigram_dim=128, attn_variant=variant,
    )

# Random init standard
print("=" * 50)
print("RANDOM INIT — STANDARD ATTENTION")
print("=" * 50)
m = build("standard")
r_rand = measure(m, "std_random", 1024)
del m; torch.cuda.empty_cache()

# Trained standard checkpoint
print("\n" + "=" * 50)
print("TRAINED STANDARD ATTENTION (2000 steps)")
print("=" * 50)
m = build("standard")
state = torch.load("final_model.pt", map_location="cpu", weights_only=False)
m.load_state_dict(state, strict=False)
r_trained = measure(m, "std_trained", 1024)
del m; torch.cuda.empty_cache()

# Comparison
print("\n" + "=" * 50)
print("COMPARISON")
print("=" * 50)
print(f"\n  {'L':>3} | {'random':>8} | {'trained':>8} | {'delta':>8}")
print(f"  " + "-" * 38)
for i in range(len(r_rand)):
    d = r_trained[i] - r_rand[i]
    print(f"  {i:>3} | {r_rand[i]:>8.4f} | {r_trained[i]:>8.4f} | {d:>+8.4f}")
grad = r_trained[0] - r_trained[-1]
print(f"\n  Gradient (L0 - L10): {grad:+.4f}")
if grad > 0.01:
    print("  >>> DEPTH GRADIENT EXISTS — DG hypothesis supported")
else:
    print("  >>> FLAT — no depth gradient in standard attention either")

### END CELL 4 ###
