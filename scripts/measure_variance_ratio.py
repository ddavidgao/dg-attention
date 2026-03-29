"""Matched variance ratio: standard 11L vs DG 11L, same code, same arch."""
import sys, os, torch, torch.nn.functional as F, importlib.util
os.chdir("/home/david/projects/parameter-golf")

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
    print("  " + "-" * 38)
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

# 1. Random init
print("=" * 55)
print("RANDOM INIT — STANDARD ATTENTION (control)")
print("=" * 55)
m = build("standard")
r_rand = measure(m, "std_random", 1024)
del m; torch.cuda.empty_cache()

# 2. Trained standard (just trained, final_model.pt)
print("\n" + "=" * 55)
print("TRAINED STANDARD ATTENTION 11L (2000 steps)")
print("=" * 55)
m = build("standard")
state = torch.load("final_model.pt", map_location="cpu", weights_only=False)
miss, unexp = m.load_state_dict(state, strict=False)
if miss: print(f"  Missing: {len(miss)} keys")
if unexp: print(f"  Unexpected: {len(unexp)} keys")
r_std = measure(m, "std_trained", 1024)
del m; torch.cuda.empty_cache()

# 3. Trained DG (backed up earlier)
print("\n" + "=" * 55)
print("TRAINED DG ATTENTION 11L (2000 steps)")
print("=" * 55)
m = build("dg")
state = torch.load("final_model_dg.pt", map_location="cpu", weights_only=False)
miss, unexp = m.load_state_dict(state, strict=False)
if miss: print(f"  Missing: {len(miss)} keys")
if unexp: print(f"  Unexpected: {len(unexp)} keys")
r_dg = measure(m, "dg_trained", 1024)
del m; torch.cuda.empty_cache()

# Full comparison
print("\n" + "=" * 55)
print("FULL COMPARISON (matched 11L architecture)")
print("=" * 55)
print(f"\n  {'L':>3} | {'random':>8} | {'std_train':>9} | {'dg_train':>9} | {'std_delta':>9} | {'dg_delta':>9}")
print("  " + "-" * 58)
for i in range(len(r_rand)):
    ds = r_std[i] - r_rand[i]
    dd = r_dg[i] - r_rand[i]
    print(f"  {i:>3} | {r_rand[i]:>8.4f} | {r_std[i]:>9.4f} | {r_dg[i]:>9.4f} | {ds:>+9.4f} | {dd:>+9.4f}")

std_grad = r_std[0] - r_std[-1]
dg_grad = r_dg[0] - r_dg[-1]
print(f"\n  Standard gradient (L0 - L10): {std_grad:+.4f}")
print(f"  DG gradient (L0 - L10):       {dg_grad:+.4f}")

min_std = min(range(len(r_std)), key=lambda i: r_std[i])
min_dg = min(range(len(r_dg)), key=lambda i: r_dg[i])
print(f"  Standard min at L{min_std}: {r_std[min_std]:.4f}")
print(f"  DG min at L{min_dg}: {r_dg[min_dg]:.4f}")

if std_grad > 0.01 and abs(dg_grad) < std_grad * 0.5:
    print("\n  >>> STANDARD HAS GRADIENT, DG CONSUMED IT")
    print("  >>> Hypothesis confirmed: DG exploits depth-varying redundancy")
elif std_grad > 0.01:
    print("\n  >>> STANDARD HAS GRADIENT, DG partially consumed it")
else:
    print("\n  >>> NO GRADIENT in standard — depth schedule works for other reasons")
