"""Measure variance ratio on the TRAINED STANDARD attention checkpoint."""
import sys, os, torch, torch.nn.functional as F
os.chdir("/home/david/projects/parameter-golf")
sys.path.insert(0, ".")
from train_gpt import GPT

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

# Detect model config from state dict
state = torch.load("final_model.pt", map_location="cpu", weights_only=False)
num_layers = max(int(k.split(".")[1]) for k in state if k.startswith("blocks.")) + 1
vocab_size, model_dim = state["tok_emb.weight"].shape
for k, v in state.items():
    if "c_v.weight" in k:
        v_dim = v.shape[0]
        break
for k, v in state.items():
    if "c_q.weight" in k:
        q_dim = v.shape[0]
        break
for k, v in state.items():
    if "c_k.weight" in k:
        k_dim = v.shape[0]
        break
for k, v in state.items():
    if ".mlp.fc.weight" in k:
        mlp_hidden = v.shape[0]
        mlp_mult = int(mlp_hidden / model_dim)
        break
for hd in [64, 128, 32]:
    if q_dim % hd == 0:
        num_heads = q_dim // hd
        num_kv_heads = k_dim // hd
        break

print(f"Model: {num_layers}L, dim={model_dim}, heads={num_heads}, kv_heads={num_kv_heads}")

# Random init
print("\n" + "=" * 50)
print("RANDOM INIT — STANDARD ATTENTION")
print("=" * 50)
from train_gpt import Hyperparameters as HP
m = GPT(
    vocab_size=vocab_size, num_layers=num_layers, model_dim=model_dim,
    num_heads=num_heads, num_kv_heads=num_kv_heads, mlp_mult=mlp_mult,
    tie_embeddings=True, tied_embed_init_std=0.005,
    logit_softcap=30.0, rope_base=10000.0, qk_gain_init=1.5,
)
r_rand = measure(m, "std_random", vocab_size)
del m; torch.cuda.empty_cache()

# Trained standard
print("\n" + "=" * 50)
print("TRAINED STANDARD ATTENTION (2000 steps)")
print("=" * 50)
m = GPT(
    vocab_size=vocab_size, num_layers=num_layers, model_dim=model_dim,
    num_heads=num_heads, num_kv_heads=num_kv_heads, mlp_mult=mlp_mult,
    tie_embeddings=True, tied_embed_init_std=0.005,
    logit_softcap=30.0, rope_base=10000.0, qk_gain_init=1.5,
)
missing, unexpected = m.load_state_dict(state, strict=False)
if missing:
    print(f"  Missing: {len(missing)} keys")
if unexpected:
    print(f"  Unexpected: {len(unexpected)} keys")
r_trained = measure(m, "std_trained", vocab_size)
del m; torch.cuda.empty_cache()

# Comparison
print("\n" + "=" * 50)
print("COMPARISON: STANDARD ATTENTION")
print("=" * 50)
print(f"\n  {'L':>3} | {'random':>8} | {'trained':>8} | {'delta':>8}")
print("  " + "-" * 38)
for i in range(len(r_rand)):
    d = r_trained[i] - r_rand[i]
    print(f"  {i:>3} | {r_rand[i]:>8.4f} | {r_trained[i]:>8.4f} | {d:>+8.4f}")

grad = r_trained[0] - r_trained[-1]
print(f"\n  Gradient (L0 - L{num_layers-1}): {grad:+.4f}")
mid = len(r_trained) // 2
first_half = r_trained[0] - r_trained[mid]
second_half = r_trained[mid] - r_trained[-1]
print(f"  First half drop: {first_half:+.4f}")
print(f"  Second half drop: {second_half:+.4f}")
min_idx = r_trained.index(min(r_trained))
print(f"  Minimum r_l at layer {min_idx}: {r_trained[min_idx]:.4f}")

if grad > 0.01:
    print("\n  >>> DEPTH GRADIENT EXISTS in standard attention")
    if second_half > 2 * first_half and first_half > 0:
        print("  >>> Concentrated in deep layers")
    elif first_half > 2 * second_half and second_half > 0:
        print("  >>> Concentrated in shallow layers")
else:
    print("\n  >>> FLAT — no depth gradient in standard attention")
