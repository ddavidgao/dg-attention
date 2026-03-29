"""Run training with aot_eager backend instead of inductor (no Triton)."""
import os, sys
os.chdir("/home/david/projects/parameter-golf")

# Patch torch.compile to use aot_eager before training code loads
import torch
_orig_compile = torch.compile
def patched_compile(model, **kwargs):
    kwargs["backend"] = "aot_eager"
    kwargs.pop("fullgraph", None)
    kwargs.pop("dynamic", None)
    return _orig_compile(model, **kwargs)
torch.compile = patched_compile

os.environ["ITERATIONS"] = "2000"
os.environ["SEED"] = "1337"
os.environ["TRAIN_BATCH_TOKENS"] = "524288"
os.environ["TRAIN_SEQ_LEN"] = "1024"
os.environ["MAX_WALLCLOCK_SECONDS"] = "7200"

sys.argv = ["train_gpt.py"]
exec(open("train_gpt.py").read())
