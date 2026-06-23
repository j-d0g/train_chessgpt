"""Unit tests for model.py (pure, CPU-only, fast).

These are characterization tests asserting the current correct behavior of the
nanoGPT ``GPTConfig`` dataclass and ``GPT`` nn.Module. They run entirely on CPU
with a tiny config so the full suite stays well under a second of model time.
"""
import math

import torch

from model import GPT, GPTConfig

# A deliberately tiny config: cheap to instantiate and run on CPU.
TINY = dict(
    n_layer=2,
    n_head=2,
    n_embd=32,
    block_size=16,
    vocab_size=32,
    dropout=0.0,
    bias=True,
)


def _tiny_model():
    torch.manual_seed(1337)
    return GPT(GPTConfig(**TINY))


# --------------------------------------------------------------------------- #
# GPTConfig
# --------------------------------------------------------------------------- #
def test_gptconfig_defaults():
    cfg = GPTConfig()
    assert cfg.block_size == 1024
    assert cfg.vocab_size == 50304
    assert cfg.n_layer == 12
    assert cfg.n_head == 12
    assert cfg.n_embd == 768
    assert cfg.dropout == 0.0
    assert cfg.bias is True


def test_gptconfig_override():
    cfg = GPTConfig(**TINY)
    assert cfg.n_layer == 2
    assert cfg.n_head == 2
    assert cfg.n_embd == 32
    assert cfg.block_size == 16
    assert cfg.vocab_size == 32


# --------------------------------------------------------------------------- #
# GPT construction / params
# --------------------------------------------------------------------------- #
def test_param_count_positive():
    model = _tiny_model()
    n = model.get_num_params()
    assert n > 0
    # Sanity: also the raw parameter sum is positive.
    assert sum(p.numel() for p in model.parameters()) > 0


def test_weight_tying():
    # nanoGPT ties the token-embedding weight to the lm_head weight.
    model = _tiny_model()
    assert model.transformer.wte.weight is model.lm_head.weight


def test_get_num_params_excludes_position_embeddings_by_default():
    model = _tiny_model()
    n_default = model.get_num_params()  # non_embedding=True
    n_all = model.get_num_params(non_embedding=False)
    # The default subtracts the position-embedding params (wpe).
    assert n_all - n_default == model.transformer.wpe.weight.numel()


# --------------------------------------------------------------------------- #
# Forward pass
# --------------------------------------------------------------------------- #
def test_forward_output_shape_inference():
    model = _tiny_model()
    model.eval()
    b, t = 4, TINY["block_size"]
    idx = torch.randint(0, TINY["vocab_size"], (b, t))
    logits, loss = model(idx)
    # Inference path: lm_head only applied to the final position.
    assert logits.shape == (b, 1, TINY["vocab_size"])
    assert loss is None


def test_forward_output_shape_with_targets():
    model = _tiny_model()
    b, t = 4, TINY["block_size"]
    idx = torch.randint(0, TINY["vocab_size"], (b, t))
    targets = torch.randint(0, TINY["vocab_size"], (b, t))
    logits, loss = model(idx, targets)
    # Training path: logits computed for every position.
    assert logits.shape == (b, t, TINY["vocab_size"])
    assert loss is not None


def test_loss_is_finite():
    model = _tiny_model()
    b, t = 4, TINY["block_size"]
    idx = torch.randint(0, TINY["vocab_size"], (b, t))
    targets = torch.randint(0, TINY["vocab_size"], (b, t))
    _, loss = model(idx, targets)
    assert torch.isfinite(loss)
    # Cross-entropy over `vocab_size` classes on an untrained model should sit
    # near ln(vocab_size); just assert a sane positive magnitude.
    assert loss.item() > 0
    assert loss.item() < 10 * math.log(TINY["vocab_size"])


def test_forward_rejects_too_long_sequence():
    model = _tiny_model()
    idx = torch.randint(0, TINY["vocab_size"], (1, TINY["block_size"] + 1))
    try:
        model(idx)
    except AssertionError:
        pass
    else:
        raise AssertionError("expected AssertionError for sequence > block_size")


# --------------------------------------------------------------------------- #
# generate()
# --------------------------------------------------------------------------- #
def test_generate_length():
    model = _tiny_model()
    model.eval()
    b = 2
    prompt_len = 3
    new_tokens = 5
    idx = torch.randint(0, TINY["vocab_size"], (b, prompt_len))
    out = model.generate(idx, max_new_tokens=new_tokens)
    assert out.shape == (b, prompt_len + new_tokens)
    # Generated tokens must be valid vocab indices.
    assert int(out.min()) >= 0
    assert int(out.max()) < TINY["vocab_size"]
    # The prompt prefix is preserved.
    assert torch.equal(out[:, :prompt_len], idx)


def test_generate_respects_block_size_cropping():
    # Generate past block_size: generate() crops context to block_size, so it
    # must not raise and must still return the requested length.
    model = _tiny_model()
    model.eval()
    prompt_len = TINY["block_size"]  # already at block_size
    new_tokens = 4
    idx = torch.randint(0, TINY["vocab_size"], (1, prompt_len))
    out = model.generate(idx, max_new_tokens=new_tokens)
    assert out.shape == (1, prompt_len + new_tokens)


def test_generate_top_k():
    model = _tiny_model()
    model.eval()
    idx = torch.randint(0, TINY["vocab_size"], (1, 2))
    out = model.generate(idx, max_new_tokens=3, top_k=1, temperature=1.0)
    assert out.shape == (1, 5)


# --------------------------------------------------------------------------- #
# optimizer config (pure, no training)
# --------------------------------------------------------------------------- #
def test_configure_optimizers_cpu():
    model = _tiny_model()
    opt = model.configure_optimizers(
        weight_decay=0.1, learning_rate=1e-3, betas=(0.9, 0.95), device_type="cpu"
    )
    assert isinstance(opt, torch.optim.AdamW)
    # Two param groups: decay (>=2D) and no-decay (<2D).
    assert len(opt.param_groups) == 2
    wds = sorted(g["weight_decay"] for g in opt.param_groups)
    assert wds == [0.0, 0.1]


def test_crop_block_size():
    model = _tiny_model()
    new_bs = 8
    model.crop_block_size(new_bs)
    assert model.config.block_size == new_bs
    assert model.transformer.wpe.weight.shape[0] == new_bs
    # A forward at the new (smaller) block size should work.
    model.eval()
    idx = torch.randint(0, TINY["vocab_size"], (1, new_bs))
    logits, _ = model(idx)
    assert logits.shape == (1, 1, TINY["vocab_size"])
