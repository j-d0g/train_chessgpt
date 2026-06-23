"""Smoke test for train.py (B-02).

train.py has heavy import-time side effects (it runs configurator.py which
exec's CLI args, then memmaps data/<dataset>/{train,val}.bin at module scope),
so it cannot be imported into the test process. Instead we drive it as a
SUBPROCESS against a tiny synthetic dataset and assert it trains for a couple of
iterations and writes a checkpoint.

The dataset MUST live under ``data/`` because train.py hardcodes
``data_dir = os.path.join('data', dataset)``. We create a uniquely-named
throwaway dataset dir there and remove it (plus the out dir) in teardown.
"""
import os
import pickle
import shutil
import subprocess
import sys
import uuid

import numpy as np
import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_PY = os.path.join(REPO_ROOT, "train.py")

BLOCK_SIZE = 16
VOCAB_SIZE = 32


@pytest.fixture
def synthetic_dataset():
    """Write tiny train.bin/val.bin/meta.pkl under data/<unique> and clean up.

    Yields ``(dataset_name, out_dir_name)``. The data length is a multiple of
    block_size+1, matching train.py's get_batch sampling stride.
    """
    name = f"_smoketest_{uuid.uuid4().hex[:8]}"
    data_dir = os.path.join(REPO_ROOT, "data", name)
    out_dir = os.path.join(REPO_ROOT, f"out-{name}")
    os.makedirs(data_dir, exist_ok=True)

    n_blocks = 40
    length = n_blocks * (BLOCK_SIZE + 1)  # multiple of block_size + 1
    rng = np.random.default_rng(0)
    rng.integers(0, VOCAB_SIZE, size=length, dtype=np.uint8).tofile(
        os.path.join(data_dir, "train.bin")
    )
    rng.integers(0, VOCAB_SIZE, size=length, dtype=np.uint8).tofile(
        os.path.join(data_dir, "val.bin")
    )
    with open(os.path.join(data_dir, "meta.pkl"), "wb") as f:
        pickle.dump({"vocab_size": VOCAB_SIZE}, f)

    try:
        yield name, out_dir
    finally:
        shutil.rmtree(data_dir, ignore_errors=True)
        shutil.rmtree(out_dir, ignore_errors=True)


@pytest.mark.skipif(not os.path.exists(TRAIN_PY), reason="train.py not found")
def test_train_smoke_writes_checkpoint(synthetic_dataset):
    dataset_name, out_dir = synthetic_dataset

    cmd = [
        sys.executable,
        "train.py",
        f"--dataset={dataset_name}",
        f"--out_dir={os.path.basename(out_dir)}",
        "--device=cpu",
        "--compile=False",
        "--dtype=float32",
        "--max_iters=2",
        "--eval_interval=2",  # so the iter_num=2 (>0) eval triggers a save
        "--eval_iters=1",
        "--log_interval=1",
        "--always_save_checkpoint=True",
        "--batch_size=4",
        f"--block_size={BLOCK_SIZE}",
        "--n_layer=2",
        "--n_head=2",
        "--n_embd=32",
        "--gradient_accumulation_steps=1",
        "--warmup_iters=1",
        "--lr_decay_iters=2",
    ]

    proc = subprocess.run(
        cmd,
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=300,
    )

    # Exit cleanly.
    assert proc.returncode == 0, (
        f"train.py exited {proc.returncode}\n"
        f"--- stdout ---\n{proc.stdout[-3000:]}\n"
        f"--- stderr ---\n{proc.stderr[-3000:]}"
    )

    # It picked up our synthetic vocab and trained.
    assert "found vocab_size = 32" in proc.stdout
    assert "saving checkpoint" in proc.stdout

    # And actually wrote the checkpoint file.
    ckpt = os.path.join(out_dir, "ckpt.pt")
    assert os.path.exists(ckpt), f"checkpoint not written at {ckpt}"
    assert os.path.getsize(ckpt) > 0


@pytest.mark.skipif(not os.path.exists(TRAIN_PY), reason="train.py not found")
def test_train_cpu_default_dtype_does_not_crash(synthetic_dataset):
    """Characterization: training on CPU with the *default* dtype is safe.

    On a CPU-only host the module-level default dtype resolves to 'float16'
    (since CUDA is unavailable). The autocast context is a nullcontext on CPU,
    and the CUDA GradScaler auto-disables itself when CUDA is absent, so the
    default-dtype CPU path trains cleanly without a --dtype override. This test
    pins that behavior so a future regression (e.g. a torch upgrade that makes
    an enabled GradScaler hard-fail on CPU) is caught.
    """
    dataset_name, out_dir = synthetic_dataset

    cmd = [
        sys.executable,
        "train.py",
        f"--dataset={dataset_name}",
        f"--out_dir={os.path.basename(out_dir)}",
        "--device=cpu",
        "--compile=False",
        # Deliberately NO --dtype override: exercise the module default on CPU.
        "--max_iters=2",
        "--eval_interval=2",
        "--eval_iters=1",
        "--log_interval=1",
        "--always_save_checkpoint=True",
        "--batch_size=4",
        f"--block_size={BLOCK_SIZE}",
        "--n_layer=2",
        "--n_head=2",
        "--n_embd=32",
        "--gradient_accumulation_steps=1",
        "--warmup_iters=1",
        "--lr_decay_iters=2",
    ]
    proc = subprocess.run(
        cmd, cwd=REPO_ROOT, capture_output=True, text=True, timeout=300
    )
    assert proc.returncode == 0, (
        f"train.py (CPU, default dtype) exited {proc.returncode}\n"
        f"--- stdout ---\n{proc.stdout[-3000:]}\n"
        f"--- stderr ---\n{proc.stderr[-3000:]}"
    )
    assert "saving checkpoint" in proc.stdout
    assert os.path.exists(os.path.join(out_dir, "ckpt.pt"))


@pytest.mark.skipif(not os.path.exists(TRAIN_PY), reason="train.py not found")
def test_train_checkpoint_is_loadable(synthetic_dataset):
    """The written checkpoint round-trips and carries the expected config."""
    dataset_name, out_dir = synthetic_dataset

    cmd = [
        sys.executable,
        "train.py",
        f"--dataset={dataset_name}",
        f"--out_dir={os.path.basename(out_dir)}",
        "--device=cpu",
        "--compile=False",
        "--dtype=float32",
        "--max_iters=2",
        "--eval_interval=2",
        "--eval_iters=1",
        "--log_interval=1",
        "--always_save_checkpoint=True",
        "--batch_size=4",
        f"--block_size={BLOCK_SIZE}",
        "--n_layer=2",
        "--n_head=2",
        "--n_embd=32",
        "--gradient_accumulation_steps=1",
        "--warmup_iters=1",
        "--lr_decay_iters=2",
    ]
    proc = subprocess.run(
        cmd, cwd=REPO_ROOT, capture_output=True, text=True, timeout=300
    )
    assert proc.returncode == 0, proc.stderr[-2000:]

    import torch

    ckpt = torch.load(os.path.join(out_dir, "ckpt.pt"), map_location="cpu")
    assert ckpt["model_args"]["n_layer"] == 2
    assert ckpt["model_args"]["vocab_size"] == VOCAB_SIZE
    assert ckpt["model_args"]["block_size"] == BLOCK_SIZE
    assert ckpt["iter_num"] == 2
    assert "model" in ckpt and len(ckpt["model"]) > 0
