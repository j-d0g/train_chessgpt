"""Config <-> data-dir consistency tests.

train.py resolves the training data via ``data_dir = os.path.join('data', dataset)``.
A config whose ``dataset`` value doesn't match a real ``data/<dataset>`` directory
fails at startup (B-04: train_chess_mac.py pointed at 'lichess_hf_dataset' but the
real dir is 'hf_dataset_lichess'). These tests assert each shipped train config
names a dataset directory that actually exists.
"""
import os
import re

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_DIR = os.path.join(REPO_ROOT, "config")
DATA_DIR = os.path.join(REPO_ROOT, "data")


def _extract_dataset(path):
    """Pull the ``dataset = '...'`` literal out of a config file, if present."""
    with open(path) as f:
        src = f.read()
    m = re.search(r"""^\s*dataset\s*=\s*['"]([^'"]+)['"]""", src, re.MULTILINE)
    return m.group(1) if m else None


def _train_configs():
    return sorted(
        os.path.join(CONFIG_DIR, fn)
        for fn in os.listdir(CONFIG_DIR)
        if fn.startswith("train_") and fn.endswith(".py")
    )


def test_mac_config_dataset_resolves():
    """B-04 regression guard: the mac config's dataset dir must exist."""
    path = os.path.join(CONFIG_DIR, "train_chess_mac.py")
    dataset = _extract_dataset(path)
    assert dataset == "hf_dataset_lichess"
    assert os.path.isdir(os.path.join(DATA_DIR, dataset))


@pytest.mark.parametrize("config_path", _train_configs(), ids=os.path.basename)
def test_train_config_dataset_dir_exists(config_path):
    dataset = _extract_dataset(config_path)
    if dataset is None:
        pytest.skip(f"{os.path.basename(config_path)} sets no dataset")
    resolved = os.path.join(DATA_DIR, dataset)
    assert os.path.isdir(resolved), (
        f"{os.path.basename(config_path)} -> dataset='{dataset}' "
        f"but data/{dataset} does not exist"
    )
