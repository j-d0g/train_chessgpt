"""train.py must be importable without running training (T-01).

Historically ``train.py`` executed all of its work at module scope: it ran
``configurator.py`` (which exec's ``sys.argv``), memmapped the dataset, built
the model and entered the training loop the moment the module was imported.
That made the module impossible to ``import`` from a test process -- importing
it would crash on pytest's own argv and/or a missing dataset.

After the T-01 refactor the training side effects live behind a ``main()``
guard, so ``import train`` succeeds and exposes the pure helpers
(``get_lr``) and the default config values without training anything.

The behaviour of running the module as a script is covered separately by
``test_train_smoke.py`` (which drives ``train.py`` as a subprocess).
"""
import importlib
import sys


def test_import_train_does_not_train():
    """Importing train.py runs no training and exposes main()."""
    # A clean import (drop any cached copy first so we exercise import-time code).
    sys.modules.pop("train", None)
    train = importlib.import_module("train")

    # The module exposes a callable main() entry point.
    assert hasattr(train, "main"), "train.py should define a main() entry point"
    assert callable(train.main)

    # Default config values survive at module scope (not consumed/renamed).
    assert train.init_from == "scratch"
    assert train.batch_size == 12
    assert train.block_size == 1024
    assert train.max_iters == 600000


def test_get_lr_schedule():
    """The cosine-with-warmup LR helper is importable and pure."""
    sys.modules.pop("train", None)
    train = importlib.import_module("train")

    # get_lr reads module-level globals (warmup_iters, lr_decay_iters,
    # learning_rate, min_lr). With the shipped defaults:
    #   - at it == warmup_iters it should equal the peak learning_rate
    #   - past lr_decay_iters it should clamp to min_lr
    assert train.get_lr(train.warmup_iters) == train.learning_rate
    assert train.get_lr(train.lr_decay_iters + 1) == train.min_lr
    # Warmup is linear from 0: halfway through warmup is half the peak LR.
    halfway = train.get_lr(train.warmup_iters // 2)
    assert 0 < halfway < train.learning_rate
