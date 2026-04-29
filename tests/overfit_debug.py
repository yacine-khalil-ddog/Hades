"""
Quick CPU overfit/debug run.

Builds a tiny balanced sample from hades/chunk_10, then runs Phase-1
supervised training for a configurable number of epochs and reports
the per-epoch loss + train F1 so you can verify that the model is able
to overfit (loss -> ~0, train F1 -> ~1) before kicking off a real run.

Nothing under hades/codes/, hades/chunk_10/, hades/trained_wv/ or result/
is modified. All scratch artifacts go under tests/_tmp/.

Usage (from repo root):
    python tests/overfit_debug.py
    python tests/overfit_debug.py --train-size 32 --epochs 60 --batch-size 8
"""

import argparse
import logging
import os
import pickle
import random
import shutil
import sys
from collections import defaultdict

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODE_DIR = os.path.join(REPO_ROOT, "hades", "codes")
DATA_DIR = os.path.join(REPO_ROOT, "hades", "chunk_10")
TMP_DIR = os.path.join(REPO_ROOT, "tests", "_tmp")
TMP_DATA_DIR = os.path.join(TMP_DIR, "data")
TMP_WV_DIR = os.path.join(TMP_DIR, "trained_wv")
TMP_RESULT_DIR = os.path.join(TMP_DIR, "result")

sys.path.insert(0, CODE_DIR)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--train-size", type=int, default=32, help="Total labeled training samples (balanced).")
    p.add_argument("--test-size", type=int, default=16, help="Total test samples (balanced).")
    p.add_argument("--unlabel-size", type=int, default=16, help="Total unlabeled samples (only used to fit embedder).")
    p.add_argument("--epochs", type=int, default=50, help="Phase-1 epochs.")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--hidden-size", type=int, default=64, help="Smaller for faster CPU iters.")
    p.add_argument("--word-embedding-dim", type=int, default=32)
    p.add_argument("--data-type", default="fuse", choices=["fuse", "log", "kpi"])
    p.add_argument("--fuse-type", default="cross_attn", choices=["cross_attn", "sep_attn", "concat"])
    p.add_argument("--feature-type", default="word2vec", choices=["word2vec", "sequential", "raw"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--keep-tmp", action="store_true", help="Don't wipe tests/_tmp before running.")
    return p.parse_args()


def balanced_sample(chunks, n, rng):
    pos = [k for k, v in chunks.items() if int(v["label"]) == 1]
    neg = [k for k, v in chunks.items() if int(v["label"]) == 0]
    half = max(1, n // 2)
    take_pos = rng.sample(pos, min(half, len(pos)))
    take_neg = rng.sample(neg, min(n - len(take_pos), len(neg)))
    keys = take_pos + take_neg
    rng.shuffle(keys)
    return {k: chunks[k] for k in keys}


def build_tiny_dataset(args):
    if not args.keep_tmp and os.path.exists(TMP_DIR):
        shutil.rmtree(TMP_DIR)
    os.makedirs(TMP_DATA_DIR, exist_ok=True)
    os.makedirs(TMP_WV_DIR, exist_ok=True)
    os.makedirs(TMP_RESULT_DIR, exist_ok=True)

    rng = random.Random(args.seed)
    with open(os.path.join(DATA_DIR, "train.pkl"), "rb") as fr:
        train = pickle.load(fr)
    with open(os.path.join(DATA_DIR, "unlabel.pkl"), "rb") as fr:
        unlabel = pickle.load(fr)
    with open(os.path.join(DATA_DIR, "test.pkl"), "rb") as fr:
        test = pickle.load(fr)

    train_small = balanced_sample(train, args.train_size, rng)
    unlabel_small = balanced_sample(unlabel, args.unlabel_size, rng)
    test_small = balanced_sample(test, args.test_size, rng)

    with open(os.path.join(TMP_DATA_DIR, "train.pkl"), "wb") as fw:
        pickle.dump(train_small, fw)
    with open(os.path.join(TMP_DATA_DIR, "unlabel.pkl"), "wb") as fw:
        pickle.dump(unlabel_small, fw)
    with open(os.path.join(TMP_DATA_DIR, "test.pkl"), "wb") as fw:
        pickle.dump(test_small, fw)

    return train_small, unlabel_small, test_small


def build_params(args):
    """Mirror run.py defaults, tuned smaller for CPU debugging."""
    return {
        # training
        "supervised": False,
        "gpu": False,
        "epoches": [args.epochs, 0],
        "batch_size": args.batch_size,
        "confidence": 0.92,
        "alpha": 0.5,
        "learning_rate": args.learning_rate,
        "patience": -1,  # disable early stop
        "random_seed": args.seed,
        "optim": -1,
        "weight_decay": 0,
        # arch
        "window_size": 10,
        "hidden_size": args.hidden_size,
        "self_attention": True,
        "linear_size": 128,
        "decoder_layer_num": 2,
        "data_type": args.data_type,
        "fuse_type": args.fuse_type,
        "attention_type": "general",
        # KPI
        "kpi_architect": "by_aspect",
        "temporal_kernel_sizes": [2, 2],
        "temporal_hidden_sizes": [32, 4],
        "temporal_dropout": 0,
        "pooling": True,
        "inner_hidden_sizes": [64, 64, 64],
        "inner_kernel_sizes": [3, 3, 3],
        "inner_dropout": 0.0,
        # Log
        "feature_type": args.feature_type,
        "log_window_size": 20,
        "log_layer_num": 2,
        "log_dropout": 0.0,
        "transformer_hidden": 256,
        # Word
        "word2vec_model_type": "fasttext",
        "word_embedding_dim": args.word_embedding_dim,
        "word_window": 5,
        "word2vec_epoch": 5,
        # Raw
        "raw_model_name": "sentence-transformers/all-MiniLM-L6-v2",
        "raw_embed_batch": 32,
        "raw_cache_dir": os.path.join(TMP_WV_DIR, "raw_cache"),
        # Control
        "data": TMP_DATA_DIR,
        "pre_model": None,
        "word2vec_save_dir": TMP_WV_DIR,
        "result_dir": TMP_RESULT_DIR,
        "main_model": "hades",
        "hash_id": "overfit_debug",
    }


def setup_logging():
    for h in logging.root.handlers[:]:
        logging.root.removeHandler(h)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler()],
    )


def evaluate_loader(model, loader, device):
    model.model.eval()
    res = defaultdict(list)
    with torch.no_grad():
        for batch in loader:
            batch_dev = {
                k: ([v.to(device) for v in val] if isinstance(val, list) else val.to(device))
                for k, val in batch.items()
            }
            out = model.model.forward(batch_dev, flag=True)
            res["pred"].extend(out["y_pred"].tolist())
            res["true"].extend(batch["label"].tolist())
    if not res["true"]:
        return 0.0
    return f1_score(res["true"], res["pred"], zero_division=0)


def run(args):
    setup_logging()
    logging.info("Building tiny dataset under %s", TMP_DATA_DIR)
    build_tiny_dataset(args)

    # Imports must happen after sys.path is set and after cwd-dependent
    # paths are resolved.
    from common.data_loads import Process, load_sessions
    from common.utils import seed_everything
    from models.base import BaseModel

    params = build_params(args)
    seed_everything(params["random_seed"])
    device = torch.device("cpu")
    var_nums = [4, 3, 2, 2]

    # Make the BaseModel save dir exist (BaseModel writes into result_dir/hash_id).
    os.makedirs(os.path.join(params["result_dir"], params["hash_id"]), exist_ok=True)

    train_chunks, unlabel_chunks, test_chunks = load_sessions(data_dir=params["data"])
    processed = Process(var_nums, train_chunks, unlabel_chunks, test_chunks, **params)

    bz = params["batch_size"]
    train_loader = DataLoader(processed.dataset["train"], batch_size=bz, shuffle=True)
    test_loader = DataLoader(processed.dataset["test"], batch_size=bz, shuffle=False)

    if params["data_type"] != "kpi":
        vocab_size = processed.ext.meta_data["vocab_size"]
    else:
        vocab_size = 300

    model = BaseModel(device=device, var_nums=var_nums, vocab_size=vocab_size, **params)
    optimizer = torch.optim.Adam(model.model.parameters(), lr=params["learning_rate"])

    logging.info(
        "Starting CPU overfit run: train=%d test=%d epochs=%d bs=%d hidden=%d data_type=%s fuse=%s",
        len(processed.dataset["train"]),
        len(processed.dataset["test"]),
        args.epochs,
        bz,
        params["hidden_size"],
        params["data_type"],
        params["fuse_type"],
    )

    losses = []
    for epoch in range(1, args.epochs + 1):
        model.model.train()
        epoch_loss, n_batches = 0.0, 0
        for batch in train_loader:
            batch_dev = {
                k: ([v.to(device) for v in val] if isinstance(val, list) else val.to(device))
                for k, val in batch.items()
            }
            optimizer.zero_grad()
            out = model.model.forward(batch_dev)
            loss = out["loss"]
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1
        epoch_loss /= max(1, n_batches)
        losses.append(epoch_loss)

        train_f1 = evaluate_loader(model, train_loader, device)
        test_f1 = evaluate_loader(model, test_loader, device)
        logging.info(
            "Epoch %02d/%02d  loss=%.5f  train_f1=%.3f  test_f1=%.3f",
            epoch, args.epochs, epoch_loss, train_f1, test_f1,
        )

    first, last = losses[0], losses[-1]
    drop = (first - last) / max(first, 1e-12)
    logging.info("Loss start=%.5f  end=%.5f  drop=%.1f%%", first, last, drop * 100)
    final_train_f1 = evaluate_loader(model, train_loader, device)
    logging.info("Final train F1 (overfit target ~1.0): %.3f", final_train_f1)

    if drop < 0.5 or final_train_f1 < 0.8:
        logging.warning(
            "Model did NOT clearly overfit the tiny set. "
            "Investigate the loss/grad flow before launching a full run."
        )
        return 1
    logging.info("Overfit smoke test PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(run(parse_args()))
