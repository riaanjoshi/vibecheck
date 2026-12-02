"""Steps 5-6: genre-family classifiers on the artist-holdout split.

Step 5: multinomial logistic regression = genre-classification REFERENCE only (not used for playlists).
Step 6: ONE small MLP (9 -> 128 -> 64 -> 12). Its 64-unit hidden layer = the learned song fingerprint.

Run: python -m src.genre_models            (trains both, saves metrics, figures, model, fingerprints)
"""
import json
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, top_k_accuracy_score
from torch import nn

from src import config
from src.features import load_tracks, standardize

FAMS = config.FAMILIES
MAJORITY_NOTE = "Majority baseline, explained: 0.094 (0.0945) = test accuracy of always guessing edm_dance, the most common family in the TRAINING set (the fair baseline: a model only knows the training data). 0.130 (0.1304) = share of test songs in world, the most common family in the TEST set (what you would score by peeking at the test set). The progress report's 0.127 appears to be this second kind, measured on the team's earlier genre grouping and split, so it is not directly comparable to either number here."
FAM_TO_ID = {f: i for i, f in enumerate(FAMS)}
C_GRID = [0.001, 0.01, 0.1, 1.0, 10.0]


def get_xy(df):
    X = standardize(df).astype(np.float32)
    y = df["genre_family"].map(FAM_TO_ID).values
    return X, y


def metrics(y_true, proba) -> dict:
    pred = proba.argmax(1)
    return {"accuracy": round(float(accuracy_score(y_true, pred)), 4),
            "macro_f1": round(float(f1_score(y_true, pred, average="macro")), 4),
            "top3_accuracy": round(float(top_k_accuracy_score(y_true, proba, k=3, labels=range(len(FAMS)))), 4)}


def save_confusion(y_true, pred, title, path):
    cm = confusion_matrix(y_true, pred, labels=range(len(FAMS)), normalize="true")
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(FAMS)), FAMS, rotation=60, ha="right")
    ax.set_yticks(range(len(FAMS)), FAMS)
    for i in range(len(FAMS)):
        for j in range(len(FAMS)):
            ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if cm[i, j] > 0.5 else "black")
    ax.set_xlabel("predicted family"); ax.set_ylabel("true family"); ax.set_title(title)
    fig.colorbar(im, fraction=0.046)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
    return cm


# ============================================================================ Step 5: LogReg
def train_logreg(Xtr, ytr, Xva, yva):
    scores = {}
    for C in C_GRID:
        m = LogisticRegression(C=C, class_weight="balanced", max_iter=3000, random_state=config.SEED)
        m.fit(Xtr, ytr)
        scores[C] = f1_score(yva, m.predict(Xva), average="macro")
        print(f"  C={C:<6} val macro-F1 = {scores[C]:.4f}")
    best_C = max(scores, key=scores.get)
    model = LogisticRegression(C=best_C, class_weight="balanced", max_iter=3000, random_state=config.SEED).fit(Xtr, ytr)
    return model, best_C, scores


# ============================================================================ Step 6: MLP
class GenreMLP(nn.Module):
    def __init__(self, n_in=len(config.AUDIO_FEATURES), h1=128, h2=64, n_out=len(FAMS), p_drop=0.2):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(n_in, h1), nn.ReLU(), nn.Dropout(p_drop),
                                  nn.Linear(h1, h2), nn.ReLU())
        self.head = nn.Sequential(nn.Dropout(p_drop), nn.Linear(h2, n_out))

    def forward(self, x):
        return self.head(self.body(x))

    @torch.no_grad()
    def fingerprint(self, x):
        """64-unit hidden-layer activations (eval mode, no dropout) = learned song fingerprint."""
        self.eval()
        return self.body(torch.as_tensor(x, dtype=torch.float32)).numpy()

    @torch.no_grad()
    def predict_proba(self, x):
        self.eval()
        return torch.softmax(self(torch.as_tensor(x, dtype=torch.float32)), 1).numpy()


def train_mlp(Xtr, ytr, Xva, yva, max_epochs=150, patience=10, lr=1e-3, batch=256):
    torch.manual_seed(config.SEED); np.random.seed(config.SEED)
    model = GenreMLP()
    counts = np.bincount(ytr, minlength=len(FAMS))
    weights = torch.tensor(len(ytr) / (len(FAMS) * counts), dtype=torch.float32)   # balanced class weights
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    Xt, yt = torch.tensor(Xtr), torch.tensor(ytr)
    best, best_state, best_epoch, wait, history = -1, None, 0, 0, []
    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(len(Xt))
        total = 0.0
        for i in range(0, len(Xt), batch):
            b = perm[i:i + batch]
            opt.zero_grad()
            loss = loss_fn(model(Xt[b]), yt[b])
            loss.backward(); opt.step()
            total += loss.item() * len(b)
        val_f1 = f1_score(yva, model.predict_proba(Xva).argmax(1), average="macro")
        history.append({"epoch": epoch, "train_loss": round(total / len(Xt), 4), "val_macro_f1": round(float(val_f1), 4)})
        if val_f1 > best:
            best, best_epoch, wait = val_f1, epoch, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    print(f"  early stopping: stopped after epoch {epoch}, best epoch {best_epoch} (val macro-F1 {best:.4f})")
    return model, history, best_epoch


def load_mlp() -> GenreMLP:
    model = GenreMLP()
    model.load_state_dict(torch.load(config.MLP_PATH, weights_only=True))
    model.eval()
    return model


def load_fingerprints() -> np.ndarray:
    return np.load(config.FINGERPRINT_PATH)


def main():
    df = load_tracks()
    tr, va, te = (df[df["split"] == s] for s in ("train", "val", "test"))
    Xtr, ytr = get_xy(tr); Xva, yva = get_xy(va); Xte, yte = get_xy(te)
    print(f"train {len(tr):,} / val {len(va):,} / test {len(te):,} songs (test artists unseen in training)")

    # majority baselines
    largest_train = np.bincount(ytr).argmax()
    maj_acc = float(np.mean(yte == largest_train))
    largest_test_share = float(np.bincount(yte).max() / len(yte))

    # ------------------------------------------------------------------ Step 5
    print("\n[Step 5] Logistic regression (balanced class weights, C picked on validation macro-F1)")
    lr_model, best_C, c_scores = train_logreg(Xtr, ytr, Xva, yva)
    lr_test = metrics(yte, lr_model.predict_proba(Xte))
    lr_val = metrics(yva, lr_model.predict_proba(Xva))
    cm_lr = save_confusion(yte, lr_model.predict(Xte), "Logistic regression, unseen test artists (row-normalized)",
                           config.RESULTS_DIR / "confusion_logreg.png")
    recall = {f: round(float(cm_lr[i, i]), 3) for i, f in enumerate(FAMS)}
    print(f"  best C = {best_C}")
    print(f"  TEST (unseen artists): {lr_test}")
    print(f"  majority baseline: always '{FAMS[largest_train]}' (largest train family) = {maj_acc:.4f} test accuracy;"
          f" largest test family share = {largest_test_share:.4f}")
    print(f"  per-family recall: {recall}")
    with open(config.LOGREG_PATH, "wb") as f:
        pickle.dump(lr_model, f)
    ref = {"model": "LogisticRegression (multinomial, class_weight=balanced)", "best_C": best_C,
           "val_macro_f1_by_C": {str(k): round(float(v), 4) for k, v in c_scores.items()},
           "val": lr_val, "test_unseen_artists": lr_test,
           "majority_baseline": {"always_predict": FAMS[largest_train], "test_accuracy": round(maj_acc, 4),
                                 "largest_test_family_share": round(largest_test_share, 4)},
           "per_family_recall_test": recall,
           "progress_report_reference": {"accuracy": 0.316, "macro_f1": 0.283, "top3_accuracy": 0.584, "majority": 0.127},
           "n": {"train": len(tr), "val": len(va), "test": len(te)},
           "majority_baseline_note": MAJORITY_NOTE}
    with open(config.RESULTS_DIR / "genre_reference_metrics.json", "w") as f:
        json.dump(ref, f, indent=2)

    # ------------------------------------------------------------------ Step 6
    print("\n[Step 6] Small MLP genre classifier 9 -> 128 -> 64 -> 12 (dropout 0.2, early stopping on val macro-F1)")
    mlp, history, best_epoch = train_mlp(Xtr, ytr, Xva, yva)
    mlp_test = metrics(yte, mlp.predict_proba(Xte))
    mlp_val = metrics(yva, mlp.predict_proba(Xva))
    cm_mlp = save_confusion(yte, mlp.predict_proba(Xte).argmax(1), "Small MLP, unseen test artists (row-normalized)",
                            config.RESULTS_DIR / "confusion_mlp.png")
    print(f"  TEST (unseen artists): {mlp_test}")
    torch.save(mlp.state_dict(), config.MLP_PATH)

    X_all = standardize(df).astype(np.float32)
    fp = mlp.fingerprint(X_all)
    np.save(config.FINGERPRINT_PATH, fp)
    dead = int((fp.max(0) == 0).sum())
    zero_rows = int((np.abs(fp).sum(1) == 0).sum())
    print(f"  fingerprint matrix {fp.shape} saved; dead units (always 0): {dead}/64; all-zero rows: {zero_rows}")

    comparison = {
        "test_unseen_artists": {"logistic_regression": lr_test, "small_mlp": mlp_test,
                                "majority_baseline_accuracy": round(maj_acc, 4)},
        "val": {"logistic_regression": lr_val, "small_mlp": mlp_val},
        "mlp": {"architecture": "9 -> 128 (ReLU, dropout 0.2) -> 64 (ReLU) -> dropout 0.2 -> 12",
                "optimizer": "Adam lr=1e-3 weight_decay=1e-4, batch 256, class-weighted cross-entropy",
                "early_stopping": "patience 10 on validation macro-F1", "best_epoch": best_epoch,
                "epochs_run": len(history), "fingerprint_dim": int(fp.shape[1]),
                "dead_units": dead, "zero_fingerprint_rows": zero_rows},
        "per_family_recall_test": {"logistic_regression": recall,
                                   "small_mlp": {f: round(float(cm_mlp[i, i]), 3) for i, f in enumerate(FAMS)}},
        "history": history,
        "majority_baseline_note": MAJORITY_NOTE,
    }
    with open(config.RESULTS_DIR / "genre_model_comparison.json", "w") as f:
        json.dump(comparison, f, indent=2)

    print("\n  Genre models on UNSEEN test artists:")
    print(f"  {'model':22s} {'accuracy':>9s} {'macro-F1':>9s} {'top-3':>7s}")
    print(f"  {'majority baseline':22s} {maj_acc:9.3f} {'':>9s} {'':>7s}")
    for name, m in [("logistic regression", lr_test), ("small MLP", mlp_test)]:
        print(f"  {name:22s} {m['accuracy']:9.3f} {m['macro_f1']:9.3f} {m['top3_accuracy']:7.3f}")
    print(f"  {'progress report LR':22s} {0.316:9.3f} {0.283:9.3f} {0.584:7.3f}")

    # lookup demo: 20 nearest songs to a seed in fingerprint space
    from src.baselines import CosineIndex, knn_seed, same_family_share, artist_stats
    idx = CosineIndex(fp)
    rng = np.random.default_rng(config.SEED)
    seed = int(rng.choice(np.flatnonzero((df["split"] == "test").values)))
    picks = knn_seed(idx, fp, df, seed)
    u, top = artist_stats(df, picks)
    print(f"\n  Fingerprint lookup for seed '{df.at[seed, 'track_name']}' by {df.at[seed, 'artists']} ({df.at[seed, 'genre_family']}):")
    print(f"  {len(picks)} picks, same-family share {same_family_share(df, seed, picks):.2f}, unique artists {u}")
    for i in picks[:5]:
        print(f"    - {df.at[i, 'track_name'][:45]:45s} | {df.at[i, 'artists'][:25]:25s} | {df.at[i, 'genre_family']}")


if __name__ == "__main__":
    main()
