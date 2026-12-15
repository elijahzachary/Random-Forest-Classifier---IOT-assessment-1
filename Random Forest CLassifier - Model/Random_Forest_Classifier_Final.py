import base64
import getpass
import io
import json
import os
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from cryptography.fernet import Fernet, InvalidToken
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, log_loss,
                             precision_recall_fscore_support)


# Configuration
try:
    BASE_DIR = Path(__file__).resolve().parent
except NameError:
    BASE_DIR = Path(os.getcwd())

GEOLIFE_CSV = BASE_DIR / "geolife_public_dataset_final.csv"
GROUP_CSV = BASE_DIR / "Group_Dataset.csv"
OUT_DIR = BASE_DIR / "outputs"
OUT_DIR.mkdir(exist_ok=True)

ENCRYPT_REPORT = False
ENCRYPT_PREDICTIONS = False
REENCRYPT = False

FEATURES = [
    "mean_speed_mps", "max_speed_mps", "min_speed_mps", "std_speed_mps",
    "mean_acceleration_mps2", "max_acceleration_mps2", "min_acceleration_mps2",
    "std_acceleration_mps2", "total_distance_m", "mean_bearing_degrees",
    "mean_turning_magnitude_degrees", "max_turning_magnitude_degrees",
]
TARGET = "activity"
GROUP_COL = "activity_interval_id"
CLASSES = ["walking", "running", "cycling"]
SEED = 42


# Password-based encryption
MAGIC = b"HARENC1\n"
SALT_LEN = 16


class DecryptionError(Exception):
    pass


def die(msg: str):
    print(f"\n[ERROR] {msg}", file=sys.stderr)
    raise SystemExit(1)


def ask_password(prompt: str) -> str:
    try:
        return getpass.getpass(prompt)
    except Exception:
        print("[warning] This console cannot hide typing - the password will be visible.")
        return input(prompt)


def derive_key(password: str, salt: bytes) -> bytes:
    kdf = Scrypt(salt=salt, length=32, n=2 ** 15, r=8, p=1)
    return base64.urlsafe_b64encode(kdf.derive(password.encode("utf-8")))


def encrypt_bytes(data: bytes, password: str) -> bytes:
    salt = os.urandom(SALT_LEN)
    return MAGIC + salt + Fernet(derive_key(password, salt)).encrypt(data)


def decrypt_bytes(blob: bytes, password: str) -> bytes:
    if len(blob) < len(MAGIC) + SALT_LEN + 1 or not blob.startswith(MAGIC):
        raise DecryptionError("File is damaged or is not an encrypted file created by this script.")
    salt = blob[len(MAGIC):len(MAGIC) + SALT_LEN]
    token = blob[len(MAGIC) + SALT_LEN:]
    try:
        return Fernet(derive_key(password, salt)).decrypt(token)
    except InvalidToken:


        raise DecryptionError("Wrong password, or the file has been damaged or tampered with.")


def write_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def enc_path_for(csv_path: Path) -> Path:
    return csv_path.with_suffix(csv_path.suffix + ".enc")


def read_encrypted_csv(enc_path: Path, password: str) -> pd.DataFrame:
    try:
        plain = decrypt_bytes(enc_path.read_bytes(), password)
    except DecryptionError as e:
        die(f"Cannot open '{enc_path.name}': {e}")
    try:
        return pd.read_csv(io.BytesIO(plain))
    except Exception as e:
        die(f"'{enc_path.name}' decrypted but is not a readable CSV ({e}).")


def get_password_and_prepare(csv_paths) -> str:
    for c in csv_paths:
        if not c.exists() and not enc_path_for(c).exists():
            die(f"Dataset not found: {c}")

    existing = [enc_path_for(c) for c in csv_paths if enc_path_for(c).exists()]

    if existing and not REENCRYPT:
        password = ask_password("Enter dataset password: ")
        if not password:
            die("Password cannot be empty.")

        try:
            decrypt_bytes(existing[0].read_bytes(), password)
        except DecryptionError as e:
            die(f"Cannot open '{existing[0].name}': {e}")
    else:
        password = ask_password("Create a password for the encrypted copies: ")
        if len(password) < 8:
            die("Use a password of at least 8 characters.")
        if ask_password("Confirm password: ") != password:
            die("Passwords do not match. Nothing was encrypted.")

    for c in csv_paths:
        e = enc_path_for(c)
        if REENCRYPT or not e.exists():
            if not c.exists():
                die(f"Cannot create '{e.name}': original CSV '{c.name}' is missing.")
            write_atomic(e, encrypt_bytes(c.read_bytes(), password))
            print(f"[crypto] Created encrypted copy {e.name} (original CSV left unchanged)")
    return password


def save_encrypted_df(df: pd.DataFrame, path: Path, password: str) -> None:
    write_atomic(path, encrypt_bytes(df.to_csv(index=False).encode(), password))
    print(f"[crypto] Saved encrypted file: {path.name}")


def save_encrypted_model(model, path: Path, password: str) -> None:
    buf = io.BytesIO()
    joblib.dump(model, buf)
    write_atomic(path, encrypt_bytes(buf.getvalue(), password))
    print(f"[crypto] Saved encrypted model: {path.name}")


# Load and clean data
PASSWORD = get_password_and_prepare([GEOLIFE_CSV, GROUP_CSV])
geo = read_encrypted_csv(enc_path_for(GEOLIFE_CSV), PASSWORD)
group = read_encrypted_csv(enc_path_for(GROUP_CSV), PASSWORD)


def clean(df: pd.DataFrame, name: str) -> pd.DataFrame:
    n0 = len(df)
    df = df.copy()
    df[TARGET] = df[TARGET].str.strip().str.lower()
    df = df[df[TARGET].isin(CLASSES)]
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=FEATURES + [TARGET])
    print(f"[clean] {name}: {n0} -> {len(df)} rows")
    return df.reset_index(drop=True)


geo = clean(geo, "GeoLife")
group = clean(group, "Group")

print("\nGeoLife class counts:\n", geo[TARGET].value_counts())
print("\nGroup class counts:\n", group[TARGET].value_counts())


# Train / validation / test split
rng = np.random.default_rng(SEED)
split_of_group = {}
for act, sub in geo.groupby(TARGET):
    ids = sub[GROUP_COL].unique()
    rng.shuffle(ids)
    n = len(ids)
    n_test = max(1, round(0.15 * n))
    n_val = max(1, round(0.15 * n))
    for i in ids[:n_test]:
        split_of_group[(act, i)] = "test"
    for i in ids[n_test:n_test + n_val]:
        split_of_group[(act, i)] = "val"
    for i in ids[n_test + n_val:]:
        split_of_group[(act, i)] = "train"

geo["split"] = [split_of_group[(a, i)] for a, i in zip(geo[TARGET], geo[GROUP_COL])]
train, val, test = (geo[geo.split == s] for s in ("train", "val", "test"))

print("\nSplit sizes (rows):", len(train), len(val), len(test))
print(pd.crosstab(geo["split"], geo[TARGET]))

X_train, y_train = train[FEATURES], train[TARGET]
X_val, y_val = val[FEATURES], val[TARGET]
X_test, y_test = test[FEATURES], test[TARGET]


# Chart style and functions
ALL_CLASSES = ["cycling", "running", "walking"]
COLORS = {"cycling": "#2563EB", "running": "#F59E0B", "walking": "#16A34A"}
INK, MUTED, GRID, PANEL = "#0F172A", "#334155", "#E2E8F0", "#F8FAFC"

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 160, "font.size": 11,
    "axes.facecolor": PANEL, "axes.edgecolor": "#CBD5E1",
    "axes.labelcolor": MUTED, "xtick.color": "#475569", "ytick.color": "#475569",
    "axes.titleweight": "bold", "axes.titlesize": 15, "axes.titlecolor": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True,
    "legend.frameon": False,
})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT_DIR / name, bbox_inches="tight", facecolor="white")
    plt.show()


def plot_loss(tree_counts, train_loss, val_loss):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(tree_counts, train_loss, "-o", color="#2563EB", lw=3, ms=5, label="Training loss")
    ax.plot(tree_counts, val_loss, "-o", color="#F97316", lw=3, ms=5, label="Validation loss")
    ax.set_xlabel("Number of trees")
    ax.set_ylabel("Loss")
    ax.set_title("Training and validation loss")
    ax.legend(loc="center right", ncol=1)
    ax.grid(axis="x", visible=False)
    save(fig, "training_validation_loss.png")


def plot_confusion(y_true, y_pred, title, fname):
    cm = confusion_matrix(y_true, y_pred, labels=ALL_CLASSES)
    pct = cm / cm.sum(axis=1, keepdims=True).clip(min=1) * 100
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(cm, cmap="Blues", vmin=0)
    ax.grid(False)
    ax.set_xticks(range(3)); ax.set_xticklabels(ALL_CLASSES)
    ax.set_yticks(range(3)); ax.set_yticklabels(ALL_CLASSES)
    for i in range(3):
        for j in range(3):
            dark = cm[i, j] > 0.55 * cm.max()
            ax.text(j, i, f"{cm[i, j]}\n{pct[i, j]:.0f}%", ha="center", va="center",
                    fontweight="bold", fontsize=13, color="white" if dark else INK)
    ax.set_xlabel("Predicted activity")
    ax.set_ylabel("True activity")
    ax.set_title(f"{title}: confusion matrix (counts)")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("Number of rows"); cb.outline.set_edgecolor("#CBD5E1")
    save(fig, fname)


def plot_class_metrics(y_true, y_pred, title, fname):
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=ALL_CLASSES, zero_division=0)
    fig, ax = plt.subplots(figsize=(8, 5))
    x, w = np.arange(3), 0.25
    for k, (vals, lab, col) in enumerate([(p, "precision", "#2563EB"),
                                          (r, "recall", "#0F9D8A"),
                                          (f, "f1-score", "#F59E0B")]):
        ax.bar(x + (k - 1) * w, vals, w, label=lab, color=col)
    ax.set_xticks(x); ax.set_xticklabels(ALL_CLASSES)
    ax.set_ylim(0, 1.05); ax.set_ylabel("Score")
    ax.set_title(f"{title}: per-activity scores")
    ax.legend(loc="lower right")
    ax.grid(axis="x", visible=False)
    save(fig, fname)


def plot_counts(y_true, y_pred, title, fname):
    actual = pd.Series(y_true).value_counts().reindex(ALL_CLASSES, fill_value=0)
    pred = pd.Series(y_pred).value_counts().reindex(ALL_CLASSES, fill_value=0)
    fig, ax = plt.subplots(figsize=(8, 5))
    x, w = np.arange(3), 0.38
    for i, c in enumerate(ALL_CLASSES):
        ax.bar(x[i] - w / 2, actual[c], w, color=COLORS[c])
        ax.bar(x[i] + w / 2, pred[c], w, color=COLORS[c], alpha=0.5, hatch="//", edgecolor="#475569")
        ax.text(x[i] - w / 2, actual[c] + 0.2, str(actual[c]), ha="center", fontsize=10, color=MUTED)
        ax.text(x[i] + w / 2, pred[c] + 0.2, str(pred[c]), ha="center", fontsize=10, color=MUTED)
    ax.set_xticks(x); ax.set_xticklabels(ALL_CLASSES)
    ax.set_ylabel("Number of test rows" if "Group" in title else "Number of windows")
    ax.set_title("Actual vs predicted activity counts")
    ax.legend(handles=[Patch(facecolor="#2563EB", label="Actual"),
                       Patch(facecolor="#2563EB", alpha=0.5, hatch="//", edgecolor="#475569", label="Predicted")],
              loc="upper left", ncol=2)
    ax.grid(axis="x", visible=False)
    save(fig, fname)


def plot_confidence(proba, pred_labels):
    conf = proba.max(axis=1)
    x = np.arange(1, len(conf) + 1)
    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.bar(x, conf, color=[COLORS[l] for l in pred_labels], width=0.8)
    ax.axhline(1 / len(ALL_CLASSES), color="#64748B", ls="--", lw=1.8)
    ax.set_xticks(x); ax.set_xticklabels(x, rotation=90)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Test row (in prediction CSV order)")
    ax.set_ylabel("Top predicted probability")
    ax.set_title("Prediction confidence by test row")
    handles = [Patch(color=COLORS[c], label=c) for c in ALL_CLASSES]
    handles.append(Line2D([0], [0], color="#64748B", ls="--", lw=1.8, label="Uniform-guess baseline"))
    ax.legend(handles=handles, title="Predicted activity", loc="upper left", bbox_to_anchor=(1.01, 1.0))
    ax.grid(axis="x", visible=False)
    save(fig, "prediction_confidence.png")


def plot_actual_vs_pred_strip(y_true, y_pred):
    code = {c: i for i, c in enumerate(ALL_CLASSES)}
    grid = np.array([[code[v] for v in y_true], [code[v] for v in y_pred]])
    cmap = ListedColormap([COLORS[c] for c in ALL_CLASSES])
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.pcolormesh(grid, cmap=cmap, vmin=-0.5, vmax=2.5, edgecolors="#E2E8F0", linewidth=1.5)
    n = grid.shape[1]
    ax.set_xticks(np.arange(n) + 0.5); ax.set_xticklabels(np.arange(1, n + 1), rotation=90)
    ax.set_yticks([0.5, 1.5]); ax.set_yticklabels(["Actual", "Predicted"])
    ax.grid(False)
    ax.set_xlim(0, n)
    ax.set_xlabel("Test row (in prediction CSV order)")
    ax.set_title("Actual vs predicted activity")
    ax.legend(handles=[Patch(color=COLORS[c], label=c) for c in ALL_CLASSES], title="Activity",
              loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=True)
    save(fig, "actual_vs_predicted.png")


report_texts = []


def report(y_true, y_pred, title):
    acc = accuracy_score(y_true, y_pred)
    summary = pd.DataFrame(
        {avg: precision_recall_fscore_support(y_true, y_pred, labels=ALL_CLASSES, average=avg, zero_division=0)[:3]
         for avg in ("macro", "weighted")},
        index=["precision", "recall", "f1-score"],
    ).round(4)
    cm = pd.DataFrame(confusion_matrix(y_true, y_pred, labels=ALL_CLASSES),
                      index=[f"true_{c}" for c in ALL_CLASSES],
                      columns=[f"pred_{c}" for c in ALL_CLASSES])
    text = (
        f"===== {title} =====\n"
        f"Accuracy: {acc:.4f}  ({int(round(acc * len(y_true)))}/{len(y_true)} correct)\n\n"
        f"Precision / Recall / F1 (averaged):\n{summary.to_string()}\n\n"
        f"Classification report:\n"
        f"{classification_report(y_true, y_pred, labels=ALL_CLASSES, zero_division=0, digits=3)}\n"
        f"Confusion matrix (rows = true, columns = predicted):\n{cm.to_string()}\n"
    )
    print("\n" + text)
    report_texts.append(text)


# Model training and loss
STEP, MAX_TREES = 10, 200
_classes = np.array(sorted(y_train.unique()))
class_weights = dict(zip(_classes, compute_class_weight("balanced", classes=_classes, y=y_train)))
print("Class weights:", {k: round(float(v), 2) for k, v in class_weights.items()})
rf = RandomForestClassifier(
    n_estimators=STEP, warm_start=True, max_depth=20, min_samples_leaf=3,
    class_weight=class_weights, n_jobs=-1, random_state=SEED,
)

tree_counts, train_loss, val_loss = [], [], []
for n_trees in range(STEP, MAX_TREES + 1, STEP):
    rf.set_params(n_estimators=n_trees)
    rf.fit(X_train, y_train)
    train_loss.append(log_loss(y_train, rf.predict_proba(X_train), labels=rf.classes_))
    val_loss.append(log_loss(y_val, rf.predict_proba(X_val), labels=rf.classes_))
    tree_counts.append(n_trees)

print(f"\nFinal train loss: {train_loss[-1]:.4f} | validation loss: {val_loss[-1]:.4f}")
plot_loss(tree_counts, train_loss, val_loss)


# Evaluation on GeoLife test set
pred_test = rf.predict(X_test)
report(y_test, pred_test, "GeoLife test set")
plot_confusion(y_test, pred_test, "GeoLife test set", "geolife_confusion_matrix.png")
plot_class_metrics(y_test, pred_test, "GeoLife test set", "geolife_class_metrics.png")
plot_counts(y_test, pred_test, "GeoLife test set", "geolife_activity_counts.png")

fig, ax = plt.subplots(figsize=(8, 5.5))
imp = pd.Series(rf.feature_importances_, index=FEATURES).sort_values()
ax.barh(imp.index, imp.values, color="#2563EB")
ax.set_title("Feature importance")
ax.grid(axis="y", visible=False)
save(fig, "feature_importance.png")


# Evaluation on group dataset
X_group, y_group = group[FEATURES], group[TARGET]
pred_group = rf.predict(X_group)
proba_group = rf.predict_proba(X_group)
report(y_group, pred_group, "Group test set")

plot_confusion(y_group, pred_group, "Group test set", "confusion_matrix.png")
plot_class_metrics(y_group, pred_group, "Group test set", "class_metrics.png")
plot_counts(y_group, pred_group, "Group test set", "activity_counts.png")
plot_confidence(proba_group, pred_group)
plot_actual_vs_pred_strip(y_group.to_numpy(), pred_group)


results = group[["activity_id", "user_id", TARGET]].rename(columns={TARGET: "actual"})
results.insert(0, "test_row", np.arange(1, len(results) + 1))
results["predicted"] = pred_group
results["correct"] = results["actual"] == results["predicted"]
results["confidence"] = proba_group.max(axis=1).round(3)
results = pd.concat([results, pd.DataFrame(proba_group, columns=[f"p_{c}" for c in rf.classes_]).round(3)], axis=1)
print("\nActual vs predicted (group samples):")
print(results.to_string(index=False))
print("\nAccuracy per group member:")
print(results.groupby("user_id")["correct"].mean().round(3))


# Evaluation report
def eval_block(y_true, y_pred):
    return {
        "n_rows": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=ALL_CLASSES, average="macro", zero_division=0)), 4),
        "per_class": classification_report(y_true, y_pred, labels=ALL_CLASSES, zero_division=0, output_dict=True),
        "confusion_matrix": {
            "labels_rows_true_cols_predicted": ALL_CLASSES,
            "matrix": confusion_matrix(y_true, y_pred, labels=ALL_CLASSES).tolist(),
        },
    }


evaluation_report = {
    "model": "RandomForestClassifier",
    "features": FEATURES,
    "hyperparameters": {"n_estimators": int(MAX_TREES), "max_depth": 20, "min_samples_leaf": 3,
                        "class_weight": {k: round(float(v), 2) for k, v in class_weights.items()},
                        "random_state": SEED},
    "split_rows": {"train": int(len(train)), "validation": int(len(val)), "test": int(len(test))},
    "loss": {"final_training_log_loss": round(float(train_loss[-1]), 4),
             "final_validation_log_loss": round(float(val_loss[-1]), 4)},
    "geolife_test": eval_block(y_test, pred_test),
    "group_dataset": {**eval_block(y_group, pred_group),
                      "accuracy_per_user": {str(k): round(float(v), 3)
                                            for k, v in results.groupby("user_id")["correct"].mean().items()}},
}
(OUT_DIR / "classification_report.txt").write_text("\n".join(report_texts), encoding="utf-8")
report_bytes = json.dumps(evaluation_report, indent=2).encode()
if ENCRYPT_REPORT:
    write_atomic(OUT_DIR / "evaluation_report.json.enc", encrypt_bytes(report_bytes, PASSWORD))
    print("[crypto] Saved encrypted evaluation_report.json.enc")
else:
    (OUT_DIR / "evaluation_report.json").write_bytes(report_bytes)
    print("Saved evaluation_report.json")


# Save encrypted outputs
save_encrypted_model(rf, OUT_DIR / "random_forest_model.joblib.enc", PASSWORD)
if ENCRYPT_PREDICTIONS:
    save_encrypted_df(results, OUT_DIR / "group_predictions.csv.enc", PASSWORD)
else:
    results.to_csv(OUT_DIR / "group_predictions.csv", index=False)
    print("Saved group_predictions.csv")


print("\nDone. Figures and encrypted files are in:", OUT_DIR)
