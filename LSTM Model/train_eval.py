"""Train an LSTM on public movement data and evaluate it on group data."""

import argparse
import base64
import json
import os
import random
import tkinter as tk
from io import BytesIO
from pathlib import Path
from tkinter import simpledialog

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from cryptography.fernet import InvalidToken
from cryptography.fernet import Fernet
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import LabelEncoder, StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


FEATURES = [
    "mean_speed_mps", "max_speed_mps", "min_speed_mps", "std_speed_mps",
    "mean_acceleration_mps2", "max_acceleration_mps2", "min_acceleration_mps2",
    "std_acceleration_mps2", "total_distance_m", "mean_bearing_degrees",
    "mean_turning_magnitude_degrees", "max_turning_magnitude_degrees",
]
LABEL = "activity"
CLASSES = ["walking", "running", "cycling"]
ENCRYPTED_FILE_HEADER = b"ACTLSTM1"
SALT_LENGTH = 16
PASSWORD_KDF_ITERATIONS = 600_000


# -----------------------------------------------------------------------------
# Runtime access control and encryption
# -----------------------------------------------------------------------------
def derive_encryption_key(password, salt):
    """Derive a Fernet key from a password and per-file random salt."""
    kdf = PBKDF2HMAC(
        algorithm=hashes.SHA256(),
        length=32,
        salt=salt,
        iterations=PASSWORD_KDF_ITERATIONS,
    )
    return base64.urlsafe_b64encode(kdf.derive(password.encode("utf-8")))


def encrypt_bytes(data, password):
    salt = os.urandom(SALT_LENGTH)
    token = Fernet(derive_encryption_key(password, salt)).encrypt(data)
    return ENCRYPTED_FILE_HEADER + salt + token


def decrypt_bytes(encrypted, password):
    if not encrypted.startswith(ENCRYPTED_FILE_HEADER):
        raise ValueError("File is not in this project's encrypted format")
    salt_start = len(ENCRYPTED_FILE_HEADER)
    salt = encrypted[salt_start:salt_start + SALT_LENGTH]
    token = encrypted[salt_start + SALT_LENGTH:]
    return Fernet(derive_encryption_key(password, salt)).decrypt(token)


def encrypt_file(path, password, output_dir=None):
    """Create an encrypted .enc copy, leaving the original CSV untouched."""
    path = Path(path)
    destination = Path(output_dir) if output_dir else path.parent
    destination.mkdir(parents=True, exist_ok=True)
    encrypted_path = destination / (path.name + ".enc")
    return encrypt_file_to(path, encrypted_path, password)


def encrypt_file_to(source_path, encrypted_path, password):
    """Encrypt one source file to an exact destination path."""
    source_path = Path(source_path)
    encrypted_path = Path(encrypted_path)
    encrypted_path.parent.mkdir(parents=True, exist_ok=True)
    encrypted_path.write_bytes(encrypt_bytes(source_path.read_bytes(), password))
    return encrypted_path


def read_encrypted_csv(path, password):
    """Decrypt a CSV in memory and load it into pandas without a temp file."""
    plaintext = decrypt_bytes(path.read_bytes(), password)
    return pd.read_csv(BytesIO(plaintext))


def ask_password(confirm=False, create=False):
    """Ask for a masked password in a small desktop dialog."""
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    try:
        password = simpledialog.askstring(
            "Create encryption password" if create else "Unlock encrypted datasets",
            "Create a password for both datasets:" if create else "Enter the password used to encrypt the datasets:",
            show="*",
            parent=root,
        )
        if not password:
            raise SystemExit("No password entered; cancelled.")
        if confirm:
            repeated = simpledialog.askstring(
                "Confirm new password",
                "Re-enter your new password:",
                show="*",
                parent=root,
            )
            if repeated != password:
                raise SystemExit("Passwords did not match; no datasets were encrypted.")
        return password
    finally:
        root.destroy()


# -----------------------------------------------------------------------------
# Activity recognition model
# -----------------------------------------------------------------------------
class ActivityLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers=2,
                            dropout=0.2, batch_first=True)
        self.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(hidden_size, num_classes))

    def forward(self, x):
        _, (hidden, _) = self.lstm(x)
        return self.classifier(hidden[-1])


# -----------------------------------------------------------------------------
# Dataset loading and sequence preparation
# -----------------------------------------------------------------------------
def load_data(path, name, password):
    df = read_encrypted_csv(path, password)
    missing = [c for c in FEATURES + [LABEL] if c not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")
    df = df.copy()
    df[LABEL] = df[LABEL].astype(str).str.strip().str.lower()
    df = df[df[LABEL].isin(CLASSES)].copy()
    df[FEATURES] = df[FEATURES].apply(pd.to_numeric, errors="coerce")
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(subset=FEATURES + [LABEL], inplace=True)
    if df.empty:
        raise ValueError(f"No usable rows in {name}")
    return df


def print_dataset_preview(df, name):
    """Print a small feature-and-label preview, without identifiers/metadata."""
    preview_columns = [
        "mean_speed_mps", "mean_acceleration_mps2", "total_distance_m",
        "mean_turning_magnitude_degrees", LABEL,
    ]
    divider = "─" * 72
    print(f"\n{divider}\n  {name.upper()}\n{divider}")
    print(f"  Loaded: {len(df):,} rows × {len(df.columns)} columns")
    print("  Activity counts:")
    for activity, count in df[LABEL].value_counts().reindex(CLASSES, fill_value=0).items():
        print(f"    {activity:<10} {count:>8,}")
    print("\n  Sample: first 5 rows (four movement features + activity)")
    print(df[preview_columns].head(5).round(3).to_string(index=False))
    print(f"{divider}")


def sequence_arrays(df, group_cols, sort_cols, scaler, encoder, length):
    """Create a left-padded history ending at each row; IDs/times only order data."""
    xs, ys = [], []
    for _, part in df.groupby(group_cols, sort=False, dropna=False):
        part = part.copy()
        ordering = list(sort_cols)
        if "start_time" in ordering:
            part["_time_order"] = pd.to_datetime(part["start_time"], errors="coerce", format="mixed")
            ordering = ["_time_order"] + [c for c in ordering if c != "start_time"]
        part = part.sort_values(ordering, kind="stable", na_position="last")
        values = scaler.transform(part[FEATURES].to_numpy(dtype=np.float32))
        labels = encoder.transform(part[LABEL].to_numpy())
        for end, label in enumerate(labels):
            start = max(0, end - length + 1)
            window = values[start:end + 1]
            if len(window) < length:
                window = np.concatenate((np.repeat(window[:1], length - len(window), axis=0), window))
            xs.append(window)
            ys.append(label)
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.int64)


# -----------------------------------------------------------------------------
# Training, evaluation, and saved results
# -----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    project_dir = Path(__file__).resolve().parent
    parser.add_argument("--encrypt-datasets", action="store_true",
                        help="Encrypt the two plaintext CSVs beside this script and exit")
    parser.add_argument("--decrypt-file", type=Path,
                        help="Decrypt one project .enc file and exit")
    parser.add_argument("--decrypted-output", type=Path,
                        help="Optional destination for --decrypt-file")
    parser.add_argument("--train-csv", type=Path,
                        default=project_dir / "geolife_public_dataset_final.csv",
                        help="Plain public CSV used with --encrypt-datasets")
    parser.add_argument("--test-csv", type=Path,
                        default=project_dir / "Group_Dataset.csv",
                        help="Plain group CSV used with --encrypt-datasets")
    parser.add_argument("--encrypted-dir", type=Path,
                        default=project_dir,
                        help="Folder for encrypted datasets created with --encrypt-datasets")
    parser.add_argument("--train-enc", type=Path,
                        default=project_dir / "geolife_public_dataset_final.csv.enc")
    parser.add_argument("--test-enc", type=Path,
                        default=project_dir / "Group_Dataset.csv.enc")
    parser.add_argument("--sequence-length", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    if args.sequence_length < 1:
        parser.error("--sequence-length must be at least 1")

    if args.decrypt_file:
        if not args.decrypt_file.is_file():
            parser.error(f"Encrypted file not found: {args.decrypt_file}")
        password = ask_password()
        try:
            plaintext = decrypt_bytes(args.decrypt_file.read_bytes(), password)
        except InvalidToken:
            parser.error("Incorrect password, or the encrypted file was damaged.")
        output_path = args.decrypted_output or args.decrypt_file.with_suffix("")
        output_path.write_bytes(plaintext)
        print(f"Decrypted file written to {output_path.resolve()}; it is now plaintext.")
        return

    if args.encrypt_datasets:
        for csv_path in (args.train_csv, args.test_csv):
            if not csv_path.is_file():
                parser.error(f"Plain CSV file not found: {csv_path}")
        password = ask_password(create=True)
        encrypted_paths = [encrypt_file(args.train_csv, password, args.encrypted_dir),
                           encrypt_file(args.test_csv, password, args.encrypted_dir)]
        print("Encrypted dataset copies created:")
        for path in encrypted_paths:
            print(f"  {path}")
        print("Original CSV files were left unchanged. Store the password privately.")
        return

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    plt.rcParams.update({
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#f8fafc",
        "axes.edgecolor": "#cbd5e1",
        "axes.labelcolor": "#334155",
        "axes.titlecolor": "#0f172a",
        "axes.titleweight": "bold",
        "axes.titlesize": 13,
        "font.size": 10,
        "grid.color": "#dbe3ed",
        "grid.alpha": 0.8,
        "text.color": "#334155",
        "xtick.color": "#475569",
        "ytick.color": "#475569",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    encrypted_paths = [args.train_enc, args.test_enc]
    if not all(path.is_file() for path in encrypted_paths):
        source_paths = [args.train_csv, args.test_csv]
        if not all(path.is_file() for path in source_paths):
            missing = [str(path) for path in source_paths if not path.is_file()]
            parser.error(
                "Encrypted datasets are missing and original CSVs were not found: "
                + ", ".join(missing)
            )
        print("Encrypted datasets not found. Creating them from the original CSVs now.")
        password = ask_password(create=True)
        encrypted_paths = [
            encrypt_file_to(source_paths[0], encrypted_paths[0], password),
            encrypt_file_to(source_paths[1], encrypted_paths[1], password),
        ]
        print("Encrypted datasets created:")
        for path in encrypted_paths:
            print(f"  {path}")
    else:
        password = ask_password()

    try:
        public = load_data(encrypted_paths[0], "Public training data", password)
        group = load_data(encrypted_paths[1], "Group test data", password)
    except InvalidToken:
        parser.error("Incorrect password, or one of the encrypted datasets was damaged.")
    print_dataset_preview(public, "Public training dataset")
    print_dataset_preview(group, "Group test dataset")
    encoder = LabelEncoder().fit(CLASSES)
    group_cols = [c for c in ("trajectory_file", "activity_interval_id") if c in public.columns]
    sort_cols = [c for c in ("start_time", "window_id", "segment_id") if c in public.columns]
    if not group_cols:
        group_cols = [LABEL]
    if not sort_cols:
        sort_cols = [LABEL]

    # Keep complete trajectories together when making the validation split.
    source_group = group_cols[0]
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=args.seed)
    fit_idx, val_idx = next(splitter.split(public, groups=public[source_group].astype(str)))
    fit_df, val_df = public.iloc[fit_idx].copy(), public.iloc[val_idx].copy()
    scaler = StandardScaler().fit(fit_df[FEATURES].to_numpy(dtype=np.float32))
    x_train, y_train = sequence_arrays(fit_df, group_cols, sort_cols, scaler, encoder, args.sequence_length)
    x_val, y_val = sequence_arrays(val_df, group_cols, sort_cols, scaler, encoder, args.sequence_length)
    if not len(x_train) or not len(x_val):
        raise ValueError("Could not create train/validation sequences")

    counts = np.bincount(y_train, minlength=len(CLASSES))
    weights = np.zeros(len(CLASSES), dtype=np.float32)
    present = counts > 0
    weights[present] = len(y_train) / (present.sum() * counts[present])
    model = ActivityLSTM(len(FEATURES), 64, len(CLASSES)).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, device=device))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loader = DataLoader(TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)),
                        batch_size=args.batch_size, shuffle=True)
    val_x = torch.from_numpy(x_val).to(device)
    val_y = torch.from_numpy(y_val).to(device)

    best_loss, best_state, stale = float("inf"), None, 0
    train_losses, validation_losses = [], []
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(xb)
        model.eval()
        with torch.no_grad():
            validation_loss = loss_fn(model(val_x), val_y).item()
        mean_train_loss = train_loss / len(x_train)
        train_losses.append(mean_train_loss)
        validation_losses.append(validation_loss)
        print(f"Epoch {epoch:02d}/{args.epochs}: train loss={mean_train_loss:.4f}, "
              f"validation loss={validation_loss:.4f}")
        if validation_loss < best_loss:
            best_loss, stale = validation_loss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale == 5:
                print("Early stopping after 5 epochs without validation improvement")
                break
    if best_state:
        model.load_state_dict(best_state)

    test_groups = [c for c in ("user_id", "track_id") if c in group.columns] or [LABEL]
    test_sort = [c for c in ("segment_id", "start_time") if c in group.columns] or [LABEL]
    if "start_time" in test_sort:
        group = group.copy()
        group["_time_order"] = pd.to_datetime(group["start_time"], errors="coerce", format="mixed")
        group = group.sort_values(test_groups + ["_time_order"] +
                                  [c for c in test_sort if c != "start_time"],
                                  kind="stable", na_position="last").drop(columns="_time_order").reset_index(drop=True)
    x_test, y_test = sequence_arrays(group, test_groups, test_sort, scaler, encoder, args.sequence_length)
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(x_test).to(device))
        probabilities = torch.softmax(logits, dim=1).cpu().numpy()
        y_pred = probabilities.argmax(axis=1)
        confidence = probabilities.max(axis=1)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = classification_report(y_test, y_pred, labels=np.arange(len(CLASSES)),
                                   target_names=encoder.classes_, zero_division=0, output_dict=True)
    matrix = confusion_matrix(y_test, y_pred, labels=np.arange(len(CLASSES)))
    print("\n" + "─" * 72)
    print("  GROUP DATASET EVALUATION")
    print("─" * 72)
    print(classification_report(y_test, y_pred, labels=np.arange(len(CLASSES)),
                                target_names=encoder.classes_, zero_division=0))
    print("Confusion matrix (true rows, predicted columns):\n", matrix)

    # Training and validation loss by epoch.
    fig, ax = plt.subplots(figsize=(8, 5))
    epochs_run = np.arange(1, len(train_losses) + 1)
    ax.plot(epochs_run, train_losses, marker="o", markersize=4, linewidth=2.4,
            color="#2563eb", label="Training loss")
    ax.plot(epochs_run, validation_losses, marker="o", markersize=4, linewidth=2.4,
            color="#f97316", label="Validation loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training and validation loss")
    ax.legend(frameon=False, ncols=2)
    ax.grid(axis="y")
    fig.tight_layout()
    fig.savefig(args.output_dir / "training_validation_loss.png", dpi=160)
    plt.close(fig)

    # Save a count-based confusion matrix so the small test set stays interpretable.
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(np.arange(len(encoder.classes_)), labels=encoder.classes_)
    ax.set_yticks(np.arange(len(encoder.classes_)), labels=encoder.classes_)
    ax.set_xlabel("Predicted activity")
    ax.set_ylabel("True activity")
    ax.set_title("Group test set: confusion matrix (counts)")
    row_totals = matrix.sum(axis=1, keepdims=True)
    row_percentages = np.divide(matrix, row_totals, out=np.zeros_like(matrix, dtype=float),
                                where=row_totals != 0) * 100
    threshold = matrix.max() / 2 if matrix.size and matrix.max() else 0
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            ax.text(col, row, f"{matrix[row, col]}\n{row_percentages[row, col]:.0f}%",
                    ha="center", va="center",
                    color="white" if matrix[row, col] > threshold else "#0f172a",
                    fontsize=11, fontweight="bold")
    fig.colorbar(image, ax=ax, label="Number of rows")
    fig.tight_layout()
    fig.savefig(args.output_dir / "confusion_matrix.png", dpi=160)
    plt.close(fig)

    # Plot precision, recall, and F1 for each activity on the 0-1 scale.
    metric_names = ["precision", "recall", "f1-score"]
    metric_values = [[report[name][metric] for metric in metric_names]
                     for name in encoder.classes_]
    fig, ax = plt.subplots(figsize=(8, 5))
    positions = np.arange(len(encoder.classes_))
    bar_width = 0.24
    metric_colors = ["#2563eb", "#0f9d8a", "#f59e0b"]
    for i, metric in enumerate(metric_names):
        ax.bar(positions + (i - 1) * bar_width,
               [values[i] for values in metric_values], bar_width, label=metric,
               color=metric_colors[i], zorder=3)
    ax.set_xticks(positions, labels=encoder.classes_)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Group test set: per-activity scores")
    ax.legend(loc="lower right", frameon=False)
    ax.grid(axis="y", zorder=0)
    fig.tight_layout()
    fig.savefig(args.output_dir / "class_metrics.png", dpi=160)
    plt.close(fig)

    # Show actual and predicted class for every test row using color-coded activity bands.
    actual_names = encoder.inverse_transform(y_test)
    predicted_names = encoder.inverse_transform(y_pred)
    class_palette = {"cycling": "#2563eb", "running": "#f59e0b", "walking": "#16a34a"}
    class_color = {name: class_palette.get(name, "#64748b") for name in encoder.classes_}
    fig, ax = plt.subplots(figsize=(max(9, len(y_test) * 0.42), 3.6))
    for row, names in enumerate((actual_names, predicted_names)):
        for col, name in enumerate(names):
            ax.add_patch(plt.Rectangle((col, row), 1, 1, color=class_color[name]))
    ax.set_xlim(0, len(y_test))
    ax.set_ylim(0, 2)
    ax.set_yticks([0.5, 1.5], labels=["Actual", "Predicted"])
    ax.set_xticks(np.arange(len(y_test)) + 0.5)
    ax.set_xticklabels(np.arange(1, len(y_test) + 1), rotation=90)
    ax.set_xlabel("Test row (in prediction CSV order)")
    ax.set_title("Actual vs predicted activity")
    ax.set_xticks(np.arange(len(y_test) + 1), minor=True)
    ax.set_yticks([0, 1, 2], minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.tick_params(which="minor", bottom=False, left=False)
    legend_handles = [plt.Rectangle((0, 0), 1, 1, color=class_color[name], label=name)
                      for name in encoder.classes_]
    ax.legend(handles=legend_handles, title="Activity", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(args.output_dir / "actual_vs_predicted.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Compare actual and predicted class counts.
    actual_counts = pd.Series(actual_names).value_counts().reindex(encoder.classes_, fill_value=0)
    predicted_counts = pd.Series(predicted_names).value_counts().reindex(encoder.classes_, fill_value=0)
    positions = np.arange(len(encoder.classes_))
    fig, ax = plt.subplots(figsize=(8, 5))
    actual_bars = ax.bar(positions - 0.2, actual_counts.to_numpy(), width=0.4,
                         color=[class_color[name] for name in encoder.classes_], label="Actual", zorder=3)
    predicted_bars = ax.bar(positions + 0.2, predicted_counts.to_numpy(), width=0.4,
                            color=[class_color[name] for name in encoder.classes_], alpha=0.48,
                            edgecolor="#334155", linewidth=0.7, hatch="//", label="Predicted", zorder=3)
    ax.set_xticks(positions, labels=encoder.classes_)
    ax.set_ylabel("Number of test rows")
    ax.set_title("Actual vs predicted activity counts")
    ax.bar_label(actual_bars, padding=3, fontsize=9)
    ax.bar_label(predicted_bars, padding=3, fontsize=9)
    ax.legend(frameon=False, ncols=2)
    ax.grid(axis="y", zorder=0)
    fig.tight_layout()
    fig.savefig(args.output_dir / "activity_counts.png", dpi=160)
    plt.close(fig)

    # Show the model's top-class probability for each test row.
    fig, ax = plt.subplots(figsize=(max(9, len(y_test) * 0.42), 5))
    bar_colors = [class_color[name] for name in predicted_names]
    ax.bar(np.arange(1, len(confidence) + 1), confidence, color=bar_colors,
           edgecolor="white", linewidth=0.6, zorder=3)
    ax.axhline(1 / len(encoder.classes_), color="#64748b", linestyle="--", linewidth=1.2,
               label="Uniform-guess baseline")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Test row (in prediction CSV order)")
    ax.set_ylabel("Top predicted probability")
    ax.set_title("Prediction confidence by test row")
    ax.set_xticks(np.arange(1, len(confidence) + 1))
    ax.tick_params(axis="x", labelrotation=90)
    ax.grid(axis="y", alpha=0.25)
    baseline_handle = plt.Line2D([], [], color="#64748b", linestyle="--",
                                 label="Uniform-guess baseline")
    ax.legend(handles=legend_handles + [baseline_handle], title="Predicted activity",
              frameon=False, bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(args.output_dir / "prediction_confidence.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    comparison = pd.DataFrame({
        "test_row": np.arange(1, len(y_test) + 1),
        "actual_activity": actual_names,
        "predicted_activity": predicted_names,
        "prediction_confidence": confidence,
    })
    comparison["correct"] = comparison["actual_activity"] == comparison["predicted_activity"]
    comparison.to_csv(args.output_dir / "actual_vs_predicted.csv", index=False)

    group["predicted_activity"] = encoder.inverse_transform(y_pred)
    group["prediction_confidence"] = confidence
    group.to_csv(args.output_dir / "group_predictions.csv", index=False)
    (args.output_dir / "evaluation_report.json").write_text(json.dumps({
        "classes": list(encoder.classes_), "sequence_length": args.sequence_length,
        "test_rows": len(y_test), "classification_report": report,
        "confusion_matrix_true_rows_predicted_columns": matrix.tolist(),
    }, indent=2), encoding="utf-8")
    print("\n" + "─" * 72)
    print("  RESULTS SAVED")
    print("─" * 72)
    print("  CSVs:   group_predictions.csv, actual_vs_predicted.csv")
    print("  Graphs: loss, confusion matrix, class metrics, activity comparison,")
    print("          activity counts, prediction confidence")
    print(f"  Folder: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
