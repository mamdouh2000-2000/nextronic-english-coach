import csv
import json
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, auc, brier_score_loss, classification_report,
    confusion_matrix, f1_score, log_loss, precision_score, recall_score,
    roc_auc_score, roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import label_binarize

import config as cfg

CLASSES = list(range(8))
SHORT = [
    "STEADY", "GESTURE", "MOVING", "SOFT_VOX",
    "HI_PULSE", "TREMOR_M", "SHAKE_T", "CRITICAL",
]
MODEL_FEATS = [
    "gyro_rms_dps", "gyro_hp_rms_dps", "dyn_accel_rms_g",
    "dominant_freq_hz", "gesture_band_ratio", "tremor_band_ratio",
    "bpm", "voice_db", "pitch_cv",
]
ALL_NUM_COLS = [
    "gyro_rms_dps", "gyro_hp_rms_dps", "dyn_accel_rms_g",
    "dominant_freq_hz", "gesture_band_ratio", "tremor_band_ratio",
    "bpm", "spo2_pct", "voice_db", "pitch_hz", "pitch_cv",
]
COLORS = ["#10b981", "#38bdf8", "#a78bfa", "#f59e0b", "#fb923c", "#e879f9", "#ef4444", "#111827"]

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "#fafafa",
    "axes.grid": True, "grid.alpha": 0.25, "font.size": 9,
})


def export_fast_forest(clf: RandomForestClassifier):
    """Export exact trained RandomForest trees using compact sparse leaves for ultra-fast (<0.3 ms) inference."""
    trees = []
    for est in clf.estimators_:
        t = est.tree_
        left = t.children_left
        right = t.children_right
        feat = t.feature
        thr = t.threshold
        raw_v = t.value[:, 0, :]

        # Encode each node directly as:
        #   Internal: (feat_idx, threshold_float, left_node_idx, right_node_idx)
        #   Leaf:     ((cls_idx, prob), ...)   [sparse non-zero entries only]
        def _pack(node_idx: int):
            l_id = int(left[node_idx])
            if l_id == -1:
                row = raw_v[node_idx]
                s = float(np.sum(row))
                if s <= 0.0:
                    return ()
                return tuple((int(ci), float(v / s)) for ci, v in enumerate(row) if v > 0.0)
            r_id = int(right[node_idx])
            return (int(feat[node_idx]), float(thr[node_idx]), _pack(l_id), _pack(r_id))

        trees.append(_pack(0))
    return tuple(trees)


def fast_forest_predict_proba(fast_forest, x_tuple, n_classes=8):
    """Mathematically identical to RandomForestClassifier.predict_proba via nested sparse-leaf trees (<0.3 ms)."""
    totals = [0.0] * n_classes
    for node in fast_forest:
        while len(node) == 4 and isinstance(node[0], int):
            node = node[2] if x_tuple[node[0]] <= node[1] else node[3]
        for ci, p in node:
            totals[ci] += p
    inv = 1.0 / len(fast_forest)
    return [v * inv for v in totals]



def compile_fast_forest_source(clf: RandomForestClassifier, n_classes: int = 8) -> str:
    """Compile exact trained RandomForest trees into native Python if/else bytecode (~0.04-0.08 ms)."""
    inv = 1.0 / len(clf.estimators_)
    acc_vars = ",".join(f"t{i}" for i in range(n_classes))
    lines = ["def fast_predict_proba(x):", f"    {acc_vars}=" + "0.0," * (n_classes - 1) + "0.0"]
    for est in clf.estimators_:
        tr = est.tree_
        left, right, feat, thr = tr.children_left, tr.children_right, tr.feature, tr.threshold
        raw_v = tr.value[:, 0, :]

        def emit(node, indent):
            sp = "    " * indent
            l_id = int(left[node])
            if l_id == -1:
                row = raw_v[node]
                s = float(np.sum(row))
                if s <= 0.0:
                    lines.append(f"{sp}pass")
                    return
                assigns = [f"t{ci}+={float(v/s):.6f}" for ci, v in enumerate(row) if v > 0.0]
                lines.append(f"{sp}" + "; ".join(assigns))
                return
            lines.append(f"{sp}if x[{int(feat[node])}] <= {float(thr[node]):.7g}:")
            emit(l_id, indent + 1)
            lines.append(f"{sp}else:")
            emit(int(right[node]), indent + 1)

        emit(0, 1)
    ret_expr = ", ".join(f"t{i}*{inv:.8f}" for i in range(n_classes))
    lines.append(f"    return ({ret_expr})")
    return "\n".join(lines) + "\n"


def load_data():
    syn_x, syn_y, syn_all = [], [], []
    real_x, real_y, real_all, real_src = [], [], [], []
    with cfg.DATASET_CSV_PATH.open("r", encoding="utf-8-sig", newline="") as f:
        rd = csv.reader(f)
        hdr = next(rd)
        c = {k: i for i, k in enumerate(hdr)}
        i_src, i_sid = c["data_source"], c["state_id"]
        i_mod = [c[k] for k in MODEL_FEATS]
        i_all = [c[k] for k in ALL_NUM_COLS]
        for r in rd:
            try:
                src = r[i_src]
                sid = int(r[i_sid])
                xm = [float(r[i]) for i in i_mod]
                xa = [float(r[i]) for i in i_all]
            except (ValueError, IndexError):
                continue
            if src == "synthetic":
                syn_x.append(xm); syn_y.append(sid); syn_all.append(xa)
            else:
                real_x.append(xm); real_y.append(sid); real_all.append(xa); real_src.append(src)
    return (
        np.asarray(syn_x, dtype=np.float32), np.asarray(syn_y, dtype=np.int8), np.asarray(syn_all, dtype=np.float32),
        np.asarray(real_x, dtype=np.float32), np.asarray(real_y, dtype=np.int8), np.asarray(real_all, dtype=np.float32),
        np.asarray(real_src),
    )


def plot_cm_pair(cm, labels, title, out_path):
    cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4), dpi=180)
    for ax, mat, fmt, sub, vmax in [
        (axes[0], cm, "{:,.0f}", "Counts", cm.max()),
        (axes[1], cm_norm * 100.0, "{:.1f}%", "Normalized Recall (%)", 100.0),
    ]:
        im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=vmax)
        ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=32, ha="right")
        ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
        ax.set_xlabel("Predicted Class"); ax.set_ylabel("Actual Class"); ax.set_title(sub, fontweight="bold")
        ax.grid(False)
        thresh = vmax * 0.55
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat[i, j]
                ax.text(j, i, fmt.format(val), ha="center", va="center",
                        color="white" if val > thresh else "#111111", fontsize=8 if len(labels) > 2 else 11)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path); plt.close(fig)


def plot_sensor_calibration(real_all, real_src, cal):
    m_steady = (real_src == "hybrid_real_imu") | (real_src == "real_imu_steady") | (real_src == "real")
    m_tremor = (real_src == "hybrid_real_tremor") | (real_src == "hybrid_real_shake")
    idx = {k: i for i, k in enumerate(ALL_NUM_COLS)}

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8), dpi=180)
    ax = axes[0, 0]
    if np.any(m_steady):
        ax.hist(real_all[m_steady, idx["gyro_rms_dps"]], bins=28, color="#10b981", alpha=0.82,
                label=f"Real Steady (n={int(np.sum(m_steady)):,})")
    ax.axvline(float(cal.get("gyro_rms_base", 0.39)), color="red", linestyle="--", lw=1.6,
               label=f"Base = {float(cal.get('gyro_rms_base', 0.39)):.3f} dps")
    ax.set_title("MPU Gyro RMS Baseline (Real Clean Hold)", fontweight="bold")
    ax.set_xlabel("Gyro RMS (dps)"); ax.set_ylabel("Windows"); ax.legend()

    ax = axes[0, 1]
    if np.any(m_steady):
        ax.hist(real_all[m_steady, idx["gyro_hp_rms_dps"]], bins=25, color="#38bdf8", alpha=0.78, label="Real Steady")
    if np.any(m_tremor):
        ax.hist(real_all[m_tremor, idx["gyro_hp_rms_dps"]], bins=20, color="#ef4444", alpha=0.82,
                label=f"Real Tremor/Shake (n={int(np.sum(m_tremor)):,})")
    ax.axvline(float(cal.get("gyro_hp_base", 0.26)), color="red", linestyle="--", lw=1.6,
               label=f"Base = {float(cal.get('gyro_hp_base', 0.26)):.3f} dps")
    ax.set_title("High-Pass Gyro (2 Hz): Steady vs Shake", fontweight="bold")
    ax.set_xlabel("HP Gyro RMS (dps)"); ax.set_ylabel("Windows"); ax.legend()

    ax = axes[1, 0]
    if np.any(m_steady):
        ax.hist(real_all[m_steady, idx["dyn_accel_rms_g"]], bins=25, color="#a78bfa", alpha=0.82, label="Real Dynamic Accel")
    ax.axvline(float(cal.get("dyn_accel_base", 0.0069)), color="red", linestyle="--", lw=1.6,
               label=f"Base = {float(cal.get('dyn_accel_base', 0.0069)):.4f} g")
    ax.set_title("Gravity-Removed Dynamic Acceleration RMS", fontweight="bold")
    ax.set_xlabel("Dynamic Accel RMS (g)"); ax.set_ylabel("Windows"); ax.legend()

    ax = axes[1, 1]
    if len(real_all) > 0:
        ax.hist(real_all[:, idx["bpm"]], bins=22, color="#f59e0b", alpha=0.82, label="BPM Distribution")
    ax.axvline(float(cal.get("bpm_base", 75.0)), color="red", linestyle="--", lw=1.6,
               label=f"Resting Base = {float(cal.get('bpm_base', 75.0)):.1f} BPM")
    ax.set_title("Optical PPG Heart Rate Reference Baseline", fontweight="bold")
    ax.set_xlabel("Heart Rate (BPM)"); ax.set_ylabel("Windows"); ax.legend()

    fig.suptitle(f"{cfg.BRAND_NAME} Sensor Baseline Calibration (Real Hardware Holdout Data)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(cfg.REPORTS_DIR / "01_sensor_calibration_distributions.png"); plt.close(fig)


def plot_state_ranges(syn_all, syn_y):
    rng = np.random.default_rng(42)
    idx = {k: i for i, k in enumerate(ALL_NUM_COLS)}
    sampled = {
        s: syn_all[rng.choice(np.where(syn_y == s)[0], size=min(1500, int(np.sum(syn_y == s))), replace=False)]
        for s in CLASSES
    }
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.2), dpi=180)
    panels = [
        (axes[0, 0], "gyro_rms_dps", "Gyroscope RMS (dps) by State"),
        (axes[0, 1], "gyro_hp_rms_dps", "High-Pass Gyro RMS (dps) by State"),
        (axes[1, 0], "bpm", "Experimental Heart Rate (BPM) by State"),
        (axes[1, 1], "voice_db", "Acoustic Voice Projection (dBFS) by State"),
    ]
    for ax, col, ttl in panels:
        data = [sampled[s][:, idx[col]] for s in CLASSES]
        bp = ax.boxplot(data, patch_artist=True, showfliers=False)
        for patch, colr in zip(bp["boxes"], COLORS):
            patch.set_facecolor(colr); patch.set_alpha(0.65)
        ax.set_xticks(range(1, 9)); ax.set_xticklabels(SHORT, rotation=30, ha="right")
        ax.set_title(ttl, fontweight="bold")
    fig.suptitle("8-State Operating Regimes (Sampled Synthetic Dataset Distributions)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(cfg.REPORTS_DIR / "02_state_operating_ranges.png"); plt.close(fig)


def main():
    t0 = time.time()
    cfg.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    cfg.REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    cal = json.loads(cfg.CAL_PATH.read_text(encoding="utf-8")) if cfg.CAL_PATH.exists() else {}
    meta = json.loads(cfg.META_PATH.read_text(encoding="utf-8")) if cfg.META_PATH.exists() else {}
    class_names = [meta[str(i)]["state_name"] for i in CLASSES] if meta else SHORT

    print("[1/4] Loading 300k multi-state dataset...")
    syn_x, syn_y, syn_all, real_x, real_y, real_all, real_src = load_data()
    print(f"      Synthetic rows: {len(syn_y):,} | Real/Hybrid holdout rows: {len(real_y):,}")

    X_train, X_test, y_train, y_test = train_test_split(
        syn_x, syn_y, test_size=0.20, stratify=syn_y, random_state=42
    )
    sub_idx, _ = train_test_split(
        np.arange(len(y_train)), train_size=min(12000, max(8, len(y_train) // 2)), stratify=y_train, random_state=42
    )
    X_tr_sub, y_tr_sub = X_train[sub_idx], y_train[sub_idx]

    print("[2/4] Training RandomForestClassifier (warm-start curve: 10->80 trees)...")
    tree_steps = [10, 20, 40, 60, 80]
    clf = RandomForestClassifier(
        n_estimators=tree_steps[0], max_depth=10, min_samples_leaf=20,
        max_samples=0.5, max_features="sqrt", n_jobs=1, warm_start=True, random_state=42,
    )
    tr_f1s, va_f1s, tr_losses, va_losses = [], [], [], []
    proba_test = None
    for n_t in tree_steps:
        clf.n_estimators = n_t
        clf.fit(X_train, y_train)
        p_tr = clf.predict_proba(X_tr_sub)
        p_te = clf.predict_proba(X_test)
        tr_f1s.append(float(f1_score(y_tr_sub, np.argmax(p_tr, axis=1), average="macro")))
        va_f1s.append(float(f1_score(y_test, np.argmax(p_te, axis=1), average="macro")))
        tr_losses.append(float(log_loss(y_tr_sub, p_tr, labels=CLASSES)))
        va_losses.append(float(log_loss(y_test, p_te, labels=CLASSES)))
        proba_test = p_te
        print(f"      Trees={n_t:>2} | Train Macro-F1={tr_f1s[-1]:.4f} | Val Macro-F1={va_f1s[-1]:.4f} | Val LogLoss={va_losses[-1]:.4f}")

    # Compile exact trained RandomForest trees to native Python bytecode (< 0.1 ms/sample!)
    ff_src = compile_fast_forest_source(clf, len(CLASSES))
    ff_path = cfg.MODELS_DIR / "fast_forest.py"
    ff_path.write_text(ff_src, encoding="utf-8")
    ff_ns = {}
    exec(compile(ff_src, str(ff_path), "exec"), ff_ns)
    ff_fn = ff_ns["fast_predict_proba"]
    fast_forest = export_fast_forest(clf)

    sample_tup = tuple(float(v) for v in X_test[0])
    sk_p0 = clf.predict_proba(X_test[:1])[0]
    ff_p0 = ff_fn(sample_tup)
    max_diff = float(np.max(np.abs(sk_p0 - np.array(ff_p0))))
    assert max_diff < 1e-4, f"Fast forest mismatch: max_diff={max_diff}"

    # Warm up + benchmark exact compiled bytecode (10,000 calls)
    for _ in range(500):
        ff_fn(sample_tup)
    t_ff = time.perf_counter()
    for _ in range(10000):
        ff_fn(sample_tup)
    fast_latency_ms = round(((time.perf_counter() - t_ff) / 10000.0) * 1000.0, 4)

    t_sk = time.perf_counter()
    for _ in range(200):
        clf.predict_proba(X_test[:1])
    sk_latency_ms = round(((time.perf_counter() - t_sk) / 200.0) * 1000.0, 3)

    print(f"      [LATENCY] Compiled Fast-Forest: {fast_latency_ms:.4f} ms/sample ({len(ff_src)/1024:.0f} KB source) vs sklearn {sk_latency_ms:.3f} ms | max_diff={max_diff:.2e}")

    print("[3/4] Computing metrics (8-class, binary, calibration, real-hardware validation)...")
    y_pred = np.argmax(proba_test, axis=1)
    acc = float(accuracy_score(y_test, y_pred))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro"))
    weighted_f1 = float(f1_score(y_test, y_pred, average="weighted"))
    macro_prec = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
    macro_rec = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
    macro_auc = float(roc_auc_score(y_test, proba_test, multi_class="ovr", average="macro"))
    val_ll = float(va_losses[-1])

    cm8 = confusion_matrix(y_test, y_pred, labels=CLASSES)
    rep_txt = classification_report(y_test, y_pred, labels=CLASSES, target_names=class_names, digits=4, zero_division=0)
    rep_dict = classification_report(y_test, y_pred, labels=CLASSES, target_names=class_names, output_dict=True, zero_division=0)

    # Binary: 0 = POSITIVE_DELIVERY (states 0 & 1), 1 = COACHING_ALERT (states 2..7)
    bin_test = (y_test >= 2).astype(int)
    bin_pred = (y_pred >= 2).astype(int)
    p_alert = np.clip(1.0 - (proba_test[:, 0] + proba_test[:, 1]), 0.0, 1.0)
    cm2 = confusion_matrix(bin_test, bin_pred, labels=[0, 1])
    b_acc = float(accuracy_score(bin_test, bin_pred))
    b_prec = float(precision_score(bin_test, bin_pred, zero_division=0))
    b_rec = float(recall_score(bin_test, bin_pred, zero_division=0))
    b_f1 = float(f1_score(bin_test, bin_pred, zero_division=0))
    b_macro_f1 = float(f1_score(bin_test, bin_pred, average="macro"))
    brier = float(brier_score_loss(bin_test, p_alert))
    prob_true, prob_pred = calibration_curve(bin_test, p_alert, n_bins=10, strategy="uniform")
    bin_rep_txt = classification_report(bin_test, bin_pred, target_names=["POSITIVE", "ALERT"], digits=4, zero_division=0)

    real_summary = {}
    real_pred = clf.predict(real_x) if len(real_y) > 0 else np.array([], dtype=int)
    for tag in sorted(set(real_src.tolist())):
        m = real_src == tag
        if np.any(m):
            yt, yp = real_y[m], real_pred[m]
            dist = {SHORT[int(k)]: int(v) for k, v in zip(*np.unique(yp, return_counts=True))}
            real_summary[tag] = {
                "samples": int(np.sum(m)),
                "expected_class": SHORT[int(yt[0])],
                "accuracy": round(float(accuracy_score(yt, yp)), 4),
                "predicted_distribution": dist,
            }

    print("[4/4] Generating 9 high-DPI English evaluation charts, CSV matrices & model...")
    plot_sensor_calibration(real_all, real_src, cal)
    plot_state_ranges(syn_all, syn_y)
    plot_cm_pair(
        cm8, SHORT,
        f"8-Class Confusion Matrix (Held-Out Test n={len(y_test):,} | Acc={acc*100:.2f}% | Macro F1={macro_f1:.4f})",
        cfg.REPORTS_DIR / "03_confusion_matrix_multiclass.png",
    )
    plot_cm_pair(
        cm2, ["POSITIVE", "ALERT"],
        f"Binary Confusion Matrix: Positive Delivery vs Coaching Alert (Acc={b_acc*100:.2f}% | F1={b_f1:.4f})",
        cfg.REPORTS_DIR / "04_confusion_matrix_binary.png",
    )

    x = np.arange(len(CLASSES)); bw = 0.26
    precs = [rep_dict[n]["precision"] for n in class_names]
    recs = [rep_dict[n]["recall"] for n in class_names]
    f1s = [rep_dict[n]["f1-score"] for n in class_names]
    fig, ax = plt.subplots(figsize=(12, 5.2), dpi=180)
    ax.bar(x - bw, precs, bw, label="Precision", color="#1f77b4")
    ax.bar(x, recs, bw, label="Recall", color="#2ca02c")
    ax.bar(x + bw, f1s, bw, label="F1-Score", color="#ff7f0e")
    ax.axhline(macro_f1, color="#d62728", linestyle="--", lw=1.6, label=f"Macro F1 = {macro_f1:.4f}")
    ax.set_xticks(x); ax.set_xticklabels(SHORT, rotation=25, ha="right")
    ax.set_ylim(0, 1.08); ax.set_ylabel("Score")
    ax.set_title("Per-Class Precision, Recall & F1-Score (Synthetic Test Set)", fontweight="bold")
    ax.legend(loc="lower right")
    fig.tight_layout(); fig.savefig(cfg.REPORTS_DIR / "05_per_class_precision_recall_f1.png"); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=180)
    axes[0].plot(tree_steps, tr_f1s, marker="o", lw=2, label="Train Macro F1 (30k sub)")
    axes[0].plot(tree_steps, va_f1s, marker="s", lw=2, label="Validation Macro F1 (60k)")
    axes[0].set_title("Macro F1 Convergence", fontweight="bold")
    axes[0].set_xlabel("Number of Trees (Warm-Start)"); axes[0].set_ylabel("Macro F1"); axes[0].legend()
    axes[1].plot(tree_steps, tr_losses, marker="o", lw=2, label="Train Log-Loss (30k sub)")
    axes[1].plot(tree_steps, va_losses, marker="s", lw=2, label="Validation Log-Loss (60k)")
    axes[1].set_title("Multi-Class Log-Loss Convergence", fontweight="bold")
    axes[1].set_xlabel("Number of Trees (Warm-Start)"); axes[1].set_ylabel("Log-Loss"); axes[1].legend()
    fig.suptitle("Random Forest Training Progression", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(cfg.REPORTS_DIR / "06_training_curves_f1_loss.png"); plt.close(fig)

    y_bin = label_binarize(y_test, classes=CLASSES)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), dpi=180)
    grid = np.linspace(0, 1, 200)
    tprs = []
    for i in CLASSES:
        fpr, tpr, _ = roc_curve(y_bin[:, i], proba_test[:, i])
        tprs.append(np.interp(grid, fpr, tpr)); tprs[-1][0] = 0.0
        axes[0].plot(fpr, tpr, lw=1.3, color=COLORS[i], label=f"{SHORT[i]} (AUC={auc(fpr, tpr):.4f})")
    mean_tpr = np.mean(tprs, axis=0); mean_tpr[-1] = 1.0
    axes[0].plot(grid, mean_tpr, "k--", lw=2.0, label=f"Macro Avg (AUC={macro_auc:.4f})")
    axes[0].plot([0, 1], [0, 1], color="#999999", linestyle=":", lw=1)
    axes[0].set_title("Multi-Class ROC Curves (One-vs-Rest)", fontweight="bold")
    axes[0].set_xlabel("False Positive Rate"); axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(fontsize=7.5, loc="lower right")

    axes[1].plot([0, 1], [0, 1], "k--", lw=1.3, label="Perfect Calibration")
    axes[1].plot(prob_pred, prob_true, marker="o", lw=2, color="#d62728", label=f"Model (Brier={brier:.5f})")
    axes[1].set_title("Probability Calibration Curve (Alert vs Positive)", fontweight="bold")
    axes[1].set_xlabel("Mean Predicted Probability (Alert)"); axes[1].set_ylabel("Fraction of Positives")
    axes[1].legend(loc="upper left")
    fig.suptitle("Discrimination (ROC-AUC) & Probability Calibration", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(cfg.REPORTS_DIR / "07_roc_and_probability_calibration.png"); plt.close(fig)

    rng = np.random.default_rng(42)
    c_idx = rng.choice(len(syn_all), size=min(40000, len(syn_all)), replace=False)
    corr = np.corrcoef(syn_all[c_idx], rowvar=False)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=180)
    imps = clf.feature_importances_
    order = np.argsort(imps)
    axes[0].barh([MODEL_FEATS[i] for i in order], imps[order], color="#1f77b4")
    for k, i in enumerate(order):
        axes[0].text(imps[i] + 0.004, k, f"{imps[i]:.3f}", va="center", fontsize=8.5)
    axes[0].set_xlim(0, max(imps) * 1.18)
    axes[0].set_title("Random Forest Feature Importance", fontweight="bold")
    axes[0].set_xlabel("Importance")

    im = axes[1].imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    axes[1].set_xticks(range(len(ALL_NUM_COLS))); axes[1].set_xticklabels(ALL_NUM_COLS, rotation=38, ha="right", fontsize=7.5)
    axes[1].set_yticks(range(len(ALL_NUM_COLS))); axes[1].set_yticklabels(ALL_NUM_COLS, fontsize=7.5)
    axes[1].set_title("Feature Correlation Matrix", fontweight="bold")
    axes[1].grid(False)
    for i in range(corr.shape[0]):
        for j in range(corr.shape[1]):
            axes[1].text(j, i, f"{corr[i, j]:.1f}", ha="center", va="center",
                         color="white" if abs(corr[i, j]) > 0.6 else "#111111", fontsize=6.5)
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
    fig.tight_layout(); fig.savefig(cfg.REPORTS_DIR / "08_feature_importance_and_correlation.png"); plt.close(fig)

    if real_summary:
        tags = list(real_summary.keys())
        fig, axes = plt.subplots(1, len(tags), figsize=(5.2 * len(tags), 4.6), dpi=180)
        if len(tags) == 1:
            axes = [axes]
        for ax, tag in zip(axes, tags):
            info = real_summary[tag]
            dist = info["predicted_distribution"]
            xs = list(dist.keys()); ys = list(dist.values())
            ax.bar(xs, ys, color="#10b981" if "steady" in tag or tag == "real" else "#f59e0b")
            for xi, yi in zip(xs, ys):
                ax.text(xi, yi, f"{yi:,}", ha="center", va="bottom", fontsize=8.5)
            ax.set_title(f"{tag}\n(n={info['samples']:,}) | Exp: {info['expected_class']} | Match: {info['accuracy']*100:.2f}%", fontweight="bold", fontsize=9.5)
            ax.set_ylabel("Predicted Windows"); ax.tick_params(axis="x", rotation=25)
        fig.suptitle("Out-of-Sample Real & Hybrid Hardware Validation (Excluded from Training)", fontsize=12, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.92])
        fig.savefig(cfg.REPORTS_DIR / "09_real_hardware_validation.png"); plt.close(fig)
    else:
        fig, ax = plt.subplots(figsize=(8, 4.5), dpi=160)
        ax.text(0.5, 0.5, "No real/hybrid hardware holdout rows found yet.\nRun collect_data.py or copy sensor_logs/*.jsonl and re-run train_model.py.",
                ha="center", va="center", fontsize=11)
        ax.axis("off")
        fig.savefig(cfg.REPORTS_DIR / "09_real_hardware_validation.png"); plt.close(fig)

    with (cfg.REPORTS_DIR / "confusion_matrix_8class.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["actual\\pred"] + class_names)
        for i, name in enumerate(class_names):
            w.writerow([name] + [int(v) for v in cm8[i]])

    with (cfg.REPORTS_DIR / "confusion_matrix_binary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["actual\\pred", "POSITIVE", "ALERT"])
        w.writerow(["POSITIVE", int(cm2[0, 0]), int(cm2[0, 1])])
        w.writerow(["ALERT", int(cm2[1, 0]), int(cm2[1, 1])])

    with (cfg.REPORTS_DIR / "classification_report.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["class", "precision", "recall", "f1_score", "support"])
        for k, v in rep_dict.items():
            if isinstance(v, dict):
                w.writerow([k, round(v["precision"], 5), round(v["recall"], 5), round(v["f1-score"], 5), v["support"]])

    full_txt = (
        f"=== {cfg.BRAND_NAME.upper()} 8-STATE PRESENTATION & BIOMETRIC MODEL REPORT ===\n"
        f"Note: 8-class test metrics are on held-out SYNTHETIC test rows (n={len(y_test):,}).\n"
        f"Real/hybrid hardware rows (n={len(real_y):,}) were held out strictly for separate validation.\n\n"
        f"Accuracy             : {acc:.4f} ({acc*100:.2f}%)\n"
        f"Macro F1             : {macro_f1:.4f}\n"
        f"Weighted F1          : {weighted_f1:.4f}\n"
        f"Macro Precision      : {macro_prec:.4f}\n"
        f"Macro Recall         : {macro_rec:.4f}\n"
        f"Macro ROC-AUC        : {macro_auc:.4f}\n"
        f"Test Log-Loss        : {val_ll:.5f}\n"
        f"Binary Brier         : {brier:.5f}\n"
        f"Fast-Forest Latency  : {fast_latency_ms:.4f} ms/sample (sklearn wrapper: {sk_latency_ms:.3f} ms)\n\n"
        "--- 8-Class Classification Report ---\n" + rep_txt +
        "\n--- Binary Report (POSITIVE vs ALERT) ---\n" + bin_rep_txt +
        "\n--- Real/Hybrid Hardware Holdout ---\n" + json.dumps(real_summary, indent=2) + "\n"
    )
    (cfg.REPORTS_DIR / "classification_report.txt").write_text(full_txt, encoding="utf-8")

    summary = {
        "model_type": "RandomForestClassifier (80 trees, max_depth=10, min_samples_leaf=20) + Fast-Forest Runner",
        "features": MODEL_FEATS,
        "dataset_note": "Trained/tested on synthetic 8-state benchmark; real & hybrid rows held out separately.",
        "synthetic_train_rows": int(len(y_train)),
        "synthetic_test_rows": int(len(y_test)),
        "fast_inference_ms": fast_latency_ms,
        "sklearn_inference_ms": sk_latency_ms,
        "metrics_8class": {
            "accuracy": round(acc, 5), "macro_f1": round(macro_f1, 5), "weighted_f1": round(weighted_f1, 5),
            "macro_precision": round(macro_prec, 5), "macro_recall": round(macro_rec, 5),
            "macro_roc_auc": round(macro_auc, 5), "log_loss": round(val_ll, 5),
        },
        "metrics_binary": {
            "accuracy": round(b_acc, 5), "precision": round(b_prec, 5), "recall": round(b_rec, 5),
            "f1": round(b_f1, 5), "macro_f1": round(b_macro_f1, 5), "brier_score": round(brier, 5),
        },
        "real_hardware_holdout": real_summary,
        "feature_importances": {f: round(float(v), 5) for f, v in zip(MODEL_FEATS, clf.feature_importances_)},
        "calibration_baseline": cal,
        "runtime_seconds": round(time.time() - t0, 1),
    }
    (cfg.REPORTS_DIR / "metrics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    joblib.dump({
        "model": clf,
        "fast_forest": fast_forest,
        "fast_forest_py": str(ff_path),
        "features": MODEL_FEATS,
        "classes": CLASSES,
        "class_names": class_names,
        "short_names": SHORT,
        "calibration": cal,
        "metadata": meta,
        "summary": summary,
    }, cfg.MODEL_PATH, compress=3)

    saved_files = sorted(p.name for p in cfg.REPORTS_DIR.iterdir() if p.is_file() and p.suffix != ".zip")
    print("\n================ TRAINING COMPLETE ================")
    print(f"Runtime             : {summary['runtime_seconds']}s")
    print(f"8-Class Acc         : {acc*100:.2f}% | Macro F1: {macro_f1:.4f} | ROC-AUC: {macro_auc:.4f}")
    print(f"Binary Acc          : {b_acc*100:.2f}% | Macro F1: {b_macro_f1:.4f} | Brier: {brier:.5f}")
    print(f"Fast-Forest Latency : {fast_latency_ms:.4f} ms / sample (sklearn: {sk_latency_ms:.3f} ms)")
    print(f"Real Holdout        : {real_summary}")
    print(f"Model saved         : {cfg.MODEL_PATH} ({cfg.MODEL_PATH.stat().st_size / (1024*1024):.2f} MB)")
    print(f"Reports dir         : {cfg.REPORTS_DIR} ({len(saved_files)} files)")
    for fn in saved_files:
        print(f"  - {fn}")
    print("===================================================\n")


if __name__ == "__main__":
    main()
