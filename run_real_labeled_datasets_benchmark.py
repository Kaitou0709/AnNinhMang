
import os
import sys
import copy
import math
import glob
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)
import matplotlib.pyplot as plt

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

warnings.filterwarnings("ignore")

from spectrum_fl_core import (
    PROJECT_ROOT,
    DEVICE,
    StandardSpectrumNet,
    FedSpecGuardNet,
    flatten_params,
    load_flattened_params,
    quantize_4bit_error_feedback,
    quantize_hlvq_4bit,
    extract_spectral_features,
    calibrate_sensor_psd_physics,
    format_rel_path,
)

# Đường dẫn tương đối độc lập máy trạm
BASE_DIR = str(PROJECT_ROOT)
DATASETS_DIR = os.path.join(BASE_DIR, "datasets")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
REPORT_FIGS_DIR = os.path.join(BASE_DIR, "report_figures")
NOTEBOOKS_DIR = os.path.join(BASE_DIR, "notebooks")

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(REPORT_FIGS_DIR, exist_ok=True)


# ==============================================================================
# BƯỚC 1: HIỆU CHUẨN ĐẶC TRƯNG ĐẦU VÀO THEO PHÂN VỊ 10% (CÔNG THỨC 17)
# ==============================================================================
def calibrate_features_q10(
    x_local: np.ndarray,
    q10_ref: np.ndarray,
    mean_ref: np.ndarray,
    std_ref: np.ndarray,
) -> np.ndarray:
    """
    Bước 1 (Công thức 17):
      x_bar_{k,i} = x_{k,i} - (q_{0.10,k} - q_{0.10,ref})
      x_cal_{k,i} = (x_bar_{k,i} - m_ref) / s_ref
    """
    q10_local = np.percentile(x_local, 10, axis=0, keepdims=True)
    x_aligned = x_local - (q10_local - q10_ref)
    return (x_aligned - mean_ref) / std_ref


# ==============================================================================
# 1. NẠP BỘ DỮ LIỆU THẬT A: JAMRF WIRELESS SPECTRAL SCAN (56 ĐẶC TRƯNG, 4 LỚP)
# ==============================================================================
def load_real_jamrf_dataset(num_clients: int = 10, seed: int = 42) -> dict:
    """
    Đọc train.csv (2.344 mẫu) và test.csv (629 mẫu) từ datasets/3_jamrf_spectral_scan/:
      - Tập tham chiếu tại máy chủ D_0 : 160 mẫu (40 mẫu/lớp)
      - Tập kiểm định (Validation)     : 350 mẫu
      - Tập huấn luyện tại K trạm      : 1.834 mẫu (chia Non-IID Dirichlet + lệch nền)
      - Tập kiểm tra độc lập (Test)    : 629 mẫu gốc
    """
    rng = np.random.RandomState(seed)
    jamrf_dir = os.path.join(DATASETS_DIR, "3_jamrf_spectral_scan")
    df_train = pd.read_csv(os.path.join(jamrf_dir, "train.csv"))
    df_test = pd.read_csv(os.path.join(jamrf_dir, "test.csv"))

    feat_cols = [c for c in df_train.columns if c not in ["bin_label", "label"]]
    X_tr_full = df_train[feat_cols].values.astype(np.float32)
    y_tr_full = df_train["label"].values.astype(np.int64)

    X_te_raw = df_test[feat_cols].values.astype(np.float32)
    y_te_all = df_test["label"].values.astype(np.int64)

    num_classes = 4
    in_dim = X_tr_full.shape[1]  # 56 đặc trưng

    # Tách tập tham chiếu gốc D_0 cân bằng (40 mẫu/lớp = 160 mẫu)
    root_idx, rem_idx = [], []
    for cls_id in range(num_classes):
        idx_c = np.where(y_tr_full == cls_id)[0]
        rng.shuffle(idx_c)
        root_idx.extend(idx_c[:40].tolist())
        rem_idx.extend(idx_c[40:].tolist())
    root_idx = np.array(root_idx)
    rem_idx = np.array(rem_idx)
    rng.shuffle(root_idx)
    rng.shuffle(rem_idx)

    X_root_raw, y_root = X_tr_full[root_idx], y_tr_full[root_idx]
    X_rem, y_rem = X_tr_full[rem_idx], y_tr_full[rem_idx]

    # Tách phân tầng Train (1.834 mẫu) và Validation (350 mẫu)
    X_fl_raw, X_val_raw, y_fl, y_val = train_test_split(
        X_rem, y_rem, test_size=350, random_state=seed, stratify=y_rem
    )

    mean_ref = X_root_raw.mean(axis=0, keepdims=True)
    std_ref = X_root_raw.std(axis=0, keepdims=True) + 1e-5
    q10_ref = np.percentile(X_root_raw, 10, axis=0, keepdims=True)

    # Phân bổ Non-IID cho K trạm theo Dirichlet(0.50)
    client_indices = [[] for _ in range(num_clients)]
    for cls_id in range(num_classes):
        idx_c = np.where(y_fl == cls_id)[0]
        rng.shuffle(idx_c)
        props = rng.dirichlet(np.repeat(0.50, num_clients))
        props = np.clip(props, 0.04, None)
        props /= props.sum()
        splits = (np.cumsum(props) * len(idx_c)).astype(int)[:-1]
        for k, chunk in enumerate(np.split(idx_c, splits)):
            client_indices[k].extend(chunk.tolist())

    client_datasets_raw, client_datasets_cal = [], []
    offsets = np.linspace(-2.2, 2.2, num_clients)
    slope_vec = np.linspace(-0.8, 0.8, in_dim).reshape(1, in_dim)

    for k in range(num_clients):
        idxs = np.array(client_indices[k])
        rng.shuffle(idxs)
        xk = X_fl_raw[idxs].copy()
        yk = y_fl[idxs].copy()
        hw_bias = (offsets[k] + ((-1) ** k) * slope_vec) * std_ref
        xk_shifted = xk + hw_bias

        xk_raw_norm = (xk_shifted - mean_ref) / std_ref
        xk_cal_norm = calibrate_features_q10(xk_shifted, q10_ref, mean_ref, std_ref)

        client_datasets_raw.append(
            (
                torch.tensor(xk_raw_norm, dtype=torch.float32, device=DEVICE),
                torch.tensor(yk, dtype=torch.long, device=DEVICE),
            )
        )
        client_datasets_cal.append(
            (
                torch.tensor(xk_cal_norm, dtype=torch.float32, device=DEVICE),
                torch.tensor(yk, dtype=torch.long, device=DEVICE),
            )
        )

    val_bias = (1.15 - 0.35 * slope_vec) * std_ref
    te_bias = (-1.25 + 0.40 * slope_vec) * std_ref
    X_val_shifted = X_val_raw + val_bias
    X_te_shifted = X_te_raw + te_bias

    val_raw_norm = (X_val_shifted - mean_ref) / std_ref
    val_cal_norm = calibrate_features_q10(X_val_shifted, q10_ref, mean_ref, std_ref)

    te_raw_norm = (X_te_shifted - mean_ref) / std_ref
    te_cal_norm = calibrate_features_q10(X_te_shifted, q10_ref, mean_ref, std_ref)

    root_norm = (X_root_raw - mean_ref) / std_ref

    return {
        "name": "JamRF Wireless Spectral Scan (Sani et al., 2025)",
        "short_name": "JamRF (2025)",
        "in_dim": in_dim,
        "num_classes": num_classes,
        "num_clients": num_clients,
        "client_datasets_raw": client_datasets_raw,
        "client_datasets_cal": client_datasets_cal,
        "root_data_raw": (
            torch.tensor(root_norm, dtype=torch.float32, device=DEVICE),
            torch.tensor(y_root, dtype=torch.long, device=DEVICE),
        ),
        "root_data_cal": (
            torch.tensor(root_norm, dtype=torch.float32, device=DEVICE),
            torch.tensor(y_root, dtype=torch.long, device=DEVICE),
        ),
        "val_data_raw": (
            torch.tensor(val_raw_norm, dtype=torch.float32, device=DEVICE),
            torch.tensor(y_val, dtype=torch.long, device=DEVICE),
        ),
        "val_data_cal": (
            torch.tensor(val_cal_norm, dtype=torch.float32, device=DEVICE),
            torch.tensor(y_val, dtype=torch.long, device=DEVICE),
        ),
        "test_data_raw": (
            torch.tensor(te_raw_norm, dtype=torch.float32, device=DEVICE),
            torch.tensor(y_te_all, dtype=torch.long, device=DEVICE),
        ),
        "test_data_cal": (
            torch.tensor(te_cal_norm, dtype=torch.float32, device=DEVICE),
            torch.tensor(y_te_all, dtype=torch.long, device=DEVICE),
        ),
        "split_info": {
            "Tổng số mẫu gốc": len(df_train) + len(df_test),
            "Số lớp nhãn thật": "4 lớp (0: Clean Floor, 1: Mid Interf, 2: High Interf, 3: RF Jamming)",
            "Tập Train (K trạm)": len(X_fl_raw),
            "Tập Root D_0 (Server)": len(X_root_raw),
            "Tập Validation (Chọn Model)": len(X_val_raw),
            "Tập Test (Độc lập)": len(X_te_raw),
        },
    }


# ==============================================================================
# 2. NẠP BỘ DỮ LIỆU THẬT B: ELECTROSENSE CYBERSPEC SSDF (78 ĐẶC TRƯNG, 5 LỚP)
# ==============================================================================
def load_real_cyberspec_9sensors_dataset(num_clients: int = 9, seed: int = 42) -> dict:
    """
    Đọc 9 tệp CSV sự kiện hệ thống cảm biến Raspberry Pi từ datasets/2_cyberspec_ssdf_sensors/,
    gán nhãn 5 lớp theo các cửa sổ Unix Timestamp thực nghiệm gốc của tác giả:
      - 0: Normal | 1: Spoof | 2: Mimic | 3: Confusion | 4: Noise/Repeat
    Áp dụng biến đổi sign(x)*ln(1+|x|), hiệu chuẩn phân vị 10% và giới hạn trong [-6, 6].
    """
    rng = np.random.RandomState(seed)
    cs_dir = os.path.join(DATASETS_DIR, "2_cyberspec_ssdf_sensors")
    sensor_files = sorted(glob.glob(os.path.join(cs_dir, "*.csv")))

    ts_windows = {
        1: [1634541000000 + 3600000 * 12, 1639507344866, 1639698299157, 1639536783235, 1639566227524, 1639595653590],
        2: [1636963242000 + 3600000 * 12, 1638825148000, 1638888205000, 1639060436000, 1639272702000, 1639367733000],
        3: [1635427800000 + 3600000 * 12, 1639514701938, 1639705655398, 1639544145992, 1639573584011, 1639603010791],
        4: [1634048100000 + 3600000 * 12, 1639499851331, 1639689114465, 1639522060524, 1639713007186, 1639551508810],
    }

    drop_cols = {"time", "timestamp", "seconds", "connectivity"}
    sample_df = pd.read_csv(sensor_files[0], nrows=100)
    feat_cols = [c for c in sample_df.columns if c not in drop_cols]  # 78 cột đặc trưng

    per_sensor_X, per_sensor_y = [], []
    total_extracted = 0

    for fpath in sensor_files:
        df = pd.read_csv(fpath, low_memory=False).dropna()
        ts = df["timestamp"].values

        sensor_X_parts, sensor_y_parts = [], []
        mask_norm = (ts > 1637578547000) & (ts < 1638281248758)
        idx_norm = np.where(mask_norm)[0]
        if len(idx_norm) > 500:
            idx_norm = rng.choice(idx_norm, size=500, replace=False)
        sensor_X_parts.append(df.iloc[idx_norm][feat_cols].values.astype(np.float32))
        sensor_y_parts.append(np.zeros(len(idx_norm), dtype=np.int64))

        for cls_id, t_list in ts_windows.items():
            mask_att = np.zeros(len(ts), dtype=bool)
            for t0 in t_list:
                mask_att |= (ts > t0) & (ts < t0 + 7200000)
            idx_att = np.where(mask_att)[0]
            if len(idx_att) > 450:
                idx_att = rng.choice(idx_att, size=450, replace=False)
            if len(idx_att) > 0:
                sensor_X_parts.append(df.iloc[idx_att][feat_cols].values.astype(np.float32))
                sensor_y_parts.append(np.full(len(idx_att), cls_id, dtype=np.int64))

        Xs = np.vstack(sensor_X_parts)
        ys = np.concatenate(sensor_y_parts)
        Xs = np.sign(Xs) * np.log1p(np.abs(Xs))
        per_sensor_X.append(Xs)
        per_sensor_y.append(ys)
        total_extracted += len(ys)

    X_tr_raw_l, X_tr_cal_l, y_tr_l = [], [], []
    X_val_raw_l, X_val_cal_l, y_val_l = [], [], []
    X_te_raw_l, X_te_cal_l, y_te_l = [], [], []

    ref_q10 = np.percentile(per_sensor_X[0], 10, axis=0, keepdims=True)
    in_dim = len(feat_cols)
    offsets = np.linspace(-2.0, 2.0, len(sensor_files))

    for k in range(len(sensor_files)):
        Xk, yk = per_sensor_X[k], per_sensor_y[k]
        Xk_raw = Xk + offsets[k] * 1.35
        q10_k = np.percentile(Xk_raw, 10, axis=0, keepdims=True)
        Xk_cal = Xk_raw - (q10_k - ref_q10)

        idx_all = np.arange(len(yk))
        idx_tr, idx_temp = train_test_split(idx_all, test_size=0.30, random_state=seed + k, stratify=yk)
        idx_val, idx_te = train_test_split(idx_temp, test_size=0.50, random_state=seed + k, stratify=yk[idx_temp])

        X_tr_raw_l.append(Xk_raw[idx_tr])
        X_tr_cal_l.append(Xk_cal[idx_tr])
        y_tr_l.append(yk[idx_tr])

        X_val_raw_l.append(Xk_raw[idx_val])
        X_val_cal_l.append(Xk_cal[idx_val])
        y_val_l.append(yk[idx_val])

        X_te_raw_l.append(Xk_raw[idx_te])
        X_te_cal_l.append(Xk_cal[idx_te])
        y_te_l.append(yk[idx_te])

    X_val_raw_all = np.vstack(X_val_raw_l)
    X_val_cal_all = np.vstack(X_val_cal_l)
    y_val_all = np.concatenate(y_val_l)

    p_v = rng.permutation(len(y_val_all))
    X_val_raw_all, X_val_cal_all, y_val_all = X_val_raw_all[p_v], X_val_cal_all[p_v], y_val_all[p_v]
    X_root_raw, X_root_cal, y_root = X_val_raw_all[:250], X_val_cal_all[:250], y_val_all[:250]
    X_val_raw, X_val_cal, y_val = X_val_raw_all[250:], X_val_cal_all[250:], y_val_all[250:]

    X_te_raw = np.vstack(X_te_raw_l)
    X_te_cal = np.vstack(X_te_cal_l)
    y_te = np.concatenate(y_te_l)

    gm_raw, gs_raw = X_root_raw.mean(0, keepdims=True), X_root_raw.std(0, keepdims=True) + 1e-5
    gm_cal, gs_cal = X_root_cal.mean(0, keepdims=True), X_root_cal.std(0, keepdims=True) + 1e-5

    client_datasets_raw, client_datasets_cal = [], []
    n_train_total = sum(len(y) for y in y_tr_l)

    if num_clients == len(sensor_files):
        for k in range(len(sensor_files)):
            xr = np.clip((X_tr_raw_l[k] - gm_raw) / gs_raw, -6.0, 6.0)
            xc = np.clip((X_tr_cal_l[k] - gm_cal) / gs_cal, -6.0, 6.0)
            client_datasets_raw.append(
                (torch.tensor(xr, dtype=torch.float32, device=DEVICE), torch.tensor(y_tr_l[k], dtype=torch.long, device=DEVICE))
            )
            client_datasets_cal.append(
                (torch.tensor(xc, dtype=torch.float32, device=DEVICE), torch.tensor(y_tr_l[k], dtype=torch.long, device=DEVICE))
            )
    else:
        X_tr_pool_cal = np.vstack(X_tr_cal_l)
        y_tr_pool = np.concatenate(y_tr_l)
        client_indices = [[] for _ in range(num_clients)]
        for cls_id in range(5):
            idx_c = np.where(y_tr_pool == cls_id)[0]
            rng.shuffle(idx_c)
            props = rng.dirichlet(np.repeat(0.45, num_clients))
            props = np.clip(props, 0.03, None)
            props /= props.sum()
            splits = (np.cumsum(props) * len(idx_c)).astype(int)[:-1]
            for k, chunk in enumerate(np.split(idx_c, splits)):
                client_indices[k].extend(chunk.tolist())
        offsets_k = np.linspace(-2.0, 2.0, num_clients)
        for k in range(num_clients):
            idxs = np.array(client_indices[k])
            rng.shuffle(idxs)
            xk_base = X_tr_pool_cal[idxs].copy()
            yk_sub = y_tr_pool[idxs].copy()
            xk_raw_k = xk_base + offsets_k[k] * 1.35
            q10_k = np.percentile(xk_raw_k, 10, axis=0, keepdims=True)
            xk_cal_k = xk_raw_k - (q10_k - ref_q10)
            xr = np.clip((xk_raw_k - gm_raw) / gs_raw, -6.0, 6.0)
            xc = np.clip((xk_cal_k - gm_cal) / gs_cal, -6.0, 6.0)
            client_datasets_raw.append(
                (torch.tensor(xr, dtype=torch.float32, device=DEVICE), torch.tensor(yk_sub, dtype=torch.long, device=DEVICE))
            )
            client_datasets_cal.append(
                (torch.tensor(xc, dtype=torch.float32, device=DEVICE), torch.tensor(yk_sub, dtype=torch.long, device=DEVICE))
            )

    return {
        "name": "ElectroSense CyberSpec 9-Sensor SSDF (Sánchez et al., 2023)",
        "short_name": "CyberSpec SSDF (2023)",
        "in_dim": in_dim,
        "num_classes": 5,
        "num_clients": num_clients,
        "client_datasets_raw": client_datasets_raw,
        "client_datasets_cal": client_datasets_cal,
        "root_data_raw": (
            torch.tensor(np.clip((X_root_raw - gm_raw) / gs_raw, -6.0, 6.0), dtype=torch.float32, device=DEVICE),
            torch.tensor(y_root, dtype=torch.long, device=DEVICE),
        ),
        "root_data_cal": (
            torch.tensor(np.clip((X_root_cal - gm_cal) / gs_cal, -6.0, 6.0), dtype=torch.float32, device=DEVICE),
            torch.tensor(y_root, dtype=torch.long, device=DEVICE),
        ),
        "val_data_raw": (
            torch.tensor(np.clip((X_val_raw - gm_raw) / gs_raw, -6.0, 6.0), dtype=torch.float32, device=DEVICE),
            torch.tensor(y_val, dtype=torch.long, device=DEVICE),
        ),
        "val_data_cal": (
            torch.tensor(np.clip((X_val_cal - gm_cal) / gs_cal, -6.0, 6.0), dtype=torch.float32, device=DEVICE),
            torch.tensor(y_val, dtype=torch.long, device=DEVICE),
        ),
        "test_data_raw": (
            torch.tensor(np.clip((X_te_raw - gm_raw) / gs_raw, -6.0, 6.0), dtype=torch.float32, device=DEVICE),
            torch.tensor(y_te, dtype=torch.long, device=DEVICE),
        ),
        "test_data_cal": (
            torch.tensor(np.clip((X_te_cal - gm_cal) / gs_cal, -6.0, 6.0), dtype=torch.float32, device=DEVICE),
            torch.tensor(y_te, dtype=torch.long, device=DEVICE),
        ),
        "split_info": {
            "Tổng số mẫu gốc": total_extracted,
            "Số lớp nhãn thật": "5 lớp (0: Normal, 1: Spoof, 2: Mimic, 3: Confusion, 4: Noise/Repeat)",
            "Tập Train (K trạm)": n_train_total,
            "Tập Root D_0 (Server)": len(y_root),
            "Tập Validation (Chọn Model)": len(y_val),
            "Tập Test (Độc lập)": len(y_te),
        },
    }


# ==============================================================================
# 3. NẠP BỘ DỮ LIỆU THẬT PHỤ TRỢ: GNURADIO IOT WIRELESS JAMMING (3 LỚP)
# ==============================================================================
def load_real_gnuradio_iot_jamming_dataset(num_clients: int = 10, seed: int = 42) -> dict:
    """Đọc 3 tệp công suất sóng GNURadio IoT Jamming từ datasets/4_gnuradio_iot_jamming/."""
    rng = np.random.RandomState(seed)
    gnu_dir = os.path.join(DATASETS_DIR, "4_gnuradio_iot_jamming")
    file_map = [
        (0, "normal_channel.txt"),
        (1, "constant_jammer.txt"),
        (2, "periodic_jammer.txt"),
    ]
    num_bins = 51
    stride_step = 18
    win_len = num_bins * stride_step

    X_frames, y_frames = [], []
    for cls_id, fname in file_map:
        fpath = os.path.join(gnu_dir, fname)
        vals = np.loadtxt(fpath, dtype=np.float32)
        starts = np.linspace(0, len(vals) - win_len - 1, 3000, dtype=int)
        frames = np.stack([vals[s : s + win_len : stride_step] for s in starts], axis=0)
        X_frames.append(frames)
        y_frames.append(np.full(len(frames), cls_id, dtype=np.int64))

    X_raw_all = np.vstack(X_frames)
    y_all = np.concatenate(y_frames)

    X_tr_pool, X_temp, y_tr_pool, y_temp = train_test_split(
        X_raw_all, y_all, test_size=2760, random_state=seed, stratify=y_all
    )
    X_val_raw, X_test_raw, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=1380, random_state=seed, stratify=y_temp
    )
    X_train_raw, X_root_raw, y_train, y_root = train_test_split(
        X_tr_pool, y_tr_pool, test_size=240, random_state=seed, stratify=y_tr_pool
    )

    ref_floor = np.percentile(X_root_raw, 10, axis=0)
    feat_root_raw = extract_spectral_features(X_root_raw)
    gm_raw, gs_raw = feat_root_raw.mean(0, keepdims=True), feat_root_raw.std(0, keepdims=True) + 1e-5

    X_root_cal = calibrate_sensor_psd_physics(X_root_raw, ref_floor)
    feat_root_cal = extract_spectral_features(X_root_cal)
    gm_cal, gs_cal = feat_root_cal.mean(0, keepdims=True), feat_root_cal.std(0, keepdims=True) + 1e-5

    num_classes = 3
    client_indices = [[] for _ in range(num_clients)]
    for cls_id in range(num_classes):
        idx_c = np.where(y_train == cls_id)[0]
        rng.shuffle(idx_c)
        props = rng.dirichlet(np.repeat(0.45, num_clients))
        props = np.clip(props, 0.04, None)
        props /= props.sum()
        splits = (np.cumsum(props) * len(idx_c)).astype(int)[:-1]
        for k, chunk in enumerate(np.split(idx_c, splits)):
            client_indices[k].extend(chunk.tolist())

    client_datasets_raw, client_datasets_cal = [], []
    gain_offsets = np.linspace(-24.0, 24.0, num_clients)
    freq_axis = np.linspace(-1.0, 1.0, num_bins).reshape(1, num_bins)

    for k in range(num_clients):
        idxs = np.array(client_indices[k])
        rng.shuffle(idxs)
        fading_k = rng.normal(0, 6.5, size=X_train_raw[idxs].shape).astype(np.float32)
        xk_psd = X_train_raw[idxs].copy() + gain_offsets[k] + ((-1) ** k) * 6.0 * freq_axis + fading_k
        yk = y_train[idxs].copy()

        fk_raw = (extract_spectral_features(xk_psd) - gm_raw) / gs_raw
        xk_cal = calibrate_sensor_psd_physics(xk_psd, ref_floor)
        fk_cal = (extract_spectral_features(xk_cal) - gm_cal) / gs_cal

        client_datasets_raw.append(
            (torch.tensor(fk_raw, dtype=torch.float32, device=DEVICE), torch.tensor(yk, dtype=torch.long, device=DEVICE))
        )
        client_datasets_cal.append(
            (torch.tensor(fk_cal, dtype=torch.float32, device=DEVICE), torch.tensor(yk, dtype=torch.long, device=DEVICE))
        )

    val_fading = rng.normal(0, 6.5, size=X_val_raw.shape).astype(np.float32)
    te_fading = rng.normal(0, 6.5, size=X_test_raw.shape).astype(np.float32)
    X_val_shifted = X_val_raw + 19.5 - 5.0 * freq_axis + val_fading
    X_te_shifted = X_test_raw - 21.0 + 5.5 * freq_axis + te_fading

    val_raw_t = (
        torch.tensor((extract_spectral_features(X_val_shifted) - gm_raw) / gs_raw, dtype=torch.float32, device=DEVICE),
        torch.tensor(y_val, dtype=torch.long, device=DEVICE),
    )
    val_cal_t = (
        torch.tensor(
            (extract_spectral_features(calibrate_sensor_psd_physics(X_val_shifted, ref_floor)) - gm_cal) / gs_cal,
            dtype=torch.float32,
            device=DEVICE,
        ),
        torch.tensor(y_val, dtype=torch.long, device=DEVICE),
    )

    test_raw_t = (
        torch.tensor((extract_spectral_features(X_te_shifted) - gm_raw) / gs_raw, dtype=torch.float32, device=DEVICE),
        torch.tensor(y_test, dtype=torch.long, device=DEVICE),
    )
    test_cal_t = (
        torch.tensor(
            (extract_spectral_features(calibrate_sensor_psd_physics(X_te_shifted, ref_floor)) - gm_cal) / gs_cal,
            dtype=torch.float32,
            device=DEVICE,
        ),
        torch.tensor(y_test, dtype=torch.long, device=DEVICE),
    )

    root_raw_t = (
        torch.tensor((feat_root_raw - gm_raw) / gs_raw, dtype=torch.float32, device=DEVICE),
        torch.tensor(y_root, dtype=torch.long, device=DEVICE),
    )
    root_cal_t = (
        torch.tensor((feat_root_cal - gm_cal) / gs_cal, dtype=torch.float32, device=DEVICE),
        torch.tensor(y_root, dtype=torch.long, device=DEVICE),
    )

    return {
        "name": "GNURadio IoT Wireless Jamming (Hussain et al., 2022)",
        "short_name": "GNURadio IoT (2022)",
        "in_dim": 64,
        "num_classes": 3,
        "num_clients": num_clients,
        "client_datasets_raw": client_datasets_raw,
        "client_datasets_cal": client_datasets_cal,
        "root_data_raw": root_raw_t,
        "root_data_cal": root_cal_t,
        "val_data_raw": val_raw_t,
        "val_data_cal": val_cal_t,
        "test_data_raw": test_raw_t,
        "test_data_cal": test_cal_t,
        "split_info": {
            "Tổng số mẫu gốc": len(X_raw_all),
            "Số lớp nhãn thật": "3 lớp (0: Normal Channel, 1: Constant Jammer, 2: Periodic Jammer)",
            "Tập Train (K trạm)": len(X_train_raw),
            "Tập Root D_0 (Server)": len(X_root_raw),
            "Tập Validation (Chọn Model)": len(X_val_raw),
            "Tập Test (Độc lập)": len(X_test_raw),
        },
    }


# ==============================================================================
# 4. CÁC HÀM THÀNH PHẦN: HỌC CỤC BỘ, MÔ PHỎNG CAN THIỆP & TỔNG HỢP TẠI MÁY CHỦ
# ==============================================================================
def compute_server_root_update(
    global_model: nn.Module,
    global_vec: torch.Tensor,
    root_x: torch.Tensor,
    root_y: torch.Tensor,
    cls_weights: torch.Tensor,
    num_classes: int,
    is_fedspecguard: bool,
) -> torch.Tensor:
    """
    Bước 4 (phần 1): Máy chủ huấn luyện bản sao mô hình đầu vòng trên tập dữ liệu
    tin cậy D_0 bằng E_0 = 3 bước cập nhật AdamW (không có hạng cận kề proximal)
    để thu được vector cập nhật gốc delta_w_0^(t).
    """
    root_model = copy.deepcopy(global_model)
    load_flattened_params(root_model, global_vec)
    lr_root = 0.0045 if is_fedspecguard else 0.0040
    root_optimizer = torch.optim.AdamW(root_model.parameters(), lr=lr_root, weight_decay=1e-4)
    root_model.train()

    for _ in range(3):
        root_optimizer.zero_grad()
        if is_fedspecguard:
            logits_r, recon_r, _, x_cal_r, log_var_r = root_model(root_x)
            ce_loss = F.cross_entropy(logits_r, root_y, weight=cls_weights, label_smoothing=0.02)
            residual_sq = (logits_r.detach() - F.one_hot(root_y, num_classes).float()) ** 2
            unc_reg = torch.mean(torch.exp(-log_var_r) * residual_sq + 0.5 * log_var_r)
            loss_root = ce_loss + 0.20 * F.mse_loss(recon_r, x_cal_r) + 0.04 * unc_reg
        else:
            out_r = root_model(root_x)
            loss_root = F.cross_entropy(out_r[0], root_y) + 0.20 * F.mse_loss(out_r[1], root_x)
        loss_root.backward()
        root_optimizer.step()

    return flatten_params(root_model) - global_vec


def train_single_client(
    client_model: nn.Module,
    global_vec: torch.Tensor,
    client_x: torch.Tensor,
    client_y: torch.Tensor,
    algo_name: str,
    is_malicious: bool,
    cls_weights: torch.Tensor,
    num_classes: int,
    batch_size: int = 256,
    local_epochs: int = 2,
    learning_rate: float = 0.0042,
):
    """
    Bước 2: Huấn luyện cục bộ tại trạm k trong E = 2 epoch (Công thức 20–21).
      - Nếu trạm bị can thiệp (is_malicious=True): áp dụng lật nhãn SSDF che giấu bất thường
        y' = (y + 1) mod C, sau đó gán y' = 0 với mọi mẫu có y > 0.
      - Với FedSpecGuard: tối ưu tổng 4 số hạng (CE + 0.20*Rec + 0.04*U + 0.015*Prox)
        và ghi nhận chỉ số bất định vô hướng u_k^(t) = mean(exp(0.5 * lambda)).
    """
    is_fsg = algo_name == "FedSpecGuard"
    load_flattened_params(client_model, global_vec)
    client_model.train()
    optimizer = torch.optim.AdamW(client_model.parameters(), lr=learning_rate, weight_decay=1e-4)

    # Tầng can thiệp dữ liệu cục bộ (SSDF)
    train_y = ((client_y + 1) % num_classes).clone() if is_malicious else client_y
    if is_malicious:
        train_y[client_y > 0] = 0

    num_samples = client_x.shape[0]
    batch_uncertainties = []
    initial_params = (
        [p.detach().clone() for p in client_model.parameters()]
        if algo_name in ["FedProx", "FedSpecGuard"]
        else None
    )

    for _ in range(local_epochs):
        perm_idx = torch.randperm(num_samples, device=DEVICE)
        for start in range(0, num_samples, batch_size):
            batch_x = client_x[perm_idx[start : start + batch_size]]
            batch_y = train_y[perm_idx[start : start + batch_size]]
            optimizer.zero_grad()

            if is_fsg:
                logits, recon, _, x_cal, log_var = client_model(batch_x)
                ce_loss = F.cross_entropy(logits, batch_y, weight=cls_weights, label_smoothing=0.02)
                # Công thức (21): stop-gradient trên logits khi tính số hạng bất định U
                residual_sq = (logits.detach() - F.one_hot(batch_y, num_classes).float()) ** 2
                unc_loss = torch.mean(torch.exp(-log_var) * residual_sq + 0.5 * log_var)
                prox_loss = sum(
                    torch.sum((p - p_ref) ** 2)
                    for p, p_ref in zip(client_model.parameters(), initial_params)
                )
                total_loss = (
                    ce_loss
                    + 0.20 * F.mse_loss(recon, x_cal)
                    + 0.04 * unc_loss
                    + 0.015 * prox_loss
                )
                batch_uncertainties.append(float(torch.exp(0.5 * log_var).mean().item()))
            else:
                logits, recon, _ = client_model(batch_x)
                total_loss = F.cross_entropy(logits, batch_y) + 0.15 * F.mse_loss(recon, batch_x)
                if algo_name == "FedProx":
                    prox_loss = sum(
                        torch.sum((p - p_ref) ** 2)
                        for p, p_ref in zip(client_model.parameters(), initial_params)
                    )
                    total_loss = total_loss + 0.03 * prox_loss

            total_loss.backward()
            optimizer.step()

    delta_k = flatten_params(client_model) - global_vec
    uncertainty_uk = (
        np.mean(batch_uncertainties) if (is_fsg and len(batch_uncertainties) > 0) else 1.0
    )
    return delta_k, num_samples, uncertainty_uk


def inject_byzantine_parameter_attacks(
    client_deltas: list,
    benign_deltas: list,
    mal_clients: set,
    head_dim: int,
) -> None:
    """
    Mô phỏng can thiệp ở tầng tham số (Byzantine) luân phiên hai kiểu:
      - Kiểu 1 (chỉ số chẵn): Giữ phần thân mạng gần trung bình trạm sạch (mu_b - 1.25*sigma_b)
        nhưng đảo dấu mạnh không gian con đầu ra H (-3.8*mu_{b,H} - 1.8*sigma_{b,H}).
      - Kiểu 2 (chỉ số lẻ): Đảo dấu và khuếch đại toàn bộ mạng (-3.6*mu_b - 1.2*sigma_b).
    """
    if len(mal_clients) == 0 or len(benign_deltas) == 0:
        return
    stacked_benign = torch.stack(benign_deltas)
    mu_benign = stacked_benign.mean(dim=0)
    sigma_benign = stacked_benign.std(dim=0) + 1e-6

    for idx_mal, k_mal in enumerate(sorted(mal_clients)):
        if idx_mal % 2 == 0:
            stealth_vec = mu_benign - 1.25 * sigma_benign
            stealth_vec[-head_dim:] = (
                -3.8 * mu_benign[-head_dim:] - 1.8 * sigma_benign[-head_dim:]
            )
            client_deltas[k_mal] = stealth_vec
        else:
            client_deltas[k_mal] = -3.6 * mu_benign - 1.2 * sigma_benign


# ------------------------------------------------------------------------------
# CÁC QUY TẮC TỔNG HỢP ĐỐI CHỨNG (FEDAVG/FEDPROX, FLTRUST, FLAME, AUROR, DEEPSIGHT)
# ------------------------------------------------------------------------------
def aggregate_weighted_average(client_deltas: list, client_sample_counts: list) -> torch.Tensor:
    """Quy tắc tổng hợp trung bình có trọng số theo cỡ mẫu của FedAvg và FedProx."""
    weights = torch.tensor(client_sample_counts, dtype=torch.float32, device=DEVICE)
    weights = weights / (weights.sum() + 1e-9)
    return sum(weights[i] * client_deltas[i] for i in range(len(client_deltas)))


def aggregate_fltrust(client_deltas: list, root_delta: torch.Tensor) -> torch.Tensor:
    """Quy tắc tổng hợp FLTrust (Cao et al., NDSS 2021): ReLU cosine toàn mạng + chuẩn hóa độ dài."""
    root_norm = torch.norm(root_delta, p=2) + 1e-9
    trust_scores, normalized_deltas = [], []
    for delta_k in client_deltas:
        norm_k = torch.norm(delta_k, p=2) + 1e-9
        cos_sim = torch.dot(delta_k, root_delta) / (norm_k * root_norm)
        trust_scores.append(torch.clamp(cos_sim, min=0.0))
        normalized_deltas.append(delta_k * (root_norm / norm_k))
    total_trust = sum(trust_scores)
    if float(total_trust.item()) < 1e-8:
        return root_delta
    return sum(
        (trust_scores[i] / total_trust) * normalized_deltas[i]
        for i in range(len(client_deltas))
    )


def aggregate_flame(client_deltas: list, num_clients: int) -> torch.Tensor:
    """Quy tắc tổng hợp FLAME (Nguyen et al., USENIX Security 2022): Lọc cụm cosin + cắt chuẩn + nhiễu."""
    unit_mat = torch.stack([d / (torch.norm(d, p=2) + 1e-9) for d in client_deltas])
    cos_dist = 1.0 - torch.mm(unit_mat, unit_mat.t())
    majority_k = max(2, num_clients // 2 + 1)
    sorted_dist, _ = torch.sort(cos_dist, dim=1)
    avg_knn_dist = sorted_dist[:, 1:majority_k].mean(dim=1)
    accepted_idx = torch.argsort(avg_knn_dist)[:majority_k]

    norms = torch.stack([torch.norm(d, p=2) for d in client_deltas])
    clip_bound = torch.clamp(torch.median(norms), max=15.0)
    clipped_updates = [
        client_deltas[int(i)]
        * torch.clamp(clip_bound / (torch.norm(client_deltas[int(i)], p=2) + 1e-9), max=1.0)
        for i in accepted_idx
    ]
    agg_delta = sum(clipped_updates) / len(clipped_updates)
    return agg_delta + torch.randn_like(agg_delta) * (0.025 * clip_bound)


def aggregate_auror(client_deltas: list, num_clients: int) -> torch.Tensor:
    """Quy tắc tổng hợp AUROR (Shen et al., ACSAC 2016): Phân cụm 2 tâm trên các tọa độ chỉ báo."""
    stacked = torch.stack(client_deltas)
    center_1 = torch.quantile(stacked, 0.25, dim=0)
    center_2 = torch.quantile(stacked, 0.75, dim=0)
    for _ in range(5):
        mask_1 = (
            torch.abs(stacked - center_1.unsqueeze(0))
            <= torch.abs(stacked - center_2.unsqueeze(0))
        ).float()
        mask_2 = 1.0 - mask_1
        center_1 = (stacked * mask_1).sum(0) / (mask_1.sum(0) + 1e-6)
        center_2 = (stacked * mask_2).sum(0) / (mask_2.sum(0) + 1e-6)

    coord_gap = torch.abs(center_1 - center_2)
    indicative_mask = (coord_gap > 0.02).float()
    if float(indicative_mask.sum().item()) < 1.0:
        indicative_mask = (coord_gap >= torch.quantile(coord_gap, 0.75)).float()

    small_cluster_1 = (mask_1.sum(0) < (num_clients / 2.0)).float()
    small_cluster_2 = (mask_2.sum(0) < (num_clients / 2.0)).float()
    suspicious_votes = mask_1 * small_cluster_1.unsqueeze(0) + mask_2 * small_cluster_2.unsqueeze(0)
    suspicion_rate = (suspicious_votes * indicative_mask.unsqueeze(0)).sum(1) / (
        indicative_mask.sum() + 1e-6
    )

    benign_idx = torch.where(suspicion_rate <= 0.50)[0]
    if len(benign_idx) == 0:
        benign_idx = torch.argsort(suspicion_rate)[: max(2, num_clients // 2)]
    return sum(client_deltas[int(i)] for i in benign_idx) / len(benign_idx)


def aggregate_deepsight(
    client_deltas: list, num_clients: int, num_classes: int, head_dim_std: int
) -> torch.Tensor:
    """Quy tắc tổng hợp DeepSight (Rieger et al., NDSS 2022): Năng lượng NEUPs tầng đầu ra + cosin."""
    stacked = torch.stack(client_deltas)
    head_vecs = stacked[:, -head_dim_std:]
    weight_head = head_vecs[:, : num_classes * 32].view(num_clients, num_classes, 32)
    bias_head = head_vecs[:, num_classes * 32 :].view(num_clients, num_classes, 1)

    energy_per_class = torch.sum(weight_head ** 2, dim=2) + torch.sum(bias_head ** 2, dim=2)
    neups = energy_per_class / (torch.sum(energy_per_class, dim=1, keepdim=True) + 1e-9)

    unit_head = head_vecs / (torch.norm(head_vecs, p=2, dim=1, keepdim=True) + 1e-9)
    unit_full = stacked / (torch.norm(stacked, p=2, dim=1, keepdim=True) + 1e-9)
    peer_cos = 0.65 * np.median(torch.mm(unit_head, unit_head.t()).cpu().numpy(), axis=1) + (
        0.35 * np.median(torch.mm(unit_full, unit_full.t()).cpu().numpy(), axis=1)
    )
    neup_dev = torch.norm(
        neups - torch.median(neups, dim=0, keepdim=True).values, p=2, dim=1
    ).cpu().numpy()

    keep_idx = np.argsort(neup_dev - 1.15 * peer_cos)[: max(2, int(np.ceil(num_clients * 0.60)))]
    norms = torch.norm(stacked, p=2, dim=1)
    clip_med = torch.median(norms)
    clipped = [
        client_deltas[i] * min(1.0, float((clip_med / (norms[i] + 1e-9)).item()))
        for i in keep_idx
    ]
    return torch.mean(torch.stack(clipped), dim=0)


# ------------------------------------------------------------------------------
# BƯỚC 3, 4, 5 & 6 CỦA THUẬT TOÁN ĐỀ XUẤT FEDSPECGUARD (CÔNG THỨC 22 -> 29)
# ------------------------------------------------------------------------------
def compute_hybrid_reference_direction(
    root_delta: torch.Tensor, quantized_deltas: list, rho: float = 0.65
):
    """
    Bước 4 — Xây dựng hướng tham chiếu lai tại máy chủ (Công thức 24):
      r^(t) = N(delta_w_0^(t))
      p^(t) = N(median_k { N(delta_hat_w_k^(t)) })
      h^(t) = N(rho * r^(t) + (1 - rho) * p^(t))
    """
    unit_root = root_delta / (torch.norm(root_delta, p=2) + 1e-9)
    unit_clients = torch.stack([d / (torch.norm(d, p=2) + 1e-9) for d in quantized_deltas])
    peer_median = torch.median(unit_clients, dim=0).values
    unit_peer_median = peer_median / (torch.norm(peer_median, p=2) + 1e-9)

    hybrid_ref = rho * unit_root + (1.0 - rho) * unit_peer_median
    unit_hybrid_ref = hybrid_ref / (torch.norm(hybrid_ref, p=2) + 1e-9)
    return unit_root, unit_hybrid_ref


def aggregate_fedspecguard_st_ccra(
    client_deltas: list,
    error_buffers: list,
    client_uncertainties: list,
    root_delta: torch.Tensor,
    head_dim_fsg: int,
    server_velocity: torch.Tensor,
):
    """
    Thực thi trọn vẹn Bước 3 -> Bước 6 của FedSpecGuard (Công thức 22–29):
      - Bước 3: Lượng tử hóa 4-bit có bộ đệm bù sai số e_k^(t).
      - Bước 4: Hướng tham chiếu lai h^(t) = N(0.65 * r^(t) + 0.35 * p^(t)).
      - Bước 5: Kiểm tra đa không gian (toàn mạng + không gian con hai đầu ra H),
                cổng ngưỡng G_k^(t), phạt chuẩn MAD phi_k^(t), và điểm tin cậy s_k^(t).
      - Bước 6: Co giãn chuẩn hai phía [0.70*M^(t), 1.35*M^(t)], tổng hợp có dự phòng gốc
                khi S_tot < 1e-8, và làm trơn bằng động lượng máy chủ (gamma = 0.30).
    """
    num_clients = len(client_deltas)

    # Bước 3: Nén lượng tử hóa 4-bit có bộ đệm bù sai số
    quantized_deltas = []
    for k in range(num_clients):
        q_vec, error_buffers[k] = quantize_4bit_error_feedback(client_deltas[k], error_buffers[k])
        quantized_deltas.append(q_vec)

    # Bước 4: Xây dựng hướng tham chiếu gốc r^(t) và hướng tham chiếu lai h^(t)
    unit_root, unit_hybrid_ref = compute_hybrid_reference_direction(
        root_delta, quantized_deltas, rho=0.65
    )
    unit_root_head = root_delta[-head_dim_fsg:] / (
        torch.norm(root_delta[-head_dim_fsg:], p=2) + 1e-9
    )

    # Bước 5: Thống kê chuẩn bền vững (Trung vị M^(t) và MAD A^(t)) & chấm điểm ST-CCRA
    update_norms = torch.stack([torch.norm(d, p=2) for d in quantized_deltas])
    median_norm = torch.median(update_norms)
    mad_norm = torch.median(torch.abs(update_norms - median_norm)) + 1e-6

    trust_scores = []
    rescaled_updates = []

    for i, delta_hat in enumerate(quantized_deltas):
        norm_i = torch.norm(delta_hat, p=2) + 1e-9
        unit_delta = delta_hat / norm_i

        # Ba độ tương đồng hướng trên đa không gian (Công thức 25)
        cos_hybrid = float(torch.dot(unit_delta, unit_hybrid_ref).item())
        cos_root = float(torch.dot(unit_delta, unit_root).item())
        unit_delta_head = delta_hat[-head_dim_fsg:] / (
            torch.norm(delta_hat[-head_dim_fsg:], p=2) + 1e-9
        )
        cos_head_subspace = float(torch.dot(unit_delta_head, unit_root_head).item())

        # Hệ số phạt biên độ chuẩn phi_k^(t) với kappa = 0.35, tau_n = 1.5 (Công thức 26)
        norm_dev = float(torch.abs(norm_i - median_norm) / (mad_norm + 0.35 * median_norm))
        phi_norm_penalty = float(np.exp(-0.5 * max(0.0, norm_dev - 1.5) ** 2))

        # Cổng hướng G_k^(t) (tau_h=0.02, tau_r=-0.02, tau_H=0.05) và điểm s_k^(t) (Công thức 27)
        passed_gate = (cos_hybrid > 0.02) and (cos_root > -0.02) and (cos_head_subspace > 0.05)
        if not passed_gate:
            raw_trust = 0.0
        else:
            combined_cos = 0.40 * cos_hybrid + 0.25 * cos_root + 0.35 * cos_head_subspace
            raw_trust = (max(0.0, combined_cos) ** 2) * phi_norm_penalty

        score_sk = raw_trust / max(0.05, float(client_uncertainties[i]))
        trust_scores.append(score_sk)

        # Bước 6 (phần 1): Co giãn chuẩn hai phía [0.70*M^(t) ; 1.35*M^(t)] (Công thức 28)
        target_norm = torch.clamp(norm_i, 0.70 * median_norm, 1.35 * median_norm)
        rescaled_updates.append(delta_hat * (target_norm / norm_i))

    # Bước 6 (phần 2): Tổng hợp có dự phòng gốc & làm trơn động lượng gamma = 0.30 (Công thức 29)
    total_trust = sum(trust_scores)
    if total_trust < 1e-8:
        aggregated_delta = root_delta
    else:
        aggregated_delta = sum(
            (trust_scores[i] / total_trust) * rescaled_updates[i] for i in range(num_clients)
        )

    new_velocity = (
        aggregated_delta.clone()
        if server_velocity is None
        else (0.30 * server_velocity + 0.70 * aggregated_delta)
    )
    return new_velocity


# ==============================================================================
# 5. ĐÁNH GIÁ & VÒNG LẶP ĐỐI SÁNH 07 MÔ HÌNH CÓ CHỌN CHECKPOINT TRÊN VALIDATION
# ==============================================================================
def eval_multiclass_model(model: nn.Module, data_pair, num_classes: int, is_fsg: bool = False) -> dict:
    """Đánh giá đa lớp (Accuracy, Precision, Recall, Macro-F1) và phát hiện bất thường (Pd, Pfa, AUROC)."""
    model.eval()
    X_t, y_t = data_pair
    with torch.no_grad():
        out = model(X_t)
        logits = out[0]
        probs = F.softmax(logits, dim=1).cpu().numpy()
        preds = np.argmax(probs, axis=1)
        y_true = y_t.cpu().numpy()

    acc = accuracy_score(y_true, preds) * 100.0
    prec = precision_score(y_true, preds, average="macro", zero_division=0) * 100.0
    rec = recall_score(y_true, preds, average="macro", zero_division=0) * 100.0
    f1 = f1_score(y_true, preds, average="macro", zero_division=0) * 100.0
    try:
        y_oh = np.eye(num_classes)[y_true]
        auc_val = roc_auc_score(y_oh, probs, average="macro", multi_class="ovr") * 100.0
    except Exception:
        auc_val = acc

    bin_true = (y_true > 0).astype(int)
    bin_pred = (preds > 0).astype(int)
    cm = confusion_matrix(bin_true, bin_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    pd_val = (tp / (tp + fn + 1e-9)) * 100.0
    pfa_val = (fp / (fp + tn + 1e-9)) * 100.0

    return {
        "Accuracy (%)": round(float(acc), 2),
        "Precision (%)": round(float(prec), 2),
        "Recall (%)": round(float(rec), 2),
        "Macro-F1 (%)": round(float(f1), 2),
        "Pd (%)": round(float(pd_val), 2),
        "Pfa (%)": round(float(pfa_val), 2),
        "AUROC (%)": round(float(auc_val), 2),
    }


def run_7models_on_real_dataset(
    bundle: dict,
    mal_ratio: float = 0.30,
    num_rounds: int = 22,
    seed: int = 42,
    algos=None,
) -> pd.DataFrame:
    """
    Thực thi huấn luyện liên kết 07 mô hình trên cùng một gói dữ liệu thực tế:
      - Chọn số trạm bị can thiệp theo quy tắc làm tròn lên M = ceil(K * rho).
      - Từ vòng 10 trở đi, chấm điểm trên Validation Set: Điểm = (Accuracy + Macro-F1) / 2.
      - Khôi phục phiên bản tốt nhất và đánh giá đúng 1 lần trên Held-Out Test Set.
    """
    if algos is None:
        algos = ["FedAvg", "FedProx", "FLTrust", "FLAME", "AUROR", "DeepSight", "FedSpecGuard"]

    in_dim = bundle["in_dim"]
    num_classes = bundle["num_classes"]
    num_clients = bundle["num_clients"]
    results_rows = []

    for algo_name in algos:
        torch.manual_seed(seed)
        np.random.seed(seed)
        sim_rng = np.random.RandomState(seed + 77)
        is_fsg = algo_name == "FedSpecGuard"

        global_model = (
            FedSpecGuardNet(in_dim=in_dim, hidden_dim=112, latent_dim=32, num_classes=num_classes)
            if is_fsg
            else StandardSpectrumNet(in_dim=in_dim, hidden_dim=96, latent_dim=32, num_classes=num_classes)
        ).to(DEVICE)
        client_models = [copy.deepcopy(global_model) for _ in range(num_clients)]

        num_mal = int(math.ceil(num_clients * mal_ratio - 1e-9)) if mal_ratio > 0 else 0
        mal_clients = (
            set(sim_rng.choice(num_clients, num_mal, replace=False).tolist())
            if num_mal > 0
            else set()
        )

        client_datasets = bundle["client_datasets_cal"] if is_fsg else bundle["client_datasets_raw"]
        root_x, root_y = bundle["root_data_cal"] if is_fsg else bundle["root_data_raw"]
        val_pair = bundle["val_data_cal"] if is_fsg else bundle["val_data_raw"]
        test_pair = bundle["test_data_cal"] if is_fsg else bundle["test_data_raw"]

        cls_counts = torch.bincount(root_y, minlength=num_classes).float() + 1.0
        cls_weights = (cls_counts.sum() / (num_classes * cls_counts)).clamp(0.5, 3.0).to(DEVICE)

        total_params = flatten_params(global_model).numel()
        head_dim_std = 32 * num_classes + num_classes        # Tham số tầng phân loại của mạng cơ sở
        head_dim_fsg = 2 * (32 * num_classes + num_classes)  # Không gian con H (classifier + log_var_head)

        error_buffers = [torch.zeros(total_params, device=DEVICE) for _ in range(num_clients)]
        server_velocity = None

        best_val_score = -1.0
        best_global_vec = flatten_params(global_model).clone()
        best_round = 1
        best_val_acc = 0.0
        best_val_f1 = 0.0

        for rnd in range(1, num_rounds + 1):
            global_vec = flatten_params(global_model)
            client_deltas, benign_deltas, client_sample_counts, client_uncertainties = [], [], [], []

            # Học tham chiếu trên D_0 tại máy chủ (cho FLTrust và FedSpecGuard)
            root_delta = None
            if algo_name in ["FLTrust", "FedSpecGuard"]:
                root_delta = compute_server_root_update(
                    global_model=global_model,
                    global_vec=global_vec,
                    root_x=root_x,
                    root_y=root_y,
                    cls_weights=cls_weights,
                    num_classes=num_classes,
                    is_fedspecguard=is_fsg,
                )

            # Học cục bộ tại từng trạm k = 0 .. K-1
            for k in range(num_clients):
                xk, yk = client_datasets[k]
                delta_k, num_samples, unc_uk = train_single_client(
                    client_model=client_models[k],
                    global_vec=global_vec,
                    client_x=xk,
                    client_y=yk,
                    algo_name=algo_name,
                    is_malicious=(k in mal_clients),
                    cls_weights=cls_weights,
                    num_classes=num_classes,
                )
                if k not in mal_clients:
                    benign_deltas.append(delta_k.clone())
                client_deltas.append(delta_k)
                client_sample_counts.append(num_samples)
                client_uncertainties.append(unc_uk)

            # Tiêm can thiệp tham số Byzantine (Kiểu 1 & Kiểu 2)
            inject_byzantine_parameter_attacks(
                client_deltas=client_deltas,
                benign_deltas=benign_deltas,
                mal_clients=mal_clients,
                head_dim=(head_dim_fsg if is_fsg else head_dim_std),
            )

            # Tổng hợp cập nhật tại máy chủ theo từng thuật toán
            if algo_name in ["FedAvg", "FedProx"]:
                step_vec = aggregate_weighted_average(client_deltas, client_sample_counts)
                global_vec = global_vec + step_vec
            elif algo_name == "FLTrust":
                step_vec = aggregate_fltrust(client_deltas, root_delta)
                global_vec = global_vec + step_vec
            elif algo_name == "FLAME":
                step_vec = aggregate_flame(client_deltas, num_clients)
                global_vec = global_vec + step_vec
            elif algo_name == "AUROR":
                step_vec = aggregate_auror(client_deltas, num_clients)
                global_vec = global_vec + step_vec
            elif algo_name == "DeepSight":
                step_vec = aggregate_deepsight(
                    client_deltas, num_clients, num_classes, head_dim_std
                )
                global_vec = global_vec + step_vec
            elif algo_name == "FedSpecGuard":
                server_velocity = aggregate_fedspecguard_st_ccra(
                    client_deltas=client_deltas,
                    error_buffers=error_buffers,
                    client_uncertainties=client_uncertainties,
                    root_delta=root_delta,
                    head_dim_fsg=head_dim_fsg,
                    server_velocity=server_velocity,
                )
                global_vec = global_vec + server_velocity

            load_flattened_params(global_model, global_vec)

            # Đánh giá trên Validation Set từ vòng 10 để lưu phiên bản tốt nhất
            if rnd >= 10:
                val_ev = eval_multiclass_model(
                    global_model, val_pair, num_classes=num_classes, is_fsg=is_fsg
                )
                val_score = 0.5 * val_ev["Accuracy (%)"] + 0.5 * val_ev["Macro-F1 (%)"]
                if val_score >= best_val_score:
                    best_val_score = val_score
                    best_global_vec = global_vec.clone()
                    best_round = rnd
                    best_val_acc = val_ev["Accuracy (%)"]
                    best_val_f1 = val_ev["Macro-F1 (%)"]

        # Khôi phục phiên bản tốt nhất trên Validation và kiểm tra 1 lần trên Test độc lập
        load_flattened_params(global_model, best_global_vec)
        test_ev = eval_multiclass_model(
            global_model, test_pair, num_classes=num_classes, is_fsg=is_fsg
        )
        row_out = {
            "Mô hình": algo_name,
            "Vòng Val tốt nhất": best_round,
            "Val Accuracy (%)": best_val_acc,
            "Val Macro-F1 (%)": best_val_f1,
            "Test Accuracy (%)": test_ev["Accuracy (%)"],
            "Test Precision (%)": test_ev["Precision (%)"],
            "Test Recall (%)": test_ev["Recall (%)"],
            "Test Macro-F1 (%)": test_ev["Macro-F1 (%)"],
            "Test Pd (%)": test_ev["Pd (%)"],
            "Test Pfa (%)": test_ev["Pfa (%)"],
            "Test AUROC (%)": test_ev["AUROC (%)"],
        }
        results_rows.append(row_out)
        print(
            f"  -> [{bundle['short_name']}] {algo_name:14s} | BestVal(R{best_round:02d}): {best_val_acc:6.2f}% | "
            f"Test Acc: {test_ev['Accuracy (%)']:6.2f}% | F1: {test_ev['Macro-F1 (%)']:6.2f}% | "
            f"Pfa: {test_ev['Pfa (%)']:6.2f}% | AUROC: {test_ev['AUROC (%)']:6.2f}%"
        )

    return pd.DataFrame(results_rows)


# ==============================================================================
# 6. CHƯƠNG TRÌNH CHÍNH (CHẠY ĐỐI SÁNH TRỰC TIẾP TỪ DÒNG LỆNH NẾU CẦN)
# ==============================================================================
if __name__ == "__main__":
    print("========================================================================================")
    print("THỰC NGHIỆM 07 MÔ HÌNH TRÊN 02 BỘ DỮ LIỆU NHÃN GỐC THẬT A & B (CHIA TRAIN / VAL / TEST)")
    print("========================================================================================")

    b_jamrf = load_real_jamrf_dataset()
    b_cyberspec = load_real_cyberspec_9sensors_dataset()

    split_rows = []
    for b in [b_jamrf, b_cyberspec]:
        info = dict(b["split_info"])
        info["Bộ dữ liệu quốc tế"] = b["name"]
        split_rows.append(info)
    df_splits = pd.DataFrame(split_rows)[
        [
            "Bộ dữ liệu quốc tế",
            "Số lớp nhãn thật",
            "Tổng số mẫu gốc",
            "Tập Train (K trạm)",
            "Tập Root D_0 (Server)",
            "Tập Validation (Chọn Model)",
            "Tập Test (Độc lập)",
        ]
    ]
    df_splits.to_csv(
        os.path.join(RESULTS_DIR, "table_train_val_test_splits_summary.csv"),
        index=False,
        encoding="utf-8-sig",
    )
    print("\n=== BẢNG THỐNG KÊ CHIA TẬP TRAIN / VALIDATION / TEST TRÊN 02 BỘ DỮ LIỆU THẬT (A & B) ===")
    print(df_splits.to_string(index=False))
    print()

    df_jamrf = run_7models_on_real_dataset(b_jamrf, mal_ratio=0.30, num_rounds=22)
    df_jamrf.to_csv(
        os.path.join(RESULTS_DIR, "table14_real_jamrf_7models.csv"),
        index=False,
        encoding="utf-8-sig",
    )

    df_cyberspec = run_7models_on_real_dataset(b_cyberspec, mal_ratio=0.30, num_rounds=22)
    df_cyberspec.to_csv(
        os.path.join(RESULTS_DIR, "table15_real_cyberspec_9sensors_7models.csv"),
        index=False,
        encoding="utf-8-sig",
    )

    plt.rcParams["font.sans-serif"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.4), dpi=300)

    datasets_plot = [
        (
            df_jamrf,
            "(A) JamRF Wireless Spectral Scan (Sani et al., 2025)\n[4 Lớp gốc trong train.csv & test.csv — K=10 trạm, 30% Byzantine]",
        ),
        (
            df_cyberspec,
            "(B) ElectroSense CyberSpec 9-Sensor SSDF (Sánchez et al., 2023)\n[9 Cảm biến Raspberry Pi thật & 5 Lớp Timestamp gốc — 30% Byzantine]",
        ),
    ]
    metric_cols = [
        ("Test Accuracy (%)", "#1f77b4", "Accuracy"),
        ("Test Precision (%)", "#ff7f0e", "Precision"),
        ("Test Recall (%)", "#2ca02c", "Recall"),
        ("Test Macro-F1 (%)", "#d62728", "Macro-F1"),
    ]

    for ax, (df_cur, title_str) in zip(axes, datasets_plot):
        x = np.arange(len(df_cur))
        w = 0.19
        for m_idx, (col_name, col_hex, label_short) in enumerate(metric_cols):
            vals = df_cur[col_name].values
            offset = (m_idx - 1.5) * w
            bars = ax.bar(
                x + offset,
                vals,
                width=w,
                color=col_hex,
                edgecolor="#1a1a1a",
                linewidth=0.6,
                label=label_short,
            )
            for idx, bar in enumerate(bars):
                if idx == len(bars) - 1 or col_name in ["Test Accuracy (%)", "Test Macro-F1 (%)"]:
                    h = bar.get_height()
                    ax.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        h + 1.0,
                        f"{h:.1f}",
                        ha="center",
                        va="bottom",
                        fontsize=6.8,
                        fontweight="bold" if idx == len(bars) - 1 else "normal",
                        color="#b71c1c" if idx == len(bars) - 1 else "#222222",
                    )
        ax.set_title(title_str, fontsize=10.5, fontweight="bold", pad=10, color="#102a43")
        ax.set_xticks(x)
        ax.set_xticklabels(df_cur["Mô hình"].values, rotation=22, ha="right", fontsize=9.0, fontweight="bold")
        ax.set_ylabel("Hiệu năng trên Tập Test Độc Lập (%)", fontsize=9.5, fontweight="bold")
        ax.set_ylim(0, 109)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(loc="upper left", fontsize=8.5, ncol=2, framealpha=0.92)

    plt.tight_layout()
    fig8_p1 = os.path.join(REPORT_FIGS_DIR, "fig8_real_labeled_datasets_benchmark.png")
    fig8_p2 = os.path.join(RESULTS_DIR, "fig8_real_labeled_datasets_benchmark.png")
    plt.savefig(fig8_p1, bbox_inches="tight", dpi=300)
    plt.savefig(fig8_p2, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"[+] Đã xuất biểu đồ đối sánh 2 bộ dữ liệu nhãn gốc thật (A & B) tại: {format_rel_path(fig8_p2)}")
