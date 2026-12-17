# -*- coding: utf-8 -*-
"""
Mô-đun Lõi Học Liên Kết An Toàn Cho Giám Sát Phổ Vô Tuyến Phân Tán (spectrum_fl_core.py)
---------------------------------------------------------------------------------------
Cung cấp:
  1. Quản lý đường dẫn tương đối độc lập môi trường (không phụ thuộc thư mục máy cá nhân).
  2. Kiến trúc mạng chuẩn cơ sở (StandardSpectrumNet) và mạng đa nhiệm đề xuất (FedSpecGuardNet).
  3. Các hàm tiền xử lý đặc trưng vật lý phổ, hiệu chuẩn phân vị 10%, nén lượng tử hóa 4-bit
     có bộ đệm bù sai số, mô phỏng tấn công Byzantine hai kiểu, và đánh giá đa chỉ số.
"""

import os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
    confusion_matrix,
)

# ==============================================================================
# 1. CẤU HÌNH HỆ THỐNG & ĐƯỜNG DẪN TƯƠNG ĐỐI (PORTABLE PATHS)
# ==============================================================================
SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

PROJECT_ROOT = Path(__file__).resolve().parent
DATASETS_DIR = str(PROJECT_ROOT / "datasets")
DATA_PATH = str(PROJECT_ROOT / "datasets" / "1_electrosense_saife_psd" / "sample_hackrf_data.csv")
RESULTS_DIR = str(PROJECT_ROOT / "results")
MODELS_DIR = str(PROJECT_ROOT / "saved_models")
NOTEBOOKS_DIR = str(PROJECT_ROOT / "notebooks")
REPORT_FIGS_DIR = str(PROJECT_ROOT / "report_figures")

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(NOTEBOOKS_DIR, exist_ok=True)

CLASS_NAMES = [
    "0: Normal PU Spectrum",
    "1: Constant/Barrage Jamming",
    "2: Swept/Chirp Jamming",
    "3: Pulse/Reactive Jamming",
    "4: PUE/SSDF Spectrum Anomaly",
]
SHORT_CLASS_NAMES = ["Normal", "Const Jam", "Swept Jam", "Pulse Jam", "PUE/SSDF"]
NUM_CLASSES = 5
NUM_CLIENTS = 10


def format_rel_path(target_path) -> str:
    """Hiển thị đường dẫn gọn gàng tương đối so với thư mục gốc dự án."""
    p = Path(target_path).resolve()
    try:
        return p.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return p.name


# ==============================================================================
# 2. KIẾN TRÚC MẠNG HỌC CỤC BỘ & TIỆN ÍCH VECTOR HÓA THAM SỐ
# ==============================================================================
class StandardSpectrumNet(nn.Module):
    """
    Mạng cơ sở dùng cho 6 phương pháp đối chứng (FedAvg, FedProx, FLTrust, FLAME, AUROR, DeepSight):
      - Bộ mã hóa (Encoder): d_x -> 96 -> 32
      - Bộ giải mã tái tạo (Decoder): 32 -> 96 -> d_x
      - Đầu phân loại (Classifier): 32 -> C
    """

    def __init__(self, in_dim=64, hidden_dim=96, latent_dim=32, num_classes=5):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, in_dim),
        )
        self.classifier = nn.Linear(latent_dim, num_classes)

    def forward(self, x):
        z = self.encoder(x)
        recon = self.decoder(z)
        logits = self.classifier(z)
        return logits, recon, z


class FedSpecGuardNet(nn.Module):
    """
    Mạng đa nhiệm đề xuất FedSpecGuardNet tại mỗi trạm cảm biến (Mục 3.2 - Bước 2, Công thức 18–19):
      - Chiếu đầu vào: x_cal (d_x chiều) -> h_0 (112 chiều)
      - Khối dư & Cổng chú ý kênh SE (112 -> 28 -> 112): h = GELU(h_0 + r(h_0) * g_SE(r(h_0)))
      - Biểu diễn ẩn xác định: z (32 chiều)
      - 3 nhánh đầu ra:
          + Đầu phân loại (logits ell in R^C)       ] -> Hợp thành Không gian con
          + Đầu log-phương sai (lambda in [-4, 2])  ]    đầu ra H để kiểm tra ở Bước 5
          + Bộ giải mã tái tạo (x_hat in R^{d_x})
    """

    def __init__(self, in_dim=64, hidden_dim=112, latent_dim=32, num_classes=5):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.res_block = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.se_gate = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 4),
            nn.GELU(),
            nn.Linear(hidden_dim // 4, hidden_dim),
            nn.Sigmoid(),
        )
        self.latent_proj = nn.Sequential(
            nn.Linear(hidden_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, in_dim),
        )
        self.classifier = nn.Linear(latent_dim, num_classes)
        self.log_var_head = nn.Linear(latent_dim, num_classes)

    def forward(self, x):
        h0 = self.input_proj(x)
        h_res = self.res_block(h0)
        channel_gate = self.se_gate(h_res)
        h = F.gelu(h0 + h_res * channel_gate)
        z = self.latent_proj(h)

        logits = self.classifier(z)
        recon = self.decoder(z)
        log_var = torch.clamp(self.log_var_head(z), min=-4.0, max=2.0)
        return logits, recon, z, x, log_var


def flatten_params(model: nn.Module) -> torch.Tensor:
    """Trải phẳng toàn bộ tham số của mạng thành một vector 1 chiều."""
    return torch.cat([param.detach().view(-1) for param in model.parameters()])


def load_flattened_params(model: nn.Module, flat_vector: torch.Tensor) -> None:
    """Nạp vector tham số 1 chiều trở lại các tầng của mạng."""
    offset = 0
    for param in model.parameters():
        numel = param.numel()
        param.data.copy_(flat_vector[offset : offset + numel].view_as(param))
        offset += numel


def quantize_4bit_error_feedback(delta_vec: torch.Tensor, error_buffer: torch.Tensor):
    """
    Bước 3 — Lượng tử hóa đối xứng 4-bit (15 mức nguyên {-7..+7}) có bộ đệm bù sai số
    (Công thức 22–23):
      v_k^(t)     = delta_w_k^(t) + e_k^(t-1)
      a_k^(t)     = Q_{0.995}(|v_k^(t)|) + eps_q
      delta_hat_w = (a_k^(t) / 7) * round(7 * clip(v_k^(t) / a_k^(t), -1, 1))
      e_k^(t)     = v_k^(t) - delta_hat_w
    """
    compensated_vec = delta_vec + error_buffer
    scale_ak = torch.quantile(torch.abs(compensated_vec), 0.995) + 1e-8
    clipped_unit = torch.clamp(compensated_vec / scale_ak, -1.0, 1.0)
    quantized_vec = torch.round(clipped_unit * 7.0) / 7.0 * scale_ak
    new_error_buffer = compensated_vec - quantized_vec
    return quantized_vec, new_error_buffer


# Giữ bí danh tương thích ngược cho các sổ tay gọi tên hàm cũ
quantize_hlvq_4bit = quantize_4bit_error_feedback


# ==============================================================================
# 3. TRÍCH XUẤT ĐẶC TRƯNG VẬT LÝ & HIỆU CHUẨN PHÂN VỊ 10% CHO PHỔ PSD SDR
# ==============================================================================
def extract_spectral_features(psd_batch: np.ndarray) -> np.ndarray:
    """
    Trích xuất 64 đặc trưng vật lý phổ tần từ 51 vạch tần số PSD (dBm):
      - 51 vạch công suất phổ PSD
      - 13 đặc trưng thống kê & hình thái phổ bậc cao (Mean, Std, Median, IQR, PAPR,
        Occupancy, đạo hàm phổ bậc 1 & 2, tỷ lệ đoạn phẳng, độ bất đối xứng phổ...).
    """
    eps = 1e-6
    mean_pwr = np.mean(psd_batch, axis=1, keepdims=True)
    std_pwr = np.std(psd_batch, axis=1, keepdims=True) + eps
    median_pwr = np.median(psd_batch, axis=1, keepdims=True)
    max_pwr = np.max(psd_batch, axis=1, keepdims=True)
    min_pwr = np.min(psd_batch, axis=1, keepdims=True)
    q75 = np.percentile(psd_batch, 75, axis=1, keepdims=True)
    q25 = np.percentile(psd_batch, 25, axis=1, keepdims=True)
    iqr = q75 - q25

    papr = max_pwr - mean_pwr
    occ_ratio = np.mean(psd_batch > (median_pwr + 6.0), axis=1, keepdims=True)

    diff1 = np.diff(psd_batch, axis=1)
    diff2 = np.diff(diff1, axis=1)
    grad1_abs = np.mean(np.abs(diff1), axis=1, keepdims=True)
    grad1_max = np.max(np.abs(diff1), axis=1, keepdims=True)
    grad2_abs = np.mean(np.abs(diff2), axis=1, keepdims=True)
    flat_segments = np.mean(np.abs(diff1) < 0.25, axis=1, keepdims=True)

    half = psd_batch.shape[1] // 2
    asym = np.mean(psd_batch[:, :half], axis=1, keepdims=True) - np.mean(
        psd_batch[:, -half:], axis=1, keepdims=True
    )

    extra = np.hstack(
        [
            mean_pwr,
            std_pwr,
            median_pwr,
            iqr,
            papr,
            occ_ratio,
            grad1_abs,
            grad1_max,
            grad2_abs,
            flat_segments,
            asym,
            max_pwr - median_pwr,
            median_pwr - min_pwr,
        ]
    ).astype(np.float32)

    return np.hstack([psd_batch, extra]).astype(np.float32)


def calibrate_sensor_psd_physics(raw_psd_matrix: np.ndarray, ref_profile=None) -> np.ndarray:
    """
    Hiệu chuẩn mức nền phổ cục bộ dựa trên phân vị 10% (Local 10th-Percentile Calibration):
    Ước lượng đường bao nền nhiễu và độ nghiêng tuyến tính theo tần số để bù sai lệch
    giữa các trạm thu SDR phân tán mà không dùng nhãn.
    """
    num_bins = raw_psd_matrix.shape[1]
    q10_profile = np.percentile(raw_psd_matrix, 10, axis=0)
    freq_axis = np.linspace(-1.0, 1.0, num_bins)
    if ref_profile is not None:
        diff_prof = q10_profile - ref_profile
    else:
        diff_prof = q10_profile - np.median(q10_profile)
    slope, intercept = np.polyfit(freq_axis, diff_prof, 1)
    estimated_distortion = (slope * freq_axis + intercept).reshape(1, num_bins)
    return (raw_psd_matrix - estimated_distortion).astype(np.float32)


# ==============================================================================
# 4. NẠP DỮ LIỆU PHỔ THU THỤ ĐỘNG HACKRF ONE SDR (DÙNG CHO CÁC SỔ TAY 01 -> 12)
# ==============================================================================
def load_distributed_spectrum_benchmark(seed: int = SEED) -> dict:
    """
    Nạp 8.000 khung phổ thực tế từ HackRF One (ElectroSense SAIFE) và phân bổ
    cho K = 10 trạm cảm biến SDR dưới điều kiện Non-IID kép:
      1) Lệch phân bố nhãn: Dirichlet(alpha = 0.35)
      2) Lệch mức nền & độ nghiêng đáp ứng tần số phần cứng [-12, +12] dB.
    """
    rng = np.random.RandomState(seed)
    raw_df = pd.read_csv(DATA_PATH, header=None)
    base_sweeps = raw_df.iloc[:, 6:].values.astype(np.float32)  # (8000, 51)
    num_sweeps, num_bins = base_sweeps.shape
    per_class = 3200  # 16.000 mẫu trên 5 lớp

    X_list, y_list = [], []
    for cls_id in range(NUM_CLASSES):
        idx = rng.choice(num_sweeps, size=per_class, replace=True)
        sweeps = base_sweeps[idx].copy() + rng.normal(
            0, 1.0, size=(per_class, num_bins)
        ).astype(np.float32)

        if cls_id == 0:
            for i in range(per_class):
                if rng.rand() < 0.65:
                    center = rng.randint(5, num_bins - 5)
                    bw = rng.randint(2, 4)
                    pu_pwr = rng.uniform(6.5, 13.5)
                    window = np.exp(-0.5 * ((np.arange(num_bins) - center) / (bw / 2.0)) ** 2)
                    sweeps[i] += pu_pwr * window
        elif cls_id == 1:
            for i in range(per_class):
                bw = rng.randint(16, 32)
                start = rng.randint(0, num_bins - bw)
                jam_pwr = rng.uniform(15.0, 26.0)
                sweeps[i, start : start + bw] += jam_pwr + rng.normal(0, 1.5, size=bw)
        elif cls_id == 2:
            for i in range(per_class):
                center = rng.randint(6, num_bins - 6)
                width = rng.randint(9, 16)
                s = max(0, center - width // 2)
                e = min(num_bins, s + width)
                ramp = np.linspace(0.15, 1.0, e - s) ** 1.6
                if rng.rand() < 0.5:
                    ramp = ramp[::-1]
                jam_pwr = rng.uniform(16.0, 26.0)
                sweeps[i, s:e] += jam_pwr * ramp + rng.normal(0, 0.9, size=e - s)
        elif cls_id == 3:
            for i in range(per_class):
                n_pulses = rng.randint(2, 5)
                centers = rng.choice(range(3, num_bins - 3), size=n_pulses, replace=False)
                for center in centers:
                    sweeps[i, center - 1 : center + 2] += rng.uniform(18.0, 29.0) * np.array(
                        [0.4, 1.0, 0.4]
                    )
        elif cls_id == 4:
            for i in range(per_class):
                sub_type = i % 3
                if sub_type == 0:
                    half = num_bins // 2
                    sweeps[i, :half], sweeps[i, num_bins - half :] = (
                        sweeps[i, num_bins - half :].copy(),
                        sweeps[i, :half].copy(),
                    )
                    sweeps[i, half - 2 : half + 2] += rng.uniform(12.0, 19.0)
                elif sub_type == 1:
                    s = rng.randint(4, num_bins - 18)
                    w = rng.randint(11, 17)
                    frozen_val = np.mean(sweeps[i, s : s + w]) + rng.uniform(10.0, 16.0)
                    sweeps[i, s : s + w] = frozen_val + rng.normal(0, 0.05, size=w)
                else:
                    center = rng.randint(8, num_bins - 8)
                    t = np.arange(num_bins) - center
                    sinc_pat = np.sinc(t / 2.2) ** 2
                    sweeps[i] += rng.uniform(16.0, 25.0) * sinc_pat + rng.uniform(
                        5.0, 9.0
                    ) * (np.arange(num_bins) % 2)

        X_list.append(sweeps)
        y_list.append(np.full(per_class, cls_id, dtype=np.int64))

    X_raw_all = np.vstack(X_list).astype(np.float32)
    y_all = np.concatenate(y_list)

    perm = rng.permutation(len(y_all))
    X_raw_all, y_all = X_raw_all[perm], y_all[perm]

    # Chia tập: Root D_0 (250 mẫu), Test độc lập (3.750 mẫu), Train phân tán (12.000 mẫu)
    X_root_raw, y_root = X_raw_all[:250], y_all[:250]
    X_test_raw, y_test = X_raw_all[250:4000], y_all[250:4000]
    X_train_raw, y_train = X_raw_all[4000:], y_all[4000:]

    ref_floor_dbm = np.percentile(X_root_raw, 10, axis=0)
    feat_root_raw = extract_spectral_features(X_root_raw)
    global_mean_raw = feat_root_raw.mean(axis=0, keepdims=True)
    global_std_raw = feat_root_raw.std(axis=0, keepdims=True) + 1e-5

    X_root_cal = calibrate_sensor_psd_physics(X_root_raw, ref_floor_dbm)
    feat_root_cal = extract_spectral_features(X_root_cal)
    global_mean_cal = feat_root_cal.mean(axis=0, keepdims=True)
    global_std_cal = feat_root_cal.std(axis=0, keepdims=True) + 1e-5

    alpha_dir = 0.35
    client_indices = [[] for _ in range(NUM_CLIENTS)]
    for cls_id in range(NUM_CLASSES):
        idx_c = np.where(y_train == cls_id)[0]
        rng.shuffle(idx_c)
        props = rng.dirichlet(np.repeat(alpha_dir, NUM_CLIENTS))
        props = np.clip(props, 0.03, None)
        props /= props.sum()
        splits = (np.cumsum(props) * len(idx_c)).astype(int)[:-1]
        for k, chunk in enumerate(np.split(idx_c, splits)):
            client_indices[k].extend(chunk.tolist())

    client_datasets_raw = []
    client_datasets_cal = []
    client_class_counts = np.zeros((NUM_CLIENTS, NUM_CLASSES), dtype=np.int64)
    client_gain_offsets = np.linspace(-12.0, 12.0, NUM_CLIENTS)

    for k in range(NUM_CLIENTS):
        idxs = np.array(client_indices[k])
        rng.shuffle(idxs)
        xk_clean = X_train_raw[idxs].copy()
        yk = y_train[idxs].copy()

        freq_tilt = np.linspace(-4.0, 4.0, num_bins) * ((-1) ** k)
        xk_distorted = (
            xk_clean
            + client_gain_offsets[k]
            + freq_tilt
            + rng.normal(0, 1.2, size=xk_clean.shape).astype(np.float32)
        )

        xk_feat_raw = (extract_spectral_features(xk_distorted) - global_mean_raw) / global_std_raw
        client_datasets_raw.append(
            (
                torch.tensor(xk_feat_raw, dtype=torch.float32, device=DEVICE),
                torch.tensor(yk, dtype=torch.long, device=DEVICE),
            )
        )

        xk_cal_psd = calibrate_sensor_psd_physics(xk_distorted, ref_floor_dbm)
        xk_feat_cal = (extract_spectral_features(xk_cal_psd) - global_mean_cal) / global_std_cal
        client_datasets_cal.append(
            (
                torch.tensor(xk_feat_cal, dtype=torch.float32, device=DEVICE),
                torch.tensor(yk, dtype=torch.long, device=DEVICE),
            )
        )

        for cls_id in range(NUM_CLASSES):
            client_class_counts[k, cls_id] = np.sum(yk == cls_id)

    root_x_raw = torch.tensor(
        (feat_root_raw - global_mean_raw) / global_std_raw, dtype=torch.float32, device=DEVICE
    )
    root_x_cal = torch.tensor(
        (feat_root_cal - global_mean_cal) / global_std_cal, dtype=torch.float32, device=DEVICE
    )
    root_y = torch.tensor(y_root, dtype=torch.long, device=DEVICE)

    X_test_distorted = X_test_raw.copy()
    X_test_cal_list = []
    chunk_size = len(X_test_raw) // NUM_CLIENTS
    for k in range(NUM_CLIENTS):
        s = k * chunk_size
        e = len(X_test_raw) if k == NUM_CLIENTS - 1 else (k + 1) * chunk_size
        freq_tilt = np.linspace(-4.0, 4.0, num_bins) * ((-1) ** k)
        sub_dist = (
            X_test_raw[s:e]
            + client_gain_offsets[k]
            + freq_tilt
            + rng.normal(0, 1.0, size=(e - s, num_bins)).astype(np.float32)
        )
        X_test_distorted[s:e] = sub_dist
        X_test_cal_list.append(calibrate_sensor_psd_physics(sub_dist, ref_floor_dbm))

    X_test_cal = np.vstack(X_test_cal_list)
    test_x_raw = torch.tensor(
        (extract_spectral_features(X_test_distorted) - global_mean_raw) / global_std_raw,
        dtype=torch.float32,
        device=DEVICE,
    )
    test_x_cal = torch.tensor(
        (extract_spectral_features(X_test_cal) - global_mean_cal) / global_std_cal,
        dtype=torch.float32,
        device=DEVICE,
    )
    test_y = torch.tensor(y_test, dtype=torch.long, device=DEVICE)

    return {
        "client_datasets_raw": client_datasets_raw,
        "client_datasets_cal": client_datasets_cal,
        "client_class_counts": client_class_counts,
        "client_gain_offsets": client_gain_offsets,
        "root_data_raw": (root_x_raw, root_y),
        "root_data_cal": (root_x_cal, root_y),
        "test_data_raw": (test_x_raw, test_y),
        "test_data_cal": (test_x_cal, test_y),
        "X_test_raw": X_test_raw,
        "y_test_np": y_test,
    }


# ==============================================================================
# 5. MÔ PHỎNG TẤN CÔNG BYZANTINE & ĐÁNH GIÁ CHỈ SỐ PHÂN LOẠI / BẤT THƯỜNG
# ==============================================================================
def apply_byzantine_model_attack(benign_deltas, mal_indices, attack_type="hybrid", head_dim=165):
    """
    Mô phỏng can thiệp tham số Byzantine phối hợp hai kiểu:
      - Kiểu 1 (chỉ số chẵn): Ngụy trang thân mạng (mu - 1.25*sigma) nhưng đảo dấu mạnh
        không gian con đầu ra H (-3.8*mu_H - 1.8*sigma_H).
      - Kiểu 2 (chỉ số lẻ): Đảo hướng và khuếch đại trên toàn mạng (-3.6*mu - 1.2*sigma).
    """
    if len(mal_indices) == 0 or len(benign_deltas) == 0:
        return {}
    stacked = torch.stack(benign_deltas)
    mu = stacked.mean(dim=0)
    sigma = stacked.std(dim=0) + 1e-6

    mal_deltas = {}
    for idx_pos, k in enumerate(mal_indices):
        if idx_pos % 2 == 0:
            stealth_vec = mu - 1.25 * sigma
            stealth_vec[-head_dim:] = -3.8 * mu[-head_dim:] - 1.8 * sigma[-head_dim:]
            mal_deltas[k] = stealth_vec
        else:
            mal_deltas[k] = -3.6 * mu - 1.2 * sigma
    return mal_deltas


def evaluate_model(model: nn.Module, test_data, is_fedspecguard: bool = False) -> dict:
    """
    Đánh giá mô hình trên tập Test độc lập với các chỉ số:
    Accuracy (%), Macro-F1 (%), Detection Pd/TPR (%), False Alarm Pfa/FPR (%), ROC-AUC (%).
    """
    test_x, test_y = test_data
    y_true = test_y.cpu().numpy()

    model.eval()
    with torch.no_grad():
        if is_fedspecguard:
            logits, recon, _, x_cal, _ = model(test_x)
            logits = torch.nan_to_num(logits, nan=0.0, posinf=20.0, neginf=-20.0)
            recon = torch.nan_to_num(recon, nan=0.0, posinf=20.0, neginf=-20.0)
            probs_np = F.softmax(logits, dim=1).cpu().numpy()
            recon_err = torch.mean((x_cal - recon) ** 2, dim=1).cpu().numpy()
            probs_np = np.nan_to_num(probs_np, nan=0.2, posinf=1.0, neginf=0.0)
            recon_err = np.nan_to_num(recon_err, nan=1.0, posinf=10.0, neginf=0.0)
            y_pred = np.argmax(probs_np, axis=1)
            anomaly_score = 1.0 - probs_np[:, 0] + 0.12 * (
                recon_err / (np.median(recon_err) + 1e-6)
            )
        else:
            logits, recon, _ = model(test_x)
            logits = torch.nan_to_num(logits, nan=0.0, posinf=20.0, neginf=-20.0)
            recon = torch.nan_to_num(recon, nan=0.0, posinf=20.0, neginf=-20.0)
            probs_np = F.softmax(logits, dim=1).cpu().numpy()
            recon_err = torch.mean((test_x - recon) ** 2, dim=1).cpu().numpy()
            probs_np = np.nan_to_num(probs_np, nan=0.2, posinf=1.0, neginf=0.0)
            recon_err = np.nan_to_num(recon_err, nan=1.0, posinf=10.0, neginf=0.0)
            y_pred = np.argmax(probs_np, axis=1)
            anomaly_score = 1.0 - probs_np[:, 0] + 0.05 * (
                recon_err / (np.median(recon_err) + 1e-6)
            )

    anomaly_score = np.nan_to_num(anomaly_score, nan=0.5, posinf=1.0, neginf=0.0)

    acc = accuracy_score(y_true, y_pred) * 100.0
    _, _, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    f1_macro *= 100.0

    y_bin_true = (y_true > 0).astype(int)
    y_bin_pred = (y_pred > 0).astype(int)

    tp = np.sum((y_bin_true == 1) & (y_bin_pred == 1))
    fn = np.sum((y_bin_true == 1) & (y_bin_pred == 0))
    fp = np.sum((y_bin_true == 0) & (y_bin_pred == 1))
    tn = np.sum((y_bin_true == 0) & (y_bin_pred == 0))

    tpr = (tp / (tp + fn + 1e-9)) * 100.0
    fpr = (fp / (fp + tn + 1e-9)) * 100.0
    auc = roc_auc_score(y_bin_true, anomaly_score) * 100.0
    cm = (confusion_matrix(y_true, y_pred, normalize="true") * 100.0).round(2).tolist()

    return {
        "Accuracy (%)": round(float(acc), 2),
        "Macro-F1 (%)": round(float(f1_macro), 2),
        "Detection Pd/TPR (%)": round(float(tpr), 2),
        "False Alarm Pfa/FPR (%)": round(float(fpr), 2),
        "ROC-AUC (%)": round(float(auc), 2),
        "Confusion_Matrix": cm,
    }
