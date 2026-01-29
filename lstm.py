import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import scipy.signal as signal
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import h5py
import os
from sklearn.preprocessing import StandardScaler

# ================= 显卡配置 =================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = True
print(f"Running on: {DEVICE}")

# ================= 数据集位置 =================
DATA_PATHS = {
    "Flt1002": "/home/dxj/datasets/aeromagnetic compensation/Flt1002_train.h5",
    "Flt1003": "/home/dxj/datasets/aeromagnetic compensation/Flt1003_train.h5",
    "Flt1007": "/home/dxj/datasets/aeromagnetic compensation/Flt1007_train.h5",
}
# --- 数据集划分 ---
CONFIG_TRAIN = ("Flt1002", 1002.02)
CONFIG_TESTS = [("Flt1003", 1003.02, "Test Set 2"), ("Flt1007", 1007.02, "Test Set 3")]

FS = 10.0
SEQ_LEN = 100

BATCH_SIZE = 2048
EPOCHS = 100
LEARNING_RATE = 0.001

INPUT_SENSOR = "mag_5_uc"
TRUTH_SENSOR = "mag_1_c"
FLUX_SENSOR  = "flux_b"

def configure_chinese_font():
    font_candidates = [
        "WenQuanYi Micro Hei",
        "SimHei",
        "Microsoft YaHei",
        "DejaVu Sans",
    ]
    for font in font_candidates:
        try:
            if font in set(f.name for f in fm.fontManager.ttflist):
                plt.rcParams["font.sans-serif"] = [font]
                plt.rcParams["axes.unicode_minus"] = False
                return
        except:
            continue

class LSTM(nn.Module):

    def __init__(self, input_size=3, hidden_size=256, num_layers=2):
        super(LSTM, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        last_step_feature = out[:, -1, :]
        prediction = self.fc(last_step_feature)
        return prediction

class LSTMRobustCompensator:
    def __init__(self, fs=10.0):
        self.fs = fs
        self.model = None
        self.scaler = StandardScaler()
        self.trained = False

    def bandpass_filter(self, data, low=0.1, high=0.6, order=4):
        if np.any(np.isnan(data)):
            mask = np.isnan(data)
            clean_data = data.copy()
            clean_data[mask] = np.nanmean(clean_data) if not np.all(mask) else 0
            nyq = 0.5 * self.fs
            b, a = signal.butter(order, [low / nyq, high / nyq], btype="band")
            filtered = signal.filtfilt(b, a, clean_data, axis=0)
            filtered[mask] = np.nan
            return filtered
        else:
            nyq = 0.5 * self.fs
            b, a = signal.butter(order, [low / nyq, high / nyq], btype="band")
            return signal.filtfilt(b, a, data, axis=0)

    def create_sequences(self, X, y, seq_len):
        xs, ys = [], []
        for i in range(len(X) - seq_len):
            x_window = X[i : i + seq_len]
            y_target = y[i + seq_len]
            xs.append(x_window)
            ys.append(y_target)
        return np.array(xs), np.array(ys)

    def fit(self, mag, flux_x, flux_y, flux_z):
        print(f"LSTM 模型训练 (Batch={BATCH_SIZE})...")

        X_raw = np.stack([flux_x, flux_y, flux_z], axis=1)
        y_target = self.bandpass_filter(mag)

        valid_mask = ~np.isnan(X_raw).any(axis=1) & ~np.isnan(y_target)
        X_clean = X_raw[valid_mask]
        y_clean = y_target[valid_mask]

        X_scaled = self.scaler.fit_transform(X_clean)
        X_seq, y_seq = self.create_sequences(X_scaled, y_clean, SEQ_LEN)

        X_tensor = torch.FloatTensor(X_seq)
        y_tensor = torch.FloatTensor(y_seq).unsqueeze(1)

        dataset = TensorDataset(X_tensor, y_tensor)
        loader = DataLoader(
            dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=8, pin_memory=True
        )

        self.model = LSTM().to(DEVICE)

        criterion = nn.MSELoss()
        optimizer = optim.Adam(self.model.parameters(), lr=LEARNING_RATE)

        self.model.train()
        for epoch in range(EPOCHS):
            total_loss = 0
            for batch_X, batch_y in loader:

                batch_X = batch_X.to(DEVICE)
                batch_y = batch_y.to(DEVICE)

                optimizer.zero_grad()
                predictions = self.model(batch_X)

                loss = criterion(predictions, batch_y)

                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            if (epoch + 1) % 10 == 0:
                print(
                    f"   Epoch [{epoch+1}/{EPOCHS}] Loss: {total_loss/len(loader):.6f}"
                )

        self.trained = True
        print("✅ LSTM 训练完成。")

    def predict(self, flux_x, flux_y, flux_z):
        if not self.trained:
            return np.zeros(len(flux_x))

        X_raw = np.stack([flux_x, flux_y, flux_z], axis=1)
        X_raw = np.nan_to_num(X_raw)
        X_scaled = self.scaler.transform(X_raw)

        num_samples = len(X_scaled)
        predictions = np.zeros(num_samples)

        input_seqs = []
        for i in range(num_samples - SEQ_LEN):
            input_seqs.append(X_scaled[i : i + SEQ_LEN])

        if len(input_seqs) == 0:
            return predictions

        input_tensor  = torch.FloatTensor(np.array(input_seqs))
        infer_dataset = TensorDataset(input_tensor)
        infer_loader  = DataLoader(
            infer_dataset,
            batch_size=4096,
            shuffle=False,
            num_workers=8,
            pin_memory=True,
        )

        self.model.eval()
        with torch.no_grad():
            batch_outputs = []
            for (batch_x,) in infer_loader:
                batch_x = batch_x.to(DEVICE)
                out = self.model(batch_x)
                batch_outputs.append(out.cpu().numpy())

            raw_preds = np.concatenate(batch_outputs).flatten()

        predictions[SEQ_LEN:] = raw_preds
        return predictions


def load_line_data(file_key, line_num):
    path = DATA_PATHS[file_key]
    if not os.path.exists(path):
        print(f"❌ 文件不存在: {path}")
        return None

    print(f"📂 读取 {file_key} -> Line {line_num} ...")
    with h5py.File(path, "r") as f:
        lines = f["line"][:]
        mask = np.abs(lines - line_num) < 0.001

        if np.sum(mask) == 0:
            print(f"⚠️  未找到 Line {line_num}")
            return None

        data = {}
        if INPUT_SENSOR in f:
            data["mag_in"] = f[INPUT_SENSOR][mask]
        else:
            data["mag_in"] = f["mag_1_uc"][mask]

        if TRUTH_SENSOR in f:
            data["mag_truth"] = f[TRUTH_SENSOR][mask]
            data["truth_name"] = TRUTH_SENSOR
        elif "mag_1_lag" in f:
            data["mag_truth"] = f["mag_1_lag"][mask]
            data["truth_name"] = "mag_1_lag"
        else:
            data["mag_truth"] = f["mag_1_uc"][mask]
            data["truth_name"] = "mag_1_uc"

        data["flux_x"] = f[f"{FLUX_SENSOR}_x"][mask]
        data["flux_y"] = f[f"{FLUX_SENSOR}_y"][mask]
        data["flux_z"] = f[f"{FLUX_SENSOR}_z"][mask]

        valid = data["flux_x"] != 0
        for k in data:
            if isinstance(data[k], np.ndarray):
                data[k] = data[k][valid]

        print(f"样本数: {len(data['mag_in'])} | 真值来源: {data['truth_name']}")
        return data


def evaluate_and_plot(compensator, data, title_prefix):
    mag_in = data["mag_in"]
    mag_truth = data["mag_truth"]

    interference = compensator.predict(data["flux_x"], data["flux_y"], data["flux_z"])
    mag_comp = mag_in - interference

    noise_pre = compensator.bandpass_filter(mag_in)
    noise_post = compensator.bandpass_filter(mag_comp)

    valid = ~np.isnan(noise_pre) & ~np.isnan(noise_post)
    valid[:SEQ_LEN] = False

    std_pre = np.std(noise_pre[valid])
    std_post = np.std(noise_post[valid])
    ir = std_pre / std_post if std_post > 0 else 0

    print(f"\n📊 [{title_prefix}] IR: {ir:.2f} (Std: {std_pre:.3f} -> {std_post:.3f})")

    t = np.arange(len(mag_in)) / FS
    plt.figure(figsize=(14, 8))
    dt_in = signal.detrend(mag_in[valid])
    dt_comp = signal.detrend(mag_comp[valid])
    dt_truth = signal.detrend(mag_truth[valid])
    t_valid = t[valid]

    plt.title(f"{title_prefix} (LSTM 256): Three-Way Comparison", fontsize=14)
    plt.plot(t_valid, dt_in, color="salmon", alpha=0.5, linewidth=1, label="Original")
    plt.plot(
        t_valid,
        dt_truth,
        color="black",
        linestyle="--",
        linewidth=2,
        alpha=0.8,
        label="Truth",
    )
    plt.plot(t_valid, dt_comp, color="blue", linewidth=1.5, label="LSTM Compensated")
    plt.xlabel("Time (s)")
    plt.ylabel("Magnetic Field (nT)")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.show()


# ================= 主程序 =================
def main():
    configure_chinese_font()

    print("=" * 50)
    print("🚀 阶段一: 训练 LSTM 模型 (使用 1002.02)")
    print("=" * 50)

    train_key, train_line = CONFIG_TRAIN
    train_data = load_line_data(train_key, train_line)

    if train_data is None:
        return

    compensator = LSTMRobustCompensator(fs=FS)

    compensator.fit(
        train_data["mag_in"],
        train_data["flux_x"],
        train_data["flux_y"],
        train_data["flux_z"],
    )

    print("\n" + "=" * 50)
    print("🧪 阶段二: 验证对比")
    print("=" * 50)

    for test_key, test_line, desc in CONFIG_TESTS:
        test_data = load_line_data(test_key, test_line)
        if test_data:
            evaluate_and_plot(compensator, test_data, f"{desc} (Line {test_line})")


if __name__ == "__main__":
    main()
