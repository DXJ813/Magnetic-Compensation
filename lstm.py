import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import scipy.signal as signal
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import h5py
import os
import sys
import json
import time
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

# ==========================================
#              全局参数配置
# ==========================================
HYPER_PARAMS = {
    "FS": 10.0,             # 采样率
    "SEQ_LEN": 5,           # 序列长度
    "BATCH_SIZE": 2048,     # 批次大小
    "EPOCHS": 100,          # 训练轮数
    "LEARNING_RATE": 0.001, # 学习率
    
    # --- 模型结构 ---
    "HIDDEN_SIZE": 256,     # LSTM 隐藏层维度
    "NUM_LAYERS": 2,        # LSTM 层数
    "DROPOUT": 0.2,         # 丢弃率
     
    # --- 优化目标 ---
    "LOSS_TYPE": "Huber",   # 损失函数类型 
    "LOSS_DELTA": 0.8,      # HuberLoss 的阈值
    "WEIGHT_DECAY": 1e-5,   # L2正则化系数
    
    # --- 备注信息  ---
    "note": "Huber loss, SEQ_LEN: 5"
}

MODEL_SAVE_PATH = "/home/dxj/Models/TL model/lstm_model6.pth"

# ================= 数据集路径 =================
DATA_PATHS = {
    "Flt1002": "/home/dxj/Datasets/aeromagnetic compensation/Flt1002_train.h5",
    "Flt1003": "/home/dxj/Datasets/aeromagnetic compensation/Flt1003_train.h5",
    "Flt1007": "/home/dxj/Datasets/aeromagnetic compensation/Flt1007_train.h5",
}
CONFIG_TRAIN = ("Flt1002", 1002.02)
CONFIG_TESTS = [("Flt1003", 1003.02, "Test Set 2"), ("Flt1007", 1007.02, "Test Set 3")]

INPUT_SENSOR = "mag_5_uc"
TRUTH_SENSOR = "mag_1_c"
FLUX_SENSOR  = "flux_b"

# ================= 科研配色定义 =================
C_TRUTH = "#F40606"
C_RAW   = "#FE6C04"
C_COMP  = "#009EF9"
C_INTER = "#00FB60"
C_GRID  = "#B0B0B0"

# ================= 显卡配置 =================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = True
print(f"Running on: {DEVICE}")

# 设置全局绘图风格
plt.rcParams.update({
    "font.size": 12, "axes.linewidth": 1.2, "axes.labelsize": 12,
    "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 11,
    "font.family": "sans-serif"
})

def configure_chinese_font():
    font_candidates = ["WenQuanYi Micro Hei", "SimHei", "Microsoft YaHei", "DejaVu Sans"]
    for font in font_candidates:
        try:
            if font in set(f.name for f in fm.fontManager.ttflist):
                plt.rcParams["font.sans-serif"] = [font]
                plt.rcParams["axes.unicode_minus"] = False
                return
        except:
            continue

# ================= 模型定义 =================
class LSTM(nn.Module):
    def __init__(self, input_size=3, hidden_size=256, num_layers=2, dropout=0.0):
        super(LSTM, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, 
                            batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        last_step_feature = out[:, -1, :]
        prediction = self.fc(last_step_feature)
        return prediction

class LSTMRobustCompensator:
    def __init__(self, config):
        self.config = config 
        self.fs = config["FS"]
        self.model = None
        
        self.scaler_x = StandardScaler()
        self.scaler_y = StandardScaler()
        self.trained = False
        
        # [新增] 用于存储 Loss 历史
        self.loss_history = [] 

    # === 保存功能: 增加保存 loss_history ===
    def save_state(self, path):
        state = {
            'model_state': self.model.state_dict(),
            'scaler_x': self.scaler_x,
            'scaler_y': self.scaler_y,
            'trained': self.trained,
            'config': self.config,
            'loss_history': self.loss_history  # [新增] 保存Loss列表
        }
        torch.save(state, path)
        print(f"💾 模型、配置及训练日志已保存至: {path}")
        print(f"📝 备注信息: {self.config['note']}")

    # === 加载功能: 增加读取 loss_history ===
    def load_state(self, path):
        if not os.path.exists(path):
            return False
        
        print(f"📂 正在加载模型: {path} ...")
        checkpoint = torch.load(path, map_location=DEVICE, weights_only=False)
        
        if 'config' in checkpoint:
            loaded_config = checkpoint['config']
            print("✅ 发现内置配置信息:")
            print(json.dumps(loaded_config, indent=4, ensure_ascii=False))
            self.config = loaded_config 
        
        self.model = LSTM(
            hidden_size=self.config["HIDDEN_SIZE"],
            num_layers=self.config["NUM_LAYERS"],
            dropout=self.config["DROPOUT"]
        ).to(DEVICE)
        
        self.model.load_state_dict(checkpoint['model_state'])
        self.scaler_x = checkpoint['scaler_x']
        self.scaler_y = checkpoint['scaler_y']
        self.trained = checkpoint['trained']
        
        # [新增] 读取 Loss 历史 (兼容旧模型，如果没有则为空列表)
        self.loss_history = checkpoint.get('loss_history', [])
        
        self.model.eval()
        print("✅ 模型加载成功！")
        return True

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
        cfg = self.config
        print(f"🚀 开始训练 (Batch={cfg['BATCH_SIZE']}, Epochs={cfg['EPOCHS']})")
        print(f"🔧 策略: Loss={cfg['LOSS_TYPE']}(delta={cfg['LOSS_DELTA']}), Dropout={cfg['DROPOUT']}")

        # 清空 Loss 记录，重新开始记录
        self.loss_history = [] 

        # 1. 数据准备
        X_raw = np.stack([flux_x, flux_y, flux_z], axis=1)
        y_raw = self.bandpass_filter(mag)

        valid_mask = ~np.isnan(X_raw).any(axis=1) & ~np.isnan(y_raw)
        X_clean = X_raw[valid_mask]
        y_clean = y_raw[valid_mask].reshape(-1, 1)

        # 2. 归一化
        X_scaled = self.scaler_x.fit_transform(X_clean)
        y_scaled = self.scaler_y.fit_transform(y_clean).flatten()

        X_seq, y_seq = self.create_sequences(X_scaled, y_scaled, cfg["SEQ_LEN"])

        dataset = TensorDataset(torch.FloatTensor(X_seq), torch.FloatTensor(y_seq).unsqueeze(1))
        loader = DataLoader(dataset, batch_size=cfg["BATCH_SIZE"], shuffle=True, num_workers=8, pin_memory=True)

        # 3. 模型初始化
        self.model = LSTM(
            hidden_size=cfg["HIDDEN_SIZE"], 
            num_layers=cfg["NUM_LAYERS"],
            dropout=cfg["DROPOUT"]
        ).to(DEVICE)

        # 4. 优化器
        criterion = nn.HuberLoss(delta=cfg["LOSS_DELTA"])
        optimizer = optim.Adam(
            self.model.parameters(), 
            lr=cfg["LEARNING_RATE"], 
            weight_decay=cfg["WEIGHT_DECAY"]
        )

        self.model.train()
        start_time = time.time()
        
        for epoch in range(cfg["EPOCHS"]):
            epoch_loss = 0
            for batch_X, batch_y in loader:
                batch_X, batch_y = batch_X.to(DEVICE), batch_y.to(DEVICE)
                
                optimizer.zero_grad()
                pred = self.model(batch_X)
                loss = criterion(pred, batch_y)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()

            # [新增] 计算本轮平均 Loss 并存入历史列表
            avg_loss = epoch_loss / len(loader)
            self.loss_history.append(avg_loss)

            if (epoch + 1) % 10 == 0:
                print(f"   Epoch [{epoch+1}/{cfg['EPOCHS']}] Loss: {avg_loss:.6f}")

        print(f"✅ 训练完成，耗时: {time.time()-start_time:.1f}s")
        self.trained = True

    # [新增] 绘制 Loss 曲线的方法
    def plot_loss(self):
        if not self.loss_history:
            print("⚠️ 没有 Loss 记录，无法绘图。")
            return
        
        plt.figure(figsize=(10, 5))
        plt.plot(self.loss_history, label='Training Loss', color='blue', linewidth=2)
        plt.title(f"Training Loss Curve ({self.config['LOSS_TYPE']})")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.grid(True, linestyle=":", alpha=0.6)
        plt.legend()
        plt.tight_layout()
        plt.show()

    def predict(self, flux_x, flux_y, flux_z):
        if not self.trained: return np.zeros(len(flux_x))
        
        seq_len = self.config["SEQ_LEN"]
        
        X_raw = np.stack([flux_x, flux_y, flux_z], axis=1)
        X_raw = np.nan_to_num(X_raw)
        X_scaled = self.scaler_x.transform(X_raw)

        num_samples = len(X_scaled)
        predictions = np.zeros(num_samples)
        
        input_seqs = []
        for i in range(num_samples - seq_len):
            input_seqs.append(X_scaled[i : i + seq_len])
            
        if not input_seqs: return predictions

        infer_loader = DataLoader(
            TensorDataset(torch.FloatTensor(np.array(input_seqs))),
            batch_size=4096, shuffle=False, num_workers=8, pin_memory=True
        )

        self.model.eval()
        with torch.no_grad():
            batch_outputs = []
            for (batch_x,) in infer_loader:
                batch_x = batch_x.to(DEVICE)
                out = self.model(batch_x)
                batch_outputs.append(out.cpu().numpy())
            
            raw_preds_scaled = np.concatenate(batch_outputs).flatten()
            raw_preds_nt = self.scaler_y.inverse_transform(raw_preds_scaled.reshape(-1, 1)).flatten()

        predictions[seq_len:] = raw_preds_nt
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
        if np.sum(mask) == 0: return None

        data = {}
        if INPUT_SENSOR in f: data["mag_in"] = f[INPUT_SENSOR][mask]
        else: data["mag_in"] = f["mag_1_uc"][mask]

        if TRUTH_SENSOR in f: 
            data["mag_truth"] = f[TRUTH_SENSOR][mask]
        elif "mag_1_lag" in f: 
            data["mag_truth"] = f["mag_1_lag"][mask]
        else: 
            data["mag_truth"] = f["mag_1_uc"][mask]

        data["flux_x"] = f[f"{FLUX_SENSOR}_x"][mask]
        data["flux_y"] = f[f"{FLUX_SENSOR}_y"][mask]
        data["flux_z"] = f[f"{FLUX_SENSOR}_z"][mask]

        valid = data["flux_x"] != 0
        for k in data:
            if isinstance(data[k], np.ndarray): data[k] = data[k][valid]
        return data

def evaluate_and_plot(compensator, data, title_prefix):
    mag_in = data["mag_in"]
    mag_truth = data["mag_truth"]
    
    interference = compensator.predict(data["flux_x"], data["flux_y"], data["flux_z"])
    mag_comp = mag_in - interference
    
    noise_pre = compensator.bandpass_filter(mag_in)
    noise_post = compensator.bandpass_filter(mag_comp)
    
    valid = ~np.isnan(noise_pre) & ~np.isnan(noise_post)
    seq_len = compensator.config["SEQ_LEN"]
    valid[:seq_len] = False
    
    std_pre = np.std(noise_pre[valid])
    std_post = np.std(noise_post[valid])
    ir = std_pre / std_post if std_post > 0 else 0
    print(f"\n📊 [{title_prefix}] IR: {ir:.2f} (Std: {std_pre:.3f} -> {std_post:.3f})")

    t_valid = (np.arange(len(mag_in)) / compensator.config["FS"])[valid]
    
    # --- 绘图 1: 去趋势对比 ---
    plt.figure(figsize=(14, 10))
    plt.title(f"{title_prefix}: Compensation Results (Detrended)", fontsize=14, fontweight="bold")
    
    dt_in = signal.detrend(mag_in[valid])
    dt_comp = signal.detrend(mag_comp[valid])
    dt_truth = signal.detrend(mag_truth[valid])
    
    plt.plot(t_valid, dt_in, color=C_RAW, alpha=0.4, linewidth=2, label="Original Mag5")
    plt.plot(t_valid, interference[valid], color=C_INTER, linewidth=2, alpha=0.6, label="Predicted Interference")
    plt.plot(t_valid, dt_truth, color=C_TRUTH, linewidth=3, alpha=0.9, label="Mag1 Truth")
    plt.plot(t_valid, dt_comp, color=C_COMP, linewidth=3, alpha=0.9, label="Mag5 Compensated")
    
    all_data = [dt_truth, dt_comp]
    d_min = min(d.min() for d in all_data)
    d_max = max(d.max() for d in all_data)
    pad = (d_max - d_min) * 0.15
    plt.ylim(d_min - pad, d_max + pad)
    
    plt.xlabel("Time (s)")
    plt.ylabel("Magnetic Field (nT)")
    plt.grid(True, linestyle=":", color=C_GRID)
    plt.legend(loc="upper right", frameon=True)
    plt.tight_layout()
    
    # --- 绘图 2: 原始场对比 ---
    plt.figure(figsize=(14, 6))
    plt.title("Raw Total Field Data", fontsize=12, fontweight="bold")
    plt.plot(t_valid, mag_in[valid], color=C_RAW, alpha=0.7, label="Raw Mag5")
    plt.plot(t_valid, mag_truth[valid], color=C_TRUTH, label="Raw Mag1")
    plt.plot(t_valid, mag_comp[valid], color=C_COMP, label="Compensated")
    plt.xlabel("Time (s)")
    plt.ylabel("Total Field (nT)")
    plt.grid(True, linestyle=":", color=C_GRID)
    plt.legend()
    plt.tight_layout()
    plt.show()
    
    # --- 绘图 3: 带通滤波细节 (IR视图) ---
    plt.figure(figsize=(14, 6))
    ax = plt.gca()
    ax.set_title(f"{title_prefix}: Bandpass Filtered (IR View)", fontsize=14, fontweight="bold")
    
    bp_in = noise_pre[valid]
    bp_comp = noise_post[valid]
    bp_truth = compensator.bandpass_filter(mag_truth)[valid]
    
    ax.plot(t_valid, bp_in, color=C_RAW, alpha=0.4, label="Bandpass Uncompensated")
    ax.plot(t_valid, bp_truth, color=C_TRUTH, linestyle="--", alpha=0.9, label="Bandpass Truth")
    ax.plot(t_valid, bp_comp, color=C_COMP, linewidth=2, alpha=0.9, label="Bandpass Compensated")
    
    stats_text = f"Std: {std_pre:.3f} $\\rightarrow$ {std_post:.3f} nT\nIR = {ir:.2f}"
    ax.text(0.02, 0.95, stats_text, transform=ax.transAxes, fontsize=12, verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.9))
    
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Magnetic Field (nT)")
    ax.grid(True, linestyle=":", color=C_GRID)
    ax.legend(loc="upper right")
    plt.tight_layout()
    plt.show()

# ================= 主程序 =================
def main():
    configure_chinese_font()
    print("=" * 60)
    print(f"LSTM Aeromagnetic Compensator - Config Mode")
    print(f"当前配置摘要: {HYPER_PARAMS['note']}")
    print("=" * 60)

    # 加载训练数据
    train_data = load_line_data(CONFIG_TRAIN[0], CONFIG_TRAIN[1])
    if train_data is None: return

    compensator = LSTMRobustCompensator(HYPER_PARAMS)

    # 检查模型是否存在
    if os.path.exists(MODEL_SAVE_PATH):
        success = compensator.load_state(MODEL_SAVE_PATH)
        if not success:
            print("⚠️ 加载失败，开始重新训练...")
            compensator.fit(train_data["mag_in"], train_data["flux_x"], train_data["flux_y"], train_data["flux_z"])
            compensator.save_state(MODEL_SAVE_PATH)
    else:
        print(f"⚠️ 未找到 {MODEL_SAVE_PATH}，开始使用新参数训练...")
        compensator.fit(train_data["mag_in"], train_data["flux_x"], train_data["flux_y"], train_data["flux_z"])
        compensator.save_state(MODEL_SAVE_PATH)

    # [新增] 绘制 Loss 曲线
    print("\n" + "=" * 60)
    print("📉 训练损失曲线")
    print("=" * 60)
    compensator.plot_loss()

    # 结果评估
    print("\n" + "=" * 60)
    print("📊 结果可视化")
    print("=" * 60)
    
    evaluate_and_plot(compensator, train_data, f"Train Set ({CONFIG_TRAIN[1]})")

    # for test_key, test_line, desc in CONFIG_TESTS:
    #     test_data = load_line_data(test_key, test_line)
    #     if test_data:
    #         evaluate_and_plot(compensator, test_data, f"{desc} ({test_line})")

if __name__ == "__main__":
    main()