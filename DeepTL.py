import torch
import torch.nn as nn
import torch.optim as optim
from   torch.utils.data import DataLoader, TensorDataset
import numpy as np
import scipy.signal as signal
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import h5py
import os
from sklearn.preprocessing import StandardScaler


# ================= 1. 硬件与超参数配置 =================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = True  # 加速 LSTM
print(f"🚀 Running on: {DEVICE}")

# 路径配置
DATA_PATHS = {
    'Flt1002': '/home/dxj/datasets/aeromagnetic compensation/Flt1002_train.h5',
    'Flt1006': '/home/dxj/datasets/aeromagnetic compensation/Flt1006_train.h5'
}

# 信号参数
FS = 10.0
SEQ_LEN = 100 

# 训练参数
BATCH_SIZE = 2048
EPOCHS = 80         # 物理融合网络收敛通常比较快
LEARNING_RATE = 0.002
HIDDEN_SIZE = 128   # 128 对于残差补偿已经足够，太大容易过拟合

# 数据集配置
CONFIG_TRAIN = ('Flt1002', 1002.02)
CONFIG_TESTS = [
    ('Flt1002', 1002.20, "Test Set 1 (Same Flight)"),
    ('Flt1006', 1006.06, "Test Set 2 (Generalization)")
]

INPUT_SENSOR = 'mag_5_uc'
TRUTH_SENSOR = 'mag_1_c'
FLUX_SENSOR_PREFIX = 'flux_b'

# ================= 2. 字体配置 =================
def configure_chinese_font():
    font_candidates = ['WenQuanYi Micro Hei', 'SimHei', 'Microsoft YaHei', 'DejaVu Sans']
    for font in font_candidates:
        try:
            if font in set(f.name for f in fm.fontManager.ttflist):
                plt.rcParams['font.sans-serif'] = [font]
                plt.rcParams['axes.unicode_minus'] = False
                return
        except:
            continue

# ================= 3. 核心架构: DeepTL 网络 =================
class PhysicsInformedLSTM(nn.Module):
    def __init__(self, hidden_size=128):
        super(PhysicsInformedLSTM, self).__init__()
        
        # --- 通路 A: 物理线性层 (模拟 TL 模型) ---
        # 输入 18 个物理特征，输出 1 个干扰值
        # bias=False 是物理上的关键：因为磁干扰是感应出来的，没有 Flux 就没有干扰
        self.tl_layer = nn.Linear(18, 1, bias=False) 
        
        # --- 通路 B: LSTM 非线性残差层 ---
        # 输入 3 个原始 Flux，输出残差
        self.lstm = nn.LSTM(input_size=3, hidden_size=hidden_size, num_layers=2, batch_first=True)
        self.fc_residual = nn.Linear(hidden_size, 1)

    def forward(self, flux_raw, tl_features):
        """
        flux_raw: (Batch, Seq, 3) -> 给 LSTM 看
        tl_features: (Batch, Seq, 18) -> 给 线性层 看
        """
        
        # 1. 物理通路预测 (Linear)
        # 这一层负责抓住主要的“线性规律”和“低频趋势”
        pred_physics = self.tl_layer(tl_features)  # Output: (Batch, Seq, 1)
        
        # 2. AI 通路预测 (Non-linear)
        # 这一层负责修补物理公式解释不了的“非线性毛刺”
        lstm_out, _ = self.lstm(flux_raw)
        pred_residual = self.fc_residual(lstm_out) # Output: (Batch, Seq, 1)
        
        # 3. 融合 (物理 + AI)
        total_pred = pred_physics + pred_residual
        
        # 我们只取序列的最后一个点作为当前时刻的预测
        return total_pred[:, -1, :]

# ================= 4. 封装类: DeepTL 补偿器 =================
class DeepTLCompensator:
    def __init__(self, fs=10.0):
        self.fs = fs
        self.model = None
        self.scaler_flux = StandardScaler() # 用于 LSTM 的归一化
        self.scaler_tl = StandardScaler()   # 用于 TL 特征的归一化
        self.trained = False

    def construct_tl_features(self, flux_x, flux_y, flux_z):
        """
        构建经典的 Tolles-Lawson 18 项特征
        注意：这部分不包含在神经网络里，而是作为预处理计算好
        """
        # 计算总场
        B_total = np.sqrt(flux_x**2 + flux_y**2 + flux_z**2 + 1e-6)
        
        # 方向余弦
        u1 = flux_x / B_total
        u2 = flux_y / B_total
        u3 = flux_z / B_total
        
        # 计算导数 (涡流项)
        # 使用 gradient 保证全时域的连续性
        du1 = np.gradient(u1) * self.fs
        du2 = np.gradient(u2) * self.fs
        du3 = np.gradient(u3) * self.fs
        
        # 堆叠 18 项特征
        # 顺序：恒定(3) + 感应(6) + 涡流(9)
        A = np.stack([
            u1, u2, u3,                         
            u1**2, u1*u2, u1*u3,                
            u2**2, u2*u3, u3**2,
            u1*du1, u1*du2, u1*du3,             
            u2*du1, u2*du2, u2*du3,
            u3*du1, u3*du2, u3*du3
        ], axis=1) # Shape: (N, 18)
        
        return A

    def bandpass_filter(self, data, low=0.1, high=0.6, order=4):
        """带通滤波器：用于生成训练目标 (只看高频)"""
        if np.any(np.isnan(data)):
            mask = np.isnan(data)
            clean_data = data.copy()
            clean_data[mask] = np.nanmean(clean_data) if not np.all(mask) else 0
            nyq = 0.5 * self.fs
            b, a = signal.butter(order, [low/nyq, high/nyq], btype='band')
            filtered = signal.filtfilt(b, a, clean_data, axis=0)
            filtered[mask] = np.nan
            return filtered
        else:
            nyq = 0.5 * self.fs
            b, a = signal.butter(order, [low/nyq, high/nyq], btype='band')
            return signal.filtfilt(b, a, data, axis=0)

    def create_sequences(self, X_flux, X_tl, y, seq_len):
        """同时切片：原始 Flux (给LSTM) 和 TL特征 (给Linear)"""
        xs_flux, xs_tl, ys = [], [], []
        for i in range(len(X_flux) - seq_len):
            xs_flux.append(X_flux[i : i+seq_len])
            xs_tl.append(X_tl[i : i+seq_len])
            ys.append(y[i+seq_len])
        return np.array(xs_flux), np.array(xs_tl), np.array(ys)

    def fit(self, mag, flux_x, flux_y, flux_z):
        print(f"⚙️ [训练] DeepTL (物理融合) 模型预处理...")
        print(f"   目标: 仅使用带通滤波后的信号 (Bandpass Target)")
        
        # 1. 准备两套输入
        # A. 原始三轴 (N, 3) -> 给 LSTM
        X_flux_raw = np.stack([flux_x, flux_y, flux_z], axis=1)
        # B. 18项物理特征 (N, 18) -> 给 线性层
        X_tl_raw = self.construct_tl_features(flux_x, flux_y, flux_z)
        
        # 2. 准备目标值 (依然只用带通滤波！)
        # 我们要见证：只学高频，也能拟合低频
        y_target = self.bandpass_filter(mag)
        
        # 3. 清洗
        valid_mask = ~np.isnan(X_flux_raw).any(axis=1) & ~np.isnan(y_target)
        X_flux_clean = X_flux_raw[valid_mask]
        X_tl_clean = X_tl_raw[valid_mask]
        y_clean = y_target[valid_mask]
        
        # 4. 归一化 (分开归一化)
        X_flux_scaled = self.scaler_flux.fit_transform(X_flux_clean)
        X_tl_scaled = self.scaler_tl.fit_transform(X_tl_clean)
        
        # 5. 构建序列
        X_flux_seq, X_tl_seq, y_seq = self.create_sequences(X_flux_scaled, X_tl_scaled, y_clean, SEQ_LEN)
        
        # 转为 Tensor
        t_flux = torch.FloatTensor(X_flux_seq)
        t_tl = torch.FloatTensor(X_tl_seq)
        t_y = torch.FloatTensor(y_seq).unsqueeze(1)
        
        dataset = TensorDataset(t_flux, t_tl, t_y)
        # num_workers=8 加速 CPU 读取
        loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=8, pin_memory=True)
        
        # 6. 初始化模型
        self.model = PhysicsInformedLSTM(hidden_size=HIDDEN_SIZE).to(DEVICE)
        criterion = nn.MSELoss()
        optimizer = optim.Adam(self.model.parameters(), lr=LEARNING_RATE)
        
        print(f"🔥 开始训练 (Batch={BATCH_SIZE}, Epochs={EPOCHS})...")
        self.model.train()
        for epoch in range(EPOCHS):
            total_loss = 0
            for b_flux, b_tl, b_y in loader:
                b_flux, b_tl, b_y = b_flux.to(DEVICE), b_tl.to(DEVICE), b_y.to(DEVICE)
                
                optimizer.zero_grad()
                # 前向传播：同时传入 Flux 和 TL特征
                preds = self.model(b_flux, b_tl)
                loss = criterion(preds, b_y)
                
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            
            if (epoch+1) % 10 == 0:
                print(f"   Epoch [{epoch+1}/{EPOCHS}] Loss: {total_loss/len(loader):.6f}")
        
        self.trained = True
        print("✅ DeepTL 训练完成。")

    def predict(self, flux_x, flux_y, flux_z):
        if not self.trained: return np.zeros(len(flux_x))
        
        # 1. 准备数据
        X_flux_raw = np.stack([flux_x, flux_y, flux_z], axis=1)
        X_tl_raw = self.construct_tl_features(flux_x, flux_y, flux_z)
        
        # 填补 NaN 以便推理
        X_flux_raw = np.nan_to_num(X_flux_raw)
        X_tl_raw = np.nan_to_num(X_tl_raw)
        
        # 归一化
        X_flux_scaled = self.scaler_flux.transform(X_flux_raw)
        X_tl_scaled = self.scaler_tl.transform(X_tl_raw)
        
        num_samples = len(X_flux_scaled)
        predictions = np.zeros(num_samples)
        
        # 2. 构建推理序列
        # 注意：这里为了高性能，我们用列表推导式构建，如果内存不够可以分块
        # 对于 2080Ti，如果数据量 < 10万，直接跑没问题
        input_flux_seqs = []
        input_tl_seqs = []
        
        for i in range(num_samples - SEQ_LEN):
            input_flux_seqs.append(X_flux_scaled[i : i+SEQ_LEN])
            input_tl_seqs.append(X_tl_scaled[i : i+SEQ_LEN])
            
        if len(input_flux_seqs) == 0: return predictions
        
        t_flux = torch.FloatTensor(np.array(input_flux_seqs))
        t_tl = torch.FloatTensor(np.array(input_tl_seqs))
        
        dataset = TensorDataset(t_flux, t_tl)
        # 推理 Batch Size 可以开到很大
        loader = DataLoader(dataset, batch_size=4096, shuffle=False, num_workers=8, pin_memory=True)
        
        self.model.eval()
        raw_preds = []
        
        with torch.no_grad():
            for b_flux, b_tl in loader:
                b_flux, b_tl = b_flux.to(DEVICE), b_tl.to(DEVICE)
                out = self.model(b_flux, b_tl)
                raw_preds.append(out.cpu().numpy())
            
        raw_preds = np.concatenate(raw_preds).flatten()
        
        # 3. 填回结果
        predictions[SEQ_LEN:] = raw_preds
        return predictions

# ================= 5. 辅助与绘图 =================
def load_line_data(file_key, line_num):
    # (这部分代码和你之前的一模一样，保持不变)
    path = DATA_PATHS[file_key]
    if not os.path.exists(path):
        print(f"❌ 文件不存在: {path}")
        return None
        
    print(f"📂 读取 {file_key} -> Line {line_num} ...")
    with h5py.File(path, 'r') as f:
        lines = f['line'][:]
        mask = np.abs(lines - line_num) < 0.001
        
        if np.sum(mask) == 0: return None
            
        data = {}
        if INPUT_SENSOR in f: data['mag_in'] = f[INPUT_SENSOR][mask]
        else: data['mag_in'] = f['mag_1_uc'][mask]
            
        if TRUTH_SENSOR in f: data['mag_truth'] = f[TRUTH_SENSOR][mask]
        elif 'mag_1_lag' in f: data['mag_truth'] = f['mag_1_lag'][mask]
        else: data['mag_truth'] = f['mag_1_uc'][mask]
            
        data['flux_x'] = f[f'{FLUX_SENSOR_PREFIX}_x'][mask]
        data['flux_y'] = f[f'{FLUX_SENSOR_PREFIX}_y'][mask]
        data['flux_z'] = f[f'{FLUX_SENSOR_PREFIX}_z'][mask]
        
        valid = (data['flux_x'] != 0)
        for k in data:
            if isinstance(data[k], np.ndarray): data[k] = data[k][valid]
        return data

def evaluate_and_plot(compensator, data, title_prefix):
    mag_in = data['mag_in']       
    mag_truth = data['mag_truth'] 
    
    # 预测
    interference = compensator.predict(data['flux_x'], data['flux_y'], data['flux_z'])
    mag_comp = mag_in - interference 
    
    # 指标计算 (IR)
    noise_pre = compensator.bandpass_filter(mag_in)
    noise_post = compensator.bandpass_filter(mag_comp)
    valid = ~np.isnan(noise_pre) & ~np.isnan(noise_post)
    valid[:SEQ_LEN] = False # 忽略开头
    std_pre = np.std(noise_pre[valid])
    std_post = np.std(noise_post[valid])
    ir = std_pre / std_post if std_post > 0 else 0
    print(f"\n📊 [{title_prefix}] IR: {ir:.2f} (Std: {std_pre:.3f} -> {std_post:.3f})")

    # 绘图
    t = np.arange(len(mag_in)) / FS
    plt.figure(figsize=(14, 8))
    
    # Detrend 只是为了绘图好看，看看趋势对不对
    dt_in = signal.detrend(mag_in[valid])
    dt_comp = signal.detrend(mag_comp[valid])
    dt_truth = signal.detrend(mag_truth[valid])
    t_valid = t[valid]
    
    plt.title(f"{title_prefix} (DeepTL): Physics + AI Fusion", fontsize=14)
    plt.plot(t_valid, dt_in, color='salmon', alpha=0.5, label='Original')
    plt.plot(t_valid, dt_truth, color='black', linestyle='--', linewidth=2, label='Truth (Mag1)')
    plt.plot(t_valid, dt_comp, color='blue', linewidth=1.5, label='DeepTL Compensated')
    
    plt.xlabel("Time (s)")
    plt.ylabel("Magnetic Field (nT)")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.show()

# ================= 6. 主程序 =================
def main():
    configure_chinese_font()
    
    print("="*50)
    print("🚀 DeepTL 深度物理融合补偿器 (Training without True Truth)")
    print("="*50)
    
    train_key, train_line = CONFIG_TRAIN
    train_data = load_line_data(train_key, train_line)
    
    if train_data is None: return
        
    compensator = DeepTLCompensator(fs=FS)
    
    # 🔥 注意：这里我没有传 mag_truth！
    # fit 函数只接收 mag_in (脏数据)
    compensator.fit(train_data['mag_in'], 
                    train_data['flux_x'], 
                    train_data['flux_y'], 
                    train_data['flux_z'])
                    
    print("\n" + "="*50)
    print("🧪 验证对比")
    print("="*50)
    
    for test_key, test_line, desc in CONFIG_TESTS:
        test_data = load_line_data(test_key, test_line)
        if test_data:
            evaluate_and_plot(compensator, test_data, f"{desc} (Line {test_line})")

if __name__ == "__main__":
    main()