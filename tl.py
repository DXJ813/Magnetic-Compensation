import h5py
import numpy as np
import scipy.signal as signal
import matplotlib.pyplot as plt
import os
import matplotlib.font_manager as fm


# ================= 科研配色定义 =================
C_TRUTH = "#F40606"  # 代表真值基准
C_RAW = "#FE7004"  # 代表原始的、受污染的输入
C_COMP = "#009EF9"  # 代表补偿后的结果
C_INTER = "#06F9B8"  # 代表预测的干扰信号
C_GRID = "#B0B0B0"  # 用于网格线

# 设置全局绘图风格参数 (可选，统一字体等)
plt.rcParams.update(
    {
        "font.size": 12,
        "axes.linewidth": 1.2,
        "axes.labelsize": 12,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.fontsize": 11,
        "font.family": "sans-serif",
    }
)

# ================= 数据集位置 =================
DATA_PATHS = {
    "Flt1002": "/home/dxj/datasets/aeromagnetic compensation/Flt1002_train.h5",
    "Flt1003": "/home/dxj/datasets/aeromagnetic compensation/Flt1003_train.h5",
    "Flt1007": "/home/dxj/datasets/aeromagnetic compensation/Flt1007_train.h5",
}
FS = 10.0  # 采样频率
RIDGE_ALPHA = 0.001  # 岭回归正则化系数

# --- 数据集划分 ---
CONFIG_TRAIN = ("Flt1002", 1002.02)
CONFIG_TESTS = [("Flt1003", 1003.02, "Test Set 2"), ("Flt1007", 1007.02, "Test Set 3")]

# --- 传感器定义 ---
INPUT_SENSOR = "mag_5_uc"  # 输入mag5
TRUTH_SENSOR = "mag_1_c"  # 真值mag1
FLUX_SENSOR = "flux_b"  # 磁通门b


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


class TLModul:
    def __init__(self, fs=10.0):
        self.fs = fs
        self.coeffs = None

    def bandpass_filter(self, data, low=0.1, high=0.6, order=4):

        # 检查数据里是否有NaN
        if np.any(np.isnan(data)):

            # 记录坏点位置
            mask = np.isnan(data)
            # 复制数据，避免修改原始数据
            clean_data = data.copy()
            # 用平均值填补坏点
            clean_data[mask] = np.nanmean(clean_data) if not np.all(mask) else 0
            # 计算奈奎斯特频率
            nyq = 0.5 * self.fs
            # 设计巴特沃斯滤波器
            # b, a 是滤波器的系数（分子分母多项式）
            # [low/nyq, high/nyq] 是归一化频率，只留 0.1Hz 到 0.6Hz 的信号
            # btype='band' 表示“带通”滤波器
            b, a = signal.butter(order, [low / nyq, high / nyq], btype="band")
            # 零相位滤波
            # filtfilt 正向滤一遍，反向再滤一遍
            # 确保滤完后的波峰位置不发生位移（消除相位滞后）
            # axis=0 表示沿着时间轴（行）方向滤波
            filtered = signal.filtfilt(b, a, clean_data, axis=0)
            # 还原坏点
            filtered[mask] = np.nan

            # 8. 返回处理好的干净信号
            return filtered

        else:
            # 如果数据很完美，没有坏点
            nyq = 0.5 * self.fs
            b, a = signal.butter(order, [low / nyq, high / nyq], btype="band")
            return signal.filtfilt(b, a, data, axis=0)

    def construct_tl_matrix(self, flux_x, flux_y, flux_z):
        """
        构建 Tolles-Lawson 18项干扰特征矩阵
        输入：flux_x, flux_y, flux_z
        输出：A (N行 x 18列 的大矩阵)
        """
        # 计算总磁场强度
        B_total = np.sqrt(flux_x**2 + flux_y**2 + flux_z**2)

        # 安全检查
        # 标记总场太小的或者是NaN的
        bad_mask = (B_total < 1000.0) | np.isnan(B_total)

        # 复制一份 B_total，以免修改原始数据
        B_safe = B_total.copy()
        # 把坏点的地方填成 1.0
        B_safe[bad_mask] = 1.0

        # 计算方向余弦 (Direction Cosines: u1, u2, u3)
        # 把 X, Y, Z 轴的数据归一化。
        # u1 代表：地磁场矢量与飞机机头方向（X轴）夹角的余弦值。
        # 它的范围永远在 -1 到 +1 之间，代表“姿态”。
        u1 = flux_x / B_safe
        u2 = flux_y / B_safe
        u3 = flux_z / B_safe

        # 计算方向余弦的时间导数
        # np.gradient 计算的是“每两个样本之间的变化量”
        # 乘以 self.fs 把单位变成“每秒的变化量” (1/s)
        # 这对于计算“涡流干扰”(Eddy Current) 至关重要，因为涡流是由磁通变化率产生的（楞次定律）。
        du1 = np.gradient(u1) * self.fs
        du2 = np.gradient(u2) * self.fs
        du3 = np.gradient(u3) * self.fs

        # 初始化特征矩阵 A
        # n 是数据长度，18 是 T-L 模型的标准项数
        n = len(flux_x)
        A = np.zeros((n, 18))

        # --- 第一类干扰 ---
        # 恒定磁场干扰 (Permanent Magnetism) - 3项
        # 物理来源：飞机上的铁磁性零件，它们固定在飞机上。
        # 数学形式：线性项 (u1, u2, u3)
        A[:, 0], A[:, 1], A[:, 2] = u1, u2, u3

        # --- 第二类干扰 ---
        # 感应磁场干扰 (Induced Magnetism) - 6项
        # 物理来源：软铁材料被地磁场磁化了。
        # 磁化强度取决于角度，所以是方向余弦的乘积。
        # 数学形式：平方项和交叉项 (u1², u1*u2, ...)
        A[:, 3] = u1**2
        A[:, 4] = u1 * u2
        A[:, 5] = u1 * u3
        A[:, 6] = u2**2
        A[:, 7] = u2 * u3
        A[:, 8] = u3**2

        # --- 第三类干扰 ---
        # 涡流干扰 (Eddy Current) - 9项
        # 物理来源：飞机的金属蒙皮是个导体，当飞机转动切割磁感线时，蒙皮上会产生电流，电流又产生磁场（楞次定律）。
        # 所以它取决于“当前的角度 (u)” 乘以 “转动的速度 (du)”。
        A[:, 9] = u1 * du1
        A[:, 10] = u1 * du2
        A[:, 11] = u1 * du3
        A[:, 12] = u2 * du1
        A[:, 13] = u2 * du2
        A[:, 14] = u2 * du3
        A[:, 15] = u3 * du1
        A[:, 16] = u3 * du2
        A[:, 17] = u3 * du3

        # 还原坏点
        A[bad_mask, :] = np.nan

        return A

    def fit(self, mag, flux_x, flux_y, flux_z, alpha=0.1):

        print(f"[训练] 构建特征矩阵并求解 (Ridge Alpha={alpha})...")

        A_full = self.construct_tl_matrix(flux_x, flux_y, flux_z)
        y_filt = self.bandpass_filter(mag)
        # A_filt也要进行带通滤波！！！！！！
        A_filt = self.bandpass_filter(A_full)

        valid_idx = ~np.isnan(A_filt).any(axis=1) & ~np.isnan(y_filt)
        A_train = A_filt[valid_idx]
        y_train = y_filt[valid_idx]

        if len(y_train) < 100:
            print("❌ 有效训练样本不足！")
            return None

        ATA = A_train.T @ A_train  # 计算自相关矩阵，@矩阵乘法
        ATA_ridge = ATA + alpha * np.eye(ATA.shape[0])  # 加入岭回归正则项
        ATy = A_train.T @ y_train  # 计算互相关向量

        # self.coeffs是T-L系数，18个
        self.coeffs = np.linalg.solve(
            ATA_ridge, ATy
        )  # linalg是NumPy的线性代数子模块，solve求解线性矩阵方程

        # 1. 物理干扰强度
        # 物理意义：将算出的系数代回方程，看飞机到底产生了多大大幅值的干扰噪声 (nT)
        pred_interference = A_train @ self.coeffs
        intensity_nt = np.std(pred_interference)
        # 2. 多重共线性诊断
        # 物理意义：特征矩阵的"病态"程度。值越大，多重共线性越严重，解越不稳定。
        # 公式：kappa = sigma_max / sigma_min (最大奇异值/最小奇异值)
        # 阈值参考：<100(健康), >1000(轻微共线性), >10000(严重共线性，必须用岭回归)
        cond_num = np.linalg.cond(A_train)
        # 3. 耦合复杂度 (L1 Norm)
        l1_norm = np.mean(np.abs(self.coeffs))

        print(f"✅ 训练成功。模型诊断报告:")
        print(f"[1] 干扰强度 (物理): {intensity_nt:.2f} nT  (飞机在机动时产生的实际磁噪声)")
        print(f"[2] 磁性脏度 (L1模): {l1_norm:.4f}          (系数平均大小，反映机体磁性耦合程度)")
        print(f"[3] 矩阵病态 (Cond): {cond_num:.2e}         (多重共线性程度，越大越依赖正则化)")

        return self.coeffs

    # 预测
    def predict(self, flux_x, flux_y, flux_z):
        if self.coeffs is None:
            return np.zeros(len(flux_x))
        A = self.construct_tl_matrix(flux_x, flux_y, flux_z)
        return A @ self.coeffs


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
    mag_in = data["mag_in"]  # Dirty
    mag_truth = data["mag_truth"]  # Truth

    # 预测与补偿
    interference = compensator.predict(data["flux_x"], data["flux_y"], data["flux_z"])
    mag_comp = mag_in - interference

    # 指标计算
    noise_pre = compensator.bandpass_filter(mag_in)
    noise_post = compensator.bandpass_filter(mag_comp)

    valid = ~np.isnan(noise_pre) & ~np.isnan(noise_post)
    std_pre = np.std(noise_pre[valid])
    std_post = np.std(noise_post[valid])
    ir = std_pre / std_post if std_post > 0 else 0

    print(f"\n📊 [{title_prefix}] IR: {ir:.2f} (Std: {std_pre:.3f} -> {std_post:.3f})")

    # ================= 绘图 1: 时域总览 =================
    t_axis = np.arange(len(mag_in)) / FS

    # 1. 创建画布和子图
    fig, (ax1, ax2) = plt.subplots(nrows=2, ncols=1, sharex=True, figsize=(14, 10))

    # --- 子图 1: 补偿效果对比 (去趋势) ---
    dt_in    = signal.detrend(mag_in[valid])
    dt_comp  = signal.detrend(mag_comp[valid])
    dt_truth = signal.detrend(mag_truth[valid])
    t_valid = t_axis[valid]
    interf_valid = interference[valid]  # 假设干扰也要切片对齐

    ax1.set_title(
        f"{title_prefix}: Compensation Results (Detrended)",
        fontsize=14,
        fontweight="bold",
    )

    ax1.plot(
        t_valid,
        dt_in,
        color=C_RAW,
        alpha=0.4,
        linewidth=1.2,
        label="Original Mag5 (Input Data)",
    )
    ax1.plot(
        t_valid,
        interf_valid,
        color=C_INTER,
        linewidth=1.5,
        alpha=0.6,
        linestyle="-",
        label="Predicted Interference",
    )
    ax1.plot(
        t_valid,
        dt_truth,
        color=C_TRUTH,
        linewidth=1.5,
        alpha=0.9,
        label="Mag1 Truth",
    )
    ax1.plot(
        t_valid,
        dt_comp,
        color=C_COMP,
        linewidth=2,
        alpha=0.9,
        label="Mag5 Compensate",
    )

    ax1.set_ylabel("Magnetic Field (nT)")
    legend1 = ax1.legend(
        loc="upper right", frameon=True, shadow=False, edgecolor="#CCCCCC"
    )
    legend1.get_frame().set_alpha(0.9)  # 图例背景稍微透明一点
    ax1.grid(True, which="both", linestyle=":", color=C_GRID, linewidth=1)

    # --- 子图 2: 原始总场数据 ---
    ax2.set_title(
        "Raw Total Field Data (DC Component Included)", fontsize=12, fontweight="bold"
    )

    ax2.plot(
        t_valid,
        mag_in[valid],
        color=C_RAW,
        linewidth=1.5,
        alpha=0.7,
        label="Raw Mag5",
    )
    ax2.plot(
        t_valid,
        mag_truth[valid],
        color=C_TRUTH,
        linewidth=1.5,
        label="Raw Mag1",
    )
    ax2.plot(
        t_valid,
        mag_comp[valid],
        color=C_COMP,
        linewidth=2,
        alpha=0.9,
        label="Mag5 Compensate",
    )

    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Total Field (nT)")
    legend2 = ax2.legend(
        loc="upper right", frameon=True, shadow=False, edgecolor="#CCCCCC"
    )
    legend2.get_frame().set_alpha(0.9)
    ax2.grid(True, which="both", linestyle=":", color=C_GRID, linewidth=1)

    plt.tight_layout()
    plt.subplots_adjust(hspace=0.15)  # 微调子图间距
    plt.show()

    # ================= 绘图 2: 带通滤波后的频段评估图 =================
    fig_bp = plt.figure(figsize=(14, 6))
    ax_bp = plt.gca()
    ax_bp.set_title(
        f"{title_prefix}: Bandpass Filtered Signals (0.1 - 0.6 Hz) -> The 'IR' View",
        fontsize=14,
        fontweight="bold",
    )

    # 带通滤波
    bp_in    = compensator.bandpass_filter(mag_in)
    bp_comp  = compensator.bandpass_filter(mag_comp)
    bp_truth = compensator.bandpass_filter(mag_truth)

    bp_in_valid = bp_in[valid]
    bp_comp_valid = bp_comp[valid]
    bp_truth_valid = bp_truth[valid]

    ax_bp.plot(
        t_valid,
        bp_in_valid,
        color=C_RAW,
        alpha=0.4,
        linewidth=1.2,
        label="Bandpass Uncompensated",
    )
    ax_bp.plot(
        t_valid,
        bp_truth_valid,
        color=C_TRUTH,
        linestyle="--",
        linewidth=2,
        alpha=0.9,
        label="Bandpass Truth",
    )
    ax_bp.plot(
        t_valid,
        bp_comp_valid,
        color=C_COMP,
        linewidth=2,
        alpha=0.9,
        label="Bandpass Compensated",
    )

    ax_bp.set_xlabel("Time (s)")
    ax_bp.set_ylabel("Magnetic Field (nT)")

    std_pre = np.std(bp_in_valid)
    std_post = np.std(bp_comp_valid)
    ir_text = f"Std: {std_pre:.3f} $\\rightarrow$ {std_post:.3f} nT\nImprovement Ratio (IR) = {std_pre/std_post:.1f}"

    ax_bp.text(
        0.02,
        0.95,
        ir_text,
        transform=ax_bp.transAxes,
        fontsize=12,
        verticalalignment="top",
        bbox=dict(
            boxstyle="round,pad=0.4", facecolor="white", edgecolor="#CCCCCC", alpha=0.9
        ),
    )

    legend_bp = ax_bp.legend(
        loc="upper right", frameon=True, shadow=False, edgecolor="#CCCCCC"
    )
    legend_bp.get_frame().set_alpha(0.9)
    ax_bp.grid(True, which="both", linestyle=":", color=C_GRID, linewidth=1)

    plt.tight_layout()
    plt.show()


def main():

    configure_chinese_font()

    print("=" * 50)
    print("阶段一: 训练 T-L 模型 (使用 1002.02)")
    print("=" * 50)

    train_key, train_line = CONFIG_TRAIN
    train_data = load_line_data(train_key, train_line)

    if train_data is None:
        return

    compensator = TLModul(fs=FS)
    compensator.fit(
        train_data["mag_in"],
        train_data["flux_x"],
        train_data["flux_y"],
        train_data["flux_z"],
        alpha=RIDGE_ALPHA,
    )
    evaluate_and_plot(compensator, train_data, f"(train_data)")

    print("\n" + "=" * 50)
    print("阶段二: 验证对比")
    print("=" * 50)

    for test_key, test_line, desc in CONFIG_TESTS:
        test_data = load_line_data(test_key, test_line)
        if test_data:
            evaluate_and_plot(compensator, test_data, f"(test_line)")


if __name__ == "__main__":
    main()
