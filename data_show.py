import h5py
import numpy as np
import matplotlib.pyplot as plt
import os
import matplotlib.font_manager as fm

# ================= 配置区域 =================
FILE_PATH = '/home/dxj/datasets/aeromagnetic compensation/Flt1002_train.h5'
PLOTS_PER_PAGE = 8
# ===========================================

# --- 1. 设置中文字体 ---
def configure_chinese_font():
    font_candidates = ['WenQuanYi Micro Hei', 'SimHei', 'Microsoft YaHei', 'Noto Sans CJK SC']
    found = False
    for font in font_candidates:
        if font in set(f.name for f in fm.fontManager.ttflist):
            plt.rcParams['font.sans-serif'] = [font]
            plt.rcParams['axes.unicode_minus'] = False
            found = True
            break
    if not found:
        print("⚠️ 未检测到中文字体，建议安装 fonts-wqy-microhei")

# --- 2. 单位映射 (严格匹配 readme.txt) ---
def get_unit(key):
    # 磁场 [cite: 659-663]
    if key.startswith('flux_') or key.startswith('mag_') or key == 'diurnal':
        return 'nT'
    
    # 角度 - 度 (Degrees) [cite: 658]
    if key in ['lat', 'lon', 'ins_roll', 'ins_pitch', 'ins_yaw']:
        return 'deg (°)'
    
    # 角度 - 弧度 (Radians) [cite: 664]
    if key in ['ins_wander', 'ins_lat', 'ins_lon']:
        return 'rad (弧度)'
    
    # 距离/高度 (Meters) [cite: 657-658]
    if key.startswith('utm_') or key in ['msl', 'baro', 'ins_alt']:
        return 'm (米)'
    
    # 速度 (Velocity) [cite: 665]
    if key.startswith('ins_v'):
        return 'm/s'
    
    # 加速度 (Acceleration) [cite: 664]
    if key.startswith('ins_acc'):
        return 'm/s²'
    
    # 电流 [cite: 665-666]
    if key.startswith('cur_'):
        return 'A (安培)'
    
    # 电压 [cite: 666-667]
    if key.startswith('vol_'):
        return 'V (伏特)'
        
    return 'Value'

# --- 3. 中文标签映射 (补全 INS 数据) ---
LABEL_MAP = {
    # 基础信息
    'tt': 'UTC时间',
    'lat': 'GPS 纬度 (WGS-84)', 
    'lon': 'GPS 经度 (WGS-84)',
    'msl': 'GPS 海拔 (Geoid)', 
    'baro': '气压高度',
    'utm_x': 'UTM X 坐标',
    'utm_y': 'UTM Y 坐标',
    'utm_z': 'GPS 高度 (WGS-84)',

    # 惯导姿态 (INS Attitude) [cite: 658-659]
    'ins_roll': '惯导: 滚转角 (Roll)', 
    'ins_pitch': '惯导: 俯仰角 (Pitch)', 
    'ins_yaw': '惯导: 偏航角 (Yaw)',
    'ins_wander': '惯导: 游移角 (Wander)',

    # 惯导位置与速度 (INS Pos/Vel) 
    'ins_lat': '惯导: 纬度 (Computed Lat)',
    'ins_lon': '惯导: 经度 (Computed Lon)',
    'ins_alt': '惯导: 高度 (WGS-84)',
    'ins_vn':  '惯导: 北向速度 (North Vel)',
    'ins_vw':  '惯导: 西向速度 (West Vel)',
    'ins_vu':  '惯导: 垂向速度 (Up Vel)',

    # 惯导加速度 (INS Acc) [cite: 664]
    'ins_acc_x': '惯导: X轴加速度',
    'ins_acc_y': '惯导: Y轴加速度',
    'ins_acc_z': '惯导: Z轴加速度',

    # 磁力仪
    'mag_1_uc': '磁力仪1(尾椎): 未补偿', 
    'mag_1_c': '磁力仪1: 真值(已补偿)',
    'diurnal': '基站日变观测值',

    # 电子设备
    'cur_com_1': '电流: 无线电1', 
    'cur_tank':  '电流: 燃油泵',
    'cur_flap':  '电流: 襟翼电机', 
    'cur_strb':  '电流: 频闪灯',
    'vol_block': '电压: Block', 
    'cur_ac_hi': '电流: 空调(高)',
    'cur_ac_lo': '电流: 空调(低)'
}

def get_label(key):
    if key in LABEL_MAP: return LABEL_MAP[key]
    if key.startswith('flux_'):
        parts = key.split('_')
        return f"磁通门{parts[1].upper()}: {parts[2].upper()}轴"
    return key

# --- 4. 分页绘图 ---
def plot_paged_group(time_axis, data_dict, group_name):
    if not data_dict: return

    keys = sorted(list(data_dict.keys()))
    n_total = len(keys)
    n_pages = (n_total + PLOTS_PER_PAGE - 1) // PLOTS_PER_PAGE
    
    print(f"  -> [{group_name}] 共 {n_total} 个变量，生成 {n_pages} 个窗口。")

    for page in range(n_pages):
        start_idx = page * PLOTS_PER_PAGE
        end_idx = min((page + 1) * PLOTS_PER_PAGE, n_total)
        page_keys = keys[start_idx:end_idx]
        
        n_plots = len(page_keys)
        cols = 2 if n_plots > 1 else 1
        rows = (n_plots + 1) // 2
        
        fig, axes = plt.subplots(rows, cols, figsize=(15, 3.5 * rows), sharex=True)
        fig.suptitle(f"{group_name} (第 {page+1}/{n_pages} 页)", fontsize=16)
        
        if n_plots > 1: axes = axes.flatten()
        else: axes = [axes]
            
        for i, ax in enumerate(axes):
            if i < n_plots:
                key = page_keys[i]
                data = data_dict[key]
                valid_mask = ~np.isnan(data)
                
                ax.plot(time_axis[valid_mask], data[valid_mask], linewidth=0.8)
                ax.set_title(get_label(key), fontsize=11, fontweight='bold', color='#333333')
                ax.set_ylabel(get_unit(key), fontsize=10, color='darkblue')
                ax.grid(True, linestyle='--', alpha=0.6)
            else:
                ax.axis('off')
        
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])

def main():
    configure_chinese_font()
    if not os.path.exists(FILE_PATH):
        print(f"❌ 找不到文件: {FILE_PATH}"); return

    try:
        with h5py.File(FILE_PATH, 'r') as f:
            # === 步骤 1: 智能扫描与摘要 ===
            # 这里不仅处理标量，还处理“数值恒定不变的数组”
            summary_info = {}
            valid_keys = [] 
            
            print("\n" + "="*40)
            print(f" 📂 数据集智能摘要")
            print("="*40)
            
            # 获取时间轴用于计算
            tt = f['tt'][:] if 'tt' in f else np.arange(len(f[list(f.keys())[0]]))
            t_norm = tt - tt[0]
            
            for key in f.keys():
                dset = f[key]
                
                # 情况A: 真正的标量 (shape is empty)
                if dset.shape == ():
                    val = dset[()]
                    if isinstance(val, bytes): val = val.decode('utf-8')
                    summary_info[key] = val
                    continue

                # 情况B: 数组，但需要检查是否为恒定值 (Constant Array)
                data = dset[:]
                # 剔除 NaN 后检查最大最小值
                clean_data = data[~np.isnan(data)]
                
                if len(clean_data) > 0 and (np.min(clean_data) == np.max(clean_data)):
                    # 如果最大值等于最小值，说明是常数，不需要画图
                    summary_info[key] = clean_data[0] # 取第一个值作为代表
                else:
                    # 数值有变化，这才是有用的波形数据
                    valid_keys.append(key)
            
            # 打印摘要 (包含 Year, Flight, Line, DOY 等)
            # 这里的顺序是手动指定的常用字段，其他自动放入 "其他常数"
            priority_keys = ['year', 'doy', 'flight', 'line']
            for k in priority_keys:
                if k in summary_info:
                    print(f" 🔹 {k.upper():<10}: {summary_info.pop(k)}")
            
            # 打印剩下的常数 (如果有)
            if summary_info:
                print("-" * 20)
                print(" 其他恒定参数 (不绘图):")
                for k, v in summary_info.items():
                    print(f"  - {k}: {v}")
            
            print(f" ⏱️ 采样点数  : {len(tt)}")
            print(f" ⏳ 飞行时长  : {t_norm[-1]:.2f} 秒")
            print("="*40 + "\n")

            # === 步骤 2: 数据分类 ===
            groups = {
                '标量磁力仪 (Scalar Mag)': {},
                '矢量磁通门 (Vector Fluxgate)': {},
                '位置与导航 (Position & INS)': {},
                '电子设备 (OBE Electrical)': {}
            }

            print("正在分类动态数据...")
            for key in valid_keys:
                if key == 'tt': continue
                data = f[key][:]
                
                if key.startswith('flux_'):
                    groups['矢量磁通门 (Vector Fluxgate)'][key] = data
                elif key.startswith('mag_') or key == 'diurnal':
                    groups['标量磁力仪 (Scalar Mag)'][key] = data
                elif key.startswith('cur_') or key.startswith('vol_'):
                    groups['电子设备 (OBE Electrical)'][key] = data
                else:
                    groups['位置与导航 (Position & INS)'][key] = data

            # === 步骤 3: 绘图 ===
            print("正在生成图表...")
            plot_paged_group(t_norm, groups['标量磁力仪 (Scalar Mag)'], '标量磁力仪')
            plot_paged_group(t_norm, groups['矢量磁通门 (Vector Fluxgate)'], '矢量磁通门')
            plot_paged_group(t_norm, groups['位置与导航 (Position & INS)'], '位置与导航')
            plot_paged_group(t_norm, groups['电子设备 (OBE Electrical)'], '机载电子设备')

            print("✅ 完成！")
            plt.show()

    except Exception as e:
        print(f"❌ 错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()