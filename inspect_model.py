import torch
import os
import sys
import json
import numpy as np
import matplotlib.pyplot as plt

np.set_printoptions(linewidth=200, precision=4, suppress=True)

def inspect_checkpoint(path):
    print("=" * 60)
    print(f"🔍 正在检查模型文件: {path}")
    print("=" * 60)

    if not os.path.exists(path):
        print(f"❌ 错误: 找不到文件 {path}")
        return

    try:
        checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    except Exception as e:
        print(f"❌ 读取失败\n错误详情: {e}")
        return

    # ================= 1. 读取配置与备注 =================
    print("\n训练配置 (Config & Note)")
    if 'config' in checkpoint:
        cfg = checkpoint['config']
        print(json.dumps(cfg, indent=4, ensure_ascii=False))
        
        if 'note' in cfg:
            print(f"\n备注: \033[1;33m{cfg['note']}\033[0m")
    else:
        print("⚠️  此模型未包含 Config 信息 (可能是旧版本代码训练的)")

    # ================= 2. 训练状态与 Loss 分析 (新增) =================
    print("\n训练状态与 Loss 分析")
    is_trained = checkpoint.get('trained', False)
    status = "✅ 已训练完成" if is_trained else "⚠️ 未训练 / 训练中断"
    print(f"训练状态: {status}")

    # 读取 Loss 历史
    loss_hist = checkpoint.get('loss_history', [])
    if loss_hist:
        print(f"记录轮数: {len(loss_hist)} Epochs")
        print(f"初始 Loss: {loss_hist[0]:.6f}")
        print(f"最终 Loss: \033[1;32m{loss_hist[-1]:.6f}\033[0m") # 绿色高亮最终结果
        
        # === 绘制 Loss 曲线 ===
        print(">> 正在生成 Loss 曲线图...")
        try:
            plt.figure(figsize=(10, 5))
            plt.plot(loss_hist, label='Training Loss', color='#FF5722', linewidth=2)
            plt.title(f"Loss Curve (Final: {loss_hist[-1]:.6f})")
            plt.xlabel("Epoch")
            plt.ylabel("Loss")
            plt.grid(True, linestyle=":", alpha=0.6)
            plt.legend()
            plt.tight_layout()
            plt.show()
        except Exception as e:
            print(f"⚠️ 无法绘图: {e}")
    else:
        print("⚠️  未找到 Loss 历史记录")

    # ================= 3. 检查数据归一化器 =================
    print("\n归一化参数检查")
    if 'scaler_x' in checkpoint and 'scaler_y' in checkpoint:
        sx = checkpoint['scaler_x']
        sy = checkpoint['scaler_y']
    
        print(f"输入 Scaler (Flux): Mean={sx.mean_}, Var={sx.var_}")
        print(f"输出 Scaler (Mag) : Mean={sy.mean_}, Var={sy.var_}")
        
        if sx.mean_ is None or sy.mean_ is None:
             print("⚠️  警告: Scaler似乎未被拟合 (均值为None)！")
    else:
        print("❌ 未找到归一化器 (Scaler)，模型可能无法正常预测。")

    # ================= 4. 检查网络权重维度 =================
    print("\n神经网络权重概览")
    if 'model_state' in checkpoint:
        state_dict = checkpoint['model_state']
        print(f"包含层数: {len(state_dict)} 个权重张量")
        
        # 只打印前几层的信息，避免刷屏
        print("关键层维度:")
        for key, tensor in state_dict.items():
            # 只显示 LSTM 层的权重和 输出层 FC 的权重
            if 'lstm.weight' in key or 'fc.' in key:
                print(f" - {key:<20} | Shape: {list(tensor.shape)}")
    else:
        print("❌ 未找到模型权重数据 (model_state)。")

    print("\n" + "=" * 60)
    print("检查完成。")
    print("=" * 60)

if __name__ == "__main__":

    os.system('cls' if os.name == 'nt' else 'clear') 
    
    default_path = "/home/dxj/Models/TL model/lstm_model2.pth"
    if len(sys.argv) > 1:
        target_path = sys.argv[1]
    else:
        target_path = default_path
        
    inspect_checkpoint(target_path)