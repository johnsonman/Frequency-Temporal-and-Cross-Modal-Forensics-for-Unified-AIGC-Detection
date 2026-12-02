# 面向统一 AIGC 检测的频率–时间与跨模态取证

[English](README.md) | **简体中文**

一个面向 AI 生成**图像、视频与音频**的统一检测器，基于共享 CLIP 主干，并结合频域取证、
时序聚合与门控跨模态融合。

![多模态架构](docs/architecture/01_multimodal_full.svg)

**在线演示：** <https://johnsonman.github.io/Frequency-Temporal-and-Cross-Modal-Forensics-for-Unified-AIGC-Detection/>
—— 拖入一张图片或一段音频，页面会在浏览器内计算启发式特征族（FFT 能量比、SRM 残差、
局部方差、块效应、颜色熵、谱平坦度、过零率、MFCC）。其中的 **Neural** 卡片还会通过
onnxruntime-web（WebGPU，WASM 回退）运行训练好的 DeiT-Small 分类器（INT8 ONNX，23 MB）。
页面自带 EN / 中文切换。不上传、无服务器；CLIP ViT-B/16、Wav2Vec2 与门控融合头仍需在本地
用 PyTorch 运行。

---

## 概览

系统将每种模态送入独立分支，再用可靠性感知门控进行融合：

```
image ──► Φ_img ──┐
video ──► Φ_vid ──┼──► X-Cons ──► G-Fuse ──► p(real) / p(fake)
audio ──► Φ_aud ──┘
```

每个分支都会输出单模态概率、嵌入向量，以及用于支撑判定的中间取证证据（注意力图、
滤波器响应、语谱图）。

---

## 效果展示

以下为逐模块诊断脚本（`_test_image_modules.py`、`_audio_modules.py`、
`_audio_compare.py`）的输出。图像侧面板保留中文标注，音频对比面板为英文。

### 端到端校准结果

使用校准后的检测器进行单图推理：四叉树 SRM 残差、FFT 幅度谱、ViT 注意力回溯、DCT 系数、
DWT 小波细节、各模态 SGA 门控融合权重、多层 CLS token 演化，以及最终的校准判定
（真实 0.254 / 伪造 1.000）。

![校准检测结果](docs/showcase/00_results_overview.jpg)

### 图像分支 —— 12 面板逐模块分解

输入、CLIP 预处理、12 层注意力回溯、分类器输出、SRM 残差滤波器、SRM 1×1 投影、
FFT 幅度与相位、MSFF 尺度注意力、层间 CLS 相似度、特征范数与门控权重。

![图像模块面板](docs/showcase/01_image_module_panels.jpg)

| 模块汇总 | 取证汇总 |
|---|---|
| ![模块汇总](docs/showcase/02_image_module_summary.jpg) | ![取证汇总](docs/showcase/03_image_forensics_summary.jpg) |

### 音频分支 —— 逐层注意力

六个 Transformer 层各自的 CLS→Patch 注意力。靠后的层会集中在有效语音区域，
忽略尾部补零片段。

![音频逐层注意力](docs/showcase/04_audio_layer_attention.jpg)

### 音频分支 —— 真实 vs AI 生成

| 全频带频谱 | Log-Mel 语谱图 |
|---|---|
| ![频谱轮廓](docs/showcase/05_audio_spectral_profile.jpg) | ![Log-Mel 对比](docs/showcase/06_audio_logmel_vs_real.jpg) |

| 注意力对比 | 判别性指标 |
|---|---|
| ![注意力对比](docs/showcase/07_audio_attention_vs_real.jpg) | ![指标柱状图](docs/showcase/08_audio_metric_bars.jpg) |

---

## 模型组成

| 模块 | 类 | 文件 |
|---|---|---|
| 图像分支 | `ImageBranch` | `models/image_branch.py` |
| ├ 空间富模型残差滤波器 | `SRMFilter` | `models/image_branch.py` |
| ├ FFT 幅度/相位取证 | `FFTFeatureExtractor` | `models/image_branch.py` |
| ├ 多尺度特征融合（L3/L6/L12） | `MultiScaleFeatureFusion` | `models/image_branch.py` |
| └ 全局 + 局部取证融合 | `LocalForensicsBranch` | `models/image_branch.py` |
| 视频分支 | `VideoBranch` | `models/video_branch.py` |
| ├ 序列聚合 | `ManbaAggregation` | `models/video_branch.py` |
| ├ 跨帧注意力 | `CrossFrameAttention` | `models/video_branch.py` |
| └ 时序聚合 | `TAggregation` | `models/video_branch.py` |
| 音频分支 | `AudioBranch` | `models/audio_branch.py` |
| ├ Log-Mel CNN | `LogMelCNN` | `models/audio_branch.py` |
| └ 注意力池化（Wav2Vec2 主干） | `AttentionPooling` | `models/audio_branch.py` |
| 跨模态一致性 | `CrossModalConsistency` | `models/fusion.py` |
| 可靠性评估 | `ReliabilityAssessor` | `models/fusion.py` |
| 门控融合 | `GatedFusion` | `models/fusion.py` |
| 端到端封装 | `MultimodalAIGCDetector` | `models/detector.py` |
| 经典基线 | `HeuristicAIGCDetector` | `models/heuristic_detector.py` |

主干模型：`openai/clip-vit-base-patch16`（图像/视频共享）与
`facebook/wav2vec2-base-960h`（音频）。权重由 `transformers` 在首次使用时自动下载。

---

## 仓库结构

```
.
├── models/                      # 检测器与全部子模块
├── utils/                       # 可视化辅助工具
├── docs/
│   ├── index.html               # 由 GitHub Pages 托管的浏览器演示
│   ├── architecture/            # 6 张架构图
│   ├── showcase/                # 示例诊断输出（JPEG）
│   └── AIGC_Detection_System.pptx
├── scripts/
│   ├── train/                   # 训练、微调、校准、DF26 数据准备
│   ├── detect/                  # 命令行推理、测试与结果可视化
│   ├── diagnose/                # 逐模块诊断、验证、音频分析
│   └── assets/                  # 图表 / PPT / 演示视频生成
├── run_gui.py                   # Tkinter 图形界面（批量扫描、导出 JSON）
└── train.py                     # 多模态训练入口
```

脚本会从自身位置推导仓库根目录，因此无论放在哪一层，`models/` 与 `utils/` 的导入都能正常工作。
请在仓库根目录启动脚本（`python scripts/train/train_v4.py`），以保证相对的数据集与输出路径解析正确。

---

## 安装

```bash
# 1) 安装与驱动匹配的 CUDA 版 PyTorch
pip install torch==2.14.0 torchvision==0.29.1 \
    --index-url https://download.pytorch.org/whl/cu130

# 2) 安装其余依赖
pip install -r requirements.txt
```

需要 Python 3.10+（开发环境为 3.13）。强烈建议使用 CUDA GPU；检测器可在 CPU 上运行，
但推理速度大约慢一个数量级。

---

## 使用

### 图形界面

```bash
python run_gui.py
```

选择文件或文件夹，指定检测策略（`Heuristic Only`、`Hybrid`、`Neural Only`），
面板会显示融合概率、各模态分数、门控权重与启发式特征贡献。

### Python 接口

```python
from models import MultimodalAIGCDetector

det = MultimodalAIGCDetector(device="cuda")
det.eval()

# 单模态
r = det.detect_image_file("sample.jpg")
print(r.is_ai, r.p_fake, r.confidence, r.p_img, r.gates)

r = det.detect_video_file("sample.mp4")
r = det.detect_audio_file("sample.wav")
```

`DetectionResult` 携带融合判定与各分支明细：`p_img` / `p_vid` / `p_aud`、`gates`、
`reliability`、`modal_mask`，以及可读的 `notes` 字符串。

### 逐模块可视化诊断

```bash
python scripts/diagnose/_test_image_modules.py     # 每张图生成 12 面板图
python scripts/diagnose/_audio_modules.py --lang en --out reports/audio_modules_en
python scripts/diagnose/_audio_compare.py          # 真实 vs AI 对比图
```

---

## 训练

所有分支训练时都冻结 CLIP / Wav2Vec2 主干，只更新适配器、融合与分类头。

```bash
python train.py                            # 多模态训练循环
python scripts/train/train_v4.py           # 图像分支，含重压缩增强设置
python scripts/train/train_video_df26_cached.py  # 视频分支，基于缓存的 CLIP 特征
```

图像分支使用的关键超参数：AdamW、`lr=3e-4`、`weight_decay=0.1`、20 个 epoch，
并采用带 JPEG 重压缩的强增强，以抑制模型学到源格式的捷径。

视频分支会将帧无损提取为 `npy`，并一次性缓存 CLIP 特征，因此每轮只需训练 20M 参数的头部。

---

## 数据集

| 数据集 | 用途 | 获取方式 |
|---|---|---|
| DF26 | 说话人头像视频检测 | 受限——需在 <https://huggingface.co/datasets/DF26/DF26> 申请 |
| Picsum / 公开照片集 | 真实图像负样本 | 公开 |
| 用户自采录音 | 真实音频负样本 | — |

DF26 的划分按源视频分组（训练 2142 / 验证 549），避免同一场景的真实与伪造片段互相泄漏。

数据集、抽帧结果、特征缓存与检查点**均不纳入版本控制**，详见 `.gitignore`。可用以下命令重建：

```bash
python scripts/train/_df26_extract_npy.py        # 抽帧
python scripts/train/_df26_cache_feats.py        # 缓存 CLIP 特征
```

---

## 检查点

检查点不进入仓库（`.gitignore`）。预期目录结构：

```
checkpoints/
├── finetuned.pt              # 图像分支
├── video_df26.pt             # 视频分支
├── audio_best.pt             # 音频分支
└── calibration.json          # 判定阈值
```

`MultimodalAIGCDetector` **不会**自动加载这些权重——请在调用 `detect_*` 之前，
把对应的 `state_dict` 赋给相应分支。

---

## 说明与局限

- **真实类多样性很关键。** 只用单一来源（例如某个图库网站）训练真实类，网络学到的是该来源的
  纹理而非"真实性"；应使用多个独立来源并统一压缩水平。
- **频域线索较脆弱。** 高频截止差异往往可以由编码码率解释，而非生成方式。对比时务必在相同码率下进行。
- **音频带宽限制。** 音频分支使用 16 kHz 输入，因此 Log-Mel 仅覆盖 0–8 kHz。高于 8 kHz 的成分
  （生成器滚降最明显之处）目前未被建模。
- **窗口级不稳定。** 长音频在不同 5 秒窗口上的判定可能翻转；建议使用多窗口平均或极端分位数，
  而不是单个窗口。

---

## 许可证

基于 [MIT License](LICENSE) 发布。

```
Copyright (c) 2026 QiaoYue Man
```
