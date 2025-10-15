# Telecom Anti-Fraud Demo (Audio + Text)

该版本基于原始 OneRec Demo 的代码骨架，重新聚焦为 **电信语音反诈识别** 系统：输入电话录音与转写文本，融合多模态特征（声学、话术、业务元数据）进行诈骗风险判断，并用“奖励”信号模拟用户反馈以支撑强化学习/偏好对齐的扩展。

## 项目结构
```
onerec-demo-master/
├── README.md
├── requirements.txt
├── configs/
│   └── default.yaml            # 电信反诈模型默认配置
├── data/
│   ├── audio/                  # 示例音频（合成哔声，用于跑通流程）
│   │   ├── call_001.wav
│   │   ├── call_002.wav
│   │   └── call_003.wav
│   └── sample_calls.jsonl      # JSONL 数据：音频路径、转写文本、标签、元数据
├── src/
│   ├── audio_features.py       # Mel 频谱提取与归一化
│   ├── dataset.py              # 数据集与样本打包
│   ├── inference.py            # 推理封装
│   ├── metadata.py             # 元数据向量化、奖励估计
│   ├── model.py                # 多模态编码器与风险分类头
│   ├── tokenizer.py            # 哈希词表分词器（固定 vocab）
│   ├── trainer.py              # 训练循环（分类 + 奖励回归）
│   └── utils.py
└── train.py
```

## 安装 & 训练
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python train.py --config configs/default.yaml
```
训练完成后会在 `checkpoints/telecom_antifraud.pt` 生成权重文件，包含模型参数、Tokenizer 配置和原始 config。

## 推理示例
```python
from src.inference import CallFraudInspector

inspector = CallFraudInspector("checkpoints/telecom_antifraud.pt")
result = inspector.predict(
    audio_path="data/audio/call_003.wav",
    transcript="我是公安局的，您的身份信息被冒用涉及刑事案件...",
    metadata={
        "duration_sec": 90,
        "asr_confidence": 0.45,
        "user_reported": 1,
        "emotion_scores": {"anger": 0.4, "fear": 0.5, "calm": 0.1},
        "keyword_flags": {"threat": 1, "money": 1, "urgent": 1},
        "prior_history_fraud": 0,
    },
)
print(result)
```

输出包含诈骗/正常概率、风险分数以及期望奖励（用于后续 RL/DPO 扩展）。

## 设计要点
- **音频优先**：直接采集 Log-Mel 频谱送入浅层卷积塔，保留情绪、语调、背景噪音等信息。
- **文本哈希 Embedding**：无词表构建成本，便于在线部署；可替换为大模型文本 Encoder。
- **多模态融合**：音频、文本、业务元数据（用户举报、关键词、通话时长等）统一映射到风险空间。
- **反馈奖励**：根据用户举报/情绪/关键词生成的 `policy_reward_target` 为 RL 或 DPO 提供标签信号。

> 示例数据仅用于流程演示。真实场景需替换为高质量的语音录音、ASR 文本及业务标签，并接入更强大的预训练模型。
