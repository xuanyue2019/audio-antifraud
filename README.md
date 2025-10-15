# Telecom Anti-Fraud Demo V2 (Lazy Decoder + DPO)

当前仓库默认代码为 **V2**：继承 V1 的多模态基础，进一步引入 OneRec-V2 的关键思想（懒解码器、奖励对齐），支持音频+文本+业务元数据的生成式风险序列输出。上一代实现已完整保存在 `versions/v1/` 下，可随时回滚比对。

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
│   ├── audio_features.py       # Torch STFT + Log-Mel（返回帧掩码）
│   ├── dataset.py              # 上下文 & 偏好对构造（正负样本）
│   ├── generator_vocab.py      # 生成式动作词表 & 目标序列逻辑
│   ├── inference.py            # V2 懒解码推理 + 概率判别封装
│   ├── metadata.py             # 元数据向量化、奖励塑形
│   ├── model.py                # Lazy Decoder-Only 多模态生成模型
│   ├── tokenizer.py            # 哈希分词器（保持固定词表规模）
│   ├── trainer.py              # SFT + DPO 训练流水线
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
训练完成后会在 `checkpoints_v2/telecom_antifraud_v2.pt` 生成权重文件，包含模型参数、Tokenizer 配置和原始 config。

## 推理示例
```python
from src.inference import CallFraudInspectorV2

inspector = CallFraudInspectorV2("checkpoints_v2/telecom_antifraud_v2.pt")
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

输出包含生成的行动 token 序列、风险分数以及期望奖励，可用于 DPO/RL 进一步迭代。

## 设计要点
- **懒解码器架构**：将音频帧、文本 token、业务 metadata 映射为上下文 token，再以 Decoder-Only 方式自回归生成风险指令，减少冗余编码算力。
- **指令 + 概率双输出**：`CallFraudInspectorV2` 同时产出行动 token、`fraud_probability`（来自分类头）与 `heuristic_probability`（基于序列规则），方便业务做多信号融合。
- **哈希词表 + 生成词表**：文本侧使用哈希 embedding，输出侧使用小型行动词表（如 `<fraud>`/`<escalate>`），便于端侧部署。
- **奖励塑形与 DPO**：在 SFT 后引入基于用户反馈信号的偏好学习，利用合成反事实样本做 Direct Preference Optimization。
- **版本对比**：`versions/v1/` 保存了基于判别模型的老版本，可对照多模态塔 vs 懒解码器的差异。

> 示例数据仅用于流程演示。真实场景需替换为高质量的语音录音、ASR 文本及业务标签，并结合更强大的音频/文本预训练模型。
