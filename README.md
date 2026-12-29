# Voice Noise Gate

一个面向语音输入和实时转写的低延迟噪声门控实现。它组合了三层判断：

1. WebRTC VAD，作为便宜的短帧语音检测器。
2. 一个只有十个输入特征的浅层 HistGradientBoosting 模型，作为轻量第二意见。
3. 自适应噪声底、SNR 门限、pre-roll、hysteresis 和 hangover 状态机。

算法运行在 16 kHz 单声道 PCM 上。空闲噪声不会进入 ASR，触发后的非语音帧也会被置零。模型和测试数据均可离线复现。

## 快速开始

```bash
conda create -n voice-gate python=3.10 pip
conda activate voice-gate
pip install -e .
python -m scripts.download_assets
python -m scripts.download_noise
python -m scripts.train_model
python -m scripts.evaluate
python -m scripts.evaluate_external_noise
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q
```

如果已经存在 `assets/*.wav` 和 `assets/esc50-noise/*.wav`，可以跳过下载。`download_noise` 会从 [ESC-50](https://github.com/karoldvl/ESC-50) 选取 20 个公开环境噪声样本作为硬负样本，音频不会提交到仓库。ESC-50 使用 CC BY-NC 许可，商业使用前需要单独确认许可。评测脚本会测试白噪声、粉红噪声、棕噪声、电流声、风扇声、键盘点击、敲击声和合成音色，并在多个 SNR 下叠加公开语音样本。

## 运行门控

```python
import soundfile as sf
from voice_gate import CompactSpeechModel, GateConfig, VoiceGate

x, sr = sf.read("input.wav", always_2d=False)
model = CompactSpeechModel.load("models/compact_speech_model.joblib")
gate = VoiceGate(GateConfig(sample_rate=sr), model)
result = gate.process(x)
sf.write("gated.wav", result.output, sr)
print(result.segments)
```

## 设计要点

- 只有连续多个 VAD 和模型判断成立时才触发。
- 启动使用严格门限，保持使用较宽松门限。
- 维护约 200ms pre-roll，避免截断起始音节。
- 结束等待约 400ms hangover，避免截断词尾。
- 只在空闲阶段更新噪声底，避免把语音当作噪声基线。
- ASR 连接应放在门控之后，以减少带宽、延迟和转写费用。

## 数据来源

测试语音来自 LibriSpeech 的公开样本镜像，原始样本和 CC BY 4.0 说明见 [Alif ML embedded evaluation kit](https://github.com/alifsemi/alif_ml-embedded-evaluation-kit/tree/main/resources/asr/samples)。合成噪声在 `voice_gate/noise.py` 中生成，不包含第三方音频。

## 当前边界

普通 VAD 会把电视或旁人说话判为语音。这个仓库的门控目标是过滤非语音噪声。需要只保留当前用户时，应继续加入说话人嵌入、voiceprint 或 Push-to-Talk。

## WAV 文件处理

```bash
python -m scripts.gate_file input.wav output.wav --denoise
```

`--denoise` 会在门控之后使用保守的频谱减法。默认模型约 80KB。极低资源场景可以使用 `python -m scripts.train_model --kind logistic --output models/tiny_speech_model.json`。实时系统可以只使用 `VoiceGate.process` 的帧决策，再把通过的帧送入转写服务。

## 麦克风流式接入

采集线程应按 20ms 送入固定长度的帧。`started=True` 时先转发 `pre_roll`，随后只转发 `keep=True` 的帧。

```python
from voice_gate import CompactSpeechModel, GateConfig, StreamingVoiceGate

model = CompactSpeechModel.load("models/compact_speech_model.joblib")
gate = StreamingVoiceGate(GateConfig(), model)
for frame in microphone_frames_16k_mono():
    decision = gate.push(frame)
    if decision.started:
        for old_frame in decision.pre_roll:
            asr.send(old_frame)
    if decision.keep:
        asr.send(frame)
    if decision.ended:
        asr.finish_segment()
```
