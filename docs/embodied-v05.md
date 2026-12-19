# COXVBN AI / VANTHEX — embodied v0.5 experimental adapter

This is an experimental extension of the user's own VANTHEX 294,819,840-parameter
FP16 persona checkpoint (run 004), not a new pre-trained general multimodal model.
The frozen base is distributed separately; the initial release alone is not
compatible. The exact required index SHA-256 is in
`weights/embodied-v05/adapter_config.json`. The original character screenshot
is not redistributed in this public repository; its source hash and textual
identity are retained.

## Local setup and examples

Python 3.10+, PyTorch, NumPy, Safetensors. Optional: Pillow for image files,
OpenCV for videos/camera, sounddevice and its native PortAudio library for
microphone/speaker, FFmpeg with libflite for English speech synthesis.

```sh
python -m pip install -e ".[torch,weights]"
python -m pip install pillow opencv-python sounddevice
python -m vanthex_algorithm.runtime.embodied --base /path/to/run004/checkpoint --bundle weights/embodied-v05 --ask "你是谁"
python -m vanthex_algorithm.runtime.embodied --base /path/to/run004/checkpoint --bundle weights/embodied-v05 --image photo.png
# Local, explicit host authorization; OS camera permissions still apply.
python -m vanthex_algorithm.runtime.embodied --base /path/to/run004/checkpoint --bundle weights/embodied-v05 --grant camera --ask "打开摄像头"
# No speaker permission is needed to save a new local WAV, no playback occurs.
python -m vanthex_algorithm.runtime.embodied --base /path/to/run004/checkpoint --bundle weights/embodied-v05 --tts-text "Hello, I am VANTHEX." --tts-wav hello.wav
```

Other inputs: `--video local.mp4` (first 32 ordered frames), `--audio clip.wav`
(16kHz mono PCM16, <=10s), `--depth depth.npy --calibration '{"fx":25,"fy":25,"cx":7.5,"cy":7.5,"depth_scale":1000}'`.
Depth is a calibrated depth image, not inferred from an ordinary webcam.
A Python caller may submit all four arrays together via `observe`; shared
perception weights emit **separate** modality predictions, not joint semantic reasoning.
The runtime uses repository STFT, energy-VAD, depth back-projection, voxel
downsampling, native base logits, BM25, Dijkstra and ToolRegistry. No generated
text is executed. Device grants are created by the host, not by the model,
and media classifiers never trigger physical actions. Device calls require
local drivers; these were unavailable in the training environment.

## Training and evidence

```sh
python tools/train_embodied.py --base /path/to/run004/checkpoint --out weights/embodied-v05
python tools/train_speech_commands.py --out weights/embodied-v05
python -m pytest -q
```

Training uses procedural RGB frames, ordered synthetic moving patches, PCM
tones/noise, calibrated synthetic depth and originally authored persona prompts.
The speech classifier uses local Flite-synthesized English waveforms; Flite is
a separate optional voice engine, not a replacement for the VANTHEX base.
The three new learned adapters have 32,811 total trainable parameters
(2,632 perception + 25,447 persona + 4,732 speech), plus the previous
50,373-parameter tool router. There is no general ASR or learned image
captioning. The speech labels are hello, identify, stop and unknown; the
runtime exposes a prediction, not speech transcription or an automatic action.
The persona answers come from the authored profile selected by a trained
router with lexical safeguards. No claim of free-form fluency is made.
Four restricted sensor classes each scored 80/80 on a held-out procedural
split (different random seeds, same generator), not real-world media.
Speech 20/26 on a held-out synthetic voice; same command phrase vocabulary.
Persona 15/16 on revised regression and 10/14 on additional prompts; initial
failed experiment retained. Full test suite: 504 passed, 1 skipped in the
CPU environment. End-to-end smoke includes two chained tools producing 24,
3 persona answers, four simultaneous inputs, 2m point-cloud centroid,
a denied camera request and synthesized 16kHz WAV bytes.
All reports, learned Safetensors, and checksums are in the bundle.
