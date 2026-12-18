# 空间、感知、声音与视频算法收集（2026-12-18）

> 本文是公开来源候选池与研究路线图，不代表已完整克隆、逐文件审查、独立复现、运行测试或采用。算法、框架、模型权重、数据集和硬件内核分别计数、分别审查。候选来源以官方仓库/论文为优先；许可证必须固定到具体 commit 并检查子目录、NOTICE、依赖、权重和数据。

## 0. 领域边界与计数规则

- **空间算法**：从几何、点云、图像、惯性传感器或地图中估计三维结构、位姿、尺度、拓扑、占据状态和可行动空间。
- **感知算法**：把原始传感器信号转换为对象、属性、关系、事件和场景状态；视觉只是其中一类，也包括雷达、LiDAR、IMU、触觉及多传感器融合。
- **声音算法**：音频信号处理、语音/说话人/声事件理解、分离、增强、空间声学与音频生成。
- **视频算法**：跨帧时空理解、动作/事件识别、时序定位、目标跟踪、视频分割、视频深度与多模态音视频联合理解。
- 同一个方法可能跨域（例如 SAM 2 同时用于图像/视频分割），登记一个主条目并标注交叉领域，不重复计数。
- 工具箱/模型库不等于单一算法；模型架构、训练方法、推理内核、数据集也不混算。
- 当前阶段全部是公开候选。未完成固定版本源码审查的项目不得标记 SOURCE_REVIEWED；未运行的测试不得标记 PASS。

## 1. 空间算法候选

### 1.1 定位、建图与 SLAM

| 方法/算法 | 主要问题 | 候选来源 | 初步研究重点 |
|---|---|---|---|
| ORB-SLAM3 | 单目/双目/RGB-D、视觉惯性、多地图 SLAM | https://github.com/UZ-SLAMLab/ORB_SLAM3 | ORB 特征、局部 BA、回环、地图复用、IMU 初始化与尺度 |
| DROID-SLAM | 深度学习视觉 SLAM | https://github.com/princeton-vl/DROID-SLAM | recurrent update、匹配/几何优化、位姿与深度联合估计 |
| DPVO | 深度 patch visual odometry | https://github.com/princeton-vl/DPVO | patch 跟踪、稀疏几何约束、低延迟 VO |
| pySLAM | 多种传统/现代 VO-SLAM 基线整合 | https://github.com/luigifreda/pyslam | 适合作为算法对照台，不把整套框架计作单一算法 |
| GTSAM | 因子图与非线性优化 | https://github.com/borglab/gtsam | 因子图、增量平滑、iSAM2、鲁棒核、边缘化 |
| Open3D SLAM | 点云图优化 SLAM | https://github.com/leggedrobotics/open3d_slam | 点云配准、位姿图、闭环约束 |

### 1.2 点云、三维几何与重建

| 方法/算法 | 主要问题 | 候选来源 | 初步研究重点 |
|---|---|---|---|
| ICP / Point-to-Plane ICP | 点云配准 | https://github.com/isl-org/Open3D | 最近邻对应、鲁棒损失、收敛域与退化 |
| RANSAC / FPFH | 几何特征匹配与粗配准 | Open3D、PCL: https://github.com/PointCloudLibrary/pcl | 外点比例、采样策略、停止概率、退化样本 |
| NDT | 正态分布变换点云配准 | PCL | voxel Gaussian 表示、优化目标、分辨率敏感性 |
| TSDF / Voxel Hashing | 多帧深度融合与表面重建 | Open3D | 截断距离、权重融合、内存/精度权衡 |
| NeRF | 神经辐射场重建与新视角合成 | https://github.com/nerfstudio-project/nerfstudio | 体渲染积分、采样、位置编码、训练/渲染成本 |
| 3D Gaussian Splatting | 显式高斯场景表示与实时渲染 | https://github.com/graphdeco-inria/gaussian-splatting | 高斯参数化、投影、排序、分裂/克隆/剪枝 |
| DUSt3R / MASt3R | 多视图点图与几何重建 | https://github.com/naver/dust3r ; https://github.com/naver/mast3r | 无标定/弱标定匹配、点图对齐、尺度与全局一致性 |
| VGGT | 前馈式多视图几何估计 | https://github.com/facebookresearch/vggt | 相机/深度/点图联合预测，跨视图一致性与泛化 |

### 1.3 空间索引、占据与导航

重点收集但尚未逐个锁定源码的算法族：
- KD-tree、R-tree/R*-tree、Octree、BVH、空间哈希、体素网格、稀疏体素哈希。
- Delaunay 三角剖分、Voronoi 图、凸包、最近点/最近面查询、射线-三角形求交。
- Occupancy Grid、OctoMap、NDT map、TSDF/ESDF、Signed Distance Field。
- A*、D* Lite、Theta*、Jump Point Search、Hybrid A*、RRT、RRT*、PRM、Informed RRT*。
- BEV 特征投影、3D 检测、Occupancy Prediction、地图矢量化与车道拓扑建模。

重点来源入口：
- Open3D: https://github.com/isl-org/Open3D
- PCL: https://github.com/PointCloudLibrary/pcl
- OctoMap: https://github.com/OctoMap/octomap
- Nav2: https://github.com/ros-navigation/navigation2
- BEV 论文/项目索引（仅作发现入口，不作为实现证据）: https://github.com/vasgaowei/BEV-Perception

## 2. 感知算法候选

### 2.1 目标检测、开放词汇与分割

| 方法/算法 | 任务 | 候选来源 | 研究重点 |
|---|---|---|---|
| DETR / Deformable DETR | 端到端目标检测 | https://github.com/facebookresearch/detr ; https://github.com/fundamentalvision/Deformable-DETR | set prediction、Hungarian matching、稀疏/可变形注意力 |
| RT-DETR | 实时端到端检测 | https://github.com/lyuwenyu/RT-DETR | encoder 设计、查询选择、延迟与精度 |
| Grounding DINO | 文本条件目标定位 | https://github.com/IDEA-Research/GroundingDINO | 文本-视觉特征对齐、开放集定位 |
| SAM 2 | 图像/视频提示式分割 | https://github.com/facebookresearch/sam2 | prompt encoder、memory attention、跨帧 mask propagation |
| Mask2Former | 统一语义/实例/全景分割 | https://github.com/facebookresearch/Mask2Former | masked attention、query-mask 迭代 |
| SegFormer | 语义分割 | https://github.com/NVlabs/SegFormer | 层次 Transformer、轻量 decoder |
| DINOv2 | 自监督视觉表征 | https://github.com/facebookresearch/dinov2 | teacher-student、特征质量、冻结特征迁移 |

### 2.2 深度、光流、姿态与跟踪

| 方法/算法 | 任务 | 候选来源 | 研究重点 |
|---|---|---|---|
| Depth Anything V2 | 单目深度估计 | https://github.com/DepthAnything/Depth-Anything-V2 | 相对深度/度量深度、跨域鲁棒性；不要把单帧深度误当绝对尺度 |
| Video Depth Anything | 长视频时序一致深度 | 同上游项目 | 跨帧尺度稳定、遮挡和漂移 |
| RAFT | 光流估计 | https://github.com/princeton-vl/RAFT | all-pairs correlation、迭代更新、显存成本 |
| CoTracker | 点轨迹联合跟踪 | https://github.com/facebookresearch/co-tracker | 长程点跟踪、遮挡、轨迹一致性 |
| ByteTrack | 多目标跟踪 | https://github.com/FoundationVision/ByteTrack | 高低置信检测框两阶段关联、ID switch 与遮挡恢复 |
| FoundationPose | 物体 6D 位姿估计 | https://github.com/NVlabs/FoundationPose | 模板/姿态估计、对称物体、域偏移 |
| OpenPose / MMPose | 人体关键点与姿态 | https://github.com/CMU-Perceptual-Computing-Lab/openpose ; https://github.com/open-mmlab/mmpose | heatmap/回归、骨架拓扑、时序稳定 |

### 2.3 多传感器与场景融合

待收集/审查算法族：
- Kalman Filter、Extended/Unscented Kalman Filter、Error-State Kalman Filter、Particle Filter。
- IMU 预积分、视觉惯性融合、LiDAR-视觉-IMU 外参在线标定。
- Early/Late Fusion、Cross-Attention Fusion、BEVFusion、TransFusion。
- 语义地图、对象级地图、场景图、关系图与时空知识图。
- 不确定性估计、置信度校准、OOD 检测、传感器失效诊断。

研究原则：融合算法必须明确时间同步、坐标系、外参、观测噪声、缺失模态和传感器失效处理；仅将多个模型输出拼接不等于可靠的传感器融合。

## 3. 声音与音频算法候选

### 3.1 语音识别与语音理解

| 方法/算法 | 任务 | 候选来源 | 研究重点 |
|---|---|---|---|
| Whisper | 多任务 ASR/语音翻译 | https://github.com/openai/whisper | encoder-decoder、语言/任务 token、分块长音频与时间戳 |
| FunASR | ASR、VAD、标点、说话人等工具链 | https://github.com/modelscope/FunASR | Paraformer、SAN-M、FSMN-VAD、流式识别与端点检测 |
| SenseVoice | 多语种 ASR、语言/情绪/声事件标签 | https://github.com/FunAudioLLM/SenseVoice | 多任务输出边界、语言覆盖、事件标签；说话人分离需单独组件 |
| wav2vec 2.0 | 自监督语音表征 | https://github.com/facebookresearch/fairseq | masked latent prediction、量化码本、下游微调 |
| WeNet | 流式/非流式端到端 ASR | https://github.com/wenet-e2e/wenet | U2/U2++、CTC/attention、chunk streaming |

### 3.2 声音事件、说话人和音源分离

| 方法/算法 | 任务 | 候选来源 | 研究重点 |
|---|---|---|---|
| pyannote.audio | VAD、说话人分段/聚类、重叠语音 | https://github.com/pyannote/pyannote-audio | speaker embedding、segmentation、clustering 与 DER |
| BEATs | 通用音频事件表征 | https://github.com/microsoft/unilm/tree/master/beats | audio tokenization、masked prediction、事件分类 |
| AST | Audio Spectrogram Transformer | https://github.com/YuanGongND/ast | spectrogram patch embedding、注意力成本 |
| Demucs / Hybrid Demucs | 音乐源分离 | https://github.com/facebookresearch/demucs | waveform/spectrogram 混合分支、时频一致性 |
| AudioSep | 文本条件开放域音源分离 | https://github.com/Audio-AGI/AudioSep | 文本查询到声源掩码/分离信号的对齐 |
| DeepFilterNet | 低复杂度语音增强/降噪 | https://github.com/Rikorose/DeepFilterNet | 时频深度滤波、实时性、48 kHz 全带宽处理 |
| Silero VAD | 语音活动检测 | https://github.com/snakers4/silero-vad | 阈值、延迟、短语音/噪声鲁棒性 |

### 3.3 传统 DSP 与空间音频基础算法

需要作为可解释、低算力基线建立独立实现：
- STFT/ISTFT、FFT、Mel Filterbank、MFCC、谱减法、Wiener Filter。
- VAD：能量阈值、谱熵、零交叉率、统计模型与神经网络。
- 音源定位：TDOA、GCC-PHAT、SRP-PHAT、MUSIC、ESPRIT。
- 波束形成：Delay-and-Sum、MVDR、LCMV、GSC。
- 回声消除：NLMS、RLS、频域自适应滤波。
- 声源分离：NMF、ICA/IVA、掩码估计、时域卷积网络。
- 评价指标：WER/CER、DER/JER、SI-SDR、SDR、PESQ、STOI；指标适用范围不能混用。

## 4. 视频算法候选

### 4.1 视频表征与动作理解

| 方法/算法 | 任务 | 候选来源 | 研究重点 |
|---|---|---|---|
| VideoMAE / VideoMAE V2 | 视频自监督预训练 | https://github.com/MCG-NJU/VideoMAE | tube masking、时空 token、数据效率 |
| SlowFast | 动作识别 | https://github.com/facebookresearch/SlowFast | 慢速语义路径与快速运动路径 |
| MMAction2 | 视频动作识别/定位/时空检测工具箱 | https://github.com/open-mmlab/mmaction2 | TSN、TSM、I3D、SlowFast、时序定位等实现对照 |
| InternVideo | 视频基础表征与多模态理解 | https://github.com/OpenGVLab/InternVideo | 视频-文本对齐、时空预训练、长视频 |
| TimeSformer | 时空 Transformer | https://github.com/facebookresearch/TimeSformer | divided space-time attention 与计算复杂度 |
| X3D | 高效视频网络 | https://github.com/facebookresearch/SlowFast | 时空网络逐步扩展与效率 |

### 4.2 视频目标跟踪、分割与时序定位

- SAM 2 / XMem：视频对象分割、记忆传播、遮挡恢复。
- ByteTrack / BoT-SORT / OC-SORT：多目标关联、运动模型与外观特征。
- CoTracker：稠密/稀疏点轨迹跨帧跟踪。
- BMN、BSN、ActionFormer：未剪辑视频中的动作时间边界定位。
- Temporal Segment Networks、Temporal Shift Module：长时序采样与低成本时序建模。
- Video Depth Anything：长视频深度时序一致性。
- MMAction2 是工具箱，不是一个算法；其中各模型应拆开审查。

### 4.3 视频工程与评价

需要把算法和解码/管线工程分开：
- 解码与采样：FFmpeg、PyAV、关键帧采样、时间戳重采样。
- 时空数据组织：滑动窗口、层次时间索引、片段缓存、在线流式缓冲。
- 评价：Top-1/Top-5、mAP、mIoU、HOTA/IDF1/MOTA、tIoU/mAP、VMAF（画质而非语义理解指标）。
- 音视频同步：PTS/DTS、时钟漂移、音画对齐、跨模态时间窗。
- 长视频需测量吞吐、峰值显存、首帧延迟、时间漂移和跨片段身份一致性。

## 5. 优先研究队列（第一轮）

| 优先级 | 候选 | 归属 | 为什么先研究 | 主要风险/门槛 |
|---|---|---|---|---|
| P1 | ORB-SLAM3 | 空间 | 经典、可测、涵盖视觉/惯性/多地图 | C++/Eigen/Pangolin 环境、数据集与 GPL 许可审查 |
| P1 | Open3D ICP + TSDF | 空间 | 可独立构建几何基线，容易做合成测试 | 坐标/单位/外点/退化和浮点误差 |
| P1 | Depth Anything V2 | 感知/空间 | 深度估计可给重建、导航和场景理解提供输入 | 权重许可、相对/度量尺度、推理资源 |
| P1 | Grounding DINO + SAM 2 | 感知/视频 | 文本定位与分割/跟踪可组合成开放词汇感知管线 | 组合管线不能冒充单一模型能力；权重/依赖许可 |
| P1 | ByteTrack | 感知/视频 | 结构清晰，能用 MOT 数据评估身份关联 | 检测器影响结果；需分离检测与跟踪误差 |
| P1 | SenseVoice / FunASR | 声音 | 中文与多语种语音能力覆盖较广 | 模型权重、流式延迟、语言/噪声分层评估 |
| P1 | pyannote.audio | 声音 | 说话人分段、重叠语音是对话理解关键基础 | 模型访问/权重许可、DER、说话人数量偏差 |
| P1 | DeepFilterNet | 声音 | 低复杂度增强，适合实时系统 | 音质与延迟权衡、噪声类型泛化 |
| P1 | VideoMAE / MMAction2 | 视频 | 建立动作识别及时序理解基准 | 数据集许可、长视频采样策略、训练资源 |
| P2 | VGGT / DUSt3R / MASt3R | 空间 | 研究多视图前馈几何重建新路线 | GPU/显存、尺度与全局对齐、模型权重许可 |
| P2 | AudioSep / BEATs | 声音 | 开放域音源分离与通用声事件理解 | 数据/权重许可、分离伪影与事件类别偏差 |
| P2 | InternVideo | 视频 | 大规模视频-文本表征和多模态理解 | 训练/推理资源与数据来源审计 |
| P2 | 3D Gaussian Splatting / NeRF | 空间 | 高质量场景重建和可渲染空间记忆 | 显存/存储、动态场景、专利与代码许可核验 |

## 6. 统一审查卡与基准要求

每个候选算法进入深审时，必须填写：
1. 原始论文、官方项目、固定 commit/tag、维护状态。
2. 算法输入/输出、数学定义、关键假设、复杂度和数值稳定性。
3. 数据集来源、授权、个人信息/生物特征处理限制。
4. 代码许可证、模型权重许可证、数据许可证、依赖许可证、专利声明分开记录。
5. 可复现环境：OS、语言/框架版本、CPU/GPU、驱动、随机种子。
6. 正确性测试：合成样例、边界、噪声、遮挡、缺失传感器、坐标系/采样率错误。
7. 任务指标 + 系统指标：精度/召回/误差 + 延迟、吞吐、峰值内存/显存、能耗（可测时）。
8. 与成熟基线差分，报告置信区间/多次运行，不用单次最好结果。
9. 结论仅能为：继续研究、独立复现、可采用、暂缓、淘汰；每个结论附证据。

## 7. 当前状态声明

- 本批完成公开项目与算法方向的初步发现、分类和研究优先级。
- 网页/README 发现不等于源码审查；表中算法并非全部来自同一项目，也不是全部已经确认当前维护状态。
- 本批未克隆或运行上述所有项目；未下载模型权重或数据集；未新增 VANTHEX 算法实现；未运行测试/benchmark；未采用任何新算法。
- 许可证状态均为待逐版本核验；个别项目的仓库页面标示许可证，不代表权重、数据和第三方组件同许可证。
- 下一步应从 P1 中逐项固定 commit、阅读核心源码和许可证，再选取少量算法做独立实现与统一基准。

## 8. 本轮公开来源

- ORB-SLAM3 官方仓库：https://github.com/UZ-SLAMLab/ORB_SLAM3
- pySLAM 项目说明：https://github.com/luigifreda/pyslam
- Open3D SLAM：https://github.com/leggedrobotics/open3d_slam
- Open3D 官方项目：https://github.com/isl-org/Open3D
- Depth Anything V2：https://github.com/DepthAnything/Depth-Anything-V2
- ByteTrack：https://github.com/FoundationVision/ByteTrack
- Grounded SAM 2：https://github.com/IDEA-Research/grounded-sam-2
- SenseVoice：https://github.com/FunAudioLLM/SenseVoice
- AudioSep：https://github.com/Audio-AGI/AudioSep
- DeepFilterNet：https://github.com/Rikorose/DeepFilterNet
- VideoMAE：https://github.com/MCG-NJU/VideoMAE
- MMAction2：https://github.com/open-mmlab/mmaction2
