# Ringo VPet 桥接插件

本插件匹配当前 Steam 版 VPet 的 .NET 10 接口。它在 `127.0.0.1:17889` 接收一行一个 JSON 指令，返回 `command`、`ok` 和 `error`。只允许本机连接。手势识别器尚未接入，先用命令行逐项验证。

## Windows x64 独立版

在项目根目录打开 PowerShell。负责打包的人需要 .NET 10 SDK 和网络连接：

```powershell
.\vpet_plugin\setup-standalone.ps1 -OutputDir "$env:USERPROFILE\Downloads\RingoVPet-Standalone"
```

便携 SDK 可以用 `-Dotnet` 指定 `dotnet.exe` 的完整路径。首次构建会下载固定版本的上游源码和桌宠素材，下载体积较大。构建完成后，保留整个输出文件夹，直接运行里面的 `VPet-Simulator.Windows.exe`。输出包含 Windows x64 .NET 运行时，使用者无需另装 SDK，也无需安装或登录 Steam。

独立版内置 Ringo 动作桥接，启动后即可用下面的 `PING` 和 `PET` 命令测试。独立版使用自己的目录和设置，测试时请退出其他 VPet 实例，避免同时占用桥接端口。

桌宠程序与内置素材来自 [VPet 上游项目](https://github.com/LorisYounger/VPet)。动画和图片版权归虚拟主播模拟器制作组。课堂使用和免费分发请保留安装目录里的来源与授权说明。

## 已安装的 VPet

已有兼容的 .NET 10 版 VPet 时，也可以直接针对它编译和安装插件。把示例路径换成包含 VPet 程序和 `mod` 文件夹的实际目录：

```powershell
$vpetDir = 'C:\Apps\VPet'
dotnet build .\vpet_plugin\VPet.Ringo.csproj "-p:VPetInstallDir=$vpetDir"
.\vpet_plugin\install.ps1 -VPetDir $vpetDir
```

这条安装路径使用 MOD。在 VPet 的 MOD 页面启用并单独允许 `RingoVPet`，然后重启 VPet。

## 手动验收

使用 `uv run ringo-vpet send PET`，也可在 PowerShell 中先执行 `$env:PYTHONPATH='src'`，再执行 `python -m ring.apps.vpet send PET`。完整移动用 `uv run ringo-vpet move 30 10`，它在同一个连接中依次发送 `MOVE_START`、`MOVE_DELTA`、`MOVE_END`，并播放 VPet 原有提起与落下动画。单条 `MOVE_START` 的连接关闭时插件会主动终止移动状态。

先用 `uv run ringo-vpet send PING` 检查插件端口。可用桌宠命令：`SUMMON`、`FAREWELL`、`STUDY`、`PLAY_DEAD`、`PET`、`FEED`、`PANEL_TOGGLE`、`PANEL_NEXT`、`PANEL_PREV`。`PLAY_DEAD` 当前用原生睡眠动作表示。投喂使用第一种有图片的默认正餐或零食，并由 VPet 决定动画名；如果当前安装没有可用食物，返回 `no_food_available`。菜单指令操作 VPet 原有工具栏，不创建自定义面板。

戒指连接测试：运行 Ringo 工作台并连接戒指，再执行 `uv run ringo-vpet ringo --count 5`；仅查看连接状态可用 `uv run ringo-vpet ringo --status-only`。这些命令只显示数据，不执行桌宠动作。后续识别器可导入 `ring.apps.vpet.bridge.ringo_messages` 与 `VPetSession`，输出同一套指令。

## 手势数据与识别

新版本插件增加 `STATUS`，返回 `visible` 和 `panelOpen`。更新插件并重启 VPet 后再运行实时识别。

每个 `.jsonl` 文件是一段带标签的完整录制：首行记录标签、轮次、戒指地址、佩戴方式；中间保留原始六轴 IMU 与时间戳；末行标记完整性。运行工作台、连接戒指后，例如：

```powershell
.\.venv\Scripts\python.exe -m ring.apps.vpet collect data/vpet/s01_wave_01.jsonl --label wave --session s01 --ring AA:BB:CC:DD:EE:FF --wearing right_index_up --duration 1.2
```

`PYTHONPATH=src` 需在当前 PowerShell 环境中设置，或先安装项目。采集标签：`wave` 挥手、`tap` 食指倒扣敲、`lift` 抓取提起、`dead` 手枪、`snap` 弹指、`release` 放下松开、`negative` 静止和日常动作。`pet`、`slide_next`、`slide_prev`、`double_tap` 已停用，旧录制文件保留但训练时自动跳过。每个动作从开始到结束单独录一段；负样本按日常动作连续录制，可用更长 `--duration`。每一轮都覆盖当前七个标签，至少录三轮；最后一轮只用于测试，前两轮分别用于训练和门槛选择。测试轮的负样本总计至少十分钟。保持固定手指和戒指朝向，录制文件不要手动截取或混入其他动作。

```powershell
python -m ring.apps.vpet train data/vpet data/vpet-model.json data/vpet-report.json
python -m ring.apps.vpet recognize data/vpet-model.json --ring AA:BB:CC:DD:EE:FF --observe-only
python -m ring.apps.vpet recognize data/vpet-model.json --ring AA:BB:CC:DD:EE:FF
```

训练报告按录制轮次隔离，含各类正确、漏检、误触及混淆记录。准确率、召回率和十分钟负样本门槛未通过时，只能观察事件，不会驱动桌宠。`lift` 开始提起，倾斜控制方向，`release` 放下；断流与退出时结束移动。移动速度与静止区可用 `--move-speed`（像素/秒）和 `--tilt-dead-zone` 调整。正式验收仍需记录实时触发延迟和十分钟日常使用的误触次数。

## 有开始提示的补录流程

新版 `collect` 默认准备 3 秒，然后在终端打印「开始！」并在 JSONL 中写入 `cue` 时间标记；默认采集 1.6 秒。录制时先保持手静止，看到「开始！」立即完成一次手势。示例：`python -m ring.apps.vpet collect data/vpet/s04_wave_01.jsonl --label wave --session s04 --ring D8:B9:F0:CE:F9:AF --wearing right_index_up`。可用 `--prepare` 和 `--duration` 调整。新一轮 `s04` 可先只补录易混淆类别用于诊断；部分标签的测试报告不会获准上线。完整上线评估仍需覆盖全部标签和至少十分钟负样本。

## 候选树模型

首次安装树模型依赖，请在项目根目录执行 `uv lock`，再执行 `uv sync --locked --extra vpet`。如果锁文件已与 `pyproject.toml` 一致，直接执行第二条即可。

安装可选依赖后，可运行 `python -m ring.apps.vpet train-tree data/vpet data/vpet-tree-model.joblib data/vpet-tree-report.json`。训练用验证轮选择门槛，报告分别列出验证轮与测试轮的整段精确率、召回率和负样本误判窗口。只加载本机生成的 `.joblib` 模型。旧模型包含已停用动作，需重新训练；训练结果未达标时 `approved=false`，只能用 `python -m ring.apps.vpet recognize data/vpet-tree-model.joblib --ring D8:B9:F0:CE:F9:AF --observe-only` 观察输出，不会控制桌宠。

## 卷积模型（深度学习）

卷积模型把 0.8 秒的原始六轴窗口直接送进网络，手工特征只保留为可选分支；训练结束导出单个 `.npz`（全部权重、归一化统计和判定阈值）。推理侧用纯 numpy 重放这份权重，所以**没有安装 torch 的机器也能 `recognize`**，torch 只在训练时需要。

首次安装训练依赖：

```powershell
uv lock
uv sync --locked --extra dl
```

CPU 足够：默认模型约 11.5 万参数、单个折约 2400 个训练窗口（`--train-on-validation` 约 4800），40–60 轮在 20 核 CPU 上每折约 1 分钟，不需要 GPU。

```powershell
python -m ring.apps.vpet train-dl data/vpet_full tmp/vpet-dl/s01.npz tmp/vpet-dl/s01.json --test-session s01 --verbose
python -m ring.apps.vpet recognize tmp/vpet-dl/s01.npz --ring D8:B9:F0:CE:F9:AF --observe-only
```

训练协议与 `train` 完全一致：三个轮次留一，留出轮里再取最后一轮做阈值与间隔选择的验证轮，窗口抽取、负样本切分和安全门槛都沿用同一套规则，因此报告里的数字可以和 kNN、候选树直接对比。报告除整段精确率、召回率、负样本误判窗口数、各动作正确/漏检/误触和 `approved` 外，还记录每个 epoch 的验证分数、最佳 epoch、参数量、torch 单窗推理耗时，以及 `rotation_augmentation`、`align_gravity`、`train_on_validation` 三个开关的实际取值；`numpy` 推理耗时用 `dl.numpy_latency` 单独测量。

### 开关与消融

| 开关 | 作用 |
| --- | --- |
| `--align-gravity` | 用窗口前四分之一段估计静止方向（实测静止加速度 ≈ 9.84，即重力），把加速度和角速度一起旋到标准 +Z，消掉不同轮次之间 18–43° 的佩戴朝向差 |
| `--rotation-augmentation DEG` | 训练增强的旋转标准差（默认 12°）；实测会话间朝向差 18–43°，35° 更接近真实分布 |
| `--window SECONDS` | 训练与推理的窗口长度（默认 0.8）。窗口总是以最新样本结尾，所以它**不改变端到端延迟**，只改变每次前向的计算量与窗口里能看到多少手势；实测见下节 |
| `--train-on-validation` | 让权重也看到验证轮（留出测试轮始终不可见）。原协议每折只用一轮数据训练，这是数据量上的主要短板 |
| `--gate-objective {protocol,safe-recall}` | 门限与间隔的挑选目标。`protocol` 沿用 `train` 的分数（精确率 ≥0.9 才看召回）；`safe-recall` 先要求精确率 ≥0.9、在召回 ≥0.85 的候选里取召回最大，没人进带就退化成 F1。只影响选出的门限，不改训练 |
| `--retired-as-negative` | 把已退役标签（`pet` 等，`gestures.RETIRED_LABELS`）的录制当负样本喂给训练，评测轮仍只按现行 7 类打分（协议不变）。数据量很小：`data/vpet_full` 只有 30 条 `pet`、每条只够 1 个窗 |
| `--retired-repeat N` | 把这些退役窗在拟合集里复制 N 次（默认 1 = 不复制）。归一化统计与类权重在复制前计算，只改变采样 |
| `--mine-negatives FRACTION` | 困难负样本挖掘：在第 `--mine-at` 轮（默认 `epochs/6`）用当前网络的分数，挑出负样本窗里"最像手势"的前 `FRACTION`，在拟合集里各复制 `--mine-repeat` 次（默认 4）继续训练。池子在那一轮变大，one-cycle 计划按最终规模排；统计与类权重保持挖掘前的值，否则复制会被类权重抵消 |
| `--mine-from {fitting,validation}` | 挖掘打分用的负样本取自哪个划分。`fitting` 最干净（验证轮不进训练）；`validation` 用的是另一轮次上的跨会话误判窗，代价是验证轮也被训练到，门限选择会偏乐观 |
| `--mine-at N` / `--mine-repeat N` | 挖掘轮次 / 每个挖出的窗复制次数 |
| `--no-features` / `--no-detrend` / `--no-augment` / `--rate 25` | 消融：去掉手工特征分支 / 不做静止姿态校正 / 关闭训练增强 / 降低重采样率 |

以上开关只影响训练与导出；`recognize` 按 `.npz` 里的 `rate`、`detrend`、`align`、`feature_dim` 自动适配，不需要额外参数。

### 三轮留一实测（`data/vpet_full`：3 个轮次 × 220 个 trial）

| 方案 | 平均精确率 | 平均召回率 | 负样本误触窗口 |
| --- | --- | --- | --- |
| kNN（`train`，门限在单轮代理模型上选） | 0.895 | 0.719 | 11–17 |
| kNN（`train --train-on-validation`，门限也由两轮模型选） | 0.894 | 0.700 | 11–15 |
| 候选树（`train-tree`，门限在单轮代理模型上选） | 0.912 | 0.726 | 8–18 |
| 候选树（`train-tree --train-on-validation`） | 0.899 | 0.739 | 11–21 |
| CNN（默认） | 0.861 | 0.550 | 19–25 |
| CNN + `--align-gravity` | 0.859 | 0.574 | 17–51 |
| CNN + `--rotation-augmentation 35` | 0.889 | 0.554 | 19–37 |
| CNN `--no-features` | 0.816 | 0.561 | 33–59 |
| CNN `--no-detrend` | 0.824 | 0.374 | 1–25 |
| CNN `--no-augment` | 0.873 | 0.465 | 8–21 |
| CNN `--rate 25` | 0.835 | 0.454 | 9–65 |
| CNN + `--gate-objective safe-recall`（3 折 × 3 seed 均值） | 0.830 | 0.569 | 16–61 |
| CNN + `--retired-as-negative`（同上，`pet` 当困难负样本） | 0.817 | 0.559 | 7–138 |
| CNN + `--retired-as-negative --retired-repeat 10`（3 折，seed 0） | 0.843 | 0.593 | 20–54 |
| CNN + `--mine-negatives 0.1 --mine-repeat 4`（挖掘拟合轮负样本，3 折 × 3 seed） | 0.859 | 0.535 | 13–55 |
| CNN + `--mine-negatives 0.1 --mine-from validation`（同上，挖的是验证轮上的误判窗） | 0.859 | 0.543 | 8–42 |
| CNN + `--train-on-validation`（seed 0） | 0.901 | 0.780 | 26–59 |
| CNN + `--train-on-validation --rotation-augmentation 35`（seed 0） | 0.901 | 0.806 | 45–76 |
| CNN + `--train-on-validation --align-gravity`（seed 0） | 0.928 | 0.815 | 20–51 |
| CNN + `--train-on-validation --align-gravity`（3 折 × 3 seed 均值） | **0.908** | 0.799 | 26–65 |
| 上者 + `--mine-negatives 0.1 --mine-repeat 4`（同上，3 折 × 3 seed） | 0.900 | 0.800 | 24–65 |
| 上者 + `--gate-objective safe-recall`（同上，3 折 × 3 seed） | 0.903 | 0.792 | 16–61 |

消融给出的修复方向各自不同：`--no-detrend` 召回崩到 0.374，说明静止姿态校正不可省；`--no-augment` 召回从 0.550 掉到 0.465（精确率仅从 0.861 升到 0.873），说明旋转/时移增强主要买的是召回；`--no-features` 两个指标一起掉（0.816 / 0.561），说明手工特征分支确有贡献；把重采样降到 25 Hz 也同时掉（0.835 / 0.454），默认 50 Hz 是合理的。

特征基线的门限口径需要说明：`train` 与 `train-tree` 的**最终模型一直是在两个开发轮次上训练的**（`fit(development, …)` / `fit_tree(development)`），只有阈值网格用单轮代理模型挑；`--train-on-validation` 让网格也由见过验证轮的模型来选，这才与 CNN 宽配置同构。把门限也"两轮化"并没有改善基线：kNN 召回 0.719 → 0.700（s01、s03 挑到更松的阈值 2.0 / 1.5），候选树精确率 0.912 → 0.899、召回 0.726 → 0.739、负样本误触从 8/13/18 升到 11/15/21；候选树宽模式下验证轮指标变成精确率 1.000、召回 0.98–0.99、误触 0，三个折的阈值全部落到网格最松的 0.25 —— 门限一旦能看到训练数据就会被选得过于乐观。可见 CNN 宽配置的增益来自**权重多看一轮**（0.861/0.550 → 0.908/0.799），而不是门限口径。基线至今没有在"最终模型也只用单轮"下跑过，因此它与 CNN 默认配置的对比仍不是完全同数据。

每折重复 3 个随机种子（共 9 次训练）用来区分"真实差距"和"种子噪声"：默认方案的 9 次均值 0.860 / 0.533 与单一种子的 0.861 / 0.550 一致，逐折为 s01 0.798/0.457、s02 0.866/0.561、s03 0.916/0.582，逐折召回在 0.46–0.63 之间摆动 —— 均值稳定，单折数字不宜逐点解读。三项改动都没能跨过"每折只用一个轮次"这道天花板：改门限选择目标（`--gate-objective safe-recall`）只是把工作点往召回挪（0.830 / 0.569，负样本误触从 19–25 涨到 16–61）；把 `pet` 当困难负样本（含复制 10 倍）也主要抬召回（0.817 / 0.559 与 0.843 / 0.593），精确率反而下降 —— `pet` 在拟合集里只占约 0.4%，体量不足以教会模型"像手势的非手势"。唯一达到精确率 ≥0.9 且召回 ≥0.85 的仍是让权重多看一个轮次的 `--train-on-validation`。

困难负样本挖掘也没能抬高均值：每个折在第 10 轮用当时网络挑出负样本窗里"最像手势"的前 10%（约 130 个窗，各复制 4 次，拟合池 +22%），从拟合轮挖得 0.859 / 0.535、从验证轮挖得 0.859 / 0.543，都停在基线 0.860 / 0.533 附近 —— 说明瓶颈不是"没见识过自己的误判窗"。它买到的是**安全性上的稳定性**：挖验证轮（即另一会话上的跨会话误判窗）之后，三种子的负样本误触又低又紧（s01 19–22、s02 17–42、s03 8–17，对比基线的 s01 20–25、s02 29–68、s03 15–32），最坏的误触爆发被压住，代价是验证轮也进了训练、门限选择会偏乐观（测试轮从不参与挖掘，指标本身不泄漏）。

把挖掘叠到唯一达标的宽训练配置上（3 折 × 3 seed 各 9 次）同样没有增益：`--train-on-validation --align-gravity` 均值 0.908 / 0.799，加挖掘 0.900 / 0.800，再加 `--gate-objective safe-recall` 0.903 / 0.792 —— 困难负样本这条线到此关闭。三种子重跑同时暴露了单个种子的乐观：同一配置 seed 0 一次跑出 0.928 / 0.815，重跑后落到 0.908 / 0.799。9 次里只有 3 次进入"精确率 ≥0.9 且召回 ≥0.85"，且全部是留出 s02 的那一折（精确率 0.95–0.98、召回 0.89–0.93，训练集含 s01）；留出 s03 时召回 0.83–0.84，只差 0.01–0.02 未达标；留出 s01 时精确率只有 0.79–0.87，是最难的一折（训练集只有 s02+s03）。三种子的逐折负样本误触为 s01 26–41、s02 26–39、s03 37–65。

结论：按仓库原协议（每折只用一个轮次训练权重）卷积模型弱于特征基线，**瓶颈是训练数据只覆盖一个会话的朝向与手感**；让权重多看一个轮次（`--train-on-validation`，留出轮仍不可见）后，精确率与召回率都超过 kNN 与候选树 —— 把门限口径也对齐之后（候选树 0.899/0.739、kNN 0.894/0.700）这个结论不变。负样本误触在所有方案里都不为 0（kNN 11–17、候选树 8–21、CNN 16–76），因此 `false_positives_on_negative == 0` 的安全门槛在本数据集上没有任何方案能通过，`approved` 一律为 `false`；这一门槛需要更干净的负样本或更多佩戴轮次。部署建议：用全部已有轮次训练（`--train-on-validation`）、开启 `--align-gravity`，并保留运行时 `StreamRecognizer` 的去抖与冷却 —— 该配置三种子实测 0.908 / 0.799，9 次里 3 次达标，等到有全新轮次（第四个会话）的数据后再复测。

### 运行时延迟与假触发实测

`tmp/dl/latency.py` 把留出轮的真实录像逐样本喂进 `StreamRecognizer`：正样本前接一段取自真实负样本录像的"最安静"静止 pre-roll（提示之前的触发忽略但保留识别器状态，与实机一致），负样本原样回放，每个事件都算误触。延迟锚点是应用给出的提示（cue）与动作起势（能量首次到峰值 25%）。

| 模型 | 窗口 | 命中率 | 提示→事件 中位/p90 | 起势→事件 中位/p90 | 单窗 numpy 推理 | 10 条负样本（约 3.3 分钟）误触 |
| --- | --- | --- | --- | --- | --- | --- |
| 部署配置（3 折，seed 0） | 0.8 | 0.97–1.00 | 0.15–0.26 / 0.66–0.82 | −0.23–0.06 / 0.16–0.27 | 4.3–4.8 ms | 10–41 次（5–10 条触发） |
| 同上 | 0.6 | 0.98–1.00 | 0.05–0.15 / 0.16–0.72 | −0.27–−0.14 / 0.10–0.20 | 3.5–3.8 ms | 23–36 次（7–9 条触发） |
| 同上 | 0.4 | 0.98–1.00 | 0.16–0.25 / 0.61–0.81 | −0.09–0.05 / 0.19–0.29 | 2.8–2.9 ms | 14–55 次（6–10 条触发） |
| 原协议（3 折） | 0.8 | 0.74–0.88 | 0.28–0.86 / 0.89–1.11 | 0.10–0.39 / 0.41–0.55 | 4.6–4.7 ms | 4–23 次（4–10 条触发） |

同一模型（`w0-s02-k0`）只调运行时节拍：

| `inference_interval` / `debounce` | 命中率 | 提示→事件 中位/p90 |
| --- | --- | --- |
| 0.05 / 0.05（默认） | 1.00 | 0.152 / 0.760 |
| 0.02 / 0.02 | 1.00 | 0.081 / 0.522 |
| 0.15 / 0.05 | 0.99 | 0.334 / 0.942 |

结论：窗口总以最新样本结尾，**缩短窗口不降低延迟**；它把单窗推理从 4.7 ms 降到 3.6 / 2.8 ms（20 次/秒下约一个核的 9%→6%），却明显抬高假触发（0.6 在 s01/s03 变差、0.4 三折都变差），且窗口消融的均值也略降（0.908/0.799 → 0.900/0.796 → 0.904/0.754）。感受野本来就大于窗口（约 89 采样 ≈ 1.8 s 对 40 采样），所以"缩小感受野"同样没有收益，计算量线性于窗口长度。真正调延迟的是轮询节拍：0.05→0.02 把中位延迟从 152 ms 压到 81 ms、p90 从 760 ms 压到 522 ms，代价是每秒推理次数 ×2.5（约一个核的 23%）；把去抖从 0.05 降到 0.02 对延迟没有可见影响，因为模型一旦响应就是连续阳性。运行时假触发是部署的主要阻塞：部署配置下每 20 秒日常手部动作会出现 1–4 次误触发，10 条负样本里 5–10 条至少触发一次，这正是离线安全门槛 `false_positives_on_negative == 0` 在运行时侧的样子。`recognize` 的 `--inference-interval` 与 `--debounce` 可调这两个旋钮，默认值不变。

### 部署模型（`--deploy`：全部轮次进权重）

默认的 `train-dl` 必须留出一轮做测试，所以它训练不出上线模型；`--deploy` 关掉留出：

```bash
PYTHONPATH=src python -m ring.apps.vpet train-dl data/vpet_full data/vpet-dl.npz \
  data/vpet-dl-report.json --deploy --threshold 0.0 --margin 0.0 --epochs 30 --align-gravity
```

- 三个轮次全部进权重，不再早停、也不再逐轮跑门限网格，最后一次迭代的权重直接导出；报告里的 `validation` 只记最后一个轮次的（已被模型见过的）指标。
- **门限必须显式给出**：没有留出数据就没有可选的依据，缺 `--threshold`/`--margin` 时 `train_dl` 直接报错。默认工作点取宽配置实测里各折独立选出的结果 `--threshold 0.0 --margin 0.0`（12 次宽配置里 10 次独立选到 `threshold 0.0`、10 次选到 `margin 0.0`）——说明 softmax 置信度阈值在本数据集上几乎不起作用，判决实际由"argmax + trial 相邻投票 + 运行时去抖/冷却"承担。
- 报告里的精确率/召回率是**训练集数字**（模型都见过），`approved` 恒为 `false`、`test_session` 为 `null`；npz 的 meta 带 `deploy=true`，`recognize` 遇到它会打印一条"没有留出评测"的警告并放行（不必加 `--observe-only`）。
- 该模型唯一诚实的风险指标是运行时的误触发率（见上节实测）：每 20 秒日常手部动作 1–4 次误触发、10 条负样本里 5–10 条至少触发一次，且三折都过不了 `false_positives_on_negative == 0`。所以部署版适合演示与自用，不适合无人值守；拿到第四个会话的数据后应重新评测。

回归测试：`PYTHONPATH=src python -m unittest discover -s qa -p test_vpet_dl.py`，包含 numpy 与 torch 逐层一致性、重力对齐机制、识别器接线，以及部署路径（`--deploy` 必须显式给门限、导出模型带 `deploy` 标记）；未装 torch 时相关用例自动跳过。

### 实时演示窗口（`demo`）

```bash
.venv\Scripts\python.exe -m ring.apps.vpet demo
```

窗口**先选模型再识别**：模型下拉列出 `data/` 里所有可加载的 `.npz`/`.joblib`/`.json`，并标注它是部署模型还是过门槛模型、窗口长度、采样率、是否重力对齐、阈值/间隔；`--model` 可以预选，也可以"浏览模型…"挑别处的文件。点"开始识别"后默认订阅**正在运行的 Ring Studio 数据流**（`127.0.0.1:17888`，所以先 `ring-studio` 并连好戒指、戴在手上），也可以"选择录像…"回放一段 `data/vpet_full` 录制来验证。识别走与 `recognize` 完全相同的 `StreamRecognizer`（同样的去抖与冷却、同样的事件语义），界面显示当前标签（含对应 VPet 动作）、七类概率条、事件历史与单窗推理耗时。

| 参数 | 作用 |
| --- | --- |
| `--model PATH` | 预选模型（否则在窗口里挑） |
| `--folder DIR` | 扫描模型的目录（默认 `data/`） |
| `--ring ADDR` | 只订阅这一枚戒指，留空为全部 |
| `--replay FILE` | 直接回放一段录像而不是实时流 |
| `--speed N` | 回放加速倍数（识别语义与实时一致，因为节流按样本时间戳） |
| `--headless` | 不开窗口，按 JSON 行打印决策（无显示器或自检用） |
| `--self-test [SEC]` | 建窗后自动开始，SEC 秒后退出并打印摘要（配合 `QT_QPA_PLATFORM=offscreen` 可无头验证整条界面路径） |
| `--inference-interval` / `--debounce` | 与 `recognize` 同义的两个节拍旋钮 |

回放与自检示例（本机验证：36 个测试通过，窗口自检 24 次决策、1 次 `tap` 事件）：

```bash
.venv\Scripts\python.exe -m ring.apps.vpet demo --headless --model data/vpet-dl.npz --replay data/vpet_full/s02_tap_11.jsonl
```

注意：实时模式需要 `ring-studio` 已连上戒指并在推流（窗口只订阅、不自己连 BLE，所以戒指同时只能被一个程序占用）；点"停止"或关窗会断开订阅。部署模型 `data/vpet-dl.npz` 没有留出轮次，界面会明确标注"部署模型（未过离线门槛）"，它的风险是运行时的误触发率（见上节实测）。
