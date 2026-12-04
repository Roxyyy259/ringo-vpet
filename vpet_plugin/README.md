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

`PYTHONPATH=src` 需在当前 PowerShell 环境中设置，或先安装项目。采集标签：`wave` 挥手、`tap` 食指倒扣敲、`lift` 抓取提起、`dead` 手枪、`pet` 抚摸、`snap` 弹指、`double_tap` 指间双击、`slide_next`/`slide_prev` 两个滑动方向、`release` 放下松开、`negative` 静止和日常动作。每个动作从开始到结束单独录一段；负样本按日常动作连续录制，可用更长 `--duration`。每一轮都覆盖所有标签，至少录三轮；最后一轮只用于测试，前两轮分别用于训练和门槛选择。测试轮的负样本总计至少十分钟。保持固定手指和戒指朝向，录制文件不要手动截取或混入其他动作。

```powershell
python -m ring.apps.vpet train data/vpet data/vpet-model.json data/vpet-report.json
python -m ring.apps.vpet recognize data/vpet-model.json --ring AA:BB:CC:DD:EE:FF --observe-only
python -m ring.apps.vpet recognize data/vpet-model.json --ring AA:BB:CC:DD:EE:FF
```

训练报告按录制轮次隔离，含各类正确、漏检、误触及混淆记录。准确率、召回率和十分钟负样本门槛未通过时，只能观察事件，不会驱动桌宠。`lift` 开始提起，倾斜控制方向，`release` 放下；断流与退出时结束移动。移动速度与静止区可用 `--move-speed`（像素/秒）和 `--tilt-dead-zone` 调整。正式验收仍需记录实时触发延迟和十分钟日常使用的误触次数。
