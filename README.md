# LeRobot Viewer 操作说明

LeRobot Viewer 在本地浏览器中查看、剪辑和导出 LeRobot v2.1 与 v3.0 数据集。左侧是数据目录，中央嵌入 Rerun，底部是剪辑时间轴，右侧显示当前帧的数据。先配置工作台环境就能打开项目。两个 LeRobot 环境用于可选的官方读取器回读。

## 用 Miniconda 配置工作台

以下命令适用于 Apple Silicon macOS 和常见的 Ubuntu x86_64 环境。先安装对应架构的 Miniconda，打开能运行 `conda` 的终端。若安装在 `~/miniconda3` 且当前终端尚未初始化，可运行 `source ~/miniconda3/etc/profile.d/conda.sh`。首次安装需要访问 conda-forge、PyPI 和 npm。[Miniconda 官方说明](https://docs.anaconda.com/miniconda/) · [Conda 环境管理](https://docs.conda.io/projects/conda/en/stable/user-guide/tasks/manage-environments.html)

```bash
conda create -n lerobot-viewer -c conda-forge --override-channels \
  python=3.12 nodejs=22 pip 'av>=14' 'ffmpeg=*=gpl_*'
conda activate lerobot-viewer

cd "/Users/leo/Desktop/vla_test/viewer"
python -m pip install -e .
npm install
npm run build
```

在 Ubuntu 上把 `cd` 后的路径换成该机器的 `viewer` 项目目录。工作台的 Python 依赖由 `pyproject.toml` 管理，前端依赖由 `package.json` 管理。`npm run build` 会先从已安装的 Rerun 包复制本地 WASM，再生成 `dist/`。工作台环境负责读取 Parquet、解码和重编码视频，以及提供网页和 API。

这里让 Conda 在同一环境中解析 PyAV 和 FFmpeg。RGB 视频导出用 `libx264`，12 位单通道深度视频用 `libx265`，并要求支持 `gray12le`。Conda 命令中的构建标签 `gpl_*` 对应包含这两个编码器的 FFmpeg 变体。[conda-forge PyAV 构建配方](https://github.com/conda-forge/av-feedstock/blob/main/recipe/meta.yaml) · [conda-forge FFmpeg 构建脚本](https://github.com/conda-forge/ffmpeg-feedstock/blob/main/recipe/build.sh)

### OpenCV 光流依赖

OpenCV 是可选依赖，仅用于 RGB 画面的「平滑变形（光流）」。工作台所用的 Python 环境如果已有可用的 OpenCV 4.10 或更新的 4.x，或者 OpenCV 5.x，可用 `python -m pip install -e .` 安装工作台并复用现有包。同一环境保留一个提供 `cv2` 的发行包。[OpenCV Python 发行包说明](https://pypi.org/project/opencv-python-headless/#installation-and-usage)

打开网页时，工作台检查后端能否加载符合版本要求且包含所需光流接口的 `cv2`。如果检查失败，接头平滑和自动平滑的「平滑变形（光流）」选项会置灰，悬停时显示「需安装cv环境，详情见对应文档」。仍可选择保持左端帧、保持右端帧或交叉淡化。

如果此前将自动平滑的画面方式设为光流，当前会话会沿用原来的阈值与速度设置，并使用「保持左端帧」处理画面。已经启用光流的接头可在接头设置里切换画面处理方式或关闭该处平滑。

需要为新环境安装光流依赖时，从 `viewer/` 运行下列命令。可选依赖声明为 `opencv-python-headless>=4.10,<6`，允许 pip 从兼容的发行版中选择版本。

```bash
python -m pip install -e '.[optical-flow]'
```

安装后重启工作台服务并刷新网页，页面会重新读取光流可用状态。

OpenCV 5.x 保留了光流和图像重映射的 Python 接口。其双线性重映射结果可能与 4.x 略有差异，光流预览会随 OpenCV 版本重新生成。[OpenCV 5 光流示例](https://docs.opencv.org/5.0/examples/samples_python_snippets_opt_flow_py.html) · [OpenCV 5 重映射说明](https://github.com/opencv/opencv/wiki/OpenCV-4-to-5-migration#accelerated-warping)

## 启动服务与打开数据

从 `viewer/` 启动服务。左侧文件夹树从项目的父目录开始，例如 `/Users/leo/Desktop/vla_test`。可浏览服务进程有权限读取的任意文件夹，包括其他磁盘或挂载目录。

```bash
conda activate lerobot-viewer
cd "/Users/leo/Desktop/vla_test/viewer"

python -m lerobot_viewer
```

打开本地工作台后，在左侧单击文件夹名称可选中并展开，双击可进入该文件夹。用向上箭头回到上一级，也可输入绝对路径或 `~/datasets` 这类路径，再按回车或点击「定位」。[本地工作台](http://127.0.0.1:8765/)

点击「打开此文件夹」后，服务会扫描所选位置并显示识别到的 LeRobot 数据集。展开数据集，选择一条 episode 即可编辑。点击「更换文件夹」可重新定位，侧栏只显示当前数据目录。

终端保持开启。结束时在启动服务的终端按 `Ctrl+C`。用同一个状态目录启动并重新选择原文件夹，即可继续原来的工程。更新网页源码后，从项目目录重新执行 `npm run build`，重启后端并刷新页面。

按上述方式启动时，`viewer/.viewer/workbench.sqlite3` 保存目录索引与剪辑工程，`viewer/.viewer/recordings/` 保存按需生成的预览，`viewer/.viewer/exports/` 是默认导出目录。

| 可选参数 | 用法 |
| --- | --- |
| `--root` | 可选的启动预选目录。传入多个时首个目录在启动后显示。省略时在网页左侧选择。 |
| `--state` | 指定 SQLite 和预览缓存目录，默认是启动目录下的 `.viewer/`。以后使用同一路径可继续编辑。 |
| `--output` | 指定网页的默认导出父目录。省略时使用状态目录下的 `exports/`。可在网页中另选。 |
| `--web` | 指定包含 `index.html` 的构建目录，默认使用项目里的 `dist/`。 |
| `--port` | 指定仅在本机监听的端口，默认 `8765`。 |
| `--robot-profiles` | 指向机器人配置 JSON，用于定义字段单位、关节映射、动作时序及可选的 URDF 模型。 |
| `--reader-v21-python` / `--reader-v30-python` | 指向对应 LeRobot 环境中 Python 的绝对路径。 |

如果后端运行在 Ubuntu 工作站，先在工作站上构建前端并启动服务，再在 Mac 的另一个终端建立端口转发。左侧显示工作站上的目录，输入的路径也在工作站上解析。[本地工作台](http://127.0.0.1:8765/)

```bash
ssh -N -L 8765:127.0.0.1:8765 YOUR_USER@YOUR_SERVER
```

开发前端时也可保留后端进程，在另一终端进入同一个 `viewer/` 目录运行下列命令，并打开 [Vite 开发页](http://127.0.0.1:5173/)。当前 `vite.config.ts` 将 `/api` 转发到 `127.0.0.1:8765`。开发模式使用这个后端端口。

```bash
conda activate lerobot-viewer
npm run dev -- --port 5173 --strictPort
```

## 给导出配置官方 LeRobot 回读

只需要哪个格式的官方回读就建哪个环境。这里选用 `lerobot==0.3.3` 对应 v2.1，`lerobot==0.4.0` 对应 v3.0。两个版本各放一个环境，工作台会用传入的解释器启动独立的读取进程。工作台的浏览、剪辑和导出本身使用项目内的读写实现，平时只需激活 `lerobot-viewer`。[v2.1 读取器源码](https://github.com/huggingface/lerobot/blob/v0.3.3/src/lerobot/datasets/lerobot_dataset.py) · [v3.0 读取器源码](https://github.com/huggingface/lerobot/blob/v0.4.0/src/lerobot/datasets/lerobot_dataset.py)

```bash
conda create -n lerobot-reader-v21 -c conda-forge --override-channels python=3.10 pip
conda run -n lerobot-reader-v21 python -m pip install 'lerobot==0.3.3'

conda create -n lerobot-reader-v30 -c conda-forge --override-channels python=3.10 pip
conda run -n lerobot-reader-v30 python -m pip install 'lerobot==0.4.0'
```

然后在启动命令里加上两个解释器的路径。若只配置了一个读取器，保留对应的一项即可。

```bash
conda activate lerobot-viewer
cd "/Users/leo/Desktop/vla_test/viewer"

VIEWER_PY21="$(conda run -n lerobot-reader-v21 python -c 'import sys; print(sys.executable)')"
VIEWER_PY30="$(conda run -n lerobot-reader-v30 python -c 'import sys; print(sys.executable)')"

python -m lerobot_viewer \
  --reader-v21-python "$VIEWER_PY21" \
  --reader-v30-python "$VIEWER_PY30"
```

官方回读阶段以离线模式打开已写出的数据，核对 episode 数、帧数，以及每条导出 episode 首尾帧的相机数据。实际运行的读取器版本须与导出格式一致。

## 网页操作

1. **打开示教。** 从左侧文件夹树打开目录，再展开识别出来的数据集并选择一条 episode。可按数据集名或编号搜索，也可在数据集页筛出有异常的 episode。「结构通过」表示目录和元数据快检通过。浏览时发现的解码问题会按相机、源文件和受影响的源数据行记录。
2. **定位与剪辑。** 「原始」载入整条源 episode，「剪辑预览」载入整条编辑时间轴。中央 Observation 用 2×2 布局显示三格相机画面和一格关节角曲线，更多相机可在第三格的标签里切换。相机、曲线和网页视频轨共用播放头。时间轴默认适应全长，可用放大、缩小按钮或滑块调整，点击「适应整段」回到全览。点击标尺或视频轨定位，按住 `Shift` 拖动可以选区。拖动片段边缘可裁剪，拖动片段可调整顺序。用目录条目旁的 `+`，或把 episode 拖到时间轴上，可选择一段兼容示教加入工程。
3. **删除静帧。** 在「剪辑预览」中点击「一键删除静帧」。连续至少三帧中，每个关节角的最大波动均在容差内时，会在「静帧」轨标出这一段。容差默认为 `0.0001`，可点按钮右侧的齿轮调整，单位沿用源数据，设为 `0` 时要求完全相同。左键点击标注后，选「确定删除」同步移除中间的视频帧和数据行，保留首尾两帧。选「取消标注」可以保留整段并移除标记。删除可撤销，后续标注会随时间轴前移。
4. **修改当前帧。** 暂停播放，在剪辑预览中展开右侧的状态、动作或位姿字段。对数字和布尔字段修改后点「保存本帧」。面板显示原值、当前值和源帧信息。支持撤销和重做，修改随工程自动保存到 SQLite。
5. **平滑接头。** 点击分割点的曲线图标，启用该处平滑并设置关节插值帧数和画面处理方式。时间轴用紫色标出合成帧。要按末端位姿差异批量处理，使用「一键自动平滑」。单接头弹窗和一键平滑右侧齿轮都可设置导出时的末端位姿解算。
6. **另存数据集。** 点击「导出」旁的「导出目录」，逐级浏览或输入路径定位，再点「选择此目录」。随后点击「导出」，核对目录、选择格式并填写输出名称。含平滑插帧时，选择合成过渡的动作语义。窗口会显示任务状态和最终目录，可取消正在进行的导出。

导出目录是后端所在机器上的现有文件夹，须可写且位于参与剪辑的源数据集之外。每次导出会用填写的名称在所选目录中创建一个新数据集文件夹。选择在当前页面内跨 episode 生效，刷新页面或点击「使用默认目录」会恢复启动时设定的目录。

| 快捷键 | 操作 |
| --- | --- |
| `Space` / `←` / `→` | 播放或暂停、上一帧、下一帧。 |
| `I` / `O` | 设置选区入点和出点。出点包含当前帧。 |
| `X` | 在播放头切开。 |
| `Delete` / `Backspace` | 删除选区。空选区时可删除选中的片段。 |
| `⌘Z` / `Ctrl+Z` | 撤销。加 `Shift` 重做。 |

帧索引从 0 开始。加入片段时填写的结束帧采用半开区间，例如 `[60,90)` 取源第 60 到 89 帧。源数据只读。要编辑已导出的副本，可在左侧通过路径定位并打开输出目录。

### 接头平滑

手动编辑接头时，勾选「启用此接头的平滑」，再填写 1 至 3000 帧。新接头预填 8 帧，已有过渡预填其已保存的帧数。应用后，工作台读取两端的关节值并用五次时序插值。手动平滑只需有效的关节数据，缺少末端位姿的示教也可使用。滑动播放头可查看生成的画面、关节角曲线和右侧帧数据。平滑设置随工程保存，支持撤销和重做。

一键平滑用实测端点的末端位姿决定是否启用。默认在位移超过 `0.005 m` 或旋转超过 `3°` 时启用，按 `0.15 m/s` 和 `60°/s` 的默认速度上限估算帧数，单接头最多自动插入 300 帧。已经启用的手动设置优先。若估算需要更多帧，可通过齿轮提高上限或在单接头设置里填写帧数。编辑实测端点后，可再次点击一键平滑来为自动接头重新估算帧数。

视频可保持左端帧、保持右端帧、交叉淡化或用双向光流变形。对深度画面选择淡化或变形时，合成帧沿用较近端的深度值。原始端点保留在插入区间的两侧，删除完整的紫色过渡区间会关闭该接头的平滑。使用「查看接头画面」可对照原有端点及动作连续性检查。

### 导出时解算末端位姿

这是可选功能，默认关闭。启用后，导出器用合成帧实际写入的关节坐标和 URDF 运动学链求出工具的位置与姿态，并填入原有的 LeRobot 位姿字段。它支持 v2.1 和 v3.0、XYZ 位置与可选的四元数、混合字段中的指定分量，以及配置了各自工具 link 的双臂。解算只作用于勾选的接头所插入的帧。

在工作台的 Python 环境和项目目录中安装可选依赖 `pin>=3.9,<5`。已有兼容的 Pinocchio 安装也可直接使用。[Pinocchio 安装说明](https://stack-of-tasks.github.io/pinocchio/download.html)

```bash
conda activate lerobot-viewer
python -m pip install -e '.[kinematics]'
```

复制机器人配置模板，用数据集的 `robot_type` 或绝对路径作键，填写下表中的配置。`urdf` 接受绝对路径或相对于配置 JSON 的路径。使用 Xacro 的机器人需提供展开后的 URDF。[机器人配置模板](robot-profiles.example.json)

| 配置项 | 填写方式 |
| --- | --- |
| `urdf` | 机器人 URDF 文件路径，例如 `models/robot.urdf`。 |
| `joints.<URDF关节名>` | 填原有的数值 `field` 和从 0 开始的 `index`。模型坐标由 `源值 × scale + offset` 得出，旋转关节用弧度，移动关节用米。若源是度，`scale` 可填 `0.017453292519943295`，从毫米换到米可填 `0.001`。默认 `scale: 1`、`offset: 0`。固定关节和 URDF 声明的从动关节由模型处理。 |
| `poses.<末端名称>` | 复用原有的浮点数 `field`、`xyz`、`xyzw` 和 `scale_to_meters`，再用 `base_link`、`link` 指定参考系和工具的 URDF link 名。原字段按 WXYZ 存储时，仍按 X、Y、Z、W 的顺序填写对应索引，例如 `[4, 5, 6, 3]`。只有位置的字段可设置 `xyzw: []`。 |

选择与原位姿坐标系原点和轴方向相同的 `base_link`。通往目标 link 的每个独立单自由度关节都需映射到关节值。跨数据集接头需使用同一个 URDF 和相同的字段映射。配置好后用 `python -m lerobot_viewer --robot-profiles /absolute/path/to/robot-profiles.json` 启动，或在已有启动命令上补这个参数。

在单接头弹窗勾选「导出时用模型解算末端位姿」，或在一键平滑的齿轮中勾选后执行一键平滑。缺少可用的模型、映射或依赖时，选项会置灰并说明原因。已勾选的接头如果换到缺少模型的机器，可在接头设置里取消勾选。续用浏览器保存的一键设置时，当前工程缺少模型会执行普通的一键平滑，并在工具栏显示解算不可用。

预览使用原有的字段插值。导出先按原列类型写入关节数据，再求正运动学，按原字段、单位、分量顺序和形状写入位姿。依赖下一帧观测的动作及 `next.*` 字段随后按合成后的观测生成。若已勾选的接头无法解算，导出任务会指出对应接头和错误原因。

### 接头、动作与训练索引

- **绝对目标。** 如果 `action` 是绝对关节位置或绝对位姿目标，按两端动作和同一五次时序生成合成动作。位姿动作的四元数分量可以在机器人配置中声明。
- **下一帧目标或状态增量。** 指定与 `action` 同维度、同分量顺序、同单位的状态字段。前者取下一帧状态，后者计算下一帧减当前帧，重建合成帧及进入过渡的动作。逐分量增量适用于线性坐标。
- **语义未知。** 保留合成画面和观测，由训练索引屏蔽不能确认含义的过渡动作。前三种可推导的动作语义允许通过有效起点索引采样合成帧。依赖后继的字段可以从同名状态字段重建，无法推导的字段需选「语义未知」。
- **生成有效起点索引**保留导出片段中的行，并标记会越过 episode 边界或使用无效动作的训练起点。观测和动作偏移应与训练器实际取样的偏移一致，单位为帧。单帧策略可从 `0` 开始。使用上一帧与当前帧的观测，并预测当前至后两帧的动作时，可填观测 `-1,0`、动作 `0,1,2`。
- **要求所有动作可直接使用**会在导出器识别到无效转移时拒绝导出。已声明的动作时序会参与这项判断。常见例子是增量动作仍指向已被剪去的后继帧。
- 训练端需要显式应用 `viewer/valid_starts.parquet`。`lerobot_viewer/training.py` 的 `ValidStartsDataset(dataset, export_root)` 可包裹完整的 LeRobot 数据集。它把过滤后的采样序号映射到完整数据集的全局行号，再调用原数据集的取样逻辑。创建 LeRobot 数据集时，仍要传入策略实际使用的时间偏移。

| 每次导出随附的文件 | 内容 |
| --- | --- |
| `viewer/provenance.jsonl` | 实测行的来源、相机 PTS 和字段修改。合成行记录接头两端的来源、画面处理方式、插值权重及通过模型解算的字段。 |
| `viewer/valid_starts.parquet` | 全局索引、episode 内索引、是否可作为训练起点，以及无效动作和合成帧标记。 |
| `viewer/manifest.json` | 导出使用的工程修订、版本、帧数、末端位姿解算帧数、动作和观测偏移、回读状态及输出路径。 |
| `viewer/official-readback.log` | 配置了相应版本的官方读取器并通过回读时，随导出保留的日志。 |

### 配置机器人字段

从示例创建自己的 JSON，用 `--robot-profiles /absolute/path/to/robot-profiles.json` 加载。最外层键可用 `meta/info.json` 中的 `robot_type` 或数据集绝对路径。绝对路径的配置优先。`fields` 里填写原有字段名、分量名、单位、坐标系和四元数分量索引。`joints` 指定关节角曲线、静帧检测和接头平滑使用的分量。[机器人配置模板](robot-profiles.example.json)

静帧检测和接头平滑优先读取 `joints` 中指定的关节分量。未配置时，先寻找 `observation.joint_angles`、`observation.joint_positions` 或 `observation.qpos` 一类数值字段，再采用未标记为位姿的数值型 `observation.state`。如果 `observation.state` 混有位姿、夹爪或其他量，在 `joints` 中列出要使用的关节角分量。

自动平滑读取 `poses` 指定的末端位姿。每个末端可配置 `field`、三个 `xyz` 索引、按 XYZW 顺序排列的 `xyzw` 索引和 `scale_to_meters`。没有显式配置时，自动识别形状为 3 或 7 的 `observation.ee_pose`、`observation.eef_pose`、`observation.end_effector_pose`、`observation.tcp_pose` 或 `observation.tool_pose`。未声明单位和分量顺序时，位置按米处理，七维位姿按 XYZ 和 XYZW 读取。只有位置时按位移估算。双臂可以为两个末端分别配置位姿。

`action_alignment` 有 `unknown`、`same_frame` 和 `next_frame` 三种值。根据采集定义填写。`seam_limits` 可以按字段给出最大允许变化量，沿用源字段的量纲。例如，关节字段存的是弧度，限值也填弧度。

## 技术原理

```mermaid
flowchart LR
    D["本地 LeRobot 数据"] --> F["格式解析与时间对齐"]
    F --> A["FastAPI"]
    A <--> S["SQLite 工程与目录索引"]
    A --> P["整段 Observation 录制与缩略图"]
    P --> R["浏览器中的 Rerun"]
    U["目录树、时间轴、帧编辑栏"] <--> A
    U <--> R
    A --> E["后台导出任务"]
    E --> O["新 LeRobot 数据集与来源记录"]
```

- **目录索引。** FastAPI 按需分页读取用户浏览的服务器目录。点击「打开此文件夹」时才启动后台扫描，并将识别到的数据集位置、episode 元数据和异常写入 SQLite，供剪辑工程定位源数据。浏览器只渲染视口附近的目录行。扫描时检查元数据和文件引用，打开示教后才读取相机画面。
- **格式差异。** v2.1 通过 `episodes.jsonl` 定位每条示教的 Parquet 和各路视频。v3.0 从 episode 元数据分片读取数据文件编号、全局行范围以及每路视频在共享 MP4 中的开始与结束时间。两种版本统一转换成源行与媒体引用。[LeRobot v3.0 存储布局](https://huggingface.co/docs/lerobot/lerobot-dataset-v3)
- **精确同步。** 以 Parquet 数据行为时间轴基准。PyAV 用 `PTS × time_base` 换算实际展示时间，再减去视频流的时间原点。v3.0 先把相机在分片中的偏移加到 episode 的局部时间，再匹配画面。当前容差是 `0.49 / FPS` 秒。超出容差或无法解码的画面会标为异常。同一数据行中存储的图像按行读取。[PyAV 时间基准](https://pyav.basswood-io.com/docs/stable/api/time.html)
- **整段预览。** 后端按当前片段顺序生成完整 Observation RRD。PyAV 可用 `libx264` 时，每路相机录成 MP4，并将实际视频时间戳、缩略图、相机对齐信息和关节角曲线映射到同一个整数 `edit_frame` 时间轴。缺少编码器时采用逐帧 JPEG。曲线包含剪辑工程保存的逐帧改值。片段顺序、源帧范围和关节角曲线一致时复用录制缓存。[Rerun 网页集成](https://rerun.io/docs/viewer/integrations/embed-web) · [Rerun Web Viewer 接口源码](https://github.com/rerun-io/rerun/blob/0.44.0/rerun_js/web-viewer/index.ts)
- **工程与静帧检测。** SQLite 保存片段的源区间、顺序、修订值、接头决定和撤销历史。后端读取 Parquet 关节角并应用工程里的逐帧修改，以每个关节在候选段内的最大值减最小值与容差比较。关节角缺失或非有限时中断连续区间。候选使用半开区间。例如标注 `[12,17)` 时，保留时间轴第 12 和 16 帧，使用区间删除操作移除第 13 到 15 帧。容差保存在当前浏览器里，修改后可重新检测。
- **轨迹平滑。** 两个实测端点之间用五次时序 `10u³ − 15u⁴ + 6u⁵` 插值关节，过渡两端的插值速度和加速度为零。普通位姿插值用同一时序，四元数采用最短弧球面插值。一键平滑根据实测末端位移、旋转角和五次时序的峰值斜率 `1.875` 估算时长，再向上对齐到源帧率。由关节正运动学得到的空间轨迹随模型变化。[Flash 与 Hogan 的最小加加速度模型](https://doi.org/10.1523/JNEUROSCI.05-07-01688.1985) · [Shoemake 的四元数旋转插值](https://doi.org/10.1145/325165.325242)
- **末端位姿解算。** Pinocchio 读取 URDF 的运动学模型，以合成关节坐标求两个 link 的相对变换。导出器依照配置将位置和单位四元数写回已有列，在计算依赖后继的动作和数据统计前完成。[Pinocchio 模型读取和正运动学示例](https://github.com/stack-of-tasks/pinocchio/blob/v4.1.0/examples/overview-urdf.py)
- **光流变形。** RGB 画面用 OpenCV 计算两端的稠密光流，将两端画面变形到中间时刻后混合。它使用双向光流合成的思路，遮挡区域仍可能有合成伪影。[Jiang 等人的视频插帧论文](https://openaccess.thecvf.com/content_cvpr_2018/html/Jiang_Super_SloMo_High_CVPR_2018_paper.html)
- **导出。** 后台任务按提交时的工程修订读取源帧，并通过与预览相同的过渡时序生成合成数据。它重建帧号、时间戳、任务映射与统计，按选择生成过渡动作和有效训练索引。v2.1 按 episode 写文件，v3.0 还写共享分片及偏移。任务在提交时解析并占用完整输出路径，在同一父目录写临时文件并回读视频的帧数和时间，成功后将临时目录改名为最终输出名。

## 源码文件职责

### 项目入口与配置

| 文件 | 作用 |
| --- | --- |
| `README.md` | 操作、环境配置、技术原理和文件索引。 |
| `pyproject.toml` | Python 版本、服务依赖和 `lerobot-viewer` 命令入口。 |
| `package.json` | React、Vite、Rerun Web Viewer 依赖及 `dev`、`build` 脚本。 |
| `tsconfig.json` | TypeScript 的编译目标、JSX 和模块解析设置。 |
| `vite.config.ts` | Vite 开发服务与 API 代理，定义前端构建设置。 |
| `index.html` | 网页文档和挂载 React 的根节点。 |
| `scripts/prepare-rerun.mjs` | 从 npm 依赖中复制 Rerun 的 WASM 到 `public/rerun/`。 |
| `robot-profiles.example.json` | 机器人字段、单位、可选 URDF、末端 link 与关节映射配置模板。 |
| `.gitignore` | 忽略环境、状态缓存、前端依赖和构建产物。 |
| `LICENSE` | Apache-2.0 许可证文本。 |

### Python 后端

| 文件 | 作用 |
| --- | --- |
| `lerobot_viewer/__init__.py` | Python 包入口标记。 |
| `lerobot_viewer/__main__.py` | 解析命令行参数并启动 Uvicorn。 |
| `lerobot_viewer/app.py` | 创建 FastAPI 服务、配置请求限制、提供目录、工程、预览和导出接口。 |
| `lerobot_viewer/catalog.py` | 解析和分页读取服务器路径，管理 SQLite 数据集索引和异常。 |
| `lerobot_viewer/formats.py` | 识别 v2.1 和 v3.0，解析元数据、分片、任务和字段，按 episode 读取 Parquet。 |
| `lerobot_viewer/media.py` | 对齐和解码相机画面，生成过渡画面，整理媒体异常。 |
| `lerobot_viewer/smoothing.py` | 读取末端位姿，提供五次时序、四元数插值和限速帧数计算。 |
| `lerobot_viewer/kinematics.py` | 加载可选的 URDF 模型，核对关节及位姿映射，用正运动学填充合成帧的位姿列。 |
| `lerobot_viewer/projects.py` | 保存剪辑工程和修订记录，检测静帧，执行裁剪、拆分、拼接、改值和撤销，判断接头是否可作为连续轨迹。 |
| `lerobot_viewer/preview.py` | 创建整段 Observation 录制，生成视频轨缩略图和接头预览图。 |
| `lerobot_viewer/export.py` | 执行后台导出、视频编码、格式写出、统计计算、输出回读及来源追踪。 |
| `lerobot_viewer/readback.py` | 用对应版本的官方 LeRobotDataset 打开导出结果并核对首尾帧。 |
| `lerobot_viewer/training.py` | 提供读取训练索引的 `ValidStartsDataset` 包装器。 |

### React 前端

| 文件 | 作用 |
| --- | --- |
| `src/main.tsx` | 挂载页面，管理当前数据集、episode、工程和当前页面的导出目录选择。 |
| `src/Catalog.tsx` | 路径定位和文件夹树，以及数据集与 episode 的搜索、分页和异常提示。 |
| `src/DatasetOverview.tsx` | 数据集摘要、episode 列表及异常筛选。 |
| `src/Editor.tsx` | 连接时间轴、Rerun 和右栏，管理播放状态、编辑命令、工程修订及导出进度。 |
| `src/RerunPanel.tsx` | 初始化官方 Web Viewer、加载 RRD、发送定位和播放命令并接收回调。 |
| `src/Timeline.tsx` | 绘制缩略图、标尺、播放头和数据轨，处理缩放、裁剪、静帧与平滑接头标注。 |
| `src/Smoothing.tsx` | 单接头和一键平滑的设置面板，显示末端位姿解算可用状态。 |
| `src/Inspector.tsx` | 显示帧来源、相机对齐情况、字段原值与当前值，并提交逐帧修改。 |
| `src/Dialogs.tsx` | 加入片段、删除静帧、异常详情、接头对照、选择导出目录和导出对话框。 |
| `src/api.ts` | 封装 HTTP 请求、编辑提交、预览和时间格式。 |
| `src/types.ts` | 目录、帧、工程和导出任务的前端数据类型。 |
| `src/style.css` | 工作台布局、目录、时间轴、编辑栏和对话框样式。 |

## 常见问题

| 现象 | 处理方式 |
| --- | --- |
| 浏览器提示网页资源尚未构建 | 在 `viewer/` 运行 `npm install` 和 `npm run build`。使用其他构建目录时，启动参数 `--web` 指向含 `index.html` 的目录。 |
| 左侧目录里没有预期数据集 | 确认打开了包含该数据集的文件夹，且服务进程可以读取数据集的 `meta/info.json`，然后在网页刷新目录。 |
| 导出报 `libx264` 或 `libx265` 缺失 | 在已激活的工作台环境里查看下方命令的结果。编码能力以 PyAV 能打开的编码器为准。 |
| 官方回读报版本不符或无法导入 `lerobot` | 确认 `--reader-v21-python` 和 `--reader-v30-python` 指向各自独立环境的解释器。读回时使用目标格式对应的版本。 |
| 端口 `8765` 被占用 | 生产启动可改用 `--port 8766`，浏览器地址同步改端口。使用 Vite 开发模式时，代理目标也需要改到同一端口。 |

```bash
conda activate lerobot-viewer
python -c 'import av; print(av.__version__); print({name: name in av.codecs_available for name in ("libx264", "libx265")})'
```

本说明按当前源码编写。首次安装、服务启动、真实数据回放及两种格式的导出仍待在你的环境中验证。
