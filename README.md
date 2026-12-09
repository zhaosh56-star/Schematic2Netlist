# Schematic2Netlist

从一张 Analog Canvas 风格的 PNG 原理图提取器件和引脚之间的物理连接，输出结构 SPICE 网表。仓库包含 14 类 YOLO11n 权重、推理配置、旋转与镜像引脚模板，以及用来核对两份网表的图同构工具。

## 516 张 PNG 的大模型与 YOLO 对比

下载 516 张测试图和同版本的官方 Abstract 网表，把视觉大模型接入同一批 PNG，即可得到两种算法的逐图对比。仓库附有现有 YOLO 流程实际生成的 516 份网表，按完整连接关系评分为 **500/516（96.90%）**。[数据包](datasets/analog_canvas_wired_abstract_yolo14_devices.zip) · [Linux 服务器运行步骤、识图客户端与评分脚本](benchmark516/README.md)

| 输入 PNG | 从 PNG 识别的器件、引脚和导线 |
| --- | --- |
| ![Analog Canvas 电路 dmwa7gqwqr](reports/solid-power-stem-20261208/dmwa7gqwqr/input.png) | ![顶部四个 PMOS 的源极接在同一条 VDD 母线上](reports/solid-power-stem-20261208/dmwa7gqwqr/after.png) |

`dmwa7gqwqr` 顶部的四个 PMOS 共用一条 VDD 母线。按 D、G、S、B 的顺序，最左 M5 导出为 `XM1 N1 N1 VDD VDD PMOS4`。从原 PNG 提取的整图连接与工程的官方 Abstract 网表一致。[修正前后对照](reports/solid-power-stem-20261208/report.md) · [生成网表](reports/solid-power-stem-20261208/dmwa7gqwqr/after.cir) · [官方 Abstract](reports/solid-power-stem-20261208/dmwa7gqwqr/official.cir)

## 安装与运行

以下 PowerShell 命令使用 Python 3.12。在 Linux 或 macOS 上，将 `.venv/Scripts/python` 替换为 `.venv/bin/python`。导线细化使用 OpenCV contrib 的 `ximgproc.thinning`，因此先安装包含 contrib 的运行依赖，再单独安装 Ultralytics，使 `cv2` 始终由同一个 wheel 提供。

```powershell
git clone https://github.com/zhaosh56-star/Schematic2Netlist.git
cd Schematic2Netlist
python -m venv .venv
./.venv/Scripts/python -m pip install -r requirements.txt
./.venv/Scripts/python -m pip install --no-deps ultralytics==8.3.228
$example = 'reports/solid-power-stem-20261208/dmwa7gqwqr'
./.venv/Scripts/python -m schematic2netlist "$example/input.png" --netlist-profile abstract --no-dashed-wires -o results/demo
./.venv/Scripts/python -m schematic2netlist.compare_spice results/demo/circuit.cir "$example/official.cir"
```

此例应输出 `equivalent: true`，两边各有 7 个电气器件。换成自己的 PNG 时，只需替换推理命令的图片路径。CPU 可以完成推理。使用 NVIDIA GPU 时，在安装运行依赖前先装好与驱动兼容的 PyTorch 2.5.1 和 torchvision 0.20.1 CUDA 构建。

| 输出文件 | 内容 |
| --- | --- |
| `circuit.cir` | 结构子电路与各器件有序的引脚网络。网表中保留连接关系，元件数值和模型参数由使用者补充。 |
| `connectivity.json` | 器件框、姿态、具名引脚坐标、每个引脚的 net、交点和诊断。 |
| `overlay.png` | 器件与引脚在输入原图上的识别位置。 |
| `wires.png` | 按独立网络着色的导线，可与原图逐处核对。 |

## 从像素到网表

1. 在 PNG 上估计线宽并增强浅色笔画。YOLO 用贴合符号本体的框定位 11 类电气器件、地、电源标记和跨线。大图使用重叠图块。类别顺序见[14 类定义](training/data.yaml)。
2. 用原图像素匹配器件的旋转和镜像模板，恢复 MOS 的 D/G/S/B、BJT 的 C/B/E、运放的正负输入等具名引脚位置。两种电感画法共用一个检测类。
3. 挖掉器件主体，保留引脚出口，把导线细化成线段并分析分叉。T 形接头和带实心点的交会按接触连接。无点跨线按相对方向分别穿过。
4. 根据引脚位置和方向接入导线。对 T 形电源符号，检查横杠两侧的连续笔画，确认引脚朝向。根据读到的电源名合并同名供电网络，并区分图中分别接线的电源域。
5. MOS 的 B 有实线时取实际 net，显式 B 悬空时接 S。使用 `--netlist-profile abstract` 时，三端管的隐藏 B 按图中的供电域推断，PMOS 优先 VDD，NMOS 优先 VSS。体偏置由工程另行规定时，可用 `--pmos-bulk-net` 或 `--nmos-bulk-net` 指定。命令行默认使用 `sky130` 引脚约定。

推荐部署使用仓库自带的权重和同名 JSON 配置，检测尺寸为 640，常规置信度阈值为 0.70。符号密集、文字直接贴线或封闭外框都可能影响连接判断。可以结合两张检查图和 `connectivity.json` 的诊断定位。权重 SHA-256 为 `48e7688a96ddb0165b06882b5c200d88400bcb77269e57929f13974ae4f3e4f5`。[权重](models/analog_canvas14.pt) · [推理配置](models/analog_canvas14.inference.json)

## 网表比对与验证

`schematic2netlist.compare_spice` 读回两份 SPICE，建立器件、具名引脚、net 三类节点组成的图，通过 BLISS 查找保留器件类型和每条连接的一一对应，再逐边复核。器件与网络可以重命名，理想电阻、电容、电感的两端可以互换，MOS 四端和运放正负端分别核对。退出码 `0` 表示一致，`1` 表示拓扑不同，`2` 表示输入或参数错误。

使用 Analog Canvas 的官方 Abstract 网表作对照，从 759 张实线 PNG 分别推理，逐张核对完整电路连接。主集 600 张包含 450 张隐藏 MOS 体端的图。三个下载包各含原图、对照网表和冻结名单。[复测报告](reports/solid-power-stem-20261208/report.md) · [104 张错例的离线 HTML 索引，下载后用浏览器打开](reports/solid-power-stem-20261208/errors/index.html)

| 实线 PNG 测试集 | 整图连接一致 | 数据 |
| --- | ---: | --- |
| 主集 | **517 / 600（86.17%）** | [主集压缩包](datasets/analog_canvas_wired_abstract_solid600.zip) |
| 独立集 | 132 / 153（86.27%） | [独立集压缩包](datasets/analog_canvas_wired_abstract_solid_holdout.zip) |
| 显式 B 专项 | 6 / 6 | [显式 B 压缩包](datasets/analog_canvas_wired_abstract_solid_bodies.zip) |

单元测试使用 `resvg-py` 渲染电源符号测试图。

```powershell
./.venv/Scripts/python -m pip install resvg-py==0.5.0
./.venv/Scripts/python -m unittest discover -s tests -v
```

2026 年 12 月 7 日发布版另有一组历史评测，对照来自图上的物理引脚连接，逐图判断允许器件及 net 改名。[当时的发布版本](https://github.com/zhaosh56-star/Schematic2Netlist/tree/v2026.12.7)

| 数据集 | 整图网表一致 |
| --- | ---: |
| Analog Canvas 新家族盲测 | 619 / 623（99.36%） |
| 原生回归 | 313 / 313 |
| 其中的密集图 | 53 / 53 |

原生回归已用于开发。历史盲测样例 `adjay964et` 是 boboIC 的 *Low-Voltage Cascoded SCM Current Reference*。`MP1` 的 S 从上方引出，B 从左侧接至独立偏置。这里保留了当时的识别输出与对照。[图库原图](https://analog-canvas.tokenzhang.com/api/gallery/adjay964et/preview.svg?v=9f2c5cc2ddfd3c49c351ad0c31c1b8d81ccc5f291004f936e7fea454aeef3a6d) · [按网络着色的导线](examples/bulk_wired.wires.png) · [生成网表](examples/bulk_wired.generated.cir) · [对照网表](examples/bulk_wired.reference.cir) · [逐图结果](reports/netlist-20261206/netlist-pages.csv)

## 检测器训练配置

使用自己的标注数据时，可把类别模板放到数据集根目录，在 YAML 的 `path` 字段填写该目录的绝对路径，按 `images/train`、`images/val` 和对应的 `labels` 目录存放 YOLO 数据。下例从 YOLO11n 初始权重开始，训练尺寸、优化器和增强参数取自已发布模型的原训练记录。也可将 `model` 指向随仓库提供的 14 类权重进行微调。[类别模板](training/data.yaml) · [训练参数](training/yolo11n.yaml)

```powershell
./.venv/Scripts/yolo cfg=training/yolo11n.yaml model=yolo11n.pt data=datasets/my_canvas/data.yaml device=0
```
