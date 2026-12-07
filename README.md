# Schematic2Netlist

从一张 Analog Canvas 风格的 PNG 原理图提取器件和引脚之间的物理连接，输出结构 SPICE 网表。仓库包含 14 类 YOLO11n 权重、推理配置、旋转与镜像引脚模板，以及用来核对两份网表的图同构工具。

| 输入 PNG | 提取的导线，同色表示同一个 net |
| --- | --- |
| ![带独立 bulk 接线的电流基准电路](examples/bulk_wired.png) | ![按网络着色的导线](examples/bulk_wired.wires.png) |

图中 `MP1` 的源极从上方引出，bulk 从左侧接至 `V_B6IN`。生成网表中的 `XM5 N7 N6 N2 N4 PMOS4` 保留了这两条独立的网，S 接 `N2`，B 接 `N4`。对照网表由 Analog Canvas 的原始引脚连接标注独立生成。原图为 boboIC 的 *Low-Voltage Cascoded SCM Current Reference*。[图库原图](https://analog-canvas.tokenzhang.com/api/gallery/adjay964et/preview.svg?v=9f2c5cc2ddfd3c49c351ad0c31c1b8d81ccc5f291004f936e7fea454aeef3a6d) · [生成网表](examples/bulk_wired.generated.cir) · [对照网表](examples/bulk_wired.reference.cir)

## 安装与运行

以下 PowerShell 命令使用 Python 3.12。在 Linux 或 macOS 上，将 `.venv/Scripts/python` 替换为 `.venv/bin/python`。导线细化使用 OpenCV contrib 的 `ximgproc.thinning`，因此先安装包含 contrib 的运行依赖，再单独安装 Ultralytics，使 `cv2` 始终由同一个 wheel 提供。

```powershell
git clone https://github.com/zhaosh56-star/Schematic2Netlist.git
cd Schematic2Netlist
python -m venv .venv
./.venv/Scripts/python -m pip install -r requirements.txt
./.venv/Scripts/python -m pip install --no-deps ultralytics==8.3.228
./.venv/Scripts/python -m schematic2netlist examples/bulk_wired.png -o results/demo
./.venv/Scripts/python -m schematic2netlist.compare_spice results/demo/circuit.cir examples/bulk_wired.reference.cir
```

此例应输出 `equivalent: true`，两边各有 14 个电气器件。换成自己的 PNG 时，只需替换推理命令的图片路径。CPU 可以完成推理。使用 NVIDIA GPU 时，在安装运行依赖前先装好与驱动兼容的 PyTorch 2.5.1 和 torchvision 0.20.1 CUDA 构建。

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
4. 根据每个引脚的位置和引出方向附着到线段，按物理连通性分配 net。分处断开导线的同名端口、地和电源符号各自保留独立网络。MOS 的 B 有实际导线时取实际 net，悬空或未画出时接 S。

推荐部署使用仓库自带的权重和同名 JSON 配置，检测尺寸为 640，常规置信度阈值为 0.70。符号密集、文字直接贴线或封闭外框都可能影响连接判断。可以结合两张检查图和 `connectivity.json` 的诊断定位。权重 SHA-256 为 `48e7688a96ddb0165b06882b5c200d88400bcb77269e57929f13974ae4f3e4f5`。[权重](models/analog_canvas14.pt) · [推理配置](models/analog_canvas14.inference.json)

## 网表比对与验证

`schematic2netlist.compare_spice` 读回两份 SPICE，建立器件、具名引脚、net 三类节点组成的图，通过 BLISS 查找保留器件类型和每条连接的一一对应，再逐边复核。器件与网络可以重命名，理想电阻、电容、电感的两端可以互换，MOS 四端和运放正负端分别核对。退出码 `0` 表示一致，`1` 表示拓扑不同，`2` 表示输入或参数错误。

```powershell
./.venv/Scripts/python -m unittest discover -s tests -v
```

2026 年 12 月 7 日推荐版的推理源码对应本地标签 `canvas14-netlist-recommended-20261207`，提交 `3ccb44ce5e83`。下表来自该版本的冻结评测，逐图判断允许器件及 net 改名。

| 数据集 | 整图网表一致 |
| --- | ---: |
| Analog Canvas 新家族盲测 | 619 / 623（99.36%） |
| 原生回归 | 313 / 313 |
| 其中的密集图 | 53 / 53 |

原生回归已用于开发。盲测样例 `adjay964et` 就是上方展示的电流基准电路。[按规模汇总](reports/netlist-20261206/accuracy.csv) · [逐图结果](reports/netlist-20261206/netlist-pages.csv)

## 检测器训练配置

使用自己的标注数据时，可把类别模板放到数据集根目录，在 YAML 的 `path` 字段填写该目录的绝对路径，按 `images/train`、`images/val` 和对应的 `labels` 目录存放 YOLO 数据。下例从 YOLO11n 初始权重开始，训练尺寸、优化器和增强参数取自已发布模型的原训练记录。也可将 `model` 指向随仓库提供的 14 类权重进行微调。[类别模板](training/data.yaml) · [训练参数](training/yolo11n.yaml)

```powershell
./.venv/Scripts/yolo cfg=training/yolo11n.yaml model=yolo11n.pt data=datasets/my_canvas/data.yaml device=0
```
