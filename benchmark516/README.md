# 516 张模拟原理图的 PNG 到网表对测

同一张 PNG 分别交给 YOLO 加导线追踪流程和直接读图的视觉大模型，再把两份输出分别与该图的官方 Abstract SPICE 网表比较。整张图的所有器件和引脚连接都匹配才记 1 分。已发布的 YOLO 流程在这 516 张图上为 **500/516（96.90%）**。

## 数据与基线

| 文件 | 内容 |
| --- | --- |
| [516 张测试集](../datasets/analog_canvas_wired_abstract_yolo14_devices.zip) | `png/<id>.png` 与同版本官方 `abstract/<id>.cir` 一一对应。`inputs.csv` 列出推理用图及 SHA-256，`manifest.csv` 和 `evidence/` 保存来源与核验材料。 |
| [YOLO 生成的 516 份网表](yolo-netlists.zip) | 每图一份 `<id>.cir`，来自同一发布权重、Abstract 网表配置和实线追踪。评分时直接读回这些文件。 |
| [固定识图提示词](prompt.txt) | 只向服务发送统一指令和一张 PNG。模型与引脚顺序由[结构网表规范](structural.py)填入提示词。 |

所有图都只有已覆盖的电气器件种类，59 张使用另一种地符号 `named-ground`。408 张含隐藏体端的三端 MOS，基线通过 393 张，其余 108 张的所有器件引脚均显式画出，基线通过 107 张。数据包 SHA-256 为 `3eb61623eae39f8d126cc373ae8da413092eff22b4885c7b5a8f65dc4d6f43b6`。

## 在 Linux 服务器运行

在仓库根目录使用 Python 3.12。直接识图客户端使用 Python 标准库，评分依赖可装到单独的虚拟环境。命令直接读取数据 ZIP。

```bash
git clone https://github.com/zhaosh56-star/Schematic2Netlist.git
cd Schematic2Netlist
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r benchmark516/requirements.txt
python -m benchmark516.score
```

最后一条命令应输出 `yolo: 500/516 (96.90%)`。将以下两个环境变量替换为实际服务地址和已部署的视觉模型 ID。服务须支持通过 Chat Completions 的 `image_url` 接收 base64 PNG。需要鉴权时，通过环境变量 `DS_API_KEY` 传入 Bearer 密钥。[vLLM 多模态输入文档](https://docs.vllm.ai/en/stable/features/multimodal_inputs/)

```bash
export DS_BASE_URL='http://127.0.0.1:8000/v1'
export DS_MODEL='your-served-vision-model'
python -m benchmark516.run_vlm --limit 1 --out results/ds516
python -m benchmark516.run_vlm --workers 2 --out results/ds516
python -m benchmark516.score --predictions results/ds516 --output results/comparison516
```

第一张成功后，第二条推理命令接着处理余下图片。终端逐图输出进度。`results/ds516/<id>.cir` 是实际网表，`records/<id>.json` 记录最终回答、结束原因或接口错误。`run.json` 固定服务、模型、提示词哈希和采样配置。重跑同一目录会复用已完成的回答并重试请求失败的图片。更换模型、提示词或输出 token 上限时，请为该次实验指定新的 `--out`。

默认温度为 0，输出上限为 2048 tokens，超时为 180 秒。可通过 `--max-tokens`、`--timeout` 和 `--workers` 适配服务端配置。也可以直接处理自己的单张 PNG。

```bash
python -m benchmark516.run_vlm --image my-circuit.png --out results/ds-single
```

## 网表格式与判定

两条识别路径都输出 `.subckt extracted` 结构 SPICE。每行是一项 `X实例名 节点… 器件模型`。例如，下例中 PMOS 的 S 和 B 共用 VDD，电阻接在 OUT 和 VSS 之间。

```spice
.subckt extracted VDD VSS IN OUT
XM1 OUT IN VDD VDD PMOS4
XR1 OUT VSS RESISTOR
.ends extracted
```

比对器从两个文件解析器件、引脚角色和网络，构建「器件—引脚—网络」图，用 BLISS 检查带类型图的同构并核验每条边。实例名、网络名、器件行顺序可以改变，理想电阻、电容和电感允许两端对调。MOS 的 D/G/S/B、BJT 的 C/B/E 以及电源和二极管的极性均按角色比较，隐藏 bulk 也纳入整图评分。阻容数值、晶体管尺寸和顶层端口名不参与连接评分。官方 Abstract 中的单晶体管 PDK 封装按其实际引脚映射解析。

单独核对两份网表时，下面的示例使用第一张图。退出码 0 表示一致，1 表示不同，2 表示读取或解析失败。[单对网表比对脚本](../schematic2netlist/compare_spice.py)

```bash
unzip -qo datasets/analog_canvas_wired_abstract_yolo14_devices.zip -d results/data516
python -m schematic2netlist.compare_spice results/ds516/bmj86csj5d.cir results/data516/abstract/bmj86csj5d.cir
```

批量评分写入 `results/comparison516/summary.json` 和 `cases.csv`。汇总表给出两种算法各自的正确率、按隐藏 bulk 分组的结果，以及两者都对、仅 YOLO 对、仅大模型对、两者都错的张数。每张图只计一次，缺失、接口失败、被截断或格式无效的回答均计入 516 张分母。逐图表区分器件清单、引脚数量或角色、网络连接、格式和接口问题。[批量评分脚本](score.py) · [大模型调用脚本](run_vlm.py)

## 在服务器重跑 YOLO

压缩包中的 YOLO 输出可直接用于对比。要复测服务器上的推理环境，先按[项目安装说明](../README.md)安装 YOLO 运行依赖，再用下列代码对已解压的 PNG 运行同一入口，指定新的基线目录评分。

```bash
python - <<'PY'
from pathlib import Path
from benchmark516.data import Files
from schematic2netlist.circuit import extract

data = Path("results/data516")
with Files(data) as dataset:
    for r in dataset.roster():
        dataset.checked(r["png"], r["png_sha256"])
        extract(data / r["png"], Path("results/yolo516") / r["id"],
                weights=Path("models/analog_canvas14.pt"), netlist_profile="abstract",
                dashed_wires=False)
PY
python -m benchmark516.score --baseline results/yolo516 --predictions results/ds516 --output results/comparison516-local
```
