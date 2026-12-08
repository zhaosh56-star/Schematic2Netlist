# dmwa7gqwqr 的 VDD 连接

图上方的实线把四个 PMOS 的源极 S 接在同一条 VDD 母线上。以最左边标为 **M5** 的管子为例，官方 Abstract 和识别输出都按 **D、G、S、B** 排列。旧版给 S 分配了 `N2`，同时把隐藏 B 接到了 `VDD`，把本应相连的两个脚拆开了。[输入 PNG](dmwa7gqwqr/input.png) · [官方 Abstract](dmwa7gqwqr/official.cir)

| 网表 | 器件 | D | G | S | B |
|---|---|---|---|---|---|
| 官方 | M5 | net0 | net0 | VDD | VDD |
| 修正前 | XM1 | N1 | N1 | N2 | VDD |
| 修正后 | XM1 | N1 | N1 | VDD | VDD |

旧版已追到四个 S 之间的横线。YOLO 框住了 VDD 的短横杠，方向匹配却把电源引脚放在横杠上方的空白处，约在 `(255, 43)`。符号读到了 `VDD`，下面的母线得不到这个名字，于是导出成另一个网。新版沿横杠两侧检查电源竖笔画，在下方找到连续墨迹，把引脚放在母线的交点约 `(256, 104)`。这项规则随符号一起旋转。引脚朝向有明确标注、或者横杠两侧都有笔画时，沿用原有的方向判定。[修正前叠加图](dmwa7gqwqr/before.png) · [修正后叠加图](dmwa7gqwqr/after.png)

重新从原 PNG 提取后，四个 PMOS 的 S、B 均为 `VDD`，整张图的器件与引脚连接通过官方 Abstract 的图同构核对。新版网表中的 `N2` 对应官方内部信号 `net2`。只比较电气器件可见引脚时，旧版也能通过这张图，因为四个 S 已经同网，VDD 符号和隐藏 B 不参与这项局部评分。[修正前网表](dmwa7gqwqr/before.cir) · [修正后网表](dmwa7gqwqr/after.cir)

## 同一批实线 PNG 复测

沿用同一组 PNG、官方 Abstract、YOLO 权重和评分器。推理使用 PNG 和 Abstract 导出配置，关闭虚线修复。完整连接评分检查每张图的所有器件及其引脚所在网络，允许器件编号和网名改变。[前后逐组计数](comparison.json) · [主集逐图记录](solid600/cases.csv)

| 分组 | 张数 | 修正前整图一致 | 修正后整图一致 | 修正后可见引脚分组一致 |
|---|---:|---:|---:|---:|
| 实线主集 | 600 | 514 | **517（86.17%）** | 525 |
| ↳ MOS 均为三端、隐藏 B | 450 | 400 | 403 | 411 |
| ↳ 引脚全部可见 | 150 | 114 | 114 | 114 |
| 独立集 | 153 | 132 | 132（86.27%） | 134 |
| 显式 B 专项 | 6 | 6 | 6 | 6 |

`dmwa7gqwqr`、`btyjykr43f`、`ycg43babwa` 三张由连接错误转为整图一致。三组 759 张里，原先通过的样本全部继续通过。当前剩余 104 张错图，主集 83 张，独立集 21 张。[三张变化明细](changed-cases.csv) · [最新错例索引](errors/index.html) · [600 张网表](solid600/generated-netlists.zip)

在仓库根目录运行以下命令可从这张 PNG 生成网表和识别叠加图。

```powershell
$example = 'reports/solid-power-stem-20261208/dmwa7gqwqr'
.\.venv\Scripts\python.exe -m schematic2netlist "$example/input.png" --netlist-profile abstract --no-dashed-wires -o results\solid-power-example
.\.venv\Scripts\python.exe -m schematic2netlist.compare_spice results\solid-power-example\circuit.cir "$example/official.cir"
```
