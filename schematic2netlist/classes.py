"""Stable class IDs for the Analog Canvas detector."""

CLASS_LABELS = {
    "nmos": "NMOS 场效应管",
    "pmos": "PMOS 场效应管",
    "npn": "NPN 三极管",
    "pnp": "PNP 三极管",
    "resistor": "电阻",
    "capacitor": "电容",
    "inductor": "标准电感",
    "inductor-compact": "紧凑型电感",
    "voltage-source": "电压源",
    "current-source": "电流源",
    "diode": "二极管",
    "opamp": "运算放大器",
    "port": "空心信号端口",
    "port-filled": "实心信号端口",
    "ground": "地",
    "vdd-port": "VDD 电源端口",
    "crossover": "跨线（此处不相连）",
    "junction_dot": "实心连接点",
}

YOLO_CLASSES = tuple(CLASS_LABELS)
ROUTING_CLASSES = frozenset(("crossover", "junction_dot"))
