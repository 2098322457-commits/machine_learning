# 四个独立模型

目标是用截至 T−1 的观测预报南平断面 T 日 GloFAS 模拟日均流量。四个目录各放独立实现，评分和数据下载入口位于代码根目录。

| 目录 | 实现 |
|---|---|
| [模型1](模型1/model.py) | CycleNet/Linear |
| [模型2](模型2/model.py) | 自拟支流涨落分歧惩罚岭回归 |
| [模型3](模型3/model.py) | NumPy 手写全连接网络 |
| [模型4](模型4/model.py) | 相似历史日局部回归 |

## 在本目录初始化

使用 Python 3.12。从本文件所在目录运行下列 PowerShell 命令。第二行所指路径在其他系统上可写成 `./.venv/bin/python`。

```powershell
py -3.12 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements.txt
& $py -X utf8 数据.py
```

数据脚本按 Git 散列校验[小组快照](https://github.com/2098322457-commits/machine_learning/tree/498ef586aee5baf18befe75013f7f6ec0815c72f/data)中的 6 张所需 CSV。已有副本可先放进 `data/` 或指定 `数据.py --data 路径`，然后用 `运行.py --data 路径 compare` 指向同一目录。

## 复算成绩与现场演示

```powershell
& $py -X utf8 运行.py compare
& $py -X utf8 运行.py compare --model 4 --output 模型四复算.csv
& $py -X utf8 运行.py predict --model 4 --date 2022-01-01
& $py -X utf8 运行.py predict --model 4 --date 2022-01-01 --reveal
& $py -X utf8 -m unittest discover -s tests
& $py -X utf8 补充实验.py
```

评分分别覆盖 2021 年 365 天、2022–2023 年 730 天，读[南平指标](指标/南平.csv)。指定 `--model 1` 至 `--model 4` 可分别调用对应模型。最后两条预测命令先报 124.60 m³/s，再揭晓 127.23 m³/s。首次运行补充实验会下载美国 USGS 特伦顿站资料，在当地重训模型一和模型三。[跨流域指标](指标/特拉华河.csv)

## AI 工具及使用范围

OpenAI Codex 辅助模型设计与实现、编写测试和注释、运行历史回测，并起草报告、阅读指南和汇报材料。
