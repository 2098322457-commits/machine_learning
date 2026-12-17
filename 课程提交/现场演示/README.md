# 模型四现场演示

把[模型4-现场演示.exe](模型4-现场演示.exe)下载到 Windows 电脑上双击打开。现场运行使用 Windows 的 .NET Framework 4.x，无需安装 Python 或下载数据。

1. 到汇报演示页时切换到程序，按 **F11** 全屏。界面显示目标日 **2022-01-01** 和输入截止日 **2021-12-31**。
2. 点击 **生成预报**。程序用课前拟合的全局岭回归与 450 个相似历史日的局部回归参数计算流量。现场显示全局估计 **119.255 m³/s**、局部修正 **+5.349 m³/s** 和最终点预测 **124.60 m³/s**。
3. 点击 **揭晓标签**。程序显示 GloFAS 模拟标签 **127.23 m³/s**，绝对误差 **2.63 m³/s**。按 **Esc** 退出全屏，点击 **重置**可再次演示。

这次增加了两步揭晓界面、预测构成、全屏与重置。程序内嵌一个已准备好的目标日特征行和拟合后的系数，点击时执行两次回归并恢复单位。历史标签单独用于揭晓和计算误差。EXE 只演示所选日期。其他历史日期可用[模型运行入口](../../5组-code/readme.md)。

## 复建

先按[代码说明](../../5组-code/readme.md)准备 Python 3.12、依赖和输入数据。在仓库根目录执行以下 PowerShell 命令。导出脚本会先核对演示计算与 Python 模型预测是否一致。

```powershell
$python = (Resolve-Path '.\5组-code\.venv\Scripts\python.exe').Path
$data = (Resolve-Path '.\5组-code\data').Path
$source = (Resolve-Path '.\课程提交\现场演示\源码').Path
$compiler = Join-Path $env:WINDIR 'Microsoft.NET\Framework\v4.0.30319\csc.exe'
Push-Location -LiteralPath $source
try {
    & $python -X utf8 export_case.py --data $data
    if ($LASTEXITCODE -ne 0) { throw '模型参数导出失败' }
    & $compiler /nologo /codepage:65001 /target:winexe /platform:anycpu /optimize+ /reference:System.Windows.Forms.dll /reference:System.Drawing.dll /out:模型4-现场演示.exe Demo.cs DemoCase.cs
    if ($LASTEXITCODE -ne 0) { throw '演示程序编译失败' }
} finally {
    Pop-Location
}
```

新编译的 EXE 位于 `源码` 目录。运行 `模型4-现场演示.exe --self-test 验证结果` 可检查预报、揭晓、重置及全屏，并生成两张截图和文本结果。
