using System;
using System.Drawing;
using System.Globalization;
using System.IO;
using System.Reflection;
using System.Windows.Forms;

[assembly: AssemblyTitle("模型四 · 南平流量现场演示")]
[assembly: AssemblyDescription("机器学习导论第5组离线课堂演示")]
[assembly: AssemblyProduct("闽江流域次日日均流量预报")]
[assembly: AssemblyVersion("1.0.0.0")]

internal sealed class ModelResult
{
    public readonly double GlobalFlow;
    public readonly double LocalCorrection;
    public readonly double Flow;

    private ModelResult(double global, double local, double flow)
    {
        GlobalFlow = global;
        LocalCorrection = local;
        Flow = flow;
    }

    public static ModelResult Predict()
    {
        // The global fit and the 450-neighbor local fit were prepared before class.
        // Only this function's two dot products and the physical conversion produce the prediction.
        double global = DemoCase.GlobalIntercept + Dot(DemoCase.GlobalWeights, DemoCase.GlobalQuery);
        double local = DemoCase.LocalOffset + Dot(DemoCase.LocalWeights, DemoCase.LocalQuery);
        return new ModelResult(DemoCase.PriorFlow + DemoCase.FlowScale * global,
            DemoCase.FlowScale * local,
            Math.Max(0, DemoCase.PriorFlow + DemoCase.FlowScale * (global + local)));
    }

    private static double Dot(double[] weights, double[] query)
    {
        if (weights.Length != query.Length)
            throw new InvalidOperationException("The prepared input and its parameters have different lengths.");
        double value = 0;
        for (int i = 0; i < weights.Length; i++)
            value += weights[i] * query[i];
        return value;
    }
}

internal sealed class DemoForm : Form
{
    private static readonly Color Ink = Color.FromArgb(22, 53, 59);
    private static readonly Color Muted = Color.FromArgb(64, 92, 96);
    private static readonly Color Teal = Color.FromArgb(0, 100, 103);
    private static readonly Color Canvas = Color.FromArgb(237, 244, 244);
    private static readonly Color White = Color.White;
    private static readonly Color Light = Color.FromArgb(194, 231, 225);
    private readonly Label forecastNumber;
    private readonly Label observedNumber;
    private readonly Label resultDetails;
    private readonly Label observedDetails;
    private readonly Button predictButton;
    private readonly Button revealButton;
    private readonly Button resetButton;
    private ModelResult result;
    private bool fullScreen;
    private Rectangle restoreBounds;
    private FormWindowState restoreState;

    public DemoForm()
    {
        Text = "闽江流域次日流量预报 · 现场演示";
        ClientSize = new Size(920, 580);
        MinimumSize = new Size(752, 560);
        StartPosition = FormStartPosition.CenterScreen;
        AutoScaleMode = AutoScaleMode.Dpi;
        BackColor = Canvas;
        ForeColor = Ink;
        Font = new Font("Microsoft YaHei UI", 11.5f);
        KeyPreview = true;

        var layout = new TableLayoutPanel {
            Dock = DockStyle.Fill, ColumnCount = 1, RowCount = 4, Margin = Padding.Empty
        };
        layout.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100));
        layout.RowStyles.Add(new RowStyle(SizeType.Absolute, 115));
        layout.RowStyles.Add(new RowStyle(SizeType.Absolute, 75));
        layout.RowStyles.Add(new RowStyle(SizeType.Percent, 100));
        layout.RowStyles.Add(new RowStyle(SizeType.Absolute, 91));
        Controls.Add(layout);

        var header = new Panel { Dock = DockStyle.Fill, BackColor = Ink, Margin = Padding.Empty };
        header.Controls.Add(LabelAt("南平次日日均流量预报", 30, 20, 650, 46, 26, White, true));
        header.Controls.Add(LabelAt("模型四 · 相似历史日局部回归", 32, 71, 690, 28, 12, Light, false));
        layout.Controls.Add(header, 0, 0);

        var dates = new Panel { Dock = DockStyle.Fill, Margin = Padding.Empty };
        dates.Controls.Add(LabelAt("目标日   " + DemoCase.TargetDate + "       输入截至   " + DemoCase.CutoffDate,
            32, 12, 674, 30, 14, Ink, true));
        dates.Controls.Add(LabelAt("预测使用起报日已完成的观测。标签在第二步单独揭晓。",
            32, 44, 674, 23, 10.5f, Muted, false));
        layout.Controls.Add(dates, 0, 1);

        var cards = new TableLayoutPanel {
            Dock = DockStyle.Fill, ColumnCount = 2, RowCount = 1, Margin = Padding.Empty, Padding = new Padding(30, 0, 30, 0)
        };
        cards.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 50));
        cards.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 50));
        cards.RowStyles.Add(new RowStyle(SizeType.Percent, 100));
        layout.Controls.Add(cards, 0, 2);

        var forecastCard = new Panel { Dock = DockStyle.Fill, BackColor = White, Margin = new Padding(0, 0, 8, 0) };
        forecastCard.Controls.Add(LabelAt("模型预报", 19, 17, 290, 28, 14, Ink, true));
        forecastNumber = LabelAt("", 16, 51, 306, 74, 39, Teal, true);
        forecastCard.Controls.Add(forecastNumber);
        forecastCard.Controls.Add(LabelAt("m³/s", 20, 128, 270, 24, 11, Muted, false));
        resultDetails = LabelAt("", 20, 161, 280, 62, 10.5f, Muted, false);
        forecastCard.Controls.Add(resultDetails);
        cards.Controls.Add(forecastCard, 0, 0);

        var observedCard = new Panel { Dock = DockStyle.Fill, BackColor = White, Margin = new Padding(8, 0, 0, 0) };
        observedCard.Controls.Add(LabelAt("历史标签（GloFAS 模拟值）", 19, 17, 300, 28, 14, Ink, true));
        observedNumber = LabelAt("", 16, 51, 306, 74, 39, Ink, true);
        observedCard.Controls.Add(observedNumber);
        observedCard.Controls.Add(LabelAt("m³/s", 20, 128, 270, 24, 11, Muted, false));
        observedDetails = LabelAt("", 20, 161, 290, 62, 10.5f, Muted, false);
        observedCard.Controls.Add(observedDetails);
        cards.Controls.Add(observedCard, 1, 0);

        var footer = new Panel { Dock = DockStyle.Fill, Margin = Padding.Empty };
        predictButton = MakeButton("1  生成预报", 30, 164);
        predictButton.TabIndex = 0;
        predictButton.BackColor = Teal;
        predictButton.ForeColor = White;
        predictButton.Click += delegate { ShowForecast(); };
        footer.Controls.Add(predictButton);
        revealButton = MakeButton("2  揭晓标签", 206, 164);
        revealButton.TabIndex = 1;
        revealButton.Click += delegate { Reveal(); };
        footer.Controls.Add(revealButton);
        resetButton = MakeButton("重置", 382, 87);
        resetButton.TabIndex = 2;
        resetButton.Click += delegate { ResetDemo(); };
        footer.Controls.Add(resetButton);
        footer.Controls.Add(LabelAt("F11 全屏  ·  Esc 退出全屏", 31, 59, 490, 23, 10, Muted, false));
        layout.Controls.Add(footer, 0, 3);

        KeyDown += HandleKeyboard;
        ResetDemo();
    }

    private static Label LabelAt(string text, int x, int y, int width, int height,
        float size, Color color, bool bold)
    {
        return new Label {
            Text = text, Location = new Point(x, y), Size = new Size(width, height),
            Font = new Font("Microsoft YaHei UI", size, bold ? FontStyle.Bold : FontStyle.Regular),
            ForeColor = color, BackColor = Color.Transparent, TextAlign = ContentAlignment.MiddleLeft
        };
    }

    private static Button MakeButton(string text, int x, int width)
    {
        return new Button {
            Text = text, Location = new Point(x, 12), Size = new Size(width, 42),
            BackColor = White, ForeColor = Ink, UseVisualStyleBackColor = false
        };
    }

    private static string Number(double value)
    {
        return value.ToString("F2", CultureInfo.InvariantCulture);
    }

    private void ShowForecast()
    {
        result = ModelResult.Predict();
        forecastNumber.Text = Number(result.Flow);
        resultDetails.Text = "全局估计  " + result.GlobalFlow.ToString("F3", CultureInfo.InvariantCulture) +
            " m³/s\n相似日修正  " + result.LocalCorrection.ToString("+0.000;-0.000;0.000", CultureInfo.InvariantCulture) + " m³/s";
        observedNumber.Text = "—";
        observedDetails.Text = "点击「揭晓标签」显示同一天的标签";
        revealButton.Enabled = true;
        AcceptButton = null;
    }

    private void Reveal()
    {
        if (result == null)
            return;
        observedNumber.Text = Number(DemoCase.HistoricalLabel);
        observedDetails.Text = "绝对误差  " + Number(Math.Abs(DemoCase.HistoricalLabel - result.Flow)) + " m³/s";
        revealButton.Enabled = false;
        resetButton.Focus();
    }

    private void ResetDemo()
    {
        result = null;
        forecastNumber.Text = "—";
        observedNumber.Text = "—";
        resultDetails.Text = "使用课堂前拟合的参数\n局部修正来自 " + DemoCase.Neighbors + " 个相似历史日";
        observedDetails.Text = "等待生成预报";
        revealButton.Enabled = false;
        AcceptButton = predictButton;
        predictButton.Focus();
    }

    private void HandleKeyboard(object sender, KeyEventArgs e)
    {
        if (e.KeyCode == Keys.F11 || (fullScreen && e.KeyCode == Keys.Escape))
        {
            if (fullScreen)
            {
                FormBorderStyle = FormBorderStyle.Sizable;
                WindowState = FormWindowState.Normal;
                Bounds = restoreBounds;
                WindowState = restoreState;
            }
            else
            {
                restoreState = WindowState;
                restoreBounds = WindowState == FormWindowState.Normal ? Bounds : RestoreBounds;
                FormBorderStyle = FormBorderStyle.None;
                WindowState = FormWindowState.Maximized;
            }
            fullScreen = !fullScreen;
            e.SuppressKeyPress = true;
        }
    }

    public void CheckFile(string folder)
    {
        var expected = ModelResult.Predict();
        Require(Math.Abs(expected.Flow - 124.603839436274) < 1e-10, "Python forecast agreement");
        Require(!revealButton.Enabled && observedNumber.Text == "—", "hidden before prediction");
        predictButton.PerformClick();
        Require(revealButton.Enabled && forecastNumber.Text == "124.60" && observedNumber.Text == "—",
            "forecast with historical value hidden");
        SavePreview(Path.Combine(folder, "01-forecast.png"));
        revealButton.PerformClick();
        Require(observedNumber.Text == "127.23" && observedDetails.Text.Contains("2.63"),
            "revealed historical value and absolute error");
        SavePreview(Path.Combine(folder, "02-reveal.png"));
        resetButton.PerformClick();
        Require(!revealButton.Enabled && observedNumber.Text == "—" && forecastNumber.Text == "—", "reset");
        HandleKeyboard(this, new KeyEventArgs(Keys.F11));
        Require(fullScreen && FormBorderStyle == FormBorderStyle.None, "fullscreen");
        HandleKeyboard(this, new KeyEventArgs(Keys.Escape));
        Require(!fullScreen && FormBorderStyle == FormBorderStyle.Sizable, "exit fullscreen");
        File.WriteAllText(Path.Combine(folder, "demo-check.txt"),
            String.Format(CultureInfo.InvariantCulture,
                "Forecast={0:F12}\nLabel={1:F2}\nError={2:F2}\nPrediction, reveal, reset, fullscreen: OK\n",
                expected.Flow, DemoCase.HistoricalLabel, Math.Abs(expected.Flow - DemoCase.HistoricalLabel)));
    }

    private void SavePreview(string path)
    {
        using (var picture = new Bitmap(Width, Height))
        {
            DrawToBitmap(picture, new Rectangle(0, 0, Width, Height));
            picture.Save(path, System.Drawing.Imaging.ImageFormat.Png);
        }
    }

    private static void Require(bool passed, string check)
    {
        if (!passed)
            throw new InvalidOperationException(check);
    }
}

internal static class Program
{
    [STAThread]
    private static int Main(string[] args)
    {
        Application.EnableVisualStyles();
        Application.SetCompatibleTextRenderingDefault(false);
        using (var window = new DemoForm())
        {
            if (args.Length != 2 || args[0] != "--self-test")
            {
                Application.Run(window);
                return 0;
            }
            string folder = Path.GetFullPath(args[1]);
            Directory.CreateDirectory(folder);
            try
            {
                window.ShowInTaskbar = false;
                window.Opacity = 0;
                window.Show();
                window.CheckFile(folder);
                return 0;
            }
            catch (Exception error)
            {
                File.WriteAllText(Path.Combine(folder, "demo-check.txt"), error.ToString());
                return 1;
            }
        }
    }
}
