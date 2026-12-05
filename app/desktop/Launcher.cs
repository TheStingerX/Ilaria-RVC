using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Runtime.InteropServices;
using System.Threading;
using System.Windows.Forms;

internal static class Launcher
{
    private const int RestartForUpdate = 42;
    private const int RestartUi = 43;

    private static string QuoteArg(string arg)
    {
        if (string.IsNullOrEmpty(arg))
            return "\"\"";
        if (arg.IndexOfAny(new[] { ' ', '\t', '"', '\n', '\v' }) < 0)
            return arg;
        return "\"" + arg.Replace("\"", "\\\"") + "\"";
    }

    private static void ResolveRuntime(string appDir, out string pythonw, out string python)
    {
        string rtx50Marker = Path.Combine(appDir, @"runtime-py310\.cuda-verified");
        string rtx50Pythonw = Path.Combine(appDir, @"runtime-py310\Scripts\pythonw.exe");
        string rtx50Python = Path.Combine(appDir, @"runtime-py310\Scripts\python.exe");
        if (File.Exists(rtx50Marker) && File.Exists(rtx50Python))
        {
            python = rtx50Python;
            pythonw = File.Exists(rtx50Pythonw) ? rtx50Pythonw : rtx50Python;
            return;
        }

        string bundledPython = Path.Combine(appDir, @"runtime\python.exe");
        string bundledPythonw = Path.Combine(appDir, @"runtime\pythonw.exe");
        python = bundledPython;
        pythonw = File.Exists(bundledPythonw) ? bundledPythonw : bundledPython;
    }

    private const string CloseEvent = @"Local\IlariaRVCDesktop.Close";
    private const string RestartEvent = @"Local\IlariaRVCDesktop.Restart";

    private static bool RequestSessionAction(string name)
    {
        try
        {
            using (var signal = EventWaitHandle.OpenExisting(name, System.Security.AccessControl.EventWaitHandleRights.Modify))
                return signal.Set();
        }
        catch (WaitHandleCannotBeOpenedException)
        {
            return false;
        }
    }

    private static void RoundSessionButton(Button button)
    {
        int diameter = Math.Min(button.Height, button.Width);
        if (diameter < 2)
            return;
        using (var outline = new System.Drawing.Drawing2D.GraphicsPath())
        {
            outline.AddArc(0, 0, diameter, diameter, 90, 180);
            outline.AddArc(button.Width - diameter, 0, diameter, diameter, 270, 180);
            outline.CloseFigure();
            Region previous = button.Region;
            button.Region = new Region(outline);
            if (previous != null)
                previous.Dispose();
        }
    }

    [DllImport("dwmapi.dll")]
    private static extern int DwmSetWindowAttribute(IntPtr window, int attribute, ref int value, int size);

    private static void ApplySessionTitleBar(Form dialog)
    {
        if (SystemInformation.HighContrast)
            return;
        const int CaptionColor = 35;
        const int CaptionTextColor = 36;
        int background = ColorTranslator.ToWin32(Color.FromArgb(56, 56, 56));
        int foreground = ColorTranslator.ToWin32(Color.FromArgb(245, 245, 245));
        if (DwmSetWindowAttribute(dialog.Handle, CaptionColor, ref background, sizeof(int)) == 0)
            DwmSetWindowAttribute(dialog.Handle, CaptionTextColor, ref foreground, sizeof(int));
    }

    private static void ShowSessionDialog()
    {
        using (var dialog = new Form())
        using (var fade = new System.Windows.Forms.Timer { Interval = 15 })
        using (var dismiss = new System.Windows.Forms.Timer { Interval = 1100 })
        {
            dialog.Text = "Ilaria RVC";
            dialog.Icon = Icon.ExtractAssociatedIcon(Application.ExecutablePath);
            dialog.StartPosition = FormStartPosition.CenterScreen;
            dialog.FormBorderStyle = FormBorderStyle.FixedDialog;
            dialog.MaximizeBox = false;
            dialog.MinimizeBox = false;
            dialog.AutoScaleMode = AutoScaleMode.Dpi;
            dialog.ClientSize = new Size(480, 176);
            dialog.Opacity = 0;
            dialog.BackColor = Color.FromArgb(25, 26, 40);
            dialog.ForeColor = Color.FromArgb(240, 236, 255);
            dialog.Font = new Font("Segoe UI", 10);

            var accent = new Panel { Dock = DockStyle.Top, Height = 3,
                BackColor = Color.FromArgb(182, 165, 255) };
            var heading = new Label { Text = "Ilaria RVC is already open", AutoSize = true,
                Location = new Point(20, 20), Font = new Font(dialog.Font, FontStyle.Bold) };
            var description = new Label {
                Text = "Close or restart the current session, or choose OK to keep using it.",
                Location = new Point(20, 56), Size = new Size(440, 48) };
            var close = new Button { Text = "Close current session", Location = new Point(20, 118), Size = new Size(157, 36) };
            var restart = new Button { Text = "Restart Ilaria RVC", Location = new Point(187, 118), Size = new Size(155, 36) };
            var ok = new Button { Text = "OK", Location = new Point(370, 118), Size = new Size(90, 36), DialogResult = DialogResult.OK };
            foreach (var button in new[] { close, restart, ok })
            {
                button.FlatStyle = FlatStyle.Flat;
                button.FlatAppearance.BorderSize = 0;
                button.SizeChanged += delegate { RoundSessionButton(button); };
                RoundSessionButton(button);
                button.BackColor = Color.FromArgb(42, 42, 64);
                button.FlatAppearance.MouseOverBackColor = Color.FromArgb(67, 59, 96);
                button.FlatAppearance.MouseDownBackColor = Color.FromArgb(55, 48, 82);
                button.Cursor = Cursors.Hand;
            }
            ok.BackColor = Color.FromArgb(182, 165, 255);
            ok.ForeColor = Color.FromArgb(26, 21, 43);
            ok.FlatAppearance.MouseOverBackColor = Color.FromArgb(205, 193, 255);
            ok.FlatAppearance.MouseDownBackColor = Color.FromArgb(161, 142, 241);
            var elapsed = new Stopwatch();
            dialog.HandleCreated += delegate { ApplySessionTitleBar(dialog); };
            dialog.Shown += delegate { elapsed.Start(); fade.Start(); };
            fade.Tick += delegate
            {
                double progress = Math.Min(1, elapsed.Elapsed.TotalMilliseconds / 180);
                dialog.Opacity = 1 - Math.Pow(1 - progress, 3);
                if (progress >= 1)
                    fade.Stop();
            };
            dismiss.Tick += delegate { dismiss.Stop(); dialog.Close(); };

            Action<string, Button, string> submit = (name, button, status) =>
            {
                if (!RequestSessionAction(name))
                {
                    description.Text = "The session is still starting or has already closed. Try again in a moment.";
                    description.ForeColor = Color.FromArgb(249, 203, 162);
                    return;
                }
                description.Text = status;
                description.ForeColor = Color.FromArgb(205, 193, 255);
                button.Text = "Request sent";
                close.Enabled = false;
                restart.Enabled = false;
                dismiss.Start();
            };
            close.Click += delegate { submit(CloseEvent, close, "Close request sent to the current session."); };
            restart.Click += delegate { submit(RestartEvent, restart, "Restart request sent to the current session."); };
            dialog.Controls.AddRange(new Control[] { heading, description, close, restart, ok, accent });
            dialog.AcceptButton = ok;
            dialog.CancelButton = ok;
            dialog.ActiveControl = ok;
            dialog.ShowDialog();
        }
    }

    [STAThread]
    private static int Main(string[] args)
    {
        bool first;
        using (var instance = new Mutex(true, @"Local\IlariaRVCDesktop", out first))
        {
            if (!first)
            {
                Application.EnableVisualStyles();
                ShowSessionDialog();
                return 0;
            }

            string root = AppDomain.CurrentDomain.BaseDirectory;
            string appDir = Path.Combine(root, "app");
            string script = Path.Combine(appDir, @"desktop\studio.py");

            string pythonw;
            string python;
            ResolveRuntime(appDir, out pythonw, out python);

            if (!File.Exists(pythonw) || !File.Exists(script))
            {
                MessageBox.Show(
                    "Ilaria RVC runtime or desktop interface is missing.\n"
                    + "Expected app\\runtime\\pythonw.exe and app\\desktop\\studio.py.",
                    "Ilaria RVC — Missing Environment",
                    MessageBoxButtons.OK,
                    MessageBoxIcon.Warning);
                return 1;
            }

            using (var closeRequest = new EventWaitHandle(false, EventResetMode.AutoReset, CloseEvent))
            using (var restartRequest = new EventWaitHandle(false, EventResetMode.AutoReset, RestartEvent))
            while (true)
            {
                ResolveRuntime(appDir, out pythonw, out python);

                var argList = new List<string> { QuoteArg(script) };
                foreach (string a in args)
                    argList.Add(QuoteArg(a));

                var start = new ProcessStartInfo(pythonw, string.Join(" ", argList));
                start.WorkingDirectory = appDir;
                start.UseShellExecute = false;
                start.CreateNoWindow = true;
                start.EnvironmentVariables["ILARIA_RVC_MANAGED_LAUNCHER"] = "1";
                start.EnvironmentVariables["ILARIA_RVC_LIFECYCLE_V2"] = "1";
                start.EnvironmentVariables["ILARIA_RVC_DESKTOP_LAUNCHER"] = "1";
                start.EnvironmentVariables["USE_LIBUV"] = "0";

                int exitCode;
                try
                {
                    using (var child = Process.Start(start))
                    {
                        child.WaitForExit();
                        exitCode = child.ExitCode;
                    }
                }
                catch (Exception error)
                {
                    MessageBox.Show(
                        "Unable to start the Python runtime for Ilaria RVC.\n" + error.Message,
                        "Ilaria RVC — Startup Error",
                        MessageBoxButtons.OK,
                        MessageBoxIcon.Error);
                    return 1;
                }

                if (exitCode == RestartUi)
                    continue;

                if (exitCode == RestartForUpdate)
                {
                    string updater = Path.Combine(appDir, @"ilaria\ilaria_updater.py");
                    if (!File.Exists(updater))
                        updater = Path.Combine(appDir, "ilaria_updater.py");

                    var upd = new ProcessStartInfo(
                        python,
                        QuoteArg(updater) + " --apply-pending --root " + QuoteArg(appDir));
                    upd.WorkingDirectory = appDir;
                    upd.UseShellExecute = false;
                    upd.CreateNoWindow = true;

                    try
                    {
                        using (var updProc = Process.Start(upd))
                        {
                            updProc.WaitForExit();
                            if (updProc.ExitCode != 0)
                            {
                                MessageBox.Show(
                                    "Failed to apply the downloaded update (code " + updProc.ExitCode + ").\n"
                                    + "Check app\\.ilaria-updates for details.",
                                    "Ilaria RVC — Update Error",
                                    MessageBoxButtons.OK,
                                    MessageBoxIcon.Error);
                                return updProc.ExitCode;
                            }
                        }
                    }
                    catch (Exception error)
                    {
                        MessageBox.Show(
                            "Unable to run the Ilaria RVC updater.\n" + error.Message,
                            "Ilaria RVC — Update Error",
                            MessageBoxButtons.OK,
                            MessageBoxIcon.Error);
                        return 1;
                    }
                    continue;
                }

                if (exitCode != 0)
                {
                    MessageBox.Show(
                        "Ilaria RVC exited with an error (code " + exitCode + ").\n"
                        + "Check app\\desktop\\logs\\studio.log for details.",
                        "Ilaria RVC — Startup Error",
                        MessageBoxButtons.OK,
                        MessageBoxIcon.Error);
                }
                return exitCode;
            }
        }
    }
}
