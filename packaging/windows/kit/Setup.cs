// "Install Shift Happens.exe": the window a person sees while install.ps1 installs, repairs or removes Shift Happens.
//
// It is a Windows program (no console), so nothing but this window appears: it starts install.ps1 in a PowerShell that
// has no window (CreateNoWindow), reads the progress lines the script appends to a file,
// and shows the steps, a smooth bar, MB/s, time left and one line on what is happening. Cancel asks
// the script to stop (the ".cancel" file) and, after 15 s, ends every process it started (a job object). The same
// window removes the program: "/uninstall", which is what Settings > Apps runs.
//
//   Install Shift Happens.exe                    install, or repair or update an installation
//   Install Shift Happens.exe /uninstall         remove it (Settings > Apps > Shift Happens > Uninstall runs this)
//   Install Shift Happens.exe /picture FILE.png SCENE   draw the window offscreen (installing, done, error, removed)
//
// Built by packaging/windows/make_kit.py with the C# compiler of the .NET Framework 4 that every Windows 10 and 11
// has (C# 5: no string interpolation, no ?. operator), with an embedded manifest that says asInvoker: without it,
// Windows would ask for administrator rights because the file name holds "Install".
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.IO.Compression;
using System.Net.NetworkInformation;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading;
using System.Web.Script.Serialization;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Documents;
using System.Windows.Interop;
using System.Windows.Media;
using System.Windows.Media.Animation;
using System.Windows.Media.Imaging;
using System.Windows.Threading;

[assembly: System.Reflection.AssemblyTitle("Install Shift Happens")]
[assembly: System.Reflection.AssemblyProduct("Shift Happens")]
[assembly: System.Reflection.AssemblyCompany("Elkin Lab, MIT")]

namespace ShiftHappensSetup
{
    static class Native
    {
        [StructLayout(LayoutKind.Sequential)]
        public struct BasicLimit
        {
            public long PerProcessUserTimeLimit, PerJobUserTimeLimit;
            public uint LimitFlags;
            public UIntPtr MinimumWorkingSetSize, MaximumWorkingSetSize;
            public uint ActiveProcessLimit;
            public UIntPtr Affinity;
            public uint PriorityClass, SchedulingClass;
        }
        [StructLayout(LayoutKind.Sequential)]
        public struct ExtendedLimit
        {
            public BasicLimit Basic;
            public ulong ReadOps, WriteOps, OtherOps, ReadBytes, WriteBytes, OtherBytes;
            public UIntPtr ProcessMemoryLimit, JobMemoryLimit, PeakProcessMemoryUsed, PeakJobMemoryUsed;
        }
        [DllImport("kernel32.dll", CharSet = CharSet.Unicode)] public static extern IntPtr CreateJobObject(IntPtr attributes, string name);
        [DllImport("kernel32.dll")] public static extern bool SetInformationJobObject(IntPtr job, int kind, ref ExtendedLimit info, int size);
        [DllImport("kernel32.dll")] public static extern bool AssignProcessToJobObject(IntPtr job, IntPtr process);
        [DllImport("kernel32.dll")] public static extern bool TerminateJobObject(IntPtr job, uint code);
        [DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);
        [DllImport("kernel32.dll", CharSet = CharSet.Unicode)] public static extern bool DeleteFile(string path);
        [DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr window);
        [DllImport("user32.dll")] public static extern bool ShowWindow(IntPtr window, int command);
        [DllImport("user32.dll", CharSet = CharSet.Unicode)] public static extern IntPtr FindWindow(string kind, string title);
        [DllImport("shell32.dll")] public static extern int SHGetKnownFolderPath([MarshalAs(UnmanagedType.LPStruct)] Guid id, uint flags, IntPtr token, out IntPtr path);

        public static string KnownFolder(string id)
        {
            IntPtr found;
            if (SHGetKnownFolderPath(new Guid(id), 0, IntPtr.Zero, out found) != 0) return null;
            try { return Marshal.PtrToStringUni(found); } finally { Marshal.FreeCoTaskMem(found); }
        }
    }

    class Step
    {
        public string Title;
        public double Total;      // bytes to download, 0 when the step downloads nothing
        public double Done;
        public TextBlock Mark, Label;
    }

    class SetupWindow : Window
    {
        static readonly Brush Accent = new SolidColorBrush(Color.FromRgb(0x1E, 0x3F, 0xC4));
        static readonly Brush Bar = new SolidColorBrush(Color.FromRgb(0x15, 0x97, 0xE5));
        static readonly Brush Green = new SolidColorBrush(Color.FromRgb(0x10, 0x7C, 0x41));
        static readonly Brush Grey = new SolidColorBrush(Color.FromRgb(0x60, 0x60, 0x60));
        static readonly Brush Light = new SolidColorBrush(Color.FromRgb(0xA0, 0xA0, 0xA0));
        static readonly Brush Red = new SolidColorBrush(Color.FromRgb(0xC4, 0x2B, 0x1C));
        const double Floor = 25e6;     // the bar's share of a step that downloads little, in bytes' worth

        readonly bool removing;
        readonly string kit, version;
        readonly List<Step> steps = new List<Step>();
        int current = -1;
        StackPanel stepPanel;
        ProgressBar bar;
        TextBlock heading, subtitle, detail, status, problem;
        Button copyButton, retryButton, closeButton;
        Process process;
        IntPtr job = IntPtr.Zero;
        string progressFile, log, errorMessage;
        long readPosition;
        bool finished, failed, cancelling, launched;
        double shown;
        DispatcherTimer timer;
        DateTime cancelAsked;
        long lastReceived = -1;
        DateTime lastSample;
        double speed;      // bytes per second, smoothed

        public SetupWindow(string kit, bool removing, string version)
        {
            this.kit = kit;
            this.removing = removing;
            this.version = version;
            Title = removing ? "Remove Shift Happens" : "Install Shift Happens";
            Width = 540;
            SizeToContent = SizeToContent.Height;
            ResizeMode = ResizeMode.CanMinimize;
            WindowStartupLocation = WindowStartupLocation.CenterScreen;
            Background = Brushes.White;
            FontFamily = new FontFamily("Segoe UI");
            FontSize = 13;
            try
            {
                using (var icon = System.Drawing.Icon.ExtractAssociatedIcon(Process.GetCurrentProcess().MainModule.FileName))
                    Icon = Imaging.CreateBitmapSourceFromHIcon(icon.Handle, Int32Rect.Empty, BitmapSizeOptions.FromEmptyOptions());
            }
            catch (Exception) { }
            Content = BuildContent();
            SetPlan(removing ? new[] { "Removing Shift Happens" }
                             : new[] { "Getting Python", "Installing packages", "Getting shift prediction models", "Finishing" }, null);
            Closing += OnClosing;
        }

        public FrameworkElement BuildContent()
        {
            var root = new StackPanel { Margin = new Thickness(24, 20, 24, 20) };
            var top = new DockPanel { Margin = new Thickness(0, 0, 0, 16) };
            if (Icon != null)
            {
                var image = new Image { Source = Icon, Width = 40, Height = 40, Margin = new Thickness(0, 0, 14, 0) };
                DockPanel.SetDock(image, Dock.Left);
                top.Children.Add(image);
            }
            var words = new StackPanel { VerticalAlignment = VerticalAlignment.Center };
            heading = new TextBlock { FontSize = 18, FontWeight = FontWeights.SemiBold,
                                      Text = (removing ? "Removing Shift Happens" : "Installing Shift Happens " + version).Trim() };
            words.Children.Add(heading);
            subtitle = new TextBlock { Foreground = Grey, TextWrapping = TextWrapping.Wrap, Text = removing
                ? "Your experiments, compound library and saved API key are kept."
                : "For you on this computer; no administrator rights are needed. The app opens by itself when it is done." };
            words.Children.Add(subtitle);
            top.Children.Add(words);
            root.Children.Add(top);
            stepPanel = new StackPanel { Margin = new Thickness(4, 0, 0, 14) };
            root.Children.Add(stepPanel);
            bar = new ProgressBar { Height = 8, Minimum = 0, Maximum = 1000, Foreground = Bar,
                                    Background = new SolidColorBrush(Color.FromRgb(0xE6, 0xE6, 0xE6)), BorderThickness = new Thickness(0) };
            root.Children.Add(bar);
            detail = new TextBlock { Foreground = Grey, Margin = new Thickness(0, 8, 0, 0), Text = " " };
            root.Children.Add(detail);
            problem = new TextBlock { Foreground = Red, TextWrapping = TextWrapping.Wrap, Margin = new Thickness(0, 12, 0, 0),
                                      Visibility = Visibility.Collapsed };
            root.Children.Add(problem);
            status = new TextBlock { Margin = new Thickness(0, 4, 0, 0), TextTrimming = TextTrimming.CharacterEllipsis, Text = "Starting..." };
            root.Children.Add(status);
            var buttons = new StackPanel { Orientation = Orientation.Horizontal, HorizontalAlignment = HorizontalAlignment.Right,
                                           Margin = new Thickness(0, 18, 0, 0) };
            copyButton = MakeButton("Copy details", buttons);
            retryButton = MakeButton("Try again", buttons);
            closeButton = MakeButton("Cancel", buttons);
            copyButton.Visibility = retryButton.Visibility = Visibility.Collapsed;
            copyButton.Click += delegate { CopyDetails(); };
            retryButton.Click += delegate { Start(); };
            closeButton.Click += delegate { Close(); };
            root.Children.Add(buttons);
            return root;
        }

        static Button MakeButton(string text, Panel parent)
        {
            var button = new Button { Content = text, MinWidth = 96, Padding = new Thickness(12, 4, 12, 4), Margin = new Thickness(8, 0, 0, 0) };
            parent.Children.Add(button);
            return button;
        }

        void SetPlan(string[] titles, double[] totals)
        {
            steps.Clear();
            stepPanel.Children.Clear();
            for (int i = 0; i < titles.Length; i++)
            {
                var step = new Step { Title = titles[i], Total = totals == null ? 0 : totals[i] };
                var row = new StackPanel { Orientation = Orientation.Horizontal, Margin = new Thickness(0, 2, 0, 2) };
                step.Mark = new TextBlock { Width = 22, FontFamily = new FontFamily("Segoe UI Symbol"), Text = "○", Foreground = Light };
                step.Label = new TextBlock { Text = step.Title, Foreground = Light };
                row.Children.Add(step.Mark);
                row.Children.Add(step.Label);
                stepPanel.Children.Add(row);
                steps.Add(step);
            }
            current = -1;
        }

        void MarkStep(int index)
        {
            for (int i = 0; i < steps.Count; i++)
            {
                var step = steps[i];
                if (i < index) { step.Mark.Text = "✓"; step.Mark.Foreground = Green; step.Label.Foreground = Brushes.Black; step.Label.FontWeight = FontWeights.Normal; if (step.Total > 0) step.Done = step.Total; }
                else if (i == index) { step.Mark.Text = "●"; step.Mark.Foreground = Accent; step.Label.Foreground = Brushes.Black; step.Label.FontWeight = FontWeights.SemiBold; }
                else { step.Mark.Text = "○"; step.Mark.Foreground = Light; step.Label.Foreground = Light; step.Label.FontWeight = FontWeights.Normal; }
            }
            current = index;
        }

        double Weight(Step step) { return Math.Max(step.Total, Floor); }

        double Fraction()
        {
            double all = 0, done = 0;
            for (int i = 0; i < steps.Count; i++)
            {
                all += Weight(steps[i]);
                if (i < current) done += Weight(steps[i]);
                else if (i == current && steps[i].Total > 0) done += Weight(steps[i]) * Math.Min(steps[i].Done / steps[i].Total, 0.98);
            }
            return all > 0 ? done / all : 0;
        }

        void ShowFraction(double fraction, bool animate)
        {
            fraction = Math.Max(shown, Math.Min(fraction, 1));
            if (fraction <= shown && fraction < 1) return;
            shown = fraction;
            if (!animate) { bar.BeginAnimation(RangeBase_Value, null); bar.Value = fraction * 1000; return; }
            var motion = new DoubleAnimation(fraction * 1000, TimeSpan.FromMilliseconds(700)) { EasingFunction = new QuadraticEase() };
            bar.BeginAnimation(RangeBase_Value, motion, HandoffBehavior.SnapshotAndReplace);
        }
        static readonly DependencyProperty RangeBase_Value = System.Windows.Controls.Primitives.RangeBase.ValueProperty;

        static string Megabytes(double bytes)
        {
            return bytes >= 1e9 ? (bytes / 1e9).ToString("0.0") + " GB" : (bytes / 1e6).ToString("0") + " MB";
        }

        // All bytes this computer has received, over every connected adapter but loopback and Hyper-V's virtual ones
        // (which would count the same traffic twice): the downloads' speed, whichever program makes them.
        static long Received()
        {
            long total = 0;
            try
            {
                foreach (var adapter in NetworkInterface.GetAllNetworkInterfaces())
                {
                    if (adapter.OperationalStatus != OperationalStatus.Up || adapter.NetworkInterfaceType == NetworkInterfaceType.Loopback) continue;
                    if (adapter.Description.IndexOf("Hyper-V", StringComparison.OrdinalIgnoreCase) >= 0) continue;
                    total += adapter.GetIPStatistics().BytesReceived;
                }
            }
            catch (Exception) { }
            return total;
        }

        void UpdateDetail()
        {
            double total = 0, done = 0;
            foreach (var step in steps) { total += step.Total; done += Math.Min(step.Done, step.Total); }
            bool downloading = current >= 0 && current < steps.Count && steps[current].Total > 0;
            if (!downloading || total <= 0) { detail.Text = " "; return; }
            var text = Megabytes(done) + " of " + Megabytes(total);
            if (speed > 20e3)
            {
                text += "  ·  " + (speed / 1e6).ToString(speed < 1e7 ? "0.0" : "0") + " MB/s";
                double left = Math.Max(total - done, 0) / speed;
                if (done > 5e6 && left > 0)
                    text += "  ·  " + (left < 50 ? "less than a minute left" : left < 90 ? "about a minute left"
                                                     : "about " + Math.Round(left / 60) + " minutes left");
            }
            detail.Text = text;
        }

        public void Start()
        {
            failed = finished = cancelling = launched = false;
            errorMessage = null;
            problem.Visibility = copyButton.Visibility = retryButton.Visibility = Visibility.Collapsed;
            detail.Visibility = subtitle.Visibility = Visibility.Visible;
            heading.Text = (removing ? "Removing Shift Happens" : "Installing Shift Happens " + version).Trim();
            closeButton.Content = "Cancel";
            closeButton.IsEnabled = true;
            status.Text = "Starting...";
            shown = 0;
            ShowFraction(0, false);
            readPosition = 0;
            progressFile = Path.Combine(Path.GetTempPath(), "ShiftHappensSetup-" + Process.GetCurrentProcess().Id + "-" + DateTime.Now.Ticks + ".progress");
            var arguments = "-NoProfile -NonInteractive -ExecutionPolicy Bypass -WindowStyle Hidden -File \"" + Path.Combine(kit, "install.ps1")
                            + "\" -Progress \"" + progressFile + "\"" + (removing ? " -Uninstall" : " -NoLaunch");
            var info = new ProcessStartInfo(Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.System), @"WindowsPowerShell\v1.0\powershell.exe"), arguments)
                { UseShellExecute = false, CreateNoWindow = true, WorkingDirectory = kit };
            try
            {
                process = Process.Start(info);
                // Everything the script starts belongs to the job, which ends with this window: no download goes on
                // after a cancel or a crash.
                job = Native.CreateJobObject(IntPtr.Zero, null);
                var limit = new Native.ExtendedLimit();
                limit.Basic.LimitFlags = 0x2000;     // JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
                Native.SetInformationJobObject(job, 9, ref limit, Marshal.SizeOf(typeof(Native.ExtendedLimit)));
                Native.AssignProcessToJobObject(job, process.Handle);
            }
            catch (Exception error)
            {
                Fail("Windows PowerShell could not be started (" + error.Message + "). It is part of every Windows 10 and 11; ask whoever looks after this computer whether it was turned off.");
                return;
            }
            // Keep the computer awake while it works (the screen may still turn off).
            Native.SetThreadExecutionState(0x80000001);      // ES_CONTINUOUS | ES_SYSTEM_REQUIRED
            if (timer == null)
            {
                timer = new DispatcherTimer { Interval = TimeSpan.FromMilliseconds(250) };
                timer.Tick += delegate { Tick(); };
            }
            timer.Start();
        }

        void Tick()
        {
            ReadProgress();
            var now = DateTime.Now;
            long received = Received();
            if (lastReceived >= 0)
            {
                double seconds = (now - lastSample).TotalSeconds;
                if (seconds > 0.2)
                {
                    double rate = Math.Max(received - lastReceived, 0) / seconds;
                    speed = speed <= 0 ? rate : speed * 0.85 + rate * 0.15;
                    lastReceived = received;
                    lastSample = now;
                }
            }
            else { lastReceived = received; lastSample = now; }
            if (!finished && !failed) { ShowFraction(Fraction(), true); UpdateDetail(); }
            if (cancelling && (now - cancelAsked).TotalSeconds > 15 && job != IntPtr.Zero) Native.TerminateJobObject(job, 3);
            if (process != null && process.HasExited)
            {
                ReadProgress();
                Ended(process.ExitCode);
            }
        }

        void ReadProgress()
        {
            try
            {
                if (!File.Exists(progressFile)) return;
                using (var stream = new FileStream(progressFile, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete))
                {
                    if (stream.Length <= readPosition) return;
                    stream.Seek(readPosition, SeekOrigin.Begin);
                    var bytes = new byte[stream.Length - readPosition];
                    int count = stream.Read(bytes, 0, bytes.Length);
                    int end = Array.LastIndexOf(bytes, (byte)'\n', count - 1);
                    if (end < 0) return;                 // a line still being written
                    readPosition += end + 1;
                    foreach (var line in Encoding.UTF8.GetString(bytes, 0, end + 1).Split('\n'))
                        if (line.Trim().Length > 0) Handle(line.Trim());
                }
            }
            catch (IOException) { }
            catch (UnauthorizedAccessException) { }
        }

        void Handle(string line)
        {
            Dictionary<string, object> item;
            try { item = new JavaScriptSerializer().Deserialize<Dictionary<string, object>>(line); }
            catch (Exception) { return; }
            if (item == null || !item.ContainsKey("event")) return;
            var kind = Convert.ToString(item["event"]);
            if (kind == "plan")
            {
                var listed = item["steps"] as System.Collections.ArrayList;
                if (listed == null) return;
                var titles = new string[listed.Count];
                var totals = new double[listed.Count];
                for (int i = 0; i < listed.Count; i++)
                {
                    var one = (Dictionary<string, object>)listed[i];
                    titles[i] = Convert.ToString(one["title"]);
                    totals[i] = Convert.ToDouble(one["total"]);
                }
                SetPlan(titles, totals);
            }
            else if (kind == "step")
            {
                int index = Convert.ToInt32(item["index"]) - 1;
                if (index >= 0 && index < steps.Count)
                {
                    if (item.ContainsKey("total")) steps[index].Total = Convert.ToDouble(item["total"]);
                    MarkStep(index);
                }
            }
            else if (kind == "progress" && current >= 0 && current < steps.Count)
            {
                if (item.ContainsKey("done")) steps[current].Done = Convert.ToDouble(item["done"]);
                else if (item.ContainsKey("fraction")) steps[current].Done = Convert.ToDouble(item["fraction"]) * steps[current].Total;
            }
            else if (kind == "status") status.Text = Convert.ToString(item["text"]);
            else if (kind == "done") { MarkStep(steps.Count); finished = true; }
            else if (kind == "error")
            {
                errorMessage = Convert.ToString(item["message"]);
                if (item.ContainsKey("log")) log = Convert.ToString(item["log"]);
            }
        }

        void Ended(int code)
        {
            timer.Stop();
            Native.SetThreadExecutionState(0x80000000);      // ES_CONTINUOUS: sleep as usual again
            process = null;
            try { File.Delete(progressFile); File.Delete(progressFile + ".cancel"); } catch (Exception) { }
            if (cancelling) { cancelling = false; Close(); return; }
            if (code == 0 && finished)
            {
                ShowFraction(1, true);
                detail.Text = " ";
                closeButton.Content = "Close";
                if (removing)
                {
                    heading.Text = "Shift Happens was removed";
                    status.Text = "Kept: your experiments, the compound library and any API key you saved.";
                    return;
                }
                // Started from here, not by the script: everything the script starts ends with this window's job.
                launched = OpenApp();
                heading.Text = "Shift Happens " + version + " is installed";
                status.Text = launched ? "It is opening now. Next time, find it in the Start menu or on the desktop."
                                       : "Open it from the Start menu or the desktop.";
                // The app takes a few seconds to show its window; this one then goes.
                var closing = new DispatcherTimer { Interval = TimeSpan.FromSeconds(launched ? 8 : 30) };
                closing.Tick += delegate { closing.Stop(); Close(); };
                closing.Start();
                return;
            }
            if (code == 4) errorMessage = "Shift Happens is already being installed or removed in another window. Wait for it to finish.";
            Fail(errorMessage ?? "The installer stopped without saying why. Click Try again; if it stops again, click Copy details and report it on GitHub Issues.");
        }

        static bool OpenApp()
        {
            var local = Environment.GetEnvironmentVariable("LOCALAPPDATA");
            if (string.IsNullOrEmpty(local)) local = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
            var program = Path.Combine(local, "Shift Happens", "program");
            try
            {
                Process.Start(new ProcessStartInfo(Path.Combine(program, @"env\Scripts\pythonw.exe"), "-I \"" + Path.Combine(program, "launch.pyw") + "\"")
                              { UseShellExecute = false, WorkingDirectory = program });
                return true;
            }
            catch (Exception) { return false; }
        }

        void Fail(string message)
        {
            failed = true;
            errorMessage = message;
            if (current >= 0 && current < steps.Count) { steps[current].Mark.Text = "✕"; steps[current].Mark.Foreground = Red; }
            heading.Text = removing ? "Shift Happens was not removed" : "Shift Happens is not installed yet";
            problem.Text = message;
            problem.Visibility = Visibility.Visible;
            detail.Text = " ";
            detail.Visibility = subtitle.Visibility = Visibility.Collapsed;
            status.Text = removing ? "Nothing else was changed." : "What was already downloaded is kept, so trying again carries on from there.";
            copyButton.Visibility = retryButton.Visibility = Visibility.Visible;
            closeButton.Content = "Close";
        }

        void CopyDetails()
        {
            var text = new StringBuilder();
            text.AppendLine(Title + ": " + errorMessage);
            text.AppendLine("Kit: " + kit);
            text.AppendLine("Windows " + Environment.OSVersion.Version + ", " + (Environment.Is64BitOperatingSystem ? "64-bit" : "32-bit")
                            + ", " + Environment.GetEnvironmentVariable("PROCESSOR_ARCHITECTURE"));
            if (log != null && File.Exists(log))
            {
                try
                {
                    string[] lines;
                    using (var stream = new FileStream(log, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete))
                    using (var reader = new StreamReader(stream, Encoding.UTF8))
                        lines = reader.ReadToEnd().Split('\n');
                    text.AppendLine("--- the last lines of " + log);
                    for (int i = Math.Max(0, lines.Length - 150); i < lines.Length; i++) text.AppendLine(lines[i].TrimEnd('\r'));
                }
                catch (Exception) { }
            }
            for (int attempt = 0; attempt < 5; attempt++)
            {
                try { Clipboard.SetText(text.ToString()); copyButton.Content = "Copied"; return; }
                catch (Exception) { Thread.Sleep(100); }     // another program holds the clipboard for a moment
            }
        }

        void OnClosing(object sender, System.ComponentModel.CancelEventArgs e)
        {
            if (process == null) return;
            e.Cancel = true;
            if (cancelling) return;
            var question = removing ? "Stop removing Shift Happens?" : "Stop installing Shift Happens? What it has set up so far is removed.";
            if (MessageBox.Show(this, question, Title, MessageBoxButton.YesNo, MessageBoxImage.Question, MessageBoxResult.No) != MessageBoxResult.Yes) return;
            cancelling = true;
            cancelAsked = DateTime.Now;
            closeButton.IsEnabled = false;
            status.Text = "Stopping...";
            try { File.WriteAllText(progressFile + ".cancel", ""); } catch (Exception) { if (job != IntPtr.Zero) Native.TerminateJobObject(job, 3); }
        }

        // The window drawn offscreen with a title bar like Windows 11's, for the install page's pictures.
        public void Picture(string file, string scene)
        {
            var content = (FrameworkElement)Content;
            Content = null;
            if (scene == "removed") { }
            else
            {
                SetPlan(new[] { "Getting Python", "Installing packages", "Getting shift prediction models", "Finishing" },
                        new[] { 47e6, 519e6, 760e6, 0 });
            }
            if (scene == "installing")
            {
                MarkStep(2);
                steps[2].Done = 312e6;
                status.Text = "NMRNet: H-model.pt, 120 MB of 190 MB";
                speed = 6.4e6;
                UpdateDetail();
                bar.Value = Fraction() * 1000;
            }
            else if (scene == "done")
            {
                MarkStep(4);
                bar.Value = 1000;
                heading.Text = "Shift Happens " + version + " is installed";
                status.Text = "It is opening now. Next time, find it in the Start menu or on the desktop.";
                closeButton.Content = "Close";
            }
            else if (scene == "error")
            {
                MarkStep(2);
                steps[2].Done = 120e6;
                bar.Value = Fraction() * 1000;
                Fail("The prediction models could not be downloaded: the internet connection dropped and did not come back within 2 minutes. Check the connection, then click Try again.");
            }
            else if (scene == "removed")
            {
                MarkStep(1);
                bar.Value = 1000;
                heading.Text = "Shift Happens was removed";
                status.Text = "Kept: your experiments, the compound library and any API key you saved.";
                closeButton.Content = "Close";
            }
            var frame = new DockPanel { Background = Brushes.White, Width = Width };
            var titleBar = new DockPanel { Height = 32, Background = new SolidColorBrush(Color.FromRgb(0xF3, 0xF3, 0xF3)) };
            var close = new TextBlock { Text = "✕", Width = 46, TextAlignment = TextAlignment.Center, VerticalAlignment = VerticalAlignment.Center, FontSize = 11 };
            DockPanel.SetDock(close, Dock.Right);
            titleBar.Children.Add(close);
            var minimize = new TextBlock { Text = "—", Width = 46, TextAlignment = TextAlignment.Center, VerticalAlignment = VerticalAlignment.Center, FontSize = 11 };
            DockPanel.SetDock(minimize, Dock.Right);
            titleBar.Children.Add(minimize);
            if (Icon != null) titleBar.Children.Add(new Image { Source = Icon, Width = 16, Height = 16, Margin = new Thickness(10, 0, 8, 0) });
            titleBar.Children.Add(new TextBlock { Text = Title, FontSize = 12, VerticalAlignment = VerticalAlignment.Center });
            DockPanel.SetDock(titleBar, Dock.Top);
            frame.Children.Add(titleBar);
            frame.Children.Add(content);
            var border = new Border { Child = frame, BorderBrush = new SolidColorBrush(Color.FromRgb(0xBB, 0xBB, 0xBB)), BorderThickness = new Thickness(1) };
            TextElement.SetFontFamily(border, FontFamily);
            TextElement.SetFontSize(border, FontSize);
            border.Measure(new Size(Width + 2, double.PositiveInfinity));
            border.Arrange(new Rect(border.DesiredSize));
            border.UpdateLayout();
            var image = new RenderTargetBitmap((int)Math.Ceiling(border.ActualWidth * 2), (int)Math.Ceiling(border.ActualHeight * 2), 192, 192, PixelFormats.Pbgra32);
            image.Render(border);
            var encoder = new PngBitmapEncoder();
            encoder.Frames.Add(BitmapFrame.Create(image));
            using (var stream = File.Create(file)) encoder.Save(stream);
        }
    }

    static class Program
    {
        [STAThread]
        static int Main(string[] args)
        {
            bool removing = args.Length > 0 && args[0].Equals("/uninstall", StringComparison.OrdinalIgnoreCase);
            bool picture = args.Length > 2 && args[0].Equals("/picture", StringComparison.OrdinalIgnoreCase);
            var here = AppDomain.CurrentDomain.BaseDirectory.TrimEnd('\\');
            var app = new Application { ShutdownMode = ShutdownMode.OnMainWindowClose };
            if (picture)
            {
                try { new SetupWindow(Path.Combine(here, "kit"), args[2] == "removed", Version(Path.Combine(here, "kit"))).Picture(args[1], args[2]); }
                catch (Exception error) { File.WriteAllText(args[1] + ".error.txt", error.ToString()); return 1; }
                return 0;
            }
            if (removing && !Under(here, Path.GetTempPath()))
            {
                // Settings > Apps runs the copy in the program folder, which the removal deletes; so that copy puts
                // itself and install.ps1 in a folder of the temporary folder and runs from there.
                var away = Path.Combine(Path.GetTempPath(), "ShiftHappensRemove-" + Process.GetCurrentProcess().Id);
                Copy(here, away);
                Process.Start(new ProcessStartInfo(Path.Combine(away, Path.GetFileName(Process.GetCurrentProcess().MainModule.FileName)), "/uninstall")
                              { UseShellExecute = false, WorkingDirectory = away });
                return 0;
            }
            bool alone;
            using (var mutex = new Mutex(true, @"Local\ShiftHappensSetup", out alone))
            {
                if (!alone)
                {
                    // A second double-click: bring the window that is already working to the front.
                    foreach (var title in new[] { "Install Shift Happens", "Remove Shift Happens" })
                    {
                        var window = Native.FindWindow(null, title);
                        if (window != IntPtr.Zero) { Native.ShowWindow(window, 9); Native.SetForegroundWindow(window); }
                    }
                    return 0;
                }
                string kit;
                try { kit = removing ? Path.Combine(here, "kit") : Kit(here); }
                catch (Exception error) { kit = null; Tell("The installer's files could not be prepared (" + error.Message + "). Extract the zip (right-click it, Extract All...) and double-click Install Shift Happens in the extracted folder."); }
                if (kit == null) return 1;
                var setup = new SetupWindow(kit, removing, Version(kit));
                setup.Loaded += delegate { setup.Start(); };
                app.Run(setup);
                return 0;
            }
        }

        static string Version(string kit)
        {
            try
            {
                var match = Regex.Match(File.ReadAllText(Path.Combine(kit, "kit.json")), "\"version\"\\s*:\\s*\"([^\"]+)\"");
                return match.Success ? match.Groups[1].Value : "";
            }
            catch (Exception) { return ""; }
        }

        static void Tell(string message)
        {
            MessageBox.Show(message, "Install Shift Happens", MessageBoxButton.OK, MessageBoxImage.Information);
        }

        static bool Under(string path, string folder)
        {
            folder = Path.GetFullPath(folder).TrimEnd('\\') + "\\";
            return Path.GetFullPath(path).TrimEnd('\\').StartsWith(folder, StringComparison.OrdinalIgnoreCase);
        }

        // The kit folder (install.ps1 and the rest) to install from. Explorer runs a program opened inside a zip from a
        // temporary folder (%TEMP%\Temp1_<zip name>\...) that it deletes when the zip's window closes, and may put only
        // the program there; so then the zip itself is found (Downloads, Desktop, Documents, the user folder) and
        // unpacked to a lasting place, and the person need not extract it first.
        static string Kit(string here)
        {
            var kit = Path.Combine(here, "kit");
            bool temporary = Under(here, Path.GetTempPath());
            if (File.Exists(Path.Combine(kit, "install.ps1")) && !temporary) { Unblock(here); return kit; }
            string zip = null;
            for (var folder = new DirectoryInfo(here); folder != null && zip == null; folder = folder.Parent)
            {
                var match = Regex.Match(folder.Name, @"^Temp\d+_(.+\.zip)$", RegexOptions.IgnoreCase);
                if (!match.Success) continue;
                foreach (var place in new[] { Native.KnownFolder("374DE290-123F-4565-9164-39C4925E467B"),
                                              Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory),
                                              Environment.GetFolderPath(Environment.SpecialFolder.MyDocuments),
                                              Environment.GetFolderPath(Environment.SpecialFolder.UserProfile) })
                {
                    if (!string.IsNullOrEmpty(place) && File.Exists(Path.Combine(place, match.Groups[1].Value)))
                    {
                        zip = Path.Combine(place, match.Groups[1].Value);
                        break;
                    }
                }
            }
            if (zip == null && !File.Exists(Path.Combine(kit, "install.ps1")))
            {
                Tell("Extract the zip first: right-click it, choose Extract All..., click Extract, then double-click Install Shift Happens in the folder that opens.");
                return null;
            }
            var local = Environment.GetEnvironmentVariable("LOCALAPPDATA");     // as install.ps1 reads it
            if (string.IsNullOrEmpty(local)) local = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
            var lasting = Path.Combine(local, "Shift Happens", "kits",
                                       zip != null ? Path.GetFileNameWithoutExtension(zip) : new DirectoryInfo(here).Name);
            if (Directory.Exists(lasting)) Directory.Delete(lasting, true);
            if (zip != null) ZipFile.ExtractToDirectory(zip, lasting);
            else Copy(here, lasting);
            Unblock(lasting);
            if (!File.Exists(Path.Combine(lasting, "kit", "install.ps1")))
            {
                Tell("This zip is not a Shift Happens kit for Windows, or an older one. Download the kit again.");
                return null;
            }
            return Path.Combine(lasting, "kit");
        }

        static void Copy(string from, string to)
        {
            Directory.CreateDirectory(to);
            foreach (var file in Directory.GetFiles(from)) File.Copy(file, Path.Combine(to, Path.GetFileName(file)), true);
            foreach (var folder in Directory.GetDirectories(from)) Copy(folder, Path.Combine(to, Path.GetFileName(folder)));
        }

        // Files from the internet carry its mark, which makes Windows ask again before each is used.
        static void Unblock(string folder)
        {
            try { foreach (var file in Directory.GetFiles(folder, "*", SearchOption.AllDirectories)) Native.DeleteFile(file + ":Zone.Identifier"); }
            catch (Exception) { }
        }
    }
}
