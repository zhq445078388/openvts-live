using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Globalization;
using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading;
using System.Windows.Forms;
using Timer = System.Windows.Forms.Timer;

[assembly: AssemblyTitle("OpenVTS-Live")]
[assembly: AssemblyDescription("OpenVTS-Live 桌面启动器与环境管理")]
[assembly: AssemblyCompany("OpenVTS-Live Contributors")]
[assembly: AssemblyProduct("OpenVTS-Live")]
[assembly: AssemblyCopyright("Copyright (c) OpenVTS-Live Contributors")]
[assembly: ComVisible(false)]

namespace OpenVTS.Launcher
{
    internal static class NativeMethods
    {
        [DllImport("user32.dll", CharSet = CharSet.Unicode)]
        private static extern IntPtr SendMessageInternal(IntPtr hWnd, uint msg, IntPtr wParam, IntPtr lParam);

        [DllImport("user32.dll")]
        private static extern bool ReleaseCaptureInternal();

        [DllImport("kernel32.dll")]
        private static extern bool AttachConsoleInternal(int processId);

        [DllImport("user32.dll")]
        private static extern bool SetProcessDPIAwareInternal();

        [DllImport("shell32.dll", CharSet = CharSet.Unicode)]
        private static extern int SetCurrentProcessExplicitAppUserModelIDInternal(string appId);

        public static void SendMessage(IntPtr hWnd, uint msg, IntPtr wParam, IntPtr lParam)
        {
            try { SendMessageInternal(hWnd, msg, wParam, lParam); } catch { }
        }

        public static void ReleaseCapture()
        {
            try { ReleaseCaptureInternal(); } catch { }
        }

        public static void AttachConsole()
        {
            try { AttachConsoleInternal(-1); } catch { }
        }

        public static void TryEnableDpiAwareness()
        {
            try { SetProcessDPIAwareInternal(); } catch { }
        }

        public static void TrySetAppUserModelId(string appId)
        {
            try { SetCurrentProcessExplicitAppUserModelIDInternal(appId); } catch { }
        }
    }

    internal static class Theme
    {
        public static readonly Color WindowBg = Color.FromArgb(246, 248, 251);
        public static readonly Color CardBg = Color.White;
        public static readonly Color TextPrimary = Color.FromArgb(24, 30, 41);
        public static readonly Color TextSecondary = Color.FromArgb(100, 110, 125);
        public static readonly Color TextMuted = Color.FromArgb(140, 148, 160);
        public static readonly Color Accent = Color.FromArgb(0, 103, 192);
        public static readonly Color AccentHover = Color.FromArgb(16, 114, 204);
        public static readonly Color BorderColor = Color.FromArgb(224, 229, 236);
        public static readonly Color TrackColor = Color.FromArgb(229, 234, 241);
        public static readonly Color SuccessColor = Color.FromArgb(16, 132, 86);
        public static readonly Color WarningColor = Color.FromArgb(176, 106, 0);
        public static readonly Color DangerColor = Color.FromArgb(196, 48, 48);

        public static Font Font(float size, FontStyle style)
        {
            try
            {
                Font font = new Font("Microsoft YaHei UI", size, style, GraphicsUnit.Point);
                if (font.Name == "Microsoft YaHei UI") return font;
                font.Dispose();
            }
            catch { }
            try { return new Font("Segoe UI", size, style, GraphicsUnit.Point); }
            catch { return new Font(FontFamily.GenericSansSerif, size, style, GraphicsUnit.Point); }
        }

        public static GraphicsPath RoundedRect(Rectangle bounds, int radius)
        {
            GraphicsPath path = new GraphicsPath();
            if (bounds.Width <= 0 || bounds.Height <= 0) return path;
            int diameter = Math.Min(Math.Min(Math.Max(1, radius * 2), bounds.Width), bounds.Height);
            path.AddArc(bounds.X, bounds.Y, diameter, diameter, 180, 90);
            path.AddArc(bounds.Right - diameter, bounds.Y, diameter, diameter, 270, 90);
            path.AddArc(bounds.Right - diameter, bounds.Bottom - diameter, diameter, diameter, 0, 90);
            path.AddArc(bounds.X, bounds.Bottom - diameter, diameter, diameter, 90, 90);
            path.CloseFigure();
            return path;
        }

        public static string FormatBytes(long bytes)
        {
            if (bytes <= 0) return "0 MB";
            double mb = bytes / 1048576.0;
            if (mb >= 1024.0) return (mb / 1024.0).ToString("0.00", CultureInfo.InvariantCulture) + " GB";
            if (mb >= 10.0) return mb.ToString("0", CultureInfo.InvariantCulture) + " MB";
            return mb.ToString("0.0", CultureInfo.InvariantCulture) + " MB";
        }

        public static string Truncate(string text, int maxLength)
        {
            if (string.IsNullOrEmpty(text)) return "";
            string clean = text.Replace("\r", "").Replace("\n", " ").Trim();
            if (clean.Length <= maxLength) return clean;
            return clean.Substring(0, maxLength - 1) + "…";
        }
    }

    internal static class JsonLite
    {
        public static string GetString(string json, string key)
        {
            if (string.IsNullOrEmpty(json)) return null;
            string pattern = "\"" + Regex.Escape(key) + "\"\\s*:\\s*\"((?:\\\\.|[^\"\\\\])*)\"";
            Match match = Regex.Match(json, pattern);
            if (!match.Success) return null;
            return UnescapeJson(match.Groups[1].Value);
        }

        public static bool GetBool(string json, string key, bool fallback)
        {
            if (string.IsNullOrEmpty(json)) return fallback;
            string pattern = "\"" + Regex.Escape(key) + "\"\\s*:\\s*(true|false)";
            Match match = Regex.Match(json, pattern);
            if (!match.Success) return fallback;
            return match.Groups[1].Value == "true";
        }

        public static double GetNumber(string json, string key, double fallback)
        {
            if (string.IsNullOrEmpty(json)) return fallback;
            string pattern = "\"" + Regex.Escape(key) + "\"\\s*:\\s*(-?[0-9]+(?:\\.[0-9]+)?)";
            Match match = Regex.Match(json, pattern);
            if (!match.Success) return fallback;
            double value;
            if (double.TryParse(match.Groups[1].Value, NumberStyles.Float, CultureInfo.InvariantCulture, out value)) return value;
            return fallback;
        }

        public static List<string> GetStringArray(string json, string key)
        {
            List<string> result = new List<string>();
            if (string.IsNullOrEmpty(json)) return result;
            string pattern = "\"" + Regex.Escape(key) + "\"\\s*:\\s*\\[(.*?)\\]";
            Match match = Regex.Match(json, pattern, RegexOptions.Singleline);
            if (!match.Success) return result;
            foreach (Match item in Regex.Matches(match.Groups[1].Value, "\"((?:\\\\.|[^\"\\\\])*)\""))
            {
                result.Add(UnescapeJson(item.Groups[1].Value));
            }
            return result;
        }

        public static string UnescapeJson(string raw)
        {
            if (raw == null) return "";
            if (raw.IndexOf('\\') < 0) return raw;
            StringBuilder sb = new StringBuilder(raw.Length);
            for (int i = 0; i < raw.Length; i++)
            {
                char c = raw[i];
                if (c != '\\' || i + 1 >= raw.Length) { sb.Append(c); continue; }
                char next = raw[++i];
                switch (next)
                {
                    case '"': sb.Append('"'); break;
                    case '\\': sb.Append('\\'); break;
                    case '/': sb.Append('/'); break;
                    case 'b': sb.Append('\b'); break;
                    case 'f': sb.Append('\f'); break;
                    case 'n': sb.Append('\n'); break;
                    case 'r': sb.Append('\r'); break;
                    case 't': sb.Append('\t'); break;
                    case 'u':
                        if (i + 4 < raw.Length)
                        {
                            int code;
                            if (int.TryParse(raw.Substring(i + 1, 4), NumberStyles.HexNumber, CultureInfo.InvariantCulture, out code))
                            {
                                sb.Append((char)code);
                                i += 4;
                                break;
                            }
                        }
                        sb.Append('u');
                        break;
                    default: sb.Append(next); break;
                }
            }
            return sb.ToString();
        }

        public static string Quote(string value)
        {
            if (value == null) return "null";
            StringBuilder sb = new StringBuilder(value.Length + 2);
            sb.Append('"');
            foreach (char c in value)
            {
                switch (c)
                {
                    case '"': sb.Append("\\\""); break;
                    case '\\': sb.Append("\\\\"); break;
                    case '\b': sb.Append("\\b"); break;
                    case '\f': sb.Append("\\f"); break;
                    case '\n': sb.Append("\\n"); break;
                    case '\r': sb.Append("\\r"); break;
                    case '\t': sb.Append("\\t"); break;
                    default:
                        if (c < ' ') sb.Append("\\u").Append(((int)c).ToString("x4", CultureInfo.InvariantCulture));
                        else sb.Append(c);
                        break;
                }
            }
            sb.Append('"');
            return sb.ToString();
        }

        public static string FindJsonLine(string text)
        {
            if (string.IsNullOrEmpty(text)) return null;
            string[] lines = text.Split(new char[] { '\r', '\n' }, StringSplitOptions.RemoveEmptyEntries);
            for (int i = lines.Length - 1; i >= 0; i--)
            {
                string line = lines[i].Trim();
                if (line.StartsWith("{") && line.EndsWith("}")) return line;
            }
            Match match = Regex.Match(text, "\\{[^{}]*\\}", RegexOptions.RightToLeft);
            return match.Success ? match.Value : null;
        }

        public static string GetObject(string json, string key)
        {
            if (string.IsNullOrEmpty(json) || string.IsNullOrEmpty(key)) return null;
            Match match = Regex.Match(json, "\"" + Regex.Escape(key) + "\"\\s*:\\s*");
            if (!match.Success) return null;
            int idx = match.Index + match.Length;
            while (idx < json.Length && char.IsWhiteSpace(json[idx])) idx++;
            if (idx >= json.Length || json[idx] != '{') return null;
            int depth = 0;
            bool inString = false;
            bool escaped = false;
            for (int i = idx; i < json.Length; i++)
            {
                char c = json[i];
                if (inString)
                {
                    if (escaped) { escaped = false; continue; }
                    if (c == '\\') { escaped = true; continue; }
                    if (c == '"') inString = false;
                    continue;
                }
                if (c == '"') { inString = true; continue; }
                if (c == '{') depth++;
                else if (c == '}')
                {
                    depth--;
                    if (depth == 0) return json.Substring(idx, i - idx + 1);
                }
            }
            return null;
        }
    }

    internal static class ProcessUtil
    {
        public static string QuoteArg(string arg)
        {
            if (arg == null) arg = "";
            if (arg.Length == 0) return "\"\"";
            bool needsQuotes = arg.IndexOfAny(new char[] { ' ', '\t', '\n', '\v', '"' }) >= 0;
            if (!needsQuotes) return arg;
            StringBuilder sb = new StringBuilder();
            sb.Append('"');
            int backslashes = 0;
            foreach (char c in arg)
            {
                if (c == '\\') { backslashes++; }
                else if (c == '"')
                {
                    sb.Append('\\', backslashes * 2 + 1);
                    sb.Append('"');
                    backslashes = 0;
                }
                else
                {
                    if (backslashes > 0) { sb.Append('\\', backslashes); backslashes = 0; }
                    sb.Append(c);
                }
            }
            if (backslashes > 0) sb.Append('\\', backslashes * 2);
            sb.Append('"');
            return sb.ToString();
        }

        public static string JoinArgs(IEnumerable<string> args)
        {
            List<string> quoted = new List<string>();
            foreach (string arg in args) quoted.Add(QuoteArg(arg));
            return string.Join(" ", quoted.ToArray());
        }

        public static void KillTree(Process proc)
        {
            if (proc == null) return;
            try
            {
                if (!proc.HasExited)
                {
                    ProcessStartInfo psi = new ProcessStartInfo();
                    psi.FileName = "taskkill";
                    psi.Arguments = "/PID " + proc.Id.ToString(CultureInfo.InvariantCulture) + " /T /F";
                    psi.UseShellExecute = false;
                    psi.CreateNoWindow = true;
                    using (Process killer = Process.Start(psi))
                    {
                        if (killer != null) killer.WaitForExit(4000);
                    }
                }
            }
            catch { }
            try { if (!proc.HasExited) proc.Kill(); } catch { }
        }

        public static bool TryLaunch(string fileName, string arguments, bool shellExecute)
        {
            try
            {
                ProcessStartInfo psi = new ProcessStartInfo();
                psi.FileName = fileName;
                if (arguments != null) psi.Arguments = arguments;
                psi.UseShellExecute = shellExecute;
                Process.Start(psi);
                return true;
            }
            catch { return false; }
        }
    }

    internal sealed class AppLayout
    {
        public string RootDir = "";
        public string PythonConsoleExe = "";
        public string PythonWindowExe = "";
        public string LaunchAppPath = "";
        public string BootstrapPs1Path = "";
        public string ReleaseManifestPath = "";
        public string DataDir = "";
        public bool IsPackaged = false;

        public bool PythonExists
        {
            get { return !string.IsNullOrEmpty(PythonConsoleExe) && File.Exists(PythonConsoleExe); }
        }

        public bool NeedsFirstRunSetup
        {
            get
            {
                return IsPackaged
                    && !PythonExists
                    && File.Exists(LaunchAppPath)
                    && File.Exists(BootstrapPs1Path);
            }
        }

        public string PrefsPath
        {
            get { return Path.Combine(DataDir, "runtime", "launcher_prefs.json"); }
        }

        public static AppLayout Detect(string dataDirOverride)
        {
            AppLayout layout = new AppLayout();
            string exeDir = Path.GetDirectoryName(Application.ExecutablePath);
            if (string.IsNullOrEmpty(exeDir)) exeDir = Environment.CurrentDirectory;
            layout.RootDir = exeDir;

            string packagedPython = Path.Combine(exeDir, "runtime", "python");
            string packagedLaunch = Path.Combine(exeDir, "runtime", "app", "launch_app.py");
            string devPython = Path.Combine(exeDir, "python_embeded");
            string devLaunch = Path.Combine(exeDir, "scripts", "launch_app.py");
            string devData = Path.Combine(exeDir, "data");

            if (File.Exists(packagedLaunch) || Directory.Exists(packagedPython))
            {
                layout.IsPackaged = true;
                layout.PythonConsoleExe = Path.Combine(packagedPython, "python.exe");
                layout.PythonWindowExe = Path.Combine(packagedPython, "pythonw.exe");
                layout.LaunchAppPath = packagedLaunch;
                layout.BootstrapPs1Path = Path.Combine(exeDir, "runtime", "app", "bootstrap_portable.ps1");
                layout.ReleaseManifestPath = Path.Combine(exeDir, "runtime", "app", "release_manifest.json");
            }
            else
            {
                layout.IsPackaged = false;
                if (!Directory.Exists(devPython))
                {
                    string repoParent = Path.GetDirectoryName(exeDir);
                    if (!string.IsNullOrEmpty(repoParent)
                        && File.Exists(Path.Combine(repoParent, "AGENTS.md"))
                        && Directory.Exists(Path.Combine(repoParent, "workspace")))
                    {
                        string workspaceRoot = Path.Combine(repoParent, "workspace");
                        string workspacePython = Path.Combine(workspaceRoot, "python_embeded");
                        if (Directory.Exists(workspacePython))
                        {
                            devPython = workspacePython;
                            devData = Path.Combine(workspaceRoot, "data");
                        }
                    }
                }
                layout.PythonConsoleExe = Path.Combine(devPython, "python.exe");
                layout.PythonWindowExe = Path.Combine(devPython, "pythonw.exe");
                layout.LaunchAppPath = devLaunch;
                layout.BootstrapPs1Path = Path.Combine(exeDir, "scripts", "bootstrap_portable.ps1");
                layout.ReleaseManifestPath = Path.Combine(exeDir, "release_manifest.json");
            }
            if (!File.Exists(layout.PythonWindowExe)) layout.PythonWindowExe = layout.PythonConsoleExe;

            if (!string.IsNullOrEmpty(dataDirOverride))
            {
                string expanded = dataDirOverride.Trim();
                if (!Path.IsPathRooted(expanded)) expanded = Path.Combine(exeDir, expanded);
                layout.DataDir = Path.GetFullPath(expanded);
            }
            else
            {
                layout.DataDir = layout.IsPackaged ? Path.Combine(exeDir, "data") : devData;
            }
            return layout;
        }
    }

    internal sealed class LauncherPrefs
    {
        public string MirrorMode = "auto";
        public bool SkipModelPrompt = false;
        public bool MirrorModeExplicit = false;

        public static string NormalizeMirror(string value)
        {
            string normalized = (value ?? "").Trim().ToLowerInvariant();
            if (normalized == "cn" || normalized == "global" || normalized == "auto") return normalized;
            return "auto";
        }

        public static LauncherPrefs Load(string path)
        {
            LauncherPrefs prefs = new LauncherPrefs();
            try
            {
                if (File.Exists(path))
                {
                    string text = File.ReadAllText(path, Encoding.UTF8);
                    Match modeMatch = Regex.Match(text, "\"mirror_mode\"\\s*:\\s*\"([^\"]*)\"");
                    if (modeMatch.Success)
                    {
                        string rawMode = modeMatch.Groups[1].Value.Trim().ToLowerInvariant();
                        if (rawMode == "cn" || rawMode == "global" || rawMode == "auto")
                        {
                            prefs.MirrorMode = rawMode;
                            prefs.MirrorModeExplicit = true;
                        }
                    }
                    Match skipMatch = Regex.Match(text, "\"skip_model_prompt\"\\s*:\\s*(true|false)");
                    if (skipMatch.Success) prefs.SkipModelPrompt = skipMatch.Groups[1].Value == "true";
                }
            }
            catch { }
            return prefs;
        }

        private static void LogError(string prefsPath, string message)
        {
            try
            {
                string runtimeDir = Path.GetDirectoryName(prefsPath);
                string dataDir = string.IsNullOrEmpty(runtimeDir) ? null : Path.GetDirectoryName(runtimeDir);
                if (string.IsNullOrEmpty(dataDir)) return;
                string logDir = Path.Combine(dataDir, "logs");
                Directory.CreateDirectory(logDir);
                string logPath = Path.Combine(logDir, "launcher.log");
                string line = "[" +
                    DateTime.UtcNow.ToString("yyyy-MM-dd HH:mm:ss", CultureInfo.InvariantCulture) +
                    " UTC] prefs: " + message + Environment.NewLine;
                File.AppendAllText(logPath, line, new UTF8Encoding(false));
            }
            catch { }
        }

        public bool Save(string path)
        {
            string tmp = null;
            try
            {
                string dir = Path.GetDirectoryName(path);
                if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
                string json = "{\n" +
                    "  \"schema\": 1,\n" +
                    "  \"mirror_mode\": \"" + NormalizeMirror(MirrorMode) + "\",\n" +
                    "  \"skip_model_prompt\": " + (SkipModelPrompt ? "true" : "false") + "\n" +
                    "}\n";
                tmp = path + ".tmp." +
                    Process.GetCurrentProcess().Id.ToString(CultureInfo.InvariantCulture) + "." +
                    Guid.NewGuid().ToString("N");
                File.WriteAllText(tmp, json, new UTF8Encoding(false));
                if (File.Exists(path))
                {
                    try
                    {
                        File.Replace(tmp, path, null, true);
                        tmp = null;
                    }
                    catch (PlatformNotSupportedException)
                    {
                        File.Copy(tmp, path, true);
                        File.Delete(tmp);
                        tmp = null;
                    }
                    catch (IOException)
                    {
                        File.Copy(tmp, path, true);
                        File.Delete(tmp);
                        tmp = null;
                    }
                    catch (UnauthorizedAccessException)
                    {
                        File.Copy(tmp, path, true);
                        File.Delete(tmp);
                        tmp = null;
                    }
                }
                else
                {
                    File.Move(tmp, path);
                    tmp = null;
                }
                return true;
            }
            catch (Exception ex)
            {
                LogError(path, ex.GetType().Name + ": " + ex.Message);
                return false;
            }
            finally
            {
                if (tmp != null)
                {
                    try { if (File.Exists(tmp)) File.Delete(tmp); } catch { }
                }
            }
        }
    }

    internal static class AppVersion
    {
        public static string Text(AppLayout layout)
        {
            try
            {
                if (File.Exists(layout.ReleaseManifestPath))
                {
                    string text = File.ReadAllText(layout.ReleaseManifestPath, Encoding.UTF8);
                    string version = JsonLite.GetString(text, "version");
                    if (!string.IsNullOrEmpty(version)) return version;
                }
            }
            catch { }
            try
            {
                Version version = Assembly.GetExecutingAssembly().GetName().Version;
                if (version != null)
                {
                    return version.Major.ToString(CultureInfo.InvariantCulture) + "." +
                        version.Minor.ToString(CultureInfo.InvariantCulture) + "." +
                        Math.Max(0, version.Build).ToString(CultureInfo.InvariantCulture);
                }
            }
            catch { }
            return "0.6.2";
        }
    }

    internal static class IconLoader
    {
        public static Icon LoadAppIcon(AppLayout layout)
        {
            string parentDir = Path.GetDirectoryName(layout.RootDir);
            string[] candidates = new string[]
            {
                Path.Combine(layout.RootDir, "runtime", "assets", "openvts-live.ico"),
                Path.Combine(layout.RootDir, "build", "windows", "openvts-live.ico"),
                string.IsNullOrEmpty(parentDir)
                    ? ""
                    : Path.Combine(parentDir, "workspace", "build", "windows", "openvts-live.ico"),
                Path.Combine(layout.RootDir, "packaging", "windows", "assets", "openvts-live.ico")
            };
            foreach (string path in candidates)
            {
                try
                {
                    if (File.Exists(path)) return new Icon(path);
                }
                catch { }
            }
            try
            {
                Icon extracted = Icon.ExtractAssociatedIcon(Application.ExecutablePath);
                if (extracted != null) return extracted;
            }
            catch { }
            return SystemIcons.Application;
        }

        public static Bitmap LoadBitmap(AppLayout layout, int size)
        {
            try
            {
                using (Icon icon = LoadAppIcon(layout))
                {
                    using (Icon sized = new Icon(icon, new Size(size, size)))
                    {
                        return sized.ToBitmap();
                    }
                }
            }
            catch { return null; }
        }
    }

    internal sealed class LauncherOptions
    {
        public bool Manage;
        public bool ConsoleMode;
        public bool NoVts;
        public bool SkipModels;
        public bool ReplaceExisting;
        public bool AbortIfRunning;
        public bool HasSmokeExitMs;
        public int SmokeExitMs;
        public string DataDir;
        public string VtsProfile;
        public string MirrorMode;
        public bool WantsHelp;
        public List<string> OriginalArgs = new List<string>();
        public List<string> PassthroughActions = new List<string>();

        private static readonly HashSet<string> ActionFlags = new HashSet<string>
        {
            "--check", "--probe-ready", "--maintain", "--download-models",
            "--check-update", "--download-update", "--model-status", "--set-prefs",
            "--hardware-probe", "--zipvoice-status", "--set-tts-engine"
        };

        public static LauncherOptions Parse(string[] args)
        {
            LauncherOptions options = new LauncherOptions();
            if (args == null) return options;
            for (int i = 0; i < args.Length; i++)
            {
                string raw = args[i];
                options.OriginalArgs.Add(raw);
                string flag = raw;
                string inlineValue = null;
                int eq = raw.IndexOf('=');
                if (eq > 0 && raw.StartsWith("--"))
                {
                    flag = raw.Substring(0, eq);
                    inlineValue = raw.Substring(eq + 1);
                }
                if (flag == "--manage") { options.Manage = true; continue; }
                if (flag == "--console") { options.ConsoleMode = true; continue; }
                if (flag == "--no-vts") { options.NoVts = true; continue; }
                if (flag == "--skip-models") { options.SkipModels = true; continue; }
                if (flag == "--replace-existing") { options.ReplaceExisting = true; continue; }
                if (flag == "--abort-if-running") { options.AbortIfRunning = true; continue; }
                if (flag == "--help" || flag == "-h" || flag == "/?") { options.WantsHelp = true; continue; }
                if (ActionFlags.Contains(flag))
                {
                    options.PassthroughActions.Add(flag);
                    continue;
                }
                if (flag == "--smoke-exit-ms")
                {
                    string value = inlineValue;
                    if (value == null && i + 1 < args.Length) { i++; value = args[i]; options.OriginalArgs.Add(value); }
                    int parsed;
                    if (value != null && int.TryParse(value, NumberStyles.Integer, CultureInfo.InvariantCulture, out parsed) && parsed > 0)
                    {
                        options.HasSmokeExitMs = true;
                        options.SmokeExitMs = parsed;
                    }
                    continue;
                }
                if (flag == "--data-dir")
                {
                    string value = inlineValue;
                    if (value == null && i + 1 < args.Length) { i++; value = args[i]; options.OriginalArgs.Add(value); }
                    if (value != null) options.DataDir = value;
                    continue;
                }
                if (flag == "--vts-profile")
                {
                    string value = inlineValue;
                    if (value == null && i + 1 < args.Length) { i++; value = args[i]; options.OriginalArgs.Add(value); }
                    if (value == "ios" || value == "vbridger") options.VtsProfile = value;
                    continue;
                }
                if (flag == "--mirror-mode")
                {
                    string value = inlineValue;
                    if (value == null && i + 1 < args.Length) { i++; value = args[i]; options.OriginalArgs.Add(value); }
                    if (value != null) options.MirrorMode = LauncherPrefs.NormalizeMirror(value);
                    continue;
                }
            }
            return options;
        }
    }

    internal sealed class ChildResult
    {
        public int ExitCode;
        public string StdOut = "";
        public string StdErr = "";
        public bool TimedOut;
    }

    internal sealed class CheckResult
    {
        public bool Ok;
        public bool AllReady;
        public bool MaintenanceNeeded;
        public string PythonVersion;
        public string PythonPath;
        public string Layout;
        public string MissingModules;
    }

    internal sealed class ModelStatusResult
    {
        public bool Ok;
        public bool AllReady;
        public bool TtsReady;
        public bool SttReady;
        public bool VadReady;
        public string TtsStatusZh = "未下载";
        public string SttStatusZh = "未下载";
        public string SummaryZh = "";
        public long InstalledBytes;
        public long MissingDownloadBytes;
        public string RawJson = "";
    }

    internal sealed class HardwareProbeResult
    {
        public bool Ok;
        public string BestGpuName = "";
        public int BestGpuVramMb;
        public bool BestGpuDiscrete;
        public int CpuCores;
        public int RamMb;
        public string RecommendedTier = "low";
        public string RecommendationText = "";
        public string TtsEngine = "low";
        public bool ZipVoiceReady;
        public int ZipVoiceDownloadMb = 162;
        public string LicenseNotice = "OpenVoice V2 预训练权重仅限非商用";
        public string RawJson = "";
    }

    internal static class ChildCommands
    {
        public static ProcessStartInfo CreatePsi(
            AppLayout layout,
            string exePath,
            IEnumerable<string> args,
            string mirrorMode,
            bool redirect,
            string readyEventName,
            string hideEventName)
        {
            ProcessStartInfo psi = new ProcessStartInfo();
            psi.FileName = exePath;
            psi.Arguments = ProcessUtil.JoinArgs(args);
            psi.WorkingDirectory = layout.RootDir;
            psi.UseShellExecute = false;
            psi.CreateNoWindow = true;
            psi.RedirectStandardOutput = redirect;
            psi.RedirectStandardError = redirect;
            psi.RedirectStandardInput = false;
            if (redirect)
            {
                psi.StandardOutputEncoding = Encoding.UTF8;
                psi.StandardErrorEncoding = Encoding.UTF8;
            }
            psi.EnvironmentVariables["OPENVTS_APP_ROOT"] = layout.RootDir;
            if (layout.IsPackaged) psi.EnvironmentVariables["OPENVTS_PACKAGED"] = "1";
            psi.EnvironmentVariables["OPENVTS_MIRROR_MODE"] = LauncherPrefs.NormalizeMirror(mirrorMode);
            if (!string.IsNullOrEmpty(readyEventName)) psi.EnvironmentVariables["OPENVTS_READY_EVENT"] = readyEventName;
            else psi.EnvironmentVariables.Remove("OPENVTS_READY_EVENT");
            if (!string.IsNullOrEmpty(hideEventName)) psi.EnvironmentVariables["OPENVTS_HIDE_SPLASH_EVENT"] = hideEventName;
            else psi.EnvironmentVariables.Remove("OPENVTS_HIDE_SPLASH_EVENT");
            return psi;
        }

        public static ProcessStartInfo CreateConsolePsi(
            AppLayout layout,
            IEnumerable<string> args,
            string mirrorMode)
        {
            return CreatePsi(layout, layout.PythonConsoleExe, args, mirrorMode, true, null, null);
        }

        public static ProcessStartInfo CreateGuiPsi(
            AppLayout layout,
            LauncherOptions options,
            string mirrorMode,
            bool useWindowExe,
            string readyEventName,
            string hideEventName)
        {
            List<string> args = new List<string>();
            args.Add(layout.LaunchAppPath);
            if (options.NoVts) args.Add("--no-vts");
            if (options.ReplaceExisting) args.Add("--replace-existing");
            if (options.AbortIfRunning) args.Add("--abort-if-running");
            if (options.ConsoleMode) args.Add("--console");
            if (options.SkipModels) args.Add("--skip-models");
            if (!string.IsNullOrEmpty(options.VtsProfile)) { args.Add("--vts-profile"); args.Add(options.VtsProfile); }
            if (options.HasSmokeExitMs)
            {
                args.Add("--smoke-exit-ms");
                args.Add(options.SmokeExitMs.ToString(CultureInfo.InvariantCulture));
            }
            args.Add("--data-dir");
            args.Add(layout.DataDir);
            string exe = useWindowExe ? layout.PythonWindowExe : layout.PythonConsoleExe;
            return CreatePsi(layout, exe, args, mirrorMode, false, readyEventName, hideEventName);
        }

        public static ChildResult RunCapture(ProcessStartInfo psi, int timeoutMs)
        {
            ChildResult result = new ChildResult();
            if (string.IsNullOrEmpty(psi.FileName) || !File.Exists(psi.FileName))
            {
                result.ExitCode = -1;
                result.StdErr = "找不到可执行文件：" + psi.FileName;
                return result;
            }
            try
            {
                psi.RedirectStandardOutput = true;
                psi.RedirectStandardError = true;
                psi.StandardOutputEncoding = Encoding.UTF8;
                psi.StandardErrorEncoding = Encoding.UTF8;
                using (Process proc = Process.Start(psi))
                {
                    string stderr = "";
                    Thread errThread = new Thread(delegate()
                    {
                        try { stderr = proc.StandardError.ReadToEnd(); } catch { }
                    });
                    errThread.IsBackground = true;
                    errThread.Start();
                    string stdout = "";
                    try { stdout = proc.StandardOutput.ReadToEnd(); } catch { }
                    if (!proc.WaitForExit(timeoutMs))
                    {
                        result.TimedOut = true;
                        ProcessUtil.KillTree(proc);
                    }
                    errThread.Join(2000);
                    result.StdOut = stdout;
                    result.StdErr = stderr;
                    result.ExitCode = result.TimedOut ? -1 : proc.ExitCode;
                }
            }
            catch (Exception ex)
            {
                result.ExitCode = -1;
                result.StdErr = ex.Message;
            }
            return result;
        }

        public static CheckResult RunCheck(AppLayout layout, string mirrorMode)
        {
            CheckResult check = new CheckResult();
            if (!File.Exists(layout.PythonConsoleExe) || !File.Exists(layout.LaunchAppPath))
            {
                check.Ok = false;
                check.AllReady = false;
                return check;
            }
            List<string> args = new List<string> { layout.LaunchAppPath, "--check", "--data-dir", layout.DataDir };
            ProcessStartInfo psi = CreateConsolePsi(layout, args, mirrorMode);
            ChildResult result = RunCapture(psi, 25000);
            string json = JsonLite.FindJsonLine(result.StdOut);
            if (json == null)
            {
                check.Ok = false;
                check.AllReady = false;
                return check;
            }
            check.Ok = true;
            check.AllReady = JsonLite.GetBool(json, "ready", false);
            check.MaintenanceNeeded = JsonLite.GetBool(json, "maintenance_needed", false);
            check.PythonVersion = JsonLite.GetString(json, "python_version");
            check.PythonPath = JsonLite.GetString(json, "python");
            check.Layout = JsonLite.GetString(json, "layout");
            List<string> missingModules = JsonLite.GetStringArray(json, "missing_modules");
            check.MissingModules = string.Join(", ", missingModules.ToArray());
            return check;
        }

        public static ModelStatusResult RunModelStatus(AppLayout layout, string mirrorMode)
        {
            ModelStatusResult status = new ModelStatusResult();
            if (!File.Exists(layout.PythonConsoleExe) || !File.Exists(layout.LaunchAppPath))
            {
                status.Ok = false;
                return status;
            }
            List<string> args = new List<string>
            {
                layout.LaunchAppPath, "--model-status", "--data-dir", layout.DataDir
            };
            ProcessStartInfo psi = CreateConsolePsi(layout, args, mirrorMode);
            ChildResult result = RunCapture(psi, 25000);
            string json = JsonLite.FindJsonLine(result.StdOut);
            if (json == null)
            {
                status.Ok = false;
                return status;
            }
            status.Ok = true;
            status.RawJson = json;
            status.AllReady = JsonLite.GetBool(json, "all_ready", false);
            status.TtsReady = JsonLite.GetBool(json, "tts_ready", false);
            status.SttReady = JsonLite.GetBool(json, "stt_ready", false);
            status.VadReady = JsonLite.GetBool(json, "vad_ready", false);
            string tts = JsonLite.GetString(json, "tts_status_zh");
            string stt = JsonLite.GetString(json, "stt_status_zh");
            string summary = JsonLite.GetString(json, "summary_zh");
            if (!string.IsNullOrEmpty(tts)) status.TtsStatusZh = tts;
            if (!string.IsNullOrEmpty(stt)) status.SttStatusZh = stt;
            if (!string.IsNullOrEmpty(summary)) status.SummaryZh = summary;
            status.InstalledBytes = (long)JsonLite.GetNumber(json, "installed_bytes", 0);
            status.MissingDownloadBytes = (long)JsonLite.GetNumber(json, "missing_download_bytes", 0);
            return status;
        }

        public static HardwareProbeResult RunHardwareProbe(AppLayout layout, string mirrorMode)
        {
            HardwareProbeResult probe = new HardwareProbeResult();
            if (!File.Exists(layout.PythonConsoleExe) || !File.Exists(layout.LaunchAppPath))
            {
                probe.Ok = false;
                return probe;
            }
            List<string> args = new List<string>
            {
                layout.LaunchAppPath, "--hardware-probe", "--data-dir", layout.DataDir
            };
            ProcessStartInfo psi = CreateConsolePsi(layout, args, mirrorMode);
            ChildResult result = RunCapture(psi, 20000);
            string json = JsonLite.FindJsonLine(result.StdOut);
            if (json == null)
            {
                probe.Ok = false;
                return probe;
            }
            string status = JsonLite.GetString(json, "status");
            if (status == "error")
            {
                probe.Ok = false;
                return probe;
            }
            probe.Ok = true;
            probe.RawJson = json;
            probe.CpuCores = (int)JsonLite.GetNumber(json, "cpu_cores", 0);
            probe.RamMb = (int)JsonLite.GetNumber(json, "ram_mb", 0);
            string tier = JsonLite.GetString(json, "recommended_tier");
            if (!string.IsNullOrEmpty(tier)) probe.RecommendedTier = tier;
            string rec = JsonLite.GetString(json, "recommendation_text");
            if (!string.IsNullOrEmpty(rec)) probe.RecommendationText = rec;
            string engine = JsonLite.GetString(json, "tts_engine");
            if (!string.IsNullOrEmpty(engine)) probe.TtsEngine = engine;
            int dlMb = (int)JsonLite.GetNumber(json, "zipvoice_download_mb", 162);
            if (dlMb > 0) probe.ZipVoiceDownloadMb = dlMb;

            string bestGpuObj = JsonLite.GetObject(json, "best_gpu");
            if (!string.IsNullOrEmpty(bestGpuObj))
            {
                string gpuName = JsonLite.GetString(bestGpuObj, "name");
                if (!string.IsNullOrEmpty(gpuName)) probe.BestGpuName = gpuName;
                probe.BestGpuVramMb = (int)JsonLite.GetNumber(bestGpuObj, "dedicated_vram_mb", 0);
                probe.BestGpuDiscrete = JsonLite.GetBool(bestGpuObj, "is_discrete", false);
            }

            string zvObj = JsonLite.GetObject(json, "zipvoice_status");
            if (!string.IsNullOrEmpty(zvObj))
            {
                probe.ZipVoiceReady = JsonLite.GetBool(zvObj, "ready", false);
                string lic = JsonLite.GetString(zvObj, "license_notice");
                if (!string.IsNullOrEmpty(lic)) probe.LicenseNotice = lic;
            }
            return probe;
        }
    }

    internal sealed class RoundedButton : Button
    {
        public bool Accent;
        public int CornerRadius = 8;
        private bool hovered;
        private bool pressed;

        public RoundedButton()
        {
            SetStyle(ControlStyles.UserPaint | ControlStyles.AllPaintingInWmPaint |
                ControlStyles.OptimizedDoubleBuffer | ControlStyles.ResizeRedraw |
                ControlStyles.SupportsTransparentBackColor, true);
            FlatStyle = FlatStyle.Flat;
            FlatAppearance.BorderSize = 0;
            BackColor = Color.Transparent;
            Cursor = Cursors.Hand;
            Font = Theme.Font(9.5f, FontStyle.Regular);
            Height = 36;
            TabStop = false;
        }

        protected override void OnMouseEnter(EventArgs e) { hovered = true; Invalidate(); base.OnMouseEnter(e); }
        protected override void OnMouseLeave(EventArgs e) { hovered = false; pressed = false; Invalidate(); base.OnMouseLeave(e); }
        protected override void OnMouseDown(MouseEventArgs mevent) { pressed = true; Invalidate(); base.OnMouseDown(mevent); }
        protected override void OnMouseUp(MouseEventArgs mevent) { pressed = false; Invalidate(); base.OnMouseUp(mevent); }
        protected override void OnEnabledChanged(EventArgs e) { Invalidate(); base.OnEnabledChanged(e); }

        protected override void OnPaint(PaintEventArgs pevent)
        {
            Graphics g = pevent.Graphics;
            g.SmoothingMode = SmoothingMode.AntiAlias;
            Color parentBg = Parent != null ? Parent.BackColor : Color.White;
            g.Clear(parentBg);
            Rectangle rect = new Rectangle(0, 0, Width - 1, Height - 1);
            Color fill;
            Color textColor;
            if (!Enabled)
            {
                fill = Color.FromArgb(234, 238, 244);
                textColor = Color.FromArgb(158, 166, 178);
            }
            else if (Accent)
            {
                fill = pressed ? Color.FromArgb(0, 84, 160) : (hovered ? Theme.AccentHover : Theme.Accent);
                textColor = Color.White;
            }
            else
            {
                fill = pressed ? Color.FromArgb(220, 226, 235) : (hovered ? Color.FromArgb(236, 240, 246) : Color.FromArgb(243, 245, 249));
                textColor = Theme.TextPrimary;
            }
            using (GraphicsPath path = Theme.RoundedRect(rect, CornerRadius))
            using (SolidBrush brush = new SolidBrush(fill))
            {
                g.FillPath(brush, path);
            }
            TextRenderer.DrawText(g, Text, Font, rect, textColor,
                TextFormatFlags.HorizontalCenter | TextFormatFlags.VerticalCenter |
                TextFormatFlags.EndEllipsis | TextFormatFlags.NoPrefix);
        }
    }

    internal sealed class TitleButton : Control
    {
        public bool DangerOnHover;
        private bool hovered;

        public TitleButton()
        {
            SetStyle(ControlStyles.UserPaint | ControlStyles.AllPaintingInWmPaint |
                ControlStyles.OptimizedDoubleBuffer | ControlStyles.ResizeRedraw |
                ControlStyles.SupportsTransparentBackColor, true);
            Size = new Size(32, 32);
            Cursor = Cursors.Hand;
            Font = Theme.Font(11f, FontStyle.Regular);
            BackColor = Color.Transparent;
        }

        protected override void OnMouseEnter(EventArgs e) { hovered = true; Invalidate(); base.OnMouseEnter(e); }
        protected override void OnMouseLeave(EventArgs e) { hovered = false; Invalidate(); base.OnMouseLeave(e); }

        protected override void OnPaint(PaintEventArgs e)
        {
            Graphics g = e.Graphics;
            g.SmoothingMode = SmoothingMode.AntiAlias;
            g.Clear(Parent != null ? Parent.BackColor : Color.White);
            if (hovered)
            {
                using (GraphicsPath path = Theme.RoundedRect(new Rectangle(0, 0, Width - 1, Height - 1), 6))
                using (SolidBrush brush = new SolidBrush(DangerOnHover ? Color.FromArgb(253, 232, 232) : Color.FromArgb(236, 240, 246)))
                {
                    g.FillPath(brush, path);
                }
            }
            Color textColor = hovered && DangerOnHover ? Theme.DangerColor : Theme.TextSecondary;
            TextRenderer.DrawText(g, Text, Font, new Rectangle(0, 0, Width, Height), textColor,
                TextFormatFlags.HorizontalCenter | TextFormatFlags.VerticalCenter | TextFormatFlags.NoPrefix);
        }
    }

    internal sealed class FluentProgressBar : Control
    {
        private double value;
        private bool indeterminate;
        private int offset;
        private readonly Timer timer;
        public Color BarColor = Theme.Accent;

        public FluentProgressBar()
        {
            SetStyle(ControlStyles.UserPaint | ControlStyles.AllPaintingInWmPaint |
                ControlStyles.OptimizedDoubleBuffer | ControlStyles.ResizeRedraw |
                ControlStyles.SupportsTransparentBackColor, true);
            Height = 8;
            BackColor = Color.Transparent;
            timer = new Timer();
            timer.Interval = 30;
            timer.Tick += delegate { offset = (offset + 10) % 240; Invalidate(); };
        }

        public double Value
        {
            get { return value; }
            set
            {
                double next = Math.Max(0.0, Math.Min(100.0, value));
                if (Math.Abs(next - this.value) > 0.001) { this.value = next; Invalidate(); }
            }
        }

        public bool Indeterminate
        {
            get { return indeterminate; }
            set
            {
                if (indeterminate == value) return;
                indeterminate = value;
                if (value) timer.Start(); else timer.Stop();
                Invalidate();
            }
        }

        protected override void Dispose(bool disposing)
        {
            if (disposing) timer.Dispose();
            base.Dispose(disposing);
        }

        protected override void OnPaint(PaintEventArgs e)
        {
            Graphics g = e.Graphics;
            g.SmoothingMode = SmoothingMode.AntiAlias;
            g.Clear(Parent != null ? Parent.BackColor : Color.White);
            using (GraphicsPath track = Theme.RoundedRect(new Rectangle(0, 0, Width, Height), Height / 2))
            using (SolidBrush trackBrush = new SolidBrush(Theme.TrackColor))
            {
                g.FillPath(trackBrush, track);
            }
            if (indeterminate)
            {
                int pillWidth = Math.Max(Height * 3, Width / 4);
                int travel = Math.Max(1, Width - pillWidth);
                int x = (int)((offset / 240.0) * travel);
                if (x + pillWidth > Width) x = Math.Max(0, Width - pillWidth);
                using (GraphicsPath path = Theme.RoundedRect(new Rectangle(x, 0, pillWidth, Height), Height / 2))
                using (SolidBrush brush = new SolidBrush(BarColor))
                {
                    g.FillPath(brush, path);
                }
            }
            else if (value > 0)
            {
                int fillWidth = Math.Max(Height, (int)Math.Round(Width * value / 100.0));
                if (fillWidth > Width) fillWidth = Width;
                using (GraphicsPath path = Theme.RoundedRect(new Rectangle(0, 0, fillWidth, Height), Height / 2))
                using (SolidBrush brush = new SolidBrush(BarColor))
                {
                    g.FillPath(brush, path);
                }
            }
        }
    }

    internal sealed class CardPanel : Panel
    {
        public CardPanel()
        {
            DoubleBuffered = true;
            BackColor = Color.White;
            SetStyle(ControlStyles.ResizeRedraw, true);
        }

        protected override void OnPaint(PaintEventArgs e)
        {
            e.Graphics.SmoothingMode = SmoothingMode.AntiAlias;
            Color parentBg = Parent != null ? Parent.BackColor : Theme.WindowBg;
            e.Graphics.Clear(parentBg);
            Rectangle rect = new Rectangle(0, 0, Width - 1, Height - 1);
            using (GraphicsPath path = Theme.RoundedRect(rect, 12))
            using (SolidBrush brush = new SolidBrush(Color.White))
            using (Pen pen = new Pen(Theme.BorderColor, 1f))
            {
                e.Graphics.FillPath(brush, path);
                e.Graphics.DrawPath(pen, path);
            }
        }
    }

    internal class FluentForm : Form
    {
        protected int CornerRadius = 14;

        public FluentForm()
        {
            FormBorderStyle = FormBorderStyle.None;
            StartPosition = FormStartPosition.CenterScreen;
            AutoScaleMode = AutoScaleMode.Dpi;
            AutoScaleDimensions = new SizeF(96F, 96F);
            BackColor = Theme.WindowBg;
            DoubleBuffered = true;
            SetStyle(ControlStyles.ResizeRedraw, true);
            Font = Theme.Font(9.5f, FontStyle.Regular);
        }

        protected override CreateParams CreateParams
        {
            get
            {
                CreateParams cp = base.CreateParams;
                cp.ClassStyle |= 0x00020000;
                return cp;
            }
        }

        protected override void OnResize(EventArgs e)
        {
            base.OnResize(e);
            if (CornerRadius > 0 && Width > 0 && Height > 0)
            {
                using (GraphicsPath path = Theme.RoundedRect(new Rectangle(0, 0, Width, Height), CornerRadius))
                {
                    Region = new Region(path);
                }
            }
        }

        protected override void OnPaint(PaintEventArgs e)
        {
            base.OnPaint(e);
            using (GraphicsPath path = Theme.RoundedRect(new Rectangle(0, 0, Width - 1, Height - 1), CornerRadius))
            using (Pen pen = new Pen(Theme.BorderColor, 1f))
            {
                e.Graphics.SmoothingMode = SmoothingMode.AntiAlias;
                e.Graphics.DrawPath(pen, path);
            }
        }

        protected void EnableDrag(Control target)
        {
            target.MouseDown += delegate(object sender, MouseEventArgs e)
            {
                if (e.Button == MouseButtons.Left)
                {
                    NativeMethods.ReleaseCapture();
                    NativeMethods.SendMessage(Handle, 0xA1, (IntPtr)0x2, IntPtr.Zero);
                }
            };
        }
    }

    internal sealed class SplashForm : FluentForm
    {
        private readonly AppLayout layout;
        private readonly LauncherOptions options;
        private readonly LauncherPrefs prefs;
        private readonly string mirrorMode;
        private readonly Label lblStatus;
        private readonly Label lblDetail;
        private readonly FluentProgressBar progress;
        private readonly Timer pollTimer;
        private Process child;
        private EventWaitHandle readyEvent;
        private EventWaitHandle hideEvent;
        private DateTime launchStartedAt;
        private int state;
        private bool closingByCode;

        public ManagerMode PendingManagerMode = ManagerMode.None;
        public int ExitCode = 0;

        public SplashForm(AppLayout layout, LauncherOptions options, LauncherPrefs prefs, string mirrorMode)
        {
            this.layout = layout;
            this.options = options;
            this.prefs = prefs;
            this.mirrorMode = mirrorMode;
            CornerRadius = 16;
            ClientSize = new Size(420, 216);
            BackColor = Color.White;
            ShowInTaskbar = false;
            TopMost = true;
            Text = "OpenVTS-Live";

            PictureBox iconBox = new PictureBox();
            iconBox.Size = new Size(52, 52);
            iconBox.Location = new Point(28, 26);
            iconBox.SizeMode = PictureBoxSizeMode.Zoom;
            iconBox.BackColor = Color.White;
            Bitmap bitmap = IconLoader.LoadBitmap(layout, 64);
            if (bitmap != null) iconBox.Image = bitmap;
            Controls.Add(iconBox);
            EnableDrag(iconBox);

            Label title = new Label();
            title.Text = "OpenVTS-Live";
            title.Font = Theme.Font(17f, FontStyle.Bold);
            title.ForeColor = Theme.TextPrimary;
            title.BackColor = Color.White;
            title.AutoSize = true;
            title.Location = new Point(92, 26);
            Controls.Add(title);
            EnableDrag(title);

            Label version = new Label();
            version.Text = "v" + AppVersion.Text(layout);
            version.Font = Theme.Font(9f, FontStyle.Regular);
            version.ForeColor = Theme.TextSecondary;
            version.BackColor = Color.White;
            version.AutoSize = true;
            version.Location = new Point(94, 58);
            Controls.Add(version);
            EnableDrag(version);

            TitleButton closeButton = new TitleButton();
            closeButton.Text = "×";
            closeButton.DangerOnHover = true;
            closeButton.Size = new Size(28, 28);
            closeButton.Location = new Point(382, 12);
            closeButton.Click += delegate { Close(); };
            Controls.Add(closeButton);

            lblStatus = new Label();
            lblStatus.Text = "正在准备启动...";
            lblStatus.Font = Theme.Font(10.5f, FontStyle.Regular);
            lblStatus.ForeColor = Theme.TextPrimary;
            lblStatus.BackColor = Color.White;
            lblStatus.AutoEllipsis = true;
            lblStatus.Location = new Point(28, 118);
            lblStatus.Size = new Size(364, 24);
            Controls.Add(lblStatus);

            lblDetail = new Label();
            lblDetail.Text = "";
            lblDetail.Font = Theme.Font(8.5f, FontStyle.Regular);
            lblDetail.ForeColor = Theme.TextSecondary;
            lblDetail.BackColor = Color.White;
            lblDetail.AutoEllipsis = true;
            lblDetail.Location = new Point(28, 146);
            lblDetail.Size = new Size(364, 18);
            Controls.Add(lblDetail);

            progress = new FluentProgressBar();
            progress.Location = new Point(28, 180);
            progress.Size = new Size(364, 6);
            progress.Indeterminate = true;
            Controls.Add(progress);

            pollTimer = new Timer();
            pollTimer.Interval = 100;
            pollTimer.Tick += OnPoll;
        }

        protected override void OnShown(EventArgs e)
        {
            base.OnShown(e);
            if (!layout.PythonExists || !File.Exists(layout.LaunchAppPath))
            {
                TransitionToManager(ManagerMode.AutoRepair);
                return;
            }
            StartWorker(CheckFlow);
        }

        private void StartWorker(ThreadStart action)
        {
            Thread thread = new Thread(action);
            thread.IsBackground = true;
            thread.Start();
        }

        private void InvokeSafe(Action action)
        {
            if (IsDisposed) return;
            try { if (IsHandleCreated) BeginInvoke(action); } catch { }
        }

        private void CheckFlow()
        {
            CheckResult check = ChildCommands.RunCheck(layout, mirrorMode);
            InvokeSafe(delegate { AfterCheck(check); });
        }

        private void AfterCheck(CheckResult check)
        {
            if (state != 0 || IsDisposed) return;
            if (!check.AllReady)
            {
                TransitionToManager(ManagerMode.AutoRepair);
                return;
            }
            if (options.SkipModels || options.HasSmokeExitMs || prefs.SkipModelPrompt)
            {
                BeginLaunch();
                return;
            }
            SetStatus("正在检查语音模型...", "检查本地模型状态", -1);
            StartWorker(delegate()
            {
                ModelStatusResult status = ChildCommands.RunModelStatus(layout, mirrorMode);
                InvokeSafe(delegate()
                {
                    if (state != 0 || IsDisposed) return;
                    if (status.Ok && status.AllReady) BeginLaunch();
                    else TransitionToManager(ManagerMode.MissingModelsPrompt);
                });
            });
        }

        private void SetStatus(string message, string detail, double percent)
        {
            if (message != null) lblStatus.Text = message;
            if (detail != null) lblDetail.Text = detail;
            if (percent < 0) progress.Indeterminate = true;
            else
            {
                progress.Indeterminate = false;
                progress.Value = percent;
            }
        }

        private void TransitionToManager(ManagerMode mode)
        {
            if (closingByCode) return;
            closingByCode = true;
            PendingManagerMode = mode;
            ExitCode = 0;
            Close();
        }

        private void BeginLaunch()
        {
            if (state != 0 || closingByCode) return;
            state = 1;
            SetStatus("正在启动 OpenVTS-Live...", "", -1);
            try
            {
                string readyName = Environment.GetEnvironmentVariable("OPENVTS_READY_EVENT");
                if (string.IsNullOrEmpty(readyName))
                {
                    readyName = "Local\\OpenVTS_Live_Ready_" + Process.GetCurrentProcess().Id.ToString(CultureInfo.InvariantCulture) + "_" + Guid.NewGuid().ToString("N");
                }
                string hideName = "Local\\OpenVTS_Live_Hide_" + Process.GetCurrentProcess().Id.ToString(CultureInfo.InvariantCulture) + "_" + Guid.NewGuid().ToString("N");
                readyEvent = new EventWaitHandle(false, EventResetMode.ManualReset, readyName);
                hideEvent = new EventWaitHandle(false, EventResetMode.ManualReset, hideName);
                if (options.ConsoleMode) NativeMethods.AttachConsole();
                bool useWindowExe = !options.ConsoleMode;
                ProcessStartInfo psi = ChildCommands.CreateGuiPsi(layout, options, mirrorMode, useWindowExe, readyName, hideName);
                child = Process.Start(psi);
                launchStartedAt = DateTime.UtcNow;
                if (options.ConsoleMode) Visible = false;
                pollTimer.Start();
            }
            catch (Exception ex)
            {
                ExitCode = 1;
                if (!options.HasSmokeExitMs)
                {
                    MessageBox.Show("无法启动 OpenVTS-Live：\n" + ex.Message, "OpenVTS-Live", MessageBoxButtons.OK, MessageBoxIcon.Error);
                }
                TransitionToManager(ManagerMode.None);
            }
        }

        private void OnPoll(object sender, EventArgs e)
        {
            if (state != 1 || child == null) return;
            if (hideEvent != null && hideEvent.WaitOne(0) && Visible)
            {
                Visible = false;
            }
            bool ready = readyEvent != null && readyEvent.WaitOne(0);
            bool exited = false;
            int exitCode = 0;
            try
            {
                exited = child.HasExited;
                if (exited) exitCode = child.ExitCode;
            }
            catch { }
            if (exited)
            {
                pollTimer.Stop();
                state = 2;
                if (options.HasSmokeExitMs || !ready)
                {
                    ExitCode = exitCode;
                    if (!options.HasSmokeExitMs && exitCode != 0)
                    {
                        DialogResult choice = MessageBox.Show(
                            "OpenVTS-Live 未能正常启动。\n请查看日志：data\\logs\\launch.log\n可点击「是」打开日志目录查看详情，或重新运行启动器检查运行环境。",
                            "OpenVTS-Live 启动失败",
                            MessageBoxButtons.YesNo,
                            MessageBoxIcon.Error);
                        if (choice == DialogResult.Yes)
                        {
                            try
                            {
                                string logDir = Path.Combine(layout.DataDir, "logs");
                                if (Directory.Exists(logDir))
                                {
                                    Process.Start("explorer.exe", logDir);
                                }
                            }
                            catch { }
                        }
                    }
                }
                closingByCode = true;
                Close();
                return;
            }
            if (ready)
            {
                if (options.HasSmokeExitMs)
                {
                    SetStatus("已启动 OpenVTS-Live", "", 100);
                    return;
                }
                pollTimer.Stop();
                state = 2;
                ExitCode = 0;
                closingByCode = true;
                Close();
                return;
            }
            double elapsed = (DateTime.UtcNow - launchStartedAt).TotalSeconds;
            if (elapsed > 90.0 && !options.HasSmokeExitMs)
            {
                pollTimer.Stop();
                state = 2;
                ExitCode = 0;
                closingByCode = true;
                Close();
            }
        }

        protected override void OnFormClosing(FormClosingEventArgs e)
        {
            base.OnFormClosing(e);
            if (!closingByCode && state == 1 && child != null)
            {
                ProcessUtil.KillTree(child);
            }
        }

        protected override void OnFormClosed(FormClosedEventArgs e)
        {
            try { pollTimer.Stop(); pollTimer.Dispose(); } catch { }
            if (child != null)
            {
                try { child.Dispose(); } catch { }
                child = null;
            }
            if (readyEvent != null) { try { readyEvent.Dispose(); } catch { } }
            if (hideEvent != null) { try { hideEvent.Dispose(); } catch { } }
            base.OnFormClosed(e);
        }
    }

    internal sealed class FirstRunSetupForm : FluentForm
    {
        private readonly AppLayout layout;
        private readonly LauncherOptions options;
        private readonly LauncherPrefs prefs;
        private readonly string mirrorMode;

        private readonly Label lblHeadline;
        private readonly Label lblDetail;
        private readonly Label lblFooter;
        private readonly FluentProgressBar progress;
        private readonly RoundedButton btnRetry;
        private readonly RoundedButton btnClose;

        private Process taskProcess;
        private readonly object taskLock = new object();
        private bool closingByCode;
        private bool running;
        private string lastErrorLine = "";

        public int ExitCode = 0;

        public FirstRunSetupForm(
            AppLayout layout,
            LauncherOptions options,
            LauncherPrefs prefs,
            string mirrorMode)
        {
            this.layout = layout;
            this.options = options;
            this.prefs = prefs;
            this.mirrorMode = LauncherPrefs.NormalizeMirror(mirrorMode);
            CornerRadius = 16;
            BackColor = Theme.WindowBg;
            ShowInTaskbar = true;
            Text = "OpenVTS-Live 首次运行准备";
            try { Icon = IconLoader.LoadAppIcon(layout); } catch { }
            ClientSize = new Size(540, 300);

            PictureBox iconBox = new PictureBox();
            iconBox.Size = new Size(40, 40);
            iconBox.Location = new Point(22, 16);
            iconBox.SizeMode = PictureBoxSizeMode.Zoom;
            iconBox.BackColor = Theme.WindowBg;
            Bitmap bitmap = IconLoader.LoadBitmap(layout, 64);
            if (bitmap != null) iconBox.Image = bitmap;
            Controls.Add(iconBox);
            EnableDrag(iconBox);

            Label title = MakeLabel(
                "OpenVTS-Live 首次运行准备",
                13.5f,
                FontStyle.Bold,
                Theme.TextPrimary,
                Theme.WindowBg);
            title.AutoSize = true;
            title.Location = new Point(74, 14);
            Controls.Add(title);
            EnableDrag(title);

            Label version = MakeLabel(
                "v" + AppVersion.Text(layout),
                8.5f,
                FontStyle.Regular,
                Theme.TextSecondary,
                Theme.WindowBg);
            version.AutoSize = true;
            version.Location = new Point(76, 42);
            Controls.Add(version);
            EnableDrag(version);

            TitleButton closeButton = new TitleButton();
            closeButton.Text = "×";
            closeButton.DangerOnHover = true;
            closeButton.Size = new Size(32, 32);
            closeButton.Location = new Point(494, 14);
            closeButton.Click += delegate { Close(); };
            Controls.Add(closeButton);

            CardPanel card = new CardPanel();
            card.Location = new Point(20, 76);
            card.Size = new Size(500, 156);

            Label intro = MakeLabel(
                "这是第一次启动，需要联网准备运行环境：\r\n自动从国内镜像下载运行环境（约 100–120 MB），只需一次，之后启动即可秒开。\r\n请保持网络连接，耐心等待几分钟。",
                9.5f,
                FontStyle.Regular,
                Theme.TextPrimary,
                Color.White);
            intro.Location = new Point(20, 14);
            intro.Size = new Size(460, 62);
            card.Controls.Add(intro);

            lblHeadline = MakeLabel(
                "正在准备运行环境...",
                10.5f,
                FontStyle.Bold,
                Theme.TextPrimary,
                Color.White);
            lblHeadline.Location = new Point(20, 82);
            lblHeadline.Size = new Size(460, 22);
            card.Controls.Add(lblHeadline);

            lblDetail = MakeLabel(
                "",
                8.8f,
                FontStyle.Regular,
                Theme.TextSecondary,
                Color.White);
            lblDetail.Location = new Point(20, 106);
            lblDetail.Size = new Size(460, 18);
            card.Controls.Add(lblDetail);

            progress = new FluentProgressBar();
            progress.Location = new Point(20, 132);
            progress.Size = new Size(460, 6);
            progress.Indeterminate = true;
            card.Controls.Add(progress);

            Controls.Add(card);

            lblFooter = MakeLabel(
                "首次准备通常需要几分钟，请勿关闭此窗口。",
                8.8f,
                FontStyle.Regular,
                Theme.TextSecondary,
                Theme.WindowBg);
            lblFooter.Location = new Point(24, 244);
            lblFooter.Size = new Size(290, 40);
            Controls.Add(lblFooter);

            btnRetry = new RoundedButton();
            btnRetry.Text = "重试";
            btnRetry.Accent = true;
            btnRetry.Size = new Size(92, 40);
            btnRetry.Location = new Point(336, 246);
            btnRetry.Visible = false;
            btnRetry.Click += delegate { StartBootstrap(); };
            Controls.Add(btnRetry);

            btnClose = new RoundedButton();
            btnClose.Text = "取消";
            btnClose.Size = new Size(84, 40);
            btnClose.Location = new Point(436, 246);
            btnClose.Click += delegate { Close(); };
            Controls.Add(btnClose);
        }

        private static Label MakeLabel(
            string text,
            float size,
            FontStyle style,
            Color color,
            Color backColor)
        {
            Label label = new Label();
            label.Text = text;
            label.Font = Theme.Font(size, style);
            label.ForeColor = color;
            label.BackColor = backColor;
            label.AutoSize = false;
            label.AutoEllipsis = true;
            return label;
        }

        protected override void OnShown(EventArgs e)
        {
            base.OnShown(e);
            StartBootstrap();
        }

        private void InvokeSafe(Action action)
        {
            if (IsDisposed) return;
            try { if (IsHandleCreated) BeginInvoke(action); } catch { }
        }

        private void StartBootstrap()
        {
            if (running || closingByCode) return;
            if (!File.Exists(layout.BootstrapPs1Path))
            {
                ShowFailure("找不到运行环境准备脚本，请重新安装 OpenVTS-Live。");
                return;
            }
            running = true;
            lastErrorLine = "";
            btnRetry.Visible = false;
            btnRetry.Enabled = false;
            btnClose.Text = "取消";
            progress.Indeterminate = true;
            progress.Value = 0;
            lblHeadline.ForeColor = Theme.TextPrimary;
            lblHeadline.Text = "正在准备运行环境...";
            lblDetail.Text = "即将开始下载，请保持网络连接";
            lblFooter.ForeColor = Theme.TextSecondary;
            lblFooter.Text = "首次准备通常需要几分钟，请勿关闭此窗口。";

            ProcessStartInfo psi = new ProcessStartInfo();
            psi.FileName = "powershell.exe";
            psi.Arguments = "-NoProfile -NonInteractive -ExecutionPolicy Bypass -WindowStyle Hidden -File "
                + ProcessUtil.QuoteArg(layout.BootstrapPs1Path);
            psi.WorkingDirectory = layout.RootDir;
            psi.UseShellExecute = false;
            psi.CreateNoWindow = true;
            psi.RedirectStandardOutput = true;
            psi.RedirectStandardError = true;
            psi.StandardOutputEncoding = Encoding.UTF8;
            psi.StandardErrorEncoding = Encoding.UTF8;
            psi.EnvironmentVariables["OPENVTS_APP_ROOT"] = layout.RootDir;
            psi.EnvironmentVariables["OPENVTS_MIRROR_MODE"] = mirrorMode;
            if (layout.IsPackaged) psi.EnvironmentVariables["OPENVTS_PACKAGED"] = "1";

            Thread thread = new Thread(delegate()
            {
                int exitCode = -1;
                try
                {
                    using (Process proc = Process.Start(psi))
                    {
                        if (proc == null)
                        {
                            exitCode = -1;
                        }
                        else
                        {
                            lock (taskLock) { taskProcess = proc; }
                            Thread errThread = new Thread(delegate()
                            {
                                try
                                {
                                    string errLine;
                                    while ((errLine = proc.StandardError.ReadLine()) != null)
                                    {
                                        string captured = errLine.Trim();
                                        if (captured.Length == 0) continue;
                                        if (captured.StartsWith("#< CLIXML", StringComparison.Ordinal)) continue;
                                        InvokeSafe(delegate { lastErrorLine = captured; });
                                    }
                                }
                                catch { }
                            });
                            errThread.IsBackground = true;
                            errThread.Start();
                            try
                            {
                                string line;
                                while ((line = proc.StandardOutput.ReadLine()) != null)
                                {
                                    string captured = line;
                                    InvokeSafe(delegate { HandleBootstrapLine(captured); });
                                }
                            }
                            catch { }
                            proc.WaitForExit();
                            errThread.Join(2000);
                            exitCode = proc.ExitCode;
                        }
                    }
                }
                catch (Exception ex)
                {
                    lastErrorLine = ex.Message;
                    exitCode = -1;
                }
                finally
                {
                    lock (taskLock) { taskProcess = null; }
                }

                bool ready = false;
                if (exitCode == 0 && File.Exists(layout.PythonConsoleExe))
                {
                    CheckResult check = ChildCommands.RunCheck(layout, mirrorMode);
                    ready = check != null && check.AllReady;
                }
                int finalCode = exitCode;
                InvokeSafe(delegate { FinishBootstrap(finalCode, ready); });
            });
            thread.IsBackground = true;
            thread.Start();
        }

        private void HandleBootstrapLine(string line)
        {
            if (string.IsNullOrEmpty(line)) return;
            string trimmed = line.Trim();
            if (trimmed.Length == 0) return;
            if (trimmed.IndexOf("[1/4]", StringComparison.Ordinal) >= 0)
            {
                progress.Indeterminate = false;
                progress.Value = 10;
                lblHeadline.Text = "正在检查运行环境...";
                lblDetail.Text = "确认本机运行组件状态";
            }
            else if (trimmed.IndexOf("[2/4]", StringComparison.Ordinal) >= 0)
            {
                progress.Indeterminate = false;
                progress.Value = 25;
                lblHeadline.Text = "正在下载运行环境（约 100–120 MB）...";
                lblDetail.Text = "自动选择可用的国内镜像，请保持网络连接";
            }
            else if (trimmed.IndexOf("[3/4]", StringComparison.Ordinal) >= 0)
            {
                progress.Indeterminate = false;
                progress.Value = 55;
                lblHeadline.Text = "正在配置运行环境...";
                lblDetail.Text = "安装基础组件，请稍候";
            }
            else if (trimmed.IndexOf("[4/4]", StringComparison.Ordinal) >= 0)
            {
                progress.Indeterminate = false;
                progress.Value = 72;
                lblHeadline.Text = "正在安装运行依赖（首次可能需要几分钟）...";
                lblDetail.Text = "正在从国内镜像下载并安装所需组件";
            }
            else if (trimmed.IndexOf("正在尝试下载", StringComparison.Ordinal) >= 0)
            {
                lblDetail.Text = "正在从镜像下载，某个源较慢会自动切换下一个";
            }
            else if (trimmed.IndexOf("正在安装 pip", StringComparison.Ordinal) >= 0
                || trimmed.IndexOf("正在准备运行依赖", StringComparison.Ordinal) >= 0)
            {
                lblDetail.Text = "正在安装所需组件，请稍候";
            }
            else if (trimmed.IndexOf("已就绪", StringComparison.Ordinal) >= 0)
            {
                lblDetail.Text = Theme.Truncate(trimmed, 44);
            }
        }

        private void FinishBootstrap(int code, bool ready)
        {
            running = false;
            if (closingByCode) return;
            if (ready)
            {
                progress.Indeterminate = false;
                progress.Value = 100;
                lblHeadline.ForeColor = Theme.SuccessColor;
                lblHeadline.Text = "运行环境已就绪，正在启动 OpenVTS-Live...";
                lblDetail.Text = "后续启动将直接打开软件";
                lblFooter.ForeColor = Theme.SuccessColor;
                lblFooter.Text = "准备完成。";
                LaunchAppAndClose();
                return;
            }
            if (code == 0)
            {
                ShowFailure("运行环境自检未通过，请点击「重试」。");
            }
            else
            {
                ShowFailure("运行环境准备未完成，请检查网络连接后点击「重试」。");
            }
        }

        private void ShowFailure(string message)
        {
            running = false;
            progress.Indeterminate = false;
            progress.Value = 0;
            lblHeadline.ForeColor = Theme.DangerColor;
            lblHeadline.Text = "运行环境准备未完成";
            lblDetail.Text = Theme.Truncate(message, 56);
            lblFooter.ForeColor = Theme.DangerColor;
            string footer = message;
            if (!string.IsNullOrEmpty(lastErrorLine))
            {
                footer = message + " " + "详细信息：" + lastErrorLine;
            }
            lblFooter.Text = Theme.Truncate(footer, 120);
            btnRetry.Visible = true;
            btnRetry.Enabled = true;
            btnClose.Text = "退出";
        }

        private void LaunchAppAndClose()
        {
            try
            {
                ProcessStartInfo psi = ChildCommands.CreateGuiPsi(
                    layout,
                    options,
                    mirrorMode,
                    true,
                    null,
                    null);
                Process.Start(psi);
                ExitCode = 0;
                closingByCode = true;
                Close();
            }
            catch (Exception ex)
            {
                ShowFailure("无法启动 OpenVTS-Live：" + ex.Message);
            }
        }

        protected override void OnFormClosing(FormClosingEventArgs e)
        {
            base.OnFormClosing(e);
            if (!closingByCode && running)
            {
                Process proc;
                lock (taskLock) { proc = taskProcess; }
                if (proc != null) ProcessUtil.KillTree(proc);
            }
        }

        protected override void OnFormClosed(FormClosedEventArgs e)
        {
            closingByCode = true;
            Process proc;
            lock (taskLock)
            {
                proc = taskProcess;
                taskProcess = null;
            }
            if (proc != null) ProcessUtil.KillTree(proc);
            base.OnFormClosed(e);
        }
    }

    internal enum ManagerMode
    {
        None,
        Manage,
        MissingModelsPrompt,
        AutoRepair
    }

    internal sealed class ManagerForm : FluentForm
    {
        private static readonly string[] MirrorLabels = new string[]
        {
            "自动选择最快源 (auto)",
            "国内镜像优先 (cn)",
            "官方直连优先 (global)"
        };
        private static readonly string[] MirrorValues = new string[] { "auto", "cn", "global" };

        private AppLayout layout;
        private LauncherOptions options;
        private LauncherPrefs prefs;
        private ManagerMode mode;
        private string mirrorMode;

        private CardPanel cardPrompt;
        private Label lblPromptDesc;
        private RoundedButton btnPromptDownload;
        private RoundedButton btnPromptSkip;
        private CheckBox chkSkipPrompt;

        private CardPanel cardMirror;
        private ComboBox cmbMirror;

        private CardPanel cardUpdate;
        private Label lblUpdateStatus;
        private Label lblUpdateNotes;
        private RoundedButton btnCheckUpdate;
        private RoundedButton btnInstallUpdate;
        private FluentProgressBar progressUpdate;

        private CardPanel cardRuntime;
        private Label lblRuntimeStatus;
        private Label lblRuntimeDetail;
        private RoundedButton btnRepair;
        private FluentProgressBar progressRuntime;

        private CardPanel cardModels;
        private Label lblTtsStatus;
        private Label lblSttStatus;
        private Label lblTaskDetail;
        private RoundedButton btnDownloadModels;
        private RoundedButton btnCancelTask;
        private FluentProgressBar progressModels;

        private CardPanel cardHardware;
        private Label lblHardwareSummary;
        private Label lblHardwareRec;
        private Label lblVoiceTierStatus;
        private Label lblZipVoiceDetail;
        private RoundedButton btnDownloadZipVoice;
        private RoundedButton btnSwitchKokoro;
        private RoundedButton btnRefreshHardware;
        private FluentProgressBar progressZipVoice;
        private HardwareProbeResult lastHardwareProbe;
        private bool hardwareProbeInFlight;

        private Label lblFooterStatus;
        private RoundedButton btnStartApp;
        private RoundedButton btnClose;

        private Process taskProcess;
        private Thread taskThread;
        private string currentTaskKind;
        private bool lastUpdateAvailable;
        private bool taskWasCancelled;
        private bool lastTaskWasCheckOnly;
        private bool zipVoiceLastCheckReady;
        private bool closingByCode;
        private readonly object taskLock = new object();
        private volatile bool formClosing = false;

        public int ExitCode = 0;

        public ManagerForm(
            AppLayout layout,
            LauncherOptions options,
            LauncherPrefs prefs,
            string mirrorMode,
            ManagerMode mode)
        {
            this.layout = layout;
            this.options = options;
            this.prefs = prefs;
            this.mirrorMode = LauncherPrefs.NormalizeMirror(mirrorMode);
            this.mode = mode;
            CornerRadius = 14;
            BackColor = Theme.WindowBg;
            ShowInTaskbar = true;
            Text = "OpenVTS-Live 环境管理";
            try { Icon = IconLoader.LoadAppIcon(layout); } catch { }

            BuildHeader();
            cardPrompt = BuildPromptCard();
            cardMirror = BuildMirrorCard();
            cardUpdate = BuildUpdateCard();
            cardRuntime = BuildRuntimeCard();
            cardModels = BuildModelsCard();
            cardHardware = BuildHardwareCard();
            lblFooterStatus = BuildFooter();
            ApplyModeLayout();
        }

        private int ScaleX(int value)
        {
            return value;
        }

        private Label MakeLabel(string text, float size, FontStyle style, Color color, Color backColor)
        {
            Label label = new Label();
            label.Text = text;
            label.Font = Theme.Font(size, style);
            label.ForeColor = color;
            label.BackColor = backColor;
            label.AutoSize = false;
            label.AutoEllipsis = true;
            return label;
        }

        private void BuildHeader()
        {
            PictureBox iconBox = new PictureBox();
            iconBox.Size = new Size(40, 40);
            iconBox.Location = new Point(22, 16);
            iconBox.SizeMode = PictureBoxSizeMode.Zoom;
            iconBox.BackColor = Theme.WindowBg;
            Bitmap bitmap = IconLoader.LoadBitmap(layout, 64);
            if (bitmap != null) iconBox.Image = bitmap;
            Controls.Add(iconBox);
            EnableDrag(iconBox);

            Label title = MakeLabel("OpenVTS-Live 环境管理", 14f, FontStyle.Bold, Theme.TextPrimary, Theme.WindowBg);
            title.AutoSize = true;
            title.Location = new Point(74, 14);
            Controls.Add(title);
            EnableDrag(title);

            Label version = MakeLabel("v" + AppVersion.Text(layout), 8.5f, FontStyle.Regular, Theme.TextSecondary, Theme.WindowBg);
            version.AutoSize = true;
            version.Location = new Point(76, 42);
            Controls.Add(version);
            EnableDrag(version);

            TitleButton closeButton = new TitleButton();
            closeButton.Text = "×";
            closeButton.DangerOnHover = true;
            closeButton.Size = new Size(32, 32);
            closeButton.Location = new Point(630, 14);
            closeButton.Click += delegate { Close(); };
            Controls.Add(closeButton);

            if (mode == ManagerMode.Manage)
            {
                TitleButton minButton = new TitleButton();
                minButton.Text = "—";
                minButton.Size = new Size(32, 32);
                minButton.Location = new Point(596, 14);
                minButton.Click += delegate { WindowState = FormWindowState.Minimized; };
                Controls.Add(minButton);
            }
        }

        private CardPanel BuildPromptCard()
        {
            CardPanel card = new CardPanel();
            card.Location = new Point(20, 66);
            card.Size = new Size(640, 160);

            Label title = MakeLabel("语音模型还没准备好", 11.5f, FontStyle.Bold, Theme.TextPrimary, Color.White);
            title.Location = new Point(20, 12);
            title.Size = new Size(600, 22);
            card.Controls.Add(title);

            lblPromptDesc = MakeLabel(
                "下载后可获得自然的说话声音和听音识别能力。推荐现在下载，自动选择最快的镜像源。",
                9.2f, FontStyle.Regular, Theme.TextSecondary, Color.White);
            lblPromptDesc.Location = new Point(20, 40);
            lblPromptDesc.Size = new Size(600, 20);
            card.Controls.Add(lblPromptDesc);

            btnPromptDownload = new RoundedButton();
            btnPromptDownload.Text = "下载语音模型（推荐，自动选最快镜像）";
            btnPromptDownload.Accent = true;
            btnPromptDownload.Location = new Point(20, 72);
            btnPromptDownload.Size = new Size(300, 36);
            btnPromptDownload.Click += delegate { StartModelDownload(); };
            card.Controls.Add(btnPromptDownload);

            btnPromptSkip = new RoundedButton();
            btnPromptSkip.Text = "暂不下载，直接进入";
            btnPromptSkip.Location = new Point(330, 72);
            btnPromptSkip.Size = new Size(160, 36);
            btnPromptSkip.Click += delegate { SkipModelsAndLaunch(); };
            card.Controls.Add(btnPromptSkip);

            chkSkipPrompt = new CheckBox();
            chkSkipPrompt.Text = "下次不再提示";
            chkSkipPrompt.Font = Theme.Font(9f, FontStyle.Regular);
            chkSkipPrompt.ForeColor = Theme.TextSecondary;
            chkSkipPrompt.BackColor = Color.White;
            chkSkipPrompt.AutoSize = true;
            chkSkipPrompt.Location = new Point(20, 120);
            card.Controls.Add(chkSkipPrompt);

            Controls.Add(card);
            return card;
        }

        private CardPanel BuildMirrorCard()
        {
            CardPanel card = new CardPanel();
            card.Location = new Point(20, 66);
            card.Size = new Size(640, 70);

            Label title = MakeLabel("下载镜像", 10f, FontStyle.Bold, Theme.TextPrimary, Color.White);
            title.Location = new Point(20, 8);
            title.Size = new Size(600, 18);
            card.Controls.Add(title);

            cmbMirror = new ComboBox();
            cmbMirror.DropDownStyle = ComboBoxStyle.DropDownList;
            cmbMirror.FlatStyle = FlatStyle.Flat;
            cmbMirror.Font = Theme.Font(9.2f, FontStyle.Regular);
            cmbMirror.BackColor = Color.White;
            cmbMirror.Location = new Point(20, 32);
            cmbMirror.Size = new Size(250, 28);
            cmbMirror.Items.AddRange(new object[] { MirrorLabels[0], MirrorLabels[1], MirrorLabels[2] });
            cmbMirror.SelectedIndex = Math.Max(0, Array.IndexOf(MirrorValues, mirrorMode));
            cmbMirror.SelectedIndexChanged += OnMirrorChanged;
            card.Controls.Add(cmbMirror);

            Label hint = MakeLabel(
                "自动模式会先检测网络，再优先使用更快的下载源；切换后立即生效。",
                8.5f, FontStyle.Regular, Theme.TextSecondary, Color.White);
            hint.Location = new Point(284, 30);
            hint.Size = new Size(336, 32);
            card.Controls.Add(hint);

            Controls.Add(card);
            return card;
        }

        private CardPanel BuildUpdateCard()
        {
            CardPanel card = new CardPanel();
            card.Location = new Point(20, 144);
            card.Size = new Size(640, 108);

            Label title = MakeLabel("软件更新", 10f, FontStyle.Bold, Theme.TextPrimary, Color.White);
            title.Location = new Point(20, 8);
            title.Size = new Size(600, 18);
            card.Controls.Add(title);

            lblUpdateStatus = MakeLabel("点击「检查更新」查看是否有新版本", 9.0f, FontStyle.Regular, Theme.TextPrimary, Color.White);
            lblUpdateStatus.Location = new Point(20, 29);
            lblUpdateStatus.Size = new Size(600, 19);
            card.Controls.Add(lblUpdateStatus);

            lblUpdateNotes = MakeLabel("", 8.2f, FontStyle.Regular, Theme.TextSecondary, Color.White);
            lblUpdateNotes.Location = new Point(20, 49);
            lblUpdateNotes.Size = new Size(600, 17);
            lblUpdateNotes.Visible = false;
            card.Controls.Add(lblUpdateNotes);

            btnCheckUpdate = new RoundedButton();
            btnCheckUpdate.Text = "检查更新";
            btnCheckUpdate.Font = Theme.Font(9f, FontStyle.Regular);
            btnCheckUpdate.Location = new Point(20, 68);
            btnCheckUpdate.Size = new Size(118, 30);
            btnCheckUpdate.Click += delegate { StartUpdateCheck(); };
            card.Controls.Add(btnCheckUpdate);

            btnInstallUpdate = new RoundedButton();
            btnInstallUpdate.Text = "下载并安装更新";
            btnInstallUpdate.Font = Theme.Font(9f, FontStyle.Regular);
            btnInstallUpdate.Accent = true;
            btnInstallUpdate.Location = new Point(148, 68);
            btnInstallUpdate.Size = new Size(156, 30);
            btnInstallUpdate.Enabled = false;
            btnInstallUpdate.Click += delegate { StartUpdateDownload(); };
            card.Controls.Add(btnInstallUpdate);

            progressUpdate = new FluentProgressBar();
            progressUpdate.Location = new Point(318, 79);
            progressUpdate.Size = new Size(302, 8);
            progressUpdate.Visible = false;
            card.Controls.Add(progressUpdate);

            Controls.Add(card);
            return card;
        }

        private CardPanel BuildRuntimeCard()
        {
            CardPanel card = new CardPanel();
            card.Location = new Point(20, 260);
            card.Size = new Size(640, 94);

            Label title = MakeLabel("运行环境", 10f, FontStyle.Bold, Theme.TextPrimary, Color.White);
            title.Location = new Point(20, 8);
            title.Size = new Size(600, 18);
            card.Controls.Add(title);

            lblRuntimeStatus = MakeLabel("正在检测运行环境...", 9.0f, FontStyle.Regular, Theme.TextPrimary, Color.White);
            lblRuntimeStatus.Location = new Point(20, 30);
            lblRuntimeStatus.Size = new Size(600, 19);
            card.Controls.Add(lblRuntimeStatus);

            btnRepair = new RoundedButton();
            btnRepair.Text = "检查/修复依赖";
            btnRepair.Font = Theme.Font(9f, FontStyle.Regular);
            btnRepair.Location = new Point(20, 54);
            btnRepair.Size = new Size(144, 30);
            btnRepair.Click += delegate { StartMaintenance(IsAutoLaunchMode()); };
            card.Controls.Add(btnRepair);

            lblRuntimeDetail = MakeLabel("", 8.3f, FontStyle.Regular, Theme.TextSecondary, Color.White);
            lblRuntimeDetail.Location = new Point(178, 55);
            lblRuntimeDetail.Size = new Size(442, 18);
            card.Controls.Add(lblRuntimeDetail);

            progressRuntime = new FluentProgressBar();
            progressRuntime.Location = new Point(178, 76);
            progressRuntime.Size = new Size(442, 6);
            progressRuntime.Visible = false;
            card.Controls.Add(progressRuntime);

            Controls.Add(card);
            return card;
        }

        private CardPanel BuildModelsCard()
        {
            CardPanel card = new CardPanel();
            card.Location = new Point(20, 362);
            card.Size = new Size(640, 118);

            Label title = MakeLabel("本地语音模型（基础档）", 10f, FontStyle.Bold, Theme.TextPrimary, Color.White);
            title.Location = new Point(20, 8);
            title.Size = new Size(600, 18);
            card.Controls.Add(title);

            lblTtsStatus = MakeLabel("语音合成 (OpenVoice V2)：检测中...", 9.0f, FontStyle.Regular, Theme.TextPrimary, Color.White);
            lblTtsStatus.Location = new Point(20, 29);
            lblTtsStatus.Size = new Size(600, 19);
            card.Controls.Add(lblTtsStatus);

            lblSttStatus = MakeLabel("听音识别 (SenseVoice + Silero VAD)：检测中...", 9.0f, FontStyle.Regular, Theme.TextPrimary, Color.White);
            lblSttStatus.Location = new Point(20, 49);
            lblSttStatus.Size = new Size(600, 19);
            card.Controls.Add(lblSttStatus);

            btnDownloadModels = new RoundedButton();
            btnDownloadModels.Text = "下载/补全语音模型";
            btnDownloadModels.Font = Theme.Font(9f, FontStyle.Regular);
            btnDownloadModels.Accent = true;
            btnDownloadModels.Location = new Point(20, 72);
            btnDownloadModels.Size = new Size(168, 30);
            btnDownloadModels.Click += delegate { StartModelDownload(); };
            card.Controls.Add(btnDownloadModels);

            lblTaskDetail = MakeLabel("", 8.3f, FontStyle.Regular, Theme.TextSecondary, Color.White);
            lblTaskDetail.Location = new Point(200, 78);
            lblTaskDetail.Size = new Size(420, 18);
            card.Controls.Add(lblTaskDetail);

            progressModels = new FluentProgressBar();
            progressModels.Location = new Point(20, 106);
            progressModels.Size = new Size(600, 6);
            progressModels.Visible = false;
            card.Controls.Add(progressModels);

            Controls.Add(card);
            return card;
        }

        private CardPanel BuildHardwareCard()
        {
            CardPanel card = new CardPanel();
            card.Location = new Point(20, 488);
            card.Size = new Size(640, 166);

            Label title = MakeLabel("硬件检测与语音档位", 10f, FontStyle.Bold, Theme.TextPrimary, Color.White);
            title.Location = new Point(20, 8);
            title.Size = new Size(600, 18);
            card.Controls.Add(title);

            lblHardwareSummary = MakeLabel("正在检测显卡、CPU 与内存...", 8.8f, FontStyle.Regular, Theme.TextPrimary, Color.White);
            lblHardwareSummary.Location = new Point(20, 28);
            lblHardwareSummary.Size = new Size(600, 18);
            card.Controls.Add(lblHardwareSummary);

            lblHardwareRec = MakeLabel("检测完成后将显示本地语音档位建议（不会自动下载可选模型）。", 8.2f, FontStyle.Regular, Theme.TextSecondary, Color.White);
            lblHardwareRec.Location = new Point(20, 48);
            lblHardwareRec.Size = new Size(600, 30);
            card.Controls.Add(lblHardwareRec);

            lblVoiceTierStatus = MakeLabel("当前档位：低档（OpenVoice V2 + MeloTTS，默认）· 中档 / 高档：未接入", 8.6f, FontStyle.Regular, Theme.TextPrimary, Color.White);
            lblVoiceTierStatus.Location = new Point(20, 80);
            lblVoiceTierStatus.Size = new Size(600, 18);
            card.Controls.Add(lblVoiceTierStatus);

            btnDownloadZipVoice = new RoundedButton();
            btnDownloadZipVoice.Text = "安装 / 检查 OpenVoice V2 + MeloTTS";
            btnDownloadZipVoice.Font = Theme.Font(8.5f, FontStyle.Regular);
            btnDownloadZipVoice.Accent = true;
            btnDownloadZipVoice.Location = new Point(20, 102);
            btnDownloadZipVoice.Size = new Size(312, 30);
            btnDownloadZipVoice.Click += delegate { OnDownloadOrEnableZipVoice(); };
            card.Controls.Add(btnDownloadZipVoice);

            btnSwitchKokoro = new RoundedButton();
            btnSwitchKokoro.Text = "使用默认低档";
            btnSwitchKokoro.Font = Theme.Font(8.5f, FontStyle.Regular);
            btnSwitchKokoro.Location = new Point(342, 102);
            btnSwitchKokoro.Size = new Size(198, 30);
            btnSwitchKokoro.Click += delegate { SwitchTtsEngine("low"); };
            card.Controls.Add(btnSwitchKokoro);

            btnRefreshHardware = new RoundedButton();
            btnRefreshHardware.Text = "重测";
            btnRefreshHardware.Font = Theme.Font(8.5f, FontStyle.Regular);
            btnRefreshHardware.Location = new Point(550, 102);
            btnRefreshHardware.Size = new Size(70, 30);
            btnRefreshHardware.Click += delegate { RefreshHardwareStatus(null); };
            card.Controls.Add(btnRefreshHardware);

            lblZipVoiceDetail = MakeLabel(
                "许可提示：OpenVoice V2 预训练权重仅限非商用；统一单 Python 3.11.9 运行。",
                8.0f, FontStyle.Regular, Theme.WarningColor, Color.White);
            lblZipVoiceDetail.Location = new Point(20, 136);
            lblZipVoiceDetail.Size = new Size(600, 17);
            card.Controls.Add(lblZipVoiceDetail);

            progressZipVoice = new FluentProgressBar();
            progressZipVoice.Location = new Point(20, 155);
            progressZipVoice.Size = new Size(600, 6);
            progressZipVoice.Visible = false;
            card.Controls.Add(progressZipVoice);

            Controls.Add(card);
            return card;
        }

        private Label BuildFooter()
        {
            Label footer = MakeLabel("", 8.6f, FontStyle.Regular, Theme.TextSecondary, Theme.WindowBg);
            footer.Location = new Point(24, 0);
            footer.Size = new Size(320, 20);
            Controls.Add(footer);

            btnCancelTask = new RoundedButton();
            btnCancelTask.Text = "取消";
            btnCancelTask.Font = Theme.Font(9f, FontStyle.Regular);
            btnCancelTask.Size = new Size(76, 34);
            btnCancelTask.Visible = false;
            btnCancelTask.Click += delegate { CancelCurrentTask(); };
            Controls.Add(btnCancelTask);

            btnStartApp = new RoundedButton();
            btnStartApp.Text = "启动 OpenVTS-Live";
            btnStartApp.Font = Theme.Font(9.2f, FontStyle.Regular);
            btnStartApp.Accent = true;
            btnStartApp.Size = new Size(170, 36);
            btnStartApp.Click += delegate { LaunchAppAndClose(); };
            Controls.Add(btnStartApp);

            btnClose = new RoundedButton();
            btnClose.Text = "关闭";
            btnClose.Font = Theme.Font(9.2f, FontStyle.Regular);
            btnClose.Size = new Size(84, 36);
            btnClose.Click += delegate { Close(); };
            Controls.Add(btnClose);
            return footer;
        }

        private bool IsAutoLaunchMode()
        {
            return mode == ManagerMode.AutoRepair || mode == ManagerMode.MissingModelsPrompt;
        }

        private void ApplyModeLayout()
        {
            bool showPrompt = mode == ManagerMode.MissingModelsPrompt;
            bool showMirror = true;
            bool showUpdate = mode == ManagerMode.Manage;
            bool showRuntime = mode != ManagerMode.MissingModelsPrompt;
            bool showHardware = mode == ManagerMode.Manage;
            bool showStart = mode == ManagerMode.Manage;

            cardPrompt.Visible = showPrompt;
            cardMirror.Visible = showMirror;
            cardUpdate.Visible = showUpdate;
            cardRuntime.Visible = showRuntime;
            cardHardware.Visible = showHardware;

            int y = 66;
            if (showPrompt) { cardPrompt.Location = new Point(20, y); y += cardPrompt.Height + 8; }
            if (showMirror) { cardMirror.Location = new Point(20, y); y += cardMirror.Height + 8; }
            if (showUpdate) { cardUpdate.Location = new Point(20, y); y += cardUpdate.Height + 8; }
            if (showRuntime) { cardRuntime.Location = new Point(20, y); y += cardRuntime.Height + 8; }
            cardModels.Location = new Point(20, y);
            y += cardModels.Height + 8;
            if (showHardware) { cardHardware.Location = new Point(20, y); y += cardHardware.Height + 12; }
            else { y += 6; }

            int buttonY = y;
            int cancelX;
            int statusRight;
            if (showStart)
            {
                btnStartApp.Visible = true;
                btnStartApp.Location = new Point(396, buttonY);
                btnClose.Visible = true;
                btnClose.Location = new Point(576, buttonY);
                cancelX = 310;
                statusRight = cancelX - 12;
            }
            else
            {
                btnStartApp.Visible = false;
                btnClose.Text = showPrompt ? "退出程序" : "关闭";
                btnClose.Visible = true;
                btnClose.Location = new Point(576, buttonY);
                cancelX = 490;
                statusRight = cancelX - 12;
            }
            btnCancelTask.Location = new Point(cancelX, buttonY + 1);
            lblFooterStatus.Location = new Point(24, buttonY + 8);
            lblFooterStatus.Size = new Size(Math.Max(80, statusRight - 24), 20);
            ClientSize = new Size(680, buttonY + 48);
        }

        private void OnMirrorChanged(object sender, EventArgs e)
        {
            int index = cmbMirror.SelectedIndex;
            if (index < 0 || index >= MirrorValues.Length) return;
            mirrorMode = MirrorValues[index];
            prefs.MirrorMode = mirrorMode;
            prefs.MirrorModeExplicit = true;
            prefs.Save(layout.PrefsPath);
            SetFooter("已切换为「" + MirrorLabels[index] + "」，后续下载将使用该镜像源。");
        }

        private void SetFooter(string message)
        {
            lblFooterStatus.Text = message ?? "";
        }

        private void InvokeSafe(Action action)
        {
            if (IsDisposed) return;
            try { if (IsHandleCreated) BeginInvoke(action); } catch { }
        }

        protected override void OnShown(EventArgs e)
        {
            base.OnShown(e);
            RefreshRuntimeStatus(null);
            RefreshModelStatus(null);
            if (mode == ManagerMode.Manage)
            {
                RefreshHardwareStatus(null);
            }
            if (mode == ManagerMode.AutoRepair)
            {
                StartMaintenance(true);
            }
        }

        private void SkipModelsAndLaunch()
        {
            if (chkSkipPrompt.Checked)
            {
                prefs.SkipModelPrompt = true;
                prefs.Save(layout.PrefsPath);
            }
            LaunchAppAndClose();
        }

        private void LaunchAppAndClose()
        {
            try
            {
                ProcessStartInfo psi = ChildCommands.CreateGuiPsi(layout, options, mirrorMode, true, null, null);
                Process.Start(psi);
                ExitCode = 0;
                closingByCode = true;
                Close();
            }
            catch (Exception ex)
            {
                MessageBox.Show(this, "无法启动 OpenVTS-Live：\n" + ex.Message, "OpenVTS-Live", MessageBoxButtons.OK, MessageBoxIcon.Error);
            }
        }

        private void RefreshRuntimeStatus(Action<CheckResult> callback)
        {
            Thread thread = new Thread(delegate()
            {
                CheckResult check = ChildCommands.RunCheck(layout, mirrorMode);
                InvokeSafe(delegate()
                {
                    UpdateRuntimeLabels(check);
                    if (callback != null) callback(check);
                });
            });
            thread.IsBackground = true;
            thread.Start();
        }

        private void UpdateRuntimeLabels(CheckResult check)
        {
            if (check != null && check.AllReady)
            {
                string version = string.IsNullOrEmpty(check.PythonVersion) ? "3.11.9" : check.PythonVersion;
                lblRuntimeStatus.Text = "便携版 Python " + version + " · 运行依赖已就绪";
                lblRuntimeStatus.ForeColor = Theme.TextPrimary;
                return;
            }
            if (!layout.PythonExists)
            {
                lblRuntimeStatus.Text = layout.IsPackaged
                    ? "尚未准备运行环境，点击「检查/修复依赖」自动下载（约 100–120 MB，只需一次）"
                    : "尚未准备便携版 Python，点击「检查/修复依赖」自动安装";
                lblRuntimeStatus.ForeColor = Theme.WarningColor;
                return;
            }
            lblRuntimeStatus.Text = "运行环境尚未就绪，点击「检查/修复依赖」自动补全";
            lblRuntimeStatus.ForeColor = Theme.WarningColor;
        }

        private void RefreshModelStatus(Action<ModelStatusResult> callback)
        {
            Thread thread = new Thread(delegate()
            {
                ModelStatusResult status = ChildCommands.RunModelStatus(layout, mirrorMode);
                InvokeSafe(delegate()
                {
                    UpdateModelLabels(status);
                    if (callback != null) callback(status);
                });
            });
            thread.IsBackground = true;
            thread.Start();
        }

        private void UpdateModelLabels(ModelStatusResult status)
        {
            if (status == null || !status.Ok)
            {
                lblTtsStatus.Text = "语音合成 (OpenVoice V2)：检测失败";
                lblSttStatus.Text = "听音识别 (SenseVoice + Silero VAD)：检测失败";
                return;
            }
            lblTtsStatus.Text = "语音合成 (OpenVoice V2)：" + (status.TtsReady ? "已就绪" : "尚未安装");
            lblSttStatus.Text = "听音识别 (SenseVoice + Silero VAD)：" + ((status.SttReady && status.VadReady) ? "已就绪" : "未下载");
            lblTtsStatus.ForeColor = status.TtsReady ? Theme.SuccessColor : Theme.TextPrimary;
            lblSttStatus.ForeColor = (status.SttReady && status.VadReady) ? Theme.SuccessColor : Theme.TextPrimary;
            if (status.AllReady)
            {
                if (string.IsNullOrEmpty(lblTaskDetail.Text)) lblTaskDetail.Text = "语音模型已全部就绪";
            }
            else if (status.SttReady && status.VadReady && !status.TtsReady)
            {
                lblTaskDetail.Text = "听音识别已就绪；低档语音引擎尚未安装";
            }
            else
            {
                lblTaskDetail.Text = "待下载约 " + Theme.FormatBytes(status.MissingDownloadBytes);
            }
        }

        private void SetBusy(bool busy, string kind, bool allowCancel)
        {
            currentTaskKind = busy ? kind : null;
            btnCheckUpdate.Enabled = !busy;
            btnInstallUpdate.Enabled = !busy && lastUpdateAvailable;
            btnRepair.Enabled = !busy;
            btnDownloadModels.Enabled = !busy;
            btnPromptDownload.Enabled = !busy;
            btnPromptSkip.Enabled = !busy;
            btnStartApp.Enabled = !busy;
            if (btnDownloadZipVoice != null)
            {
                btnDownloadZipVoice.Enabled = !busy;
            }
            if (btnSwitchKokoro != null)
            {
                string curTier = lastHardwareProbe != null ? (lastHardwareProbe.TtsEngine ?? "low").Trim().ToLowerInvariant() : "low";
                btnSwitchKokoro.Enabled = !busy && curTier != "low";
            }
            if (btnRefreshHardware != null) btnRefreshHardware.Enabled = !busy && !hardwareProbeInFlight;
            btnClose.Enabled = true;
            btnCancelTask.Visible = busy && allowCancel;
            btnCancelTask.Enabled = busy && allowCancel;
        }

        // ------------------------------------------------------------------
        // Hardware probe & optional ZipVoice voice tier
        // ------------------------------------------------------------------

        private static string TtsEngineLabel(string engine)
        {
            string normalized = (engine ?? "low").Trim().ToLowerInvariant();
            if (normalized == "high") return "高档（全功能，未接入）";
            if (normalized == "medium") return "中档（未接入）";
            return "低档（OpenVoice V2 + MeloTTS，默认）";
        }

        private void RefreshHardwareStatus(Action<HardwareProbeResult> callback)
        {
            if (hardwareProbeInFlight || formClosing) return;
            hardwareProbeInFlight = true;
            if (btnRefreshHardware != null) btnRefreshHardware.Enabled = false;
            lblHardwareSummary.Text = "正在检测显卡、CPU 与内存...";
            Thread thread = new Thread(delegate()
            {
                HardwareProbeResult probe = ChildCommands.RunHardwareProbe(layout, mirrorMode);
                InvokeSafe(delegate()
                {
                    hardwareProbeInFlight = false;
                    UpdateHardwareLabels(probe);
                    if (callback != null) callback(probe);
                });
            });
            thread.IsBackground = true;
            thread.Start();
        }

        private void UpdateHardwareLabels(HardwareProbeResult probe)
        {
            bool busy = currentTaskKind != null;
            if (btnRefreshHardware != null) btnRefreshHardware.Enabled = !busy;
            if (probe == null || !probe.Ok)
            {
                lblHardwareSummary.Text = "硬件信息暂未获取到（不影响正常启动软件）";
                lblHardwareSummary.ForeColor = Theme.TextSecondary;
                lblHardwareRec.Text = "点击「重测」可再次检测；低档 OpenVoice V2 + MeloTTS 运行于统一 Python 3.11.9。";
                lblVoiceTierStatus.Text = "当前档位：低档（OpenVoice V2 + MeloTTS，默认）· 中档 / 高档：未接入";
                if (btnDownloadZipVoice != null)
                {
                    btnDownloadZipVoice.Text = "安装 / 检查 OpenVoice V2 + MeloTTS";
                    btnDownloadZipVoice.Enabled = !busy && layout.PythonExists;
                }
                if (btnSwitchKokoro != null) btnSwitchKokoro.Enabled = !busy && layout.PythonExists;
                return;
            }
            lastHardwareProbe = probe;
            double ramGb = probe.RamMb / 1024.0;
            string gpuPart;
            if (!string.IsNullOrEmpty(probe.BestGpuName))
            {
                double vramGb = probe.BestGpuVramMb / 1024.0;
                string gpuType = probe.BestGpuDiscrete ? "独显" : "核显";
                gpuPart = string.Format(
                    CultureInfo.InvariantCulture,
                    "{0}（{1} {2:0.0} GB）",
                    probe.BestGpuName,
                    gpuType,
                    vramGb);
            }
            else
            {
                gpuPart = "未检测到独立显卡";
            }
            lblHardwareSummary.ForeColor = Theme.TextPrimary;
            lblHardwareSummary.Text = string.Format(
                CultureInfo.InvariantCulture,
                "显卡：{0} · CPU {1} 核 / {2:0} GB 内存",
                gpuPart,
                Math.Max(1, probe.CpuCores),
                ramGb);
            lblHardwareRec.Text = string.IsNullOrEmpty(probe.RecommendationText)
                ? "当前使用默认低档（OpenVoice V2 + MeloTTS）；中档 / 高档未接入。"
                : probe.RecommendationText;

            string engineLabel = TtsEngineLabel(probe.TtsEngine);
            string zvState = probe.ZipVoiceReady ? "已就绪" : "尚未安装";
            lblVoiceTierStatus.Text = "当前档位：" + engineLabel + " · 运行时：" + zvState + " · 中/高档：未接入";
            lblVoiceTierStatus.ForeColor = probe.ZipVoiceReady ? Theme.SuccessColor : Theme.TextPrimary;

            if (probe.ZipVoiceReady)
            {
                btnDownloadZipVoice.Text = "重新检查 OpenVoice V2 运行时";
                btnDownloadZipVoice.Enabled = !busy;
            }
            else
            {
                btnDownloadZipVoice.Text = "安装 / 检查 OpenVoice V2 + MeloTTS";
                btnDownloadZipVoice.Enabled = !busy;
            }
            string curTier = (probe.TtsEngine ?? "low").Trim().ToLowerInvariant();
            btnSwitchKokoro.Enabled = !busy && curTier != "low";
            lblZipVoiceDetail.ForeColor = Theme.WarningColor;
            lblZipVoiceDetail.Text = "许可提示：OpenVoice V2 预训练权重仅限非商用；中档 / 高档将在后续版本接入。";
        }

        private void OnDownloadOrEnableZipVoice()
        {
            if (currentTaskKind != null) return;
            string appDir = Path.GetDirectoryName(layout.LaunchAppPath) ?? layout.RootDir;
            string scriptPath = Path.Combine(appDir, "bootstrap_voicelab.ps1");
            if (!File.Exists(scriptPath))
            {
                MessageBox.Show(this, "未找到安装脚本 bootstrap_voicelab.ps1。", "OpenVTS-Live", MessageBoxButtons.OK, MessageBoxIcon.Warning);
                return;
            }
            string targetDir = Path.Combine(layout.DataDir, "tts_runtime");
            if (lastHardwareProbe != null && lastHardwareProbe.ZipVoiceReady)
            {
                lastTaskWasCheckOnly = true;
                zipVoiceLastCheckReady = false;
                progressZipVoice.Visible = true;
                progressZipVoice.Value = 50;
                lblZipVoiceDetail.ForeColor = Theme.TextSecondary;
                lblZipVoiceDetail.Text = "正在重新检查 OpenVoice V2 + MeloTTS 运行时...";
                SetFooter("正在检查 OpenVoice V2 + MeloTTS 运行时...");
                ProcessStartInfo checkPsi = new ProcessStartInfo();
                checkPsi.FileName = "powershell.exe";
                checkPsi.Arguments = string.Format(
                    CultureInfo.InvariantCulture,
                    "-NoProfile -ExecutionPolicy Bypass -File \"{0}\" -CheckOnly -TargetDir \"{1}\" -PythonExe \"{2}\"",
                    scriptPath,
                    targetDir,
                    layout.PythonConsoleExe);
                checkPsi.UseShellExecute = false;
                checkPsi.CreateNoWindow = true;
                checkPsi.RedirectStandardOutput = true;
                checkPsi.RedirectStandardError = true;
                checkPsi.StandardOutputEncoding = Encoding.UTF8;
                checkPsi.StandardErrorEncoding = Encoding.UTF8;
                StartStreamTask("zipvoice", checkPsi, false,
                    delegate(string line) { HandleZipVoiceLine(line); },
                    delegate(int code) { FinishZipVoiceDownload(code); },
                    null);
                return;
            }
            string msg = string.Format(
                CultureInfo.InvariantCulture,
                "即将在统一 Python 3.11.9 环境中安装 / 检查低档语音引擎（OpenVoice V2 + MeloTTS，含 UniDic 与中/英/日权重，镜像：{0}）。\n\n" +
                "重要许可声明（请确认后继续）：\n" +
                "• OpenVoice V2 预训练权重（myshell-ai/OpenVoiceV2）仅限非商用\n" +
                "• OpenVoice / MeloTTS 源码为 MIT 许可\n\n" +
                "是否确认开始安装或检查？",
                MirrorLabel(mirrorMode));
            DialogResult answer = MessageBox.Show(
                this,
                msg,
                "确认安装 OpenVoice V2 + MeloTTS（仅限非商用）",
                MessageBoxButtons.YesNo,
                MessageBoxIcon.Information,
                MessageBoxDefaultButton.Button2);
            if (answer != DialogResult.Yes) return;

            lastTaskWasCheckOnly = false;
            zipVoiceLastCheckReady = false;
            progressZipVoice.Visible = true;
            progressZipVoice.Value = 0;
            lblZipVoiceDetail.ForeColor = Theme.TextSecondary;
            lblZipVoiceDetail.Text = "正在启动 OpenVoice V2 + MeloTTS 安装脚本...";
            SetFooter("正在安装 OpenVoice V2 + MeloTTS（" + MirrorLabel(mirrorMode) + "）...");
            ProcessStartInfo psi = new ProcessStartInfo();
            psi.FileName = "powershell.exe";
            psi.Arguments = string.Format(
                CultureInfo.InvariantCulture,
                "-NoProfile -ExecutionPolicy Bypass -File \"{0}\" -TargetDir \"{1}\" -PythonExe \"{2}\" -MirrorMode {3}",
                scriptPath,
                targetDir,
                layout.PythonConsoleExe,
                mirrorMode);
            psi.UseShellExecute = false;
            psi.CreateNoWindow = true;
            psi.RedirectStandardOutput = true;
            psi.RedirectStandardError = true;
            psi.StandardOutputEncoding = Encoding.UTF8;
            psi.StandardErrorEncoding = Encoding.UTF8;
            StartStreamTask("zipvoice", psi, true,
                delegate(string line) { HandleZipVoiceLine(line); },
                delegate(int code) { FinishZipVoiceDownload(code); },
                null);
        }

        private void HandleZipVoiceLine(string line)
        {
            if (line != null && line.StartsWith("[PROGRESS]", StringComparison.Ordinal))
            {
                string rest = line.Substring(10).Trim();
                int pctEnd = rest.IndexOf('%');
                double pctVal;
                if (pctEnd > 0 && double.TryParse(rest.Substring(0, pctEnd), NumberStyles.Any, CultureInfo.InvariantCulture, out pctVal))
                {
                    progressZipVoice.Value = Math.Max(0, Math.Min(100, pctVal));
                    string msg = rest.Substring(pctEnd + 1).Trim();
                    if (!string.IsNullOrEmpty(msg))
                    {
                        lblZipVoiceDetail.ForeColor = Theme.TextSecondary;
                        lblZipVoiceDetail.Text = Theme.Truncate(msg, 76);
                        SetFooter(msg);
                    }
                }
                return;
            }
            if (line != null && line.StartsWith("[ERROR]", StringComparison.Ordinal))
            {
                string err = line.Substring(7).Trim();
                lblZipVoiceDetail.ForeColor = Theme.DangerColor;
                lblZipVoiceDetail.Text = Theme.Truncate(err, 76);
                SetFooter(err);
                return;
            }
            if (line != null && line.StartsWith("[READY]", StringComparison.Ordinal))
            {
                progressZipVoice.Value = 100;
                lblZipVoiceDetail.ForeColor = Theme.SuccessColor;
                lblZipVoiceDetail.Text = "OpenVoice V2 + MeloTTS 已就绪";
                SetFooter("OpenVoice V2 + MeloTTS 已就绪。");
                return;
            }
            if (line != null && line.TrimStart().StartsWith("{", StringComparison.Ordinal) && line.Contains("\"checkpoints_ready\""))
            {
                bool checkReady = JsonLite.GetBool(line, "ready", false);
                zipVoiceLastCheckReady = checkReady;
                progressZipVoice.Value = checkReady ? 100 : 0;
                lblZipVoiceDetail.ForeColor = checkReady ? Theme.SuccessColor : Theme.WarningColor;
                lblZipVoiceDetail.Text = checkReady
                    ? "OpenVoice V2 + MeloTTS 运行时检查通过（已就绪）"
                    : "OpenVoice V2 + MeloTTS 运行时未完全就绪";
                SetFooter(lblZipVoiceDetail.Text);
                return;
            }
            string type = JsonLite.GetString(line, "type");
            if (type == "progress")
            {
                double percent = JsonLite.GetNumber(line, "percent", 0);
                double done = JsonLite.GetNumber(line, "done", 0);
                double total = JsonLite.GetNumber(line, "total", 0);
                string label = JsonLite.GetString(line, "label");
                string stage = JsonLite.GetString(line, "stage");
                if (label == null) label = "OpenVoice V2";
                if (stage == "downloading")
                {
                    progressZipVoice.Value = percent;
                    string text = total > 0
                        ? string.Format(CultureInfo.InvariantCulture,
                            "{0}：正在下载 {1:0}% ({2:0.0} / {3:0.0} MB)",
                            label, percent, done / 1048576.0, total / 1048576.0)
                        : string.Format(CultureInfo.InvariantCulture,
                            "{0}：正在下载，已下载 {1:0.0} MB", label, done / 1048576.0);
                    lblZipVoiceDetail.ForeColor = Theme.TextSecondary;
                    lblZipVoiceDetail.Text = text;
                    SetFooter(text);
                }
                else if (stage == "extracting") { lblZipVoiceDetail.Text = label + "：正在解压..."; }
                else if (stage == "verifying") { lblZipVoiceDetail.Text = label + "：正在校验 SHA-256 完整性..."; }
                else if (stage == "installing") { lblZipVoiceDetail.Text = label + "：正在安装..."; }
                else if (stage == "done") { lblZipVoiceDetail.Text = label + "：已就绪"; progressZipVoice.Value = 100; }
            }
            else if (type == "status" || type == "error" || type == "done")
            {
                string message = JsonLite.GetString(line, "message");
                if (!string.IsNullOrEmpty(message))
                {
                    lblZipVoiceDetail.ForeColor = type == "error" ? Theme.DangerColor : Theme.TextSecondary;
                    lblZipVoiceDetail.Text = Theme.Truncate(message, 76);
                    SetFooter(message);
                }
            }
        }

        private void FinishZipVoiceDownload(int code)
        {
            bool wasCheckOnly = lastTaskWasCheckOnly;
            bool checkReady = zipVoiceLastCheckReady;
            lastTaskWasCheckOnly = false;
            zipVoiceLastCheckReady = false;
            bool success = code == 0 && !taskWasCancelled && (!wasCheckOnly || checkReady);
            if (success)
            {
                progressZipVoice.Value = 100;
                SetFooter("OpenVoice V2 + MeloTTS 运行时已就绪。");
            }
            else if (taskWasCancelled)
            {
                progressZipVoice.Visible = false;
                SetFooter("已取消 OpenVoice V2 + MeloTTS 安装或检查。");
            }
            else if (wasCheckOnly)
            {
                progressZipVoice.Value = 0;
                SetFooter("OpenVoice V2 + MeloTTS 运行时检查未通过，请重新安装。");
            }
            else
            {
                SetFooter("OpenVoice V2 + MeloTTS 安装或检查未完成，请检查网络后重试。");
            }
            RefreshHardwareStatus(null);
        }

        private void SwitchTtsEngine(string engine)
        {
            if (currentTaskKind != null) return;
            string target = (engine ?? "low").Trim().ToLowerInvariant();
            if (target != "low" && target != "medium" && target != "high") return;
            SetBusy(true, "tts-switch", false);
            SetFooter("正在切换语音引擎...");
            Thread thread = new Thread(delegate()
            {
                List<string> args = new List<string>
                {
                    layout.LaunchAppPath, "--set-tts-engine", target, "--data-dir", layout.DataDir
                };
                ProcessStartInfo psi = ChildCommands.CreateConsolePsi(layout, args, mirrorMode);
                ChildResult result = ChildCommands.RunCapture(psi, 15000);
                InvokeSafe(delegate()
                {
                    SetBusy(false, null, false);
                    string json = JsonLite.FindJsonLine(result.StdOut);
                    bool ok = result.ExitCode == 0 && json != null && JsonLite.GetString(json, "status") == "ok";
                    if (ok)
                    {
                        SetFooter("已切换语音引擎为：" + TtsEngineLabel(target) + "。");
                    }
                    else
                    {
                        SetFooter("切换语音引擎失败，请稍后重试。");
                    }
                    RefreshHardwareStatus(null);
                });
            });
            thread.IsBackground = true;
            thread.Start();
        }

        private void CancelCurrentTask()
        {
            Process proc;
            lock (taskLock) { proc = taskProcess; }
            if (proc == null) return;
            taskWasCancelled = true;
            ProcessUtil.KillTree(proc);
            SetFooter("正在取消当前任务...");
        }

        private void StartStreamTask(
            string kind,
            ProcessStartInfo psi,
            bool allowCancel,
            Action<string> onStdoutLine,
            Action<int> onComplete,
            Action<string> onStderrLine)
        {
            if (currentTaskKind != null || formClosing) return;
            taskWasCancelled = false;
            SetBusy(true, kind, allowCancel);
            taskThread = new Thread(delegate()
            {
                int exitCode = -1;
                try
                {
                    using (Process proc = Process.Start(psi))
                    {
                        bool shouldAbort = false;
                        lock (taskLock)
                        {
                            if (formClosing) shouldAbort = true;
                            else taskProcess = proc;
                        }
                        if (shouldAbort)
                        {
                            ProcessUtil.KillTree(proc);
                            return;
                        }
                        Thread errThread = new Thread(delegate()
                        {
                            try
                            {
                                string errLine;
                                while ((errLine = proc.StandardError.ReadLine()) != null)
                                {
                                    string captured = errLine;
                                    if (onStderrLine != null) InvokeSafe(delegate { onStderrLine(captured); });
                                }
                            }
                            catch { }
                        });
                        errThread.IsBackground = true;
                        errThread.Start();
                        try
                        {
                            string line;
                            while ((line = proc.StandardOutput.ReadLine()) != null)
                            {
                                string captured = line;
                                InvokeSafe(delegate { onStdoutLine(captured); });
                            }
                        }
                        catch { }
                        proc.WaitForExit();
                        errThread.Join(2000);
                        exitCode = proc.ExitCode;
                    }
                }
                catch (Exception ex)
                {
                    if (!formClosing)
                    {
                        string message = ex.Message;
                        InvokeSafe(delegate { SetFooter("任务执行失败：" + message); });
                    }
                }
                finally
                {
                    lock (taskLock) { taskProcess = null; }
                }
                if (formClosing) return;
                int finalCode = exitCode;
                InvokeSafe(delegate()
                {
                    if (formClosing) return;
                    SetBusy(false, null, false);
                    onComplete(finalCode);
                });
            });
            taskThread.IsBackground = true;
            taskThread.Start();
        }

        // ------------------------------------------------------------------
        // Maintenance / dependency repair
        // ------------------------------------------------------------------

        private void StartMaintenance(bool runAutoLaunch)
        {
            if (currentTaskKind != null) return;
            pipDownloadCount = 0;
            maintenanceStage = 0;
            progressRuntime.Visible = true;
            progressRuntime.Indeterminate = true;
            progressRuntime.Value = 0;
            lblRuntimeDetail.Text = layout.PythonExists
                ? "正在检查并修复运行依赖..."
                : "正在下载并准备运行环境（约 100–120 MB，只需一次）...";
            SetFooter("正在准备运行环境（" + MirrorLabel(mirrorMode) + "）...");
            ProcessStartInfo psi = null;
            if (layout.PythonExists && File.Exists(layout.LaunchAppPath))
            {
                List<string> args = new List<string>
                {
                    layout.LaunchAppPath, "--maintain", "--data-dir", layout.DataDir
                };
                psi = ChildCommands.CreateConsolePsi(layout, args, mirrorMode);
            }
            else if (File.Exists(layout.BootstrapPs1Path))
            {
                psi = new ProcessStartInfo();
                psi.FileName = "powershell.exe";
                psi.Arguments = "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File " +
                    ProcessUtil.QuoteArg(layout.BootstrapPs1Path);
                psi.WorkingDirectory = layout.RootDir;
                psi.UseShellExecute = false;
                psi.CreateNoWindow = true;
                psi.RedirectStandardOutput = true;
                psi.RedirectStandardError = true;
                psi.StandardOutputEncoding = Encoding.UTF8;
                psi.StandardErrorEncoding = Encoding.UTF8;
                psi.EnvironmentVariables["OPENVTS_APP_ROOT"] = layout.RootDir;
                psi.EnvironmentVariables["OPENVTS_MIRROR_MODE"] = mirrorMode;
                if (layout.IsPackaged) psi.EnvironmentVariables["OPENVTS_PACKAGED"] = "1";
            }
            if (psi == null)
            {
                progressRuntime.Indeterminate = false;
                lblRuntimeDetail.Text = "缺少运行环境修复脚本，请重新安装 OpenVTS-Live。";
                SetFooter("无法继续修复运行环境。");
                return;
            }
            StartStreamTask("maintenance", psi, true,
                delegate(string line) { HandleMaintenanceLine(line); },
                delegate(int code) { FinishMaintenance(code, runAutoLaunch); },
                delegate(string line) { HandleMaintenanceLine(line); });
        }

        private int pipDownloadCount = 0;
        private int maintenanceStage = 0;

        private static string FormatBytes(long bytes)
        {
            if (bytes < 0) bytes = 0;
            if (bytes >= 1048576L)
            {
                return string.Format(CultureInfo.InvariantCulture, "{0:0.0} MB", bytes / 1048576.0);
            }
            return string.Format(CultureInfo.InvariantCulture, "{0:0} KB", bytes / 1024.0);
        }

        private static string FormatSpeed(long bytesPerSec)
        {
            if (bytesPerSec < 0) bytesPerSec = 0;
            if (bytesPerSec >= 1048576L)
            {
                return string.Format(CultureInfo.InvariantCulture, "{0:0.0} MB/s", bytesPerSec / 1048576.0);
            }
            return string.Format(CultureInfo.InvariantCulture, "{0:0} KB/s", bytesPerSec / 1024.0);
        }

        private static bool TryParseKvLine(string line, string prefix, out Dictionary<string, string> kv)
        {
            kv = null;
            if (string.IsNullOrEmpty(line) || !line.StartsWith(prefix, StringComparison.Ordinal))
            {
                return false;
            }
            string rest = line.Substring(prefix.Length).Trim();
            kv = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
            foreach (Match m in Regex.Matches(rest, @"([A-Za-z_][A-Za-z0-9_]*)=(.*?)(?=\s+[A-Za-z_][A-Za-z0-9_]*=|$)"))
            {
                kv[m.Groups[1].Value] = m.Groups[2].Value.Trim();
            }
            return kv.Count > 0;
        }

        private double MapMaintenanceDownloadProgress(string file, int rawPct)
        {
            int clamped = Math.Max(0, Math.Min(100, rawPct));
            if (maintenanceStage == 2 || (file != null && file.IndexOf("python-", StringComparison.OrdinalIgnoreCase) >= 0))
            {
                return 20.0 + (clamped * 35.0 / 100.0);
            }
            if (maintenanceStage == 3 || (file != null && file.IndexOf("get-pip", StringComparison.OrdinalIgnoreCase) >= 0))
            {
                return 60.0 + (clamped * 18.0 / 100.0);
            }
            if (maintenanceStage >= 4)
            {
                return 82.0 + (clamped * 14.0 / 100.0);
            }
            return Math.Max(1.0, Math.Min(99.0, clamped));
        }

        private void HandleMaintenanceLine(string line)
        {
            if (string.IsNullOrEmpty(line)) return;
            string trimmed = line.Trim();

            Dictionary<string, string> dlKv;
            if (TryParseKvLine(trimmed, "[DL] ", out dlKv))
            {
                string file = dlKv.ContainsKey("file") ? dlKv["file"] : "运行组件";
                long received = 0;
                long total = 0;
                long speedBps = 0;
                int pct = 0;
                if (dlKv.ContainsKey("received")) long.TryParse(dlKv["received"], NumberStyles.Integer, CultureInfo.InvariantCulture, out received);
                if (dlKv.ContainsKey("total")) long.TryParse(dlKv["total"], NumberStyles.Integer, CultureInfo.InvariantCulture, out total);
                if (dlKv.ContainsKey("speed_bps")) long.TryParse(dlKv["speed_bps"], NumberStyles.Integer, CultureInfo.InvariantCulture, out speedBps);
                if (dlKv.ContainsKey("pct")) int.TryParse(dlKv["pct"], NumberStyles.Integer, CultureInfo.InvariantCulture, out pct);

                progressRuntime.Indeterminate = false;
                double mappedPct = MapMaintenanceDownloadProgress(file, pct);
                if (mappedPct > progressRuntime.Value)
                {
                    progressRuntime.Value = mappedPct;
                }
                if (total > 0)
                {
                    lblRuntimeDetail.Text = string.Format(
                        CultureInfo.InvariantCulture,
                        "正在下载 {0}：{1} / {2}（{3}）",
                        file, FormatBytes(received), FormatBytes(total), FormatSpeed(speedBps));
                }
                else
                {
                    lblRuntimeDetail.Text = string.Format(
                        CultureInfo.InvariantCulture,
                        "正在下载 {0}：{1}（{2}）",
                        file, FormatBytes(received), FormatSpeed(speedBps));
                }
                return;
            }

            Dictionary<string, string> pipKv;
            if (TryParseKvLine(trimmed, "[PIP_DL] ", out pipKv))
            {
                string file = pipKv.ContainsKey("file") ? pipKv["file"] : "依赖包";
                string size = pipKv.ContainsKey("size") ? pipKv["size"] : "";
                pipDownloadCount++;
                progressRuntime.Indeterminate = false;
                double nextVal = Math.Min(96, 82 + Math.Min(14, pipDownloadCount));
                if (nextVal > progressRuntime.Value) progressRuntime.Value = nextVal;
                lblRuntimeDetail.Text = !string.IsNullOrEmpty(size)
                    ? string.Format(CultureInfo.InvariantCulture, "正在下载依赖 {0}（{1}）...", file, size)
                    : string.Format(CultureInfo.InvariantCulture, "正在下载依赖 {0}...", file);
                return;
            }

            Match rawPipDl = Regex.Match(trimmed, @"^Downloading\s+(\S+)(?:\s+\(([^)]+)\))?", RegexOptions.IgnoreCase);
            if (rawPipDl.Success)
            {
                string rawTarget = rawPipDl.Groups[1].Value;
                int qIdx = rawTarget.IndexOf('?');
                if (qIdx >= 0) rawTarget = rawTarget.Substring(0, qIdx);
                string file = Path.GetFileName(rawTarget.Replace('/', '\\'));
                if (string.IsNullOrEmpty(file)) file = rawTarget;
                string size = rawPipDl.Groups[2].Success ? rawPipDl.Groups[2].Value.Trim() : "";
                pipDownloadCount++;
                progressRuntime.Indeterminate = false;
                double nextVal = Math.Min(96, 82 + Math.Min(14, pipDownloadCount));
                if (nextVal > progressRuntime.Value) progressRuntime.Value = nextVal;
                lblRuntimeDetail.Text = !string.IsNullOrEmpty(size)
                    ? string.Format(CultureInfo.InvariantCulture, "正在下载依赖 {0}（{1}）...", file, size)
                    : string.Format(CultureInfo.InvariantCulture, "正在下载依赖 {0}...", file);
                return;
            }

            if (trimmed.IndexOf("[1/4]", StringComparison.Ordinal) >= 0)
            {
                maintenanceStage = 1;
                pipDownloadCount = 0;
                progressRuntime.Indeterminate = false;
                if (progressRuntime.Value < 15) progressRuntime.Value = 15;
                lblRuntimeDetail.Text = "正在检查便携版 Python...";
            }
            else if (trimmed.IndexOf("[2/4]", StringComparison.Ordinal) >= 0)
            {
                maintenanceStage = 2;
                progressRuntime.Indeterminate = false;
                if (progressRuntime.Value < 20) progressRuntime.Value = 20;
                lblRuntimeDetail.Text = "正在下载便携版 Python（自动镜像）...";
            }
            else if (trimmed.IndexOf("[3/4]", StringComparison.Ordinal) >= 0)
            {
                maintenanceStage = 3;
                progressRuntime.Indeterminate = false;
                if (progressRuntime.Value < 60) progressRuntime.Value = 60;
                lblRuntimeDetail.Text = "正在配置 Python 与 pip...";
            }
            else if (trimmed.IndexOf("[4/4]", StringComparison.Ordinal) >= 0)
            {
                maintenanceStage = 4;
                pipDownloadCount = 0;
                progressRuntime.Indeterminate = false;
                if (progressRuntime.Value < 82) progressRuntime.Value = 82;
                lblRuntimeDetail.Text = "正在安装运行依赖...";
            }
            else if (trimmed.StartsWith("Installing collected packages:", StringComparison.OrdinalIgnoreCase))
            {
                progressRuntime.Indeterminate = false;
                if (progressRuntime.Value < 96) progressRuntime.Value = 96;
                lblRuntimeDetail.Text = Theme.Truncate(trimmed, 64);
            }
            else if (trimmed.IndexOf("下载源", StringComparison.Ordinal) >= 0 || trimmed.IndexOf("pip", StringComparison.OrdinalIgnoreCase) >= 0 || trimmed.StartsWith("Collecting ", StringComparison.OrdinalIgnoreCase))
            {
                lblRuntimeDetail.Text = Theme.Truncate(trimmed, 64);
            }
        }

        private void FinishMaintenance(int code, bool runAutoLaunch)
        {
            progressRuntime.Indeterminate = false;
            progressRuntime.Value = 100;
            RefreshRuntimeStatus(delegate(CheckResult check)
            {
                bool ok = check != null && check.AllReady;
                if (ok)
                {
                    progressRuntime.Value = 100;
                    SetFooter("运行环境已就绪。");
                    RefreshModelStatus(null);
                    if (runAutoLaunch) LaunchAppAndClose();
                }
                else
                {
                    progressRuntime.Value = 0;
                    lblRuntimeDetail.Text = "自动修复未完成，请检查网络连接后重试。";
                    SetFooter("运行环境修复未完成。");
                }
            });
        }

        // ------------------------------------------------------------------
        // Voice models
        // ------------------------------------------------------------------

        private void StartModelDownload()
        {
            if (currentTaskKind != null) return;
            progressModels.Visible = true;
            progressModels.Value = 0;
            lblTaskDetail.Text = "正在准备下载语音模型...";
            SetFooter("正在下载语音模型（" + MirrorLabel(mirrorMode) + "）...");
            List<string> args = new List<string>
            {
                layout.LaunchAppPath, "--download-models", "--json-progress",
                "--data-dir", layout.DataDir, "--mirror-mode", mirrorMode
            };
            ProcessStartInfo psi = ChildCommands.CreateConsolePsi(layout, args, mirrorMode);
            StartStreamTask("models", psi, true,
                delegate(string line) { HandleModelLine(line); },
                delegate(int code) { FinishModelDownload(code); },
                null);
        }

        private void HandleModelLine(string line)
        {
            string type = JsonLite.GetString(line, "type");
            if (type == "progress")
            {
                double percent = JsonLite.GetNumber(line, "percent", 0);
                double done = JsonLite.GetNumber(line, "done", 0);
                double total = JsonLite.GetNumber(line, "total", 0);
                string label = JsonLite.GetString(line, "label");
                string stage = JsonLite.GetString(line, "stage");
                if (label == null) label = "";
                if (stage == "downloading")
                {
                    progressModels.Value = percent;
                    string text;
                    if (total > 0)
                    {
                        text = string.Format(CultureInfo.InvariantCulture,
                            "{0}：正在下载 {1:0}% ({2:0.0} / {3:0.0} MB)",
                            label, percent, done / 1048576.0, total / 1048576.0);
                    }
                    else
                    {
                        text = string.Format(CultureInfo.InvariantCulture,
                            "{0}：正在下载，已下载 {1:0.0} MB", label, done / 1048576.0);
                    }
                    lblTaskDetail.Text = text;
                    SetFooter("正在下载语音模型：" + text);
                }
                else if (stage == "extracting") { lblTaskDetail.Text = label + "：正在解压..."; }
                else if (stage == "verifying") { lblTaskDetail.Text = label + "：正在校验完整性..."; }
                else if (stage == "installing") { lblTaskDetail.Text = label + "：正在安装..."; }
                else if (stage == "done") { lblTaskDetail.Text = label + "：已就绪"; progressModels.Value = 100; }
            }
            else if (type == "status")
            {
                string message = JsonLite.GetString(line, "message");
                if (!string.IsNullOrEmpty(message))
                {
                    lblTaskDetail.Text = Theme.Truncate(message, 60);
                    SetFooter(message);
                }
            }
            else if (type == "error")
            {
                string message = JsonLite.GetString(line, "message");
                if (!string.IsNullOrEmpty(message))
                {
                    lblTaskDetail.Text = Theme.Truncate(message, 60);
                    SetFooter("下载失败：" + message);
                }
            }
            else if (type == "done")
            {
                string message = JsonLite.GetString(line, "message");
                if (!string.IsNullOrEmpty(message))
                {
                    lblTaskDetail.Text = Theme.Truncate(message, 60);
                    SetFooter(message);
                }
            }
        }

        private void FinishModelDownload(int code)
        {
            bool success = code == 0;
            if (taskWasCancelled) success = false;
            if (success) progressModels.Value = 100;
            RefreshModelStatus(delegate(ModelStatusResult status)
            {
                if (success && IsAutoLaunchMode())
                {
                    LaunchAppAndClose();
                    return;
                }
                if (success)
                {
                    SetFooter("语音模型已就绪。");
                }
                else if (taskWasCancelled)
                {
                    SetFooter("已取消下载。");
                }
                else
                {
                    SetFooter("语音模型下载未完成，请检查网络后重试。");
                }
            });
        }

        // ------------------------------------------------------------------
        // Application updates
        // ------------------------------------------------------------------

        private void StartUpdateCheck()
        {
            if (currentTaskKind != null) return;
            btnCheckUpdate.Enabled = false;
            lblUpdateStatus.Text = "正在检查更新...";
            lblUpdateNotes.Visible = false;
            SetFooter("正在检查软件更新...");
            Thread thread = new Thread(delegate()
            {
                List<string> args = new List<string>
                {
                    layout.LaunchAppPath, "--check-update", "--data-dir", layout.DataDir
                };
                ProcessStartInfo psi = ChildCommands.CreateConsolePsi(layout, args, mirrorMode);
                ChildResult result = ChildCommands.RunCapture(psi, 25000);
                InvokeSafe(delegate { FinishUpdateCheck(result); });
            });
            thread.IsBackground = true;
            thread.Start();
        }

        private void FinishUpdateCheck(ChildResult result)
        {
            btnCheckUpdate.Enabled = currentTaskKind == null;
            string json = JsonLite.FindJsonLine(result.StdOut);
            if (json == null)
            {
                lastUpdateAvailable = false;
                btnInstallUpdate.Enabled = false;
                lblUpdateStatus.Text = "暂时无法检查更新，请稍后再试。";
                SetFooter("暂时无法检查更新。");
                return;
            }
            string status = JsonLite.GetString(json, "status");
            bool available = JsonLite.GetBool(json, "update_available", false);
            string latest = JsonLite.GetString(json, "latest_version") ?? "";
            string current = JsonLite.GetString(json, "current_version") ?? AppVersion.Text(layout);
            string notes = JsonLite.GetString(json, "notes") ?? "";
            string message = JsonLite.GetString(json, "message") ?? "";
            if (status == null) status = "error";
            if (available)
            {
                lastUpdateAvailable = true;
                lblUpdateStatus.Text = "发现新版本 " + latest + "（当前 " + current + "）";
                lblUpdateStatus.ForeColor = Theme.TextPrimary;
                string firstLine = notes.Replace("\r", "").Split('\n')[0];
                lblUpdateNotes.Text = string.IsNullOrEmpty(firstLine) ? "点击右侧按钮下载并安装更新（自动保留个人数据）。" : Theme.Truncate(firstLine, 90);
                lblUpdateNotes.Visible = true;
                btnInstallUpdate.Enabled = currentTaskKind == null;
                SetFooter("发现新版本 " + latest + "。");
            }
            else if (status == "up_to_date")
            {
                lastUpdateAvailable = false;
                lblUpdateStatus.Text = "当前已是最新版本（" + current + "）";
                lblUpdateStatus.ForeColor = Theme.TextPrimary;
                lblUpdateNotes.Visible = false;
                btnInstallUpdate.Enabled = false;
                SetFooter("当前已是最新版本。");
            }
            else
            {
                lastUpdateAvailable = false;
                lblUpdateStatus.Text = string.IsNullOrEmpty(message) ? "暂时无法检查更新，请检查网络后再试。" : message;
                lblUpdateStatus.ForeColor = Theme.TextSecondary;
                lblUpdateNotes.Visible = false;
                btnInstallUpdate.Enabled = false;
                SetFooter("暂时无法检查更新。");
            }
        }

        private void StartUpdateDownload()
        {
            if (currentTaskKind != null) return;
            downloadedUpdatePath = "";
            downloadedUpdateVerifiedSha = false;
            progressUpdate.Visible = true;
            progressUpdate.Value = 0;
            lblUpdateStatus.Text = "正在下载更新包...";
            lblUpdateNotes.Visible = false;
            SetFooter("正在下载更新包（" + MirrorLabel(mirrorMode) + "）...");
            List<string> args = new List<string>
            {
                layout.LaunchAppPath, "--download-update", "--json-progress",
                "--data-dir", layout.DataDir, "--mirror-mode", mirrorMode
            };
            ProcessStartInfo psi = ChildCommands.CreateConsolePsi(layout, args, mirrorMode);
            StartStreamTask("update-download", psi, true,
                delegate(string line) { HandleUpdateDownloadLine(line); },
                delegate(int code) { FinishUpdateDownload(code); },
                null);
        }

        private string downloadedUpdatePath = "";
        private bool downloadedUpdateVerifiedSha = false;

        private void HandleUpdateDownloadLine(string line)
        {
            string type = JsonLite.GetString(line, "type");
            if (type == "progress")
            {
                double percent = JsonLite.GetNumber(line, "percent", 0);
                double done = JsonLite.GetNumber(line, "done", 0);
                double total = JsonLite.GetNumber(line, "total", 0);
                progressUpdate.Value = percent;
                string text = total > 0
                    ? string.Format(CultureInfo.InvariantCulture, "正在下载更新包 {0:0}% ({1:0.0} / {2:0.0} MB)", percent, done / 1048576.0, total / 1048576.0)
                    : string.Format(CultureInfo.InvariantCulture, "正在下载更新包 {0:0.0} MB", done / 1048576.0);
                lblUpdateStatus.Text = text;
                SetFooter(text);
            }
            else if (type == "status")
            {
                string message = JsonLite.GetString(line, "message");
                if (!string.IsNullOrEmpty(message)) { lblUpdateStatus.Text = message; SetFooter(message); }
            }
            else if (type == "error")
            {
                string message = JsonLite.GetString(line, "message");
                if (!string.IsNullOrEmpty(message))
                {
                    lblUpdateStatus.Text = "更新下载失败：" + message;
                    SetFooter("更新下载失败。");
                }
            }
            else if (type == "done")
            {
                bool success = JsonLite.GetBool(line, "success", false);
                string path = JsonLite.GetString(line, "path");
                if (success && !string.IsNullOrEmpty(path))
                {
                    downloadedUpdatePath = path;
                    downloadedUpdateVerifiedSha = JsonLite.GetBool(line, "verified_sha256", false);
                    lblUpdateStatus.Text = "更新包下载完成。";
                    progressUpdate.Value = 100;
                }
                else
                {
                    string message = JsonLite.GetString(line, "message");
                    lblUpdateStatus.Text = string.IsNullOrEmpty(message) ? "当前没有可用更新。" : message;
                }
            }
        }

        private void FinishUpdateDownload(int code)
        {
            string path = downloadedUpdatePath;
            bool verified = downloadedUpdateVerifiedSha;
            downloadedUpdatePath = "";
            downloadedUpdateVerifiedSha = false;
            if (code == 0 && !taskWasCancelled && !string.IsNullOrEmpty(path))
            {
                StartInstaller(path, verified);
                return;
            }
            if (taskWasCancelled)
            {
                lblUpdateStatus.Text = "已取消下载更新。";
                SetFooter("已取消下载更新。");
                return;
            }
            if (string.IsNullOrEmpty(lblUpdateStatus.Text) || !lblUpdateStatus.Text.StartsWith("更新", StringComparison.Ordinal))
            {
                lblUpdateStatus.Text = "更新下载未完成，请稍后重试。";
            }
            SetFooter("更新下载未完成。");
        }

        private bool IsInsideUpdatesDirectory(string fullPath)
        {
            try
            {
                string updatesRoot = Path.GetFullPath(
                    Path.Combine(layout.DataDir, "runtime", "updates"));
                string prefix = updatesRoot.TrimEnd(
                    Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar) +
                    Path.DirectorySeparatorChar;
                return fullPath.StartsWith(prefix, StringComparison.OrdinalIgnoreCase);
            }
            catch { return false; }
        }

        private void StartInstaller(string path, bool verifiedSha256)
        {
            string fullPath;
            try
            {
                fullPath = Path.GetFullPath(path);
            }
            catch (Exception ex)
            {
                lblUpdateStatus.Text = "更新包路径无效，已拒绝运行。";
                SetFooter("更新包路径校验失败：" + ex.Message);
                return;
            }
            if (!IsInsideUpdatesDirectory(fullPath) || !File.Exists(fullPath))
            {
                lblUpdateStatus.Text = "更新包路径校验失败，已拒绝运行。";
                SetFooter("更新包路径校验失败，已拒绝运行。");
                return;
            }
            if (fullPath.EndsWith(".zip", StringComparison.OrdinalIgnoreCase))
            {
                try
                {
                    ProcessStartInfo explorer = new ProcessStartInfo();
                    explorer.FileName = "explorer.exe";
                    explorer.Arguments = "/select," + ProcessUtil.QuoteArg(fullPath);
                    explorer.UseShellExecute = true;
                    Process.Start(explorer);
                    MessageBox.Show(this,
                        "更新包已下载到：\n" + fullPath + "\n\n请解压后覆盖到新的目录使用。",
                        "OpenVTS-Live 更新", MessageBoxButtons.OK, MessageBoxIcon.Information);
                    SetFooter("更新包已下载：" + Path.GetFileName(fullPath));
                }
                catch (Exception ex)
                {
                    lblUpdateStatus.Text = "打开更新包失败：" + ex.Message;
                    SetFooter("打开更新包失败。");
                }
                return;
            }
            if (!fullPath.EndsWith(".exe", StringComparison.OrdinalIgnoreCase))
            {
                lblUpdateStatus.Text = "更新包类型不受支持，已拒绝运行。";
                SetFooter("更新包类型不受支持，已拒绝运行。");
                return;
            }
            if (!verifiedSha256)
            {
                DialogResult answer = MessageBox.Show(this,
                    "该更新安装包没有经过 SHA-256 完整性校验。\n\n是否仍要继续运行它？",
                    "OpenVTS-Live 更新安全提示",
                    MessageBoxButtons.YesNo,
                    MessageBoxIcon.Warning,
                    MessageBoxDefaultButton.Button2);
                if (answer != DialogResult.Yes)
                {
                    lblUpdateStatus.Text = "已取消安装未校验的更新包。";
                    SetFooter("已取消安装未校验的更新包。");
                    return;
                }
            }
            try
            {
                SetFooter("更新包已下载，正在启动安装向导...");
                ProcessStartInfo psi = new ProcessStartInfo();
                psi.FileName = fullPath;
                psi.Arguments = "/CLOSEAPPLICATIONS";
                psi.UseShellExecute = true;
                Process.Start(psi);
                ExitCode = 0;
                closingByCode = true;
                Close();
            }
            catch (Exception ex)
            {
                lblUpdateStatus.Text = "启动安装程序失败：" + ex.Message;
                SetFooter("启动安装程序失败。");
            }
        }

        private static string MirrorLabel(string mode)
        {
            int index = Array.IndexOf(MirrorValues, LauncherPrefs.NormalizeMirror(mode));
            return index >= 0 ? MirrorLabels[index] : MirrorLabels[0];
        }

        protected override void OnFormClosing(FormClosingEventArgs e)
        {
            base.OnFormClosing(e);
            formClosing = true;
            Process proc;
            lock (taskLock) { proc = taskProcess; }
            if (proc != null && !closingByCode)
            {
                ProcessUtil.KillTree(proc);
            }
        }

        protected override void OnFormClosed(FormClosedEventArgs e)
        {
            formClosing = true;
            Process proc;
            lock (taskLock)
            {
                proc = taskProcess;
                taskProcess = null;
            }
            if (proc != null)
            {
                ProcessUtil.KillTree(proc);
            }
            base.OnFormClosed(e);
        }
    }

    internal static class PassthroughRunner
    {
        private static Stream stdoutStream;
        private static Stream stderrStream;
        private static readonly object writeLock = new object();

        private static Stream GetStream(bool stderr)
        {
            lock (writeLock)
            {
                if (stderr)
                {
                    if (stderrStream == null)
                    {
                        try { stderrStream = Console.OpenStandardError(); } catch { }
                        if (stderrStream == null) { try { stderrStream = new FileStream("CONOUT$", FileMode.Open, FileAccess.Write); } catch { } }
                    }
                    return stderrStream;
                }
                if (stdoutStream == null)
                {
                    try { stdoutStream = Console.OpenStandardOutput(); } catch { }
                    if (stdoutStream == null) { try { stdoutStream = new FileStream("CONOUT$", FileMode.Open, FileAccess.Write); } catch { } }
                }
                return stdoutStream;
            }
        }

        private static void WriteLine(bool stderr, string line)
        {
            try
            {
                byte[] bytes = Encoding.UTF8.GetBytes((line ?? "") + "\n");
                lock (writeLock)
                {
                    Stream stream = GetStream(stderr);
                    if (stream != null)
                    {
                        stream.Write(bytes, 0, bytes.Length);
                        stream.Flush();
                    }
                }
            }
            catch { }
        }

        public static int Run(LauncherOptions options, string mirrorMode, LauncherPrefs prefs, AppLayout layout)
        {
            if (!File.Exists(layout.PythonConsoleExe) || !File.Exists(layout.LaunchAppPath))
            {
                if (options.PassthroughActions.Contains("--check"))
                {
                    WriteLine(false, BuildMissingRuntimeCheckJson(layout));
                    return 1;
                }
                if (options.PassthroughActions.Contains("--probe-ready")) return 1;
                WriteLine(true, "找不到便携版 Python：" + layout.PythonConsoleExe);
                return 1;
            }
            List<string> args = new List<string>();
            args.Add(layout.LaunchAppPath);
            bool hasDataDir = false;
            for (int i = 0; i < options.OriginalArgs.Count; i++)
            {
                string arg = options.OriginalArgs[i];
                if (arg == "--manage") continue;
                args.Add(arg);
                if (arg == "--data-dir" || arg.StartsWith("--data-dir=", StringComparison.Ordinal)) hasDataDir = true;
            }
            if (!hasDataDir)
            {
                args.Add("--data-dir");
                args.Add(layout.DataDir);
            }
            ProcessStartInfo psi = ChildCommands.CreateConsolePsi(layout, args, mirrorMode);
            try
            {
                using (Process proc = Process.Start(psi))
                {
                    Thread errThread = new Thread(delegate()
                    {
                        try
                        {
                            string errLine;
                            while ((errLine = proc.StandardError.ReadLine()) != null) WriteLine(true, errLine);
                        }
                        catch { }
                    });
                    errThread.IsBackground = true;
                    errThread.Start();
                    try
                    {
                        string line;
                        while ((line = proc.StandardOutput.ReadLine()) != null) WriteLine(false, line);
                    }
                    catch { }
                    proc.WaitForExit();
                    errThread.Join(3000);
                    return proc.ExitCode;
                }
            }
            catch (Exception ex)
            {
                WriteLine(true, ex.Message);
                return 1;
            }
        }

        private static string BuildMissingRuntimeCheckJson(AppLayout layout)
        {
            string configPath = Path.Combine(layout.DataDir, "config.yaml");
            StringBuilder sb = new StringBuilder();
            sb.Append("{");
            sb.Append("\"status\":\"not_ready\",");
            sb.Append("\"ready\":false,");
            sb.Append("\"maintenance_needed\":true,");
            sb.Append("\"missing_runtime\":true,");
            sb.Append("\"missing_modules\":[],");
            sb.Append("\"python\":").Append(JsonLite.Quote(layout.PythonConsoleExe)).Append(",");
            sb.Append("\"python_version\":null,");
            sb.Append("\"portable_python\":false,");
            sb.Append("\"data_dir\":").Append(JsonLite.Quote(layout.DataDir)).Append(",");
            sb.Append("\"config_path\":").Append(JsonLite.Quote(configPath)).Append(",");
            sb.Append("\"config_exists\":").Append(File.Exists(configPath) ? "true" : "false").Append(",");
            sb.Append("\"app_root\":").Append(JsonLite.Quote(layout.RootDir)).Append(",");
            sb.Append("\"layout\":").Append(JsonLite.Quote(layout.IsPackaged ? "packaged" : "source")).Append(",");
            sb.Append("\"app_version\":").Append(JsonLite.Quote(AppVersion.Text(layout))).Append(",");
            sb.Append("\"bootstrap_available\":").Append(File.Exists(layout.BootstrapPs1Path) ? "true" : "false").Append(",");
            sb.Append("\"error\":").Append(
                JsonLite.Quote("运行环境尚未准备：" + layout.PythonConsoleExe + " 不存在")
            );
            sb.Append("}");
            return sb.ToString();
        }
    }

    internal static class Program
    {
        [STAThread]
        private static int Main(string[] args)
        {
            try
            {
                Application.EnableVisualStyles();
                Application.SetCompatibleTextRenderingDefault(false);
                NativeMethods.TryEnableDpiAwareness();
                NativeMethods.TrySetAppUserModelId("OpenVTS.Live.Launcher");
                LauncherOptions options = LauncherOptions.Parse(args);
                if (options.WantsHelp)
                {
                    ShowHelp();
                    return 0;
                }
                if (options.PassthroughActions.Count > 0)
                {
                    AppLayout passLayout = AppLayout.Detect(options.DataDir);
                    LauncherPrefs passPrefs = LauncherPrefs.Load(passLayout.PrefsPath);
                    string passMirror = ApplyMirrorOverride(options, passPrefs, passLayout);
                    return PassthroughRunner.Run(options, passMirror, passPrefs, passLayout);
                }
                if (options.Manage)
                {
                    AppLayout manageLayout = AppLayout.Detect(options.DataDir);
                    LauncherPrefs managePrefs = LauncherPrefs.Load(manageLayout.PrefsPath);
                    string manageMirror = ApplyMirrorOverride(options, managePrefs, manageLayout);
                    ManagerForm manager = new ManagerForm(manageLayout, options, managePrefs, manageMirror, ManagerMode.Manage);
                    Application.Run(manager);
                    return manager.ExitCode;
                }
                return RunNormalFlow(options);
            }
            catch (Exception ex)
            {
                try
                {
                    MessageBox.Show("OpenVTS-Live 启动器发生错误：\n" + ex.Message, "OpenVTS-Live", MessageBoxButtons.OK, MessageBoxIcon.Error);
                }
                catch { }
                return 1;
            }
        }

        private static string ApplyMirrorOverride(LauncherOptions options, LauncherPrefs prefs, AppLayout layout)
        {
            if (!string.IsNullOrEmpty(options.MirrorMode))
            {
                prefs.MirrorMode = LauncherPrefs.NormalizeMirror(options.MirrorMode);
                prefs.MirrorModeExplicit = true;
                prefs.Save(layout.PrefsPath);
                return prefs.MirrorMode;
            }
            if (prefs.MirrorModeExplicit)
            {
                return LauncherPrefs.NormalizeMirror(prefs.MirrorMode);
            }
            string envMode = Environment.GetEnvironmentVariable("OPENVTS_MIRROR_MODE");
            if (!string.IsNullOrEmpty(envMode))
            {
                string normalized = envMode.Trim().ToLowerInvariant();
                if (normalized == "cn" || normalized == "global" || normalized == "auto")
                {
                    prefs.MirrorMode = normalized;
                    return normalized;
                }
            }
            return "auto";
        }

        private static int RunNormalFlow(LauncherOptions options)
        {
            AppLayout layout = AppLayout.Detect(options.DataDir);
            LauncherPrefs prefs = LauncherPrefs.Load(layout.PrefsPath);
            string mirrorMode = ApplyMirrorOverride(options, prefs, layout);
            if (options.ConsoleMode) NativeMethods.AttachConsole();
            if (layout.NeedsFirstRunSetup)
            {
                if (options.HasSmokeExitMs) return 0;
                FirstRunSetupForm setup = new FirstRunSetupForm(layout, options, prefs, mirrorMode);
                Application.Run(setup);
                return setup.ExitCode;
            }
            SplashForm splash = new SplashForm(layout, options, prefs, mirrorMode);
            Application.Run(splash);
            if (splash.PendingManagerMode != ManagerMode.None)
            {
                ManagerForm manager = new ManagerForm(layout, options, prefs, mirrorMode, splash.PendingManagerMode);
                Application.Run(manager);
                return manager.ExitCode;
            }
            return splash.ExitCode;
        }

        private static void ShowHelp()
        {
            StringBuilder sb = new StringBuilder();
            sb.AppendLine("OpenVTS-Live 启动器");
            sb.AppendLine();
            sb.AppendLine("用法：");
            sb.AppendLine("  OpenVTS-Live.exe                      启动软件（自动检测并准备运行环境）");
            sb.AppendLine("  OpenVTS-Live.exe --manage             打开环境管理（更新 / 依赖 / 语音模型）");
            sb.AppendLine("  OpenVTS-Live.exe --check              输出运行环境自检 JSON");
            sb.AppendLine("  OpenVTS-Live.exe --probe-ready        运行环境就绪时返回 0");
            sb.AppendLine("  OpenVTS-Live.exe --model-status       输出语音模型状态 JSON");
            sb.AppendLine("  OpenVTS-Live.exe --hardware-probe     输出 64 位显存与硬件推荐 JSON");
            sb.AppendLine("  OpenVTS-Live.exe --zipvoice-status    输出低档 OpenVoice V2 运行时状态 JSON");
            sb.AppendLine("  OpenVTS-Live.exe --set-tts-engine <low|medium|high>  切换语音档位");
            sb.AppendLine("  OpenVTS-Live.exe --check-update       输出软件更新检查 JSON");
            sb.AppendLine("  OpenVTS-Live.exe --download-models    下载缺失的语音模型");
            sb.AppendLine("  OpenVTS-Live.exe --maintain           修复运行依赖");
            sb.AppendLine("  OpenVTS-Live.exe --mirror-mode <auto|cn|global>  切换下载镜像模式");
            sb.AppendLine("  OpenVTS-Live.exe --help               显示本帮助");
            try { MessageBox.Show(sb.ToString(), "OpenVTS-Live", MessageBoxButtons.OK, MessageBoxIcon.Information); } catch { }
        }
    }
}

