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

[assembly: AssemblyTitle("NakaLive")]
[assembly: AssemblyDescription("NakaLive — 你的 AI 中之人（桌面启动器与环境管理）")]
[assembly: AssemblyCompany("NakaLive Contributors")]
[assembly: AssemblyProduct("NakaLive")]
[assembly: AssemblyCopyright("Copyright (c) NakaLive Contributors")]
[assembly: ComVisible(false)]

namespace OpenVTS.Launcher
{
    internal static class NativeMethods
    {
        [DllImport("user32.dll", EntryPoint = "SendMessageW", CharSet = CharSet.Unicode, ExactSpelling = true)]
        private static extern IntPtr SendMessageInternal(IntPtr hWnd, uint msg, IntPtr wParam, IntPtr lParam);

        [DllImport("user32.dll", EntryPoint = "ReleaseCapture", ExactSpelling = true)]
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

    internal static class StoragePolicy
    {
        public const long MinRuntimeFreeBytes = 512L * 1024 * 1024;

        public static string FormatBytes(long bytes)
        {
            double value = Math.Max(0.0, (double)bytes);
            if (value >= 1073741824.0) return (value / 1073741824.0).ToString("0.00", CultureInfo.InvariantCulture) + " GB";
            if (value >= 1048576.0) return (value / 1048576.0).ToString("0.0", CultureInfo.InvariantCulture) + " MB";
            if (value >= 1024.0) return (value / 1024.0).ToString("0.0", CultureInfo.InvariantCulture) + " KB";
            return ((long)value).ToString(CultureInfo.InvariantCulture) + " B";
        }

        public static Dictionary<string, string> BuildPaths(string dataDir)
        {
            string data = Path.GetFullPath(dataDir);
            string cache = Path.Combine(data, "cache");
            string runtime = Path.Combine(data, "runtime");
            string tts = Path.Combine(data, "tts_runtime");
            string hf = Path.Combine(tts, "hf_cache");
            string hfHub = Path.Combine(hf, "hub");
            Dictionary<string, string> paths = new Dictionary<string, string>();
            paths["DataDir"] = data;
            paths["TempDir"] = Path.Combine(data, "temp");
            paths["CacheDir"] = cache;
            paths["PipCacheDir"] = Path.Combine(cache, "pip");
            paths["PipConfigFile"] = Path.Combine(cache, "pip", "pip.ini");
            paths["UvCacheDir"] = Path.Combine(cache, "uv");
            paths["UvPythonDir"] = Path.Combine(runtime, "python");
            paths["UvToolDir"] = Path.Combine(cache, "uv-tools");
            paths["UvToolBinDir"] = Path.Combine(runtime, "uv-tools-bin");
            paths["TorchCacheDir"] = Path.Combine(cache, "torch");
            paths["XdgCacheDir"] = Path.Combine(cache, "xdg");
            paths["ModelScopeCacheDir"] = Path.Combine(cache, "modelscope");
            paths["MatplotlibCacheDir"] = Path.Combine(cache, "matplotlib");
            paths["NumbaCacheDir"] = Path.Combine(cache, "numba");
            paths["TritonCacheDir"] = Path.Combine(cache, "triton");
            paths["TorchInductorCacheDir"] = Path.Combine(cache, "torchinductor");
            paths["PythonUserBase"] = Path.Combine(runtime, "python-user");
            paths["TtsRuntimeDir"] = tts;
            paths["HfHome"] = hf;
            paths["HfHubCache"] = hfHub;
            paths["NltkDataDir"] = Path.Combine(tts, "nltk_data");
            paths["SttModelsDir"] = Path.Combine(data, "models", "stt");
            return paths;
        }

        public static long GetAvailableBytes(string path)
        {
            try
            {
                string probe = Path.GetFullPath(path);
                while (!Directory.Exists(probe) && !File.Exists(probe))
                {
                    string parent = Path.GetDirectoryName(probe);
                    if (string.IsNullOrEmpty(parent) || parent == probe) break;
                    probe = parent;
                }
                string root = Path.GetPathRoot(probe);
                if (string.IsNullOrEmpty(root)) return 0;
                DriveInfo drive = new DriveInfo(root);
                return Math.Max(0, drive.AvailableFreeSpace);
            }
            catch { return 0; }
        }

        public static bool EnsureWritable(string target, string purpose, out string error)
        {
            error = "";
            string full = Path.GetFullPath(target);
            if (!CheckReparseAncestors(full, purpose, out error)) return false;
            string probe = Path.Combine(full, ".openvts-write-probe-" + Process.GetCurrentProcess().Id.ToString(CultureInfo.InvariantCulture) + "-" + Guid.NewGuid().ToString("N"));
            try
            {
                Directory.CreateDirectory(full);
                FileAttributes attrs = File.GetAttributes(full);
                if ((attrs & FileAttributes.ReparsePoint) != 0)
                {
                    throw new IOException("目标目录是链接或联接点");
                }
                File.WriteAllText(probe, "ok", new UTF8Encoding(false));
                File.Delete(probe);
                return true;
            }
            catch (Exception ex)
            {
                try { if (File.Exists(probe)) File.Delete(probe); } catch { }
                error = "目标位置不可写，无法" + purpose + "。目标位置：" + full + "（" + ex.Message + "）。可用：" + FormatBytes(GetAvailableBytes(full)) + "。请检查磁盘是否只读或目录权限后重试。";
                return false;
            }
        }

        public static bool CheckReparseAncestors(string fullPath, string purpose, out string error)
        {
            error = "";
            try
            {
                string full = Path.GetFullPath(fullPath);
                string root = Path.GetPathRoot(full) ?? "";
                if (root.Length == 0) return true;
                string remainder = full.Substring(root.Length);
                string current = root;
                foreach (string segment in remainder.Split(new char[] { Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar }, StringSplitOptions.RemoveEmptyEntries))
                {
                    current = Path.Combine(current, segment);
                    if (!Directory.Exists(current) && !File.Exists(current)) continue;
                    FileAttributes attrs = File.GetAttributes(current);
                    if ((attrs & FileAttributes.ReparsePoint) != 0)
                    {
                        error = "目标位置不可写，无法" + purpose + "。目标路径包含符号链接或目录联接点：" + current + "（目标：" + full + "）；可用：" + FormatBytes(GetAvailableBytes(full)) + "。为防止写入其他磁盘已停止。";
                        return false;
                    }
                }
                return true;
            }
            catch (Exception ex)
            {
                error = "目标路径校验失败：" + ex.Message;
                return false;
            }
        }

        public static bool CheckMigrationAllowed(AppLayout layout, string mirrorMode, out string error)
        {
            error = "";
            if (layout == null || !File.Exists(layout.PythonConsoleExe) || !File.Exists(layout.LaunchAppPath)) return true;
            try
            {
                List<string> args = new List<string> { layout.LaunchAppPath, "--migration-blocker", "--data-dir", layout.DataDir };
                ProcessStartInfo psi = ChildCommands.CreateConsolePsi(layout, args, mirrorMode);
                ChildResult res = ChildCommands.RunCapture(psi, 60000);
                if (res.ExitCode == 0) return true;
                string json = JsonLite.FindJsonLine(res.StdOut);
                string message = json != null ? JsonLite.GetString(json, "message") : "";
                if (string.IsNullOrEmpty(message))
                    message = "旧版资源迁移未完成，请先启动主程序处理迁移提示后再安装语音组件。";
                error = message;
                return false;
            }
            catch (Exception ex)
            {
                error = "无法检查旧版资源迁移状态：" + ex.Message;
                return false;
            }
        }

        public static bool EnsureReady(string target, long requiredBytes, string purpose, out string error)
        {
            if (!EnsureWritable(target, purpose, out error)) return false;
            long needed = Math.Max(0, requiredBytes);
            long available = GetAvailableBytes(target);
            if (available < needed)
            {
                error = "磁盘空间不足，无法" + purpose + "。目标位置：" + Path.GetFullPath(target) + "；需要：" + FormatBytes(needed) + "；可用：" + FormatBytes(available) + "。请清理空间或更换安装位置后重试。";
                return false;
            }
            return true;
        }

        public static void ApplyEnvironment(ProcessStartInfo psi, AppLayout layout)
        {
            if (psi == null || layout == null || string.IsNullOrEmpty(layout.DataDir)) return;
            Dictionary<string, string> p = BuildPaths(layout.DataDir);
            List<string> inheritedHf = new List<string>();
            HashSet<string> seenHf = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            Action<string> addRoot = delegate(string raw)
            {
                if (string.IsNullOrEmpty(raw)) return;
                string expanded = raw.Trim();
                if (expanded.Length == 0) return;
                try { expanded = Path.GetFullPath(expanded); } catch { }
                if (seenHf.Add(expanded)) inheritedHf.Add(expanded);
            };
            Func<string, string> readEnv = delegate(string key)
            {
                try
                {
                    string value = psi.EnvironmentVariables[key];
                    if (!string.IsNullOrEmpty(value)) return value;
                }
                catch { }
                try { return Environment.GetEnvironmentVariable(key) ?? ""; } catch { return ""; }
            };
            string existingRoots = readEnv("OPENVTS_INHERITED_HF_ROOTS");
            if (!string.IsNullOrEmpty(existingRoots))
            {
                foreach (string item in existingRoots.Split(Path.PathSeparator)) addRoot(item);
            }
            foreach (string key in new string[] { "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE", "PYTORCH_TRANSFORMERS_CACHE", "PYTORCH_PRETRAINED_BERT_CACHE" })
            {
                string raw = readEnv(key);
                if (string.IsNullOrEmpty(raw)) continue;
                addRoot(raw);
                try { if (!string.Equals(Path.GetFileName(raw.TrimEnd('\\', '/')), "hub", StringComparison.OrdinalIgnoreCase)) addRoot(Path.Combine(raw, "hub")); } catch { }
            }
            string hfHome = readEnv("HF_HOME");
            if (!string.IsNullOrEmpty(hfHome)) { addRoot(hfHome); addRoot(Path.Combine(hfHome, "hub")); }
            string xdg = readEnv("XDG_CACHE_HOME");
            if (!string.IsNullOrEmpty(xdg))
            {
                addRoot(Path.Combine(xdg, "huggingface"));
                addRoot(Path.Combine(xdg, "huggingface", "hub"));
            }
            string userProfile = readEnv("USERPROFILE");
            if (string.IsNullOrEmpty(userProfile)) { try { userProfile = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile); } catch { } }
            if (!string.IsNullOrEmpty(userProfile))
            {
                addRoot(Path.Combine(userProfile, ".cache", "huggingface", "hub"));
                addRoot(Path.Combine(userProfile, ".cache", "huggingface"));
            }
            if (inheritedHf.Count > 0)
                psi.EnvironmentVariables["OPENVTS_INHERITED_HF_ROOTS"] = string.Join(Path.PathSeparator.ToString(), inheritedHf.ToArray());
            try
            {
                foreach (string key in new string[] { "PIP_TARGET", "PIP_PREFIX", "PIP_ROOT", "PIP_BUILD_TRACKER", "PYTHONHOME" })
                {
                    psi.EnvironmentVariables.Remove(key);
                }
            }
            catch { }
            psi.EnvironmentVariables["TEMP"] = p["TempDir"];
            psi.EnvironmentVariables["TMP"] = p["TempDir"];
            psi.EnvironmentVariables["TMPDIR"] = p["TempDir"];
            psi.EnvironmentVariables["PIP_CACHE_DIR"] = p["PipCacheDir"];
            psi.EnvironmentVariables["PIP_CONFIG_FILE"] = p["PipConfigFile"];
            psi.EnvironmentVariables["UV_CACHE_DIR"] = p["UvCacheDir"];
            psi.EnvironmentVariables["UV_PYTHON_INSTALL_DIR"] = p["UvPythonDir"];
            psi.EnvironmentVariables["UV_TOOL_DIR"] = p["UvToolDir"];
            psi.EnvironmentVariables["UV_TOOL_BIN_DIR"] = p["UvToolBinDir"];
            psi.EnvironmentVariables["HF_HOME"] = p["HfHome"];
            psi.EnvironmentVariables["HF_HUB_CACHE"] = p["HfHubCache"];
            psi.EnvironmentVariables["HUGGINGFACE_HUB_CACHE"] = p["HfHubCache"];
            psi.EnvironmentVariables["TRANSFORMERS_CACHE"] = p["HfHubCache"];
            psi.EnvironmentVariables["PYTORCH_TRANSFORMERS_CACHE"] = p["HfHubCache"];
            psi.EnvironmentVariables["PYTORCH_PRETRAINED_BERT_CACHE"] = p["HfHubCache"];
            psi.EnvironmentVariables["HF_DATASETS_CACHE"] = Path.Combine(p["HfHome"], "datasets");
            psi.EnvironmentVariables["HF_MODULES_CACHE"] = Path.Combine(p["HfHome"], "modules");
            psi.EnvironmentVariables["HF_ASSETS_CACHE"] = Path.Combine(p["HfHome"], "assets");
            psi.EnvironmentVariables["MODELSCOPE_CACHE"] = p["ModelScopeCacheDir"];
            psi.EnvironmentVariables["MODELSCOPE_CACHE_DIR"] = p["ModelScopeCacheDir"];
            psi.EnvironmentVariables["TORCH_HOME"] = p["TorchCacheDir"];
            psi.EnvironmentVariables["TORCH_HUB_DIR"] = Path.Combine(p["TorchCacheDir"], "hub");
            psi.EnvironmentVariables["XDG_CACHE_HOME"] = Path.Combine(p["XdgCacheDir"], "cache");
            psi.EnvironmentVariables["XDG_DATA_HOME"] = Path.Combine(p["XdgCacheDir"], "data");
            psi.EnvironmentVariables["MPLCONFIGDIR"] = p["MatplotlibCacheDir"];
            psi.EnvironmentVariables["NUMBA_CACHE_DIR"] = p["NumbaCacheDir"];
            psi.EnvironmentVariables["TRITON_CACHE_DIR"] = p["TritonCacheDir"];
            psi.EnvironmentVariables["TORCHINDUCTOR_CACHE_DIR"] = p["TorchInductorCacheDir"];
            psi.EnvironmentVariables["PYTHONUSERBASE"] = p["PythonUserBase"];
            psi.EnvironmentVariables["NLTK_DATA"] = p["NltkDataDir"];
            psi.EnvironmentVariables["VOICELAB_CACHE_DIR"] = Path.Combine(p["TtsRuntimeDir"], ".cache");
            psi.EnvironmentVariables["OPENVTS_APP_VERSION"] = AppVersion.Text(layout);
            if (psi.EnvironmentVariables["OPENVTS_INHERITED_SYSTEM_TEMP"] == null || psi.EnvironmentVariables["OPENVTS_INHERITED_SYSTEM_TEMP"].Length == 0)
            {
                try { psi.EnvironmentVariables["OPENVTS_INHERITED_SYSTEM_TEMP"] = Path.GetTempPath(); } catch { }
            }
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

        public static string NextMirror(string current)
        {
            string normalized = NormalizeMirror(current);
            if (normalized == "auto") return "cn";
            if (normalized == "cn") return "global";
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
                            prefs.MirrorModeExplicit = (rawMode == "cn" || rawMode == "global");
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

    internal static class ErrorFormatter
    {
        public static string ToFriendlyChinese(string rawError, string fallback)
        {
            if (string.IsNullOrEmpty(rawError)) return fallback;
            string clean = FailureLogging.SanitizeText(rawError).Trim();
            if (clean.Length == 0) return fallback;
            string lower = clean.ToLowerInvariant();
            if (lower.IndexOf("no module named", StringComparison.Ordinal) >= 0
                || lower.IndexOf("modulenotfounderror", StringComparison.Ordinal) >= 0
                || lower.IndexOf("应用组件恢复", StringComparison.Ordinal) >= 0
                || lower.IndexOf("校验失败", StringComparison.Ordinal) >= 0
                || lower.IndexOf("导入失败", StringComparison.Ordinal) >= 0)
            {
                return Theme.Truncate(clean, 220);
            }
            if (lower.IndexOf("no space", StringComparison.Ordinal) >= 0
                || lower.IndexOf("disk full", StringComparison.Ordinal) >= 0
                || lower.IndexOf("not enough space", StringComparison.Ordinal) >= 0
                || lower.IndexOf("磁盘空间不足", StringComparison.Ordinal) >= 0)
            {
                if (clean.IndexOf("磁盘空间不足", StringComparison.Ordinal) >= 0) return Theme.Truncate(clean, 220);
                return "磁盘空间不足，请清理空间或更换安装位置后重试。";
            }
            if (lower.IndexOf("符号链接", StringComparison.Ordinal) >= 0
                || lower.IndexOf("目录联接点", StringComparison.Ordinal) >= 0
                || lower.IndexOf("reparse", StringComparison.Ordinal) >= 0
                || lower.IndexOf("junction", StringComparison.Ordinal) >= 0)
            {
                if (clean.IndexOf("符号链接", StringComparison.Ordinal) >= 0
                    || clean.IndexOf("目录联接点", StringComparison.Ordinal) >= 0)
                {
                    return Theme.Truncate(clean, 220);
                }
                return "目标路径包含符号链接或目录联接点，已停止写入，请更换安装位置后重试。";
            }
            if (lower.IndexOf("access is denied", StringComparison.Ordinal) >= 0
                || lower.IndexOf("permission", StringComparison.Ordinal) >= 0
                || lower.IndexOf("unauthorized", StringComparison.Ordinal) >= 0
                || lower.IndexOf("拒绝访问", StringComparison.Ordinal) >= 0
                || lower.IndexOf("不可写", StringComparison.Ordinal) >= 0)
            {
                if (clean.IndexOf("不可写", StringComparison.Ordinal) >= 0)
                {
                    return Theme.Truncate(clean, 220);
                }
                return "文件权限不足，请检查杀毒软件拦截或目录写入权限后重试。";
            }
            if (lower.IndexOf("storage_operation.lock", StringComparison.Ordinal) >= 0
                || lower.IndexOf("正在进行", StringComparison.Ordinal) >= 0
                || lower.IndexOf("operation lock", StringComparison.Ordinal) >= 0)
            {
                return Theme.Truncate(clean, 220);
            }
            if (lower.IndexOf("timed out", StringComparison.Ordinal) >= 0
                || lower.IndexOf("timeout", StringComparison.Ordinal) >= 0
                || lower.IndexOf("connection", StringComparison.Ordinal) >= 0
                || lower.IndexOf("network", StringComparison.Ordinal) >= 0
                || lower.IndexOf("name resolution", StringComparison.Ordinal) >= 0
                || lower.IndexOf("could not resolve", StringComparison.Ordinal) >= 0
                || lower.IndexOf("ssl", StringComparison.Ordinal) >= 0
                || lower.IndexOf("http", StringComparison.Ordinal) >= 0
                || lower.IndexOf("dns", StringComparison.Ordinal) >= 0)
            {
                return "网络连接异常，请检查网络或切换下载源后重试。";
            }
            foreach (char ch in clean)
            {
                if (ch >= '\u4e00' && ch <= '\u9fff')
                {
                    return Theme.Truncate(clean, 220);
                }
            }
            if (clean.Length <= 180) return clean;
            return fallback;
        }
    }

    internal delegate DialogResult FailureConfirmHandler(string title, string body);
    internal delegate bool FailureOpenLogHandler(string logPath, out string error);
    internal delegate void FailureNotifyHandler(string title, string body, bool error);

    internal sealed class FailureReportResult
    {
        public bool LogWritten;
        public string LogPath = "";
        public string WriteError = "";
        public bool Prompted;
        public bool OpenAttempted;
        public bool OpenSucceeded;
        public string OpenError = "";
        public bool FallbackShown;
        public string FallbackMessage = "";
    }

    internal sealed class FailureAttempt
    {
        private readonly object sync = new object();
        private readonly List<string> outputLines = new List<string>();
        private readonly List<string> actualSources = new List<string>();
        private int omittedLines = 0;
        private int capturedChars = 0;
        private string action = "";
        private string stage = "";
        private string mirrorMode = "auto";
        private string cause = "";
        private string selectedSource = "";
        private string lastErrorLine = "";
        private string lastMeaningfulLine = "";
        private int exitCode = int.MinValue;
        private bool reported = false;
        private string reportPath = "";
        private FailureReportResult reportResult;

        public readonly string Id = Guid.NewGuid().ToString("N");
        public readonly DateTime StartedUtc = DateTime.UtcNow;

        public string Action
        {
            get { lock (sync) { return action; } }
            set { lock (sync) { action = value ?? ""; } }
        }

        public string Stage
        {
            get { lock (sync) { return stage; } }
        }

        public string MirrorMode
        {
            get { lock (sync) { return mirrorMode; } }
        }

        public string Cause
        {
            get { lock (sync) { return cause; } }
        }

        public string ReportPath
        {
            get { lock (sync) { return reportPath; } }
            set { lock (sync) { reportPath = value ?? ""; } }
        }

        public bool HasExitCode
        {
            get { lock (sync) { return exitCode != int.MinValue; } }
        }

        public int ExitCode
        {
            get { lock (sync) { return exitCode; } }
            set { lock (sync) { exitCode = value; } }
        }

        public FailureAttempt(string actionText, string mirrorModeText)
        {
            action = actionText ?? "OpenVTS-Live";
            mirrorMode = FailureLogging.NormalizeMirror(mirrorModeText);
            stage = "准备";
        }

        public void SetStage(string value)
        {
            if (string.IsNullOrEmpty(value)) return;
            lock (sync) { stage = FailureLogging.SanitizeText(value.Trim()); }
        }

        public void SetCause(string value)
        {
            if (string.IsNullOrEmpty(value)) return;
            string clean = FailureLogging.SanitizeText(value.Trim());
            if (clean.Length == 0) return;
            lock (sync) { cause = clean; }
        }

        public void SetSelectedSource(string value)
        {
            if (string.IsNullOrEmpty(value)) return;
            string clean = FailureLogging.SanitizeSource(value);
            if (clean.Length == 0) return;
            lock (sync) { selectedSource = clean; }
        }

        public void SetExitCode(int value)
        {
            lock (sync) { exitCode = value; }
        }

        public string GetSelectedSource()
        {
            lock (sync) { return selectedSource; }
        }

        public string EffectiveCause()
        {
            lock (sync)
            {
                if (!string.IsNullOrEmpty(cause)) return cause;
                if (!string.IsNullOrEmpty(lastErrorLine)) return lastErrorLine;
                return lastMeaningfulLine;
            }
        }

        public string LastMeaningfulLine
        {
            get { lock (sync) { return lastMeaningfulLine; } }
        }

        public void RecordStdout(string line)
        {
            RecordOutput("stdout", line);
        }

        public void RecordStderr(string line)
        {
            RecordOutput("stderr", line);
        }

        public void AddRelatedLogTail(string path, int maxLines)
        {
            if (string.IsNullOrEmpty(path) || !File.Exists(path)) return;
            List<string> tail = new List<string>();
            try
            {
                using (FileStream stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete))
                using (StreamReader reader = new StreamReader(stream, Encoding.UTF8, true))
                {
                    string line;
                    while ((line = reader.ReadLine()) != null)
                    {
                        tail.Add(line);
                        if (tail.Count > maxLines) tail.RemoveAt(0);
                    }
                }
            }
            catch
            {
                return;
            }
            foreach (string line in tail)
            {
                RecordOutput("launch.log", line);
            }
        }

        private void RecordOutput(string stream, string line)
        {
            if (line == null) return;
            string raw = line.TrimEnd('\r', '\n');
            if (raw.Trim().Length == 0) return;
            if (raw.StartsWith("#< CLIXML", StringComparison.Ordinal)) return;
            string safe = FailureLogging.SanitizeText(raw);
            if (safe.Length > 2000) safe = safe.Substring(0, 1980) + " ...[truncated]";
            string formatted = "[" + DateTime.UtcNow.ToString("HH:mm:ss.fff", CultureInfo.InvariantCulture) + " UTC] [" + stream + "] " + safe;
            lock (sync)
            {
                ObserveLineLocked(raw);
                outputLines.Add(formatted);
                capturedChars += formatted.Length;
                while (outputLines.Count > 0 && (outputLines.Count > FailureLogging.MaxCapturedLines || capturedChars > FailureLogging.MaxCapturedChars))
                {
                    capturedChars -= outputLines[0].Length;
                    outputLines.RemoveAt(0);
                    omittedLines++;
                }
            }
        }

        private void ObserveLineLocked(string line)
        {
            string trimmed = line.Trim();
            if (trimmed.Length == 0) return;
            foreach (Match match in Regex.Matches(trimmed, @"(?i)https?://[^\s""'<>]+"))
            {
                string source = FailureLogging.SanitizeSource(match.Value);
                if (source.Length == 0) continue;
                if (actualSources.Contains(source)) continue;
                if (actualSources.Count >= 20) break;
                actualSources.Add(source);
                if (string.IsNullOrEmpty(selectedSource)) selectedSource = source;
            }
            bool progress = trimmed.StartsWith("[DL]", StringComparison.Ordinal)
                || trimmed.StartsWith("[PIP_DL]", StringComparison.Ordinal)
                || trimmed.StartsWith("[PROGRESS]", StringComparison.Ordinal)
                || trimmed.StartsWith("[STAGE]", StringComparison.Ordinal);
            if (!progress)
            {
                lastMeaningfulLine = FailureLogging.SanitizeText(trimmed);
            }
            if (trimmed.IndexOf("[1/4]", StringComparison.Ordinal) >= 0) stage = "检查便携版 Python 运行环境";
            else if (trimmed.IndexOf("[2/4]", StringComparison.Ordinal) >= 0) stage = "下载 Python 3.11.9 便携包";
            else if (trimmed.IndexOf("[3/4]", StringComparison.Ordinal) >= 0) stage = "配置便携 Python 与 pip";
            else if (trimmed.IndexOf("[4/4]", StringComparison.Ordinal) >= 0) stage = "安装运行依赖与应用组件";
            else if (trimmed.IndexOf("正在恢复应用组件", StringComparison.Ordinal) >= 0) stage = "恢复应用组件";
            else if (trimmed.IndexOf("正在准备运行依赖", StringComparison.Ordinal) >= 0) stage = "安装运行依赖";
            else if (trimmed.IndexOf("正在检查旧版存储资源", StringComparison.Ordinal) >= 0) stage = "检查旧版存储资源迁移";
            else if (trimmed.IndexOf("正在尝试下载", StringComparison.Ordinal) >= 0)
            {
                if (trimmed.IndexOf("Python", StringComparison.OrdinalIgnoreCase) >= 0) stage = "下载 Python 3.11.9 便携包";
                else if (trimmed.IndexOf("更新包", StringComparison.Ordinal) >= 0) stage = "下载更新包";
                else if (trimmed.IndexOf("语音模型", StringComparison.Ordinal) >= 0) stage = "下载语音模型";
                else stage = "下载安装文件";
            }
            else if (trimmed.IndexOf("正在安装 pip", StringComparison.Ordinal) >= 0) stage = "安装 pip";
            else if (trimmed.IndexOf("安装内置应用组件", StringComparison.Ordinal) >= 0) stage = "安装内置应用组件";
            else if (trimmed.IndexOf("正在安装说话声音", StringComparison.Ordinal) >= 0) stage = "安装说话声音";
            else if (trimmed.IndexOf("正在下载更新包", StringComparison.Ordinal) >= 0) stage = "下载更新包";
            else if (trimmed.IndexOf("正在下载语音模型", StringComparison.Ordinal) >= 0
                || trimmed.IndexOf("正在准备下载语音模型", StringComparison.Ordinal) >= 0) stage = "下载语音模型";

            bool looksLikeError = trimmed.StartsWith("[ERROR]", StringComparison.OrdinalIgnoreCase)
                || trimmed.StartsWith("ERROR:", StringComparison.OrdinalIgnoreCase)
                || trimmed.StartsWith("FATAL:", StringComparison.OrdinalIgnoreCase)
                || trimmed.StartsWith("CRITICAL:", StringComparison.OrdinalIgnoreCase)
                || trimmed.IndexOf("Bootstrap failed", StringComparison.OrdinalIgnoreCase) >= 0
                || trimmed.IndexOf("启动环境准备失败", StringComparison.Ordinal) >= 0
                || trimmed.IndexOf("运行依赖准备失败", StringComparison.Ordinal) >= 0
                || trimmed.IndexOf("应用组件恢复失败", StringComparison.Ordinal) >= 0
                || trimmed.IndexOf("应用组件恢复后校验失败", StringComparison.Ordinal) >= 0
                || trimmed.IndexOf("No module named", StringComparison.OrdinalIgnoreCase) >= 0
                || trimmed.IndexOf("ModuleNotFoundError", StringComparison.Ordinal) >= 0
                || trimmed.IndexOf("磁盘空间不足", StringComparison.Ordinal) >= 0
                || trimmed.IndexOf("目标位置不可写", StringComparison.Ordinal) >= 0
                || trimmed.IndexOf("符号链接或目录联接点", StringComparison.Ordinal) >= 0
                || trimmed.IndexOf("拒绝访问", StringComparison.Ordinal) >= 0
                || trimmed.IndexOf("Access is denied", StringComparison.OrdinalIgnoreCase) >= 0
                || trimmed.IndexOf("失败：", StringComparison.Ordinal) >= 0
                || trimmed.IndexOf("失败（", StringComparison.Ordinal) >= 0;
            if (looksLikeError && !trimmed.StartsWith("Traceback", StringComparison.OrdinalIgnoreCase))
            {
                lastErrorLine = FailureLogging.SanitizeText(trimmed);
            }
        }

        public List<string> SnapshotLines(out int omitted)
        {
            lock (sync)
            {
                omitted = omittedLines;
                return new List<string>(outputLines);
            }
        }

        public List<string> SnapshotSources()
        {
            lock (sync) { return new List<string>(actualSources); }
        }

        public bool TryBeginReport(out FailureReportResult existing)
        {
            lock (sync)
            {
                if (reported)
                {
                    existing = reportResult;
                    return false;
                }
                reported = true;
                existing = null;
                return true;
            }
        }

        public void StoreReportResult(FailureReportResult result)
        {
            lock (sync)
            {
                reportResult = result;
                if (result != null && result.LogWritten) reportPath = result.LogPath;
            }
        }
    }

    internal static class FailureLogging
    {
        public const long MaxRollingLogBytes = 1024L * 1024L;
        public const int MaxRollingBackups = 2;
        public const int MaxFailureReports = 8;
        public const int MaxCapturedLines = 320;
        public const int MaxCapturedChars = 160000;

        public static FailureConfirmHandler ConfirmDialog = DefaultConfirmDialog;
        public static FailureOpenLogHandler OpenLog = DefaultOpenLog;
        public static FailureNotifyHandler Notify = DefaultNotify;

        public static string NormalizeMirror(string value)
        {
            string normalized = (value ?? "").Trim().ToLowerInvariant();
            if (normalized == "cn" || normalized == "global" || normalized == "auto") return normalized;
            return "auto";
        }

        public static string MirrorLabel(string value)
        {
            string normalized = NormalizeMirror(value);
            if (normalized == "cn") return "国内源";
            if (normalized == "global") return "海外源";
            return "自动选择";
        }

        public static FailureAttempt NewAttempt(string action, string mirrorMode)
        {
            FailureAttempt attempt = new FailureAttempt(action, mirrorMode);
            string overrideSource = "";
            try { overrideSource = Environment.GetEnvironmentVariable("OPENVTS_PIP_INDEX") ?? ""; } catch { }
            if (!string.IsNullOrEmpty(overrideSource)) attempt.SetSelectedSource(overrideSource);
            return attempt;
        }

        public static string SanitizeSource(string raw)
        {
            if (string.IsNullOrEmpty(raw)) return "";
            string value = raw.Trim().TrimEnd('.', ',', ';', ':', '!', '?', ')', ']', '}', '>', '\u3002', '\uff0c', '\uff1b', '\uff09', '\u300b', '\u300d');
            if (value.Length == 0) return "";
            value = Regex.Replace(value, @"(?i)^([a-z][a-z0-9+.\-]*://)[^/@\s]+@", "$1");
            int hash = value.IndexOf('#');
            if (hash >= 0) value = value.Substring(0, hash);
            int query = value.IndexOf('?');
            if (query >= 0) value = value.Substring(0, query);
            try
            {
                Uri uri;
                if (Uri.TryCreate(value, UriKind.Absolute, out uri)
                    && (uri.Scheme == Uri.UriSchemeHttp || uri.Scheme == Uri.UriSchemeHttps))
                {
                    string authority = uri.Authority;
                    int at = authority.LastIndexOf('@');
                    if (at >= 0) authority = authority.Substring(at + 1);
                    return uri.Scheme + "://" + authority + uri.AbsolutePath;
                }
            }
            catch { }
            return SanitizeText(value);
        }

        public static string SanitizeText(string text)
        {
            if (string.IsNullOrEmpty(text)) return "";
            string value = text;
            value = Regex.Replace(value, @"(?i)\b(https?|ftp|socks5?)://[^/@\s]+@", "$1://***@");
            value = Regex.Replace(value, @"(?i)\b(https?://[^\s""'<>?#]+)\?[^\s""'<>]*", "$1");
            value = Regex.Replace(value, @"(?i)(https?://[^\s""'<>#]*)#[^\s""'<>]*", "$1");
            value = Regex.Replace(value, @"(?i)\b(Bearer|Basic)\s+[A-Za-z0-9._~+/=\-]{6,}", "$1 ***");
            value = Regex.Replace(value, @"(?i)\bsk-[A-Za-z0-9_\-]{6,}", "***");
            value = Regex.Replace(value, @"(?i)(\b(?:proxy[-_]?)?authorization\s*[:=]\s*)[^\r\n]+", "$1***");
            value = Regex.Replace(value, @"(?i)(\b(?:proxy[-_]?)?cookie\s*[:=]\s*)(?:""[^""]*""|'[^']*'|[^\r\n]+)", "$1***");
            value = Regex.Replace(value, @"(?i)(\b(?:proxy[-_]?password|api[-_]?key|apikey|access[-_]?token|refresh[-_]?token|token|secret|password|passwd|pwd|credential)\s*[:=]\s*)(?:""[^""]*""|'[^']*'|[^\s,;}{]+)", "$1***");
            value = Regex.Replace(value, @"(?i)([?&](?:key|api[_-]?key|apikey|token|access[_-]?token|refresh[_-]?token|auth|secret|sig|signature|sessdata|password|passwd|proxy|credential|session|code)=)[^&#\s]+", "$1***");
            return value;
        }

        public static string TruncateForDialog(string value, int maxChars)
        {
            if (string.IsNullOrEmpty(value)) return "";
            string clean = value.Replace("\r", " ").Replace("\n", " ").Trim();
            if (clean.Length <= maxChars) return clean;
            return clean.Substring(0, Math.Max(1, maxChars - 3)) + "...";
        }

        public static FailureReportResult Report(
            FailureAttempt attempt,
            string dataDir,
            string appVersion,
            string layoutLabel,
            bool interactive)
        {
            FailureReportResult existing;
            if (attempt == null)
            {
                attempt = NewAttempt("OpenVTS-Live", "auto");
            }
            if (!attempt.TryBeginReport(out existing))
            {
                return existing ?? new FailureReportResult();
            }

            FailureReportResult result = new FailureReportResult();
            attempt.StoreReportResult(result);
            string cause = attempt.EffectiveCause();
            if (cause.Length == 0) cause = "未知错误";
            string action = string.IsNullOrEmpty(attempt.Action) ? "OpenVTS-Live" : attempt.Action;
            string stage = string.IsNullOrEmpty(attempt.Stage) ? "准备" : attempt.Stage;
            string logsDir = "";
            string attemptedPath = "";
            try
            {
                if (string.IsNullOrWhiteSpace(dataDir))
                {
                    throw new IOException("应用数据目录为空，无法写入日志。");
                }
                logsDir = Path.Combine(Path.GetFullPath(dataDir ?? ""), "logs");
                attemptedPath = Path.Combine(
                    logsDir,
                    "launcher-failure-" +
                    DateTime.UtcNow.ToString("yyyyMMdd-HHmmss-fff", CultureInfo.InvariantCulture) + "-" +
                    Process.GetCurrentProcess().Id.ToString(CultureInfo.InvariantCulture) + "-" +
                    Guid.NewGuid().ToString("N").Substring(0, 6) + ".log");
                EnsureLogsDirectorySafe(dataDir, logsDir);
                string reportText = BuildReportText(attempt, appVersion, layoutLabel, attemptedPath);
                byte[] bytes = new UTF8Encoding(false).GetBytes(reportText);
                using (FileStream stream = new FileStream(attemptedPath, FileMode.CreateNew, FileAccess.Write, FileShare.Read))
                {
                    stream.Write(bytes, 0, bytes.Length);
                    stream.Flush();
                }
                result.LogWritten = true;
                result.LogPath = attemptedPath;
                attempt.ReportPath = attemptedPath;
                AppendRollingLog(logsDir, "failure action=" + action + " stage=" + stage + " exit_code=" + ExitCodeText(attempt) + " cause=" + TruncateForDialog(cause, 240) + " log=" + attemptedPath);
                PruneFailureReports(logsDir);
            }
            catch (Exception ex)
            {
                result.WriteError = ex.GetType().Name + ": " + ex.Message;
                result.LogPath = attemptedPath;
                string body =
                    action + "失败。\n\n" +
                    "失败阶段：" + stage + "\n" +
                    "原因：" + TruncateForDialog(cause, 360) + "\n\n" +
                    "日志无法写入：\n" + (attemptedPath.Length > 0 ? attemptedPath : logsDir) + "\n" +
                    "错误：" + result.WriteError + "\n\n" +
                    "请检查目标目录是否只读、磁盘空间是否充足或是否存在链接/权限限制。";
                result.FallbackMessage = body;
                if (interactive)
                {
                    result.FallbackShown = true;
                    SafeNotify("OpenVTS-Live 失败日志", body, true);
                }
                else
                {
                    TryWriteStderr("OpenVTS-Live 失败：" + action + "；" + cause + "；日志无法写入：" + attemptedPath + "（" + result.WriteError + "）");
                }
                attempt.StoreReportResult(result);
                return result;
            }

            string dialogBody =
                action + "失败。\n\n" +
                "失败阶段：" + stage + "\n" +
                "原因：" + TruncateForDialog(cause, 420) + "\n\n" +
                "本次日志已保存：\n" + result.LogPath + "\n\n" +
                "是否使用系统记事本打开本次日志？\n" +
                "点击“确定”打开日志；点击“取消”或关闭窗口不会打开。";

            if (!interactive)
            {
                TryWriteStderr("OpenVTS-Live 失败：" + action + "；阶段：" + stage + "；原因：" + cause + "；日志：" + result.LogPath);
                return result;
            }

            DialogResult choice = DialogResult.Cancel;
            result.Prompted = true;
            try
            {
                choice = ConfirmDialog("OpenVTS-Live 失败日志", dialogBody);
            }
            catch
            {
                choice = DialogResult.Cancel;
            }
            if (choice != DialogResult.OK)
            {
                return result;
            }

            result.OpenAttempted = true;
            string openError = "";
            bool opened = false;
            try
            {
                if (!IsPathInside(result.LogPath, logsDir))
                {
                    openError = "日志路径不在当前应用的日志目录内，已拒绝打开。";
                }
                else
                {
                    opened = OpenLog(result.LogPath, out openError);
                }
            }
            catch (Exception ex)
            {
                opened = false;
                openError = ex.Message;
            }
            if (opened)
            {
                result.OpenSucceeded = true;
                return result;
            }

            result.OpenError = string.IsNullOrEmpty(openError) ? "系统记事本启动失败。" : openError;
            string fallback =
                "日志已保存，但无法使用系统记事本打开。\n\n" +
                "日志位置：\n" + result.LogPath + "\n\n" +
                "错误：" + result.OpenError + "\n\n" +
                "请稍后手动用记事本打开上述日志文件。";
            result.FallbackMessage = fallback;
            result.FallbackShown = true;
            SafeNotify("无法打开日志", fallback, true);
            return result;
        }

        public static void AppendRollingLog(string logsDir, string line)
        {
            if (string.IsNullOrEmpty(logsDir) || line == null) return;
            try
            {
                Directory.CreateDirectory(logsDir);
                string path = Path.Combine(logsDir, "launcher.log");
                string formatted = "[" + DateTime.UtcNow.ToString("yyyy-MM-dd HH:mm:ss", CultureInfo.InvariantCulture) + " UTC] " + SanitizeText(line) + Environment.NewLine;
                long pending = Encoding.UTF8.GetByteCount(formatted);
                if (File.Exists(path))
                {
                    long size = new FileInfo(path).Length;
                    if (size > 0 && size + pending > MaxRollingLogBytes)
                    {
                        RotateRollingFile(path);
                    }
                }
                File.AppendAllText(path, formatted, new UTF8Encoding(false));
            }
            catch { }
        }

        public static string BuildNotepadArguments(string logPath)
        {
            return QuoteArgument(logPath);
        }

        public static bool TryOpenInNotepad(string logPath, out string error)
        {
            return DefaultOpenLog(logPath, out error);
        }

        private static void RotateRollingFile(string path)
        {
            try
            {
                for (int index = MaxRollingBackups; index >= 1; index--)
                {
                    string destination = path + "." + index.ToString(CultureInfo.InvariantCulture);
                    string source = index == 1 ? path : path + "." + (index - 1).ToString(CultureInfo.InvariantCulture);
                    if (File.Exists(destination)) File.Delete(destination);
                    if (File.Exists(source)) File.Move(source, destination);
                }
            }
            catch { }
        }

        private static void PruneFailureReports(string logsDir)
        {
            try
            {
                string[] files = Directory.GetFiles(logsDir, "launcher-failure-*.log");
                if (files.Length <= MaxFailureReports) return;
                Array.Sort(files, delegate(string left, string right)
                {
                    return File.GetLastWriteTimeUtc(right).CompareTo(File.GetLastWriteTimeUtc(left));
                });
                for (int i = MaxFailureReports; i < files.Length; i++)
                {
                    try { File.Delete(files[i]); } catch { }
                }
            }
            catch { }
        }

        private static void EnsureLogsDirectorySafe(string dataDir, string logsDir)
        {
            if (string.IsNullOrEmpty(dataDir)) throw new IOException("数据目录为空，无法写入日志。");
            string fullData = Path.GetFullPath(dataDir);
            string fullLogs = Path.GetFullPath(logsDir);
            if (!IsPathInside(fullLogs, fullData))
            {
                throw new IOException("日志目录不在应用数据目录内：" + fullLogs);
            }
            CheckNoReparse(fullData, fullLogs + Path.DirectorySeparatorChar + "launch.log");
            Directory.CreateDirectory(fullLogs);
            if ((File.GetAttributes(fullLogs) & FileAttributes.ReparsePoint) != 0)
            {
                throw new IOException("日志目录是符号链接或目录联接点：" + fullLogs);
            }
        }

        private static void CheckNoReparse(string root, string target)
        {
            string fullRoot = Path.GetFullPath(root);
            string fullTarget = Path.GetFullPath(target);
            if (!IsPathInside(fullTarget, fullRoot)) return;
            if (Directory.Exists(fullRoot)
                && (File.GetAttributes(fullRoot) & FileAttributes.ReparsePoint) != 0)
            {
                throw new IOException("目标路径包含符号链接或目录联接点：" + fullRoot);
            }
            string relative = fullTarget.Substring(fullRoot.TrimEnd('\\', '/').Length).TrimStart('\\', '/');
            string current = fullRoot;
            foreach (string segment in relative.Split(new char[] { '\\', '/' }, StringSplitOptions.RemoveEmptyEntries))
            {
                current = Path.Combine(current, segment);
                if (!Directory.Exists(current) && !File.Exists(current)) continue;
                if ((File.GetAttributes(current) & FileAttributes.ReparsePoint) != 0)
                {
                    throw new IOException("目标路径包含符号链接或目录联接点：" + current);
                }
            }
        }

        private static bool IsPathInside(string path, string root)
        {
            try
            {
                string fullPath = Path.GetFullPath(path);
                string fullRoot = Path.GetFullPath(root).TrimEnd('\\', '/') + Path.DirectorySeparatorChar;
                return fullPath.StartsWith(fullRoot, StringComparison.OrdinalIgnoreCase)
                    || string.Equals(fullPath, fullRoot.TrimEnd(Path.DirectorySeparatorChar), StringComparison.OrdinalIgnoreCase);
            }
            catch { return false; }
        }

        private static string BuildReportText(FailureAttempt attempt, string appVersion, string layoutLabel, string logPath)
        {
            StringBuilder builder = new StringBuilder();
            builder.AppendLine("OpenVTS-Live 失败诊断日志");
            builder.AppendLine("time_utc: " + DateTime.UtcNow.ToString("yyyy-MM-dd HH:mm:ss.fff", CultureInfo.InvariantCulture) + " UTC");
            builder.AppendLine("app_version: " + SanitizeText(string.IsNullOrEmpty(appVersion) ? "unknown" : appVersion));
            builder.AppendLine("layout: " + SanitizeText(string.IsNullOrEmpty(layoutLabel) ? "unknown" : layoutLabel));
            string mirror = NormalizeMirror(attempt.MirrorMode);
            builder.AppendLine("mirror_mode_selected: " + mirror + " (" + MirrorLabel(mirror) + ")");
            builder.AppendLine("action: " + SanitizeText(string.IsNullOrEmpty(attempt.Action) ? "OpenVTS-Live" : attempt.Action));
            builder.AppendLine("stage: " + SanitizeText(string.IsNullOrEmpty(attempt.Stage) ? "准备" : attempt.Stage));
            builder.AppendLine("exit_code: " + ExitCodeText(attempt));
            string cause = attempt.EffectiveCause();
            builder.AppendLine("cause: " + SanitizeText(string.IsNullOrEmpty(cause) ? "未知错误" : cause));
            string selected = attempt.GetSelectedSource();
            builder.AppendLine("selected_source: " + (string.IsNullOrEmpty(selected) ? "(automatic / not reported yet)" : selected));
            List<string> sources = attempt.SnapshotSources();
            builder.AppendLine("actual_sources:");
            if (sources.Count == 0) builder.AppendLine("  (none recorded)");
            foreach (string source in sources) builder.AppendLine("  - " + source);
            builder.AppendLine("log_file: " + logPath);
            builder.AppendLine("--- stdout / stderr ---");
            int omitted;
            List<string> lines = attempt.SnapshotLines(out omitted);
            if (omitted > 0) builder.AppendLine("(已省略较早的 " + omitted.ToString(CultureInfo.InvariantCulture) + " 行输出，仅保留最近内容)");
            if (lines.Count == 0) builder.AppendLine("(无子进程输出)");
            foreach (string line in lines) builder.AppendLine(line);
            builder.AppendLine("--- end ---");
            return builder.ToString();
        }

        private static string ExitCodeText(FailureAttempt attempt)
        {
            if (!attempt.HasExitCode) return "not available";
            return attempt.ExitCode.ToString(CultureInfo.InvariantCulture);
        }

        private static void SafeNotify(string title, string body, bool error)
        {
            try { Notify(title, body, error); } catch { }
        }

        private static void TryWriteStderr(string message)
        {
            try { Console.Error.WriteLine(message); } catch { }
        }

        private static DialogResult DefaultConfirmDialog(string title, string body)
        {
            try
            {
                return MessageBox.Show(body, title, MessageBoxButtons.OKCancel, MessageBoxIcon.Error, MessageBoxDefaultButton.Button2);
            }
            catch { return DialogResult.Cancel; }
        }

        private static void DefaultNotify(string title, string body, bool error)
        {
            try
            {
                MessageBox.Show(body, title, MessageBoxButtons.OK, error ? MessageBoxIcon.Error : MessageBoxIcon.Warning);
            }
            catch { }
        }

        private static bool DefaultOpenLog(string logPath, out string error)
        {
            error = "";
            try
            {
                string fullPath = Path.GetFullPath(logPath ?? "");
                if (!File.Exists(fullPath))
                {
                    error = "日志文件不存在：" + fullPath;
                    return false;
                }
                string notepad = "notepad.exe";
                try
                {
                    string systemDir = Environment.SystemDirectory;
                    if (!string.IsNullOrEmpty(systemDir))
                    {
                        string candidate = Path.Combine(systemDir, "notepad.exe");
                        if (File.Exists(candidate)) notepad = candidate;
                    }
                }
                catch { }
                ProcessStartInfo psi = new ProcessStartInfo();
                psi.FileName = notepad;
                psi.Arguments = QuoteArgument(fullPath);
                psi.WorkingDirectory = Path.GetDirectoryName(fullPath) ?? Environment.CurrentDirectory;
                psi.UseShellExecute = false;
                psi.CreateNoWindow = false;
                using (Process started = Process.Start(psi))
                {
                    if (started == null)
                    {
                        error = "系统记事本未能启动。";
                        return false;
                    }
                }
                return true;
            }
            catch (Exception ex)
            {
                error = ex.GetType().Name + ": " + ex.Message;
                return false;
            }
        }

        private static string QuoteArgument(string value)
        {
            if (value == null) value = "";
            if (value.Length == 0) return "\"\"";
            bool needsQuotes = value.IndexOfAny(new char[] { ' ', '\t', '\n', '\v', '"' }) >= 0;
            if (!needsQuotes) return value;
            StringBuilder builder = new StringBuilder();
            builder.Append('"');
            int backslashes = 0;
            foreach (char ch in value)
            {
                if (ch == '\\') backslashes++;
                else if (ch == '"')
                {
                    builder.Append('\\', backslashes * 2 + 1);
                    builder.Append('"');
                    backslashes = 0;
                }
                else
                {
                    if (backslashes > 0) { builder.Append('\\', backslashes); backslashes = 0; }
                    builder.Append(ch);
                }
            }
            if (backslashes > 0) builder.Append('\\', backslashes * 2);
            builder.Append('"');
            return builder.ToString();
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
            return "0.7.10";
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
        public bool Silent;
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
            "--hardware-probe", "--zipvoice-status", "--install-voice-tier", "--voice-tier", "--check-only", "--set-tts-engine",
            "--migrate-storage", "--storage-report", "--cleanup-storage",
            "--cleanup-install-caches"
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
                if (flag == "--silent" || flag == "--quiet" || flag == "--no-dialog" || flag == "--headless")
                {
                    options.Silent = true;
                    continue;
                }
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

        public bool IsNonInteractive()
        {
            if (Silent || ConsoleMode || HasSmokeExitMs) return true;
            try
            {
                if (!Environment.UserInteractive) return true;
                string silent = Environment.GetEnvironmentVariable("OPENVTS_SILENT");
                if (silent == "1" || string.Equals(silent, "true", StringComparison.OrdinalIgnoreCase)) return true;
                string headless = Environment.GetEnvironmentVariable("OPENVTS_HEADLESS");
                if (headless == "1" || string.Equals(headless, "true", StringComparison.OrdinalIgnoreCase)) return true;
                string noDialog = Environment.GetEnvironmentVariable("OPENVTS_NO_DIALOG");
                if (noDialog == "1" || string.Equals(noDialog, "true", StringComparison.OrdinalIgnoreCase)) return true;
            }
            catch { }
            return false;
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
        public bool TtsAssetsReady;
        public bool LanguageSupported = true;
        public bool JpUnsupported;
        public string TtsTier = "";
        public string TtsLanguage = "";
        public string StatusCode = "ok";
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
        public bool ZipVoiceAssetsReady;
        public bool ZipVoiceLanguageSupported = true;
        public bool ZipVoiceJpUnsupported;
        public string ZipVoiceSummaryZh = "";
        public int ZipVoiceDownloadMb = 1100;
        public string LicenseNotice = "仅支持中/英文语音（日语暂不开放）；模型按需下载，不随安装包分发。";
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
            StoragePolicy.ApplyEnvironment(psi, layout);
            return psi;
        }

        public static ProcessStartInfo CreateConsolePsi(
            AppLayout layout,
            IEnumerable<string> args,
            string mirrorMode)
        {
            ProcessStartInfo psi = CreatePsi(
                layout, layout.PythonConsoleExe, args, mirrorMode, true, null, null);
            psi.EnvironmentVariables["PYTHONUTF8"] = "1";
            psi.EnvironmentVariables["PYTHONIOENCODING"] = "utf-8";
            return psi;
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
            return RunModelStatus(layout, mirrorMode, true);
        }

        public static ModelStatusResult RunModelStatus(AppLayout layout, string mirrorMode, bool includeSizes)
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
            if (!includeSizes) args.Add("--no-sizes");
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
            string statusCode = JsonLite.GetString(json, "status");
            status.StatusCode = !string.IsNullOrEmpty(statusCode) ? statusCode : "ok";
            status.AllReady = JsonLite.GetBool(json, "all_ready", false);
            status.TtsReady = JsonLite.GetBool(json, "tts_ready", false);
            status.TtsAssetsReady = JsonLite.GetBool(json, "assets_ready", JsonLite.GetBool(json, "tts_assets_ready", status.TtsReady));
            bool defaultLangSupported = !string.Equals(status.StatusCode, "unsupported_language", StringComparison.OrdinalIgnoreCase);
            status.LanguageSupported = JsonLite.GetBool(json, "language_supported", defaultLangSupported);
            status.JpUnsupported = JsonLite.GetBool(json, "jp_unsupported", false);
            string tier = JsonLite.GetString(json, "tts_tier");
            if (string.IsNullOrEmpty(tier)) tier = JsonLite.GetString(json, "tts_engine");
            if (!string.IsNullOrEmpty(tier)) status.TtsTier = tier;
            string lang = JsonLite.GetString(json, "tts_language");
            if (!string.IsNullOrEmpty(lang)) status.TtsLanguage = lang;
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
            int dlMb = (int)JsonLite.GetNumber(json, "zipvoice_download_mb", 1100);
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
                probe.ZipVoiceAssetsReady = JsonLite.GetBool(zvObj, "assets_ready", probe.ZipVoiceReady);
                probe.ZipVoiceLanguageSupported = JsonLite.GetBool(zvObj, "language_supported", true);
                probe.ZipVoiceJpUnsupported = JsonLite.GetBool(zvObj, "jp_unsupported", false);
                string zvSummary = JsonLite.GetString(zvObj, "summary_zh");
                if (!string.IsNullOrEmpty(zvSummary)) probe.ZipVoiceSummaryZh = zvSummary;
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
        private bool slowLoadHintShown;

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
            Text = "NakaLive";
            EnableDrag(this);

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
            title.Text = "NakaLive";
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
            EnableDrag(lblStatus);

            lblDetail = new Label();
            lblDetail.Text = "";
            lblDetail.Font = Theme.Font(8.5f, FontStyle.Regular);
            lblDetail.ForeColor = Theme.TextSecondary;
            lblDetail.BackColor = Color.White;
            lblDetail.AutoEllipsis = true;
            lblDetail.Location = new Point(28, 146);
            lblDetail.Size = new Size(364, 18);
            Controls.Add(lblDetail);
            EnableDrag(lblDetail);

            progress = new FluentProgressBar();
            progress.Location = new Point(28, 180);
            progress.Size = new Size(364, 6);
            progress.Indeterminate = true;
            Controls.Add(progress);
            EnableDrag(progress);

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
                ModelStatusResult status = ChildCommands.RunModelStatus(layout, mirrorMode, false);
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
                FailureAttempt attempt = FailureLogging.NewAttempt("启动 OpenVTS-Live", mirrorMode);
                attempt.SetStage("启动主程序");
                attempt.SetCause(ex.Message);
                attempt.SetExitCode(-1);
                FailureLogging.Report(
                    attempt,
                    layout.DataDir,
                    AppVersion.Text(layout),
                    layout.IsPackaged ? "packaged" : "source",
                    !options.IsNonInteractive());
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
                if (!ready || exitCode != 0)
                {
                    ExitCode = exitCode;
                    FailureAttempt attempt = FailureLogging.NewAttempt("启动 OpenVTS-Live", mirrorMode);
                    attempt.SetStage("主程序启动");
                    attempt.SetExitCode(exitCode);
                    attempt.SetCause(exitCode != 0
                        ? "主程序启动失败（退出码 " + exitCode.ToString(CultureInfo.InvariantCulture) + "）。"
                        : "主程序未完成初始化便退出。");
                    attempt.AddRelatedLogTail(Path.Combine(layout.DataDir, "logs", "launch.log"), 80);
                    FailureLogging.Report(
                        attempt,
                        layout.DataDir,
                        AppVersion.Text(layout),
                        layout.IsPackaged ? "packaged" : "source",
                        !options.IsNonInteractive());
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
            if (elapsed > 25.0 && !slowLoadHintShown && !options.HasSmokeExitMs)
            {
                slowLoadHintShown = true;
                SetStatus("首次加载较慢，请稍候…", "正在初始化界面与组件，请勿关闭窗口", -1);
            }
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
        private string mirrorMode;

        private readonly Label lblHeadline;
        private readonly Label lblDetail;
        private readonly Label lblFooter;
        private readonly FluentProgressBar progress;
        private readonly RoundedButton btnCopyError;
        private readonly RoundedButton btnRetry;
        private readonly RoundedButton btnClose;

        private Process taskProcess;
        private readonly object taskLock = new object();
        private bool closingByCode;
        private bool running;
        private string lastErrorLine = "";
        private FailureAttempt currentAttempt;

        public ManagerMode PendingManagerMode = ManagerMode.None;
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
            Text = "NakaLive 首次运行准备";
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
                "NakaLive 首次运行准备",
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
                "这是第一次启动，需要联网准备运行环境：\r\n自动下载运行环境（约 100–120 MB），完成后将引导语音设置，之后启动即可直接进入。\r\n请保持网络连接，耐心等待几分钟。",
                9.5f,
                FontStyle.Regular,
                Theme.TextPrimary,
                Color.White);
            intro.Location = new Point(20, 14);
            intro.Size = new Size(460, 62);
            card.Controls.Add(intro);

            lblHeadline = MakeLabel(
                "正在准备运行环境…",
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
            lblFooter.Size = new Size(204, 40);
            Controls.Add(lblFooter);

            btnCopyError = new RoundedButton();
            btnCopyError.Text = "复制错误信息";
            btnCopyError.Font = Theme.Font(8.5f, FontStyle.Regular);
            btnCopyError.Size = new Size(98, 34);
            btnCopyError.Location = new Point(232, 249);
            btnCopyError.Visible = false;
            btnCopyError.Click += delegate { CopyErrorToClipboard(); };
            Controls.Add(btnCopyError);

            btnRetry = new RoundedButton();
            btnRetry.Text = "重试";
            btnRetry.Accent = true;
            btnRetry.Size = new Size(92, 40);
            btnRetry.Location = new Point(336, 246);
            btnRetry.Visible = false;
            btnRetry.Click += delegate { RetryBootstrap(); };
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

        private void CopyErrorToClipboard()
        {
            if (string.IsNullOrEmpty(lastErrorLine)) return;
            try
            {
                Clipboard.SetText(lastErrorLine);
                lblFooter.ForeColor = Theme.TextSecondary;
                lblFooter.Text = "已复制错误信息到剪贴板。";
            }
            catch { }
        }

        private void RetryBootstrap()
        {
            if (!prefs.MirrorModeExplicit)
            {
                mirrorMode = LauncherPrefs.NextMirror(mirrorMode);
            }
            StartBootstrap();
        }

        private void TransitionToManager(ManagerMode mode)
        {
            if (closingByCode) return;
            closingByCode = true;
            PendingManagerMode = mode;
            ExitCode = 0;
            Close();
        }

        private void StartBootstrap()
        {
            if (running || closingByCode) return;
            if (!File.Exists(layout.BootstrapPs1Path))
            {
                BeginFailureAttempt("首次运行环境准备", "检查安装文件");
                currentAttempt.SetCause("安装文件不完整，请重新下载安装包。");
                currentAttempt.SetExitCode(-1);
                ShowFailure("安装文件不完整，请重新下载安装包。");
                return;
            }
            string storageError;
            if (!StoragePolicy.EnsureReady(layout.DataDir, StoragePolicy.MinRuntimeFreeBytes, "准备运行环境", out storageError))
            {
                BeginFailureAttempt("首次运行环境准备", "检查存储目录与空间");
                currentAttempt.SetCause(storageError);
                currentAttempt.SetExitCode(-1);
                ShowFailure(storageError);
                return;
            }
            running = true;
            lastErrorLine = "";
            FailureAttempt attempt = FailureLogging.NewAttempt("首次运行环境准备", mirrorMode);
            attempt.SetStage("启动环境准备脚本");
            currentAttempt = attempt;
            btnCopyError.Visible = false;
            btnRetry.Visible = false;
            btnRetry.Enabled = false;
            btnClose.Text = "取消";
            progress.Indeterminate = true;
            progress.Value = 0;
            lblHeadline.ForeColor = Theme.TextPrimary;
            lblHeadline.Text = "正在准备运行环境…";
            lblDetail.Text = "即将开始下载，请保持网络连接";
            lblFooter.ForeColor = Theme.TextSecondary;
            lblFooter.Text = "首次准备通常需要几分钟，请勿关闭此窗口。";

            ProcessStartInfo psi = new ProcessStartInfo();
            psi.FileName = "powershell.exe";
            psi.Arguments = "-NoProfile -NonInteractive -ExecutionPolicy Bypass -WindowStyle Hidden -File "
                + ProcessUtil.QuoteArg(layout.BootstrapPs1Path)
                + " -DataDir " + ProcessUtil.QuoteArg(layout.DataDir);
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
            StoragePolicy.ApplyEnvironment(psi, layout);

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
                                        attempt.RecordStderr(captured);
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
                                    attempt.RecordStdout(captured);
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
                    attempt.SetCause(ex.Message);
                    attempt.SetExitCode(-1);
                    lastErrorLine = ex.Message;
                    exitCode = -1;
                }
                finally
                {
                    lock (taskLock) { taskProcess = null; }
                }

                bool ready = false;
                ModelStatusResult modelStatus = null;
                CheckResult check = null;
                if (exitCode == 0 && File.Exists(layout.PythonConsoleExe))
                {
                    check = ChildCommands.RunCheck(layout, mirrorMode);
                    ready = check != null && check.AllReady;
                    if (ready && !options.SkipModels && !options.HasSmokeExitMs && !prefs.SkipModelPrompt)
                    {
                        modelStatus = ChildCommands.RunModelStatus(layout, mirrorMode);
                    }
                }
                if (!ready)
                {
                    if (exitCode != 0 && string.IsNullOrEmpty(attempt.EffectiveCause()))
                    {
                        attempt.SetCause("环境准备脚本失败（退出码 " + exitCode.ToString(CultureInfo.InvariantCulture) + "）。");
                    }
                    else if (exitCode == 0)
                    {
                        string checkError = BuildCheckFailureMessage(check);
                        if (!string.IsNullOrEmpty(checkError)) attempt.SetCause(checkError);
                    }
                }
                int finalCode = exitCode;
                ModelStatusResult finalModelStatus = modelStatus;
                InvokeSafe(delegate { FinishBootstrap(finalCode, ready, finalModelStatus); });
            });
            thread.IsBackground = true;
            thread.Start();
        }

        private string BootstrapDownloadSourceDetail(bool installingDeps)
        {
            string mode = LauncherPrefs.NormalizeMirror(mirrorMode);
            if (mode == "global")
            {
                return installingDeps
                    ? "正在从海外源下载并安装所需组件"
                    : "正在使用海外官方源下载，请保持网络连接";
            }
            if (mode == "cn")
            {
                return installingDeps
                    ? "正在从国内镜像下载并安装所需组件"
                    : "正在使用国内镜像下载，请保持网络连接";
            }
            return installingDeps
                ? "正在从当前可用下载源安装所需组件"
                : "自动选择可用下载源，请保持网络连接";
        }

        private void HandleBootstrapLine(string line)
        {
            if (string.IsNullOrEmpty(line)) return;
            string trimmed = line.Trim();
            if (trimmed.Length == 0) return;
            if (trimmed.IndexOf("[1/4]", StringComparison.Ordinal) >= 0)
            {
                if (currentAttempt != null) currentAttempt.SetStage("检查便携版 Python 运行环境");
                progress.Indeterminate = false;
                progress.Value = 10;
                lblHeadline.Text = "正在检查运行环境...";
                lblDetail.Text = "确认本机运行组件状态";
            }
            else if (trimmed.IndexOf("[2/4]", StringComparison.Ordinal) >= 0)
            {
                if (currentAttempt != null) currentAttempt.SetStage("下载 Python 3.11.9 便携包");
                progress.Indeterminate = false;
                progress.Value = 25;
                lblHeadline.Text = "正在下载运行环境（约 100–120 MB）...";
                lblDetail.Text = BootstrapDownloadSourceDetail(false);
            }
            else if (trimmed.IndexOf("[3/4]", StringComparison.Ordinal) >= 0)
            {
                if (currentAttempt != null) currentAttempt.SetStage("配置便携 Python 与 pip");
                progress.Indeterminate = false;
                progress.Value = 55;
                lblHeadline.Text = "正在配置运行环境...";
                lblDetail.Text = "安装基础组件，请稍候";
            }
            else if (trimmed.IndexOf("[4/4]", StringComparison.Ordinal) >= 0)
            {
                if (currentAttempt != null) currentAttempt.SetStage("安装运行依赖与应用组件");
                progress.Indeterminate = false;
                progress.Value = 72;
                lblHeadline.Text = "正在安装运行依赖（首次可能需要几分钟）...";
                lblDetail.Text = BootstrapDownloadSourceDetail(true);
            }
            else if (trimmed.IndexOf("正在尝试下载", StringComparison.Ordinal) >= 0)
            {
                lblDetail.Text = "正在从下载源下载，某个源较慢会自动切换下一个";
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

        private void FinishBootstrap(int code, bool ready, ModelStatusResult modelStatus)
        {
            running = false;
            if (closingByCode) return;
            if (ready)
            {
                progress.Indeterminate = false;
                progress.Value = 100;
                if (!options.SkipModels && !options.HasSmokeExitMs && !prefs.SkipModelPrompt
                    && (modelStatus == null || !modelStatus.Ok || !modelStatus.AllReady))
                {
                    lblHeadline.ForeColor = Theme.SuccessColor;
                    lblHeadline.Text = "运行环境已就绪，正在进入语音设置…";
                    lblDetail.Text = "检测到说话声音或听音识别尚未就绪，请继续设置";
                    lblFooter.ForeColor = Theme.SuccessColor;
                    lblFooter.Text = "环境准备完成，即将打开语音设置。";
                    TransitionToManager(ManagerMode.MissingModelsPrompt);
                    return;
                }
                lblHeadline.ForeColor = Theme.SuccessColor;
                lblHeadline.Text = "运行环境已就绪，正在启动 NakaLive…";
                lblDetail.Text = "后续启动将直接打开软件";
                lblFooter.ForeColor = Theme.SuccessColor;
                lblFooter.Text = "准备完成。";
                LaunchAppAndClose();
                return;
            }
            if (currentAttempt != null) currentAttempt.SetExitCode(code);
            if (code == 0)
            {
                ShowFailure("运行环境自检未通过，请点击「重试」。");
            }
            else
            {
                ShowFailure("运行环境准备未完成，请查看日志了解详情后点击「重试」。");
            }
        }

        private void ShowFailure(string message)
        {
            running = false;
            progress.Indeterminate = false;
            progress.Value = 0;
            if (currentAttempt == null)
            {
                BeginFailureAttempt("首次运行环境准备", "准备运行环境");
            }
            FailureAttempt attempt = currentAttempt;
            string cause = attempt.EffectiveCause();
            if (string.IsNullOrEmpty(cause)) cause = lastErrorLine;
            if (string.IsNullOrEmpty(cause)) cause = message;
            attempt.SetCause(cause);
            lastErrorLine = cause;
            string stage = string.IsNullOrEmpty(attempt.Stage) ? "准备运行环境" : attempt.Stage;
            string friendly = ErrorFormatter.ToFriendlyChinese(cause, message);
            lblHeadline.ForeColor = Theme.DangerColor;
            lblHeadline.Text = attempt.Action.StartsWith("启动", StringComparison.Ordinal)
                ? attempt.Action + " 失败"
                : attempt.Action + "未完成";
            lblDetail.Text = Theme.Truncate("失败阶段：" + stage + "；" + friendly, 76);
            lblFooter.ForeColor = Theme.DangerColor;
            lblFooter.Text = Theme.Truncate("失败阶段：" + stage + "；" + friendly, 96);
            btnCopyError.Visible = !string.IsNullOrEmpty(cause);
            btnRetry.Visible = true;
            btnRetry.Enabled = true;
            btnClose.Text = "退出";
            FailureLogging.Report(
                attempt,
                layout.DataDir,
                AppVersion.Text(layout),
                layout.IsPackaged ? "packaged" : "source",
                !options.IsNonInteractive());
        }

        private void BeginFailureAttempt(string action, string stage)
        {
            FailureAttempt attempt = FailureLogging.NewAttempt(action, mirrorMode);
            attempt.SetStage(stage);
            currentAttempt = attempt;
        }

        private static string BuildCheckFailureMessage(CheckResult check)
        {
            if (check == null || !check.Ok) return "运行环境自检失败，无法读取自检结果。";
            if (!string.IsNullOrEmpty(check.MissingModules))
            {
                return "运行依赖不完整：缺少 " + check.MissingModules;
            }
            if (check.MaintenanceNeeded) return "运行环境尚未就绪，仍需要维护依赖。";
            return "运行环境自检未通过。";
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
                BeginFailureAttempt("启动 NakaLive", "启动主程序");
                currentAttempt.SetCause(ex.Message);
                currentAttempt.SetExitCode(-1);
                ShowFailure("无法启动 NakaLive：" + ex.Message);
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
            "自动选择",
            "国内源",
            "海外源"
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
        private LinkLabel lnkToggleMirror;
        private ComboBox cmbMirror;
        private Label lblMirrorHint;
        private bool mirrorExpanded = false;
        private bool suppressMirrorChangeEvent = false;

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
        private RoundedButton btnCopyError;
        private RoundedButton btnStartApp;
        private RoundedButton btnClose;

        private ModelStatusResult lastModelStatus;
        private string lastRawError = "";
        private FailureAttempt currentAttempt;
        private FailureAttempt updateCheckAttempt;
        private bool lastUpdateCheckInteractive = true;
        private bool suppressNextUpdateCheckDialog = false;
        private bool autoUpdateCheckTriggered = false;
        private bool lastMaintenanceFailed = false;
        private bool lastModelDownloadFailed = false;
        private bool lastZipVoiceFailed = false;
        private bool lastUpdateDownloadFailed = false;

        private Process taskProcess;
        private Thread taskThread;
        private string currentTaskKind;
        private bool lastUpdateAvailable;
        private bool taskWasCancelled;
        private bool lastTaskWasCheckOnly;
        private bool zipVoiceLastCheckReady;
        private bool zipVoiceLastCheckUnsupportedLanguage;
        private bool zipVoiceLastCheckAssetsReady;
        private string zipVoiceLastCheckMessage = "";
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
            Text = "NakaLive 环境管理";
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

            Label title = MakeLabel("NakaLive 环境管理", 14f, FontStyle.Bold, Theme.TextPrimary, Theme.WindowBg);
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
            card.Size = new Size(640, 36);

            lnkToggleMirror = new LinkLabel();
            lnkToggleMirror.Text = "下载太慢？换个下载源";
            lnkToggleMirror.Font = Theme.Font(9.2f, FontStyle.Regular);
            lnkToggleMirror.LinkColor = Theme.Accent;
            lnkToggleMirror.ActiveLinkColor = Theme.AccentHover;
            lnkToggleMirror.VisitedLinkColor = Theme.Accent;
            lnkToggleMirror.LinkBehavior = LinkBehavior.HoverUnderline;
            lnkToggleMirror.BackColor = Color.White;
            lnkToggleMirror.AutoSize = true;
            lnkToggleMirror.Location = new Point(20, 9);
            lnkToggleMirror.Click += delegate { ToggleMirrorSelector(); };
            card.Controls.Add(lnkToggleMirror);

            cmbMirror = new ComboBox();
            cmbMirror.DropDownStyle = ComboBoxStyle.DropDownList;
            cmbMirror.FlatStyle = FlatStyle.Flat;
            cmbMirror.Font = Theme.Font(9.2f, FontStyle.Regular);
            cmbMirror.BackColor = Color.White;
            cmbMirror.Location = new Point(20, 36);
            cmbMirror.Size = new Size(250, 28);
            cmbMirror.Items.AddRange(new object[] { MirrorLabels[0], MirrorLabels[1], MirrorLabels[2] });
            cmbMirror.SelectedIndex = Math.Max(0, Array.IndexOf(MirrorValues, mirrorMode));
            cmbMirror.SelectedIndexChanged += OnMirrorChanged;
            cmbMirror.Visible = false;
            card.Controls.Add(cmbMirror);

            lblMirrorHint = MakeLabel(
                "自动选择会优先使用更快的下载源；手动切换后立即生效。",
                8.5f, FontStyle.Regular, Theme.TextSecondary, Color.White);
            lblMirrorHint.Location = new Point(284, 34);
            lblMirrorHint.Size = new Size(336, 32);
            lblMirrorHint.Visible = false;
            card.Controls.Add(lblMirrorHint);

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

            lblRuntimeStatus = MakeLabel("正在检测运行环境…", 9.0f, FontStyle.Regular, Theme.TextPrimary, Color.White);
            lblRuntimeStatus.Location = new Point(20, 30);
            lblRuntimeStatus.Size = new Size(600, 19);
            card.Controls.Add(lblRuntimeStatus);

            btnRepair = new RoundedButton();
            btnRepair.Text = "一键修复";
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

            lblTtsStatus = MakeLabel("说话声音：检测中…", 9.0f, FontStyle.Regular, Theme.TextPrimary, Color.White);
            lblTtsStatus.Location = new Point(20, 29);
            lblTtsStatus.Size = new Size(600, 19);
            card.Controls.Add(lblTtsStatus);

            lblSttStatus = MakeLabel("听音识别：检测中…", 9.0f, FontStyle.Regular, Theme.TextPrimary, Color.White);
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

            lblVoiceTierStatus = MakeLabel("当前说话声音：标准档（GPT-SoVITS v2ProPlus · CPU）", 8.6f, FontStyle.Regular, Theme.TextPrimary, Color.White);
            lblVoiceTierStatus.Location = new Point(20, 80);
            lblVoiceTierStatus.Size = new Size(600, 18);
            card.Controls.Add(lblVoiceTierStatus);

            btnDownloadZipVoice = new RoundedButton();
            btnDownloadZipVoice.Text = "安装说话声音";
            btnDownloadZipVoice.Font = Theme.Font(8.5f, FontStyle.Regular);
            btnDownloadZipVoice.Accent = true;
            btnDownloadZipVoice.Location = new Point(20, 102);
            btnDownloadZipVoice.Size = new Size(312, 30);
            btnDownloadZipVoice.Click += delegate { OnDownloadOrEnableZipVoice(); };
            card.Controls.Add(btnDownloadZipVoice);

            btnSwitchKokoro = new RoundedButton();
            btnSwitchKokoro.Text = "使用默认标准档";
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
                "仅支持中/英文语音（日语暂不开放）；按当前档位按需下载受支持引擎。",
                8.0f, FontStyle.Regular, Theme.TextSecondary, Color.White);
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

            btnCopyError = new RoundedButton();
            btnCopyError.Text = "复制错误信息";
            btnCopyError.Font = Theme.Font(8.2f, FontStyle.Regular);
            btnCopyError.Size = new Size(92, 30);
            btnCopyError.Visible = false;
            btnCopyError.Click += delegate { CopyErrorToClipboard(); };
            Controls.Add(btnCopyError);

            btnCancelTask = new RoundedButton();
            btnCancelTask.Text = "取消";
            btnCancelTask.Font = Theme.Font(9f, FontStyle.Regular);
            btnCancelTask.Size = new Size(76, 34);
            btnCancelTask.Visible = false;
            btnCancelTask.Click += delegate { CancelCurrentTask(); };
            Controls.Add(btnCancelTask);

            btnStartApp = new RoundedButton();
            btnStartApp.Text = "启动 NakaLive";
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

        private void ToggleMirrorSelector()
        {
            mirrorExpanded = !mirrorExpanded;
            ApplyModeLayout();
        }

        private void ExpandMirrorSelector()
        {
            if (mirrorExpanded) return;
            mirrorExpanded = true;
            ApplyModeLayout();
        }

        private void SyncMirrorComboWithoutEvent()
        {
            int idx = Math.Max(0, Array.IndexOf(MirrorValues, LauncherPrefs.NormalizeMirror(mirrorMode)));
            suppressMirrorChangeEvent = true;
            try { cmbMirror.SelectedIndex = idx; }
            finally { suppressMirrorChangeEvent = false; }
        }

        private void RotateMirrorIfAutoOnRetry(ref bool failedFlag)
        {
            if (!failedFlag) return;
            failedFlag = false;
            if (prefs.MirrorModeExplicit) return;
            mirrorMode = LauncherPrefs.NextMirror(mirrorMode);
            SyncMirrorComboWithoutEvent();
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
            cardMirror.Size = new Size(640, mirrorExpanded ? 76 : 36);
            cmbMirror.Visible = mirrorExpanded;
            lblMirrorHint.Visible = mirrorExpanded;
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
            btnCopyError.Location = new Point(Math.Max(24, statusRight - btnCopyError.Width), buttonY + 3);
            int footerRight = btnCopyError.Visible ? (btnCopyError.Left - 8) : statusRight;
            lblFooterStatus.Location = new Point(24, buttonY + 8);
            lblFooterStatus.Size = new Size(Math.Max(80, footerRight - 24), 20);
            ClientSize = new Size(680, buttonY + 48);
        }

        private void OnMirrorChanged(object sender, EventArgs e)
        {
            if (suppressMirrorChangeEvent) return;
            int index = cmbMirror.SelectedIndex;
            if (index < 0 || index >= MirrorValues.Length) return;
            mirrorMode = MirrorValues[index];
            prefs.MirrorMode = mirrorMode;
            prefs.MirrorModeExplicit = (mirrorMode == "cn" || mirrorMode == "global");
            prefs.Save(layout.PrefsPath);
            SetFooter("已切换为「" + MirrorLabels[index] + "」，后续下载将使用该下载源。");
        }

        private void SetFooter(string message)
        {
            lblFooterStatus.ForeColor = Theme.TextSecondary;
            lblFooterStatus.Text = message ?? "";
            if (btnCopyError != null && btnCopyError.Visible)
            {
                btnCopyError.Visible = false;
                ApplyModeLayout();
            }
        }

        private void SetFooterError(string friendlyFallback, string rawError)
        {
            lastRawError = rawError ?? "";
            lblFooterStatus.ForeColor = Theme.DangerColor;
            lblFooterStatus.Text = ErrorFormatter.ToFriendlyChinese(lastRawError, friendlyFallback);
            bool showCopy = !string.IsNullOrEmpty(lastRawError);
            if (btnCopyError != null && btnCopyError.Visible != showCopy)
            {
                btnCopyError.Visible = showCopy;
                ApplyModeLayout();
            }
        }

        private FailureAttempt BeginPreflightAttempt(string action, string stage, string cause)
        {
            FailureAttempt attempt = FailureLogging.NewAttempt(action, mirrorMode);
            attempt.SetStage(stage);
            attempt.SetCause(cause);
            attempt.SetExitCode(-1);
            currentAttempt = attempt;
            return attempt;
        }

        private FailureReportResult ReportAttempt(FailureAttempt attempt, bool interactive)
        {
            if (attempt == null) return new FailureReportResult();
            return FailureLogging.Report(
                attempt,
                layout.DataDir,
                AppVersion.Text(layout),
                layout.IsPackaged ? "packaged" : "source",
                interactive && !options.IsNonInteractive());
        }

        private static string DeriveCheckFailure(CheckResult check, int code)
        {
            if (check != null && check.Ok)
            {
                if (!string.IsNullOrEmpty(check.MissingModules))
                    return "运行依赖不完整：缺少 " + check.MissingModules;
                if (check.MaintenanceNeeded)
                    return "运行环境尚未就绪，仍需要维护运行依赖。";
                return "运行环境自检未通过。";
            }
            if (code != 0) return "环境维护进程退出，退出码 " + code.ToString(CultureInfo.InvariantCulture) + "。";
            return "无法读取运行环境自检结果。";
        }

        private string MaintenanceStageLabel()
        {
            if (maintenanceStage == 1) return "检查便携版 Python 运行环境";
            if (maintenanceStage == 2) return "下载 Python 3.11.9 便携包";
            if (maintenanceStage == 3) return "配置便携 Python 与 pip";
            if (maintenanceStage == 4) return "安装运行依赖与应用组件";
            return "准备运行环境";
        }

        private static string OperationLabel(string kind)
        {
            if (kind == "maintenance") return "运行环境修复";
            if (kind == "zipvoice-check") return "检查说话声音";
            if (kind == "zipvoice") return "安装说话声音";
            if (kind == "models") return "下载语音模型";
            if (kind == "update-download") return "下载更新包";
            return "OpenVTS-Live 任务";
        }

        private static string InitialOperationStage(string kind)
        {
            if (kind == "maintenance") return "启动环境维护";
            if (kind == "zipvoice-check") return "检查说话声音";
            if (kind == "zipvoice") return "准备安装说话声音";
            if (kind == "models") return "准备下载语音模型";
            if (kind == "update-download") return "准备下载更新包";
            return "准备";
        }

        private void CopyErrorToClipboard()
        {
            if (string.IsNullOrEmpty(lastRawError)) return;
            try
            {
                Clipboard.SetText(lastRawError);
                lblFooterStatus.ForeColor = Theme.TextSecondary;
                lblFooterStatus.Text = "已复制错误信息到剪贴板。";
            }
            catch { }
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
                if (!autoUpdateCheckTriggered)
                {
                    autoUpdateCheckTriggered = true;
                    suppressNextUpdateCheckDialog = true;
                    StartUpdateCheck();
                }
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
                FailureAttempt attempt = BeginPreflightAttempt("启动 OpenVTS-Live", "启动主程序", ex.Message);
                SetFooterError("无法启动 OpenVTS-Live，请查看日志了解详情。", ex.Message);
                ReportAttempt(attempt, true);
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
                lblRuntimeStatus.Text = "运行环境：已就绪";
                lblRuntimeStatus.ForeColor = Theme.SuccessColor;
                return;
            }
            if (!layout.PythonExists)
            {
                lblRuntimeStatus.Text = "运行环境：未安装";
                lblRuntimeStatus.ForeColor = Theme.WarningColor;
                if (string.IsNullOrEmpty(lblRuntimeDetail.Text))
                {
                    lblRuntimeDetail.Text = "点击「一键修复」自动准备（约 100–120 MB，只需一次）";
                }
                return;
            }
            lblRuntimeStatus.Text = "运行环境：需修复";
            lblRuntimeStatus.ForeColor = Theme.WarningColor;
            if (string.IsNullOrEmpty(lblRuntimeDetail.Text))
            {
                if (check != null && check.Ok && !string.IsNullOrEmpty(check.MissingModules))
                {
                    lblRuntimeDetail.Text = "缺少运行依赖：" + check.MissingModules;
                }
                else if (check != null && check.Ok && check.MaintenanceNeeded)
                {
                    lblRuntimeDetail.Text = "运行环境需要维护，请点击「一键修复」";
                }
                else
                {
                    lblRuntimeDetail.Text = "运行环境检查失败，请点击「一键修复」查看日志";
                }
            }
        }

        private void RefreshModelStatus(Action<ModelStatusResult> callback)
        {
            Thread thread = new Thread(delegate()
            {
                ModelStatusResult status = ChildCommands.RunModelStatus(layout, mirrorMode, false);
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
            lastModelStatus = status;
            if (status == null || !status.Ok)
            {
                lblTtsStatus.Text = "说话声音：检测失败";
                lblSttStatus.Text = "听音识别：检测失败";
                return;
            }
            bool langUnsupported = !status.LanguageSupported || status.JpUnsupported
                || string.Equals(status.StatusCode, "unsupported_language", StringComparison.OrdinalIgnoreCase);
            bool assetsReady = status.TtsAssetsReady;
            bool ttsReady = status.TtsReady && !langUnsupported;
            if (lastHardwareProbe != null && lastHardwareProbe.Ok)
            {
                if (!lastHardwareProbe.ZipVoiceLanguageSupported || lastHardwareProbe.ZipVoiceJpUnsupported)
                {
                    langUnsupported = true;
                    ttsReady = false;
                }
                if (lastHardwareProbe.ZipVoiceAssetsReady)
                {
                    assetsReady = true;
                }
                if (!langUnsupported && lastHardwareProbe.ZipVoiceReady)
                {
                    ttsReady = true;
                }
            }
            if (ttsReady)
            {
                lblTtsStatus.Text = "说话声音：已就绪";
                lblTtsStatus.ForeColor = Theme.SuccessColor;
            }
            else if (langUnsupported)
            {
                lblTtsStatus.Text = assetsReady
                    ? "说话声音：模型已安装 · 语言暂不支持"
                    : "说话声音：尚未安装 · 语言暂不支持";
                lblTtsStatus.ForeColor = Theme.WarningColor;
            }
            else
            {
                lblTtsStatus.Text = "说话声音：尚未安装";
                lblTtsStatus.ForeColor = Theme.TextPrimary;
            }
            lblSttStatus.Text = "听音识别：" + ((status.SttReady && status.VadReady) ? "已就绪" : "未下载");
            lblSttStatus.ForeColor = (status.SttReady && status.VadReady) ? Theme.SuccessColor : Theme.TextPrimary;
            if (status.AllReady && ttsReady)
            {
                if (string.IsNullOrEmpty(lblTaskDetail.Text)) lblTaskDetail.Text = "语音模型已全部就绪";
            }
            else if (langUnsupported)
            {
                lblTaskDetail.Text = assetsReady
                    ? "说话声音模型资产已具备；当前语言暂不支持，请切换为中文（ZH）或英语（EN）"
                    : "当前配置语言暂不支持，请切换为中文（ZH）或英语（EN）后再安装";
            }
            else if (status.SttReady && status.VadReady && !ttsReady)
            {
                lblTaskDetail.Text = "听音识别已就绪；说话声音尚未安装";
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

        private static string NormalizeTtsTier(string engine)
        {
            string normalized = (engine ?? "low").Trim().ToLowerInvariant();
            if (normalized == "medium" || normalized == "high" || normalized == "xhigh") return normalized;
            return "low";
        }

        private static string TtsEngineLabel(string engine)
        {
            string normalized = NormalizeTtsTier(engine);
            if (normalized == "xhigh") return "超高档（IndexTTS 2.5 Q8_0）";
            if (normalized == "high") return "高档（CosyVoice3-0.5B-2512 量化版）";
            if (normalized == "medium") return "中档（GPT-SoVITS v2ProPlus · GPU 优先）";
            return "标准档（GPT-SoVITS v2ProPlus · CPU）";
        }

        private void RefreshHardwareStatus(Action<HardwareProbeResult> callback)
        {
            if (hardwareProbeInFlight || formClosing) return;
            hardwareProbeInFlight = true;
            if (btnRefreshHardware != null) btnRefreshHardware.Enabled = false;
            lblHardwareSummary.Text = "正在检测显卡、CPU 与内存…";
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
                lblHardwareRec.Text = "点击「重测」可再次检测，不影响正常启动软件。";
                lblVoiceTierStatus.Text = "当前说话声音：标准档（GPT-SoVITS v2ProPlus · CPU）";
                if (btnDownloadZipVoice != null)
                {
                    btnDownloadZipVoice.Text = "安装说话声音";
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
                ? "四档中/英文语音（标准/中档 GPT-SoVITS、高档 CosyVoice3、超高档 IndexTTS 2.5）；日语暂不开放。"
                : probe.RecommendationText;

            string curTier = NormalizeTtsTier(probe.TtsEngine);
            string engineLabel = TtsEngineLabel(curTier);
            bool langUnsupported = !probe.ZipVoiceLanguageSupported || probe.ZipVoiceJpUnsupported;
            string zvState;
            if (probe.ZipVoiceReady)
            {
                zvState = "已就绪";
                lblVoiceTierStatus.ForeColor = Theme.SuccessColor;
            }
            else if (langUnsupported)
            {
                zvState = probe.ZipVoiceAssetsReady ? "模型已安装 · 日语（JP）暂不支持" : "尚未安装 · 日语（JP）暂不支持";
                lblVoiceTierStatus.ForeColor = Theme.WarningColor;
            }
            else
            {
                zvState = "尚未安装";
                lblVoiceTierStatus.ForeColor = Theme.TextPrimary;
            }
            lblVoiceTierStatus.Text = "当前说话声音：" + engineLabel + " · 状态：" + zvState;

            if (probe.ZipVoiceReady || probe.ZipVoiceAssetsReady || langUnsupported)
            {
                btnDownloadZipVoice.Text = "重新检查说话声音";
                btnDownloadZipVoice.Enabled = !busy;
            }
            else
            {
                btnDownloadZipVoice.Text = "安装说话声音";
                btnDownloadZipVoice.Enabled = !busy;
            }
            btnSwitchKokoro.Enabled = !busy && curTier != "low";
            if (langUnsupported && !string.IsNullOrEmpty(probe.ZipVoiceSummaryZh))
            {
                lblZipVoiceDetail.ForeColor = Theme.WarningColor;
                lblZipVoiceDetail.Text = Theme.Truncate(probe.ZipVoiceSummaryZh, 76);
            }
            else
            {
                lblZipVoiceDetail.ForeColor = Theme.TextSecondary;
                lblZipVoiceDetail.Text = string.IsNullOrEmpty(probe.LicenseNotice)
                    ? "仅支持中/英文语音（日语暂不开放）；模型按需下载。"
                    : Theme.Truncate(probe.LicenseNotice, 76);
            }
            if (lastModelStatus != null && lastModelStatus.Ok)
            {
                UpdateModelLabels(lastModelStatus);
            }
        }

        private void OnDownloadOrEnableZipVoice()
        {
            if (currentTaskKind != null) return;
            string activeTier = NormalizeTtsTier(lastHardwareProbe != null ? lastHardwareProbe.TtsEngine : "low");
            string engineLabel = TtsEngineLabel(activeTier);
            string targetDir = Path.Combine(layout.DataDir, "tts_runtime");
            if (!layout.PythonExists || string.IsNullOrEmpty(layout.LaunchAppPath) || !File.Exists(layout.LaunchAppPath))
            {
                string missingMessage = "当前运行环境尚未就绪或缺少安装入口，请先完成基础运行环境准备后，再安装「" + engineLabel + "」。";
                FailureAttempt attempt = BeginPreflightAttempt("安装说话声音", "检查安装入口", missingMessage);
                lastZipVoiceFailed = true;
                lblZipVoiceDetail.ForeColor = Theme.DangerColor;
                lblZipVoiceDetail.Text = Theme.Truncate("失败阶段：检查安装入口；" + missingMessage, 76);
                SetFooterError("当前无可用的说话声音安装路径，请先准备运行环境。", missingMessage);
                ReportAttempt(attempt, true);
                return;
            }
            bool langUnsupported = lastHardwareProbe != null
                && (!lastHardwareProbe.ZipVoiceLanguageSupported || lastHardwareProbe.ZipVoiceJpUnsupported);
            if (lastHardwareProbe != null && (lastHardwareProbe.ZipVoiceReady || lastHardwareProbe.ZipVoiceAssetsReady || langUnsupported))
            {
                lastTaskWasCheckOnly = true;
                zipVoiceLastCheckReady = false;
                zipVoiceLastCheckUnsupportedLanguage = false;
                zipVoiceLastCheckAssetsReady = false;
                zipVoiceLastCheckMessage = "";
                progressZipVoice.Visible = true;
                progressZipVoice.Value = 50;
                lblZipVoiceDetail.ForeColor = Theme.TextSecondary;
                lblZipVoiceDetail.Text = "正在重新检查「" + engineLabel + "」…";
                SetFooter("正在检查「" + engineLabel + "」…");
                List<string> checkArgs = new List<string>
                {
                    layout.LaunchAppPath, "--install-voice-tier", "--voice-tier", activeTier,
                    "--check-only", "--json-progress", "--data-dir", layout.DataDir
                };
                ProcessStartInfo checkPsi = ChildCommands.CreateConsolePsi(layout, checkArgs, mirrorMode);
                StartStreamTask("zipvoice-check", checkPsi, false,
                    delegate(string line) { HandleZipVoiceLine(line); },
                    delegate(int code) { FinishZipVoiceDownload(code); },
                    null);
                return;
            }
            RotateMirrorIfAutoOnRetry(ref lastZipVoiceFailed);
            string storageError;
            if (!StoragePolicy.EnsureReady(targetDir, StoragePolicy.MinRuntimeFreeBytes, "安装说话声音", out storageError))
            {
                FailureAttempt attempt = BeginPreflightAttempt("安装说话声音", "检查存储目录与空间", storageError);
                lastZipVoiceFailed = true;
                string friendly = ErrorFormatter.ToFriendlyChinese(storageError, "说话声音安装未开始，请查看日志了解详情。");
                lblZipVoiceDetail.ForeColor = Theme.DangerColor;
                lblZipVoiceDetail.Text = Theme.Truncate("失败阶段：检查存储目录与空间；" + friendly, 76);
                SetFooterError("说话声音安装未开始，请查看日志了解详情。", storageError);
                ReportAttempt(attempt, true);
                return;
            }
            if (!StoragePolicy.CheckMigrationAllowed(layout, mirrorMode, out storageError))
            {
                FailureAttempt attempt = BeginPreflightAttempt("安装说话声音", "检查旧版资源迁移", storageError);
                lastZipVoiceFailed = true;
                string friendly = ErrorFormatter.ToFriendlyChinese(storageError, "旧版资源迁移未完成，已停止安装。");
                lblZipVoiceDetail.ForeColor = Theme.DangerColor;
                lblZipVoiceDetail.Text = Theme.Truncate("失败阶段：检查旧版资源迁移；" + friendly, 76);
                SetFooterError("旧版资源迁移未完成，已停止安装。", storageError);
                ReportAttempt(attempt, true);
                return;
            }
            int defaultMb = activeTier == "xhigh" ? 3350 : (activeTier == "high" ? 900 : 1100);
            int estMb = (lastHardwareProbe != null && lastHardwareProbe.ZipVoiceDownloadMb > 0)
                ? lastHardwareProbe.ZipVoiceDownloadMb
                : defaultMb;
            string licenseLine = (lastHardwareProbe != null && !string.IsNullOrEmpty(lastHardwareProbe.LicenseNotice))
                ? lastHardwareProbe.LicenseNotice
                : "仅支持中/英文语音（日语暂不开放）；模型按需下载，不随安装包分发。";
            string msg = string.Format(
                CultureInfo.InvariantCulture,
                "即将为当前档位安装受支持的说话声音引擎：{0}（当前下载源：{1}）。\n\n" +
                "• 预计下载大小：约 {2} MB（支持断点续传，已有校验通过的权重不重复下载）\n" +
                "• 支持语言：中文 / 英文（日语暂不开放）\n" +
                "• 许可与说明：{3}\n\n" +
                "是否现在开始安装？",
                engineLabel,
                MirrorLabel(mirrorMode),
                estMb,
                licenseLine);
            DialogResult answer = MessageBox.Show(
                this,
                msg,
                "确认安装说话声音",
                MessageBoxButtons.YesNo,
                MessageBoxIcon.Information,
                MessageBoxDefaultButton.Button2);
            if (answer != DialogResult.Yes)
            {
                if (IsAutoLaunchMode())
                {
                    SetFooter("已取消安装说话声音，可点击「暂不下载，直接进入」跳过。");
                }
                return;
            }

            lastTaskWasCheckOnly = false;
            zipVoiceLastCheckReady = false;
            zipVoiceLastCheckUnsupportedLanguage = false;
            zipVoiceLastCheckAssetsReady = false;
            zipVoiceLastCheckMessage = "";
            lastRawError = "";
            progressZipVoice.Visible = true;
            progressZipVoice.Value = 0;
            lblZipVoiceDetail.ForeColor = Theme.TextSecondary;
            lblZipVoiceDetail.Text = "正在启动「" + engineLabel + "」安装…";
            SetFooter("正在安装「" + engineLabel + "」（" + MirrorLabel(mirrorMode) + "）…");
            List<string> installArgs = new List<string>
            {
                layout.LaunchAppPath, "--install-voice-tier", "--voice-tier", activeTier,
                "--json-progress", "--data-dir", layout.DataDir, "--mirror-mode", mirrorMode
            };
            ProcessStartInfo psi = ChildCommands.CreateConsolePsi(layout, installArgs, mirrorMode);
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
                    if (currentAttempt != null) currentAttempt.SetStage("安装说话声音");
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
                lastRawError = err;
                if (currentAttempt != null)
                {
                    currentAttempt.SetCause(err);
                    currentAttempt.SetStage(currentAttempt.Stage == "检查说话声音" ? "检查说话声音" : "安装说话声音");
                }
                string friendly = ErrorFormatter.ToFriendlyChinese(err, "说话声音安装出错，请重试。");
                lblZipVoiceDetail.ForeColor = Theme.DangerColor;
                lblZipVoiceDetail.Text = Theme.Truncate(friendly, 76);
                SetFooterError("说话声音安装出错，请查看日志了解详情。", err);
                return;
            }
            if (line != null && line.StartsWith("[READY]", StringComparison.Ordinal))
            {
                progressZipVoice.Value = 100;
                lblZipVoiceDetail.ForeColor = Theme.SuccessColor;
                lblZipVoiceDetail.Text = "说话声音已就绪";
                SetFooter("说话声音已就绪。");
                return;
            }
            if (line != null && line.TrimStart().StartsWith("{", StringComparison.Ordinal) && line.Contains("\"checkpoints_ready\""))
            {
                bool checkReady = JsonLite.GetBool(line, "ready", false);
                bool checkLangSupported = JsonLite.GetBool(line, "language_supported", true);
                bool checkJpUnsupported = JsonLite.GetBool(line, "jp_unsupported", false);
                string checkStatus = JsonLite.GetString(line, "status") ?? "";
                string checkSummary = JsonLite.GetString(line, "summary_zh") ?? "";
                bool checkAssetsReady = JsonLite.GetBool(line, "assets_ready", JsonLite.GetBool(line, "checkpoints_ready", checkReady));
                bool isUnsupportedLang = !checkLangSupported || checkJpUnsupported
                    || string.Equals(checkStatus, "unsupported_language", StringComparison.OrdinalIgnoreCase);
                zipVoiceLastCheckReady = checkReady;
                zipVoiceLastCheckUnsupportedLanguage = isUnsupportedLang;
                zipVoiceLastCheckAssetsReady = checkAssetsReady;
                zipVoiceLastCheckMessage = checkSummary;
                progressZipVoice.Value = checkReady ? 100 : 0;
                lblZipVoiceDetail.ForeColor = checkReady ? Theme.SuccessColor : Theme.WarningColor;
                if (checkReady)
                {
                    lblZipVoiceDetail.Text = "说话声音检查通过（已就绪）";
                }
                else if (isUnsupportedLang)
                {
                    string langMsg = !string.IsNullOrEmpty(checkSummary)
                        ? checkSummary
                        : (checkAssetsReady
                            ? "模型资产已具备，但当前配置语言（日语 JP）暂不支持，请切换为中文（ZH）或英语（EN）。"
                            : "当前配置语言（日语 JP）暂不支持，请切换为中文（ZH）或英语（EN）。");
                    zipVoiceLastCheckMessage = langMsg;
                    lblZipVoiceDetail.Text = Theme.Truncate(langMsg, 76);
                }
                else
                {
                    lblZipVoiceDetail.Text = !string.IsNullOrEmpty(checkSummary)
                        ? Theme.Truncate(checkSummary, 76)
                        : "说话声音尚未完全就绪";
                }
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
                if (label == null) label = "说话声音";
                if (currentAttempt != null && stage == "downloading") currentAttempt.SetStage("下载说话声音组件");
                else if (currentAttempt != null && stage == "extracting") currentAttempt.SetStage("解压说话声音组件");
                else if (currentAttempt != null && stage == "verifying") currentAttempt.SetStage("校验说话声音组件");
                else if (currentAttempt != null && stage == "installing") currentAttempt.SetStage("安装说话声音");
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
                else if (stage == "extracting") { lblZipVoiceDetail.Text = label + "：正在解压…"; }
                else if (stage == "verifying") { lblZipVoiceDetail.Text = label + "：正在校验完整性…"; }
                else if (stage == "installing") { lblZipVoiceDetail.Text = label + "：正在安装…"; }
                else if (stage == "done") { lblZipVoiceDetail.Text = label + "：已就绪"; progressZipVoice.Value = 100; }
            }
            else if (type == "status" || type == "error" || type == "done")
            {
                string message = JsonLite.GetString(line, "message");
                if (!string.IsNullOrEmpty(message))
                {
                    if (type == "error")
                    {
                        lastRawError = message;
                        if (currentAttempt != null)
                        {
                            currentAttempt.SetCause(message);
                            currentAttempt.SetStage("安装说话声音");
                        }
                        string friendly = ErrorFormatter.ToFriendlyChinese(message, "说话声音安装失败，请重试。");
                        lblZipVoiceDetail.ForeColor = Theme.DangerColor;
                        lblZipVoiceDetail.Text = Theme.Truncate(friendly, 76);
                        SetFooterError("说话声音安装失败，请查看日志了解详情。", message);
                    }
                    else
                    {
                        lblZipVoiceDetail.ForeColor = Theme.TextSecondary;
                        lblZipVoiceDetail.Text = Theme.Truncate(message, 76);
                        SetFooter(message);
                    }
                }
            }
        }

        private void FinishZipVoiceDownload(int code)
        {
            FailureAttempt attempt = currentAttempt;
            bool wasCheckOnly = lastTaskWasCheckOnly;
            bool checkReady = zipVoiceLastCheckReady;
            bool checkUnsupportedLang = zipVoiceLastCheckUnsupportedLanguage;
            bool checkAssetsReady = zipVoiceLastCheckAssetsReady;
            string checkMessage = zipVoiceLastCheckMessage;
            lastTaskWasCheckOnly = false;
            zipVoiceLastCheckReady = false;
            zipVoiceLastCheckUnsupportedLanguage = false;
            zipVoiceLastCheckAssetsReady = false;
            zipVoiceLastCheckMessage = "";
            bool success = code == 0 && !taskWasCancelled && (!wasCheckOnly || checkReady);
            if (success)
            {
                lastZipVoiceFailed = false;
                progressZipVoice.Value = 100;
                SetFooter("说话声音已就绪。");
            }
            else if (taskWasCancelled)
            {
                progressZipVoice.Visible = false;
                SetFooter("已取消说话声音安装或检查。");
            }
            else if (wasCheckOnly && checkUnsupportedLang)
            {
                lastZipVoiceFailed = false;
                progressZipVoice.Visible = false;
                progressZipVoice.Value = 0;
                lastRawError = "";
                string langMsg = !string.IsNullOrEmpty(checkMessage)
                    ? checkMessage
                    : (checkAssetsReady
                        ? "模型资产已具备，但当前配置语言（日语 JP）暂不支持，请将语音语言切换为中文（ZH）或英语（EN）。"
                        : "当前配置语言（日语 JP）暂不支持，请将语音语言切换为中文（ZH）或英语（EN）。");
                lblZipVoiceDetail.ForeColor = Theme.WarningColor;
                lblZipVoiceDetail.Text = Theme.Truncate(langMsg, 76);
                SetFooter(langMsg);
            }
            else if (wasCheckOnly)
            {
                progressZipVoice.Value = 0;
                string stage = "检查说话声音";
                string cause = !string.IsNullOrEmpty(checkMessage) ? checkMessage : "";
                if (string.IsNullOrEmpty(cause) && attempt != null) cause = attempt.EffectiveCause();
                if (string.IsNullOrEmpty(cause)) cause = lastRawError;
                if (string.IsNullOrEmpty(cause) || cause.TrimStart().StartsWith("{", StringComparison.Ordinal))
                {
                    cause = "说话声音尚未完全就绪，请检查当前档位模型资产。";
                }
                if (attempt == null) attempt = BeginPreflightAttempt("检查说话声音", stage, cause);
                attempt.SetStage(stage);
                attempt.SetCause(cause);
                attempt.SetExitCode(code);
                string friendly = ErrorFormatter.ToFriendlyChinese(cause, "说话声音尚未完全就绪。");
                lblZipVoiceDetail.ForeColor = Theme.WarningColor;
                lblZipVoiceDetail.Text = Theme.Truncate(friendly, 76);
                SetFooter(friendly);
            }
            else
            {
                lastZipVoiceFailed = true;
                ExpandMirrorSelector();
                string stage = attempt != null && !string.IsNullOrEmpty(attempt.Stage) ? attempt.Stage : "安装说话声音";
                string cause = attempt != null ? attempt.EffectiveCause() : "";
                if (string.IsNullOrEmpty(cause)) cause = lastRawError;
                if (string.IsNullOrEmpty(cause)) cause = "说话声音安装进程退出，退出码 " + code.ToString(CultureInfo.InvariantCulture) + "。";
                if (attempt == null) attempt = BeginPreflightAttempt("安装说话声音", stage, cause);
                attempt.SetStage(stage);
                attempt.SetCause(cause);
                attempt.SetExitCode(code);
                string friendly = ErrorFormatter.ToFriendlyChinese(cause, "说话声音安装未完成，请查看日志了解详情。");
                lblZipVoiceDetail.ForeColor = Theme.DangerColor;
                lblZipVoiceDetail.Text = Theme.Truncate("失败阶段：" + stage + "；" + friendly, 76);
                SetFooterError("说话声音安装未完成，请查看日志了解详情。", cause);
                ReportAttempt(attempt, true);
            }
            RefreshHardwareStatus(null);
            RefreshModelStatus(delegate(ModelStatusResult status)
            {
                if (success && IsAutoLaunchMode() && (status == null || !status.Ok || status.AllReady))
                {
                    LaunchAppAndClose();
                }
            });
        }

        private void SwitchTtsEngine(string engine)
        {
            if (currentTaskKind != null) return;
            string target = (engine ?? "low").Trim().ToLowerInvariant();
            if (target != "low" && target != "medium" && target != "high" && target != "xhigh") return;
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
                        string cause = json != null ? (JsonLite.GetString(json, "message") ?? "") : "";
                        if (string.IsNullOrEmpty(cause)) cause = string.IsNullOrEmpty(result.StdErr) ? "切换语音引擎失败。" : result.StdErr.Trim();
                        FailureAttempt attempt = BeginPreflightAttempt("切换语音引擎", "切换语音引擎", cause);
                        attempt.SetExitCode(result.ExitCode);
                        foreach (string line in (result.StdOut ?? "").Split(new char[] { '\r', '\n' }, StringSplitOptions.RemoveEmptyEntries)) attempt.RecordStdout(line);
                        foreach (string line in (result.StdErr ?? "").Split(new char[] { '\r', '\n' }, StringSplitOptions.RemoveEmptyEntries)) attempt.RecordStderr(line);
                        SetFooterError("切换语音引擎失败，请查看日志了解详情。", cause);
                        ReportAttempt(attempt, true);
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
            lastRawError = "";
            string actionLabel = OperationLabel(kind);
            if (kind == "zipvoice" && lastTaskWasCheckOnly) actionLabel = "检查说话声音";
            FailureAttempt attempt = FailureLogging.NewAttempt(actionLabel, mirrorMode);
            attempt.SetStage(InitialOperationStage(kind));
            currentAttempt = attempt;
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
                                    string trimmedErr = captured.Trim();
                                    attempt.RecordStderr(captured);
                                    if (trimmedErr.Length > 0 && !trimmedErr.StartsWith("#< CLIXML", StringComparison.Ordinal))
                                    {
                                        InvokeSafe(delegate { lastRawError = trimmedErr; });
                                    }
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
                                attempt.RecordStdout(captured);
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
                    attempt.SetCause(ex.Message);
                    attempt.SetExitCode(-1);
                    if (!formClosing)
                    {
                        string message = ex.Message;
                        InvokeSafe(delegate { SetFooterError("任务执行失败，请查看日志了解详情。", message); });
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
            RotateMirrorIfAutoOnRetry(ref lastMaintenanceFailed);
            string storageError;
            if (!StoragePolicy.EnsureReady(layout.DataDir, StoragePolicy.MinRuntimeFreeBytes, "维护运行环境", out storageError))
            {
                FailureAttempt attempt = BeginPreflightAttempt("运行环境修复", "检查存储目录与空间", storageError);
                string friendly = ErrorFormatter.ToFriendlyChinese(storageError, "运行环境修复未开始，请查看日志了解详情。");
                lblRuntimeDetail.Text = Theme.Truncate("失败阶段：检查存储目录与空间；" + friendly, 96);
                SetFooterError("运行环境修复未开始，请查看日志了解详情。", storageError);
                ReportAttempt(attempt, true);
                return;
            }
            pipDownloadCount = 0;
            pipTotalCount = 15;
            maintenanceStage = 0;
            lastRawError = "";
            progressRuntime.Visible = true;
            progressRuntime.Indeterminate = true;
            progressRuntime.Value = 0;
            lblRuntimeDetail.Text = "正在准备运行环境…";
            SetFooter("正在准备运行环境…（" + MirrorLabel(mirrorMode) + "）");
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
                    ProcessUtil.QuoteArg(layout.BootstrapPs1Path)
                    + " -DataDir " + ProcessUtil.QuoteArg(layout.DataDir);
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
                StoragePolicy.ApplyEnvironment(psi, layout);
            }
            if (psi == null)
            {
                progressRuntime.Indeterminate = false;
                string missingMessage = "安装文件不完整，请重新下载安装包。";
                FailureAttempt attempt = BeginPreflightAttempt("运行环境修复", "检查安装文件", missingMessage);
                lblRuntimeDetail.Text = "失败阶段：检查安装文件；" + missingMessage;
                SetFooterError("运行环境修复未开始，请查看日志了解详情。", missingMessage);
                ReportAttempt(attempt, true);
                return;
            }
            StartStreamTask("maintenance", psi, true,
                delegate(string line) { HandleMaintenanceLine(line); },
                delegate(int code) { FinishMaintenance(code, runAutoLaunch); },
                delegate(string line) { HandleMaintenanceLine(line); });
        }

        private int pipDownloadCount = 0;
        private int pipTotalCount = 15;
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

            Dictionary<string, string> stageKv;
            if (TryParseKvLine(trimmed, "[STAGE] ", out stageKv))
            {
                int step = 0;
                int totalSteps = 0;
                if (stageKv.ContainsKey("step")) int.TryParse(stageKv["step"], NumberStyles.Integer, CultureInfo.InvariantCulture, out step);
                if (stageKv.ContainsKey("total")) int.TryParse(stageKv["total"], NumberStyles.Integer, CultureInfo.InvariantCulture, out totalSteps);
                if (step > 0 && totalSteps > 0)
                {
                    maintenanceStage = step;
                    if (currentAttempt != null) currentAttempt.SetStage("环境维护步骤 " + step.ToString(CultureInfo.InvariantCulture) + "/" + totalSteps.ToString(CultureInfo.InvariantCulture));
                    double pct = Math.Min(95.0, (step * 100.0) / totalSteps);
                    progressRuntime.Indeterminate = false;
                    if (pct > progressRuntime.Value) progressRuntime.Value = pct;
                    lblRuntimeDetail.Text = string.Format(CultureInfo.InvariantCulture, "正在准备运行环境…（{0}/{1}）", step, totalSteps);
                }
                return;
            }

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
                if (currentAttempt != null)
                {
                    currentAttempt.SetStage(file.IndexOf("python-", StringComparison.OrdinalIgnoreCase) >= 0 ? "下载 Python 3.11.9 便携包" : "下载运行组件");
                }
                double mappedPct = MapMaintenanceDownloadProgress(file, pct);
                if (mappedPct > progressRuntime.Value)
                {
                    progressRuntime.Value = mappedPct;
                }
                if (total > 0)
                {
                    lblRuntimeDetail.Text = string.Format(
                        CultureInfo.InvariantCulture,
                        "正在下载运行组件：{0} / {1}（{2}）",
                        FormatBytes(received), FormatBytes(total), FormatSpeed(speedBps));
                }
                else
                {
                    lblRuntimeDetail.Text = string.Format(
                        CultureInfo.InvariantCulture,
                        "正在下载运行组件：{0}（{1}）",
                        FormatBytes(received), FormatSpeed(speedBps));
                }
                return;
            }

            Dictionary<string, string> pipKv;
            if (TryParseKvLine(trimmed, "[PIP_DL] ", out pipKv))
            {
                pipDownloadCount++;
                if (currentAttempt != null) currentAttempt.SetStage("安装运行依赖");
                if (pipDownloadCount > pipTotalCount) pipTotalCount = pipDownloadCount;
                progressRuntime.Indeterminate = false;
                double nextVal = Math.Min(96, 82 + Math.Min(14, pipDownloadCount));
                if (nextVal > progressRuntime.Value) progressRuntime.Value = nextVal;
                lblRuntimeDetail.Text = string.Format(
                    CultureInfo.InvariantCulture,
                    "正在安装组件（{0}/{1}）",
                    pipDownloadCount,
                    pipTotalCount);
                return;
            }

            Match rawPipDl = Regex.Match(trimmed, @"^Downloading\s+(\S+)(?:\s+\(([^)]+)\))?", RegexOptions.IgnoreCase);
            if (rawPipDl.Success)
            {
                pipDownloadCount++;
                if (currentAttempt != null) currentAttempt.SetStage("安装运行依赖");
                if (pipDownloadCount > pipTotalCount) pipTotalCount = pipDownloadCount;
                progressRuntime.Indeterminate = false;
                double nextVal = Math.Min(96, 82 + Math.Min(14, pipDownloadCount));
                if (nextVal > progressRuntime.Value) progressRuntime.Value = nextVal;
                lblRuntimeDetail.Text = string.Format(
                    CultureInfo.InvariantCulture,
                    "正在安装组件（{0}/{1}）",
                    pipDownloadCount,
                    pipTotalCount);
                return;
            }

            if (trimmed.IndexOf("[1/4]", StringComparison.Ordinal) >= 0)
            {
                maintenanceStage = 1;
                if (currentAttempt != null) currentAttempt.SetStage("检查便携版 Python 运行环境");
                pipDownloadCount = 0;
                progressRuntime.Indeterminate = false;
                if (progressRuntime.Value < 15) progressRuntime.Value = 15;
                lblRuntimeDetail.Text = "正在检查运行环境…";
            }
            else if (trimmed.IndexOf("[2/4]", StringComparison.Ordinal) >= 0)
            {
                maintenanceStage = 2;
                if (currentAttempt != null) currentAttempt.SetStage("下载 Python 3.11.9 便携包");
                progressRuntime.Indeterminate = false;
                if (progressRuntime.Value < 20) progressRuntime.Value = 20;
                lblRuntimeDetail.Text = "正在下载运行环境…";
            }
            else if (trimmed.IndexOf("[3/4]", StringComparison.Ordinal) >= 0)
            {
                maintenanceStage = 3;
                if (currentAttempt != null) currentAttempt.SetStage("配置便携 Python 与 pip");
                progressRuntime.Indeterminate = false;
                if (progressRuntime.Value < 60) progressRuntime.Value = 60;
                lblRuntimeDetail.Text = "正在准备运行环境…";
            }
            else if (trimmed.IndexOf("[4/4]", StringComparison.Ordinal) >= 0)
            {
                maintenanceStage = 4;
                if (currentAttempt != null) currentAttempt.SetStage("安装运行依赖与应用组件");
                pipDownloadCount = 0;
                progressRuntime.Indeterminate = false;
                if (progressRuntime.Value < 82) progressRuntime.Value = 82;
                lblRuntimeDetail.Text = "正在安装组件…";
            }
            else if (trimmed.StartsWith("Installing collected packages:", StringComparison.OrdinalIgnoreCase))
            {
                if (currentAttempt != null) currentAttempt.SetStage("安装运行依赖");
                string pkgList = trimmed.Substring("Installing collected packages:".Length).Trim();
                int pkgCount = string.IsNullOrEmpty(pkgList) ? Math.Max(1, pipDownloadCount) : pkgList.Split(',').Length;
                if (pkgCount > pipTotalCount) pipTotalCount = pkgCount;
                progressRuntime.Indeterminate = false;
                if (progressRuntime.Value < 96) progressRuntime.Value = 96;
                lblRuntimeDetail.Text = string.Format(
                    CultureInfo.InvariantCulture,
                    "正在安装组件（{0}/{1}）",
                    pkgCount,
                    Math.Max(pkgCount, pipTotalCount));
            }
            else if (trimmed.StartsWith("Collecting ", StringComparison.OrdinalIgnoreCase))
            {
                if (currentAttempt != null) currentAttempt.SetStage("安装运行依赖");
                pipDownloadCount++;
                if (pipDownloadCount > pipTotalCount) pipTotalCount = pipDownloadCount;
                progressRuntime.Indeterminate = false;
                double nextVal = Math.Min(94, 82 + Math.Min(12, pipDownloadCount));
                if (nextVal > progressRuntime.Value) progressRuntime.Value = nextVal;
                lblRuntimeDetail.Text = string.Format(
                    CultureInfo.InvariantCulture,
                    "正在安装组件（{0}/{1}）",
                    pipDownloadCount,
                    pipTotalCount);
            }
            else if (trimmed.IndexOf("下载源", StringComparison.Ordinal) >= 0)
            {
                if (currentAttempt != null) currentAttempt.SetStage("选择下载源并安装运行依赖");
                lblRuntimeDetail.Text = Theme.Truncate(trimmed, 64);
            }
        }

        private void FinishMaintenance(int code, bool runAutoLaunch)
        {
            FailureAttempt attempt = currentAttempt;
            progressRuntime.Indeterminate = false;
            RefreshRuntimeStatus(delegate(CheckResult check)
            {
                bool ok = code == 0 && check != null && check.AllReady;
                if (ok)
                {
                    lastMaintenanceFailed = false;
                    progressRuntime.Value = 100;
                    SetFooter("运行环境已就绪。");
                    RefreshModelStatus(null);
                    if (runAutoLaunch) LaunchAppAndClose();
                }
                else if (taskWasCancelled)
                {
                    progressRuntime.Value = 0;
                    lblRuntimeDetail.Text = "已取消运行环境修复。";
                    SetFooter("已取消运行环境修复。");
                }
                else
                {
                    lastMaintenanceFailed = true;
                    ExpandMirrorSelector();
                    progressRuntime.Value = 0;
                    string stage = attempt != null ? attempt.Stage : "";
                    if (string.IsNullOrEmpty(stage) || (stage == "启动环境维护" && maintenanceStage > 0))
                        stage = MaintenanceStageLabel();
                    string cause = attempt != null ? attempt.EffectiveCause() : "";
                    if (string.IsNullOrEmpty(cause)) cause = lastRawError;
                    if (string.IsNullOrEmpty(cause)) cause = DeriveCheckFailure(check, code);
                    if (attempt == null)
                    {
                        attempt = BeginPreflightAttempt("运行环境修复", stage, cause);
                    }
                    attempt.SetStage(stage);
                    attempt.SetCause(cause);
                    attempt.SetExitCode(code);
                    string friendly = ErrorFormatter.ToFriendlyChinese(cause, "运行环境修复未完成，请查看日志了解详情。");
                    lblRuntimeDetail.Text = Theme.Truncate("失败阶段：" + stage + "；原因：" + friendly, 96);
                    SetFooterError("运行环境修复未完成，请查看日志了解详情。", cause);
                    ReportAttempt(attempt, true);
                }
            });
        }

        // ------------------------------------------------------------------
        // Voice models
        // ------------------------------------------------------------------

        private void StartModelDownload()
        {
            if (currentTaskKind != null) return;
            if (lastModelStatus != null && lastModelStatus.Ok
                && lastModelStatus.SttReady && lastModelStatus.VadReady && !lastModelStatus.TtsReady)
            {
                OnDownloadOrEnableZipVoice();
                return;
            }
            RotateMirrorIfAutoOnRetry(ref lastModelDownloadFailed);
            lastRawError = "";
            progressModels.Visible = true;
            progressModels.Value = 0;
            lblTaskDetail.Text = "正在准备下载语音模型…";
            SetFooter("正在下载语音模型（" + MirrorLabel(mirrorMode) + "）…");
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
                if (currentAttempt != null && stage == "probing_sources") currentAttempt.SetStage("测速下载源");
                else if (currentAttempt != null && stage == "downloading") currentAttempt.SetStage("下载语音模型");
                else if (currentAttempt != null && stage == "extracting") currentAttempt.SetStage("解压语音模型");
                else if (currentAttempt != null && stage == "verifying") currentAttempt.SetStage("校验语音模型");
                else if (currentAttempt != null && stage == "installing") currentAttempt.SetStage("安装语音模型");
                if (stage == "probing_sources")
                {
                    string text = "正在测速下载源，挑选最快线路…";
                    lblTaskDetail.Text = label.Length > 0 ? label + "：" + text : text;
                    SetFooter(text);
                }
                else if (stage == "downloading")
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
                else if (stage == "extracting") { lblTaskDetail.Text = label + "：正在解压…"; }
                else if (stage == "verifying") { lblTaskDetail.Text = label + "：正在校验完整性…"; }
                else if (stage == "installing") { lblTaskDetail.Text = label + "：正在安装…"; }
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
                    lastRawError = message;
                    if (currentAttempt != null)
                    {
                        currentAttempt.SetCause(message);
                        currentAttempt.SetStage("下载语音模型");
                    }
                    string friendly = ErrorFormatter.ToFriendlyChinese(message, "语音模型下载失败，请查看日志了解详情。");
                    lblTaskDetail.Text = Theme.Truncate(friendly, 60);
                    SetFooterError("语音模型下载失败，请查看日志了解详情。", message);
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
            FailureAttempt attempt = currentAttempt;
            bool success = code == 0;
            if (taskWasCancelled) success = false;
            if (success) progressModels.Value = 100;
            RefreshModelStatus(delegate(ModelStatusResult status)
            {
                if (success)
                {
                    lastModelDownloadFailed = false;
                    if (status != null && status.Ok && !status.TtsReady)
                    {
                        SetFooter("听音识别已就绪，正在继续安装说话声音…");
                        OnDownloadOrEnableZipVoice();
                        return;
                    }
                    if (IsAutoLaunchMode())
                    {
                        LaunchAppAndClose();
                        return;
                    }
                    SetFooter("语音模型已就绪。");
                }
                else if (taskWasCancelled)
                {
                    SetFooter("已取消下载。");
                }
                else
                {
                    lastModelDownloadFailed = true;
                    ExpandMirrorSelector();
                    string stage = attempt != null && !string.IsNullOrEmpty(attempt.Stage) ? attempt.Stage : "下载语音模型";
                    string cause = attempt != null ? attempt.EffectiveCause() : "";
                    if (string.IsNullOrEmpty(cause)) cause = lastRawError;
                    if (string.IsNullOrEmpty(cause)) cause = "语音模型下载进程退出，退出码 " + code.ToString(CultureInfo.InvariantCulture) + "。";
                    if (attempt == null) attempt = BeginPreflightAttempt("下载语音模型", stage, cause);
                    attempt.SetStage(stage);
                    attempt.SetCause(cause);
                    attempt.SetExitCode(code);
                    string friendly = ErrorFormatter.ToFriendlyChinese(cause, "语音模型下载未完成，请查看日志了解详情。");
                    lblTaskDetail.Text = Theme.Truncate("失败阶段：" + stage + "；" + friendly, 60);
                    SetFooterError("语音模型下载未完成，请查看日志了解详情。", cause);
                    ReportAttempt(attempt, true);
                }
            });
        }

        // ------------------------------------------------------------------
        // Application updates
        // ------------------------------------------------------------------

        private void StartUpdateCheck()
        {
            if (currentTaskKind != null) return;
            lastUpdateCheckInteractive = !suppressNextUpdateCheckDialog;
            suppressNextUpdateCheckDialog = false;
            FailureAttempt checkAttempt = FailureLogging.NewAttempt("检查软件更新", mirrorMode);
            checkAttempt.SetStage("检查软件更新");
            updateCheckAttempt = checkAttempt;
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
                checkAttempt.SetExitCode(result.ExitCode);
                checkAttempt.RecordStdout(result.StdOut);
                if (!string.IsNullOrEmpty(result.StdErr)) checkAttempt.RecordStderr(result.StdErr);
                InvokeSafe(delegate { FinishUpdateCheck(result); });
            });
            thread.IsBackground = true;
            thread.Start();
        }

        private void FinishUpdateCheck(ChildResult result)
        {
            FailureAttempt attempt = updateCheckAttempt;
            updateCheckAttempt = null;
            btnCheckUpdate.Enabled = currentTaskKind == null;
            string json = JsonLite.FindJsonLine(result.StdOut);
            if (json == null)
            {
                lastUpdateAvailable = false;
                btnInstallUpdate.Enabled = false;
                lblUpdateStatus.Text = "暂时无法检查更新，请稍后再试。";
                SetFooter("暂时无法检查更新。");
                ReportUpdateCheckFailure(attempt, lastRawError.Length > 0 ? lastRawError : (string.IsNullOrEmpty(result.StdErr) ? "无法读取更新检查结果。" : result.StdErr.Trim()));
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
                lblUpdateNotes.Text = string.IsNullOrEmpty(firstLine) ? "点击下方「下载并安装更新」（会自动保留个人数据）" : Theme.Truncate(firstLine, 90);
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
                string checkCause = string.IsNullOrEmpty(message) ? "更新检查失败。" : message;
                lastRawError = checkCause;
                ReportUpdateCheckFailure(attempt, checkCause);
            }
        }

        private void ReportUpdateCheckFailure(FailureAttempt attempt, string cause)
        {
            if (attempt == null) return;
            attempt.SetCause(cause);
            attempt.SetStage("检查软件更新");
            ReportAttempt(attempt, lastUpdateCheckInteractive);
        }

        private void StartUpdateDownload()
        {
            if (currentTaskKind != null) return;
            RotateMirrorIfAutoOnRetry(ref lastUpdateDownloadFailed);
            lastRawError = "";
            downloadedUpdatePath = "";
            downloadedUpdateVerifiedSha = false;
            progressUpdate.Visible = true;
            progressUpdate.Value = 0;
            lblUpdateStatus.Text = "正在下载更新包…";
            lblUpdateNotes.Visible = false;
            SetFooter("正在下载更新包（" + MirrorLabel(mirrorMode) + "）…");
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
                if (currentAttempt != null) currentAttempt.SetStage("下载更新包");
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
                    lastRawError = message;
                    if (currentAttempt != null)
                    {
                        currentAttempt.SetCause(message);
                        currentAttempt.SetStage("下载更新包");
                    }
                    lblUpdateStatus.Text = ErrorFormatter.ToFriendlyChinese(message, "更新包下载失败，请查看日志了解详情。");
                    SetFooterError("更新包下载失败，请查看日志了解详情。", message);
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
                    if (!string.IsNullOrEmpty(message))
                    {
                        lastRawError = message;
                        if (currentAttempt != null) currentAttempt.SetCause(message);
                    }
                }
            }
        }

        private void FinishUpdateDownload(int code)
        {
            FailureAttempt attempt = currentAttempt;
            string path = downloadedUpdatePath;
            bool verified = downloadedUpdateVerifiedSha;
            downloadedUpdatePath = "";
            downloadedUpdateVerifiedSha = false;
            if (code == 0 && !taskWasCancelled && !string.IsNullOrEmpty(path))
            {
                lastUpdateDownloadFailed = false;
                StartInstaller(path, verified);
                return;
            }
            if (taskWasCancelled)
            {
                lblUpdateStatus.Text = "已取消下载更新。";
                SetFooter("已取消下载更新。");
                return;
            }
            lastUpdateDownloadFailed = true;
            ExpandMirrorSelector();
            string stage = attempt != null && !string.IsNullOrEmpty(attempt.Stage) ? attempt.Stage : "下载更新包";
            string cause = attempt != null ? attempt.EffectiveCause() : "";
            if (string.IsNullOrEmpty(cause)) cause = lastRawError;
            if (string.IsNullOrEmpty(cause)) cause = "更新包下载进程退出，退出码 " + code.ToString(CultureInfo.InvariantCulture) + "。";
            if (attempt == null) attempt = BeginPreflightAttempt("下载更新包", stage, cause);
            attempt.SetStage(stage);
            attempt.SetCause(cause);
            attempt.SetExitCode(code);
            string friendly = ErrorFormatter.ToFriendlyChinese(cause, "更新包下载未完成，请查看日志了解详情。");
            lblUpdateStatus.Text = Theme.Truncate("失败阶段：" + stage + "；原因：" + friendly, 90);
            SetFooterError("更新包下载未完成，请查看日志了解详情。", cause);
            ReportAttempt(attempt, true);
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
                FailureAttempt attempt = BeginPreflightAttempt("安装更新", "校验更新包路径", ex.Message);
                lblUpdateStatus.Text = "更新包路径无效，已拒绝运行。";
                SetFooterError("更新包路径校验失败，请查看日志了解详情。", ex.Message);
                ReportAttempt(attempt, true);
                return;
            }
            if (!IsInsideUpdatesDirectory(fullPath) || !File.Exists(fullPath))
            {
                string cause = "更新包路径校验失败，已拒绝运行。";
                FailureAttempt attempt = BeginPreflightAttempt("安装更新", "校验更新包路径", cause);
                lblUpdateStatus.Text = "更新包路径校验失败，已拒绝运行。";
                SetFooterError("更新包路径校验失败，已拒绝运行。", cause);
                ReportAttempt(attempt, true);
                return;
            }
            if (fullPath.EndsWith(".zip", StringComparison.OrdinalIgnoreCase))
            {
                try
                {
                    ShowZipUpdateDialog(fullPath);
                    SetFooter("更新包已下载：" + Path.GetFileName(fullPath));
                }
                catch (Exception ex)
                {
                    FailureAttempt attempt = BeginPreflightAttempt("安装更新", "打开更新包", ex.Message);
                    lblUpdateStatus.Text = "打开更新包失败。";
                    SetFooterError("打开更新包失败，请查看日志了解详情。", ex.Message);
                    ReportAttempt(attempt, true);
                }
                return;
            }
            if (!fullPath.EndsWith(".exe", StringComparison.OrdinalIgnoreCase))
            {
                string cause = "更新包类型不受支持，已拒绝运行。";
                FailureAttempt attempt = BeginPreflightAttempt("安装更新", "校验更新包类型", cause);
                lblUpdateStatus.Text = "更新包类型不受支持，已拒绝运行。";
                SetFooterError("更新包类型不受支持，已拒绝运行。", cause);
                ReportAttempt(attempt, true);
                return;
            }
            if (!verifiedSha256)
            {
                DialogResult answer = MessageBox.Show(this,
                    "无法确认这个更新包是否完整、安全。建议点「否」，稍后重新检查更新。\n\n是否仍要继续运行它？",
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
                FailureAttempt attempt = BeginPreflightAttempt("安装更新", "启动安装程序", ex.Message);
                lblUpdateStatus.Text = "启动安装程序失败：" + ex.Message;
                SetFooterError("启动安装程序失败，请查看日志了解详情。", ex.Message);
                ReportAttempt(attempt, true);
            }
        }

        private void ShowZipUpdateDialog(string fullPath)
        {
            using (Form dialog = new Form())
            {
                dialog.Text = "OpenVTS-Live 更新";
                dialog.FormBorderStyle = FormBorderStyle.FixedDialog;
                dialog.StartPosition = FormStartPosition.CenterParent;
                dialog.MaximizeBox = false;
                dialog.MinimizeBox = false;
                dialog.BackColor = Color.White;
                dialog.Font = Theme.Font(9.5f, FontStyle.Regular);
                dialog.ClientSize = new Size(460, 210);

                Label lbl = new Label();
                lbl.Text = "更新压缩包已下载完成：\n" + fullPath +
                    "\n\n请按以下步骤完成更新：\n" +
                    "1. 点击下方「打开所在文件夹」找到下载的压缩包。\n" +
                    "2. 将压缩包解压到一个新的空文件夹（请勿直接覆盖当前目录）。\n" +
                    "3. 关闭当前程序，从解压后的新文件夹启动 OpenVTS-Live。";
                lbl.Location = new Point(20, 16);
                lbl.Size = new Size(420, 134);
                lbl.ForeColor = Theme.TextPrimary;
                lbl.BackColor = Color.White;
                dialog.Controls.Add(lbl);

                RoundedButton btnOpenDir = new RoundedButton();
                btnOpenDir.Text = "打开所在文件夹";
                btnOpenDir.Accent = true;
                btnOpenDir.Size = new Size(140, 34);
                btnOpenDir.Location = new Point(214, 160);
                btnOpenDir.Click += delegate
                {
                    try
                    {
                        ProcessStartInfo explorer = new ProcessStartInfo();
                        explorer.FileName = "explorer.exe";
                        explorer.Arguments = "/select," + ProcessUtil.QuoteArg(fullPath);
                        explorer.UseShellExecute = true;
                        Process.Start(explorer);
                    }
                    catch { }
                };
                dialog.Controls.Add(btnOpenDir);

                RoundedButton btnOk = new RoundedButton();
                btnOk.Text = "关闭";
                btnOk.Size = new Size(80, 34);
                btnOk.Location = new Point(360, 160);
                btnOk.Click += delegate { dialog.Close(); };
                dialog.Controls.Add(btnOk);

                dialog.ShowDialog(this);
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
                if (arg == "--silent" || arg == "--quiet" || arg == "--no-dialog" || arg == "--headless") continue;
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
            LauncherOptions parsedOptions = null;
            try
            {
                Application.EnableVisualStyles();
                Application.SetCompatibleTextRenderingDefault(false);
                NativeMethods.TryEnableDpiAwareness();
                NativeMethods.TrySetAppUserModelId("OpenVTS.Live.Launcher");
                LauncherOptions options = LauncherOptions.Parse(args);
                parsedOptions = options;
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
                    LauncherOptions options = parsedOptions;
                    if (options == null)
                    {
                        try { options = LauncherOptions.Parse(args); } catch { }
                    }
                    AppLayout layout = AppLayout.Detect(options != null ? options.DataDir : null);
                    string mirror = "auto";
                    try
                    {
                        LauncherPrefs prefs = LauncherPrefs.Load(layout.PrefsPath);
                        if (!string.IsNullOrEmpty(options != null ? options.MirrorMode : null))
                            mirror = LauncherPrefs.NormalizeMirror(options.MirrorMode);
                        else if (prefs.MirrorModeExplicit) mirror = prefs.MirrorMode;
                    }
                    catch { }
                    FailureAttempt attempt = FailureLogging.NewAttempt("启动 OpenVTS-Live 启动器", mirror);
                    attempt.SetStage("初始化启动器");
                    attempt.SetCause(ex.Message);
                    attempt.SetExitCode(-1);
                    FailureLogging.Report(
                        attempt,
                        layout.DataDir,
                        AppVersion.Text(layout),
                        layout.IsPackaged ? "packaged" : "source",
                        options == null || !options.IsNonInteractive());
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
                prefs.MirrorModeExplicit = (prefs.MirrorMode == "cn" || prefs.MirrorMode == "global");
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
                if (setup.PendingManagerMode != ManagerMode.None)
                {
                    ManagerForm manager = new ManagerForm(layout, options, prefs, mirrorMode, setup.PendingManagerMode);
                    Application.Run(manager);
                    return manager.ExitCode;
                }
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
            sb.AppendLine("NakaLive 启动器 — 你的 AI 中之人");
            sb.AppendLine();
            sb.AppendLine("用法：");
            sb.AppendLine("  NakaLive.exe                      启动软件（自动检测并准备运行环境）");
            sb.AppendLine("  NakaLive.exe --manage             打开环境管理（更新 / 依赖 / 语音模型）");
            sb.AppendLine("  NakaLive.exe --check              输出运行环境自检 JSON");
            sb.AppendLine("  NakaLive.exe --probe-ready        运行环境就绪时返回 0");
            sb.AppendLine("  NakaLive.exe --model-status       输出语音模型状态 JSON");
            sb.AppendLine("  NakaLive.exe --hardware-probe     输出 64 位显存与硬件推荐 JSON");
            sb.AppendLine("  NakaLive.exe --zipvoice-status    输出当前语音档位运行时状态 JSON");
            sb.AppendLine("  NakaLive.exe --set-tts-engine <low|medium|high|xhigh>  切换语音档位");
            sb.AppendLine("  NakaLive.exe --check-update       输出软件更新检查 JSON");
            sb.AppendLine("  NakaLive.exe --download-models    下载缺失的语音模型");
            sb.AppendLine("  NakaLive.exe --maintain           修复运行依赖");
            sb.AppendLine("  NakaLive.exe --mirror-mode <auto|cn|global>  切换下载镜像模式");
            sb.AppendLine("  NakaLive.exe --help               显示本帮助");
            try { MessageBox.Show(sb.ToString(), "NakaLive", MessageBoxButtons.OK, MessageBoxIcon.Information); } catch { }
        }
    }
}

