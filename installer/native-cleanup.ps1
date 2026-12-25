param(
    [Parameter(Mandatory = $true)][string]$Root,
    [Parameter(Mandatory = $true)][string]$Plan,
    [Parameter(Mandatory = $true)][string]$CurrentManifest,
    [Parameter(Mandatory = $true)][string]$ResultFile,
    [string]$PreviousManifest
)

$ErrorActionPreference = 'Stop'

try {
    Add-Type -TypeDefinition @'
using System;
using System.Collections.Generic;
using System.ComponentModel;
using System.IO;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text.RegularExpressions;
using System.Threading;
using System.Threading.Tasks;
using Microsoft.Win32.SafeHandles;

public sealed class NativeLegacyCleanup
{
    const uint ReadAttributes = 0x80;
    const uint GenericRead = 0x80000000;
    const uint DeleteAccess = 0x10000;
    const uint ShareRead = 1;
    const uint OpenExisting = 3;
    const uint OpenReparsePoint = 0x00200000;
    const uint BackupSemantics = 0x02000000;
    const uint ReparsePoint = 0x400;
    const uint DirectoryAttribute = 0x10;

    [StructLayout(LayoutKind.Sequential)]
    struct FileInfo
    {
        public uint Attributes;
        public System.Runtime.InteropServices.ComTypes.FILETIME Creation;
        public System.Runtime.InteropServices.ComTypes.FILETIME Access;
        public System.Runtime.InteropServices.ComTypes.FILETIME Write;
        public uint Volume;
        public uint SizeHigh;
        public uint SizeLow;
        public uint Links;
        public uint IndexHigh;
        public uint IndexLow;
    }

    [StructLayout(LayoutKind.Sequential)]
    struct Disposition
    {
        [MarshalAs(UnmanagedType.U1)] public bool Delete;
    }

    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    static extern SafeFileHandle CreateFile(string path, uint access, uint sharing, IntPtr security, uint creation, uint flags, IntPtr template);
    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    static extern uint GetFileAttributes(string path);
    [DllImport("kernel32.dll", SetLastError = true)]
    static extern bool GetFileInformationByHandle(SafeFileHandle handle, out FileInfo info);
    [DllImport("kernel32.dll", SetLastError = true)]
    static extern bool SetFileInformationByHandle(SafeFileHandle handle, int kind, ref Disposition info, uint bytes);

    public static string Relative(string value)
    {
        if (String.IsNullOrEmpty(value)) throw new IOException("Empty owned path");
        string normalized = value.Replace('/', '\\');
        foreach (string part in normalized.Split('\\'))
        {
            if (part.Length == 0 || part == "." || part == ".." || part.EndsWith(".") || part.EndsWith(" ") ||
                Regex.IsMatch(part, "[\\x00-\\x1f<>:\"|?*]") ||
                Regex.IsMatch(part, "^(CON|CONIN\\$|CONOUT\\$|CLOCK\\$|PRN|AUX|NUL|COM[0-9\u00b9\u00b2\u00b3]|LPT[0-9\u00b9\u00b2\u00b3])( *\\.| *$)", RegexOptions.IgnoreCase))
                throw new IOException("Unsafe owned path: " + value);
        }
        return normalized;
    }

    public static bool Protected(string value)
    {
        string root = Relative(value).Split('\\')[0];
        string stem = root.Split('.')[0];
        return Regex.IsMatch(stem, "^(settings|secrets|prompts|extensions|models)$", RegexOptions.IgnoreCase) ||
            String.Equals(root, ".env", StringComparison.OrdinalIgnoreCase) ||
            root.StartsWith(".env.", StringComparison.OrdinalIgnoreCase);
    }

    public static string TargetRoot(string value)
    {
        if (!Regex.IsMatch(value, @"^[A-Za-z]:[\\/]")) throw new IOException("Install root must be a local absolute drive path");
        string full = Path.GetFullPath(value).TrimEnd('\\');
        if (full.Length <= 3 || !String.Equals(full, value.TrimEnd('\\'), StringComparison.OrdinalIgnoreCase))
            throw new IOException("Install root must be a normalized non-root directory");
        return full;
    }

    static SafeFileHandle Open(string path, uint access, bool directory, out bool absent)
    {
        SafeFileHandle handle = CreateFile(path, access, ShareRead, IntPtr.Zero, OpenExisting, OpenReparsePoint | BackupSemantics, IntPtr.Zero);
        absent = false;
        if (handle.IsInvalid)
        {
            int error = Marshal.GetLastWin32Error();
            handle.Dispose();
            if (error == 2 || error == 3) { absent = true; return null; }
            throw new IOException(path + ": " + new Win32Exception(error).Message);
        }
        try
        {
            FileInfo info;
            if (!GetFileInformationByHandle(handle, out info)) throw new Win32Exception(Marshal.GetLastWin32Error());
            if ((info.Attributes & ReparsePoint) != 0) throw new IOException("Link or reparse point rejected: " + path);
            if (((info.Attributes & DirectoryAttribute) != 0) != directory) throw new IOException("Unexpected file/directory type: " + path);
            if (!directory && info.Links != 1) throw new IOException("Hard-linked legacy file rejected: " + path);
            return handle;
        }
        catch { handle.Dispose(); throw; }
    }

    static bool Absent(string path)
    {
        if (GetFileAttributes(path) != 0xFFFFFFFF) return false;
        int error = Marshal.GetLastWin32Error();
        return error == 2 || error == 3;
    }

    static bool LockAncestors(string path, List<SafeFileHandle> locks)
    {
        string volume = Path.GetPathRoot(path);
        string current = volume;
        string[] parts = path.Substring(volume.Length).Split(new char[] { '\\' }, StringSplitOptions.RemoveEmptyEntries);
        for (int i = -1; i < parts.Length; i++)
        {
            if (i >= 0) current = Path.Combine(current, parts[i]);
            bool absent;
            SafeFileHandle handle = Open(current, ReadAttributes, true, out absent);
            if (absent) return false;
            locks.Add(handle);
        }
        return true;
    }

    static void Unlock(List<SafeFileHandle> locks)
    {
        for (int i = locks.Count - 1; i >= 0; i--) locks[i].Dispose();
    }

    sealed class Identity
    {
        public long Bytes;
        public string Sha256;
    }

    static readonly Regex Bytecode = new Regex(@"^(.+?)\.[a-z]+-\d+(\.opt-\d+)?\.py[co]$", RegexOptions.IgnoreCase);
    readonly string root;
    readonly HashSet<string> current = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
    readonly HashSet<string> currentDirectories = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
    readonly SortedDictionary<string, List<Identity>> owned = new SortedDictionary<string, List<Identity>>(StringComparer.OrdinalIgnoreCase);
    public readonly List<string> Preserved = new List<string>();
    public int Removed;

    public NativeLegacyCleanup(string value)
    {
        root = TargetRoot(value);
        var locks = new List<SafeFileHandle>();
        try { LockAncestors(root, locks); }
        finally { Unlock(locks); }
    }

    static IEnumerable<string> Ancestors(string relative)
    {
        for (string parent = Path.GetDirectoryName(relative); !String.IsNullOrEmpty(parent); parent = Path.GetDirectoryName(parent))
            yield return parent;
    }

    public void Ship(string path)
    {
        string relative = Relative(path);
        current.Add(relative);
        foreach (string parent in Ancestors(relative)) currentDirectories.Add(parent);
    }

    static Identity Check(string path, long bytes, string sha256)
    {
        Relative(path);
        if (bytes < 0 || sha256 == null || !Regex.IsMatch(sha256, "^[0-9a-f]{64}$")) throw new IOException("Invalid owned identity: " + path);
        return new Identity { Bytes = bytes, Sha256 = sha256 };
    }

    void Own(string path, Identity identity)
    {
        string relative = Relative(path);
        List<Identity> identities;
        if (!owned.TryGetValue(relative, out identities)) owned.Add(relative, identities = new List<Identity>());
        identities.Add(identity);
    }

    static string Digest(Stream stream)
    {
        using (var hash = SHA256.Create()) return BitConverter.ToString(hash.ComputeHash(stream)).Replace("-", "").ToLowerInvariant();
    }

    public void ReadPlan(string file, string manifest)
    {
        string[] lines = File.ReadAllLines(file);
        string manifestSha256;
        using (FileStream stream = File.OpenRead(manifest)) manifestSha256 = Digest(stream);
        if (lines.Length < 2 || lines[0] != "puripuly-heart/native-installer-cleanup/v3" || lines[1] != manifestSha256)
            throw new IOException("Cleanup plan does not belong to this version's file list");
        for (int i = 2; i < lines.Length; i++)
        {
            string[] fields = lines[i].Split('\t');
            long bytes;
            if (fields.Length != 3 || !Int64.TryParse(fields[0], out bytes)) throw new IOException("Invalid cleanup plan line: " + (i + 1));
            if (Protected(fields[2])) throw new IOException("Protected user data is not a cleanup candidate: " + fields[2]);
            if (current.Contains(Relative(fields[2]))) throw new IOException("Current file is not a cleanup candidate: " + fields[2]);
            Own(fields[2], Check(fields[2], bytes, fields[1]));
        }
    }

    public void OwnPrevious(string[] paths, long[] bytes, string[] hashes)
    {
        var identities = new Identity[paths.Length];
        for (int i = 0; i < paths.Length; i++) identities[i] = Check(paths[i], bytes[i], hashes[i]);
        for (int i = 0; i < paths.Length; i++)
            if (!Protected(paths[i]) && !current.Contains(Relative(paths[i]))) Own(paths[i], identities[i]);
    }

    public void Run()
    {
        var modules = new Dictionary<string, HashSet<string>>(StringComparer.OrdinalIgnoreCase);
        var tops = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        Parallel.ForEach(owned, entry => Try(() => RemoveFile(entry.Key, entry.Value)));
        foreach (KeyValuePair<string, List<Identity>> entry in owned)
        {
            int separator = entry.Key.IndexOf('\\');
            if (separator < 0) continue;
            tops.Add(entry.Key.Substring(0, separator));
            if (!entry.Key.EndsWith(".py", StringComparison.OrdinalIgnoreCase)) continue;
            string directory = Path.GetDirectoryName(entry.Key);
            HashSet<string> names;
            if (!modules.TryGetValue(directory, out names))
                modules.Add(directory, names = new HashSet<string>(StringComparer.OrdinalIgnoreCase));
            names.Add(Path.GetFileNameWithoutExtension(entry.Key));
        }
        foreach (KeyValuePair<string, HashSet<string>> entry in modules)
        {
            string cache = Path.Combine(entry.Key, "__pycache__");
            foreach (string name in Names(cache, false))
            {
                Match match = Bytecode.Match(name);
                if (match.Success && entry.Value.Contains(match.Groups[1].Value))
                    Try(() => RemoveFile(Path.Combine(cache, name), null));
            }
        }
        foreach (string top in tops) RemoveEmptyDirectories(top);
    }

    void Try(Action action)
    {
        try { action(); }
        catch (Exception error) { lock (Preserved) Preserved.Add(error.GetBaseException().Message); }
    }

    List<string> Names(string relative, bool directories)
    {
        var names = new List<string>();
        Try(() =>
        {
            var directory = new DirectoryInfo(Path.Combine(root, relative));
            if (!directory.Exists || (directory.Attributes & FileAttributes.ReparsePoint) != 0) return;
            foreach (FileSystemInfo item in directory.GetFileSystemInfos())
                if (((item.Attributes & FileAttributes.Directory) != 0) == directories && (item.Attributes & FileAttributes.ReparsePoint) == 0)
                    names.Add(item.Name);
        });
        return names;
    }

    void RemoveEmptyDirectories(string relative)
    {
        foreach (string name in Names(relative, true)) RemoveEmptyDirectories(Path.Combine(relative, name));
        if (!currentDirectories.Contains(relative)) Try(() => EmptyDirectory(relative));
    }

    void RemoveFile(string relative, List<Identity> identities)
    {
        string path = Path.Combine(root, relative);
        if (Absent(path)) return;
        var locks = new List<SafeFileHandle>();
        try
        {
            if (!LockAncestors(Path.GetDirectoryName(path), locks)) return;
            bool absent;
            using (SafeFileHandle handle = Open(path, GenericRead | DeleteAccess, false, out absent))
            {
                if (absent) return;
                using (var stream = new FileStream(handle, FileAccess.Read))
                {
                    if (identities != null && !Unchanged(stream, identities)) throw new IOException("Modified legacy file: " + path);
                    var disposition = new Disposition { Delete = true };
                    if (!SetFileInformationByHandle(handle, 4, ref disposition, 1))
                        throw new IOException(path + ": " + new Win32Exception(Marshal.GetLastWin32Error()).Message);
                    Interlocked.Increment(ref Removed);
                }
            }
        }
        finally { Unlock(locks); }
    }

    static bool Unchanged(FileStream stream, List<Identity> identities)
    {
        string digest = null;
        foreach (Identity identity in identities)
        {
            if (stream.Length != identity.Bytes) continue;
            if (digest == null) digest = Digest(stream);
            if (digest == identity.Sha256) return true;
        }
        return false;
    }

    void EmptyDirectory(string relative)
    {
        string path = Path.Combine(root, relative);
        var locks = new List<SafeFileHandle>();
        try
        {
            if (!LockAncestors(Path.GetDirectoryName(path), locks)) return;
            bool absent;
            using (SafeFileHandle handle = Open(path, ReadAttributes | DeleteAccess, true, out absent))
            {
                if (absent) return;
                var disposition = new Disposition { Delete = true };
                if (!SetFileInformationByHandle(handle, 4, ref disposition, 1))
                {
                    int error = Marshal.GetLastWin32Error();
                    if (error != 145) throw new IOException(path + ": " + new Win32Exception(error).Message);
                }
            }
        }
        finally { Unlock(locks); }
    }
}
'@
    function Read-Inventory([string]$Path) {
        $manifest = Get-Content -LiteralPath $Path -Raw -Encoding UTF8 | ConvertFrom-Json
        if (($manifest.schema -ne 'puripuly-heart/native-artifact-manifest/v1') -or ($manifest.inventory -isnot [Array])) {
            throw 'Invalid native artifact ownership manifest'
        }
        , $manifest.inventory
    }
    $cleanup = New-Object NativeLegacyCleanup $Root
    foreach ($item in (Read-Inventory $CurrentManifest)) { $cleanup.Ship($item.path) }
    $cleanup.ReadPlan($Plan, $CurrentManifest)
    if ($PreviousManifest) {
        try {
            $previous = Read-Inventory $PreviousManifest
            foreach ($item in $previous) {
                if (($item.bytes -isnot [int]) -and ($item.bytes -isnot [long])) { throw "Invalid previous owned size: $($item.path)" }
            }
            $cleanup.OwnPrevious(
                [string[]]@($previous | ForEach-Object { $_.path }),
                [long[]]@($previous | ForEach-Object { $_.bytes }),
                [string[]]@($previous | ForEach-Object { $_.sha256 }))
        } catch {
            $cleanup.Preserved.Add("Previous version file list was not used: $($_.Exception.GetBaseException().Message)")
        }
    }
    $cleanup.Run()
    [IO.File]::WriteAllText($ResultFile, ("Removed legacy files: {0}; preserved inaccessible or changed paths: {1}.{2}{3}" -f $cleanup.Removed, $cleanup.Preserved.Count, [Environment]::NewLine, ($cleanup.Preserved -join [Environment]::NewLine)), (New-Object Text.UTF8Encoding($false)))
    exit 0
}
catch {
    [IO.File]::WriteAllText($ResultFile, $_.Exception.GetBaseException().Message, (New-Object Text.UTF8Encoding($false)))
    exit 20
}
