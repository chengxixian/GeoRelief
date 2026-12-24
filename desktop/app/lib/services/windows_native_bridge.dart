// SPDX-License-Identifier: GPL-3.0-or-later
import 'dart:convert';
import 'dart:io';
import 'package:path/path.dart' as p;

/// Pure-Dart Windows native file/folder dialogs & JSON preferences store.
/// Eliminates Flutter native plugin symlink requirements on Windows.
class WindowsNativeBridge {
  static String get settingsFilePath {
    final base = Platform.environment['LOCALAPPDATA'] ?? Directory.systemTemp.path;
    return p.join(base, 'GeoReliefDesktop', 'settings.json');
  }

  static Future<Map<String, dynamic>> loadSettings() async {
    try {
      final f = File(settingsFilePath);
      if (await f.exists()) {
        final raw = await f.readAsString(encoding: utf8);
        return Map<String, dynamic>.from(jsonDecode(raw) as Map);
      }
    } catch (_) {}
    return {};
  }

  static Future<void> saveSettings(Map<String, dynamic> patch) async {
    try {
      final f = File(settingsFilePath);
      await f.parent.create(recursive: true);
      final cur = await loadSettings();
      cur.addAll(patch);
      await f.writeAsString(const JsonEncoder.withIndent('  ').convert(cur), encoding: utf8);
    } catch (_) {}
  }

  static Future<String?> pickSurveyOrVideoFile({
    String title = '选择 GeoRelief 测区 ZIP 或手持扫描视频',
  }) async {
    final safeTitle = title.replaceAll("'", "''");
    final script = '''
Add-Type -AssemblyName System.Windows.Forms
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
\$dlg = New-Object System.Windows.Forms.OpenFileDialog
\$dlg.Title = '$safeTitle'
\$dlg.Filter = 'GeoRelief ZIP / Video (*.zip;*.mp4;*.mov;*.mkv;*.avi)|*.zip;*.mp4;*.mov;*.mkv;*.avi|All Files (*.*)|*.*'
\$dlg.CheckFileExists = \$true
if (\$dlg.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) {
    Write-Output \$dlg.FileName
}
''';
    return _runStaDialog(script);
  }

  static Future<String?> pickDirectory({String title = '选择目录'}) async {
    final safeTitle = title.replaceAll("'", "''");
    final script = '''
Add-Type -AssemblyName System.Windows.Forms
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
\$dlg = New-Object System.Windows.Forms.FolderBrowserDialog
\$dlg.Description = '$safeTitle'
\$dlg.UseDescriptionForTitle = \$true
if (\$dlg.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) {
    Write-Output \$dlg.SelectedPath
}
''';
    return _runStaDialog(script);
  }

  static Future<String?> _runStaDialog(String psScript) async {
    try {
      final encoded = base64Encode(_utf16leBytes(psScript));
      final res = await Process.run(
        'powershell.exe',
        ['-NoProfile', '-STA', '-EncodedCommand', encoded],
        stdoutEncoding: utf8,
      );
      if (res.exitCode == 0) {
        final out = res.stdout.toString().trim();
        if (out.isNotEmpty) return out.split('\n').last.trim();
      }
    } catch (_) {}
    return null;
  }

  static List<int> _utf16leBytes(String s) {
    final bytes = <int>[];
    for (final unit in s.codeUnits) {
      bytes.add(unit & 0xFF);
      bytes.add((unit >> 8) & 0xFF);
    }
    return bytes;
  }
}
