// SPDX-License-Identifier: GPL-3.0-or-later
import 'package:flutter/material.dart';
import '../services/engine_manager.dart';
import '../services/windows_native_bridge.dart';
import '../state/app_controller.dart';
import '../theme/georelief_theme.dart';

class SettingsScreen extends StatefulWidget {
  final AppController controller;

  const SettingsScreen({super.key, required this.controller});

  @override
  State<SettingsScreen> createState() => _SettingsScreenState();
}

class _SettingsScreenState extends State<SettingsScreen> {
  late String _installBackend;
  bool _existingOnly = false;
  bool _useChinaMirror = true;
  bool _forceReinstallTorch = false;
  late final TextEditingController _venvCtrl;

  @override
  void initState() {
    super.initState();
    final c = widget.controller;
    _installBackend = c.systemInfo?.gpuBackend ?? (c.cudaAvailable ? 'cuda' : 'cpu');
    _venvCtrl = TextEditingController(text: c.engine.defaultTargetVenv);
  }

  @override
  void dispose() {
    _venvCtrl.dispose();
    super.dispose();
  }

  Future<void> _pickVenvFolder() async {
    final dir = await WindowsNativeBridge.pickDirectory(
      title: '选择 PyTorch / KV-SLAM Python 运行时安装目录',
    );
    if (dir != null && mounted) {
      setState(() => _venvCtrl.text = dir);
    }
  }

  @override
  Widget build(BuildContext context) {
    final c = widget.controller;
    final cs = Theme.of(context).colorScheme;
    final sys = c.systemInfo;
    final eng = c.engine;
    final setupBusy = eng.status == EngineLifecycle.settingUp || eng.status == EngineLifecycle.starting;

    return ListView(
      padding: const EdgeInsets.only(bottom: 24),
      children: [
        // Appearance & M3E Palette Card (synced with GeoRelief Android Theme.kt)
        Card(
          child: Padding(
            padding: const EdgeInsets.all(22),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  '外观与 Material 3 Expressive 配色',
                  style: Theme.of(context).textTheme.titleMedium?.copyWith(fontWeight: FontWeight.w700),
                ),
                const SizedBox(height: 4),
                Text(
                  '与手机端 GeoRelief 共用四套自然地貌主题色板，实时切换零卡顿。',
                  style: TextStyle(color: cs.onSurfaceVariant, fontSize: 12),
                ),
                const SizedBox(height: 16),
                SegmentedButton<GeoThemeMode>(
                  segments: GeoThemeMode.values
                      .map((m) => ButtonSegment(value: m, label: Text(m.label)))
                      .toList(),
                  selected: {c.themeMode},
                  onSelectionChanged: (s) => c.setThemeMode(s.first),
                ),
                const SizedBox(height: 16),
                Wrap(
                  spacing: 12,
                  runSpacing: 12,
                  children: GeoPalette.values.map((pal) {
                    final active = c.palette == pal;
                    return InkWell(
                      borderRadius: BorderRadius.circular(20),
                      onTap: () => c.setPalette(pal),
                      child: AnimatedContainer(
                        duration: const Duration(milliseconds: 220),
                        padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 12),
                        decoration: BoxDecoration(
                          color: active ? cs.primaryContainer : cs.surfaceContainer,
                          borderRadius: BorderRadius.circular(20),
                          border: Border.all(
                            color: active ? cs.primary : cs.outlineVariant.withValues(alpha: 0.3),
                            width: active ? 2 : 1,
                          ),
                        ),
                        child: Row(
                          mainAxisSize: MainAxisSize.min,
                          children: [
                            Container(
                              width: 22,
                              height: 22,
                              decoration: BoxDecoration(
                                color: pal.seedColor,
                                shape: BoxShape.circle,
                                border: Border.all(color: Colors.white.withValues(alpha: 0.6), width: 2),
                              ),
                            ),
                            const SizedBox(width: 10),
                            Text(
                              pal.label,
                              style: TextStyle(
                                fontWeight: active ? FontWeight.w700 : FontWeight.w500,
                                color: active ? cs.onPrimaryContainer : cs.onSurface,
                              ),
                            ),
                          ],
                        ),
                      ),
                    );
                  }).toList(),
                ),
              ],
            ),
          ),
        ),
        const SizedBox(height: 16),

        // System & GPU Diagnostics Card
        Card(
          child: Padding(
            padding: const EdgeInsets.all(22),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Row(
                  children: [
                    Text(
                      '计算引擎与硬件诊断',
                      style: Theme.of(context).textTheme.titleMedium?.copyWith(fontWeight: FontWeight.w700),
                    ),
                    const Spacer(),
                    OutlinedButton.icon(
                      onPressed: setupBusy ? null : c.refreshSystemAndModels,
                      icon: const Icon(Icons.refresh_rounded, size: 16),
                      label: const Text('刷新诊断'),
                    ),
                  ],
                ),
                const SizedBox(height: 12),
                Text('默认计算设备（与工作台实时同步）', style: TextStyle(color: cs.onSurfaceVariant, fontSize: 12)),
                const SizedBox(height: 8),
                SegmentedButton<String>(
                  segments: [
                    const ButtonSegment(
                      value: 'auto',
                      icon: Icon(Icons.auto_mode_rounded, size: 16),
                      label: Text('自动优选'),
                    ),
                    ButtonSegment(
                      value: c.gpuDevice,
                      icon: const Icon(Icons.memory_rounded, size: 16),
                      label: Text(c.gpuDevice == 'rocm' ? 'GPU (ROCm)' : 'GPU (CUDA)'),
                      enabled: c.gpuAvailable,
                    ),
                    const ButtonSegment(
                      value: 'cpu',
                      icon: Icon(Icons.developer_board_rounded, size: 16),
                      label: Text('纯 CPU'),
                    ),
                  ],
                  selected: {c.jobConfig.device},
                  onSelectionChanged: (c.isRunning || setupBusy) ? null : (s) => c.setComputeDevice(s.first),
                ),
                const SizedBox(height: 6),
                Text(
                  c.effectiveDeviceSummary,
                  style: TextStyle(color: cs.primary, fontSize: 12, fontWeight: FontWeight.w500),
                ),
                const SizedBox(height: 14),
                _diagRow('当前计算策略', switch (c.jobConfig.device) {
                  'cuda' => '强制 GPU (CUDA)',
                  'rocm' => '强制 GPU (ROCm)',
                  'cpu' => '强制 CPU',
                  _ => c.rocmAvailable ? '自动（当前使用 GPU ROCm）' : c.cudaAvailable ? '自动（当前使用 GPU CUDA）' : '自动（当前使用 CPU）',
                }),
                _diagRow('GPU 设备', sys?.gpuName ?? eng.detectedGpuName),
                _diagRow('CUDA 状态', (sys?.cudaAvailable ?? false) ? '可用 (VRAM ${sys!.vramTotalGb} GB)' : '不可用'),
                _diagRow('ROCm 状态', c.rocmAvailable ? '可用 · ${sys!.gpuArch} · HIP ${sys.hipVersion}' : '不可用'),
                if (sys != null && sys.gpuError.isNotEmpty) Text(sys.gpuError, style: TextStyle(color: cs.error)),
                _diagRow('CPU 核心数', sys != null ? '${sys.cpuCores} 核 (${sys.cpuName})' : '-'),
                _diagRow('PyTorch 版本', sys?.torchVersion.isNotEmpty == true ? sys!.torchVersion : '未检测到'),
                _diagRow('Depth Anything 3', (sys?.da3Installed ?? false) ? '已就绪 (Apache-2.0)' : '未安装'),
                _diagRow('Open3D 后处理', (sys?.open3dInstalled ?? false) ? '已就绪' : '未安装'),
                _diagRow('模型缓存目录', sys?.modelsDir ?? '-'),
                _diagRow('Python 运行时', eng.resolvedPython ?? '-'),
              ],
            ),
          ),
        ),
        const SizedBox(height: 16),

        // 3D Point Cloud Hardware Renderer (Plan 2: D3D11 iGPU) + Windows GPU Preference (Plan 1 retained)
        Card(
          child: Padding(
            padding: const EdgeInsets.all(22),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Row(
                  children: [
                    Icon(Icons.view_in_ar_rounded, color: cs.primary, size: 22),
                    const SizedBox(width: 8),
                    Expanded(
                      child: Text(
                        '三维点云渲染后端与核显分流',
                        style: Theme.of(context).textTheme.titleMedium?.copyWith(fontWeight: FontWeight.w700),
                      ),
                    ),
                    Chip(
                      label: Text(
                        c.gpuAdapters.hasIgpu ? '已检测到核显' : '单显卡环境',
                        style: const TextStyle(fontSize: 11, fontWeight: FontWeight.w600),
                      ),
                      backgroundColor: c.gpuAdapters.hasIgpu ? cs.primaryContainer : cs.secondaryContainer,
                      visualDensity: VisualDensity.compact,
                    ),
                  ],
                ),
                const SizedBox(height: 6),
                Text(
                  '原生 Direct3D 11 硬件点云引擎优先在核显（如 AMD Radeon 780M / Intel 核显）上完成 3D 投影与硬件 Z-Buffer 渲染，将 NVIDIA 独显 100% 留给 KV-SLAM AI 推理；无核显台式机自动回退至可用独显，老旧显卡可切回软件兼容模式。',
                  style: TextStyle(color: cs.onSurfaceVariant, fontSize: 12, height: 1.45),
                ),
                const SizedBox(height: 14),
                Text('点云 3D 渲染器（立即生效）', style: TextStyle(color: cs.onSurfaceVariant, fontSize: 12)),
                const SizedBox(height: 8),
                SegmentedButton<String>(
                  segments: const [
                    ButtonSegment(
                      value: 'igpu',
                      icon: Icon(Icons.bolt_rounded, size: 16),
                      label: Text('D3D11 优先核显'),
                    ),
                    ButtonSegment(
                      value: 'dgpu',
                      icon: Icon(Icons.memory_rounded, size: 16),
                      label: Text('D3D11 独显'),
                    ),
                    ButtonSegment(
                      value: 'cpu',
                      icon: Icon(Icons.layers_rounded, size: 16),
                      label: Text('Canvas 兼容'),
                    ),
                  ],
                  selected: {c.renderBackendMode},
                  onSelectionChanged: (s) => c.setRenderBackendMode(s.first),
                ),
                const SizedBox(height: 14),
                Text(
                  'Windows 窗口 UI 合成 GPU 偏好（方案 1 保留 · 下次重启软件生效）',
                  style: TextStyle(color: cs.onSurfaceVariant, fontSize: 12),
                ),
                const SizedBox(height: 8),
                SegmentedButton<String>(
                  segments: const [
                    ButtonSegment(
                      value: 'igpu',
                      icon: Icon(Icons.eco_rounded, size: 16),
                      label: Text('核显节能'),
                    ),
                    ButtonSegment(
                      value: 'auto',
                      icon: Icon(Icons.auto_mode_rounded, size: 16),
                      label: Text('系统默认'),
                    ),
                    ButtonSegment(
                      value: 'dgpu',
                      icon: Icon(Icons.speed_rounded, size: 16),
                      label: Text('独显高性能'),
                    ),
                  ],
                  selected: {c.windowsGpuPreference},
                  onSelectionChanged: (s) => c.setWindowsGpuPreference(s.first),
                ),
                if (c.gpuAdapters.adapters.isNotEmpty) ...[
                  const SizedBox(height: 12),
                  for (final adp in c.gpuAdapters.adapters)
                    _diagRow(
                      adp.isIgpu ? '检测到核显 (iGPU)' : '检测到独显 (dGPU)',
                      '${adp.name}（独立显存 ${adp.dedicatedMb} MB / 共享 ${adp.sharedMb} MB）',
                    ),
                ],
              ],
            ),
          ),
        ),
        const SizedBox(height: 16),

        // PyTorch & KV-SLAM Runtime Install / Switch Card
        Card(
          child: Padding(
            padding: const EdgeInsets.all(22),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Row(
                  children: [
                    Icon(Icons.downloading_rounded, color: cs.primary, size: 22),
                    const SizedBox(width: 8),
                    Expanded(
                      child: Text(
                        'PyTorch 与 KV-SLAM 运行时安装',
                        style: Theme.of(context).textTheme.titleMedium?.copyWith(fontWeight: FontWeight.w700),
                      ),
                    ),
                    Chip(
                      label: Text(
                        (sys?.torchInstalled ?? false)
                            ? (sys?.gpuBackend == 'rocm' ? '已装 ROCm 版' : sys?.gpuBackend == 'cuda' ? '已装 CUDA 版' : '已装 CPU 版')
                            : '待安装',
                        style: const TextStyle(fontSize: 11, fontWeight: FontWeight.w600),
                      ),
                      backgroundColor: (sys?.torchInstalled ?? false) ? cs.primaryContainer : cs.tertiaryContainer,
                      visualDensity: VisualDensity.compact,
                    ),
                  ],
                ),
                const SizedBox(height: 6),
                Text(
                  'AMD ROCm 使用独立目录。切换前请先保存重建成果，切换运行时会重启本地引擎。',
                  style: TextStyle(color: cs.onSurfaceVariant, fontSize: 12, height: 1.45),
                ),
                const SizedBox(height: 16),

                Text('选择要安装的 PyTorch 版本', style: TextStyle(color: cs.onSurfaceVariant, fontSize: 12)),
                const SizedBox(height: 8),
                SegmentedButton<String>(
                  segments: const [
                    ButtonSegment(value: 'cuda', label: Text('NVIDIA CUDA')),
                    ButtonSegment(value: 'rocm', label: Text('AMD ROCm')),
                    ButtonSegment(value: 'cpu', label: Text('纯 CPU')),
                  ],
                  selected: {_installBackend},
                  onSelectionChanged: (setupBusy || c.isRunning || c.isBaking) ? null : (s) => setState(() {
                    _installBackend = s.first;
                    _venvCtrl.text = eng.targetFor(_installBackend);
                    _existingOnly = eng.hasTorchRuntime(_venvCtrl.text, _installBackend);
                  }),
                ),
                if (_installBackend == 'rocm')
                  const Text('Windows 11 · AMD 官方源 · 780M 自动选择 gfx1103。请使用兼容的 AMD 驱动和英文安装路径。'),
                SwitchListTile(
                  contentPadding: EdgeInsets.zero,
                  title: const Text('接入已有运行时，仅自检并切换', style: TextStyle(fontSize: 13)),
                  subtitle: const Text('可选择已安装依赖的自定义 PyTorch 环境，不修改其中的软件包。'),
                  value: _existingOnly,
                  onChanged: setupBusy ? null : (v) => setState(() => _existingOnly = v),
                ),
                const SizedBox(height: 12),

                Row(
                  children: [
                    Expanded(
                      child: TextField(
                        controller: _venvCtrl,
                        enabled: !setupBusy && !c.isRunning,
                        style: GeoReliefTheme.monoMetric.copyWith(fontSize: 12, fontWeight: FontWeight.w500),
                        decoration: const InputDecoration(
                          labelText: '运行时安装目录（Python 虚拟环境路径）',
                          isDense: true,
                        ),
                      ),
                    ),
                    const SizedBox(width: 8),
                    OutlinedButton.icon(
                      onPressed: (setupBusy || c.isRunning) ? null : _pickVenvFolder,
                      icon: const Icon(Icons.folder_open_rounded, size: 16),
                      label: const Text('选择目录'),
                    ),
                  ],
                ),
                const SizedBox(height: 8),

                SwitchListTile(
                  dense: true,
                  contentPadding: EdgeInsets.zero,
                  value: _useChinaMirror,
                  onChanged: (_existingOnly || setupBusy || c.isRunning) ? null : (v) => setState(() => _useChinaMirror = v),
                  title: const Text('启用国内加速镜像（ROCm 组件固定使用 AMD 官方源）', style: TextStyle(fontSize: 13)),
                  subtitle: const Text('国内网络环境下推荐开启，自动回退多镜像确保下载成功', style: TextStyle(fontSize: 11)),
                ),
                SwitchListTile(
                  dense: true,
                  contentPadding: EdgeInsets.zero,
                  value: _forceReinstallTorch,
                  onChanged: (_existingOnly || setupBusy || c.isRunning) ? null : (v) => setState(() => _forceReinstallTorch = v),
                  title: const Text('强制卸载并重装 PyTorch（修复损坏或同版本重装）', style: TextStyle(fontSize: 13)),
                  subtitle: const Text('切换 CUDA ↔ CPU 时脚本会自动卸载旧版，无需手动清理', style: TextStyle(fontSize: 11)),
                ),

                if (setupBusy) ...[
                  const SizedBox(height: 10),
                  LinearProgressIndicator(borderRadius: BorderRadius.circular(8)),
                ],
                if (setupBusy || eng.logs.isNotEmpty) ...[
                  const SizedBox(height: 8),
                  Text(
                    eng.statusMessage,
                    style: TextStyle(color: cs.primary, fontWeight: FontWeight.w600, fontSize: 12.5),
                  ),
                ],
                if (eng.logs.isNotEmpty) ...[
                  const SizedBox(height: 8),
                  Container(
                    height: 150,
                    width: double.infinity,
                    padding: const EdgeInsets.all(12),
                    decoration: BoxDecoration(
                      color: cs.surfaceContainerLowest,
                      borderRadius: BorderRadius.circular(16),
                      border: Border.all(color: cs.outlineVariant.withValues(alpha: 0.3)),
                    ),
                    child: SingleChildScrollView(
                      reverse: true,
                      child: SelectableText(
                        eng.logs.join('\n'),
                        style: const TextStyle(fontFamily: 'Consolas', fontSize: 11),
                      ),
                    ),
                  ),
                ],

                const SizedBox(height: 14),
                Row(
                  mainAxisAlignment: MainAxisAlignment.end,
                  children: [
                    OutlinedButton.icon(
                      onPressed: (setupBusy || c.isRunning) ? null : () => eng.initialize(),
                      icon: const Icon(Icons.search_rounded, size: 16),
                      label: const Text('重新检测环境'),
                    ),
                    const SizedBox(width: 10),
                    FilledButton.icon(
                      onPressed: (setupBusy || c.isRunning || c.isBaking)
                          ? null
                          : () => c.installOrSwitchPyTorch(
                                useCuda: _installBackend == 'cuda',
                                useRocm: _installBackend == 'rocm',
                                existingOnly: _existingOnly,
                                useChinaMirror: _useChinaMirror,
                                forceReinstallTorch: _forceReinstallTorch,
                                targetVenvDir: _venvCtrl.text,
                              ),
                      icon: const Icon(Icons.download_for_offline_rounded, size: 18),
                      label: Text(setupBusy ? '正在配置，请稍候...' : _existingOnly ? '验证并切换运行时' : '一键安装 / 切换 PyTorch'),
                    ),
                  ],
                ),
              ],
            ),
          ),
        ),
        const SizedBox(height: 16),

        // GPL v3 Open-Source License & Paper Attribution
        Card(
          child: Padding(
            padding: const EdgeInsets.all(22),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Row(
                  children: [
                    Icon(Icons.gavel_rounded, color: cs.primary, size: 20),
                    const SizedBox(width: 8),
                    Text(
                      'GeoRelief Desktop v1.7.9 · 开源协议与学术致谢 (GNU GPL v3.0)',
                      style: Theme.of(context).textTheme.titleMedium?.copyWith(fontWeight: FontWeight.w700),
                    ),
                  ],
                ),
                const SizedBox(height: 10),
                Text(
                  '• 本软件（GeoRelief Android + GeoRelief Desktop Flutter 客户端 + KV-SLAM 融合引擎）遵循 GNU General Public License v3.0 (GPL-3.0) 开源发布。\n'
                  '• 核心算法参考论文：Zhang, Cheng, Taher, Davison (Imperial College London), "KV-SLAM: Real-Time SLAM via Flexible KV Caching" (arXiv:2612.00050, 2026)。\n'
                  '• 默认几何模型权重采用 ByteDance Seed 开源的 Depth Anything 3 (DA3-Small / DA3-Base, Apache-2.0)，与 GPL v3 完全兼容。\n'
                  '• 360° 全景重建模型采用 YijingGuo/PanoVGGT (MIT / Apache-2.0)，与 GPL v3 完全兼容，支持等距柱状 2∶1 全景视频与图像序列。\n'
                  '• 免训练推理期循环精修参考 Visionary-Laboratory/LoopVGGT (arXiv:2611.38227, MIT)，无需额外权重即可在全系几何骨干上开启阻尼欧拉层窗重放。\n'
                  '• 可选高精度模型 π³X (yyfz233/Pi3X) 权重遵循 CC BY-NC 4.0 非商用协议，不随本安装包分发，仅在用户确认协议后自行下载使用。',
                  style: TextStyle(color: cs.onSurfaceVariant, fontSize: 12.5, height: 1.55),
                ),
              ],
            ),
          ),
        ),
      ],
    );
  }

  Widget _diagRow(String k, String v) => Padding(
        padding: const EdgeInsets.symmetric(vertical: 5),
        child: Row(
          children: [
            SizedBox(width: 150, child: Text(k, style: const TextStyle(fontSize: 12.5))),
            Expanded(
              child: SelectableText(
                v,
                style: GeoReliefTheme.monoMetric.copyWith(fontSize: 12, fontWeight: FontWeight.w500),
              ),
            ),
          ],
        ),
      );
}
