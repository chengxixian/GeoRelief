// SPDX-License-Identifier: GPL-3.0-or-later
import 'package:flutter/material.dart';
import '../services/engine_manager.dart';
import '../theme/georelief_theme.dart';

/// M3E First-Run Guided Runtime Bootstrap Screen (for the Lightweight Online Installer).
class SetupWizardScreen extends StatefulWidget {
  final EngineManager engine;

  const SetupWizardScreen({super.key, required this.engine});

  @override
  State<SetupWizardScreen> createState() => _SetupWizardScreenState();
}

class _SetupWizardScreenState extends State<SetupWizardScreen> {
  late String _backend;
  bool _useChinaMirror = true;

  @override
  void initState() {
    super.initState();
    _backend = widget.engine.nvidiaDetected ? 'cuda' : 'cpu';
  }

  @override
  Widget build(BuildContext context) {
    final cs = Theme.of(context).colorScheme;
    final eng = widget.engine;
    final busy = eng.status == EngineLifecycle.settingUp || eng.status == EngineLifecycle.starting;

    return Center(
      child: ConstrainedBox(
        constraints: const BoxConstraints(maxWidth: 740),
        child: Padding(
          padding: const EdgeInsets.all(28),
          child: Card(
            color: cs.surfaceContainerLow,
            shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(32)),
            child: Padding(
              padding: const EdgeInsets.all(28),
              child: Column(
                mainAxisSize: MainAxisSize.min,
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Row(
                    children: [
                      Container(
                        width: 52,
                        height: 52,
                        decoration: BoxDecoration(
                          color: cs.primaryContainer,
                          borderRadius: BorderRadius.circular(18),
                        ),
                        child: Icon(Icons.auto_awesome_rounded, color: cs.onPrimaryContainer, size: 28),
                      ),
                      const SizedBox(width: 16),
                      Expanded(
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: [
                            Text(
                              'GeoRelief Desktop · 一键初始化 KV-SLAM 引擎',
                              style: Theme.of(context).textTheme.headlineSmall?.copyWith(fontWeight: FontWeight.w700),
                            ),
                            const SizedBox(height: 4),
                            Text(
                              '轻量在线引导版首次启动需要配置本地 Python AI 运行时（支持 AMD ROCm、NVIDIA CUDA 和 CPU），全部内容自动部署在本地目录。',
                              style: TextStyle(color: cs.onSurfaceVariant, fontSize: 13),
                            ),
                          ],
                        ),
                      ),
                    ],
                  ),
                  const SizedBox(height: 20),

                  // Hardware detection banner
                  Container(
                    padding: const EdgeInsets.all(16),
                    decoration: BoxDecoration(
                      color: cs.surfaceContainer,
                      borderRadius: BorderRadius.circular(20),
                    ),
                    child: Row(
                      children: [
                        Icon(
                          eng.nvidiaDetected ? Icons.memory_rounded : Icons.computer_rounded,
                          color: eng.nvidiaDetected ? cs.primary : cs.tertiary,
                        ),
                        const SizedBox(width: 12),
                        Expanded(
                          child: Column(
                            crossAxisAlignment: CrossAxisAlignment.start,
                            children: [
                              Text('本机硬件检测', style: TextStyle(color: cs.onSurfaceVariant, fontSize: 11)),
                              Text(
                                eng.detectedGpuName,
                                style: GeoReliefTheme.monoMetric.copyWith(fontSize: 13),
                              ),
                            ],
                          ),
                        ),
                        Chip(
                          label: Text(eng.nvidiaDetected ? '推荐 CUDA 加速' : '可选 AMD ROCm 或 CPU'),
                          backgroundColor: cs.primaryContainer,
                          labelStyle: TextStyle(color: cs.onPrimaryContainer, fontWeight: FontWeight.w600, fontSize: 11),
                        ),
                      ],
                    ),
                  ),
                  const SizedBox(height: 16),

                  SegmentedButton<String>(
                    segments: const [
                      ButtonSegment(value: 'cuda', label: Text('NVIDIA CUDA')),
                      ButtonSegment(value: 'rocm', label: Text('AMD ROCm')),
                      ButtonSegment(value: 'cpu', label: Text('纯 CPU')),
                    ],
                    selected: {_backend},
                    onSelectionChanged: busy ? null : (v) => setState(() => _backend = v.first),
                  ),
                  if (_backend == 'rocm')
                    const Text('Windows 11 · 使用 AMD 官方源安装独立运行时，780M 自动选择 gfx1103。'),
                  SwitchListTile(
                    value: _useChinaMirror,
                    onChanged: busy ? null : (v) => setState(() => _useChinaMirror = v),
                    title: const Text('启用国内加速镜像（交大 / 南大 PyTorch + 清华 PyPI + hf-mirror，失败自动切换）'),
                    subtitle: const Text('大幅提升首次下载依赖与 Apache-2.0 模型权重的成功率与速度'),
                    shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(18)),
                  ),
                  const SizedBox(height: 14),

                  if (busy) ...[
                    LinearProgressIndicator(borderRadius: BorderRadius.circular(8)),
                    const SizedBox(height: 10),
                  ],

                  Text(eng.statusMessage, style: TextStyle(color: cs.primary, fontWeight: FontWeight.w600, fontSize: 13)),
                  const SizedBox(height: 10),

                  if (eng.logs.isNotEmpty)
                    Container(
                      height: 160,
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

                  const SizedBox(height: 18),
                  Row(
                    mainAxisAlignment: MainAxisAlignment.end,
                    children: [
                      OutlinedButton.icon(
                        onPressed: busy ? null : () => eng.initialize(),
                        icon: const Icon(Icons.refresh_rounded, size: 18),
                        label: const Text('重新检测'),
                      ),
                      const SizedBox(width: 12),
                      FilledButton.icon(
                        onPressed: busy
                            ? null
                            : () => eng.runGuidedRuntimeSetup(
                                  useCuda: _backend == 'cuda',
                                  useRocm: _backend == 'rocm',
                                  useChinaMirror: _useChinaMirror,
                                ),
                        icon: const Icon(Icons.download_for_offline_rounded, size: 18),
                        label: Text(busy ? '配置中，请稍候...' : '一键配置并启动引擎'),
                      ),
                    ],
                  ),
                ],
              ),
            ),
          ),
        ),
      ),
    );
  }
}
