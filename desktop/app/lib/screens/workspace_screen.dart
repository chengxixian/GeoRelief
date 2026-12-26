// SPDX-License-Identifier: GPL-3.0-or-later
import 'dart:typed_data';
import 'package:flutter/material.dart';
import '../services/windows_native_bridge.dart';
import '../state/app_controller.dart';
import '../theme/georelief_theme.dart';
import '../widgets/point_cloud_viewport.dart';

class WorkspaceScreen extends StatefulWidget {
  final AppController controller;
  final VoidCallback onOpen3DTab;
  final VoidCallback onOpenExportTab;

  const WorkspaceScreen({
    super.key,
    required this.controller,
    required this.onOpen3DTab,
    required this.onOpenExportTab,
  });

  @override
  State<WorkspaceScreen> createState() => _WorkspaceScreenState();
}

class _WorkspaceScreenState extends State<WorkspaceScreen> {
  final TextEditingController _pathCtrl = TextEditingController();
  bool _showSplitVideo = true;
  int? _selectedRewindKfIdx; // 0-based index into controller.checkpoints
  int _rewindSkipFrames = 0;

  @override
  void dispose() {
    _pathCtrl.dispose();
    super.dispose();
  }

  Future<void> _pickFile() async {
    final path = await WindowsNativeBridge.pickSurveyOrVideoFile(
      title: '选择 GeoRelief 测区 ZIP 或手持扫描视频',
    );
    if (path != null) {
      _pathCtrl.text = path;
      await widget.controller.inspectPath(path);
    }
  }

  Future<void> _pickFolder() async {
    final dir = await WindowsNativeBridge.pickDirectory(
      title: '选择图像序列文件夹或已解压的 GeoRelief SLAM 目录',
    );
    if (dir != null) {
      _pathCtrl.text = dir;
      await widget.controller.inspectPath(dir);
    }
  }

  @override
  Widget build(BuildContext context) {
    final c = widget.controller;
    final cs = Theme.of(context).colorScheme;
    final cfg = c.jobConfig;
    final info = c.inspectedInput;

    return LayoutBuilder(
      builder: (context, constraints) {
        final leftColWidth = (constraints.maxWidth * 0.32).clamp(360.0, 430.0);
        return Row(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            // Left scrollable control & configuration column
            SizedBox(
              width: leftColWidth,
              child: ListView(
            padding: const EdgeInsets.only(right: 16, bottom: 20),
            children: [
              // Hero Import Card
              Card(
                color: cs.primaryContainer.withValues(alpha: 0.42),
                shape: RoundedRectangleBorder(
                  borderRadius: BorderRadius.circular(28),
                  side: BorderSide(color: cs.primary.withValues(alpha: 0.25)),
                ),
                child: Padding(
                  padding: const EdgeInsets.all(20),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Row(
                        children: [
                          Icon(Icons.folder_zip_rounded, color: cs.primary, size: 22),
                          const SizedBox(width: 8),
                          Text(
                            '导入手机端测绘数据包',
                            style: Theme.of(context).textTheme.titleMedium?.copyWith(fontWeight: FontWeight.w700),
                          ),
                        ],
                      ),
                      const SizedBox(height: 6),
                      Text(
                        '支持 GeoRelief 导出的测区 ZIP（含 SLAM 视频、GNSS/气压遥测、镜头内参）或任意手持 MP4/MOV 视频与图片序列。',
                        style: TextStyle(color: cs.onSurfaceVariant, fontSize: 12, height: 1.4),
                      ),
                      const SizedBox(height: 14),
                      Row(
                        children: [
                          Expanded(
                            child: FilledButton.icon(
                              onPressed: c.isRunning ? null : _pickFile,
                              icon: const Icon(Icons.upload_file_rounded, size: 18),
                              label: const Text('选择 ZIP / 视频'),
                            ),
                          ),
                          const SizedBox(width: 8),
                          OutlinedButton.icon(
                            onPressed: c.isRunning ? null : _pickFolder,
                            icon: const Icon(Icons.folder_open_rounded, size: 18),
                            label: const Text('文件夹'),
                          ),
                        ],
                      ),
                      const SizedBox(height: 10),
                      Row(
                        children: [
                          Expanded(
                            child: TextField(
                              controller: _pathCtrl,
                              enabled: !c.isRunning,
                              style: const TextStyle(fontSize: 12),
                              decoration: const InputDecoration(
                                hintText: '或直接粘贴本地路径后点击解析...',
                                isDense: true,
                              ),
                              onSubmitted: (v) {
                                if (v.trim().isNotEmpty) c.inspectPath(v.trim());
                              },
                            ),
                          ),
                          const SizedBox(width: 6),
                          IconButton.filledTonal(
                            onPressed: c.isRunning
                                ? null
                                : () {
                                    if (_pathCtrl.text.trim().isNotEmpty) {
                                      c.inspectPath(_pathCtrl.text.trim());
                                    }
                                  },
                            icon: const Icon(Icons.search_rounded, size: 18),
                            tooltip: '解析路径',
                          ),
                        ],
                      ),
                    ],
                  ),
                ),
              ),
              const SizedBox(height: 14),

              // Parsed Input Metadata Card
              if (info != null) ...[
                Card(
                  child: Padding(
                    padding: const EdgeInsets.all(18),
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Row(
                          children: [
                            Expanded(
                              child: Text(
                                info.sessionName,
                                style: const TextStyle(fontWeight: FontWeight.w700, fontSize: 15),
                                overflow: TextOverflow.ellipsis,
                              ),
                            ),
                            Chip(
                              label: Text(
                                info.hasGnssAnchor ? 'GNSS 地理锚定' : '纯视觉模式',
                                style: const TextStyle(fontSize: 11, fontWeight: FontWeight.w600),
                              ),
                              backgroundColor: info.hasGnssAnchor ? cs.primaryContainer : cs.secondaryContainer,
                              visualDensity: VisualDensity.compact,
                            ),
                          ],
                        ),
                        const SizedBox(height: 8),
                        Wrap(
                          spacing: 8,
                          runSpacing: 6,
                          children: [
                            if (info.videoWidth > 0)
                              _pill(cs, '${info.videoWidth}×${info.videoHeight} @ ${info.videoFps.toStringAsFixed(0)}fps'),
                            if (info.videoFrameCount > 0) _pill(cs, '${info.videoFrameCount} 原始帧'),
                            if (info.telemetryCount > 0) _pill(cs, '${info.telemetryCount} 条同步遥测'),
                            if (info.pointCount > 0) _pill(cs, '${info.pointCount} 测绘点'),
                            if (info.photoCount > 0) _pill(cs, '${info.photoCount} 定向图'),
                          ],
                        ),
                        if (info.slamCaptures.length > 1) ...[
                          const SizedBox(height: 12),
                          DropdownButtonFormField<String>(
                            initialValue: c.selectedSlamCapture,
                            decoration: const InputDecoration(labelText: '选择测区内的 SLAM 扫描片段', isDense: true),
                            items: info.slamCaptures
                                .map((sc) => DropdownMenuItem(
                                      value: sc.dirName,
                                      child: Text(
                                        '${sc.captureCode} (${sc.width}×${sc.height} · ${(sc.durationMs / 1000).toStringAsFixed(1)}s)',
                                        style: const TextStyle(fontSize: 12),
                                      ),
                                    ))
                                .toList(),
                            onChanged: c.isRunning
                                ? null
                                : (v) {
                                    if (v != null) c.inspectPath(info.sourcePath, slamCaptureName: v);
                                  },
                          ),
                        ],
                        const SizedBox(height: 12),
                        Container(
                          padding: const EdgeInsets.all(10),
                          decoration: BoxDecoration(
                            color: cs.surfaceContainerLow,
                            borderRadius: BorderRadius.circular(14),
                            border: Border.all(color: cs.outlineVariant.withValues(alpha: 0.35)),
                          ),
                          child: Row(
                            crossAxisAlignment: CrossAxisAlignment.center,
                            children: [
                              if (info.previewJpeg != null) ...[
                                ClipRRect(
                                  borderRadius: BorderRadius.circular(10),
                                  child: Container(
                                    width: 88,
                                    height: 64,
                                    color: Colors.black,
                                    alignment: Alignment.center,
                                    child: RotatedBox(
                                      quarterTurns: (cfg.videoRotationDeg ~/ 90) % 4,
                                      child: Image.memory(
                                        info.previewJpeg!,
                                        fit: BoxFit.contain,
                                        gaplessPlayback: true,
                                      ),
                                    ),
                                  ),
                                ),
                                const SizedBox(width: 10),
                              ],
                              Expanded(
                                child: Column(
                                  crossAxisAlignment: CrossAxisAlignment.start,
                                  children: [
                                    Builder(builder: (_) {
                                      final swap = cfg.videoRotationDeg == 90 || cfg.videoRotationDeg == 270;
                                      final ew = swap ? info.videoHeight : info.videoWidth;
                                      final eh = swap ? info.videoWidth : info.videoHeight;
                                      final orientLabel = (ew > 0 && eh > 0)
                                          ? (ew >= eh ? '横屏 $ew×$eh' : '竖屏 $ew×$eh')
                                          : '手动旋转';
                                      final imuTag = (info.imuRotationOverrideDeg != null && cfg.videoRotationDeg == 0)
                                          ? ' · IMU纠偏'
                                          : '';
                                      return Text(
                                        '视频方向（$orientLabel$imuTag）',
                                        style: TextStyle(
                                          fontSize: 11.5,
                                          fontWeight: FontWeight.w700,
                                          color: cs.onSurface,
                                        ),
                                        overflow: TextOverflow.ellipsis,
                                      );
                                    }),
                                    const SizedBox(height: 6),
                                    Wrap(
                                      spacing: 5,
                                      runSpacing: 5,
                                      children: [
                                        for (final opt in const [
                                          (0, '自动'),
                                          (90, '顺转90°'),
                                          (180, '倒置180°'),
                                          (270, '逆转90°'),
                                        ])
                                          ChoiceChip(
                                            label: Text(opt.$2, style: const TextStyle(fontSize: 11)),
                                            selected: cfg.videoRotationDeg == opt.$1,
                                            visualDensity: VisualDensity.compact,
                                            materialTapTargetSize: MaterialTapTargetSize.shrinkWrap,
                                            padding: const EdgeInsets.symmetric(horizontal: 4),
                                            onSelected: c.isRunning
                                                ? null
                                                : (_) {
                                                    cfg.videoRotationDeg = opt.$1;
                                                    c.notifyConfigChanged();
                                                  },
                                          ),
                                      ],
                                    ),
                                  ],
                                ),
                              ),
                            ],
                          ),
                        ),
                      ],
                    ),
                  ),
                ),
                const SizedBox(height: 14),
              ],

              // KV-SLAM Parameters Card
              Card(
                child: Padding(
                  padding: const EdgeInsets.all(18),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text(
                        'KV-SLAM 重建配置',
                        style: Theme.of(context).textTheme.titleMedium?.copyWith(fontWeight: FontWeight.w700),
                      ),
                      const SizedBox(height: 12),
                      Text('计算设备（可自由切换 GPU / CPU）', style: TextStyle(color: cs.onSurfaceVariant, fontSize: 11)),
                      const SizedBox(height: 6),
                      SegmentedButton<String>(
                        segments: [
                          const ButtonSegment(
                            value: 'auto',
                            icon: Icon(Icons.auto_mode_rounded, size: 16),
                            label: Text('自动'),
                          ),
                          ButtonSegment(
                            value: 'cuda',
                            icon: const Icon(Icons.memory_rounded, size: 16),
                            label: const Text('GPU'),
                            enabled: c.cudaAvailable,
                          ),
                          const ButtonSegment(
                            value: 'cpu',
                            icon: Icon(Icons.developer_board_rounded, size: 16),
                            label: Text('CPU'),
                          ),
                        ],
                        selected: {cfg.device},
                        onSelectionChanged: c.isRunning ? null : (s) => c.setComputeDevice(s.first),
                      ),
                      const SizedBox(height: 5),
                      Text(
                        c.effectiveDeviceSummary,
                        style: TextStyle(color: cs.primary, fontSize: 11, fontWeight: FontWeight.w500),
                      ),
                      const SizedBox(height: 14),
                      Text('几何基础模型（默认 Apache-2.0 兼容 GPL v3）', style: TextStyle(color: cs.onSurfaceVariant, fontSize: 11)),
                      const SizedBox(height: 6),
                      Wrap(
                        spacing: 6,
                        runSpacing: 6,
                        children: [
                          for (final entry in const [
                            ('da3-small', 'DA3-Small'),
                            ('da3-base', 'DA3-Base'),
                            ('vggt-omega', 'VGGT-Ω (NC)'),
                            ('vggt-1b', 'VGGT-1B (NC)'),
                            ('pi3x', 'π³X (NC)'),
                          ])
                            ChoiceChip(
                              label: Text(entry.$2, style: const TextStyle(fontSize: 12)),
                              selected: cfg.backbone == entry.$1,
                              onSelected: c.isRunning
                                  ? null
                                  : (_) {
                                      final chosen = entry.$1;
                                      if ((chosen == 'pi3x' || chosen == 'vggt-1b' || chosen == 'vggt-omega') && !cfg.allowNoncommercial) {
                                        _confirmThirdPartyModelLicense(context, c, chosen);
                                      } else {
                                        cfg.backbone = chosen;
                                        c.notifyConfigChanged();
                                      }
                                    },
                            ),
                        ],
                      ),
                      const SizedBox(height: 14),
                      Text('输入像素预算（论文 10.1 节精度-速度档位）', style: TextStyle(color: cs.onSurfaceVariant, fontSize: 11)),
                      const SizedBox(height: 6),
                      SegmentedButton<int>(
                        segments: const [
                          ButtonSegment(value: 224, label: Text('224² 极速')),
                          ButtonSegment(value: 308, label: Text('308² 推荐')),
                          ButtonSegment(value: 512, label: Text('512² 高精')),
                        ],
                        selected: {cfg.pixelBudget},
                        onSelectionChanged: c.isRunning
                            ? null
                            : (s) {
                                cfg.pixelBudget = s.first;
                                c.notifyConfigChanged();
                              },
                      ),
                      const SizedBox(height: 5),
                      Text(
                        switch (cfg.pixelBudget) {
                          224 => '极速模式：最高帧率（RTX 4070 实测约 15–20 FPS），适合长视频快速预览',
                          512 => '高精模式：全局注意力计算量约为 308² 的 7.5×（实测约 6–8 FPS），细节最密',
                          _ => '论文默认推荐档位（RTX 4070 实测约 12–16 FPS），兼顾速度与重建精度',
                        },
                        style: TextStyle(color: cs.onSurfaceVariant, fontSize: 10.5),
                      ),
                      const SizedBox(height: 12),
                      Row(
                        children: [
                          Text('视频抽帧率', style: TextStyle(color: cs.onSurfaceVariant, fontSize: 12)),
                          Expanded(
                            child: Slider(
                              value: cfg.targetFps,
                              min: 2,
                              max: 30,
                              divisions: 14,
                              label: '${cfg.targetFps.toStringAsFixed(0)} FPS',
                              onChanged: c.isRunning
                                  ? null
                                  : (v) {
                                      cfg.targetFps = v.roundToDouble();
                                      c.notifyConfigChanged();
                                    },
                            ),
                          ),
                          Text('${cfg.targetFps.toStringAsFixed(0)} fps',
                              style: GeoReliefTheme.monoMetric.copyWith(fontSize: 12)),
                        ],
                      ),
                      SwitchListTile(
                        dense: true,
                        contentPadding: EdgeInsets.zero,
                        title: const Text('地图复用 (Map Reuse)', style: TextStyle(fontSize: 13)),
                        subtitle: const Text('重访区域重建 KV Cache 而不增加冗余关键帧', style: TextStyle(fontSize: 11)),
                        value: cfg.enableMapReuse,
                        onChanged: c.isRunning
                            ? null
                            : (v) {
                                cfg.enableMapReuse = v;
                                c.notifyConfigChanged();
                              },
                      ),
                      SwitchListTile(
                        dense: true,
                        contentPadding: EdgeInsets.zero,
                        title: const Text('闭环检测与 Sim(3) 全局优化', style: TextStyle(fontSize: 13)),
                        subtitle: const Text('DINOv2-GeM / SALAD 检索 + 双向几何校验', style: TextStyle(fontSize: 11)),
                        value: cfg.enableLoopClosure,
                        onChanged: c.isRunning
                            ? null
                            : (v) {
                                cfg.enableLoopClosure = v;
                                c.notifyConfigChanged();
                              },
                      ),
                      SwitchListTile(
                        dense: true,
                        contentPadding: EdgeInsets.zero,
                        title: const Text('GeoRelief GNSS + 气压地理配准', style: TextStyle(fontSize: 13)),
                        subtitle: const Text('RANSAC-Umeyama 恢复真实米制 ENU 与海拔正高', style: TextStyle(fontSize: 11)),
                        value: cfg.enableGeoref,
                        onChanged: c.isRunning
                            ? null
                            : (v) {
                                cfg.enableGeoref = v;
                                c.notifyConfigChanged();
                              },
                      ),
                    ],
                  ),
                ),
              ),
              const SizedBox(height: 16),

              // Primary CTA
              SizedBox(
                height: 54,
                child: c.isRunning
                    ? Row(
                        children: [
                          Expanded(
                            child: SizedBox(
                              height: 54,
                              child: c.isPaused
                                  ? FilledButton.icon(
                                      onPressed: c.resumeReconstruction,
                                      icon: const Icon(Icons.play_arrow_rounded),
                                      label: const Text('继续重建'),
                                    )
                                  : FilledButton.tonalIcon(
                                      onPressed: c.pauseReconstruction,
                                      icon: const Icon(Icons.pause_rounded),
                                      label: const Text('暂停 / 回溯'),
                                    ),
                            ),
                          ),
                          const SizedBox(width: 8),
                          SizedBox(
                            height: 54,
                            child: FilledButton.icon(
                              style: FilledButton.styleFrom(backgroundColor: cs.error, foregroundColor: cs.onError),
                              onPressed: c.stopReconstruction,
                              icon: const Icon(Icons.stop_circle_rounded),
                              label: const Text('停止'),
                            ),
                          ),
                        ],
                      )
                    : FilledButton.icon(
                        onPressed: (info == null || !c.engineReady) ? null : c.startReconstruction,
                        icon: Icon(
                          c.engineReady ? Icons.play_arrow_rounded : Icons.hourglass_top_rounded,
                          size: 22,
                        ),
                        label: Text(c.engineReady ? '一键启动 KV-SLAM 三维重建' : '本地引擎启动中，请稍候...'),
                      ),
              ),
            ],
          ),
        ),

        // Right live telemetry & 3D preview stage
        Expanded(
          child: Column(
            children: [
              // Live Telemetry Metrics Row
              Row(
                children: [
                  Expanded(child: _kpiCard(cs, '处理帧率', '${c.progress.fps.toStringAsFixed(1)} FPS', Icons.speed_rounded)),
                  const SizedBox(width: 10),
                  Expanded(child: _kpiCard(cs, '关键帧 / 缓存', '${c.progress.keyframeCount} / ${c.progress.activeCacheSize}', Icons.layers_rounded)),
                  const SizedBox(width: 10),
                  Expanded(child: _kpiCard(cs, '地图复用 / 闭环', '${c.progress.mapReuseCount} / ${c.progress.loopClosureCount}', Icons.loop_rounded)),
                  const SizedBox(width: 10),
                  Expanded(
                    child: _kpiCard(
                      cs,
                      (c.progress.computeDevice == 'CPU' || (!c.isRunning && c.effectiveUsesCpu))
                          ? '计算设备'
                          : '显存占用',
                      (c.progress.computeDevice == 'CPU' || (!c.isRunning && c.effectiveUsesCpu))
                          ? 'CPU 模式'
                          : '${c.progress.vramMb.toStringAsFixed(0)} MB',
                      (c.progress.computeDevice == 'CPU' || (!c.isRunning && c.effectiveUsesCpu))
                          ? Icons.developer_board_rounded
                          : Icons.memory_rounded,
                    ),
                  ),
                ],
              ),
              const SizedBox(height: 12),

              // Progress Strip
              Card(
                color: cs.surfaceContainerLow,
                child: Padding(
                  padding: const EdgeInsets.symmetric(horizontal: 18, vertical: 12),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Builder(builder: (_) {
                        final st = c.progress.trackingStatus;
                        final isSensorDriven = st == 'SENSOR_LOCK' || st == 'SENSOR_BRIDGE';
                        final badgeBg = isSensorDriven
                            ? cs.tertiaryContainer
                            : (c.isRunning ? cs.primaryContainer : cs.secondaryContainer);
                        final badgeFg = isSensorDriven
                            ? cs.onTertiaryContainer
                            : (c.isRunning ? cs.onPrimaryContainer : cs.onSecondaryContainer);
                        final badgeLabel = switch (st) {
                          'SENSOR_LOCK' => '传感器锁定',
                          'SENSOR_BRIDGE' => '传感器桥接',
                          _ => st,
                        };
                        final rightStageW = constraints.maxWidth - leftColWidth;
                        final actions = <Widget>[
                          if (c.isRunning)
                            FilledButton.tonalIcon(
                              style: FilledButton.styleFrom(visualDensity: VisualDensity.compact),
                              onPressed: c.isPaused ? c.resumeReconstruction : c.pauseReconstruction,
                              icon: Icon(c.isPaused ? Icons.play_arrow_rounded : Icons.pause_rounded, size: 16),
                              label: Text(c.isPaused ? '继续重建' : '暂停纠错', style: const TextStyle(fontSize: 12)),
                            ),
                          if (c.liveVideoFrame != null)
                            TextButton.icon(
                              style: TextButton.styleFrom(visualDensity: VisualDensity.compact),
                              onPressed: () => setState(() => _showSplitVideo = !_showSplitVideo),
                              icon: Icon(
                                _showSplitVideo ? Icons.vertical_split_rounded : Icons.videocam_rounded,
                                size: 16,
                              ),
                              label: Text(_showSplitVideo ? '隐藏原视频' : '同屏对照', style: const TextStyle(fontSize: 12)),
                            ),
                          if (c.lastSummary != null) ...[
                            TextButton.icon(
                              style: TextButton.styleFrom(visualDensity: VisualDensity.compact),
                              onPressed: widget.onOpen3DTab,
                              icon: const Icon(Icons.open_in_full_rounded, size: 16),
                              label: const Text('全屏 3D', style: TextStyle(fontSize: 12)),
                            ),
                            FilledButton.tonalIcon(
                              style: FilledButton.styleFrom(visualDensity: VisualDensity.compact),
                              onPressed: widget.onOpenExportTab,
                              icon: const Icon(Icons.download_rounded, size: 16),
                              label: const Text('导出成果', style: TextStyle(fontSize: 12)),
                            ),
                          ],
                        ];
                        final statusRow = Row(
                          children: [
                            Container(
                              padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 3),
                              decoration: BoxDecoration(
                                color: badgeBg,
                                borderRadius: BorderRadius.circular(12),
                              ),
                              child: Text(
                                badgeLabel,
                                style: GeoReliefTheme.monoMetric.copyWith(fontSize: 11, color: badgeFg),
                              ),
                            ),
                            const SizedBox(width: 10),
                            Expanded(
                              child: Text(
                                c.progress.message.isEmpty ? '就绪：请选择手机端 GeoRelief ZIP 或手持视频' : c.progress.message,
                                style: const TextStyle(fontSize: 12.5, fontWeight: FontWeight.w500),
                                maxLines: 1,
                                overflow: TextOverflow.ellipsis,
                              ),
                            ),
                            if (rightStageW >= 820 && actions.isNotEmpty) ...[
                              const SizedBox(width: 8),
                              for (int i = 0; i < actions.length; i++) ...[
                                if (i > 0) const SizedBox(width: 6),
                                actions[i],
                              ],
                            ],
                          ],
                        );
                        if (rightStageW < 820 && actions.isNotEmpty) {
                          return Column(
                            crossAxisAlignment: CrossAxisAlignment.start,
                            children: [
                              statusRow,
                              const SizedBox(height: 6),
                              Wrap(spacing: 6, runSpacing: 6, children: actions),
                            ],
                          );
                        }
                        return statusRow;
                      }),
                      const SizedBox(height: 8),
                      LinearProgressIndicator(
                        value: c.isRunning
                            ? (c.progress.totalFrames > 0 ? c.progress.fraction : null)
                            : (c.lastSummary != null ? 1.0 : 0.0),
                        borderRadius: BorderRadius.circular(8),
                        minHeight: 6,
                      ),
                      // Manual Time-Travel Rewind Panel (visible immediately whenever Paused!)
                      if (c.isRunning && c.isPaused && c.checkpoints.isNotEmpty) ...[
                        const SizedBox(height: 10),
                        _buildRewindControlStrip(cs, c),
                      ],
                    ],
                  ),
                ),
              ),
              const SizedBox(height: 12),

              // Live Split View (KV-SLAM Paper Style: Left = synced original video frame, Right = live 3D reconstruction)
              Expanded(
                child: (c.liveVideoFrame != null && _showSplitVideo)
                    ? Row(
                        crossAxisAlignment: CrossAxisAlignment.stretch,
                        children: [
                          Expanded(
                            flex: 4,
                            child: _LiveVideoSyncPanel(
                              frameBytes: c.liveVideoFrame!,
                              frameIdx: c.progress.frameIdx,
                              totalFrames: c.progress.totalFrames,
                              trackingStatus: c.progress.trackingStatus,
                              isRunning: c.isRunning,
                              sessionName: info?.sessionName ?? '输入视频',
                            ),
                          ),
                          const SizedBox(width: 12),
                          Expanded(
                            flex: 6,
                            child: PointCloudViewport(
                              cloud: c.pointCloud,
                              isRunning: c.isRunning,
                              renderBackendMode: c.renderBackendMode,
                            ),
                          ),
                        ],
                      )
                    : PointCloudViewport(
                        cloud: c.pointCloud,
                        isRunning: c.isRunning,
                        renderBackendMode: c.renderBackendMode,
                      ),
              ),
            ],
          ),
        ),
      ],
        );
      },
    );
  }

  Future<void> _confirmThirdPartyModelLicense(BuildContext context, AppController c, String modelId) async {
    final isVggtOmega = modelId == 'vggt-omega';
    final isVggt = modelId == 'vggt-1b';
    final accepted = await showDialog<bool>(
      context: context,
      builder: (ctx) => AlertDialog(
        title: Text(
          isVggtOmega
              ? '第三方非商用模型协议确认 (FAIR Noncommercial v1)'
              : isVggt
                  ? '第三方模型协议确认 (Meta VGGT License)'
                  : '第三方非商用模型协议确认 (CC BY-NC 4.0)',
        ),
        content: Text(
          isVggtOmega
              ? 'GeoRelief Desktop 本体代码遵循 GNU GPL v3.0 开源协议，默认内置的 Depth Anything 3 (Small/Base) 权重为 Apache-2.0（允许商用）。\n\n'
                '你选择的 VGGT-Ω (wincentIsMe/VGGT-Omega，原模型 facebook/VGGT-Omega) 遵循 Meta FAIR Noncommercial Research License v1（仅限非商业研究，不随本软件分发），需在本地自行安装 vggt-omega 包并拉取权重（约 4.58 GB，RTX 40/50 系自动启用 FP8 量化）。\n\n'
                '请确认你仅在个人学习、科研或非商业场景下遵守上游协议使用该模型。'
              : isVggt
                  ? 'GeoRelief Desktop 本体代码遵循 GNU GPL v3.0 开源协议，默认内置的 Depth Anything 3 (Small/Base) 权重为 Apache-2.0（允许商用）。\n\n'
                    '你选择的 VGGT-1B (facebook/VGGT-1B) 遵循 Meta VGGT License 与可接受使用政策（不随本软件分发），需在本地自行安装 vggt 包并从 HuggingFace 下载权重（约 4.8 GB，RTX 40/50 系自动启用 FP8 量化）。\n\n'
                    '请确认你已阅读并遵守上游 Meta VGGT License 条款。'
                  : 'GeoRelief Desktop 本体代码遵循 GNU GPL v3.0 开源协议，默认内置的 Depth Anything 3 (Small/Base) 权重为 Apache-2.0（允许商用）。\n\n'
                    '你选择的 π³X (yyfz233/Pi3X) 为 KV-SLAM 论文原版权重，其上游协议为 CC BY-NC 4.0（严禁商业用途），不随本软件分发。\n\n'
                    '请确认你仅在个人学习、科研或非商业场景下自行从 HuggingFace 下载并使用该权重。',
        ),
        actions: [
          TextButton(onPressed: () => Navigator.pop(ctx, false), child: const Text('取消')),
          FilledButton(onPressed: () => Navigator.pop(ctx, true), child: const Text('我已知晓并遵守上游协议')),
        ],
      ),
    );
    if (accepted == true) {
      c.jobConfig.allowNoncommercial = true;
      c.jobConfig.backbone = modelId;
      c.notifyConfigChanged();
    }
  }

  Widget _buildRewindControlStrip(ColorScheme cs, AppController c) {
    final ckpts = c.checkpoints;
    final maxIdx = ckpts.length - 1;
    final selIdx = (_selectedRewindKfIdx ?? maxIdx).clamp(0, maxIdx);
    final sel = ckpts[selIdx];

    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 10),
      decoration: BoxDecoration(
        color: cs.secondaryContainer.withValues(alpha: 0.42),
        borderRadius: BorderRadius.circular(16),
        border: Border.all(color: cs.primary.withValues(alpha: 0.30)),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              Icon(Icons.history_rounded, size: 17, color: cs.primary),
              const SizedBox(width: 6),
              Expanded(
                child: Text(
                  '人工时光回溯 · 目标检查点：关键帧 #${sel.index} / ${ckpts.length}（视频帧 ${sel.frameIdx} · ${sel.timeSec.toStringAsFixed(1)}s）',
                  style: TextStyle(fontSize: 12, fontWeight: FontWeight.w700, color: cs.onSurface),
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                ),
              ),
              const SizedBox(width: 8),
              OutlinedButton(
                onPressed: selIdx > 0
                    ? () => setState(() => _selectedRewindKfIdx = (selIdx - 1).clamp(0, maxIdx))
                    : null,
                style: OutlinedButton.styleFrom(
                  visualDensity: VisualDensity.compact,
                  padding: const EdgeInsets.symmetric(horizontal: 10),
                ),
                child: const Text('退回 1 个 KF', style: TextStyle(fontSize: 11)),
              ),
              const SizedBox(width: 6),
              OutlinedButton(
                onPressed: selIdx > 0
                    ? () => setState(() => _selectedRewindKfIdx = (selIdx - 3).clamp(0, maxIdx))
                    : null,
                style: OutlinedButton.styleFrom(
                  visualDensity: VisualDensity.compact,
                  padding: const EdgeInsets.symmetric(horizontal: 10),
                ),
                child: const Text('退回 3 个 KF', style: TextStyle(fontSize: 11)),
              ),
            ],
          ),
          if (maxIdx > 0)
            Slider(
              value: selIdx.toDouble(),
              min: 0,
              max: maxIdx.toDouble(),
              divisions: maxIdx,
              label: 'KF #${sel.index} (帧 ${sel.frameIdx})',
              onChanged: (v) => setState(() => _selectedRewindKfIdx = v.round().clamp(0, maxIdx)),
            ),
          Wrap(
            spacing: 6,
            runSpacing: 6,
            crossAxisAlignment: WrapCrossAlignment.center,
            children: [
              Text('恢复时跳过故障片段：', style: TextStyle(fontSize: 11.5, color: cs.onSurfaceVariant)),
              for (final skipOpt in const [0, 5, 15, 30])
                ChoiceChip(
                  label: Text(skipOpt == 0 ? '不跳过' : '+$skipOpt 帧', style: const TextStyle(fontSize: 11)),
                  selected: _rewindSkipFrames == skipOpt,
                  visualDensity: VisualDensity.compact,
                  materialTapTargetSize: MaterialTapTargetSize.shrinkWrap,
                  onSelected: (_) => setState(() => _rewindSkipFrames = skipOpt),
                ),
              FilledButton.tonalIcon(
                style: FilledButton.styleFrom(visualDensity: VisualDensity.compact),
                onPressed: c.isRewinding
                    ? null
                    : () {
                        setState(() => _selectedRewindKfIdx = null);
                        c.rewindToKeyframe(sel.kfId, skipFrames: _rewindSkipFrames, resumeAfter: false);
                      },
                icon: const Icon(Icons.undo_rounded, size: 16),
                label: Text(c.isRewinding ? '回溯中...' : '回溯并预览', style: const TextStyle(fontSize: 12)),
              ),
              FilledButton.icon(
                style: FilledButton.styleFrom(visualDensity: VisualDensity.compact),
                onPressed: c.isRewinding
                    ? null
                    : () {
                        setState(() => _selectedRewindKfIdx = null);
                        if (selIdx < maxIdx || _rewindSkipFrames > 0) {
                          c.rewindToKeyframe(sel.kfId, skipFrames: _rewindSkipFrames, resumeAfter: true);
                        } else {
                          c.resumeReconstruction();
                        }
                      },
                icon: const Icon(Icons.play_arrow_rounded, size: 17),
                label: const Text('从此位置继续重建', style: TextStyle(fontSize: 12)),
              ),
            ],
          ),
        ],
      ),
    );
  }

  Widget _pill(ColorScheme cs, String text) => Container(
        padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 4),
        decoration: BoxDecoration(
          color: cs.surfaceContainerHighest,
          borderRadius: BorderRadius.circular(12),
        ),
        child: Text(text, style: GeoReliefTheme.monoMetric.copyWith(fontSize: 11, fontWeight: FontWeight.w500)),
      );

  Widget _kpiCard(ColorScheme cs, String label, String value, IconData icon) => Card(
        child: Padding(
          padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 12),
          child: Row(
            children: [
              Container(
                padding: const EdgeInsets.all(8),
                decoration: BoxDecoration(
                  color: cs.primaryContainer.withValues(alpha: 0.7),
                  borderRadius: BorderRadius.circular(14),
                ),
                child: Icon(icon, size: 18, color: cs.onPrimaryContainer),
              ),
              const SizedBox(width: 10),
              Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      label,
                      style: TextStyle(color: cs.onSurfaceVariant, fontSize: 11),
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                    ),
                    Text(
                      value,
                      style: GeoReliefTheme.monoMetric.copyWith(fontSize: 15, color: cs.onSurface),
                      overflow: TextOverflow.ellipsis,
                    ),
                  ],
                ),
              ),
            ],
          ),
        ),
      );
}

class _LiveVideoSyncPanel extends StatelessWidget {
  final Uint8List frameBytes;
  final int frameIdx;
  final int totalFrames;
  final String trackingStatus;
  final bool isRunning;
  final String sessionName;

  const _LiveVideoSyncPanel({
    required this.frameBytes,
    required this.frameIdx,
    required this.totalFrames,
    required this.trackingStatus,
    required this.isRunning,
    required this.sessionName,
  });

  @override
  Widget build(BuildContext context) {
    final cs = Theme.of(context).colorScheme;
    final bg = Color.lerp(cs.surfaceContainerLowest, const Color(0xFF0A100F), 0.78)!;

    return ClipRRect(
      borderRadius: BorderRadius.circular(24),
      child: Container(
        decoration: BoxDecoration(
          color: bg,
          borderRadius: BorderRadius.circular(24),
          border: Border.all(color: cs.outlineVariant.withValues(alpha: 0.25)),
        ),
        child: Stack(
          fit: StackFit.expand,
          children: [
            Center(
              child: Image.memory(
                frameBytes,
                fit: BoxFit.contain,
                gaplessPlayback: true,
                filterQuality: FilterQuality.medium,
              ),
            ),
            // Top-left live sync badge
            Positioned(
              left: 12,
              right: 12,
              top: 12,
              child: Align(
                alignment: Alignment.topLeft,
                child: Container(
                  padding: const EdgeInsets.symmetric(horizontal: 11, vertical: 6),
                  decoration: BoxDecoration(
                    color: Colors.black.withValues(alpha: 0.62),
                    borderRadius: BorderRadius.circular(16),
                    border: Border.all(color: Colors.white.withValues(alpha: 0.14)),
                  ),
                  child: Row(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      Container(
                        width: 7,
                        height: 7,
                        decoration: BoxDecoration(
                          shape: BoxShape.circle,
                          color: isRunning ? const Color(0xFF22C55E) : cs.primary,
                        ),
                      ),
                      const SizedBox(width: 6),
                      Flexible(
                        child: Text(
                          '原视频同步 · 帧 $frameIdx / ${totalFrames > 0 ? totalFrames : frameIdx}',
                          maxLines: 1,
                          overflow: TextOverflow.ellipsis,
                          style: GeoReliefTheme.monoMetric.copyWith(color: Colors.white, fontSize: 11),
                        ),
                      ),
                    ],
                  ),
                ),
              ),
            ),
            // Bottom label matching KV-SLAM paper demo layout
            Positioned(
              left: 12,
              right: 12,
              bottom: 12,
              child: Container(
                padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 7),
                decoration: BoxDecoration(
                  color: Colors.black.withValues(alpha: 0.58),
                  borderRadius: BorderRadius.circular(16),
                  border: Border.all(color: Colors.white.withValues(alpha: 0.12)),
                ),
                child: Row(
                  children: [
                    Icon(Icons.videocam_rounded, size: 14, color: cs.primary),
                    const SizedBox(width: 6),
                    Expanded(
                      child: Text(
                        sessionName,
                        style: const TextStyle(color: Colors.white, fontSize: 11.5, fontWeight: FontWeight.w600),
                        overflow: TextOverflow.ellipsis,
                      ),
                    ),
                    Text(
                      trackingStatus,
                      style: GeoReliefTheme.monoMetric.copyWith(
                        color: const Color(0xFF7AD7C0),
                        fontSize: 10.5,
                      ),
                    ),
                  ],
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }
}
