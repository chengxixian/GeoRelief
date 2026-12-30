// SPDX-License-Identifier: GPL-3.0-or-later
import 'dart:io';
import 'package:flutter/material.dart';
import '../models/slam_models.dart';
import '../services/windows_native_bridge.dart';
import '../state/app_controller.dart';
import '../theme/georelief_theme.dart';

class ModelsExportScreen extends StatefulWidget {
  final AppController controller;

  const ModelsExportScreen({super.key, required this.controller});

  @override
  State<ModelsExportScreen> createState() => _ModelsExportScreenState();
}

class _ModelsExportScreenState extends State<ModelsExportScreen> {
  final Set<String> _selectedFormats = {'glb', 'ply', 'asc', 'geojson', 'tum', 'colmap', 'kvmap'};
  bool _exporting = false;

  static const _formatCatalog = [
    ('glb', '自动烘焙贴图三维模型 (.glb)', '单文件 glTF 2.0 二进制，内嵌 UV 照片贴图，双击直接预览 / Blender / 网页'),
    ('obj', '贴图三维网格包 (.obj + .mtl + .png)', '泊松光滑构网 + 完整 UV 漫反射贴图包，兼容 Blender / CAD / 切片'),
    ('ply', '彩色稠密点云 (.ply)', '导出去重影后全部保留点，不按预览点数裁减'),
    ('raw_ply', '原始关键帧点云 (.ply)', '保留关键帧逐像素有效深度，含重复观测、噪点和重影，文件较大'),
    ('xyz', '彩色点云坐标表 (.xyz)', '导出全部融合点的 X Y Z R G B 数值'),
    ('asc', '高分辨率 DEM (.asc)', 'ESRI ASCII Grid 数字高程模型，直接导入 QGIS / ArcGIS'),
    ('geojson', '三维轨迹矢量 (.geojson)', 'WGS84 地理配准轨迹，与 GeoRelief 手机端无缝互通'),
    ('tum', '相机轨迹 (.tum)', '标准 TUM 位姿格式 (timestamp tx ty tz qx qy qz qw)'),
    ('colmap', 'COLMAP 稀疏工程 (3DGS)', 'cameras/images/points3D.txt，可直接导入 3D Gaussian Splatting'),
    ('kvmap', 'KV-SLAM 工程归档 (.kvmap)', '持久化地图包，便于归档与二次复用'),
  ];

  Future<void> _runExport() async {
    final dir = await WindowsNativeBridge.pickDirectory(title: '选择重建成果导出目录');
    if (dir == null) return;
    setState(() => _exporting = true);
    await widget.controller.exportCurrentJob(dir, _selectedFormats.toList());
    if (mounted) setState(() => _exporting = false);
  }

  @override
  Widget build(BuildContext context) {
    final c = widget.controller;
    final cs = Theme.of(context).colorScheme;

    return Row(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        // Left: Export Center
        Expanded(
          flex: 5,
          child: Card(
            child: Padding(
              padding: const EdgeInsets.all(22),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Row(
                    children: [
                      Icon(Icons.outbox_rounded, color: cs.primary),
                      const SizedBox(width: 8),
                      Text(
                        '测绘与三维成果导出中心',
                        style: Theme.of(context).textTheme.titleMedium?.copyWith(fontWeight: FontWeight.w700),
                      ),
                      if (c.lastSummary?.isEquirectangular == true) ...[
                        const SizedBox(width: 8),
                        Chip(
                          avatar: Icon(Icons.vrpano_rounded, size: 15, color: cs.onPrimaryContainer),
                          label: const Text('360° 全景', style: TextStyle(fontSize: 11, fontWeight: FontWeight.w600)),
                          backgroundColor: cs.primaryContainer,
                          visualDensity: VisualDensity.compact,
                        ),
                      ],
                    ],
                  ),
                  const SizedBox(height: 6),
                  Text(
                    c.lastSummary != null
                        ? '当前已就绪：${c.lastSummary!.sessionName}（${c.lastSummary!.pointCount} 点'
                          '${c.bakedMesh != null ? " · 已自动烘焙 ${c.bakedMesh!.triangleCount} 面 ${c.bakedMesh!.texWidth}² 贴图" : ""}'
                          ' · ${c.lastSummary!.georef.message}）'
                        : '请先在工作台完成一次 KV-SLAM 三维重建。',
                    style: TextStyle(color: cs.onSurfaceVariant, fontSize: 12),
                  ),
                  if (c.lastSummary case final summary?) ...[
                    const SizedBox(height: 6),
                    Text(summary.cloudReport, style: TextStyle(color: cs.primary, fontSize: 12)),
                  ],
                  const SizedBox(height: 14),
                  Expanded(
                    child: ListView(
                      children: _formatCatalog.map((entry) {
                        final (code, title, sub) = entry;
                        return CheckboxListTile(
                          dense: true,
                          value: _selectedFormats.contains(code),
                          onChanged: (v) {
                            setState(() {
                              if (v == true) {
                                _selectedFormats.add(code);
                              } else {
                                _selectedFormats.remove(code);
                              }
                            });
                          },
                          title: Text(title, style: const TextStyle(fontWeight: FontWeight.w600, fontSize: 13)),
                          subtitle: Text(
                            code == 'raw_ply' && c.lastSummary?.rawPointCount != null
                                ? '${c.lastSummary!.rawPointCount} 点 · $sub'
                                : (code == 'colmap' && c.lastSummary?.isEquirectangular == true)
                                    ? '360° 全景模式下导出等距柱状说明头与稀疏位姿，完整三维成果推荐导出 GLB / PLY'
                                    : sub,
                            style: const TextStyle(fontSize: 11),
                          ),
                          shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(14)),
                        );
                      }).toList(),
                    ),
                  ),
                  const SizedBox(height: 12),
                  if (c.lastExportedFiles.isNotEmpty) ...[
                    Container(
                      padding: const EdgeInsets.all(12),
                      decoration: BoxDecoration(
                        color: cs.primaryContainer.withValues(alpha: 0.45),
                        borderRadius: BorderRadius.circular(16),
                      ),
                      child: Row(
                        children: [
                          Icon(Icons.check_circle_rounded, color: cs.primary, size: 18),
                          const SizedBox(width: 8),
                          Expanded(
                            child: Text(
                              '已导出 ${c.lastExportedFiles.length} 个文件',
                              style: const TextStyle(fontWeight: FontWeight.w600, fontSize: 12),
                            ),
                          ),
                          TextButton(
                            onPressed: () {
                              final first = c.lastExportedFiles.values.first;
                              final dir = File(first).parent.path;
                              Process.run('explorer.exe', [dir]);
                            },
                            child: const Text('在资源管理器打开'),
                          ),
                        ],
                      ),
                    ),
                    const SizedBox(height: 10),
                  ],
                  SizedBox(
                    width: double.infinity,
                    height: 48,
                    child: FilledButton.icon(
                      onPressed: (c.lastSummary == null || _exporting || _selectedFormats.isEmpty) ? null : _runExport,
                      icon: _exporting
                          ? const SizedBox(width: 16, height: 16, child: CircularProgressIndicator(strokeWidth: 2))
                          : const Icon(Icons.download_rounded),
                      label: Text(_exporting ? '正在导出...' : '一键批量导出所选格式'),
                    ),
                  ),
                ],
              ),
            ),
          ),
        ),
        const SizedBox(width: 16),

        // Right: Model Manager with GPL v3 vs CC BY-NC 4.0 compliance separation
        Expanded(
          flex: 5,
          child: Card(
            child: Padding(
              padding: const EdgeInsets.all(22),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Row(
                    children: [
                      Icon(Icons.hub_rounded, color: cs.primary),
                      const SizedBox(width: 8),
                      Text(
                        '几何模型管理（合规分级）',
                        style: Theme.of(context).textTheme.titleMedium?.copyWith(fontWeight: FontWeight.w700),
                      ),
                      const Spacer(),
                      IconButton(
                        onPressed: c.refreshSystemAndModels,
                        icon: const Icon(Icons.refresh_rounded, size: 19),
                        tooltip: '刷新状态',
                      ),
                    ],
                  ),
                  const SizedBox(height: 10),
                  Row(
                    children: [
                      Text('下载源：', style: TextStyle(color: cs.onSurfaceVariant, fontSize: 12)),
                      const SizedBox(width: 8),
                      SegmentedButton<String>(
                        segments: const [
                          ButtonSegment(value: 'https://hf-mirror.com', label: Text('HF-Mirror 加速')),
                          ButtonSegment(value: '', label: Text('HuggingFace 官方')),
                        ],
                        selected: {c.jobConfig.hfMirror},
                        onSelectionChanged: (s) => c.setHfMirror(s.first),
                      ),
                    ],
                  ),
                  const SizedBox(height: 14),
                  Expanded(
                    child: ListView.separated(
                      itemCount: c.models.length,
                      separatorBuilder: (_, __) => const SizedBox(height: 10),
                      itemBuilder: (ctx, idx) => _modelCard(ctx, c, c.models[idx]),
                    ),
                  ),
                ],
              ),
            ),
          ),
        ),
      ],
    );
  }

  Widget _modelCard(BuildContext context, AppController c, ModelInfo m) {
    final cs = Theme.of(context).colorScheme;
    final downloading = m.downloadStatus == 'downloading';
    return Container(
      padding: const EdgeInsets.all(16),
      decoration: BoxDecoration(
        color: cs.surfaceContainer,
        borderRadius: BorderRadius.circular(20),
        border: Border.all(
          color: m.commercialOk ? cs.primary.withValues(alpha: 0.22) : cs.tertiary.withValues(alpha: 0.32),
        ),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              Expanded(
                child: Text(m.displayName, style: const TextStyle(fontWeight: FontWeight.w700, fontSize: 13)),
              ),
              Container(
                padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 3),
                decoration: BoxDecoration(
                  color: m.commercialOk ? cs.primaryContainer : cs.errorContainer,
                  borderRadius: BorderRadius.circular(10),
                ),
                child: Text(
                  m.license,
                  style: GeoReliefTheme.monoMetric.copyWith(
                    fontSize: 10,
                    color: m.commercialOk ? cs.onPrimaryContainer : cs.onErrorContainer,
                  ),
                ),
              ),
            ],
          ),
          const SizedBox(height: 6),
          Text(m.description, style: TextStyle(color: cs.onSurfaceVariant, fontSize: 11.5, height: 1.35)),
          const SizedBox(height: 8),
          Row(
            children: [
              Expanded(
                child: Text(
                  '体积 ~${m.sizeMb} MB · ${m.speedTier} · 建议 ≥${m.recommendedVramGb.toStringAsFixed(0)}GB 显存',
                  style: GeoReliefTheme.monoMetric.copyWith(fontSize: 10.5, color: cs.onSurfaceVariant),
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                ),
              ),
              const SizedBox(width: 8),
              if (m.downloaded) ...[
                Chip(
                  label: Text('已就绪 (${m.actualSizeMb}MB)', style: const TextStyle(fontSize: 11)),
                  visualDensity: VisualDensity.compact,
                  backgroundColor: cs.primaryContainer,
                ),
                const SizedBox(width: 6),
                IconButton(
                  onPressed: () => c.triggerModelDelete(m.id),
                  icon: Icon(Icons.delete_outline_rounded, size: 18, color: cs.error),
                  tooltip: '删除权重',
                ),
              ] else
                FilledButton.tonal(
                  onPressed: downloading
                      ? null
                      : () async {
                          if (!m.commercialOk) {
                            final ok = await showDialog<bool>(
                              context: context,
                              builder: (dCtx) => AlertDialog(
                                title: Text('确认下载非商用权重 (${m.license})'),
                                content: Text(
                                  '${m.repoId} 权重遵循 ${m.license} 协议（严禁商业用途），不随 GeoRelief GPL v3 软件包分发。\n'
                                  '点击确认即表示你自行从 HuggingFace 拉取该模型并承诺仅用于非商业研究/个人学习。',
                                ),
                                actions: [
                                  TextButton(onPressed: () => Navigator.pop(dCtx, false), child: const Text('取消')),
                                  FilledButton(onPressed: () => Navigator.pop(dCtx, true), child: const Text('同意并下载')),
                                ],
                              ),
                            );
                            if (ok == true) {
                              c.jobConfig.allowNoncommercial = true;
                              await c.triggerModelDownload(m.id, allowNoncommercial: true);
                            }
                          } else {
                            await c.triggerModelDownload(m.id);
                          }
                        },
                  child: Text(downloading ? '下载中...' : '下载模型'),
                ),
            ],
          ),
          if (downloading) ...[
            const SizedBox(height: 8),
            LinearProgressIndicator(value: m.downloadProgress > 0.05 ? m.downloadProgress : null),
            const SizedBox(height: 4),
            Text(m.downloadMessage, style: TextStyle(color: cs.primary, fontSize: 11)),
          ],
          if (m.downloadStatus == 'error')
            Padding(
              padding: const EdgeInsets.only(top: 6),
              child: Text('下载失败: ${m.downloadMessage}', style: TextStyle(color: cs.error, fontSize: 11)),
            ),
        ],
      ),
    );
  }
}
