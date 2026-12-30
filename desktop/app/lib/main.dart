// SPDX-License-Identifier: GPL-3.0-or-later
import 'package:flutter/material.dart';

import 'screens/models_export_screen.dart';
import 'screens/settings_screen.dart';
import 'screens/setup_wizard_screen.dart';
import 'screens/workspace_screen.dart';
import 'services/engine_manager.dart';
import 'state/app_controller.dart';
import 'theme/georelief_theme.dart';
import 'widgets/dem_2d_viewer.dart';
import 'widgets/point_cloud_viewport.dart';

void main() {
  WidgetsFlutterBinding.ensureInitialized();
  runApp(const GeoReliefDesktopApp());
}

class GeoReliefDesktopApp extends StatefulWidget {
  const GeoReliefDesktopApp({super.key});

  @override
  State<GeoReliefDesktopApp> createState() => _GeoReliefDesktopAppState();
}

class _GeoReliefDesktopAppState extends State<GeoReliefDesktopApp> {
  final AppController _controller = AppController();
  GeoPalette? _cachedPalette;
  ThemeData? _cachedLightTheme;
  ThemeData? _cachedDarkTheme;

  @override
  void initState() {
    super.initState();
    _controller.init();
  }

  @override
  void dispose() {
    _controller.dispose();
    super.dispose();
  }

  void _ensureThemes() {
    if (_cachedPalette != _controller.palette || _cachedLightTheme == null || _cachedDarkTheme == null) {
      _cachedPalette = _controller.palette;
      _cachedLightTheme = GeoReliefTheme.build(_controller.palette, Brightness.light);
      _cachedDarkTheme = GeoReliefTheme.build(_controller.palette, Brightness.dark);
    }
  }

  @override
  Widget build(BuildContext context) {
    return AnimatedBuilder(
      animation: _controller,
      builder: (context, _) {
        _ensureThemes();
        return MaterialApp(
          title: 'GeoRelief Desktop v1.7.5 · KV-SLAM 三维测绘工作站',
          debugShowCheckedModeBanner: false,
          themeMode: _controller.themeMode.toFlutter(),
          theme: _cachedLightTheme,
          darkTheme: _cachedDarkTheme,
          // Guard against Flutter Windows 3.47 AccessibilityBridge (ui::AXTree) null-root crash
          // triggered by Windows IME/UIA WM_GETOBJECT during live 3D/progress updates.
          builder: (context, child) => ExcludeSemantics(
            child: child ?? const SizedBox.shrink(),
          ),
          home: _MainShell(controller: _controller),
        );
      },
    );
  }
}

class _MainShell extends StatefulWidget {
  final AppController controller;

  const _MainShell({required this.controller});

  @override
  State<_MainShell> createState() => _MainShellState();
}

class _MainShellState extends State<_MainShell> {
  int _selectedIndex = 0;

  @override
  Widget build(BuildContext context) {
    final c = widget.controller;
    final cs = Theme.of(context).colorScheme;
    final engineReady = c.engine.status == EngineLifecycle.ready;
    final engineConnecting = c.engine.isConnecting;
    final showSetupWizard = c.engine.needsFirstTimeSetup && _selectedIndex != 4;

    return Scaffold(
      body: Row(
        children: [
          // Material 3 Expressive Navigation Rail
          Container(
            width: 96,
            decoration: BoxDecoration(
              color: cs.surfaceContainerLow,
              border: Border(right: BorderSide(color: cs.outlineVariant.withValues(alpha: 0.25))),
            ),
            child: Column(
              children: [
                const SizedBox(height: 18),
                // Brand Emblem
                Container(
                  width: 48,
                  height: 48,
                  decoration: BoxDecoration(
                    color: cs.primaryContainer,
                    borderRadius: BorderRadius.circular(18),
                  ),
                  child: Icon(Icons.terrain_rounded, color: cs.onPrimaryContainer, size: 28),
                ),
                const SizedBox(height: 6),
                Text(
                  'GeoRelief',
                  style: TextStyle(fontWeight: FontWeight.w800, fontSize: 12, color: cs.onSurface),
                ),
                Text(
                  'KV-SLAM v1.7.9',
                  style: GeoReliefTheme.monoMetric.copyWith(fontSize: 9.5, color: cs.primary),
                ),
                const SizedBox(height: 16),
                Expanded(
                  child: NavigationRail(
                    selectedIndex: _selectedIndex,
                    labelType: NavigationRailLabelType.all,
                    onDestinationSelected: (i) => setState(() => _selectedIndex = i),
                    destinations: const [
                      NavigationRailDestination(
                        icon: Icon(Icons.space_dashboard_outlined),
                        selectedIcon: Icon(Icons.space_dashboard_rounded),
                        label: Text('工作台'),
                      ),
                      NavigationRailDestination(
                        icon: Icon(Icons.view_in_ar_outlined),
                        selectedIcon: Icon(Icons.view_in_ar_rounded),
                        label: Text('三维'),
                      ),
                      NavigationRailDestination(
                        icon: Icon(Icons.map_outlined),
                        selectedIcon: Icon(Icons.map_rounded),
                        label: Text('地形图'),
                      ),
                      NavigationRailDestination(
                        icon: Icon(Icons.outbox_outlined),
                        selectedIcon: Icon(Icons.outbox_rounded),
                        label: Text('导出模型'),
                      ),
                      NavigationRailDestination(
                        icon: Icon(Icons.tune_outlined),
                        selectedIcon: Icon(Icons.tune_rounded),
                        label: Text('设置'),
                      ),
                    ],
                  ),
                ),
                // Live Engine Health Dot
                Padding(
                  padding: const EdgeInsets.only(bottom: 16),
                  child: Tooltip(
                    message: c.engine.statusMessage,
                    child: InkWell(
                      borderRadius: BorderRadius.circular(14),
                      onTap: () => setState(() => _selectedIndex = 4),
                      child: Container(
                        padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 6),
                        decoration: BoxDecoration(
                          color: engineReady
                              ? cs.primaryContainer.withValues(alpha: 0.7)
                              : (engineConnecting
                                  ? cs.secondaryContainer.withValues(alpha: 0.75)
                                  : cs.errorContainer.withValues(alpha: 0.7)),
                          borderRadius: BorderRadius.circular(14),
                        ),
                        child: Row(
                          mainAxisSize: MainAxisSize.min,
                          children: [
                            Container(
                              width: 7,
                              height: 7,
                              decoration: BoxDecoration(
                                shape: BoxShape.circle,
                                color: engineReady
                                    ? const Color(0xFF16A34A)
                                    : (engineConnecting ? cs.primary : cs.error),
                              ),
                            ),
                            const SizedBox(width: 5),
                            Text(
                              engineReady ? '就绪' : (engineConnecting ? '启动中' : '配置'),
                              style: TextStyle(
                                fontSize: 10.5,
                                fontWeight: FontWeight.w700,
                                color: engineReady
                                    ? cs.onPrimaryContainer
                                    : (engineConnecting ? cs.onSecondaryContainer : cs.onErrorContainer),
                              ),
                            ),
                          ],
                        ),
                      ),
                    ),
                  ),
                ),
              ],
            ),
          ),

          // Main Content Stage
          Expanded(
            child: Column(
              children: [
                if (c.engine.status == EngineLifecycle.error && c.engine.hasLocalRuntime)
                  MaterialBanner(
                    backgroundColor: cs.errorContainer,
                    content: Text(c.engine.statusMessage, style: TextStyle(color: cs.onErrorContainer, fontSize: 13)),
                    actions: [
                      TextButton(onPressed: c.engine.startSidecar, child: const Text('重试启动引擎')),
                      TextButton(onPressed: () => setState(() => _selectedIndex = 4), child: const Text('打开设置')),
                    ],
                  ),
                if (c.bannerMessage != null)
                  MaterialBanner(
                    backgroundColor: cs.secondaryContainer,
                    content: Text(c.bannerMessage!, style: TextStyle(color: cs.onSecondaryContainer, fontSize: 13)),
                    actions: [
                      TextButton(onPressed: c.clearBanner, child: const Text('知道了')),
                    ],
                  ),
                Expanded(
                  child: Padding(
                    padding: const EdgeInsets.all(20),
                    child: showSetupWizard
                        ? SetupWizardScreen(engine: c.engine)
                        : AnimatedSwitcher(
                            duration: const Duration(milliseconds: 220),
                            child: KeyedSubtree(
                              key: ValueKey(_selectedIndex),
                              child: switch (_selectedIndex) {
                                0 => WorkspaceScreen(
                                    controller: c,
                                    onOpen3DTab: () => setState(() => _selectedIndex = 1),
                                    onOpenExportTab: () => setState(() => _selectedIndex = 3),
                                  ),
                                1 => PointCloudViewport(
                                    cloud: c.pointCloud,
                                    bakedMesh: c.bakedMesh,
                                    bakeRevision: c.bakeRevision,
                                    isBaking: c.isBaking,
                                    bakeProgress: c.bakeProgress,
                                    bakeMessage: c.bakeMessage,
                                    isRunning: c.isRunning,
                                    renderBackendMode: c.renderBackendMode,
                                  ),
                                2 => Dem2DViewer(dem: c.demGrid, georef: c.lastSummary?.georef),
                                3 => ModelsExportScreen(controller: c),
                                _ => SettingsScreen(controller: c),
                              },
                            ),
                          ),
                  ),
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }
}
