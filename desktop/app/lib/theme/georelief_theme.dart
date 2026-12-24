// SPDX-License-Identifier: GPL-3.0-or-later
import 'package:flutter/material.dart';

enum GeoThemeMode {
  system('跟随系统'),
  light('浅色'),
  dark('深色');

  final String label;
  const GeoThemeMode(this.label);

  ThemeMode toFlutter() => switch (this) {
        GeoThemeMode.system => ThemeMode.system,
        GeoThemeMode.light => ThemeMode.light,
        GeoThemeMode.dark => ThemeMode.dark,
      };
}

/// Exact 4 signature palettes mirrored from GeoRelief Android Theme.kt
enum GeoPalette {
  forestTeal('森野青', Color(0xFF006B58)),
  alpineBlue('松石蓝', Color(0xFF00639B)),
  canyonAmber('落日赭', Color(0xFF9A4520)),
  twilightViolet('暮山紫', Color(0xFF6B4FA2));

  final String label;
  final Color seedColor;
  const GeoPalette(this.label, this.seedColor);
}

class GeoReliefTheme {
  static const _forestDark = ColorScheme.dark(
    primary: Color(0xFF7AD7C0),
    onPrimary: Color(0xFF00382D),
    primaryContainer: Color(0xFF005142),
    onPrimaryContainer: Color(0xFF97F4DC),
    secondary: Color(0xFFB2CCC3),
    onSecondary: Color(0xFF1D352E),
    secondaryContainer: Color(0xFF344B44),
    onSecondaryContainer: Color(0xFFCEE8DF),
    tertiary: Color(0xFFA8CBE2),
    onTertiary: Color(0xFF0C3447),
    tertiaryContainer: Color(0xFF274B5E),
    onTertiaryContainer: Color(0xFFC4E7FF),
    surface: Color(0xFF0E1513),
    onSurface: Color(0xFFDEE4E0),
    surfaceContainerLowest: Color(0xFF090F0D),
    surfaceContainerLow: Color(0xFF161D1B),
    surfaceContainer: Color(0xFF1A211F),
    surfaceContainerHigh: Color(0xFF252B29),
    surfaceContainerHighest: Color(0xFF2F3634),
    onSurfaceVariant: Color(0xFFBEC9C4),
    outlineVariant: Color(0xFF3F4945),
    error: Color(0xFFFFB4AB),
    errorContainer: Color(0xFF93000A),
    onErrorContainer: Color(0xFFFFDAD6),
  );

  static const _forestLight = ColorScheme.light(
    primary: Color(0xFF006B58),
    onPrimary: Color(0xFFFFFFFF),
    primaryContainer: Color(0xFF97F4DC),
    onPrimaryContainer: Color(0xFF002019),
    secondary: Color(0xFF4B635B),
    onSecondary: Color(0xFFFFFFFF),
    secondaryContainer: Color(0xFFCEE8DF),
    onSecondaryContainer: Color(0xFF072019),
    tertiary: Color(0xFF406277),
    onTertiary: Color(0xFFFFFFFF),
    tertiaryContainer: Color(0xFFC4E7FF),
    onTertiaryContainer: Color(0xFF001E2E),
    surface: Color(0xFFF5FBF7),
    onSurface: Color(0xFF171D1B),
    surfaceContainerLowest: Color(0xFFFFFFFF),
    surfaceContainerLow: Color(0xFFEFF5F1),
    surfaceContainer: Color(0xFFE9EFEA),
    surfaceContainerHigh: Color(0xFFE3EAE5),
    surfaceContainerHighest: Color(0xFFDDE4DF),
    onSurfaceVariant: Color(0xFF3F4945),
    outlineVariant: Color(0xFFBEC9C4),
  );

  static const _alpineDark = ColorScheme.dark(
    primary: Color(0xFF8CCBFF),
    onPrimary: Color(0xFF003353),
    primaryContainer: Color(0xFF004B76),
    onPrimaryContainer: Color(0xFFCAE6FF),
    secondary: Color(0xFFB7C9D8),
    onSecondary: Color(0xFF22323F),
    secondaryContainer: Color(0xFF384956),
    onSecondaryContainer: Color(0xFFD3E5F5),
    tertiary: Color(0xFFCFBFF0),
    onTertiary: Color(0xFF352A51),
    tertiaryContainer: Color(0xFF4C4069),
    onTertiaryContainer: Color(0xFFEADDFF),
    surface: Color(0xFF0F1418),
    onSurface: Color(0xFFDFE3E8),
    surfaceContainerLowest: Color(0xFF0A0F13),
    surfaceContainerLow: Color(0xFF171C21),
    surfaceContainer: Color(0xFF1B2025),
    surfaceContainerHigh: Color(0xFF262B30),
    surfaceContainerHighest: Color(0xFF30353B),
    onSurfaceVariant: Color(0xFFC1C7CE),
    outlineVariant: Color(0xFF41474D),
    error: Color(0xFFFFB4AB),
    errorContainer: Color(0xFF93000A),
    onErrorContainer: Color(0xFFFFDAD6),
  );

  static const _alpineLight = ColorScheme.light(
    primary: Color(0xFF00639B),
    onPrimary: Color(0xFFFFFFFF),
    primaryContainer: Color(0xFFCAE6FF),
    onPrimaryContainer: Color(0xFF001D32),
    secondary: Color(0xFF50606F),
    onSecondary: Color(0xFFFFFFFF),
    secondaryContainer: Color(0xFFD3E5F5),
    onSecondaryContainer: Color(0xFF0C1D2A),
    tertiary: Color(0xFF645882),
    onTertiary: Color(0xFFFFFFFF),
    tertiaryContainer: Color(0xFFEADDFF),
    onTertiaryContainer: Color(0xFF20153B),
    surface: Color(0xFFF7FAFE),
    onSurface: Color(0xFF181C20),
    surfaceContainerLowest: Color(0xFFFFFFFF),
    surfaceContainerLow: Color(0xFFF1F4F8),
    surfaceContainer: Color(0xFFEBEEF3),
    surfaceContainerHigh: Color(0xFFE5E8ED),
    surfaceContainerHighest: Color(0xFFDFE2E7),
    onSurfaceVariant: Color(0xFF41474D),
    outlineVariant: Color(0xFFC1C7CE),
  );

  static const _canyonDark = ColorScheme.dark(
    primary: Color(0xFFFFB598),
    onPrimary: Color(0xFF591D00),
    primaryContainer: Color(0xFF7C2E09),
    onPrimaryContainer: Color(0xFFFFDBCD),
    secondary: Color(0xFFE6BEAE),
    onSecondary: Color(0xFF442A1F),
    secondaryContainer: Color(0xFF5C4034),
    onSecondaryContainer: Color(0xFFFFDBCD),
    tertiary: Color(0xFFD7C68D),
    onTertiary: Color(0xFF3A3005),
    tertiaryContainer: Color(0xFF52461A),
    onTertiaryContainer: Color(0xFFF4E2A7),
    surface: Color(0xFF19120F),
    onSurface: Color(0xFFEFDFD9),
    surfaceContainerLowest: Color(0xFF130D0A),
    surfaceContainerLow: Color(0xFF221A17),
    surfaceContainer: Color(0xFF261E1B),
    surfaceContainerHigh: Color(0xFF312825),
    surfaceContainerHighest: Color(0xFF3D332F),
    onSurfaceVariant: Color(0xFFD7C2B9),
    outlineVariant: Color(0xFF52433D),
    error: Color(0xFFFFB4AB),
    errorContainer: Color(0xFF93000A),
    onErrorContainer: Color(0xFFFFDAD6),
  );

  static const _canyonLight = ColorScheme.light(
    primary: Color(0xFF9A4520),
    onPrimary: Color(0xFFFFFFFF),
    primaryContainer: Color(0xFFFFDBCD),
    onPrimaryContainer: Color(0xFF370F00),
    secondary: Color(0xFF76574A),
    onSecondary: Color(0xFFFFFFFF),
    secondaryContainer: Color(0xFFFFDBCD),
    onSecondaryContainer: Color(0xFF2B160C),
    tertiary: Color(0xFF6B5E2E),
    onTertiary: Color(0xFFFFFFFF),
    tertiaryContainer: Color(0xFFF4E2A7),
    onTertiaryContainer: Color(0xFF221B00),
    surface: Color(0xFFFFF8F6),
    onSurface: Color(0xFF221A16),
    surfaceContainerLowest: Color(0xFFFFFFFF),
    surfaceContainerLow: Color(0xFFFDF1EC),
    surfaceContainer: Color(0xFFF7EBE6),
    surfaceContainerHigh: Color(0xFFF1E5E0),
    surfaceContainerHighest: Color(0xFFEBDFDA),
    onSurfaceVariant: Color(0xFF52433D),
    outlineVariant: Color(0xFFD7C2B9),
  );

  static const _violetDark = ColorScheme.dark(
    primary: Color(0xFFD2BCFF),
    onPrimary: Color(0xFF3B1E71),
    primaryContainer: Color(0xFF523689),
    onPrimaryContainer: Color(0xFFEADDFF),
    secondary: Color(0xFFCCC2DC),
    onSecondary: Color(0xFF332D41),
    secondaryContainer: Color(0xFF4A4458),
    onSecondaryContainer: Color(0xFFE8DEF8),
    tertiary: Color(0xFFEFB8C8),
    onTertiary: Color(0xFF492532),
    tertiaryContainer: Color(0xFF633B48),
    onTertiaryContainer: Color(0xFFFFD8E4),
    surface: Color(0xFF141218),
    onSurface: Color(0xFFE6E0E9),
    surfaceContainerLowest: Color(0xFF0E0C12),
    surfaceContainerLow: Color(0xFF1D1B22),
    surfaceContainer: Color(0xFF211F26),
    surfaceContainerHigh: Color(0xFF2B2930),
    surfaceContainerHighest: Color(0xFF36343B),
    onSurfaceVariant: Color(0xFFCAC4D0),
    outlineVariant: Color(0xFF49454F),
    error: Color(0xFFFFB4AB),
    errorContainer: Color(0xFF93000A),
    onErrorContainer: Color(0xFFFFDAD6),
  );

  static const _violetLight = ColorScheme.light(
    primary: Color(0xFF6B4FA2),
    onPrimary: Color(0xFFFFFFFF),
    primaryContainer: Color(0xFFEADDFF),
    onPrimaryContainer: Color(0xFF25065A),
    secondary: Color(0xFF625B71),
    onSecondary: Color(0xFFFFFFFF),
    secondaryContainer: Color(0xFFE8DEF8),
    onSecondaryContainer: Color(0xFF1E192B),
    tertiary: Color(0xFF7D5260),
    onTertiary: Color(0xFFFFFFFF),
    tertiaryContainer: Color(0xFFFFD8E4),
    onTertiaryContainer: Color(0xFF31111D),
    surface: Color(0xFFFEF7FF),
    onSurface: Color(0xFF1D1B20),
    surfaceContainerLowest: Color(0xFFFFFFFF),
    surfaceContainerLow: Color(0xFFF7F2FA),
    surfaceContainer: Color(0xFFF2ECF4),
    surfaceContainerHigh: Color(0xFFECE6EE),
    surfaceContainerHighest: Color(0xFFE6E0E9),
    onSurfaceVariant: Color(0xFF49454F),
    outlineVariant: Color(0xFFCAC4D0),
  );

  static ColorScheme schemeFor(GeoPalette palette, Brightness brightness) {
    final dark = brightness == Brightness.dark;
    return switch (palette) {
      GeoPalette.forestTeal => dark ? _forestDark : _forestLight,
      GeoPalette.alpineBlue => dark ? _alpineDark : _alpineLight,
      GeoPalette.canyonAmber => dark ? _canyonDark : _canyonLight,
      GeoPalette.twilightViolet => dark ? _violetDark : _violetLight,
    };
  }

  /// Material 3 Expressive theme with bold rounded containers, pill buttons & tabular metrics.
  static ThemeData build(GeoPalette palette, Brightness brightness) {
    final cs = schemeFor(palette, brightness);
    return ThemeData(
      useMaterial3: true,
      colorScheme: cs,
      scaffoldBackgroundColor: cs.surface,
      fontFamily: 'Microsoft YaHei UI',
      cardTheme: CardThemeData(
        color: cs.surfaceContainerLow,
        elevation: 0,
        margin: EdgeInsets.zero,
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(24),
          side: BorderSide(color: cs.outlineVariant.withValues(alpha: 0.24)),
        ),
      ),
      filledButtonTheme: FilledButtonThemeData(
        style: FilledButton.styleFrom(
          shape: const StadiumBorder(),
          padding: const EdgeInsets.symmetric(horizontal: 22, vertical: 14),
          textStyle: const TextStyle(fontWeight: FontWeight.w600, fontSize: 14),
        ),
      ),
      outlinedButtonTheme: OutlinedButtonThemeData(
        style: OutlinedButton.styleFrom(
          shape: const StadiumBorder(),
          padding: const EdgeInsets.symmetric(horizontal: 18, vertical: 13),
          side: BorderSide(color: cs.outlineVariant.withValues(alpha: 0.6)),
        ),
      ),
      segmentedButtonTheme: SegmentedButtonThemeData(
        style: ButtonStyle(
          shape: WidgetStatePropertyAll(
            RoundedRectangleBorder(borderRadius: BorderRadius.circular(18)),
          ),
        ),
      ),
      chipTheme: ChipThemeData(
        shape: const StadiumBorder(),
        side: BorderSide(color: cs.outlineVariant.withValues(alpha: 0.35)),
      ),
      navigationRailTheme: NavigationRailThemeData(
        backgroundColor: cs.surfaceContainerLow,
        indicatorColor: cs.primaryContainer,
        indicatorShape: const StadiumBorder(),
        selectedIconTheme: IconThemeData(color: cs.onPrimaryContainer, size: 22),
        unselectedIconTheme: IconThemeData(color: cs.onSurfaceVariant, size: 21),
        selectedLabelTextStyle: TextStyle(
          color: cs.onSurface,
          fontWeight: FontWeight.w700,
          fontSize: 12,
        ),
        unselectedLabelTextStyle: TextStyle(
          color: cs.onSurfaceVariant,
          fontWeight: FontWeight.w500,
          fontSize: 12,
        ),
      ),
      inputDecorationTheme: InputDecorationTheme(
        filled: true,
        fillColor: cs.surfaceContainer,
        border: OutlineInputBorder(
          borderRadius: BorderRadius.circular(18),
          borderSide: BorderSide.none,
        ),
        focusedBorder: OutlineInputBorder(
          borderRadius: BorderRadius.circular(18),
          borderSide: BorderSide(color: cs.primary, width: 1.5),
        ),
        contentPadding: const EdgeInsets.symmetric(horizontal: 16, vertical: 12),
      ),
      snackBarTheme: SnackBarThemeData(
        behavior: SnackBarBehavior.floating,
        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(16)),
      ),
    );
  }

  static const TextStyle monoMetric = TextStyle(
    fontFamily: 'Consolas',
    fontFeatures: [FontFeature.tabularFigures()],
    fontWeight: FontWeight.w700,
  );
}
