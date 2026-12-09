package com.georelief.survey.ui.screens

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Add
import androidx.compose.material.icons.filled.AddLocationAlt
import androidx.compose.material.icons.filled.Explore
import androidx.compose.material.icons.filled.GpsFixed
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material.icons.filled.Settings
import androidx.compose.material.icons.filled.Stop
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.FilledTonalIconButton
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButtonDefaults
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.georelief.survey.domain.model.ColorPalette
import com.georelief.survey.domain.model.LiveTelemetry
import com.georelief.survey.domain.model.StaticAverageProgress
import com.georelief.survey.domain.model.SurveyPoint
import com.georelief.survey.domain.model.SurveySession
import com.georelief.survey.domain.model.SurveySettings
import com.georelief.survey.domain.model.ThemeMode
import com.georelief.survey.domain.terrain.TerrainModel
import com.georelief.survey.ui.components.Terrain2DCanvas
import java.util.Locale

@OptIn(ExperimentalMaterial3Api::class, ExperimentalLayoutApi::class)
@Composable
fun SurveyScreen(
    telemetry: LiveTelemetry,
    activeSession: SurveySession?,
    points: List<SurveyPoint>,
    terrain: TerrainModel?,
    isRecording: Boolean,
    staticProgress: StaticAverageProgress,
    settings: SurveySettings,
    hasLocationPermission: Boolean,
    onRequestPermissions: () -> Unit,
    onToggleRecording: () -> Unit,
    onNewSessionAndRecord: (String?) -> Unit,
    onManualControlPoint: () -> Unit,
    onStartStaticAverage: () -> Unit,
    onCancelStaticAverage: () -> Unit,
    onCalibrateBenchmark: (Double) -> Unit,
    onUpdateSettings: ((SurveySettings) -> SurveySettings) -> Unit,
    modifier: Modifier = Modifier
) {
    val cs = MaterialTheme.colorScheme
    var showSettingsSheet by remember { mutableStateOf(false) }
    var showCalibrateDialog by remember { mutableStateOf(false) }
    var showNewSessionDialog by remember { mutableStateOf(false) }

    if (isRecording) {
        // FULL-SCREEN LIVE TOPOGRAPHIC CONTOUR PREVIEW
        Box(modifier = modifier.fillMaxSize()) {
            Terrain2DCanvas(
                terrain = terrain,
                points = points,
                liveTelemetry = telemetry,
                isLiveSession = activeSession != null && !activeSession.isSimulated,
                fullScreenMode = true,
                modifier = Modifier.fillMaxSize()
            )

            // Top-left: End Survey Button
            Button(
                onClick = onToggleRecording,
                shape = CircleShape,
                colors = ButtonDefaults.buttonColors(
                    containerColor = cs.errorContainer,
                    contentColor = cs.onErrorContainer
                ),
                contentPadding = PaddingValues(horizontal = 16.dp, vertical = 10.dp),
                modifier = Modifier
                    .align(Alignment.TopStart)
                    .statusBarsPadding()
                    .padding(16.dp)
            ) {
                Icon(Icons.Default.Stop, contentDescription = null, modifier = Modifier.size(18.dp))
                Spacer(Modifier.width(6.dp))
                Text("结束测绘", fontWeight = FontWeight.Bold, fontSize = 13.sp)
            }

            // Top-right: Minimal Live Altitude + Point Count Pill
            Surface(
                color = cs.surfaceContainerHigh.copy(alpha = 0.88f),
                shape = CircleShape,
                modifier = Modifier
                    .align(Alignment.TopEnd)
                    .statusBarsPadding()
                    .padding(16.dp)
            ) {
                Text(
                    text = "${if (telemetry.hasGnssFix) String.format(Locale.US, "%.2f", telemetry.fusedAltM) else "--"} m · ${points.size}点",
                    color = cs.onSurface,
                    fontFamily = FontFamily.Monospace,
                    fontWeight = FontWeight.Bold,
                    fontSize = 13.sp,
                    modifier = Modifier.padding(horizontal = 14.dp, vertical = 9.dp)
                )
            }

            // Bottom-right: Compact Settings Trigger
            FilledTonalIconButton(
                onClick = { showSettingsSheet = true },
                shape = RoundedCornerShape(20.dp),
                colors = IconButtonDefaults.filledTonalIconButtonColors(
                    containerColor = cs.secondaryContainer.copy(alpha = 0.92f),
                    contentColor = cs.onSecondaryContainer
                ),
                modifier = Modifier
                    .align(Alignment.BottomEnd)
                    .navigationBarsPadding()
                    .padding(16.dp)
                    .size(54.dp)
            ) {
                Icon(Icons.Default.Settings, contentDescription = "设置")
            }

            // Static Averaging Progress Pill (if active mid-survey)
            if (staticProgress.isRunning) {
                StaticProgressPill(
                    progress = staticProgress,
                    onCancel = onCancelStaticAverage,
                    modifier = Modifier
                        .align(Alignment.BottomStart)
                        .navigationBarsPadding()
                        .padding(start = 16.dp, end = 82.dp, bottom = 16.dp)
                )
            }
        }
    } else {
        // STANDBY HERO SCREEN: Big Elevation + 2 Bottom Buttons (开始移动测绘 + 设置)
        Column(
            modifier = modifier
                .fillMaxSize()
                .statusBarsPadding()
                .padding(horizontal = 20.dp, vertical = 14.dp),
            verticalArrangement = Arrangement.SpaceBetween,
            horizontalAlignment = Alignment.CenterHorizontally
        ) {
            // Minimal Top Status Pill
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Surface(
                    color = cs.surfaceContainerHigh,
                    shape = CircleShape
                ) {
                    Row(
                        modifier = Modifier.padding(horizontal = 14.dp, vertical = 8.dp),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Box(
                            modifier = Modifier
                                .size(8.dp)
                                .clip(CircleShape)
                                .background(if (telemetry.hasGnssFix) cs.primary else cs.tertiary)
                        )
                        Spacer(Modifier.width(8.dp))
                        val baroText = telemetry.pressureHpa?.let {
                            " · ${String.format(Locale.US, "%.0f", it)}hPa"
                        } ?: ""
                        Text(
                            text = "${telemetry.fixQuality.label} · ${telemetry.constellations.usedInFix}/${telemetry.constellations.totalVisible}星$baroText",
                            color = cs.onSurfaceVariant,
                            fontSize = 12.sp
                        )
                    }
                }

                if (!hasLocationPermission) {
                    FilledTonalButton(
                        onClick = onRequestPermissions,
                        shape = CircleShape,
                        contentPadding = PaddingValues(horizontal = 14.dp, vertical = 6.dp)
                    ) {
                        Text("授权定位", fontSize = 12.sp)
                    }
                }
            }

            // Center Hero Elevation Card (Big Altitude Number)
            Surface(
                color = cs.surfaceContainerLow,
                shape = RoundedCornerShape(36.dp),
                modifier = Modifier.fillMaxWidth()
            ) {
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(horizontal = 24.dp, vertical = 40.dp),
                    horizontalAlignment = Alignment.CenterHorizontally
                ) {
                    Text(
                        text = "海拔高程",
                        color = cs.onSurfaceVariant,
                        fontSize = 13.sp,
                        letterSpacing = 1.sp
                    )
                    Spacer(Modifier.height(10.dp))

                    Row(verticalAlignment = Alignment.Bottom) {
                        Text(
                            text = if (telemetry.hasGnssFix && (telemetry.fusedAltM != 0.0 || telemetry.ellipsoidAltM != 0.0)) {
                                String.format(Locale.US, "%.2f", telemetry.fusedAltM)
                            } else {
                                "--.--"
                            },
                            color = cs.primary,
                            fontSize = 68.sp,
                            fontWeight = FontWeight.Bold,
                            fontFamily = FontFamily.Monospace
                        )
                        Spacer(Modifier.width(6.dp))
                        Text(
                            text = "m",
                            color = cs.onSurfaceVariant,
                            fontSize = 24.sp,
                            fontWeight = FontWeight.Medium,
                            modifier = Modifier.padding(bottom = 12.dp)
                        )
                    }

                    Spacer(Modifier.height(12.dp))
                    val accuracyText = if (telemetry.hasGnssFix) {
                        "垂直 ±${String.format(Locale.US, "%.2f", telemetry.fusedVUncertaintyM)} m · 水平 ±${String.format(Locale.US, "%.1f", telemetry.hAccuracyM)} m"
                    } else {
                        "正在等待卫星 3D 定位"
                    }
                    Text(
                        text = accuracyText,
                        color = cs.onSurfaceVariant,
                        fontFamily = FontFamily.Monospace,
                        fontSize = 12.sp
                    )

                    if (activeSession != null) {
                        Spacer(Modifier.height(16.dp))
                        Surface(
                            color = cs.secondaryContainer,
                            shape = CircleShape
                        ) {
                            Text(
                                text = "${activeSession.name} · ${points.size} 点",
                                color = cs.onSecondaryContainer,
                                fontSize = 12.sp,
                                modifier = Modifier.padding(horizontal = 14.dp, vertical = 6.dp)
                            )
                        }
                    }
                }
            }

            // Static Averaging Progress (if running while standing)
            if (staticProgress.isRunning) {
                StaticProgressPill(
                    progress = staticProgress,
                    onCancel = onCancelStaticAverage,
                    modifier = Modifier.fillMaxWidth()
                )
            } else {
                Spacer(Modifier.height(4.dp))
            }

            // Bottom Row: ONLY 2 Buttons (开始移动测绘 + 设置)
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(bottom = 8.dp),
                horizontalArrangement = Arrangement.spacedBy(12.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                Button(
                    onClick = onToggleRecording,
                    shape = CircleShape,
                    colors = ButtonDefaults.buttonColors(
                        containerColor = cs.primary,
                        contentColor = cs.onPrimary
                    ),
                    modifier = Modifier
                        .weight(1f)
                        .height(64.dp)
                ) {
                    Icon(Icons.Default.PlayArrow, contentDescription = null, modifier = Modifier.size(22.dp))
                    Spacer(Modifier.width(8.dp))
                    Text("开始移动测绘", fontSize = 16.sp, fontWeight = FontWeight.Bold)
                }

                FilledTonalButton(
                    onClick = { showSettingsSheet = true },
                    shape = RoundedCornerShape(24.dp),
                    colors = ButtonDefaults.filledTonalButtonColors(
                        containerColor = cs.secondaryContainer,
                        contentColor = cs.onSecondaryContainer
                    ),
                    contentPadding = PaddingValues(horizontal = 18.dp),
                    modifier = Modifier.height(64.dp)
                ) {
                    Icon(Icons.Default.Settings, contentDescription = "设置", modifier = Modifier.size(20.dp))
                    Spacer(Modifier.width(6.dp))
                    Text("设置", fontSize = 14.sp, fontWeight = FontWeight.SemiBold)
                }
            }
        }
    }

    // Settings & Surveying Tools Bottom Sheet (All moved buttons & telemetry details live here)
    if (showSettingsSheet) {
        ModalBottomSheet(
            onDismissRequest = { showSettingsSheet = false },
            sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true),
            containerColor = cs.surfaceContainerLow,
            shape = RoundedCornerShape(topStart = 32.dp, topEnd = 32.dp)
        ) {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .verticalScroll(rememberScrollState())
                    .padding(horizontal = 20.dp)
                    .padding(bottom = 28.dp),
                verticalArrangement = Arrangement.spacedBy(14.dp)
            ) {
                Text("测绘设置与工具", style = MaterialTheme.typography.titleMedium, color = cs.onSurface)

                // Tools moved out of main screen
                FlowRow(
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    FilledTonalButton(
                        onClick = {
                            showSettingsSheet = false
                            onStartStaticAverage()
                        },
                        enabled = !staticProgress.isRunning,
                        shape = CircleShape
                    ) {
                        Icon(Icons.Default.GpsFixed, contentDescription = null, modifier = Modifier.size(16.dp))
                        Spacer(Modifier.width(6.dp))
                        Text("定点平差(${settings.staticAverageDurationSec}s)")
                    }
                    FilledTonalButton(
                        onClick = {
                            showSettingsSheet = false
                            onManualControlPoint()
                        },
                        shape = CircleShape
                    ) {
                        Icon(Icons.Default.AddLocationAlt, contentDescription = null, modifier = Modifier.size(16.dp))
                        Spacer(Modifier.width(6.dp))
                        Text("快速打点")
                    }
                    FilledTonalButton(
                        onClick = {
                            showSettingsSheet = false
                            showCalibrateDialog = true
                        },
                        shape = CircleShape
                    ) {
                        Icon(Icons.Default.Explore, contentDescription = null, modifier = Modifier.size(16.dp))
                        Spacer(Modifier.width(6.dp))
                        Text("高程标定")
                    }
                    FilledTonalButton(
                        onClick = {
                            showSettingsSheet = false
                            showNewSessionDialog = true
                        },
                        shape = CircleShape
                    ) {
                        Icon(Icons.Default.Add, contentDescription = null, modifier = Modifier.size(16.dp))
                        Spacer(Modifier.width(6.dp))
                        Text("新建测区")
                    }
                }

                // Theme Mode (System / Light / Dark)
                Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                    Text("明暗模式", color = cs.onSurfaceVariant, fontSize = 12.sp)
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        ThemeMode.entries.forEach { mode ->
                            FilterChip(
                                selected = settings.themeMode == mode,
                                onClick = { onUpdateSettings { it.copy(themeMode = mode) } },
                                label = { Text(mode.label, fontSize = 12.sp) },
                                shape = CircleShape
                            )
                        }
                    }
                }

                // Color Palette Picker (Monet + Curated Palettes)
                Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                    Text("配色方案", color = cs.onSurfaceVariant, fontSize = 12.sp)
                    FlowRow(
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        verticalArrangement = Arrangement.spacedBy(6.dp)
                    ) {
                        ColorPalette.entries.forEach { palette ->
                            FilterChip(
                                selected = settings.colorPalette == palette,
                                onClick = { onUpdateSettings { it.copy(colorPalette = palette) } },
                                leadingIcon = {
                                    Box(
                                        modifier = Modifier
                                            .size(12.dp)
                                            .clip(CircleShape)
                                            .background(Color(palette.seedColorHex))
                                    )
                                },
                                label = { Text(palette.label, fontSize = 12.sp) },
                                shape = CircleShape
                            )
                        }
                    }
                }

                // Sampling Distance Threshold
                Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                    Text("自动采集步长", color = cs.onSurfaceVariant, fontSize = 12.sp)
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        listOf(1.0, 1.5, 3.0, 5.0).forEach { dist ->
                            FilterChip(
                                selected = settings.minDistanceM == dist,
                                onClick = { onUpdateSettings { it.copy(minDistanceM = dist) } },
                                label = { Text("${dist}m") },
                                shape = CircleShape
                            )
                        }
                    }
                }

                // Vertical Trigger Threshold
                Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                    Text("坡度高差加密 (Δh)", color = cs.onSurfaceVariant, fontSize = 12.sp)
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        listOf(0.15, 0.25, 0.50, 1.0).forEach { dh ->
                            FilterChip(
                                selected = settings.minElevDeltaM == dh,
                                onClick = { onUpdateSettings { it.copy(minElevDeltaM = dh) } },
                                label = { Text("${dh}m") },
                                shape = CircleShape
                            )
                        }
                    }
                }

                // Compact Sensor & Satellite Diagnostics
                Surface(
                    color = cs.surfaceContainer,
                    shape = RoundedCornerShape(20.dp),
                    modifier = Modifier.fillMaxWidth()
                ) {
                    Column(
                        modifier = Modifier.padding(14.dp),
                        verticalArrangement = Arrangement.spacedBy(4.dp)
                    ) {
                        val c = telemetry.constellations
                        Text(
                            text = if (telemetry.hasGnssFix) {
                                "坐标 ${String.format(Locale.US, "%.6f", telemetry.latitude)}°, ${String.format(Locale.US, "%.6f", telemetry.longitude)}°"
                            } else "坐标 等待定位",
                            color = cs.onSurface,
                            fontFamily = FontFamily.Monospace,
                            fontSize = 12.sp
                        )
                        Text(
                            text = "椭球高 ${String.format(Locale.US, "%.2f", telemetry.ellipsoidAltM)}m · 水准面差 ${String.format(Locale.US, "%.2f", telemetry.geoidOffsetM)}m (${telemetry.geoidSource})",
                            color = cs.onSurfaceVariant,
                            fontSize = 11.sp
                        )
                        Text(
                            text = "北斗 ${c.bdsCount} · GPS ${c.gpsCount} · Galileo ${c.galileoCount} · GLONASS ${c.glonassCount} · C/N0 ${String.format(Locale.US, "%.1f", c.avgCn0DbHz)}dBHz",
                            color = cs.onSurfaceVariant,
                            fontSize = 11.sp
                        )
                    }
                }
            }
        }
    }

    if (showCalibrateDialog) {
        var inputElev by remember {
            mutableStateOf(
                if (telemetry.hasGnssFix) String.format(Locale.US, "%.2f", telemetry.fusedAltM) else "100.00"
            )
        }
        AlertDialog(
            onDismissRequest = { showCalibrateDialog = false },
            title = { Text("水准点标定") },
            text = {
                OutlinedTextField(
                    value = inputElev,
                    onValueChange = { inputElev = it },
                    label = { Text("已知海拔 (m)") },
                    keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Decimal),
                    singleLine = true
                )
            },
            confirmButton = {
                Button(onClick = {
                    inputElev.toDoubleOrNull()?.let { onCalibrateBenchmark(it) }
                    showCalibrateDialog = false
                }) { Text("标定") }
            },
            dismissButton = {
                TextButton(onClick = { showCalibrateDialog = false }) { Text("取消") }
            }
        )
    }

    if (showNewSessionDialog) {
        var name by remember { mutableStateOf("") }
        AlertDialog(
            onDismissRequest = { showNewSessionDialog = false },
            title = { Text("新建测区") },
            text = {
                OutlinedTextField(
                    value = name,
                    onValueChange = { name = it },
                    label = { Text("测区名称（可选）") },
                    singleLine = true
                )
            },
            confirmButton = {
                Button(onClick = {
                    onNewSessionAndRecord(name)
                    showNewSessionDialog = false
                }) { Text("创建并开始") }
            },
            dismissButton = {
                TextButton(onClick = { showNewSessionDialog = false }) { Text("取消") }
            }
        )
    }
}

@Composable
private fun StaticProgressPill(
    progress: StaticAverageProgress,
    onCancel: () -> Unit,
    modifier: Modifier = Modifier
) {
    val cs = MaterialTheme.colorScheme
    Surface(
        color = cs.tertiaryContainer,
        shape = RoundedCornerShape(24.dp),
        modifier = modifier
    ) {
        Column(modifier = Modifier.padding(horizontal = 14.dp, vertical = 10.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(
                    text = "定点平差 ${progress.elapsedSec}/${progress.targetSec}s · ${String.format(Locale.US, "%.2f", progress.currentAltM)}m",
                    color = cs.onTertiaryContainer,
                    fontWeight = FontWeight.SemiBold,
                    fontSize = 12.sp
                )
                TextButton(onClick = onCancel, contentPadding = PaddingValues(horizontal = 8.dp, vertical = 0.dp)) {
                    Text("取消", color = cs.error, fontSize = 12.sp)
                }
            }
            LinearProgressIndicator(
                progress = { progress.elapsedSec.toFloat() / progress.targetSec.coerceAtLeast(1) },
                color = cs.tertiary,
                trackColor = cs.surfaceContainerHighest,
                modifier = Modifier.fillMaxWidth()
            )
        }
    }
}
