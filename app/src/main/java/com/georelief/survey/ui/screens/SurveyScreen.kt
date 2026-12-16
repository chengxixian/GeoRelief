package com.georelief.survey.ui.screens

import androidx.compose.foundation.BorderStroke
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
import androidx.compose.material.icons.filled.CheckCircle
import androidx.compose.material.icons.filled.CropSquare
import androidx.compose.material.icons.filled.Explore
import androidx.compose.material.icons.filled.GpsFixed
import androidx.compose.material.icons.filled.Landscape
import androidx.compose.material.icons.filled.MyLocation
import androidx.compose.material.icons.filled.PhotoCamera
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material.icons.filled.Settings
import androidx.compose.material.icons.filled.Stop
import androidx.compose.material.icons.filled.Tune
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
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.georelief.survey.domain.fusion.OrientationMath
import com.georelief.survey.domain.model.AltitudeCalibrationState
import com.georelief.survey.domain.model.ColorPalette
import com.georelief.survey.domain.model.LiveTelemetry
import com.georelief.survey.domain.model.StaticAverageProgress
import com.georelief.survey.domain.model.SurfaceMeasureState
import com.georelief.survey.domain.model.SurfacePatch
import com.georelief.survey.domain.model.SurfacePatchType
import com.georelief.survey.domain.model.SurveyPhoto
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
    photos: List<SurveyPhoto> = emptyList(),
    surfacePatches: List<SurfacePatch>,
    terrain: TerrainModel?,
    isRecording: Boolean,
    staticProgress: StaticAverageProgress,
    calibrationState: AltitudeCalibrationState,
    surfaceMeasureState: SurfaceMeasureState,
    settings: SurveySettings,
    hasLocationPermission: Boolean,
    onRequestPermissions: () -> Unit,
    onToggleRecording: () -> Unit,
    onNewSessionAndRecord: (String?) -> Unit,
    onCalibrateCurrentAltitude: () -> Unit,
    onCancelCalibration: () -> Unit,
    onStartSurfaceMeasure: (SurfacePatchType) -> Unit,
    onCaptureSurfacePoint: () -> Unit,
    onFinishSurfaceMeasure: () -> Unit,
    onCancelSurfaceMeasure: () -> Unit,
    onManualControlPoint: () -> Unit,
    onCapturePhoto: () -> Unit,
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
    var showSurfaceChoiceDialog by remember { mutableStateOf(false) }

    if (isRecording) {
        // FULL-SCREEN LIVE TOPOGRAPHIC CONTOUR PREVIEW
        Box(modifier = modifier.fillMaxSize()) {
            Terrain2DCanvas(
                terrain = terrain,
                points = points,
                liveTelemetry = telemetry,
                isLiveSession = activeSession != null && !activeSession.isSimulated,
                fullScreenMode = true,
                surfacePatches = surfacePatches,
                draftSurfacePoints = surfaceMeasureState.collectedPoints,
                photos = photos,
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

            // Top-right: Minimal Live Altitude + Point/Photo Count + Attitude Pill
            Column(
                horizontalAlignment = Alignment.End,
                verticalArrangement = Arrangement.spacedBy(6.dp),
                modifier = Modifier
                    .align(Alignment.TopEnd)
                    .statusBarsPadding()
                    .padding(16.dp)
            ) {
                Surface(
                    color = cs.surfaceContainerHigh.copy(alpha = 0.90f),
                    shape = CircleShape
                ) {
                    val photoSuffix = if (photos.isNotEmpty()) " · ${photos.size}图" else ""
                    val calibSuffix = if (calibrationState.calibrationCount > 0) {
                        " · 校准${calibrationState.calibrationCount}"
                    } else ""
                    Text(
                        text = "${if (telemetry.hasGnssFix) String.format(Locale.US, "%.2f", telemetry.fusedAltM) else "--"} m · ${points.size}点$photoSuffix$calibSuffix",
                        color = cs.onSurface,
                        fontFamily = FontFamily.Monospace,
                        style = TextStyle(fontFeatureSettings = "tnum"),
                        fontWeight = FontWeight.Bold,
                        fontSize = 13.sp,
                        modifier = Modifier.padding(horizontal = 14.dp, vertical = 9.dp)
                    )
                }

                if (telemetry.cameraOrientationValid) {
                    Surface(
                        color = cs.surfaceContainer.copy(alpha = 0.84f),
                        shape = CircleShape
                    ) {
                        Text(
                            text = "${telemetry.cameraDirectionLabel} · ${OrientationMath.formatPitchSummary(telemetry.cameraPitchDeg)}",
                            color = cs.onSurfaceVariant,
                            fontFamily = FontFamily.Monospace,
                            fontSize = 11.sp,
                            modifier = Modifier.padding(horizontal = 11.dp, vertical = 5.dp)
                        )
                    }
                }
            }

            // Bottom Floating Area: Calibration / Static Progress + Action Bar
            Column(
                modifier = Modifier
                    .align(Alignment.BottomCenter)
                    .fillMaxWidth()
                    .navigationBarsPadding()
                    .padding(horizontal = 16.dp, vertical = 14.dp),
                verticalArrangement = Arrangement.spacedBy(10.dp)
            ) {
                if (calibrationState.isCalibrating) {
                    CalibrationProgressPill(
                        state = calibrationState,
                        telemetry = telemetry,
                        onCancel = onCancelCalibration,
                        modifier = Modifier.fillMaxWidth()
                    )
                }

                if (staticProgress.isRunning) {
                    StaticProgressPill(
                        progress = staticProgress,
                        onCancel = onCancelStaticAverage,
                        modifier = Modifier.fillMaxWidth()
                    )
                }

                if (surfaceMeasureState.isActive) {
                    SurfaceMeasureBar(
                        state = surfaceMeasureState,
                        onCapturePoint = onCaptureSurfacePoint,
                        onFinish = onFinishSurfaceMeasure,
                        onCancel = onCancelSurfaceMeasure,
                        modifier = Modifier.fillMaxWidth()
                    )
                } else {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(10.dp),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        // Mid-survey Satellite + Barometer Altitude Calibration Button
                        Button(
                            onClick = onCalibrateCurrentAltitude,
                            enabled = !calibrationState.isCalibrating,
                            shape = CircleShape,
                            colors = ButtonDefaults.buttonColors(
                                containerColor = cs.primary.copy(alpha = 0.94f),
                                contentColor = cs.onPrimary
                            ),
                            contentPadding = PaddingValues(horizontal = 14.dp, vertical = 12.dp),
                            modifier = Modifier
                                .weight(1f)
                                .height(54.dp)
                        ) {
                            Icon(Icons.Default.MyLocation, contentDescription = null, modifier = Modifier.size(18.dp))
                            Spacer(Modifier.width(6.dp))
                            Text("校准当前高度", fontWeight = FontWeight.Bold, fontSize = 13.sp)
                        }

                        // Flat Ground / Slope Quick Measure Trigger
                        FilledTonalButton(
                            onClick = { showSurfaceChoiceDialog = true },
                            shape = CircleShape,
                            colors = ButtonDefaults.filledTonalButtonColors(
                                containerColor = cs.tertiaryContainer.copy(alpha = 0.94f),
                                contentColor = cs.onTertiaryContainer
                            ),
                            contentPadding = PaddingValues(horizontal = 14.dp, vertical = 12.dp),
                            modifier = Modifier.height(54.dp)
                        ) {
                            Icon(Icons.Default.Landscape, contentDescription = null, modifier = Modifier.size(18.dp))
                            Spacer(Modifier.width(5.dp))
                            Text("平地/坡面", fontWeight = FontWeight.SemiBold, fontSize = 13.sp)
                        }

                        // Camera Capture Trigger (Records numbered photo with software coords & 3D orientation)
                        FilledTonalIconButton(
                            onClick = onCapturePhoto,
                            shape = CircleShape,
                            colors = IconButtonDefaults.filledTonalIconButtonColors(
                                containerColor = cs.primaryContainer.copy(alpha = 0.94f),
                                contentColor = cs.onPrimaryContainer
                            ),
                            modifier = Modifier.size(54.dp)
                        ) {
                            Icon(Icons.Default.PhotoCamera, contentDescription = "拍照定位")
                        }

                        // Compact Settings Trigger
                        FilledTonalIconButton(
                            onClick = { showSettingsSheet = true },
                            shape = RoundedCornerShape(20.dp),
                            colors = IconButtonDefaults.filledTonalIconButtonColors(
                                containerColor = cs.secondaryContainer.copy(alpha = 0.92f),
                                contentColor = cs.onSecondaryContainer
                            ),
                            modifier = Modifier.size(54.dp)
                        ) {
                            Icon(Icons.Default.Settings, contentDescription = "设置")
                        }
                    }
                }
            }
        }
    } else {
        // STANDBY HERO SCREEN: Big Elevation + Calibration Status + Bottom Controls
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
                        val statusLabel = if (!telemetry.hasValidAltitude) "搜星中" else telemetry.fixQuality.label
                        Text(
                            text = "$statusLabel · 参与定位 ${telemetry.constellations.usedInFix} / 可见 ${telemetry.constellations.totalVisible}星$baroText",
                            color = cs.onSurfaceVariant,
                            fontSize = 12.sp
                        )
                    }
                }

                Row(
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    if (!hasLocationPermission) {
                        FilledTonalButton(
                            onClick = onRequestPermissions,
                            shape = CircleShape,
                            contentPadding = PaddingValues(horizontal = 14.dp, vertical = 6.dp)
                        ) {
                            Text("授权定位", fontSize = 12.sp)
                        }
                    }
                    FilledTonalIconButton(
                        onClick = onCapturePhoto,
                        shape = CircleShape,
                        colors = IconButtonDefaults.filledTonalIconButtonColors(
                            containerColor = cs.secondaryContainer,
                            contentColor = cs.onSecondaryContainer
                        ),
                        modifier = Modifier.size(38.dp)
                    ) {
                        Icon(Icons.Default.PhotoCamera, contentDescription = "拍照定位", modifier = Modifier.size(18.dp))
                    }
                }
            }

            // Center Hero Elevation Card (Big Altitude Number + Calibration Status)
            Surface(
                color = cs.surfaceContainerLow,
                shape = RoundedCornerShape(36.dp),
                border = BorderStroke(1.dp, cs.outlineVariant.copy(alpha = 0.28f)),
                modifier = Modifier.fillMaxWidth()
            ) {
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(horizontal = 24.dp, vertical = 34.dp),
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
                            style = TextStyle(fontFeatureSettings = "tnum"),
                            fontSize = 66.sp,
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

                    Spacer(Modifier.height(10.dp))
                    val accuracyText = when {
                        telemetry.hasValidAltitude ->
                            "垂直 ±${String.format(Locale.US, "%.2f", telemetry.fusedVUncertaintyM)} m · 水平 ±${String.format(Locale.US, "%.1f", telemetry.hAccuracyM)} m"
                        telemetry.baroAvailable ->
                            "气压传感器就绪 · 等待卫星 3D 定位"
                        else ->
                            "正在等待卫星 3D 定位"
                    }
                    Text(
                        text = accuracyText,
                        color = cs.onSurfaceVariant,
                        fontFamily = FontFamily.Monospace,
                        fontSize = 12.sp
                    )

                    Spacer(Modifier.height(14.dp))

                    // Altitude Calibration Status Pill
                    Surface(
                        color = if (calibrationState.isCalibrated) cs.primaryContainer else cs.tertiaryContainer,
                        shape = CircleShape
                    ) {
                        Row(
                            modifier = Modifier.padding(horizontal = 14.dp, vertical = 7.dp),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(6.dp)
                        ) {
                            Icon(
                                imageVector = if (calibrationState.isCalibrated) Icons.Default.CheckCircle else Icons.Default.Tune,
                                contentDescription = null,
                                tint = if (calibrationState.isCalibrated) cs.onPrimaryContainer else cs.onTertiaryContainer,
                                modifier = Modifier.size(14.dp)
                            )
                            val calibLabel = if (calibrationState.isCalibrated) {
                                val calAlt = calibrationState.calibratedAltM ?: telemetry.fusedAltM
                                val baroTag = if (calibrationState.usedBarometer) "卫星+气压已校准" else "卫星已校准"
                                "$baroTag · ${String.format(Locale.US, "%.2f", calAlt)}m"
                            } else {
                                "待校准 · 测绘前将用卫星+气压锁定海拔"
                            }
                            Text(
                                text = calibLabel,
                                color = if (calibrationState.isCalibrated) cs.onPrimaryContainer else cs.onTertiaryContainer,
                                fontSize = 11.sp,
                                maxLines = 1,
                                fontWeight = FontWeight.Medium
                            )
                        }
                    }

                    if (activeSession != null) {
                        Spacer(Modifier.height(12.dp))
                        Surface(
                            color = cs.secondaryContainer,
                            shape = CircleShape
                        ) {
                            val patchSuffix = if (surfacePatches.isNotEmpty()) " · ${surfacePatches.size}面片" else ""
                            val photoSuffix = if (photos.isNotEmpty()) " · ${photos.size}图" else ""
                            Text(
                                text = "${activeSession.name} · ${points.size} 点$photoSuffix$patchSuffix",
                                color = cs.onSecondaryContainer,
                                fontSize = 12.sp,
                                modifier = Modifier.padding(horizontal = 14.dp, vertical = 6.dp)
                            )
                        }
                    }

                    if (telemetry.cameraOrientationValid) {
                        Spacer(Modifier.height(10.dp))
                        Surface(
                            color = cs.surfaceContainerHigh.copy(alpha = 0.72f),
                            shape = CircleShape
                        ) {
                            Row(
                                modifier = Modifier.padding(horizontal = 12.dp, vertical = 5.dp),
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(5.dp)
                            ) {
                                Icon(
                                    Icons.Default.Explore,
                                    contentDescription = null,
                                    tint = cs.primary,
                                    modifier = Modifier.size(13.dp)
                                )
                                Text(
                                    text = "${telemetry.cameraDirectionLabel} · ${OrientationMath.formatPitchSummary(telemetry.cameraPitchDeg)}",
                                    color = cs.onSurfaceVariant,
                                    fontFamily = FontFamily.Monospace,
                                    fontSize = 11.sp,
                                    maxLines = 1
                                )
                            }
                        }
                    }
                }
            }

            // Active Progress Bars (Calibration / Static Average / Surface Measure)
            Column(
                modifier = Modifier.fillMaxWidth(),
                verticalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                if (calibrationState.isCalibrating) {
                    CalibrationProgressPill(
                        state = calibrationState,
                        telemetry = telemetry,
                        onCancel = onCancelCalibration,
                        modifier = Modifier.fillMaxWidth()
                    )
                }
                if (staticProgress.isRunning) {
                    StaticProgressPill(
                        progress = staticProgress,
                        onCancel = onCancelStaticAverage,
                        modifier = Modifier.fillMaxWidth()
                    )
                }
                if (surfaceMeasureState.isActive) {
                    SurfaceMeasureBar(
                        state = surfaceMeasureState,
                        onCapturePoint = onCaptureSurfacePoint,
                        onFinish = onFinishSurfaceMeasure,
                        onCancel = onCancelSurfaceMeasure,
                        modifier = Modifier.fillMaxWidth()
                    )
                }
            }

            // Bottom Action Area: Calibrate Current Altitude + Start Moving Survey + Settings
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(bottom = 8.dp),
                verticalArrangement = Arrangement.spacedBy(10.dp)
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(10.dp)
                ) {
                    FilledTonalButton(
                        onClick = onCalibrateCurrentAltitude,
                        enabled = !calibrationState.isCalibrating,
                        shape = CircleShape,
                        colors = ButtonDefaults.filledTonalButtonColors(
                            containerColor = cs.tertiaryContainer,
                            contentColor = cs.onTertiaryContainer
                        ),
                        modifier = Modifier
                            .weight(1f)
                            .height(48.dp)
                    ) {
                        Icon(Icons.Default.MyLocation, contentDescription = null, modifier = Modifier.size(18.dp))
                        Spacer(Modifier.width(6.dp))
                        Text("校准当前高度", fontSize = 13.sp, fontWeight = FontWeight.SemiBold)
                    }

                    FilledTonalButton(
                        onClick = { showSurfaceChoiceDialog = true },
                        shape = CircleShape,
                        colors = ButtonDefaults.filledTonalButtonColors(
                            containerColor = cs.secondaryContainer,
                            contentColor = cs.onSecondaryContainer
                        ),
                        modifier = Modifier.height(48.dp)
                    ) {
                        Icon(Icons.Default.Landscape, contentDescription = null, modifier = Modifier.size(18.dp))
                        Spacer(Modifier.width(6.dp))
                        Text("平地/坡面", fontSize = 13.sp, fontWeight = FontWeight.SemiBold)
                    }
                }

                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(12.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Button(
                        onClick = onToggleRecording,
                        enabled = !calibrationState.isCalibrating,
                        shape = CircleShape,
                        colors = ButtonDefaults.buttonColors(
                            containerColor = cs.primary,
                            contentColor = cs.onPrimary
                        ),
                        modifier = Modifier
                            .weight(1f)
                            .height(62.dp)
                    ) {
                        Icon(Icons.Default.PlayArrow, contentDescription = null, modifier = Modifier.size(22.dp))
                        Spacer(Modifier.width(8.dp))
                        Text(
                            text = if (calibrationState.isCalibrated) "开始移动测绘" else "校准并开始测绘",
                            fontSize = 16.sp,
                            fontWeight = FontWeight.Bold
                        )
                    }

                    FilledTonalButton(
                        onClick = { showSettingsSheet = true },
                        shape = RoundedCornerShape(24.dp),
                        colors = ButtonDefaults.filledTonalButtonColors(
                            containerColor = cs.secondaryContainer,
                            contentColor = cs.onSecondaryContainer
                        ),
                        contentPadding = PaddingValues(horizontal = 18.dp),
                        modifier = Modifier.height(62.dp)
                    ) {
                        Icon(Icons.Default.Settings, contentDescription = "设置", modifier = Modifier.size(20.dp))
                        Spacer(Modifier.width(6.dp))
                        Text("设置", fontSize = 14.sp, fontWeight = FontWeight.SemiBold)
                    }
                }
            }
        }
    }

    // Settings & Surveying Tools Bottom Sheet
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

                FlowRow(
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    FilledTonalButton(
                        onClick = {
                            showSettingsSheet = false
                            onCalibrateCurrentAltitude()
                        },
                        enabled = !calibrationState.isCalibrating,
                        shape = CircleShape
                    ) {
                        Icon(Icons.Default.MyLocation, contentDescription = null, modifier = Modifier.size(16.dp))
                        Spacer(Modifier.width(6.dp))
                        Text("校准当前高度")
                    }
                    FilledTonalButton(
                        onClick = {
                            showSettingsSheet = false
                            onStartSurfaceMeasure(SurfacePatchType.FLAT)
                        },
                        shape = CircleShape
                    ) {
                        Icon(Icons.Default.CropSquare, contentDescription = null, modifier = Modifier.size(16.dp))
                        Spacer(Modifier.width(6.dp))
                        Text("测平地(≥3点)")
                    }
                    FilledTonalButton(
                        onClick = {
                            showSettingsSheet = false
                            onStartSurfaceMeasure(SurfacePatchType.SLOPE)
                        },
                        shape = CircleShape
                    ) {
                        Icon(Icons.Default.Landscape, contentDescription = null, modifier = Modifier.size(16.dp))
                        Spacer(Modifier.width(6.dp))
                        Text("测坡面(≥3点)")
                    }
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
                            onCapturePhoto()
                        },
                        shape = CircleShape
                    ) {
                        Icon(Icons.Default.PhotoCamera, contentDescription = null, modifier = Modifier.size(16.dp))
                        Spacer(Modifier.width(6.dp))
                        Text("相机拍照定位")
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
                        Text("已知水准点标定")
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
                            text = "气压偏置 ${String.format(Locale.US, "%+.2f", telemetry.baroBiasM)}m · 校准次数 ${calibrationState.calibrationCount}",
                            color = cs.onSurfaceVariant,
                            fontSize = 11.sp
                        )
                        Text(
                            text = "北斗 ${c.bdsCount} · GPS ${c.gpsCount} · Galileo ${c.galileoCount} · GLONASS ${c.glonassCount} · C/N0 ${String.format(Locale.US, "%.1f", c.avgCn0DbHz)}dBHz${if (c.hasDualFrequency) " · 双频" else ""}",
                            color = cs.onSurfaceVariant,
                            fontSize = 11.sp
                        )
                        if (telemetry.cameraOrientationValid) {
                            Text(
                                text = "姿态: ${telemetry.cameraDirectionLabel} (${String.format(Locale.US, "%.1f", telemetry.cameraAzimuthDeg)}°) · ${OrientationMath.formatPitchSummary(telemetry.cameraPitchDeg)} · 横滚 ${String.format(Locale.US, "%+.1f", telemetry.cameraRollDeg)}°",
                                color = cs.onSurfaceVariant,
                                fontSize = 11.sp
                            )
                        }
                    }
                }
            }
        }
    }

    if (showSurfaceChoiceDialog) {
        AlertDialog(
            onDismissRequest = { showSurfaceChoiceDialog = false },
            title = { Text("平地 / 坡面现场测绘") },
            text = {
                Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Text(
                        text = "选择地形类型后，依次测量 3 个以上边界点即可自动拟合生成；也可前往「二维」页从已测点中选取 3 个以上点生成。",
                        fontSize = 13.sp,
                        color = cs.onSurfaceVariant
                    )
                    Button(
                        onClick = {
                            showSurfaceChoiceDialog = false
                            onStartSurfaceMeasure(SurfacePatchType.FLAT)
                        },
                        shape = CircleShape,
                        modifier = Modifier.fillMaxWidth()
                    ) {
                        Icon(Icons.Default.CropSquare, contentDescription = null, modifier = Modifier.size(18.dp))
                        Spacer(Modifier.width(8.dp))
                        Text("测量平地（≥3 个点）")
                    }
                    FilledTonalButton(
                        onClick = {
                            showSurfaceChoiceDialog = false
                            onStartSurfaceMeasure(SurfacePatchType.SLOPE)
                        },
                        shape = CircleShape,
                        modifier = Modifier.fillMaxWidth()
                    ) {
                        Icon(Icons.Default.Landscape, contentDescription = null, modifier = Modifier.size(18.dp))
                        Spacer(Modifier.width(8.dp))
                        Text("测量坡面（≥3 个点）")
                    }
                }
            },
            confirmButton = {},
            dismissButton = {
                TextButton(onClick = { showSurfaceChoiceDialog = false }) { Text("取消") }
            }
        )
    }

    if (showCalibrateDialog) {
        var inputElev by remember {
            mutableStateOf(
                if (telemetry.hasGnssFix) String.format(Locale.US, "%.2f", telemetry.fusedAltM) else "100.00"
            )
        }
        AlertDialog(
            onDismissRequest = { showCalibrateDialog = false },
            title = { Text("已知水准点标定") },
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
private fun CalibrationProgressPill(
    state: AltitudeCalibrationState,
    telemetry: LiveTelemetry,
    onCancel: () -> Unit,
    modifier: Modifier = Modifier
) {
    val cs = MaterialTheme.colorScheme
    Surface(
        color = cs.primaryContainer,
        shape = RoundedCornerShape(24.dp),
        modifier = modifier
    ) {
        Column(modifier = Modifier.padding(horizontal = 14.dp, vertical = 10.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                val estText = state.liveEstimateAltM?.let { String.format(Locale.US, "%.2f", it) } ?: "--"
                val baroPart = telemetry.pressureHpa?.let { " · ${String.format(Locale.US, "%.1f", it)}hPa" } ?: ""
                Text(
                    text = if (state.waitingForFix) {
                        "等待卫星 3D 定位 ${state.elapsedSec}/${state.targetSec}s · 参与定位 ${telemetry.constellations.usedInFix} / 可见 ${telemetry.constellations.totalVisible}"
                    } else {
                        "卫星+气压校准海拔 ${state.elapsedSec}/${state.targetSec}s · 海拔 ${estText}m$baroPart"
                    },
                    color = cs.onPrimaryContainer,
                    fontWeight = FontWeight.SemiBold,
                    fontSize = 12.sp
                )
                TextButton(onClick = onCancel, contentPadding = PaddingValues(horizontal = 8.dp, vertical = 0.dp)) {
                    Text("取消", color = cs.error, fontSize = 12.sp)
                }
            }
            Text(
                text = if (state.waitingForFix) {
                    "请到室外开阔处并保持设备静止；拿到 3D 定位后会自动开始 5 秒采样"
                } else {
                    "请保持静止 · 卫星 ${state.gnssSampleCount} 帧 / 气压 ${state.baroSampleCount} 帧"
                },
                color = cs.onPrimaryContainer.copy(alpha = 0.8f),
                fontSize = 11.sp
            )
            Spacer(Modifier.height(6.dp))
            LinearProgressIndicator(
                progress = { state.elapsedSec.toFloat() / state.targetSec.coerceAtLeast(1) },
                color = cs.primary,
                trackColor = cs.surfaceContainerHighest,
                modifier = Modifier.fillMaxWidth()
            )
        }
    }
}

@Composable
private fun SurfaceMeasureBar(
    state: SurfaceMeasureState,
    onCapturePoint: () -> Unit,
    onFinish: () -> Unit,
    onCancel: () -> Unit,
    modifier: Modifier = Modifier
) {
    val cs = MaterialTheme.colorScheme
    val count = state.collectedPoints.size
    Surface(
        color = cs.surfaceContainerHigh.copy(alpha = 0.96f),
        shape = RoundedCornerShape(24.dp),
        modifier = modifier
    ) {
        Column(
            modifier = Modifier.padding(horizontal = 14.dp, vertical = 12.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(
                    text = "${state.type.label}采点模式 · 已采 $count 个点（需 ≥3）",
                    color = cs.onSurface,
                    fontWeight = FontWeight.Bold,
                    fontSize = 13.sp
                )
                TextButton(onClick = onCancel, contentPadding = PaddingValues(horizontal = 8.dp, vertical = 0.dp)) {
                    Text("取消", color = cs.error, fontSize = 12.sp)
                }
            }
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                FilledTonalButton(
                    onClick = onCapturePoint,
                    shape = CircleShape,
                    modifier = Modifier.weight(1f)
                ) {
                    Icon(Icons.Default.AddLocationAlt, contentDescription = null, modifier = Modifier.size(16.dp))
                    Spacer(Modifier.width(5.dp))
                    Text("采当前点", fontSize = 13.sp, fontWeight = FontWeight.SemiBold)
                }
                Button(
                    onClick = onFinish,
                    enabled = count >= 3,
                    shape = CircleShape,
                    modifier = Modifier.weight(1f)
                ) {
                    Icon(Icons.Default.CheckCircle, contentDescription = null, modifier = Modifier.size(16.dp))
                    Spacer(Modifier.width(5.dp))
                    Text("生成${state.type.label}", fontSize = 13.sp, fontWeight = FontWeight.Bold)
                }
            }
        }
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
