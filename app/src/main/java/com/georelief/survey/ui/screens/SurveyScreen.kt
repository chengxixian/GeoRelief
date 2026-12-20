package com.georelief.survey.ui.screens

import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.expandVertically
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.scaleIn
import androidx.compose.animation.scaleOut
import androidx.compose.animation.shrinkVertically
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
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
import androidx.compose.material.icons.filled.Navigation
import androidx.compose.material.icons.filled.PhotoCamera
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material.icons.filled.Settings
import androidx.compose.material.icons.filled.Stop
import androidx.compose.material.icons.filled.Tune
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Badge
import androidx.compose.material3.BadgedBox
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.FilledTonalIconButton
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButtonDefaults
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.VerticalDivider
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawWithCache
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.georelief.survey.domain.fusion.OrientationMath
import com.georelief.survey.domain.model.AltitudeCalibrationState
import com.georelief.survey.domain.model.CameraAttitudeState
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
import com.georelief.survey.ui.components.PulsingBeacon
import com.georelief.survey.ui.components.RollingCountText
import com.georelief.survey.ui.components.RotatingCompassIcon
import com.georelief.survey.ui.components.Terrain2DCanvas
import com.georelief.survey.ui.components.pressScale
import com.georelief.survey.ui.theme.GeoMotion
import kotlinx.coroutines.flow.StateFlow
import java.util.Locale

@OptIn(ExperimentalMaterial3Api::class, ExperimentalLayoutApi::class)
@Composable
fun SurveyScreen(
    telemetryFlow: StateFlow<LiveTelemetry>,
    orientationFlow: StateFlow<CameraAttitudeState>,
    activeSession: SurveySession?,
    points: List<SurveyPoint>,
    photos: List<SurveyPhoto> = emptyList(),
    surfacePatches: List<SurfacePatch>,
    terrain: TerrainModel?,
    isRecording: Boolean,
    isActive: Boolean = true,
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

    val settingsGearRotation by animateFloatAsState(
        targetValue = if (showSettingsSheet) 65f else 0f,
        animationSpec = GeoMotion.pop(),
        label = "gearRotate"
    )

    AnimatedContent(
        targetState = isRecording,
        transitionSpec = {
            (fadeIn(GeoMotion.fade()) + scaleIn(initialScale = 0.965f, animationSpec = GeoMotion.page())) togetherWith
                (fadeOut(GeoMotion.fade()) + scaleOut(targetScale = 0.975f, animationSpec = GeoMotion.page()))
        },
        label = "surveyModeSwitch",
        modifier = modifier.fillMaxSize()
    ) { recording ->
        if (recording) {
            // FULL-SCREEN LIVE TOPOGRAPHIC CONTOUR PREVIEW
            Box(modifier = Modifier.fillMaxSize()) {
                Terrain2DCanvas(
                    terrain = terrain,
                    points = points,
                    telemetryFlow = telemetryFlow,
                    orientationFlow = orientationFlow,
                    isLiveSession = activeSession != null && !activeSession.isSimulated,
                    isActive = isActive,
                    fullScreenMode = true,
                    surfacePatches = surfacePatches,
                    draftSurfacePoints = surfaceMeasureState.collectedPoints,
                    photos = photos,
                    modifier = Modifier.fillMaxSize()
                )

                // Top-left: End Survey Button with live pulsing REC beacon
                Button(
                    onClick = onToggleRecording,
                    shape = CircleShape,
                    colors = ButtonDefaults.buttonColors(
                        containerColor = cs.errorContainer.copy(alpha = 0.94f),
                        contentColor = cs.onErrorContainer
                    ),
                    contentPadding = PaddingValues(horizontal = 14.dp, vertical = 10.dp),
                    modifier = Modifier
                        .align(Alignment.TopStart)
                        .statusBarsPadding()
                        .padding(14.dp)
                        .pressScale()
                ) {
                    PulsingBeacon(
                        color = cs.error,
                        active = isActive,
                        coreSize = 7.dp,
                        ringSize = 16.dp
                    )
                    Spacer(Modifier.width(6.dp))
                    Icon(Icons.Default.Stop, contentDescription = null, modifier = Modifier.size(17.dp))
                    Spacer(Modifier.width(4.dp))
                    Text("结束测绘", fontWeight = FontWeight.Bold, fontSize = 13.sp, maxLines = 1)
                }

                // Top-right: Scoped Live Altitude + Stats + Attitude HUD (isolated from map Canvas!)
                FullscreenTelemetryHud(
                    telemetryFlow = telemetryFlow,
                    orientationFlow = orientationFlow,
                    isActive = isActive,
                    pointCount = points.size,
                    photoCount = photos.size,
                    calibrationCount = calibrationState.calibrationCount,
                    modifier = Modifier
                        .align(Alignment.TopEnd)
                        .statusBarsPadding()
                        .padding(14.dp)
                )

                // Bottom Floating Area: Progress Banners + Action Dock
                Column(
                    modifier = Modifier
                        .align(Alignment.BottomCenter)
                        .fillMaxWidth()
                        .navigationBarsPadding()
                        .padding(horizontal = 14.dp, vertical = 14.dp),
                    verticalArrangement = Arrangement.spacedBy(10.dp)
                ) {
                    AnimatedVisibility(
                        visible = calibrationState.isCalibrating,
                        enter = expandVertically(GeoMotion.pop()) + fadeIn(GeoMotion.fade()),
                        exit = shrinkVertically(GeoMotion.snappy()) + fadeOut(GeoMotion.fade())
                    ) {
                        CalibrationProgressPill(
                            state = calibrationState,
                            telemetryFlow = telemetryFlow,
                            onCancel = onCancelCalibration,
                            modifier = Modifier.fillMaxWidth()
                        )
                    }

                    AnimatedVisibility(
                        visible = staticProgress.isRunning,
                        enter = expandVertically(GeoMotion.pop()) + fadeIn(GeoMotion.fade()),
                        exit = shrinkVertically(GeoMotion.snappy()) + fadeOut(GeoMotion.fade())
                    ) {
                        StaticProgressPill(
                            progress = staticProgress,
                            onCancel = onCancelStaticAverage,
                            modifier = Modifier.fillMaxWidth()
                        )
                    }

                    AnimatedContent(
                        targetState = surfaceMeasureState.isActive,
                        transitionSpec = {
                            (fadeIn(GeoMotion.fade()) + scaleIn(initialScale = 0.96f, animationSpec = GeoMotion.pop())) togetherWith
                                (fadeOut(GeoMotion.fade()) + scaleOut(targetScale = 0.96f, animationSpec = GeoMotion.snappy()))
                        },
                        label = "fullscreenBottomDock"
                    ) { measuringSurface ->
                        if (measuringSurface) {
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
                                horizontalArrangement = Arrangement.spacedBy(9.dp),
                                verticalAlignment = Alignment.CenterVertically
                            ) {
                                Button(
                                    onClick = onCalibrateCurrentAltitude,
                                    enabled = !calibrationState.isCalibrating,
                                    shape = CircleShape,
                                    colors = ButtonDefaults.buttonColors(
                                        containerColor = cs.primary.copy(alpha = 0.95f),
                                        contentColor = cs.onPrimary
                                    ),
                                    contentPadding = PaddingValues(horizontal = 14.dp, vertical = 12.dp),
                                    modifier = Modifier
                                        .weight(1f)
                                        .height(54.dp)
                                        .pressScale(enabled = !calibrationState.isCalibrating)
                                ) {
                                    Icon(Icons.Default.MyLocation, contentDescription = null, modifier = Modifier.size(18.dp))
                                    Spacer(Modifier.width(6.dp))
                                    Text("校准高度", fontWeight = FontWeight.Bold, fontSize = 13.sp, maxLines = 1)
                                }

                                FilledTonalButton(
                                    onClick = { showSurfaceChoiceDialog = true },
                                    shape = CircleShape,
                                    colors = ButtonDefaults.filledTonalButtonColors(
                                        containerColor = cs.tertiaryContainer.copy(alpha = 0.94f),
                                        contentColor = cs.onTertiaryContainer
                                    ),
                                    contentPadding = PaddingValues(horizontal = 14.dp, vertical = 12.dp),
                                    modifier = Modifier
                                        .height(54.dp)
                                        .pressScale()
                                ) {
                                    Icon(Icons.Default.Landscape, contentDescription = null, modifier = Modifier.size(18.dp))
                                    Spacer(Modifier.width(5.dp))
                                    Text("平地/坡面", fontWeight = FontWeight.SemiBold, fontSize = 13.sp, maxLines = 1)
                                }

                                BadgedBox(
                                    badge = {
                                        if (photos.isNotEmpty()) {
                                            Badge(
                                                containerColor = cs.primary,
                                                contentColor = cs.onPrimary
                                            ) {
                                                Text(photos.size.toString(), fontSize = 10.sp)
                                            }
                                        }
                                    }
                                ) {
                                    FilledTonalIconButton(
                                        onClick = onCapturePhoto,
                                        shape = CircleShape,
                                        colors = IconButtonDefaults.filledTonalIconButtonColors(
                                            containerColor = cs.primaryContainer.copy(alpha = 0.94f),
                                            contentColor = cs.onPrimaryContainer
                                        ),
                                        modifier = Modifier
                                            .size(54.dp)
                                            .pressScale()
                                    ) {
                                        Icon(Icons.Default.PhotoCamera, contentDescription = "拍照定位")
                                    }
                                }

                                FilledTonalIconButton(
                                    onClick = { showSettingsSheet = true },
                                    shape = RoundedCornerShape(20.dp),
                                    colors = IconButtonDefaults.filledTonalIconButtonColors(
                                        containerColor = cs.secondaryContainer.copy(alpha = 0.92f),
                                        contentColor = cs.onSecondaryContainer
                                    ),
                                    modifier = Modifier
                                        .size(54.dp)
                                        .pressScale()
                                ) {
                                    Icon(
                                        Icons.Default.Settings,
                                        contentDescription = "设置",
                                        modifier = Modifier.graphicsLayer { rotationZ = settingsGearRotation }
                                    )
                                }
                            }
                        }
                    }
                }
            }
        } else {
            // STANDBY HERO SCREEN: Balanced Layout + Topographic Hero Card + Ergonomic Bottom Controls
            Column(
                modifier = Modifier
                    .fillMaxSize()
                    .statusBarsPadding()
                    .padding(horizontal = 18.dp, vertical = 12.dp),
                verticalArrangement = Arrangement.spacedBy(12.dp),
                horizontalAlignment = Alignment.CenterHorizontally
            ) {
                // 1. Top Status Bar (isolated telemetry read)
                StandbyTopStatusBar(
                    telemetryFlow = telemetryFlow,
                    isActive = isActive,
                    hasLocationPermission = hasLocationPermission,
                    photoCount = photos.size,
                    onRequestPermissions = onRequestPermissions,
                    onCapturePhoto = onCapturePhoto
                )

                // 2. Centered Scroll-Safe Hero Elevation Card + Live Progress Slot
                Column(
                    modifier = Modifier
                        .weight(1f)
                        .fillMaxWidth()
                        .verticalScroll(rememberScrollState()),
                    verticalArrangement = Arrangement.Center,
                    horizontalAlignment = Alignment.CenterHorizontally
                ) {
                    HeroElevationCard(
                        telemetryFlow = telemetryFlow,
                        orientationFlow = orientationFlow,
                        isActive = isActive,
                        calibrationState = calibrationState,
                        activeSession = activeSession,
                        pointCount = points.size,
                        photoCount = photos.size,
                        patchCount = surfacePatches.size,
                        onTapCalibrate = onCalibrateCurrentAltitude
                    )

                    AnimatedVisibility(
                        visible = calibrationState.isCalibrating,
                        enter = expandVertically(GeoMotion.pop()) + fadeIn(GeoMotion.fade()),
                        exit = shrinkVertically(GeoMotion.snappy()) + fadeOut(GeoMotion.fade()),
                        modifier = Modifier.padding(top = 12.dp)
                    ) {
                        CalibrationProgressPill(
                            state = calibrationState,
                            telemetryFlow = telemetryFlow,
                            onCancel = onCancelCalibration,
                            modifier = Modifier.fillMaxWidth()
                        )
                    }

                    AnimatedVisibility(
                        visible = staticProgress.isRunning,
                        enter = expandVertically(GeoMotion.pop()) + fadeIn(GeoMotion.fade()),
                        exit = shrinkVertically(GeoMotion.snappy()) + fadeOut(GeoMotion.fade()),
                        modifier = Modifier.padding(top = 12.dp)
                    ) {
                        StaticProgressPill(
                            progress = staticProgress,
                            onCancel = onCancelStaticAverage,
                            modifier = Modifier.fillMaxWidth()
                        )
                    }

                    AnimatedVisibility(
                        visible = surfaceMeasureState.isActive,
                        enter = expandVertically(GeoMotion.pop()) + fadeIn(GeoMotion.fade()),
                        exit = shrinkVertically(GeoMotion.snappy()) + fadeOut(GeoMotion.fade()),
                        modifier = Modifier.padding(top = 12.dp)
                    ) {
                        SurfaceMeasureBar(
                            state = surfaceMeasureState,
                            onCapturePoint = onCaptureSurfacePoint,
                            onFinish = onFinishSurfaceMeasure,
                            onCancel = onCancelSurfaceMeasure,
                            modifier = Modifier.fillMaxWidth()
                        )
                    }
                }

                // 3. Ergonomic Bottom Action Deck
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(bottom = 6.dp),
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
                            contentPadding = PaddingValues(horizontal = 14.dp, vertical = 10.dp),
                            modifier = Modifier
                                .weight(1f)
                                .height(48.dp)
                                .pressScale(enabled = !calibrationState.isCalibrating)
                        ) {
                            Icon(Icons.Default.MyLocation, contentDescription = null, modifier = Modifier.size(18.dp))
                            Spacer(Modifier.width(6.dp))
                            Text("校准当前高度", fontSize = 13.sp, fontWeight = FontWeight.SemiBold, maxLines = 1)
                        }

                        FilledTonalButton(
                            onClick = { showSurfaceChoiceDialog = true },
                            shape = CircleShape,
                            colors = ButtonDefaults.filledTonalButtonColors(
                                containerColor = cs.secondaryContainer,
                                contentColor = cs.onSecondaryContainer
                            ),
                            contentPadding = PaddingValues(horizontal = 16.dp, vertical = 10.dp),
                            modifier = Modifier
                                .height(48.dp)
                                .pressScale()
                        ) {
                            Icon(Icons.Default.Landscape, contentDescription = null, modifier = Modifier.size(18.dp))
                            Spacer(Modifier.width(6.dp))
                            Text("平地/坡面", fontSize = 13.sp, fontWeight = FontWeight.SemiBold, maxLines = 1)
                        }
                    }

                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(10.dp),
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
                                .height(60.dp)
                                .pressScale(enabled = !calibrationState.isCalibrating)
                        ) {
                            AnimatedContent(
                                targetState = calibrationState.isCalibrated,
                                transitionSpec = { fadeIn(GeoMotion.fade()) togetherWith fadeOut(GeoMotion.fade()) },
                                label = "startCtaLabel"
                            ) { calibrated ->
                                Row(verticalAlignment = Alignment.CenterVertically) {
                                    Icon(Icons.Default.PlayArrow, contentDescription = null, modifier = Modifier.size(22.dp))
                                    Spacer(Modifier.width(6.dp))
                                    Text(
                                        text = if (calibrated) "开始移动测绘" else "校准并开始测绘",
                                        fontSize = 16.sp,
                                        fontWeight = FontWeight.Bold,
                                        maxLines = 1
                                    )
                                }
                            }
                        }

                        FilledTonalButton(
                            onClick = { showSettingsSheet = true },
                            shape = RoundedCornerShape(24.dp),
                            colors = ButtonDefaults.filledTonalButtonColors(
                                containerColor = cs.secondaryContainer,
                                contentColor = cs.onSecondaryContainer
                            ),
                            contentPadding = PaddingValues(horizontal = 18.dp),
                            modifier = Modifier
                                .height(60.dp)
                                .pressScale()
                        ) {
                            Icon(
                                Icons.Default.Settings,
                                contentDescription = "设置",
                                modifier = Modifier
                                    .size(20.dp)
                                    .graphicsLayer { rotationZ = settingsGearRotation }
                            )
                            Spacer(Modifier.width(6.dp))
                            Text("设置", fontSize = 14.sp, fontWeight = FontWeight.SemiBold, maxLines = 1)
                        }
                    }
                }
            }
        }
    }

    // Settings & Surveying Tools Bottom Sheet
    if (showSettingsSheet) {
        ModalBottomSheet(
            onDismissRequest = { showSettingsSheet = false },
            containerColor = cs.surfaceContainerLow,
            shape = RoundedCornerShape(topStart = 32.dp, topEnd = 32.dp)
        ) {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .verticalScroll(rememberScrollState())
                    .padding(horizontal = 20.dp)
                    .padding(bottom = 28.dp),
                verticalArrangement = Arrangement.spacedBy(16.dp)
            ) {
                Text(
                    text = "测绘设置与工具",
                    style = MaterialTheme.typography.titleMedium,
                    fontWeight = FontWeight.Bold,
                    color = cs.onSurface
                )

                // Structured 2-column quick tool grid (replaces ragged FlowRow!)
                Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Text("快捷工具", color = cs.onSurfaceVariant, fontSize = 12.sp, fontWeight = FontWeight.Medium)
                    val tools = listOf(
                        Triple(Icons.Default.MyLocation, "校准当前高度") {
                            showSettingsSheet = false
                            if (!calibrationState.isCalibrating) onCalibrateCurrentAltitude()
                        },
                        Triple(Icons.Default.GpsFixed, "定点平差(${settings.staticAverageDurationSec}s)") {
                            showSettingsSheet = false
                            if (!staticProgress.isRunning) onStartStaticAverage()
                        },
                        Triple(Icons.Default.CropSquare, "测平地(≥3点)") {
                            showSettingsSheet = false
                            onStartSurfaceMeasure(SurfacePatchType.FLAT)
                        },
                        Triple(Icons.Default.Landscape, "测坡面(≥3点)") {
                            showSettingsSheet = false
                            onStartSurfaceMeasure(SurfacePatchType.SLOPE)
                        },
                        Triple(Icons.Default.PhotoCamera, "相机拍照定位") {
                            showSettingsSheet = false
                            onCapturePhoto()
                        },
                        Triple(Icons.Default.AddLocationAlt, "快速打点") {
                            showSettingsSheet = false
                            onManualControlPoint()
                        },
                        Triple(Icons.Default.Explore, "水准点标定") {
                            showSettingsSheet = false
                            showCalibrateDialog = true
                        },
                        Triple(Icons.Default.Add, "新建测区") {
                            showSettingsSheet = false
                            showNewSessionDialog = true
                        }
                    )
                    tools.chunked(2).forEach { pair ->
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.spacedBy(8.dp)
                        ) {
                            pair.forEach { (icon, label, action) ->
                                ToolTileButton(
                                    icon = icon,
                                    label = label,
                                    onClick = action,
                                    modifier = Modifier.weight(1f)
                                )
                            }
                            if (pair.size == 1) Spacer(Modifier.weight(1f))
                        }
                    }
                }

                HorizontalDivider(color = cs.outlineVariant.copy(alpha = 0.25f))

                // Theme Mode (System / Light / Dark)
                Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                    Text("明暗模式", color = cs.onSurfaceVariant, fontSize = 12.sp, fontWeight = FontWeight.Medium)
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

                // Color Palette Picker (Monet + Curated Palettes with animated swatch ring)
                Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                    Text("配色方案", color = cs.onSurfaceVariant, fontSize = 12.sp, fontWeight = FontWeight.Medium)
                    FlowRow(
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        verticalArrangement = Arrangement.spacedBy(6.dp)
                    ) {
                        ColorPalette.entries.forEach { palette ->
                            val isChosen = settings.colorPalette == palette
                            val swatchScale by animateFloatAsState(
                                targetValue = if (isChosen) 1.2f else 1f,
                                animationSpec = GeoMotion.pop(),
                                label = "swatch_${palette.name}"
                            )
                            FilterChip(
                                selected = isChosen,
                                onClick = { onUpdateSettings { it.copy(colorPalette = palette) } },
                                leadingIcon = {
                                    Box(
                                        modifier = Modifier
                                            .size(13.dp)
                                            .graphicsLayer {
                                                scaleX = swatchScale
                                                scaleY = swatchScale
                                            }
                                            .clip(CircleShape)
                                            .background(Color(palette.seedColorHex))
                                            .then(
                                                if (isChosen) Modifier.border(1.5.dp, cs.onPrimaryContainer, CircleShape)
                                                else Modifier
                                            )
                                    )
                                },
                                label = { Text(palette.label, fontSize = 12.sp) },
                                shape = CircleShape
                            )
                        }
                    }
                }

                HorizontalDivider(color = cs.outlineVariant.copy(alpha = 0.25f))

                // Sampling Distance Threshold
                Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                    Text("自动采集步长", color = cs.onSurfaceVariant, fontSize = 12.sp, fontWeight = FontWeight.Medium)
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        listOf(1.0, 1.5, 3.0, 5.0).forEach { dist ->
                            FilterChip(
                                selected = settings.minDistanceM == dist,
                                onClick = { onUpdateSettings { it.copy(minDistanceM = dist) } },
                                label = { Text("${dist}m", fontFamily = FontFamily.Monospace) },
                                shape = CircleShape
                            )
                        }
                    }
                }

                // Vertical Trigger Threshold
                Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                    Text("坡度高差加密 (Δh)", color = cs.onSurfaceVariant, fontSize = 12.sp, fontWeight = FontWeight.Medium)
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        listOf(0.15, 0.25, 0.50, 1.0).forEach { dh ->
                            FilterChip(
                                selected = settings.minElevDeltaM == dh,
                                onClick = { onUpdateSettings { it.copy(minElevDeltaM = dh) } },
                                label = { Text("${dh}m", fontFamily = FontFamily.Monospace) },
                                shape = CircleShape
                            )
                        }
                    }
                }

                // Isolated real-time sensor diagnostics card
                SensorDiagnosticsCard(
                    telemetryFlow = telemetryFlow,
                    orientationFlow = orientationFlow,
                    calibrationCount = calibrationState.calibrationCount
                )
            }
        }
    }

    if (showSurfaceChoiceDialog) {
        AlertDialog(
            onDismissRequest = { showSurfaceChoiceDialog = false },
            shape = RoundedCornerShape(28.dp),
            title = { Text("平地 / 坡面现场测绘") },
            text = {
                Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                    Text(
                        text = "选择地形类型后，依次测量 3 个以上边界点即可自动拟合生成；也可前往「二维」页从已测点中选取 3 个以上点生成。",
                        fontSize = 13.sp,
                        lineHeight = 19.sp,
                        color = cs.onSurfaceVariant
                    )
                    Button(
                        onClick = {
                            showSurfaceChoiceDialog = false
                            onStartSurfaceMeasure(SurfacePatchType.FLAT)
                        },
                        shape = CircleShape,
                        modifier = Modifier
                            .fillMaxWidth()
                            .pressScale()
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
                        modifier = Modifier
                            .fillMaxWidth()
                            .pressScale()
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
        val currentTelemetry = telemetryFlow.value
        var inputElev by remember {
            mutableStateOf(
                if (currentTelemetry.hasGnssFix) String.format(Locale.US, "%.2f", currentTelemetry.fusedAltM) else "100.00"
            )
        }
        AlertDialog(
            onDismissRequest = { showCalibrateDialog = false },
            shape = RoundedCornerShape(28.dp),
            title = { Text("已知水准点标定") },
            text = {
                OutlinedTextField(
                    value = inputElev,
                    onValueChange = { inputElev = it },
                    label = { Text("已知海拔 (m)") },
                    keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Decimal),
                    singleLine = true,
                    modifier = Modifier.fillMaxWidth()
                )
            },
            confirmButton = {
                Button(
                    onClick = {
                        inputElev.toDoubleOrNull()?.let { onCalibrateBenchmark(it) }
                        showCalibrateDialog = false
                    },
                    shape = CircleShape
                ) { Text("标定") }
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
            shape = RoundedCornerShape(28.dp),
            title = { Text("新建测区") },
            text = {
                OutlinedTextField(
                    value = name,
                    onValueChange = { name = it },
                    label = { Text("测区名称（可选）") },
                    singleLine = true,
                    modifier = Modifier.fillMaxWidth()
                )
            },
            confirmButton = {
                Button(
                    onClick = {
                        onNewSessionAndRecord(name)
                        showNewSessionDialog = false
                    },
                    shape = CircleShape
                ) { Text("创建并开始") }
            },
            dismissButton = {
                TextButton(onClick = { showNewSessionDialog = false }) { Text("取消") }
            }
        )
    }
}

@Composable
private fun StandbyTopStatusBar(
    telemetryFlow: StateFlow<LiveTelemetry>,
    isActive: Boolean,
    hasLocationPermission: Boolean,
    photoCount: Int,
    onRequestPermissions: () -> Unit,
    onCapturePhoto: () -> Unit
) {
    val cs = MaterialTheme.colorScheme
    val telemetry = if (isActive) telemetryFlow.collectAsState().value else telemetryFlow.value
    val beaconColor by animateColorAsState(
        targetValue = if (telemetry.hasGnssFix) cs.primary else cs.tertiary,
        animationSpec = GeoMotion.fade(),
        label = "statusBeaconColor"
    )

    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically
    ) {
        Surface(
            color = cs.surfaceContainerHigh,
            shape = CircleShape,
            modifier = Modifier
                .weight(1f, fill = false)
                .padding(end = 8.dp)
        ) {
            Row(
                modifier = Modifier.padding(horizontal = 12.dp, vertical = 7.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(6.dp)
            ) {
                PulsingBeacon(
                    color = beaconColor,
                    active = isActive,
                    coreSize = 7.dp,
                    ringSize = 15.dp
                )
                val statusLabel = if (!telemetry.hasValidAltitude) "搜星中" else telemetry.fixQuality.label
                val satPart = "${telemetry.constellations.usedInFix}/${telemetry.constellations.totalVisible}星"
                val baroPart = telemetry.pressureHpa?.let {
                    " · ${String.format(Locale.US, "%.0f", it)}hPa"
                } ?: ""
                Text(
                    text = "$statusLabel · $satPart$baroPart",
                    color = cs.onSurfaceVariant,
                    fontFamily = FontFamily.Monospace,
                    style = TextStyle(fontFeatureSettings = "tnum"),
                    fontSize = 12.sp,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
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
                    contentPadding = PaddingValues(horizontal = 12.dp, vertical = 6.dp),
                    modifier = Modifier.pressScale()
                ) {
                    Text("授权定位", fontSize = 12.sp, maxLines = 1)
                }
            }
            BadgedBox(
                badge = {
                    if (photoCount > 0) {
                        Badge(
                            containerColor = cs.primary,
                            contentColor = cs.onPrimary
                        ) {
                            Text(photoCount.toString(), fontSize = 9.sp)
                        }
                    }
                }
            ) {
                FilledTonalIconButton(
                    onClick = onCapturePhoto,
                    shape = CircleShape,
                    colors = IconButtonDefaults.filledTonalIconButtonColors(
                        containerColor = cs.secondaryContainer,
                        contentColor = cs.onSecondaryContainer
                    ),
                    modifier = Modifier
                        .size(40.dp)
                        .pressScale()
                ) {
                    Icon(Icons.Default.PhotoCamera, contentDescription = "拍照定位", modifier = Modifier.size(19.dp))
                }
            }
        }
    }
}

@Composable
private fun HeroElevationCard(
    telemetryFlow: StateFlow<LiveTelemetry>,
    orientationFlow: StateFlow<CameraAttitudeState>,
    isActive: Boolean,
    calibrationState: AltitudeCalibrationState,
    activeSession: SurveySession?,
    pointCount: Int,
    photoCount: Int,
    patchCount: Int,
    onTapCalibrate: () -> Unit
) {
    val cs = MaterialTheme.colorScheme
    val telemetry = if (isActive) telemetryFlow.collectAsState().value else telemetryFlow.value

    val hasAltNumber = telemetry.hasGnssFix && (telemetry.fusedAltM != 0.0 || telemetry.ellipsoidAltM != 0.0)
    val animatedAlt by animateFloatAsState(
        targetValue = if (hasAltNumber) telemetry.fusedAltM.toFloat() else 0f,
        animationSpec = GeoMotion.gentle(),
        label = "heroAltSmooth"
    )
    val calibBg by animateColorAsState(
        targetValue = if (calibrationState.isCalibrated) cs.primaryContainer else cs.tertiaryContainer,
        animationSpec = GeoMotion.fade(),
        label = "calibBg"
    )
    val calibFg by animateColorAsState(
        targetValue = if (calibrationState.isCalibrated) cs.onPrimaryContainer else cs.onTertiaryContainer,
        animationSpec = GeoMotion.fade(),
        label = "calibFg"
    )

    val ringTint = cs.primary
    val topGlow = cs.primary.copy(alpha = 0.08f)

    Surface(
        color = cs.surfaceContainerLow,
        shape = RoundedCornerShape(34.dp),
        border = BorderStroke(1.dp, cs.outlineVariant.copy(alpha = 0.28f)),
        modifier = Modifier.fillMaxWidth()
    ) {
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .drawWithCache {
                    // Subtle cached topographic contour ring backdrop (zero per-frame alloc)
                    val cx = size.width * 0.5f
                    val cy = size.height * 0.34f
                    val glowBrush = Brush.radialGradient(
                        colors = listOf(topGlow, Color.Transparent),
                        center = Offset(cx, cy),
                        radius = size.minDimension * 0.72f
                    )
                    val stroke = Stroke(width = 1.dp.toPx())
                    onDrawBehind {
                        drawRect(brush = glowBrush)
                        for (k in 1..4) {
                            val r = size.minDimension * (0.20f + k * 0.13f)
                            drawCircle(
                                color = ringTint.copy(alpha = 0.055f - k * 0.008f),
                                radius = r,
                                center = Offset(cx, cy),
                                style = stroke
                            )
                        }
                    }
                }
        ) {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 22.dp, vertical = 28.dp),
                horizontalAlignment = Alignment.CenterHorizontally
            ) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(6.dp)
                ) {
                    Text(
                        text = "海拔高程",
                        color = cs.onSurfaceVariant,
                        fontSize = 13.sp,
                        letterSpacing = 1.2.sp,
                        fontWeight = FontWeight.Medium
                    )
                    if (telemetry.isStationary && telemetry.hasGnssFix) {
                        Surface(
                            color = cs.primary.copy(alpha = 0.14f),
                            shape = CircleShape
                        ) {
                            Text(
                                text = "静止锁稳",
                                color = cs.primary,
                                fontSize = 10.sp,
                                fontWeight = FontWeight.SemiBold,
                                modifier = Modifier.padding(horizontal = 7.dp, vertical = 2.dp)
                            )
                        }
                    }
                }

                Spacer(Modifier.height(8.dp))

                // Big Tabular Smooth Elevation Number
                Row(verticalAlignment = Alignment.Bottom) {
                    Text(
                        text = if (hasAltNumber) String.format(Locale.US, "%.2f", animatedAlt) else "--.--",
                        color = cs.primary,
                        style = TextStyle(fontFeatureSettings = "tnum"),
                        fontSize = 62.sp,
                        fontWeight = FontWeight.Bold,
                        fontFamily = FontFamily.Monospace,
                        maxLines = 1
                    )
                    Spacer(Modifier.width(6.dp))
                    Text(
                        text = "m",
                        color = cs.onSurfaceVariant,
                        fontSize = 22.sp,
                        fontWeight = FontWeight.Medium,
                        modifier = Modifier.padding(bottom = 11.dp)
                    )
                }

                Spacer(Modifier.height(14.dp))

                // Clean 3-column Precision Telemetry Strip
                Surface(
                    color = cs.surfaceContainer.copy(alpha = 0.72f),
                    shape = RoundedCornerShape(18.dp),
                    modifier = Modifier.fillMaxWidth()
                ) {
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(horizontal = 10.dp, vertical = 10.dp),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        HeroMetricCell(
                            label = "垂直精度",
                            value = if (telemetry.hasValidAltitude) "±${String.format(Locale.US, "%.2f", telemetry.fusedVUncertaintyM)}m" else "待定",
                            modifier = Modifier.weight(1f)
                        )
                        VerticalDivider(
                            modifier = Modifier.height(26.dp),
                            color = cs.outlineVariant.copy(alpha = 0.35f)
                        )
                        HeroMetricCell(
                            label = "水平精度",
                            value = if (telemetry.hasGnssFix) "±${String.format(Locale.US, "%.1f", telemetry.hAccuracyM)}m" else "待定",
                            modifier = Modifier.weight(1f)
                        )
                        VerticalDivider(
                            modifier = Modifier.height(26.dp),
                            color = cs.outlineVariant.copy(alpha = 0.35f)
                        )
                        HeroMetricCell(
                            label = "气压基准",
                            value = telemetry.pressureHpa?.let { "${String.format(Locale.US, "%.1f", it)}" }
                                ?: if (telemetry.baroAvailable) "就绪" else "无",
                            modifier = Modifier.weight(1f)
                        )
                    }
                }

                Spacer(Modifier.height(14.dp))

                // Interactive Animated Calibration Status Pill
                Surface(
                    color = calibBg,
                    shape = CircleShape,
                    modifier = Modifier
                        .clip(CircleShape)
                        .clickable(enabled = !calibrationState.isCalibrating) { onTapCalibrate() }
                        .pressScale(enabled = !calibrationState.isCalibrating)
                ) {
                    AnimatedContent(
                        targetState = calibrationState.isCalibrated,
                        transitionSpec = { fadeIn(GeoMotion.fade()) togetherWith fadeOut(GeoMotion.fade()) },
                        label = "calibStatusPill"
                    ) { calibrated ->
                        Row(
                            modifier = Modifier.padding(horizontal = 14.dp, vertical = 7.dp),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(6.dp)
                        ) {
                            Icon(
                                imageVector = if (calibrated) Icons.Default.CheckCircle else Icons.Default.Tune,
                                contentDescription = null,
                                tint = calibFg,
                                modifier = Modifier.size(14.dp)
                            )
                            val calibLabel = if (calibrated) {
                                val calAlt = calibrationState.calibratedAltM ?: telemetry.fusedAltM
                                val baroTag = if (calibrationState.usedBarometer) "卫星+气压已校准" else "卫星已校准"
                                "$baroTag · ${String.format(Locale.US, "%.2f", calAlt)}m"
                            } else {
                                "待校准 · 点击锁定当前海拔"
                            }
                            Text(
                                text = calibLabel,
                                color = calibFg,
                                fontSize = 11.sp,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                                fontWeight = FontWeight.SemiBold
                            )
                        }
                    }
                }

                // Active Session & Isolated Rotating Live Compass (stacked cleanly so neither truncates!)
                if (activeSession != null) {
                    Spacer(Modifier.height(10.dp))
                    Surface(
                        color = cs.secondaryContainer.copy(alpha = 0.85f),
                        shape = CircleShape
                    ) {
                        val patchSuffix = if (patchCount > 0) " · ${patchCount}面" else ""
                        val photoSuffix = if (photoCount > 0) " · ${photoCount}图" else ""
                        Text(
                            text = "${activeSession.name} · ${pointCount}点$photoSuffix$patchSuffix",
                            color = cs.onSecondaryContainer,
                            fontSize = 11.sp,
                            fontWeight = FontWeight.Medium,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                            modifier = Modifier.padding(horizontal = 13.dp, vertical = 6.dp)
                        )
                    }
                }
                Spacer(Modifier.height(8.dp))
                LiveAttitudePill(orientationFlow = orientationFlow, isActive = isActive)
            }
        }
    }
}

@Composable
private fun HeroMetricCell(
    label: String,
    value: String,
    modifier: Modifier = Modifier
) {
    val cs = MaterialTheme.colorScheme
    Column(
        modifier = modifier,
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(2.dp)
    ) {
        Text(
            text = label,
            color = cs.onSurfaceVariant,
            fontSize = 10.sp
        )
        Text(
            text = value,
            color = cs.onSurface,
            fontFamily = FontFamily.Monospace,
            style = TextStyle(fontFeatureSettings = "tnum"),
            fontWeight = FontWeight.SemiBold,
            fontSize = 12.sp,
            maxLines = 1
        )
    }
}

/**
 * Isolated compass/pitch chip: ONLY this tiny composable recomposes at 18 Hz when phone tilts/rotates!
 */
@Composable
private fun LiveAttitudePill(
    orientationFlow: StateFlow<CameraAttitudeState>,
    isActive: Boolean = true,
    darkOverlay: Boolean = false
) {
    val cs = MaterialTheme.colorScheme
    val orientation = if (isActive) orientationFlow.collectAsState().value else orientationFlow.value
    if (!orientation.isValid) return

    Surface(
        color = if (darkOverlay) cs.surfaceContainer.copy(alpha = 0.86f) else cs.surfaceContainerHigh.copy(alpha = 0.80f),
        shape = CircleShape
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 10.dp, vertical = 6.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(5.dp)
        ) {
            RotatingCompassIcon(
                icon = Icons.Default.Navigation,
                azimuthDeg = orientation.azimuthDeg.toFloat(),
                tint = cs.primary,
                size = 13.dp
            )
            Text(
                text = "${orientation.directionLabel} · ${OrientationMath.formatPitchSummary(orientation.pitchDeg)}",
                color = cs.onSurfaceVariant,
                fontFamily = FontFamily.Monospace,
                style = TextStyle(fontFeatureSettings = "tnum"),
                fontSize = 11.sp,
                maxLines = 1
            )
        }
    }
}

@Composable
private fun FullscreenTelemetryHud(
    telemetryFlow: StateFlow<LiveTelemetry>,
    orientationFlow: StateFlow<CameraAttitudeState>,
    isActive: Boolean,
    pointCount: Int,
    photoCount: Int,
    calibrationCount: Int,
    modifier: Modifier = Modifier
) {
    val cs = MaterialTheme.colorScheme
    val telemetry = if (isActive) telemetryFlow.collectAsState().value else telemetryFlow.value
    val hasAlt = telemetry.hasGnssFix
    val smoothAlt by animateFloatAsState(
        targetValue = if (hasAlt) telemetry.fusedAltM.toFloat() else 0f,
        animationSpec = GeoMotion.gentle(),
        label = "fsAlt"
    )

    Column(
        horizontalAlignment = Alignment.End,
        verticalArrangement = Arrangement.spacedBy(6.dp),
        modifier = modifier
    ) {
        Surface(
            color = cs.surfaceContainerHigh.copy(alpha = 0.92f),
            shape = RoundedCornerShape(20.dp),
            border = BorderStroke(1.dp, cs.outlineVariant.copy(alpha = 0.25f))
        ) {
            Row(
                modifier = Modifier.padding(horizontal = 13.dp, vertical = 8.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                Text(
                    text = if (hasAlt) "${String.format(Locale.US, "%.2f", smoothAlt)} m" else "-- m",
                    color = cs.primary,
                    fontFamily = FontFamily.Monospace,
                    style = TextStyle(fontFeatureSettings = "tnum"),
                    fontWeight = FontWeight.Bold,
                    fontSize = 14.sp
                )
                VerticalDivider(
                    modifier = Modifier.height(14.dp),
                    color = cs.outlineVariant.copy(alpha = 0.4f)
                )
                RollingCountText(
                    count = pointCount,
                    suffix = "点",
                    color = cs.onSurface,
                    fontSize = 12.sp
                )
                if (photoCount > 0) {
                    Text(
                        text = "${photoCount}图",
                        color = cs.tertiary,
                        fontFamily = FontFamily.Monospace,
                        fontWeight = FontWeight.SemiBold,
                        fontSize = 11.sp
                    )
                }
                if (calibrationCount > 0) {
                    Text(
                        text = "校$calibrationCount",
                        color = cs.onSurfaceVariant,
                        fontFamily = FontFamily.Monospace,
                        fontSize = 11.sp
                    )
                }
            }
        }

        LiveAttitudePill(orientationFlow = orientationFlow, isActive = isActive, darkOverlay = true)
    }
}

@Composable
private fun ToolTileButton(
    icon: ImageVector,
    label: String,
    onClick: () -> Unit,
    modifier: Modifier = Modifier
) {
    val cs = MaterialTheme.colorScheme
    Surface(
        color = cs.surfaceContainerHigh,
        shape = RoundedCornerShape(18.dp),
        modifier = modifier
            .clip(RoundedCornerShape(18.dp))
            .clickable(onClick = onClick)
            .pressScale()
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 12.dp, vertical = 12.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            Icon(icon, contentDescription = null, tint = cs.primary, modifier = Modifier.size(18.dp))
            Text(
                text = label,
                color = cs.onSurface,
                fontSize = 12.sp,
                fontWeight = FontWeight.Medium,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis
            )
        }
    }
}

@Composable
private fun SensorDiagnosticsCard(
    telemetryFlow: StateFlow<LiveTelemetry>,
    orientationFlow: StateFlow<CameraAttitudeState>,
    calibrationCount: Int
) {
    val cs = MaterialTheme.colorScheme
    val telemetry by telemetryFlow.collectAsState()
    val orientation by orientationFlow.collectAsState()
    val c = telemetry.constellations

    Surface(
        color = cs.surfaceContainer,
        shape = RoundedCornerShape(20.dp),
        modifier = Modifier.fillMaxWidth()
    ) {
        Column(
            modifier = Modifier.padding(14.dp),
            verticalArrangement = Arrangement.spacedBy(6.dp)
        ) {
            Text(
                text = "实时传感器诊断",
                color = cs.onSurface,
                fontSize = 12.sp,
                fontWeight = FontWeight.SemiBold
            )
            HorizontalDivider(color = cs.outlineVariant.copy(alpha = 0.25f))
            DiagRow(
                "坐标",
                if (telemetry.hasGnssFix) {
                    "${String.format(Locale.US, "%.6f", telemetry.latitude)}°, ${String.format(Locale.US, "%.6f", telemetry.longitude)}°"
                } else "等待定位"
            )
            DiagRow(
                "椭球 / 水准差",
                "${String.format(Locale.US, "%.2f", telemetry.ellipsoidAltM)}m / ${String.format(Locale.US, "%.2f", telemetry.geoidOffsetM)}m (${telemetry.geoidSource})"
            )
            DiagRow(
                "气压偏置 / 校准",
                "${String.format(Locale.US, "%+.2f", telemetry.baroBiasM)}m · ${calibrationCount}次"
            )
            DiagRow(
                "星座星历",
                "BDS ${c.bdsCount} · GPS ${c.gpsCount} · GAL ${c.galileoCount} · GLO ${c.glonassCount}"
            )
            DiagRow(
                "载噪比",
                "${String.format(Locale.US, "%.1f", c.avgCn0DbHz)} dBHz${if (c.hasDualFrequency) " · 双频" else ""}"
            )
            if (orientation.isValid) {
                DiagRow(
                    "实时姿态",
                    "${orientation.directionLabel}(${String.format(Locale.US, "%.0f", orientation.azimuthDeg)}°) · ${OrientationMath.formatPitchSummary(orientation.pitchDeg)} · 横滚${String.format(Locale.US, "%+.0f", orientation.rollDeg)}°"
                )
            }
        }
    }
}

@Composable
private fun DiagRow(label: String, value: String) {
    val cs = MaterialTheme.colorScheme
    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically
    ) {
        Text(label, color = cs.onSurfaceVariant, fontSize = 11.sp)
        Spacer(Modifier.width(8.dp))
        Text(
            text = value,
            color = cs.onSurface,
            fontFamily = FontFamily.Monospace,
            style = TextStyle(fontFeatureSettings = "tnum"),
            fontSize = 11.sp,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis
        )
    }
}

@Composable
private fun CalibrationProgressPill(
    state: AltitudeCalibrationState,
    telemetryFlow: StateFlow<LiveTelemetry>,
    onCancel: () -> Unit,
    modifier: Modifier = Modifier
) {
    val cs = MaterialTheme.colorScheme
    val telemetry by telemetryFlow.collectAsState()
    val rawProgress = state.elapsedSec.toFloat() / state.targetSec.coerceAtLeast(1)
    val smoothProgress by animateFloatAsState(
        targetValue = rawProgress.coerceIn(0f, 1f),
        animationSpec = GeoMotion.gentle(),
        label = "calibProgress"
    )

    Surface(
        color = cs.primaryContainer,
        shape = RoundedCornerShape(24.dp),
        modifier = modifier
    ) {
        Column(modifier = Modifier.padding(horizontal = 16.dp, vertical = 12.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    modifier = Modifier.weight(1f)
                ) {
                    PulsingBeacon(color = cs.primary, active = true, coreSize = 7.dp, ringSize = 15.dp)
                    val estText = state.liveEstimateAltM?.let { String.format(Locale.US, "%.2f", it) } ?: "--"
                    val baroPart = telemetry.pressureHpa?.let { " · ${String.format(Locale.US, "%.1f", it)}hPa" } ?: ""
                    Text(
                        text = if (state.waitingForFix) {
                            "等待 3D 定位 ${state.elapsedSec}/${state.targetSec}s · ${telemetry.constellations.usedInFix}/${telemetry.constellations.totalVisible}星"
                        } else {
                            "卫星+气压校准 ${state.elapsedSec}/${state.targetSec}s · ${estText}m$baroPart"
                        },
                        color = cs.onPrimaryContainer,
                        fontFamily = FontFamily.Monospace,
                        style = TextStyle(fontFeatureSettings = "tnum"),
                        fontWeight = FontWeight.SemiBold,
                        fontSize = 12.sp,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis
                    )
                }
                TextButton(onClick = onCancel, contentPadding = PaddingValues(horizontal = 8.dp, vertical = 0.dp)) {
                    Text("取消", color = cs.error, fontSize = 12.sp)
                }
            }
            Text(
                text = if (state.waitingForFix) {
                    "请移至室外开阔处保持静止；获得 3D 定位后自动开始 5 秒采样"
                } else {
                    "请保持静止 · 卫星 ${state.gnssSampleCount} 帧 / 气压 ${state.baroSampleCount} 帧"
                },
                color = cs.onPrimaryContainer.copy(alpha = 0.8f),
                fontSize = 11.sp
            )
            Spacer(Modifier.height(8.dp))
            LinearProgressIndicator(
                progress = { smoothProgress },
                color = cs.primary,
                trackColor = cs.surfaceContainerHighest,
                modifier = Modifier
                    .fillMaxWidth()
                    .height(6.dp)
                    .clip(CircleShape)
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
        border = BorderStroke(1.dp, cs.outlineVariant.copy(alpha = 0.25f)),
        modifier = modifier
    ) {
        Column(
            modifier = Modifier.padding(horizontal = 14.dp, vertical = 12.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(6.dp)
                ) {
                    Text(
                        text = "${state.type.label}采点模式 · 已采",
                        color = cs.onSurface,
                        fontWeight = FontWeight.Bold,
                        fontSize = 13.sp
                    )
                    RollingCountText(count = count, suffix = "点", color = cs.primary, fontSize = 13.sp)
                    Text(
                        text = "(需≥3)",
                        color = cs.onSurfaceVariant,
                        fontSize = 11.sp
                    )
                }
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
                    modifier = Modifier
                        .weight(1f)
                        .pressScale()
                ) {
                    Icon(Icons.Default.AddLocationAlt, contentDescription = null, modifier = Modifier.size(16.dp))
                    Spacer(Modifier.width(5.dp))
                    Text("采当前点", fontSize = 13.sp, fontWeight = FontWeight.SemiBold)
                }
                Button(
                    onClick = onFinish,
                    enabled = count >= 3,
                    shape = CircleShape,
                    modifier = Modifier
                        .weight(1f)
                        .pressScale(enabled = count >= 3)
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
    val smoothProgress by animateFloatAsState(
        targetValue = (progress.elapsedSec.toFloat() / progress.targetSec.coerceAtLeast(1)).coerceIn(0f, 1f),
        animationSpec = GeoMotion.gentle(),
        label = "staticProgress"
    )
    Surface(
        color = cs.tertiaryContainer,
        shape = RoundedCornerShape(24.dp),
        modifier = modifier
    ) {
        Column(modifier = Modifier.padding(horizontal = 16.dp, vertical = 12.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    PulsingBeacon(color = cs.tertiary, active = true, coreSize = 7.dp, ringSize = 15.dp)
                    Text(
                        text = "定点平差 ${progress.elapsedSec}/${progress.targetSec}s · ${String.format(Locale.US, "%.2f", progress.currentAltM)}m",
                        color = cs.onTertiaryContainer,
                        fontFamily = FontFamily.Monospace,
                        style = TextStyle(fontFeatureSettings = "tnum"),
                        fontWeight = FontWeight.SemiBold,
                        fontSize = 12.sp
                    )
                }
                TextButton(onClick = onCancel, contentPadding = PaddingValues(horizontal = 8.dp, vertical = 0.dp)) {
                    Text("取消", color = cs.error, fontSize = 12.sp)
                }
            }
            Spacer(Modifier.height(6.dp))
            LinearProgressIndicator(
                progress = { smoothProgress },
                color = cs.tertiary,
                trackColor = cs.surfaceContainerHighest,
                modifier = Modifier
                    .fillMaxWidth()
                    .height(6.dp)
                    .clip(CircleShape)
            )
        }
    }
}
