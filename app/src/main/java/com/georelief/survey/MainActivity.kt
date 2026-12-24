package com.georelief.survey

import android.Manifest
import android.content.pm.PackageManager
import android.os.Build
import android.os.Bundle
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.SystemBarStyle
import androidx.activity.compose.PredictiveBackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.scaleIn
import androidx.compose.animation.scaleOut
import androidx.compose.animation.slideInVertically
import androidx.compose.animation.slideOutVertically
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.FolderCopy
import androidx.compose.material.icons.filled.GpsFixed
import androidx.compose.material.icons.filled.Map
import androidx.compose.material.icons.filled.ViewInAr
import androidx.compose.material.icons.outlined.FolderCopy
import androidx.compose.material.icons.outlined.GpsFixed
import androidx.compose.material.icons.outlined.Map
import androidx.compose.material.icons.outlined.ViewInAr
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.zIndex
import androidx.core.content.ContextCompat
import com.georelief.survey.ui.SurveyViewModel
import com.georelief.survey.ui.screens.RecordsScreen
import com.georelief.survey.ui.screens.SurveyCameraScreen
import com.georelief.survey.ui.screens.SurveyScreen
import com.georelief.survey.ui.screens.Terrain3DScreen
import com.georelief.survey.ui.screens.Topo2DScreen
import com.georelief.survey.ui.theme.GeoMotion
import com.georelief.survey.ui.theme.GeoReliefTheme
import com.georelief.survey.ui.theme.isThemeDark
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.delay

private data class NavTabSpec(
    val label: String,
    val selectedIcon: ImageVector,
    val unselectedIcon: ImageVector
)

private val GeoNavTabs = listOf(
    NavTabSpec("采集", Icons.Filled.GpsFixed, Icons.Outlined.GpsFixed),
    NavTabSpec("二维", Icons.Filled.Map, Icons.Outlined.Map),
    NavTabSpec("三维", Icons.Filled.ViewInAr, Icons.Outlined.ViewInAr),
    NavTabSpec("记录", Icons.Filled.FolderCopy, Icons.Outlined.FolderCopy)
)

class MainActivity : ComponentActivity() {

    private val viewModel: SurveyViewModel by viewModels()
    private var hasFineLocationState by mutableStateOf(false)

    private val permissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestMultiplePermissions()
    ) { result ->
        val granted = result[Manifest.permission.ACCESS_FINE_LOCATION] == true
        hasFineLocationState = granted || checkFineLocation()
        if (hasFineLocationState) {
            viewModel.startSensors()
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        hasFineLocationState = checkFineLocation()
        if (hasFineLocationState) {
            viewModel.startSensors()
        } else {
            requestSurveyPermissions()
        }

        setContent {
            val settings by viewModel.settings.collectAsState()
            val isDark = isThemeDark(settings.themeMode)

            LaunchedEffect(isDark) {
                val style = if (isDark) {
                    SystemBarStyle.dark(android.graphics.Color.TRANSPARENT)
                } else {
                    SystemBarStyle.light(android.graphics.Color.TRANSPARENT, android.graphics.Color.TRANSPARENT)
                }
                enableEdgeToEdge(statusBarStyle = style, navigationBarStyle = style)
            }

            GeoReliefTheme(
                themeMode = settings.themeMode,
                colorPalette = settings.colorPalette
            ) {
                ToastObserver(viewModel = viewModel)

                val cs = MaterialTheme.colorScheme
                val isRecording by viewModel.isRecording.collectAsState()
                var showCameraOverlay by rememberSaveable { mutableStateOf(false) }

                val cameraPermissionLauncher = rememberLauncherForActivityResult(
                    contract = ActivityResultContracts.RequestPermission()
                ) { granted ->
                    if (granted) {
                        showCameraOverlay = true
                    } else {
                        Toast.makeText(this@MainActivity, "需要相机权限以拍摄带定位方向的照片", Toast.LENGTH_SHORT).show()
                    }
                }

                val launchCameraCapture = remember {
                    {
                        val hasCam = ContextCompat.checkSelfPermission(
                            this@MainActivity,
                            Manifest.permission.CAMERA
                        ) == PackageManager.PERMISSION_GRANTED
                        if (hasCam) {
                            showCameraOverlay = true
                        } else {
                            cameraPermissionLauncher.launch(Manifest.permission.CAMERA)
                        }
                    }
                }

                var selectedTab by rememberSaveable { mutableIntStateOf(0) }
                var enterDirection by remember { mutableFloatStateOf(1f) }
                var visitedTabsMask by rememberSaveable { mutableIntStateOf(1 shl 0) }
                var backPreview by remember { mutableFloatStateOf(0f) }

                val switchToTab = remember {
                    { target: Int ->
                        if (target != selectedTab) {
                            enterDirection = if (target > selectedTab) 1f else -1f
                            visitedTabsMask = visitedTabsMask or (1 shl target)
                            selectedTab = target
                        }
                    }
                }

                // Quietly pre-warm 2D map cache in background shortly after cold launch so even the very first tap to 二维 is 120 FPS!
                LaunchedEffect(Unit) {
                    delay(450L)
                    visitedTabsMask = visitedTabsMask or (1 shl 1)
                }

                PredictiveBackHandler(enabled = showCameraOverlay) { progress ->
                    try {
                        progress.collect { _ -> }
                        showCameraOverlay = false
                    } catch (e: CancellationException) {
                        throw e
                    }
                }

                PredictiveBackHandler(enabled = !showCameraOverlay && selectedTab != 0) { progress ->
                    try {
                        progress.collect { event ->
                            backPreview = event.progress.coerceIn(0f, 1f)
                        }
                        backPreview = 0f
                        switchToTab(0)
                    } catch (e: CancellationException) {
                        backPreview = 0f
                        throw e
                    }
                }

                val isFullscreenSurvey = isRecording && selectedTab == 0

                Box(modifier = Modifier.fillMaxSize()) {
                    Scaffold(
                        containerColor = cs.surface,
                        contentWindowInsets = WindowInsets(0, 0, 0, 0),
                        bottomBar = {
                            AnimatedVisibility(
                                visible = !isFullscreenSurvey,
                                enter = slideInVertically(GeoMotion.page()) { it } + fadeIn(GeoMotion.fade()),
                                exit = slideOutVertically(GeoMotion.page()) { it } + fadeOut(GeoMotion.fade())
                            ) {
                                Column {
                                    HorizontalDivider(
                                        thickness = 0.5.dp,
                                        color = cs.outlineVariant.copy(alpha = 0.28f)
                                    )
                                    NavigationBar(
                                        containerColor = cs.surfaceContainer,
                                        tonalElevation = 0.dp
                                    ) {
                                        GeoNavTabs.forEachIndexed { idx, spec ->
                                            val isSelected = selectedTab == idx
                                            val iconScale = animateFloatAsState(
                                                targetValue = if (isSelected) 1.12f else 1f,
                                                animationSpec = GeoMotion.pop(),
                                                label = "navIconScale_$idx"
                                            )
                                            NavigationBarItem(
                                                selected = isSelected,
                                                onClick = { switchToTab(idx) },
                                                icon = {
                                                    Icon(
                                                        imageVector = if (isSelected) spec.selectedIcon else spec.unselectedIcon,
                                                        contentDescription = spec.label,
                                                        modifier = Modifier.graphicsLayer {
                                                            val sc = iconScale.value
                                                            scaleX = sc
                                                            scaleY = sc
                                                        }
                                                    )
                                                },
                                                label = {
                                                    Text(
                                                        text = spec.label,
                                                        fontWeight = if (isSelected) FontWeight.SemiBold else FontWeight.Normal
                                                    )
                                                }
                                            )
                                        }
                                    }
                                }
                            }
                        }
                    ) { innerPadding ->
                        // Keep-Alive 120 FPS Tab Container:
                        // Visited tabs stay mounted (preserving 2D bitmap/path cache, 3D TextureView EGL context,
                        // and LazyColumn scroll positions) while hidden tabs pause sensors/animations & skip GPU draw!
                        Box(
                            modifier = Modifier
                                .fillMaxSize()
                                .padding(innerPadding)
                                .graphicsLayer {
                                    scaleX = 1f - GeoMotion.BACK_PREVIEW_SCALE * backPreview
                                    scaleY = 1f - GeoMotion.BACK_PREVIEW_SCALE * backPreview
                                    alpha = 1f - GeoMotion.BACK_PREVIEW_FADE * backPreview
                                }
                        ) {
                            if ((visitedTabsMask and (1 shl 0)) != 0) {
                                KeepAliveTabLayer(
                                    isSelected = selectedTab == 0,
                                    enterDirection = enterDirection,
                                    surfaceColor = cs.surface
                                ) {
                                    SurveyTabRoute(
                                        viewModel = viewModel,
                                        isActive = selectedTab == 0 && !showCameraOverlay,
                                        hasLocationPermission = hasFineLocationState,
                                        onRequestPermissions = ::requestSurveyPermissions,
                                        onCapturePhoto = launchCameraCapture
                                    )
                                }
                            }

                            if ((visitedTabsMask and (1 shl 1)) != 0) {
                                KeepAliveTabLayer(
                                    isSelected = selectedTab == 1,
                                    enterDirection = enterDirection,
                                    surfaceColor = cs.surface
                                ) {
                                    Topo2DTabRoute(
                                        viewModel = viewModel,
                                        isActive = selectedTab == 1 && !showCameraOverlay
                                    )
                                }
                            }

                            if ((visitedTabsMask and (1 shl 2)) != 0) {
                                KeepAliveTabLayer(
                                    isSelected = selectedTab == 2,
                                    enterDirection = enterDirection,
                                    surfaceColor = cs.surface
                                ) {
                                    Terrain3DTabRoute(
                                        viewModel = viewModel,
                                        isActive = selectedTab == 2 && !showCameraOverlay
                                    )
                                }
                            }

                            if ((visitedTabsMask and (1 shl 3)) != 0) {
                                KeepAliveTabLayer(
                                    isSelected = selectedTab == 3,
                                    enterDirection = enterDirection,
                                    surfaceColor = cs.surface
                                ) {
                                    RecordsTabRoute(
                                        viewModel = viewModel,
                                        isActive = selectedTab == 3 && !showCameraOverlay,
                                        onSwitchTab = switchToTab
                                    )
                                }
                            }
                        }
                    }

                    AnimatedVisibility(
                        visible = showCameraOverlay,
                        enter = fadeIn(GeoMotion.fade()) + scaleIn(initialScale = 0.96f, animationSpec = GeoMotion.page()),
                        exit = fadeOut(GeoMotion.fade()) + scaleOut(targetScale = 0.96f, animationSpec = GeoMotion.snappy())
                    ) {
                        CameraOverlayRoute(
                            viewModel = viewModel,
                            onClose = { showCameraOverlay = false }
                        )
                    }
                }
            }
        }
    }

    override fun onStart() {
        super.onStart()
        hasFineLocationState = checkFineLocation()
        if (hasFineLocationState) {
            viewModel.startSensors()
        }
    }

    override fun onStop() {
        viewModel.stopSensors()
        super.onStop()
    }

    private fun checkFineLocation(): Boolean =
        ContextCompat.checkSelfPermission(
            this,
            Manifest.permission.ACCESS_FINE_LOCATION
        ) == PackageManager.PERMISSION_GRANTED

    private fun requestSurveyPermissions() {
        val perms = buildList {
            add(Manifest.permission.ACCESS_FINE_LOCATION)
            add(Manifest.permission.ACCESS_COARSE_LOCATION)
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                add(Manifest.permission.POST_NOTIFICATIONS)
            }
        }.toTypedArray()
        permissionLauncher.launch(perms)
    }
}

/**
 * Draw-phase-only Keep-Alive tab layer: reads animation states strictly inside `graphicsLayer`
 * so tab transitions trigger ZERO recomposition and ZERO layout passes across all frames!
 */
@Composable
private fun KeepAliveTabLayer(
    isSelected: Boolean,
    enterDirection: Float,
    surfaceColor: Color,
    content: @Composable () -> Unit
) {
    val animProgress = animateFloatAsState(
        targetValue = if (isSelected) 1f else 0f,
        animationSpec = GeoMotion.page(),
        label = "tabProgress"
    )
    val animAlpha = animateFloatAsState(
        targetValue = if (isSelected) 1f else 0f,
        animationSpec = GeoMotion.fade(),
        label = "tabAlpha"
    )
    val slideDir = remember(isSelected) { enterDirection }

    Box(
        modifier = Modifier
            .fillMaxSize()
            .zIndex(if (isSelected) 1f else 0f)
            .graphicsLayer {
                val p = animProgress.value
                val a = animAlpha.value
                val visible = isSelected || a > 0.004f
                alpha = if (visible) a.coerceIn(0f, 1f) else 0f
                val s = if (isSelected) 0.975f + 0.025f * p else 0.985f + 0.015f * p
                scaleX = s
                scaleY = s
                translationX = when {
                    !visible -> 100_000f
                    isSelected -> (1f - p) * size.width * 0.045f * slideDir
                    else -> 0f
                }
            }
            .background(surfaceColor)
    ) {
        content()
    }
}

@Composable
private fun ToastObserver(viewModel: SurveyViewModel) {
    val context = LocalContext.current
    val toastMessage by viewModel.toastMessage.collectAsState()
    LaunchedEffect(toastMessage) {
        toastMessage?.let { msg ->
            Toast.makeText(context, msg, Toast.LENGTH_SHORT).show()
            viewModel.clearToast()
        }
    }
}

@Composable
private fun SurveyTabRoute(
    viewModel: SurveyViewModel,
    isActive: Boolean,
    hasLocationPermission: Boolean,
    onRequestPermissions: () -> Unit,
    onCapturePhoto: () -> Unit
) {
    val activeSession by viewModel.activeSession.collectAsState()
    val activePoints by viewModel.activePoints.collectAsState()
    val activePhotos by viewModel.activePhotos.collectAsState()
    val surfacePatches by viewModel.surfacePatches.collectAsState()
    val terrainModel by viewModel.terrainModel.collectAsState()
    val isRecording by viewModel.isRecording.collectAsState()
    val staticProgress by viewModel.staticProgress.collectAsState()
    val calibrationState by viewModel.calibrationState.collectAsState()
    val surfaceMeasureState by viewModel.surfaceMeasureState.collectAsState()
    val settings by viewModel.settings.collectAsState()

    SurveyScreen(
        telemetryFlow = viewModel.telemetry,
        orientationFlow = viewModel.orientation,
        activeSession = activeSession,
        points = activePoints,
        photos = activePhotos,
        surfacePatches = surfacePatches,
        terrain = terrainModel,
        isRecording = isRecording,
        isActive = isActive,
        staticProgress = staticProgress,
        calibrationState = calibrationState,
        surfaceMeasureState = surfaceMeasureState,
        settings = settings,
        hasLocationPermission = hasLocationPermission,
        onRequestPermissions = onRequestPermissions,
        onToggleRecording = viewModel::toggleRecording,
        onNewSessionAndRecord = viewModel::createNewSessionAndStartRecording,
        onCalibrateCurrentAltitude = viewModel::calibrateCurrentAltitudeMidSurvey,
        onCancelCalibration = viewModel::cancelAltitudeCalibration,
        onStartSurfaceMeasure = viewModel::startSurfaceMeasureMode,
        onCaptureSurfacePoint = viewModel::captureSurfaceMeasurePoint,
        onFinishSurfaceMeasure = viewModel::finishSurfaceMeasureMode,
        onCancelSurfaceMeasure = viewModel::cancelSurfaceMeasureMode,
        onManualControlPoint = { viewModel.recordManualPoint() },
        onCapturePhoto = onCapturePhoto,
        onStartStaticAverage = { viewModel.startStaticControlPoint() },
        onCancelStaticAverage = viewModel::cancelStaticControlPoint,
        onCalibrateBenchmark = viewModel::calibrateKnownElevation,
        onUpdateSettings = viewModel::updateSettings
    )
}

@Composable
private fun Topo2DTabRoute(
    viewModel: SurveyViewModel,
    isActive: Boolean
) {
    val activeSession by viewModel.activeSession.collectAsState()
    val activePoints by viewModel.activePoints.collectAsState()
    val activePhotos by viewModel.activePhotos.collectAsState()
    val surfacePatches by viewModel.surfacePatches.collectAsState()
    val terrainModel by viewModel.terrainModel.collectAsState()
    val settings by viewModel.settings.collectAsState()

    Topo2DScreen(
        session = activeSession,
        points = activePoints,
        photos = activePhotos,
        surfacePatches = surfacePatches,
        terrain = terrainModel,
        telemetryFlow = viewModel.telemetry,
        orientationFlow = viewModel.orientation,
        settings = settings,
        isActive = isActive,
        onUpdateSettings = viewModel::updateSettings,
        onCreateSurfaceFromSelected = viewModel::createSurfaceFromSelectedPoints,
        onDeleteSurfacePatch = viewModel::deleteSurfacePatch,
        onSharePhoto = viewModel::buildPhotoShareIntent,
        onDeletePhoto = viewModel::deletePhoto
    )
}

@Composable
private fun Terrain3DTabRoute(
    viewModel: SurveyViewModel,
    isActive: Boolean
) {
    val activeSession by viewModel.activeSession.collectAsState()
    val activePoints by viewModel.activePoints.collectAsState()
    val activePhotos by viewModel.activePhotos.collectAsState()
    val terrainModel by viewModel.terrainModel.collectAsState()

    Terrain3DScreen(
        session = activeSession,
        points = activePoints,
        photos = activePhotos,
        terrain = terrainModel,
        isActive = isActive
    )
}

@Composable
private fun RecordsTabRoute(
    viewModel: SurveyViewModel,
    isActive: Boolean,
    onSwitchTab: (Int) -> Unit
) {
    val context = LocalContext.current
    val sessions by viewModel.sessions.collectAsState()
    val activeSession by viewModel.activeSession.collectAsState()
    val activePoints by viewModel.activePoints.collectAsState()
    val activePhotos by viewModel.activePhotos.collectAsState()
    val activeSlamCaptures by viewModel.activeSlamCaptures.collectAsState()
    val packing by viewModel.packing.collectAsState()

    RecordsScreen(
        sessions = sessions,
        activeSession = activeSession,
        activePoints = activePoints,
        activePhotos = activePhotos,
        activeSlamCaptures = activeSlamCaptures,
        isActive = isActive,
        onSelectSession = viewModel::selectSession,
        onDeleteSession = viewModel::deleteSession,
        onNewSession = {
            viewModel.createNewSessionAndStartRecording(null)
            onSwitchTab(0)
        },
        onGenerateDemo = {
            viewModel.generateSimulatedDemoSurvey()
            onSwitchTab(1)
        },
        packing = packing,
        onBundle = viewModel::exportBundle,
        onShareExport = viewModel::buildExportIntent,
        onGetExportContent = viewModel::exportContentString,
        onSharePhoto = viewModel::buildPhotoShareIntent,
        onDeletePhoto = viewModel::deletePhoto,
        onDeleteSlamCapture = viewModel::deleteSlamCapture,
        onMessage = { msg -> Toast.makeText(context, msg, Toast.LENGTH_SHORT).show() }
    )
}

@Composable
private fun CameraOverlayRoute(
    viewModel: SurveyViewModel,
    onClose: () -> Unit
) {
    val activePhotos by viewModel.activePhotos.collectAsState()
    val activeSlamCaptures by viewModel.activeSlamCaptures.collectAsState()
    SurveyCameraScreen(
        telemetryFlow = viewModel.telemetry,
        orientationFlow = viewModel.orientation,
        onSnapshotTelemetry = viewModel::snapshotTelemetry,
        photoCount = activePhotos.size,
        slamCount = activeSlamCaptures.size,
        onPrepareSlamTarget = viewModel::prepareSlamCaptureTarget,
        onSlamCaptureFinished = viewModel::saveCompletedSlamCapture,
        onClose = onClose,
        onPhotoCaptured = { bytes, snap, phyFocal, eq35, ts ->
            viewModel.saveInAppCapturedPhoto(
                jpegBytes = bytes,
                snapshot = snap,
                physicalFocalMm = phyFocal,
                equivFocal35mm = eq35,
                timestampMs = ts
            )
        }
    )
}
