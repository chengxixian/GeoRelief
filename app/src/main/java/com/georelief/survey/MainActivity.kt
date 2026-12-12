package com.georelief.survey

import android.Manifest
import android.content.pm.PackageManager
import android.os.Build
import android.os.Bundle
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.SystemBarStyle
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels
import androidx.activity.compose.PredictiveBackHandler
import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.scaleIn
import androidx.compose.animation.scaleOut
import androidx.compose.animation.slideInHorizontally
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.padding
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.FolderCopy
import androidx.compose.material.icons.filled.GpsFixed
import androidx.compose.material.icons.filled.Map
import androidx.compose.material.icons.filled.ViewInAr
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.graphicsLayer
import androidx.core.content.ContextCompat
import com.georelief.survey.ui.SurveyViewModel
import com.georelief.survey.ui.screens.RecordsScreen
import com.georelief.survey.ui.screens.SurveyScreen
import com.georelief.survey.ui.screens.Terrain3DScreen
import com.georelief.survey.ui.screens.Topo2DScreen
import com.georelief.survey.ui.theme.GeoMotion
import com.georelief.survey.ui.theme.GeoReliefTheme
import com.georelief.survey.ui.theme.isThemeDark
import kotlinx.coroutines.CancellationException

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
                val cs = MaterialTheme.colorScheme
                val telemetry by viewModel.telemetry.collectAsState()
                val sessions by viewModel.sessions.collectAsState()
                val activeSession by viewModel.activeSession.collectAsState()
                val activePoints by viewModel.activePoints.collectAsState()
                val surfacePatches by viewModel.surfacePatches.collectAsState()
                val terrainModel by viewModel.terrainModel.collectAsState()
                val isRecording by viewModel.isRecording.collectAsState()
                val staticProgress by viewModel.staticProgress.collectAsState()
                val calibrationState by viewModel.calibrationState.collectAsState()
                val surfaceMeasureState by viewModel.surfaceMeasureState.collectAsState()
                val toastMessage by viewModel.toastMessage.collectAsState()

                var selectedTab by remember { mutableIntStateOf(0) }

                // 手势返回的实时进度，驱动当前页的缩放/淡出预览。
                var backPreview by remember { mutableFloatStateOf(0f) }

                // 非首个 tab 时接管返回手势：手指左滑→页面缩小暗化，松手才回「采集」。
                PredictiveBackHandler(enabled = selectedTab != 0) { progress ->
                    try {
                        progress.collect { event ->
                            backPreview = event.progress.coerceIn(0f, 1f)
                        }
                        backPreview = 0f
                        selectedTab = 0
                    } catch (e: CancellationException) {
                        backPreview = 0f
                        throw e
                    }
                }

                LaunchedEffect(toastMessage) {
                    toastMessage?.let { msg ->
                        Toast.makeText(this@MainActivity, msg, Toast.LENGTH_SHORT).show()
                        viewModel.clearToast()
                    }
                }

                val isFullscreenSurvey = isRecording && selectedTab == 0

                Scaffold(
                    containerColor = cs.surface,
                    contentWindowInsets = WindowInsets(0, 0, 0, 0),
                    bottomBar = {
                        if (!isFullscreenSurvey) {
                            NavigationBar(containerColor = cs.surfaceContainer) {
                                NavigationBarItem(
                                    selected = selectedTab == 0,
                                    onClick = { selectedTab = 0 },
                                    icon = { Icon(Icons.Default.GpsFixed, contentDescription = null) },
                                    label = { Text("采集") }
                                )
                                NavigationBarItem(
                                    selected = selectedTab == 1,
                                    onClick = { selectedTab = 1 },
                                    icon = { Icon(Icons.Default.Map, contentDescription = null) },
                                    label = { Text("二维") }
                                )
                                NavigationBarItem(
                                    selected = selectedTab == 2,
                                    onClick = { selectedTab = 2 },
                                    icon = { Icon(Icons.Default.ViewInAr, contentDescription = null) },
                                    label = { Text("三维") }
                                )
                                NavigationBarItem(
                                    selected = selectedTab == 3,
                                    onClick = { selectedTab = 3 },
                                    icon = { Icon(Icons.Default.FolderCopy, contentDescription = null) },
                                    label = { Text("记录") }
                                )
                            }
                        }
                    }
                ) { innerPadding ->
                    Box(
                        modifier = Modifier
                            .padding(innerPadding)
                            .graphicsLayer {
                                scaleX = 1f - GeoMotion.BACK_PREVIEW_SCALE * backPreview
                                scaleY = 1f - GeoMotion.BACK_PREVIEW_SCALE * backPreview
                                alpha = 1f - GeoMotion.BACK_PREVIEW_FADE * backPreview
                            }
                    ) {
                        AnimatedContent(
                            targetState = selectedTab,
                            transitionSpec = {
                                val forward = targetState >= initialState
                                val enter = fadeIn(GeoMotion.fade()) +
                                    scaleIn(initialScale = 0.96f, animationSpec = GeoMotion.page()) +
                                    slideInHorizontally(GeoMotion.page()) { w -> if (forward) w / 14 else -w / 14 }
                                val exit = fadeOut(GeoMotion.fade()) +
                                    scaleOut(targetScale = 0.985f, animationSpec = GeoMotion.page())
                                enter togetherWith exit
                            },
                            label = "tab"
                        ) { tab ->
                        when (tab) {
                            0 -> SurveyScreen(
                                telemetry = telemetry,
                                activeSession = activeSession,
                                points = activePoints,
                                surfacePatches = surfacePatches,
                                terrain = terrainModel,
                                isRecording = isRecording,
                                staticProgress = staticProgress,
                                calibrationState = calibrationState,
                                surfaceMeasureState = surfaceMeasureState,
                                settings = settings,
                                hasLocationPermission = hasFineLocationState,
                                onRequestPermissions = { requestSurveyPermissions() },
                                onToggleRecording = { viewModel.toggleRecording() },
                                onNewSessionAndRecord = { viewModel.createNewSessionAndStartRecording(it) },
                                onCalibrateCurrentAltitude = { viewModel.calibrateCurrentAltitudeMidSurvey() },
                                onCancelCalibration = { viewModel.cancelAltitudeCalibration() },
                                onStartSurfaceMeasure = { viewModel.startSurfaceMeasureMode(it) },
                                onCaptureSurfacePoint = { viewModel.captureSurfaceMeasurePoint() },
                                onFinishSurfaceMeasure = { viewModel.finishSurfaceMeasureMode() },
                                onCancelSurfaceMeasure = { viewModel.cancelSurfaceMeasureMode() },
                                onManualControlPoint = { viewModel.recordManualPoint() },
                                onStartStaticAverage = { viewModel.startStaticControlPoint() },
                                onCancelStaticAverage = { viewModel.cancelStaticControlPoint() },
                                onCalibrateBenchmark = { viewModel.calibrateKnownElevation(it) },
                                onUpdateSettings = { viewModel.updateSettings(it) }
                            )
                            1 -> Topo2DScreen(
                                session = activeSession,
                                points = activePoints,
                                surfacePatches = surfacePatches,
                                terrain = terrainModel,
                                telemetry = telemetry,
                                settings = settings,
                                onUpdateSettings = { viewModel.updateSettings(it) },
                                onCreateSurfaceFromSelected = { type, ids, onSuccess ->
                                    viewModel.createSurfaceFromSelectedPoints(type, ids, onSuccess)
                                },
                                onDeleteSurfacePatch = { viewModel.deleteSurfacePatch(it) }
                            )
                            2 -> Terrain3DScreen(
                                session = activeSession,
                                points = activePoints,
                                terrain = terrainModel
                            )
                            3 -> RecordsScreen(
                                sessions = sessions,
                                activeSession = activeSession,
                                activePoints = activePoints,
                                onSelectSession = { viewModel.selectSession(it) },
                                onDeleteSession = { viewModel.deleteSession(it) },
                                onNewSession = {
                                    viewModel.createNewSessionAndStartRecording(null)
                                    selectedTab = 0
                                },
                                onGenerateDemo = {
                                    viewModel.generateSimulatedDemoSurvey()
                                    selectedTab = 1
                                },
                                onShareExport = { viewModel.buildExportIntent(it) },
                                onGetExportContent = { viewModel.exportContentString(it) },
                                onMessage = { msg ->
                                    Toast.makeText(this@MainActivity, msg, Toast.LENGTH_SHORT).show()
                                }
                            )
                        }
                        }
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
