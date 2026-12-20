package com.georelief.survey.ui.screens

import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Autorenew
import androidx.compose.material.icons.filled.CenterFocusStrong
import androidx.compose.material.icons.filled.GridOn
import androidx.compose.material.icons.filled.Route
import androidx.compose.material.icons.filled.ViewInAr
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilledTonalIconButton
import androidx.compose.material3.FilledTonalIconToggleButton
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButtonDefaults
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Slider
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.rememberSliderState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.georelief.survey.domain.model.SurveyPhoto
import com.georelief.survey.domain.model.SurveyPoint
import com.georelief.survey.domain.model.SurveySession
import com.georelief.survey.domain.terrain.TerrainEngine
import com.georelief.survey.domain.terrain.TerrainModel
import com.georelief.survey.ui.components.ExpressiveEmptyState
import com.georelief.survey.ui.components.Terrain3DGLView
import com.georelief.survey.ui.components.pressScale
import com.georelief.survey.ui.theme.GeoMotion
import java.util.Locale
import kotlin.math.abs

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun Terrain3DScreen(
    session: SurveySession?,
    points: List<SurveyPoint>,
    photos: List<SurveyPhoto> = emptyList(),
    terrain: TerrainModel?,
    isActive: Boolean = true,
    modifier: Modifier = Modifier
) {
    val cs = MaterialTheme.colorScheme
    val sliderState = rememberSliderState(1.6f, 0, 0.8f..5.0f)
    var showWireframe by remember { mutableStateOf(true) }
    var showTrack3D by remember { mutableStateOf(true) }
    var autoRotate by remember { mutableStateOf(false) }
    var resetTrigger by remember { mutableIntStateOf(0) }
    var resetSpinDeg by remember { mutableFloatStateOf(0f) }

    val verticalExag = sliderState.value

    val resetRotation by animateFloatAsState(
        targetValue = resetSpinDeg,
        animationSpec = GeoMotion.pop(),
        label = "resetSpin"
    )

    val orbitSpin = if (autoRotate && isActive) {
        val orbitTransition = rememberInfiniteTransition(label = "orbitIcon")
        orbitTransition.animateFloat(
            initialValue = 0f,
            targetValue = 360f,
            animationSpec = infiniteRepeatable(
                animation = tween(durationMillis = 2800, easing = LinearEasing),
                repeatMode = RepeatMode.Restart
            ),
            label = "orbitSpinAngle"
        ).value
    } else 0f

    Column(
        modifier = modifier
            .fillMaxSize()
            .statusBarsPadding()
            .padding(horizontal = 16.dp, vertical = 10.dp),
        verticalArrangement = Arrangement.spacedBy(10.dp)
    ) {
        // Large M3E 3D Viewport
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .weight(1f)
                .clip(RoundedCornerShape(28.dp))
        ) {
            Terrain3DGLView(
                terrain = terrain,
                points = points,
                photos = photos,
                verticalExaggeration = verticalExag,
                showWireframe = showWireframe,
                showTrack3D = showTrack3D,
                autoRotate = autoRotate && isActive,
                isActive = isActive,
                resetTrigger = resetTrigger,
                modifier = Modifier.fillMaxSize()
            )

            // Unified Top Overlay Row (guaranteed zero collision between elevation pill and 4 controls!)
            Row(
                modifier = Modifier
                    .align(Alignment.TopCenter)
                    .fillMaxWidth()
                    .padding(10.dp),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.Top
            ) {
                if (terrain != null) {
                    Surface(
                        color = cs.surfaceContainerHigh.copy(alpha = 0.88f),
                        shape = RoundedCornerShape(16.dp),
                        border = BorderStroke(1.dp, cs.outlineVariant.copy(alpha = 0.22f)),
                        modifier = Modifier
                            .weight(1f, fill = false)
                            .padding(end = 8.dp)
                    ) {
                        Column(modifier = Modifier.padding(horizontal = 10.dp, vertical = 6.dp)) {
                            val photoTag = if (photos.isNotEmpty()) " · ${photos.size}图" else ""
                            Text(
                                text = "${String.format(Locale.US, "%.1f", terrain.minElevM)}~${String.format(Locale.US, "%.1f", terrain.maxElevM)}m$photoTag",
                                color = cs.onSurface,
                                fontFamily = FontFamily.Monospace,
                                style = TextStyle(fontFeatureSettings = "tnum"),
                                fontWeight = FontWeight.Medium,
                                fontSize = 10.5.sp,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis
                            )
                            Spacer(Modifier.height(4.dp))
                            Box(
                                modifier = Modifier
                                    .width(82.dp)
                                    .height(4.5.dp)
                                    .clip(CircleShape)
                                    .background(
                                        Brush.horizontalGradient(
                                            listOf(
                                                Color(TerrainEngine.hypsometricArgb(0f)),
                                                Color(TerrainEngine.hypsometricArgb(0.35f)),
                                                Color(TerrainEngine.hypsometricArgb(0.7f)),
                                                Color(TerrainEngine.hypsometricArgb(1f))
                                            )
                                        )
                                    )
                            )
                        }
                    }
                } else {
                    Spacer(Modifier.width(1.dp))
                }

                // Top-right Animated Icon Controls (Wireframe, Track, Turntable Auto-Orbit, Reset)
                Row(
                    horizontalArrangement = Arrangement.spacedBy(5.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    FilledTonalIconToggleButton(
                        checked = showWireframe,
                        onCheckedChange = { showWireframe = it },
                        shape = CircleShape,
                        modifier = Modifier
                            .size(36.dp)
                            .pressScale()
                    ) {
                        Icon(Icons.Default.GridOn, contentDescription = "线框", modifier = Modifier.size(16.dp))
                    }
                    FilledTonalIconToggleButton(
                        checked = showTrack3D,
                        onCheckedChange = { showTrack3D = it },
                        shape = CircleShape,
                        modifier = Modifier
                            .size(36.dp)
                            .pressScale()
                    ) {
                        Icon(Icons.Default.Route, contentDescription = "航迹", modifier = Modifier.size(16.dp))
                    }
                    FilledTonalIconToggleButton(
                        checked = autoRotate,
                        onCheckedChange = { autoRotate = it },
                        shape = CircleShape,
                        modifier = Modifier
                            .size(36.dp)
                            .pressScale()
                    ) {
                        Icon(
                            Icons.Default.Autorenew,
                            contentDescription = "自动环绕",
                            modifier = Modifier
                                .size(17.dp)
                                .graphicsLayer { rotationZ = if (autoRotate) orbitSpin else 0f }
                        )
                    }
                    FilledTonalIconButton(
                        onClick = {
                            autoRotate = false
                            resetTrigger++
                            resetSpinDeg += 180f
                        },
                        shape = CircleShape,
                        colors = IconButtonDefaults.filledTonalIconButtonColors(
                            containerColor = cs.surfaceContainerHigh.copy(alpha = 0.90f),
                            contentColor = cs.primary
                        ),
                        modifier = Modifier
                            .size(36.dp)
                            .pressScale()
                    ) {
                        Icon(
                            Icons.Default.CenterFocusStrong,
                            contentDescription = "重置视角",
                            modifier = Modifier
                                .size(17.dp)
                                .graphicsLayer { rotationZ = resetRotation }
                        )
                    }
                }
            }

            // Bottom subtle touch gesture hint inside viewport
            if (terrain != null) {
                Surface(
                    color = Color.Black.copy(alpha = 0.42f),
                    shape = CircleShape,
                    modifier = Modifier
                        .align(Alignment.BottomCenter)
                        .padding(bottom = 10.dp)
                ) {
                    Text(
                        text = if (autoRotate) "自动环绕中 · 触摸即可接管视角" else "单指旋转 · 轻滑惯性 · 双指缩放",
                        color = Color.White.copy(alpha = 0.78f),
                        fontSize = 10.sp,
                        modifier = Modifier.padding(horizontal = 12.dp, vertical = 4.dp)
                    )
                }
            }

            if (terrain == null) {
                Box(Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
                    ExpressiveEmptyState(
                        icon = Icons.Default.ViewInAr,
                        title = "暂无三维地形模型",
                        subtitle = "完成测绘采点或在「记录」中生成模拟山地数据后可 360° 检视",
                        darkSurface = true,
                        animate = isActive
                    )
                }
            }
        }

        // Bottom Exaggeration Control Deck (120fps GPU uniform + quick presets!)
        Surface(
            color = cs.surfaceContainerLow,
            shape = RoundedCornerShape(24.dp),
            modifier = Modifier.fillMaxWidth()
        ) {
            Column(
                modifier = Modifier.padding(horizontal = 16.dp, vertical = 12.dp),
                verticalArrangement = Arrangement.spacedBy(6.dp)
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Text(
                        text = session?.name ?: "三维地形",
                        color = cs.onSurface,
                        fontWeight = FontWeight.SemiBold,
                        fontSize = 14.sp,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                        modifier = Modifier.weight(1f)
                    )
                    Spacer(Modifier.width(8.dp))
                    Surface(
                        color = cs.primaryContainer,
                        shape = CircleShape
                    ) {
                        Text(
                            text = "${String.format(Locale.US, "%.1f", verticalExag)}×",
                            color = cs.onPrimaryContainer,
                            fontFamily = FontFamily.Monospace,
                            style = TextStyle(fontFeatureSettings = "tnum"),
                            fontWeight = FontWeight.Bold,
                            fontSize = 12.sp,
                            modifier = Modifier.padding(horizontal = 10.dp, vertical = 3.dp)
                        )
                    }
                }
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Text(
                        text = "高程夸张倍率",
                        color = cs.onSurfaceVariant,
                        fontSize = 11.sp
                    )
                    Row(
                        horizontalArrangement = Arrangement.spacedBy(6.dp),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        listOf(1.0f, 1.6f, 3.0f).forEach { preset ->
                            val isActive = abs(verticalExag - preset) < 0.08f
                            FilterChip(
                                selected = isActive,
                                onClick = { sliderState.value = preset },
                                label = {
                                    Text(
                                        text = "${String.format(Locale.US, "%.1f", preset)}×",
                                        fontFamily = FontFamily.Monospace,
                                        style = TextStyle(fontFeatureSettings = "tnum"),
                                        fontSize = 11.sp
                                    )
                                },
                                shape = CircleShape
                            )
                        }
                    }
                }
                Slider(
                    state = sliderState,
                    onValueChange = { sliderState.value = it }
                )
            }
        }
    }
}
