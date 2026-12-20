package com.georelief.survey.ui.screens

import android.content.Intent
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.expandVertically
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.shrinkVertically
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.AreaChart
import androidx.compose.material.icons.filled.Check
import androidx.compose.material.icons.filled.CropSquare
import androidx.compose.material.icons.filled.Delete
import androidx.compose.material.icons.filled.Height
import androidx.compose.material.icons.filled.Landscape
import androidx.compose.material.icons.filled.Layers
import androidx.compose.material.icons.filled.PhotoCamera
import androidx.compose.material.icons.filled.Terrain
import androidx.compose.material.icons.filled.TouchApp
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.Checkbox
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.FilledTonalIconButton
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.VerticalDivider
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.georelief.survey.domain.fusion.OrientationMath
import com.georelief.survey.domain.model.CameraAttitudeState
import com.georelief.survey.domain.model.LiveTelemetry
import com.georelief.survey.domain.model.SurfacePatch
import com.georelief.survey.domain.model.SurfacePatchType
import com.georelief.survey.domain.model.SurveyPhoto
import com.georelief.survey.domain.model.SurveyPoint
import com.georelief.survey.domain.model.SurveySession
import com.georelief.survey.domain.model.SurveySettings
import com.georelief.survey.domain.terrain.SurfacePatchEngine
import com.georelief.survey.domain.terrain.TerrainModel
import com.georelief.survey.ui.components.ElevationProfileChart
import com.georelief.survey.ui.components.PhotoDetailDialog
import com.georelief.survey.ui.components.RollingCountText
import com.georelief.survey.ui.components.StaggeredEntrance
import com.georelief.survey.ui.components.Terrain2DCanvas
import com.georelief.survey.ui.components.pressScale
import com.georelief.survey.ui.theme.GeoMotion
import kotlinx.coroutines.flow.StateFlow
import java.util.Locale

@Composable
fun Topo2DScreen(
    session: SurveySession?,
    points: List<SurveyPoint>,
    photos: List<SurveyPhoto> = emptyList(),
    surfacePatches: List<SurfacePatch>,
    terrain: TerrainModel?,
    telemetryFlow: StateFlow<LiveTelemetry>,
    orientationFlow: StateFlow<CameraAttitudeState>,
    settings: SurveySettings,
    isActive: Boolean = true,
    onUpdateSettings: ((SurveySettings) -> SurveySettings) -> Unit,
    onCreateSurfaceFromSelected: (SurfacePatchType, Set<Long>, () -> Unit) -> Unit,
    onDeleteSurfacePatch: (Long) -> Unit,
    onSharePhoto: (SurveyPhoto) -> Intent? = { null },
    onDeletePhoto: (SurveyPhoto) -> Unit = {},
    modifier: Modifier = Modifier
) {
    val cs = MaterialTheme.colorScheme
    var showGrid by remember { mutableStateOf(true) }
    var showTrack by remember { mutableStateOf(true) }
    var showLabels by remember { mutableStateOf(true) }
    var showPhotos by remember { mutableStateOf(true) }
    var showLayerMenu by remember { mutableStateOf(false) }

    var isSelectingPoints by remember(session?.id) { mutableStateOf(false) }
    var selectedPointIds by remember(session?.id) { mutableStateOf<Set<Long>>(emptySet()) }
    var showPointListDialog by remember { mutableStateOf(false) }
    var inspectingPhoto by remember { mutableStateOf<SurveyPhoto?>(null) }

    Column(
        modifier = modifier
            .fillMaxSize()
            .statusBarsPadding()
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 16.dp, vertical = 10.dp),
        verticalArrangement = Arrangement.spacedBy(10.dp)
    ) {
        // Header + Mode & Layer Controls
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(8.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            Column(Modifier.weight(1f)) {
                Text(
                    text = session?.name ?: "二维地形",
                    style = MaterialTheme.typography.titleMedium,
                    fontWeight = FontWeight.Bold,
                    color = cs.onSurface,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
                if (terrain != null) {
                    Text(
                        text = "格网 ${String.format(Locale.US, "%.1f", terrain.cellSizeM)}m · 等高距 ${String.format(Locale.US, "%.2f", terrain.stats.effectiveContourIntervalM)}m",
                        color = cs.onSurfaceVariant,
                        fontFamily = FontFamily.Monospace,
                        style = TextStyle(fontFeatureSettings = "tnum"),
                        fontSize = 11.sp,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis
                    )
                }
            }

            Row(
                horizontalArrangement = Arrangement.spacedBy(6.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                FilterChip(
                    selected = isSelectingPoints,
                    onClick = {
                        isSelectingPoints = !isSelectingPoints
                        if (!isSelectingPoints) selectedPointIds = emptySet()
                    },
                    leadingIcon = {
                        Icon(Icons.Default.TouchApp, contentDescription = null, modifier = Modifier.size(16.dp))
                    },
                    label = { Text(if (isSelectingPoints) "退出选点" else "平地/坡面", fontSize = 12.sp, maxLines = 1) },
                    shape = CircleShape
                )

                Box {
                    FilledTonalIconButton(
                        onClick = { showLayerMenu = true },
                        shape = CircleShape,
                        modifier = Modifier
                            .size(40.dp)
                            .pressScale()
                    ) {
                        Icon(Icons.Default.Layers, contentDescription = "图层", modifier = Modifier.size(18.dp))
                    }
                    DropdownMenu(
                        expanded = showLayerMenu,
                        onDismissRequest = { showLayerMenu = false },
                        shape = RoundedCornerShape(18.dp)
                    ) {
                        DropdownMenuItem(
                            text = { Text("轨迹点") },
                            trailingIcon = { if (showTrack) Icon(Icons.Default.Check, null, tint = cs.primary) },
                            onClick = { showTrack = !showTrack }
                        )
                        DropdownMenuItem(
                            text = { Text("高程标注") },
                            trailingIcon = { if (showLabels) Icon(Icons.Default.Check, null, tint = cs.primary) },
                            onClick = { showLabels = !showLabels }
                        )
                        DropdownMenuItem(
                            text = { Text("照片方位") },
                            trailingIcon = { if (showPhotos) Icon(Icons.Default.Check, null, tint = cs.primary) },
                            onClick = { showPhotos = !showPhotos }
                        )
                        DropdownMenuItem(
                            text = { Text("米制网格") },
                            trailingIcon = { if (showGrid) Icon(Icons.Default.Check, null, tint = cs.primary) },
                            onClick = { showGrid = !showGrid }
                        )
                    }
                }
            }
        }

        // Labeled Contour Interval Strip
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .horizontalScroll(rememberScrollState()),
            horizontalArrangement = Arrangement.spacedBy(8.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            Text(
                text = "等高距",
                color = cs.onSurfaceVariant,
                fontSize = 11.sp,
                fontWeight = FontWeight.Medium,
                modifier = Modifier.padding(end = 2.dp)
            )
            listOf(0.2, 0.5, 1.0, 2.0, 5.0).forEach { ci ->
                FilterChip(
                    selected = settings.contourIntervalM == ci,
                    onClick = { onUpdateSettings { it.copy(contourIntervalM = ci) } },
                    label = {
                        Text(
                            text = "${ci}m",
                            fontFamily = FontFamily.Monospace,
                            style = TextStyle(fontFeatureSettings = "tnum"),
                            fontSize = 12.sp
                        )
                    },
                    shape = CircleShape
                )
            }
        }

        // Hardware-cached 2D Contour Map (isolated from high-frequency telemetry!)
        Terrain2DCanvas(
            terrain = terrain,
            points = points,
            telemetryFlow = telemetryFlow,
            orientationFlow = orientationFlow,
            isLiveSession = session != null && !session.isSimulated,
            isActive = isActive,
            showGrid = showGrid,
            showTrack = showTrack,
            showContourLabels = showLabels,
            surfacePatches = surfacePatches,
            selectedPointIds = selectedPointIds,
            onPointTapped = if (isSelectingPoints) { pt ->
                selectedPointIds = if (pt.id in selectedPointIds) {
                    selectedPointIds - pt.id
                } else {
                    selectedPointIds + pt.id
                }
            } else null,
            photos = photos,
            showPhotos = showPhotos,
            modifier = Modifier
                .fillMaxWidth()
                .height(386.dp)
        )

        // Animated Interactive Flat / Slope Surface Creation Panel
        AnimatedVisibility(
            visible = isSelectingPoints,
            enter = expandVertically(GeoMotion.pop()) + fadeIn(GeoMotion.fade()),
            exit = shrinkVertically(GeoMotion.snappy()) + fadeOut(GeoMotion.fade())
        ) {
            Surface(
                color = cs.secondaryContainer.copy(alpha = 0.78f),
                shape = RoundedCornerShape(24.dp),
                border = BorderStroke(1.dp, cs.outlineVariant.copy(alpha = 0.25f)),
                modifier = Modifier.fillMaxWidth()
            ) {
                Column(
                    modifier = Modifier.padding(14.dp),
                    verticalArrangement = Arrangement.spacedBy(10.dp)
                ) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Column(Modifier.weight(1f)) {
                            Row(
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(4.dp)
                            ) {
                                Text(
                                    text = "已选取",
                                    color = cs.onSecondaryContainer,
                                    fontWeight = FontWeight.Bold,
                                    fontSize = 13.sp
                                )
                                RollingCountText(
                                    count = selectedPointIds.size,
                                    suffix = " 个测点",
                                    color = cs.primary,
                                    fontSize = 13.sp
                                )
                                Text(
                                    text = "（需 ≥3）",
                                    color = cs.onSecondaryContainer.copy(alpha = 0.75f),
                                    fontSize = 11.sp
                                )
                            }
                            Text(
                                text = "直接点击上方地图测点，或打开列表精准勾选",
                                color = cs.onSecondaryContainer.copy(alpha = 0.8f),
                                fontSize = 11.sp
                            )
                        }
                        FilledTonalButton(
                            onClick = { showPointListDialog = true },
                            shape = CircleShape,
                            contentPadding = PaddingValues(horizontal = 12.dp, vertical = 4.dp),
                            modifier = Modifier.pressScale()
                        ) {
                            Text("列表选点", fontSize = 12.sp)
                        }
                    }

                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Button(
                            onClick = {
                                onCreateSurfaceFromSelected(SurfacePatchType.FLAT, selectedPointIds) {
                                    selectedPointIds = emptySet()
                                    isSelectingPoints = false
                                }
                            },
                            enabled = selectedPointIds.size >= 3,
                            shape = CircleShape,
                            contentPadding = PaddingValues(horizontal = 12.dp, vertical = 8.dp),
                            modifier = Modifier
                                .weight(1f)
                                .pressScale(enabled = selectedPointIds.size >= 3)
                        ) {
                            Icon(Icons.Default.CropSquare, contentDescription = null, modifier = Modifier.size(16.dp))
                            Spacer(Modifier.width(4.dp))
                            Text("生成平地", fontSize = 13.sp, fontWeight = FontWeight.SemiBold, maxLines = 1)
                        }

                        FilledTonalButton(
                            onClick = {
                                onCreateSurfaceFromSelected(SurfacePatchType.SLOPE, selectedPointIds) {
                                    selectedPointIds = emptySet()
                                    isSelectingPoints = false
                                }
                            },
                            enabled = selectedPointIds.size >= 3,
                            shape = CircleShape,
                            contentPadding = PaddingValues(horizontal = 12.dp, vertical = 8.dp),
                            modifier = Modifier
                                .weight(1f)
                                .pressScale(enabled = selectedPointIds.size >= 3)
                        ) {
                            Icon(Icons.Default.Landscape, contentDescription = null, modifier = Modifier.size(16.dp))
                            Spacer(Modifier.width(4.dp))
                            Text("生成坡面", fontSize = 13.sp, fontWeight = FontWeight.SemiBold, maxLines = 1)
                        }

                        TextButton(
                            onClick = { selectedPointIds = emptySet() },
                            enabled = selectedPointIds.isNotEmpty()
                        ) {
                            Text("清空", fontSize = 12.sp)
                        }
                    }
                }
            }
        }

        // Generated Flat / Slope Surface Patches Card
        AnimatedVisibility(
            visible = surfacePatches.isNotEmpty(),
            enter = expandVertically(GeoMotion.pop()) + fadeIn(GeoMotion.fade()),
            exit = shrinkVertically(GeoMotion.snappy()) + fadeOut(GeoMotion.fade())
        ) {
            Surface(
                color = cs.surfaceContainerLow,
                shape = RoundedCornerShape(24.dp),
                modifier = Modifier.fillMaxWidth()
            ) {
                Column(
                    modifier = Modifier.padding(16.dp),
                    verticalArrangement = Arrangement.spacedBy(10.dp)
                ) {
                    Text(
                        text = "已生成平地 / 坡面 (${surfacePatches.size})",
                        color = cs.onSurface,
                        fontWeight = FontWeight.SemiBold,
                        fontSize = 13.sp
                    )
                    surfacePatches.forEachIndexed { idx, patch ->
                        if (idx > 0) HorizontalDivider(color = cs.outlineVariant.copy(alpha = 0.22f))
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
                                Row(
                                    verticalAlignment = Alignment.CenterVertically,
                                    horizontalArrangement = Arrangement.spacedBy(6.dp)
                                ) {
                                    Surface(
                                        color = if (patch.type == SurfacePatchType.FLAT) cs.primaryContainer else cs.tertiaryContainer,
                                        shape = CircleShape
                                    ) {
                                        Text(
                                            text = patch.type.label,
                                            color = if (patch.type == SurfacePatchType.FLAT) cs.onPrimaryContainer else cs.onTertiaryContainer,
                                            fontSize = 10.sp,
                                            fontWeight = FontWeight.SemiBold,
                                            modifier = Modifier.padding(horizontal = 7.dp, vertical = 2.dp)
                                        )
                                    }
                                    Text(
                                        text = "${patch.name} · ${patch.sourcePointIds.size} 点",
                                        color = cs.onSurface,
                                        fontWeight = FontWeight.Medium,
                                        fontSize = 13.sp
                                    )
                                }
                                val detail = if (patch.type == SurfacePatchType.FLAT) {
                                    "高程 ${String.format(Locale.US, "%.2f", patch.planeC)}m · 面积 ${String.format(Locale.US, "%.1f", patch.areaM2)}㎡ · RMSE ${String.format(Locale.US, "%.2f", patch.rmseM)}m"
                                } else {
                                    val dir = SurfacePatchEngine.formatAspectDirection(patch.aspectDeg)
                                    "坡度 ${String.format(Locale.US, "%.1f", patch.slopeDeg)}°(${dir}坡) · 面积 ${String.format(Locale.US, "%.1f", patch.areaM2)}㎡ · RMSE ${String.format(Locale.US, "%.2f", patch.rmseM)}m"
                                }
                                Text(
                                    text = detail,
                                    color = cs.onSurfaceVariant,
                                    fontFamily = FontFamily.Monospace,
                                    style = TextStyle(fontFeatureSettings = "tnum"),
                                    fontSize = 11.sp
                                )
                            }
                            IconButton(
                                onClick = { onDeleteSurfacePatch(patch.id) },
                                modifier = Modifier.size(36.dp)
                            ) {
                                Icon(
                                    Icons.Default.Delete,
                                    contentDescription = "删除面片",
                                    tint = cs.error,
                                    modifier = Modifier.size(18.dp)
                                )
                            }
                        }
                    }
                }
            }
        }

        // Upgraded 3-Metric Analytics Card
        AnimatedVisibility(
            visible = terrain != null,
            enter = expandVertically(GeoMotion.page()) + fadeIn(GeoMotion.fade()),
            exit = shrinkVertically(GeoMotion.snappy()) + fadeOut(GeoMotion.fade())
        ) {
            terrain?.let { t ->
                val s = t.stats
                StaggeredEntrance(index = 0) {
                    Surface(
                        color = cs.surfaceContainerLow,
                        shape = RoundedCornerShape(24.dp),
                        modifier = Modifier.fillMaxWidth()
                    ) {
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .padding(horizontal = 12.dp, vertical = 14.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            MetricTile(
                                icon = Icons.Default.AreaChart,
                                label = "覆盖面积",
                                value = "${String.format(Locale.US, "%.0f", s.coveredAreaM2)}㎡",
                                modifier = Modifier.weight(1f)
                            )
                            VerticalDivider(
                                modifier = Modifier.height(32.dp),
                                color = cs.outlineVariant.copy(alpha = 0.30f)
                            )
                            MetricTile(
                                icon = Icons.Default.Height,
                                label = "高程落差",
                                value = "${String.format(Locale.US, "%.2f", s.elevSpanM)}m",
                                modifier = Modifier.weight(1f)
                            )
                            VerticalDivider(
                                modifier = Modifier.height(32.dp),
                                color = cs.outlineVariant.copy(alpha = 0.30f)
                            )
                            MetricTile(
                                icon = Icons.Default.Terrain,
                                label = "均/最大坡",
                                value = "${String.format(Locale.US, "%.1f", s.avgSlopeDeg)}°/${String.format(Locale.US, "%.1f", s.maxSlopeDeg)}°",
                                modifier = Modifier.weight(1f)
                            )
                        }
                    }
                }
            }
        }

        // Animated Elevation Profile Chart
        StaggeredEntrance(index = 1) {
            ElevationProfileChart(
                points = points,
                modifier = Modifier.fillMaxWidth()
            )
        }

        // Oriented Photos Strip
        AnimatedVisibility(
            visible = photos.isNotEmpty(),
            enter = expandVertically(GeoMotion.page()) + fadeIn(GeoMotion.fade()),
            exit = shrinkVertically(GeoMotion.snappy()) + fadeOut(GeoMotion.fade())
        ) {
            Surface(
                color = cs.surfaceContainerLow,
                shape = RoundedCornerShape(24.dp),
                modifier = Modifier.fillMaxWidth()
            ) {
                Column(
                    modifier = Modifier.padding(16.dp),
                    verticalArrangement = Arrangement.spacedBy(10.dp)
                ) {
                    Text(
                        text = "照片与视线方位 (${photos.size})",
                        color = cs.onSurface,
                        fontWeight = FontWeight.SemiBold,
                        fontSize = 13.sp
                    )
                    LazyRow(
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        modifier = Modifier.fillMaxWidth()
                    ) {
                        items(photos, key = { "topo-photo-${it.id}" }, contentType = { "topo-photo" }) { ph ->
                            Surface(
                                color = cs.surfaceContainerHigh,
                                shape = RoundedCornerShape(18.dp),
                                modifier = Modifier
                                    .clip(RoundedCornerShape(18.dp))
                                    .clickable { inspectingPhoto = ph }
                                    .pressScale()
                            ) {
                                Row(
                                    modifier = Modifier.padding(horizontal = 12.dp, vertical = 10.dp),
                                    verticalAlignment = Alignment.CenterVertically,
                                    horizontalArrangement = Arrangement.spacedBy(7.dp)
                                ) {
                                    Icon(
                                        Icons.Default.PhotoCamera,
                                        contentDescription = null,
                                        tint = cs.primary,
                                        modifier = Modifier.size(16.dp)
                                    )
                                    Column {
                                        val eqTag = ph.equivFocal35mm?.let { " · ${String.format(Locale.US, "%.0f", it)}mm" } ?: ""
                                        Text(
                                            text = "${ph.photoCode} · ${ph.directionLabel}$eqTag",
                                            color = cs.onSurface,
                                            fontWeight = FontWeight.SemiBold,
                                            fontSize = 12.sp
                                        )
                                        Text(
                                            text = "${OrientationMath.formatPitchSummary(ph.pitchDeg)} · ${String.format(Locale.US, "%.2f", ph.fusedAltM)}m",
                                            color = cs.onSurfaceVariant,
                                            fontFamily = FontFamily.Monospace,
                                            style = TextStyle(fontFeatureSettings = "tnum"),
                                            fontSize = 10.sp
                                        )
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        Spacer(Modifier.height(4.dp))
    }

    inspectingPhoto?.let { ph ->
        PhotoDetailDialog(
            photo = ph,
            onDismiss = { inspectingPhoto = null },
            onSharePhoto = onSharePhoto,
            onDeletePhoto = onDeletePhoto
        )
    }

    if (showPointListDialog) {
        AlertDialog(
            onDismissRequest = { showPointListDialog = false },
            shape = RoundedCornerShape(28.dp),
            title = { Text("选取已测点 (${selectedPointIds.size}/${points.size})") },
            text = {
                if (points.isEmpty()) {
                    Text("当前测区暂无已测点", color = cs.onSurfaceVariant, fontSize = 13.sp)
                } else {
                    LazyColumn(
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(340.dp),
                        verticalArrangement = Arrangement.spacedBy(4.dp)
                    ) {
                        itemsIndexed(points, key = { _, pt -> "dlg-pt-${pt.id}" }) { idx, pt ->
                            val checked = pt.id in selectedPointIds
                            Row(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .clip(RoundedCornerShape(12.dp))
                                    .clickable {
                                        selectedPointIds = if (checked) {
                                            selectedPointIds - pt.id
                                        } else {
                                            selectedPointIds + pt.id
                                        }
                                    }
                                    .padding(vertical = 2.dp),
                                verticalAlignment = Alignment.CenterVertically
                            ) {
                                Checkbox(
                                    checked = checked,
                                    onCheckedChange = { isChecked ->
                                        selectedPointIds = if (isChecked) {
                                            selectedPointIds + pt.id
                                        } else {
                                            selectedPointIds - pt.id
                                        }
                                    }
                                )
                                Column(Modifier.weight(1f)) {
                                    Text(
                                        text = "#${idx + 1} ${if (pt.note.isNotBlank()) pt.note else "测点"} · ${String.format(Locale.US, "%.2f", pt.fusedAltM)}m",
                                        fontSize = 12.sp,
                                        fontWeight = if (pt.isControlPoint) FontWeight.SemiBold else FontWeight.Normal,
                                        maxLines = 1,
                                        overflow = TextOverflow.Ellipsis
                                    )
                                    Text(
                                        text = "E ${String.format(Locale.US, "%.1f", pt.eastM)}m, N ${String.format(Locale.US, "%.1f", pt.northM)}m",
                                        fontSize = 11.sp,
                                        color = cs.onSurfaceVariant,
                                        fontFamily = FontFamily.Monospace,
                                        style = TextStyle(fontFeatureSettings = "tnum")
                                    )
                                }
                            }
                        }
                    }
                }
            },
            confirmButton = {
                Button(onClick = { showPointListDialog = false }, shape = CircleShape) { Text("确定") }
            },
            dismissButton = {
                TextButton(onClick = { selectedPointIds = emptySet() }) { Text("清空") }
            }
        )
    }
}

@Composable
private fun MetricTile(
    icon: ImageVector,
    label: String,
    value: String,
    modifier: Modifier = Modifier
) {
    val cs = MaterialTheme.colorScheme
    Column(
        modifier = modifier.padding(horizontal = 4.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(3.dp)
    ) {
        Row(
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(3.dp)
        ) {
            Icon(icon, contentDescription = null, tint = cs.primary, modifier = Modifier.size(13.dp))
            Text(label, color = cs.onSurfaceVariant, fontSize = 11.sp, maxLines = 1)
        }
        Text(
            text = value,
            color = cs.onSurface,
            fontFamily = FontFamily.Monospace,
            style = TextStyle(fontFeatureSettings = "tnum"),
            fontWeight = FontWeight.Bold,
            fontSize = 13.sp,
            maxLines = 1
        )
    }
}
