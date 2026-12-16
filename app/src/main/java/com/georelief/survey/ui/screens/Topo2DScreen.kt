package com.georelief.survey.ui.screens

import android.content.Intent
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
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Check
import androidx.compose.material.icons.filled.CropSquare
import androidx.compose.material.icons.filled.Delete
import androidx.compose.material.icons.filled.Landscape
import androidx.compose.material.icons.filled.Layers
import androidx.compose.material.icons.filled.PhotoCamera
import androidx.compose.material.icons.filled.TouchApp
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.Checkbox
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.FilledTonalIconButton
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.georelief.survey.domain.fusion.OrientationMath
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
import com.georelief.survey.ui.components.Terrain2DCanvas
import java.util.Locale

@Composable
fun Topo2DScreen(
    session: SurveySession?,
    points: List<SurveyPoint>,
    photos: List<SurveyPhoto> = emptyList(),
    surfacePatches: List<SurfacePatch>,
    terrain: TerrainModel?,
    telemetry: LiveTelemetry,
    settings: SurveySettings,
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
        // Minimal Header + Layer Menu
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Column(Modifier.weight(1f)) {
                Text(
                    text = session?.name ?: "二维地形",
                    style = MaterialTheme.typography.titleMedium,
                    color = cs.onSurface
                )
                if (terrain != null) {
                    Text(
                        text = "格网 ${String.format(Locale.US, "%.1f", terrain.cellSizeM)}m · 等高距 ${String.format(Locale.US, "%.2f", terrain.stats.effectiveContourIntervalM)}m",
                        color = cs.onSurfaceVariant,
                        fontSize = 11.sp
                    )
                }
            }

            Row(
                horizontalArrangement = Arrangement.spacedBy(8.dp),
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
                    label = { Text(if (isSelectingPoints) "退出选点" else "平地/坡面", fontSize = 12.sp) },
                    shape = CircleShape
                )

                Box {
                    FilledTonalIconButton(
                        onClick = { showLayerMenu = true },
                        shape = CircleShape,
                        modifier = Modifier.size(40.dp)
                    ) {
                        Icon(Icons.Default.Layers, contentDescription = "图层", modifier = Modifier.size(18.dp))
                    }
                    DropdownMenu(
                        expanded = showLayerMenu,
                        onDismissRequest = { showLayerMenu = false }
                    ) {
                        DropdownMenuItem(
                            text = { Text("轨迹点") },
                            trailingIcon = { if (showTrack) Icon(Icons.Default.Check, null) },
                            onClick = { showTrack = !showTrack }
                        )
                        DropdownMenuItem(
                            text = { Text("高程标注") },
                            trailingIcon = { if (showLabels) Icon(Icons.Default.Check, null) },
                            onClick = { showLabels = !showLabels }
                        )
                        DropdownMenuItem(
                            text = { Text("照片方位") },
                            trailingIcon = { if (showPhotos) Icon(Icons.Default.Check, null) },
                            onClick = { showPhotos = !showPhotos }
                        )
                        DropdownMenuItem(
                            text = { Text("米制网格") },
                            trailingIcon = { if (showGrid) Icon(Icons.Default.Check, null) },
                            onClick = { showGrid = !showGrid }
                        )
                    }
                }
            }
        }

        // Contour Interval Pills
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .horizontalScroll(rememberScrollState()),
            horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            listOf(0.2, 0.5, 1.0, 2.0, 5.0).forEach { ci ->
                FilterChip(
                    selected = settings.contourIntervalM == ci,
                    onClick = { onUpdateSettings { it.copy(contourIntervalM = ci) } },
                    label = { Text("${ci}m", fontSize = 12.sp) },
                    shape = CircleShape
                )
            }
        }

        // Large 2D Contour Map (Tap points when in selection mode)
        Terrain2DCanvas(
            terrain = terrain,
            points = points,
            liveTelemetry = telemetry,
            isLiveSession = session != null && !session.isSimulated,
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
                .height(380.dp)
        )

        // Interactive Flat / Slope Surface Creation Panel
        if (isSelectingPoints) {
            Surface(
                color = cs.secondaryContainer.copy(alpha = 0.72f),
                shape = RoundedCornerShape(24.dp),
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
                            Text(
                                text = "已选取 ${selectedPointIds.size} 个测点（需 ≥3 个点）",
                                color = cs.onSecondaryContainer,
                                fontWeight = FontWeight.Bold,
                                fontSize = 13.sp
                            )
                            Text(
                                text = "直接点击上方地图上的测点，或从列表精准勾选",
                                color = cs.onSecondaryContainer.copy(alpha = 0.8f),
                                fontSize = 11.sp
                            )
                        }
                        TextButton(
                            onClick = { showPointListDialog = true },
                            contentPadding = PaddingValues(horizontal = 10.dp, vertical = 4.dp)
                        ) {
                            Text("列表选点", fontSize = 12.sp)
                        }
                    }

                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(8.dp)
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
                            modifier = Modifier.weight(1f)
                        ) {
                            Icon(Icons.Default.CropSquare, contentDescription = null, modifier = Modifier.size(16.dp))
                            Spacer(Modifier.width(4.dp))
                            Text("生成平地", fontSize = 13.sp, fontWeight = FontWeight.SemiBold)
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
                            modifier = Modifier.weight(1f)
                        ) {
                            Icon(Icons.Default.Landscape, contentDescription = null, modifier = Modifier.size(16.dp))
                            Spacer(Modifier.width(4.dp))
                            Text("生成坡面", fontSize = 13.sp, fontWeight = FontWeight.SemiBold)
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

        // Generated Flat / Slope Surface Patches List
        if (surfacePatches.isNotEmpty()) {
            Surface(
                color = cs.surfaceContainerLow,
                shape = RoundedCornerShape(24.dp),
                modifier = Modifier.fillMaxWidth()
            ) {
                Column(
                    modifier = Modifier.padding(14.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    Text(
                        text = "已生成平地 / 坡面 (${surfacePatches.size})",
                        color = cs.onSurface,
                        fontWeight = FontWeight.SemiBold,
                        fontSize = 13.sp
                    )
                    surfacePatches.forEach { patch ->
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Column(Modifier.weight(1f)) {
                                Text(
                                    text = "${patch.name} · ${patch.sourcePointIds.size} 点",
                                    color = cs.onSurface,
                                    fontWeight = FontWeight.Medium,
                                    fontSize = 13.sp
                                )
                                val detail = if (patch.type == SurfacePatchType.FLAT) {
                                    "统一高程 ${String.format(Locale.US, "%.2f", patch.planeC)}m · 面积 ${String.format(Locale.US, "%.1f", patch.areaM2)}㎡ · RMSE ${String.format(Locale.US, "%.2f", patch.rmseM)}m"
                                } else {
                                    val dir = SurfacePatchEngine.formatAspectDirection(patch.aspectDeg)
                                    "坡度 ${String.format(Locale.US, "%.1f", patch.slopeDeg)}°(${dir}坡) · 面积 ${String.format(Locale.US, "%.1f", patch.areaM2)}㎡ · RMSE ${String.format(Locale.US, "%.2f", patch.rmseM)}m"
                                }
                                Text(
                                    text = detail,
                                    color = cs.onSurfaceVariant,
                                    fontFamily = FontFamily.Monospace,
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

        // Compact 3-Metric Strip
        if (terrain != null) {
            val s = terrain.stats
            Surface(
                color = cs.surfaceContainerLow,
                shape = RoundedCornerShape(24.dp),
                modifier = Modifier.fillMaxWidth()
            ) {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(horizontal = 18.dp, vertical = 12.dp),
                    horizontalArrangement = Arrangement.SpaceBetween
                ) {
                    MetricCol("面积", "${String.format(Locale.US, "%.0f", s.coveredAreaM2)}㎡")
                    MetricCol("高差", "${String.format(Locale.US, "%.2f", s.elevSpanM)}m")
                    MetricCol("坡度", "${String.format(Locale.US, "%.1f", s.avgSlopeDeg)}°/${String.format(Locale.US, "%.1f", s.maxSlopeDeg)}°")
                }
            }
        }

        ElevationProfileChart(
            points = points,
            modifier = Modifier.fillMaxWidth()
        )

        if (photos.isNotEmpty()) {
            Surface(
                color = cs.surfaceContainerLow,
                shape = RoundedCornerShape(24.dp),
                modifier = Modifier.fillMaxWidth()
            ) {
                Column(
                    modifier = Modifier.padding(14.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    Text(
                        text = "照片与视线方位 (${photos.size})",
                        color = cs.onSurface,
                        fontWeight = FontWeight.SemiBold,
                        fontSize = 13.sp
                    )
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .horizontalScroll(rememberScrollState()),
                        horizontalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        photos.forEach { ph ->
                            Surface(
                                color = cs.surfaceContainerHigh,
                                shape = RoundedCornerShape(18.dp),
                                modifier = Modifier.clickable { inspectingPhoto = ph }
                            ) {
                                Row(
                                    modifier = Modifier.padding(horizontal = 12.dp, vertical = 9.dp),
                                    verticalAlignment = Alignment.CenterVertically,
                                    horizontalArrangement = Arrangement.spacedBy(6.dp)
                                ) {
                                    Icon(Icons.Default.PhotoCamera, contentDescription = null, tint = cs.primary, modifier = Modifier.size(16.dp))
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
            title = { Text("选取已测点 (${selectedPointIds.size}/${points.size})") },
            text = {
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(320.dp)
                        .verticalScroll(rememberScrollState()),
                    verticalArrangement = Arrangement.spacedBy(4.dp)
                ) {
                    if (points.isEmpty()) {
                        Text("当前测区暂无已测点", color = cs.onSurfaceVariant, fontSize = 13.sp)
                    } else {
                        points.forEachIndexed { idx, pt ->
                            val checked = pt.id in selectedPointIds
                            Row(
                                modifier = Modifier.fillMaxWidth(),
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
                                        fontWeight = if (pt.isControlPoint) FontWeight.SemiBold else FontWeight.Normal
                                    )
                                    Text(
                                        text = "E ${String.format(Locale.US, "%.1f", pt.eastM)}m, N ${String.format(Locale.US, "%.1f", pt.northM)}m",
                                        fontSize = 11.sp,
                                        color = cs.onSurfaceVariant,
                                        fontFamily = FontFamily.Monospace
                                    )
                                }
                            }
                        }
                    }
                }
            },
            confirmButton = {
                Button(onClick = { showPointListDialog = false }) { Text("确定") }
            },
            dismissButton = {
                TextButton(onClick = { selectedPointIds = emptySet() }) { Text("清空") }
            }
        )
    }
}

@Composable
private fun MetricCol(label: String, value: String) {
    val cs = MaterialTheme.colorScheme
    Column {
        Text(label, color = cs.onSurfaceVariant, fontSize = 11.sp)
        Text(
            text = value,
            color = cs.onSurface,
            fontFamily = FontFamily.Monospace,
            fontWeight = FontWeight.Bold,
            fontSize = 13.sp
        )
    }
}
