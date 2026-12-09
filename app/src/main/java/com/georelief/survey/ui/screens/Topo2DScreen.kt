package com.georelief.survey.ui.screens

import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Check
import androidx.compose.material.icons.filled.Layers
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.FilledTonalIconButton
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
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
import com.georelief.survey.domain.model.LiveTelemetry
import com.georelief.survey.domain.model.SurveyPoint
import com.georelief.survey.domain.model.SurveySession
import com.georelief.survey.domain.model.SurveySettings
import com.georelief.survey.domain.terrain.TerrainModel
import com.georelief.survey.ui.components.ElevationProfileChart
import com.georelief.survey.ui.components.Terrain2DCanvas
import java.util.Locale

@Composable
fun Topo2DScreen(
    session: SurveySession?,
    points: List<SurveyPoint>,
    terrain: TerrainModel?,
    telemetry: LiveTelemetry,
    settings: SurveySettings,
    onUpdateSettings: ((SurveySettings) -> SurveySettings) -> Unit,
    modifier: Modifier = Modifier
) {
    val cs = MaterialTheme.colorScheme
    var showGrid by remember { mutableStateOf(true) }
    var showTrack by remember { mutableStateOf(true) }
    var showLabels by remember { mutableStateOf(true) }
    var showLayerMenu by remember { mutableStateOf(false) }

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
                        text = { Text("米制网格") },
                        trailingIcon = { if (showGrid) Icon(Icons.Default.Check, null) },
                        onClick = { showGrid = !showGrid }
                    )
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

        // Large 2D Contour Map
        Terrain2DCanvas(
            terrain = terrain,
            points = points,
            liveTelemetry = telemetry,
            isLiveSession = session != null && !session.isSimulated,
            showGrid = showGrid,
            showTrack = showTrack,
            showContourLabels = showLabels,
            modifier = Modifier
                .fillMaxWidth()
                .height(380.dp)
        )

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
