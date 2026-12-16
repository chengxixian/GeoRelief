package com.georelief.survey.ui.screens

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.CenterFocusStrong
import androidx.compose.material.icons.filled.GridOn
import androidx.compose.material.icons.filled.Route
import androidx.compose.material3.FilledTonalIconButton
import androidx.compose.material3.FilledTonalIconToggleButton
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButtonDefaults
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Slider
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.georelief.survey.domain.model.SurveyPhoto
import com.georelief.survey.domain.model.SurveyPoint
import com.georelief.survey.domain.model.SurveySession
import com.georelief.survey.domain.terrain.TerrainModel
import com.georelief.survey.ui.components.Terrain3DGLView
import java.util.Locale

@Composable
fun Terrain3DScreen(
    session: SurveySession?,
    points: List<SurveyPoint>,
    photos: List<SurveyPhoto> = emptyList(),
    terrain: TerrainModel?,
    modifier: Modifier = Modifier
) {
    val cs = MaterialTheme.colorScheme
    var verticalExag by remember { mutableFloatStateOf(1.6f) }
    var showWireframe by remember { mutableStateOf(true) }
    var showTrack3D by remember { mutableStateOf(true) }
    var resetTrigger by remember { mutableIntStateOf(0) }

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
                resetTrigger = resetTrigger,
                modifier = Modifier.fillMaxSize()
            )

            // Minimal Top-left Elevation Range Pill
            if (terrain != null) {
                Surface(
                    color = cs.surfaceContainerHigh.copy(alpha = 0.86f),
                    shape = CircleShape,
                    modifier = Modifier
                        .align(Alignment.TopStart)
                        .padding(12.dp)
                ) {
                    val photoTag = if (photos.isNotEmpty()) " · ${photos.size}图" else ""
                    Text(
                        text = "${String.format(Locale.US, "%.1f", terrain.minElevM)} ~ ${String.format(Locale.US, "%.1f", terrain.maxElevM)} m$photoTag",
                        color = cs.onSurface,
                        fontFamily = FontFamily.Monospace,
                        fontSize = 11.sp,
                        modifier = Modifier.padding(horizontal = 12.dp, vertical = 7.dp)
                    )
                }
            }

            // Minimal Top-right Icon Controls
            Row(
                modifier = Modifier
                    .align(Alignment.TopEnd)
                    .padding(12.dp),
                horizontalArrangement = Arrangement.spacedBy(6.dp)
            ) {
                FilledTonalIconToggleButton(
                    checked = showWireframe,
                    onCheckedChange = { showWireframe = it },
                    shape = CircleShape,
                    modifier = Modifier.size(38.dp)
                ) {
                    Icon(Icons.Default.GridOn, contentDescription = "线框", modifier = Modifier.size(17.dp))
                }
                FilledTonalIconToggleButton(
                    checked = showTrack3D,
                    onCheckedChange = { showTrack3D = it },
                    shape = CircleShape,
                    modifier = Modifier.size(38.dp)
                ) {
                    Icon(Icons.Default.Route, contentDescription = "航迹", modifier = Modifier.size(17.dp))
                }
                FilledTonalIconButton(
                    onClick = { resetTrigger++ },
                    shape = CircleShape,
                    colors = IconButtonDefaults.filledTonalIconButtonColors(
                        containerColor = cs.surfaceContainerHigh.copy(alpha = 0.88f),
                        contentColor = cs.primary
                    ),
                    modifier = Modifier.size(38.dp)
                ) {
                    Icon(Icons.Default.CenterFocusStrong, contentDescription = "重置", modifier = Modifier.size(18.dp))
                }
            }

            if (terrain == null) {
                Box(Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
                    Text("暂无测绘地形", color = Color.White.copy(alpha = 0.7f), fontSize = 13.sp)
                }
            }
        }

        // Slim Bottom Exaggeration Control Pill
        Surface(
            color = cs.surfaceContainerLow,
            shape = RoundedCornerShape(24.dp),
            modifier = Modifier.fillMaxWidth()
        ) {
            Column(modifier = Modifier.padding(horizontal = 16.dp, vertical = 10.dp)) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Text(
                        text = session?.name ?: "高程夸张",
                        color = cs.onSurface,
                        fontSize = 12.sp
                    )
                    Text(
                        text = "${String.format(Locale.US, "%.1f", verticalExag)}×",
                        color = cs.primary,
                        fontFamily = FontFamily.Monospace,
                        fontWeight = FontWeight.Bold,
                        fontSize = 13.sp
                    )
                }
                Slider(
                    value = verticalExag,
                    onValueChange = { verticalExag = it },
                    valueRange = 0.8f..5.0f
                )
            }
        }
    }
}
