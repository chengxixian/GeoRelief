package com.georelief.survey.ui.components

import android.graphics.Paint
import android.graphics.Typeface
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.gestures.detectTransformGestures
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.CenterFocusStrong
import androidx.compose.material3.FilledTonalIconButton
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButtonDefaults
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.RectangleShape
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.Fill
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.georelief.survey.domain.fusion.OrientationMath
import com.georelief.survey.domain.geo.GeoProjection
import com.georelief.survey.domain.model.LiveTelemetry
import com.georelief.survey.domain.model.SurfacePatch
import com.georelief.survey.domain.model.SurfacePatchType
import com.georelief.survey.domain.model.SurfaceVertex2D
import com.georelief.survey.domain.model.SurveyPhoto
import com.georelief.survey.domain.model.SurveyPoint
import com.georelief.survey.domain.terrain.SurfacePatchEngine
import com.georelief.survey.domain.terrain.TerrainEngine
import com.georelief.survey.domain.terrain.TerrainModel
import java.util.Locale
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin

/**
 * Interactive offline 2D Topographic Contour & Hypsometric Heatmap Canvas
 * styled with Material 3 Expressive + Monet colors.
 * Supports displaying flat/sloped SurfacePatches, calibration points, and tap-to-select points.
 */
@Composable
fun Terrain2DCanvas(
    terrain: TerrainModel?,
    points: List<SurveyPoint>,
    liveTelemetry: LiveTelemetry,
    isLiveSession: Boolean,
    showGrid: Boolean = true,
    showTrack: Boolean = true,
    showContourLabels: Boolean = true,
    fullScreenMode: Boolean = false,
    surfacePatches: List<SurfacePatch> = emptyList(),
    selectedPointIds: Set<Long> = emptySet(),
    draftSurfacePoints: List<SurveyPoint> = emptyList(),
    onPointTapped: ((SurveyPoint) -> Unit)? = null,
    photos: List<SurveyPhoto> = emptyList(),
    showPhotos: Boolean = true,
    modifier: Modifier = Modifier
) {
    val cs = MaterialTheme.colorScheme
    var userZoom by remember(terrain?.originLat, terrain?.originLon) { mutableFloatStateOf(1f) }
    var panOffset by remember(terrain?.originLat, terrain?.originLon) { mutableStateOf(Offset.Zero) }
    var canvasSize by remember { mutableStateOf(IntSize.Zero) }

    val canvasBg = Color(0xFF0A1014)
    val trackColor = cs.primary
    val controlPointColor = cs.tertiary
    val calibrationPointColor = Color(0xFF00E5FF)
    val selectedPointColor = Color(0xFFFFD54F)
    val flatPatchColor = Color(0xFF26C6DA)
    val slopePatchColor = Color(0xFFFFB300)
    val liveMarkerColor = cs.primary

    val labelPaint = remember {
        Paint().apply {
            isAntiAlias = true
            color = android.graphics.Color.argb(240, 255, 242, 204)
            textSize = 25f
            typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
            textAlign = Paint.Align.CENTER
        }
    }
    val labelBgPaint = remember {
        Paint().apply {
            isAntiAlias = true
            color = android.graphics.Color.argb(175, 10, 16, 20)
            style = Paint.Style.FILL
        }
    }
    val patchLabelPaint = remember {
        Paint().apply {
            isAntiAlias = true
            color = android.graphics.Color.WHITE
            textSize = 24f
            typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
            textAlign = Paint.Align.CENTER
        }
    }
    val gridTextPaint = remember {
        Paint().apply {
            isAntiAlias = true
            color = android.graphics.Color.argb(165, 190, 205, 215)
            textSize = 22f
            typeface = Typeface.MONOSPACE
        }
    }
    val photoLabelPaint = remember {
        Paint().apply {
            isAntiAlias = true
            color = android.graphics.Color.argb(245, 130, 247, 255)
            textSize = 22f
            typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
            textAlign = Paint.Align.CENTER
        }
    }

    val containerShape = if (fullScreenMode) RectangleShape else RoundedCornerShape(28.dp)
    val effectivePatches = if (surfacePatches.isNotEmpty()) surfacePatches else terrain?.surfacePatches.orEmpty()

    Box(
        modifier = modifier
            .clip(containerShape)
            .background(canvasBg)
    ) {
        Canvas(
            modifier = Modifier
                .fillMaxSize()
                .onSizeChanged { canvasSize = it }
                .pointerInput(terrain) {
                    detectTransformGestures { _, pan, zoom, _ ->
                        userZoom = (userZoom * zoom).coerceIn(0.45f, 8.0f)
                        panOffset += pan
                    }
                }
                .pointerInput(terrain, points, onPointTapped, userZoom, panOffset, canvasSize) {
                    if (onPointTapped != null && terrain != null && points.isNotEmpty()) {
                        detectTapGestures { tapOffset ->
                            val w = canvasSize.width.toFloat()
                            val h = canvasSize.height.toFloat()
                            if (w <= 0f || h <= 0f) return@detectTapGestures
                            val pad = if (fullScreenMode) 72f else 48f
                            val worldW = max(1.0, terrain.widthM)
                            val worldH = max(1.0, terrain.heightM)
                            val baseScale = min((w - pad * 2f) / worldW.toFloat(), (h - pad * 2f) / worldH.toFloat())
                            val scale = baseScale * userZoom
                            val centerWorldE = terrain.minEastM + worldW * 0.5
                            val centerWorldN = terrain.minNorthM + worldH * 0.5
                            val screenCenterX = w * 0.5f + panOffset.x
                            val screenCenterY = h * 0.5f + panOffset.y

                            var bestPt: SurveyPoint? = null
                            var bestDistSq = 48f * 48f
                            for (pt in points) {
                                val sx = screenCenterX + ((pt.eastM - centerWorldE) * scale).toFloat()
                                val sy = screenCenterY - ((pt.northM - centerWorldN) * scale).toFloat()
                                val dx = sx - tapOffset.x
                                val dy = sy - tapOffset.y
                                val dSq = dx * dx + dy * dy
                                if (dSq < bestDistSq) {
                                    bestDistSq = dSq
                                    bestPt = pt
                                }
                            }
                            bestPt?.let { onPointTapped(it) }
                        }
                    }
                }
        ) {
            if (terrain == null || (points.isEmpty() && effectivePatches.isEmpty())) {
                // Draw subtle live position radar if live & waiting for first point
                if (isLiveSession && liveTelemetry.hasGnssFix) {
                    val center = Offset(size.width * 0.5f, size.height * 0.5f)
                    drawCircle(liveMarkerColor.copy(alpha = 0.14f), radius = 64f, center = center)
                    drawCircle(liveMarkerColor.copy(alpha = 0.55f), radius = 64f, center = center, style = Stroke(2f))
                    drawCircle(liveMarkerColor, radius = 10f, center = center)
                }
                return@Canvas
            }

            val w = size.width
            val h = size.height
            val pad = if (fullScreenMode) 72f else 48f
            val worldW = max(1.0, terrain.widthM)
            val worldH = max(1.0, terrain.heightM)
            val baseScale = min((w - pad * 2f) / worldW.toFloat(), (h - pad * 2f) / worldH.toFloat())
            val scale = baseScale * userZoom

            val centerWorldE = terrain.minEastM + worldW * 0.5
            val centerWorldN = terrain.minNorthM + worldH * 0.5
            val screenCenterX = w * 0.5f + panOffset.x
            val screenCenterY = h * 0.5f + panOffset.y

            fun toScreen(eastM: Double, northM: Double): Offset {
                val sx = screenCenterX + ((eastM - centerWorldE) * scale).toFloat()
                val sy = screenCenterY - ((northM - centerWorldN) * scale).toFloat()
                return Offset(sx, sy)
            }

            // 1. Hypsometric Elevation Heatmap Cells
            val elevSpan = max(0.05, terrain.maxElevM - terrain.minElevM)
            val cellPx = (terrain.cellSizeM * scale).toFloat() + 0.8f
            for (r in 0 until terrain.rows - 1) {
                for (c in 0 until terrain.cols - 1) {
                    val zCenter = 0.25 * (
                        terrain.elevAt(r, c) +
                            terrain.elevAt(r, c + 1) +
                            terrain.elevAt(r + 1, c) +
                            terrain.elevAt(r + 1, c + 1)
                        )
                    val covered = terrain.isValid(r, c) ||
                        terrain.isValid(r, c + 1) ||
                        terrain.isValid(r + 1, c) ||
                        terrain.isValid(r + 1, c + 1)

                    val norm = ((zCenter - terrain.minElevM) / elevSpan).toFloat()
                    val argb = TerrainEngine.hypsometricArgb(norm, alpha = if (covered) 215 else 55)
                    val topLeft = toScreen(
                        terrain.minEastM + c * terrain.cellSizeM,
                        terrain.minNorthM + (r + 1) * terrain.cellSizeM
                    )
                    drawRect(
                        color = Color(argb),
                        topLeft = topLeft,
                        size = Size(cellPx, cellPx)
                    )
                }
            }

            // 2. Metric Grid Lines
            if (showGrid) {
                val targetStepPx = 115f
                val rawStepM = targetStepPx / max(0.001f, scale)
                val stepM = niceMetricStep(rawStepM.toDouble())
                val minVisibleE = centerWorldE - (screenCenterX / scale)
                val maxVisibleE = centerWorldE + ((w - screenCenterX) / scale)
                val minVisibleN = centerWorldN - ((h - screenCenterY) / scale)
                val maxVisibleN = centerWorldN + (screenCenterY / scale)

                var gx = floor(minVisibleE / stepM) * stepM
                while (gx <= maxVisibleE) {
                    val xPx = screenCenterX + ((gx - centerWorldE) * scale).toFloat()
                    drawLine(
                        color = Color.White.copy(alpha = 0.08f),
                        start = Offset(xPx, 0f),
                        end = Offset(xPx, h),
                        strokeWidth = 1f
                    )
                    gx += stepM
                }

                var gy = ceil(minVisibleN / stepM) * stepM
                while (gy <= maxVisibleN) {
                    val yPx = screenCenterY - ((gy - centerWorldN) * scale).toFloat()
                    drawLine(
                        color = Color.White.copy(alpha = 0.08f),
                        start = Offset(0f, yPx),
                        end = Offset(w, yPx),
                        strokeWidth = 1f
                    )
                    gy += stepM
                }
            }

            // 2.5 Flat & Sloped Surface Patches Overlay
            for (patch in effectivePatches) {
                if (patch.polygonVertices.size < 3) continue
                val patchColor = if (patch.type == SurfacePatchType.FLAT) flatPatchColor else slopePatchColor
                val path = Path()
                var cx = 0.0
                var cy = 0.0
                patch.polygonVertices.forEachIndexed { idx, v ->
                    cx += v.eastM
                    cy += v.northM
                    val pt = toScreen(v.eastM, v.northM)
                    if (idx == 0) path.moveTo(pt.x, pt.y) else path.lineTo(pt.x, pt.y)
                }
                path.close()
                drawPath(path = path, color = patchColor.copy(alpha = 0.22f), style = Fill)
                drawPath(
                    path = path,
                    color = patchColor.copy(alpha = 0.92f),
                    style = Stroke(width = 3.2f, cap = StrokeCap.Round, join = StrokeJoin.Round)
                )

                val centerPx = toScreen(cx / patch.polygonVertices.size, cy / patch.polygonVertices.size)
                val label = if (patch.type == SurfacePatchType.FLAT) {
                    "${patch.name} ${String.format(Locale.US, "%.2f", patch.planeC)}m"
                } else {
                    "${patch.name} ${String.format(Locale.US, "%.1f", patch.slopeDeg)}°"
                }
                val tw = patchLabelPaint.measureText(label)
                drawContext.canvas.nativeCanvas.drawRoundRect(
                    centerPx.x - tw * 0.5f - 10f,
                    centerPx.y - 24f,
                    centerPx.x + tw * 0.5f + 10f,
                    centerPx.y + 8f,
                    10f,
                    10f,
                    labelBgPaint
                )
                drawContext.canvas.nativeCanvas.drawText(label, centerPx.x, centerPx.y, patchLabelPaint)
            }

            // 3. Marching Squares Contour Lines + Non-overlapping Index Labels
            val placedLabels = mutableListOf<Offset>()
            for (contour in terrain.contours) {
                if (contour.vertices.size < 2) continue
                val path = Path()
                val firstPt = toScreen(contour.vertices.first().x, contour.vertices.first().y)
                path.moveTo(firstPt.x, firstPt.y)
                for (i in 1 until contour.vertices.size) {
                    val pt = toScreen(contour.vertices[i].x, contour.vertices[i].y)
                    path.lineTo(pt.x, pt.y)
                }
                drawPath(
                    path = path,
                    color = if (contour.isIndex) {
                        Color(0xFFFFE099).copy(alpha = 0.92f)
                    } else {
                        Color.White.copy(alpha = 0.40f)
                    },
                    style = Stroke(
                        width = if (contour.isIndex) 2.5f else 1.1f,
                        cap = StrokeCap.Round,
                        join = StrokeJoin.Round
                    )
                )

                if (showContourLabels && contour.isIndex && contour.vertices.size >= 4) {
                    val mid = contour.vertices[contour.vertices.size / 2]
                    val midPx = toScreen(mid.x, mid.y)
                    val tooClose = placedLabels.any { prev ->
                        val dx = prev.x - midPx.x
                        val dy = prev.y - midPx.y
                        dx * dx + dy * dy < 88f * 88f
                    }
                    if (!tooClose) {
                        placedLabels += midPx
                        val text = String.format(Locale.US, "%.1fm", contour.elevationM)
                        val tw = labelPaint.measureText(text)
                        drawContext.canvas.nativeCanvas.drawRoundRect(
                            midPx.x - tw * 0.5f - 7f,
                            midPx.y - 22f,
                            midPx.x + tw * 0.5f + 7f,
                            midPx.y + 6f,
                            8f,
                            8f,
                            labelBgPaint
                        )
                        drawContext.canvas.nativeCanvas.drawText(text, midPx.x, midPx.y, labelPaint)
                    }
                }
            }

            // 3.5 Draft Polygon Preview (when measuring or selecting >= 3 points)
            val previewPts = when {
                draftSurfacePoints.size >= 2 -> draftSurfacePoints
                selectedPointIds.size >= 3 -> points.filter { it.id in selectedPointIds }
                else -> emptyList()
            }
            if (previewPts.size >= 3) {
                val hull = SurfacePatchEngine.computeConvexHull(
                    previewPts.map { SurfaceVertex2D(it.eastM, it.northM) }
                )
                if (hull.size >= 3) {
                    val hullPath = Path()
                    hull.forEachIndexed { idx, v ->
                        val pt = toScreen(v.eastM, v.northM)
                        if (idx == 0) hullPath.moveTo(pt.x, pt.y) else hullPath.lineTo(pt.x, pt.y)
                    }
                    hullPath.close()
                    drawPath(hullPath, color = selectedPointColor.copy(alpha = 0.18f), style = Fill)
                    drawPath(
                        hullPath,
                        color = selectedPointColor.copy(alpha = 0.90f),
                        style = Stroke(width = 3f, cap = StrokeCap.Round, join = StrokeJoin.Round)
                    )
                }
            }

            // 4. Survey Track, Control Points, Calibration Points & Selected Points
            if (showTrack) {
                if (points.size >= 2) {
                    val trackPath = Path()
                    val p0 = toScreen(points.first().eastM, points.first().northM)
                    trackPath.moveTo(p0.x, p0.y)
                    for (i in 1 until points.size) {
                        val prev = points[i - 1]
                        val cur = points[i]
                        val p = toScreen(cur.eastM, cur.northM)
                        val jumpM = kotlin.math.hypot(cur.eastM - prev.eastM, cur.northM - prev.northM)
                        val dtMs = kotlin.math.abs(cur.timestampMs - prev.timestampMs)
                        if (jumpM > 45.0 || dtMs > 60_000L) {
                            trackPath.moveTo(p.x, p.y)
                        } else {
                            trackPath.lineTo(p.x, p.y)
                        }
                    }
                    drawPath(
                        path = trackPath,
                        color = trackColor.copy(alpha = 0.9f),
                        style = Stroke(width = 3.5f, cap = StrokeCap.Round, join = StrokeJoin.Round)
                    )
                }

                for (pt in points) {
                    val pos = toScreen(pt.eastM, pt.northM)
                    val isSelected = pt.id in selectedPointIds || draftSurfacePoints.any { it.id == pt.id }
                    val isCalib = pt.note.contains("高度校准点")
                    when {
                        isSelected -> {
                            drawCircle(color = selectedPointColor.copy(alpha = 0.30f), radius = 18f, center = pos)
                            drawCircle(color = Color.Black, radius = 10.5f, center = pos)
                            drawCircle(color = selectedPointColor, radius = 8f, center = pos)
                        }
                        isCalib -> {
                            drawCircle(color = calibrationPointColor.copy(alpha = 0.28f), radius = 15f, center = pos)
                            drawCircle(color = Color.Black, radius = 9.5f, center = pos)
                            drawCircle(color = calibrationPointColor, radius = 7f, center = pos)
                        }
                        pt.isControlPoint -> {
                            drawCircle(color = Color.Black, radius = 9f, center = pos)
                            drawCircle(color = controlPointColor, radius = 6.5f, center = pos)
                        }
                        else -> {
                            val r = if (onPointTapped != null) 5.2f else 2.8f
                            drawCircle(color = Color.White.copy(alpha = 0.82f), radius = r, center = pos)
                        }
                    }
                }
            }

            // 4.5 Photo Locations, Field-of-View Cones & Shooting Direction Badges
            if (showPhotos && photos.isNotEmpty()) {
                val photoColor = Color(0xFF40E8FF)
                for (ph in photos) {
                    val pos = toScreen(ph.eastM, ph.northM)
                    val azRad = Math.toRadians(ph.azimuthDeg)
                    val halfFovRad = Math.toRadians(OrientationMath.horizontalFovDeg(ph.equivFocal35mm) * 0.5)
                    val coneRadius = (38f + userZoom * 6f).coerceIn(36f, 74f)

                    // On screen: East = +X, North = -Y -> direction vector = (sin(az), -cos(az))
                    val dirX = sin(azRad).toFloat()
                    val dirY = -cos(azRad).toFloat()
                    val leftRad = azRad - halfFovRad
                    val rightRad = azRad + halfFovRad

                    val fovPath = Path().apply {
                        moveTo(pos.x, pos.y)
                        lineTo(
                            pos.x + (sin(leftRad) * coneRadius).toFloat(),
                            pos.y - (cos(leftRad) * coneRadius).toFloat()
                        )
                        lineTo(
                            pos.x + dirX * coneRadius * 1.05f,
                            pos.y + dirY * coneRadius * 1.05f
                        )
                        lineTo(
                            pos.x + (sin(rightRad) * coneRadius).toFloat(),
                            pos.y - (cos(rightRad) * coneRadius).toFloat()
                        )
                        close()
                    }
                    drawPath(fovPath, color = photoColor.copy(alpha = 0.24f), style = Fill)
                    drawLine(
                        color = photoColor.copy(alpha = 0.92f),
                        start = pos,
                        end = Offset(pos.x + dirX * coneRadius, pos.y + dirY * coneRadius),
                        strokeWidth = 2.6f,
                        cap = StrokeCap.Round
                    )
                    drawCircle(color = Color.Black, radius = 9.5f, center = pos)
                    drawCircle(color = photoColor, radius = 6.8f, center = pos)

                    val pitchTag = String.format(Locale.US, "%+.0f°", ph.pitchDeg)
                    val badgeText = "${ph.photoCode} $pitchTag"
                    val tw = photoLabelPaint.measureText(badgeText)
                    drawContext.canvas.nativeCanvas.drawRoundRect(
                        pos.x - tw * 0.5f - 7f,
                        pos.y - 36f,
                        pos.x + tw * 0.5f + 7f,
                        pos.y - 11f,
                        8f,
                        8f,
                        labelBgPaint
                    )
                    drawContext.canvas.nativeCanvas.drawText(badgeText, pos.x, pos.y - 17f, photoLabelPaint)
                }
            }

            // 5. Live GNSS Position Pulse
            if (isLiveSession && liveTelemetry.hasGnssFix) {
                val (liveE, liveN) = GeoProjection.toLocalEnuMeters(
                    liveTelemetry.latitude,
                    liveTelemetry.longitude,
                    terrain.originLat,
                    terrain.originLon
                )
                val livePx = toScreen(liveE, liveN)
                val accRadiusPx = (liveTelemetry.hAccuracyM * scale).coerceIn(12f, 140f)
                drawCircle(color = liveMarkerColor.copy(alpha = 0.16f), radius = accRadiusPx, center = livePx)
                drawCircle(color = liveMarkerColor, radius = accRadiusPx, center = livePx, style = Stroke(width = 1.8f))
                drawCircle(color = Color.White, radius = 7.5f, center = livePx)
                drawCircle(color = liveMarkerColor, radius = 5f, center = livePx)
            }

            // 6. Scale Bar (bottom-left)
            val barTargetPx = 96f
            val barMeters = niceMetricStep((barTargetPx / max(0.001f, scale)).toDouble())
            val barLenPx = (barMeters * scale).toFloat().coerceIn(32f, w * 0.36f)
            val barX = 28f
            val barY = if (fullScreenMode) h - 102f else h - 32f
            drawLine(Color.White.copy(alpha = 0.85f), Offset(barX, barY), Offset(barX + barLenPx, barY), strokeWidth = 3f)
            drawLine(Color.White.copy(alpha = 0.85f), Offset(barX, barY - 6f), Offset(barX, barY + 6f), strokeWidth = 2.5f)
            drawLine(Color.White.copy(alpha = 0.85f), Offset(barX + barLenPx, barY - 6f), Offset(barX + barLenPx, barY + 6f), strokeWidth = 2.5f)
            drawContext.canvas.nativeCanvas.drawText(
                if (barMeters >= 1.0) "${barMeters.toInt()} m" else "${String.format(Locale.US, "%.1f", barMeters)} m",
                barX + barLenPx + 10f,
                barY + 7f,
                gridTextPaint
            )
        }

        if (terrain == null || (points.isEmpty() && effectivePatches.isEmpty())) {
            Box(Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
                Text(
                    text = if (isLiveSession) "正在采集首点，等高线即将展开…" else "暂无测绘地形",
                    color = Color.White.copy(alpha = 0.72f),
                    fontSize = 13.sp
                )
            }
        } else if (!fullScreenMode) {
            Surface(
                color = cs.surfaceContainerHigh.copy(alpha = 0.84f),
                shape = RoundedCornerShape(16.dp),
                modifier = Modifier
                    .align(Alignment.TopStart)
                    .padding(12.dp)
            ) {
                Column(modifier = Modifier.padding(horizontal = 10.dp, vertical = 6.dp)) {
                    Text(
                        text = "N↑ ${String.format(Locale.US, "%.1f", terrain.minElevM)}~${String.format(Locale.US, "%.1f", terrain.maxElevM)}m",
                        color = cs.onSurface,
                        fontSize = 11.sp
                    )
                    Spacer(Modifier.height(4.dp))
                    Box(
                        modifier = Modifier
                            .width(88.dp)
                            .height(6.dp)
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

            FilledTonalIconButton(
                onClick = {
                    userZoom = 1f
                    panOffset = Offset.Zero
                },
                colors = IconButtonDefaults.filledTonalIconButtonColors(
                    containerColor = cs.surfaceContainerHigh.copy(alpha = 0.88f),
                    contentColor = cs.primary
                ),
                modifier = Modifier
                    .align(Alignment.TopEnd)
                    .padding(12.dp)
                    .size(38.dp)
            ) {
                Icon(Icons.Default.CenterFocusStrong, contentDescription = "重置", modifier = Modifier.size(18.dp))
            }
        }
    }
}

private fun niceMetricStep(approxMeters: Double): Double {
    val steps = doubleArrayOf(0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0)
    return steps.firstOrNull { it >= approxMeters } ?: 500.0
}
