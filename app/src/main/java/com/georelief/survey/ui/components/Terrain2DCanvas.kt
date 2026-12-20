package com.georelief.survey.ui.components

import android.graphics.Bitmap
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.Path as AndroidPath
import android.graphics.RectF
import android.graphics.Typeface
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.FastOutSlowInEasing
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.VectorConverter
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.scaleIn
import androidx.compose.animation.scaleOut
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
import androidx.compose.material.icons.filled.Terrain
import androidx.compose.material3.FilledTonalIconButton
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButtonDefaults
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.RectangleShape
import androidx.compose.ui.graphics.drawscope.Fill
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.graphics.toArgb
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.georelief.survey.domain.fusion.OrientationMath
import com.georelief.survey.domain.geo.GeoProjection
import com.georelief.survey.domain.model.CameraAttitudeState
import com.georelief.survey.domain.model.LiveTelemetry
import com.georelief.survey.domain.model.SurfacePatch
import com.georelief.survey.domain.model.SurfacePatchType
import com.georelief.survey.domain.model.SurfaceVertex2D
import com.georelief.survey.domain.model.SurveyPhoto
import com.georelief.survey.domain.model.SurveyPoint
import com.georelief.survey.domain.terrain.SurfacePatchEngine
import com.georelief.survey.domain.terrain.TerrainEngine
import com.georelief.survey.domain.terrain.TerrainModel
import com.georelief.survey.ui.theme.GeoMotion
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.util.Locale
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.floor
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin

@Immutable
private data class ContourLabelAnchor(
    val lx: Float,
    val ly: Float,
    val text: String
)

private data class CachedTerrainRenderData(
    val heatmapBitmap: Bitmap?,
    val worldW: Double,
    val worldH: Double,
    val centerWorldE: Double,
    val centerWorldN: Double,
    val minorContoursPath: AndroidPath,
    val indexContoursPath: AndroidPath,
    val indexLabels: List<ContourLabelAnchor>
)

private data class CachedPatchRenderData(
    val type: SurfacePatchType,
    val worldPath: AndroidPath,
    val centerLx: Float,
    val centerLy: Float,
    val label: String
)

private data class CachedPhotoDraw(
    val lx: Float,
    val ly: Float,
    val dirX: Float,
    val dirY: Float,
    val leftX: Float,
    val leftY: Float,
    val rightX: Float,
    val rightY: Float,
    val badgeText: String
)

private data class CachedPointsBatch(
    val worldTrackPath: AndroidPath?,
    val regularWorldXY: FloatArray,
    val controlWorldXY: FloatArray,
    val calibWorldXY: FloatArray,
    val specialPoints: List<SurveyPoint>
)

private fun buildTerrainRenderCache(terrain: TerrainModel): CachedTerrainRenderData {
    val worldW = max(1.0, terrain.widthM)
    val worldH = max(1.0, terrain.heightM)
    val centerE = terrain.minEastM + worldW * 0.5
    val centerN = terrain.minNorthM + worldH * 0.5

    // 1. Pre-bake hypsometric elevation grid into a single ARGB_8888 Bitmap (1 GPU draw vs 6400+ drawRects)
    val bw = terrain.cols - 1
    val bh = terrain.rows - 1
    val bitmap = if (bw > 0 && bh > 0) {
        val pixels = IntArray(bw * bh)
        val elevSpan = max(0.05, terrain.maxElevM - terrain.minElevM)
        for (r in 0 until bh) {
            val bmpRow = (bh - 1 - r) * bw
            for (c in 0 until bw) {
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
                pixels[bmpRow + c] = TerrainEngine.hypsometricArgb(norm, alpha = if (covered) 218 else 58)
            }
        }
        Bitmap.createBitmap(pixels, bw, bh, Bitmap.Config.ARGB_8888)
    } else null

    // 2. Merge all minor & index contours into 2 world-space AndroidPaths
    val minorPath = AndroidPath()
    val indexPath = AndroidPath()
    val labels = ArrayList<ContourLabelAnchor>()

    for (contour in terrain.contours) {
        val verts = contour.vertices
        if (verts.size < 2) continue
        val target = if (contour.isIndex) indexPath else minorPath
        val f = verts[0]
        target.moveTo((f.x - centerE).toFloat(), -(f.y - centerN).toFloat())
        for (i in 1 until verts.size) {
            val v = verts[i]
            target.lineTo((v.x - centerE).toFloat(), -(v.y - centerN).toFloat())
        }
        if (contour.isIndex && verts.size >= 4) {
            val mid = verts[verts.size / 2]
            labels += ContourLabelAnchor(
                lx = (mid.x - centerE).toFloat(),
                ly = -(mid.y - centerN).toFloat(),
                text = String.format(Locale.US, "%.1fm", contour.elevationM)
            )
        }
    }

    return CachedTerrainRenderData(
        heatmapBitmap = bitmap,
        worldW = worldW,
        worldH = worldH,
        centerWorldE = centerE,
        centerWorldN = centerN,
        minorContoursPath = minorPath,
        indexContoursPath = indexPath,
        indexLabels = labels
    )
}

private fun buildPointsBatch(
    points: List<SurveyPoint>,
    centerE: Double,
    centerN: Double,
    maxWorldSpan: Double
): CachedPointsBatch {
    // Spatially decimate dense 10k+ tracks to visually lossless geometry while preserving jumps & control points
    val trackMinStepM = if (points.size > 1200) max(0.35, maxWorldSpan * 0.0012) else 0.0
    val dotMinStepM = if (points.size > 600) max(0.8, maxWorldSpan * 0.0032) else 0.0

    val trackPath = if (points.size >= 2) {
        AndroidPath().apply {
            var lastDrawnE = points[0].eastM
            var lastDrawnN = points[0].northM
            moveTo((lastDrawnE - centerE).toFloat(), -(lastDrawnN - centerN).toFloat())
            for (i in 1 until points.size) {
                val prev = points[i - 1]
                val cur = points[i]
                val jumpM = hypot(cur.eastM - prev.eastM, cur.northM - prev.northM)
                val dtMs = abs(cur.timestampMs - prev.timestampMs)
                if (jumpM > 45.0 || dtMs > 60_000L) {
                    moveTo((cur.eastM - centerE).toFloat(), -(cur.northM - centerN).toFloat())
                    lastDrawnE = cur.eastM
                    lastDrawnN = cur.northM
                } else {
                    val stepFromLast = hypot(cur.eastM - lastDrawnE, cur.northM - lastDrawnN)
                    if (stepFromLast >= trackMinStepM || cur.isControlPoint || i == points.lastIndex) {
                        lineTo((cur.eastM - centerE).toFloat(), -(cur.northM - centerN).toFloat())
                        lastDrawnE = cur.eastM
                        lastDrawnN = cur.northM
                    }
                }
            }
        }
    } else null

    val regularList = ArrayList<Float>(min(points.size, 2048) * 2)
    val controlList = ArrayList<Float>(64)
    val calibList = ArrayList<Float>(32)
    val specials = ArrayList<SurveyPoint>(32)
    var lastDotE = Double.NaN
    var lastDotN = Double.NaN

    for (pt in points) {
        val lx = (pt.eastM - centerE).toFloat()
        val ly = -(pt.northM - centerN).toFloat()
        val isCalib = pt.note.contains("高度校准点")
        when {
            isCalib -> {
                calibList.add(lx)
                calibList.add(ly)
                specials.add(pt)
            }
            pt.isControlPoint -> {
                controlList.add(lx)
                controlList.add(ly)
                specials.add(pt)
            }
            else -> {
                if (lastDotE.isNaN() || dotMinStepM <= 0.0 || hypot(pt.eastM - lastDotE, pt.northM - lastDotN) >= dotMinStepM) {
                    regularList.add(lx)
                    regularList.add(ly)
                    lastDotE = pt.eastM
                    lastDotN = pt.northM
                }
            }
        }
    }

    return CachedPointsBatch(
        worldTrackPath = trackPath,
        regularWorldXY = regularList.toFloatArray(),
        controlWorldXY = controlList.toFloatArray(),
        calibWorldXY = calibList.toFloatArray(),
        specialPoints = specials
    )
}

private fun buildCachedPhotos(
    photos: List<SurveyPhoto>,
    centerE: Double,
    centerN: Double
): List<CachedPhotoDraw> {
    if (photos.isEmpty()) return emptyList()
    return photos.map { ph ->
        val azRad = Math.toRadians(ph.azimuthDeg)
        val halfFovRad = Math.toRadians(OrientationMath.horizontalFovDeg(ph.equivFocal35mm) * 0.5)
        val leftRad = azRad - halfFovRad
        val rightRad = azRad + halfFovRad
        val pitchTag = String.format(Locale.US, "%+.0f°", ph.pitchDeg)
        CachedPhotoDraw(
            lx = (ph.eastM - centerE).toFloat(),
            ly = -(ph.northM - centerN).toFloat(),
            dirX = sin(azRad).toFloat(),
            dirY = -cos(azRad).toFloat(),
            leftX = sin(leftRad).toFloat(),
            leftY = -cos(leftRad).toFloat(),
            rightX = sin(rightRad).toFloat(),
            rightY = -cos(rightRad).toFloat(),
            badgeText = "${ph.photoCode} $pitchTag"
        )
    }
}

/**
 * High-performance offline 2D Topographic Contour & Hypsometric Heatmap Canvas.
 * - All heavy DEM bitmap baking, contour/track path construction, convex hull, and photo geometry
 *   run asynchronously on Dispatchers.Default (0ms Main Thread stalls during tab transitions!).
 * - Hundreds/thousands of points are batched via nativeCanvas.drawPoints in a single draw call.
 * - Live GNSS radar sonar pulse is isolated into a sibling overlay that pauses when tab is inactive.
 */
@Composable
fun Terrain2DCanvas(
    terrain: TerrainModel?,
    points: List<SurveyPoint>,
    telemetryFlow: StateFlow<LiveTelemetry>? = null,
    orientationFlow: StateFlow<CameraAttitudeState>? = null,
    liveTelemetry: LiveTelemetry? = null,
    isLiveSession: Boolean,
    isActive: Boolean = true,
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
    val scope = rememberCoroutineScope()

    val zoomAnim = remember(terrain?.originLat, terrain?.originLon) { Animatable(1f) }
    val panAnim = remember(terrain?.originLat, terrain?.originLon) { Animatable(Offset.Zero, Offset.VectorConverter) }
    var canvasSize by remember { mutableStateOf(IntSize.Zero) }

    val userZoom = zoomAnim.value
    val panOffset = panAnim.value

    val canvasBg = Color(0xFF0A1014)
    val trackColor = cs.primary
    val controlPointColor = cs.tertiary
    val calibrationPointColor = Color(0xFF00E5FF)
    val selectedPointColor = Color(0xFFFFD54F)
    val flatPatchColor = Color(0xFF26C6DA)
    val slopePatchColor = Color(0xFFFFB300)
    val liveMarkerColor = cs.primary

    // 1. Background-built cached terrain bitmap + contours (retains previous during update -> zero flicker!)
    val renderCache by produceState<CachedTerrainRenderData?>(initialValue = null, key1 = terrain) {
        if (terrain == null) {
            value = null
        } else {
            value = withContext(Dispatchers.Default) { buildTerrainRenderCache(terrain) }
        }
    }

    val effectivePatches = remember(surfacePatches, terrain) {
        if (surfacePatches.isNotEmpty()) surfacePatches else terrain?.surfacePatches.orEmpty()
    }

    // 2. Background-built surface patches
    val cachedPatches by produceState<List<CachedPatchRenderData>>(
        initialValue = emptyList(),
        key1 = effectivePatches,
        key2 = renderCache
    ) {
        val cache = renderCache
        if (cache == null || effectivePatches.isEmpty()) {
            value = emptyList()
        } else {
            value = withContext(Dispatchers.Default) {
                effectivePatches.mapNotNull { patch ->
                    if (patch.polygonVertices.size < 3) return@mapNotNull null
                    val path = AndroidPath()
                    var cx = 0.0
                    var cy = 0.0
                    patch.polygonVertices.forEachIndexed { idx, v ->
                        cx += v.eastM
                        cy += v.northM
                        val lx = (v.eastM - cache.centerWorldE).toFloat()
                        val ly = -(v.northM - cache.centerWorldN).toFloat()
                        if (idx == 0) path.moveTo(lx, ly) else path.lineTo(lx, ly)
                    }
                    path.close()
                    val label = if (patch.type == SurfacePatchType.FLAT) {
                        "${patch.name} ${String.format(Locale.US, "%.2f", patch.planeC)}m"
                    } else {
                        "${patch.name} ${String.format(Locale.US, "%.1f", patch.slopeDeg)}°"
                    }
                    CachedPatchRenderData(
                        type = patch.type,
                        worldPath = path,
                        centerLx = (cx / patch.polygonVertices.size - cache.centerWorldE).toFloat(),
                        centerLy = -(cy / patch.polygonVertices.size - cache.centerWorldN).toFloat(),
                        label = label
                    )
                }
            }
        }
    }

    // 3. Background-built batched track + point arrays
    val pointsBatch by produceState<CachedPointsBatch?>(
        initialValue = null,
        key1 = points,
        key2 = renderCache
    ) {
        val cache = renderCache
        if (cache == null || points.isEmpty()) {
            value = null
        } else {
            value = withContext(Dispatchers.Default) {
                buildPointsBatch(points, cache.centerWorldE, cache.centerWorldN, max(cache.worldW, cache.worldH))
            }
        }
    }

    // 4. Background-built photo FOV cones + pre-formatted badges
    val cachedPhotos by produceState<List<CachedPhotoDraw>>(
        initialValue = emptyList(),
        key1 = photos,
        key2 = renderCache
    ) {
        val cache = renderCache
        if (cache == null || photos.isEmpty()) {
            value = emptyList()
        } else {
            value = withContext(Dispatchers.Default) {
                buildCachedPhotos(photos, cache.centerWorldE, cache.centerWorldN)
            }
        }
    }

    // 5. Background-built draft convex hull
    val draftHullWorldPath by produceState<AndroidPath?>(
        initialValue = null,
        key1 = draftSurfacePoints,
        key2 = selectedPointIds,
        key3 = renderCache
    ) {
        val cache = renderCache
        if (cache == null) {
            value = null
            return@produceState
        }
        val previewPts = when {
            draftSurfacePoints.size >= 3 -> draftSurfacePoints
            selectedPointIds.size >= 3 -> points.filter { it.id in selectedPointIds }
            else -> emptyList()
        }
        if (previewPts.size < 3) {
            value = null
            return@produceState
        }
        value = withContext(Dispatchers.Default) {
            val hull = SurfacePatchEngine.computeConvexHull(
                previewPts.map { SurfaceVertex2D(it.eastM, it.northM) }
            )
            if (hull.size < 3) null
            else AndroidPath().apply {
                hull.forEachIndexed { idx, v ->
                    val lx = (v.eastM - cache.centerWorldE).toFloat()
                    val ly = -(v.northM - cache.centerWorldN).toFloat()
                    if (idx == 0) moveTo(lx, ly) else lineTo(lx, ly)
                }
                close()
            }
        }
    }

    val selectedHighlightPoints = remember(selectedPointIds, draftSurfacePoints, points) {
        if (selectedPointIds.isEmpty() && draftSurfacePoints.isEmpty()) emptyList()
        else {
            val draftIds = draftSurfacePoints.mapTo(HashSet(draftSurfacePoints.size)) { it.id }
            points.filter { it.id in selectedPointIds || it.id in draftIds }
        }
    }

    // Reusable Paints, Matrix, RectF, scratch AndroidPath & float buffer (ZERO per-frame allocs!)
    val bitmapPaint = remember { Paint(Paint.FILTER_BITMAP_FLAG or Paint.ANTI_ALIAS_FLAG) }
    val minorContourPaint = remember {
        Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE
            strokeWidth = 1.15f
            strokeCap = Paint.Cap.ROUND
            strokeJoin = Paint.Join.ROUND
            color = android.graphics.Color.argb(104, 255, 255, 255)
        }
    }
    val indexContourPaint = remember {
        Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE
            strokeWidth = 2.5f
            strokeCap = Paint.Cap.ROUND
            strokeJoin = Paint.Join.ROUND
            color = android.graphics.Color.argb(235, 255, 224, 153)
        }
    }
    val trackPaint = remember(trackColor) {
        Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE
            strokeWidth = 3.6f
            strokeCap = Paint.Cap.ROUND
            strokeJoin = Paint.Join.ROUND
            color = trackColor.copy(alpha = 0.92f).toArgb()
        }
    }
    val regularPointPaint = remember {
        Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.FILL
            strokeCap = Paint.Cap.ROUND
            color = android.graphics.Color.argb(212, 255, 255, 255)
        }
    }
    val blackOutlinePtPaint = remember {
        Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.FILL
            strokeCap = Paint.Cap.ROUND
            color = android.graphics.Color.BLACK
        }
    }
    val controlPointPaint = remember(controlPointColor) {
        Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.FILL
            strokeCap = Paint.Cap.ROUND
            color = controlPointColor.toArgb()
        }
    }
    val calibHaloPaint = remember {
        Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.FILL
            strokeCap = Paint.Cap.ROUND
            color = android.graphics.Color.argb(72, 0, 229, 255)
        }
    }
    val calibCorePaint = remember {
        Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.FILL
            strokeCap = Paint.Cap.ROUND
            color = calibrationPointColor.toArgb()
        }
    }
    val photoConeFillPaint = remember {
        Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.FILL
            color = android.graphics.Color.argb(62, 64, 232, 255)
        }
    }
    val photoRayPaint = remember {
        Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE
            strokeWidth = 2.6f
            strokeCap = Paint.Cap.ROUND
            color = android.graphics.Color.argb(235, 64, 232, 255)
        }
    }
    val photoCorePaint = remember {
        Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.FILL
            color = android.graphics.Color.rgb(64, 232, 255)
        }
    }
    val patchFillPaint = remember { Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.FILL } }
    val patchStrokePaint = remember {
        Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE
            strokeWidth = 3.2f
            strokeCap = Paint.Cap.ROUND
            strokeJoin = Paint.Join.ROUND
        }
    }
    val labelPaint = remember {
        Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = android.graphics.Color.argb(242, 255, 242, 204)
            textSize = 24f
            typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
            textAlign = Paint.Align.CENTER
        }
    }
    val labelBgPaint = remember {
        Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = android.graphics.Color.argb(180, 10, 16, 20)
            style = Paint.Style.FILL
        }
    }
    val patchLabelPaint = remember {
        Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = android.graphics.Color.WHITE
            textSize = 23f
            typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
            textAlign = Paint.Align.CENTER
        }
    }
    val gridTextPaint = remember {
        Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = android.graphics.Color.argb(180, 195, 212, 222)
            textSize = 22f
            typeface = Typeface.MONOSPACE
        }
    }
    val photoLabelPaint = remember {
        Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = android.graphics.Color.argb(245, 130, 247, 255)
            textSize = 22f
            typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
            textAlign = Paint.Align.CENTER
        }
    }

    val transformMatrix = remember { Matrix() }
    val scratchPath = remember { AndroidPath() }
    val bitmapDstRect = remember { RectF() }
    val placedLabels = remember { ArrayList<Offset>(32) }
    val placedPhotoLabels = remember { ArrayList<Offset>(32) }
    val scratchPtsHolder = remember { arrayOf(FloatArray(0)) }

    // Keep latest states for stable pointerInput (never restarts on zoom/pan!)
    val latestTerrain by rememberUpdatedState(terrain)
    val latestPoints by rememberUpdatedState(points)
    val latestOnTap by rememberUpdatedState(onPointTapped)
    val latestCanvasSize by rememberUpdatedState(canvasSize)
    val latestFullScreen by rememberUpdatedState(fullScreenMode)

    val containerShape = if (fullScreenMode) RectangleShape else RoundedCornerShape(28.dp)
    val hasData = terrain != null && (points.isNotEmpty() || effectivePatches.isNotEmpty())

    Box(
        modifier = modifier
            .clip(containerShape)
            .background(canvasBg)
    ) {
        Canvas(
            modifier = Modifier
                .fillMaxSize()
                .graphicsLayer { }
                .onSizeChanged { canvasSize = it }
                .pointerInput(hasData) {
                    if (!hasData) return@pointerInput
                    detectTransformGestures { _, pan, zoom, _ ->
                        scope.launch {
                            val nextZoom = (zoomAnim.value * zoom).coerceIn(0.45f, 8.0f)
                            zoomAnim.snapTo(nextZoom)
                            panAnim.snapTo(panAnim.value + pan)
                        }
                    }
                }
                .pointerInput(onPointTapped != null) {
                    if (onPointTapped == null) return@pointerInput
                    detectTapGestures { tapOffset ->
                        val t = latestTerrain ?: return@detectTapGestures
                        val pts = latestPoints
                        val tapCb = latestOnTap ?: return@detectTapGestures
                        if (pts.isEmpty()) return@detectTapGestures
                        val sz = latestCanvasSize
                        val w = sz.width.toFloat()
                        val h = sz.height.toFloat()
                        if (w <= 0f || h <= 0f) return@detectTapGestures
                        val pad = if (latestFullScreen) 72f else 48f
                        val worldW = max(1.0, t.widthM)
                        val worldH = max(1.0, t.heightM)
                        val baseScale = min((w - pad * 2f) / worldW.toFloat(), (h - pad * 2f) / worldH.toFloat())
                        val scale = baseScale * zoomAnim.value
                        val centerWorldE = t.minEastM + worldW * 0.5
                        val centerWorldN = t.minNorthM + worldH * 0.5
                        val screenCenterX = w * 0.5f + panAnim.value.x
                        val screenCenterY = h * 0.5f + panAnim.value.y

                        var bestPt: SurveyPoint? = null
                        var bestDistSq = 54f * 54f
                        for (pt in pts) {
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
                        bestPt?.let { tapCb(it) }
                    }
                }
        ) {
            val cache = renderCache ?: return@Canvas
            if (points.isEmpty() && effectivePatches.isEmpty()) return@Canvas

            val w = size.width
            val h = size.height
            val pad = if (fullScreenMode) 72f else 48f
            val baseScale = min((w - pad * 2f) / cache.worldW.toFloat(), (h - pad * 2f) / cache.worldH.toFloat())
            val scale = baseScale * userZoom
            val screenCenterX = w * 0.5f + panOffset.x
            val screenCenterY = h * 0.5f + panOffset.y

            transformMatrix.reset()
            transformMatrix.setScale(scale, scale)
            transformMatrix.postTranslate(screenCenterX, screenCenterY)

            val native = drawContext.canvas.nativeCanvas

            // 1. Pre-baked Hypsometric Elevation Heatmap (single GPU textured blit!)
            cache.heatmapBitmap?.let { bmp ->
                val halfW = (cache.worldW * 0.5 * scale).toFloat()
                val halfH = (cache.worldH * 0.5 * scale).toFloat()
                bitmapDstRect.set(
                    screenCenterX - halfW,
                    screenCenterY - halfH,
                    screenCenterX + halfW,
                    screenCenterY + halfH
                )
                native.drawBitmap(bmp, null, bitmapDstRect, bitmapPaint)
            }

            // 2. Metric Grid Lines
            if (showGrid) {
                val targetStepPx = 115f
                val rawStepM = targetStepPx / max(0.001f, scale)
                val stepM = niceMetricStep(rawStepM.toDouble())
                val minVisibleE = cache.centerWorldE - (screenCenterX / scale)
                val maxVisibleE = cache.centerWorldE + ((w - screenCenterX) / scale)
                val minVisibleN = cache.centerWorldN - ((h - screenCenterY) / scale)
                val maxVisibleN = cache.centerWorldN + (screenCenterY / scale)

                var gx = floor(minVisibleE / stepM) * stepM
                while (gx <= maxVisibleE) {
                    val xPx = screenCenterX + ((gx - cache.centerWorldE) * scale).toFloat()
                    drawLine(
                        color = Color.White.copy(alpha = 0.085f),
                        start = Offset(xPx, 0f),
                        end = Offset(xPx, h),
                        strokeWidth = 1f
                    )
                    gx += stepM
                }

                var gy = ceil(minVisibleN / stepM) * stepM
                while (gy <= maxVisibleN) {
                    val yPx = screenCenterY - ((gy - cache.centerWorldN) * scale).toFloat()
                    drawLine(
                        color = Color.White.copy(alpha = 0.085f),
                        start = Offset(0f, yPx),
                        end = Offset(w, yPx),
                        strokeWidth = 1f
                    )
                    gy += stepM
                }
            }

            // 2.5 Flat & Sloped Surface Patches Overlay
            for (patch in cachedPatches) {
                val baseColor = if (patch.type == SurfacePatchType.FLAT) flatPatchColor else slopePatchColor
                patch.worldPath.transform(transformMatrix, scratchPath)
                patchFillPaint.color = baseColor.copy(alpha = 0.22f).toArgb()
                patchStrokePaint.color = baseColor.copy(alpha = 0.92f).toArgb()
                native.drawPath(scratchPath, patchFillPaint)
                native.drawPath(scratchPath, patchStrokePaint)

                val cx = screenCenterX + patch.centerLx * scale
                val cy = screenCenterY + patch.centerLy * scale
                val tw = patchLabelPaint.measureText(patch.label)
                native.drawRoundRect(
                    cx - tw * 0.5f - 10f,
                    cy - 23f,
                    cx + tw * 0.5f + 10f,
                    cy + 8f,
                    10f,
                    10f,
                    labelBgPaint
                )
                native.drawText(patch.label, cx, cy, patchLabelPaint)
            }

            // 3. Cached Marching Squares Contours (2 single GPU drawPath calls!)
            if (!cache.minorContoursPath.isEmpty) {
                cache.minorContoursPath.transform(transformMatrix, scratchPath)
                native.drawPath(scratchPath, minorContourPaint)
            }
            if (!cache.indexContoursPath.isEmpty) {
                cache.indexContoursPath.transform(transformMatrix, scratchPath)
                native.drawPath(scratchPath, indexContourPaint)
            }

            if (showContourLabels && cache.indexLabels.isNotEmpty()) {
                placedLabels.clear()
                for (anchor in cache.indexLabels) {
                    val mx = screenCenterX + anchor.lx * scale
                    val my = screenCenterY + anchor.ly * scale
                    if (mx < -40f || mx > w + 40f || my < -40f || my > h + 40f) continue
                    var tooClose = false
                    for (prev in placedLabels) {
                        val dx = prev.x - mx
                        val dy = prev.y - my
                        if (dx * dx + dy * dy < 88f * 88f) {
                            tooClose = true
                            break
                        }
                    }
                    if (!tooClose) {
                        placedLabels += Offset(mx, my)
                        val tw = labelPaint.measureText(anchor.text)
                        native.drawRoundRect(
                            mx - tw * 0.5f - 7f,
                            my - 21f,
                            mx + tw * 0.5f + 7f,
                            my + 6f,
                            8f,
                            8f,
                            labelBgPaint
                        )
                        native.drawText(anchor.text, mx, my, labelPaint)
                    }
                }
            }

            // 3.5 Draft Polygon Preview (cached hull)
            draftHullWorldPath?.let { hullPath ->
                hullPath.transform(transformMatrix, scratchPath)
                patchFillPaint.color = selectedPointColor.copy(alpha = 0.18f).toArgb()
                patchStrokePaint.color = selectedPointColor.copy(alpha = 0.92f).toArgb()
                native.drawPath(scratchPath, patchFillPaint)
                native.drawPath(scratchPath, patchStrokePaint)
            }

            // 4. Batched Track & Points (1 native drawPoints call per category instead of 658+ drawCircles!)
            val batch = pointsBatch
            if (showTrack && batch != null) {
                batch.worldTrackPath?.let { tp ->
                    tp.transform(transformMatrix, scratchPath)
                    native.drawPath(scratchPath, trackPaint)
                }

                fun drawBatchedPoints(worldXY: FloatArray, radiusPx: Float, paint: Paint) {
                    if (worldXY.isEmpty()) return
                    var dst = scratchPtsHolder[0]
                    if (dst.size < worldXY.size) {
                        dst = FloatArray(worldXY.size)
                        scratchPtsHolder[0] = dst
                    }
                    transformMatrix.mapPoints(dst, 0, worldXY, 0, worldXY.size / 2)
                    paint.strokeWidth = radiusPx * 2f
                    native.drawPoints(dst, 0, worldXY.size, paint)
                }

                val regRadius = if (onPointTapped != null) 5.2f else 2.8f
                drawBatchedPoints(batch.regularWorldXY, regRadius, regularPointPaint)

                if (batch.controlWorldXY.isNotEmpty()) {
                    drawBatchedPoints(batch.controlWorldXY, 9f, blackOutlinePtPaint)
                    drawBatchedPoints(batch.controlWorldXY, 6.5f, controlPointPaint)
                }

                if (batch.calibWorldXY.isNotEmpty()) {
                    drawBatchedPoints(batch.calibWorldXY, 15f, calibHaloPaint)
                    drawBatchedPoints(batch.calibWorldXY, 9.5f, blackOutlinePtPaint)
                    drawBatchedPoints(batch.calibWorldXY, 7f, calibCorePaint)
                }

                for (pt in selectedHighlightPoints) {
                    val sx = screenCenterX + ((pt.eastM - cache.centerWorldE) * scale).toFloat()
                    val sy = screenCenterY - ((pt.northM - cache.centerWorldN) * scale).toFloat()
                    val pos = Offset(sx, sy)
                    drawCircle(color = selectedPointColor.copy(alpha = 0.30f), radius = 18f, center = pos)
                    drawCircle(color = Color.Black, radius = 10.5f, center = pos)
                    drawCircle(color = selectedPointColor, radius = 8f, center = pos)
                }
            }

            // 4.5 Zero-Allocation Pre-Computed Photo FOV Cones & De-Collided Badges
            if (showPhotos && cachedPhotos.isNotEmpty()) {
                val coneRadius = (38f + userZoom * 6f).coerceIn(36f, 74f)
                placedPhotoLabels.clear()
                for (ph in cachedPhotos) {
                    val px = screenCenterX + ph.lx * scale
                    val py = screenCenterY + ph.ly * scale
                    if (px < -80f || px > w + 80f || py < -80f || py > h + 80f) continue

                    scratchPath.reset()
                    scratchPath.moveTo(px, py)
                    scratchPath.lineTo(px + ph.leftX * coneRadius, py + ph.leftY * coneRadius)
                    scratchPath.lineTo(px + ph.dirX * coneRadius * 1.05f, py + ph.dirY * coneRadius * 1.05f)
                    scratchPath.lineTo(px + ph.rightX * coneRadius, py + ph.rightY * coneRadius)
                    scratchPath.close()
                    native.drawPath(scratchPath, photoConeFillPaint)

                    native.drawLine(px, py, px + ph.dirX * coneRadius, py + ph.dirY * coneRadius, photoRayPaint)
                    native.drawCircle(px, py, 9.5f, blackOutlinePtPaint)
                    native.drawCircle(px, py, 6.8f, photoCorePaint)

                    // De-collide crowded photo text badges at wide zoom; zoom in to inspect every single label cleanly
                    var labelCrowded = false
                    for (prev in placedPhotoLabels) {
                        val dx = prev.x - px
                        val dy = prev.y - py
                        if (abs(dx) < 118f && abs(dy) < 34f) {
                            labelCrowded = true
                            break
                        }
                    }
                    if (!labelCrowded) {
                        placedPhotoLabels += Offset(px, py)
                        val tw = photoLabelPaint.measureText(ph.badgeText)
                        native.drawRoundRect(
                            px - tw * 0.5f - 7f,
                            py - 36f,
                            px + tw * 0.5f + 7f,
                            py - 11f,
                            8f,
                            8f,
                            labelBgPaint
                        )
                        native.drawText(ph.badgeText, px, py - 17f, photoLabelPaint)
                    }
                }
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
            native.drawText(
                if (barMeters >= 1.0) "${barMeters.toInt()} m" else "${String.format(Locale.US, "%.1f", barMeters)} m",
                barX + barLenPx + 10f,
                barY + 7f,
                gridTextPaint
            )
        }

        // Isolated Live GNSS Radar Pulse + Live Heading Cone Overlay (pauses completely when tab is hidden!)
        if (isLiveSession && isActive) {
            LiveMapTelemetryOverlay(
                terrain = terrain,
                renderCache = renderCache,
                hasData = hasData,
                fullScreenMode = fullScreenMode,
                userZoom = userZoom,
                panOffset = panOffset,
                markerColor = liveMarkerColor,
                telemetryFlow = telemetryFlow,
                orientationFlow = orientationFlow,
                fallbackTelemetry = liveTelemetry,
                modifier = Modifier
                    .fillMaxSize()
                    .graphicsLayer { }
            )
        }

        if (!hasData) {
            Box(Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
                ExpressiveEmptyState(
                    icon = Icons.Default.Terrain,
                    title = if (isLiveSession) "正在采集首个测点" else "暂无二维地形",
                    subtitle = if (isLiveSession) "获得定位移动后将实时生成等高线与热力图" else "前往「采集」开始测绘，或在「记录」生成模拟演练",
                    darkSurface = true,
                    animate = isActive
                )
            }
        } else if (!fullScreenMode) {
            // Top-left elevation hypsometric legend
            Surface(
                color = cs.surfaceContainerHigh.copy(alpha = 0.88f),
                shape = RoundedCornerShape(16.dp),
                modifier = Modifier
                    .align(Alignment.TopStart)
                    .padding(12.dp)
            ) {
                Column(modifier = Modifier.padding(horizontal = 10.dp, vertical = 7.dp)) {
                    Text(
                        text = "N↑  ${String.format(Locale.US, "%.1f", terrain.minElevM)} ~ ${String.format(Locale.US, "%.1f", terrain.maxElevM)}m",
                        color = cs.onSurface,
                        fontFamily = FontFamily.Monospace,
                        style = TextStyle(fontFeatureSettings = "tnum"),
                        fontWeight = FontWeight.Medium,
                        fontSize = 11.sp
                    )
                    Spacer(Modifier.height(5.dp))
                    Box(
                        modifier = Modifier
                            .width(96.dp)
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

            // Top-right Zoom Indicator Pill + Smooth Animated Reset Button
            Column(
                horizontalAlignment = Alignment.End,
                modifier = Modifier
                    .align(Alignment.TopEnd)
                    .padding(12.dp)
            ) {
                FilledTonalIconButton(
                    onClick = {
                        scope.launch {
                            launch { zoomAnim.animateTo(1f, GeoMotion.page()) }
                            launch { panAnim.animateTo(Offset.Zero, GeoMotion.page()) }
                        }
                    },
                    colors = IconButtonDefaults.filledTonalIconButtonColors(
                        containerColor = cs.surfaceContainerHigh.copy(alpha = 0.90f),
                        contentColor = cs.primary
                    ),
                    modifier = Modifier
                        .size(38.dp)
                        .pressScale()
                ) {
                    Icon(Icons.Default.CenterFocusStrong, contentDescription = "重置视角", modifier = Modifier.size(18.dp))
                }

                AnimatedVisibility(
                    visible = abs(userZoom - 1f) > 0.06f || panOffset.getDistance() > 12f,
                    enter = fadeIn(GeoMotion.fade()) + scaleIn(initialScale = 0.85f, animationSpec = GeoMotion.pop()),
                    exit = fadeOut(GeoMotion.fade()) + scaleOut(targetScale = 0.85f, animationSpec = GeoMotion.snappy())
                ) {
                    Surface(
                        color = cs.surfaceContainerHigh.copy(alpha = 0.86f),
                        shape = CircleShape,
                        modifier = Modifier.padding(top = 6.dp)
                    ) {
                        Text(
                            text = String.format(Locale.US, "%.1f×", userZoom),
                            color = cs.primary,
                            fontFamily = FontFamily.Monospace,
                            style = TextStyle(fontFeatureSettings = "tnum"),
                            fontWeight = FontWeight.Bold,
                            fontSize = 10.sp,
                            modifier = Modifier.padding(horizontal = 8.dp, vertical = 3.dp)
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun LiveMapTelemetryOverlay(
    terrain: TerrainModel?,
    renderCache: CachedTerrainRenderData?,
    hasData: Boolean,
    fullScreenMode: Boolean,
    userZoom: Float,
    panOffset: Offset,
    markerColor: Color,
    telemetryFlow: StateFlow<LiveTelemetry>?,
    orientationFlow: StateFlow<CameraAttitudeState>?,
    fallbackTelemetry: LiveTelemetry?,
    modifier: Modifier = Modifier
) {
    val flowTelemetry = telemetryFlow?.collectAsState()?.value
    val telemetry = flowTelemetry ?: fallbackTelemetry ?: return
    val orientation = orientationFlow?.collectAsState()?.value

    if (!telemetry.hasGnssFix) return

    // Defer 120Hz infinite sonar ring slightly so tab slide/fade transition composites a static GPU RenderNode!
    var pulseEnabled by remember { mutableStateOf(false) }
    LaunchedEffect(Unit) {
        delay(260L)
        pulseEnabled = true
    }

    val pulse = if (pulseEnabled) {
        val infinite = rememberInfiniteTransition(label = "liveGnssSonar")
        infinite.animateFloat(
            initialValue = 0f,
            targetValue = 1f,
            animationSpec = infiniteRepeatable(
                animation = tween(durationMillis = 1800, easing = FastOutSlowInEasing),
                repeatMode = RepeatMode.Restart
            ),
            label = "sonarPulse"
        ).value
    } else 0f

    Canvas(modifier = modifier) {
        val w = size.width
        val h = size.height
        if (w <= 0f || h <= 0f) return@Canvas

        val livePx: Offset
        val accRadiusPx: Float

        if (!hasData || terrain == null || renderCache == null) {
            livePx = Offset(w * 0.5f, h * 0.5f)
            accRadiusPx = 56f
        } else {
            val pad = if (fullScreenMode) 72f else 48f
            val baseScale = min((w - pad * 2f) / renderCache.worldW.toFloat(), (h - pad * 2f) / renderCache.worldH.toFloat())
            val scale = baseScale * userZoom
            val screenCenterX = w * 0.5f + panOffset.x
            val screenCenterY = h * 0.5f + panOffset.y
            val (liveE, liveN) = GeoProjection.toLocalEnuMeters(
                telemetry.latitude,
                telemetry.longitude,
                terrain.originLat,
                terrain.originLon
            )
            livePx = Offset(
                screenCenterX + ((liveE - renderCache.centerWorldE) * scale).toFloat(),
                screenCenterY - ((liveN - renderCache.centerWorldN) * scale).toFloat()
            )
            accRadiusPx = (telemetry.hAccuracyM * scale).coerceIn(14f, 140f)
        }

        if (orientation != null && orientation.isValid) {
            val azRad = Math.toRadians(orientation.azimuthDeg)
            val halfWedge = Math.toRadians(22.0)
            val coneLen = 44f
            val conePath = Path().apply {
                moveTo(livePx.x, livePx.y)
                lineTo(livePx.x + (sin(azRad - halfWedge) * coneLen).toFloat(), livePx.y - (cos(azRad - halfWedge) * coneLen).toFloat())
                lineTo(livePx.x + (sin(azRad) * coneLen * 1.1f).toFloat(), livePx.y - (cos(azRad) * coneLen * 1.1f).toFloat())
                lineTo(livePx.x + (sin(azRad + halfWedge) * coneLen).toFloat(), livePx.y - (cos(azRad + halfWedge) * coneLen).toFloat())
                close()
            }
            drawPath(conePath, color = markerColor.copy(alpha = 0.24f), style = Fill)
        }

        drawCircle(color = markerColor.copy(alpha = 0.13f), radius = accRadiusPx, center = livePx)
        drawCircle(color = markerColor.copy(alpha = 0.65f), radius = accRadiusPx, center = livePx, style = Stroke(width = 1.6f))

        val sonarR = 10f + pulse * max(34f, accRadiusPx * 0.9f)
        drawCircle(
            color = markerColor.copy(alpha = (1f - pulse) * 0.62f),
            radius = sonarR,
            center = livePx,
            style = Stroke(width = 2.2f)
        )

        drawCircle(color = Color.White, radius = 8f, center = livePx)
        drawCircle(color = markerColor, radius = 5.2f, center = livePx)
    }
}

private fun niceMetricStep(approxMeters: Double): Double {
    val steps = doubleArrayOf(0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0)
    return steps.firstOrNull { it >= approxMeters } ?: 500.0
}
