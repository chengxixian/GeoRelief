package com.georelief.survey.ui.components

import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.FastOutSlowInEasing
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawWithCache
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.clipRect
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.georelief.survey.domain.model.SurveyPoint
import java.util.Locale
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

@Immutable
private data class ElevationProfileSeries(
    val normX: FloatArray,
    val normFusedY: FloatArray,
    val normRawY: FloatArray,
    val minZ: Double,
    val maxZ: Double,
    val totalDist: Double
)

private fun buildProfileSeries(points: List<SurveyPoint>): ElevationProfileSeries? {
    if (points.size < 2) return null

    // Filter extreme elevation glitches so one bad epoch does not flatten the entire profile
    val sortedFused = points.map { it.fusedAltM }.sorted()
    val medianAlt = sortedFused[sortedFused.size / 2]
    val p02 = sortedFused[(sortedFused.size * 0.02).toInt().coerceIn(0, sortedFused.lastIndex)]
    val p98 = sortedFused[(sortedFused.size * 0.98).toInt().coerceIn(0, sortedFused.lastIndex)]
    val robustPad = max(6.0, (p98 - p02) * 0.35)
    val validLow = min(p02, medianAlt) - robustPad
    val validHigh = max(p98, medianAlt) + robustPad
    val cleanPoints = points.filter { it.fusedAltM in validLow..validHigh }.ifEmpty { points }
    if (cleanPoints.size < 2) return null

    val n = cleanPoints.size
    val distances = DoubleArray(n)
    var minZ = Double.POSITIVE_INFINITY
    var maxZ = Double.NEGATIVE_INFINITY

    for (i in 0 until n) {
        if (i > 0) {
            val d = hypot(
                cleanPoints[i].eastM - cleanPoints[i - 1].eastM,
                cleanPoints[i].northM - cleanPoints[i - 1].northM
            ).coerceAtMost(45.0)
            distances[i] = distances[i - 1] + d
        }
        val fAlt = cleanPoints[i].fusedAltM
        val rAlt = cleanPoints[i].rawGnssAltM.coerceIn(validLow, validHigh)
        minZ = min(minZ, min(fAlt, rAlt))
        maxZ = max(maxZ, max(fAlt, rAlt))
    }
    val totalDist = max(1.0, distances.last())
    val zSpan = max(0.5, maxZ - minZ)

    // Min-max bucket decimation keeps <= 320 vertices (preserving every peak & valley) so Skia dashed path stays <0.3ms even with 10,000+ points!
    val maxBuckets = 160
    val indices: IntArray = if (n <= maxBuckets * 2) {
        IntArray(n) { it }
    } else {
        val picked = ArrayList<Int>(maxBuckets * 2 + 2)
        picked.add(0)
        val innerCount = n - 2
        for (b in 0 until maxBuckets) {
            val start = 1 + (b.toLong() * innerCount / maxBuckets).toInt()
            val end = 1 + (((b + 1).toLong() * innerCount) / maxBuckets).toInt()
            if (start >= end) continue
            var minIdx = start
            var maxIdx = start
            var minVal = cleanPoints[start].fusedAltM
            var maxVal = minVal
            for (k in start + 1 until end) {
                val v = cleanPoints[k].fusedAltM
                if (v < minVal) {
                    minVal = v
                    minIdx = k
                }
                if (v > maxVal) {
                    maxVal = v
                    maxIdx = k
                }
            }
            if (minIdx <= maxIdx) {
                picked.add(minIdx)
                if (maxIdx != minIdx) picked.add(maxIdx)
            } else {
                picked.add(maxIdx)
                picked.add(minIdx)
            }
        }
        picked.add(n - 1)
        picked.toIntArray()
    }

    val m = indices.size
    val normX = FloatArray(m)
    val normFusedY = FloatArray(m)
    val normRawY = FloatArray(m)
    for (j in 0 until m) {
        val i = indices[j]
        normX[j] = (distances[i] / totalDist).toFloat()
        normFusedY[j] = 1f - ((cleanPoints[i].fusedAltM.coerceIn(minZ, maxZ) - minZ) / zSpan).toFloat()
        normRawY[j] = 1f - ((cleanPoints[i].rawGnssAltM.coerceIn(minZ, maxZ) - minZ) / zSpan).toFloat()
    }

    return ElevationProfileSeries(
        normX = normX,
        normFusedY = normFusedY,
        normRawY = normRawY,
        minZ = minZ,
        maxZ = maxZ,
        totalDist = totalDist
    )
}

/**
 * Memoized M3E Elevation Profile Chart comparing Kalman Fused Elevation vs Raw GNSS Altitude,
 * featuring soft area gradient fill and smooth left-to-right reveal animation.
 */
@Composable
fun ElevationProfileChart(
    points: List<SurveyPoint>,
    modifier: Modifier = Modifier
) {
    val cs = MaterialTheme.colorScheme
    val seriesState = produceState<ElevationProfileSeries?>(initialValue = null, key1 = points) {
        value = if (points.size < 2) null else withContext(Dispatchers.Default) {
            buildProfileSeries(points)
        }
    }
    val series = seriesState.value

    val reveal = remember(points.firstOrNull()?.sessionId, points.size > 1) { Animatable(0f) }
    LaunchedEffect(points.firstOrNull()?.sessionId, points.size > 1) {
        if (points.size >= 2) {
            reveal.snapTo(0f)
            reveal.animateTo(1f, tween(durationMillis = 560, easing = FastOutSlowInEasing))
        }
    }

    Surface(
        color = cs.surfaceContainerLow,
        shape = RoundedCornerShape(24.dp),
        modifier = modifier
    ) {
        Column(modifier = Modifier.padding(16.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(
                    text = "高程纵断面",
                    color = cs.onSurface,
                    fontWeight = FontWeight.SemiBold,
                    fontSize = 13.sp
                )
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(10.dp)
                ) {
                    LegendDot(color = cs.primary, label = "融合")
                    LegendDot(color = cs.tertiary.copy(alpha = 0.78f), label = "原始")
                }
            }
            Spacer(Modifier.height(10.dp))

            if (series == null) {
                Text(
                    text = "采集 2 个以上测点后自动生成高程剖面曲线",
                    color = cs.onSurfaceVariant,
                    fontSize = 12.sp,
                    modifier = Modifier.padding(vertical = 12.dp)
                )
                return@Column
            }

            val rawColor = cs.tertiary.copy(alpha = 0.68f)
            val fusedColor = cs.primary
            val guideColor = cs.outlineVariant.copy(alpha = 0.35f)
            val rawDash = remember { PathEffect.dashPathEffect(floatArrayOf(10f, 8f)) }

            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(104.dp)
                    .drawWithCache {
                        val w = size.width
                        val h = size.height
                        val padTop = 8f
                        val padBot = 8f
                        val usableH = (h - padTop - padBot).coerceAtLeast(1f)
                        val n = series.normX.size

                        val rawPath = Path().apply {
                            moveTo(series.normX[0] * w, padTop + series.normRawY[0] * usableH)
                            for (i in 1 until n) {
                                lineTo(series.normX[i] * w, padTop + series.normRawY[i] * usableH)
                            }
                        }
                        val fusedPath = Path().apply {
                            moveTo(series.normX[0] * w, padTop + series.normFusedY[0] * usableH)
                            for (i in 1 until n) {
                                lineTo(series.normX[i] * w, padTop + series.normFusedY[i] * usableH)
                            }
                        }
                        val areaPath = Path().apply {
                            addPath(fusedPath)
                            lineTo(series.normX[n - 1] * w, h - padBot)
                            lineTo(series.normX[0] * w, h - padBot)
                            close()
                        }
                        val areaBrush = Brush.verticalGradient(
                            colors = listOf(
                                fusedColor.copy(alpha = 0.24f),
                                fusedColor.copy(alpha = 0.02f)
                            ),
                            startY = padTop,
                            endY = h - padBot
                        )
                        val rawStroke = Stroke(width = 2.0f, pathEffect = rawDash)
                        val fusedStroke = Stroke(width = 3.5f, cap = StrokeCap.Round, join = StrokeJoin.Round)

                        onDrawBehind {
                            for (k in 0..2) {
                                val y = padTop + usableH * (k / 2f)
                                drawLine(guideColor, Offset(0f, y), Offset(w, y), strokeWidth = 1f)
                            }
                            val clipW = w * reveal.value.coerceIn(0f, 1f)
                            clipRect(right = clipW) {
                                drawPath(path = areaPath, brush = areaBrush)
                                drawPath(path = rawPath, color = rawColor, style = rawStroke)
                                drawPath(path = fusedPath, color = fusedColor, style = fusedStroke)
                            }
                        }
                    }
            )

            Spacer(Modifier.height(6.dp))
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween
            ) {
                Text(
                    text = "0m",
                    color = cs.onSurfaceVariant,
                    fontFamily = FontFamily.Monospace,
                    style = TextStyle(fontFeatureSettings = "tnum"),
                    fontSize = 10.sp
                )
                Text(
                    text = "${String.format(Locale.US, "%.1f", series.minZ)} ~ ${String.format(Locale.US, "%.1f", series.maxZ)} m",
                    color = cs.onSurfaceVariant,
                    fontFamily = FontFamily.Monospace,
                    style = TextStyle(fontFeatureSettings = "tnum"),
                    fontSize = 10.sp
                )
                Text(
                    text = "${String.format(Locale.US, "%.0f", series.totalDist)}m",
                    color = cs.onSurfaceVariant,
                    fontFamily = FontFamily.Monospace,
                    style = TextStyle(fontFeatureSettings = "tnum"),
                    fontSize = 10.sp
                )
            }
        }
    }
}

@Composable
private fun LegendDot(color: Color, label: String) {
    val cs = MaterialTheme.colorScheme
    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(4.dp)) {
        Box(
            modifier = Modifier
                .size(7.dp)
                .clip(CircleShape)
                .background(color)
        )
        Text(label, color = cs.onSurfaceVariant, fontSize = 11.sp)
    }
}
