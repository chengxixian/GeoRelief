package com.georelief.survey.ui.components

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.georelief.survey.domain.model.SurveyPoint
import java.util.Locale
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

/**
 * Minimalist M3E Elevation Profile Chart comparing Kalman Fused Elevation vs Raw GNSS Altitude.
 */
@Composable
fun ElevationProfileChart(
    points: List<SurveyPoint>,
    modifier: Modifier = Modifier
) {
    val cs = MaterialTheme.colorScheme
    Surface(
        color = cs.surfaceContainerLow,
        shape = RoundedCornerShape(24.dp),
        modifier = modifier
    ) {
        Column(modifier = Modifier.padding(14.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text("高程纵断面", color = cs.onSurface, fontSize = 13.sp)
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Text("━━ 融合", color = cs.primary, fontSize = 11.sp)
                    Spacer(Modifier.width(10.dp))
                    Text("┈ 原始", color = cs.tertiary, fontSize = 11.sp)
                }
            }
            Spacer(Modifier.height(8.dp))

            if (points.size < 2) {
                Text(
                    text = "需 2 个以上测点",
                    color = cs.onSurfaceVariant,
                    fontSize = 12.sp,
                    modifier = Modifier.padding(vertical = 12.dp)
                )
                return@Column
            }

            // Filter extreme elevation glitches so one bad epoch does not flatten the entire profile
            val sortedFused = points.map { it.fusedAltM }.sorted()
            val medianAlt = sortedFused[sortedFused.size / 2]
            val p02 = sortedFused[(sortedFused.size * 0.02).toInt().coerceIn(0, sortedFused.lastIndex)]
            val p98 = sortedFused[(sortedFused.size * 0.98).toInt().coerceIn(0, sortedFused.lastIndex)]
            val robustPad = max(6.0, (p98 - p02) * 0.35)
            val validLow = min(p02, medianAlt) - robustPad
            val validHigh = max(p98, medianAlt) + robustPad
            val cleanPoints = points.filter { it.fusedAltM in validLow..validHigh }.ifEmpty { points }

            val distances = DoubleArray(cleanPoints.size)
            var minZ = Double.POSITIVE_INFINITY
            var maxZ = Double.NEGATIVE_INFINITY

            for (i in cleanPoints.indices) {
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

            val rawColor = cs.tertiary.copy(alpha = 0.7f)
            val fusedColor = cs.primary
            val guideColor = cs.outlineVariant.copy(alpha = 0.4f)

            Canvas(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(92.dp)
            ) {
                val w = size.width
                val h = size.height
                val padTop = 6f
                val padBot = 8f
                val usableH = h - padTop - padBot

                for (k in 0..2) {
                    val y = padTop + usableH * (k / 2f)
                    drawLine(guideColor, Offset(0f, y), Offset(w, y), strokeWidth = 1f)
                }

                fun xFor(idx: Int): Float = ((distances[idx] / totalDist) * w).toFloat()
                fun yFor(z: Double): Float = padTop + usableH * (1f - ((z.coerceIn(minZ, maxZ) - minZ) / zSpan).toFloat())

                val rawPath = Path().apply {
                    moveTo(xFor(0), yFor(cleanPoints[0].rawGnssAltM))
                    for (i in 1 until cleanPoints.size) lineTo(xFor(i), yFor(cleanPoints[i].rawGnssAltM))
                }
                drawPath(
                    path = rawPath,
                    color = rawColor,
                    style = Stroke(width = 2.0f, pathEffect = PathEffect.dashPathEffect(floatArrayOf(10f, 8f)))
                )

                val fusedPath = Path().apply {
                    moveTo(xFor(0), yFor(cleanPoints[0].fusedAltM))
                    for (i in 1 until cleanPoints.size) lineTo(xFor(i), yFor(cleanPoints[i].fusedAltM))
                }
                drawPath(
                    path = fusedPath,
                    color = fusedColor,
                    style = Stroke(width = 3.5f, cap = StrokeCap.Round, join = StrokeJoin.Round)
                )
            }

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween
            ) {
                Text("0m", color = cs.onSurfaceVariant, fontSize = 10.sp)
                Text(
                    "${String.format(Locale.US, "%.1f", minZ)}~${String.format(Locale.US, "%.1f", maxZ)}m",
                    color = cs.onSurfaceVariant,
                    fontSize = 10.sp
                )
                Text("${String.format(Locale.US, "%.0f", totalDist)}m", color = cs.onSurfaceVariant, fontSize = 10.sp)
            }
        }
    }
}
