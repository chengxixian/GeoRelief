package com.georelief.survey.ui.components

import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.SizeTransform
import androidx.compose.animation.core.FastOutSlowInEasing
import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.slideInVertically
import androidx.compose.animation.slideOutVertically
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.gestures.waitForUpOrCancellation
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.composed
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.TextUnit
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.georelief.survey.ui.theme.GeoMotion
import kotlinx.coroutines.delay

/**
 * Draw-phase-only spring tactile press scale. Does not consume clicks or trigger relayout.
 */
fun Modifier.pressScale(
    enabled: Boolean = true,
    pressedScale: Float = 0.96f
): Modifier = composed {
    if (!enabled) return@composed this
    var pressed by remember { mutableStateOf(false) }
    val scale by animateFloatAsState(
        targetValue = if (pressed) pressedScale else 1f,
        animationSpec = GeoMotion.press(),
        label = "pressScale"
    )
    this
        .graphicsLayer {
            scaleX = scale
            scaleY = scale
        }
        .pointerInput(Unit) {
            awaitPointerEventScope {
                while (true) {
                    awaitFirstDown(requireUnconsumed = false)
                    pressed = true
                    waitForUpOrCancellation()
                    pressed = false
                }
            }
        }
}

/**
 * Smooth breathing radar status dot rendered strictly in draw phase (zero parent recomposition).
 */
@Composable
fun PulsingBeacon(
    color: Color,
    active: Boolean = true,
    coreSize: Dp = 8.dp,
    ringSize: Dp = 18.dp,
    modifier: Modifier = Modifier
) {
    if (!active) {
        Canvas(modifier = modifier.size(ringSize)) {
            val center = Offset(size.width * 0.5f, size.height * 0.5f)
            drawCircle(color = color, radius = coreSize.toPx() * 0.5f, center = center)
        }
        return
    }
    val transition = rememberInfiniteTransition(label = "beacon")
    val pulse by transition.animateFloat(
        initialValue = 0f,
        targetValue = 1f,
        animationSpec = infiniteRepeatable(
            animation = tween(durationMillis = 1500, easing = FastOutSlowInEasing),
            repeatMode = RepeatMode.Restart
        ),
        label = "beaconPulse"
    )
    Canvas(modifier = modifier.size(ringSize)) {
        val center = Offset(size.width * 0.5f, size.height * 0.5f)
        val coreR = coreSize.toPx() * 0.5f
        val maxR = size.minDimension * 0.5f
        val ringR = coreR + (maxR - coreR) * pulse
        val ringAlpha = (1f - pulse) * 0.55f
        drawCircle(
            color = color.copy(alpha = ringAlpha),
            radius = ringR,
            center = center
        )
        drawCircle(color = color, radius = coreR, center = center)
    }
}

/**
 * Shortest-arc smooth rotating icon (e.g. compass needle) updated purely in graphicsLayer.
 */
@Composable
fun RotatingCompassIcon(
    icon: ImageVector,
    azimuthDeg: Float,
    tint: Color,
    size: Dp = 15.dp,
    modifier: Modifier = Modifier
) {
    var continuousAngle by remember { mutableFloatStateOf(azimuthDeg) }
    LaunchedEffect(azimuthDeg) {
        var delta = (azimuthDeg - continuousAngle) % 360f
        if (delta > 180f) delta -= 360f
        if (delta < -180f) delta += 360f
        continuousAngle += delta
    }
    val smoothAngle by animateFloatAsState(
        targetValue = continuousAngle,
        animationSpec = GeoMotion.snappy(),
        label = "compassAngle"
    )
    Icon(
        imageVector = icon,
        contentDescription = null,
        tint = tint,
        modifier = modifier
            .size(size)
            .graphicsLayer { rotationZ = -smoothAngle }
    )
}

/**
 * Rolling integer counter with tabular numerals (`tnum`) and directional vertical slide.
 */
@Composable
fun RollingCountText(
    count: Int,
    suffix: String = "",
    color: Color = MaterialTheme.colorScheme.onSurface,
    fontSize: TextUnit = 13.sp,
    fontWeight: FontWeight = FontWeight.Bold,
    fontFamily: FontFamily = FontFamily.Monospace,
    modifier: Modifier = Modifier
) {
    AnimatedContent(
        targetState = count,
        transitionSpec = {
            val up = targetState >= initialState
            val enter = slideInVertically(GeoMotion.snappy()) { h -> if (up) h / 2 else -h / 2 } +
                fadeIn(GeoMotion.fade())
            val exit = slideOutVertically(GeoMotion.snappy()) { h -> if (up) -h / 2 else h / 2 } +
                fadeOut(GeoMotion.fade())
            (enter togetherWith exit).using(SizeTransform(clip = false))
        },
        label = "rollingCount",
        modifier = modifier
    ) { value ->
        Text(
            text = "$value$suffix",
            color = color,
            fontSize = fontSize,
            fontWeight = fontWeight,
            fontFamily = fontFamily,
            style = TextStyle(fontFeatureSettings = "tnum"),
            maxLines = 1
        )
    }
}

/**
 * Lightweight spring entrance animation for cards and sections (graphicsLayer only).
 */
@Composable
fun StaggeredEntrance(
    index: Int = 0,
    delayStepMs: Long = 35L,
    offsetYDp: Float = 14f,
    modifier: Modifier = Modifier,
    content: @Composable () -> Unit
) {
    var shown by remember { mutableStateOf(false) }
    LaunchedEffect(Unit) {
        if (index > 0) delay(index * delayStepMs)
        shown = true
    }
    val progress by animateFloatAsState(
        targetValue = if (shown) 1f else 0f,
        animationSpec = GeoMotion.page(),
        label = "staggered_$index"
    )
    Box(
        modifier = modifier.graphicsLayer {
            alpha = progress.coerceIn(0f, 1f)
            translationY = (1f - progress) * offsetYDp * density
        }
    ) {
        content()
    }
}

/**
 * Consistent editorial section header with optional badge pill.
 */
@Composable
fun SectionHeader(
    title: String,
    badge: String? = null,
    modifier: Modifier = Modifier
) {
    val cs = MaterialTheme.colorScheme
    Row(
        modifier = modifier.fillMaxWidth(),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(8.dp)
    ) {
        Text(
            text = title,
            style = MaterialTheme.typography.titleMedium,
            color = cs.onSurface,
            fontWeight = FontWeight.SemiBold
        )
        if (!badge.isNullOrBlank()) {
            Surface(
                color = cs.secondaryContainer.copy(alpha = 0.78f),
                shape = CircleShape
            ) {
                Text(
                    text = badge,
                    color = cs.onSecondaryContainer,
                    fontFamily = FontFamily.Monospace,
                    style = TextStyle(fontFeatureSettings = "tnum"),
                    fontWeight = FontWeight.SemiBold,
                    fontSize = 11.sp,
                    modifier = Modifier.padding(horizontal = 8.dp, vertical = 2.dp)
                )
            }
        }
    }
}

/**
 * Polished empty state with gentle concentric topographic radar rings.
 */
@Composable
fun ExpressiveEmptyState(
    icon: ImageVector,
    title: String,
    subtitle: String,
    actionLabel: String? = null,
    onAction: (() -> Unit)? = null,
    darkSurface: Boolean = false,
    animate: Boolean = true,
    modifier: Modifier = Modifier
) {
    val cs = MaterialTheme.colorScheme
    val accent = if (darkSurface) Color(0xFF7AD7C0) else cs.primary
    val titleColor = if (darkSurface) Color.White.copy(alpha = 0.90f) else cs.onSurface
    val subColor = if (darkSurface) Color.White.copy(alpha = 0.62f) else cs.onSurfaceVariant

    val phase = if (animate) {
        val infinite = rememberInfiniteTransition(label = "emptyRadar")
        infinite.animateFloat(
            initialValue = 0f,
            targetValue = 1f,
            animationSpec = infiniteRepeatable(
                animation = tween(durationMillis = 2800, easing = LinearEasing),
                repeatMode = RepeatMode.Restart
            ),
            label = "emptyPhase"
        ).value
    } else 0.35f

    Column(
        modifier = modifier.padding(horizontal = 24.dp, vertical = 20.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.Center
    ) {
        Box(
            modifier = Modifier.size(84.dp),
            contentAlignment = Alignment.Center
        ) {
            Canvas(modifier = Modifier.matchParentSize()) {
                val c = Offset(size.width * 0.5f, size.height * 0.5f)
                val r1 = size.minDimension * (0.28f + 0.22f * phase)
                val r2 = size.minDimension * (0.28f + 0.22f * ((phase + 0.5f) % 1f))
                drawCircle(
                    color = accent.copy(alpha = (1f - phase) * 0.30f),
                    radius = r1,
                    center = c,
                    style = Stroke(width = 1.6.dp.toPx())
                )
                drawCircle(
                    color = accent.copy(alpha = (1f - ((phase + 0.5f) % 1f)) * 0.30f),
                    radius = r2,
                    center = c,
                    style = Stroke(width = 1.6.dp.toPx())
                )
                drawCircle(
                    color = accent.copy(alpha = 0.12f),
                    radius = size.minDimension * 0.28f,
                    center = c
                )
            }
            Icon(
                imageVector = icon,
                contentDescription = null,
                tint = accent,
                modifier = Modifier.size(28.dp)
            )
        }
        Spacer(Modifier.height(10.dp))
        Text(
            text = title,
            color = titleColor,
            fontWeight = FontWeight.SemiBold,
            fontSize = 14.sp,
            textAlign = TextAlign.Center
        )
        Spacer(Modifier.height(4.dp))
        Text(
            text = subtitle,
            color = subColor,
            fontSize = 12.sp,
            lineHeight = 17.sp,
            textAlign = TextAlign.Center
        )
        if (actionLabel != null && onAction != null) {
            Spacer(Modifier.height(14.dp))
            FilledTonalButton(
                onClick = onAction,
                shape = CircleShape,
                contentPadding = PaddingValues(horizontal = 18.dp, vertical = 8.dp),
                modifier = Modifier.pressScale()
            ) {
                Text(actionLabel, fontSize = 12.sp, fontWeight = FontWeight.SemiBold)
            }
        }
    }
}
