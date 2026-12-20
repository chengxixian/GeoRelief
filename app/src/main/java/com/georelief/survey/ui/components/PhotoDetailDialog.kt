package com.georelief.survey.ui.components

import android.content.Intent
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.util.LruCache
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.CameraAlt
import androidx.compose.material.icons.filled.Delete
import androidx.compose.material.icons.filled.Explore
import androidx.compose.material.icons.filled.LocationOn
import androidx.compose.material.icons.filled.Share
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.georelief.survey.domain.fusion.OrientationMath
import com.georelief.survey.domain.model.SurveyPhoto
import com.georelief.survey.ui.theme.GeoMotion
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

private object PhotoThumbnailCache {
    private val maxKb = ((Runtime.getRuntime().maxMemory() / 1024L) / 10L)
        .toInt()
        .coerceIn(8 * 1024, 32 * 1024)

    private val cache = object : LruCache<String, ImageBitmap>(maxKb) {
        override fun sizeOf(key: String, value: ImageBitmap): Int {
            return ((value.width.toLong() * value.height.toLong() * 4L) / 1024L)
                .toInt()
                .coerceAtLeast(1)
        }
    }

    fun get(key: String): ImageBitmap? = cache.get(key)

    fun put(key: String, bitmap: ImageBitmap) {
        cache.put(key, bitmap)
    }
}

@Composable
fun rememberPhotoThumbnail(filePath: String, maxDimPx: Int = 720): ImageBitmap? {
    val cacheKey = remember(filePath, maxDimPx) { "$filePath|$maxDimPx" }
    val cached = remember(cacheKey) { PhotoThumbnailCache.get(cacheKey) }
    val bmp by produceState<ImageBitmap?>(initialValue = cached, key1 = cacheKey) {
        if (value != null) return@produceState
        val decoded = withContext(Dispatchers.IO) {
            decodeSampledBitmap(filePath, maxDimPx)?.asImageBitmap()
        }
        if (decoded != null) {
            PhotoThumbnailCache.put(cacheKey, decoded)
            value = decoded
        }
    }
    return bmp
}

private fun decodeSampledBitmap(path: String, maxDim: Int): Bitmap? {
    val file = File(path)
    if (!file.exists()) return null
    return runCatching {
        val opts = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeFile(path, opts)
        val w = opts.outWidth
        val h = opts.outHeight
        if (w <= 0 || h <= 0) return@runCatching null
        var sample = 1
        while (w / sample > maxDim || h / sample > maxDim) {
            sample *= 2
        }
        val decodeOpts = BitmapFactory.Options().apply {
            inSampleSize = sample
            inPreferredConfig = Bitmap.Config.RGB_565
        }
        val raw = BitmapFactory.decodeFile(path, decodeOpts) ?: return@runCatching null
        val exif = runCatching { android.media.ExifInterface(path) }.getOrNull()
        val rotDeg = when (
            exif?.getAttributeInt(
                android.media.ExifInterface.TAG_ORIENTATION,
                android.media.ExifInterface.ORIENTATION_NORMAL
            )
        ) {
            android.media.ExifInterface.ORIENTATION_ROTATE_90 -> 90f
            android.media.ExifInterface.ORIENTATION_ROTATE_180 -> 180f
            android.media.ExifInterface.ORIENTATION_ROTATE_270 -> 270f
            else -> 0f
        }
        if (rotDeg == 0f) {
            raw
        } else {
            val matrix = android.graphics.Matrix().apply { postRotate(rotDeg) }
            val rotated = Bitmap.createBitmap(raw, 0, 0, raw.width, raw.height, matrix, true)
            if (rotated !== raw) raw.recycle()
            rotated
        }
    }.getOrNull()
}

@Composable
fun PhotoDetailDialog(
    photo: SurveyPhoto,
    onDismiss: () -> Unit,
    onSharePhoto: (SurveyPhoto) -> Intent?,
    onDeletePhoto: ((SurveyPhoto) -> Unit)? = null
) {
    val cs = MaterialTheme.colorScheme
    val context = LocalContext.current
    val imageBitmap = rememberPhotoThumbnail(photo.filePath, maxDimPx = 1280)
    val imageAlpha by animateFloatAsState(
        targetValue = if (imageBitmap != null) 1f else 0f,
        animationSpec = GeoMotion.fade(),
        label = "photoDetailFade"
    )
    val timeFmt = remember { SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.CHINA) }
    val fovDeg = remember(photo.equivFocal35mm) { OrientationMath.horizontalFovDeg(photo.equivFocal35mm) }

    AlertDialog(
        onDismissRequest = onDismiss,
        shape = RoundedCornerShape(28.dp),
        title = {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                modifier = Modifier.fillMaxWidth()
            ) {
                Surface(color = cs.primaryContainer, shape = CircleShape) {
                    Text(
                        text = photo.photoCode,
                        color = cs.onPrimaryContainer,
                        fontWeight = FontWeight.Bold,
                        fontFamily = FontFamily.Monospace,
                        fontSize = 12.sp,
                        modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp)
                    )
                }
                Text(
                    text = photo.fileName,
                    fontFamily = FontFamily.Monospace,
                    fontSize = 13.sp,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                    modifier = Modifier.weight(1f)
                )
            }
        },
        text = {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .verticalScroll(rememberScrollState()),
                verticalArrangement = Arrangement.spacedBy(10.dp)
            ) {
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .aspectRatio(4f / 3f)
                        .clip(RoundedCornerShape(20.dp))
                        .background(cs.surfaceContainerHighest),
                    contentAlignment = Alignment.Center
                ) {
                    if (imageBitmap != null) {
                        Image(
                            bitmap = imageBitmap,
                            contentDescription = photo.photoCode,
                            contentScale = ContentScale.Crop,
                            modifier = Modifier
                                .matchParentSize()
                                .graphicsLayer { alpha = imageAlpha }
                        )
                    } else {
                        Text("照片加载中…", color = cs.onSurfaceVariant, fontSize = 12.sp)
                    }
                }

                // Software Fused Position & Elevation Card
                Surface(
                    color = cs.surfaceContainerHigh,
                    shape = RoundedCornerShape(18.dp),
                    modifier = Modifier.fillMaxWidth()
                ) {
                    Column(
                        modifier = Modifier.padding(12.dp),
                        verticalArrangement = Arrangement.spacedBy(6.dp)
                    ) {
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Icon(Icons.Default.LocationOn, contentDescription = null, tint = cs.primary, modifier = Modifier.size(16.dp))
                            Spacer(Modifier.width(6.dp))
                            Text("软件融合位置与高程", fontWeight = FontWeight.SemiBold, fontSize = 12.sp, color = cs.onSurface)
                        }
                        HorizontalDivider(color = cs.outlineVariant.copy(alpha = 0.25f))
                        MetaRow(
                            label = "经纬度",
                            value = "${String.format(Locale.US, "%.6f", photo.latitude)}°, ${String.format(Locale.US, "%.6f", photo.longitude)}°"
                        )
                        MetaRow(
                            label = "局部坐标",
                            value = "E ${String.format(Locale.US, "%.2f", photo.eastM)}m · N ${String.format(Locale.US, "%.2f", photo.northM)}m"
                        )
                        MetaRow(
                            label = "海拔高程",
                            value = "${String.format(Locale.US, "%.2f", photo.fusedAltM)} m",
                            valueColor = cs.primary,
                            bold = true
                        )
                        MetaRow(
                            label = "定位精度",
                            value = "±H ${String.format(Locale.US, "%.1f", photo.hAccuracyM)}m / ±V ${String.format(Locale.US, "%.2f", photo.vAccuracyM)}m"
                        )
                    }
                }

                // 3D Shooting Direction & Optics Card
                Surface(
                    color = cs.surfaceContainerHigh,
                    shape = RoundedCornerShape(18.dp),
                    modifier = Modifier.fillMaxWidth()
                ) {
                    Column(
                        modifier = Modifier.padding(12.dp),
                        verticalArrangement = Arrangement.spacedBy(6.dp)
                    ) {
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Icon(Icons.Default.Explore, contentDescription = null, tint = cs.tertiary, modifier = Modifier.size(16.dp))
                            Spacer(Modifier.width(6.dp))
                            Text("三维姿态与光学焦距", fontWeight = FontWeight.SemiBold, fontSize = 12.sp, color = cs.onSurface)
                        }
                        HorizontalDivider(color = cs.outlineVariant.copy(alpha = 0.25f))
                        MetaRow(
                            label = "水平方位",
                            value = "${photo.directionLabel} (${String.format(Locale.US, "%.1f", photo.azimuthDeg)}° 真北)"
                        )
                        MetaRow(
                            label = "俯仰 / 横滚",
                            value = "${OrientationMath.formatPitchSummary(photo.pitchDeg)} · ${String.format(Locale.US, "%+.1f", photo.rollDeg)}°"
                        )
                        val eqText = photo.equivFocal35mm?.let { String.format(Locale.US, "%.0fmm", it) } ?: "未知"
                        val phyText = photo.focalLengthMm?.let { String.format(Locale.US, " (%.2fmm)", it) } ?: ""
                        MetaRow(
                            label = "光学焦距",
                            value = "$eqText$phyText · FOV ${String.format(Locale.US, "%.0f", fovDeg)}°"
                        )
                        MetaRow(
                            label = "拍摄时间",
                            value = timeFmt.format(Date(photo.timestampMs))
                        )
                    }
                }
            }
        },
        confirmButton = {
            Button(
                onClick = {
                    onSharePhoto(photo)?.let { intent ->
                        context.startActivity(Intent.createChooser(intent, "分享 ${photo.fileName}"))
                    }
                },
                shape = CircleShape,
                contentPadding = PaddingValues(horizontal = 14.dp, vertical = 6.dp),
                modifier = Modifier.pressScale()
            ) {
                Icon(Icons.Default.Share, contentDescription = null, modifier = Modifier.size(16.dp))
                Spacer(Modifier.width(4.dp))
                Text("分享照片")
            }
        },
        dismissButton = {
            Row(horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                if (onDeletePhoto != null) {
                    FilledTonalButton(
                        onClick = {
                            onDeletePhoto(photo)
                            onDismiss()
                        },
                        shape = CircleShape,
                        contentPadding = PaddingValues(horizontal = 12.dp, vertical = 6.dp),
                        modifier = Modifier.pressScale()
                    ) {
                        Icon(Icons.Default.Delete, contentDescription = null, tint = cs.error, modifier = Modifier.size(16.dp))
                        Spacer(Modifier.width(4.dp))
                        Text("删除", color = cs.error, fontSize = 12.sp)
                    }
                }
                TextButton(onClick = onDismiss) { Text("关闭") }
            }
        }
    )
}

@Composable
private fun MetaRow(
    label: String,
    value: String,
    valueColor: Color = MaterialTheme.colorScheme.onSurface,
    bold: Boolean = false
) {
    val cs = MaterialTheme.colorScheme
    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically
    ) {
        Text(
            text = label,
            color = cs.onSurfaceVariant,
            fontSize = 11.sp
        )
        Spacer(Modifier.width(8.dp))
        Text(
            text = value,
            color = valueColor,
            fontFamily = FontFamily.Monospace,
            style = TextStyle(fontFeatureSettings = "tnum"),
            fontWeight = if (bold) FontWeight.Bold else FontWeight.Medium,
            fontSize = 11.sp,
            textAlign = TextAlign.End,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
            modifier = Modifier.weight(1f, fill = false)
        )
    }
}
