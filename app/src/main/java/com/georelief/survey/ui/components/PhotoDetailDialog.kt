package com.georelief.survey.ui.components

import android.content.Intent
import android.graphics.Bitmap
import android.graphics.BitmapFactory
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
import androidx.compose.foundation.layout.height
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
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.georelief.survey.domain.fusion.OrientationMath
import com.georelief.survey.domain.model.SurveyPhoto
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

@Composable
fun rememberPhotoThumbnail(filePath: String, maxDimPx: Int = 720): ImageBitmap? {
    val bmp by produceState<ImageBitmap?>(initialValue = null, key1 = filePath, key2 = maxDimPx) {
        value = withContext(Dispatchers.IO) {
            decodeSampledBitmap(filePath, maxDimPx)?.asImageBitmap()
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
        var sample = 1
        while (w / sample > maxDim || h / sample > maxDim) {
            sample *= 2
        }
        val decodeOpts = BitmapFactory.Options().apply { inSampleSize = sample }
        val raw = BitmapFactory.decodeFile(path, decodeOpts) ?: return@runCatching null
        // Respect EXIF orientation if present
        val exif = runCatching { android.media.ExifInterface(path) }.getOrNull()
        val rotDeg = when (exif?.getAttributeInt(android.media.ExifInterface.TAG_ORIENTATION, android.media.ExifInterface.ORIENTATION_NORMAL)) {
            android.media.ExifInterface.ORIENTATION_ROTATE_90 -> 90f
            android.media.ExifInterface.ORIENTATION_ROTATE_180 -> 180f
            android.media.ExifInterface.ORIENTATION_ROTATE_270 -> 270f
            else -> 0f
        }
        if (rotDeg == 0f) {
            raw
        } else {
            val matrix = android.graphics.Matrix().apply { postRotate(rotDeg) }
            Bitmap.createBitmap(raw, 0, 0, raw.width, raw.height, matrix, true)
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
    val timeFmt = remember { SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.CHINA) }
    val fovDeg = OrientationMath.horizontalFovDeg(photo.equivFocal35mm)

    AlertDialog(
        onDismissRequest = onDismiss,
        title = {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                Surface(color = cs.primaryContainer, shape = CircleShape) {
                    Text(
                        text = photo.photoCode,
                        color = cs.onPrimaryContainer,
                        fontWeight = FontWeight.Bold,
                        fontFamily = FontFamily.Monospace,
                        fontSize = 13.sp,
                        modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp)
                    )
                }
                Text(
                    text = photo.fileName,
                    fontFamily = FontFamily.Monospace,
                    fontSize = 13.sp,
                    maxLines = 1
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
                            modifier = Modifier.matchParentSize()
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
                        verticalArrangement = Arrangement.spacedBy(4.dp)
                    ) {
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Icon(Icons.Default.LocationOn, contentDescription = null, tint = cs.primary, modifier = Modifier.size(16.dp))
                            Spacer(Modifier.width(6.dp))
                            Text("软件融合位置与高程", fontWeight = FontWeight.SemiBold, fontSize = 12.sp, color = cs.onSurface)
                        }
                        Text(
                            text = "经纬度: ${String.format(Locale.US, "%.7f", photo.latitude)}°, ${String.format(Locale.US, "%.7f", photo.longitude)}°",
                            fontFamily = FontFamily.Monospace,
                            fontSize = 11.sp,
                            color = cs.onSurface
                        )
                        Text(
                            text = "局部坐标: E ${String.format(Locale.US, "%.2f", photo.eastM)}m · N ${String.format(Locale.US, "%.2f", photo.northM)}m",
                            fontFamily = FontFamily.Monospace,
                            fontSize = 11.sp,
                            color = cs.onSurfaceVariant
                        )
                        Text(
                            text = "海拔高程: ${String.format(Locale.US, "%.2f", photo.fusedAltM)} m (±H ${String.format(Locale.US, "%.1f", photo.hAccuracyM)}m / ±V ${String.format(Locale.US, "%.2f", photo.vAccuracyM)}m)",
                            fontFamily = FontFamily.Monospace,
                            fontWeight = FontWeight.SemiBold,
                            fontSize = 11.sp,
                            color = cs.primary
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
                        verticalArrangement = Arrangement.spacedBy(4.dp)
                    ) {
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Icon(Icons.Default.Explore, contentDescription = null, tint = cs.tertiary, modifier = Modifier.size(16.dp))
                            Spacer(Modifier.width(6.dp))
                            Text("三维拍摄姿态与光学焦距", fontWeight = FontWeight.SemiBold, fontSize = 12.sp, color = cs.onSurface)
                        }
                        Text(
                            text = "水平方位: ${photo.directionLabel} (${String.format(Locale.US, "%.1f", photo.azimuthDeg)}° 真北)",
                            fontFamily = FontFamily.Monospace,
                            fontSize = 11.sp,
                            color = cs.onSurface
                        )
                        Text(
                            text = "俯仰姿态: ${OrientationMath.formatPitchSummary(photo.pitchDeg)} · 横滚 ${String.format(Locale.US, "%+.1f", photo.rollDeg)}°",
                            fontFamily = FontFamily.Monospace,
                            fontSize = 11.sp,
                            color = cs.onSurface
                        )
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Icon(Icons.Default.CameraAlt, contentDescription = null, tint = cs.secondary, modifier = Modifier.size(14.dp))
                            Spacer(Modifier.width(5.dp))
                            val eqText = photo.equivFocal35mm?.let { String.format(Locale.US, "%.1f mm", it) } ?: "未知"
                            val phyText = photo.focalLengthMm?.let { String.format(Locale.US, " (物理 %.2fmm)", it) } ?: ""
                            Text(
                                text = "等效焦距: $eqText$phyText · 视场角 ${String.format(Locale.US, "%.0f", fovDeg)}°",
                                fontFamily = FontFamily.Monospace,
                                fontSize = 11.sp,
                                color = cs.onSurfaceVariant
                            )
                        }
                        Text(
                            text = "拍摄时间: ${timeFmt.format(Date(photo.timestampMs))}",
                            fontSize = 11.sp,
                            color = cs.onSurfaceVariant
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
                contentPadding = PaddingValues(horizontal = 14.dp, vertical = 6.dp)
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
                        contentPadding = PaddingValues(horizontal = 12.dp, vertical = 6.dp)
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
