package com.georelief.survey.ui.screens

import android.content.Intent
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.expandVertically
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.shrinkVertically
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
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
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Add
import androidx.compose.material.icons.filled.Archive
import androidx.compose.material.icons.filled.Delete
import androidx.compose.material.icons.filled.Download
import androidx.compose.material.icons.filled.FolderOpen
import androidx.compose.material.icons.filled.PhotoCamera
import androidx.compose.material.icons.filled.Share
import androidx.compose.material.icons.filled.Star
import androidx.compose.material.icons.filled.Terrain
import androidx.compose.material.icons.filled.Videocam
import androidx.compose.material3.Button
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.georelief.survey.data.ExportFormat
import com.georelief.survey.domain.fusion.OrientationMath
import com.georelief.survey.domain.model.SlamCapture
import com.georelief.survey.domain.model.SurveyPhoto
import com.georelief.survey.domain.model.SurveyPoint
import com.georelief.survey.domain.model.SurveySession
import com.georelief.survey.ui.components.ExpressiveEmptyState
import com.georelief.survey.ui.components.PhotoDetailDialog
import com.georelief.survey.ui.components.SectionHeader
import com.georelief.survey.ui.components.pressScale
import com.georelief.survey.ui.components.rememberPhotoThumbnail
import com.georelief.survey.ui.theme.GeoMotion
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun RecordsScreen(
    sessions: List<SurveySession>,
    activeSession: SurveySession?,
    activePoints: List<SurveyPoint>,
    activePhotos: List<SurveyPhoto> = emptyList(),
    activeSlamCaptures: List<SlamCapture> = emptyList(),
    isActive: Boolean = true,
    onSelectSession: (SurveySession) -> Unit,
    onDeleteSession: (SurveySession) -> Unit,
    onNewSession: () -> Unit,
    onGenerateDemo: () -> Unit,
    packing: Boolean,
    onBundle: (Long, android.net.Uri?) -> Unit,
    onShareExport: (ExportFormat) -> Intent?,
    onGetExportContent: (ExportFormat) -> String?,
    onSharePhoto: (SurveyPhoto) -> Intent? = { null },
    onDeletePhoto: (SurveyPhoto) -> Unit = {},
    onDeleteSlamCapture: (SlamCapture) -> Unit = {},
    onMessage: (String) -> Unit,
    modifier: Modifier = Modifier
) {
    val cs = MaterialTheme.colorScheme
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val dateFmt = remember { SimpleDateFormat("MM-dd HH:mm", Locale.CHINA) }
    var pendingSaveFormat by remember { mutableStateOf<ExportFormat?>(null) }
    var showExportSheet by remember { mutableStateOf(false) }
    var inspectingPhoto by remember { mutableStateOf<SurveyPhoto?>(null) }

    val recentPoints = remember(activePoints) { activePoints.asReversed().take(20) }

    var pendingId by rememberSaveable { mutableStateOf<Long?>(null) }
    val saveZip = rememberLauncherForActivityResult(
        ActivityResultContracts.CreateDocument("application/zip")
    ) { uri ->
        val id = pendingId
        pendingId = null
        if (uri != null && id != null) onBundle(id, uri)
    }

    val saveFileLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.CreateDocument("*/*")
    ) { uri ->
        val fmt = pendingSaveFormat
        pendingSaveFormat = null
        if (uri != null && fmt != null) {
            scope.launch {
                val result = withContext(Dispatchers.IO) {
                    runCatching {
                        val content = onGetExportContent(fmt) ?: error("当前测区无数据可导出")
                        context.contentResolver.openOutputStream(uri)?.use { os ->
                            os.write(content.toByteArray(Charsets.UTF_8))
                        } ?: error("无法打开输出文件")
                    }
                }
                result.onSuccess { onMessage("已保存 ${fmt.label}") }
                    .onFailure { onMessage("保存失败: ${it.message}") }
            }
        }
    }

    LazyColumn(
        modifier = modifier
            .fillMaxSize()
            .statusBarsPadding(),
        contentPadding = PaddingValues(horizontal = 16.dp, vertical = 12.dp),
        verticalArrangement = Arrangement.spacedBy(10.dp)
    ) {
        // Header Quick Actions
        item(key = "header-actions", contentType = "actions") {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(10.dp)
            ) {
                Button(
                    onClick = onNewSession,
                    shape = CircleShape,
                    modifier = Modifier
                        .weight(1f)
                        .height(48.dp)
                        .pressScale()
                ) {
                    Icon(Icons.Default.Add, contentDescription = null, modifier = Modifier.size(18.dp))
                    Spacer(Modifier.width(6.dp))
                    Text("新建测区", fontWeight = FontWeight.SemiBold)
                }
                FilledTonalButton(
                    onClick = onGenerateDemo,
                    shape = CircleShape,
                    modifier = Modifier
                        .weight(1f)
                        .height(48.dp)
                        .pressScale()
                ) {
                    Icon(Icons.Default.Terrain, contentDescription = null, modifier = Modifier.size(18.dp))
                    Spacer(Modifier.width(6.dp))
                    Text("模拟演练", fontWeight = FontWeight.SemiBold)
                }
            }
        }

        // Active Session Export Hero Card
        if (activeSession != null && (activePoints.isNotEmpty() || activePhotos.isNotEmpty() || activeSlamCaptures.isNotEmpty())) {
            item(key = "active-export-card", contentType = "hero") {
                AnimatedContent(
                    targetState = activeSession.id,
                    transitionSpec = { fadeIn(GeoMotion.fade()) togetherWith fadeOut(GeoMotion.fade()) },
                    label = "activeSessionHero"
                ) { _ ->
                    Surface(
                        color = cs.primaryContainer,
                        shape = RoundedCornerShape(28.dp),
                        border = BorderStroke(1.dp, cs.primary.copy(alpha = 0.16f)),
                        modifier = Modifier.fillMaxWidth()
                    ) {
                        Column(
                            modifier = Modifier
                                .fillMaxWidth()
                                .padding(18.dp),
                            verticalArrangement = Arrangement.spacedBy(10.dp)
                        ) {
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.SpaceBetween,
                                verticalAlignment = Alignment.CenterVertically
                            ) {
                                Row(
                                    verticalAlignment = Alignment.CenterVertically,
                                    horizontalArrangement = Arrangement.spacedBy(6.dp)
                                ) {
                                    Icon(
                                        Icons.Default.Archive,
                                        contentDescription = null,
                                        tint = cs.onPrimaryContainer,
                                        modifier = Modifier.size(16.dp)
                                    )
                                    Text(
                                        text = "当前测区打包",
                                        style = MaterialTheme.typography.labelLarge,
                                        color = cs.onPrimaryContainer.copy(alpha = 0.85f)
                                    )
                                }
                                Surface(
                                    color = cs.surface.copy(alpha = 0.35f),
                                    shape = CircleShape
                                ) {
                                    val slamBadge = if (activeSlamCaptures.isNotEmpty()) " · ${activeSlamCaptures.size}扫描" else ""
                                    Text(
                                        text = "${activePoints.size}点 · ${activePhotos.size}图$slamBadge",
                                        color = cs.onPrimaryContainer,
                                        fontFamily = FontFamily.Monospace,
                                        style = TextStyle(fontFeatureSettings = "tnum"),
                                        fontWeight = FontWeight.SemiBold,
                                        fontSize = 11.sp,
                                        modifier = Modifier.padding(horizontal = 9.dp, vertical = 3.dp)
                                    )
                                }
                            }

                            Text(
                                text = activeSession.name,
                                style = MaterialTheme.typography.titleLarge,
                                color = cs.onPrimaryContainer,
                                fontWeight = FontWeight.Bold,
                                maxLines = 2,
                                overflow = TextOverflow.Ellipsis
                            )

                            Text(
                                text = "ZIP 含原图、SLAM 扫描视频与同步遥测、定位表及 GeoJSON；导入电脑端 GeoRelief Desktop 即可一键 KV-SLAM 三维重建。",
                                style = MaterialTheme.typography.bodySmall,
                                color = cs.onPrimaryContainer.copy(alpha = 0.78f),
                                lineHeight = 16.sp
                            )

                            AnimatedVisibility(
                                visible = packing,
                                enter = expandVertically(GeoMotion.snappy()) + fadeIn(GeoMotion.fade()),
                                exit = shrinkVertically(GeoMotion.snappy()) + fadeOut(GeoMotion.fade())
                            ) {
                                LinearProgressIndicator(
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .height(5.dp)
                                        .clip(CircleShape),
                                    color = cs.primary,
                                    trackColor = cs.surface.copy(alpha = 0.35f)
                                )
                            }

                            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                                Button(
                                    enabled = !packing,
                                    shape = CircleShape,
                                    modifier = Modifier
                                        .weight(1f)
                                        .pressScale(enabled = !packing),
                                    onClick = {
                                        pendingId = activeSession.id
                                        saveZip.launch(activeSession.name.replace('/', '_') + ".zip")
                                    }
                                ) {
                                    Icon(Icons.Default.Download, contentDescription = null, modifier = Modifier.size(16.dp))
                                    Spacer(Modifier.width(5.dp))
                                    Text(if (packing) "打包中…" else "保存 ZIP", fontWeight = FontWeight.SemiBold)
                                }
                                FilledTonalButton(
                                    enabled = !packing,
                                    shape = CircleShape,
                                    modifier = Modifier
                                        .weight(1f)
                                        .pressScale(enabled = !packing),
                                    onClick = { onBundle(activeSession.id, null) }
                                ) {
                                    Icon(Icons.Default.Share, contentDescription = null, modifier = Modifier.size(16.dp))
                                    Spacer(Modifier.width(5.dp))
                                    Text("分享 ZIP", fontWeight = FontWeight.SemiBold)
                                }
                            }

                            TextButton(
                                modifier = Modifier.fillMaxWidth(),
                                onClick = { showExportSheet = true }
                            ) {
                                Text("按格式单独导出", color = cs.onPrimaryContainer, fontWeight = FontWeight.Medium)
                            }
                        }
                    }
                }
            }
        }

        // Sessions Section Header
        item(key = "sessions-header", contentType = "header") {
            SectionHeader(
                title = "全部测区",
                badge = "${sessions.size}",
                modifier = Modifier.padding(top = 4.dp)
            )
        }

        // Sessions List
        if (sessions.isEmpty()) {
            item(key = "empty-sessions", contentType = "empty") {
                Surface(
                    color = cs.surfaceContainerLow,
                    shape = RoundedCornerShape(24.dp),
                    modifier = Modifier.fillMaxWidth()
                ) {
                    ExpressiveEmptyState(
                        icon = Icons.Default.FolderOpen,
                        title = "暂无测区记录",
                        subtitle = "点击上方「新建测区」开始实地测绘，或运行「模拟演练」快速体验等高线与 3D 模型",
                        actionLabel = "生成模拟演练",
                        onAction = onGenerateDemo,
                        animate = isActive
                    )
                }
            }
        } else {
            items(sessions, key = { "session-${it.id}" }, contentType = { "session" }) { s ->
                val selected = activeSession?.id == s.id
                val cardBg by animateColorAsState(
                    targetValue = if (selected) cs.secondaryContainer else cs.surfaceContainerLow,
                    animationSpec = GeoMotion.fade(),
                    label = "sessionBg_${s.id}"
                )
                val borderColor by animateColorAsState(
                    targetValue = if (selected) cs.primary.copy(alpha = 0.42f) else cs.outlineVariant.copy(alpha = 0.16f),
                    animationSpec = GeoMotion.fade(),
                    label = "sessionBorder_${s.id}"
                )
                Surface(
                    color = cardBg,
                    shape = RoundedCornerShape(22.dp),
                    border = BorderStroke(1.dp, borderColor),
                    modifier = Modifier
                        .fillMaxWidth()
                        .animateItem(
                            fadeInSpec = GeoMotion.fade(),
                            placementSpec = GeoMotion.page(),
                            fadeOutSpec = GeoMotion.fade()
                        )
                        .clip(RoundedCornerShape(22.dp))
                        .clickable { onSelectSession(s) }
                        .pressScale(pressedScale = 0.985f)
                ) {
                    Row(
                        modifier = Modifier.padding(horizontal = 16.dp, vertical = 13.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(10.dp)
                    ) {
                        Box(
                            modifier = Modifier
                                .size(9.dp)
                                .clip(CircleShape)
                                .background(if (selected) cs.primary else cs.outlineVariant.copy(alpha = 0.55f))
                        )
                        Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
                            Text(
                                text = s.name,
                                color = if (selected) cs.onSecondaryContainer else cs.onSurface,
                                fontWeight = FontWeight.SemiBold,
                                fontSize = 14.sp,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis
                            )
                            val photoTag = if (s.photoCount > 0) " · ${s.photoCount} 图" else ""
                            val slamTag = if (s.slamCount > 0) " · ${s.slamCount} 扫描" else ""
                            Text(
                                text = "${s.pointCount} 点$photoTag$slamTag · ${dateFmt.format(Date(s.updatedAtMs))}",
                                color = if (selected) cs.onSecondaryContainer.copy(alpha = 0.78f) else cs.onSurfaceVariant,
                                fontFamily = FontFamily.Monospace,
                                style = TextStyle(fontFeatureSettings = "tnum"),
                                fontSize = 11.sp
                            )
                        }
                        IconButton(onClick = { onDeleteSession(s) }) {
                            Icon(
                                Icons.Default.Delete,
                                contentDescription = "删除",
                                tint = cs.error.copy(alpha = 0.82f),
                                modifier = Modifier.size(19.dp)
                            )
                        }
                    }
                }
            }
        }

        // Active Session KV-SLAM Scans
        if (activeSlamCaptures.isNotEmpty()) {
            item(key = "slam-header", contentType = "header") {
                SectionHeader(
                    title = "KV-SLAM 三维扫描",
                    badge = "${activeSlamCaptures.size}",
                    modifier = Modifier.padding(top = 8.dp)
                )
            }
            items(activeSlamCaptures, key = { "slam-${it.id}" }, contentType = { "slam-row" }) { sc ->
                Surface(
                    color = cs.surfaceContainerLow,
                    shape = RoundedCornerShape(18.dp),
                    border = BorderStroke(1.dp, cs.outlineVariant.copy(alpha = 0.18f)),
                    modifier = Modifier
                        .fillMaxWidth()
                        .animateItem(placementSpec = GeoMotion.page())
                ) {
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(horizontal = 14.dp, vertical = 11.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(10.dp)
                    ) {
                        Surface(
                            color = cs.tertiaryContainer,
                            shape = CircleShape,
                            modifier = Modifier.size(36.dp)
                        ) {
                            Box(contentAlignment = Alignment.Center) {
                                Icon(
                                    Icons.Default.Videocam,
                                    contentDescription = null,
                                    tint = cs.onTertiaryContainer,
                                    modifier = Modifier.size(18.dp)
                                )
                            }
                        }
                        Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
                            val gnssTag = if (sc.hasGnssAnchor) "GNSS已锚定" else "纯视觉"
                            Text(
                                text = "${sc.captureCode} · ${sc.width}×${sc.height}@${sc.fps}fps · $gnssTag",
                                color = cs.onSurface,
                                fontWeight = FontWeight.SemiBold,
                                fontSize = 13.sp,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis
                            )
                            val durSec = sc.durationMs / 1000.0
                            val mb = sc.videoSizeBytes / (1024.0 * 1024.0)
                            Text(
                                text = String.format(
                                    Locale.US,
                                    "%.1fs · %d 遥测帧 · %.1f MB · %s",
                                    durSec,
                                    sc.telemetrySampleCount,
                                    mb,
                                    dateFmt.format(Date(sc.startedAtMs))
                                ),
                                color = cs.onSurfaceVariant,
                                fontFamily = FontFamily.Monospace,
                                style = TextStyle(fontFeatureSettings = "tnum"),
                                fontSize = 11.sp
                            )
                        }
                        IconButton(onClick = { onDeleteSlamCapture(sc) }) {
                            Icon(
                                Icons.Default.Delete,
                                contentDescription = "删除扫描",
                                tint = cs.error.copy(alpha = 0.82f),
                                modifier = Modifier.size(18.dp)
                            )
                        }
                    }
                }
            }
        }

        // Active Session Photos Gallery
        if (activePhotos.isNotEmpty()) {
            item(key = "photos-header", contentType = "header") {
                SectionHeader(
                    title = "测区定位照片",
                    badge = "${activePhotos.size}",
                    modifier = Modifier.padding(top = 8.dp)
                )
            }
            item(key = "photos-row", contentType = "photo-row") {
                LazyRow(
                    horizontalArrangement = Arrangement.spacedBy(10.dp),
                    modifier = Modifier.fillMaxWidth()
                ) {
                    items(activePhotos, key = { "photo-${it.id}" }, contentType = { "photo-card" }) { ph ->
                        PhotoGalleryCard(
                            photo = ph,
                            onClick = { inspectingPhoto = ph },
                            modifier = Modifier.animateItem(placementSpec = GeoMotion.page())
                        )
                    }
                }
            }
        }

        // Compact Recent 3D Points Preview
        if (recentPoints.isNotEmpty()) {
            item(key = "points-header", contentType = "header") {
                SectionHeader(
                    title = "近期三维测点",
                    badge = "${recentPoints.size}/${activePoints.size}",
                    modifier = Modifier.padding(top = 8.dp)
                )
            }
            items(recentPoints, key = { "point-${it.id}" }, contentType = { "point-row" }) { pt ->
                Surface(
                    color = cs.surfaceContainerLow,
                    shape = RoundedCornerShape(16.dp),
                    modifier = Modifier
                        .fillMaxWidth()
                        .animateItem(placementSpec = GeoMotion.page())
                ) {
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(horizontal = 14.dp, vertical = 10.dp),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(6.dp),
                            modifier = Modifier.weight(1f)
                        ) {
                            if (pt.isControlPoint) {
                                Icon(
                                    Icons.Default.Star,
                                    contentDescription = "控制点",
                                    tint = cs.tertiary,
                                    modifier = Modifier.size(14.dp)
                                )
                            }
                            Text(
                                text = "E ${String.format(Locale.US, "%.1f", pt.eastM)} · N ${String.format(Locale.US, "%.1f", pt.northM)} m",
                                color = cs.onSurface,
                                fontFamily = FontFamily.Monospace,
                                style = TextStyle(fontFeatureSettings = "tnum"),
                                fontSize = 12.sp,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis
                            )
                        }
                        Spacer(Modifier.width(8.dp))
                        Text(
                            text = "${String.format(Locale.US, "%.2f", pt.fusedAltM)} m",
                            color = cs.primary,
                            fontFamily = FontFamily.Monospace,
                            style = TextStyle(fontFeatureSettings = "tnum"),
                            fontWeight = FontWeight.Bold,
                            fontSize = 13.sp
                        )
                    }
                }
            }
        }
    }

    if (showExportSheet && activeSession != null) {
        ModalBottomSheet(
            onDismissRequest = { showExportSheet = false },
            containerColor = cs.surfaceContainerLow,
            shape = RoundedCornerShape(topStart = 32.dp, topEnd = 32.dp)
        ) {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 20.dp)
                    .verticalScroll(rememberScrollState())
                    .padding(bottom = 28.dp),
                verticalArrangement = Arrangement.spacedBy(10.dp)
            ) {
                Text(
                    text = "导出 ${activeSession.name}",
                    style = MaterialTheme.typography.titleMedium,
                    fontWeight = FontWeight.Bold
                )
                ExportFormat.entries.forEach { fmt ->
                    Surface(
                        color = cs.surfaceContainer,
                        shape = RoundedCornerShape(20.dp),
                        modifier = Modifier.fillMaxWidth()
                    ) {
                        Row(
                            modifier = Modifier.padding(horizontal = 16.dp, vertical = 10.dp),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Column(Modifier.weight(1f)) {
                                Text(fmt.label, color = cs.onSurface, fontWeight = FontWeight.Medium, fontSize = 13.sp)
                                Text(".${fmt.ext}", color = cs.onSurfaceVariant, fontFamily = FontFamily.Monospace, fontSize = 10.sp)
                            }
                            Row {
                                IconButton(
                                    onClick = {
                                        showExportSheet = false
                                        pendingSaveFormat = fmt
                                        saveFileLauncher.launch("${activeSession.name}.${fmt.ext}")
                                    }
                                ) {
                                    Icon(Icons.Default.Download, contentDescription = "保存", tint = cs.primary)
                                }
                                IconButton(
                                    onClick = {
                                        showExportSheet = false
                                        onShareExport(fmt)?.let { intent ->
                                            context.startActivity(Intent.createChooser(intent, fmt.label))
                                        }
                                    }
                                ) {
                                    Icon(Icons.Default.Share, contentDescription = "分享", tint = cs.tertiary)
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
}

@Composable
private fun PhotoGalleryCard(
    photo: SurveyPhoto,
    onClick: () -> Unit,
    modifier: Modifier = Modifier
) {
    val cs = MaterialTheme.colorScheme
    val thumb = rememberPhotoThumbnail(photo.filePath, maxDimPx = 420)
    val thumbAlpha by animateFloatAsState(
        targetValue = if (thumb != null) 1f else 0f,
        animationSpec = GeoMotion.fade(),
        label = "thumbFade_${photo.id}"
    )

    Surface(
        color = cs.surfaceContainerLow,
        shape = RoundedCornerShape(20.dp),
        border = BorderStroke(1.dp, cs.outlineVariant.copy(alpha = 0.18f)),
        modifier = modifier
            .width(198.dp)
            .clip(RoundedCornerShape(20.dp))
            .clickable(onClick = onClick)
            .pressScale()
    ) {
        Column(modifier = Modifier.padding(10.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(108.dp)
                    .clip(RoundedCornerShape(14.dp))
                    .background(cs.surfaceContainerHighest),
                contentAlignment = Alignment.Center
            ) {
                if (thumb != null) {
                    Image(
                        bitmap = thumb,
                        contentDescription = photo.photoCode,
                        contentScale = ContentScale.Crop,
                        modifier = Modifier
                            .matchParentSize()
                            .graphicsLayer { alpha = thumbAlpha }
                    )
                    Box(
                        modifier = Modifier
                            .matchParentSize()
                            .background(
                                Brush.verticalGradient(
                                    colors = listOf(Color.Black.copy(alpha = 0.25f), Color.Transparent)
                                )
                            )
                    )
                } else {
                    Icon(Icons.Default.PhotoCamera, contentDescription = null, tint = cs.onSurfaceVariant)
                }
                Surface(
                    color = cs.primaryContainer.copy(alpha = 0.92f),
                    shape = CircleShape,
                    modifier = Modifier
                        .align(Alignment.TopStart)
                        .padding(6.dp)
                ) {
                    Text(
                        text = photo.photoCode,
                        color = cs.onPrimaryContainer,
                        fontFamily = FontFamily.Monospace,
                        fontWeight = FontWeight.Bold,
                        fontSize = 10.sp,
                        modifier = Modifier.padding(horizontal = 7.dp, vertical = 2.dp)
                    )
                }
            }
            Text(
                text = photo.fileName,
                color = cs.onSurface,
                fontFamily = FontFamily.Monospace,
                fontWeight = FontWeight.SemiBold,
                fontSize = 11.sp,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis
            )
            val focalTag = photo.equivFocal35mm?.let { " · ${String.format(Locale.US, "%.0f", it)}mm" } ?: ""
            Text(
                text = "${photo.directionLabel} · ${OrientationMath.formatPitchSummary(photo.pitchDeg)}$focalTag",
                color = cs.primary,
                fontSize = 10.sp,
                fontWeight = FontWeight.Medium,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis
            )
            Text(
                text = "高程 ${String.format(Locale.US, "%.2f", photo.fusedAltM)}m",
                color = cs.onSurfaceVariant,
                fontFamily = FontFamily.Monospace,
                style = TextStyle(fontFeatureSettings = "tnum"),
                fontSize = 10.sp
            )
        }
    }
}
