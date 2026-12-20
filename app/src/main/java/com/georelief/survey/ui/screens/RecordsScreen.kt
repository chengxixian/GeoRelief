package com.georelief.survey.ui.screens

import android.content.Intent
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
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
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Add
import androidx.compose.material.icons.filled.Delete
import androidx.compose.material.icons.filled.Download
import androidx.compose.material.icons.filled.IosShare
import androidx.compose.material.icons.filled.PhotoCamera
import androidx.compose.material.icons.filled.Share
import androidx.compose.material.icons.filled.Terrain
import androidx.compose.material3.Button
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.georelief.survey.data.ExportFormat
import com.georelief.survey.domain.fusion.OrientationMath
import com.georelief.survey.domain.model.SurveyPhoto
import com.georelief.survey.domain.model.SurveyPoint
import com.georelief.survey.domain.model.SurveySession
import com.georelief.survey.ui.components.PhotoDetailDialog
import com.georelief.survey.ui.components.rememberPhotoThumbnail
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
    onMessage: (String) -> Unit,
    modifier: Modifier = Modifier
) {
    val cs = MaterialTheme.colorScheme
    val context = LocalContext.current
    val dateFmt = remember { SimpleDateFormat("MM-dd HH:mm", Locale.CHINA) }
    var pendingSaveFormat by remember { mutableStateOf<ExportFormat?>(null) }
    var showExportSheet by remember { mutableStateOf(false) }
    var inspectingPhoto by remember { mutableStateOf<SurveyPhoto?>(null) }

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
            val content = onGetExportContent(fmt)
            if (content != null) {
                try {
                    context.contentResolver.openOutputStream(uri)?.use { os ->
                        os.write(content.toByteArray(Charsets.UTF_8))
                    }
                    onMessage("已保存 ${fmt.label}")
                } catch (e: Exception) {
                    onMessage("保存失败: ${e.message}")
                }
            }
        }
    }

    LazyColumn(
        modifier = modifier
            .fillMaxSize()
            .statusBarsPadding()
            .padding(horizontal = 16.dp, vertical = 10.dp),
        verticalArrangement = Arrangement.spacedBy(10.dp)
    ) {
        // Minimal 2-Button Header Actions
        item {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(10.dp)
            ) {
                Button(
                    onClick = onNewSession,
                    shape = CircleShape,
                    modifier = Modifier.weight(1f)
                ) {
                    Icon(Icons.Default.Add, contentDescription = null, modifier = Modifier.size(18.dp))
                    Spacer(Modifier.width(6.dp))
                    Text("新建测区")
                }
                FilledTonalButton(
                    onClick = onGenerateDemo,
                    shape = CircleShape,
                    modifier = Modifier.weight(1f)
                ) {
                    Icon(Icons.Default.Terrain, contentDescription = null, modifier = Modifier.size(18.dp))
                    Spacer(Modifier.width(6.dp))
                    Text("模拟演练")
                }
            }
        }

        // Active Session Export Trigger Pill
        if (activeSession != null && (activePoints.isNotEmpty() || activePhotos.isNotEmpty())) {
            item {
                Surface(color = cs.primaryContainer, shape = RoundedCornerShape(24.dp)) {
                    Column(Modifier.fillMaxWidth().padding(18.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                        Text("当前测区  /  ${activePoints.size} 测点 · ${activePhotos.size} 照片",
                            style = MaterialTheme.typography.labelLarge)
                        Text(activeSession.name, style = MaterialTheme.typography.titleLarge,
                            fontWeight = FontWeight.Bold, maxLines = 2, overflow = TextOverflow.Ellipsis)
                        Text("ZIP 包含原图和定位数据，请谨慎分享。地形生成后附带 DEM 和 OBJ。",
                            style = MaterialTheme.typography.bodySmall)
                        if (packing) androidx.compose.material3.LinearProgressIndicator(Modifier.fillMaxWidth())
                        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            Button(enabled = !packing, modifier = Modifier.weight(1f), onClick = {
                                pendingId = activeSession.id
                                saveZip.launch(activeSession.name.replace('/', '_') + ".zip")
                            }) { Text(if (packing) "打包中…" else "保存 ZIP") }
                            FilledTonalButton(enabled = !packing, modifier = Modifier.weight(1f),
                                onClick = { onBundle(activeSession.id, null) }) { Text("分享 ZIP") }
                        }
                        androidx.compose.material3.TextButton(modifier = Modifier.fillMaxWidth(),
                            onClick = { showExportSheet = true }) { Text("按格式单独导出", color = cs.onPrimaryContainer) }
                    }
                }
            }
        }

        item { Text("全部测区 · ${sessions.size}", style = MaterialTheme.typography.titleMedium) }
        // Sessions List
        if (sessions.isEmpty()) {
            item {
                Text(
                    text = "暂无测区记录",
                    color = cs.onSurfaceVariant,
                    fontSize = 13.sp,
                    modifier = Modifier.padding(vertical = 20.dp)
                )
            }
        } else {
            items(sessions, key = { "session-${it.id}" }) { s ->
                val selected = activeSession?.id == s.id
                Surface(
                    color = if (selected) cs.secondaryContainer else cs.surfaceContainerLow,
                    shape = RoundedCornerShape(22.dp),
                    modifier = Modifier
                        .fillMaxWidth()
                        .clickable { onSelectSession(s) }
                ) {
                    Row(
                        modifier = Modifier.padding(horizontal = 16.dp, vertical = 12.dp),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Column(Modifier.weight(1f)) {
                            Text(
                                text = s.name,
                                color = if (selected) cs.onSecondaryContainer else cs.onSurface,
                                fontWeight = FontWeight.SemiBold,
                                fontSize = 14.sp
                            )
                            val photoTag = if (s.photoCount > 0) " · ${s.photoCount} 图" else ""
                            Text(
                                text = "${s.pointCount} 点$photoTag · ${dateFmt.format(Date(s.updatedAtMs))}",
                                color = cs.onSurfaceVariant,
                                fontSize = 11.sp
                            )
                        }
                        IconButton(onClick = { onDeleteSession(s) }) {
                            Icon(
                                Icons.Default.Delete,
                                contentDescription = "删除",
                                tint = cs.error.copy(alpha = 0.8f),
                                modifier = Modifier.size(19.dp)
                            )
                        }
                    }
                }
            }
        }

        // Active Session Photos Gallery
        if (activePhotos.isNotEmpty()) {
            item {
                Text(
                    text = "测区定位照片 (${activePhotos.size})",
                    color = cs.onSurfaceVariant,
                    fontSize = 12.sp,
                    modifier = Modifier.padding(top = 6.dp)
                )
            }
            item {
                LazyRow(
                    horizontalArrangement = Arrangement.spacedBy(10.dp),
                    modifier = Modifier.fillMaxWidth()
                ) {
                    items(activePhotos, key = { "photo-${it.id}" }) { ph ->
                        val thumb = rememberPhotoThumbnail(ph.filePath, maxDimPx = 420)
                        Surface(
                            color = cs.surfaceContainerLow,
                            shape = RoundedCornerShape(20.dp),
                            modifier = Modifier
                                .width(196.dp)
                                .clickable { inspectingPhoto = ph }
                        ) {
                            Column(modifier = Modifier.padding(10.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                                Box(
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .height(104.dp)
                                        .clip(RoundedCornerShape(14.dp))
                                        .background(cs.surfaceContainerHighest),
                                    contentAlignment = Alignment.Center
                                ) {
                                    if (thumb != null) {
                                        Image(
                                            bitmap = thumb,
                                            contentDescription = ph.photoCode,
                                            contentScale = ContentScale.Crop,
                                            modifier = Modifier.matchParentSize()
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
                                            text = ph.photoCode,
                                            color = cs.onPrimaryContainer,
                                            fontFamily = FontFamily.Monospace,
                                            fontWeight = FontWeight.Bold,
                                            fontSize = 10.sp,
                                            modifier = Modifier.padding(horizontal = 7.dp, vertical = 2.dp)
                                        )
                                    }
                                }
                                Text(
                                    text = ph.fileName,
                                    color = cs.onSurface,
                                    fontFamily = FontFamily.Monospace,
                                    fontWeight = FontWeight.SemiBold,
                                    fontSize = 11.sp,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis
                                )
                                val focalTag = ph.equivFocal35mm?.let { " · ${String.format(Locale.US, "%.0f", it)}mm" } ?: ""
                                Text(
                                    text = "${ph.directionLabel} · ${OrientationMath.formatPitchSummary(ph.pitchDeg)}$focalTag",
                                    color = cs.primary,
                                    fontSize = 10.sp,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis
                                )
                                Text(
                                    text = "高程 ${String.format(Locale.US, "%.2f", ph.fusedAltM)}m",
                                    color = cs.onSurfaceVariant,
                                    fontFamily = FontFamily.Monospace,
                                    fontSize = 10.sp
                                )
                            }
                        }
                    }
                }
            }
        }

        // Compact Recent 3D Points Preview
        if (activePoints.isNotEmpty()) {
            item {
                Text(
                    text = "三维测点 (${minOf(20, activePoints.size)}/${activePoints.size})",
                    color = cs.onSurfaceVariant,
                    fontSize = 12.sp,
                    modifier = Modifier.padding(top = 6.dp)
                )
            }
            val recent = activePoints.asReversed().take(20)
            items(recent, key = { "point-${it.id}" }) { pt ->
                Surface(
                    color = cs.surfaceContainerLow,
                    shape = RoundedCornerShape(16.dp),
                    modifier = Modifier.fillMaxWidth()
                ) {
                    Row(
                        modifier = Modifier.padding(horizontal = 14.dp, vertical = 10.dp),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Text(
                            text = "${if (pt.isControlPoint) "★ " else ""}E ${String.format(Locale.US, "%.1f", pt.eastM)} · N ${String.format(Locale.US, "%.1f", pt.northM)} m",
                            color = cs.onSurface,
                            fontFamily = FontFamily.Monospace,
                            fontSize = 12.sp
                        )
                        Text(
                            text = "${String.format(Locale.US, "%.2f", pt.fusedAltM)} m",
                            color = cs.primary,
                            fontFamily = FontFamily.Monospace,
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
                    .verticalScroll(rememberScrollState()).padding(bottom = 28.dp),
                verticalArrangement = Arrangement.spacedBy(10.dp)
            ) {
                Text("导出 ${activeSession.name}", style = MaterialTheme.typography.titleMedium)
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
                            Text(fmt.label, modifier = Modifier.weight(1f), color = cs.onSurface, fontSize = 13.sp)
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
