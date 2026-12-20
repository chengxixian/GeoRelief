package com.georelief.survey.ui.components

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.SurfaceTexture
import android.opengl.EGL14
import android.opengl.EGLConfig
import android.opengl.EGLContext
import android.opengl.EGLDisplay
import android.opengl.EGLSurface
import android.opengl.GLES20
import android.opengl.Matrix
import android.os.SystemClock
import android.view.MotionEvent
import android.view.ScaleGestureDetector
import android.view.TextureView
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.viewinterop.AndroidView
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.LocalLifecycleOwner
import com.georelief.survey.domain.model.SurveyPhoto
import com.georelief.survey.domain.model.SurveyPoint
import com.georelief.survey.domain.terrain.TerrainEngine
import com.georelief.survey.domain.terrain.TerrainModel
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.ShortBuffer
import java.util.ArrayDeque
import java.util.concurrent.locks.ReentrantLock
import kotlin.concurrent.withLock
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin

/**
 * TextureView-backed OpenGL ES 2.0 3D Terrain Mesh Renderer.
 * - Uses TextureView + dedicated EGL14 render thread so Compose graphicsLayer transitions
 *   (alpha/scale/slide/rounded clips) run at locked 120 FPS with zero SurfaceView punch-hole jank.
 * - Keeps EGL context, compiled shaders, and vertex/index buffers alive across tab switches;
 *   automatically sleeps with 0% CPU/GPU whenever hidden or idle.
 * - Vertical exaggeration is applied directly on the GPU via shader uniform (`uExag`).
 */
@Composable
fun Terrain3DGLView(
    terrain: TerrainModel?,
    points: List<SurveyPoint>,
    photos: List<SurveyPhoto> = emptyList(),
    verticalExaggeration: Float,
    showWireframe: Boolean,
    showTrack3D: Boolean,
    autoRotate: Boolean = false,
    isActive: Boolean = true,
    resetTrigger: Int,
    modifier: Modifier = Modifier
) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val glView = remember { TerrainGLTextureView(context) }

    DisposableEffect(lifecycleOwner, glView) {
        val observer = LifecycleEventObserver { _, event ->
            when (event) {
                Lifecycle.Event.ON_RESUME -> glView.setHostResumed(true)
                Lifecycle.Event.ON_PAUSE -> glView.setHostResumed(false)
                else -> Unit
            }
        }
        lifecycleOwner.lifecycle.addObserver(observer)
        onDispose {
            lifecycleOwner.lifecycle.removeObserver(observer)
            glView.setHostResumed(false)
            glView.release()
        }
    }

    AndroidView(
        factory = { glView },
        update = { view ->
            view.setTabActive(isActive)
            view.updateScene(
                terrain = terrain,
                points = points,
                photos = photos,
                verticalExaggeration = verticalExaggeration,
                showWireframe = showWireframe,
                showTrack3D = showTrack3D,
                autoRotate = autoRotate,
                resetTrigger = resetTrigger
            )
        },
        modifier = modifier
    )
}

private class TerrainGLTextureView(context: Context) :
    TextureView(context),
    TextureView.SurfaceTextureListener {

    private val lock = ReentrantLock()
    private val signal = lock.newCondition()
    private val eventQueue = ArrayDeque<Runnable>()

    @Volatile private var hostResumed = true
    @Volatile private var tabActive = true
    @Volatile private var continuousRender = false
    private var dirty = true
    private var surfaceWidth = 0
    private var surfaceHeight = 0
    private var sizeChanged = false

    private var renderThread: GLRenderThread? = null
    private val renderer = TerrainRenderer { needContinuous ->
        lock.withLock {
            if (continuousRender != needContinuous) {
                continuousRender = needContinuous
                if (needContinuous) signal.signalAll()
            }
        }
    }

    private var prevX = 0f
    private var prevY = 0f
    private var prevTouchMs = 0L
    private var velYaw = 0f
    private var velPitch = 0f
    private var activePointerId = MotionEvent.INVALID_POINTER_ID
    private var lastResetTrigger = 0

    private val scaleDetector = ScaleGestureDetector(
        context,
        object : ScaleGestureDetector.SimpleOnScaleGestureListener() {
            override fun onScale(detector: ScaleGestureDetector): Boolean {
                renderer.zoomBy(1f / detector.scaleFactor)
                requestRender()
                return true
            }
        }
    )

    init {
        isOpaque = true
        surfaceTextureListener = this
    }

    fun setHostResumed(resumed: Boolean) {
        lock.withLock {
            if (hostResumed != resumed) {
                hostResumed = resumed
                if (resumed && tabActive) {
                    dirty = true
                    signal.signalAll()
                }
            }
        }
    }

    fun setTabActive(active: Boolean) {
        lock.withLock {
            if (tabActive != active) {
                tabActive = active
                if (active && hostResumed) {
                    dirty = true
                    signal.signalAll()
                }
            }
        }
    }

    fun release() {
        stopRenderThread()
    }

    fun requestRender() {
        lock.withLock {
            dirty = true
            signal.signalAll()
        }
    }

    fun queueEvent(r: Runnable) {
        lock.withLock {
            eventQueue.addLast(r)
            dirty = true
            signal.signalAll()
        }
    }

    fun updateScene(
        terrain: TerrainModel?,
        points: List<SurveyPoint>,
        photos: List<SurveyPhoto>,
        verticalExaggeration: Float,
        showWireframe: Boolean,
        showTrack3D: Boolean,
        autoRotate: Boolean,
        resetTrigger: Int
    ) {
        val triggerReset = resetTrigger != lastResetTrigger
        if (triggerReset) {
            lastResetTrigger = resetTrigger
        }
        queueEvent {
            if (triggerReset) {
                renderer.animateResetCamera()
            }
            renderer.setSceneData(
                terrain = terrain,
                points = points,
                photos = photos,
                exaggeration = verticalExaggeration,
                wireframe = showWireframe,
                track = showTrack3D,
                autoRotate = autoRotate
            )
        }
    }

    override fun onSurfaceTextureAvailable(surface: SurfaceTexture, width: Int, height: Int) {
        stopRenderThread()
        lock.withLock {
            surfaceWidth = width
            surfaceHeight = height
            sizeChanged = true
            dirty = true
        }
        renderThread = GLRenderThread(surface).also { it.start() }
    }

    override fun onSurfaceTextureSizeChanged(surface: SurfaceTexture, width: Int, height: Int) {
        lock.withLock {
            surfaceWidth = width
            surfaceHeight = height
            sizeChanged = true
            dirty = true
            signal.signalAll()
        }
    }

    override fun onSurfaceTextureDestroyed(surface: SurfaceTexture): Boolean {
        stopRenderThread()
        return true
    }

    override fun onSurfaceTextureUpdated(surface: SurfaceTexture) = Unit

    private fun stopRenderThread() {
        val t = renderThread ?: return
        renderThread = null
        t.requestExit()
        lock.withLock { signal.signalAll() }
        try {
            t.join(400L)
        } catch (_: InterruptedException) {
        }
    }

    @SuppressLint("ClickableViewAccessibility")
    override fun onTouchEvent(event: MotionEvent): Boolean {
        if (!tabActive) return false
        scaleDetector.onTouchEvent(event)
        val now = SystemClock.uptimeMillis()
        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                parent?.requestDisallowInterceptTouchEvent(true)
                prevX = event.x
                prevY = event.y
                prevTouchMs = now
                velYaw = 0f
                velPitch = 0f
                activePointerId = event.getPointerId(0)
                renderer.onUserTouchStart()
            }
            MotionEvent.ACTION_MOVE -> {
                if (!scaleDetector.isInProgress && event.pointerCount == 1) {
                    val idx = event.findPointerIndex(activePointerId)
                    if (idx >= 0) {
                        val x = event.getX(idx)
                        val y = event.getY(idx)
                        val dx = x - prevX
                        val dy = y - prevY
                        val dtSec = max(0.008f, (now - prevTouchMs) / 1000f)
                        prevX = x
                        prevY = y
                        prevTouchMs = now

                        val dYaw = -dx * 0.42f
                        val dPitch = dy * 0.42f
                        velYaw = velYaw * 0.45f + (dYaw / dtSec) * 0.55f
                        velPitch = velPitch * 0.45f + (dPitch / dtSec) * 0.55f

                        renderer.orbitBy(dYaw, dPitch)
                        requestRender()
                    }
                } else {
                    velYaw = 0f
                    velPitch = 0f
                }
            }
            MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                parent?.requestDisallowInterceptTouchEvent(false)
                activePointerId = MotionEvent.INVALID_POINTER_ID
                val flingYaw = velYaw.coerceIn(-240f, 240f)
                val flingPitch = velPitch.coerceIn(-160f, 160f)
                val hasInertia = renderer.onUserTouchEnd(flingYaw, flingPitch)
                lock.withLock {
                    if (hasInertia) continuousRender = true
                    dirty = true
                    signal.signalAll()
                }
            }
        }
        return true
    }

    private inner class GLRenderThread(
        private val surfaceTexture: SurfaceTexture
    ) : Thread("GeoRelief-GL3D") {

        @Volatile private var shouldExit = false

        private var eglDisplay: EGLDisplay = EGL14.EGL_NO_DISPLAY
        private var eglContext: EGLContext = EGL14.EGL_NO_CONTEXT
        private var eglSurface: EGLSurface = EGL14.EGL_NO_SURFACE

        fun requestExit() {
            shouldExit = true
        }

        override fun run() {
            if (!initEgl()) return
            try {
                renderer.onSurfaceCreated()
                while (!shouldExit) {
                    var runnables: ArrayList<Runnable>? = null
                    var resizedW = 0
                    var resizedH = 0
                    var needDraw = false

                    lock.withLock {
                        while (!shouldExit) {
                            if (eventQueue.isNotEmpty()) {
                                val drained = ArrayList<Runnable>(eventQueue.size)
                                while (eventQueue.isNotEmpty()) {
                                    drained.add(eventQueue.removeFirst())
                                }
                                runnables = drained
                                break
                            }
                            val canRender = hostResumed && tabActive && surfaceWidth > 0 && surfaceHeight > 0
                            if (canRender && (sizeChanged || dirty || continuousRender)) {
                                break
                            }
                            try {
                                signal.await()
                            } catch (_: InterruptedException) {
                                break
                            }
                        }
                        if (shouldExit) return@withLock

                        if (sizeChanged) {
                            resizedW = surfaceWidth
                            resizedH = surfaceHeight
                            sizeChanged = false
                        }
                        val canRender = hostResumed && tabActive && surfaceWidth > 0 && surfaceHeight > 0
                        if (canRender && (dirty || continuousRender || resizedW > 0)) {
                            dirty = false
                            needDraw = true
                        }
                    }

                    runnables?.forEach { it.run() }

                    if (resizedW > 0 && resizedH > 0) {
                        renderer.onSurfaceChanged(resizedW, resizedH)
                    }
                    if (needDraw && !shouldExit) {
                        renderer.onDrawFrame()
                        EGL14.eglSwapBuffers(eglDisplay, eglSurface)
                    }
                }
            } finally {
                releaseEgl()
            }
        }

        private fun initEgl(): Boolean {
            eglDisplay = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY)
            if (eglDisplay == EGL14.EGL_NO_DISPLAY) return false
            val version = IntArray(2)
            if (!EGL14.eglInitialize(eglDisplay, version, 0, version, 1)) return false

            val configAttribs = intArrayOf(
                EGL14.EGL_RENDERABLE_TYPE, EGL14.EGL_OPENGL_ES2_BIT,
                EGL14.EGL_RED_SIZE, 8,
                EGL14.EGL_GREEN_SIZE, 8,
                EGL14.EGL_BLUE_SIZE, 8,
                EGL14.EGL_ALPHA_SIZE, 8,
                EGL14.EGL_DEPTH_SIZE, 16,
                EGL14.EGL_NONE
            )
            val configs = arrayOfNulls<EGLConfig>(1)
            val numConfigs = IntArray(1)
            if (!EGL14.eglChooseConfig(eglDisplay, configAttribs, 0, configs, 0, 1, numConfigs, 0) ||
                numConfigs[0] <= 0 || configs[0] == null
            ) {
                return false
            }
            val config = configs[0]!!

            val ctxAttribs = intArrayOf(EGL14.EGL_CONTEXT_CLIENT_VERSION, 2, EGL14.EGL_NONE)
            eglContext = EGL14.eglCreateContext(eglDisplay, config, EGL14.EGL_NO_CONTEXT, ctxAttribs, 0)
            if (eglContext == EGL14.EGL_NO_CONTEXT) return false

            val surfAttribs = intArrayOf(EGL14.EGL_NONE)
            eglSurface = EGL14.eglCreateWindowSurface(eglDisplay, config, surfaceTexture, surfAttribs, 0)
            if (eglSurface == EGL14.EGL_NO_SURFACE) return false

            if (!EGL14.eglMakeCurrent(eglDisplay, eglSurface, eglSurface, eglContext)) return false
            EGL14.eglSwapInterval(eglDisplay, 1)
            return true
        }

        private fun releaseEgl() {
            if (eglDisplay != EGL14.EGL_NO_DISPLAY) {
                EGL14.eglMakeCurrent(eglDisplay, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_CONTEXT)
                if (eglSurface != EGL14.EGL_NO_SURFACE) {
                    EGL14.eglDestroySurface(eglDisplay, eglSurface)
                    eglSurface = EGL14.EGL_NO_SURFACE
                }
                if (eglContext != EGL14.EGL_NO_CONTEXT) {
                    EGL14.eglDestroyContext(eglDisplay, eglContext)
                    eglContext = EGL14.EGL_NO_CONTEXT
                }
                EGL14.eglTerminate(eglDisplay)
                eglDisplay = EGL14.EGL_NO_DISPLAY
            }
        }
    }

    private class TerrainRenderer(
        private val onContinuousRenderChange: (Boolean) -> Unit
    ) {
        companion object {
            private const val DEFAULT_YAW = -38f
            private const val DEFAULT_PITCH = 34f
            private const val DEFAULT_DIST = 2.45f
        }

        private var program = 0
        private var posHandle = 0
        private var normalHandle = 0
        private var colorHandle = 0
        private var mvpHandle = 0
        private var lightDirHandle = 0
        private var unlitFlagHandle = 0
        private var colorOverrideHandle = 0
        private var exagHandle = 0
        private var yOffsetHandle = 0

        @Volatile private var yawDeg = DEFAULT_YAW
        @Volatile private var pitchDeg = DEFAULT_PITCH
        @Volatile private var distance = DEFAULT_DIST
        @Volatile private var targetExag = 1.6f
        @Volatile private var currentExag = 1.6f

        @Volatile private var velYawDegPerSec = 0f
        @Volatile private var velPitchDegPerSec = 0f
        @Volatile private var isTouching = false
        @Volatile private var isResetting = false
        @Volatile private var autoRotate = false

        private var lastFrameNs = 0L
        private var continuousActive = false

        private val projMatrix = FloatArray(16)
        private val viewMatrix = FloatArray(16)
        private val mvpMatrix = FloatArray(16)

        private var meshVertexBuf: FloatBuffer? = null
        private var meshIndexBuf: ShortBuffer? = null
        private var meshIndexCount = 0

        private var wireIndexBuf: ShortBuffer? = null
        private var wireIndexCount = 0

        private var trackVertexBuf: FloatBuffer? = null
        private var trackVertexCount = 0

        private var axesVertexBuf: FloatBuffer? = null
        private var axesVertexCount = 0

        private var photoRaysVertexBuf: FloatBuffer? = null
        private var photoRaysVertexCount = 0

        private var showWireframe = true
        private var showTrack = true

        private var cachedTerrain: TerrainModel? = null
        private var cachedPointCount = -1
        private var cachedPhotos: List<SurveyPhoto> = emptyList()
        private var cachedPhotoExag = -1f

        private var cachedScaleXY = 1f
        private var cachedBaseZScale = 1f
        private var cachedCenterE = 0.0
        private var cachedCenterN = 0.0
        private var cachedBaseZ = 0.0

        fun onUserTouchStart() {
            isTouching = true
            isResetting = false
            velYawDegPerSec = 0f
            velPitchDegPerSec = 0f
        }

        fun onUserTouchEnd(flingYaw: Float, flingPitch: Float): Boolean {
            isTouching = false
            val shouldCoast = abs(flingYaw) > 12f || abs(flingPitch) > 12f
            velYawDegPerSec = if (shouldCoast) flingYaw else 0f
            velPitchDegPerSec = if (shouldCoast) flingPitch else 0f
            lastFrameNs = System.nanoTime()
            return shouldCoast || autoRotate
        }

        fun animateResetCamera() {
            isResetting = true
            velYawDegPerSec = 0f
            velPitchDegPerSec = 0f
            lastFrameNs = System.nanoTime()
            updateContinuousMode(true)
        }

        fun orbitBy(dYaw: Float, dPitch: Float) {
            isResetting = false
            yawDeg += dYaw
            pitchDeg = (pitchDeg + dPitch).coerceIn(8f, 86f)
        }

        fun zoomBy(factor: Float) {
            isResetting = false
            distance = (distance * factor).coerceIn(0.85f, 5.5f)
        }

        private fun updateContinuousMode(need: Boolean) {
            if (continuousActive != need) {
                continuousActive = need
                onContinuousRenderChange(need)
            }
        }

        fun setSceneData(
            terrain: TerrainModel?,
            points: List<SurveyPoint>,
            photos: List<SurveyPhoto>,
            exaggeration: Float,
            wireframe: Boolean,
            track: Boolean,
            autoRotate: Boolean
        ) {
            showWireframe = wireframe
            showTrack = track
            this.autoRotate = autoRotate
            val exagChanged = abs(targetExag - exaggeration) > 0.001f
            targetExag = exaggeration
            if (exagChanged) {
                lastFrameNs = System.nanoTime()
            }

            if (terrain == null) {
                meshIndexCount = 0
                wireIndexCount = 0
                trackVertexCount = 0
                photoRaysVertexCount = 0
                cachedTerrain = null
                cachedPhotos = emptyList()
                updateContinuousMode(false)
                return
            }

            val needFullRebuild = cachedTerrain !== terrain || cachedPointCount != points.size
            if (needFullRebuild) {
                cachedTerrain = terrain
                cachedPointCount = points.size
                currentExag = exaggeration
                rebuildBaseBuffers(terrain, points)
                cachedPhotos = photos
                cachedPhotoExag = currentExag
                rebuildPhotoRays(photos, currentExag)
            } else if (cachedPhotos !== photos || (photos.isNotEmpty() && abs(cachedPhotoExag - exaggeration) > 0.01f)) {
                cachedPhotos = photos
                cachedPhotoExag = exaggeration
                rebuildPhotoRays(photos, exaggeration)
            }

            if (autoRotate || exagChanged || isResetting) {
                lastFrameNs = System.nanoTime()
                updateContinuousMode(true)
            }
        }

        private fun rebuildBaseBuffers(terrain: TerrainModel, points: List<SurveyPoint>) {
            val rows = terrain.rows
            val cols = terrain.cols
            val worldW = max(1.0, terrain.widthM)
            val worldH = max(1.0, terrain.heightM)
            val maxSpan = max(worldW, worldH)
            val scaleXY = (1.8 / maxSpan).toFloat()
            val centerE = terrain.minEastM + worldW * 0.5
            val centerN = terrain.minNorthM + worldH * 0.5
            val zSpan = max(0.25, terrain.maxElevM - terrain.minElevM)
            val baseZ = terrain.minElevM
            val baseZScale = min((0.42 / zSpan).toFloat(), scaleXY * 3.5f)

            cachedScaleXY = scaleXY
            cachedBaseZScale = baseZScale
            cachedCenterE = centerE
            cachedCenterN = centerN
            cachedBaseZ = baseZ

            val vertexCount = rows * cols
            val verts = FloatArray(vertexCount * 9)

            fun worldX(c: Int): Float = ((terrain.minEastM + c * terrain.cellSizeM - centerE) * scaleXY).toFloat()
            fun worldZ(r: Int): Float = -((terrain.minNorthM + r * terrain.cellSizeM - centerN) * scaleXY).toFloat()
            fun worldYBase(r: Int, c: Int): Float = ((terrain.elevAt(r, c) - baseZ) * baseZScale).toFloat()

            for (r in 0 until rows) {
                for (c in 0 until cols) {
                    val idx = r * cols + c
                    val x = worldX(c)
                    val y = worldYBase(r, c)
                    val z = worldZ(r)

                    val rPrev = max(0, r - 1)
                    val rNext = min(rows - 1, r + 1)
                    val cPrev = max(0, c - 1)
                    val cNext = min(cols - 1, c + 1)

                    val dx = max(1e-4f, worldX(cNext) - worldX(cPrev))
                    val dzRaw = worldZ(rNext) - worldZ(rPrev)
                    val dz = if (abs(dzRaw) < 1e-4f) -1e-4f else dzRaw
                    val dyDx = (worldYBase(r, cNext) - worldYBase(r, cPrev)) / dx
                    val dyDz = (worldYBase(rNext, c) - worldYBase(rPrev, c)) / dz

                    val normElev = ((terrain.elevAt(r, c) - terrain.minElevM) / zSpan).toFloat()
                    val (cr, cg, cb) = TerrainEngine.hypsometricRgb(normElev)
                    val shade = if (terrain.isValid(r, c)) 1.0f else 0.35f

                    val o = idx * 9
                    verts[o] = x
                    verts[o + 1] = y
                    verts[o + 2] = z
                    verts[o + 3] = -dyDx
                    verts[o + 4] = 1.0f
                    verts[o + 5] = -dyDz
                    verts[o + 6] = cr * shade
                    verts[o + 7] = cg * shade
                    verts[o + 8] = cb * shade
                }
            }
            meshVertexBuf = floatBufferOf(verts)

            val triCount = (rows - 1) * (cols - 1) * 6
            val triArr = ShortArray(triCount)
            val wireCount = (rows - 1) * (cols - 1) * 4
            val wireArr = ShortArray(wireCount)
            var ti = 0
            var wi = 0
            for (r in 0 until rows - 1) {
                for (c in 0 until cols - 1) {
                    val i0 = (r * cols + c).toShort()
                    val i1 = (r * cols + c + 1).toShort()
                    val i2 = ((r + 1) * cols + c + 1).toShort()
                    val i3 = ((r + 1) * cols + c).toShort()

                    triArr[ti++] = i0; triArr[ti++] = i1; triArr[ti++] = i2
                    triArr[ti++] = i0; triArr[ti++] = i2; triArr[ti++] = i3

                    wireArr[wi++] = i0; wireArr[wi++] = i1
                    wireArr[wi++] = i0; wireArr[wi++] = i3
                }
            }
            meshIndexCount = triCount
            meshIndexBuf = shortBufferOf(triArr)
            wireIndexCount = wireCount
            wireIndexBuf = shortBufferOf(wireArr)

            if (points.size >= 2) {
                val minValidZ = terrain.minElevM - 12.0
                val maxValidZ = terrain.maxElevM + 12.0
                val minStep3D = if (points.size > 1200) max(0.4, maxSpan * 0.0016) else 0.0
                val segList = ArrayList<Float>(min(points.size, 2500) * 18)
                var lastPt: SurveyPoint? = null
                for (i in points.indices) {
                    val b = points[i]
                    if (b.fusedAltM !in minValidZ..maxValidZ) {
                        lastPt = null
                        continue
                    }
                    val a = lastPt
                    if (a == null) {
                        lastPt = b
                        continue
                    }
                    val jumpM = kotlin.math.hypot(b.eastM - a.eastM, b.northM - a.northM)
                    val dtMs = abs(b.timestampMs - a.timestampMs)
                    if (jumpM > 45.0 || dtMs > 60_000L) {
                        lastPt = b
                        continue
                    }
                    if (jumpM < minStep3D && !b.isControlPoint && i != points.lastIndex) {
                        continue
                    }

                    fun appendPt(p: SurveyPoint) {
                        val clampedZ = p.fusedAltM.coerceIn(terrain.minElevM - 2.0, terrain.maxElevM + 2.0)
                        segList.add(((p.eastM - centerE) * scaleXY).toFloat())
                        segList.add(((clampedZ - baseZ) * baseZScale).toFloat())
                        segList.add(-((p.northM - centerN) * scaleXY).toFloat())
                        segList.add(0f)
                        segList.add(1f)
                        segList.add(0f)
                        segList.add(if (p.isControlPoint) 1.0f else 0.1f)
                        segList.add(if (p.isControlPoint) 0.72f else 0.95f)
                        segList.add(if (p.isControlPoint) 0.15f else 0.85f)
                    }
                    appendPt(a)
                    appendPt(b)
                    lastPt = b
                }
                trackVertexCount = segList.size / 9
                trackVertexBuf = if (trackVertexCount >= 2) floatBufferOf(segList.toFloatArray()) else null
            } else {
                trackVertexCount = 0
                trackVertexBuf = null
            }

            val hx = (worldW * 0.5 * scaleXY).toFloat()
            val hz = (worldH * 0.5 * scaleXY).toFloat()
            val topYBase = max(0.18f, (zSpan * baseZScale).toFloat())
            val axesData = floatArrayOf(
                -hx, 0f, -hz, 0f, 1f, 0f, 0.28f, 0.38f, 0.48f,
                hx, 0f, -hz, 0f, 1f, 0f, 0.28f, 0.38f, 0.48f,
                hx, 0f, -hz, 0f, 1f, 0f, 0.28f, 0.38f, 0.48f,
                hx, 0f, hz, 0f, 1f, 0f, 0.28f, 0.38f, 0.48f,
                hx, 0f, hz, 0f, 1f, 0f, 0.28f, 0.38f, 0.48f,
                -hx, 0f, hz, 0f, 1f, 0f, 0.28f, 0.38f, 0.48f,
                -hx, 0f, hz, 0f, 1f, 0f, 0.28f, 0.38f, 0.48f,
                -hx, 0f, -hz, 0f, 1f, 0f, 0.28f, 0.38f, 0.48f,
                0f, 0.01f, hz, 0f, 1f, 0f, 1.0f, 0.7f, 0.15f,
                0f, 0.01f, -hz - 0.12f, 0f, 1f, 0f, 1.0f, 0.7f, 0.15f,
                -hx, 0f, -hz, 0f, 1f, 0f, 0.0f, 0.85f, 0.68f,
                -hx, topYBase, -hz, 0f, 1f, 0f, 0.0f, 0.85f, 0.68f
            )
            axesVertexCount = 12
            axesVertexBuf = floatBufferOf(axesData)
        }

        private fun rebuildPhotoRays(photos: List<SurveyPhoto>, exag: Float) {
            if (photos.isEmpty()) {
                photoRaysVertexCount = 0
                photoRaysVertexBuf = null
                return
            }
            val zScale = cachedBaseZScale * exag
            val photoFloats = FloatArray(photos.size * 4 * 9)
            val stemH = 0.085f
            val rayLen = 0.24f
            for (i in photos.indices) {
                val ph = photos[i]
                val px = ((ph.eastM - cachedCenterE) * cachedScaleXY).toFloat()
                val pz = -((ph.northM - cachedCenterN) * cachedScaleXY).toFloat()
                val pyGround = ((ph.fusedAltM - cachedBaseZ) * zScale).toFloat()
                val pyCam = pyGround + stemH

                val azRad = Math.toRadians(ph.azimuthDeg)
                val pitchRad = Math.toRadians(ph.pitchDeg)
                val dx = (cos(pitchRad) * sin(azRad)).toFloat() * rayLen
                val dz = -(cos(pitchRad) * cos(azRad)).toFloat() * rayLen
                val dy = sin(pitchRad).toFloat() * rayLen

                val baseIdx = i * 36
                fun putVert(offset: Int, x: Float, y: Float, z: Float, r: Float, g: Float, b: Float) {
                    photoFloats[offset] = x
                    photoFloats[offset + 1] = y
                    photoFloats[offset + 2] = z
                    photoFloats[offset + 3] = 0f
                    photoFloats[offset + 4] = 1f
                    photoFloats[offset + 5] = 0f
                    photoFloats[offset + 6] = r
                    photoFloats[offset + 7] = g
                    photoFloats[offset + 8] = b
                }
                putVert(baseIdx, px, pyGround, pz, 1.0f, 0.85f, 0.2f)
                putVert(baseIdx + 9, px, pyCam, pz, 1.0f, 0.85f, 0.2f)
                putVert(baseIdx + 18, px, pyCam, pz, 0.25f, 0.92f, 1.0f)
                putVert(baseIdx + 27, px + dx, pyCam + dy, pz + dz, 0.25f, 0.92f, 1.0f)
            }
            photoRaysVertexCount = photos.size * 4
            photoRaysVertexBuf = floatBufferOf(photoFloats)
        }

        fun onSurfaceCreated() {
            GLES20.glClearColor(0.035f, 0.055f, 0.078f, 1.0f)
            GLES20.glEnable(GLES20.GL_DEPTH_TEST)

            val vs = """
                uniform mat4 uMVP;
                uniform vec3 uLightDir;
                uniform float uUnlit;
                uniform vec4 uColorOverride;
                uniform float uExag;
                uniform float uYOffset;
                attribute vec3 aPos;
                attribute vec3 aNormal;
                attribute vec3 aColor;
                varying vec3 vColor;
                void main() {
                    vec3 scaledPos = vec3(aPos.x, aPos.y * uExag + uYOffset, aPos.z);
                    gl_Position = uMVP * vec4(scaledPos, 1.0);
                    if (uColorOverride.a > 0.5) {
                        vColor = uColorOverride.rgb;
                    } else if (uUnlit > 0.5) {
                        vColor = aColor;
                    } else {
                        vec3 n = normalize(vec3(aNormal.x * uExag, aNormal.y, aNormal.z * uExag));
                        float diff = max(dot(n, normalize(uLightDir)), 0.0);
                        float rim = 0.14 * max(0.0, 1.0 - n.y);
                        float ambient = 0.36;
                        vColor = aColor * (ambient + 0.74 * diff + rim);
                    }
                }
            """.trimIndent()

            val fs = """
                precision mediump float;
                varying vec3 vColor;
                void main() {
                    gl_FragColor = vec4(vColor, 1.0);
                }
            """.trimIndent()

            program = linkProgram(vs, fs)
            posHandle = GLES20.glGetAttribLocation(program, "aPos")
            normalHandle = GLES20.glGetAttribLocation(program, "aNormal")
            colorHandle = GLES20.glGetAttribLocation(program, "aColor")
            mvpHandle = GLES20.glGetUniformLocation(program, "uMVP")
            lightDirHandle = GLES20.glGetUniformLocation(program, "uLightDir")
            unlitFlagHandle = GLES20.glGetUniformLocation(program, "uUnlit")
            colorOverrideHandle = GLES20.glGetUniformLocation(program, "uColorOverride")
            exagHandle = GLES20.glGetUniformLocation(program, "uExag")
            yOffsetHandle = GLES20.glGetUniformLocation(program, "uYOffset")
            lastFrameNs = System.nanoTime()
        }

        fun onSurfaceChanged(width: Int, height: Int) {
            GLES20.glViewport(0, 0, width, height)
            val aspect = width.toFloat() / max(1, height).toFloat()
            Matrix.perspectiveM(projMatrix, 0, 44f, aspect, 0.1f, 25f)
        }

        private fun stepAnimations() {
            val nowNs = System.nanoTime()
            val dtSec = if (lastFrameNs == 0L) 0.016f else ((nowNs - lastFrameNs) / 1e9f).coerceIn(0.001f, 0.05f)
            lastFrameNs = nowNs

            var keepRunning = false

            val exagDiff = targetExag - currentExag
            if (abs(exagDiff) > 0.004f) {
                val factor = 1f - exp(-14f * dtSec)
                currentExag += exagDiff * factor
                if (cachedPhotos.isNotEmpty()) {
                    rebuildPhotoRays(cachedPhotos, currentExag)
                }
                keepRunning = true
            } else {
                currentExag = targetExag
            }

            if (isResetting && !isTouching) {
                val factor = 1f - exp(-10f * dtSec)
                var dyaw = (DEFAULT_YAW - yawDeg) % 360f
                if (dyaw > 180f) dyaw -= 360f
                if (dyaw < -180f) dyaw += 360f
                val dpitch = DEFAULT_PITCH - pitchDeg
                val ddist = DEFAULT_DIST - distance

                yawDeg += dyaw * factor
                pitchDeg += dpitch * factor
                distance += ddist * factor

                if (abs(dyaw) < 0.15f && abs(dpitch) < 0.15f && abs(ddist) < 0.008f) {
                    yawDeg = DEFAULT_YAW
                    pitchDeg = DEFAULT_PITCH
                    distance = DEFAULT_DIST
                    isResetting = false
                } else {
                    keepRunning = true
                }
            } else if (!isTouching) {
                if (abs(velYawDegPerSec) > 1.5f || abs(velPitchDegPerSec) > 1.5f) {
                    yawDeg += velYawDegPerSec * dtSec
                    pitchDeg = (pitchDeg + velPitchDegPerSec * dtSec).coerceIn(8f, 86f)
                    val damp = exp(-5.2f * dtSec)
                    velYawDegPerSec *= damp
                    velPitchDegPerSec *= damp
                    keepRunning = true
                } else {
                    velYawDegPerSec = 0f
                    velPitchDegPerSec = 0f
                }

                if (autoRotate && meshIndexCount > 0) {
                    yawDeg = (yawDeg + 15f * dtSec) % 360f
                    keepRunning = true
                }
            }

            updateContinuousMode(keepRunning)
        }

        fun onDrawFrame() {
            stepAnimations()
            GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT or GLES20.GL_DEPTH_BUFFER_BIT)
            if (program == 0) return

            val yawRad = Math.toRadians(yawDeg.toDouble())
            val pitchRad = Math.toRadians(pitchDeg.toDouble())
            val eyeX = (distance * cos(pitchRad) * sin(yawRad)).toFloat()
            val eyeY = (distance * sin(pitchRad)).toFloat() + 0.12f
            val eyeZ = (distance * cos(pitchRad) * cos(yawRad)).toFloat()

            Matrix.setLookAtM(
                viewMatrix, 0,
                eyeX, eyeY, eyeZ,
                0f, 0.12f, 0f,
                0f, 1f, 0f
            )
            Matrix.multiplyMM(mvpMatrix, 0, projMatrix, 0, viewMatrix, 0)

            GLES20.glUseProgram(program)
            GLES20.glUniformMatrix4fv(mvpHandle, 1, false, mvpMatrix, 0)
            GLES20.glUniform3f(lightDirHandle, 0.45f, 0.80f, 0.38f)

            axesVertexBuf?.let { buf ->
                GLES20.glUniform4f(colorOverrideHandle, 0f, 0f, 0f, 0f)
                GLES20.glUniform1f(unlitFlagHandle, 1f)
                GLES20.glUniform1f(exagHandle, currentExag)
                GLES20.glUniform1f(yOffsetHandle, 0f)
                bindVertexAttributes(buf)
                GLES20.glLineWidth(2.0f)
                GLES20.glDrawArrays(GLES20.GL_LINES, 0, axesVertexCount)
            }

            val vBuf = meshVertexBuf
            val iBuf = meshIndexBuf
            if (vBuf != null && iBuf != null && meshIndexCount > 0) {
                GLES20.glUniform4f(colorOverrideHandle, 0f, 0f, 0f, 0f)
                GLES20.glUniform1f(unlitFlagHandle, 0f)
                GLES20.glUniform1f(exagHandle, currentExag)
                GLES20.glUniform1f(yOffsetHandle, 0f)
                bindVertexAttributes(vBuf)
                GLES20.glEnable(GLES20.GL_POLYGON_OFFSET_FILL)
                GLES20.glPolygonOffset(1.0f, 1.0f)
                GLES20.glDrawElements(GLES20.GL_TRIANGLES, meshIndexCount, GLES20.GL_UNSIGNED_SHORT, iBuf)
                GLES20.glDisable(GLES20.GL_POLYGON_OFFSET_FILL)

                val wBuf = wireIndexBuf
                if (showWireframe && wBuf != null && wireIndexCount > 0) {
                    GLES20.glUniform1f(unlitFlagHandle, 1f)
                    GLES20.glUniform4f(colorOverrideHandle, 0.06f, 0.11f, 0.15f, 1.0f)
                    GLES20.glLineWidth(1.0f)
                    GLES20.glDrawElements(GLES20.GL_LINES, wireIndexCount, GLES20.GL_UNSIGNED_SHORT, wBuf)
                }
            }

            val tBuf = trackVertexBuf
            if (showTrack && tBuf != null && trackVertexCount >= 2) {
                GLES20.glUniform4f(colorOverrideHandle, 0f, 0f, 0f, 0f)
                GLES20.glUniform1f(unlitFlagHandle, 1f)
                GLES20.glUniform1f(exagHandle, currentExag)
                GLES20.glUniform1f(yOffsetHandle, 0.016f)
                bindVertexAttributes(tBuf)
                GLES20.glLineWidth(4.5f)
                GLES20.glDrawArrays(GLES20.GL_LINES, 0, trackVertexCount)
            }

            val pBuf = photoRaysVertexBuf
            if (pBuf != null && photoRaysVertexCount >= 2) {
                GLES20.glUniform4f(colorOverrideHandle, 0f, 0f, 0f, 0f)
                GLES20.glUniform1f(unlitFlagHandle, 1f)
                GLES20.glUniform1f(exagHandle, 1.0f)
                GLES20.glUniform1f(yOffsetHandle, 0f)
                bindVertexAttributes(pBuf)
                GLES20.glLineWidth(4.0f)
                GLES20.glDrawArrays(GLES20.GL_LINES, 0, photoRaysVertexCount)
            }

            GLES20.glDisableVertexAttribArray(posHandle)
            GLES20.glDisableVertexAttribArray(normalHandle)
            GLES20.glDisableVertexAttribArray(colorHandle)
        }

        private fun bindVertexAttributes(buf: FloatBuffer) {
            val strideBytes = 9 * 4
            buf.position(0)
            GLES20.glEnableVertexAttribArray(posHandle)
            GLES20.glVertexAttribPointer(posHandle, 3, GLES20.GL_FLOAT, false, strideBytes, buf)

            buf.position(3)
            GLES20.glEnableVertexAttribArray(normalHandle)
            GLES20.glVertexAttribPointer(normalHandle, 3, GLES20.GL_FLOAT, false, strideBytes, buf)

            buf.position(6)
            GLES20.glEnableVertexAttribArray(colorHandle)
            GLES20.glVertexAttribPointer(colorHandle, 3, GLES20.GL_FLOAT, false, strideBytes, buf)
        }

        private fun linkProgram(vsSource: String, fsSource: String): Int {
            val vs = compileShader(GLES20.GL_VERTEX_SHADER, vsSource)
            val fs = compileShader(GLES20.GL_FRAGMENT_SHADER, fsSource)
            val prog = GLES20.glCreateProgram()
            GLES20.glAttachShader(prog, vs)
            GLES20.glAttachShader(prog, fs)
            GLES20.glLinkProgram(prog)
            return prog
        }

        private fun compileShader(type: Int, src: String): Int {
            val shader = GLES20.glCreateShader(type)
            GLES20.glShaderSource(shader, src)
            GLES20.glCompileShader(shader)
            return shader
        }

        private fun floatBufferOf(data: FloatArray): FloatBuffer =
            ByteBuffer.allocateDirect(data.size * 4)
                .order(ByteOrder.nativeOrder())
                .asFloatBuffer()
                .apply {
                    put(data)
                    position(0)
                }

        private fun shortBufferOf(data: ShortArray): ShortBuffer =
            ByteBuffer.allocateDirect(data.size * 2)
                .order(ByteOrder.nativeOrder())
                .asShortBuffer()
                .apply {
                    put(data)
                    position(0)
                }
    }
}
