package com.georelief.survey.ui.components

import android.annotation.SuppressLint
import android.content.Context
import android.opengl.GLES20
import android.opengl.GLSurfaceView
import android.opengl.Matrix
import android.view.MotionEvent
import android.view.ScaleGestureDetector
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.viewinterop.AndroidView
import com.georelief.survey.domain.model.SurveyPhoto
import com.georelief.survey.domain.model.SurveyPoint
import com.georelief.survey.domain.terrain.TerrainEngine
import com.georelief.survey.domain.terrain.TerrainModel
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.ShortBuffer
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Hardware-accelerated OpenGL ES 2.0 3D Terrain Mesh Renderer
 * with directional hillshade lighting, hypsometric elevation coloring,
 * optional wireframe grid overlay, 3D survey track ribbon, and touch orbit/pinch-zoom.
 */
@Composable
fun Terrain3DGLView(
    terrain: TerrainModel?,
    points: List<SurveyPoint>,
    photos: List<SurveyPhoto> = emptyList(),
    verticalExaggeration: Float,
    showWireframe: Boolean,
    showTrack3D: Boolean,
    resetTrigger: Int,
    modifier: Modifier = Modifier
) {
    val context = LocalContext.current
    val glView = remember {
        TerrainGLSurfaceView(context)
    }

    DisposableEffect(glView) {
        onDispose {
            glView.onPause()
        }
    }

    AndroidView(
        factory = { glView },
        update = { view ->
            view.updateScene(
                terrain = terrain,
                points = points,
                photos = photos,
                verticalExaggeration = verticalExaggeration,
                showWireframe = showWireframe,
                showTrack3D = showTrack3D,
                resetTrigger = resetTrigger
            )
        },
        modifier = modifier
    )
}

private class TerrainGLSurfaceView(context: Context) : GLSurfaceView(context) {

    private val renderer = TerrainRenderer()
    private var prevX = 0f
    private var prevY = 0f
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
        setEGLContextClientVersion(2)
        setRenderer(renderer)
        renderMode = RENDERMODE_WHEN_DIRTY
    }

    fun updateScene(
        terrain: TerrainModel?,
        points: List<SurveyPoint>,
        photos: List<SurveyPhoto>,
        verticalExaggeration: Float,
        showWireframe: Boolean,
        showTrack3D: Boolean,
        resetTrigger: Int
    ) {
        if (resetTrigger != lastResetTrigger) {
            lastResetTrigger = resetTrigger
            renderer.resetCamera()
        }
        queueEvent {
            renderer.setSceneData(terrain, points, photos, verticalExaggeration, showWireframe, showTrack3D)
        }
        requestRender()
    }

    @SuppressLint("ClickableViewAccessibility")
    override fun onTouchEvent(event: MotionEvent): Boolean {
        scaleDetector.onTouchEvent(event)
        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                prevX = event.x
                prevY = event.y
                activePointerId = event.getPointerId(0)
            }
            MotionEvent.ACTION_MOVE -> {
                if (!scaleDetector.isInProgress && event.pointerCount == 1) {
                    val idx = event.findPointerIndex(activePointerId)
                    if (idx >= 0) {
                        val x = event.getX(idx)
                        val y = event.getY(idx)
                        val dx = x - prevX
                        val dy = y - prevY
                        prevX = x
                        prevY = y
                        renderer.orbitBy(-dx * 0.45f, dy * 0.45f)
                        requestRender()
                    }
                }
            }
            MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                activePointerId = MotionEvent.INVALID_POINTER_ID
            }
        }
        return true
    }

    private class TerrainRenderer : Renderer {

        private var program = 0
        private var posHandle = 0
        private var normalHandle = 0
        private var colorHandle = 0
        private var mvpHandle = 0
        private var lightDirHandle = 0
        private var unlitFlagHandle = 0
        private var colorOverrideHandle = 0

        @Volatile
        private var yawDeg = -38f

        @Volatile
        private var pitchDeg = 34f

        @Volatile
        private var distance = 2.45f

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
        private var cachedPhotoCount = -1
        private var cachedExag = -1f

        fun resetCamera() {
            yawDeg = -38f
            pitchDeg = 34f
            distance = 2.45f
        }

        fun orbitBy(dYaw: Float, dPitch: Float) {
            yawDeg += dYaw
            pitchDeg = (pitchDeg + dPitch).coerceIn(8f, 86f)
        }

        fun zoomBy(factor: Float) {
            distance = (distance * factor).coerceIn(0.85f, 5.5f)
        }

        fun setSceneData(
            terrain: TerrainModel?,
            points: List<SurveyPoint>,
            photos: List<SurveyPhoto>,
            exaggeration: Float,
            wireframe: Boolean,
            track: Boolean
        ) {
            showWireframe = wireframe
            showTrack = track
            if (terrain == null) {
                meshIndexCount = 0
                wireIndexCount = 0
                trackVertexCount = 0
                photoRaysVertexCount = 0
                cachedTerrain = null
                return
            }
            if (cachedTerrain === terrain && cachedPointCount == points.size &&
                cachedPhotoCount == photos.size && cachedExag == exaggeration
            ) {
                return
            }
            cachedTerrain = terrain
            cachedPointCount = points.size
            cachedPhotoCount = photos.size
            cachedExag = exaggeration
            rebuildBuffers(terrain, points, photos, exaggeration)
        }

        private fun rebuildBuffers(
            terrain: TerrainModel,
            points: List<SurveyPoint>,
            photos: List<SurveyPhoto>,
            exaggeration: Float
        ) {
            val rows = terrain.rows
            val cols = terrain.cols
            val worldW = max(1.0, terrain.widthM)
            val worldH = max(1.0, terrain.heightM)
            val maxSpan = max(worldW, worldH)
            // Normalize terrain into roughly [-0.95..0.95] cube horizontally
            val scaleXY = (1.8 / maxSpan).toFloat()
            val centerE = terrain.minEastM + worldW * 0.5
            val centerN = terrain.minNorthM + worldH * 0.5
            val zSpan = max(0.25, terrain.maxElevM - terrain.minElevM)
            val baseZ = terrain.minElevM
            val zScale = ((0.42 / zSpan) * exaggeration).toFloat().coerceAtMost(scaleXY * exaggeration * 3.5f)

            // Stride = 9 floats: pos(3) + normal(3) + color(3)
            val vertexCount = rows * cols
            val verts = FloatArray(vertexCount * 9)

            fun worldX(c: Int): Float = ((terrain.minEastM + c * terrain.cellSizeM - centerE) * scaleXY).toFloat()
            fun worldZ(r: Int): Float = -((terrain.minNorthM + r * terrain.cellSizeM - centerN) * scaleXY).toFloat()
            fun worldY(r: Int, c: Int): Float = ((terrain.elevAt(r, c) - baseZ) * zScale).toFloat()

            for (r in 0 until rows) {
                for (c in 0 until cols) {
                    val idx = r * cols + c
                    val x = worldX(c)
                    val y = worldY(r, c)
                    val z = worldZ(r)

                    // Smooth central-difference vertex normal
                    val rPrev = max(0, r - 1)
                    val rNext = min(rows - 1, r + 1)
                    val cPrev = max(0, c - 1)
                    val cNext = min(cols - 1, c + 1)

                    val dx = max(1e-4f, worldX(cNext) - worldX(cPrev))
                    val dz = max(1e-4f, worldZ(rPrev) - worldZ(rNext))
                    val dyDx = (worldY(r, cNext) - worldY(r, cPrev)) / dx
                    val dyDz = (worldY(rNext, c) - worldY(rPrev, c)) / (worldZ(rNext) - worldZ(rPrev)).let {
                        if (kotlin.math.abs(it) < 1e-4f) -1e-4f else it
                    }
                    var nx = -dyDx
                    var ny = 1.0f
                    var nz = -dyDz
                    val len = sqrt(nx * nx + ny * ny + nz * nz).coerceAtLeast(1e-5f)
                    nx /= len
                    ny /= len
                    nz /= len

                    val normElev = ((terrain.elevAt(r, c) - terrain.minElevM) / zSpan).toFloat()
                    val (cr, cg, cb) = TerrainEngine.hypsometricRgb(normElev)
                    val shade = if (terrain.isValid(r, c)) 1.0f else 0.35f

                    val o = idx * 9
                    verts[o] = x
                    verts[o + 1] = y
                    verts[o + 2] = z
                    verts[o + 3] = nx
                    verts[o + 4] = ny
                    verts[o + 5] = nz
                    verts[o + 6] = cr * shade
                    verts[o + 7] = cg * shade
                    verts[o + 8] = cb * shade
                }
            }
            meshVertexBuf = floatBufferOf(verts)

            // Triangle indices
            val triList = ArrayList<Short>((rows - 1) * (cols - 1) * 6)
            val wireList = ArrayList<Short>(rows * cols * 4)
            for (r in 0 until rows - 1) {
                for (c in 0 until cols - 1) {
                    val i0 = (r * cols + c).toShort()
                    val i1 = (r * cols + c + 1).toShort()
                    val i2 = ((r + 1) * cols + c + 1).toShort()
                    val i3 = ((r + 1) * cols + c).toShort()

                    triList.add(i0); triList.add(i1); triList.add(i2)
                    triList.add(i0); triList.add(i2); triList.add(i3)

                    wireList.add(i0); wireList.add(i1)
                    wireList.add(i0); wireList.add(i3)
                }
            }
            meshIndexCount = triList.size
            meshIndexBuf = shortBufferOf(triList.toShortArray())

            wireIndexCount = wireList.size
            wireIndexBuf = shortBufferOf(wireList.toShortArray())

            // 3D Track segments slightly above surface (using GL_LINES to skip long jumps & altitude spikes)
            if (points.size >= 2) {
                val minValidZ = terrain.minElevM - 12.0
                val maxValidZ = terrain.maxElevM + 12.0
                val segList = ArrayList<Float>(points.size * 18)
                for (i in 1 until points.size) {
                    val a = points[i - 1]
                    val b = points[i]
                    val jumpM = kotlin.math.hypot(b.eastM - a.eastM, b.northM - a.northM)
                    val dtMs = kotlin.math.abs(b.timestampMs - a.timestampMs)
                    if (jumpM > 45.0 || dtMs > 60_000L) continue
                    if (a.fusedAltM !in minValidZ..maxValidZ || b.fusedAltM !in minValidZ..maxValidZ) continue

                    fun appendPt(p: SurveyPoint) {
                        val clampedZ = p.fusedAltM.coerceIn(terrain.minElevM - 2.0, terrain.maxElevM + 2.0)
                        segList.add(((p.eastM - centerE) * scaleXY).toFloat())
                        segList.add(((clampedZ - baseZ) * zScale).toFloat() + 0.015f)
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
                }
                trackVertexCount = segList.size / 9
                trackVertexBuf = if (trackVertexCount >= 2) floatBufferOf(segList.toFloatArray()) else null
            } else {
                trackVertexCount = 0
                trackVertexBuf = null
            }

            // Reference base frame axes
            val hx = (worldW * 0.5 * scaleXY).toFloat()
            val hz = (worldH * 0.5 * scaleXY).toFloat()
            val topY = (zSpan * zScale).toFloat()
            val axesData = floatArrayOf(
                // Base rectangle
                -hx, 0f, -hz, 0f, 1f, 0f, 0.28f, 0.38f, 0.48f,
                hx, 0f, -hz, 0f, 1f, 0f, 0.28f, 0.38f, 0.48f,
                hx, 0f, -hz, 0f, 1f, 0f, 0.28f, 0.38f, 0.48f,
                hx, 0f, hz, 0f, 1f, 0f, 0.28f, 0.38f, 0.48f,
                hx, 0f, hz, 0f, 1f, 0f, 0.28f, 0.38f, 0.48f,
                -hx, 0f, hz, 0f, 1f, 0f, 0.28f, 0.38f, 0.48f,
                -hx, 0f, hz, 0f, 1f, 0f, 0.28f, 0.38f, 0.48f,
                -hx, 0f, -hz, 0f, 1f, 0f, 0.28f, 0.38f, 0.48f,
                // North arrow stem (reddish/amber) at edge
                0f, 0.01f, hz, 0f, 1f, 0f, 1.0f, 0.7f, 0.15f,
                0f, 0.01f, -hz - 0.12f, 0f, 1f, 0f, 1.0f, 0.7f, 0.15f,
                // Vertical Z scale pillar
                -hx, 0f, -hz, 0f, 1f, 0f, 0.0f, 0.85f, 0.68f,
                -hx, max(0.25f, topY), -hz, 0f, 1f, 0f, 0.0f, 0.85f, 0.68f
            )
            axesVertexCount = 12
            axesVertexBuf = floatBufferOf(axesData)

            // 3D Photo Sight Rays (azimuth + pitch vector from camera position on terrain)
            if (photos.isNotEmpty()) {
                // 2 segments per photo (vertical stem + 3D viewing ray) = 4 vertices * 9 floats
                val photoFloats = FloatArray(photos.size * 4 * 9)
                val stemH = 0.085f
                val rayLen = 0.24f
                for (i in photos.indices) {
                    val ph = photos[i]
                    val px = ((ph.eastM - centerE) * scaleXY).toFloat()
                    val pz = -((ph.northM - centerN) * scaleXY).toFloat()
                    val pyGround = ((ph.fusedAltM - baseZ) * zScale).toFloat()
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
                    // Stem (gold/amber)
                    putVert(baseIdx, px, pyGround, pz, 1.0f, 0.85f, 0.2f)
                    putVert(baseIdx + 9, px, pyCam, pz, 1.0f, 0.85f, 0.2f)
                    // 3D Optical Sight Ray (bright cyan)
                    putVert(baseIdx + 18, px, pyCam, pz, 0.25f, 0.92f, 1.0f)
                    putVert(baseIdx + 27, px + dx, pyCam + dy, pz + dz, 0.25f, 0.92f, 1.0f)
                }
                photoRaysVertexCount = photos.size * 4
                photoRaysVertexBuf = floatBufferOf(photoFloats)
            } else {
                photoRaysVertexCount = 0
                photoRaysVertexBuf = null
            }
        }

        override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
            GLES20.glClearColor(0.035f, 0.055f, 0.078f, 1.0f)
            GLES20.glEnable(GLES20.GL_DEPTH_TEST)

            val vs = """
                uniform mat4 uMVP;
                uniform vec3 uLightDir;
                uniform float uUnlit;
                uniform vec4 uColorOverride;
                attribute vec3 aPos;
                attribute vec3 aNormal;
                attribute vec3 aColor;
                varying vec3 vColor;
                void main() {
                    gl_Position = uMVP * vec4(aPos, 1.0);
                    if (uColorOverride.a > 0.5) {
                        vColor = uColorOverride.rgb;
                    } else if (uUnlit > 0.5) {
                        vColor = aColor;
                    } else {
                        vec3 n = normalize(aNormal);
                        float diff = max(dot(n, normalize(uLightDir)), 0.0);
                        float ambient = 0.38;
                        vColor = aColor * (ambient + 0.72 * diff);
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
        }

        override fun onSurfaceChanged(gl: GL10?, width: Int, height: Int) {
            GLES20.glViewport(0, 0, width, height)
            val aspect = width.toFloat() / max(1, height).toFloat()
            Matrix.perspectiveM(projMatrix, 0, 44f, aspect, 0.1f, 25f)
        }

        override fun onDrawFrame(gl: GL10?) {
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

            // 1. Axes & Reference Frame
            axesVertexBuf?.let { buf ->
                GLES20.glUniform4f(colorOverrideHandle, 0f, 0f, 0f, 0f)
                GLES20.glUniform1f(unlitFlagHandle, 1f)
                bindVertexAttributes(buf)
                GLES20.glLineWidth(2.0f)
                GLES20.glDrawArrays(GLES20.GL_LINES, 0, axesVertexCount)
            }

            // 2. Lit Terrain Triangles
            val vBuf = meshVertexBuf
            val iBuf = meshIndexBuf
            if (vBuf != null && iBuf != null && meshIndexCount > 0) {
                GLES20.glUniform4f(colorOverrideHandle, 0f, 0f, 0f, 0f)
                GLES20.glUniform1f(unlitFlagHandle, 0f)
                bindVertexAttributes(vBuf)
                GLES20.glEnable(GLES20.GL_POLYGON_OFFSET_FILL)
                GLES20.glPolygonOffset(1.0f, 1.0f)
                GLES20.glDrawElements(GLES20.GL_TRIANGLES, meshIndexCount, GLES20.GL_UNSIGNED_SHORT, iBuf)
                GLES20.glDisable(GLES20.GL_POLYGON_OFFSET_FILL)

                // 3. Optional Wireframe Grid
                val wBuf = wireIndexBuf
                if (showWireframe && wBuf != null && wireIndexCount > 0) {
                    GLES20.glUniform1f(unlitFlagHandle, 1f)
                    GLES20.glUniform4f(colorOverrideHandle, 0.06f, 0.11f, 0.15f, 1.0f)
                    GLES20.glLineWidth(1.0f)
                    GLES20.glDrawElements(GLES20.GL_LINES, wireIndexCount, GLES20.GL_UNSIGNED_SHORT, wBuf)
                }
            }

            // 4. Optional 3D Survey Path
            val tBuf = trackVertexBuf
            if (showTrack && tBuf != null && trackVertexCount >= 2) {
                GLES20.glUniform4f(colorOverrideHandle, 0f, 0f, 0f, 0f)
                GLES20.glUniform1f(unlitFlagHandle, 1f)
                bindVertexAttributes(tBuf)
                GLES20.glLineWidth(4.5f)
                GLES20.glDrawArrays(GLES20.GL_LINES, 0, trackVertexCount)
            }

            // 5. 3D Photo Sight Rays
            val pBuf = photoRaysVertexBuf
            if (pBuf != null && photoRaysVertexCount >= 2) {
                GLES20.glUniform4f(colorOverrideHandle, 0f, 0f, 0f, 0f)
                GLES20.glUniform1f(unlitFlagHandle, 1f)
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
