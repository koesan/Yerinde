package com.example.spaceprogramhello.ui

import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.remember
import androidx.compose.runtime.withFrameNanos
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.findRootCoordinates
import androidx.compose.ui.layout.onGloballyPositioned
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.onClick
import androidx.compose.ui.semantics.role
import androidx.compose.ui.semantics.semantics
import com.pico.spatial.core.ecs.TransformComponent
import com.pico.spatial.core.math.Quat
import com.pico.spatial.core.math.Vector3
import com.pico.spatial.ui.design.PicoTheme
import com.pico.spatial.ui.foundation.gesture.detectSpatialScaleGesture
import com.pico.spatial.ui.platform.LengthUnit
import com.pico.spatial.ui.platform.LocalPhysicalLengthConverter
import kotlinx.coroutines.channels.Channel
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.sin

internal data class PanelPose(val x: Float, val y: Float, val z: Float, val scale: Float = 1f) {
    fun lerp(other: PanelPose, fraction: Float) = PanelPose(
        blend(x, other.x, fraction), blend(y, other.y, fraction),
        blend(z, other.z, fraction), blend(scale, other.scale, fraction),
    )

    private fun blend(from: Float, to: Float, fraction: Float): Float =
        if (abs(from - to) < 0.00025f) to else from + (to - from) * fraction
}

/**
 * A drag keeps its original grab point in stage space. Local hit coordinates alone move when
 * the attachment moves; adding the rendered pose back cancels that input feedback.
 */
internal class PanelMotion(
    private var anchor: PanelPose,
    initialYaw: Float = 0f,
    private val displayScale: Float = 1f,
) {
    private var transform: TransformComponent? = null
    internal var rendered = anchor
        private set
    internal var goal = anchor
        private set
    private var grabPose: PanelPose? = null
    private var resizeAnchor: Offset? = null
    private var resizeScale = 1f
    private var currentYaw = initialYaw
    private var yawGoal = initialYaw
    private var orbit = 0f
    private var orbitGoal = 0f
    private val changes = Channel<Unit>(Channel.CONFLATED)

    fun bind(component: TransformComponent?) {
        transform = component
        publish()
    }

    /** Smoothly transitions this panel to a new spatial anchor pose and yaw (e.g. front-center to docked side). */
    fun transitionTo(target: PanelPose, targetYaw: Float = yawGoal) {
        if (!target.x.isFinite() || !target.y.isFinite() || !target.z.isFinite() || !targetYaw.isFinite()) return
        anchor = target.copy(scale = goal.scale)
        goal = target.copy(scale = goal.scale)
        yawGoal = targetYaw
        changes.trySend(Unit)
    }

    fun turn() {
        orbitGoal += (Math.PI / 4).toFloat()
        changes.trySend(Unit)
    }

    /** A local child pose, transformed by the same yaw, orbit, and scale as the module. */
    fun applyChild(component: TransformComponent, local: PanelPose, localYaw: Float = 0f) {
        val pose = rendered
        val moduleScale = pose.scale * displayScale
        val cy = cos(currentYaw)
        val sy = sin(currentYaw)
        val x = pose.x + (local.x * cy + local.z * sy) * moduleScale
        val z = pose.z + (-local.x * sy + local.z * cy) * moduleScale
        val c = cos(orbit)
        val s = sin(orbit)
        component.setPosition(Vector3(x * c + z * s, pose.y + local.y * moduleScale, -x * s + z * c))
        component.setQuaternion(Quat(Vector3(0f, 1f, 0f), currentYaw + orbit + localYaw))
        val scale = moduleScale * local.scale
        component.setScaleVector(Vector3(scale, scale, scale))
    }

    fun followChildren(publish: () -> Unit) {
        onPoseChanged = publish
    }

    private var onPoseChanged: (() -> Unit)? = null

    fun beginGrab() {
        grabPose = rendered
        goal = rendered.copy(scale = goal.scale)
    }

    fun moveGrab(localX: Float, localY: Float) {
        val start = grabPose ?: return
        if (!localX.isFinite() || !localY.isFinite()) return
        val cy = cos(currentYaw)
        val sy = sin(currentYaw)
        val offset = (rendered.x - anchor.x) * cy - (rendered.z - anchor.z) * sy
        val scale = start.scale * displayScale
        val horizontal = (offset + localX * scale).coerceIn(-4f, 4f)
        goal = goal.copy(
            x = anchor.x + horizontal * cy,
            y = (rendered.y - localY * scale).coerceIn(0.65f, 2.5f),
            z = anchor.z - horizontal * sy,
        )
        changes.trySend(Unit)
    }

    fun endGrab() {
        grabPose = null
        changes.trySend(Unit)
    }

    /** Three comfortable physical sizes without reallocating the attachment or its hit surface. */
    fun cycleSize() {
        if (grabPose != null) return
        val next = when (goal.scale) {
            COMPACT -> STANDARD
            STANDARD -> LARGE
            LARGE -> COMPACT
            else -> STANDARD
        }
        setSize(next)
    }

    fun pinchBy(factor: Float) {
        if (resizeAnchor != null || !factor.isFinite() || factor <= 0f) return
        // A two-hand gesture supersedes a one-hand grab that started on the handle.
        endGrab()
        setSize(goal.scale * factor)
    }

    fun beginResize(centeredHit: Offset) {
        if (centeredHit.getDistance() < 1f) return
        resizeAnchor = centeredHit * rendered.scale
        resizeScale = rendered.scale
    }

    fun dragResize(centeredHit: Offset) {
        val anchor = resizeAnchor ?: return
        val position = centeredHit * rendered.scale
        val ratio = (position.x * anchor.x + position.y * anchor.y) / (anchor.x * anchor.x + anchor.y * anchor.y)
        setSize(resizeScale * ratio)
    }

    fun endResize() {
        resizeAnchor = null
    }

    private fun setSize(value: Float) {
        if (!value.isFinite()) return
        goal = goal.copy(scale = value.coerceIn(MIN_SIZE, MAX_SIZE))
        changes.trySend(Unit)
    }

    fun advance(seconds: Float) {
        val target = if (grabPose == null) goal else goal.copy(scale = rendered.scale)
        if (rendered == target && orbit == orbitGoal && currentYaw == yawGoal) return
        val fraction = 1f - exp(-24f * seconds.coerceIn(0f, 0.05f))
        val angleDelta = orbitGoal - orbit
        orbit = if (abs(angleDelta) < 0.00025f) orbitGoal else orbit + angleDelta * fraction
        val yawDelta = yawGoal - currentYaw
        currentYaw = if (abs(yawDelta) < 0.00025f) yawGoal else currentYaw + yawDelta * fraction
        rendered = rendered.lerp(target, fraction)
        publish()
    }

    suspend fun animate() {
        for (change in changes) {
            var previous = withFrameNanos { it }
            while (rendered.x != goal.x || rendered.y != goal.y || rendered.z != goal.z ||
                (grabPose == null && rendered.scale != goal.scale) || orbit != orbitGoal ||
                currentYaw != yawGoal
            ) {
                val now = withFrameNanos { it }
                advance((now - previous) / 1_000_000_000f)
                previous = now
            }
        }
    }

    private fun publish() {
        transform?.let { applyChild(it, PanelPose(0f, 0f, 0f)) }
        onPoseChanged?.invoke()
    }

    private companion object {
        const val COMPACT = 0.86f
        const val STANDARD = 1f
        const val LARGE = 1.16f
        const val MIN_SIZE = .72f
        const val MAX_SIZE = 1.5f
    }
}

@Composable
internal fun StagePanel(motion: PanelMotion, content: @Composable () -> Unit) {
    val context = LocalContext.current
    PicoTheme {
        Box(
            Modifier.fillMaxSize().pointerInput(context, motion) {
                // Use both tracked pointers' 3D separation from the PICO runtime.
                detectSpatialScaleGesture(context) { motion.pinchBy(it.scaleValue) }
            },
        ) { content() }
    }
}

@Composable
internal fun panelResizeModifier(motion: PanelMotion, label: String): Modifier {
    val centerOffset = remember { arrayOf(Offset.Zero) }
    return Modifier
        .onGloballyPositioned { handle ->
            val root = handle.findRootCoordinates()
            centerOffset[0] = root.localPositionOf(handle, Offset.Zero) -
                Offset(root.size.width / 2f, root.size.height / 2f)
        }
        .semantics {
            contentDescription = "Resize $label"
            role = Role.Button
            onClick { motion.cycleSize(); true }
        }
        .pointerInput(motion) {
            awaitEachGesture {
                val down = awaitFirstDown()
                down.consume()
                var dragged = false
                try {
                    while (true) {
                        val event = awaitPointerEvent()
                        if (event.changes.count { it.pressed } > 1) break
                        val change = event.changes.firstOrNull { it.id == down.id } ?: break
                        if (change.isConsumed) break
                        if (!change.pressed) {
                            if (!dragged) motion.cycleSize()
                            change.consume()
                            break
                        }
                        if (!dragged && (change.position - down.position).getDistance() > viewConfiguration.touchSlop) {
                            motion.beginResize(down.position + centerOffset[0])
                            dragged = true
                        }
                        if (dragged) motion.dragResize(change.position + centerOffset[0])
                        change.consume()
                    }
                } finally {
                    motion.endResize()
                }
            }
        }
}

/** Uses absolute handle hits while pressed, projected onto the panel's original drag plane. */
@Composable
internal fun panelGrabModifier(target: PanelMotion): Modifier {
    val density = LocalDensity.current
    val converter = LocalPhysicalLengthConverter.current
    return Modifier.pointerInput(density, converter, target) {
        fun meters(px: Float) = with(density) { converter.dpToLength(px.toDp(), LengthUnit.Meters) }
        awaitEachGesture {
            val down = awaitFirstDown()
            val anchor: Offset = down.position
            target.beginGrab()
            down.consume()
            try {
                while (true) {
                    val event = awaitPointerEvent()
                    if (event.changes.count { it.pressed } > 1) break
                    val change = event.changes.firstOrNull { it.id == down.id } ?: break
                    if (!change.pressed || change.isConsumed) break
                    val delta = change.position - anchor
                    target.moveGrab(meters(delta.x), meters(delta.y))
                    change.consume()
                }
            } finally {
                target.endGrab()
            }
        }
    }
}
