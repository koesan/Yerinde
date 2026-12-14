package com.example.spaceprogramhello.ui

import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.FastOutSlowInEasing
import androidx.compose.animation.core.tween
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.setValue
import com.pico.spatial.core.ecs.TransformComponent
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.roundToInt
import kotlin.math.sin

internal const val GALLERY_SLOTS = 5

internal fun galleryIndex(slot: Int, position: Float): Int {
    val first = position.roundToInt() - GALLERY_SLOTS / 2
    return first + Math.floorMod(slot - first, GALLERY_SLOTS)
}

internal data class GalleryCardPose(val pose: PanelPose, val yaw: Float)

/**
 * A tight fan that stays with the catalog instead of spreading across the room.
 * The focused card leads; the others recede behind it. Depth and scale still fall off with
 * distance, and the outermost card fades out before its slot is recycled.
 */
internal fun galleryCardPose(offset: Float): GalleryCardPose {
    val distance = abs(offset)
    val angle = offset * .30f
    val edge = ((2.5f - distance) * 2f).coerceIn(.025f, 1f)
    return GalleryCardPose(
        PanelPose(
            x = .28f * sin(angle),
            y = .28f - distance * .016f,
            z = .46f * (cos(angle) - 1f) - .06f * distance,
            scale = (1f - .115f * distance) * edge,
        ),
        yaw = -angle,
    )
}

internal class GalleryMotion(private val panel: PanelMotion, initialIndex: Int) {
    var selected by mutableIntStateOf(initialIndex)
        private set

    /** When false, product cards collapse to nothing so the room stays clear while staging. */
    var expanded: Boolean = true
        private set

    fun setExpanded(value: Boolean) {
        if (expanded == value) return
        expanded = value
        publish()
    }
    private val position = Animatable(initialIndex.toFloat())
    private val cards = arrayOfNulls<TransformComponent>(GALLERY_SLOTS)

    fun select(index: Int, count: Int) {
        if (index in 0 until count) selected = index
    }

    fun indexFor(slot: Int): Int = galleryIndex(slot, position.value)

    fun bind(slot: Int, component: TransformComponent?) {
        cards[slot] = component
        publish()
        panel.followChildren(::publish)
    }

    suspend fun animate() {
        position.animateTo(selected.toFloat(), tween(340, easing = FastOutSlowInEasing)) {
            publish()
        }
        publish()
    }

    private fun publish() {
        val current = position.value
        cards.forEachIndexed { slot, component ->
            if (component == null) return@forEachIndexed
            if (!expanded) {
                panel.applyChild(component, PanelPose(0f, 0.12f, 0f, scale = 0f))
                return@forEachIndexed
            }
            val card = galleryCardPose(galleryIndex(slot, current) - current)
            panel.applyChild(component, card.pose, card.yaw)
        }
    }
}
