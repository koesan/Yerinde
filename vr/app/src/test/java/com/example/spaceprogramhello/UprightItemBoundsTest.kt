package com.example.spaceprogramhello

import com.example.spaceprogramhello.spatial.ItemBox
import com.example.spaceprogramhello.spatial.UprightItemBounds
import kotlin.math.PI
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class UprightItemBoundsTest {
    private val item = ItemBox(0f, 0.5f, 0f, 0.5f, 0.5f, 0.5f)
    private val diagonal = (PI / 4).toFloat()

    @Test
    fun overlappingItemsBlockButEdgesCanTouch() {
        val origin = bounds(item)
        assertTrue(origin.overlaps(bounds(item, x = 0.9f)))
        assertFalse(origin.overlaps(bounds(item, x = 1f)))
        assertFalse(origin.overlaps(bounds(item, x = 1.1f)))
    }

    @Test
    fun tabletopContactDoesNotBlockButVerticalPenetrationDoes() {
        val table = bounds(item, yaw = diagonal)
        val decor = ItemBox(0.1f, 0.15f, 0f, 0.1f, 0.05f, 0.1f)
        assertFalse(table.overlaps(bounds(decor, y = 0.9f)))
        assertTrue(table.overlaps(bounds(decor, y = 0.89f)))
        assertFalse(table.overlaps(bounds(decor, y = 1.1f)))
    }

    @Test
    fun rotatedFootprintsCanBeSeparateEvenWhenTheirAabbsOverlap() {
        val narrow = ItemBox(0f, 0.5f, 0f, 1f, 0.5f, 0.1f)
        val a = bounds(narrow, yaw = diagonal)
        val b = bounds(narrow, x = 0.3f, z = 0.3f, yaw = diagonal)
        assertFalse(a.overlaps(b))
        assertFalse(b.overlaps(a))
        assertTrue(a.overlaps(bounds(narrow, x = 0.3f, z = 0.3f, yaw = -diagonal)))
    }

    @Test
    fun nonCenteredLocalBoundsRotateAroundTheirEntityOrigin() {
        val offCenter = item.copy(cx = 2f)
        val rotated = bounds(offCenter, yaw = (PI / 2).toFloat())
        assertTrue(rotated.overlaps(bounds(item, z = -2f)))
        assertFalse(rotated.overlaps(bounds(item, x = 2f)))
    }

    @Test
    fun invalidBoundsAndPosesAreRejected() {
        assertNull(UprightItemBounds.at(item.copy(hx = 0f), 0f, 0f, 0f, 0f))
        assertNull(UprightItemBounds.at(item, Float.NaN, 0f, 0f, 0f))
    }

    private fun bounds(
        box: ItemBox,
        x: Float = 0f,
        y: Float = 0f,
        z: Float = 0f,
        yaw: Float = 0f,
    ): UprightItemBounds = requireNotNull(UprightItemBounds.at(box, x, y, z, yaw))
}
