package com.example.spaceprogramhello

import com.example.spaceprogramhello.ui.GALLERY_SLOTS
import com.example.spaceprogramhello.ui.galleryCardPose
import com.example.spaceprogramhello.ui.galleryIndex
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class GalleryMotionTest {
    @Test
    fun cardsFanIntoDepthSymmetricallyWithAFocusedCenter() {
        val center = galleryCardPose(0f)
        val left = galleryCardPose(-1f)
        val right = galleryCardPose(1f)
        val far = galleryCardPose(2f)
        assertEquals(1f, center.pose.scale, 0f)
        assertEquals(-right.yaw, left.yaw, 0f)
        assertEquals(-right.pose.x, left.pose.x, 0f)
        assertEquals(right.pose.z, left.pose.z, 0f)
        assertTrue(far.pose.z < right.pose.z && right.pose.z < center.pose.z)
        assertTrue(far.pose.scale < right.pose.scale && right.pose.scale < center.pose.scale)
    }

    @Test
    fun neighboringCardsKeepTheirSlotsUntilTheOutermostCardIsRecycled() {
        fun indexes(position: Float) = (0 until GALLERY_SLOTS).map { galleryIndex(it, position) }
        val before = indexes(2.49f)
        val after = indexes(2.51f)
        assertEquals(listOf(0, 1, 2, 3, 4), before.sorted())
        assertEquals(listOf(1, 2, 3, 4, 5), after.sorted())
        assertEquals(1, before.zip(after).count { (a, b) -> a != b })
        assertTrue(galleryCardPose(-2.49f).pose.scale < .05f)
        assertTrue(galleryCardPose(2.49f).pose.scale < .05f)
    }
}
