package com.example.spaceprogramhello

import androidx.compose.ui.geometry.Offset
import com.example.spaceprogramhello.ui.PanelMotion
import com.example.spaceprogramhello.ui.PanelPose
import org.junit.Assert.*
import org.junit.Test

class PanelMotionTest {
    @Test
    fun stationaryRayDoesNotFeedPanelMovementBackIntoItsTarget() {
        val panel = PanelMotion(PanelPose(0f, 1.4f, -2f))
        panel.beginGrab()
        panel.moveGrab(0.35f, 0f)
        repeat(30) {
            panel.advance(1f / 60f)
            panel.moveGrab(0.35f - panel.rendered.x, 0f)
            assertEquals(0.35f, panel.goal.x, 0.00001f)
        }
        assertEquals(0.35f, panel.rendered.x, 0.00025f)
        assertEquals(-2f, panel.rendered.z, 0f)
    }

    @Test
    fun rotatedPanelMovesAlongItsOwnHorizontalAxis() {
        val panel = PanelMotion(PanelPose(0f, 1.4f, -2f), Math.PI.toFloat() / 2f)
        panel.beginGrab()
        panel.moveGrab(0.25f, 0.2f)
        assertEquals(0f, panel.goal.x, 0.00001f)
        assertEquals(1.2f, panel.goal.y, 0.00001f)
        assertEquals(-2.25f, panel.goal.z, 0.00001f)
    }

    @Test
    fun eachPanelResizesIndependentlyAndStaysWithinItsPresets() {
        val panel = PanelMotion(PanelPose(0f, 1.4f, -2f))
        val other = PanelMotion(PanelPose(1f, 1.4f, -2f))
        panel.cycleSize()
        panel.advance(1f / 60f)
        assertTrue(panel.rendered.scale in 1.001f..1.159f)
        repeat(30) { panel.advance(1f / 60f) }
        assertEquals(1.16f, panel.rendered.scale, 0.00025f)
        panel.cycleSize()
        repeat(30) { panel.advance(1f / 60f) }
        assertEquals(0.86f, panel.rendered.scale, 0.00025f)
        assertEquals(1f, other.rendered.scale, 0f)
    }

    @Test
    fun incrementalPinchSupersedesGrabClampsAndIgnoresInvalidValues() {
        val panel = PanelMotion(PanelPose(0f, 1.4f, -2f))
        panel.beginGrab()
        panel.pinchBy(1.1f)
        panel.pinchBy(1.2f)
        panel.moveGrab(.5f, .5f)
        repeat(30) { panel.advance(1f / 60f) }
        assertEquals(1.32f, panel.rendered.scale, .00025f)
        assertEquals(0f, panel.goal.x, 0f)
        panel.pinchBy(Float.NaN)
        panel.pinchBy(0f)
        assertEquals(1.32f, panel.goal.scale, .00025f)
        panel.pinchBy(10f)
        assertEquals(1.50f, panel.goal.scale, 0f)
        panel.pinchBy(.01f)
        assertEquals(.72f, panel.goal.scale, 0f)
    }

    @Test
    fun resizeHandleDoesNotFeedItsOwnScaleBackIntoPointerPosition() {
        val panel = PanelMotion(PanelPose(0f, 1.4f, -2f))
        val start = Offset(160f, 80f)
        val ray = start * 1.28f
        panel.beginResize(start)
        repeat(30) {
            panel.dragResize(ray / panel.rendered.scale)
            panel.advance(1f / 60f)
            assertEquals(1.28f, panel.goal.scale, .00025f)
        }
        panel.endResize()
        panel.dragResize(ray * 2f)
        assertEquals(1.28f, panel.goal.scale, .00025f)
        assertEquals(1.28f, panel.rendered.scale, .00025f)
    }

    @Test
    fun transitionToSmoothlyMovesPanelBetweenWelcomeAndDockedPoses() {
        val panel = PanelMotion(PanelPose(-0.48f, 1.32f, -1.46f), initialYaw = 0f)
        panel.transitionTo(PanelPose(0.46f, 1.32f, -1.50f), targetYaw = -0.42f)
        panel.advance(1f / 60f)
        assertTrue(panel.rendered.x > -0.48f && panel.rendered.x < 0.46f)
        repeat(40) { panel.advance(1f / 60f) }
        assertEquals(0.46f, panel.rendered.x, 0.0005f)
        assertEquals(-1.50f, panel.rendered.z, 0.0005f)
    }
}
