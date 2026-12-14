package com.example.spaceprogramhello

import com.example.spaceprogramhello.spatial.ItemBox
import com.example.spaceprogramhello.spatial.LiveRoomObstacleSnapshot
import com.example.spaceprogramhello.spatial.RoomObstacleGeometry
import com.example.spaceprogramhello.spatial.RoomObstacleLabel
import com.example.spaceprogramhello.spatial.RoomObstaclePoint
import com.example.spaceprogramhello.spatial.meshVerticesInStage
import com.pico.spatial.core.math.Quat
import com.pico.spatial.core.math.Transform
import com.pico.spatial.core.math.Vector3
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.PI
import kotlin.math.sqrt

class LiveRoomObstacleGeometryTest {
    private val item = ItemBox(0f, 0.5f, 0f, 0.5f, 0.5f, 0.5f)
    private val twoFaces = listOf(0, 1, 2, 0, 2, 3)

    @Test
    fun largeWallCrossesBoxEvenWithAllVerticesOutsideAndAllowsFaceContact() {
        val wall = snapshot(
            listOf(p(2, 0, -4), p(2, 3, -4), p(2, 3, 4), p(2, 0, 4)),
            twoFaces,
        )
        assertTrue(wall.collides(item, 1.65f, 0f, 0f, 0f))
        assertFalse(wall.collides(item, 1.50f, 0f, 0f, 0f))
        assertFalse(wall.collides(item, 1.65f, 4f, 0f, 0f))
        assertFalse(wall.collides(item, 1.65f, 0f, 5f, 0f))
    }

    @Test
    fun usesYawAndOffCenterLocalBounds() {
        val wall = snapshot(listOf(p(-1, 0, -1.25), p(1, 0, -1.25), p(0, 2, -1.25)))
        val longItem = ItemBox(1f, 0.5f, 0f, 0.6f, 0.5f, 0.12f)
        assertTrue(wall.collides(longItem, 0f, 0f, 0f, (PI / 2).toFloat()))
        assertFalse(wall.collides(longItem, 0f, 0f, 0f, 0f))
        assertFalse(wall.collides(longItem, 0f, 0f, 0f, (-PI / 2).toFloat()))
    }

    @Test
    fun rejectsEmptyCornerOfRotatedItemsBroadPhaseBounds() {
        val triangle = snapshot(listOf(p(0.60, 0, 0.60), p(0.60, 1, 0.60), p(0.68, 0, 0.60)))
        val longItem = ItemBox(0f, 0.5f, 0f, 1f, 0.5f, 0.10f)
        assertFalse(triangle.collides(longItem, 0f, 0f, 0f, (PI / 4).toFloat()))
        assertTrue(triangle.collides(longItem, 0f, 0f, 0.60f, 0f))
    }

    @Test
    fun rejectsEmptyCornerOfTrianglesAxisAlignedBounds() {
        val triangle = snapshot(listOf(p(0, 0.5, 0), p(2, 0.5, 0), p(0, 0.5, 2)))
        assertFalse(triangle.collides(item, 1.8f, 0f, 1.8f, 0f))
        assertTrue(triangle.collides(item, 1.1f, 0f, 1.1f, 0f))
    }

    @Test
    fun ignoresFloorAtAnyHeightWhenLabeledAndJitterNearStageFloor() {
        fun horizontal(y: Number) = listOf(p(-2, y, -2), p(2, y, -2), p(0, y, 2))
        val mixedFloor = snapshot(horizontal(0.3)) { i ->
            if (i < 2) RoomObstacleLabel.FLOOR else RoomObstacleLabel.SOLID
        }
        assertFalse(mixedFloor.hasGeometry)
        assertFalse(snapshot(horizontal(0.04)).hasGeometry)
        assertTrue(snapshot(horizontal(0.75)).collides(item, 0f, 0f, 0f, 0f))
        assertTrue(snapshot(horizontal(0.04)) { RoomObstacleLabel.SOLID }.collides(item, 0f, 0f, 0f, 0f))
    }

    @Test
    fun preservesActualWallAtMixedSemanticFloorSeam() {
        val seam = snapshot(listOf(p(-1, 0, 0), p(1, 0, 0), p(0, 0.4, 0))) { i ->
            if (i < 2) RoomObstacleLabel.FLOOR else RoomObstacleLabel.SOLID
        }
        assertTrue(seam.collides(item, 0f, 0f, 0f, 0f))
    }

    @Test
    fun ignoresOpeningsHumansAndBadGeometryWithoutFabricatingBounds() {
        val points = listOf(p(-1, 0, 0), p(1, 0, 0), p(0, 1, 0), p(Double.NaN, 0, 0))
        assertFalse(snapshot(points) { RoomObstacleLabel.OPENING }.hasGeometry)
        assertFalse(snapshot(points) { RoomObstacleLabel.HUMAN }.hasGeometry)
        assertFalse(snapshot(points, listOf(-1, 0, 1, 0, 0, 1, 0, 1, 3, 0, 1)).hasGeometry)
        assertFalse(LiveRoomObstacleSnapshot.EMPTY.collides(item, 0f, 0f, 0f, 0f))
        assertFalse(snapshot(points).collides(item, Float.NaN, 0f, 0f, 0f))
    }

    @Test
    fun searchesLargeAnchorsAndLeavesGapsClear() {
        val points = (0 until 40).flatMap { i ->
            val x = i * 2
            listOf(p(x, 0, -1), p(x, 0, 1), p(x, 1, 0))
        }
        val surfaces = snapshot(points, points.indices.toList())
        assertTrue(surfaces.collides(item, 58.2f, 0f, 0f, 0f))
        assertFalse(surfaces.collides(item, 59f, 0f, 0f, 0f))
    }

    @Test
    fun anchorLocalVerticesReceiveScaleFullRotationAndStageTranslation() {
        val s = sqrt(0.5f)
        val transform = Transform(Vector3(3f, -2f, 7f), Quat(s, 0f, 0f, s), Vector3(2f, 3f, 4f))
        val point = meshVerticesInStage(transform, listOf(Vector3(1f, 2f, -1f))).single()
        assertEquals(5.0, point.x, 1e-5)
        assertEquals(2.0, point.y, 1e-5)
        assertEquals(13.0, point.z, 1e-5)
    }

    private fun snapshot(
        vertices: List<RoomObstaclePoint>,
        indices: List<Int> = listOf(0, 1, 2),
        labelAt: (Int) -> RoomObstacleLabel = { RoomObstacleLabel.UNKNOWN },
    ): LiveRoomObstacleSnapshot =
        LiveRoomObstacleSnapshot(listOfNotNull(RoomObstacleGeometry.build(vertices, indices, 0f, labelAt)))

    private fun p(x: Number, y: Number, z: Number) = RoomObstaclePoint(x.toDouble(), y.toDouble(), z.toDouble())
}
