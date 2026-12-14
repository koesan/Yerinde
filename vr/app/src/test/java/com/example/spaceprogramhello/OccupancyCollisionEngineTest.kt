package com.example.spaceprogramhello

import com.example.spaceprogramhello.data.Float3
import com.example.spaceprogramhello.data.Int3
import com.example.spaceprogramhello.data.OccupancyGrid
import com.example.spaceprogramhello.data.OccupancyGridSpec
import com.example.spaceprogramhello.spatial.ItemBox
import com.example.spaceprogramhello.spatial.OccupancyCollisionEngine
import com.example.spaceprogramhello.spatial.RoomLayer
import com.example.spaceprogramhello.spatial.RoomMapTransform
import com.example.spaceprogramhello.spatial.SceneHost
import java.io.File
import kotlin.math.PI
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class OccupancyCollisionEngineTest {
    // 40 x 40 x 40 voxels of 0.1 m, origin (-2, -0.1, -2): a 4 m cube with one solid wall slab.
    private val spec =
        OccupancyGridSpec("occupancy.u8", 0.1f, Float3(-2f, -0.1f, -2f), Int3(40, 40, 40), "xyz")

    private fun grid(solid: (Int, Int, Int) -> Boolean): OccupancyGrid {
        val data = ByteArray(40 * 40 * 40)
        for (i in 0 until 40) for (j in 0 until 40) for (k in 0 until 40) {
            if (solid(i, j, k)) data[(i * 40 + j) * 40 + k] = 1
        }
        return OccupancyGrid(spec, data)
    }

    // 1 m x 1 m x 0.5 m box, local center above the origin.
    private val box = ItemBox(0f, 0.25f, 0f, 0.5f, 0.25f, 0.5f)

    @Test
    fun clearRoomDoesNotCollide() {
        val engine = OccupancyCollisionEngine(grid { _, _, _ -> false })
        assertFalse(engine.collides(box, 0f, 0f, 0f, 0f))
    }

    @Test
    fun solidVoxelInsideBoxCollides() {
        // Single solid voxel at world (0.05, 0.25, 0.05) => i=20, j=3, k=20.
        val engine = OccupancyCollisionEngine(grid { i, j, k -> i == 20 && j == 3 && k == 20 })
        assertTrue(engine.collides(box, 0f, 0f, 0f, 0f))
        assertFalse(engine.collides(box, 1.2f, 0f, 0f, 0f))
    }

    @Test
    fun indexFormulaIsXyzCOrder() {
        // Wall slab at x in [1.0, 1.1): i = 30. Box half-width 0.5 => touches at x = 0.5.. 1.5.
        val engine = OccupancyCollisionEngine(grid { i, _, _ -> i == 30 })
        assertTrue(engine.collides(box, 1.0f, 0f, 0f, 0f))
        assertFalse(engine.collides(box, 0.4f, 0f, 0f, 0f))
    }

    @Test
    fun rotationChangesFootprint() {
        // Long thin box (2 m along x) next to a wall at z in [0.5, 0.6): fits unrotated, hits at 90°.
        val long = ItemBox(0f, 0.25f, 0f, 1f, 0.25f, 0.1f)
        val engine = OccupancyCollisionEngine(grid { _, _, k -> k == 25 })
        assertFalse(engine.collides(long, 0f, 0f, 0f, 0f))
        assertTrue(engine.collides(long, 0f, 0f, 0f, (PI / 2).toFloat()))
    }

    @Test
    fun leavingTheScannedVolumeCollides() {
        val engine = OccupancyCollisionEngine(grid { _, _, _ -> false })
        assertTrue(engine.collides(box, 1.9f, 0f, 0f, 0f))
        assertFalse(engine.collides(box, 0f, 0f, 0f, 0f))
    }

    @Test
    fun invalidPoseAndBoundsAreBlockedWithoutIndexingTheGrid() {
        val engine = OccupancyCollisionEngine(grid { _, _, _ -> false })
        assertTrue(engine.collides(box, Float.NaN, 0f, 0f, 0f))
        assertTrue(engine.collides(box, 0f, 0f, 0f, Float.POSITIVE_INFINITY))
        assertTrue(engine.collides(box.copy(hx = Float.NaN), 0f, 0f, 0f, 0f))
        assertFalse(engine.collides(box, 0f, 0f, 0f, 0f))
    }

    @Test
    fun floorLevelVoxelsAreIgnored() {
        // j = 1 => y center 0.05 (< floor clearance 0.06): treated as floor, not an obstacle.
        val engine = OccupancyCollisionEngine(grid { _, j, _ -> j == 1 })
        assertFalse(engine.collides(box, 0f, 0f, 0f, 0f))
    }

    @Test
    fun registeredGridTransformsPositionYawAndFloorHeightTogether() {
        val source = grid { _, j, k -> j == 1 || (j in 2..6 && k == 25) }
        val quarterTurn = (PI / 2).toFloat()
        val transform = RoomMapTransform(Float3(3f, 0.5f, -7f), quarterTurn)
        val engine = OccupancyCollisionEngine(source, mapInStage = transform)
        val long = ItemBox(0f, 0.25f, 0f, 1f, 0.25f, 0.1f)

        assertFalse(engine.collides(long, 3f, 0.5f, -7f, quarterTurn))
        assertTrue(engine.collides(long, 3f, 0.5f, -7f, quarterTurn * 2f))
        assertTrue(engine.collides(long, 3f, 0.5f, -9f, quarterTurn))
    }

    @Test
    fun packagedPhotogrammetryIsNotAnEmulatorRoomRegistration() {
        val assets = File("src/main/assets/room").takeIf(File::isDirectory)
            ?: File("app/src/main/assets/room")
        val scene = JSONObject(assets.resolve("room.json").readText())
        val occupancy = scene.getJSONObject("occupancy")
        val origin = occupancy.getJSONArray("origin")
        val dims = occupancy.getJSONArray("dims")
        val spec = OccupancyGridSpec(
            occupancy.getString("file"),
            occupancy.getDouble("voxel").toFloat(),
            Float3(origin.getDouble(0).toFloat(), origin.getDouble(1).toFloat(), origin.getDouble(2).toFloat()),
            Int3(dims.getInt(0), dims.getInt(1), dims.getInt(2)),
            occupancy.getString("order"),
        )
        val source = OccupancyGrid(spec, assets.resolve(spec.file).readBytes())
        assertEquals("oda3d-photoroom", scene.getString("format"))

        // A chair-sized probe near the front of the stage intersects this scan at identity.
        // It is a regression sample, not a measured pose for the PICO TV console.
        val chair = ItemBox(0f, 0.43f, 0f, 0.4305f, 0.43f, 0.4215f)
        assertTrue(OccupancyCollisionEngine(source).collides(chair, 0f, 0f, -3f, 0f))
        val scanLayer = RoomLayer(SceneHost())
        assertNull(scanLayer.collisionEngine(source))
        scanLayer.setVisible(true)
        assertNull("A pending or failed load still cannot register the scan", scanLayer.collisionEngine(source))
    }

    @Test
    fun indexMatchesGridHelper() {
        val g = grid { _, _, _ -> false }
        assertEquals((3 * 40 + 4) * 40 + 5, g.index(3, 4, 5))
    }
}
