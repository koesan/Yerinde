package com.example.spaceprogramhello

import com.example.spaceprogramhello.ai.AdvisorMode
import com.example.spaceprogramhello.ai.AdvisorRequest
import com.example.spaceprogramhello.ai.AiConfig
import com.example.spaceprogramhello.ai.ChatTransport
import com.example.spaceprogramhello.ai.DecorationAdvisor
import com.example.spaceprogramhello.ai.LocalSpatialAdvisor
import com.example.spaceprogramhello.ai.PlacementParser
import com.example.spaceprogramhello.ai.PlacementProposal
import com.example.spaceprogramhello.ai.PlacementValidator
import com.example.spaceprogramhello.ai.Rect2D
import com.example.spaceprogramhello.data.Float3
import com.example.spaceprogramhello.data.Int3
import com.example.spaceprogramhello.data.OccupancyGrid
import com.example.spaceprogramhello.data.OccupancyGridSpec
import com.example.spaceprogramhello.data.Product
import com.example.spaceprogramhello.data.RoomBounds
import com.example.spaceprogramhello.data.RoomInfo
import com.example.spaceprogramhello.spatial.Fit
import com.example.spaceprogramhello.spatial.ItemBox
import com.example.spaceprogramhello.spatial.OccupancyCollisionEngine
import com.example.spaceprogramhello.spatial.PlacedState
import java.io.IOException
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Offline spatial reasoning, collision-free proposals and JSON placement parsing, on a synthetic
 * 6 x 6 m room (walls at |x|,|z| > 3) with a 1 x 1 m pillar in the middle.
 */
class DecorationAdvisorTest {
    private val voxel = 0.05f
    private val spec = OccupancyGridSpec("occupancy.u8", voxel, Float3(-3.1f, -0.1f, -3.1f), Int3(124, 60, 124), "xyz")
    private val room =
        RoomInfo(
            name = "Test Room",
            bounds = RoomBounds(Float3(-3f, 0f, -3f), Float3(3f, 2.6f, 3f)),
            ceilingHeightM = 2.6f,
            grid = spec,
            surfaceFile = "room_surface.glb",
        )

    private fun p(id: String, name: String, cat: String, w: Float, h: Float, d: Float, placement: String) =
        Product(id, name, cat, 0, "$id.glb", w, h, d, placement)

    /** The real catalog ids and dimensions with English display strings. */
    private val catalog =
        listOf(
            p("koltuk-3lu", "3-Seat Sofa", "Sofa", 2.101f, 0.844f, 0.926f, "floor"),
            p("berjer", "Armchair", "Sofa", 0.861f, 0.86f, 0.843f, "floor"),
            p("orta-sehpa", "Coffee Table", "Table", 1.1f, 0.42f, 0.6f, "floor"),
            p("lambader", "Floor Lamp", "Lighting", 0.442f, 1.62f, 0.442f, "floor"),
            p("kitaplik", "Bookshelf", "Storage", 0.8f, 1.8f, 0.3f, "floor"),
            p("sandalye", "Wooden Chair", "Chair", 0.44f, 0.94f, 0.445f, "floor"),
            p("masa-lambasi", "Table Lamp", "Lighting", 0.302f, 0.48f, 0.302f, "surface"),
            p("saksi-bitki", "Potted Plant", "Decor", 0.516f, 0.584f, 0.459f, "surface"),
            p("vazo", "Ceramic Vase", "Decor", 0.14f, 0.3f, 0.14f, "surface"),
        )

    private fun byId(id: String) = catalog.first { it.id == id }

    /** Walls around the room and a pillar at the center; [ceilingEverywhere] blocks all floor space. */
    private fun engine(ceilingEverywhere: Boolean = false): OccupancyCollisionEngine {
        val nx = 124
        val ny = 60
        val nz = 124
        val data = ByteArray(nx * ny * nz)
        for (i in 0 until nx) for (j in 3 until ny) for (k in 0 until nz) {
            val wall = i < 2 || i >= nx - 2 || k < 2 || k >= nz - 2
            val pillar = i in 52..72 && k in 52..72 && j < 50
            if (wall || pillar || ceilingEverywhere) data[(i * ny + j) * nz + k] = 1
        }
        return OccupancyCollisionEngine(OccupancyGrid(spec, data))
    }

    private fun request(prompt: String, engine: OccupancyCollisionEngine?, placed: List<PlacedState> = emptyList()) =
        AdvisorRequest(room, engine, catalog, placed, prompt)

    private fun rad(deg: Float) = Math.toRadians(deg.toDouble()).toFloat()

    /** Genuine engine check at the proposal's pose (no safety margin). */
    private fun assertFree(engine: OccupancyCollisionEngine, p: PlacementProposal) {
        val prod = byId(p.productId)
        val box = ItemBox(0f, prod.heightM / 2f, 0f, prod.widthM / 2f, prod.heightM / 2f, prod.depthM / 2f)
        assertFalse("${p.productId} collides at (${p.x}, ${p.z})", engine.collides(box, p.x, p.y, p.z, rad(p.yawDeg)))
    }

    private fun rect(p: PlacementProposal): Rect2D {
        val prod = byId(p.productId)
        return Rect2D(p.x, p.z, prod.widthM / 2f, prod.depthM / 2f, rad(p.yawDeg))
    }

    // --- offline analysis -----------------------------------------------------------------

    @Test
    fun analyzeRoomReportsCollisionsAndOpenFloor() {
        val placed =
            listOf(
                PlacedState("berjer", "furniture:berjer#0", 0f, 0f, 0f, 0f, Fit.BLOCKED),
                PlacedState("koltuk-3lu", "furniture:koltuk-3lu#1", 0f, 0f, -2f, 0f, Fit.CLEAR),
            )
        val r = LocalSpatialAdvisor().advise(request("Analyze Room", engine(), placed))
        assertEquals(AdvisorMode.LOCAL, r.mode)
        assertTrue(r.advice, r.advice.contains("2 item(s) placed: 1 fit, 1 collide"))
        assertTrue(r.advice, r.advice.contains("Armchair"))
        assertTrue(r.advice, r.advice.contains("Open floor:"))
        assertTrue(r.proposals.isEmpty())
    }

    @Test
    fun unregisteredRoomGetsGeneralAdviceWithoutVerifiedPlacements() {
        val r = LocalSpatialAdvisor().advise(request("Suggest Living Set", null))
        assertTrue(r.advice.contains("sofa facing the main focal point"))
        assertTrue(r.note.orEmpty().contains("room scan"))
        assertTrue(r.proposals.isEmpty())
    }

    // --- collision-free proposals ------------------------------------------------------------

    @Test
    fun livingSetProposalsAreCollisionFreeAndTableMountsItems() {
        val engine = engine()
        val r = LocalSpatialAdvisor().advise(request("Suggest Living Set", engine))
        val ids = r.proposals.map { it.productId }
        assertTrue(ids.toString(), ids.containsAll(listOf("koltuk-3lu", "orta-sehpa")))
        r.proposals.forEach { assertFree(engine, it) }

        val sofa = r.proposals.first { it.productId == "koltuk-3lu" }
        val table = r.proposals.first { it.productId == "orta-sehpa" }
        assertFalse("sofa overlaps table", rect(sofa).overlaps(rect(table)))
        r.proposals.filter { it.onTopOf != null }.forEach { onTable ->
            assertEquals("orta-sehpa", onTable.onTopOf)
            assertEquals(0.42f, onTable.y, 1e-3f)
            assertTrue("${onTable.productId} not on the table top", rect(table).containsRect(rect(onTable)))
        }
        assertTrue("lamp or plant expected on the table", r.proposals.any { it.onTopOf != null })
    }

    @Test
    fun readingCornerProposesArmchairLampAndShelfWithoutOverlap() {
        val engine = engine()
        val r = LocalSpatialAdvisor().advise(request("Build Reading Corner", engine))
        val ids = r.proposals.map { it.productId }
        assertTrue(ids.toString(), ids.containsAll(listOf("berjer", "lambader", "kitaplik")))
        r.proposals.forEach { assertFree(engine, it) }
        for (a in r.proposals.indices) for (b in a + 1 until r.proposals.size) {
            assertFalse("${ids[a]} overlaps ${ids[b]}", rect(r.proposals[a]).overlaps(rect(r.proposals[b])))
        }
    }

    @Test
    fun proposalsAvoidAlreadyPlacedFurniture() {
        val engine = engine()
        val placed = listOf(PlacedState("koltuk-3lu", "furniture:koltuk-3lu#0", -1.5f, 0f, -2.2f, 0f, Fit.CLEAR))
        val r = LocalSpatialAdvisor().advise(request("Build Reading Corner", engine, placed))
        val existing = Rect2D(-1.5f, -2.2f, 2.101f / 2f, 0.926f / 2f, 0f)
        r.proposals.filter { it.onTopOf == null }.forEach { assertFalse(rect(it).overlaps(existing)) }
    }

    @Test
    fun fitCheckFindsRealSpotAndSayYes() {
        val engine = engine()
        val r = LocalSpatialAdvisor().advise(request("Will the sofa fit in this room?", engine))
        assertTrue(r.advice, r.advice.startsWith("Yes"))
        assertEquals(1, r.proposals.size)
        assertEquals("koltuk-3lu", r.proposals[0].productId)
        assertFree(engine, r.proposals[0])
    }

    @Test
    fun fitCheckSaysNoWhenNothingIsFree() {
        val engine = engine(ceilingEverywhere = true)
        val r = LocalSpatialAdvisor().advise(request("Will the bookshelf fit?", engine))
        assertTrue(r.advice, r.advice.startsWith("No"))
        assertTrue(r.proposals.isEmpty())
    }

    // --- validation / snapping ----------------------------------------------------------------

    @Test
    fun validatorSnapsPillarProposalToFreeSpotAndDropsInvalidOnes() {
        val engine = engine()
        val v = PlacementValidator(room, engine, catalog, emptyList())
        val out =
            v.validate(
                listOf(
                    PlacementProposal("berjer", 0f, 0f, 0f), // inside the pillar
                    PlacementProposal("no-such-product", 1f, 1f, 0f),
                    PlacementProposal("sandalye", 40f, 40f, 0f), // far outside the room
                )
            )
        assertEquals(1, out.accepted.size)
        assertEquals(1, out.snapped)
        assertEquals(2, out.dropped)
        val moved = out.accepted[0]
        assertTrue(moved.x != 0f || moved.z != 0f)
        assertFree(engine, moved)
    }

    @Test
    fun surfaceItemSnapsOntoProposedTableEvenWhenListedFirst() {
        val engine = engine()
        val v = PlacementValidator(room, engine, catalog, emptyList())
        val out =
            v.validate(
                listOf(
                    PlacementProposal("masa-lambasi", -2f, -1.5f, 0f),
                    PlacementProposal("orta-sehpa", -2f, -1.5f, 0f),
                )
            )
        val lamp = out.accepted.first { it.productId == "masa-lambasi" }
        assertEquals("orta-sehpa", lamp.onTopOf)
        assertEquals(0.42f, lamp.y, 1e-3f)
        assertEquals("orta-sehpa", out.accepted[0].productId) // tables are verified first
    }

    @Test
    fun validatorKeepsProposalsOffPlacedFurniture() {
        val engine = engine()
        val placed = listOf(PlacedState("berjer", "furniture:berjer#0", -2f, 0f, -1.5f, 0f, Fit.CLEAR))
        val v = PlacementValidator(room, engine, catalog, placed)
        val out = v.validate(listOf(PlacementProposal("berjer", -2f, -1.5f, 0f)))
        val moved = out.accepted.single()
        val existing = Rect2D(-2f, -1.5f, 0.861f / 2f, 0.843f / 2f, 0f)
        assertFalse(rect(moved).overlaps(existing))
    }

    // --- JSON placement parsing --------------------------------------------------------------

    @Test
    fun parsesFencedPlacementsAndKeepsAdviceText() {
        val reply =
            """
            Put the sofa against the far wall and the table in front of it.
            ```json
            {"placements":[{"productId":"koltuk-3lu","x":0.0,"z":-1.5,"yawDeg":0},
                           {"productId":"orta-sehpa","x":0.5,"z":-0.4,"yawDeg":90}]}
            ```
            Enjoy!
            """.trimIndent()
        val parsed = PlacementParser.parse(reply)
        assertEquals(2, parsed.proposals.size)
        assertEquals(PlacementProposal("koltuk-3lu", 0f, -1.5f, 0f), parsed.proposals[0])
        assertEquals(90f, parsed.proposals[1].yawDeg, 0f)
        assertTrue(parsed.advice.startsWith("Put the sofa"))
        assertTrue(parsed.advice.endsWith("Enjoy!"))
        assertFalse(parsed.advice.contains("placements"))
    }

    @Test
    fun parsesBareJsonObjectWithAdviceField() {
        val parsed =
            PlacementParser.parse("""{"advice":"Nice and open.","placements":[{"productId":"vazo","x":1,"z":2}]}""")
        assertEquals("Nice and open.", parsed.advice)
        assertEquals(PlacementProposal("vazo", 1f, 2f, 0f), parsed.proposals.single())
    }

    @Test
    fun skipsMalformedEntriesAndSurvivesGarbage() {
        val parsed =
            PlacementParser.parse(
                """Try this: {"placements":[{"productId":"vazo"},{"x":1,"z":1},{"productId":"berjer","x":1,"z":2,"yawDeg":45}]}"""
            )
        assertEquals(listOf("berjer"), parsed.proposals.map { it.productId })
        val none = PlacementParser.parse("Just chatting, no JSON here. {\"placements\": [ oops")
        assertTrue(none.proposals.isEmpty())
        assertTrue(PlacementParser.parse("").proposals.isEmpty())
    }

    // --- dual execution mode ----------------------------------------------------------------

    @Test
    fun configDefaultsAndMode() {
        val blank = AiConfig.of("", "", "")
        assertEquals(AiConfig.DEFAULT_URL, blank.apiUrl)
        assertEquals("gpt-4o-mini", blank.model)
        assertFalse(blank.cloudEnabled)
        assertEquals(AdvisorMode.LOCAL, DecorationAdvisor(blank).mode)
        assertEquals(AdvisorMode.CLOUD, DecorationAdvisor(AiConfig.of("k", "", "")).mode)
    }

    @Test
    fun blankKeyNeverCallsTheNetwork() {
        val advisor = DecorationAdvisor(AiConfig.of("", "", ""), ChatTransport { _, _, _ -> error("network used") })
        val r = runBlocking { advisor.advise(request("Analyze Room", engine())) }
        assertEquals(AdvisorMode.LOCAL, r.mode)
        assertNull(r.note)
    }

    @Test
    fun cloudRepliesAreVerifiedAndSnapped() {
        val engine = engine()
        val reply =
            """
            A cozy corner works well here.
            ```json
            {"placements":[{"productId":"berjer","x":0.0,"z":0.0,"yawDeg":0},
                           {"productId":"lambader","x":-2.0,"z":-2.0,"yawDeg":0},
                           {"productId":"ghost","x":1.0,"z":1.0,"yawDeg":0}]}
            ```
            """.trimIndent()
        val advisor = DecorationAdvisor(AiConfig.of("sk-test", "", ""), ChatTransport { cfg, system, user ->
            assertEquals("sk-test", cfg.apiKey)
            assertTrue(system.contains("placements"))
            assertTrue(user.contains("CATALOG") && user.contains("koltuk-3lu") && user.contains("REQUEST: Make it cozy"))
            reply
        })
        val r = runBlocking { advisor.advise(request("Make it cozy", engine)) }
        assertEquals(AdvisorMode.CLOUD, r.mode)
        assertEquals("A cozy corner works well here.", r.advice)
        assertEquals(2, r.proposals.size) // ghost product dropped, pillar proposal snapped
        r.proposals.forEach { assertFree(engine, it) }
        assertNotNull(r.note)
        assertTrue(r.note!!, r.note!!.startsWith("Verified 2 of 3"))
    }

    @Test
    fun networkFailureFallsBackToLocalSpatialAi() {
        val engine = engine()
        val advisor = DecorationAdvisor(AiConfig.of("sk-test", "", ""), ChatTransport { _, _, _ -> throw IOException("offline") })
        val r = runBlocking { advisor.advise(request("Build Reading Corner", engine)) }
        assertEquals(AdvisorMode.LOCAL, r.mode)
        assertTrue(r.note!!.contains("unavailable"))
        assertTrue(r.proposals.isNotEmpty())
        r.proposals.forEach { assertFree(engine, it) }
    }
}
