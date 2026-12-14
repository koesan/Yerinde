package com.example.spaceprogramhello.ai

import com.example.spaceprogramhello.data.Product
import com.example.spaceprogramhello.spatial.OccupancyCollisionEngine
import java.util.Locale
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.roundToInt
import kotlin.math.sin

/** What the user is asking for, as understood by the offline advisor. */
sealed interface AdvisorIntent {
    data object AnalyzeRoom : AdvisorIntent

    data object LivingSet : AdvisorIntent

    data object ReadingCorner : AdvisorIntent

    data class FitCheck(val product: Product) : AdvisorIntent

    data object General : AdvisorIntent

    companion object {
        /** Words that map a free-text question onto a catalog product, longest first. */
        private val ALIASES: List<Pair<String, String>> =
            listOf(
                "table lamp" to "masa-lambasi", "desk lamp" to "masa-lambasi",
                "floor lamp" to "lambader", "standing lamp" to "lambader",
                "coffee table" to "orta-sehpa", "side table" to "orta-sehpa",
                "3-seat" to "koltuk-3lu", "sofa" to "koltuk-3lu", "couch" to "koltuk-3lu",
                "armchair" to "berjer", "recliner" to "berjer",
                "bookshelf" to "kitaplik", "bookcase" to "kitaplik", "shelf" to "kitaplik",
                "wooden chair" to "sandalye", "chair" to "sandalye",
                "plant" to "saksi-bitki", "vase" to "vazo",
                "table" to "orta-sehpa", "lamp" to "lambader",
            ).sortedByDescending { it.first.length }

        private val FIT_WORDS = listOf("fit", "room for", "space for", "where", "can i", "will ", "would ", "does ")

        /** Finds the catalog product mentioned in [text] (name, id or common synonym), if any. */
        fun productIn(text: String, catalog: List<Product>): Product? {
            val t = text.lowercase(Locale.ROOT)
            catalog.firstOrNull { t.contains(it.name.lowercase(Locale.ROOT)) || t.contains(it.id) }?.let { return it }
            return ALIASES.firstOrNull { t.contains(it.first) }
                ?.let { alias -> catalog.firstOrNull { it.id == alias.second } }
        }

        fun detect(prompt: String, catalog: List<Product>): AdvisorIntent {
            val t = prompt.lowercase(Locale.ROOT)
            val product = productIn(t, catalog)
            val asksFit = FIT_WORDS.any { it in t }
            return when {
                product != null && asksFit && "reading" !in t && "living set" !in t -> FitCheck(product)
                "reading" in t -> ReadingCorner
                "living" in t || "lounge" in t || ("set" in t && "sofa" in t) -> LivingSet
                listOf("analy", "audit", "review", "overview", "open space", "floor space", "status").any { it in t } ->
                    AnalyzeRoom
                product != null -> FitCheck(product)
                else -> General
            }
        }
    }
}

/**
 * Deterministic offline spatial designer. It scans the room's occupancy grid through
 * [OccupancyCollisionEngine] for real collision-free spots, scores them (backed against a wall,
 * facing the room center, near the middle), and answers in English with verified placements.
 *
 * Yaw convention: an item's front faces local +Z, which at yaw θ points to world `(sin θ, cos θ)`.
 */
class LocalSpatialAdvisor {
    /** One item of a layout, offset `(lx, lz)` from the anchor in the anchor's rotated frame. */
    private class Piece(
        val product: Product,
        val lx: Float,
        val lz: Float,
        /** Index of the table this piece rests on, or null for floor items. */
        val parent: Int? = null,
        val optional: Boolean = false,
    )

    private class Layout(val proposals: List<PlacementProposal>, val score: Float, val wallBacked: Boolean)

    private class Context(val req: AdvisorRequest, val engine: OccupancyCollisionEngine) {
        val scan = FloorScan(req.room, engine, req.catalog, req.placed)

        fun validator() = PlacementValidator(req.room, engine, req.catalog, req.placed)

        fun product(id: String): Product? = req.catalog.firstOrNull { it.id == id }
    }

    fun advise(req: AdvisorRequest): AdvisorResult {
        val intent = AdvisorIntent.detect(req.prompt, req.catalog)
        val engine = req.engine ?: return adviseWithoutRoomMap(intent, req.placed.size)
        val ctx = Context(req, engine)
        return when (intent) {
            AdvisorIntent.AnalyzeRoom -> analyze(ctx)
            AdvisorIntent.LivingSet -> livingSet(ctx)
            AdvisorIntent.ReadingCorner -> readingCorner(ctx)
            is AdvisorIntent.FitCheck -> fitCheck(ctx, intent.product)
            AdvisorIntent.General -> general(ctx)
        }
    }

    private fun adviseWithoutRoomMap(intent: AdvisorIntent, count: Int): AdvisorResult {
        val advice = when (intent) {
            AdvisorIntent.AnalyzeRoom -> when (count) {
                0 -> "Your layout is empty. Start with one large piece and leave a path through the room."
                1 -> "Your layout has one item. Leave a path around it and check that nearby doors can open."
                else -> "Your layout has $count items. Check the main walking path before adding more."
            }
            AdvisorIntent.LivingSet -> "Start with a sofa facing the main focal point. Pair it with a low table and leave a clear route around the seating."
            AdvisorIntent.ReadingCorner -> "Pair a chair with a side table and a floor lamp. Put the lamp behind one shoulder so the chair doesn’t cast a shadow on the book."
            is AdvisorIntent.FitCheck ->
                "${intent.product.name} measures ${intent.product.dimensionsCm}. Check that footprint and leave room to walk past it."
            AdvisorIntent.General -> "Try asking for a living room set, a reading corner, or the dimensions of a catalog piece."
        }
        return AdvisorResult(
            advice, emptyList(), AdvisorMode.LOCAL,
            "Turn on the room scan in Room tools for verified placement suggestions.",
        )
    }

    // --- intents ----------------------------------------------------------------------------

    private fun analyze(ctx: Context): AdvisorResult {
        val room = ctx.req.room
        val placed = ctx.req.placed
        val names = ctx.req.catalog.associate { it.id to it.name }
        val size = room.bounds.max.let { max -> room.bounds.min.let { min -> (max.x - min.x) to (max.z - min.z) } }
        val blocked = placed.filter { it.collides }
        val sb = StringBuilder()
        sb.append("Room audit — ${room.name}: ${f1(size.first)} × ${f1(size.second)} m, ceiling ${f2(room.ceilingHeightM)} m.\n")
        if (placed.isEmpty()) {
            sb.append("• No furniture placed yet.\n")
        } else {
            sb.append("• ${placed.size} item(s) placed: ${placed.size - blocked.size} fit, ${blocked.size} collide.\n")
            blocked.take(3).forEach {
                sb.append("  – ${names[it.productId] ?: it.productId} at (${f2(it.x)}, ${f2(it.z)}) overlaps a wall or obstacle.\n")
            }
        }
        val pct = (ctx.scan.freeFraction * 100).roundToInt()
        sb.append("• Open floor: $pct% (about ${f1(ctx.scan.freeAreaM2)} m²) is clear of walls, obstacles and furniture.\n")
        ctx.scan.widestOpenAreas(1).firstOrNull()?.let {
            sb.append("• Widest open area is around (${f2(it.first)}, ${f2(it.second)}).\n")
        }
        sb.append(
            when {
                blocked.isNotEmpty() -> "Tip: drag or rotate the red-framed item(s) until the badge turns green."
                pct < 30 -> "Tip: the room is getting crowded — keep walkways of at least 80 cm."
                placed.isEmpty() -> "Tip: try \"Suggest Living Set\" or \"Build Reading Corner\"."
                else -> "No collisions. There is still space — try \"Build Reading Corner\"."
            }
        )
        return AdvisorResult(sb.toString().trim(), emptyList(), AdvisorMode.LOCAL)
    }

    private fun livingSet(ctx: Context): AdvisorResult {
        val sofa = ctx.product("koltuk-3lu")
        val table = ctx.product("orta-sehpa")
        if (sofa == null || table == null) return missing("a sofa and a coffee table")
        val lamp = ctx.product("masa-lambasi")
        val plant = ctx.product("saksi-bitki")
        val gap = LIVING_GAP_M
        val tableLz = sofa.depthM / 2f + gap + table.depthM / 2f
        val pieces =
            buildList {
                add(Piece(sofa, 0f, 0f))
                add(Piece(table, 0f, tableLz))
                lamp?.let { add(Piece(it, -table.widthM * 0.25f, tableLz, parent = 1, optional = true)) }
                plant?.let { add(Piece(it, table.widthM * 0.25f, tableLz, parent = 1, optional = true)) }
            }
        val layout =
            search(ctx, intArrayOf(1)) { pieces }
                ?: return AdvisorResult(
                    "I could not find a collision-free spot for a sofa and coffee table (needs about " +
                        "${f1(sofa.widthM)} × ${f1(sofa.depthM + gap + table.depthM)} m of open floor). " +
                        "Clear some furniture or ask \"Analyze Room\".",
                    emptyList(),
                    AdvisorMode.LOCAL,
                )
        val on = layout.proposals.filter { it.onTopOf != null }.joinToString(" and ") { name(ctx, it.productId) }
        val s = layout.proposals.first()
        val text =
            buildString {
                append("Living set verified collision-free:\n")
                append("• ${sofa.name} at (${f2(s.x)}, ${f2(s.z)}), ${placement(layout)}.\n")
                append("• ${table.name} ${(gap * 100).roundToInt()} cm in front of the sofa for legroom.\n")
                if (on.isNotEmpty()) append("• $on on the ${table.name.lowercase(Locale.ROOT)}.\n")
                append("Tap \"Place Suggested Items\" to add it to the room.")
            }
        return AdvisorResult(text, layout.proposals, AdvisorMode.LOCAL)
    }

    private fun readingCorner(ctx: Context): AdvisorResult {
        val chair = ctx.product("berjer")
        val lamp = ctx.product("lambader")
        val shelf = ctx.product("kitaplik")
        if (chair == null || lamp == null) return missing("an armchair and a floor lamp")
        val layout =
            search(ctx, intArrayOf(1, -1)) { side ->
                buildList {
                    add(Piece(chair, 0f, 0f))
                    // Lamp on one side, bookshelf on the other, back edges flush with the armchair.
                    add(Piece(lamp, -side * (chair.widthM / 2f + lamp.widthM / 2f + 0.1f), -chair.depthM / 2f + lamp.depthM / 2f))
                    shelf?.let {
                        add(
                            Piece(
                                it,
                                side * (chair.widthM / 2f + it.widthM / 2f + 0.1f),
                                -chair.depthM / 2f + it.depthM / 2f,
                                optional = true,
                            )
                        )
                    }
                }
            }
                ?: return AdvisorResult(
                    "I could not find enough open floor for a reading corner (an armchair plus a floor lamp needs " +
                        "about 1.6 × 1.0 m). Clear some furniture or ask \"Analyze Room\".",
                    emptyList(),
                    AdvisorMode.LOCAL,
                )
        val c = layout.proposals.first()
        val hasShelf = layout.proposals.any { it.productId == "kitaplik" }
        val text =
            buildString {
                append("Reading corner verified collision-free:\n")
                append("• ${chair.name} at (${f2(c.x)}, ${f2(c.z)}), ${placement(layout)}.\n")
                append("• ${lamp.name} beside the armchair so light falls over your shoulder.\n")
                if (hasShelf) append("• ${shelf?.name ?: "Bookshelf"} on the other side, within arm's reach.\n")
                append("Tap \"Place Suggested Items\" to add it to the room.")
            }
        return AdvisorResult(text, layout.proposals, AdvisorMode.LOCAL)
    }

    private fun fitCheck(ctx: Context, product: Product): AdvisorResult {
        val v = ctx.validator()
        val dims = "${product.name} (${product.dimensionsCm})"
        // Surface items: prefer a table that is already in the scene.
        if (product.isSurfaceItem) {
            v.knownTables.firstOrNull()?.let { t ->
                v.snap(PlacementProposal(product.id, t.x, t.z, t.yawDeg))?.takeIf { it.onTopOf != null }?.let {
                    return AdvisorResult(
                        "Yes — the $dims fits on the ${t.product.name.lowercase(Locale.ROOT)} already in the room. " +
                            "The spot is verified.",
                        listOf(it),
                        AdvisorMode.LOCAL,
                    )
                }
            }
        }
        var spots = 0
        var best: Triple<Float, Float, Float>? = null
        var bestScore = Float.NEGATIVE_INFINITY
        for ((cx, cz) in ctx.scan.freeCenters()) {
            val x = round2(cx)
            val z = round2(cz)
            var any = false
            for (yaw in YAWS) {
                if (!v.fitsFloor(product, x, z, yaw)) continue
                any = true
                val score = score(ctx, product, x, z, yaw, 0).first
                if (score > bestScore) {
                    bestScore = score
                    best = Triple(x, z, yaw)
                }
            }
            if (any) spots++
        }
        val b = best
        if (b == null) {
            return AdvisorResult(
                "No — the $dims does not fit anywhere right now. Every candidate spot hits a wall, an obstacle or " +
                    "other furniture. Clear an item or choose a smaller piece.",
                emptyList(),
                AdvisorMode.LOCAL,
            )
        }
        val proposal = v.tryPlaceFloor(product, b.first, b.second, b.third)
        val total = ctx.scan.totalCells
        val text =
            "Yes — the $dims fits in $spots of $total scanned floor spots. Best verified spot: " +
                "(${f2(b.first)}, ${f2(b.second)}), rotated ${b.third.roundToInt()}° — " +
                "${if (score(ctx, product, b.first, b.second, b.third, 0).second) "back against a wall" else "in open floor"}."
        return AdvisorResult(text, listOfNotNull(proposal), AdvisorMode.LOCAL)
    }

    private fun general(ctx: Context): AdvisorResult {
        val pct = (ctx.scan.freeFraction * 100).roundToInt()
        return AdvisorResult(
            "I'm the offline spatial advisor. The room has about $pct% open floor and ${ctx.req.placed.size} " +
                "item(s) placed. Try \"Analyze Room\", \"Suggest Living Set\" or \"Build Reading Corner\", or ask " +
                "something like \"Will the bookshelf fit?\" or \"Where can I put the sofa?\".",
            emptyList(),
            AdvisorMode.LOCAL,
        )
    }

    private fun missing(what: String) =
        AdvisorResult("The catalog is missing $what, so I can't build this layout.", emptyList(), AdvisorMode.LOCAL)

    // --- layout search ----------------------------------------------------------------------

    /**
     * Tries every open anchor cell, every cardinal yaw and every [sides] variant; the first piece of
     * [build] is the anchor. Returns the best-scoring layout whose required pieces all verify.
     */
    private fun search(ctx: Context, sides: IntArray, build: (Int) -> List<Piece>): Layout? {
        var best: Layout? = null
        for (side in sides) {
            val pieces = build(side)
            for ((ax, az) in ctx.scan.freeCenters()) {
                for (yaw in YAWS) {
                    val layout = evaluate(ctx, pieces, round2(ax), round2(az), yaw) ?: continue
                    if (best == null || layout.score > best.score) best = layout
                }
            }
        }
        return best
    }

    private fun evaluate(ctx: Context, pieces: List<Piece>, ax: Float, az: Float, yawDeg: Float): Layout? {
        val v = ctx.validator()
        val th = PlacementValidator.rad(yawDeg)
        val c = cos(th)
        val s = sin(th)
        val accepted = arrayOfNulls<PlacementProposal>(pieces.size)
        var optionalOk = 0
        for ((i, p) in pieces.withIndex()) {
            val wx = round2(ax + c * p.lx + s * p.lz)
            val wz = round2(az - s * p.lx + c * p.lz)
            val ok =
                if (p.parent == null) {
                    v.tryPlaceFloor(p.product, wx, wz, yawDeg)
                } else {
                    accepted[p.parent]?.let(v::tableOf)?.let { v.tryPlaceOnTable(p.product, it, wx, wz, yawDeg) }
                }
            if (ok == null) {
                if (!p.optional) return null
            } else {
                accepted[i] = ok
                if (p.optional) optionalOk++
            }
        }
        val (score, wall) = score(ctx, pieces[0].product, ax, az, yawDeg, optionalOk)
        return Layout(accepted.filterNotNull(), score, wall)
    }

    /** Returns `(score, backedAgainstWall)`; higher is better. */
    private fun score(ctx: Context, product: Product, ax: Float, az: Float, yawDeg: Float, optionalOk: Int): Pair<Float, Boolean> {
        val th = PlacementValidator.rad(yawDeg)
        val fx = sin(th)
        val fz = cos(th)
        // Shift the item 30 cm backwards: if that hits something, its back is against a wall/obstacle.
        val wall = ctx.engine.collides(PlacementValidator.nominalBox(product), ax - fx * WALL_PROBE_M, 0f, az - fz * WALL_PROBE_M, th)
        val dx = ctx.scan.centerX - ax
        val dz = ctx.scan.centerZ - az
        val dist = hypot(dx, dz)
        val facing = if (dist > 0.01f) (fx * dx + fz * dz) / dist else 0f
        val score =
            (if (wall) WALL_BONUS else 0f) + optionalOk * OPTIONAL_BONUS + facing * FACING_WEIGHT - dist * CENTER_WEIGHT
        return score to wall
    }

    private fun placement(layout: Layout): String {
        val yaw = layout.proposals.first().yawDeg.roundToInt()
        return (if (layout.wallBacked) "backed against a wall" else "in open floor") + ", rotated $yaw° to face the room"
    }

    private fun name(ctx: Context, id: String) = ctx.product(id)?.name ?: id

    private fun f1(v: Float) = String.format(Locale.US, "%.1f", v)

    private fun f2(v: Float) = String.format(Locale.US, "%.2f", v)

    private fun round2(v: Float): Float = (v * 100f).roundToInt() / 100f

    private companion object {
        val YAWS = floatArrayOf(0f, 90f, 180f, 270f)
        const val LIVING_GAP_M = 0.45f
        const val WALL_PROBE_M = 0.3f
        const val WALL_BONUS = 3f
        const val OPTIONAL_BONUS = 1f
        const val FACING_WEIGHT = 1.5f
        const val CENTER_WEIGHT = 0.25f
    }
}
