package com.example.spaceprogramhello.ai

import com.example.spaceprogramhello.spatial.PlacedState
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL
import java.util.Locale
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject

/** Sends one system + user message pair to a chat model and returns the assistant text. */
fun interface ChatTransport {
    suspend fun complete(config: AiConfig, systemPrompt: String, userPrompt: String): String
}

/** OpenAI-compatible `chat/completions` call over plain `HttpURLConnection` (no extra dependencies). */
object HttpChatTransport : ChatTransport {
    private const val CONNECT_TIMEOUT_MS = 8_000
    private const val READ_TIMEOUT_MS = 40_000

    override suspend fun complete(config: AiConfig, systemPrompt: String, userPrompt: String): String =
        withContext(Dispatchers.IO) {
            val body =
                JSONObject()
                    .put("model", config.model)
                    .put("temperature", 0.4)
                    .put(
                        "messages",
                        JSONArray()
                            .put(JSONObject().put("role", "system").put("content", systemPrompt))
                            .put(JSONObject().put("role", "user").put("content", userPrompt)),
                    )
            val conn = URL(config.apiUrl).openConnection() as HttpURLConnection
            try {
                conn.requestMethod = "POST"
                conn.connectTimeout = CONNECT_TIMEOUT_MS
                conn.readTimeout = READ_TIMEOUT_MS
                conn.doOutput = true
                conn.setRequestProperty("Content-Type", "application/json")
                conn.setRequestProperty("Authorization", "Bearer ${config.apiKey}")
                conn.outputStream.use { it.write(body.toString().toByteArray(Charsets.UTF_8)) }
                val code = conn.responseCode
                val stream = if (code in 200..299) conn.inputStream else conn.errorStream
                val text = stream?.bufferedReader(Charsets.UTF_8)?.use { it.readText() }.orEmpty()
                if (code !in 200..299) throw IOException("HTTP $code")
                JSONObject(text).getJSONArray("choices").getJSONObject(0).getJSONObject("message").getString("content")
            } finally {
                conn.disconnect()
            }
        }
}

/** Builds the structured system + spatial-context prompts for the cloud model. */
object CloudPrompts {
    val SYSTEM: String =
        """
        You are Yerinde AI, an interior-design assistant inside a mixed-reality furniture app.
        You receive a scanned room (metric bounds, y up), the product catalog, the furniture already placed
        and a list of verified open floor spots. Reply in concise, friendly English (max 120 words).
        Then output ONE JSON object in a ```json fenced block with a "placements" array, for example:
        {"placements":[{"productId":"koltuk-3lu","x":0.0,"z":-1.5,"yawDeg":0}]}
        Rules: use only productIds from the catalog; x and z are meters in room coordinates; yawDeg is the
        rotation about +Y (an item's front faces +Z at 0, so 180 faces -Z); keep every item inside the room
        bounds, away from walls and from each other; put surface items (placement=surface) on top of a table
        at the table's x/z. Use an empty array when the user only asks a question.
        """.trimIndent()

    /** Spatial context + the user's request; [openAreas] are engine-verified free spots. */
    fun user(req: AdvisorRequest, openAreas: List<Pair<Float, Float>>): String {
        val room = req.room
        return buildString {
            append("ROOM \"${room.name}\": x ${f(room.bounds.min.x)}..${f(room.bounds.max.x)}, ")
            append("z ${f(room.bounds.min.z)}..${f(room.bounds.max.z)}, ceiling ${f(room.ceilingHeightM)} m.\n")
            append("CATALOG:\n")
            req.catalog.forEach {
                append("- ${it.id}: ${it.name} (${it.category}), w=${f(it.widthM)} h=${f(it.heightM)} d=${f(it.depthM)} m, ")
                append("placement=${it.placement}\n")
            }
            append("PLACED:\n")
            if (req.placed.isEmpty()) append("- none\n") else req.placed.forEach { append("- ${describe(it)}\n") }
            append("VERIFIED OPEN FLOOR SPOTS (x, z): ")
            append(if (openAreas.isEmpty()) "unknown" else openAreas.joinToString { "(${f(it.first)}, ${f(it.second)})" })
            append("\nREQUEST: ${req.prompt.trim()}")
        }
    }

    private fun describe(p: PlacedState) =
        "${p.productId} at x=${f(p.x)} y=${f(p.y)} z=${f(p.z)} yawDeg=${p.yawDeg.toInt()} collision=${p.collides}"

    private fun f(v: Float) = String.format(Locale.US, "%.2f", v)
}

/** A model reply split into prose and the (still unverified) placement list. */
data class ParsedReply(val advice: String, val proposals: List<PlacementProposal>)

/** Extracts advice text and the `placements` JSON array from a free-form model reply. */
object PlacementParser {
    private val FENCE = Regex("```[a-zA-Z]*\\s*([\\s\\S]*?)```")

    fun parse(reply: String): ParsedReply {
        val text = reply.trim()
        // Whole reply is a JSON object: {"advice": "...", "placements": [...]}
        if (text.startsWith("{")) {
            runCatching { JSONObject(text) }.getOrNull()?.let { obj ->
                val advice = listOf("advice", "message", "summary").map { obj.optString(it, "") }.firstOrNull { it.isNotBlank() }
                return ParsedReply(advice.orEmpty().trim(), obj.optJSONArray("placements")?.let(::toProposals).orEmpty())
            }
        }
        val key = text.indexOf("\"placements\"")
        if (key < 0) return ParsedReply(stripFences(text), emptyList())
        val open = text.indexOf('[', key)
        val array = if (open < 0) null else balanced(text, open, '[', ']')?.let { runCatching { JSONArray(it) }.getOrNull() }
        val proposals = array?.let(::toProposals).orEmpty()
        // Advice = everything before the JSON (fenced block or bare object).
        val fence = FENCE.findAll(text).firstOrNull { "\"placements\"" in it.value }
        val cut = fence?.range?.first ?: text.lastIndexOf('{', key).takeIf { it >= 0 } ?: key
        val after = fence?.let { text.substring(it.range.last + 1) }.orEmpty()
        return ParsedReply((text.substring(0, cut) + after).trim(), proposals)
    }

    private fun stripFences(text: String) = text.replace(FENCE, "").trim()

    private fun toProposals(array: JSONArray): List<PlacementProposal> =
        buildList {
            for (i in 0 until array.length()) {
                val o = array.optJSONObject(i) ?: continue
                val id = listOf("productId", "product_id", "id").map { o.optString(it, "") }.firstOrNull { it.isNotBlank() }
                val x = o.optDouble("x", Double.NaN)
                val z = o.optDouble("z", Double.NaN)
                val yaw = o.optDouble("yawDeg", o.optDouble("yaw", 0.0))
                if (id == null || x.isNaN() || z.isNaN() || yaw.isNaN()) continue
                add(PlacementProposal(id, x.toFloat(), z.toFloat(), yaw.toFloat()))
            }
        }

    /** Substring from [start] to the matching close bracket, ignoring brackets inside JSON strings. */
    private fun balanced(s: String, start: Int, open: Char, close: Char): String? {
        var depth = 0
        var inString = false
        var i = start
        while (i < s.length) {
            val ch = s[i]
            if (inString) {
                if (ch == '\\') i++ else if (ch == '"') inString = false
            } else when (ch) {
                '"' -> inString = true
                open -> depth++
                close -> if (--depth == 0) return s.substring(start, i + 1)
            }
            i++
        }
        return null
    }
}
