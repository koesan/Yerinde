package com.example.spaceprogramhello.ai

import android.util.Log
import com.example.spaceprogramhello.spatial.OccupancyCollisionEngine
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

/**
 * Spatial decoration advisor with two execution modes:
 * - **Cloud LLM** when [AiConfig.cloudEnabled]: the room, catalog and placed items go to an
 *   OpenAI-compatible endpoint, and the returned `placements` are re-verified here;
 * - **Local Spatial AI** otherwise, or when the network call fails: [LocalSpatialAdvisor].
 *
 * Every proposal that reaches the caller has passed [PlacementValidator] (engine collision test,
 * room bounds, overlap with placed furniture), so it can be placed as-is.
 */
class DecorationAdvisor(
    private val config: AiConfig = AiConfig.fromBuildConfig(),
    private val transport: ChatTransport = HttpChatTransport,
    private val local: LocalSpatialAdvisor = LocalSpatialAdvisor(),
) {
    /** The mode a question will normally run in (cloud answers can still fall back to local). */
    val mode: AdvisorMode get() = if (config.cloudEnabled) AdvisorMode.CLOUD else AdvisorMode.LOCAL

    /** Answers [req]; heavy scanning runs on [Dispatchers.Default]. Never throws except on cancellation. */
    suspend fun advise(req: AdvisorRequest): AdvisorResult =
        withContext(Dispatchers.Default) {
            if (!config.cloudEnabled || req.engine == null) return@withContext local.advise(req)
            try {
                askCloud(req, req.engine)
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.w(TAG, "Cloud advisor failed, using local spatial AI: ${e.javaClass.simpleName}")
                local.advise(req).copy(note = "Cloud LLM unavailable (${e.javaClass.simpleName}) — answered offline.")
            }
        }

    private suspend fun askCloud(req: AdvisorRequest, engine: OccupancyCollisionEngine): AdvisorResult {
        val scan = FloorScan(req.room, engine, req.catalog, req.placed)
        val reply = transport.complete(config, CloudPrompts.SYSTEM, CloudPrompts.user(req, scan.widestOpenAreas(OPEN_AREA_HINTS)))
        val parsed = PlacementParser.parse(reply)
        val verified = PlacementValidator(req.room, engine, req.catalog, req.placed).validate(parsed.proposals)
        val advice = parsed.advice.ifBlank { reply.trim() }
        val note =
            if (parsed.proposals.isEmpty()) {
                null
            } else {
                "Verified ${verified.accepted.size} of ${parsed.proposals.size} placements" +
                    (if (verified.snapped > 0) ", ${verified.snapped} snapped to free spots" else "") +
                    (if (verified.dropped > 0) ", ${verified.dropped} dropped (no free spot)" else "") + "."
            }
        return AdvisorResult(advice, verified.accepted, AdvisorMode.CLOUD, note)
    }

    private companion object {
        const val TAG = "YerindeAI"
        const val OPEN_AREA_HINTS = 6
    }
}
