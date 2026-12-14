package com.example.spaceprogramhello.ai

import com.example.spaceprogramhello.BuildConfig
import com.example.spaceprogramhello.data.Product
import com.example.spaceprogramhello.data.RoomInfo
import com.example.spaceprogramhello.spatial.OccupancyCollisionEngine
import com.example.spaceprogramhello.spatial.PlacedState

/** Which engine produced an answer; [label] is shown in the panel badge. */
enum class AdvisorMode(val label: String) {
    CLOUD("Cloud LLM"),
    LOCAL("Local Spatial AI"),
}

/**
 * Optional cloud settings. [apiKey] comes from `local.properties` via `BuildConfig` and is blank by
 * default, which keeps the advisor fully offline. Blank [apiUrl]/[model] fall back to OpenAI defaults.
 */
data class AiConfig(val apiKey: String, val apiUrl: String, val model: String) {
    val cloudEnabled: Boolean get() = apiKey.isNotBlank()

    companion object {
        const val DEFAULT_URL = "https://api.openai.com/v1/chat/completions"
        const val DEFAULT_MODEL = "gpt-4o-mini"

        fun of(apiKey: String, apiUrl: String, model: String) =
            AiConfig(
                apiKey = apiKey.trim(),
                apiUrl = apiUrl.trim().ifEmpty { DEFAULT_URL },
                model = model.trim().ifEmpty { DEFAULT_MODEL },
            )

        fun fromBuildConfig() = of(BuildConfig.AI_API_KEY, BuildConfig.AI_API_URL, BuildConfig.AI_MODEL)
    }
}

/**
 * One furniture placement, in room coordinates (meters; [yawDeg] about +Y, item front faces +Z at 0).
 * [y] and [onTopOf] (id of the supporting table) are filled in by [PlacementValidator]; the cloud
 * model only has to provide `productId`, `x`, `z` and `yawDeg`.
 */
data class PlacementProposal(
    val productId: String,
    val x: Float,
    val z: Float,
    val yawDeg: Float,
    val y: Float = 0f,
    val onTopOf: String? = null,
)

/** Everything the advisor reasons over for one question. [engine] is null until the grid has loaded. */
class AdvisorRequest(
    val room: RoomInfo,
    val engine: OccupancyCollisionEngine?,
    val catalog: List<Product>,
    val placed: List<PlacedState>,
    val prompt: String,
)

/** English [advice] plus placements that were all verified against the room; [note] flags fallbacks. */
data class AdvisorResult(
    val advice: String,
    val proposals: List<PlacementProposal>,
    val mode: AdvisorMode,
    val note: String? = null,
)
