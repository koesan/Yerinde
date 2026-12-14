package com.example.spaceprogramhello.ai

import android.util.Log
import com.example.spaceprogramhello.data.Product
import com.example.spaceprogramhello.spatial.Fit
import com.example.spaceprogramhello.spatial.FurnitureScene
import com.example.spaceprogramhello.spatial.PlacedItem
import kotlinx.coroutines.CancellationException

/** How a batch placement went. */
data class PlacementReport(val placed: Int, val blocked: Int, val failed: Int)

/**
 * Spawns verified [PlacementProposal]s into the [FurnitureScene]. Models load through
 * [PlacedItem.load] (so `EmulatorSafeMaterials` is always applied) and are positioned with
 * [FurnitureScene.addAt]; surface items follow their table if the table had to move slightly.
 */
class ProposalPlacer(private val scene: FurnitureScene, private val catalog: List<Product>) {
    /** Must be called from the main/UI coroutine, like any other entity creation. */
    suspend fun place(proposals: List<PlacementProposal>): PlacementReport {
        val generation = scene.placementGeneration
        val byId = catalog.associateBy { it.id }
        val batch = mutableListOf<PlacedItem>()
        val tables = HashMap<String, Pair<PlacementProposal, PlacedItem>>() // product id -> (proposal, item)
        var failed = 0
        // Tables first, so surface items can snap onto them.
        for (p in proposals.sortedBy { byId[it.productId]?.isSurfaceItem == true }) {
            val product = byId[p.productId]
            if (product == null) {
                failed++
                continue
            }
            try {
                val item = PlacedItem.load(product, scene.nextName(product))
                if (scene.placementGeneration != generation) {
                    item.entity.destroy()
                    return PlacementReport(placed = 0, blocked = 0, failed = 0)
                }
                var x = p.x
                var z = p.z
                p.onTopOf?.let { id -> tables[id] }?.let { (tableProposal, tableItem) ->
                    x = tableItem.x + (p.x - tableProposal.x)
                    z = tableItem.z + (p.z - tableProposal.z)
                }
                scene.addAt(item, x, z, Math.toRadians(p.yawDeg.toDouble()).toFloat())
                batch += item
                if (product.isTable) tables[product.id] = p to item
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.e(TAG, "Failed to place ${p.productId}", e)
                failed++
            }
        }
        scene.showFits(batch)
        val blocked = batch.count { scene.fitOf(it) == Fit.BLOCKED }
        return PlacementReport(placed = batch.size, blocked = blocked, failed = failed)
    }

    private companion object {
        const val TAG = "YerindeAI"
    }
}
