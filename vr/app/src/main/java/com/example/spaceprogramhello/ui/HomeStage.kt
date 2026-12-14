package com.example.spaceprogramhello.ui

import android.util.Log
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import com.example.spaceprogramhello.ai.AdvisorRequest
import com.example.spaceprogramhello.ai.DecorationAdvisor
import com.example.spaceprogramhello.ai.PlacementProposal
import com.example.spaceprogramhello.ai.PlacementValidator
import com.example.spaceprogramhello.ai.ProposalPlacer
import com.example.spaceprogramhello.data.OccupancyGrid
import com.example.spaceprogramhello.data.Product
import com.example.spaceprogramhello.data.ProductCatalog
import com.example.spaceprogramhello.data.ProductVariant
import com.example.spaceprogramhello.data.RoomInfo
import com.example.spaceprogramhello.data.RoomRepository
import com.example.spaceprogramhello.data.YerindeClient
import com.example.spaceprogramhello.spatial.Fit
import com.example.spaceprogramhello.spatial.FurnitureScene
import com.example.spaceprogramhello.spatial.LiveRoomObstacleSnapshot
import com.example.spaceprogramhello.spatial.LiveRoomObstacleSource
import com.example.spaceprogramhello.spatial.PlacedItem
import com.example.spaceprogramhello.spatial.RoomLayer
import com.example.spaceprogramhello.spatial.SceneHost
import com.pico.spatial.core.ecs.Entity
import com.pico.spatial.core.ecs.TransformComponent
import com.pico.spatial.ui.design.PicoTheme
import com.pico.spatial.ui.foundation.content.SpatialView
import com.pico.spatial.ui.foundation.gesture.TargetEntity
import com.pico.spatial.ui.foundation.gesture.detectSpatialDragGesture
import com.pico.spatial.ui.foundation.gesture.detectSpatialTapGesture
import com.pico.spatial.ui.platform.LengthUnit
import com.pico.spatial.ui.platform.LocalPhysicalLengthConverter
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch

private const val TAG = "YerindeCatalog"
private const val CATALOG_PANEL_ID = "spatial-catalog"
private const val SUMMARY_PANEL_ID = "room-summary"
private const val AI_PANEL_ID = "assistant-orb"
private const val ITEM_ACTIONS_ID = "item-actions"
private const val ROTATE_STEP_DEG = 45.0

private fun yaw(degrees: Double) = Math.toRadians(degrees).toFloat()

/**
 * Primary 360° VR spatial stage:
 * - Static identity `worldRoot` entity owns all placed furniture and the optional 3D room scan so
 *   every piece stays rock-solid in true 3D world space from every viewing angle.
 * - Front-center welcoming AI Room Designer on startup that smoothly auto-docks to the right arc
 *   once the user begins placing furniture or taps Dock to Side.
 * - Sleek single-plane translucent glass Catalog Panel on the left arc with category filters and
 *   universal product link import (IKEA, Amazon, and general furniture sites).
 * - Contextual floating glass toolbar directly above the selected furniture item with color/material
 *   swatches, Rotate +45°, Height adjustment, dimensions, and individual Delete.
 * - Top peripheral room bar with dimensions, item count, and expandable price summary.
 */
@Composable
fun HomeStage() {
    val context = LocalContext.current
    val density = LocalDensity.current
    val converter = LocalPhysicalLengthConverter.current
    val scope = rememberCoroutineScope()

    val products = remember {
        runCatching { ProductCatalog.load(context) }
            .onFailure { Log.e(TAG, "Failed to read products.json", it) }
            .getOrDefault(emptyList())
    }
    val worldRoot = remember { Entity() }
    val host = remember { SceneHost() }
    val scene = remember { FurnitureScene(host) }
    val scanRoom = remember { RoomLayer(host) }
    val roomAccess = rememberRoomAccess()
    val liveRoom = remember { LiveRoomObstacleSource() }
    var roomInfo by remember { mutableStateOf<RoomInfo?>(null) }
    val roomGrid = remember { arrayOfNulls<OccupancyGrid>(1) }
    val advisor = remember { DecorationAdvisor() }
    val placer = remember { ProposalPlacer(scene, products) }

    // Standing view centers near x = -0.50; panels curve comfortably around the user without overlapping.
    val aiWelcomePose = remember { PanelPose(-0.48f, 1.32f, -1.46f) }
    val aiDockedPose = remember { PanelPose(0.46f, 1.32f, -1.50f) }
    val aiWelcomeYaw = 0f
    val aiDockedYaw = remember { yaw(-24.0) }

    val catalogMotion = remember { PanelMotion(PanelPose(-1.38f, 1.30f, -1.48f), yaw(24.0), displayScale = 0.84f) }
    val summaryMotion = remember { PanelMotion(PanelPose(-0.48f, 1.94f, -1.62f), 0f, displayScale = 0.88f) }
    val advisorMotion = remember { PanelMotion(aiWelcomePose, aiWelcomeYaw, displayScale = 0.88f) }
    val modules = remember { listOf(catalogMotion, summaryMotion, advisorMotion) }
    val itemActions = remember { ItemActionsAnchor() }

    LaunchedEffect(modules) { modules.forEach { motion -> launch { motion.animate() } } }
    FollowSelection(itemActions, scene.active)

    DisposableEffect(worldRoot) {
        onDispose {
            scene.clear()
            worldRoot.destroy()
        }
    }

    var status by remember { mutableStateOf<String?>(null) }
    var fit by remember { mutableStateOf<Fit?>(null) }
    var activeElevationM by remember { mutableFloatStateOf(0f) }
    var scanOn by remember { mutableStateOf(false) }
    var scanNote by remember { mutableStateOf<String?>(null) }
    var roomMapped by remember { mutableStateOf(false) }
    var importStatus by remember { mutableStateOf<String?>(null) }
    var importBusy by remember { mutableStateOf(false) }
    var importedCatalog by remember { mutableStateOf<Map<String, YerindeClient.ImportedProduct>>(emptyMap()) }
    val catalogEntries = remember(products, importedCatalog) {
        products.map { CatalogEntry(it) } + importedCatalog.values.map { CatalogEntry(it.product, it) }
    }
    val bundledModels = remember(products) { products.map { it.id to it.model }.toSet() }
    var variantJob by remember { mutableStateOf<Job?>(null) }
    var variantTarget by remember { mutableStateOf<PlacedItem?>(null) }
    var variantStatus by remember { mutableStateOf<String?>(null) }

    var aiResponse by remember { mutableStateOf<String?>(null) }
    var aiNote by remember { mutableStateOf<String?>(null) }
    var aiProposals by remember { mutableStateOf<List<PlacementProposal>>(emptyList()) }
    var aiBusy by remember { mutableStateOf(false) }
    var aiDocked by rememberSaveable { mutableStateOf(false) }
    var catalogOpen by rememberSaveable { mutableStateOf(true) }

    // Smoothly transition the AI Room Designer between front-center welcome and right-side dock.
    LaunchedEffect(aiDocked) {
        if (aiDocked) {
            advisorMotion.transitionTo(aiDockedPose, aiDockedYaw)
        } else {
            advisorMotion.transitionTo(aiWelcomePose, aiWelcomeYaw)
        }
    }

    // Keep elevation readout synchronized with the currently active item.
    LaunchedEffect(scene.active) {
        activeElevationM = scene.active?.elevationOffsetM ?: 0f
    }

    // The attachment renderer's maximum surface on the emulator is 1440 pixels per axis.
    fun panelSize(width: Int, height: Int) = with(density) {
        IntSize(width.dp.roundToPx().coerceAtMost(1440), height.dp.roundToPx().coerceAtMost(1440))
    }

    fun refreshRoomCollision() {
        scene.attachEngine(scanRoom.collisionEngine(roomGrid[0]))
        fit = scene.active?.let(scene::fitOf)
        roomMapped = scene.engine != null || liveRoom.snapshots.value.hasGeometry
        aiProposals = emptyList()
    }

    LaunchedEffect(liveRoom, roomAccess.allowed) {
        if (!roomAccess.allowed) {
            scene.attachLiveRoom(LiveRoomObstacleSnapshot.EMPTY)
            roomMapped = scene.engine != null
            fit = scene.active?.let(scene::fitOf)
            return@LaunchedEffect
        }
        launch { liveRoom.track() }
        liveRoom.snapshots.collect { snapshot ->
            scene.attachLiveRoom(snapshot)
            roomMapped = scene.engine != null || snapshot.hasGeometry
            fit = scene.active?.let(scene::fitOf)
        }
    }

    // The bundled scan only describes its own visible room; it cannot be projected onto passthrough.
    LaunchedEffect(Unit) {
        try {
            val info = RoomRepository.loadInfo(context)
            roomInfo = info
            val grid = RoomRepository.loadOccupancy(context, info.grid)
            roomGrid[0] = grid
            refreshRoomCollision()
            Log.i(TAG, "Occupancy loaded: ${info.grid.dims}, voxel=${info.grid.voxelSizeM}m")
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            Log.e(TAG, "Room data loading failed", e)
            scanNote = "Room data failed to load: ${e.javaClass.simpleName}"
        }
    }

    /** Shows/hides the scan; the mesh is loaded on first use. */
    fun toggleScan() {
        scanOn = !scanOn
        scanRoom.setVisible(scanOn)
        refreshRoomCollision()
        val info = roomInfo
        if (scanOn && !scanRoom.isLoaded && info != null) {
            scanNote = "Loading 3D room scan…"
            scope.launch {
                try {
                    scanRoom.load(info)
                    refreshRoomCollision()
                    scanNote = null
                } catch (e: CancellationException) {
                    throw e
                } catch (e: Exception) {
                    Log.e(TAG, "Room scan loading failed", e)
                    scanNote = "Scan failed to load: ${e.javaClass.simpleName}"
                }
            }
        }
    }

    fun promoteWhenReady(item: PlacedItem, ticket: YerindeClient.Promotion?) {
        if (ticket == null) return
        val job = scope.launch(start = CoroutineStart.LAZY) {
            try {
                val full = YerindeClient.awaitPromotion(context, ticket) ?: return@launch
                if (importedCatalog[item.product.id]?.promotion == ticket) {
                    importedCatalog = importedCatalog + (item.product.id to full)
                }
                val model = PlacedItem.load(full.product, item.name, full.glbFile)
                if (!scene.replaceFinish(item, model)) {
                    model.entity.destroy()
                } else {
                    if (variantTarget === item) {
                        variantTarget = model
                        variantStatus = null
                    }
                    fit = scene.active?.let(scene::fitOf)
                    activeElevationM = scene.active?.elevationOffsetM ?: 0f
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.w(TAG, "Keeping the preview for ${item.product.id}", e)
            } finally {
                scene.releasePromotion(item.name, coroutineContext[Job])
            }
        }
        scene.trackPromotion(item.name, job)
        job.start()
    }

    suspend fun loadImport(imported: YerindeClient.ImportedProduct, name: String): PlacedItem {
        return try {
            PlacedItem.load(imported.product, name, imported.glbFile)
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            if (imported.glbFile == null) throw e
            Log.w(TAG, "Using category geometry for ${imported.product.id}", e)
            PlacedItem.load(imported.product.copy(model = ""), name)
        }
    }

    fun spawn(product: Product, imported: YerindeClient.ImportedProduct?) {
        status = "Placing ${product.name}…"
        // Automatically dock the front-center AI assistant so the room center opens up.
        if (!aiDocked) aiDocked = true
        val generation = scene.placementGeneration
        scope.launch {
            try {
                val name = scene.nextName(product)
                val item = if (imported == null) PlacedItem.load(product, name) else loadImport(imported, name)
                if (scene.placementGeneration != generation) {
                    item.entity.destroy()
                    return@launch
                }
                fit = scene.add(item)
                activeElevationM = item.elevationOffsetM
                promoteWhenReady(item, imported?.promotion)
                status = "Placed ${product.name} (${product.dimensionsCm})"
                Log.i(TAG, "Spawned ${product.id} at (${item.x}, ${item.y}, ${item.z}) fit=$fit")
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.e(TAG, "Failed to load ${product.assetUri}", e)
                status = "Could not place ${product.name} — please try again."
            }
        }
    }

    /** Places the first usable model, then upgrades a category preview at its latest pose. */
    fun importFromUrl(url: String) {
        if (importBusy) return
        importBusy = true
        importStatus = "Connecting to Yerinde…"
        if (!aiDocked) aiDocked = true
        val generation = scene.placementGeneration
        val started = android.os.SystemClock.elapsedRealtime()
        scope.launch {
            try {
                val imported =
                    YerindeClient.importFromUrl(context, url) { stage ->
                        importStatus = stage
                    }
                val product = imported.product
                importStatus = "Placing ${product.name} in the room…"
                val item = loadImport(imported, scene.nextName(product))
                if (scene.placementGeneration != generation) {
                    item.entity.destroy()
                    importStatus = null
                    return@launch
                }
                fit = scene.add(item)
                activeElevationM = item.elevationOffsetM
                val entry = if (item.product.model.isBlank()) imported.copy(product = item.product, glbFile = null) else imported
                importedCatalog = importedCatalog + (product.id to entry)
                promoteWhenReady(item, imported.promotion)
                val modelType = if (item.product.model.isBlank()) "3D category preview" else "3D model"
                status = "Imported ${product.name} (${product.dimensionsCm})"
                importStatus = imported.previewNotice ?: "Added $modelType · ${product.dimensionsCm}"
                Log.i(TAG, "Placed ${product.id} ($modelType) in ${android.os.SystemClock.elapsedRealtime() - started}ms")
            } catch (e: CancellationException) {
                throw e
            } catch (e: YerindeClient.ImportFailure) {
                Log.w(TAG, "Product import failed", e)
                importStatus = e.message
            } catch (e: Exception) {
                Log.e(TAG, "Could not load or place the imported product", e)
                importStatus = "The product could not be added to the room. Please try again."
            } finally {
                importBusy = false
            }
        }
    }

    fun rotateActive() {
        val item = scene.active ?: return
        fit = scene.rotateBy(item, Math.toRadians(ROTATE_STEP_DEG).toFloat())
        status = "Rotated +45°: ${item.product.name}"
    }

    fun adjustActiveHeight(deltaM: Float) {
        val item = scene.active ?: return
        fit = scene.adjustElevation(item, deltaM)
        activeElevationM = item.elevationOffsetM
    }

    fun resetActiveHeight() {
        val item = scene.active ?: return
        fit = scene.resetElevation(item)
        activeElevationM = item.elevationOffsetM
    }

    fun selectVariant(variant: ProductVariant) {
        val original = scene.active ?: return
        if (variant.selected || variantJob?.isActive == true) return
        val ticket = scene.beginFinishRequest(original) ?: return
        variantTarget = original
        variantStatus = "Loading ${variant.name}…"
        variantJob = scope.launch {
            val request = coroutineContext[Job]
            try {
                val finish = YerindeClient.FinishSelection(variant, original.product.variants)
                val imported = YerindeClient.importFromUrl(context, variant.url, finish) { stage ->
                    variantStatus = "${variant.name}: $stage"
                }
                val replacement = loadImport(imported, original.name)
                val latest = scene.targetFor(ticket)
                if (latest == null || !scene.replaceFinish(latest, replacement)) {
                    replacement.entity.destroy()
                    return@launch
                }
                scene.cancelPromotion(original.name)
                fit = scene.active?.let(scene::fitOf)
                activeElevationM = replacement.elevationOffsetM
                variantTarget = replacement
                variantStatus = if (replacement.product.model.isBlank()) "${variant.name} · Preview" else null
                promoteWhenReady(replacement, imported.promotion)
                status = "Applied finish: ${variant.name}"
                Log.i(TAG, "Applied ${replacement.product.id} at (${replacement.x}, ${replacement.y}, ${replacement.z}), yaw=${replacement.yaw}")
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.w(TAG, "Could not apply finish ${variant.sku ?: variant.name}", e)
                variantStatus = "Could not load ${variant.name}. Keeping previous finish."
            } finally {
                scene.endFinishRequest(ticket)
                if (variantJob === request) variantJob = null
            }
        }
    }

    fun cancelVariant() {
        variantJob?.cancel()
        variantJob = null
        variantTarget = null
        variantStatus = null
    }

    fun deleteActive() {
        val item = scene.active ?: return
        if (variantTarget === item) cancelVariant()
        fit = null
        activeElevationM = 0f
        scope.launch(start = CoroutineStart.UNDISPATCHED) { scene.remove(item) }
    }

    fun clearScene() {
        cancelVariant()
        scene.clear()
        fit = null
        activeElevationM = 0f
        status = "Room cleared."
    }

    /** Asks the advisor (cloud or local); scene state is snapshotted here on the UI thread. */
    fun askAdvisor(prompt: String) {
        if (aiBusy) return
        val info = roomInfo
        if (info == null) {
            aiResponse = "The room scan isn’t ready yet."
            aiNote = null
            aiProposals = emptyList()
            return
        }
        aiBusy = true
        val request = AdvisorRequest(info, scene.engine, products, scene.snapshot(), prompt)
        scope.launch {
            try {
                val result = advisor.advise(request)
                aiResponse = result.advice
                aiNote = result.note
                aiProposals = result.proposals.takeIf { scene.engine === request.engine }.orEmpty()
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.e(TAG, "Advisor failed", e)
                aiResponse = "The advisor ran into a problem (${e.javaClass.simpleName}). Please try again."
                aiNote = null
                aiProposals = emptyList()
            } finally {
                aiBusy = false
            }
        }
    }

    /** Re-verifies the suggestion against the scene as it is now, then spawns it through [FurnitureScene]. */
    fun placeSuggested() {
        val info = roomInfo
        val engine = scene.engine
        if (aiBusy || aiProposals.isEmpty() || info == null || engine == null) return
        if (!aiDocked) aiDocked = true
        aiBusy = true
        val verified = PlacementValidator(info, engine, products, scene.snapshot()).validate(aiProposals).accepted
        scope.launch {
            try {
                val report = placer.place(verified)
                fit = scene.active?.let(scene::fitOf)
                activeElevationM = scene.active?.elevationOffsetM ?: 0f
                status = "AI placed ${report.placed} item(s)."
                aiNote =
                    "Placed ${report.placed} item(s)" +
                        (if (report.blocked > 0) ", ${report.blocked} still colliding" else ", all clear") +
                        (if (report.failed > 0) ", ${report.failed} failed to load" else "") + "."
                aiProposals = emptyList()
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.e(TAG, "Placing AI suggestion failed", e)
                aiNote = "Placement failed: ${e.javaClass.simpleName}"
            } finally {
                aiBusy = false
            }
        }
    }

    SpatialView(
        modifier =
            Modifier.fillMaxSize().pointerInput(context, scene) {
                detectSpatialTapGesture(
                    context = context,
                    targetedToEntity = TargetEntity.any { it.getName().startsWith(FurnitureScene.NAME_PREFIX) },
                ) { tap ->
                    val item = tap.targetEntity?.let(scene::find) ?: return@detectSpatialTapGesture
                    fit = scene.select(item)
                    activeElevationM = item.elevationOffsetM
                }
            }.pointerInput(context, scene, density, converter) {
                detectSpatialDragGesture(
                    context = context,
                    targetedToEntity =
                        TargetEntity.any { it.getName().startsWith(FurnitureScene.NAME_PREFIX) },
                ) { dragValue ->
                    val target = dragValue.targetEntity ?: return@detectSpatialDragGesture
                    val item = scene.find(target) ?: return@detectSpatialDragGesture
                    fun meters(px: Float) =
                        with(density) { converter.dpToLength(px.toDp(), LengthUnit.Meters) }
                    // Only horizontal X/Z of the drag is applied; vertical floor/table height stays locked.
                    fit =
                        scene.dragBy(
                            item,
                            meters(dragValue.dragAmount.x),
                            meters(dragValue.dragAmount.z),
                        )
                    activeElevationM = item.elevationOffsetM
                }
            },
        attachments = {
            AttachmentPanel(id = CATALOG_PANEL_ID, size = panelSize(760, 620)) {
                StagePanel(catalogMotion) {
                    SpatialCatalogPanel(
                        motion = catalogMotion,
                        entries = catalogEntries,
                        status = status,
                        importBusy = importBusy,
                        importStatus = importStatus,
                        expanded = catalogOpen,
                        onToggle = { catalogOpen = !catalogOpen },
                        onPlace = { entry -> spawn(entry.product, entry.imported) },
                        onImport = ::importFromUrl,
                    )
                }
            }
            AttachmentPanel(id = SUMMARY_PANEL_ID, size = panelSize(780, 400)) {
                StagePanel(summaryMotion) {
                    Box(Modifier.fillMaxSize(), contentAlignment = Alignment.TopCenter) {
                        RoomSummaryPanel(
                            motion = summaryMotion,
                            room = roomInfo,
                            products = scene.items.map { it.product },
                            isBundled = { (it.id to it.model) in bundledModels },
                            scanOn = scanOn,
                            scanNote = scanNote,
                            onDetect = roomAccess.request,
                            onToggleScan = ::toggleScan,
                            onTurnStudio = { modules.forEach(PanelMotion::turn) },
                            onClear = ::clearScene,
                        )
                    }
                }
            }
            AttachmentPanel(id = AI_PANEL_ID, size = panelSize(560, 600)) {
                StagePanel(advisorMotion) {
                    AiAssistantPanel(
                        motion = advisorMotion,
                        docked = aiDocked,
                        response = aiResponse,
                        note = aiNote,
                        busy = aiBusy,
                        proposalCount = aiProposals.size,
                        onAsk = ::askAdvisor,
                        onPlace = ::placeSuggested,
                        onToggleDock = { aiDocked = !aiDocked },
                    )
                }
            }
            AttachmentPanel(id = ITEM_ACTIONS_ID, size = panelSize(660, 290)) {
                PicoTheme {
                    Box(Modifier.fillMaxSize(), contentAlignment = Alignment.BottomCenter) {
                        ItemActions(
                            item = scene.active,
                            roomMapped = roomMapped,
                            fit = fit,
                            elevationOffsetM = activeElevationM,
                            variantBusy = variantJob?.isActive == true,
                            variantStatus = variantStatus.takeIf { variantTarget === scene.active },
                            onVariant = ::selectVariant,
                            onRotate = ::rotateActive,
                            onRaise = { adjustActiveHeight(FurnitureScene.ELEVATION_STEP_M) },
                            onLower = { adjustActiveHeight(-FurnitureScene.ELEVATION_STEP_M) },
                            onResetHeight = ::resetActiveHeight,
                            onDelete = ::deleteActive,
                        )
                    }
                }
            }
        },
        initial = { content, attachments ->
            // Bind all placed furniture & scanned room geometry strictly to a static identity world root.
            content.addEntity(worldRoot)
            host.bindWorldRoot(worldRoot)

            mapOf(
                CATALOG_PANEL_ID to catalogMotion,
                SUMMARY_PANEL_ID to summaryMotion,
                AI_PANEL_ID to advisorMotion,
            ).forEach { (id, motion) ->
                attachments.entity(id)?.let { panel ->
                    motion.bind(panel.components[TransformComponent::class.java])
                    content.addEntity(panel)
                }
            }
            attachments.entity(ITEM_ACTIONS_ID)?.let { panel ->
                itemActions.bind(panel)
                content.addEntity(panel)
            }
        },
    )
}
