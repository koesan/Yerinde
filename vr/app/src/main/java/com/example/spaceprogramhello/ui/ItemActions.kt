package com.example.spaceprogramhello.ui

import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.withFrameNanos
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.example.spaceprogramhello.data.ProductVariant
import com.example.spaceprogramhello.spatial.Fit
import com.example.spaceprogramhello.spatial.PlacedItem
import com.pico.spatial.core.ecs.Entity
import com.pico.spatial.core.ecs.LookAtComponent
import com.pico.spatial.core.ecs.LookAtForwardDirection
import com.pico.spatial.core.ecs.TransformComponent
import com.pico.spatial.core.math.Vector3
import com.pico.spatial.ui.design.Text
import kotlin.math.abs
import kotlin.math.roundToInt

/**
 * Anchors the contextual floating toolbar directly above the currently selected 3D furniture item
 * in world space and keeps it facing the user.
 */
internal class ItemActionsAnchor {
    private var entity: Entity? = null
    private var lastPosition: Triple<Float, Float, Float>? = null

    fun bind(panel: Entity) {
        entity = panel
        lastPosition = null
        panel.enabled = false
        panel.components[TransformComponent::class.java]?.setScaleVector(
            Vector3(TOOLBAR_SCALE, TOOLBAR_SCALE, TOOLBAR_SCALE),
        )
        val look = LookAtComponent()
        panel.components.set(look)
        look.lookAtForwardDirection = LookAtForwardDirection.POSITIVE_Z
        look.alignLocalUpToWorldUp = true
        look.setViewerAsTarget()
    }

    fun follow(item: PlacedItem?) {
        val panel = entity ?: return
        if (item == null) {
            if (panel.enabled) panel.enabled = false
            lastPosition = null
            return
        }
        val hoverOffset = if (item.product.variants.isNotEmpty()) 0.34f else 0.25f
        val position = Triple(item.x, item.topY + hoverOffset, item.z)
        if (position != lastPosition) {
            panel.components[TransformComponent::class.java]?.setPosition(
                Vector3(position.first, position.second, position.third),
            )
            lastPosition = position
        }
        if (!panel.enabled) panel.enabled = true
    }

    private companion object {
        const val TOOLBAR_SCALE = 0.82f
    }
}

@Composable
internal fun FollowSelection(anchor: ItemActionsAnchor, item: PlacedItem?) {
    LaunchedEffect(anchor, item) {
        anchor.follow(item)
        if (item != null) {
            while (true) withFrameNanos { anchor.follow(item) }
        }
    }
}

/**
 * Contextual translucent glass toolbar floating directly above the selected furniture item.
 * Exposes large circular color/material swatches, Rotate +45°, Height adjustment wired to the
 * floor-snapping and elevation logic, item dimensions, collision fit status, and individual Delete.
 */
@Composable
internal fun ItemActions(
    item: PlacedItem?,
    roomMapped: Boolean,
    fit: Fit?,
    elevationOffsetM: Float,
    variantBusy: Boolean,
    variantStatus: String?,
    onVariant: (ProductVariant) -> Unit,
    onRotate: () -> Unit,
    onRaise: () -> Unit,
    onLower: () -> Unit,
    onResetHeight: () -> Unit,
    onDelete: () -> Unit,
) {
    if (item == null) return
    val product = item.product
    val elevationCm = (elevationOffsetM * 100f).roundToInt()
    val heightLabel = when {
        abs(elevationCm) == 0 -> if (item.supporter != null) "On Table" else "Floor (0 cm)"
        elevationCm > 0 -> "Height +$elevationCm cm"
        else -> "Height $elevationCm cm"
    }

    Column(
        modifier = Glass.panel(Modifier.fillMaxWidth(), layered = true).padding(horizontal = 18.dp, vertical = 14.dp),
        verticalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        // Selected item title, real dimensions, and collision fit badge.
        Row(
            Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(10.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
                Text(
                    text = product.name,
                    color = Glass.TextPrimary,
                    style = Glass.Section,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
                Text(
                    text = "${product.category}  ·  ${product.dimensionsCm}",
                    color = Glass.TextMuted,
                    style = Glass.Detail,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
            }
            when (fit) {
                Fit.CLEAR -> GlassBadge(if (roomMapped) "Fits Here" else "Clear", Glass.FitsFill, Glass.FitsText)
                Fit.BLOCKED -> GlassBadge("Needs Space", Glass.CollisionFill, Glass.CollisionText)
                Fit.UNKNOWN, null -> Unit
            }
        }

        // Large circular color/material finish swatches when the item has variants.
        if (product.variants.isNotEmpty()) {
            Box(Glass.well(Modifier.fillMaxWidth()).padding(horizontal = 12.dp, vertical = 10.dp)) {
                VariantSwatches(
                    variants = product.variants,
                    busy = variantBusy,
                    status = variantStatus,
                    onSelect = onVariant,
                )
            }
        }

        // Primary manipulation controls: Rotate +45°, Height (- / Floor / +), and individual Delete.
        Row(
            Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(8.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            GlassAction(
                label = "Rotate +45°",
                glyph = StudioGlyph.Turn,
                onClick = onRotate,
            )

            Row(
                Glass.well(Modifier.weight(1f).heightIn(min = Glass.Target), Glass.PillShape)
                    .padding(horizontal = 6.dp, vertical = 4.dp),
                horizontalArrangement = Arrangement.spacedBy(6.dp, Alignment.CenterHorizontally),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                GlassAction(
                    label = "−5 cm",
                    onClick = onLower,
                )
                Box(
                    Modifier
                        .weight(1f)
                        .heightIn(min = 42.dp)
                        .clickable(role = Role.Button, onClickLabel = "Snap to floor", onClick = onResetHeight)
                        .padding(horizontal = 6.dp),
                    contentAlignment = Alignment.Center,
                ) {
                    Text(
                        text = heightLabel,
                        color = Glass.TextPrimary,
                        style = Glass.Detail,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                    )
                }
                GlassAction(
                    label = "+5 cm",
                    onClick = onRaise,
                )
            }

            GlassAction(
                label = "Delete",
                danger = true,
                glyph = StudioGlyph.Trash,
                onClick = onDelete,
            )
        }
    }
}
