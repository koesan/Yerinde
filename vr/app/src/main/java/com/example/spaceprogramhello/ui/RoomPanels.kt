package com.example.spaceprogramhello.ui

import androidx.compose.animation.animateContentSize
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.stateDescription
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.example.spaceprogramhello.data.Product
import com.example.spaceprogramhello.data.RoomInfo
import com.pico.spatial.ui.design.Text
import java.util.Locale

private val PRICE_CARD_HEIGHT = 82.dp

private fun meters(value: Float) = String.format(Locale.US, "%.2f", value)

internal fun roomFootprint(room: RoomInfo?): String? = room?.bounds?.let { bounds ->
    "${meters(bounds.max.x - bounds.min.x)} × ${meters(bounds.max.z - bounds.min.z)} m"
}

/**
 * Top peripheral translucent room bar displaying room dimensions, placed item count, live total
 * price summary, clearly labeled spatial controls, and an expandable item breakdown drawer.
 */
@Composable
internal fun RoomSummaryPanel(
    motion: PanelMotion,
    room: RoomInfo?,
    products: List<Product>,
    isBundled: (Product) -> Boolean,
    scanOn: Boolean,
    scanNote: String?,
    onDetect: (() -> Unit)?,
    onToggleScan: () -> Unit,
    onTurnStudio: () -> Unit,
    onClear: () -> Unit,
) {
    var expanded by rememberSaveable { mutableStateOf(false) }
    val pricing = remember(products) { roomPricing(products) }
    val count = if (products.size == 1) "1 item" else "${products.size} items"
    val price = when {
        products.isEmpty() -> "No items yet"
        !pricing.hasKnownPrice -> "Unpriced"
        pricing.totals.size > 1 -> "Multiple currencies"
        else -> formatPrice(pricing.totals.single())
    }
    val measure = roomFootprint(room) ?: "Room Dimensions"
    val ceiling = room?.ceilingHeightM?.takeIf { it > 0f }?.let { "${meters(it)} m ceiling" }

    Column(
        Modifier.fillMaxWidth().padding(horizontal = 4.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        Row(
            Glass.panel(Modifier.fillMaxWidth(), Glass.PillShape)
                .padding(start = 20.dp, end = 10.dp, top = 8.dp, bottom = 8.dp),
            horizontalArrangement = Arrangement.spacedBy(8.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Column(
                Modifier
                    .weight(1f)
                    .clickable(role = Role.Button) { expanded = !expanded }
                    .semantics { stateDescription = if (expanded) "Expanded" else "Collapsed" },
                verticalArrangement = Arrangement.spacedBy(2.dp),
            ) {
                Text(
                    text = listOfNotNull(room?.name ?: "Room", measure).joinToString("  ·  "),
                    color = Glass.TextPrimary,
                    style = Glass.Label,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
                Text(
                    text = listOfNotNull(ceiling, count, price).joinToString("  ·  "),
                    color = Glass.TextMuted,
                    style = Glass.Detail,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
            }

            if (onDetect != null) {
                GlassAction(
                    label = "Detect Room",
                    glyph = StudioGlyph.Detect,
                    onClick = onDetect,
                )
            }
            GlassAction(
                label = if (scanOn) "Hide Scan" else "3D Scan",
                primary = scanOn,
                glyph = StudioGlyph.Scan,
                onClick = onToggleScan,
            )
            GlassAction(
                label = "Turn View",
                glyph = StudioGlyph.Turn,
                onClick = onTurnStudio,
            )
            GlassAction(
                label = if (expanded) "Hide Summary" else "Room Summary",
                onClick = { expanded = !expanded },
            )
        }

        if (!scanNote.isNullOrBlank()) {
            Box(Glass.chip(Modifier, Glass.PillShape).padding(horizontal = 16.dp, vertical = 6.dp)) {
                StudioNote(scanNote)
            }
        }

        Column(Modifier.fillMaxWidth().animateContentSize(), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            if (expanded) {
                Column(
                    Glass.panel(Modifier.fillMaxWidth()).padding(16.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    if (products.isEmpty()) {
                        StudioNote("No furniture placed yet. Choose a piece from the catalog to start designing.")
                    } else {
                        Column(
                            Modifier.heightIn(max = 188.dp).verticalScroll(rememberScrollState()),
                            verticalArrangement = Arrangement.spacedBy(8.dp),
                        ) {
                            products.asReversed().forEach { PriceCard(it, isBundled(it)) }
                        }
                        if (pricing.totals.size > 1 || pricing.unpricedCount > 0) {
                            Column(Glass.well(Modifier.fillMaxWidth(), Glass.PillShape).padding(horizontal = 14.dp, vertical = 6.dp)) {
                                if (pricing.totals.size > 1) {
                                    Text(
                                        "Totals: ${pricing.totals.joinToString("  ·  ", transform = ::formatPrice)}",
                                        color = Glass.TextPrimary,
                                        style = Glass.Detail,
                                    )
                                }
                                if (pricing.unpricedCount > 0) {
                                    StudioNote("${pricing.unpricedCount} item(s) without a listed price")
                                }
                            }
                        }
                        Row(
                            Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            Text(
                                text = "Estimated Total: $price",
                                color = Glass.TextPrimary,
                                style = Glass.Label,
                            )
                            GlassAction(
                                label = "Clear Room",
                                danger = true,
                                glyph = StudioGlyph.Trash,
                                onClick = onClear,
                            )
                        }
                    }
                }
            }
        }

        ModuleHandles(motion, "room summary")
    }
}

@Composable
private fun PriceCard(product: Product, bundled: Boolean, modifier: Modifier = Modifier) {
    Row(
        Glass.well(modifier.fillMaxWidth().height(PRICE_CARD_HEIGHT)).padding(horizontal = 12.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        ProductThumbnail(product, bundled, Modifier.size(58.dp))
        Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
            Text(product.name, color = Glass.TextPrimary, style = Glass.Label, maxLines = 1, overflow = TextOverflow.Ellipsis)
            val source = product.retailerHost ?: if (bundled) "Studio Catalog" else "Imported"
            Text(
                "${product.category}  ·  ${product.dimensionsCm}  ·  $source",
                color = Glass.TextMuted,
                style = Glass.Detail,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
            )
        }
        Text(
            product.listedPrice?.let(::formatPrice) ?: "No price",
            color = Glass.TextPrimary,
            style = Glass.Label,
            maxLines = 1,
        )
    }
}
