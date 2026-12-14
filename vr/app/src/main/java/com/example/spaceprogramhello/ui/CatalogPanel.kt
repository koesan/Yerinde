package com.example.spaceprogramhello.ui

import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.selection.selectableGroup
import androidx.compose.foundation.verticalScroll
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.platform.LocalSoftwareKeyboardController
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.example.spaceprogramhello.data.Product
import com.example.spaceprogramhello.data.YerindeClient
import com.pico.spatial.ui.design.Text

internal data class CatalogEntry(
    val product: Product,
    val imported: YerindeClient.ImportedProduct? = null,
) {
    val bundled: Boolean get() = imported == null
}

/**
 * Single-plane translucent visionOS spatial catalog panel (modeled after the "Get inspired" layout).
 *
 * Replaces overlapping stacked cards with clean category filter pills, a universal product link
 * importer (IKEA, Amazon, and general furniture sites), a clear 2-column translucent card grid,
 * and a one-tap Hide/Open Catalog toggle.
 */
@Composable
internal fun SpatialCatalogPanel(
    motion: PanelMotion,
    entries: List<CatalogEntry>,
    status: String?,
    importBusy: Boolean,
    importStatus: String?,
    expanded: Boolean,
    onToggle: () -> Unit,
    onPlace: (CatalogEntry) -> Unit,
    onImport: (String) -> Unit,
) {
    var selectedCategory by rememberSaveable { mutableStateOf("All") }
    var url by rememberSaveable { mutableStateOf("") }
    val keyboard = LocalSoftwareKeyboardController.current
    val focus = LocalFocusManager.current

    val categories = remember(entries) {
        buildList {
            add("All")
            entries.map { it.product.category }.distinct().forEach { add(it) }
            if (entries.any { !it.bundled } && "Imported" !in this) add("Imported")
        }
    }
    val activeCategory = if (selectedCategory in categories) selectedCategory else "All"
    val filtered = remember(entries, activeCategory) {
        when (activeCategory) {
            "All" -> entries
            "Imported" -> entries.filter { !it.bundled }
            else -> entries.filter { it.product.category == activeCategory }
        }
    }

    Column(
        Modifier.fillMaxSize().padding(horizontal = 4.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        if (!expanded) {
            Box(Modifier.weight(1f).fillMaxWidth(), contentAlignment = Alignment.TopStart) {
                Row(
                    Glass.panel(Modifier, Glass.PillShape)
                        .clickable(role = Role.Button, onClick = onToggle)
                        .padding(horizontal = 20.dp, vertical = 12.dp),
                    horizontalArrangement = Arrangement.spacedBy(12.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    StudioIcon(StudioGlyph.Dock, color = Glass.TextPrimary)
                    Column {
                        Text("Open Catalog", color = Glass.TextPrimary, style = Glass.Label, maxLines = 1)
                        Text(
                            "${entries.size} furniture pieces",
                            color = Glass.TextMuted,
                            style = Glass.Detail,
                            maxLines = 1,
                        )
                    }
                }
            }
            ModuleHandles(motion, "furniture catalog")
            return@Column
        }

        Column(
            Glass.panel(Modifier.weight(1f).fillMaxWidth()).padding(horizontal = 20.dp, vertical = 18.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            // Header row with self-explanatory title, subtitle, and Hide Catalog toggle.
            Row(
                Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
                    Text(
                        text = "Furniture Catalog",
                        modifier = Modifier.semantics { heading() },
                        color = Glass.TextPrimary,
                        style = Glass.Title,
                        maxLines = 1,
                    )
                    Text(
                        text = "Choose a piece to place in your room or import any product link",
                        color = Glass.TextMuted,
                        style = Glass.Detail,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                    )
                }
                Spacer(Modifier.size(12.dp))
                GlassAction(
                    label = "Hide Catalog",
                    glyph = StudioGlyph.Dock,
                    onClick = onToggle,
                )
            }

            // Category filter pills ("All" active in luminous frost, others soft smoky glass).
            LazyRow(
                modifier = Modifier.fillMaxWidth().selectableGroup(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                items(categories, key = { it }) { category ->
                    val chosen = category == activeCategory
                    val pillModifier = if (chosen) {
                        Glass.accent(Modifier.heightIn(min = 42.dp))
                    } else {
                        Glass.card(Modifier.heightIn(min = 42.dp), Glass.PillShape, hover = true)
                    }
                    Box(
                        modifier = pillModifier
                            .selectable(selected = chosen, role = Role.Tab) { selectedCategory = category }
                            .padding(horizontal = 16.dp, vertical = 8.dp),
                        contentAlignment = Alignment.Center,
                    ) {
                        Text(
                            text = category,
                            color = if (chosen) Glass.Ink else Glass.TextPrimary,
                            style = Glass.Detail,
                            maxLines = 1,
                        )
                    }
                }
            }

            // Universal product link input (IKEA, Amazon, and general furniture retailers).
            StudioInput(
                value = url,
                onValueChange = { url = it },
                placeholder = "Paste product link (IKEA, Amazon, etc.)",
                buttonLabel = "Import",
                glyph = StudioGlyph.Link,
                busy = importBusy,
                onSubmit = {
                    if (!importBusy && url.isNotBlank()) {
                        keyboard?.hide()
                        focus.clearFocus()
                        onImport(url.trim())
                    }
                },
                modifier = Modifier.fillMaxWidth(),
                keyboardType = KeyboardType.Uri,
            )

            val banner = importStatus ?: status
            if (!banner.isNullOrBlank()) {
                Box(Glass.well(Modifier.fillMaxWidth(), Glass.PillShape).padding(horizontal = 14.dp, vertical = 7.dp)) {
                    StudioNote(banner)
                }
            }

            // Clean single-plane 2-column translucent product grid.
            Column(
                Modifier.weight(1f).fillMaxWidth().verticalScroll(rememberScrollState()),
                verticalArrangement = Arrangement.spacedBy(12.dp),
            ) {
                if (filtered.isEmpty()) {
                    Box(
                        Glass.well(Modifier.fillMaxWidth()).padding(20.dp),
                        contentAlignment = Alignment.Center,
                    ) {
                        StudioNote("No products in this category yet. Paste a link above to import one.")
                    }
                } else {
                    filtered.chunked(2).forEach { rowItems ->
                        Row(
                            Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.spacedBy(12.dp),
                        ) {
                            rowItems.forEach { entry ->
                                CatalogGridCard(
                                    entry = entry,
                                    onPlace = { onPlace(entry) },
                                    modifier = Modifier.weight(1f),
                                )
                            }
                            if (rowItems.size == 1) {
                                Spacer(Modifier.weight(1f))
                            }
                        }
                    }
                }
            }
        }

        ModuleHandles(motion, "furniture catalog")
    }
}

@Composable
private fun CatalogGridCard(
    entry: CatalogEntry,
    onPlace: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val product = entry.product
    val sourceLabel = if (entry.bundled) "Studio" else product.retailerHost ?: "Imported"
    Column(
        Glass.well(modifier).padding(12.dp),
        verticalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        Box(Modifier.fillMaxWidth().height(132.dp)) {
            ProductThumbnail(product, entry.bundled, Modifier.fillMaxSize(), hero = true)
            Box(
                Glass.tag(Modifier.align(Alignment.TopStart).padding(8.dp))
                    .padding(horizontal = 10.dp, vertical = 4.dp),
            ) {
                Text(sourceLabel, color = Glass.TextPrimary, style = Glass.Kicker, maxLines = 1)
            }
        }

        Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
            Text(
                text = product.name,
                color = Glass.TextPrimary,
                style = Glass.Label,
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

        Row(
            Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Text(
                text = product.listedPrice?.let(::formatPrice) ?: "Price N/A",
                color = Glass.TextPrimary,
                style = Glass.Label,
                maxLines = 1,
            )
            GlassAction(
                label = "Place in Room",
                primary = true,
                onClick = onPlace,
            )
        }
    }
}
