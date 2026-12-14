package com.example.spaceprogramhello.spatial

import com.example.spaceprogramhello.data.Product
import java.text.Normalizer
import java.util.Locale
import kotlin.math.roundToInt

internal enum class PreviewShape {
    SOFA, ARMCHAIR, SWIVEL_CHAIR, CHAIR, OTTOMAN, TABLE, SHELVES, CABINET, BED, RUG, LAMP, VASE, PANEL,
}

internal enum class PreviewMaterial(val roughness: Float, val metallic: Float = 0f) {
    FABRIC(.96f), BOUCLE(1f), LEATHER(.55f), WOOD(.76f), METAL(.48f, .65f), CERAMIC(.45f),
}

internal enum class PreviewTone { BODY, CUSHION, FRAME, DETAIL }

/** Shape coordinates are normalized to the catalog W/H/D, floor at y=0, front at +Z. */
internal data class PreviewPart(
    val x0: Float, val y0: Float, val z0: Float,
    val x1: Float, val y1: Float, val z1: Float,
    val tone: PreviewTone, val radius: Float, val round: Boolean,
)

internal data class PreviewFinish(
    val rgb: Int,
    val material: PreviewMaterial,
    val frameRgb: Int?,
    val frameMaterial: PreviewMaterial?,
) {
    fun rgbFor(tone: PreviewTone): Int = when (tone) {
        PreviewTone.BODY -> rgb
        PreviewTone.CUSHION -> rgb.shade(1.09f)
        PreviewTone.FRAME -> frameRgb ?: if (material == PreviewMaterial.WOOD) rgb.shade(.70f) else 0x4D392C
        PreviewTone.DETAIL -> rgb.shade(.72f)
    }

    fun materialFor(tone: PreviewTone): PreviewMaterial =
        if (tone == PreviewTone.FRAME) frameMaterial ?: PreviewMaterial.WOOD else material
}

internal object FurniturePreviewSpec {
    fun shape(product: Product): PreviewShape =
        classify(text(product.name)) ?: classify(text(product.previewCategory.orEmpty()))
            ?: classify(text(product.category))
            ?: if (product.isSurfaceItem) PreviewShape.VASE else PreviewShape.CABINET

    private fun classify(text: String): PreviewShape? =
        when {
            has(text, "ottoman\\w*|pouf\\w*|footstool\\w*|foot stool\\w*|puf") -> PreviewShape.OTTOMAN
            has(text, "swivel (easy )?(arm)?chair|doner (koltuk|sandalye)") -> PreviewShape.SWIVEL_CHAIR
            has(text, "armchair\\w*|recliner\\w*|easy chair\\w*|accent chair\\w*|berjer|tekli koltuk") -> PreviewShape.ARMCHAIR
            has(text, "sofa\\w*|couch\\w*|sectional\\w*|loveseat\\w*|kanepe\\w*|koltuk\\w*") -> PreviewShape.SOFA
            has(text, "chair\\w*|stool\\w*|sandalye\\w*|tabure\\w*") -> PreviewShape.CHAIR
            has(text, "lamp\\w*|lamba\\w*|lighting|aydinlatma") -> PreviewShape.LAMP
            has(text, "table\\w*|desk\\w*|masa\\w*|sehpa\\w*") -> PreviewShape.TABLE
            has(text, "bookcase\\w*|bookshel\\w*|shel\\w*|kitaplik|raf") -> PreviewShape.SHELVES
            has(text, "cabinet\\w*|wardrobe\\w*|dresser\\w*|storage|dolap\\w*|depolama|sideboard\\w*|nightstand\\w*|tv stand") -> PreviewShape.CABINET
            has(text, "bed\\w*|yatak|karyola") -> PreviewShape.BED
            has(text, "rug\\w*|carpet\\w*|hali|kilim") -> PreviewShape.RUG
            has(text, "vase\\w*|vazo|plant\\w*|saksi|planter\\w*|decor") -> PreviewShape.VASE
            has(text, "mirror\\w*|frame\\w*|panel\\w*|ayna\\w*|tablo\\w*") -> PreviewShape.PANEL
            else -> null
        }

    fun finish(product: Product, shape: PreviewShape): PreviewFinish {
        val selected = product.variants.filter { it.selected }
        val frame = selected.firstOrNull { has(text(it.group), "frame|legs?|base|iskele(t)?|ayak") }
        val cover = selected.firstOrNull { has(text(it.group), "cover|fabric|upholstery|doseme|kumas|kilif") }
            ?: selected.firstOrNull { it !== frame }
        val coverText = text(cover?.name.orEmpty())
        val default = when (shape) {
            PreviewShape.SOFA, PreviewShape.ARMCHAIR, PreviewShape.SWIVEL_CHAIR, PreviewShape.OTTOMAN,
            PreviewShape.BED, PreviewShape.RUG -> PreviewMaterial.FABRIC
            PreviewShape.VASE, PreviewShape.LAMP -> PreviewMaterial.CERAMIC
            else -> PreviewMaterial.WOOD
        }
        val kind = material(coverText) ?: material(text(product.previewMaterial.orEmpty()))
            ?: material(text(product.name)) ?: default
        val rgb = cover?.colorRgb ?: namedColor(coverText) ?: product.previewColorRgb
            ?: namedColor(text(product.name))
            ?: if (kind == PreviewMaterial.WOOD) 0xA58360 else 0xA29C90
        val frameText = text(frame?.name.orEmpty())
        val isSwivel = shape == PreviewShape.SWIVEL_CHAIR
        return PreviewFinish(
            rgb,
            kind,
            frame?.colorRgb ?: namedColor(frameText) ?: if (isSwivel) 0x393638 else null,
            material(frameText) ?: if (isSwivel) PreviewMaterial.METAL else null,
        )
    }

    fun parts(product: Product, shape: PreviewShape): List<PreviewPart> = buildList {
        fun part(
            x0: Float, y0: Float, z0: Float, x1: Float, y1: Float, z1: Float,
            tone: PreviewTone = PreviewTone.BODY, radius: Float = .025f, round: Boolean = false,
        ) { add(PreviewPart(x0, y0, z0, x1, y1, z1, tone, radius, round)) }

        fun legs(top: Float, spread: Float = .40f, half: Float = .035f, front: Float = .39f) {
            for (x in listOf(-spread, spread)) for (z in listOf(-.39f, front)) {
                part(x - half, 0f, z - half, x + half, top, z + half, PreviewTone.FRAME, .01f)
            }
        }

        when (shape) {
            PreviewShape.SOFA, PreviewShape.ARMCHAIR -> {
                val title = text(product.name)
                val curved = "lillesater" in title || "lillesaeter" in title
                val sectional = has("$title ${text(product.previewCategory.orEmpty())}", "sectional\\w*|corner\\w*|chaise\\w*|kose")
                val count = if (shape == PreviewShape.ARMCHAIR || curved) 1 else
                    if (product.widthM < 1.65f) 2 else 3
                val lower = if (curved) .055f else .15f
                val front = if (sectional) .21f else .50f
                val arm = if (curved) .15f else .085f
                val armInner = .5f - arm
                if (curved) {
                    part(-.40f, 0f, -.39f, .40f, .11f, front - .06f, PreviewTone.DETAIL, .07f)
                } else {
                    legs(.21f, half = if (count == 1) .043f else .024f, front = front - .11f)
                }
                part(-.48f, lower, -.50f, .48f, .43f, front, radius = .045f)
                part(-.5f, lower + .05f, -.47f, -armInner, .74f, front, radius = if (curved) .075f else .042f)
                part(armInner, lower + .05f, -.47f, .5f, .74f, front, radius = if (curved) .075f else .042f)
                part(-.48f, .29f, -.50f, .48f, if (curved) 1f else .92f, -.22f, radius = if (curved) .105f else .038f)
                val step = armInner * 2f / count
                repeat(count) { i ->
                    val a = -armInner + step * i
                    val b = a + step
                    part(a + .005f, .415f, -.27f, b - .005f, .57f, front - .013f,
                        PreviewTone.CUSHION, if (curved) .070f else .034f)
                    if (!curved) part(a + .009f, .56f, -.38f, b - .009f, 1f, -.157f, PreviewTone.CUSHION, .046f)
                }
                if (sectional) {
                    if (curved) {
                        part(.20f, 0f, .10f, .43f, .11f, .44f, PreviewTone.DETAIL, .055f)
                    } else {
                        part(.39f, 0f, .39f, .44f, .21f, .44f, PreviewTone.FRAME, .01f)
                    }
                    part(.14f, lower, .13f, .48f, .43f, .5f, radius = .047f)
                    part(.14f, .415f, .12f, .48f, .57f, .5f, PreviewTone.CUSHION, .048f)
                }
            }
            PreviewShape.SWIVEL_CHAIR -> {
                part(-.31f, 0f, -.31f, .31f, .105f, .31f, PreviewTone.FRAME, .015f, round = true)
                part(-.12f, .07f, -.12f, .12f, .24f, .12f, PreviewTone.FRAME, .015f, round = true)
                part(-.46f, .19f, -.46f, .46f, .50f, .50f, radius = .13f)
                part(-.50f, .34f, -.5f, .50f, 1f, -.15f, radius = .155f)
                part(-.50f, .36f, -.33f, -.29f, .78f, .30f, radius = .10f)
                part(.29f, .36f, -.33f, .50f, .78f, .30f, radius = .10f)
                part(-.35f, .44f, -.27f, .35f, .59f, .46f, PreviewTone.CUSHION, .071f)
            }
            PreviewShape.CHAIR -> {
                if (has(text(product.name), "stool|tabure")) {
                    legs(.94f, half = .047f)
                    part(-.50f, .89f, -.50f, .50f, 1f, .50f, PreviewTone.CUSHION, .046f)
                } else {
                    legs(.56f, half = .047f)
                    part(-.5f, .49f, -.47f, .5f, .61f, .5f, radius = .04f)
                    part(-.44f, .54f, -.50f, -.35f, .92f, -.36f, PreviewTone.FRAME)
                    part(.35f, .54f, -.50f, .44f, .92f, -.36f, PreviewTone.FRAME)
                    part(-.48f, .75f, -.50f, .48f, 1f, -.34f, radius = .05f)
                }
            }
            PreviewShape.OTTOMAN -> {
                val curved = has(text(product.name), "pouf\\w*|lillesater|lillesaeter")
                if (!curved) legs(.22f)
                part(-.5f, if (curved) 0f else .17f, -.5f, .5f, .82f, .5f, radius = .10f, round = curved)
                part(-.49f, .75f, -.49f, .49f, 1f, .49f, PreviewTone.CUSHION, .085f, round = curved)
            }
            PreviewShape.TABLE -> {
                val circular = has(text(product.name), "round|circular|yuvarlak")
                if (circular) {
                    part(-.31f, 0f, -.31f, .31f, .08f, .31f, PreviewTone.FRAME, .02f, round = true)
                    part(-.095f, 0f, -.095f, .095f, .96f, .095f, PreviewTone.FRAME, .02f, round = true)
                } else legs(.95f, half = .045f)
                part(-.5f, .90f, -.5f, .5f, 1f, .5f, radius = .021f, round = circular)
            }
            PreviewShape.SHELVES, PreviewShape.CABINET -> {
                part(-.47f, 0f, -.45f, .47f, .09f, .44f, PreviewTone.DETAIL)
                part(-.50f, .05f, -.50f, -.43f, .99f, .49f)
                part(.43f, .05f, -.50f, .50f, .99f, .49f)
                part(-.44f, .07f, -.50f, .44f, .97f, -.40f, PreviewTone.DETAIL)
                part(-.50f, .95f, -.50f, .50f, 1f, .50f)
                if (shape == PreviewShape.SHELVES) {
                    for (i in 0..3) {
                        val y = .085f + i * .21f
                        part(-.44f, y, -.42f, .44f, y + .028f, .48f)
                    }
                } else {
                    part(-.432f, .095f, .37f, -.009f, .946f, .485f, PreviewTone.CUSHION)
                    part(.009f, .095f, .37f, .432f, .946f, .485f, PreviewTone.CUSHION)
                    part(-.054f, .47f, .475f, -.029f, .60f, .50f, PreviewTone.DETAIL)
                    part(.029f, .47f, .475f, .054f, .60f, .50f, PreviewTone.DETAIL)
                }
            }
            PreviewShape.BED -> {
                legs(.23f)
                part(-.5f, .14f, -.50f, .5f, .41f, .50f, PreviewTone.FRAME)
                part(-.5f, .18f, -.5f, .5f, 1f, -.43f, PreviewTone.BODY, .04f)
                part(-.48f, .39f, -.45f, .48f, .61f, .49f, PreviewTone.CUSHION, .044f)
                part(-.44f, .60f, -.09f, .44f, .655f, .48f, PreviewTone.DETAIL)
            }
            PreviewShape.RUG -> part(-.5f, 0f, -.5f, .5f, 1f, .5f, radius = .035f)
            PreviewShape.LAMP -> {
                part(-.37f, 0f, -.37f, .37f, .07f, .37f, PreviewTone.FRAME, .014f, round = true)
                part(-.046f, .035f, -.046f, .046f, .81f, .046f, PreviewTone.FRAME, .016f, round = true)
                part(-.50f, .66f, -.50f, .50f, 1f, .50f, PreviewTone.CUSHION, .06f, round = true)
            }
            PreviewShape.VASE -> {
                part(-.37f, 0f, -.37f, .37f, .20f, .37f, radius = .062f, round = true)
                part(-.50f, .115f, -.50f, .50f, .77f, .50f, radius = .17f, round = true)
                part(-.26f, .67f, -.26f, .26f, 1f, .26f, PreviewTone.CUSHION, .06f, round = true)
            }
            PreviewShape.PANEL -> {
                part(-.50f, 0f, -.50f, .50f, 1f, .50f, PreviewTone.FRAME)
                part(-.455f, .045f, .20f, .455f, .955f, .50f, PreviewTone.CUSHION)
            }
        }
    }

    private fun material(s: String) = when {
        has(s, "boucle|axvall") -> PreviewMaterial.BOUCLE
        has(s, "leather|deri|skinn|pleather") -> PreviewMaterial.LEATHER
        has(s, "fabric|textile|polyester|cotton|velvet|linen|wool|tonerud|gunnared|fridtuna|vittangi|blekinge|kumas|corduroy") -> PreviewMaterial.FABRIC
        has(s, "metal|steel|chrome|aluminum|aluminium|celik") -> PreviewMaterial.METAL
        has(s, "ceramic|porcelain|seramik") -> PreviewMaterial.CERAMIC
        has(s, "wood|veneer|oak|birch|beech|walnut|pine|ahsap|mese") -> PreviewMaterial.WOOD
        else -> null
    }

    private fun namedColor(s: String): Int? =
        colors.firstOrNull { (pattern, _) -> pattern.containsMatchIn(s) }?.second

    private val colors = listOf(
        "bright green yellow|yellow green|green yellow|chartreuse" to 0xADAF43,
        "dark (grey|gray) blue|dark blue grey|dark blue gray|antrasit mavi" to 0x46525F,
        "grey blue|gray blue" to 0x647585,
        "red brown|rust|terracotta|kizil kahverengi" to 0x9B5948,
        "off white|cream|ivory|kirik beyaz" to 0xE2DDCF,
        "light beige|acik bej" to 0xD6C9B6,
        "charcoal|anthracite|dark (grey|gray)|koyu gri" to 0x48484A,
        "light (gray|grey)|acik gri" to 0xB6B4AE,
        "navy|dark blue|koyu mavi|lacivert" to 0x364B65,
        "light green|sage|acik yesil" to 0xA1AB87,
        "dark green|deep green|koyu yesil" to 0x3B5847,
        "light blue|acik mavi" to 0x9AB2C4,
        "olive|khaki" to 0x797850,
        "beige|ecru|sand|bej" to 0xC5B59F,
        "white|beyaz" to 0xF0EEE8,
        "black|siyah|ebony" to 0x29272A,
        "grey|gray|gri" to 0x777677,
        "walnut|dark brown|koyu kahverengi" to 0x604231,
        "oak|birch|beech|pine|mese|hus" to 0xC49E70,
        "burgundy|bordeaux|bordo" to 0x763B4A,
        "brown|kahverengi" to 0x805B45,
        "mustard|yellow|sari" to 0xD0A84D,
        "pink|rose|pembe" to 0xC38793,
        "red|kirmizi" to 0xA24743,
        "orange|turuncu" to 0xCD7948,
        "green|yesil" to 0x607750,
        "blue|mavi" to 0x526D89,
        "purple|violet|mor" to 0x786483,
    ).map { (pattern, rgb) -> Regex("\\b(?:$pattern)\\b") to rgb }

    private fun has(s: String, pattern: String) = Regex("\\b(?:$pattern)\\b").containsMatchIn(s)

    private fun text(value: String): String = Normalizer.normalize(value.lowercase(Locale.ROOT), Normalizer.Form.NFD)
        .replace(Regex("\\p{M}"), "").replace('ı', 'i').replace(Regex("[^a-z0-9]+"), " ").trim()
}

private fun Int.shade(factor: Float): Int =
    listOf(16, 8, 0).fold(0) { rgb, shift ->
        rgb or ((((this shr shift) and 255) * factor).roundToInt().coerceIn(0, 255) shl shift)
    }
