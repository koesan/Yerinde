package com.example.spaceprogramhello.ui

import android.content.res.AssetManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.util.LruCache
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import com.example.spaceprogramhello.data.Product
import com.example.spaceprogramhello.data.YerindeClient
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URI
import java.net.URL
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

private val ThumbnailShape = RoundedCornerShape(16.dp)

/**
 * Softly translucent frosted glass thumbnail well (~26% to ~18% light frost, zero white border)
 * so catalog thumbnails remain legible while the 3D room gently blends through behind every card.
 */
private val TranslucentWell = Brush.verticalGradient(
    listOf(
        Color(0x45F2F4F8),
        Color(0x2ED9DEE8),
    ),
)

/** Renders bundled previews and imported retailer thumbnails inside a translucent glass well. */
@Composable
internal fun ProductThumbnail(product: Product, bundled: Boolean, modifier: Modifier = Modifier, hero: Boolean = false) {
    val assets = LocalContext.current.assets
    val previewId = product.id.takeIf { bundled }
    val remotePath = product.thumbnailPath.takeUnless { bundled }
    val bitmap = key(assets, previewId, remotePath) {
        val loaded by produceState<Bitmap?>(null) {
            value = if (remotePath != null) ProductPreviews.loadRemote(remotePath)
            else previewId?.let { ProductPreviews.load(assets, it) }
        }
        loaded
    }

    val shape = if (hero) Glass.CardShape else ThumbnailShape
    Box(
        modifier.clip(shape).background(TranslucentWell),
        contentAlignment = Alignment.Center,
    ) {
        if (bitmap != null) {
            val image = remember(bitmap) { bitmap.asImageBitmap() }
            Image(
                image,
                contentDescription = null,
                modifier = if (hero) Modifier.fillMaxSize().padding(10.dp) else Modifier.fillMaxSize().padding(4.dp),
                contentScale = ContentScale.Fit,
            )
        } else {
            ModelGlyph()
        }
    }
}

@Composable
private fun ModelGlyph() {
    Canvas(Modifier.size(32.dp)) {
        val w = size.width
        val h = size.height
        val top = Offset(w * .5f, h * .06f)
        val left = Offset(w * .09f, h * .28f)
        val right = Offset(w * .91f, h * .28f)
        val center = Offset(w * .5f, h * .50f)
        val lowLeft = Offset(left.x, h * .72f)
        val lowRight = Offset(right.x, h * .72f)
        val bottom = Offset(center.x, h * .94f)
        fun edge(a: Offset, b: Offset) =
            drawLine(Glass.TextPrimary.copy(alpha = 0.65f), a, b, 1.6.dp.toPx(), StrokeCap.Round)

        edge(top, left)
        edge(top, right)
        edge(left, center)
        edge(center, right)
        edge(left, lowLeft)
        edge(right, lowRight)
        edge(center, bottom)
        edge(lowLeft, bottom)
        edge(bottom, lowRight)
    }
}

private object ProductPreviews {
    private val idPattern = Regex("[a-z0-9-]+")
    private val remoteLocalPattern = Regex("/userproducts/[A-Za-z0-9_-]+/images/thumb\\.(jpg|webp|png)")
    private val cache = LruCache<String, Bitmap>(32)

    suspend fun load(assets: AssetManager, id: String): Bitmap? = withContext(Dispatchers.IO) {
        if (!idPattern.matches(id)) return@withContext null
        cache.get(id)?.let { return@withContext it }
        try {
            assets.open("product_previews/$id.webp").use { BitmapFactory.decodeStream(it) }
                ?.also { cache.put(id, it) }
        } catch (_: IOException) {
            null // A missing thumbnail must not prevent placement.
        }
    }

    suspend fun loadRemote(pathOrUrl: String): Bitmap? = withContext(Dispatchers.IO) {
        cache.get(pathOrUrl)?.let { return@withContext it }
        val resolvedUrl = when {
            remoteLocalPattern.matches(pathOrUrl) -> URL(YerindeClient.BASE_URL + pathOrUrl)
            else -> {
                val uri = runCatching { URI(pathOrUrl) }.getOrNull() ?: return@withContext null
                if (uri.scheme?.lowercase() !in setOf("https", "http") || uri.host.isNullOrBlank() || uri.rawUserInfo != null) {
                    return@withContext null
                }
                runCatching { uri.toURL() }.getOrNull() ?: return@withContext null
            }
        }
        val connection = (resolvedUrl.openConnection() as? HttpURLConnection ?: return@withContext null).apply {
            connectTimeout = 3_000
            readTimeout = 3_500
            instanceFollowRedirects = true
        }
        try {
            if (connection.responseCode !in 200..299) return@withContext null
            val limit = 1_500_000
            val data = connection.inputStream.use { it.readNBytes(limit + 1) }
            if (data.isEmpty() || data.size > limit) return@withContext null
            val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
            BitmapFactory.decodeByteArray(data, 0, data.size, bounds)
            val extent = maxOf(bounds.outWidth, bounds.outHeight)
            if (bounds.outWidth <= 0 || bounds.outHeight <= 0 || extent > 16_384) return@withContext null
            val sample = generateSequence(1) { it * 2 }.first { extent / it <= 512 }
            val opts = BitmapFactory.Options().apply { inSampleSize = sample }
            BitmapFactory.decodeByteArray(data, 0, data.size, opts)?.also { cache.put(pathOrUrl, it) }
        } catch (_: IOException) {
            null // Missing product photos do not affect the 3D item.
        } finally {
            connection.disconnect()
        }
    }
}
