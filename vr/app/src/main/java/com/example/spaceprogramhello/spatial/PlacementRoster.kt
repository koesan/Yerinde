package com.example.spaceprogramhello.spatial

/** Unregisters an item by identity before its visual exit can yield to another scene operation. */
internal fun <T : Any> MutableList<T>.unregisterPlacement(
    item: T,
    rehomeDependents: (T) -> Unit,
): Boolean {
    val index = indexOfFirst { it === item }
    if (index < 0) return false
    removeAt(index)
    rehomeDependents(item)
    return true
}

/** A short eased shrink and fade, with exact endpoints independent of frame rate. */
internal data class RemovalFrame(val scale: Float, val opacity: Float) {
    companion object {
        const val DURATION_NANOS = 240_000_000L

        fun at(elapsedNanos: Long): RemovalFrame {
            val t = (elapsedNanos.toFloat() / DURATION_NANOS).coerceIn(0f, 1f)
            val progress = t * t * (3f - 2f * t)
            return RemovalFrame(scale = 1f - 0.9f * progress, opacity = 1f - progress)
        }
    }
}
