package com.example.spaceprogramhello

import com.example.spaceprogramhello.spatial.RemovalFrame
import com.example.spaceprogramhello.spatial.unregisterPlacement
import org.junit.Assert.*
import org.junit.Test

class FurnitureRemovalTest {
    @Test
    fun unregistersOnlyTheExactItemAndRehomesItsDependentsOnce() {
        data class Item(val name: String)
        val selected = Item("chair")
        val other = selected.copy()
        val roster = mutableListOf(other, selected)
        var updates = 0

        assertTrue(roster.unregisterPlacement(selected) {
            assertSame(selected, it)
            assertSame(other, roster.single())
            updates++
        })
        assertFalse(roster.unregisterPlacement(selected) { fail("Already removed") })
        assertEquals(1, updates)
        assertSame(other, roster.single())
    }

    @Test
    fun removalShrinksAndFadesSmoothlyAndClampsAfterCompletion() {
        val start = RemovalFrame.at(-1L)
        val mid = RemovalFrame.at(RemovalFrame.DURATION_NANOS / 2)
        val end = RemovalFrame.at(RemovalFrame.DURATION_NANOS)
        assertEquals(1f, start.scale, 0f)
        assertEquals(1f, start.opacity, 0f)
        assertEquals(0.55f, mid.scale, 0.0001f)
        assertEquals(0.5f, mid.opacity, 0.0001f)
        assertEquals(0.1f, end.scale, 0.0001f)
        assertEquals(0f, end.opacity, 0f)
        assertEquals(end, RemovalFrame.at(Long.MAX_VALUE))
    }
}
