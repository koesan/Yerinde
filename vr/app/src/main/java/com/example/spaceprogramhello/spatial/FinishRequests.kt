package com.example.spaceprogramhello.spatial

/** One replaceable request per logical placement, independent of its current entity. */
internal class FinishRequests {
    class Ticket internal constructor(val name: String)

    private val pending = mutableMapOf<String, Ticket>()

    fun begin(name: String): Ticket = Ticket(name).also { pending[name] = it }
    fun isCurrent(ticket: Ticket): Boolean = pending[ticket.name] === ticket
    fun finish(ticket: Ticket) { if (isCurrent(ticket)) pending.remove(ticket.name) }
    fun remove(name: String) { pending.remove(name) }
    fun clear() { pending.clear() }
}
