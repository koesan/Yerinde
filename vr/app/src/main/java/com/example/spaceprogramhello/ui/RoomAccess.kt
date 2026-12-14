package com.example.spaceprogramhello.ui

import android.app.Activity
import android.content.Context
import android.content.ContextWrapper
import android.content.pm.PackageManager
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.platform.LocalContext
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import kotlinx.coroutines.delay

internal data class RoomAccess(val allowed: Boolean, val request: (() -> Unit)?)

/** Spatial mapping runs only with the platform's room-data permission. */
@Composable
internal fun rememberRoomAccess(): RoomAccess {
    val context = LocalContext.current
    val activity = remember(context) { context.findActivity() }
    val permission = "com.picovr.permission.SPATIAL_DATA"
    fun granted() = ContextCompat.checkSelfPermission(context, permission) == PackageManager.PERMISSION_GRANTED
    var allowed by remember(context) { mutableStateOf(granted()) }
    // PICO's stage and the permission dialog may have different Activity lifecycles.
    LaunchedEffect(context) {
        while (true) {
            allowed = granted()
            delay(1_000)
        }
    }
    val request: (() -> Unit)? = activity?.let { host ->
        { ActivityCompat.requestPermissions(host, arrayOf(permission), 38) }
    }
    return RoomAccess(allowed, request.takeUnless { allowed })
}

private tailrec fun Context.findActivity(): Activity? = when (this) {
    is Activity -> this
    is ContextWrapper -> baseContext.findActivity()
    else -> null
}
