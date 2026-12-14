package com.example.spaceprogramhello

import com.example.spaceprogramhello.data.ImportJob
import com.example.spaceprogramhello.data.YerindeClient
import java.io.IOException
import java.nio.ByteBuffer
import java.nio.ByteOrder
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

class YerindeImportTest {
    private fun job(status: String, stage: String, modelStatus: String, code: String = "") = ImportJob(
        JSONObject()
            .put("status", status)
            .put("model_status", modelStatus)
            .put("stage_code", code)
            .put("product", JSONObject().put("stage", stage).put("model", "/userproducts/sample/$stage.glb")),
    )

    @Test
    fun `legacy proxy is immediately placeable metadata and the job can still produce full 3D`() {
        val pending = job("ready", "proxy", "running", "generating")
        val retailer = job("done", "retailer", "done", "complete")
        assertEquals("Generating 3D…", pending.progress)
        assertNotNull(pending.product)
        assertTrue(pending.isPreview)
        assertFalse(pending.isFinished)
        assertNotNull(retailer.product)
        assertFalse(retailer.isPreview)
        assertTrue(retailer.isFinished)
    }

    @Test
    fun `failed or quota limited generation uses a preview immediately`() {
        for (status in listOf("failed", "quota")) {
            val result = job("done", "preview", status, "preview_only")
            assertNotNull(result.product)
            assertTrue(result.isPreview)
            assertTrue(result.isFinished)
            assertTrue(result.previewNotice.startsWith("Preview added."))
        }
    }

    @Test
    fun `polling ignores stale products during extraction`() {
        assertNull(job("running", "retailer", "done", "extracting").product)
        assertEquals("Downloading retailer 3D model…", job("running", "proxy", "", "retailer_download").progress)
    }

    @Test
    fun `preview kind is usable without a model URL and legacy filenames cannot be promoted`() {
        val metadataOnly = ImportJob(JSONObject("""
            {"status":"ready","product":{"stage":"preview"}}
        """.trimIndent()))
        assertTrue(metadataOnly.isPreview)
        assertNotNull(metadataOnly.product)
        val legacyWithoutStage = ImportJob(JSONObject("""
            {"status":"done","product":{"model":"/userproducts/ikea-item/proxy.glb?v=123"}}
        """.trimIndent()))
        assertTrue(legacyWithoutStage.isPreview)
        assertTrue(legacyWithoutStage.isFinished)
    }

    @Test
    fun `normalization strips fragments without dropping meaningful queries`() {
        assertEquals(
            "https://shop.example.com/chair?color=black",
            YerindeClient.normalizeProductUrl(" shop.example.com/chair?color=black#content "),
        )
        assertThrows(YerindeClient.ImportFailure::class.java) {
            YerindeClient.normalizeProductUrl("file:///chair.glb")
        }
    }

    @Test
    fun `download validation uses the declared GLB version and size`() {
        val header = ByteBuffer.allocate(12).order(ByteOrder.LITTLE_ENDIAN)
            .put("glTF".toByteArray()).putInt(2).putInt(1234).array()
        assertEquals(1234L, YerindeClient.glbLength(header))
        assertThrows(IOException::class.java) { YerindeClient.glbLength("<html>error".toByteArray()) }
        header[4] = 1
        assertThrows(IOException::class.java) { YerindeClient.glbLength(header) }
    }

    @Test
    fun `a well framed but empty GLB cannot replace the preview`() {
        assertThrows(IOException::class.java) {
            YerindeClient.requireMeshJson("""{"meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],"accessors":[{"count":0}]}""")
        }
        assertThrows(IOException::class.java) { YerindeClient.requireMeshJson("""{"scenes":[{}]}""") }
        YerindeClient.requireMeshJson(
            """{"meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],"accessors":[{"count":3}]}""",
        )
    }
}
