package com.example.edge_translation.ui.screens.translate

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.CameraAlt
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.Image
import androidx.compose.material.icons.filled.Translate
import androidx.compose.material3.IconButton
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.ExposedDropdownMenuBox
import androidx.compose.material3.ExposedDropdownMenuDefaults
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.MenuAnchorType
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.lifecycle.viewmodel.compose.viewModel
import com.example.edge_translation.EdgeTranslationApp
import com.example.edge_translation.models.BackendType
import com.example.edge_translation.models.SUPPORTED_LANGUAGES
import com.example.edge_translation.ui.components.MetricRow
import com.example.edge_translation.ui.components.SectionCard
import com.example.edge_translation.utils.format1dp
import com.example.edge_translation.utils.formatDuration
import com.example.edge_translation.utils.formatMemory
import com.example.edge_translation.utils.toBitmap
import java.io.File

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun TranslateScreen() {
    val app = LocalContext.current.applicationContext as EdgeTranslationApp
    val viewModel: TranslateViewModel = viewModel(
        factory = TranslateViewModel.factory(app.translationRepository, app.settingsRepository)
    )
    val uiState by viewModel.uiState.collectAsState()
    val context = LocalContext.current

    // URI for the full-resolution camera capture file (recreated each launch)
    var cameraUri by remember { mutableStateOf<Uri?>(null) }

    // Full-resolution camera: saves to filesDir/camera/capture.jpg via FileProvider
    val cameraLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.TakePicture()
    ) { success: Boolean ->
        if (success) {
            cameraUri?.let { uri ->
                val bitmap = context.contentResolver.openInputStream(uri)
                    ?.use { BitmapFactory.decodeStream(it) }
                bitmap?.let { viewModel.onCameraImageCaptured(it) }
            }
        }
    }

    val cameraPermissionLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (granted) {
            val uri = createCameraUri(context)
            cameraUri = uri
            cameraLauncher.launch(uri)
        }
    }

    val galleryLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.GetContent()
    ) { uri -> uri?.toBitmap(context)?.let { viewModel.onImageSelected(it) } }

    // ── Crop screen overlay ─────────────────────────────────────────────────
    uiState.pendingCropBitmap?.let { pendingBitmap ->
        CropImageScreen(
            bitmap          = pendingBitmap,
            onCropConfirmed = { cropped -> viewModel.onCropConfirmed(cropped) },
            onSkip          = { full    -> viewModel.onCropConfirmed(full) },
            onCancel        = { viewModel.onCropCancelled() }
        )
        return   // don't draw the translate screen while crop is active
    }

    Scaffold(
        topBar = {
            TopAppBar(
                title = { Text("Translate") },
                colors = TopAppBarDefaults.topAppBarColors(
                    containerColor = MaterialTheme.colorScheme.primaryContainer,
                    titleContentColor = MaterialTheme.colorScheme.onPrimaryContainer
                )
            )
        }
    ) { paddingValues ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(paddingValues)
                .padding(horizontal = 16.dp)
                .verticalScroll(rememberScrollState()),
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            Spacer(modifier = Modifier.height(4.dp))

            // ── Image capture buttons ──────────────────────────────────────
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                FilledTonalButton(
                    onClick = {
                        if (ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA)
                            == PackageManager.PERMISSION_GRANTED) {
                            val uri = createCameraUri(context)
                            cameraUri = uri
                            cameraLauncher.launch(uri)
                        } else {
                            cameraPermissionLauncher.launch(Manifest.permission.CAMERA)
                        }
                    },
                    modifier = Modifier.weight(1f)
                ) {
                    Icon(Icons.Default.CameraAlt, contentDescription = null)
                    Spacer(modifier = Modifier.size(8.dp))
                    Text("Camera")
                }
                FilledTonalButton(
                    onClick = { galleryLauncher.launch("image/*") },
                    modifier = Modifier.weight(1f)
                ) {
                    Icon(Icons.Default.Image, contentDescription = null)
                    Spacer(modifier = Modifier.size(8.dp))
                    Text("Gallery")
                }
            }

            // ── Image preview ──────────────────────────────────────────────
            uiState.selectedImage?.let { bitmap ->
                SectionCard(title = "Image Preview") {
                    Box {
                        Image(
                            bitmap = bitmap.asImageBitmap(),
                            contentDescription = "Selected image",
                            modifier = Modifier
                                .fillMaxWidth()
                                .height(200.dp)
                                .clip(RoundedCornerShape(8.dp)),
                            contentScale = ContentScale.Fit
                        )
                        // Dismiss button — top-right corner
                        IconButton(
                            onClick = { viewModel.onImageDismissed() },
                            modifier = Modifier
                                .align(Alignment.TopEnd)
                                .padding(4.dp)
                                .size(28.dp)
                                .background(Color.Black.copy(alpha = 0.55f), CircleShape)
                        ) {
                            Icon(
                                imageVector = Icons.Default.Close,
                                contentDescription = "Remove image",
                                tint = Color.White,
                                modifier = Modifier.size(16.dp)
                            )
                        }
                    }
                }
            }

            // ── Language selector ──────────────────────────────────────────
            SectionCard(title = "Source Language") {
                LanguageDropdown(
                    selectedCode = uiState.sourceLanguage,
                    onLanguageSelected = viewModel::onSourceLanguageChanged
                )
            }

            // ── Direct text input ──────────────────────────────────────────
            SectionCard(title = "Or Enter Text Directly") {
                OutlinedTextField(
                    value = uiState.inputText,
                    onValueChange = viewModel::onInputTextChanged,
                    placeholder = { Text("Type ${SUPPORTED_LANGUAGES.find { it.code == uiState.sourceLanguage }?.displayName ?: "Indic"} text here…") },
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(100.dp),
                    maxLines = 4
                )
            }

            // ── Pipeline status strip ──────────────────────────────────────
            PipelineStatusStrip(uiState.selectedBackend)

            // ── Translate button ───────────────────────────────────────────
            Button(
                onClick = viewModel::onTranslate,
                modifier = Modifier.fillMaxWidth(),
                enabled = !uiState.isLoading
            ) {
                if (uiState.isLoading) {
                    CircularProgressIndicator(
                        modifier = Modifier.size(20.dp),
                        strokeWidth = 2.dp,
                        color = MaterialTheme.colorScheme.onPrimary
                    )
                } else {
                    Icon(Icons.Default.Translate, contentDescription = null)
                    Spacer(modifier = Modifier.size(8.dp))
                    Text("Translate to English")
                }
            }

            // ── Error message ──────────────────────────────────────────────
            uiState.errorMessage?.let { msg ->
                SectionCard(title = "Error") {
                    Text(
                        text = msg,
                        style = MaterialTheme.typography.bodyMedium,
                        color = MaterialTheme.colorScheme.error
                    )
                }
            }

            // ── Detected text (OCR result) ─────────────────────────────────
            uiState.ocrResult?.let { ocr ->
                SectionCard(title = "Detected Text (OCR)") {
                    Text(
                        text = ocr.detectedText.ifEmpty { "No text detected in image" },
                        style = MaterialTheme.typography.bodyMedium
                    )
                }
            }

            // ── Translation result ─────────────────────────────────────────
            uiState.translationResult?.let { result ->
                SectionCard(title = "Translation → English") {
                    Text(
                        text = result.translatedText.ifEmpty {
                            if (result.originalText.isBlank()) "—"
                            else "Translation unavailable — model assets missing (see Diagnostics)"
                        },
                        style = MaterialTheme.typography.bodyMedium
                    )
                }
            }

            // ── Performance metrics ────────────────────────────────────────
            uiState.performanceMetrics?.let { metrics ->
                SectionCard(title = "Performance") {
                    if (metrics.ocrTimeMs > 0L) MetricRow("OCR", metrics.ocrTimeMs.formatDuration())
                    MetricRow("Translation", metrics.translationTimeMs.formatDuration())
                    MetricRow("Total", metrics.totalTimeMs.formatDuration())
                    MetricRow("FPS", "${metrics.fps.format1dp()} fps")
                    MetricRow("RAM (avg)", metrics.ramUsageMb.formatMemory())
                    MetricRow("RAM (peak)", metrics.peakRamMb.formatMemory())
                    MetricRow("Backend", metrics.backend.label)
                }
            }

            Spacer(modifier = Modifier.height(16.dp))
        }
    }
}

// ── Pipeline status strip ──────────────────────────────────────────────────

private val PipelineGreen = Color(0xFF4CAF50)

/**
 * Three-chip row showing what backend each pipeline stage is actually using.
 *
 * OCR follows the user's backend selection.
 * Translation is always CPU (NNAPI is 3–10× slower for encoder/decoder).
 * KV-cache is always ON (decoder_with_past_int8.onnx present in assets).
 */
@Composable
private fun PipelineStatusStrip(activeBackend: BackendType) {
    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.spacedBy(6.dp)
    ) {
        PipelineChip(
            label          = "OCR",
            value          = activeBackend.label,
            modifier       = Modifier.weight(1f),
            containerColor = MaterialTheme.colorScheme.surfaceVariant,
            valueColor     = MaterialTheme.colorScheme.onSurfaceVariant
        )
        PipelineChip(
            label          = "Translation",
            value          = "CPU",
            modifier       = Modifier.weight(1f),
            containerColor = MaterialTheme.colorScheme.primaryContainer,
            valueColor     = MaterialTheme.colorScheme.primary
        )
    }
}

@Composable
private fun PipelineChip(
    label: String,
    value: String,
    modifier: Modifier = Modifier,
    containerColor: Color,
    valueColor: Color
) {
    Column(
        modifier = modifier
            .background(containerColor, RoundedCornerShape(8.dp))
            .padding(horizontal = 8.dp, vertical = 6.dp),
        horizontalAlignment = Alignment.CenterHorizontally
    ) {
        Text(label, style = MaterialTheme.typography.labelSmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant)
        Text(value, style = MaterialTheme.typography.labelSmall,
            color = valueColor, fontWeight = FontWeight.SemiBold,
            maxLines = 1)
    }
}

/** Creates a FileProvider URI for a new camera capture file, replacing any previous capture. */
private fun createCameraUri(context: android.content.Context): Uri {
    val cameraDir = File(context.filesDir, "camera").also { it.mkdirs() }
    val file = File(cameraDir, "capture.jpg")
    return FileProvider.getUriForFile(context, "${context.packageName}.fileprovider", file)
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun LanguageDropdown(
    selectedCode: String,
    onLanguageSelected: (String) -> Unit
) {
    var expanded by remember { mutableStateOf(false) }
    val selected = SUPPORTED_LANGUAGES.find { it.code == selectedCode }

    ExposedDropdownMenuBox(
        expanded = expanded,
        onExpandedChange = { expanded = it }
    ) {
        OutlinedTextField(
            value = selected?.displayName ?: selectedCode,
            onValueChange = {},
            readOnly = true,
            label = { Text("Source Language") },
            trailingIcon = { ExposedDropdownMenuDefaults.TrailingIcon(expanded) },
            modifier = Modifier
                .fillMaxWidth()
                .menuAnchor(MenuAnchorType.PrimaryNotEditable)
        )
        ExposedDropdownMenu(
            expanded = expanded,
            onDismissRequest = { expanded = false }
        ) {
            SUPPORTED_LANGUAGES.forEach { language ->
                DropdownMenuItem(
                    text = { Text(language.displayName) },
                    onClick = {
                        onLanguageSelected(language.code)
                        expanded = false
                    }
                )
            }
        }
    }
}
