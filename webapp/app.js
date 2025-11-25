// API Configuration
const API_BASE_URL = 'http://localhost:8000';

// State
let selectedFile = null;
let currentPreset = 'quick';  // Default to quick pipeline (faster, no Tesseract)
let uploadedFileId = null;

// Pipeline Presets
const PRESETS = {
    'intelligent': {
        name: 'Intelligent Auto-Detect',
        description: '🧠 Smart pipeline with auto-threshold detection and connected stages',
        use_intelligent_endpoint: true,  // NEW: Use intelligent pipeline
        config: []  // No config needed - intelligent pipeline handles everything
    },
    'default': {
        name: 'Default Pipeline',
        description: 'Derasterize → Deskew → Denoise → Enhance → Binarize',
        config: [
            {
                step: 'derasterize',
                params: {
                    remove_watermark: 'true',
                    remove_gridlines: 'true',
                    remove_stamps: 'true'
                }
            },
            {
                step: 'orientation',
                params: {
                    apply_rotation: false,
                    apply_deskew: true,
                    max_skew: 30.0,
                    min_skew: 3.0
                }
            },
            {
                step: 'binarize',
                params: {
                    method: 'adaptive'
                }
            },
            {
                step: 'enhance',
                params: {
                    sharpen: 'true',
                    contrast: 'true',
                    sharpening_method: 'unsharp_mask',
                    amount: 2.0,
                    clip_limit: 3.0,
                    tile_grid_size: [8, 8]
                }
            },
            {
                step: 'binarize',
                params: {
                    method: 'adaptive',
                    block_size: 21,
                    C: 10
                }
            }
        ]
    },
    'ai-enhanced': {
        name: 'AI-Enhanced Pipeline',
        description: 'Derasterize → AI Orientation → Denoise → AI Deblur → Binarize',
        config: [
            {
                step: 'derasterize',
                params: {
                    remove_watermark: 'true',
                    remove_gridlines: 'true'
                }
            },
            {
                step: 'ai_orientation',
                params: {
                    use_ai: true,
                    device: 'cpu'
                }
            },
            {
                step: 'denoise',
                params: {
                    method: 'adaptive'
                }
            },
            {
                step: 'ai_deblur',
                params: {
                    use_ai_deblur: true,
                    deblur_model: 'deblurgan',
                    device: 'cpu'
                }
            },
            {
                step: 'binarize',
                params: {
                    method: 'adaptive',
                    block_size: 21,
                    C: 10
                }
            }
        ]
    },
    'quick': {
        name: 'Quick Processing',
        description: 'Fast: Orientation → Denoise → Binarize',
        config: [
            {
                step: 'orientation',
                params: {
                    apply_rotation: true,
                    apply_deskew: true,
                    max_skew: 30.0,
                    min_skew: 3.0
                }
            },
            {
                step: 'denoise',
                params: {
                    method: 'adaptive'
                }
            },
            {
                step: 'binarize',
                params: {
                    method: 'otsu'
                }
            }
        ]
    },
    'quality': {
        name: 'High Quality',
        description: 'Full pipeline with maximum quality settings',
        config: [
            {
                step: 'derasterize',
                params: {
                    remove_watermark: 'true',
                    remove_gridlines: 'true',
                    remove_stamps: 'true'
                }
            },
            {
                step: 'orientation',
                params: {
                    apply_rotation: true,
                    apply_deskew: true,
                    max_skew: 30.0,
                    min_skew: 3.0
                }
            },
            {
                step: 'denoise',
                params: {
                    method: 'adaptive'
                }
            },
            {
                step: 'enhance',
                params: {
                    sharpen: 'true',
                    contrast: 'true',
                    sharpening_method: 'unsharp_mask',
                    amount: 3.0,
                    clip_limit: 4.0,
                    tile_grid_size: [8, 8]
                }
            },
            {
                step: 'binarize',
                params: {
                    method: 'adaptive',
                    block_size: 25,
                    C: 15
                }
            }
        ]
    }
};

// Initialize
document.addEventListener('DOMContentLoaded', () => {
    initializeFileUpload();
    initializeTabs();
    initializePresets();
    initializeProcessButton();
});

// File Upload
function initializeFileUpload() {
    const fileInput = document.getElementById('fileInput');
    const uploadSection = document.getElementById('uploadSection');
    const selectedFileDiv = document.getElementById('selectedFile');
    const fileNameSpan = document.getElementById('fileName');
    const fileSizeSpan = document.getElementById('fileSize');
    const processBtn = document.getElementById('processBtn');

    fileInput.addEventListener('change', (e) => {
        handleFileSelect(e.target.files[0]);
    });

    // Drag and drop
    uploadSection.addEventListener('dragover', (e) => {
        e.preventDefault();
        uploadSection.classList.add('drag-over');
    });

    uploadSection.addEventListener('dragleave', () => {
        uploadSection.classList.remove('drag-over');
    });

    uploadSection.addEventListener('drop', (e) => {
        e.preventDefault();
        uploadSection.classList.remove('drag-over');
        if (e.dataTransfer.files.length > 0) {
            handleFileSelect(e.dataTransfer.files[0]);
        }
    });

    function handleFileSelect(file) {
        if (!file) return;

        selectedFile = file;
        fileNameSpan.textContent = file.name;
        fileSizeSpan.textContent = formatFileSize(file.size);
        selectedFileDiv.classList.add('show');
        processBtn.disabled = false;

        // Clear previous results
        document.getElementById('resultsSection').classList.remove('show');
        document.getElementById('errorMessage').classList.remove('show');
        document.getElementById('successMessage').classList.remove('show');
    }
}

// Tabs
function initializeTabs() {
    const tabs = document.querySelectorAll('.config-tab');
    tabs.forEach(tab => {
        tab.addEventListener('click', () => {
            const targetTab = tab.dataset.tab;

            // Update active tab
            tabs.forEach(t => t.classList.remove('active'));
            tab.classList.add('active');

            // Update active content
            document.querySelectorAll('.config-content').forEach(content => {
                content.classList.remove('active');
            });
            document.getElementById(targetTab).classList.add('active');
        });
    });
}

// Presets
function initializePresets() {
    const presetButtons = document.querySelectorAll('.preset-btn');
    const descriptionDiv = document.getElementById('presetDescription');
    const warningDiv = document.getElementById('slowPresetWarning');

    presetButtons.forEach(btn => {
        btn.addEventListener('click', () => {
            const preset = btn.dataset.preset;

            // Update active preset
            presetButtons.forEach(b => b.classList.remove('active'));
            btn.classList.add('active');

            currentPreset = preset;

            // Show/hide warning for slow presets
            if (preset === 'intelligent') {
                warningDiv.style.display = 'block';
            } else {
                warningDiv.style.display = 'none';
            }

            // Update description based on preset
            const descriptions = {
                'intelligent': 'Intelligent Auto-Detection - Smart detection and adaptive processing (Fast: ~2-3 seconds)',
                'default': 'Default Pipeline - Standard preprocessing (Derasterize → Orientation → Denoise → Enhance → Binarize)',
                'ai-enhanced': 'AI-Enhanced Pipeline - With AI orientation & deblurring',
                'quick': 'Quick Processing - Fast: Orientation → Denoise → Binarize (Fastest option)',
                'quality': 'High Quality - Full pipeline with maximum quality settings'
            };

            descriptionDiv.innerHTML = `<strong>Current Pipeline:</strong> ${descriptions[preset] || PRESETS[preset].description}`;
        });
    });

    // Set initial description for quick preset
    descriptionDiv.innerHTML = `<strong>Current Pipeline:</strong> Quick Processing - Fast: Orientation → Denoise → Binarize (Recommended for speed)`;

    // Make sure warning is hidden initially
    if (warningDiv) {
        warningDiv.style.display = 'none';
    }
}

// Process Button
function initializeProcessButton() {
    const processBtn = document.getElementById('processBtn');
    processBtn.addEventListener('click', async () => {
        if (!selectedFile) {
            showError('Please select a file first');
            return;
        }

        await processFile();
    });
}

// Process File
async function processFile() {
    const loadingDiv = document.getElementById('loading');
    const errorDiv = document.getElementById('errorMessage');
    const successDiv = document.getElementById('successMessage');
    const resultsSection = document.getElementById('resultsSection');

    // Show loading
    loadingDiv.classList.add('show');
    errorDiv.classList.remove('show');
    successDiv.classList.remove('show');
    resultsSection.classList.remove('show');

    try {
        // Step 1: Upload file
        console.log('Step 1: Uploading file...');
        showSuccess('Uploading file...');
        const fileId = await uploadFile(selectedFile);
        console.log('File uploaded with ID:', fileId);

        // Step 2: Run preprocessing pipeline
        console.log('Step 2: Starting preprocessing pipeline...');
        successDiv.innerHTML = 'File uploaded! Running preprocessing pipeline...';
        const pipelineId = await runPipeline(fileId);
        console.log('Pipeline started with ID:', pipelineId);

        // Step 3: Poll for results
        console.log('Step 3: Polling for results...');
        successDiv.innerHTML = 'Pipeline started! Processing...';
        const results = await pollForResults(pipelineId);
        console.log('Results received:', results);

        // Display results
        displayResults(results);

        loadingDiv.classList.remove('show');
        showSuccess('Processing completed successfully! ✅');
        resultsSection.classList.add('show');

    } catch (error) {
        loadingDiv.classList.remove('show');
        console.error('Processing error:', error);
        showError(`Error: ${error.message}`);
    }
}

// Upload File
async function uploadFile(file) {
    const formData = new FormData();
    formData.append('file', file);

    const response = await fetch(`${API_BASE_URL}/v1/files/upload`, {
        method: 'POST',
        body: formData
    });

    if (!response.ok) {
        throw new Error(`Upload failed: ${response.statusText}`);
    }

    const data = await response.json();
    console.log('Upload response:', data);  // Debug log
    return data.id;  // API returns 'id', not 'file_id'
}

// Run Pipeline
async function runPipeline(fileId) {
    const preset = PRESETS[currentPreset];

    console.log(`Running pipeline: ${currentPreset}`, preset);

    // Check if using intelligent endpoint
    if (preset.use_intelligent_endpoint) {
        console.log('Using intelligent endpoint...');

        const controller = new AbortController();
        const timeoutId = setTimeout(() => controller.abort(), 300000); // 5 minute timeout

        try {
            const response = await fetch(`${API_BASE_URL}/v1/preprocess/intelligent/${fileId}`, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                signal: controller.signal
            });

            clearTimeout(timeoutId);

            if (!response.ok) {
                const errorData = await response.json().catch(() => ({ detail: response.statusText }));
                throw new Error(errorData.detail || 'Intelligent pipeline execution failed');
            }

            const data = await response.json();
            console.log('Pipeline response:', data);
            return data.pipeline_id;
        } catch (error) {
            clearTimeout(timeoutId);
            if (error.name === 'AbortError') {
                throw new Error('Request timeout - processing is taking too long. Please try with a smaller file or simpler pipeline.');
            }
            throw error;
        }
    }

    // Use standard configured pipeline
    const config = preset.config;

    console.log('Using standard pipeline with config:', config);

    const response = await fetch(`${API_BASE_URL}/v1/preprocess/${fileId}`, {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json'
        },
        body: JSON.stringify(config)  // Send config array directly
    });

    if (!response.ok) {
        const errorData = await response.json().catch(() => ({ detail: response.statusText }));
        throw new Error(errorData.detail || 'Pipeline execution failed');
    }

    const data = await response.json();
    console.log('Pipeline response:', data);
    return data.pipeline_id;
}

// Get Results
async function getResults(pipelineId) {
    const response = await fetch(`${API_BASE_URL}/v1/preprocess/pipeline/${pipelineId}`);

    if (!response.ok) {
        throw new Error('Failed to fetch results');
    }

    return await response.json();
}

// Poll for Results - keeps checking until pipeline completes
async function pollForResults(pipelineId, maxAttempts = 60, delayMs = 2000) {
    const successDiv = document.getElementById('successMessage');
    const loadingDiv = document.getElementById('loading');

    for (let attempt = 1; attempt <= maxAttempts; attempt++) {
        try {
            const elapsed = Math.round(attempt * delayMs / 1000);
            successDiv.innerHTML = `⏳ Processing your file... (${elapsed}s elapsed)`;

            // Update loading message too
            const loadingP = loadingDiv.querySelector('p');
            if (loadingP) {
                loadingP.textContent = `Processing your file... (${elapsed}s elapsed)`;
            }

            const results = await getResults(pipelineId);

            // Check if pipeline is complete
            if (results.status === 'completed' || results.results) {
                return results;
            }

            // If status is still processing, wait and try again
            if (results.status === 'processing' || results.status === 'pending') {
                await new Promise(resolve => setTimeout(resolve, delayMs));
                continue;
            }

            // If status is failed or unknown, throw error
            if (results.status === 'failed') {
                throw new Error(results.error || 'Pipeline processing failed');
            }

            // If we have results, return them (intelligent pipeline returns immediately)
            if (results.metrics && results.results) {
                return results;
            }

        } catch (error) {
            // If it's a 404, pipeline might still be processing
            if (error.message.includes('404') && attempt < maxAttempts) {
                await new Promise(resolve => setTimeout(resolve, delayMs));
                continue;
            }
            throw error;
        }
    }

    throw new Error('Processing timeout - pipeline took too long to complete (max 2 minutes)');
}

// Display Results
function displayResults(results) {
    const resultsGrid = document.getElementById('resultsGrid');
    resultsGrid.innerHTML = '';

    console.log('Displaying results:', results); // Debug log

    // Validate results structure
    if (!results || !results.results) {
        console.error('Invalid results structure:', results);
        resultsGrid.innerHTML = '<div class="error-message">⚠️ Invalid results received from server</div>';
        return;
    }

    // Display each page result
    Object.entries(results.results).forEach(([pageNum, pageData]) => {
        console.log(`Creating card for page ${pageNum}:`, pageData); // Debug log
        try {
            const card = createResultCard(pageNum, pageData, results.metrics);
            resultsGrid.appendChild(card);
        } catch (error) {
            console.error(`Error creating card for page ${pageNum}:`, error);
            const errorCard = document.createElement('div');
            errorCard.className = 'result-card';
            errorCard.innerHTML = `
                <h3>Page ${pageNum}</h3>
                <div class="error-message">⚠️ Error displaying result: ${error.message}</div>
            `;
            resultsGrid.appendChild(errorCard);
        }
    });
}

// Create Result Card
function createResultCard(pageNum, pageData, metrics) {
    const card = document.createElement('div');
    card.className = 'result-card';

    // Check if intelligent pipeline result
    const isIntelligent = pageData.decisions && pageData.report;

    if (isIntelligent) {
        // Intelligent pipeline display with before/after comparison
        const stageImages = pageData.report?.stage_images || {};
        const qualityComparison = pageData.report?.quality_comparison || {};
        const ocrComparison = pageData.report?.ocr_comparison || null;

        // Prepare safe OCR display values: only show mean confidence if words were detected.
        const origOcr = ocrComparison?.original || {};
        const procOcr = ocrComparison?.processed || {};
        const origWords = Number(origOcr.word_count || 0);
        const procWords = Number(procOcr.word_count || 0);
        const origConfDisplay = origWords > 0 && typeof origOcr.mean_confidence === 'number'
            ? `${origOcr.mean_confidence.toFixed(1)}%`
            : '—';
        const procConfDisplay = procWords > 0 && typeof procOcr.mean_confidence === 'number'
            ? `${procOcr.mean_confidence.toFixed(1)}%`
            : '—';
        const improvementDisplay = (origWords > 0 || procWords > 0) && typeof ocrComparison?.confidence_improvement === 'number'
            ? `${(ocrComparison.confidence_improvement).toFixed(1)}%`
            : '—';
        const decisions = Array.isArray(pageData.decisions) ? pageData.decisions : [];
        const processingLog = Array.isArray(pageData.processing_log) ? pageData.processing_log : [];

        card.innerHTML = `
            <h3>🧠 Page ${pageNum} - Intelligent Processing</h3>

            ${Object.keys(stageImages).length > 0 ? createComparisonViewer(stageImages, qualityComparison, pageNum) : ''}

            ${ocrComparison ? `
            <div class="result-info" style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; margin-top: 15px;">
                <h4>📊 OCR Accuracy Comparison</h4>
                <div class="info-item" style="border-bottom: 1px solid rgba(255,255,255,0.2); padding-bottom: 8px; margin-bottom: 8px;">
                    <span class="info-label" style="color: rgba(255,255,255,0.9);">Original Confidence:</span>
                    <span class="info-value" style="color: white; font-weight: bold;">${origConfDisplay}</span>
                </div>
                <div class="info-item" style="border-bottom: 1px solid rgba(255,255,255,0.2); padding-bottom: 8px; margin-bottom: 8px;">
                    <span class="info-label" style="color: rgba(255,255,255,0.9);">Processed Confidence:</span>
                    <span class="info-value" style="color: #4ade80; font-weight: bold;">${procConfDisplay}</span>
                </div>
                <div class="info-item" style="background: rgba(255,255,255,0.15); padding: 10px; border-radius: 8px; margin-top: 10px;">
                    <span class="info-label" style="color: rgba(255,255,255,0.9);">✨ Improvement:</span>
                    <span class="info-value" style="color: #4ade80; font-weight: bold; font-size: 1.1em;">${improvementDisplay.startsWith('-') ? improvementDisplay : (improvementDisplay === '—' ? '—' : `+${improvementDisplay}`)}</span>
                </div>
                <div class="info-item" style="margin-top: 8px;">
                    <span class="info-label" style="color: rgba(255,255,255,0.9);">Words Detected:</span>
                    <span class="info-value" style="color: white;">${ocrComparison.original?.word_count || 0} → ${ocrComparison.processed?.word_count || 0}</span>
                </div>
                <div class="info-item">
                    <span class="info-label" style="color: rgba(255,255,255,0.9);">Characters:</span>
                    <span class="info-value" style="color: white;">${ocrComparison.original?.total_characters || 0} → ${ocrComparison.processed?.total_characters || 0}</span>
                </div>
            </div>
            ` : ''}

            <div class="result-info">
                <h4>✅ Smart Decisions</h4>
                ${decisions.map(decision => `
                    <div class="decision-item ${decision.decision.toLowerCase()}">
                        <strong>${decision.stage.replace('_', ' ').toUpperCase()}</strong>
                        <span class="decision-badge ${decision.decision.toLowerCase()}">${decision.decision}</span>
                        <p>${decision.reason}</p>
                    </div>
                `).join('')}
            </div>

            <div class="step-results">
                <h4 style="color: #667eea; margin-bottom: 10px;">Processing Summary:</h4>
                <div class="info-item">
                    <span class="info-label">⏱️ Duration:</span>
                    <span class="info-value">${(pageData.processing_time_ms || 0).toFixed(1)}ms</span>
                </div>
                <div class="info-item">
                    <span class="info-label">✓ Applied:</span>
                    <span class="info-value">${pageData.stages_applied || 0} stages</span>
                </div>
                <div class="info-item">
                    <span class="info-label">📐 Input:</span>
                    <span class="info-value">${pageData.report?.input_shape?.join('×') || 'N/A'}</span>
                </div>
                <div class="info-item">
                    <span class="info-label">📐 Output:</span>
                    <span class="info-value">${pageData.report?.output_shape?.join('×') || 'N/A'}</span>
                </div>
            </div>

            <button class="download-btn" onclick="downloadImage('${pageData.output_image}', 'intelligent_page_${pageNum}.png')">
                ⬇️ Download Result
            </button>
        `;
    } else {
        // Standard pipeline display
        const finalResult = pageData.final_result || {};
        const steps = pageData.steps || [];
        const qualityComparison = pageData.quality_comparison || {};

        // Get the output URL from final_result or last step
        const outputUrl = finalResult.result_url || finalResult.output_url ||
                         (steps.length > 0 ? steps[steps.length - 1].result_url : null);

        if (!outputUrl) {
            card.innerHTML = `
                <h3>Page ${pageNum}</h3>
                <div class="error-message">⚠️ No output image generated</div>
            `;
            return card;
        }

        card.innerHTML = `
            <h3>Page ${pageNum}</h3>
            <img src="${outputUrl}" class="result-image" alt="Processed page ${pageNum}">

            <div class="result-info">
                <h4>Processing Info</h4>
                <div class="info-item">
                    <span class="info-label">Duration:</span>
                    <span class="info-value">${finalResult.duration_ms || 'N/A'}ms</span>
                </div>
                <div class="info-item">
                    <span class="info-label">Steps Applied:</span>
                    <span class="info-value">${steps.length}</span>
                </div>
                <div class="info-item">
                    <span class="info-label">Pipeline:</span>
                    <span class="info-value">${PRESETS[currentPreset]?.name || 'Custom'}</span>
                </div>
            </div>

            <div class="step-results">
                <h4 style="color: #667eea; margin-bottom: 10px;">Pipeline Steps:</h4>
                ${steps.map(step => `
                    <div class="step-result-item">
                        <h5>✓ ${step.step || step.name || 'Unknown'}</h5>
                        <span class="duration">${step.duration_ms || 0}ms</span>
                    </div>
                `).join('')}
            </div>

            <button class="download-btn" onclick="downloadImage('${outputUrl}', 'processed_page_${pageNum}.png')">
                ⬇️ Download Result
            </button>
        `;
    }

    return card;
}

// Download Image
function downloadImage(url, filename) {
    fetch(url)
        .then(response => response.blob())
        .then(blob => {
            const link = document.createElement('a');
            link.href = URL.createObjectURL(blob);
            link.download = filename;
            document.body.appendChild(link);
            link.click();
            document.body.removeChild(link);
        })
        .catch(err => {
            showError('Failed to download image');
            console.error('Download error:', err);
        });
}

// Create Before/After Comparison Viewer
function createComparisonViewer(stageImages, qualityComparison, pageId) {
    const original = stageImages.original?.image;
    const final = stageImages.final?.image;

    if (!original || !final) {
        return '';
    }

    // Get all available stage names
    const stages = Object.keys(stageImages).filter(key => stageImages[key]?.image);

    return `
        <div class="comparison-viewer">
            <h4 style="color: #667eea; margin-bottom: 15px;">📊 Before & After Comparison</h4>

            <div class="comparison-grid">
                <div class="comparison-item">
                    <h5 class="comparison-label before">Before</h5>
                    <img src="${original}" class="comparison-img" alt="Before">
                </div>
                <div class="comparison-item">
                    <h5 class="comparison-label after">After</h5>
                    <img src="${final}" class="comparison-img" alt="After">
                </div>
            </div>

            ${stages.length > 2 ? createStageSelector(stages, stageImages, pageId) : ''}
        </div>
    `;
}

// Create Stage Selector for intermediate images
function createStageSelector(stages, stageImages, pageId) {
    return `
        <div class="stage-selector">
            <strong style="width: 100%; text-align: center; margin-bottom: 10px; display: block;">View Processing Stages:</strong>
            ${stages.map(stage => `
                <button class="stage-btn ${stage === 'original' ? 'active' : ''}"
                        onclick="switchStage('${pageId}', '${stage}', ${JSON.stringify(stageImages).replace(/"/g, '&quot;')})">
                    ${formatStageName(stage)}
                </button>
            `).join('')}
        </div>
    `;
}

// Format stage name for display
function formatStageName(stage) {
    const names = {
        'original': '📷 Original',
        'after_noise_removal': '🧹 Denoised',
        'final': '✅ Final'
    };
    return names[stage] || stage.replace(/_/g, ' ').replace(/\b\w/g, l => l.toUpperCase());
}



// Switch between processing stages
function switchStage(pageId, stage, stageImages) {
    const viewer = document.getElementById(`comparison-${pageId}`);
    if (!viewer) return;

    const beforeImg = viewer.querySelector('.comparison-item:first-child img');
    const stageImage = stageImages[stage]?.image;

    if (stageImage && beforeImg) {
        beforeImg.src = stageImage;
    }

    // Update active button
    const buttons = viewer.parentElement.querySelectorAll('.stage-btn');
    buttons.forEach(btn => {
        btn.classList.remove('active');
        if (btn.textContent.includes(formatStageName(stage).split(' ')[1])) {
            btn.classList.add('active');
        }
    });
}

// Show Error
function showError(message) {
    const errorDiv = document.getElementById('errorMessage');
    errorDiv.textContent = message;
    errorDiv.classList.add('show');

    setTimeout(() => {
        errorDiv.classList.remove('show');
    }, 5000);
}

// Show Success
function showSuccess(message) {
    const successDiv = document.getElementById('successMessage');
    successDiv.textContent = message;
    successDiv.classList.add('show');
}

// Format File Size
function formatFileSize(bytes) {
    if (bytes === 0) return '0 Bytes';
    const k = 1024;
    const sizes = ['Bytes', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return Math.round(bytes / Math.pow(k, i) * 100) / 100 + ' ' + sizes[i];
}
