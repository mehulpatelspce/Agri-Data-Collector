// -------------------------------------------------------------
// Global Application State
// -------------------------------------------------------------
let activeTab = 'dashboard';
let statusPollInterval = null;
let lossChart = null;
let trainingActive = false;

// -------------------------------------------------------------
// Initialization & Tab Switching
// -------------------------------------------------------------
document.addEventListener('DOMContentLoaded', () => {
    initChart();
    // Poll status initially to recover UI state if server is already running/finished
    pollTrainingStatus();
    statusPollInterval = setInterval(pollTrainingStatus, 2000);
});

function switchTab(tabId) {
    activeTab = tabId;
    
    // Toggle tab buttons
    document.querySelectorAll('.nav-item').forEach(btn => {
        btn.classList.remove('active');
    });
    document.getElementById(`tab-btn-${tabId}`).classList.add('active');

    // Toggle tab sections
    document.querySelectorAll('.tab-content').forEach(section => {
        section.classList.remove('active');
    });
    document.getElementById(`tab-${tabId}`).classList.add('active');
}

// -------------------------------------------------------------
// Chart.js Configuration
// -------------------------------------------------------------
function initChart() {
    const ctx = document.getElementById('lossChart').getContext('2d');
    
    lossChart = new Chart(ctx, {
        type: 'line',
        data: {
            labels: [],
            datasets: [
                {
                    label: 'Training Loss',
                    data: [],
                    borderColor: '#14b8a6', // Teal
                    backgroundColor: 'rgba(20, 184, 166, 0.05)',
                    borderWidth: 2,
                    tension: 0.3,
                    fill: true,
                    spanGaps: true
                },
                {
                    label: 'Validation Loss',
                    data: [],
                    borderColor: '#10b981', // Emerald
                    backgroundColor: 'transparent',
                    borderWidth: 2,
                    borderDash: [5, 5],
                    tension: 0.3,
                    spanGaps: true
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                x: {
                    grid: { color: 'rgba(255, 255, 255, 0.05)' },
                    title: { display: true, text: 'Training Steps', color: '#9ca3af' },
                    ticks: { color: '#9ca3af' }
                },
                y: {
                    grid: { color: 'rgba(255, 255, 255, 0.05)' },
                    title: { display: true, text: 'Cross-Entropy Loss', color: '#9ca3af' },
                    ticks: { color: '#9ca3af' }
                }
            },
            plugins: {
                legend: {
                    labels: { color: '#f3f4f6', font: { family: 'Outfit' } }
                }
            }
        }
    });
}

function updateChart(metrics) {
    if (!lossChart) return;
    
    const steps = [];
    const trainLosses = [];
    const valLosses = [];
    
    metrics.forEach(m => {
        steps.push(`Step ${m.step} (Ep ${m.epoch})`);
        trainLosses.push(m.loss !== undefined ? m.loss : null);
        valLosses.push(m.eval_loss !== undefined ? m.eval_loss : null);
    });
    
    lossChart.data.labels = steps;
    lossChart.data.datasets[0].data = trainLosses;
    lossChart.data.datasets[1].data = valLosses;
    lossChart.update();
}

// -------------------------------------------------------------
// Training Control Operations
// -------------------------------------------------------------
async function startTraining() {
    const btn = document.getElementById('btn-start-train');
    btn.disabled = true;
    
    try {
        const response = await fetch('/api/train', { method: 'POST' });
        const data = await response.json();
        
        appendTerminal("\n[System] Preprocessing and training triggered...");
        
        // Start polling frequently
        if (statusPollInterval) clearInterval(statusPollInterval);
        pollTrainingStatus();
        statusPollInterval = setInterval(pollTrainingStatus, 1500);
        
    } catch (err) {
        appendTerminal(`\n[System Error] Failed to contact server: ${err.message}`);
        btn.disabled = false;
    }
}

async function pollTrainingStatus() {
    try {
        const response = await fetch('/api/train/status');
        const data = await response.json();
        
        const pulse = document.getElementById('status-pulse');
        const label = document.getElementById('status-label');
        const btn = document.getElementById('btn-start-train');
        const term = document.getElementById('terminal-body');
        
        // Update Terminal Logs
        if (data.logs) {
            term.textContent = data.logs;
            // Only auto-scroll down if scrolled close to bottom
            term.scrollTop = term.scrollHeight;
        }
        
        // Update Chart
        if (data.metrics && data.metrics.length > 0) {
            updateChart(data.metrics);
        }
        
        // Update Status States
        if (data.status === 'running') {
            trainingActive = true;
            pulse.className = 'status-pulse running';
            label.textContent = 'Preprocessing / Training in progress...';
            btn.disabled = true;
        } else if (data.status === 'completed') {
            pulse.className = 'status-pulse';
            pulse.style.backgroundColor = '#10b981';
            pulse.style.boxShadow = '0 0 10px #10b981';
            label.textContent = 'Training Completed successfully!';
            btn.disabled = false;
            if (trainingActive) {
                trainingActive = false;
                appendTerminal("\n[System] Training completed! You can now use the Chat tab to query the model.");
            }
        } else if (data.status === 'failed') {
            pulse.className = 'status-pulse failed';
            label.textContent = 'Training Failed';
            btn.disabled = false;
            if (trainingActive) {
                trainingActive = false;
                appendTerminal(`\n[System Error] Pipeline failed. Error: ${data.error}`);
            }
        } else {
            pulse.className = 'status-pulse';
            pulse.style.backgroundColor = '#10b981';
            pulse.style.boxShadow = 'none';
            label.textContent = 'Ready to train';
            btn.disabled = false;
        }
        
    } catch (err) {
        console.error("Error polling training status:", err);
    }
}

function appendTerminal(text) {
    const term = document.getElementById('terminal-body');
    term.textContent += text;
    term.scrollTop = term.scrollHeight;
}

// -------------------------------------------------------------
// Chat Bot Operations
// -------------------------------------------------------------
function useQuickPrompt(text) {
    const input = document.getElementById('chat-input');
    input.value = text;
    sendPrompt();
}

async function sendPrompt() {
    const input = document.getElementById('chat-input');
    const prompt = input.value.trim();
    if (!prompt) return;
    
    // Clear input
    input.value = '';
    
    // Append user message to both panes
    appendMessage('user', prompt, 'messages-base');
    appendMessage('user', prompt, 'messages-tuned');
    
    // Add loading spinners
    const baseLoadId = addLoadingIndicator('messages-base');
    const tunedLoadId = addLoadingIndicator('messages-tuned');
    
    // Concurrently fetch from both base and fine-tuned models
    const basePromise = fetchModelResponse('base', prompt, baseLoadId, 'messages-base');
    const tunedPromise = fetchModelResponse('fine_tuned', prompt, tunedLoadId, 'messages-tuned');
    
    await Promise.all([basePromise, tunedPromise]);
}

async function fetchModelResponse(modelType, prompt, loaderId, messageBoxId) {
    const box = document.getElementById(messageBoxId);
    const loader = document.getElementById(loaderId);
    
    try {
        const response = await fetch('/api/chat', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ prompt: prompt, model_type: modelType })
        });
        
        const data = await response.json();
        
        if (loader) loader.remove();
        
        if (!response.ok) {
            appendMessage('error', data.response || data.error, messageBoxId);
        } else {
            const footerText = data.generation_time_sec ? `Generated in ${data.generation_time_sec}s` : '';
            appendMessage('assistant', data.response, messageBoxId, footerText);
        }
    } catch (err) {
        if (loader) loader.remove();
        appendMessage('error', `Failed to generate response: ${err.message}`, messageBoxId);
    }
}

function appendMessage(role, text, containerId, footer = '') {
    const container = document.getElementById(containerId);
    const msgDiv = document.createElement('div');
    msgDiv.className = `message ${role}-msg`;
    
    const p = document.createElement('p');
    p.textContent = text;
    msgDiv.appendChild(p);
    
    if (footer) {
        const span = document.createElement('span');
        span.className = 'chat-pane-time';
        span.textContent = footer;
        msgDiv.appendChild(span);
    }
    
    container.appendChild(msgDiv);
    container.scrollTop = container.scrollHeight;
}

function addLoadingIndicator(containerId) {
    const container = document.getElementById(containerId);
    const loadDiv = document.createElement('div');
    const loadId = 'loader-' + Math.random().toString(36).substr(2, 9);
    loadDiv.id = loadId;
    loadDiv.className = 'message assistant-msg';
    
    // Add flashing dots spinner
    loadDiv.innerHTML = `<p class="loading-dots">Generating response<span>.</span><span>.</span><span>.</span></p>`;
    
    container.appendChild(loadDiv);
    container.scrollTop = container.scrollHeight;
    return loadId;
}
