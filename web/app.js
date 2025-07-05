// ===================================================================
// TENSO-METRIC DASHBOARD — Client Application
// ===================================================================

const API = '';  // Same origin — FastAPI serves static + API

// ============================= STATE =============================

const state = {
    connected: false,
    lastQuery: null,
    baselineResults: [],
    tensorResults: [],
    feedbackGood: new Set(),
    feedbackBad: new Set(),
    rules: [],
    statsInterval: null,
    umapData: null,
};

// Topic color palette — 8 distinct colors for clusters
const TOPIC_COLORS = {
    python:       '#00d4aa',
    ml:           '#b388ff',
    sysadmin:     '#ff9944',
    physics:      '#4488ff',
    cooking:      '#ff4466',
    music:        '#ffd866',
    finance:      '#00aaff',
    medicine:     '#ff66aa',
    _default:     '#8888a0',
};

function getTopicColor(topic) {
    if (!topic) return TOPIC_COLORS._default;
    const key = topic.toLowerCase().replace(/[^a-z]/g, '');
    for (const [k, v] of Object.entries(TOPIC_COLORS)) {
        if (key.includes(k) || k.includes(key)) return v;
    }
    // Hash-based fallback
    const colors = Object.values(TOPIC_COLORS).filter(c => c !== TOPIC_COLORS._default);
    let hash = 0;
    for (let i = 0; i < topic.length; i++) hash = ((hash << 5) - hash + topic.charCodeAt(i)) | 0;
    return colors[Math.abs(hash) % colors.length];
}

// ============================= INIT =============================

document.addEventListener('DOMContentLoaded', () => {
    checkHealth();
    state.statsInterval = setInterval(refreshStats, 5000);
    initSlider();
    initEmptyUMAP();
});

function initSlider() {
    const slider = document.getElementById('rule-boost');
    const display = document.getElementById('rule-boost-value');
    slider.addEventListener('input', () => {
        display.textContent = parseFloat(slider.value).toFixed(2);
    });
}

// ============================= HEALTH & STATS =============================

async function checkHealth() {
    try {
        const resp = await fetch(`${API}/api/health`);
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        const data = await resp.json();
        setConnected(true);
        updateStats(data);
    } catch (err) {
        setConnected(false);
        console.error('Health check failed:', err);
    }
}

async function refreshStats() {
    try {
        const resp = await fetch(`${API}/api/health`);
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        const data = await resp.json();
        setConnected(true);
        updateStats(data);
    } catch {
        setConnected(false);
    }
}

function setConnected(connected) {
    state.connected = connected;
    const dot = document.getElementById('status-dot');
    const text = document.getElementById('status-text');
    if (connected) {
        dot.classList.add('connected');
        text.textContent = 'Connected';
    } else {
        dot.classList.remove('connected');
        text.textContent = 'Disconnected';
    }
}

function updateStats(data) {
    // The health endpoint may return stats directly or nested
    const stats = data.stats || data;
    setStatSafe('stat-memories', stats.memory_count ?? stats.memories ?? '--');
    setStatSafe('stat-training', stats.training_steps ?? stats.metric_updates ?? '--');
    setStatSafe('stat-anchors', stats.lambda_anchors ?? stats.anchors ?? '--');
    setStatSafe('stat-cache', stats.cache_hits ?? stats.embed_cache_size ?? '--');
    setStatSafe('stat-curvature', stats.curvature_active != null
        ? (stats.curvature_active ? 'ON' : 'OFF')
        : '--');
    setStatSafe('stat-latency', stats.avg_latency_ms != null
        ? `${stats.avg_latency_ms.toFixed(1)}ms`
        : '--');

    if (data.version) {
        document.getElementById('status-version').textContent = `v${data.version}`;
    }
}

function setStatSafe(id, value) {
    const el = document.getElementById(id);
    if (el) el.textContent = value;
}

// ============================= QUERY & COMPARE =============================

async function runCompare() {
    const queryText = document.getElementById('query-text').value.trim();
    if (!queryText) {
        toast('Enter a query first', 'error');
        return;
    }

    const contextText = document.getElementById('context-text').value.trim();
    const useGeodesic = document.getElementById('geodesic-toggle').checked;
    const btn = document.getElementById('btn-query');

    btn.classList.add('loading');
    btn.disabled = true;

    const payload = {
        text: queryText,
        context: contextText ? contextText.split('.').map(s => s.trim()).filter(Boolean) : [],
        use_geodesic: useGeodesic,
        top_k: 10,
    };

    state.lastQuery = queryText;
    state.feedbackGood.clear();
    state.feedbackBad.clear();

    try {
        const resp = await fetch(`${API}/api/query/compare`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload),
        });

        if (!resp.ok) {
            const errData = await resp.json().catch(() => ({}));
            throw new Error(errData.detail || `HTTP ${resp.status}`);
        }

        const data = await resp.json();
        displayResults(data);
        toast('Query complete', 'success');
    } catch (err) {
        toast(`Query failed: ${err.message}`, 'error');
        console.error('Query error:', err);
    } finally {
        btn.classList.remove('loading');
        btn.disabled = false;
    }
}

function displayResults(data) {
    const panel = document.getElementById('results-panel');
    panel.style.display = '';

    const baseline = data.baseline || [];
    const tensor = data.tensor || data.tenso_metric || [];

    state.baselineResults = baseline;
    state.tensorResults = tensor;

    // Render columns
    renderResultColumn('baseline-results', baseline, 'dim', false);
    renderResultColumn('tensor-results', tensor, 'teal', true);

    // Averages
    const bAvg = baseline.length ? (baseline.reduce((s, r) => s + (r.score || 0), 0) / baseline.length) : 0;
    const tAvg = tensor.length ? (tensor.reduce((s, r) => s + (r.score || 0), 0) / tensor.length) : 0;

    document.getElementById('baseline-avg').textContent = `avg: ${bAvg.toFixed(4)}`;
    document.getElementById('tensor-avg').textContent = `avg: ${tAvg.toFixed(4)}`;

    // Comparison banner
    const banner = document.getElementById('comparison-banner');
    banner.style.display = '';

    const improvement = bAvg > 0 ? ((tAvg - bAvg) / bAvg * 100) : 0;
    const bTexts = new Set(baseline.map(r => r.id || r.text));
    const tTexts = new Set(tensor.map(r => r.id || r.text));
    const uniqueFinds = [...tTexts].filter(t => !bTexts.has(t)).length;

    setEl('cmp-baseline-avg', bAvg.toFixed(4), 'neutral');
    setEl('cmp-tensor-avg', tAvg.toFixed(4), tAvg > bAvg ? 'positive' : 'neutral');
    setEl('cmp-improvement', `${improvement >= 0 ? '+' : ''}${improvement.toFixed(1)}%`,
        improvement > 0 ? 'positive' : improvement < 0 ? 'negative' : 'neutral');
    setEl('cmp-unique', uniqueFinds.toString(), uniqueFinds > 0 ? 'positive' : 'neutral');

    // Show feedback row
    document.getElementById('feedback-row').style.display = '';
}

function setEl(id, text, cls) {
    const el = document.getElementById(id);
    el.textContent = text;
    el.className = `value ${cls}`;
}

function renderResultColumn(containerId, results, barClass, showFeedback) {
    const container = document.getElementById(containerId);

    if (!results.length) {
        container.innerHTML = `
            <div class="empty-state">
                <div class="icon">&#x2736;</div>
                <div class="message">No results returned</div>
            </div>`;
        return;
    }

    container.innerHTML = results.map((r, i) => {
        const score = r.score || 0;
        const pct = Math.min(score * 100, 100);
        const text = r.text || r.content || '';
        const hop = r.hop ?? r.hop_number ?? null;
        const topic = r.topic || r.metadata?.topic || '';
        const rid = r.id || `result-${i}`;

        const breakdown = r.breakdown || r.score_breakdown || {};
        const metric = breakdown.metric ?? breakdown.base ?? null;
        const curvature = breakdown.curvature ?? breakdown.context ?? null;
        const lambda = breakdown.lambda ?? breakdown.anchor ?? null;
        const importance = breakdown.importance ?? breakdown.stress_energy ?? null;

        return `
            <div class="result-card" style="animation-delay: ${i * 0.06}s" data-id="${rid}">
                <div class="result-header">
                    <span class="result-rank">#${i + 1}</span>
                    <div class="result-badges">
                        ${hop != null ? `<span class="badge badge-hop">HOP ${hop}</span>` : ''}
                        ${topic ? `<span class="badge badge-topic">${escapeHtml(topic)}</span>` : ''}
                        ${lambda && lambda > 0.01 ? '<span class="badge badge-boosted">&Lambda;</span>' : ''}
                    </div>
                </div>
                <div class="score-bar-container">
                    <div class="score-bar-label">
                        <span class="label">score</span>
                        <span class="value">${score.toFixed(4)}</span>
                    </div>
                    <div class="score-bar">
                        <div class="score-bar-fill ${barClass}" style="width: 0%"
                             data-target-width="${pct}%"></div>
                    </div>
                </div>
                <div class="result-text">${escapeHtml(truncate(text, 200))}</div>
                <div class="score-breakdown">
                    <div class="score-item">
                        <div class="score-item-label">metric</div>
                        <div class="score-item-value">${metric != null ? metric.toFixed(3) : '--'}</div>
                    </div>
                    <div class="score-item">
                        <div class="score-item-label">curve</div>
                        <div class="score-item-value">${curvature != null ? curvature.toFixed(3) : '--'}</div>
                    </div>
                    <div class="score-item">
                        <div class="score-item-label">&lambda;</div>
                        <div class="score-item-value">${lambda != null ? lambda.toFixed(3) : '--'}</div>
                    </div>
                    <div class="score-item">
                        <div class="score-item-label">T<sub>&mu;&nu;</sub></div>
                        <div class="score-item-value">${importance != null ? importance.toFixed(3) : '--'}</div>
                    </div>
                </div>
                ${showFeedback ? `
                <div class="result-actions">
                    <button class="btn-feedback thumbs-up" onclick="toggleFeedback('${rid}', 'good', this)">
                        <span class="icon">&#x1F44D;</span> Good
                    </button>
                    <button class="btn-feedback thumbs-down" onclick="toggleFeedback('${rid}', 'bad', this)">
                        <span class="icon">&#x1F44E;</span> Bad
                    </button>
                </div>` : ''}
            </div>`;
    }).join('');

    // Animate score bars
    requestAnimationFrame(() => {
        setTimeout(() => {
            container.querySelectorAll('.score-bar-fill').forEach(bar => {
                bar.style.width = bar.dataset.targetWidth;
            });
        }, 50);
    });
}

// ============================= FEEDBACK =============================

function toggleFeedback(resultId, type, btn) {
    const card = btn.closest('.result-card');
    const upBtn = card.querySelector('.thumbs-up');
    const downBtn = card.querySelector('.thumbs-down');

    if (type === 'good') {
        if (state.feedbackGood.has(resultId)) {
            state.feedbackGood.delete(resultId);
            upBtn.classList.remove('active');
        } else {
            state.feedbackGood.add(resultId);
            state.feedbackBad.delete(resultId);
            upBtn.classList.add('active');
            downBtn.classList.remove('active');
        }
    } else {
        if (state.feedbackBad.has(resultId)) {
            state.feedbackBad.delete(resultId);
            downBtn.classList.remove('active');
        } else {
            state.feedbackBad.add(resultId);
            state.feedbackGood.delete(resultId);
            downBtn.classList.add('active');
            upBtn.classList.remove('active');
        }
    }
}

async function submitFeedback() {
    if (!state.lastQuery) {
        toast('No active query for feedback', 'error');
        return;
    }
    if (state.feedbackGood.size === 0 && state.feedbackBad.size === 0) {
        toast('Select at least one result as good or bad', 'error');
        return;
    }

    try {
        const resp = await fetch(`${API}/api/feedback`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                query: state.lastQuery,
                good_ids: [...state.feedbackGood],
                bad_ids: [...state.feedbackBad],
            }),
        });

        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        const data = await resp.json();
        toast(`Feedback submitted: ${data.updates || 'processed'}`, 'success');
        refreshStats();
    } catch (err) {
        toast(`Feedback failed: ${err.message}`, 'error');
    }
}

// ============================= ADD MEMORY =============================

async function addMemory() {
    const text = document.getElementById('memory-text').value.trim();
    const topic = document.getElementById('memory-topic').value.trim();

    if (!text) {
        toast('Enter memory text', 'error');
        return;
    }

    try {
        const resp = await fetch(`${API}/api/memories`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                text: text,
                metadata: topic ? { topic } : {},
            }),
        });

        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        const data = await resp.json();
        toast(`Memory stored: ${data.id || 'OK'}`, 'success');
        document.getElementById('memory-text').value = '';
        document.getElementById('memory-topic').value = '';
        refreshStats();
    } catch (err) {
        toast(`Failed to store memory: ${err.message}`, 'error');
    }
}

// ============================= RULES =============================

async function addRule() {
    const text = document.getElementById('rule-text').value.trim();
    const boost = parseFloat(document.getElementById('rule-boost').value);

    if (!text) {
        toast('Enter a rule', 'error');
        return;
    }

    try {
        const resp = await fetch(`${API}/api/rules`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ text, boost }),
        });

        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        const data = await resp.json();

        // Add to local list
        state.rules.push({ text, boost, id: data.id || state.rules.length });
        renderRules();
        document.getElementById('rule-text').value = '';
        toast('Lambda rule encoded', 'success');
        refreshStats();
    } catch (err) {
        toast(`Failed to add rule: ${err.message}`, 'error');
    }
}

function renderRules() {
    const container = document.getElementById('rules-list');
    container.innerHTML = state.rules.map((r, i) => `
        <span class="rule-tag">
            ${escapeHtml(truncate(r.text, 50))}
            <span class="boost">+${r.boost.toFixed(2)}</span>
            <span class="remove" onclick="removeRule(${i})">&times;</span>
        </span>
    `).join('');
}

function removeRule(index) {
    state.rules.splice(index, 1);
    renderRules();
}

// ============================= UMAP VISUALIZATION =============================

function initEmptyUMAP() {
    const layout = getPlotlyLayout();
    Plotly.newPlot('umap-chart', [], layout, { responsive: true, displaylogo: false });
}

async function loadUMAP() {
    const btn = document.getElementById('btn-umap');
    btn.classList.add('loading');
    btn.disabled = true;

    try {
        const resp = await fetch(`${API}/api/umap`);
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        const data = await resp.json();
        state.umapData = data;
        renderUMAP(data);
        toast('UMAP projection loaded', 'success');
    } catch (err) {
        toast(`UMAP failed: ${err.message}`, 'error');
        console.error('UMAP error:', err);
    } finally {
        btn.classList.remove('loading');
        btn.disabled = false;
    }
}

function renderUMAP(data) {
    const points = data.points || [];
    const queryPoint = data.query_point || null;
    const geodesicPaths = data.geodesic_paths || [];
    const showPaths = document.getElementById('show-geodesic-paths').checked;

    if (!points.length) {
        toast('No embedding data to visualize', 'error');
        return;
    }

    // Group points by topic
    const topicGroups = {};
    points.forEach(p => {
        const topic = p.topic || p.metadata?.topic || 'unknown';
        if (!topicGroups[topic]) topicGroups[topic] = { x: [], y: [], texts: [], ids: [] };
        topicGroups[topic].x.push(p.x);
        topicGroups[topic].y.push(p.y);
        topicGroups[topic].texts.push(truncate(p.text || p.label || '', 60));
        topicGroups[topic].ids.push(p.id || '');
    });

    const traces = [];

    // Memory point clusters
    for (const [topic, group] of Object.entries(topicGroups)) {
        traces.push({
            x: group.x,
            y: group.y,
            text: group.texts,
            customdata: group.ids,
            type: 'scatter',
            mode: 'markers',
            name: topic,
            marker: {
                color: getTopicColor(topic),
                size: 7,
                opacity: 0.7,
                line: { width: 0.5, color: 'rgba(255,255,255,0.1)' },
            },
            hovertemplate: '<b>%{text}</b><br>Topic: ' + topic + '<br>(%{x:.2f}, %{y:.2f})<extra></extra>',
        });
    }

    // Query point
    if (queryPoint) {
        traces.push({
            x: [queryPoint.x],
            y: [queryPoint.y],
            text: [queryPoint.text || 'QUERY'],
            type: 'scatter',
            mode: 'markers+text',
            name: 'Query',
            textposition: 'top center',
            textfont: { color: '#00d4aa', size: 11, family: 'system-ui' },
            marker: {
                color: '#00d4aa',
                size: 14,
                symbol: 'diamond',
                line: { width: 2, color: '#00ffcc' },
            },
            hovertemplate: '<b>QUERY</b><br>%{text}<br>(%{x:.2f}, %{y:.2f})<extra></extra>',
        });
    }

    // Geodesic paths
    if (showPaths && geodesicPaths.length > 0) {
        geodesicPaths.forEach((path, i) => {
            if (path.x && path.x.length >= 2) {
                traces.push({
                    x: path.x,
                    y: path.y,
                    type: 'scatter',
                    mode: 'lines+markers',
                    name: `Path ${i + 1}`,
                    line: {
                        color: 'rgba(0, 212, 170, 0.4)',
                        width: 2,
                        dash: 'dot',
                    },
                    marker: {
                        color: 'rgba(0, 212, 170, 0.6)',
                        size: 4,
                    },
                    hoverinfo: 'skip',
                    showlegend: false,
                });
            }
        });
    }

    // Curvature contour overlay (if data provides it)
    if (data.curvature_grid) {
        const cg = data.curvature_grid;
        traces.unshift({
            x: cg.x,
            y: cg.y,
            z: cg.z,
            type: 'contour',
            colorscale: [
                [0, 'rgba(0,0,0,0)'],
                [0.3, 'rgba(0,212,170,0.02)'],
                [0.6, 'rgba(0,212,170,0.06)'],
                [1, 'rgba(0,212,170,0.12)'],
            ],
            showscale: false,
            hoverinfo: 'skip',
            contours: {
                coloring: 'heatmap',
                showlines: true,
                showlabels: false,
            },
            line: { color: 'rgba(0,212,170,0.1)', width: 0.5 },
            name: 'Curvature',
            showlegend: false,
        });
    }

    const layout = getPlotlyLayout();
    Plotly.react('umap-chart', traces, layout, { responsive: true, displaylogo: false });
}

function getPlotlyLayout() {
    return {
        paper_bgcolor: 'rgba(10, 10, 20, 0)',
        plot_bgcolor: 'rgba(15, 15, 25, 0.5)',
        font: { family: 'system-ui', color: '#8888a0', size: 11 },
        margin: { l: 40, r: 20, t: 20, b: 40 },
        xaxis: {
            gridcolor: 'rgba(255,255,255,0.03)',
            zerolinecolor: 'rgba(255,255,255,0.06)',
            title: { text: 'UMAP-1', font: { size: 10 } },
        },
        yaxis: {
            gridcolor: 'rgba(255,255,255,0.03)',
            zerolinecolor: 'rgba(255,255,255,0.06)',
            title: { text: 'UMAP-2', font: { size: 10 } },
        },
        legend: {
            bgcolor: 'rgba(10,10,20,0.8)',
            bordercolor: 'rgba(0,212,170,0.15)',
            borderwidth: 1,
            font: { size: 10, color: '#8888a0' },
            x: 1,
            xanchor: 'right',
            y: 1,
        },
        hovermode: 'closest',
        dragmode: 'pan',
    };
}

// ============================= TOAST NOTIFICATIONS =============================

function toast(message, type = 'info') {
    const container = document.getElementById('toast-container');
    const el = document.createElement('div');
    el.className = `toast ${type}`;
    el.textContent = message;
    container.appendChild(el);

    // Remove after animation completes
    setTimeout(() => {
        if (el.parentNode) el.parentNode.removeChild(el);
    }, 3500);
}

// ============================= UTILITIES =============================

function escapeHtml(str) {
    const div = document.createElement('div');
    div.textContent = str;
    return div.innerHTML;
}

function truncate(str, max) {
    if (!str) return '';
    return str.length > max ? str.slice(0, max) + '...' : str;
}

// ============================= TAB SWITCHING =============================

function switchTab(tabName) {
    // Hide all tab contents
    document.querySelectorAll('.tab-content').forEach(function(el) {
        el.classList.remove('active');
    });
    document.querySelectorAll('.tab-btn').forEach(function(el) {
        el.classList.remove('active');
    });

    // Show selected tab
    var tab = document.getElementById('tab-' + tabName);
    if (tab) tab.classList.add('active');

    // Activate button
    document.querySelectorAll('.tab-btn').forEach(function(btn) {
        if (btn.textContent.trim().toLowerCase() === tabName) {
            btn.classList.add('active');
        }
    });

    // If switching to chat, initialize it
    if (tabName === 'chat' && !chatState.sessionId) {
        initChat();
    }
}
