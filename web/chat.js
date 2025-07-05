// ===================================================================
// TENSO-METRIC CHAT PANEL — Client Application
// ===================================================================

const chatState = {
    sessionId: null,
    turn: 0,
    messages: [],
    currentModel: null,
    abMode: false,
    metricsHistory: [],
    metricsInterval: null,
    feedbackSets: {},  // turn -> { good: Set, bad: Set }
};

// ============================= INIT =============================

function initChat() {
    chatState.sessionId = 'session_' + Date.now() + '_' + Math.random().toString(36).slice(2, 8);
    chatState.turn = 0;
    chatState.messages = [];
    chatState.feedbackSets = {};
    loadModels();
    pollMetrics();
    if (!chatState.metricsInterval) {
        chatState.metricsInterval = setInterval(pollMetrics, 5000);
    }
}

// ============================= MODELS =============================

async function loadModels() {
    const select = document.getElementById('chat-model');
    if (!select) return;

    try {
        const resp = await fetch(API + '/api/models');
        if (!resp.ok) return;
        const data = await resp.json();
        const models = data.models || data || [];

        // Keep the auto-detect option, clear the rest
        while (select.options.length > 1) {
            select.remove(1);
        }

        models.forEach(function(m) {
            const opt = document.createElement('option');
            const name = typeof m === 'string' ? m : (m.name || m.id || '');
            opt.value = name;
            opt.textContent = name;
            select.appendChild(opt);
        });
    } catch (err) {
        console.error('Failed to load models:', err);
    }
}

// ============================= SEND CHAT =============================

async function sendChat() {
    var inputEl = document.getElementById('chat-input');
    var message = inputEl.value.trim();
    if (!message) return;

    inputEl.value = '';
    chatState.turn++;

    // Append user bubble
    var messagesEl = document.getElementById('chat-messages');
    clearEmptyState(messagesEl);
    appendMessage(messagesEl, 'user', message);

    // Show typing indicator
    var typingEl = showTyping(messagesEl);

    // Build payload
    var model = document.getElementById('chat-model').value || null;
    var payload = {
        message: message,
        session_id: chatState.sessionId,
        ab_mode: chatState.abMode,
        turn: chatState.turn,
    };
    if (model) payload.model = model;

    try {
        var resp = await fetch(API + '/api/chat', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload),
        });

        hideTyping(typingEl);

        if (!resp.ok) {
            var errData = {};
            try { errData = await resp.json(); } catch(e) {}
            throw new Error(errData.detail || 'HTTP ' + resp.status);
        }

        var data = await resp.json();
        var content = data.response || data.message || data.content || '';
        var retrieval = data.retrieval || data.retrieved || [];
        var lambdaEvent = data.lambda_event || null;
        var baseline = chatState.abMode ? (data.baseline || null) : null;

        // Store message
        chatState.messages.push({
            role: 'user',
            content: message,
            turn: chatState.turn,
        });
        chatState.messages.push({
            role: 'assistant',
            content: content,
            retrieval: retrieval,
            lambdaEvent: lambdaEvent,
            baseline: baseline,
            turn: chatState.turn,
        });

        // Render assistant message
        appendMessage(messagesEl, 'assistant', content, retrieval, lambdaEvent, baseline);

        // Lambda toast
        if (lambdaEvent) {
            showLambdaToast(lambdaEvent);
        }

        // Update live metrics if provided
        if (data.metrics) {
            updateLiveMetrics(data.metrics);
        }

        // Scroll to bottom
        messagesEl.scrollTop = messagesEl.scrollHeight;

    } catch (err) {
        hideTyping(typingEl);
        toast('Chat failed: ' + err.message, 'error');
        console.error('Chat error:', err);
    }
}

// ============================= FEEDBACK =============================

async function sendChatFeedback(queryText, goodIds, badIds, turnNum) {
    try {
        var resp = await fetch(API + '/api/chat/feedback', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                query: queryText,
                good_ids: goodIds,
                bad_ids: badIds,
                session_id: chatState.sessionId,
                turn: turnNum,
            }),
        });

        if (!resp.ok) throw new Error('HTTP ' + resp.status);
        var data = await resp.json();

        // Show brief feedback indicator
        toast('Feedback recorded: ' + (data.updates || 'OK'), 'success');

        // Trigger metrics refresh
        pollMetrics();
    } catch (err) {
        toast('Feedback failed: ' + err.message, 'error');
    }
}

// ============================= RENDER MESSAGES =============================

function clearEmptyState(container) {
    var empty = container.querySelector('.empty-state');
    if (empty) empty.remove();
}

function appendMessage(container, role, content, retrieval, lambdaEvent, baseline) {
    var msgDiv = document.createElement('div');
    msgDiv.className = 'chat-message ' + role;

    var labelText = role === 'user' ? 'You' : 'Tensor Field';
    var labelDiv = document.createElement('div');
    labelDiv.className = 'msg-label';
    labelDiv.textContent = labelText;

    var bubbleDiv = document.createElement('div');
    bubbleDiv.className = 'msg-bubble';
    bubbleDiv.innerHTML = formatContent(content);

    msgDiv.appendChild(labelDiv);
    msgDiv.appendChild(bubbleDiv);

    // Retrieval drawer for assistant messages
    if (role === 'assistant' && retrieval && retrieval.length > 0) {
        var drawer = renderRetrievalDrawer(retrieval, baseline, chatState.turn);
        msgDiv.appendChild(drawer);
    }

    container.appendChild(msgDiv);
    container.scrollTop = container.scrollHeight;
}

function formatContent(text) {
    if (!text) return '';
    // Escape HTML first
    var escaped = escapeHtml(text);
    // Convert basic markdown: **bold**, `code`, newlines
    escaped = escaped.replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>');
    escaped = escaped.replace(/`([^`]+)`/g, '<code style="background:rgba(0,212,170,0.08);padding:1px 5px;border-radius:3px;font-family:var(--font-mono);font-size:0.85em;color:var(--teal);">$1</code>');
    escaped = escaped.replace(/\n/g, '<br>');
    return escaped;
}

// ============================= RETRIEVAL DRAWER =============================

function renderRetrievalDrawer(retrieval, baseline, turnNum) {
    var wrapper = document.createElement('div');
    wrapper.className = 'retrieval-drawer';

    // Toggle button
    var toggle = document.createElement('button');
    toggle.className = 'drawer-toggle';
    toggle.innerHTML = '<span class="arrow">&#9654;</span> Retrieved ' + retrieval.length + ' memories';
    toggle.addEventListener('click', function() {
        toggle.classList.toggle('open');
        body.classList.toggle('open');
    });

    // Body
    var body = document.createElement('div');
    body.className = 'drawer-body';

    // A/B comparison mode
    if (baseline && baseline.length > 0) {
        var abDiv = document.createElement('div');
        abDiv.className = 'ab-comparison';

        var baseCol = document.createElement('div');
        baseCol.className = 'ab-column';
        baseCol.innerHTML = '<div class="ab-column-title baseline">Baseline (Cosine)</div>';
        baseline.forEach(function(item, idx) {
            baseCol.appendChild(renderRetrievalItem(item, idx, turnNum, true));
        });

        var tensorCol = document.createElement('div');
        tensorCol.className = 'ab-column';
        tensorCol.innerHTML = '<div class="ab-column-title tensor">Tenso-Metric</div>';
        retrieval.forEach(function(item, idx) {
            tensorCol.appendChild(renderRetrievalItem(item, idx, turnNum, false));
        });

        abDiv.appendChild(baseCol);
        abDiv.appendChild(tensorCol);
        body.appendChild(abDiv);
    } else {
        // Normal mode
        retrieval.forEach(function(item, idx) {
            body.appendChild(renderRetrievalItem(item, idx, turnNum, false));
        });
    }

    wrapper.appendChild(toggle);
    wrapper.appendChild(body);
    return wrapper;
}

function renderRetrievalItem(item, index, turnNum, isBaseline) {
    var el = document.createElement('div');
    el.className = 'retrieval-item';
    el.style.animationDelay = (index * 0.06) + 's';

    var score = item.score || 0;
    var pct = Math.min(score * 100, 100);
    var text = item.text || item.content || '';
    var hop = item.hop != null ? item.hop : (item.hop_number != null ? item.hop_number : null);
    var topic = item.topic || (item.metadata ? item.metadata.topic : '') || '';
    var tags = item.tags || (item.metadata ? item.metadata.tags : null) || [];
    var rid = item.id || ('ri-' + turnNum + '-' + index);

    var breakdown = item.breakdown || item.score_breakdown || {};
    var metric = breakdown.metric != null ? breakdown.metric : (breakdown.base != null ? breakdown.base : null);
    var curvature = breakdown.curvature != null ? breakdown.curvature : (breakdown.context != null ? breakdown.context : null);
    var lambda = breakdown.lambda != null ? breakdown.lambda : (breakdown.anchor != null ? breakdown.anchor : null);
    var importance = breakdown.importance != null ? breakdown.importance : (breakdown.stress_energy != null ? breakdown.stress_energy : null);

    var html = '<div class="ri-header">';
    html += '<span class="ri-score">' + score.toFixed(4) + '</span>';
    html += '<span class="ri-badges">';
    if (hop != null) html += '<span class="badge badge-hop">HOP ' + hop + '</span>';
    if (topic) html += '<span class="badge badge-topic">' + escapeHtml(topic) + '</span>';
    if (lambda && lambda > 0.01) html += '<span class="badge badge-boosted">&Lambda;</span>';
    html += '</span>';
    html += '</div>';

    // Score bar
    html += '<div class="ri-score-bar"><div class="ri-score-bar-fill" style="width: 0%" data-target-width="' + pct + '%"></div></div>';

    // Text
    html += '<div class="ri-text">' + escapeHtml(truncate(text, 180)) + '</div>';

    // Breakdown chips
    html += '<div class="ri-breakdown">';
    html += '<span class="breakdown-chip"><span class="chip-label">metric</span><span class="chip-value">' + (metric != null ? metric.toFixed(3) : '--') + '</span></span>';
    html += '<span class="breakdown-chip"><span class="chip-label">curve</span><span class="chip-value">' + (curvature != null ? curvature.toFixed(3) : '--') + '</span></span>';
    html += '<span class="breakdown-chip"><span class="chip-label">&lambda;</span><span class="chip-value">' + (lambda != null ? lambda.toFixed(3) : '--') + '</span></span>';
    html += '<span class="breakdown-chip"><span class="chip-label">T&mu;&nu;</span><span class="chip-value">' + (importance != null ? importance.toFixed(3) : '--') + '</span></span>';
    html += '</div>';

    // Tags
    if (tags.length > 0) {
        html += '<div class="ri-tags">';
        tags.forEach(function(t) {
            html += '<span class="ri-tag">' + escapeHtml(t) + '</span>';
        });
        html += '</div>';
    }

    // Feedback buttons (only for tensor results, not baseline)
    if (!isBaseline) {
        html += '<div class="ri-actions">';
        html += '<button class="ri-feedback-btn up" data-rid="' + escapeHtml(rid) + '" data-turn="' + turnNum + '" onclick="handleRetrievalFeedback(this, \'good\')">&#x1F44D; Good</button>';
        html += '<button class="ri-feedback-btn down" data-rid="' + escapeHtml(rid) + '" data-turn="' + turnNum + '" onclick="handleRetrievalFeedback(this, \'bad\')">&#x1F44E; Bad</button>';
        html += '</div>';
    }

    el.innerHTML = html;

    // Animate score bar after DOM insertion
    requestAnimationFrame(function() {
        setTimeout(function() {
            var fill = el.querySelector('.ri-score-bar-fill');
            if (fill) fill.style.width = fill.dataset.targetWidth;
        }, 50);
    });

    return el;
}

function handleRetrievalFeedback(btn, type) {
    var rid = btn.dataset.rid;
    var turnNum = parseInt(btn.dataset.turn, 10);
    var item = btn.closest('.retrieval-item');
    var upBtn = item.querySelector('.ri-feedback-btn.up');
    var downBtn = item.querySelector('.ri-feedback-btn.down');

    // Init feedback set for this turn
    if (!chatState.feedbackSets[turnNum]) {
        chatState.feedbackSets[turnNum] = { good: new Set(), bad: new Set() };
    }
    var sets = chatState.feedbackSets[turnNum];

    if (type === 'good') {
        if (sets.good.has(rid)) {
            sets.good.delete(rid);
            upBtn.classList.remove('active');
        } else {
            sets.good.add(rid);
            sets.bad.delete(rid);
            upBtn.classList.add('active');
            downBtn.classList.remove('active');
        }
    } else {
        if (sets.bad.has(rid)) {
            sets.bad.delete(rid);
            downBtn.classList.remove('active');
        } else {
            sets.bad.add(rid);
            sets.good.delete(rid);
            downBtn.classList.add('active');
            upBtn.classList.remove('active');
        }
    }

    // Find the user message for this turn
    var queryText = '';
    for (var i = 0; i < chatState.messages.length; i++) {
        if (chatState.messages[i].turn === turnNum && chatState.messages[i].role === 'user') {
            queryText = chatState.messages[i].content;
            break;
        }
    }

    // Debounced send
    clearTimeout(chatState._feedbackTimer);
    chatState._feedbackTimer = setTimeout(function() {
        if (sets.good.size > 0 || sets.bad.size > 0) {
            sendChatFeedback(queryText, Array.from(sets.good), Array.from(sets.bad), turnNum);
        }
    }, 800);
}

// ============================= TYPING INDICATOR =============================

function showTyping(container) {
    var el = document.createElement('div');
    el.className = 'typing-indicator';
    el.innerHTML = '<div class="dot"></div><div class="dot"></div><div class="dot"></div>';
    container.appendChild(el);
    container.scrollTop = container.scrollHeight;
    return el;
}

function hideTyping(el) {
    if (el && el.parentNode) {
        el.parentNode.removeChild(el);
    }
}

// ============================= LAMBDA TOAST =============================

function showLambdaToast(event) {
    var text = event.rule_text || event.text || event.rule || 'anchor';
    var boost = event.boost || event.weight || '';
    var boostStr = boost ? ' (+' + (typeof boost === 'number' ? boost.toFixed(2) : boost) + ')' : '';

    var el = document.createElement('div');
    el.className = 'lambda-toast';
    el.textContent = '\u039B Lambda anchor encoded: ' + text + boostStr;
    document.body.appendChild(el);

    setTimeout(function() {
        if (el.parentNode) el.parentNode.removeChild(el);
    }, 4200);
}

// ============================= METRICS POLLING =============================

async function pollMetrics() {
    try {
        var resp = await fetch(API + '/api/metrics/history?limit=50');
        if (!resp.ok) return;
        var data = await resp.json();
        var history = data.history || data || [];

        if (Array.isArray(history) && history.length > 0) {
            chatState.metricsHistory = history;
            updateMetricsSidebar(history);
        }
    } catch (err) {
        // Metrics endpoint may not exist yet, silently fail
        // Fall back to health endpoint data
        try {
            var healthResp = await fetch(API + '/api/health');
            if (healthResp.ok) {
                var healthData = await healthResp.json();
                updateLiveMetrics(healthData.stats || healthData);
            }
        } catch(e) {
            // silent
        }
    }
}

function updateMetricsSidebar(history) {
    if (!history || history.length === 0) return;

    var latest = history[history.length - 1];
    updateLiveMetrics(latest);

    // Render sparklines from history
    var memoriesData = history.map(function(h) { return h.memory_count || h.memories || 0; });
    var lossData = history.map(function(h) { return h.metric_loss || h.loss || 0; });
    var anchorsData = history.map(function(h) { return h.lambda_anchors || h.anchors || 0; });
    var curvatureData = history.map(function(h) { return h.curvature || h.avg_curvature || 0; });
    var feedbackData = history.map(function(h) { return h.feedback_count || h.feedbacks || 0; });
    var latencyData = history.map(function(h) { return h.avg_latency_ms || h.latency || 0; });

    renderSparkline('spark-memories', memoriesData, '#00d4aa');
    renderSparkline('spark-loss', lossData, '#ff4466');
    renderSparkline('spark-anchors', anchorsData, '#ff9944');
    renderSparkline('spark-curvature', curvatureData, '#b388ff');
    renderSparkline('spark-feedback', feedbackData, '#00cc66');
    renderSparkline('spark-latency', latencyData, '#4488ff');
}

function updateLiveMetrics(stats) {
    if (!stats) return;

    setStatSafe('live-memories', stats.memory_count || stats.memories || 0);
    setStatSafe('live-loss', stats.metric_loss != null ? parseFloat(stats.metric_loss).toFixed(4) : (stats.loss != null ? parseFloat(stats.loss).toFixed(4) : '--'));
    setStatSafe('live-anchors', stats.lambda_anchors || stats.anchors || 0);
    setStatSafe('live-curvature', stats.curvature != null ? parseFloat(stats.curvature).toFixed(3) : (stats.avg_curvature != null ? parseFloat(stats.avg_curvature).toFixed(3) : '--'));
    setStatSafe('live-feedback', stats.feedback_count || stats.feedbacks || 0);
    setStatSafe('live-latency', stats.avg_latency_ms != null ? parseFloat(stats.avg_latency_ms).toFixed(1) + 'ms' : (stats.latency != null ? parseFloat(stats.latency).toFixed(1) + 'ms' : '--'));
}

// ============================= SPARKLINE RENDERER =============================

function renderSparkline(canvasId, data, color) {
    var canvas = document.getElementById(canvasId);
    if (!canvas) return;

    var ctx = canvas.getContext('2d');
    var w = canvas.width;
    var h = canvas.height;
    var dpr = window.devicePixelRatio || 1;

    // Handle high-DPI displays
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    canvas.style.width = w + 'px';
    canvas.style.height = h + 'px';
    ctx.scale(dpr, dpr);

    ctx.clearRect(0, 0, w, h);

    if (!data || data.length < 2) return;

    // Use last 50 data points max
    var points = data.slice(-50);
    var min = Math.min.apply(null, points);
    var max = Math.max.apply(null, points);
    var range = max - min || 1;

    var padY = 2;
    var drawH = h - padY * 2;

    ctx.beginPath();
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.5;
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';

    for (var i = 0; i < points.length; i++) {
        var x = (i / (points.length - 1)) * w;
        var y = padY + drawH - ((points[i] - min) / range) * drawH;
        if (i === 0) {
            ctx.moveTo(x, y);
        } else {
            ctx.lineTo(x, y);
        }
    }
    ctx.stroke();

    // Fill area under curve with gradient
    ctx.lineTo(w, h);
    ctx.lineTo(0, h);
    ctx.closePath();

    var grad = ctx.createLinearGradient(0, 0, 0, h);
    grad.addColorStop(0, color.replace(')', ', 0.15)').replace('rgb', 'rgba').replace('#', ''));
    // Fallback: use a simple rgba
    var gradTop = hexToRgba(color, 0.12);
    var gradBot = hexToRgba(color, 0.0);
    grad = ctx.createLinearGradient(0, 0, 0, h);
    grad.addColorStop(0, gradTop);
    grad.addColorStop(1, gradBot);
    ctx.fillStyle = grad;
    ctx.fill();
}

function hexToRgba(hex, alpha) {
    if (hex.charAt(0) === '#') {
        var r = parseInt(hex.slice(1, 3), 16);
        var g = parseInt(hex.slice(3, 5), 16);
        var b = parseInt(hex.slice(5, 7), 16);
        return 'rgba(' + r + ',' + g + ',' + b + ',' + alpha + ')';
    }
    // Already rgb/rgba
    return hex.replace(')', ',' + alpha + ')').replace('rgb(', 'rgba(');
}
