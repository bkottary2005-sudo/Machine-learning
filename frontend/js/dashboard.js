"use strict";

const API = "http://127.0.0.1:8000";

let charts = {};
let latestData = null;
let downloadRows = [];

let allAnalyticsRows = [];
let filteredAnalyticsRows = [];

let graphRenderer = null;
let graphScene = null;
let graphCamera = null;
let graphGroup = null;
let graphAnimation = null;
let graphNodeObjects = [];
let graphEdgeObjects = [];
let graphCameraDistance = 50;
let graphData = { nodes: [], edges: [] };

const $ = id => document.getElementById(id);

/* =========================================
   GENERAL HELPERS
========================================= */

function text(id, value) {
    if ($(id)) $(id).textContent = value;
}

function fmt(value) {
    if (value === null || value === undefined || value === "") return "—";
    const n = Number(value);
    return Number.isFinite(n) ? n.toLocaleString() : String(value);
}

function pct(value) {
    return value == null || !Number.isFinite(Number(value))
        ? "Unavailable"
        : (Number(value) * 100).toFixed(2) + "%";
}

function esc(value) {
    return String(value ?? "").replace(/[&<>"']/g, c => ({
        "&": "&amp;",
        "<": "&lt;",
        ">": "&gt;",
        '"': "&quot;",
        "'": "&#039;"
    })[c]);
}

function first(obj, keys) {
    for (const key of keys) {
        if (obj && obj[key] !== undefined && obj[key] !== null) {
            return obj[key];
        }
    }
    return null;
}

/* =========================================
   API
========================================= */

async function post(path, body) {
    const response = await fetch(API + path, {
        method: "POST",
        body
    });

    const data = await response.json().catch(() => ({}));

    if (!response.ok) {
        throw new Error(data.detail || "Request failed: " + response.status);
    }

    return data;
}

/* =========================================
   NAVIGATION
========================================= */

const titles = {
    overview: "Executive Dashboard",
    analytics: "Transaction Analytics",
    graph: "Account Network",
    monitoring: "Transaction Monitoring",
    investigation: "Investigation Centre"
};

function navigateTo(page) {
    if (!titles[page]) return;

    document.querySelectorAll(".page").forEach(section => {
        section.classList.toggle("active", section.id === page);
    });

    document.querySelectorAll(".nav-item").forEach(button => {
        button.classList.toggle("active", button.dataset.page === page);
    });

    text("pageTitle", titles[page]);
    text("breadcrumb", titles[page].toUpperCase());

    if (page === "graph") {
        setTimeout(resizeGraph, 150);
    }
}

document.querySelectorAll(".nav-item[data-page]").forEach(button => {
    button.addEventListener("click", () => navigateTo(button.dataset.page));
});

/* =========================================
   DATA NORMALIZATION
========================================= */

function resultsFrom(data) {
    for (const key of ["results", "predictions", "transactions", "data"]) {
        if (Array.isArray(data?.[key])) return data[key];
    }
    return [];
}

function probability(row) {
    const raw = first(row, [
        "fraud_probability",
        "hybrid_probability",
        "probability",
        "prediction_probability",
        "risk_score"
    ]);

    if (raw === null) return null;

    let value = Number(raw);

    if (!Number.isFinite(value)) return null;
    if (value > 1 && value <= 100) value /= 100;

    return value >= 0 && value <= 1 ? value : null;
}

function classification(row) {
    const raw = first(row, [
        "classification",
        "prediction_label",
        "prediction",
        "label",
        "predicted_class",
        "result"
    ]);

    if (typeof raw === "number") {
        return raw === 1 ? "Fraud" : "Legitimate";
    }

    const value = String(raw ?? "").toLowerCase();

    if (
        value.includes("fraud") ||
        value.includes("suspicious") ||
        value === "1"
    ) return "Fraud";

    if (
        value.includes("legitimate") ||
        value.includes("normal") ||
        value.includes("safe") ||
        value === "0"
    ) return "Legitimate";

    const p = probability(row);

    return p === null ? "Unknown" : p >= 0.5 ? "Fraud" : "Legitimate";
}

/* Only two risk categories: LOW and HIGH.
   Threshold: 0.5 unless the backend supplies a risk label. */

function risk(row) {
    const supplied = first(row, [
        "risk_level",
        "risk_category",
        "transaction_risk"
    ]);

    if (supplied !== null) {
        const label = String(supplied).toLowerCase();

        if (label.includes("high")) return "High";
        if (label.includes("low")) return "Low";
    }

    const p = probability(row);

    if (p === null) {
        return classification(row) === "Fraud" ? "High" :
            classification(row) === "Legitimate" ? "Low" : "Unavailable";
    }

    return p >= 0.5 ? "High" : "Low";
}

function txid(row, index) {
    return first(row, [
        "transaction_id",
        "transactionId",
        "TransactionID",
        "id"
    ]) ?? "Transaction " + (index + 1);
}

function average(rows) {
    const values = rows.map(probability).filter(v => v !== null);

    return values.length
        ? values.reduce((a, b) => a + b, 0) / values.length
        : null;
}

/* =========================================
   CHARTS
========================================= */

function chart(id, type, labels, datasets, options = {}) {
    const canvas = $(id);

    if (!canvas || typeof Chart === "undefined") return;

    if (charts[id]) {
        charts[id].destroy();
        delete charts[id];
    }

    charts[id] = new Chart(canvas, {
        type,
        data: { labels, datasets },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { position: "bottom" }
            },
            scales: type === "doughnut" ? {} : {
                x: { grid: { display: false } },
                y: { beginAtZero: true }
            },
            ...options
        }
    });
}

/* =========================================
   MAIN DASHBOARD RENDER
========================================= */

function render(data) {
    latestData = data;

    const rows = resultsFrom(data);
    const summary = data.summary || {};

    const total = Number(first(summary, [
        "total_transactions", "total", "transaction_count"
    ]) ?? rows.length);

    const fraud = Number(first(summary, [
        "predicted_fraud",
        "fraud_transactions",
        "suspicious_transactions",
        "fraud_count"
    ]) ?? rows.filter(r => classification(r) === "Fraud").length);

    const legitimate = Number(first(summary, [
        "predicted_legitimate",
        "legitimate_transactions",
        "lower_risk_transactions",
        "legitimate_count"
    ]) ?? Math.max(0, total - fraud));

    let rate = first(summary, ["fraud_percentage", "fraud_rate"]);

    rate = rate === null
        ? (total ? fraud / total * 100 : 0)
        : Number(rate);

    if (rate <= 1) rate *= 100;

    text("totalTransactions", fmt(total));
    text("fraudTransactions", fmt(fraud));
    text("legitimateTransactions", fmt(legitimate));
    text("fraudPercentage", rate.toFixed(2) + "%");

    text("analyticsTotal", fmt(total));
    text("analyticsFraud", fmt(fraud));
    text("averageProbability", pct(average(rows)));

    text("resultTotal", fmt(total));
    text("resultFraud", fmt(fraud));
    text("resultLegitimate", fmt(legitimate));
    text("resultPercentage", rate.toFixed(2) + "%");

    text("investigationFraud", fmt(fraud));
    text("investigationTotal", fmt(total));

    $("csvResults")?.classList.remove("hidden");

    downloadRows = rows;

    renderTables(rows);
    renderOverviewCharts(rows);

    allAnalyticsRows = rows.map((row, index) => ({ row, index }));

    if ($("riskFilter")) $("riskFilter").value = "All";
    if ($("timeFilter")) $("timeFilter").value = "All";

    applyAnalyticsFilters();
    renderInvestigation(rows);
    renderGraph(data);
}

/* =========================================
   TABLES
========================================= */

function renderTables(rows) {
    if ($("predictionTable")) {
        $("predictionTable").innerHTML = rows.map((row, index) => `
            <tr>
                <td>${esc(txid(row, index))}</td>
                <td>${pct(probability(row))}</td>
                <td>
                    <span class="pill ${classification(row) === "Fraud" ? "fraud" : "safe"}">
                        ${esc(classification(row))}
                    </span>
                </td>
                <td class="${risk(row) === "High" ? "risk-high" : "risk-low"}">
                    ${esc(risk(row))}
                </td>
            </tr>
        `).join("") || '<tr><td colspan="4" class="empty">No results returned.</td></tr>';
    }

    if ($("recentTransactions")) {
        $("recentTransactions").innerHTML = rows.slice(0, 8).map((row, index) => `
            <tr>
                <td>${esc(txid(row, index))}</td>
                <td>${pct(probability(row))}</td>
                <td>
                    <span class="pill ${classification(row) === "Fraud" ? "fraud" : "safe"}">
                        ${esc(classification(row))}
                    </span>
                </td>
                <td>${esc(risk(row))}</td>
            </tr>
        `).join("") || '<tr><td colspan="4" class="empty">No transaction results.</td></tr>';
    }
}

/* =========================================
   OVERVIEW CHARTS
========================================= */

function renderOverviewCharts(rows) {
    const fraud = rows.filter(r => classification(r) === "Fraud").length;
    const legitimate = rows.length - fraud;

    chart("overviewDistributionChart", "doughnut",
        ["Suspicious", "Legitimate"],
        [{
            data: [fraud, legitimate],
            backgroundColor: ["#d95e60", "#69a984"],
            borderWidth: 0
        }],
        { cutout: "65%" }
    );

    const high = rows.filter(r => risk(r) === "High").length;
    const low = rows.filter(r => risk(r) === "Low").length;

    chart("overviewRiskChart", "bar",
        ["Low", "High"],
        [{
            label: "Transactions",
            data: [low, high],
            backgroundColor: ["#69a984", "#d95e60"],
            borderRadius: 7
        }],
        { plugins: { legend: { display: false } } }
    );
}

/* =========================================
   ANALYTICS FILTERS
========================================= */

function getTimeValue(row) {
    return first(row, [
        "timestamp", "transaction_time", "datetime", "date", "time"
    ]);
}

function getTimeNumber(value) {
    if (value === null || value === undefined) return null;

    const parsed = Date.parse(value);
    if (Number.isFinite(parsed)) return parsed;

    const numeric = Number(value);
    return Number.isFinite(numeric) ? numeric : null;
}

function applyAnalyticsFilters() {
    const riskValue = $("riskFilter")?.value || "All";
    const timeValue = $("timeFilter")?.value || "All";

    let filtered = [...allAnalyticsRows];

    if (riskValue !== "All") {
        filtered = filtered.filter(item => risk(item.row) === riskValue);
    }

    if (timeValue !== "All") {
        const ordered = [...allAnalyticsRows].sort((a, b) =>
            (getTimeNumber(getTimeValue(a.row)) ?? a.index) -
            (getTimeNumber(getTimeValue(b.row)) ?? b.index)
        );

        const midpoint = Math.floor(ordered.length / 2);

        const selected = timeValue === "Recent"
            ? ordered.slice(midpoint)
            : ordered.slice(0, midpoint);

        const selectedIds = new Set(selected.map(item => item.index));

        filtered = filtered.filter(item => selectedIds.has(item.index));
    }

    filteredAnalyticsRows = filtered;

    const rows = filtered.map(item => item.row);

    renderAnalyticsCharts(rows);
    renderAnalyticsTable(filtered);

    text("analyticsTotal", fmt(rows.length));
    text("analyticsFraud", fmt(
        rows.filter(r => classification(r) === "Fraud").length
    ));
    text("averageProbability", pct(average(rows)));
}

function renderAnalyticsCharts(rows) {
    const high = rows.filter(r => risk(r) === "High").length;
    const low = rows.filter(r => risk(r) === "Low").length;

    const lowAmount = rows
        .filter(r => risk(r) === "Low")
        .reduce((sum, r) => sum + (Number(first(r, ["value", "amount", "transaction_amount"])) || 0), 0);

    const highAmount = rows
        .filter(r => risk(r) === "High")
        .reduce((sum, r) => sum + (Number(first(r, ["value", "amount", "transaction_amount"])) || 0), 0);

    chart("analyticsDistributionChart", "doughnut",
        ["Low", "High"],
        [{
            data: [low, high],
            backgroundColor: ["#69a984", "#d95e60"],
            borderWidth: 0
        }],
        { cutout: "65%" }
    );

    const bins = [0, 0, 0, 0, 0];

    rows.forEach(row => {
        const p = probability(row);
        if (p !== null) bins[Math.min(4, Math.floor(p * 5))]++;
    });

    chart("probabilityChart", "bar",
        ["0–20%", "20–40%", "40–60%", "60–80%", "80–100%"],
        [{
            label: "Transactions",
            data: bins,
            backgroundColor: "#78a889",
            borderRadius: 6
        }],
        { plugins: { legend: { display: false } } }
    );

    chart("amountRiskChart", "bar",
        ["Low", "High"],
        [{
            label: "Transaction amount",
            data: [lowAmount, highAmount],
            backgroundColor: ["#69a984", "#d95e60"],
            borderRadius: 6
        }],
        { plugins: { legend: { display: false } } }
    );

    const accounts = {};

    rows.filter(r => risk(r) === "High").forEach(row => {
        const sender = first(row, ["sourceNodeId", "sender", "sender_id", "nameOrig"]);
        const receiver = first(row, ["targetNodeId", "receiver", "receiver_id", "nameDest"]);

        [sender, receiver].forEach(id => {
            if (id !== null) accounts[String(id)] = (accounts[String(id)] || 0) + 1;
        });
    });

    const top = Object.entries(accounts)
        .sort((a, b) => b[1] - a[1])
        .slice(0, 10);

    chart("highRiskAccountsChart", "bar",
        top.map(x => x[0]),
        [{
            label: "High-risk transaction associations",
            data: top.map(x => x[1]),
            backgroundColor: "#d95e60",
            borderRadius: 6
        }],
        {
            indexAxis: "y",
            plugins: { legend: { display: false } }
        }
    );

    const times = {};

    rows.forEach(row => {
        const value = getTimeValue(row);
        if (value !== null) {
            const key = String(value);
            times[key] = (times[key] || 0) + 1;
        }
    });

    const timeLabels = Object.keys(times).sort().slice(-30);

    if (timeLabels.length) {
        $("activityEmpty")?.classList.add("hidden");

        chart("activityChart", "line", timeLabels, [{
            label: "Transactions",
            data: timeLabels.map(k => times[k]),
            borderColor: "#477c65",
            backgroundColor: "#477c6525",
            fill: true,
            tension: 0.3
        }]);
    } else {
        $("activityEmpty")?.classList.remove("hidden");
        if (charts.activityChart) {
            charts.activityChart.destroy();
            delete charts.activityChart;
        }
    }
}

function renderAnalyticsTable(items) {
    if (!$("analyticsTable")) return;

    $("analyticsTable").innerHTML = items.map(({ row, index }) => `
        <tr>
            <td>${esc(txid(row, index))}</td>
            <td>${pct(probability(row))}</td>
            <td>${esc(classification(row))}</td>
            <td class="${risk(row) === "High" ? "risk-high" : "risk-low"}">
                ${esc(risk(row))}
            </td>
        </tr>
    `).join("") || '<tr><td colspan="4" class="empty">No matching transactions.</td></tr>';
}

$("riskFilter")?.addEventListener("change", applyAnalyticsFilters);
$("timeFilter")?.addEventListener("change", applyAnalyticsFilters);

$("clearFilters")?.addEventListener("click", () => {
    $("riskFilter").value = "All";
    $("timeFilter").value = "All";
    applyAnalyticsFilters();
});

/* =========================================
   INVESTIGATION CENTRE
========================================= */

function renderInvestigation(rows) {
    const flagged = rows
        .map((row, index) => ({ row, index }))
        .filter(item => classification(item.row) === "Fraud");

    text("investigationHigh", fmt(
        flagged.filter(item => risk(item.row) === "High").length
    ));

    if (!$("investigationTable")) return;

    $("investigationTable").innerHTML = flagged.map(({ row, index }) => `
        <tr>
            <td>${esc(txid(row, index))}</td>
            <td>${pct(probability(row))}</td>
            <td><span class="pill fraud">Fraud</span></td>
            <td class="risk-high">${esc(risk(row))}</td>
        </tr>
    `).join("") || '<tr><td colspan="4" class="empty">No suspicious transactions.</td></tr>';
}

/* =========================================
   GRAPH DATA NORMALIZATION
========================================= */

function normalizeGraph(data) {
    const graph = data.graph || data.network ||
        data.transaction_graph || data.account_graph || {};

    const rawNodes = Array.isArray(graph.nodes)
        ? graph.nodes
        : Array.isArray(data.nodes) ? data.nodes : [];

    const rawEdges = Array.isArray(graph.edges)
        ? graph.edges
        : Array.isArray(graph.links) ? graph.links
        : Array.isArray(data.edges) ? data.edges : [];

    const rows = resultsFrom(data);
    const nodeMap = new Map();
    const edges = [];

    function idString(value) {
        if (value && typeof value === "object") {
            value = first(value, ["id", "account_id", "accountId", "node_id"]);
        }
        return value === null || value === undefined || value === ""
            ? null : String(value);
    }

    function addNode(id, properties = {}) {
        id = idString(id);
        if (id === null) return;

        const rawScore = first(properties, [
            "account_risk_score",
            "accountRiskScore",
            "account_fraud_probability",
            "account_risk_probability",
            "account_risk"
        ]);

        let score = rawScore === null ? null : Number(rawScore);

        if (score !== null && score > 1 && score <= 100) score /= 100;

        if (score !== null && (!Number.isFinite(score) || score < 0 || score > 1)) {
            score = null;
        }

        const existing = nodeMap.get(id) || {};

        nodeMap.set(id, {
            ...existing,
            id,
            label: String(first(properties, ["label", "name", "account_name"]) ?? id),
            risk: score ?? existing.risk ?? null
        });
    }

    rawNodes.forEach(node => {
        addNode(first(node, ["id", "account_id", "accountId", "node_id", "name"]), node);
    });

    function addEdge(edge, index) {
        const source = idString(first(edge, [
            "source", "sourceNodeId", "sender", "sender_id", "from"
        ]));

        const target = idString(first(edge, [
            "target", "targetNodeId", "receiver", "receiver_id", "to"
        ]));

        if (!source || !target) return;

        addNode(source);
        addNode(target);

        edges.push({
            ...edge,
            id: String(first(edge, ["transaction_id", "transactionId", "id"]) ?? index),
            source,
            target
        });
    }

    rawEdges.forEach(addEdge);

    // If the backend does not return graph edges, derive connections
    // from actual sender and receiver columns in the uploaded transactions.
    if (!edges.length) {
        rows.forEach((row, index) => {
            const source = idString(first(row, [
                "sourceNodeId", "sender", "sender_id", "source", "nameOrig"
            ]));

            const target = idString(first(row, [
                "targetNodeId", "receiver", "receiver_id", "target", "nameDest"
            ]));

            if (!source || !target) return;

            addNode(source, {
                account_risk_score: first(row, [
                    "sender_risk_score", "source_risk_score"
                ])
            });

            addNode(target, {
                account_risk_score: first(row, [
                    "receiver_risk_score", "target_risk_score"
                ])
            });

            edges.push({
                ...row,
                id: String(first(row, ["transaction_id", "transactionId", "id"]) ?? index),
                source,
                target
            });
        });
    }

    return { nodes: [...nodeMap.values()], edges };
}

/* =========================================
   GRAPH CLEANUP
========================================= */

function destroyGraph() {
    if (graphAnimation) cancelAnimationFrame(graphAnimation);
    graphAnimation = null;

    if (graphRenderer) {
        graphRenderer.dispose();
        graphRenderer.domElement.remove();
    }

    graphRenderer = null;
    graphScene = null;
    graphCamera = null;
    graphGroup = null;
    graphNodeObjects = [];
    graphEdgeObjects = [];
}

/* =========================================
   GRAPH DETAILS
========================================= */

function showNodeDetails(node) {
    const panel = $("nodeDetails");
    if (!panel) return;

    panel.innerHTML = `
        <p><strong>Account ID:</strong> ${esc(node.id)}</p>
        <p><strong>Account risk:</strong> ${
            node.risk === null ? "Unavailable" : pct(node.risk)
        }</p>
        <p><strong>Account name:</strong> ${esc(node.label)}</p>
    `;
}

function showEdgeDetails(edge) {
    const panel = $("edgeDetails");
    if (!panel) return;

    panel.innerHTML = `
        <p><strong>Transaction ID:</strong> ${esc(edge.id)}</p>
        <p><strong>Sender:</strong> ${esc(edge.source)}</p>
        <p><strong>Receiver:</strong> ${esc(edge.target)}</p>
        <p><strong>Amount:</strong> ${esc(first(edge, ["amount", "value", "transaction_amount"]) ?? "Unavailable")}</p>
    `;
}

/* =========================================
   GRAPH RENDER
========================================= */

function renderGraph(data) {
    graphData = normalizeGraph(data);

    text("graphNodeCount", fmt(graphData.nodes.length));
    text("graphEdgeCount", fmt(graphData.edges.length));
    text("analyticsAccounts", fmt(graphData.nodes.length));

    const highRiskAccounts = graphData.nodes.filter(
        node => node.risk !== null && node.risk >= 0.5
    ).length;

    text("graphRiskCount", fmt(highRiskAccounts));

    destroyGraph();

    const container = $("network3D");
    if (!container) return;

    container.innerHTML = "";

    if (!graphData.nodes.length) {
        container.innerHTML = `
            <div class="graph-empty">
                <h3>No account network data available</h3>
                <p>Check that your CSV contains sender and receiver account IDs.</p>
            </div>`;
        text("graphStatus", "NO GRAPH DATA");
        return;
    }

    if (!window.THREE) {
        text("graphStatus", "THREE.JS NOT AVAILABLE");
        return;
    }

    initGraph(graphData);
}

/* =========================================
   GRAPH INITIALIZATION
========================================= */

function initGraph(graph) {
    const container = $("network3D");
    const width = container.clientWidth || 900;
    const height = container.clientHeight || 520;

    graphScene = new THREE.Scene();
    graphScene.background = new THREE.Color(0xf7faf8);

    graphCamera = new THREE.PerspectiveCamera(50, width / height, 0.1, 2000);

    graphRenderer = new THREE.WebGLRenderer({ antialias: true });
    graphRenderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    graphRenderer.setSize(width, height);
    container.appendChild(graphRenderer.domElement);

    graphScene.add(new THREE.AmbientLight(0xffffff, 1.5));

    const light = new THREE.DirectionalLight(0xffffff, 1);
    light.position.set(15, 20, 30);
    graphScene.add(light);

    graphGroup = new THREE.Group();
    graphScene.add(graphGroup);

    const nodes = graph.nodes;
    const edges = graph.edges;

    // Build adjacency list for connected account groups.
    const adjacency = new Map(nodes.map(node => [node.id, []]));

    edges.forEach(edge => {
        adjacency.get(edge.source)?.push(edge.target);
        adjacency.get(edge.target)?.push(edge.source);
    });

    // Find connected components.
    const visited = new Set();
    const components = [];

    nodes.forEach(node => {
        if (visited.has(node.id)) return;

        const queue = [node.id];
        const component = [];
        visited.add(node.id);

        while (queue.length) {
            const current = queue.shift();
            component.push(current);

            (adjacency.get(current) || []).forEach(next => {
                if (!visited.has(next)) {
                    visited.add(next);
                    queue.push(next);
                }
            });
        }

        components.push(component);
    });

    // Position connected accounts together.
    const positions = new Map();
    const componentRadius = components.length > 1
        ? Math.min(30, components.length * 3)
        : 0;

    components.forEach((component, componentIndex) => {
        const componentAngle =
            componentIndex / components.length * Math.PI * 2;

        const centerX = Math.cos(componentAngle) * componentRadius;
        const centerY = Math.sin(componentAngle) * componentRadius;

        const localRadius = component.length > 1
            ? Math.max(3, Math.sqrt(component.length) * 2)
            : 0;

        component.forEach((id, index) => {
            const angle = index / component.length * Math.PI * 2;

            positions.set(id, new THREE.Vector3(
                centerX + Math.cos(angle) * localRadius,
                centerY + Math.sin(angle) * localRadius,
                0
            ));
        });
    });

    // Create account nodes.
    nodes.forEach(node => {
        const score = node.risk;

        const color = score === null
            ? 0x9227b0
            : score >= 0.5 ? 0xe53935 : 0x20a875;

        const sphere = new THREE.Mesh(
            new THREE.SphereGeometry(0.85, 20, 20),
            new THREE.MeshStandardMaterial({
                color,
                emissive: color,
                emissiveIntensity: 0.18
            })
        );

        sphere.position.copy(positions.get(node.id));
        sphere.userData = { kind: "node", data: node };

        graphGroup.add(sphere);
        graphNodeObjects.push(sphere);

        // Larger invisible target for easier selection.
        const hitArea = new THREE.Mesh(
            new THREE.SphereGeometry(1.35, 12, 12),
            new THREE.MeshBasicMaterial({
                transparent: true,
                opacity: 0,
                depthWrite: false
            })
        );

        hitArea.position.copy(positions.get(node.id));
        hitArea.userData = { kind: "node", data: node };

        graphGroup.add(hitArea);
        graphNodeObjects.push(hitArea);
    });

    // Create directed sender-to-receiver edges.
    edges.forEach(edge => {
        const start = positions.get(edge.source);
        const end = positions.get(edge.target);

        if (!start || !end) return;

        const direction = new THREE.Vector3().subVectors(end, start);
        const distance = direction.length();

        if (distance < 0.05) return;

        direction.normalize();

        const lineEnd = end.clone().addScaledVector(direction, -0.9);

        const line = new THREE.Line(
            new THREE.BufferGeometry().setFromPoints([start, lineEnd]),
            new THREE.LineBasicMaterial({
                color: 0x536b5d,
                transparent: true,
                opacity: 0.8
            })
        );

        line.userData = { kind: "edge", data: edge };

        graphGroup.add(line);
        graphEdgeObjects.push(line);

        const arrow = new THREE.Mesh(
            new THREE.ConeGeometry(0.25, 0.65, 12),
            new THREE.MeshBasicMaterial({ color: 0x263746 })
        );

        arrow.position.copy(lineEnd);
        arrow.quaternion.setFromUnitVectors(
            new THREE.Vector3(0, 1, 0),
            direction
        );

        graphGroup.add(arrow);
    });

    // Center and fit the graph.
    const box = new THREE.Box3().setFromObject(graphGroup);
    const size = box.getSize(new THREE.Vector3());
    const center = box.getCenter(new THREE.Vector3());

    graphGroup.position.sub(center);

    graphCameraDistance = Math.max(size.x, size.y, 12) * 1.5 + 8;
    graphCamera.position.set(0, 0, graphCameraDistance);
    graphCamera.lookAt(0, 0, 0);

    // Mouse selection.
    const raycaster = new THREE.Raycaster();
    raycaster.params.Line.threshold = 0.8;

    const mouse = new THREE.Vector2();
    const canvas = graphRenderer.domElement;

    let dragging = false;
    let moved = false;
    let previousX = 0;
    let previousY = 0;

    canvas.style.cursor = "grab";
    canvas.style.touchAction = "none";

    canvas.addEventListener("pointerdown", event => {
        dragging = true;
        moved = false;
        previousX = event.clientX;
        previousY = event.clientY;
        canvas.setPointerCapture(event.pointerId);
    });

    canvas.addEventListener("pointermove", event => {
        if (!dragging) return;

        const dx = event.clientX - previousX;
        const dy = event.clientY - previousY;

        if (Math.abs(dx) + Math.abs(dy) > 3) moved = true;

        if (moved) {
            graphGroup.rotation.y += dx * 0.004;
            graphGroup.rotation.x += dy * 0.003;
        }

        previousX = event.clientX;
        previousY = event.clientY;
    });

    canvas.addEventListener("pointerup", event => {
        dragging = false;

        if (moved) return;

        const rect = canvas.getBoundingClientRect();

        mouse.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
        mouse.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;

        raycaster.setFromCamera(mouse, graphCamera);

        const nodeHits = raycaster.intersectObjects(graphNodeObjects);

        if (nodeHits.length) {
            showNodeDetails(nodeHits[0].object.userData.data);
            return;
        }

        const edgeHits = raycaster.intersectObjects(graphEdgeObjects);

        if (edgeHits.length) {
            showEdgeDetails(edgeHits[0].object.userData.data);
        }
    });

    canvas.addEventListener("pointercancel", () => {
        dragging = false;
    });

    // Zoom.
    canvas.addEventListener("wheel", event => {
        event.preventDefault();

        graphCamera.position.z = Math.max(
            graphCameraDistance * 0.5,
            Math.min(
                graphCameraDistance * 2,
                graphCamera.position.z + event.deltaY * 0.025
            )
        );
    }, { passive: false });

    // Reset view button.
    $("resetGraph").onclick = () => {
        graphGroup.rotation.set(0, 0, 0);
        graphCamera.position.set(0, 0, graphCameraDistance);
        graphCamera.lookAt(0, 0, 0);

        text("nodeDetails", "Select an account node.");
        text("edgeDetails", "Select a transaction connection.");
    };

    container.style.position = "relative";

    function animate() {
        graphAnimation = requestAnimationFrame(animate);

        if (graphRenderer && graphScene && graphCamera) {
            graphRenderer.render(graphScene, graphCamera);
        }
    }

    animate();

    text(
        "graphStatus",
        `DISPLAYING ${nodes.length} ACCOUNTS AND ${edges.length} TRANSACTIONS`
    );
}

/* =========================================
   GRAPH RESIZE
========================================= */

function resizeGraph() {
    if (!graphRenderer || !graphCamera) return;

    const container = $("network3D");
    const width = container.clientWidth;
    const height = container.clientHeight;

    if (!width || !height) return;

    graphCamera.aspect = width / height;
    graphCamera.updateProjectionMatrix();
    graphRenderer.setSize(width, height);
}

window.addEventListener("resize", resizeGraph);

/* =========================================
   CSV UPLOAD
========================================= */

$("csvFile").addEventListener("change", event => {
    text(
        "selectedFileName",
        event.target.files[0]?.name || "No file selected"
    );
});

$("csvUploadForm").addEventListener("submit", async event => {
    event.preventDefault();

    const file = $("csvFile").files[0];

    if (!file) {
        status("Please select a CSV file.", true);
        return;
    }

    const button = $("uploadButton");
    button.disabled = true;
    button.textContent = "Analyzing transactions...";

    status("Uploading transaction data...");

    try {
        const form = new FormData();
        form.append("file", file);

        const result = await post("/predict-csv", form);

        render(result);

        status("Analysis completed successfully.", false, true);
    } catch (error) {
        console.error(error);
        status(error.message || "Analysis failed.", true);
    } finally {
        button.disabled = false;
        button.textContent = "Run fraud analysis →";
    }
});

/* =========================================
   UPLOAD STATUS
========================================= */

function status(message, error = false, success = false) {
    const element = $("csvUploadStatus");
    if (!element) return;

    element.textContent = message;

    element.className = "upload-status" +
        (error ? " error" : success ? " success" : "");
}

/* =========================================
   CSV EXPORT
========================================= */

$("downloadResults").addEventListener("click", () => {
    if (!downloadRows.length) {
        status("There are no results to download.", true);
        return;
    }

    const columns = [
        ...new Set(downloadRows.flatMap(row => Object.keys(row)))
    ];

    const csv = [
        columns.map(c => `"${String(c).replaceAll('"', '""')}"`).join(","),
        ...downloadRows.map(row =>
            columns.map(column =>
                `"${String(row[column] ?? "").replaceAll('"', '""')}"`
            ).join(",")
        )
    ].join("\r\n");

    const blob = new Blob(["\uFEFF" + csv], {
        type: "text/csv;charset=utf-8;"
    });

    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");

    anchor.href = url;
    anchor.download = "FinGraph_transaction_assessment.csv";

    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();

    URL.revokeObjectURL(url);
});

/* =========================================
   INITIALIZATION
========================================= */

function init() {
    navigateTo("overview");
}

init();