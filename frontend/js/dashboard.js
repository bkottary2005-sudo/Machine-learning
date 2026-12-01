/* ============================================================
   FINGRAPH INTELLIGENCE
   UPDATED DASHBOARD JAVASCRIPT
============================================================ */

const API_URL = "https://machine-learning-plro.onrender.com";

let charts = {};

let heroScene = null;
let heroCamera = null;
let heroRenderer = null;

let networkScene = null;
let networkCamera = null;
let networkRenderer = null;

let networkInitialized = false;
let networkLoading = false;
let networkAnimationId = null;

let currentPage = "overview";


/* ============================================================
   1. DASHBOARD NAVIGATION
============================================================ */

function navigateTo(pageName) {

    const target = document.getElementById(pageName);

    if (!target) {
        console.error("Dashboard page not found:", pageName);
        return;
    }

    document.querySelectorAll(".page").forEach(page => {
        page.classList.remove("active");
    });

    document.querySelectorAll(".nav-link").forEach(link => {
        link.classList.remove("active");
    });

    target.classList.add("active");

    const activeLink = document.querySelector(
        `.nav-link[data-page="${pageName}"]`
    );

    if (activeLink) {
        activeLink.classList.add("active");
    }

    currentPage = pageName;

    const titles = {
        overview: "Overview",
        analytics: "Financial Analytics",
        ml: "ML Intelligence",
        explainable: "Explainable AI",
        graph: "Graph Intelligence",
        detection: "Live Fraud Detection",
        privacy: "Privacy & Security"
    };

    const title = document.getElementById("pageTitle");

    if (title) {
        title.textContent = titles[pageName] || "Dashboard";
    }

    history.replaceState(null, "", `#${pageName}`);
    window.scrollTo({ top: 0, behavior: "instant" });

    if (pageName === "graph") {

        requestAnimationFrame(() => {
            setTimeout(() => {
                initializeNetwork3D();
            }, 150);
        });
    }

    setTimeout(() => {

        resizeThreeScenes();

        Object.values(charts).forEach(chart => {
            if (chart) chart.resize();
        });

    }, 200);
}


document.querySelectorAll(".nav-link").forEach(link => {

    link.addEventListener("click", event => {

        event.preventDefault();

        navigateTo(link.dataset.page);

    });

});


/* ============================================================
   2. CHART CONFIGURATION
============================================================ */

if (window.Chart) {
    Chart.defaults.font.family = "'DM Sans', sans-serif";
    Chart.defaults.color = "#82958A";
    Chart.defaults.plugins.legend.labels.usePointStyle = true;
}


function createChart(id, config) {

    const canvas = document.getElementById(id);

    if (!canvas) return;

    if (!window.Chart) {
        canvas.parentElement.textContent =
            "Charts are unavailable because Chart.js could not be loaded.";
        return;
    }

    if (charts[id]) {
        charts[id].destroy();
    }

    charts[id] = new Chart(canvas, config);
}


/* ============================================================
   3. OVERVIEW CHART
============================================================ */

function initializeOverviewChart(summary) {

    const models = summary.models.filter(
        model => model.status === "saved_evaluation" && model.metrics.f1_score !== undefined
    );

    createChart("overviewChart", {

        type: "bar",

        data: {

            labels: models.map(model => model.name),

            datasets: [{

                label: "F1 Score (%)",

                data: models.map(model => model.metrics.f1_score * 100),

                backgroundColor: [
                    "#07966A",
                    "#42B883",
                    "#9BDDBB"
                ],

                borderRadius: 9

            }]

        },

        options: {

            responsive: true,
            maintainAspectRatio: false,

            plugins: {
                legend: {
                    display: false
                }
            },

            scales: {

                y: {
                    beginAtZero: true,
                    max: 100,
                    grid: {
                        color: "#EEF4EF"
                    }
                },

                x: {
                    grid: {
                        display: false
                    }
                }

            }

        }

    });

}


/* ============================================================
   4. FINANCIAL ANALYTICS
============================================================ */

function initializeAnalyticsCharts(summary) {

    createChart("transactionChart", {

        type: "line",

        data: {

            labels: summary.activity.map(item => item.time),

            datasets: [{

                label: "Transactions per period",

                data: summary.activity.map(item => item.transactions),

                backgroundColor: [
                    "#07966A",
                    "#65C99B",
                    "#A9E3C3"
                ],

                borderRadius: 9

            }]

        },

        options: {
            responsive: true,
            maintainAspectRatio: false
        }

    });


    createChart("fraudChart", {

        type: "doughnut",

        data: {

            labels: [
                "Non-fraud proxy label",
                "Fraud proxy label"
            ],

            datasets: [{

                data: [
                    summary.dataset.proxy_non_fraud_transactions,
                    summary.dataset.proxy_fraud_transactions
                ],

                backgroundColor: [
                    "#B8EBD2",
                    "#07966A"
                ],

                borderWidth: 4,
                borderColor: "#FFFFFF"

            }]

        },

        options: {
            responsive: true,
            maintainAspectRatio: false,
            cutout: "70%"
        }

    });

    createChart("activityChart", {
        type: "line",
        data: {
            labels: summary.activity.map(item => item.time),
            datasets: [
                {
                    label: "Unique senders",
                    data: summary.activity.map(item => item.unique_senders),
                    borderColor: "#07966A",
                    tension: 0.25
                },
                {
                    label: "Unique receivers",
                    data: summary.activity.map(item => item.unique_receivers),
                    borderColor: "#65C99B",
                    tension: 0.25
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false
        }
    });

}


/* ============================================================
   5. ML INTELLIGENCE
============================================================ */

function initializeMLCharts(summary) {

    const models = summary.models.filter(
        model => model.status === "saved_evaluation"
    );

    createChart("modelChart", {

        type: "bar",

        data: {

            labels: models.map(model => model.name),

            datasets: [

                {
                    label: "Precision",
                    data: models.map(model => model.metrics.precision * 100),
                    backgroundColor: "#07966A"
                },

                {
                    label: "Recall",
                    data: models.map(model => model.metrics.recall * 100),
                    backgroundColor: "#65C99B"
                },

                {
                    label: "F1 Score",
                    data: models.map(model => model.metrics.f1_score * 100),
                    backgroundColor: "#B8EBD2"
                }

            ]

        },

        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                y: {
                    beginAtZero: true,
                    max: 100
                }
            }
        }

    });


    createChart("lossChart", {

        type: "line",

        data: {

            labels: summary.training_history.map(item => item.epoch),

            datasets: [

                {

                    label: "Training Loss",

                    data: summary.training_history.map(item => item.training_loss),

                    borderColor: "#07966A",
                    tension: 0.4

                },

                {

                    label: "Validation Loss",

                    data: summary.training_history.map(item => item.validation_loss),

                    borderColor: "#86CDA8",
                    tension: 0.4

                }

            ]

        },

        options: {
            responsive: true,
            maintainAspectRatio: false
        }

    });

}


/* ============================================================
   6. EXPLAINABLE AI
============================================================ */

function initializeFeatureChart(summary) {

    createChart("featureChart", {

        type: "bar",

        data: {

            labels: summary.feature_importance.map(
                item => item.feature.replaceAll("_", " ")
            ),

            datasets: [{

                label: "Feature Importance",

                data: summary.feature_importance.map(item => item.importance),

                backgroundColor: "#07966A",
                borderRadius: 7

            }]

        },

        options: {

            indexAxis: "y",
            responsive: true,
            maintainAspectRatio: false,

            plugins: {
                legend: {
                    display: false
                }
            }

        }

    });

}


/* ============================================================
   7. PRIVACY CHART
============================================================ */

function initializePrivacyChart(summary) {
    const membership = summary.privacy?.membership_inference;

    if (!membership) {
        createEmptyChart(
            "privacyChart",
            "Membership-inference data is unavailable."
        );
        return;
    }

    createEmptyChart(
        "privacyChart",
        membership.reason || "No membership-inference metrics are available.",
        membership.status === "diagnostic_only"
            ? "Diagnostic only"
            : "Data unavailable"
    );
}


/* ============================================================
   8. EMPTY CHART
============================================================ */

function createEmptyChart(id, message, title = "Data unavailable") {

    const canvas = document.getElementById(id);

    if (!canvas) return;

    const parent = canvas.parentElement;
    const emptyState = document.createElement("div");
    emptyState.style.textAlign = "center";
    emptyState.style.padding = "30px";
    emptyState.style.color = "#82958A";

    const heading = document.createElement("h3");
    heading.textContent = title;
    heading.style.color = "#087A54";

    const description = document.createElement("p");
    description.textContent = message;
    emptyState.append(heading, description);
    parent.replaceChildren(emptyState);

}


function setText(id, value) {
    const element = document.getElementById(id);
    if (element) element.textContent = value;
}


function modelByName(summary, name) {
    return summary.models.find(model => model.name === name);
}


function updateModelCard(summary, prefix, name) {
    const model = modelByName(summary, name);
    if (!model || model.status !== "saved_evaluation") {
        setText(`${prefix}F1`, "Unavailable");
        setText(`${prefix}Precision`, "Unavailable");
        setText(`${prefix}Recall`, "Unavailable");
        setText(`${prefix}RocAuc`, "Unavailable");
        setText(`${prefix}Status`, model ? model.reason : "No saved evaluation.");
        return;
    }

    setText(`${prefix}F1`, `${(model.metrics.f1_score * 100).toFixed(2)}%`);
    setText(`${prefix}Precision`, `${(model.metrics.precision * 100).toFixed(2)}%`);
    setText(`${prefix}Recall`, `${(model.metrics.recall * 100).toFixed(2)}%`);
    setText(`${prefix}RocAuc`, `${(model.metrics.roc_auc * 100).toFixed(2)}%`);
    setText(`${prefix}Status`, `Saved evaluation; threshold ${model.metrics.threshold}`);
}


function updateDashboard(summary) {
    const dataset = summary.dataset;
    const central = modelByName(summary, "Centralized Temporal");
    const xgboost = modelByName(summary, "XGBoost Temporal");
    const privacy = summary.privacy.differential_privacy;
    const membership = summary.privacy.membership_inference;
    const dp = privacy.metrics || {};
    const membershipMetrics = membership.metrics || {};

    setText("dashboardTotalTransactions", dataset.total_transactions.toLocaleString());
    setText("dashboardCentralF1", central?.metrics?.f1_score !== undefined
        ? `${(central.metrics.f1_score * 100).toFixed(2)}%`
        : "Unavailable");
    setText("dashboardXgboostAuc", xgboost?.metrics?.roc_auc !== undefined
        ? `${(xgboost.metrics.roc_auc * 100).toFixed(2)}%`
        : "Unavailable");
    setText("dashboardPrivacyEpsilon", dp.epsilon !== undefined
        ? Number(dp.epsilon).toFixed(4)
        : "Unavailable");

    setText("analyticsDatasetSize", dataset.total_transactions.toLocaleString());
    setText("analyticsTrainingSamples", summary.activity
        .filter(item => item.time <= 104)
        .reduce((sum, item) => sum + item.transactions, 0)
        .toLocaleString());
    setText("analyticsValidationSamples", summary.activity
        .filter(item => item.time > 104 && item.time <= 119)
        .reduce((sum, item) => sum + item.transactions, 0)
        .toLocaleString());
    setText("analyticsTestSamples", summary.activity
        .filter(item => item.time > 119)
        .reduce((sum, item) => sum + item.transactions, 0)
        .toLocaleString());

    updateModelCard(summary, "centralized", "Centralized Temporal");
    updateModelCard(summary, "xgboost", "XGBoost Temporal");
    updateModelCard(summary, "federated", "Federated GraphSAGE");

    setText("datasetFraudProxyNotice", dataset.label_definition);
    setText("privacyEpsilon", dp.epsilon !== undefined ? Number(dp.epsilon).toFixed(4) : "Unavailable");
    setText("privacyDelta", dp.delta !== undefined ? String(dp.delta) : "Unavailable");
    setText("privacyNoiseMultiplier", dp.noise_multiplier !== undefined
        ? String(dp.noise_multiplier)
        : "Unavailable");
    setText("privacyDpAccuracy", dp.test_accuracy !== undefined
        ? `${(Number(dp.test_accuracy) * 100).toFixed(2)}%`
        : "Unavailable");
    setText(
        "membershipAuc",
        membershipMetrics.attack_auc !== undefined
            ? `${(membershipMetrics.attack_auc * 100).toFixed(2)}% diagnostic`
            : "Not validated"
    );
    setText(
        "membershipAccuracy",
        membershipMetrics.attack_accuracy !== undefined
            ? `${(membershipMetrics.attack_accuracy * 100).toFixed(2)}% diagnostic`
            : "Not validated"
    );
    setText("membershipStatus", membership.reason);

    initializeOverviewChart(summary);
    initializeAnalyticsCharts(summary);
    initializeMLCharts(summary);
    if (summary.feature_importance.length) {
        initializeFeatureChart(summary);
    } else {
        createEmptyChart("featureChart", "Saved XGBoost feature importance is unavailable.");
    }
    initializePrivacyChart(summary);
}


async function loadDashboardSummary() {
    try {
        const response = await fetch(`${API_URL}/dashboard/summary`);
        const data = await response.json();
        if (!response.ok) {
            throw new Error(data.detail || "Dashboard data request failed.");
        }
        updateDashboard(data);
        setText("dashboardDataStatus", "Showing saved project data.");
    } catch (error) {
        console.error("Could not load dashboard data:", error);
        [
            "dashboardTotalTransactions",
            "dashboardCentralF1",
            "dashboardXgboostAuc",
            "dashboardPrivacyEpsilon",
            "analyticsDatasetSize",
            "analyticsTrainingSamples",
            "analyticsValidationSamples",
            "analyticsTestSamples",
        ].forEach(id => setText(id, "Unavailable"));
        setText("dashboardDataStatus", `Dashboard data unavailable: ${error.message}`);
        [
            "overviewChart",
            "transactionChart",
            "fraudChart",
            "activityChart",
            "modelChart",
            "lossChart",
            "featureChart",
            "privacyChart",
        ].forEach(id => createEmptyChart(id, "Connect to the backend to load saved project data."));
    }
}


/* ============================================================
   9. 3D HERO SHIELD
============================================================ */

function initializeHero3D() {

    const container = document.getElementById("hero3D");

    if (!container || !window.THREE) return;

    if (heroRenderer) return;

    const width = container.clientWidth;
    const height = container.clientHeight;

    if (!width || !height) return;

    heroScene = new THREE.Scene();

    heroCamera = new THREE.PerspectiveCamera(
        45,
        width / height,
        0.1,
        100
    );

    heroCamera.position.z = 8;

    heroRenderer = new THREE.WebGLRenderer({
        alpha: true,
        antialias: true
    });

    heroRenderer.setSize(width, height);

    container.appendChild(heroRenderer.domElement);

    heroScene.add(
        new THREE.AmbientLight(0xffffff, 1.5)
    );

    const light = new THREE.PointLight(
        0x07966A,
        3
    );

    light.position.set(3, 4, 5);

    heroScene.add(light);

    const geometry = new THREE.IcosahedronGeometry(1.6, 1);

    const material = new THREE.MeshPhysicalMaterial({
        color: 0x07966A,
        metalness: 0.4,
        roughness: 0.25,
        wireframe: true
    });

    const shield = new THREE.Mesh(
        geometry,
        material
    );

    heroScene.add(shield);


    function animate() {

        requestAnimationFrame(animate);

        shield.rotation.y += 0.006;
        shield.rotation.x += 0.003;

        heroRenderer.render(
            heroScene,
            heroCamera
        );

    }

    animate();

}


/* ============================================================
   10. LARGE 3D TRANSACTION NETWORK
============================================================ */

async function initializeNetwork3D() {

    if (currentPage !== "graph") return;

    const container = document.getElementById("network3D");

    if (!container) {
        console.error("ERROR: #network3D not found in HTML.");
        return;
    }

    if (!window.THREE) {
        console.error("ERROR: Three.js library is not loaded.");

        container.innerHTML = `
            <div class="graph-loading">
                Three.js failed to load. Check your internet connection.
            </div>
        `;

        return;
    }

    if (networkInitialized && networkRenderer) {
        resizeNetwork();
        return;
    }

    if (networkLoading) return;
    networkLoading = true;
    container.innerHTML = '<div class="graph-loading">Loading sampled transaction network...</div>';

    let networkData;
    try {
        const response = await fetch(`${API_URL}/dashboard/network`);
        const data = await response.json();
        if (!response.ok) {
            throw new Error(data.detail || "Network data request failed.");
        }
        if (
            !Array.isArray(data.nodes) ||
            !Array.isArray(data.edges) ||
            data.nodes.length === 0
        ) {
            throw new Error("Network data response has an invalid schema.");
        }
        networkData = data;
    } catch (error) {
        console.error("Could not load transaction network:", error);
        const message = document.createElement("div");
        message.className = "graph-loading";
        message.textContent = `Transaction network unavailable: ${error.message}`;
        container.replaceChildren(message);
        networkLoading = false;
        return;
    }

    networkLoading = false;

    if (currentPage !== "graph") return;

    const width = container.clientWidth;
    const height = container.clientHeight;

    if (width < 10 || height < 10) {
        console.warn("Graph container not ready. Retrying...");
        if (currentPage === "graph") {
            setTimeout(initializeNetwork3D, 300);
        }
        return;
    }

    console.log("Initializing 3D transaction network...");

    container.innerHTML = "";

    networkScene = new THREE.Scene();

    networkCamera = new THREE.PerspectiveCamera(
        50,
        width / height,
        0.1,
        1000
    );

    networkCamera.position.set(0, 0, 17);

    networkRenderer = new THREE.WebGLRenderer({
        antialias: true,
        alpha: false
    });

    networkRenderer.setPixelRatio(
        Math.min(window.devicePixelRatio, 2)
    );

    networkRenderer.setSize(width, height);

    networkRenderer.setClearColor(0xEFFAF3, 1);

    container.appendChild(networkRenderer.domElement);


    /* Lighting */

    networkScene.add(
        new THREE.AmbientLight(0xffffff, 1.8)
    );

    const mainLight = new THREE.PointLight(
        0x07966A,
        4
    );

    mainLight.position.set(5, 8, 12);

    networkScene.add(mainLight);


    /* Sampled account nodes */

    const nodePositions = new Map();

    networkData.nodes.forEach((account, index) => {
        const nodeCount = networkData.nodes.length;
        const angle = index * Math.PI * (3 - Math.sqrt(5));
        const vertical = 1 - ((index + 0.5) / nodeCount) * 2;
        const radiusAtHeight = Math.sqrt(1 - vertical * vertical);
        const position = new THREE.Vector3(
            Math.cos(angle) * radiusAtHeight * 4.5,
            vertical * 4.5,
            Math.sin(angle) * radiusAtHeight * 4.5
        );
        const suspicious = Number(account.fraud_proxy_label) === 1;

        const nodeGeometry = new THREE.SphereGeometry(
            suspicious ? 0.22 : 0.16,
            24,
            24
        );

        const nodeMaterial = new THREE.MeshStandardMaterial({

            color: suspicious ? 0xE35D6A : 0x07966A,

            emissive: suspicious ? 0x8D1F30 : 0x045C3C,

            emissiveIntensity: 0.35,

            metalness: 0.25,

            roughness: 0.2

        });

        const node = new THREE.Mesh(
            nodeGeometry,
            nodeMaterial
        );

        node.position.copy(position);

        networkScene.add(node);

        nodePositions.set(account.id, node.position);
    });


    /* Transaction connections */

    const connectionMaterial = new THREE.LineBasicMaterial({

        color: 0x299B70,

        transparent: true,

        opacity: 0.55

    });

    networkData.edges.forEach(edge => {
        const source = nodePositions.get(edge.source);
        const target = nodePositions.get(edge.target);
        if (!source || !target) return;

        const geometry = new THREE.BufferGeometry().setFromPoints([
            source,
            target
        ]);
        networkScene.add(new THREE.Line(geometry, connectionMaterial));
    });


    /* Mouse / touch rotation */

    let dragging = false;

    let previousX = 0;
    let previousY = 0;

    const canvas = networkRenderer.domElement;

    canvas.style.touchAction = "none";
    canvas.style.cursor = "grab";

    canvas.addEventListener("pointerdown", event => {

        if (event.pointerType === "mouse" && event.button !== 0) {
            return;
        }

        event.preventDefault();

        dragging = true;

        previousX = event.clientX;
        previousY = event.clientY;

        canvas.style.cursor = "grabbing";

        if (canvas.setPointerCapture) {
            canvas.setPointerCapture(event.pointerId);
        }

    });


    function stopGraphDragging(event) {

        dragging = false;

        canvas.style.cursor = "grab";

        if (
            event &&
            canvas.hasPointerCapture &&
            canvas.hasPointerCapture(event.pointerId)
        ) {
            canvas.releasePointerCapture(event.pointerId);
        }

    }


    canvas.addEventListener("pointerup", stopGraphDragging);
    canvas.addEventListener("pointercancel", stopGraphDragging);

    canvas.addEventListener("lostpointercapture", () => {

        dragging = false;

        canvas.style.cursor = "grab";

    });


    canvas.addEventListener("pointermove", event => {

        if (!dragging) return;

        event.preventDefault();

        const dx = event.clientX - previousX;
        const dy = event.clientY - previousY;

        networkScene.rotation.y += dx * 0.006;
        networkScene.rotation.x += dy * 0.006;

        previousX = event.clientX;
        previousY = event.clientY;

    });


    /* Zoom */

    canvas.addEventListener("wheel", event => {

        event.preventDefault();

        networkCamera.position.z += event.deltaY * 0.015;

        networkCamera.position.z = THREE.MathUtils.clamp(
            networkCamera.position.z,
            8,
            30
        );

    }, { passive: false });


    /* Animation */

    networkInitialized = true;

    function animateNetwork() {

        networkAnimationId = requestAnimationFrame(
            animateNetwork
        );

        if (!dragging) {

            networkScene.rotation.y += 0.0015;

            networkScene.rotation.x += 0.0008;

        }

        networkRenderer.render(
            networkScene,
            networkCamera
        );

    }

    animateNetwork();

    console.log("SUCCESS: 3D network rendered.");
    console.log("Three.js:", typeof THREE);
    console.log(
        "Graph dimensions:",
        container.clientWidth,
        container.clientHeight
    );
    console.log("Renderer:", networkRenderer);
    console.log("Scene children:", networkScene.children.length);

}


/* ============================================================
   11. GRAPH RESIZING
============================================================ */

function resizeNetwork() {

    const container = document.getElementById("network3D");

    if (!container || !networkRenderer || !networkCamera) {
        return;
    }

    const width = container.clientWidth;
    const height = container.clientHeight;

    if (!width || !height) return;

    networkCamera.aspect = width / height;

    networkCamera.updateProjectionMatrix();

    networkRenderer.setSize(width, height);

}


function resizeThreeScenes() {

    resizeNetwork();

    if (heroRenderer && heroCamera) {

        const container = document.getElementById("hero3D");

        if (!container) return;

        const width = container.clientWidth;
        const height = container.clientHeight;

        if (width && height) {

            heroCamera.aspect = width / height;

            heroCamera.updateProjectionMatrix();

            heroRenderer.setSize(width, height);

        }

    }

}

window.addEventListener("resize", resizeThreeScenes);


/* ============================================================
   12. BACKEND HEALTH CHECK
============================================================ */

async function checkBackend() {

    const statusText = document.getElementById("backendStatus");

    const statusDot = document.getElementById("backendDot");

    if (!statusText || !statusDot) return;

    try {

        const response = await fetch(`${API_URL}/health`);

        if (!response.ok) {
            throw new Error("Backend unavailable");
        }

        statusText.textContent = "Backend connected";

        statusDot.style.background = "#36C58B";

    } catch (error) {

        statusText.textContent = "Backend unavailable";

        statusDot.style.background = "#E35D6A";

    }

}

/* ============================================================
   13. LIVE FRAUD DETECTION
============================================================ */

const predictionForm = document.getElementById("predictionForm");

if (predictionForm) {

    predictionForm.addEventListener("submit", async event => {

        event.preventDefault();

        const button = predictionForm.querySelector(
            'button[type="submit"]'
        );

        const resultBox = document.getElementById(
            "predictionResult"
        );

        const formData = new FormData(predictionForm);

        const features = [
            "value",
            "time",
            "amount_log",
            "amount_deviation",
            "sender_transaction_count",
            "receiver_transaction_count",
            "sender_total_amount",
            "receiver_total_amount"
        ];

        const payload = {};

        for (const feature of features) {

            const rawValue = formData.get(feature);

            if (rawValue === null || rawValue.trim() === "") {

                resultBox.textContent =
                    "Please complete all eight fields.";

                return;

            }

            const number = Number(rawValue);

            if (!Number.isFinite(number)) {

                resultBox.textContent =
                    "Please enter valid numerical values.";

                return;

            }

            payload[feature] = number;

        }

        button.disabled = true;

        button.textContent = "ANALYZING...";

        resultBox.textContent = "Analyzing transaction...";

        try {

            const response = await fetch(
                `${API_URL}/predict`,
                {
                    method: "POST",

                    headers: {
                        "Content-Type": "application/json"
                    },

                    body: JSON.stringify(payload)
                }
            );

            const data = await response.json();

            if (!response.ok) {
                throw new Error(
                    data.detail || "Prediction failed"
                );
            }

            displayPredictionResult(data);

        } catch (error) {

            resultBox.innerHTML = `
                <h3>Prediction Failed</h3>
                <p>${escapeHTML(error.message)}</p>
            `;

        } finally {

            button.disabled = false;

            button.textContent = "ANALYZE TRANSACTION ->";

        }

    });

}


/* ============================================================
   14. PREDICTION RESULT
============================================================ */

function displayPredictionResult(data) {

    const resultBox = document.getElementById(
        "predictionResult"
    );

    if (!resultBox) return;

    const probability = Number(
        data.fraud_probability ??
        data.probability ??
        data.risk_score
    );

    const prediction =
        data.is_fraud ??
        data.fraud ??
        data.prediction;
    const threshold = Number(data.threshold);

    if (!Number.isFinite(probability)) {

        resultBox.textContent = JSON.stringify(data);

        return;

    }

    const percentage = probability <= 1
        ? probability * 100
        : probability;

    const fraud =
        prediction === true ||
        prediction === 1 ||
        prediction === "fraud" ||
        prediction === "Fraud" ||
        (
            prediction === undefined &&
            Number.isFinite(threshold) &&
            probability >= threshold
        );

    resultBox.innerHTML = `
        <div style="padding:25px;text-align:center;">

            <h2 style="color:${fraud ? "#D94B5B" : "#07966A"}">
                ${fraud ? "Suspicious Transaction" : "Lower Risk Transaction"}
            </h2>

            <h1 style="font-size:42px;">
                ${percentage.toFixed(2)}%
            </h1>

            <p>Model fraud probability</p>

        </div>
    `;

}


/* ============================================================
   15. HTML ESCAPING
============================================================ */

function escapeHTML(value) {

    return String(value).replace(/[&<>"']/g, character => {

        const entities = {
            "&": "&amp;",
            "<": "&lt;",
            ">": "&gt;",
            '"': "&quot;",
            "'": "&#39;"
        };

        return entities[character];

    });

}


/* ============================================================
   16. INITIALIZE DASHBOARD
============================================================ */

document.addEventListener("DOMContentLoaded", () => {

    initializeHero3D();

    checkBackend();
    setInterval(checkBackend, 15000);
    loadDashboardSummary();

    const initialPage = window.location.hash.replace("#", "");

    if (initialPage && document.getElementById(initialPage)) {

        navigateTo(initialPage);

    } else {

        navigateTo("overview");

    }

    console.log(
        "%c FinGraph Intelligence Ready ",
        "background:#07966A;color:white;padding:10px;font-weight:bold;"
    );

});
/* ============================================================
   17. CSV BULK FRAUD DETECTION
============================================================ */

document.addEventListener("DOMContentLoaded", () => {

    const csvForm = document.getElementById("csvUploadForm");

    if (!csvForm) return;

    csvForm.addEventListener("submit", async (event) => {

        event.preventDefault();

        const fileInput = document.getElementById("csvFile");
        const statusBox = document.getElementById("csvUploadStatus");
        const resultsBox = document.getElementById("csvResults");

        const file = fileInput.files[0];

        resultsBox.innerHTML = "";

        if (!file) {
            statusBox.textContent = "Please select a CSV file.";
            return;
        }

        if (!file.name.toLowerCase().endsWith(".csv")) {
            statusBox.textContent = "Only CSV files are supported.";
            return;
        }

        const formData = new FormData();
        formData.append("file", file);

        const submitButton = csvForm.querySelector(
            "button[type='submit']"
        );

        submitButton.disabled = true;
        submitButton.textContent = "ANALYZING CSV...";

        statusBox.textContent =
            "Uploading and analyzing transactions...";

        try {

            const response = await fetch(
                `${API_URL}/predict-csv`,
                {
                    method: "POST",
                    body: formData
                }
            );

            const data = await response.json();

            if (!response.ok) {
                throw new Error(
                    data.detail || "CSV analysis failed."
                );
            }

            statusBox.textContent =
                `Successfully analyzed: ${data.filename}`;

            const results = data.results || [];

            resultsBox.innerHTML = `
                <div class="csv-results-heading">
                    <div>
                        <h3>Analysis Overview</h3>
                        <p>
                            Fraud detection results for
                            ${escapeHTML(data.filename)}
                        </p>
                    </div>
                    <span class="csv-complete-badge">
                        Analysis Complete
                    </span>
                </div>

                <div class="csv-summary-grid">

                    <div class="csv-stat-card">
                        <span>Total Transactions</span>
                        <strong>
                            ${Number(data.total_transactions)}
                        </strong>
                    </div>

                    <div class="csv-stat-card suspicious">
                        <span>Suspicious Transactions</span>
                        <strong>
                            ${Number(data.suspicious_transactions)}
                        </strong>
                    </div>

                    <div class="csv-stat-card legitimate">
                        <span>Legitimate Transactions</span>
                        <strong>
                            ${Number(data.lower_risk_transactions)}
                        </strong>
                    </div>

                </div>

                <div class="csv-table-section">

                    <div class="csv-table-heading">
                        <h3>Transaction Results</h3>
                        <span>
                            ${results.length} records analyzed
                        </span>
                    </div>

                    <div class="csv-table-wrap">

                        <table class="csv-results-table">

                            <thead>
                                <tr>
                                    <th>#</th>
                                    <th>Fraud Probability</th>
                                    <th>Classification</th>
                                    <th>Risk Level</th>
                                </tr>
                            </thead>

                            <tbody>
                                ${results.map((item, index) => {

                                    const probability =
                                        Number(item.fraud_probability) * 100;

                                    const fraud =
                                        item.classification === "FRAUD";

                                    return `
                                        <tr>
                                            <td>${index + 1}</td>

                                            <td>
                                                <div class="csv-probability">
                                                    <strong>
                                                        ${probability.toFixed(2)}%
                                                    </strong>

                                                    <div class="csv-progress">
                                                        <span style="width:${Math.min(100, Math.max(0, probability))}%"></span>
                                                    </div>
                                                </div>
                                            </td>

                                            <td>
                                                <span class="csv-status ${fraud ? "fraud" : "legitimate"}">
                                                    ${escapeHTML(item.classification || "N/A")}
                                                </span>
                                            </td>

                                            <td>
                                                <span class="csv-risk ${fraud ? "high" : "low"}">
                                                    ${escapeHTML(item.risk_level || "N/A")}
                                                </span>
                                            </td>
                                        </tr>
                                    `;
                                }).join("")}
                            </tbody>

                        </table>

                    </div>

                </div>
            `;

        } catch (error) {

            statusBox.textContent =
                `Error: ${error.message}`;

        } finally {

            submitButton.disabled = false;
            submitButton.textContent = "UPLOAD & ANALYZE CSV";

        }

    });

});