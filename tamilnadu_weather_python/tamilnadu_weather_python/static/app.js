const citySelect = document.getElementById("citySelect");
const refreshBtn = document.getElementById("refreshBtn");
const statusEl = document.getElementById("status");
const currentCard = document.getElementById("currentCard");

const weatherCodes = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    71: "Slight snow",
    73: "Moderate snow",
    75: "Heavy snow",
    80: "Slight rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    95: "Thunderstorm",
    96: "Thunderstorm with slight hail",
    99: "Thunderstorm with heavy hail"
};

function conditionFromCode(code) {
    return weatherCodes[code] || `Weather code ${code}`;
}

function formatHour(value) {
    const date = new Date(value);
    return date.toLocaleTimeString([], {
        hour: "2-digit",
        minute: "2-digit"
    });
}

function currentHourIndex(times, currentTime) {
    let best = 0;
    let bestDiff = Infinity;

    for (let i = 0; i < times.length; i++) {
        const diff = Math.abs(
            new Date(times[i]).getTime() -
            new Date(currentTime).getTime()
        );

        if (diff < bestDiff) {
            best = i;
            bestDiff = diff;
        }
    }

    return best;
}

async function fetchWeather() {
    const city = citySelect.value;

    statusEl.textContent = "Fetching latest weather...";
    refreshBtn.disabled = true;

    try {
        const response = await fetch(`/api/weather/${city}`);

        if (!response.ok) {
            throw new Error("Weather request failed");
        }

        const data = await response.json();

        renderWeather(data);

        const sourceStatus = data.served_from_cache
            ? "Server cache"
            : "Fresh provider request";

        statusEl.textContent =
            `Connected · ${sourceStatus} · automatic refresh every 10 minutes`;

    } catch (error) {
        console.error(error);
        statusEl.textContent =
            "Unable to fetch weather. Check that the backend is running.";
    } finally {
        refreshBtn.disabled = false;
    }
}

function renderWeather(data) {
    const current = data.current;

    document.getElementById("cityName").textContent =
        data.location.name;

    document.getElementById("temperature").textContent =
        Number(current.temperature_2m).toFixed(1);

    document.getElementById("condition").textContent =
        conditionFromCode(current.weather_code);

    document.getElementById("feelsLike").textContent =
        `${Number(current.apparent_temperature).toFixed(1)} °C`;

    document.getElementById("humidity").textContent =
        `${current.relative_humidity_2m}%`;

    document.getElementById("rain").textContent =
        `${current.rain} mm`;

    document.getElementById("precipitation").textContent =
        `${current.precipitation} mm`;

    document.getElementById("wind").textContent =
        `${Number(current.wind_speed_10m).toFixed(1)} km/h`;

    document.getElementById("pressure").textContent =
        `${Number(current.surface_pressure).toFixed(0)} hPa`;

    document.getElementById("updated").textContent =
        `Last fetched: ${new Date(data.fetched_at_utc).toLocaleString()}`;

    document.getElementById("feelsLike").parentElement.style.display = "block";
    document.getElementById("rain").parentElement.style.display = "block";
    document.getElementById("precipitation").parentElement.style.display = "block";
    document.getElementById("wind").parentElement.style.display = "block";
    
    currentCard.classList.remove("hidden");

    renderHourly(data);
}

function renderHourly(data) {
    const hourly = data.hourly;
    const container = document.getElementById("hourly");

    const start = currentHourIndex(
        hourly.time,
        data.current.time
    );

    const end = Math.min(start + 24, hourly.time.length);

    container.innerHTML = "";

    for (let i = start; i < end; i++) {
        const div = document.createElement("div");
        div.className = "hour";

        div.innerHTML = `
            <time>${formatHour(hourly.time[i])}</time>
            <p><strong>${Number(hourly.temperature_2m[i]).toFixed(1)}°C</strong></p>
            <small>${conditionFromCode(hourly.weather_code[i])}</small>
            <small>Rain: ${hourly.rain[i]} mm</small>
            <small>Rain chance: ${hourly.precipitation_probability[i]}%</small>
            <small>Wind: ${Number(hourly.wind_speed_10m[i]).toFixed(1)} km/h</small>
        `;

        container.appendChild(div);
    }
}

let currentMode = "live"; // "live" or "skyguard"
let skyguardMapping = {};
let demoCases = [];

const modeLiveBtn = document.getElementById("modeLiveBtn");
const modeSkyGuardBtn = document.getElementById("modeSkyGuardBtn");
const skyguardDashboard = document.getElementById("skyguardDashboard");
const hourlyCard = document.getElementById("hourlyCard");
const demoControls = document.getElementById("demoControls");
const demoCaseSelect = document.getElementById("demoCaseSelect");
const demoDateDisplay = document.getElementById("demoDateDisplay");
const footerLive = document.getElementById("footerLive");
const footerHistorical = document.getElementById("footerHistorical");

// Init application
async function initApp() {
    // Try to load mapping and demo cases
    try {
        const mapRes = await fetch("/api/skyguard/mapping");
        if (mapRes.ok) {
            const mapData = await mapRes.json();
            skyguardMapping = mapData.mapping;
        }

        const caseRes = await fetch("/api/skyguard/cases");
        if (caseRes.ok) {
            const caseData = await caseRes.json();
            demoCases = caseData.cases;
            
            // Populate demo case dropdown
            demoCases.forEach(c => {
                const opt = document.createElement("option");
                opt.value = c.id;
                opt.textContent = c.label;
                demoCaseSelect.appendChild(opt);
            });
        }
    } catch (e) {
        console.log("SkyGuard data not available yet.");
    }
    
    citySelect.addEventListener("change", handleSelectionChange);
    demoCaseSelect.addEventListener("change", handleDemoCaseSelection);
    refreshBtn.addEventListener("click", () => {
        if (currentMode === "live") fetchWeather();
    });
    
    modeLiveBtn.addEventListener("click", () => switchMode("live"));
    modeSkyGuardBtn.addEventListener("click", () => switchMode("skyguard"));
    
    document.querySelectorAll('input[name="sgSource"]').forEach(radio => {
        radio.addEventListener("change", handleSourceChange);
    });

    // Initial fetch.
    fetchWeather();
    
    // Automatically fetch live every 10 minutes.
    setInterval(() => {
        if (currentMode === "live" || (currentMode === "skyguard" && document.querySelector('input[name="sgSource"]:checked').value === "live")) {
            fetchWeather();
            if(currentMode === "skyguard") fetchSkyGuardLive();
        }
    }, 10 * 60 * 1000);
}

function switchMode(mode) {
    currentMode = mode;
    
    if (mode === "live") {
        modeLiveBtn.classList.add("active");
        modeSkyGuardBtn.classList.remove("active");
        skyguardDashboard.classList.add("hidden");
        demoControls.classList.add("hidden");
        hourlyCard.classList.remove("hidden");
        document.getElementById("currentLabel").textContent = "Current weather";
        footerLive.classList.remove("hidden");
        footerHistorical.classList.add("hidden");
        fetchWeather();
    } else {
        modeSkyGuardBtn.classList.add("active");
        modeLiveBtn.classList.remove("active");
        skyguardDashboard.classList.remove("hidden");
        hourlyCard.classList.add("hidden");
        handleSourceChange();
    }
}

function handleSourceChange() {
    const source = document.querySelector('input[name="sgSource"]:checked').value;
    const pipelineLive = document.getElementById("pipelineLive");
    const pipelineHist = document.getElementById("pipelineHistorical");
    
    if (source === "historical") {
        demoControls.classList.remove("hidden");
        footerHistorical.classList.remove("hidden");
        footerLive.classList.add("hidden");
        document.getElementById("currentLabel").textContent = "Historical observation";
        
        if (pipelineLive) pipelineLive.classList.add("hidden");
        if (pipelineHist) pipelineHist.classList.remove("hidden");
        
        if (!demoCaseSelect.value && demoCases.length > 0) {
            demoCaseSelect.value = demoCases[0].id;
        }
        handleDemoCaseSelection();
    } else {
        demoControls.classList.add("hidden");
        footerLive.classList.remove("hidden");
        footerHistorical.classList.add("hidden");
        document.getElementById("currentLabel").textContent = "Current weather";
        
        if (pipelineLive) pipelineLive.classList.remove("hidden");
        if (pipelineHist) pipelineHist.classList.add("hidden");
        
        fetchSkyGuardLive();
    }
}

function handleSelectionChange() {
    if (currentMode === "live") {
        fetchWeather();
    } else {
        const source = document.querySelector('input[name="sgSource"]:checked').value;
        if (source === "live") {
            fetchWeather();
            fetchSkyGuardLive();
        }
    }
}

function handleDemoCaseSelection() {
    const caseId = demoCaseSelect.value;
    if (!caseId) return;
    
    const demoCase = demoCases.find(c => c.id === caseId);
    if (demoCase) {
        // Find city that maps to this station
        let mappedCity = "";
        for (const [city, station] of Object.entries(skyguardMapping)) {
            if (station === demoCase.station_id) {
                mappedCity = city;
                break;
            }
        }
        
        if (mappedCity) {
            citySelect.value = mappedCity;
        }
        
        fetchSkyGuard(demoCase.station_id, demoCase.date);
    }
}

async function fetchSkyGuardLive() {
    statusEl.textContent = "Analyzing live observation against historical baseline...";
    const city = citySelect.value;
    
    try {
        const response = await fetch(`/api/skyguard/live/${city}`);
        
        if (!response.ok) {
            throw new Error("Live analysis unavailable");
        }
        
        const data = await response.json();
        
        // Populate observation basics for live skyguard
        document.getElementById("cityName").textContent = citySelect.options[citySelect.selectedIndex].text;
        if (data.coordinate) {
            document.getElementById("cityName").textContent += ` (${data.coordinate.latitude}, ${data.coordinate.longitude})`;
        }
        
        renderSkyGuard(data);
        
        statusEl.textContent = `Live SkyGuard Analysis · Station: ${data.station_id}`;
        
    } catch (e) {
        console.error(e);
        statusEl.textContent = "SkyGuard analysis is currently unavailable for this observation.";
    }
}

async function fetchSkyGuard(stationId, dateStr) {
    statusEl.textContent = "Analyzing historical observation...";
    demoDateDisplay.textContent = dateStr;
    
    try {
        const response = await fetch(`/api/skyguard/history/${stationId}/${dateStr}`);
        
        if (!response.ok) {
            throw new Error("Analysis unavailable");
        }
        
        const data = await response.json();
        
        // Populate observation basics
        document.getElementById("cityName").textContent = citySelect.options[citySelect.selectedIndex].text;
        if (data.coordinate) {
            document.getElementById("cityName").textContent += ` (${data.coordinate.latitude}, ${data.coordinate.longitude})`;
        }
        document.getElementById("temperature").textContent = Number(data.observation.temperature_c).toFixed(1);
        document.getElementById("humidity").textContent = `${Number(data.observation.humidity_pct).toFixed(0)}%`;
        document.getElementById("pressure").textContent = `${Number(data.observation.pressure_hpa).toFixed(0)} hPa`;
        document.getElementById("condition").textContent = "Historical record";
        
        // Hide live-only fields
        document.getElementById("feelsLike").parentElement.style.display = "none";
        document.getElementById("rain").parentElement.style.display = "none";
        document.getElementById("precipitation").parentElement.style.display = "none";
        document.getElementById("wind").parentElement.style.display = "none";
        
        currentCard.classList.remove("hidden");
        
        renderSkyGuard(data);
        
        statusEl.textContent = `Historical SkyGuard Analysis · Station: ${stationId}`;
        
    } catch (e) {
        console.error(e);
        statusEl.textContent = "SkyGuard analysis is currently unavailable for this observation.";
    }
}

function setStatusClasses(elementId, status) {
    const el = document.getElementById(elementId);
    if (!el) return;
    el.className = ""; // clear
    if (status === "NORMAL" || status === "HEALTHY" || status === "CONSISTENT") {
        el.classList.add("sg-status-normal");
    } else if (status === "WATCH" || status === "DEGRADED") {
        el.classList.add("sg-status-watch");
    } else if (status === "UNKNOWN") {
        el.classList.add("sg-status-text"); // Use base gray
    } else {
        el.classList.add("sg-status-anomalous");
    }
    
    // Human readable text mapping
    let text = status;
    if (status === "CONSISTENT") text = "CONSISTENT \u2713";
    else if (status === "NORMAL" || status === "HEALTHY") text = `${status} \u2713`;
    else if (status === "UNKNOWN") text = "NOT AVAILABLE";
    el.textContent = text;
}

function renderList(elementId, list) {
    const el = document.getElementById(elementId);
    if (!el) return;
    el.innerHTML = "";
    if (!list || list.length === 0) {
        const li = document.createElement("li");
        li.textContent = "No specific evidence available.";
        el.appendChild(li);
        return;
    }
    list.forEach(item => {
        const li = document.createElement("li");
        li.textContent = item;
        el.appendChild(li);
    });
}

function formatRootCause(cause) {
    if (!cause) return "--";
    return cause.split('_').map(word => word.charAt(0).toUpperCase() + word.slice(1).toLowerCase()).join(' ');
}

function renderSkyGuard(data) {
    // Final Decision
    setStatusClasses("sgDecisionStatus", data.fusion.status);
    
    const card = document.querySelector(".sg-decision-card");
    card.className = "card sg-decision-card";
    if (data.fusion.status === "NORMAL") card.classList.add("status-normal");
    else if (data.fusion.status === "WATCH") card.classList.add("status-watch");
    else card.classList.add("status-anomalous");
    
    document.getElementById("sgConfidence").textContent = data.fusion.confidence;
    document.getElementById("sgRootCause").textContent = formatRootCause(data.fusion.root_cause);
    document.getElementById("sgDecisionExplanation").textContent = data.fusion.explanation;
    
    const baselineEl = document.getElementById("sgBaselineType");
    if (baselineEl) {
        if (data.expected_context && data.expected_context.baseline_type) {
            baselineEl.textContent = data.expected_context.baseline_type;
        } else {
            baselineEl.textContent = "--";
        }
    }
    
    // Regional Callout
    const callout = document.getElementById("sgRegionalCallout");
    if (data.fusion.root_cause === "REGIONAL_WEATHER_EVENT") {
        callout.classList.remove("hidden");
    } else {
        callout.classList.add("hidden");
    }
    
    // Parse evidence arrays
    renderList("sgEvidenceList", data.fusion.evidence);
    renderList("sgPhysicsEvidence", data.detectors.physics.evidence);
    renderList("sgStatEvidence", data.detectors.statistical.evidence);
    
    let peerEvidenceToRender = data.detectors.peer.evidence ? [...data.detectors.peer.evidence] : [];
    if (data.detectors.peer.peer_count !== undefined && data.detectors.peer.peer_count !== null) {
        peerEvidenceToRender.push(`(Peer Count: ${data.detectors.peer.peer_count})`);
    }
    renderList("sgPeerEvidence", peerEvidenceToRender);
    
    // Detectors
    setStatusClasses("sgPhysicsStatus", data.detectors.physics.status);
    setStatusClasses("sgStatStatus", data.detectors.statistical.status);
    setStatusClasses("sgPeerStatus", data.detectors.peer.status);
    
    // Trust
    if (data.health.score !== null && data.health.score !== undefined) {
        document.getElementById("sgTrustScore").textContent = Math.round(data.health.score);
        document.getElementById("sgTrustMax").textContent = "/ 100";
        setStatusClasses("sgTrustStatus", data.health.status);
        document.getElementById("sgTrustExplanation").textContent = data.health.explanation;
        document.getElementById("sgRecentAnomalies").textContent = data.health.recent_anomalies;
        document.getElementById("sgRecentWatches").textContent = data.health.recent_watches;
        document.getElementById("sgConsecutiveAnomalies").textContent = data.health.consecutive_anomalies;
        drawChart(data.health.history);
    } else {
        document.getElementById("sgTrustScore").textContent = "--";
        document.getElementById("sgTrustMax").textContent = "";
        document.getElementById("sgTrustStatus").textContent = "UNAVAILABLE";
        document.getElementById("sgTrustStatus").className = "sg-status-text";
        document.getElementById("sgTrustExplanation").textContent = data.health.explanation;
        document.getElementById("sgRecentAnomalies").textContent = "--";
        document.getElementById("sgRecentWatches").textContent = "--";
        document.getElementById("sgConsecutiveAnomalies").textContent = "--";
        const svg = document.getElementById("sgHealthChart");
        svg.innerHTML = '<text x="50%" y="50%" dominant-baseline="middle" text-anchor="middle" fill="#94a3b8">No historical context</text>';
    }
    
    // History Table
    const tbody = document.getElementById("sgHistoryTableBody");
    tbody.innerHTML = "";
    
    if (data.health.history && data.health.history.length > 0) {
        // Sort descending for table
        const tableData = [...data.health.history].reverse().slice(0, 7);
        tableData.forEach(row => {
            const tr = document.createElement("tr");
            
            let statusColor = "#334155";
            if(row.fusion_status === 'NORMAL') statusColor = "#16a34a";
            else if(row.fusion_status === 'WATCH') statusColor = "#ca8a04";
            else statusColor = "#dc2626";
            
            tr.innerHTML = `
                <td>${row.timestamp_str}</td>
                <td style="color: ${statusColor}; font-weight: 600;">${row.fusion_status}</td>
                <td>${formatRootCause(row.root_cause)}</td>
                <td>${Math.round(row.station_health_score)}</td>
            `;
            tbody.appendChild(tr);
        });
    } else {
        const tr = document.createElement("tr");
        tr.innerHTML = `<td colspan="4" style="text-align:center;">No recent events</td>`;
        tbody.appendChild(tr);
    }
}

function drawChart(historyData) {
    const svg = document.getElementById("sgHealthChart");
    svg.innerHTML = "";
    
    if (!historyData || historyData.length === 0) return;
    
    const width = svg.clientWidth || 500;
    const height = 150;
    const padding = { top: 10, right: 10, bottom: 20, left: 30 };
    
    const innerWidth = width - padding.left - padding.right;
    const innerHeight = height - padding.top - padding.bottom;
    
    // Score domain is 0 to 100
    const minY = 0;
    const maxY = 100;
    
    const xStep = innerWidth / (Math.max(historyData.length - 1, 1));
    
    // Draw axes
    const xAxis = document.createElementNS("http://www.w3.org/2000/svg", "line");
    xAxis.setAttribute("x1", padding.left);
    xAxis.setAttribute("y1", height - padding.bottom);
    xAxis.setAttribute("x2", width - padding.right);
    xAxis.setAttribute("y2", height - padding.bottom);
    xAxis.setAttribute("stroke", "#cbd5e1");
    svg.appendChild(xAxis);
    
    // Draw grid lines
    [0, 50, 100].forEach(val => {
        const yPos = padding.top + innerHeight - ((val / 100) * innerHeight);
        
        const line = document.createElementNS("http://www.w3.org/2000/svg", "line");
        line.setAttribute("x1", padding.left);
        line.setAttribute("y1", yPos);
        line.setAttribute("x2", width - padding.right);
        line.setAttribute("y2", yPos);
        line.setAttribute("stroke", "#e2e8f0");
        line.setAttribute("stroke-dasharray", "4");
        svg.appendChild(line);
        
        const text = document.createElementNS("http://www.w3.org/2000/svg", "text");
        text.setAttribute("x", padding.left - 5);
        text.setAttribute("y", yPos + 4);
        text.setAttribute("text-anchor", "end");
        text.setAttribute("font-size", "10px");
        text.setAttribute("fill", "#64748b");
        text.textContent = val;
        svg.appendChild(text);
    });
    
    // Create path
    let d = "";
    historyData.forEach((point, i) => {
        const x = padding.left + (i * xStep);
        const y = padding.top + innerHeight - ((point.station_health_score / 100) * innerHeight);
        
        if (i === 0) d += `M ${x} ${y} `;
        else d += `L ${x} ${y} `;
        
        // Add points
        const circle = document.createElementNS("http://www.w3.org/2000/svg", "circle");
        circle.setAttribute("cx", x);
        circle.setAttribute("cy", y);
        circle.setAttribute("r", 3);
        circle.setAttribute("fill", "#3b82f6");
        svg.appendChild(circle);
    });
    
    const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
    path.setAttribute("d", d);
    path.setAttribute("fill", "none");
    path.setAttribute("stroke", "#3b82f6");
    path.setAttribute("stroke-width", "2");
    
    // Append path before circles so points sit on top
    svg.insertBefore(path, svg.querySelector("circle"));
}

// Start
initApp();

