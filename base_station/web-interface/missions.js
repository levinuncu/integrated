"use strict";

const byId = (id) => document.getElementById(id);
const canvas = byId("map");
const context = canvas.getContext("2d");
const inputs = { x: byId("goal-x"), y: byId("goal-y"), z: byId("goal-z") };
const phases = {
    start_accepted: "Auf dem Weg zum Ziel",
    arrived: "Ziel erreicht · Rückkehr wartet",
    return_accepted: "Auf dem Rückweg",
    home: "Zurück am Startpunkt",
    failed: "Mission fehlgeschlagen",
};
const metres = new Intl.NumberFormat("de-DE", { maximumFractionDigits: 2 });

let token = "";
let state = null;
let loading = false;
let sending = false;
let version = 0;
let feedback = "";
let plot = null;

function goalFromInputs() {
    const goal = {};
    for (const [axis, input] of Object.entries(inputs)) {
        const value = input.valueAsNumber;
        if (!Number.isFinite(value) || value < 0 || !state?.room || value > state.room.size[axis]) {
            return null;
        }
        goal[axis] = value;
    }
    return goal;
}

function mapPoint() {
    if (!state?.can_start && state?.mission
        && state.mission.room_id === state.room?.room_id && state.mission.state !== "home") {
        return state.mission.goal;
    }
    const x = inputs.x.valueAsNumber;
    const y = inputs.y.valueAsNumber;
    if (Number.isFinite(x) && Number.isFinite(y)
        && x >= 0 && x <= state.room.size.x && y >= 0 && y <= state.room.size.y) {
        return { x, y };
    }
    return null;
}

function drawMap() {
    const rect = canvas.getBoundingClientRect();
    const density = Math.max(1, window.devicePixelRatio || 1);
    const widthPx = Math.round(rect.width * density);
    const heightPx = Math.round(rect.height * density);
    if (canvas.width !== widthPx || canvas.height !== heightPx) {
        canvas.width = widthPx;
        canvas.height = heightPx;
    }
    context.setTransform(density, 0, 0, density, 0, 0);
    context.clearRect(0, 0, rect.width, rect.height);
    plot = null;

    const room = state?.room;
    if (!room || rect.width < 72 || rect.height < 72) return;

    const largest = Math.max(room.size.x, room.size.y);
    const relativeWidth = room.size.x / largest;
    const relativeHeight = room.size.y / largest;
    const span = Math.min((rect.width - 64) / relativeWidth, (rect.height - 64) / relativeHeight);
    const width = relativeWidth * span;
    const height = relativeHeight * span;
    const left = (rect.width - width) / 2;
    const top = (rect.height - height) / 2;
    plot = { left, top, width, height };

    const project = (point) => [
        left + width * (point.x / room.size.x),
        top + height * (1 - point.y / room.size.y),
    ];

    context.fillStyle = "#182738";
    context.fillRect(left, top, width, height);
    context.beginPath();
    for (let i = 1; i < 6; i++) {
        const x = left + (width * i) / 6;
        const y = top + (height * i) / 6;
        context.moveTo(x, top);
        context.lineTo(x, top + height);
        context.moveTo(left, y);
        context.lineTo(left + width, y);
    }
    context.strokeStyle = "#2a4057";
    context.stroke();
    context.strokeStyle = "#8ea9c3";
    context.strokeRect(left, top, width, height);

    context.fillStyle = "#b9c9dc";
    context.font = "12px system-ui";
    context.textAlign = "left";
    context.fillText(`Y · ${metres.format(room.size.y)} m`, left, top - 12);
    context.fillText("0", left, top + height + 18);
    context.textAlign = "right";
    context.fillText(`X · ${metres.format(room.size.x)} m`, left + width, top + height + 18);

    for (const beacon of room.beacons) {
        const [x, y] = project(beacon);
        context.beginPath();
        context.arc(x, y, 5, 0, 2 * Math.PI);
        context.fillStyle = "#67ddbb";
        context.fill();
    }

    const target = mapPoint();
    if (target) {
        const [x, y] = project(target);
        context.beginPath();
        context.moveTo(x, y - 9);
        context.lineTo(x + 9, y);
        context.lineTo(x, y + 9);
        context.lineTo(x - 9, y);
        context.closePath();
        context.fillStyle = "#ffba68";
        context.fill();
    }
}

function updateRoom() {
    const room = state?.room;
    byId("map-placeholder").hidden = Boolean(room);
    byId("beacon-details").hidden = !room;
    byId("room-info").textContent = room
        ? `${room.room_id} · ${["x", "y", "z"].map((axis) => metres.format(room.size[axis])).join(" × ")} m`
        : "";
    const items = (room?.beacons ?? []).map((beacon) => {
        const item = document.createElement("li");
        const position = ["x", "y", "z"].map((axis) => metres.format(beacon[axis])).join(" / ");
        item.textContent = `${beacon.id} · ${position} m (X / Y / Z)`;
        return item;
    });
    byId("beacons").replaceChildren(...items);
    for (const [axis, input] of Object.entries(inputs)) {
        input.value = "";
        input.max = room?.size[axis] ?? "";
    }
}

function render() {
    const selectable = Boolean(state?.can_start && !sending && state.room);
    for (const input of Object.values(inputs)) input.disabled = !selectable;
    canvas.dataset.selectable = String(selectable);
    byId("start").disabled = !selectable || !goalFromInputs();
    byId("return").disabled = sending || !state?.can_return;
    byId("confirm").hidden = !state?.can_confirm;
    byId("confirm").disabled = sending;

    const connection = byId("connection");
    connection.dataset.online = String(Boolean(state?.navigation_online));
    connection.textContent = state?.navigation_online ? "Navigation verbunden"
        : state?.link_online ? "Drohne verbunden · Navigation offline"
        : token ? "Warte auf Drohne" : "Zugangsschlüssel erforderlich";
    byId("phase").textContent = state?.pending === "start" ? "Startbefehl wird übermittelt"
        : state?.pending === "return_home" ? "Rückkehrbefehl wird übermittelt"
        : phases[state?.mission?.state]
            ?? (state?.can_start ? "Bereit für eine Mission" : "Warte auf Freigabe");
    const notice = byId("notice");
    notice.textContent = feedback || state?.notice || state?.mission?.error?.message
        || (state?.can_confirm ? "Prüfe die Position der Drohne, bevor du den Start wieder freigibst." : "");
    notice.hidden = !notice.textContent;
    drawMap();
}

function acceptStatus(next) {
    const previous = state;
    state = next;
    if (next.room?.room_id !== previous?.room?.room_id) {
        updateRoom();
    } else if (next.mission?.state === "home"
               && (previous?.mission?.state !== "home" || previous.mission.mission_id !== next.mission.mission_id)) {
        inputs.x.value = "";
        inputs.y.value = "";
    }
    if (next.mission && !next.can_start
        && next.mission.room_id === next.room?.room_id && next.mission.state !== "home") {
        for (const [axis, input] of Object.entries(inputs)) input.value = next.mission.goal[axis];
    }
    render();
}

async function request(path, body) {
    const headers = { Authorization: `Bearer ${token}` };
    const options = { headers, cache: "no-store", signal: AbortSignal.timeout(6000) };
    if (body !== undefined) {
        headers["Content-Type"] = "application/json";
        options.method = "POST";
        options.body = JSON.stringify(body);
    }
    const response = await fetch(`/api/navigation/${path}`, options);
    const data = await response.json().catch(() => null);
    if (!response.ok || !data) {
        const error = new Error(data?.error ?? "Missionsdienst ist nicht erreichbar.");
        error.status = response.status;
        throw error;
    }
    return data;
}

function connectionError(error) {
    feedback = error.message || "Missionsdienst ist nicht erreichbar.";
    if (error.status === 401) {
        token = "";
        byId("unlock").hidden = false;
        byId("access-token").focus();
    }
    if (state) {
        state = { ...state, link_online: false, navigation_online: false,
            can_start: false, can_return: false, can_confirm: false };
    }
    render();
}

async function refresh() {
    if (!token || loading || sending) return;
    const attempt = version;
    loading = true;
    try {
        const next = await request("status");
        if (attempt === version) {
            byId("unlock").hidden = true;
            if (!state?.link_online) feedback = "";
            acceptStatus(next);
        }
    } catch (error) {
        if (attempt === version) connectionError(error);
    } finally {
        loading = false;
    }
}

async function send(path, body) {
    if (sending) return;
    version++;
    sending = true;
    feedback = "";
    render();
    try {
        acceptStatus(await request(path, body));
    } catch (error) {
        if (error.status === 400 || error.status === 409) feedback = error.message;
        else connectionError(error);
    } finally {
        sending = false;
        render();
        refresh();
    }
}

byId("access-form").addEventListener("submit", (event) => {
    event.preventDefault();
    token = byId("access-token").value.trim();
    byId("access-token").value = "";
    version++;
    feedback = "";
    refresh();
});

canvas.addEventListener("click", (event) => {
    if (!state?.can_start || sending || !plot || !plot.width || !plot.height) return;
    const box = canvas.getBoundingClientRect();
    const u = (event.clientX - box.left - plot.left) / plot.width;
    const v = (event.clientY - box.top - plot.top) / plot.height;
    if (u < 0 || u > 1 || v < 0 || v > 1) return;
    const { size } = state.room;
    inputs.x.value = Math.min(size.x, Number((u * size.x).toFixed(3)));
    inputs.y.value = Math.min(size.y, Number(((1 - v) * size.y).toFixed(3)));
    render();
});

for (const input of Object.values(inputs)) input.addEventListener("input", render);

byId("start").addEventListener("click", () => {
    const goal = goalFromInputs();
    if (state?.can_start && goal) send("start", { room_id: state.room.room_id, goal });
});
byId("return").addEventListener("click", () => {
    if (state?.can_return) send("return", { mission_id: state.mission.mission_id });
});
byId("confirm").addEventListener("click", () => {
    if (state?.can_confirm) send("confirm", {});
});

new ResizeObserver(drawMap).observe(canvas);
setInterval(refresh, 800);
render();
