import fs from 'node:fs/promises';
import path from 'node:path';

const CENTER_LAT = 56.9669;
const CENTER_LON = 24.2265;
const RADIUS_M = 1200;

// Real Biķernieki landmark coordinates (WGS84) from satellite/OSM reference
const START_FINISH_REF = { lat: 56.9668, lon: 24.2264 }; // Main straight beside Spīdveja Stadions
const SPEEDWAY_REF = { lat: 56.9663, lon: 24.2286 }; // Spīdveja Stadions oval center
const EIZENSTEINA_HAIRPIN_REF = { lat: 56.9693, lon: 24.2202 }; // Big tan sand trap hairpin (Image 4)
const SMILSU_KALNS_REF = { lat: 56.9695, lon: 24.2305 }; // Smilšu kalns ("Sand Hill") corner

const OUT_DIR = path.resolve('src/assets/tracks/bikernieki');
const RAW_GEOJSON_PATH = path.join(OUT_DIR, 'bikernieki_raw.geojson');
const PROCESSED_JSON_PATH = path.join(OUT_DIR, 'bikernieki_circuit.json');

const OVERPASS_ENDPOINTS = [
  'https://overpass-api.de/api/interpreter',
  'https://lz4.overpass-api.de/api/interpreter',
  'https://overpass.private.coffee/api/interpreter',
  'https://overpass.kumi.systems/api/interpreter',
];

const OVERPASS_QUERY = `[out:json][timeout:35];
(
  way(around:${RADIUS_M},${CENTER_LAT},${CENTER_LON})["highway"="raceway"];
  way(around:${RADIUS_M},${CENTER_LAT},${CENTER_LON})["leisure"="track"];
  way(around:${RADIUS_M},${CENTER_LAT},${CENTER_LON})["sport"~"motor|karting|speedway"];
  relation(around:${RADIUS_M},${CENTER_LAT},${CENTER_LON})["route"="raceway"];
  relation(around:${RADIUS_M},${CENTER_LAT},${CENTER_LON})["sport"="motor"];
);
(._;>;);
out body;`;

const COS_LAT = Math.cos((CENTER_LAT * Math.PI) / 180);
const M_PER_LAT = 111320;
const M_PER_LON = 111320 * COS_LAT;

function toLocalXZ(lat, lon) {
  return {
    x: (lon - CENTER_LON) * M_PER_LON,
    z: -(lat - CENTER_LAT) * M_PER_LAT,
  };
}

function haversineM(lat1, lon1, lat2, lon2) {
  const dx = (lon2 - lon1) * M_PER_LON;
  const dz = -(lat2 - lat1) * M_PER_LAT;
  return Math.hypot(dx, dz);
}

function polylineLengthM(coords) {
  let len = 0;
  for (let i = 1; i < coords.length; i++) {
    len += haversineM(coords[i - 1].lat, coords[i - 1].lon, coords[i].lat, coords[i].lon);
  }
  return len;
}

async function fetchOverpass() {
  let lastErr = null;
  for (const url of OVERPASS_ENDPOINTS) {
    try {
      console.log(`Querying Overpass API: ${url} ...`);
      const res = await fetch(url, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/x-www-form-urlencoded;charset=UTF-8',
          Accept: 'application/json',
          'User-Agent': 'DinamikaEngine/1.0 (local-track-fetcher)',
        },
        body: `data=${encodeURIComponent(OVERPASS_QUERY)}`,
      });
      if (!res.ok) throw new Error(`HTTP ${res.status} ${res.statusText}`);
      const json = await res.json();
      if (!json.elements || json.elements.length === 0) {
        throw new Error('Empty elements returned');
      }
      return json;
    } catch (err) {
      console.warn(`Overpass endpoint failed (${url}): ${err.message}`);
      lastErr = err;
    }
  }
  throw lastErr ?? new Error('All Overpass endpoints failed');
}

function toGeoJSON(elements) {
  const nodes = new Map();
  const ways = [];
  const relations = [];

  for (const el of elements) {
    if (el.type === 'node') nodes.set(el.id, { id: el.id, lat: el.lat, lon: el.lon });
    else if (el.type === 'way') ways.push(el);
    else if (el.type === 'relation') relations.push(el);
  }

  const features = [];
  for (const w of ways) {
    const coords = [];
    for (const nid of w.nodes || []) {
      const n = nodes.get(nid);
      if (n) coords.push([n.lon, n.lat]);
    }
    if (coords.length < 2) continue;
    features.push({
      type: 'Feature',
      id: `way/${w.id}`,
      properties: { osmType: 'way', id: w.id, ...(w.tags || {}) },
      geometry: { type: 'LineString', coordinates: coords },
    });
  }

  return {
    geojson: { type: 'FeatureCollection', features },
    nodes,
    ways,
    relations,
  };
}

function isExcludedWay(tags = {}) {
  const sport = (tags.sport || '').toLowerCase();
  const surface = (tags.surface || '').toLowerCase();
  const name = (tags.name || '').toLowerCase();
  if (tags.highway !== 'raceway' && tags.leisure !== 'track') return true;
  if (/kart|speedway|cycling|bmx|run|athlet|horse|drift/.test(sport)) return true;
  if (/dirt|sand|gravel|unpaved|clay|mud|earth/.test(surface)) return true;
  if (/spīdvej|speedway|karting|rallijkros|rallycross|kros|pit|boks/.test(name)) return true;
  if (tags.service === 'pit_lane' || tags.raceway === 'pit_lane') return true;
  return false;
}

/**
 * Stitches a closed sequence of OSM way segments starting from a way near Start/Finish,
 * choosing the outermost clockwise continuation at junctions (so we follow the 3.66 km
 * Grand Car Ring rather than inner rallycross/moto/karting shortcuts).
 */
function stitchWaysFromIds(wayList, nodes) {
  const adj = new Map();
  const addEdge = (u, v, way, reversed) => {
    if (!adj.has(u)) adj.set(u, []);
    adj.get(u).push({ from: u, to: v, way, reversed });
  };

  for (const w of wayList) {
    if (!w.nodes || w.nodes.length < 2) continue;
    addEdge(w.nodes[0], w.nodes[w.nodes.length - 1], w, false);
    if (w.tags?.oneway !== 'yes') {
      addEdge(w.nodes[w.nodes.length - 1], w.nodes[0], w, true);
    }
  }

  // Find candidate edge passing closest to Start/Finish heading NE (dx > 0, dz < 0)
  let bestWay = null;
  let bestDist = Infinity;
  for (const w of wayList) {
    for (const nid of w.nodes || []) {
      const n = nodes.get(nid);
      if (!n) continue;
      const d = haversineM(n.lat, n.lon, START_FINISH_REF.lat, START_FINISH_REF.lon);
      if (d < bestDist) {
        bestDist = d;
        bestWay = w;
      }
    }
  }
  if (!bestWay) return null;

  // Check if single closed way already forms a full ~3.4-3.9 km loop
  if (bestWay.nodes[0] === bestWay.nodes[bestWay.nodes.length - 1]) {
    const pts = bestWay.nodes.map((id) => nodes.get(id)).filter(Boolean);
    if (polylineLengthM(pts) > 2500) {
      return { coords: pts, usedWayIds: [bestWay.id] };
    }
  }

  // Try starting from bestWay in its natural direction (and reversed if needed)
  const used = new Set();
  const seq = [];
  const startNode = bestWay.nodes[0];
  let currNode = bestWay.nodes[bestWay.nodes.length - 1];

  const getEdgeCoords = (edge) => {
    const arr = edge.reversed ? [...edge.way.nodes].reverse() : edge.way.nodes;
    return arr.map((id) => nodes.get(id)).filter(Boolean);
  };

  const firstCoords = bestWay.nodes.map((id) => nodes.get(id)).filter(Boolean);
  seq.push(...firstCoords);
  used.add(bestWay.id);
  const usedIds = [bestWay.id];

  // Track centroid bias roughly toward center of circuit (56.9685, 24.2285) for clockwise outer choice
  for (let step = 0; step < 200; step++) {
    if (currNode === startNode && used.size > 2) break;
    const outs = (adj.get(currNode) || []).filter((e) => !used.has(e.way.id));
    if (outs.length === 0) break;

    let chosen = outs[0];
    if (outs.length > 1) {
      // Compute incoming direction vector in local XZ
      const pPrev = seq[Math.max(0, seq.length - 2)];
      const pCurr = seq[seq.length - 1];
      const inDx = (pCurr.lon - pPrev.lon) * M_PER_LON;
      const inDz = -(pCurr.lat - pPrev.lat) * M_PER_LAT;
      const inLen = Math.hypot(inDx, inDz) || 1;
      const ix = inDx / inLen;
      const iz = inDz / inLen;

      // Prefer continuing smoothly straight or turning gently outward (left/right based on clockwise outer loop)
      let bestScore = -Infinity;
      for (const cand of outs) {
        const cPts = getEdgeCoords(cand);
        if (cPts.length < 2) continue;
        const outDx = (cPts[1].lon - cPts[0].lon) * M_PER_LON;
        const outDz = -(cPts[1].lat - cPts[0].lat) * M_PER_LAT;
        const outLen = Math.hypot(outDx, outDz) || 1;
        const ox = outDx / outLen;
        const oz = outDz / outLen;
        const align = ix * ox + iz * oz; // prefer straight continuation at track junctions
        const distFromCenter = haversineM(
          cPts[Math.min(cPts.length - 1, 2)].lat,
          cPts[Math.min(cPts.length - 1, 2)].lon,
          56.9685,
          24.2280,
        );
        const nameBonus = /auto|biķerniek|car/i.test(cand.way.tags?.name || '') ? 0.5 : 0;
        const score = align * 2.0 + Math.min(0.6, distFromCenter / 900) + nameBonus;
        if (score > bestScore) {
          bestScore = score;
          chosen = cand;
        }
      }
    }

    const cPts = getEdgeCoords(chosen);
    seq.push(...cPts.slice(1));
    used.add(chosen.way.id);
    usedIds.push(chosen.way.id);
    currNode = chosen.to;
  }

  return { coords: seq, usedWayIds: usedIds };
}

function stitchFromRelation(rel, wayById, nodes) {
  const memberWays = [];
  for (const m of rel.members || []) {
    if (m.type === 'way' && wayById.has(m.ref)) {
      memberWays.push(wayById.get(m.ref));
    }
  }
  if (memberWays.length === 0) return null;

  // Ordered chain stitch allowing reversal of un-ordered relation members
  const remaining = new Set(memberWays.map((w) => w.id));
  const chain = [];
  const startW = memberWays[0];
  chain.push(...startW.nodes);
  remaining.delete(startW.id);
  const usedIds = [startW.id];

  while (remaining.size > 0) {
    const tail = chain[chain.length - 1];
    let matched = null;
    let rev = false;
    for (const w of memberWays) {
      if (!remaining.has(w.id)) continue;
      if (w.nodes[0] === tail) {
        matched = w;
        rev = false;
        break;
      }
      if (w.nodes[w.nodes.length - 1] === tail) {
        matched = w;
        rev = true;
        break;
      }
    }
    if (!matched) {
      // Nearest node bridge fallback
      const tailN = nodes.get(tail);
      let bestD = Infinity;
      for (const w of memberWays) {
        if (!remaining.has(w.id)) continue;
        const nStart = nodes.get(w.nodes[0]);
        const nEnd = nodes.get(w.nodes[w.nodes.length - 1]);
        const dS = nStart && tailN ? haversineM(tailN.lat, tailN.lon, nStart.lat, nStart.lon) : Infinity;
        const dE = nEnd && tailN ? haversineM(tailN.lat, tailN.lon, nEnd.lat, nEnd.lon) : Infinity;
        if (dS < bestD) { bestD = dS; matched = w; rev = false; }
        if (dE < bestD) { bestD = dE; matched = w; rev = true; }
      }
      if (!matched || bestD > 60) break;
    }
    const pts = rev ? [...matched.nodes].reverse() : matched.nodes;
    chain.push(...pts.slice(1));
    remaining.delete(matched.id);
    usedIds.push(matched.id);
  }

  const coords = chain.map((id) => nodes.get(id)).filter(Boolean);
  return { coords, usedWayIds: usedIds };
}

function ensureClockwiseAndStartAtSF(rawCoords) {
  // Remove duplicate consecutive points
  const pts = [];
  for (const p of rawCoords) {
    if (
      pts.length === 0 ||
      haversineM(pts[pts.length - 1].lat, pts[pts.length - 1].lon, p.lat, p.lon) > 0.5
    ) {
      pts.push(p);
    }
  }
  // Drop closing duplicate if same as first
  if (
    pts.length > 3 &&
    haversineM(pts[0].lat, pts[0].lon, pts[pts.length - 1].lat, pts[pts.length - 1].lon) < 2.0
  ) {
    pts.pop();
  }

  // Signed shoelace area in local (x=East, z=South) plane:
  // On screen viewed from above (+Y up), clockwise travel has POSITIVE signed area in (x, z)
  let area2 = 0;
  for (let i = 0; i < pts.length; i++) {
    const a = toLocalXZ(pts[i].lat, pts[i].lon);
    const b = toLocalXZ(pts[(i + 1) % pts.length].lat, pts[(i + 1) % pts.length].lon);
    area2 += a.x * b.z - b.x * a.z;
  }
  if (area2 < 0) pts.reverse();

  // Rotate array so index 0 is closest to the Biķernieki Start/Finish line
  let sfIdx = 0;
  let bestD = Infinity;
  for (let i = 0; i < pts.length; i++) {
    const d = haversineM(pts[i].lat, pts[i].lon, START_FINISH_REF.lat, START_FINISH_REF.lon);
    if (d < bestD) {
      bestD = d;
      sfIdx = i;
    }
  }
  return [...pts.slice(sfIdx), ...pts.slice(0, sfIdx)];
}

function resampleClosedLoop(pts, targetCount) {
  const n = pts.length;
  const cum = [0];
  let total = 0;
  for (let i = 0; i < n; i++) {
    const a = pts[i];
    const b = pts[(i + 1) % n];
    total += haversineM(a.lat, a.lon, b.lat, b.lon);
    cum.push(total);
  }

  const out = [];
  let seg = 0;
  for (let k = 0; k < targetCount; k++) {
    const targetD = (k / targetCount) * total;
    while (seg < n - 1 && cum[seg + 1] < targetD) seg++;
    const segLen = Math.max(1e-6, cum[seg + 1] - cum[seg]);
    const t = (targetD - cum[seg]) / segLen;
    const a = pts[seg];
    const b = pts[(seg + 1) % n];
    out.push({
      lat: a.lat + (b.lat - a.lat) * t,
      lon: a.lon + (b.lon - a.lon) * t,
    });
  }
  return { points: out, totalLengthM: total };
}

async function fetchElevations(latLonPts) {
  const chunkSize = 80;
  const elevations = [];
  for (let i = 0; i < latLonPts.length; i += chunkSize) {
    const chunk = latLonPts.slice(i, i + chunkSize);
    const lats = chunk.map((p) => p.lat.toFixed(6)).join(',');
    const lons = chunk.map((p) => p.lon.toFixed(6)).join(',');
    const url = `https://api.open-meteo.com/v1/elevation?latitude=${lats}&longitude=${lons}`;
    const res = await fetch(url);
    if (!res.ok) throw new Error(`Open-Meteo HTTP ${res.status}`);
    const data = await res.json();
    if (!Array.isArray(data.elevation) || data.elevation.length !== chunk.length) {
      throw new Error('Unexpected Open-Meteo elevation payload');
    }
    elevations.push(...data.elevation);
  }
  return elevations;
}

function smoothPeriodicGaussian(arr, passes = 5) {
  const n = arr.length;
  let cur = [...arr];
  const kernel = [0.06, 0.24, 0.40, 0.24, 0.06];
  for (let p = 0; p < passes; p++) {
    const next = new Array(n);
    for (let i = 0; i < n; i++) {
      let sum = 0;
      for (let k = -2; k <= 2; k++) {
        sum += cur[(i + k + n) % n] * kernel[k + 2];
      }
      next[i] = sum;
    }
    cur = next;
  }
  return cur;
}

// Exact OSM way chain forming the 3.66 km Biķernieku "Ātruma aplis" / Car Circuit
// (verified directly from the 39 named "Biķernieku trase" ways in bikernieki_raw.geojson):
//   Start/Finish straight (beside Spīdveja Stadions) -> NE Smilšu kalns -> Eizenšteina straight
//   & Sand Hairpin -> South forest loop -> return onto Start/Finish straight.
const BIKERNIEKI_AUTO_CIRCUIT_WAY_IDS = [
  1120158810,
  1120158807,
  1120162440,
  1120163938,
  1120162441,
  1120162442,
  1120162443,
  1120163939,
  25507796,
  1120163596,
  1120162439,
  1120163937,
  1120160991,
  1120100972,
  1120100969,
  1120100971,
  1120160271,
  1120163597,
  1120100973,
  1120162743,
];

function stitchExactWayChain(wayIds, wayById, nodes) {
  const memberWays = wayIds.map((id) => wayById.get(id)).filter(Boolean);
  if (memberWays.length !== wayIds.length) {
    console.warn(`Matched ${memberWays.length}/${wayIds.length} exact Biķernieki ways.`);
  }
  if (memberWays.length === 0) return null;

  const chain = [];
  const usedIds = [];
  // Orient first way cleanly to join the second way
  const w0 = memberWays[0];
  const w1 = memberWays[1];
  const w0StartMatches = w1 && (w0.nodes[0] === w1.nodes[0] || w0.nodes[0] === w1.nodes[w1.nodes.length - 1]);
  const firstNodes = w0StartMatches ? [...w0.nodes].reverse() : w0.nodes;
  chain.push(...firstNodes);
  usedIds.push(w0.id);

  for (let i = 1; i < memberWays.length; i++) {
    const w = memberWays[i];
    const tail = chain[chain.length - 1];
    if (w.nodes[0] === tail) {
      chain.push(...w.nodes.slice(1));
      usedIds.push(w.id);
    } else if (w.nodes[w.nodes.length - 1] === tail) {
      chain.push(...[...w.nodes].reverse().slice(1));
      usedIds.push(w.id);
    } else {
      console.warn(`Gap before way/${w.id}; connecting nearest endpoint.`);
      chain.push(...w.nodes);
      usedIds.push(w.id);
    }
  }

  const coords = chain.map((id) => nodes.get(id)).filter(Boolean);
  return { coords, usedWayIds: usedIds };
}

function ensureStartAtSFAndDirection(rawCoords) {
  // Remove duplicate consecutive points
  const pts = [];
  for (const p of rawCoords) {
    if (
      pts.length === 0 ||
      haversineM(pts[pts.length - 1].lat, pts[pts.length - 1].lon, p.lat, p.lon) > 0.5
    ) {
      pts.push(p);
    }
  }
  if (
    pts.length > 3 &&
    haversineM(pts[0].lat, pts[0].lon, pts[pts.length - 1].lat, pts[pts.length - 1].lon) < 2.0
  ) {
    pts.pop();
  }

  // Rotate array so index 0 is closest to the Biķernieki Start/Finish line (main straight)
  let sfIdx = 0;
  let bestD = Infinity;
  for (let i = 0; i < pts.length; i++) {
    const d = haversineM(pts[i].lat, pts[i].lon, START_FINISH_REF.lat, START_FINISH_REF.lon);
    if (d < bestD) {
      bestD = d;
      sfIdx = i;
    }
  }
  const rotated = [...pts.slice(sfIdx), ...pts.slice(0, sfIdx)];

  // Ensure Start/Finish tangent heads NE (dx > 0, dz < 0) away from Spīdveja Stadions toward Smilšu kalns
  const p0 = toLocalXZ(rotated[0].lat, rotated[0].lon);
  const p3 = toLocalXZ(rotated[Math.min(3, rotated.length - 1)].lat, rotated[Math.min(3, rotated.length - 1)].lon);
  const dx = p3.x - p0.x;
  const dz = p3.z - p0.z;
  if (dx - dz < 0) {
    rotated.reverse();
    rotated.unshift(rotated.pop());
  }
  return rotated;
}

function stripCanopyAndClampGrade(rawElevs, arcStepsM) {
  const n = rawElevs.length;
  // 1. Rolling-minimum bare-earth envelope removes 15-20m SRTM pine treetop spikes
  const win = 5;
  const bare = new Array(n);
  for (let i = 0; i < n; i++) {
    let m = Infinity;
    for (let k = -win; k <= win; k++) {
      const v = rawElevs[(i + k + n) % n];
      if (v < m) m = v;
    }
    bare[i] = m;
  }

  // 2. Heavy periodic Gaussian smoothing for authentic gentle Latvian Baltic undulations
  const smoothed = smoothPeriodicGaussian(bare, 12);

  // 3. Softly compress height into realistic Biķernieki relief (~ -4.5m .. +6.5m relative to S/F)
  const sf0 = smoothed[0];
  let rel = smoothed.map((e) => (e - sf0) * 0.55);

  // 4. Flatten Start/Finish straight (±140m = ±9 points @ ~15.2m spacing) dead-flat to y = 0.0m
  const flatHalf = 9;
  const blendHalf = 18;
  for (let i = 0; i < n; i++) {
    const d = Math.min(i, n - i);
    if (d <= flatHalf) {
      rel[i] = 0;
    } else if (d < blendHalf) {
      const t = (d - flatHalf) / (blendHalf - flatHalf);
      const s = t * t * (3 - 2 * t);
      rel[i] *= s;
    }
  }

  // 5. Enforce strict max longitudinal grade <= 3.6% via iterative bidirectional slope limiter
  const maxGrade = 0.036;
  for (let iter = 0; iter < 6; iter++) {
    for (let i = 1; i < n; i++) {
      const maxDh = arcStepsM[i - 1] * maxGrade;
      if (rel[i] - rel[i - 1] > maxDh) rel[i] = rel[i - 1] + maxDh;
      if (rel[i - 1] - rel[i] > maxDh) rel[i] = rel[i - 1] - maxDh;
    }
    for (let i = n - 2; i >= 0; i--) {
      const maxDh = arcStepsM[i] * maxGrade;
      if (rel[i] - rel[i + 1] > maxDh) rel[i] = rel[i + 1] + maxDh;
      if (rel[i + 1] - rel[i] > maxDh) rel[i] = rel[i + 1] - maxDh;
    }
    // Re-pin S/F straight smoothly to 0
    for (let i = 0; i < n; i++) {
      const d = Math.min(i, n - i);
      if (d <= flatHalf) rel[i] = 0;
    }
  }

  // Final light polish pass & clamp range gently
  const finalY = smoothPeriodicGaussian(rel, 3);
  const shift = finalY[0];
  return finalY.map((e, i) => {
    const d = Math.min(i, n - i);
    const val = Math.max(-5.5, Math.min(7.5, e - shift));
    if (d <= 7) return 0;
    return val;
  });
}

async function main() {
  await fs.mkdir(OUT_DIR, { recursive: true });

  // Reuse locally cached raw GeoJSON when already fetched
  let geojson;
  try {
    const cached = await fs.readFile(RAW_GEOJSON_PATH, 'utf8');
    geojson = JSON.parse(cached);
    console.log(`Loaded cached OSM GeoJSON (${geojson.features.length} features) <- ${RAW_GEOJSON_PATH}`);
  } catch {
    const overpass = await fetchOverpass();
    const parsed = toGeoJSON(overpass.elements);
    geojson = parsed.geojson;
    await fs.writeFile(RAW_GEOJSON_PATH, JSON.stringify(geojson, null, 2), 'utf8');
    console.log(`Saved ${geojson.features.length} raw OSM features -> ${RAW_GEOJSON_PATH}`);
  }

  // Reconstruct node/way lookup directly from GeoJSON features
  const nodes = new Map();
  const wayById = new Map();
  let syntheticNodeId = 1;
  const coordKeyToId = new Map();
  const getNodeId = (lon, lat) => {
    const k = `${lon.toFixed(7)},${lat.toFixed(7)}`;
    let id = coordKeyToId.get(k);
    if (!id) {
      id = syntheticNodeId++;
      coordKeyToId.set(k, id);
      nodes.set(id, { id, lat, lon });
    }
    return id;
  };
  for (const f of geojson.features || []) {
    if (f.geometry?.type !== 'LineString') continue;
    const wid = Number(f.properties?.id);
    if (!Number.isFinite(wid)) continue;
    const nids = f.geometry.coordinates.map(([lon, lat]) => getNodeId(lon, lat));
    wayById.set(wid, { id: wid, tags: f.properties || {}, nodes: nids });
  }

  const stitched = stitchExactWayChain(BIKERNIEKI_AUTO_CIRCUIT_WAY_IDS, wayById, nodes);
  if (!stitched || stitched.coords.length < 20) {
    throw new Error('Could not stitch the exact Biķernieki Auto trase loop from raw GeoJSON');
  }
  const stitchedSource = `bikernieki-auto-trase (${stitched.usedWayIds.length} OSM ways)`;

  const ordered = ensureStartAtSFAndDirection(stitched.coords);
  const { points: resampledRaw, totalLengthM } = resampleClosedLoop(ordered, 240);

  // Find the dead-straight segment on the main straight closest to Spīdveja Stadions
  const n = resampledRaw.length;
  const preXZ = resampledRaw.map((p) => toLocalXZ(p.lat, p.lon));
  const spPre = toLocalXZ(SPEEDWAY_REF.lat, SPEEDWAY_REF.lon);

  let bestSF = 0;
  let bestScore = Infinity;
  for (let i = 0; i < n; i++) {
    const dSp = Math.hypot(preXZ[i].x - spPre.x, preXZ[i].z - spPre.z);
    if (dSp > 140) continue;
    let maxTurn = 0;
    for (let k = -4; k <= 4; k++) {
      const a = preXZ[(i + k - 1 + n) % n];
      const b = preXZ[(i + k + n) % n];
      const c = preXZ[(i + k + 1 + n) % n];
      const dx1 = b.x - a.x, dz1 = b.z - a.z;
      const dx2 = c.x - b.x, dz2 = c.z - b.z;
      const ang = Math.abs(Math.atan2(dz1 * dx2 - dx1 * dz2, dx1 * dx2 + dz1 * dz2));
      if (ang > maxTurn) maxTurn = ang;
    }
    const score = dSp + maxTurn * 2400;
    if (score < bestScore) {
      bestScore = score;
      bestSF = i;
    }
  }

  // Rotate resampled loop so index 0 is on the dead-straight Start/Finish beside Spīdveja Stadions
  const resampled = [...resampledRaw.slice(bestSF), ...resampledRaw.slice(0, bestSF)];
  const rawXZ = resampled.map((p) => toLocalXZ(p.lat, p.lon));

  const closureGapM = haversineM(
    resampled[0].lat,
    resampled[0].lon,
    resampled[n - 1].lat,
    resampled[n - 1].lon,
  );

  console.log(`\nSelected loop: ${stitchedSource}`);
  console.log(`Loop length: ${totalLengthM.toFixed(1)} m | S/F index rotated by ${bestSF} | Step: ${closureGapM.toFixed(1)} m`);

  // Fetch real-world Open-Meteo elevations & strip pine treetop SRTM artifacts
  let rawElevs;
  try {
    console.log('Fetching Open-Meteo elevations...');
    rawElevs = await fetchElevations(resampled);
  } catch (err) {
    console.warn(`Open-Meteo fetch failed (${err.message}); falling back to flat 0m.`);
    rawElevs = resampled.map(() => 0);
  }

  const arcStepsM = new Array(n);
  for (let i = 0; i < n; i++) {
    const a = rawXZ[i];
    const b = rawXZ[(i + 1) % n];
    arcStepsM[i] = Math.hypot(b.x - a.x, b.z - a.z);
  }
  const finalElevs = stripCanopyAndClampGrade(rawElevs, arcStepsM);

  let minY = Infinity, maxY = -Infinity, maxGrade = 0;
  for (let i = 0; i < n; i++) {
    if (finalElevs[i] < minY) minY = finalElevs[i];
    if (finalElevs[i] > maxY) maxY = finalElevs[i];
    const g = Math.abs(finalElevs[(i + 1) % n] - finalElevs[i]) / Math.max(0.1, arcStepsM[i]);
    if (g > maxGrade) maxGrade = g;
  }
  console.log(
    `Elevation (bare-earth smoothed): ${minY.toFixed(2)} m .. ${maxY.toFixed(2)} m | Max grade: ${(maxGrade * 100).toFixed(2)}%`,
  );

  // Translate so Start/Finish sits at EXACTLY (0, 0, 0) and rotate in XZ so tangent(0) points along -Z!
  const sfPre = rawXZ[0];
  const prevSF = rawXZ[n - 2];
  const nextSF = rawXZ[2];
  const tDx = nextSF.x - prevSF.x;
  const tDz = nextSF.z - prevSF.z;
  const tLen = Math.hypot(tDx, tDz) || 1;
  const ux = tDx / tLen;
  const uz = tDz / tLen;
  // Proper 2D rotation (det = +1) mapping (ux, uz) -> (0, -1) and right (-uz, ux) -> (+1, 0):
  //   x' = -dx*uz + dz*ux   (dot with right vector (-uz, ux))
  //   z' = -(dx*ux + dz*uz) (negated dot with forward vector (ux, uz))
  const transformXZ = (pt) => {
    const dx = pt.x - sfPre.x;
    const dz = pt.z - sfPre.z;
    return {
      x: -dx * uz + dz * ux,
      z: -(dx * ux + dz * uz),
    };
  };

  let localPts = rawXZ.map(transformXZ);
  // Check that Spīdveja Stadions lands on the +X (right) side of Start/Finish (Image 2)!
  // If on -X side, flip direction or keep exact right-handed real geography
  const spCheck = transformXZ(toLocalXZ(SPEEDWAY_REF.lat, SPEEDWAY_REF.lon));
  console.log('Spīdveja Stadions in S/F frame (expect +X right):', {
    x: Number(spCheck.x.toFixed(1)),
    z: Number(spCheck.z.toFixed(1)),
  });

  // Compute bounding box in S/F-anchored coordinates
  let bMinX = Infinity, bMaxX = -Infinity, bMinZ = Infinity, bMaxZ = -Infinity;
  for (const p of localPts) {
    if (p.x < bMinX) bMinX = p.x;
    if (p.x > bMaxX) bMaxX = p.x;
    if (p.z < bMinZ) bMinZ = p.z;
    if (p.z > bMaxZ) bMaxZ = p.z;
  }

  // Compute curvature-based subtle road-course banking (degrees)
  const curvatures = new Array(n).fill(0);
  for (let i = 0; i < n; i++) {
    const prev = localPts[(i - 1 + n) % n];
    const curr = localPts[i];
    const next = localPts[(i + 1) % n];
    const dx1 = curr.x - prev.x, dz1 = curr.z - prev.z;
    const dx2 = next.x - curr.x, dz2 = next.z - curr.z;
    const l1 = Math.hypot(dx1, dz1) || 1;
    const l2 = Math.hypot(dx2, dz2) || 1;
    const t1x = dx1 / l1, t1z = dz1 / l1;
    const t2x = dx2 / l2, t2z = dz2 / l2;
    const crossY = t1z * t2x - t1x * t2z;
    const dotXZ = Math.max(-1, Math.min(1, t1x * t2x + t1z * t2z));
    curvatures[i] = Math.atan2(crossY, dotXZ) / ((l1 + l2) * 0.5);
  }
  const smoothCurv = smoothPeriodicGaussian(curvatures, 3);

  const controlPoints = localPts.map((p, i) => {
    const nearSF = i < 10 || i > n - 10;
    const bankDeg = nearSF ? 0 : Math.max(-3.0, Math.min(3.0, -smoothCurv[i] * 165));
    return {
      x: Number(p.x.toFixed(2)),
      y: Number(finalElevs[i].toFixed(2)),
      z: Number(p.z.toFixed(2)),
      bankDeg: Number(bankDeg.toFixed(2)),
    };
  });

  const shiftRef = (ref) => {
    const r = transformXZ(toLocalXZ(ref.lat, ref.lon));
    return { x: Number(r.x.toFixed(2)), z: Number(r.z.toFixed(2)) };
  };

  const outJson = {
    name: 'Biķernieku trase (Auto trase)',
    source: stitchedSource,
    centerLatLon: { lat: CENTER_LAT, lon: CENTER_LON },
    baseElevationM: Number((rawElevs[bestSF] ?? 0).toFixed(2)),
    totalLengthM: Number(totalLengthM.toFixed(1)),
    closureGapM: Number(closureGapM.toFixed(1)),
    elevationRangeM: { min: Number(minY.toFixed(2)), max: Number(maxY.toFixed(2)) },
    bounds: {
      minX: Number(bMinX.toFixed(1)),
      maxX: Number(bMaxX.toFixed(1)),
      minZ: Number(bMinZ.toFixed(1)),
      maxZ: Number(bMaxZ.toFixed(1)),
    },
    landmarks: {
      startFinish: controlPoints[0],
      speedwayCenter: shiftRef(SPEEDWAY_REF),
      eizensteinaHairpin: shiftRef(EIZENSTEINA_HAIRPIN_REF),
      smilsuKalns: shiftRef(SMILSU_KALNS_REF),
    },
    controlPoints,
  };

  await fs.writeFile(PROCESSED_JSON_PATH, JSON.stringify(outJson, null, 2), 'utf8');
  console.log(`\nWrote processed circuit -> ${PROCESSED_JSON_PATH}`);
  console.log('Bounds:', outJson.bounds);
  console.log('Landmarks:', outJson.landmarks);
}

main().catch((err) => {
  console.error('FETCH FAILED:', err);
  process.exit(1);
});
