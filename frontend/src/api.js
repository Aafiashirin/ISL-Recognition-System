const API_BASE = '/api';

async function fetchJson(url, options = {}) {
  const res = await fetch(url, options);
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const data = await res.json();
      detail = data.detail || detail;
    } catch {
      // ignore json parse error
    }
    throw new Error(detail);
  }
  return res.json();
}

export const api = {
  health: () => fetchJson(`${API_BASE}/health`),
  diagnostics: () => fetchJson(`${API_BASE}/diagnostics`),
  modelInfo: () => fetchJson(`${API_BASE}/model/info`),
  languages: () => fetchJson(`${API_BASE}/languages`),
  library: () => fetchJson(`${API_BASE}/library`),
  reset: () => fetchJson(`${API_BASE}/reset`, { method: 'POST' }),
  predict: (payload) =>
    fetchJson(`${API_BASE}/predict`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
};
