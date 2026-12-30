/**
 * Oath Ward — Zero-dependency typed ES module client for all 42 `/api/v2/*` routes.
 * Matches `docs/OATHWARD_API_V2_OPENAPI.json` 100%.
 *
 * Note on auth headers:
 * The frozen backend (`src/api_v2.py:check_api_key`) checks `X-API-Key` and
 * `Authorization: Bearer <key>`. We send both `X-API-Key` and `X-OathWard-Key`
 * when a session API key is configured so both contracts work seamlessly.
 */

const API_KEY_STORAGE_KEY = 'oathward:apiKey';
const RENDER_API_BASE =
  typeof window !== 'undefined' && window.location && /vercel\.app$/i.test(window.location.hostname)
    ? 'https://oath-ward-api.onrender.com'
    : '';

export function getStoredApiKey() {
  try {
    if (typeof sessionStorage === 'undefined') return '';
    return sessionStorage.getItem(API_KEY_STORAGE_KEY) || '';
  } catch {
    return '';
  }
}

export function setStoredApiKey(key) {
  try {
    if (typeof sessionStorage === 'undefined') return;
    const trimmed = key == null ? '' : String(key).trim();
    if (trimmed) {
      sessionStorage.setItem(API_KEY_STORAGE_KEY, trimmed);
    } else {
      sessionStorage.removeItem(API_KEY_STORAGE_KEY);
    }
  } catch {
    // Ignore storage quota or sandbox restrictions
  }
}

function buildUrl(path, query) {
  const basePath = RENDER_API_BASE && typeof path === 'string' && path.startsWith('/api/')
    ? `${RENDER_API_BASE}${path}`
    : path;
  if (!query || typeof query !== 'object') return basePath;
  const params = new URLSearchParams();
  for (const [k, v] of Object.entries(query)) {
    if (v === undefined || v === null || v === '') continue;
    params.append(k, String(v));
  }
  const qs = params.toString();
  if (!qs) return basePath;
  return `${basePath}${basePath.includes('?') ? '&' : '?'}${qs}`;
}

function nowMs() {
  if (typeof performance !== 'undefined' && typeof performance.now === 'function') {
    return performance.now();
  }
  return Date.now();
}

/**
 * Perform a JSON request against the Oath Ward `/api/v2/*` backend.
 * Never throws on HTTP error codes (including intentional defense responses 403, 422, 429).
 *
 * @returns {Promise<{ok: boolean, status: number, elapsedMs: number, data: any, error: string|null, offline: boolean}>}
 */
export async function apiV2Fetch(
  method,
  path,
  body = null,
  { timeoutMs = 120000, apiKey = null, query = null } = {},
) {
  const upperMethod = String(method || 'GET').toUpperCase();
  const url = buildUrl(path, query);
  const resolvedKey = apiKey !== null && apiKey !== undefined ? String(apiKey).trim() : getStoredApiKey();
  const headers = {
    Accept: 'application/json',
  };
  if (resolvedKey) {
    headers['X-API-Key'] = resolvedKey;
    if (!RENDER_API_BASE) {
      headers['X-OathWard-Key'] = resolvedKey;
    }
  }

  const hasBody = body !== null && body !== undefined && upperMethod !== 'GET' && upperMethod !== 'HEAD';
  if (hasBody) {
    headers['Content-Type'] = 'application/json';
  }

  const t0 = nowMs();

  for (let attempt = 0; attempt < 2; attempt++) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    try {
      const resp = await fetch(url, {
        method: upperMethod,
        headers,
        body: hasBody ? JSON.stringify(body) : undefined,
        signal: controller.signal,
      });
      const elapsedMs = Math.round((nowMs() - t0) * 100) / 100;
      const rawText = await resp.text();
      let data = null;
      if (rawText) {
        try {
          data = JSON.parse(rawText);
        } catch {
          data = { raw: rawText };
        }
      }

      if (attempt === 0 && (resp.status === 502 || resp.status === 503)) {
        clearTimeout(timer);
        await new Promise((r) => setTimeout(r, 2000));
        continue;
      }

      const offline = resp.status === 502 && Boolean(data && data.offline);
      const bodyOk = data && typeof data === 'object' && 'ok' in data ? data.ok !== false : true;
      const ok = resp.ok && bodyOk && !offline;
      let error = null;
      if (!ok) {
        error =
          (data && typeof data === 'object' && (data.error || data.detail || data.message)) ||
          `HTTP ${resp.status}`;
        error = String(error);
      }

      return {
        ok,
        status: resp.status,
        elapsedMs,
        data,
        error,
        offline,
      };
    } catch (err) {
      const isAbort = Boolean(err && err.name === 'AbortError');
      if (attempt === 0 && !isAbort) {
        clearTimeout(timer);
        await new Promise((r) => setTimeout(r, 2000));
        continue;
      }
      const elapsedMs = Math.round((nowMs() - t0) * 100) / 100;
      return {
        ok: false,
        status: 0,
        elapsedMs,
        data: null,
        error: isAbort
          ? `Request timed out after ${timeoutMs} ms.`
          : `Oath Ward API unavailable (${err?.message || 'network error'}).`,
        offline: !isAbort,
      };
    } finally {
      clearTimeout(timer);
    }
  }
}

export const API_V2_ROUTE_REGISTRY = Object.freeze([
  { method: 'GET', path: '/api/v2/health', name: 'getHealth' },
  { method: 'POST', path: '/api/v2/demo/run-act', name: 'runDemoAct' },
  { method: 'POST', path: '/api/v2/security/airgap-check', name: 'runAirgapCheck' },
  { method: 'POST', path: '/api/v2/security/canary-test', name: 'runCanaryTest' },
  { method: 'POST', path: '/api/v2/sanitize/trilingual', name: 'sanitizeTrilingual' },
  { method: 'POST', path: '/api/v2/indic/contextual-firewall', name: 'runContextualFirewall' },
  { method: 'POST', path: '/api/v2/linkage/trilingual', name: 'runTrilingualLinkage' },
  { method: 'POST', path: '/api/v2/security/prompt-firewall', name: 'runPromptFirewall' },
  { method: 'GET', path: '/api/v2/hitl/pending', name: 'getHitlPending' },
  { method: 'POST', path: '/api/v2/hitl/resolve', name: 'resolveHitl' },
  { method: 'POST', path: '/api/v2/ingest/multimodal', name: 'ingestMultimodal' },
  { method: 'POST', path: '/api/v2/protocols/live', name: 'runLiveProtocol' },
  { method: 'POST', path: '/api/v2/protocols/nhcx-shield', name: 'runNhcxShield' },
  { method: 'POST', path: '/api/v2/protocols/iomt-defense', name: 'runIomtDefense' },
  { method: 'POST', path: '/api/v2/ai-pipeline/evaluate', name: 'evaluateAiPipeline' },
  { method: 'POST', path: '/api/v2/clinical/safety-gate', name: 'runClinicalSafetyGate' },
  { method: 'POST', path: '/api/v2/copilot/proxy', name: 'runCopilotProxy' },
  { method: 'POST', path: '/api/v2/mcp/gateway', name: 'runMcpGateway' },
  { method: 'POST', path: '/api/v2/clinical/federated-ml', name: 'runFederatedMl' },
  { method: 'POST', path: '/api/v2/trials/match', name: 'matchClinicalTrials' },
  { method: 'POST', path: '/api/v2/surveillance/federated-run', name: 'runFederatedSurveillance' },
  { method: 'POST', path: '/api/v2/surveillance/disease-x', name: 'runDiseaseXRadar' },
  { method: 'POST', path: '/api/v2/surveillance/amr-pvpi', name: 'runAmrPvpiRadar' },
  { method: 'POST', path: '/api/v2/redteam/run', name: 'runRedteamSuite' },
  { method: 'POST', path: '/api/v2/privacy/audit', name: 'runPrivacyAudit' },
  { method: 'POST', path: '/api/v2/privacy/sandbox', name: 'runPrivacySandbox' },
  { method: 'POST', path: '/api/v2/governance/pq-attest', name: 'getPqAttest' },
  { method: 'GET', path: '/api/v2/governance/worm-ledger', name: 'getWormLedger' },
  { method: 'POST', path: '/api/v2/governance/zk-prove', name: 'zkProve' },
  { method: 'POST', path: '/api/v2/governance/zk-verify', name: 'zkVerify' },
  { method: 'GET', path: '/api/v2/governance/export-judge-bundle', name: 'exportJudgeBundleGet' },
  { method: 'POST', path: '/api/v2/governance/export-judge-bundle', name: 'exportJudgeBundlePost' },
  { method: 'POST', path: '/api/v2/governance/verify-bundle', name: 'verifyBundle' },
  { method: 'POST', path: '/api/v2/governance/break-glass', name: 'runBreakGlass' },
  { method: 'POST', path: '/api/v2/governance/watermark', name: 'runWatermark' },
  { method: 'POST', path: '/api/v2/governance/dpdp', name: 'runDpdpAudit' },
  { method: 'POST', path: '/api/v2/governance/consent-validate', name: 'validateConsent' },
  { method: 'POST', path: '/api/v2/governance/erasure-miau', name: 'runErasureMiau' },
  { method: 'POST', path: '/api/v2/governance/cascade-erasure', name: 'runCascadeErasure' },
  { method: 'POST', path: '/api/v2/governance/privacy-passport', name: 'generatePrivacyPassport' },
  { method: 'GET', path: '/api/v2/benchmark/leaderboard', name: 'getBenchmarkLeaderboard' },
  { method: 'POST', path: '/api/v2/judge-bounty/attack', name: 'runJudgeBountyAttack' },
]);

export const oathWardV2Api = {
  getHealth(opts = {}) {
    return apiV2Fetch('GET', '/api/v2/health', null, { timeoutMs: 10000, ...opts });
  },
  runDemoAct(payload, opts = {}) {
    return apiV2Fetch('POST', '/api/v2/demo/run-act', payload, { timeoutMs: 180000, ...opts });
  },
  runAirgapCheck(payload = {}, opts = {}) {
    return apiV2Fetch('POST', '/api/v2/security/airgap-check', payload, opts);
  },
  runCanaryTest(payload = {}, opts = {}) {
    return apiV2Fetch('POST', '/api/v2/security/canary-test', payload, opts);
  },
  sanitizeTrilingual(payload, opts = {}) {
    return apiV2Fetch('POST', '/api/v2/sanitize/trilingual', payload, opts);
  },
  runContextualFirewall(payload, opts = {}) {
    return apiV2Fetch('POST', '/api/v2/indic/contextual-firewall', payload, opts);
  },
  runTrilingualLinkage(payload, opts = {}) {
    return apiV2Fetch('POST', '/api/v2/linkage/trilingual', payload, opts);
  },
  runPromptFirewall(payload, opts = {}) {
    return apiV2Fetch('POST', '/api/v2/security/prompt-firewall', payload, opts);
  },
  getHitlPending(query = {}, opts = {}) {
    return apiV2Fetch('GET', '/api/v2/hitl/pending', null, { query, ...opts });
  },
  resolveHitl(payload, opts = {}) {
    return apiV2Fetch('POST', '/api/v2/hitl/resolve', payload, opts);
  },
  ingestMultimodal(payload, opts = {}) {
    return apiV2Fetch('POST', '/api/v2/ingest/multimodal', payload, { timeoutMs: 180000, ...opts });
  },
  runLiveProtocol(payload, opts = {}) {
    return apiV2Fetch('POST', '/api/v2/protocols/live', payload, opts);
  },
  runNhcxShield(payload, opts = {}) {
    return apiV2Fetch('POST', '/api/v2/protocols/nhcx-shield', payload, opts);
  },
  runIomtDefense(payload, opts = {}) {
    return apiV2Fetch('POST', '/api/v2/protocols/iomt-defense', payload, opts);
  },
  evaluateAiPipeline(payload, opts = {}) {
    return apiV2Fetch('POST', '/api/v2/ai-pipeline/evaluate', payload, opts);
  },
  runClinicalSafetyGate(payload, opts = {}) {
    return apiV2Fetch('POST', '/api/v2/clinical/safety-gate', payload, opts);
  },
  runCopilotProxy(payload, opts = {}) {
    return apiV2Fetch('POST', '/api/v2/copilot/proxy', payload, opts);
  },
  runMcpGateway(payload, opts = {}) {
    return apiV2Fetch('POST', '/api/v2/mcp/gateway', payload, opts);
  },
  runFederatedMl(payload, opts = {}) {
    return apiV2Fetch('POST', '/api/v2/clinical/federated-ml', payload, opts);
  },
  matchClinicalTrials(payload, opts = {}) {
    return apiV2Fetch('POST', '/api/v2/trials/match', payload, opts);
  },
  runFederatedSurveillance(payload, opts = {}) {
    return apiV2Fetch('POST', '/api/v2/surveillance/federated-run', payload, opts);
  },
  runDiseaseXRadar(payload, opts = {}) {
    return apiV2Fetch('POST', '/api/v2/surveillance/disease-x', payload, opts);
  },
  runAmrPvpiRadar(payload, opts = {}) {
    return apiV2Fetch('POST', '/api/v2/surveillance/amr-pvpi', payload, opts);
  },
  runRedteamSuite(payload = {}, opts = {}) {
    return apiV2Fetch('POST', '/api/v2/redteam/run', payload, { timeoutMs: 180000, ...opts });
  },
  runPrivacyAudit(payload, opts = {}) {
    return apiV2Fetch('POST', '/api/v2/privacy/audit', payload, opts);
  },
  runPrivacySandbox(payload, opts = {}) {
    return apiV2Fetch('POST', '/api/v2/privacy/sandbox', payload, opts);
  },
  getPqAttest(payload = {}, opts = {}) {
    return apiV2Fetch('POST', '/api/v2/governance/pq-attest', payload, opts);
  },
  getWormLedger(opts = {}) {
    return apiV2Fetch('GET', '/api/v2/governance/worm-ledger', null, opts);
  },
  zkProve(payload, opts = {}) {
    return apiV2Fetch('POST', '/api/v2/governance/zk-prove', payload, opts);
  },
  zkVerify(payload, opts = {}) {
    return apiV2Fetch('POST', '/api/v2/governance/zk-verify', payload, opts);
  },
  exportJudgeBundleGet(query = {}, opts = {}) {
    return apiV2Fetch('GET', '/api/v2/governance/export-judge-bundle', null, { query, ...opts });
  },
  exportJudgeBundlePost(payload = {}, opts = {}) {
    return apiV2Fetch('POST', '/api/v2/governance/export-judge-bundle', payload, opts);
  },
  verifyBundle(payload, opts = {}) {
    return apiV2Fetch('POST', '/api/v2/governance/verify-bundle', payload, opts);
  },
  runBreakGlass(payload, opts = {}) {
    return apiV2Fetch('POST', '/api/v2/governance/break-glass', payload, opts);
  },
  runWatermark(payload, opts = {}) {
    return apiV2Fetch('POST', '/api/v2/governance/watermark', payload, opts);
  },
  runDpdpAudit(payload, opts = {}) {
    return apiV2Fetch('POST', '/api/v2/governance/dpdp', payload, opts);
  },
  validateConsent(payload, opts = {}) {
    return apiV2Fetch('POST', '/api/v2/governance/consent-validate', payload, opts);
  },
  runErasureMiau(payload, opts = {}) {
    return apiV2Fetch('POST', '/api/v2/governance/erasure-miau', payload, opts);
  },
  runCascadeErasure(payload, opts = {}) {
    return apiV2Fetch('POST', '/api/v2/governance/cascade-erasure', payload, opts);
  },
  generatePrivacyPassport(payload, opts = {}) {
    return apiV2Fetch('POST', '/api/v2/governance/privacy-passport', payload, opts);
  },
  getBenchmarkLeaderboard(query = {}, opts = {}) {
    return apiV2Fetch('GET', '/api/v2/benchmark/leaderboard', null, { query, ...opts });
  },
  runJudgeBountyAttack(payload, opts = {}) {
    return apiV2Fetch('POST', '/api/v2/judge-bounty/attack', payload, opts);
  },
};
