import http from 'node:http';
import https from 'node:https';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = __dirname;
const PORT = Number(process.env.PORT || 3000);
const HOST = process.env.HOST || '0.0.0.0';
const BACKEND_URL = process.env.BACKEND_URL || 'http://127.0.0.1:8000';

const MIME_TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.webp': 'image/webp',
  '.gif': 'image/gif',
  '.ico': 'image/x-icon',
  '.otf': 'font/otf',
  '.ttf': 'font/ttf',
  '.woff': 'font/woff',
  '.woff2': 'font/woff2',
  '.mp3': 'audio/mpeg',
  '.wav': 'audio/wav',
  '.ogg': 'audio/ogg',
  '.mp4': 'video/mp4',
  '.webm': 'video/webm',
  '.glb': 'model/gltf-binary',
  '.gltf': 'model/gltf+json',
  '.ktx2': 'image/ktx2',
  '.wasm': 'application/wasm',
};

function getMimeType(filePath) {
  const ext = path.extname(filePath).toLowerCase();
  return MIME_TYPES[ext] || 'application/octet-stream';
}

const CORS_HEADERS = {
  'access-control-allow-origin': '*',
  'access-control-allow-methods': 'GET, POST, HEAD, OPTIONS',
  'access-control-allow-headers': 'Range, Content-Type, Accept, X-API-Key, X-OathWard-Key, Authorization',
  'access-control-expose-headers': 'Content-Length, Content-Range, Accept-Ranges, Content-Disposition',
};

const STATIC_SECURITY_HEADERS = {
  'X-Content-Type-Options': 'nosniff',
  'Referrer-Policy': 'no-referrer',
  'X-Frame-Options': 'SAMEORIGIN',
};

const HTML_CSP =
  "default-src 'self'; script-src 'self' 'unsafe-inline' 'wasm-unsafe-eval'; " +
  "style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; " +
  "media-src 'self' data: blob:; font-src 'self' data:; connect-src 'self'; " +
  "worker-src 'self' blob:; frame-ancestors 'self'; object-src 'none'; base-uri 'self'";

function proxyApiRequest(req, res, targetBase, safePathAndSearch) {
  const target = new URL(safePathAndSearch, targetBase);
  const baseOrigin = new URL(targetBase).origin;
  if (target.origin !== baseOrigin) {
    res.writeHead(400, { 'Content-Type': 'text/plain; charset=utf-8' });
    res.end('Bad Request');
    return;
  }
  const client = target.protocol === 'https:' ? https : http;
  const headers = { ...req.headers, host: target.host };

  const proxyReq = client.request(
    target,
    {
      method: req.method,
      headers,
      timeout: 180000,
    },
    (proxyRes) => {
      const respHeaders = { ...proxyRes.headers, ...CORS_HEADERS };
      res.writeHead(proxyRes.statusCode || 502, respHeaders);
      proxyRes.pipe(res);
    },
  );

  proxyReq.on('timeout', () => {
    proxyReq.destroy(new Error('Backend request timeout'));
  });

  proxyReq.on('error', (err) => {
    if (!res.headersSent) {
      const body = JSON.stringify({
        ok: false,
        offline: true,
        error: `Oath Ward API unavailable (${err.message}). Start api_server.py on ${targetBase}.`,
      });
      res.writeHead(502, {
        ...CORS_HEADERS,
        'Content-Type': 'application/json; charset=utf-8',
        'Content-Length': Buffer.byteLength(body),
        'Cache-Control': 'no-store',
      });
      res.end(body);
    } else if (!res.writableEnded) {
      res.destroy();
    }
  });

  req.on('error', () => {
    proxyReq.destroy();
  });
  res.on('close', () => {
    if (!res.writableEnded) {
      proxyReq.destroy();
    }
  });

  req.pipe(proxyReq);
}

const REPO_ROOT = path.resolve(ROOT, '..');
const OFFLINE_VERIFIER_PATH = path.join(REPO_ROOT, 'oathward_offline_verifier.html');
const BENCHMARK_CHARTS_DIR = path.join(REPO_ROOT, 'benchmarks', 'indicmedpriv_3l', 'charts');
const CHART_NAME_RE = /^[a-z0-9_]+\.svg$/;

function serveStaticFile(req, res, resolvedPath, { extraHeaders = {}, cacheControl = 'no-cache' } = {}) {
  fs.stat(resolvedPath, (err, stats) => {
    if (err || !stats.isFile()) {
      console.warn(`[404] ${req.method} ${req.url || resolvedPath}`);
      res.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' });
      res.end('Not Found');
      return;
    }

    const total = stats.size;
    const contentType = getMimeType(resolvedPath);

    const range = req.headers.range;
    if (range) {
      const match = /^bytes=(\d*)-(\d*)$/.exec(range);
      if (!match || (match[1] === '' && match[2] === '')) {
        res.writeHead(416, { 'Content-Range': `bytes */${total}` });
        res.end();
        return;
      }

      let start = match[1] ? parseInt(match[1], 10) : 0;
      let end = match[2] ? parseInt(match[2], 10) : total - 1;
      if (match[1] === '' && match[2] !== '') {
        const suffixLen = parseInt(match[2], 10);
        start = Math.max(0, total - suffixLen);
        end = total - 1;
      }

      if (isNaN(start) || isNaN(end) || start > end || start >= total) {
        res.writeHead(416, { 'Content-Range': `bytes */${total}` });
        res.end();
        return;
      }

      end = Math.min(end, total - 1);
      const chunkSize = end - start + 1;

      res.writeHead(206, {
        'Content-Range': `bytes ${start}-${end}/${total}`,
        'Accept-Ranges': 'bytes',
        'Content-Length': chunkSize,
        'Content-Type': contentType,
        'Cache-Control': cacheControl,
        ...STATIC_SECURITY_HEADERS,
        ...extraHeaders,
      });

      if (req.method === 'HEAD') {
        res.end();
        return;
      }

      const stream = fs.createReadStream(resolvedPath, { start, end });
      stream.on('error', () => res.destroy());
      req.on('close', () => stream.destroy());
      stream.pipe(res);
      return;
    }

    res.writeHead(200, {
      'Accept-Ranges': 'bytes',
      'Content-Length': total,
      'Content-Type': contentType,
      'Cache-Control': cacheControl,
      ...STATIC_SECURITY_HEADERS,
      ...extraHeaders,
    });

    if (req.method === 'HEAD') {
      res.end();
      return;
    }

    const stream = fs.createReadStream(resolvedPath);
    stream.on('error', () => res.destroy());
    req.on('close', () => stream.destroy());
    stream.pipe(res);
  });
}

const server = http.createServer((req, res) => {
  let urlPath = '/';
  let safePathAndSearch = '/';
  try {
    const parsed = new URL(req.url || '/', 'http://localhost');
    urlPath = decodeURIComponent(parsed.pathname);
    safePathAndSearch = `${parsed.pathname}${parsed.search}`;
  } catch {
    res.writeHead(400, { 'Content-Type': 'text/plain; charset=utf-8' });
    res.end('Bad Request');
    return;
  }

  if (urlPath.includes('\0') || safePathAndSearch.includes('\0')) {
    res.writeHead(400, { 'Content-Type': 'text/plain; charset=utf-8' });
    res.end('Bad Request');
    return;
  }

  if (urlPath.startsWith('/api/')) {
    if (!safePathAndSearch.startsWith('/api/')) {
      res.writeHead(400, { 'Content-Type': 'text/plain; charset=utf-8' });
      res.end('Bad Request');
      return;
    }
    if (req.method === 'OPTIONS') {
      res.writeHead(204, CORS_HEADERS);
      res.end();
      return;
    }
    proxyApiRequest(req, res, BACKEND_URL, safePathAndSearch);
    return;
  }

  if (req.method !== 'GET' && req.method !== 'HEAD') {
    res.writeHead(405, { 'Content-Type': 'text/plain; charset=utf-8' });
    res.end('Method Not Allowed');
    return;
  }

  if (urlPath === '/offline-verifier') {
    serveStaticFile(req, res, OFFLINE_VERIFIER_PATH, {
      extraHeaders: { 'Content-Security-Policy': "connect-src 'none'" },
      cacheControl: 'no-store',
    });
    return;
  }

  if (urlPath.startsWith('/benchmark-charts/')) {
    const chartName = urlPath.slice('/benchmark-charts/'.length);
    if (!CHART_NAME_RE.test(chartName)) {
      res.writeHead(400, { 'Content-Type': 'text/plain; charset=utf-8' });
      res.end('Invalid chart name');
      return;
    }
    const resolvedChart = path.resolve(BENCHMARK_CHARTS_DIR, chartName);
    if (!resolvedChart.startsWith(BENCHMARK_CHARTS_DIR + path.sep)) {
      res.writeHead(403, { 'Content-Type': 'text/plain; charset=utf-8' });
      res.end('Forbidden');
      return;
    }
    serveStaticFile(req, res, resolvedChart, { cacheControl: 'no-cache' });
    return;
  }

  if (urlPath === '/console') {
    urlPath = '/console.html';
  } else if (urlPath === '/' || urlPath === '') {
    urlPath = '/index.html';
  }

  const resolvedPath = path.resolve(ROOT, '.' + urlPath);
  if (!resolvedPath.startsWith(ROOT + path.sep) && resolvedPath !== path.join(ROOT, 'index.html')) {
    res.writeHead(403, { 'Content-Type': 'text/plain; charset=utf-8' });
    res.end('Forbidden');
    return;
  }

  const lowerUrlPath = urlPath.toLowerCase();
  const isMainHtml = lowerUrlPath === '/index.html' || lowerUrlPath === '/console.html';
  serveStaticFile(req, res, resolvedPath, {
    extraHeaders: isMainHtml ? { 'Content-Security-Policy': HTML_CSP } : {},
  });
});

server.listen(PORT, HOST, () => {
  console.log(`Oath Ward server listening on http://${HOST}:${PORT} (API proxy -> ${BACKEND_URL})`);
});
