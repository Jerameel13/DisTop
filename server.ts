import 'dotenv/config';
import { ChildProcess, spawn, spawnSync } from 'child_process';
import express from 'express';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import { promisify } from 'util';
import { gzip } from 'zlib';

const gzipAsync = promisify(gzip);

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const IS_WINDOWS = process.platform === 'win32';

interface FirebaseConfig {
  projectId: string;
  apiKey: string;
  firestoreDatabaseId: string;
}

let firebaseConfig: FirebaseConfig | null = null;
try {
  const cfgPath = path.resolve(__dirname, 'firebase-applet-config.json');
  if (fs.existsSync(cfgPath)) {
    firebaseConfig = JSON.parse(fs.readFileSync(cfgPath, 'utf-8')) as FirebaseConfig;
  }
} catch (err) {
  console.error('Failed to read firebase-applet-config.json:', err);
}

const BOOTSTRAPPED_ADMIN_EMAIL = '23-04272@g.batstate-u.edu.ph';
const PORT = Number(process.env.PORT) || 3000;
const PYTHON_PORT = Number(process.env.PYTHON_PORT) || 8765;
const PYTHON_HOST = process.env.PYTHON_HOST?.trim() || '127.0.0.1';

type BackendPhase =
  | 'external'
  | 'starting'
  | 'ready'
  | 'missing_python'
  | 'missing_dependencies'
  | 'crashed'
  | 'stopped';

interface BackendDiagnostics {
  phase: BackendPhase;
  pythonBin: string | null;
  missingDependencies: string[];
  lastError: string | null;
  stderrTail: string[];
  reusedExisting: boolean;
}

const backendDiag: BackendDiagnostics = {
  phase: 'starting',
  pythonBin: null,
  missingDependencies: [],
  lastError: null,
  stderrTail: [],
  reusedExisting: false,
};

interface PythonCandidate {
  command: string;
  prefixArgs: string[];
  executablePath: string;
  missingDeps: string[];
}

const PY_PROBE_SCRIPT =
  'import sys, importlib.util; ' +
  'reqs=["fastapi","uvicorn","pandas","pydantic","torch","transformers"]; ' +
  'missing=[r for r in reqs if importlib.util.find_spec(r) is None]; ' +
  'print("EXE=" + sys.executable); ' +
  'print("MISSING=" + ",".join(missing))';

function probePythonCandidate(command: string, prefixArgs: string[] = []): PythonCandidate | null {
  try {
    const res = spawnSync(command, [...prefixArgs, '-c', PY_PROBE_SCRIPT], {
      encoding: 'utf8',
      timeout: 5000,
      windowsHide: true,
    });
    if (res.error || res.status !== 0 || !res.stdout) {
      return null;
    }
    const exeLine = res.stdout
      .split(/\r?\n/)
      .find((line) => line.startsWith('EXE='));
    if (!exeLine) {
      return null;
    }
    const missingLine = res.stdout
      .split(/\r?\n/)
      .find((line) => line.startsWith('MISSING='));
    const missingDeps = missingLine
      ? missingLine
          .slice('MISSING='.length)
          .split(',')
          .map((s) => s.trim())
          .filter(Boolean)
      : [];

    return {
      command,
      prefixArgs,
      executablePath: exeLine.slice('EXE='.length).trim() || command,
      missingDeps,
    };
  } catch {
    return null;
  }
}

function resolvePythonRuntime(): PythonCandidate | null {
  const candidates: Array<{ command: string; prefixArgs: string[]; requireExists?: boolean }> = [];
  const configured = process.env.PYTHON_BIN?.trim();
  if (configured) {
    candidates.push({ command: configured, prefixArgs: [] });
  }

  const venvPaths = IS_WINDOWS
    ? [
        path.join(__dirname, '.venv', 'Scripts', 'python.exe'),
        path.join(__dirname, 'venv', 'Scripts', 'python.exe'),
        path.join(__dirname, '.venv', 'Scripts', 'python'),
        path.join(__dirname, '.venv', 'bin', 'python3'),
        path.join(__dirname, '.venv', 'bin', 'python'),
      ]
    : [
        path.join(__dirname, '.venv', 'bin', 'python3'),
        path.join(__dirname, '.venv', 'bin', 'python'),
        path.join(__dirname, 'venv', 'bin', 'python3'),
        path.join(__dirname, 'venv', 'bin', 'python'),
        path.join(__dirname, '.venv', 'Scripts', 'python.exe'),
      ];

  for (const vp of venvPaths) {
    candidates.push({ command: vp, prefixArgs: [], requireExists: true });
  }

  if (IS_WINDOWS) {
    candidates.push({ command: 'python', prefixArgs: [] });
    candidates.push({ command: 'py', prefixArgs: ['-3'] });
    candidates.push({ command: 'python3', prefixArgs: [] });
  } else {
    candidates.push({ command: 'python3', prefixArgs: [] });
    candidates.push({ command: 'python', prefixArgs: [] });
  }

  let bestPartial: PythonCandidate | null = null;
  for (const cand of candidates) {
    if (cand.requireExists && !fs.existsSync(cand.command)) {
      continue;
    }
    const probed = probePythonCandidate(cand.command, cand.prefixArgs);
    if (!probed) {
      continue;
    }
    if (probed.missingDeps.length === 0) {
      return probed;
    }
    if (!bestPartial) {
      bestPartial = probed;
    }
  }

  return bestPartial;
}

function resolveBackendUrl(): string {
  const configured = process.env.PYTHON_BACKEND_URL?.trim();
  if (configured) {
    try {
      const parsed = new URL(configured);
      if (parsed.protocol === 'http:' || parsed.protocol === 'https:') {
        return parsed.origin;
      }
    } catch {
      console.warn('Invalid PYTHON_BACKEND_URL; falling back to local Python FastAPI backend.');
    }
  }
  return `http://${PYTHON_HOST}:${PYTHON_PORT}`;
}

const BACKEND_BASE_URL = resolveBackendUrl();
const USE_LOCAL_PYTHON = !process.env.PYTHON_BACKEND_URL?.trim();

let pythonProc: ChildProcess | null = null;
let healthTimer: ReturnType<typeof setTimeout> | null = null;
let shuttingDown = false;

async function fetchUpstreamHealth(timeoutMs = 2000): Promise<Record<string, unknown> | null> {
  try {
    const res = await fetch(`${BACKEND_BASE_URL}/api/health`, {
      signal: AbortSignal.timeout(timeoutMs),
    });
    if (!res.ok) {
      return null;
    }
    const data = (await res.json()) as Record<string, unknown>;
    if (data && typeof data.status === 'string') {
      return data;
    }
    return null;
  } catch {
    return null;
  }
}

function scheduleHealthPoll(delayMs = 500, attempts = 0): void {
  if (shuttingDown || !USE_LOCAL_PYTHON) return;
  if (healthTimer) clearTimeout(healthTimer);
  healthTimer = setTimeout(async () => {
    const health = await fetchUpstreamHealth(1800);
    if (health) {
      if (health.status === 'ok') {
        backendDiag.phase = 'ready';
        backendDiag.lastError = null;
        return;
      }
      if (health.status === 'error') {
        backendDiag.phase = 'crashed';
        backendDiag.lastError =
          typeof health.detail === 'string' && health.detail
            ? health.detail
            : 'Backend initialization failed';
        return;
      }
      backendDiag.phase = 'starting';
    }
    if (
      (pythonProc !== null || backendDiag.reusedExisting) &&
      attempts < 120 &&
      !shuttingDown
    ) {
      scheduleHealthPoll(attempts < 15 ? 500 : 1200, attempts + 1);
    }
  }, delayMs);
}

function buildUnavailablePayload(fallbackCause?: string) {
  const setupHint = IS_WINDOWS
    ? 'Run: python -m venv .venv && .venv\\Scripts\\pip install -r backend\\requirements.txt'
    : 'Run: python3 -m venv .venv && .venv/bin/pip install -r backend/requirements.txt';

  if (backendDiag.phase === 'missing_python') {
    return {
      status: 'missing_python',
      ready: false,
      model_loaded: false,
      retryable: false,
      python_bin: null,
      missing_dependencies: [],
      detail: `Python executable not found on this machine. ${setupHint}`,
      cause: backendDiag.lastError || fallbackCause || 'Python executable unavailable',
    };
  }

  if (backendDiag.phase === 'missing_dependencies') {
    const missing = backendDiag.missingDependencies.join(', ');
    return {
      status: 'missing_dependencies',
      ready: false,
      model_loaded: false,
      retryable: false,
      python_bin: backendDiag.pythonBin,
      missing_dependencies: backendDiag.missingDependencies,
      detail: `Python environment (${backendDiag.pythonBin}) is missing required packages: ${missing}. ${setupHint}`,
      cause: backendDiag.lastError || `Missing packages: ${missing}`,
    };
  }

  if (backendDiag.phase === 'crashed') {
    return {
      status: 'crashed',
      ready: false,
      model_loaded: false,
      retryable: false,
      python_bin: backendDiag.pythonBin,
      missing_dependencies: backendDiag.missingDependencies,
      detail: `Python ABSA backend exited unexpectedly${
        backendDiag.lastError ? `: ${backendDiag.lastError}` : '.'
      }`,
      cause: backendDiag.lastError || fallbackCause || 'Process exited unexpectedly',
    };
  }

  return {
    status: USE_LOCAL_PYTHON ? 'starting' : 'external_unreachable',
    ready: false,
    model_loaded: false,
    retryable: true,
    python_bin: backendDiag.pythonBin,
    missing_dependencies: backendDiag.missingDependencies,
    detail: 'ABSA backend is starting up or temporarily unreachable. Please retry in a moment.',
    cause: fallbackCause || backendDiag.lastError || 'Connecting to FastAPI backend',
  };
}

async function startPythonBackend(): Promise<void> {
  if (!USE_LOCAL_PYTHON) {
    backendDiag.phase = 'external';
    console.log(`Using external Python ABSA backend: ${BACKEND_BASE_URL}`);
    return;
  }

  const existing = await fetchUpstreamHealth(1200);
  if (existing) {
    backendDiag.reusedExisting = true;
    if (existing.status === 'ok') {
      backendDiag.phase = 'ready';
      backendDiag.lastError = null;
    } else if (existing.status === 'error') {
      backendDiag.phase = 'crashed';
      backendDiag.lastError =
        typeof existing.detail === 'string' && existing.detail
          ? existing.detail
          : 'Backend initialization failed';
    } else {
      backendDiag.phase = 'starting';
    }
    console.log(
      `Detected running Python FastAPI ABSA backend at ${BACKEND_BASE_URL} (status=${String(
        existing.status
      )})`
    );
    if (backendDiag.phase === 'starting') {
      scheduleHealthPoll(500);
    }
    return;
  }

  const runtime = resolvePythonRuntime();
  if (!runtime) {
    backendDiag.phase = 'missing_python';
    backendDiag.lastError = 'No working Python executable found (.venv or system PATH).';
    console.error(`[fastapi] ${backendDiag.lastError}`);
    return;
  }

  backendDiag.pythonBin = runtime.executablePath;
  backendDiag.missingDependencies = runtime.missingDeps;

  const coreRequired = ['fastapi', 'uvicorn', 'pandas', 'pydantic'];
  const missingCore = runtime.missingDeps.filter((d) => coreRequired.includes(d));
  if (missingCore.length > 0) {
    backendDiag.phase = 'missing_dependencies';
    backendDiag.lastError = `Missing core Python dependencies in ${runtime.executablePath}: ${missingCore.join(
      ', '
    )}`;
    console.error(`[fastapi] ${backendDiag.lastError}`);
    return;
  }

  if (runtime.missingDeps.length > 0) {
    console.warn(
      `[fastapi] Warning: ${runtime.executablePath} is missing ML packages (${runtime.missingDeps.join(
        ', '
      )}). Predictions will fail until installed.`
    );
  }

  backendDiag.phase = 'starting';
  backendDiag.lastError = null;
  backendDiag.stderrTail = [];

  console.log(
    `Starting local Python FastAPI ABSA backend (${runtime.executablePath}) on ${PYTHON_HOST}:${PYTHON_PORT}...`
  );

  const args = [
    ...runtime.prefixArgs,
    '-m',
    'uvicorn',
    'backend.main:app',
    '--host',
    PYTHON_HOST,
    '--port',
    String(PYTHON_PORT),
  ];

  pythonProc = spawn(runtime.command, args, {
    cwd: __dirname,
    windowsHide: true,
    env: {
      ...process.env,
      PYTHONPATH: __dirname,
      PYTHONIOENCODING: 'utf-8',
      PYTHONUNBUFFERED: '1',
      OMP_NUM_THREADS: process.env.OMP_NUM_THREADS || '1',
      MKL_NUM_THREADS: process.env.MKL_NUM_THREADS || '1',
      TOKENIZERS_PARALLELISM: 'false',
      HF_HUB_DISABLE_TELEMETRY: '1',
      HF_HUB_DISABLE_SYMLINKS_WARNING: '1',
    },
    stdio: ['ignore', 'pipe', 'pipe'],
  });

  pythonProc.on('error', (err) => {
    backendDiag.phase = 'crashed';
    backendDiag.lastError = err.message;
    console.error(`[fastapi] Failed to spawn Python process: ${err.message}`);
    pythonProc = null;
  });

  pythonProc.stdout?.on('data', (chunk) => {
    process.stdout.write(`[fastapi] ${chunk}`);
  });

  pythonProc.stderr?.on('data', (chunk) => {
    const text = String(chunk);
    process.stderr.write(`[fastapi] ${text}`);
    const lines = text
      .split(/\r?\n/)
      .map((l) => l.trim())
      .filter(Boolean);
    if (lines.length > 0) {
      backendDiag.stderrTail = [...backendDiag.stderrTail, ...lines].slice(-8);
    }
  });

  pythonProc.on('exit', async (code) => {
    pythonProc = null;
    if (shuttingDown) {
      backendDiag.phase = 'stopped';
      return;
    }
    // On Windows/Linux, if another valid FastAPI instance already bound the port, reuse it
    const probeAfterExit = await fetchUpstreamHealth(800);
    if (probeAfterExit) {
      backendDiag.reusedExisting = true;
      if (probeAfterExit.status === 'ok') {
        backendDiag.phase = 'ready';
        backendDiag.lastError = null;
      } else if (probeAfterExit.status === 'error') {
        backendDiag.phase = 'crashed';
        backendDiag.lastError =
          typeof probeAfterExit.detail === 'string' && probeAfterExit.detail
            ? probeAfterExit.detail
            : 'Backend initialization failed';
      } else {
        backendDiag.phase = 'starting';
      }
      console.log(`Reusing active FastAPI backend on ${BACKEND_BASE_URL}.`);
      return;
    }
    backendDiag.phase = 'crashed';
    backendDiag.lastError =
      backendDiag.stderrTail[backendDiag.stderrTail.length - 1] ||
      `Exited with code ${code}`;
    console.warn(`FastAPI process exited with code ${code}`);
  });

  scheduleHealthPoll(400);
}

async function verifyAdminBearerToken(authHeader?: string): Promise<{ ok: boolean; error?: string }> {
  if (!authHeader || !authHeader.startsWith('Bearer ')) {
    return { ok: false, error: 'Missing Bearer authorization token' };
  }
  if (!firebaseConfig?.apiKey || !firebaseConfig?.projectId) {
    return { ok: false, error: 'Firebase configuration unavailable on server' };
  }
  const idToken = authHeader.slice('Bearer '.length).trim();
  if (!idToken) {
    return { ok: false, error: 'Empty authorization token' };
  }

  try {
    const lookupRes = await fetch(
      `https://identitytoolkit.googleapis.com/v1/accounts:lookup?key=${encodeURIComponent(firebaseConfig.apiKey)}`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ idToken }),
      }
    );
    if (!lookupRes.ok) {
      return { ok: false, error: 'Invalid or expired Firebase token' };
    }
    const lookupJson = (await lookupRes.json()) as {
      users?: Array<{ localId: string; email?: string; emailVerified?: boolean }>;
    };
    const user = lookupJson.users?.[0];
    if (!user || !user.emailVerified) {
      return { ok: false, error: 'Verified Firebase account required' };
    }
    if (user.email === BOOTSTRAPPED_ADMIN_EMAIL) {
      return { ok: true };
    }

    // Check /admins/{uid} document in Firestore using the caller's token
    const dbId = firebaseConfig.firestoreDatabaseId || '(default)';
    const adminDocUrl = `https://firestore.googleapis.com/v1/projects/${encodeURIComponent(
      firebaseConfig.projectId
    )}/databases/${encodeURIComponent(dbId)}/documents/admins/${encodeURIComponent(user.localId)}`;
    const adminRes = await fetch(adminDocUrl, {
      headers: { Authorization: `Bearer ${idToken}` },
    });
    if (adminRes.ok) {
      return { ok: true };
    }
    return { ok: false, error: 'Admin privileges required' };
  } catch (err) {
    console.error('Admin verification failed:', err);
    return { ok: false, error: 'Token verification error' };
  }
}

async function collectRawBody(req: express.Request): Promise<Buffer | undefined> {
  if (req.method === 'GET' || req.method === 'HEAD') {
    return undefined;
  }
  const chunks: Buffer[] = [];
  for await (const chunk of req) {
    chunks.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk));
  }
  return chunks.length > 0 ? Buffer.concat(chunks) : undefined;
}

async function startServer() {
  void startPythonBackend();

  const app = express();

  // Require verified admin Firebase ID token for mutating dataset admin endpoints
  app.use(['/api/admin/reload-dataset', '/api/admin/upload-dataset'], async (req, res, next) => {
    if (req.method !== 'POST') {
      return next();
    }
    const authCheck = await verifyAdminBearerToken(req.headers.authorization);
    if (!authCheck.ok) {
      return res.status(403).json({ detail: authCheck.error || 'Forbidden' });
    }
    return next();
  });

  // Dedicated health check returning real FastAPI status or actionable startup/setup diagnostics
  app.get('/api/health', async (_req, res) => {
    const upstreamHealth = await fetchUpstreamHealth(3000);
    if (upstreamHealth) {
      if (upstreamHealth.status === 'ok') {
        backendDiag.phase = 'ready';
        backendDiag.lastError = null;
      } else if (upstreamHealth.status === 'error') {
        backendDiag.phase = 'crashed';
        backendDiag.lastError =
          typeof upstreamHealth.detail === 'string' && upstreamHealth.detail
            ? upstreamHealth.detail
            : 'Backend initialization failed';
      }
      return res.status(200).json({
        ...upstreamHealth,
        ready: upstreamHealth.status === 'ok',
        retryable: upstreamHealth.status === 'initializing',
        backend_mode: USE_LOCAL_PYTHON ? 'local' : 'external',
        missing_dependencies: backendDiag.missingDependencies,
      });
    }
    return res.status(503).json(buildUnavailablePayload());
  });

  // Proxy all other /api/* requests to Python FastAPI backend
  app.use('/api', async (req, res) => {
    if (
      USE_LOCAL_PYTHON &&
      (backendDiag.phase === 'missing_python' ||
        backendDiag.phase === 'missing_dependencies' ||
        backendDiag.phase === 'crashed')
    ) {
      return res.status(503).json(buildUnavailablePayload());
    }

    const targetUrl = `${BACKEND_BASE_URL}/api${req.url}`;
    try {
      const bodyBuffer = await collectRawBody(req);
      const forwardHeaders: Record<string, string> = {};
      if (req.headers['content-type']) {
        forwardHeaders['content-type'] = String(req.headers['content-type']);
      }
      if (req.headers['accept']) {
        forwardHeaders['accept'] = String(req.headers['accept']);
      }

      const upstream = await fetch(targetUrl, {
        method: req.method,
        headers: forwardHeaders,
        body: bodyBuffer ? new Uint8Array(bodyBuffer) : undefined,
        signal: AbortSignal.timeout(120_000),
      });

      if (upstream.ok) {
        backendDiag.phase = 'ready';
      }

      res.status(upstream.status);
      upstream.headers.forEach((value, key) => {
        const lower = key.toLowerCase();
        if (
          lower !== 'transfer-encoding' &&
          lower !== 'content-encoding' &&
          lower !== 'content-length'
        ) {
          res.setHeader(key, value);
        }
      });

      const arrayBuf = await upstream.arrayBuffer();
      const rawBuf = Buffer.from(arrayBuf);
      const acceptEncoding = String(req.headers['accept-encoding'] || '');
      const contentType = (upstream.headers.get('content-type') || '').toLowerCase();

      if (
        rawBuf.length > 1024 &&
        acceptEncoding.includes('gzip') &&
        (contentType.includes('json') || contentType.includes('text'))
      ) {
        const compressed = await gzipAsync(rawBuf, { level: 4 });
        res.setHeader('Content-Encoding', 'gzip');
        res.setHeader('Vary', 'Accept-Encoding');
        res.setHeader('Content-Length', String(compressed.length));
        res.send(compressed);
      } else {
        res.send(rawBuf);
      }
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Backend unavailable';
      res.status(503).json(buildUnavailablePayload(message));
    }
  });

  if (process.env.NODE_ENV !== 'production') {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  const server = app.listen(PORT, '0.0.0.0', () => {
    console.log(`DisTop server listening on http://0.0.0.0:${PORT}`);
  });

  const stopPython = () => {
    shuttingDown = true;
    if (healthTimer) {
      clearTimeout(healthTimer);
      healthTimer = null;
    }
    if (pythonProc) {
      try {
        pythonProc.kill();
      } catch {
        // ignore cleanup errors
      }
      pythonProc = null;
    }
  };

  const cleanup = () => {
    stopPython();
    server.close(() => process.exit(0));
  };

  process.on('SIGINT', cleanup);
  process.on('SIGTERM', cleanup);
  process.on('SIGBREAK', cleanup);
  process.on('exit', stopPython);
}

startServer();

