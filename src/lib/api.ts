import {
  ABSAPredictionResult,
  AspectName,
  AspectWeights,
  CompareResponse,
  DashboardData,
  DatasetRatingSummary,
  DatasetReviewItem,
  LaptopSummary,
  ModelStatus,
  RecommendationItem,
  RecommendationSortOption,
  SentimentFilterOption,
} from '../types';

const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));
const RETRY_DELAYS_MS = [350, 650, 1000, 1400];
const DEFAULT_CACHE_TTL_MS = 120_000;

export class ApiError extends Error {
  statusCode: number;
  retryable: boolean;
  backendStatus?: string;

  constructor(
    message: string,
    options?: { statusCode?: number; retryable?: boolean; backendStatus?: string }
  ) {
    super(message);
    this.name = 'ApiError';
    this.statusCode = options?.statusCode ?? 503;
    this.retryable = options?.retryable ?? true;
    this.backendStatus = options?.backendStatus;
  }
}

export interface HealthResponse {
  status: string;
  ready?: boolean;
  retryable?: boolean;
  backend_mode?: 'local' | 'external';
  uptime_seconds?: number;
  model_loaded: boolean;
  model_error?: string | null;
  dataset_rows?: number;
  laptop_count?: number;
  cache_warming?: boolean;
  warm_remaining?: number;
  missing_dependencies?: string[];
  detail?: string;
  cause?: string;
}

export interface LaptopsPageResponse {
  total: number;
  page: number;
  limit: number;
  total_pages: number;
  brands: string[];
  items: LaptopSummary[];
}

export interface LaptopDetailResponse {
  laptop: LaptopSummary;
  reviews: DatasetReviewItem[];
  total_reviews: number;
}

const responseCache = new Map<string, { data: unknown; ts: number }>();
const inFlightRequests = new Map<string, Promise<unknown>>();

export function invalidateApiCache(): void {
  responseCache.clear();
}

function getFromCache<T>(key: string, ttlMs = DEFAULT_CACHE_TTL_MS): T | null {
  const entry = responseCache.get(key);
  if (!entry) return null;
  if (Date.now() - entry.ts > ttlMs) {
    responseCache.delete(key);
    return null;
  }
  return entry.data as T;
}

function isRetryableRequest(url: string, init?: RequestInit): boolean {
  if (url === '/api/health') return false;
  const method = (init?.method || 'GET').toUpperCase();
  if (method === 'GET' || method === 'HEAD') return true;
  return url.startsWith('/api/recommendations') || url.startsWith('/api/compare');
}

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const canRetry = isRetryableRequest(url, init);
  const maxAttempts = canRetry ? RETRY_DELAYS_MS.length + 1 : 1;
  let lastError: ApiError = new ApiError(
    'ABSA backend is starting up or temporarily unreachable. Please retry in a moment.',
    { statusCode: 503, retryable: true }
  );

  for (let attempt = 1; attempt <= maxAttempts; attempt++) {
    try {
      const res = await fetch(url, init);
      const contentType = (res.headers.get('content-type') || '').toLowerCase();
      const rawText = await res.text();
      const trimmed = rawText.trimStart();
      const looksLikeHtml = trimmed.startsWith('<') || contentType.includes('text/html');

      if (!res.ok) {
        let detail = `Request failed (${res.status})`;
        let bodyRetryable = res.status === 502 || res.status === 503 || res.status === 504;
        let backendStatus: string | undefined;

        if (!looksLikeHtml && trimmed) {
          try {
            const body = JSON.parse(rawText) as {
              detail?: string;
              retryable?: boolean;
              status?: string;
            };
            if (body.detail) detail = body.detail;
            if (typeof body.retryable === 'boolean') bodyRetryable = body.retryable;
            if (typeof body.status === 'string') backendStatus = body.status;
          } catch {
            // ignore non-JSON error body
          }
        } else if (looksLikeHtml) {
          detail = 'ABSA backend is starting up or proxy is still warming up.';
        }

        const errObj = new ApiError(detail, {
          statusCode: res.status,
          retryable: bodyRetryable,
          backendStatus,
        });

        if (canRetry && (bodyRetryable || looksLikeHtml) && attempt < maxAttempts) {
          lastError = errObj;
          await sleep(RETRY_DELAYS_MS[attempt - 1] ?? 1400);
          continue;
        }
        throw errObj;
      }

      if (looksLikeHtml || (!contentType.includes('application/json') && trimmed.startsWith('<'))) {
        lastError = new ApiError('ABSA backend is still warming up. Retry in a few seconds.', {
          statusCode: 503,
          retryable: true,
        });
        if (canRetry && attempt < maxAttempts) {
          await sleep(RETRY_DELAYS_MS[attempt - 1] ?? 1400);
          continue;
        }
        throw lastError;
      }

      try {
        return JSON.parse(rawText) as T;
      } catch {
        throw new ApiError('Received an invalid JSON response from the ABSA backend.', {
          statusCode: 502,
          retryable: false,
        });
      }
    } catch (err) {
      if (err instanceof ApiError) {
        lastError = err;
        if (!err.retryable) {
          throw err;
        }
      } else {
        lastError = new ApiError(
          err instanceof Error ? err.message : 'ABSA backend unavailable',
          { statusCode: 503, retryable: true }
        );
      }
      if (canRetry && attempt < maxAttempts) {
        await sleep(RETRY_DELAYS_MS[attempt - 1] ?? 1400);
        continue;
      }
      throw lastError;
    }
  }

  throw lastError;
}

async function fetchHealthRaw(): Promise<HealthResponse> {
  const res = await fetch('/api/health');
  const raw = await res.text();
  try {
    return JSON.parse(raw) as HealthResponse;
  } catch {
    throw new ApiError('ABSA backend health check returned an unexpected response.', {
      statusCode: res.status || 503,
      retryable: true,
    });
  }
}

async function ensureBackendReadyForPrediction(): Promise<void> {
  const delays = [500, 800, 1200, 1500, 2000];
  for (let i = 0; i <= delays.length; i++) {
    const health = await fetchHealthRaw();
    if (health.status === 'ok') {
      if (health.model_error && !health.model_loaded) {
        throw new ApiError(`DistilBERT model failed to load: ${health.model_error}`, {
          statusCode: 503,
          retryable: false,
          backendStatus: 'model_error',
        });
      }
      return;
    }
    if (health.retryable === false) {
      throw new ApiError(
        health.detail || 'ABSA backend is unavailable due to a local environment configuration issue.',
        {
          statusCode: 503,
          retryable: false,
          backendStatus: health.status,
        }
      );
    }
    if (i < delays.length) {
      await sleep(delays[i]);
    } else {
      throw new ApiError(
        health.detail || 'ABSA backend is still starting up. Please retry in a moment.',
        {
          statusCode: 503,
          retryable: true,
          backendStatus: health.status,
        }
      );
    }
  }
}

function cachedRequest<T>(
  cacheKey: string,
  fetcher: () => Promise<T>,
  options?: { ttlMs?: number; bypassCache?: boolean }
): Promise<T> {
  const ttlMs = options?.ttlMs ?? DEFAULT_CACHE_TTL_MS;
  if (!options?.bypassCache) {
    const cached = getFromCache<T>(cacheKey, ttlMs);
    if (cached !== null) {
      return Promise.resolve(cached);
    }
  }

  const inflight = inFlightRequests.get(cacheKey);
  if (inflight) {
    return inflight as Promise<T>;
  }

  const promise = fetcher()
    .then((data) => {
      responseCache.set(cacheKey, { data, ts: Date.now() });
      return data;
    })
    .finally(() => {
      inFlightRequests.delete(cacheKey);
    });

  inFlightRequests.set(cacheKey, promise);
  return promise;
}

const DASHBOARD_CACHE_KEY = 'GET:/api/dashboard';
const CATALOG_ALL_CACHE_KEY = 'GET:/api/laptops?limit=400&page=1&sort=score';

export function getCachedDashboard(): DashboardData | null {
  return getFromCache<DashboardData>(DASHBOARD_CACHE_KEY, 300_000);
}

export function getCachedCatalogAll(): LaptopsPageResponse | null {
  return getFromCache<LaptopsPageResponse>(CATALOG_ALL_CACHE_KEY, 300_000);
}

export const api = {
  getHealth: () => fetchHealthRaw(),

  getModelStatus: () =>
    cachedRequest<ModelStatus>(
      'GET:/api/model/status',
      () => requestJson<ModelStatus>('/api/model/status'),
      { ttlMs: 30_000 }
    ),

  getDashboard: (bypassCache = false) =>
    cachedRequest<DashboardData>(
      DASHBOARD_CACHE_KEY,
      () => requestJson<DashboardData>('/api/dashboard'),
      { ttlMs: 60_000, bypassCache }
    ),

  getRatingDistribution: () =>
    cachedRequest<DatasetRatingSummary>(
      'GET:/api/dashboard/rating-distribution',
      () => requestJson<DatasetRatingSummary>('/api/dashboard/rating-distribution'),
      { ttlMs: 60_000 }
    ),

  getCatalogAll: (bypassCache = false) =>
    cachedRequest<LaptopsPageResponse>(
      CATALOG_ALL_CACHE_KEY,
      () =>
        requestJson<LaptopsPageResponse>(
          '/api/laptops?sort=score&page=1&limit=400'
        ),
      { ttlMs: 120_000, bypassCache }
    ),

  getLaptops: (params: {
    q?: string;
    brand?: string;
    aspect?: string;
    min_aspect_sentiment?: string;
    min_rating?: number;
    sort?: string;
    page?: number;
    limit?: number;
  }) => {
    const sp = new URLSearchParams();
    Object.entries(params)
      .sort(([a], [b]) => a.localeCompare(b))
      .forEach(([k, v]) => {
        if (v !== undefined && v !== null && v !== '' && v !== 'All') {
          sp.set(k, String(v));
        }
      });
    const url = `/api/laptops?${sp.toString()}`;
    return cachedRequest<LaptopsPageResponse>(`GET:${url}`, () =>
      requestJson<LaptopsPageResponse>(url)
    );
  },

  getLaptopDetail: (laptopId: string, reviewLimit = 50) => {
    const url = `/api/laptops/${encodeURIComponent(laptopId)}?review_limit=${reviewLimit}`;
    return cachedRequest<LaptopDetailResponse>(`GET:${url}`, () =>
      requestJson<LaptopDetailResponse>(url)
    );
  },

  predictABSA: async (title: string, review: string) => {
    await ensureBackendReadyForPrediction();
    return requestJson<ABSAPredictionResult>('/api/absa/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ title, review }),
    });
  },

  predictBatchABSA: async (items: Array<{ title: string; review: string }>) => {
    await ensureBackendReadyForPrediction();
    return requestJson<{ count: number; results: ABSAPredictionResult[] }>('/api/absa/batch', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ items }),
    });
  },

  getRecommendations: (payload: {
    selected_aspects?: AspectName[];
    sentiment_filter?: SentimentFilterOption;
    weights?: AspectWeights;
    brand?: string;
    min_rating?: number;
    query?: string;
    sort_by?: RecommendationSortOption;
    limit?: number;
  }) => {
    const body = JSON.stringify(payload);
    return cachedRequest<{
      selected_aspects: AspectName[];
      sentiment_filter: SentimentFilterOption;
      sort_by?: RecommendationSortOption;
      weights_normalized: AspectWeights;
      total_candidates: number;
      recommendations: RecommendationItem[];
    }>(
      `POST:/api/recommendations:${body}`,
      () =>
        requestJson('/api/recommendations', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body,
        }),
      { ttlMs: 60_000 }
    );
  },

  compareLaptops: (laptopIds: string[]) => {
    const body = JSON.stringify({ laptop_ids: laptopIds });
    return cachedRequest<CompareResponse>(
      `POST:/api/compare:${body}`,
      () =>
        requestJson<CompareResponse>('/api/compare', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body,
        }),
      { ttlMs: 120_000 }
    );
  },

  getReviews: (params: {
    q?: string;
    laptop_id?: string;
    sentiment?: string;
    aspect?: string;
    rating?: number;
    page?: number;
    limit?: number;
  }) => {
    const sp = new URLSearchParams();
    Object.entries(params)
      .sort(([a], [b]) => a.localeCompare(b))
      .forEach(([k, v]) => {
        if (v !== undefined && v !== null && v !== '' && v !== 'All') {
          sp.set(k, String(v));
        }
      });
    const url = `/api/reviews?${sp.toString()}`;
    return cachedRequest<{
      total: number;
      page: number;
      limit: number;
      total_pages: number;
      items: DatasetReviewItem[];
    }>(`GET:${url}`, () => requestJson(url), { ttlMs: 60_000 });
  },

  getDatasetInfo: () =>
    cachedRequest<{
      dataset_path: string;
      exists: boolean;
      size_bytes: number;
      total_rows: number;
      unique_laptops: number;
      columns: string[];
    }>('GET:/api/admin/dataset-info', () => requestJson('/api/admin/dataset-info'), {
      ttlMs: 30_000,
    }),

  reloadDataset: async (idToken: string) => {
    const res = await requestJson<{ status: string; total_rows: number; unique_laptops: number }>(
      '/api/admin/reload-dataset',
      {
        method: 'POST',
        headers: { Authorization: `Bearer ${idToken}` },
      }
    );
    invalidateApiCache();
    return res;
  },

  uploadDataset: async (file: File, idToken: string) => {
    const form = new FormData();
    form.append('file', file);
    const res = await requestJson<{ status: string; total_rows: number; unique_laptops: number }>(
      '/api/admin/upload-dataset',
      {
        method: 'POST',
        headers: { Authorization: `Bearer ${idToken}` },
      body: form,
      }
    );
    invalidateApiCache();
    return res;
  },
};
