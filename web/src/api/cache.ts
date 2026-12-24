export const DEFAULT_FRESH_TTL_MS = 25_000;
export const DEFAULT_STALE_TTL_MS = 300_000;
export const SESSION_STORAGE_PREFIX = 'reishi_cache_v1:';
export const ACTIVE_TAB_STORAGE_KEY = 'reishi_active_tab';

const MAX_SESSION_ENTRIES = 40;
const MAX_SESSION_PAYLOAD_CHARS = 400_000;
const DEFAULT_BACKEND_BYPASS_MS = 1_500;

interface CachedEntry<T = unknown> {
  data: T;
  storedAt: number;
  freshTtlMs?: number;
}

const memoryCache = new Map<string, CachedEntry>();
const inFlightRequests = new Map<string, Promise<unknown>>();

let lastFetchFn: typeof fetch | null = null;
let forceNetworkOnce = false;
let backendBypassUntil = 0;

function getSafeSessionStorage(): Storage | null {
  try {
    if (typeof window !== 'undefined' && window.sessionStorage) {
      return window.sessionStorage;
    }
    if (typeof globalThis !== 'undefined' && 'sessionStorage' in globalThis) {
      const storage = (globalThis as unknown as { sessionStorage?: Storage }).sessionStorage;
      if (storage) return storage;
    }
  } catch {
    // Private browsing or blocked storage
  }
  return null;
}

function clearSessionCacheKeys(clearActiveTab = false): void {
  const storage = getSafeSessionStorage();
  if (!storage) return;
  try {
    const keysToDelete: string[] = [];
    for (let i = 0; i < storage.length; i += 1) {
      const key = storage.key(i);
      if (key && key.startsWith(SESSION_STORAGE_PREFIX)) {
        keysToDelete.push(key);
      }
    }
    for (const key of keysToDelete) {
      storage.removeItem(key);
    }
    if (clearActiveTab) {
      storage.removeItem(ACTIVE_TAB_STORAGE_KEY);
    }
  } catch {
    // Ignore storage errors
  }
}

/**
 * Ensures Vitest tests that swap global `fetch` mocks never leak cached
 * responses or persisted tab state across tests, while keeping real-browser
 * `sessionStorage` hydration intact across full page reloads (where
 * `lastFetchFn` starts as `null`).
 */
export function syncFetchIdentity(): void {
  const currentFetch = typeof globalThis.fetch === 'function' ? globalThis.fetch : null;
  if (!currentFetch) return;

  if (lastFetchFn === null) {
    lastFetchFn = currentFetch;
    return;
  }

  if (currentFetch !== lastFetchFn) {
    memoryCache.clear();
    inFlightRequests.clear();
    forceNetworkOnce = false;
    backendBypassUntil = 0;
    clearSessionCacheKeys(true);
    lastFetchFn = currentFetch;
  }
}

export function isCacheablePath(path: string): boolean {
  if (!path) return false;
  if (path.startsWith('/api/sealed-audit')) return false;
  return true;
}

export function isCacheablePayload(data: unknown): boolean {
  if (data !== null && typeof data === 'object' && !Array.isArray(data)) {
    const record = data as Record<string, unknown>;
    if (record.oauth_flow_state === 'pending_consent') {
      return false;
    }
  }
  return true;
}

function readFromSessionStorage<T>(path: string): CachedEntry<T> | null {
  const storage = getSafeSessionStorage();
  if (!storage) return null;
  const fullKey = `${SESSION_STORAGE_PREFIX}${path}`;
  try {
    const raw = storage.getItem(fullKey);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as Partial<CachedEntry<T>>;
    if (
      !parsed ||
      typeof parsed !== 'object' ||
      typeof parsed.storedAt !== 'number' ||
      !Number.isFinite(parsed.storedAt) ||
      !('data' in parsed)
    ) {
      storage.removeItem(fullKey);
      return null;
    }
    if (!isCacheablePayload(parsed.data)) {
      storage.removeItem(fullKey);
      return null;
    }
    const age = Date.now() - parsed.storedAt;
    if (age > DEFAULT_STALE_TTL_MS) {
      storage.removeItem(fullKey);
      return null;
    }
    return {
      data: parsed.data as T,
      storedAt: parsed.storedAt,
      freshTtlMs:
        typeof parsed.freshTtlMs === 'number' && Number.isFinite(parsed.freshTtlMs)
          ? parsed.freshTtlMs
          : undefined,
    };
  } catch {
    try {
      storage.removeItem(fullKey);
    } catch {
      // Ignore cleanup error
    }
    return null;
  }
}

function removeFromSessionStorage(path: string): void {
  const storage = getSafeSessionStorage();
  if (!storage) return;
  try {
    storage.removeItem(`${SESSION_STORAGE_PREFIX}${path}`);
  } catch {
    // Ignore storage errors
  }
}

function evictSessionStorageEntries(storage: Storage, targetMaxEntries: number): void {
  const entries: Array<{ key: string; storedAt: number }> = [];
  for (let i = 0; i < storage.length; i += 1) {
    const key = storage.key(i);
    if (!key || !key.startsWith(SESSION_STORAGE_PREFIX)) continue;
    try {
      const raw = storage.getItem(key);
      if (!raw) {
        storage.removeItem(key);
        continue;
      }
      const parsed = JSON.parse(raw) as { storedAt?: unknown };
      const storedAt =
        typeof parsed?.storedAt === 'number' && Number.isFinite(parsed.storedAt)
          ? parsed.storedAt
          : 0;
      entries.push({ key, storedAt });
    } catch {
      storage.removeItem(key);
    }
  }

  if (entries.length <= targetMaxEntries) return;
  entries.sort((a, b) => a.storedAt - b.storedAt);
  const removeCount = entries.length - targetMaxEntries;
  for (let i = 0; i < removeCount; i += 1) {
    storage.removeItem(entries[i].key);
  }
}

function writeToSessionStorage(path: string, entry: CachedEntry): void {
  const storage = getSafeSessionStorage();
  if (!storage) return;

  const fullKey = `${SESSION_STORAGE_PREFIX}${path}`;
  let serialized: string;
  try {
    serialized = JSON.stringify(entry);
  } catch {
    return;
  }

  if (serialized.length > MAX_SESSION_PAYLOAD_CHARS) {
    // Keep large responses in-memory only; purge any stale mirror in sessionStorage.
    removeFromSessionStorage(path);
    return;
  }

  try {
    const exists = storage.getItem(fullKey) !== null;
    if (!exists) {
      evictSessionStorageEntries(storage, MAX_SESSION_ENTRIES - 1);
    }
    storage.setItem(fullKey, serialized);
  } catch {
    // QuotaExceededError or private-mode restriction: try evicting half and retrying once.
    try {
      evictSessionStorageEntries(storage, Math.floor(MAX_SESSION_ENTRIES / 2));
      storage.setItem(fullKey, serialized);
    } catch {
      // Silently stay in-memory only
    }
  }
}

export function getCachedEntry<T>(
  path: string,
  freshTtlOverrideMs?: number,
): { data: T; isFresh: boolean } | null {
  syncFetchIdentity();
  if (!isCacheablePath(path)) return null;

  const now = Date.now();
  let entry = memoryCache.get(path) as CachedEntry<T> | undefined;

  if (!entry) {
    const hydrated = readFromSessionStorage<T>(path);
    if (hydrated) {
      memoryCache.set(path, hydrated);
      entry = hydrated;
    }
  }

  if (!entry) return null;

  const age = now - entry.storedAt;
  if (age > DEFAULT_STALE_TTL_MS) {
    memoryCache.delete(path);
    removeFromSessionStorage(path);
    return null;
  }

  if (!isCacheablePayload(entry.data)) {
    memoryCache.delete(path);
    removeFromSessionStorage(path);
    return null;
  }

  const effectiveFreshTtl = freshTtlOverrideMs ?? entry.freshTtlMs ?? DEFAULT_FRESH_TTL_MS;
  return {
    data: entry.data,
    isFresh: age < effectiveFreshTtl,
  };
}

export function peekCachedJson<T>(path: string): T | null {
  const entry = getCachedEntry<T>(path);
  return entry ? entry.data : null;
}

export function setCachedJson(path: string, data: unknown, freshTtlMs?: number): void {
  syncFetchIdentity();
  if (!isCacheablePath(path) || !isCacheablePayload(data)) {
    return;
  }
  const entry: CachedEntry = {
    data,
    storedAt: Date.now(),
    ...(freshTtlMs !== undefined ? { freshTtlMs } : {}),
  };
  memoryCache.set(path, entry);
  writeToSessionStorage(path, entry);
}

export function getInFlight<T>(path: string): Promise<T> | null {
  syncFetchIdentity();
  return (inFlightRequests.get(path) as Promise<T> | undefined) ?? null;
}

export function setInFlight<T>(path: string, promise: Promise<T>): void {
  syncFetchIdentity();
  inFlightRequests.set(path, promise);
}

export function clearInFlight(path: string): void {
  inFlightRequests.delete(path);
}

export function clearApiCache(): void {
  syncFetchIdentity();
  memoryCache.clear();
  inFlightRequests.clear();
  clearSessionCacheKeys(false);
}

/**
 * Clears in-memory cache and in-flight map without touching `sessionStorage`
 * (useful in tests simulating a full browser F5 refresh).
 */
export function clearMemoryCache(): void {
  syncFetchIdentity();
  memoryCache.clear();
  inFlightRequests.clear();
}

export function armForceNetworkOnce(): void {
  syncFetchIdentity();
  forceNetworkOnce = true;
}

export function consumeForceNetwork(): boolean {
  syncFetchIdentity();
  if (!forceNetworkOnce) return false;
  forceNetworkOnce = false;
  return true;
}

export function armBackendBypass(durationMs = DEFAULT_BACKEND_BYPASS_MS): void {
  syncFetchIdentity();
  backendBypassUntil = Date.now() + Math.max(0, durationMs);
}

export function shouldAttachNoCacheHeader(): boolean {
  syncFetchIdentity();
  if (backendBypassUntil <= 0) return false;
  if (Date.now() <= backendBypassUntil) return true;
  backendBypassUntil = 0;
  return false;
}
