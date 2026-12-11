const TOKEN_KEY = "radioasist_token";

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

export const tokenStore = {
  get: () => sessionStorage.getItem(TOKEN_KEY),
  set: (t: string) => sessionStorage.setItem(TOKEN_KEY, t),
  clear: () => sessionStorage.removeItem(TOKEN_KEY),
};

let onUnauthorized: (() => void) | null = null;
export const setUnauthorizedHandler = (fn: () => void) => (onUnauthorized = fn);

function errorMessage(body: unknown, status: number): string {
  if (body && typeof body === "object" && "detail" in body) {
    const d = (body as { detail: unknown }).detail;
    if (typeof d === "string") return d;
    if (Array.isArray(d)) return d.map((e) => (e as { msg?: string }).msg ?? "Dato inválido").join(". ").replace(/Value error, /g, "");
  }
  if (status === 0) return "No se pudo conectar con el servidor";
  return `Error ${status}`;
}

export async function api<T = unknown>(path: string, opts: RequestInit & { json?: unknown } = {}): Promise<T> {
  const headers = new Headers(opts.headers);
  const token = tokenStore.get();
  if (token) headers.set("Authorization", `Bearer ${token}`);
  let body = opts.body;
  if (opts.json !== undefined) {
    headers.set("Content-Type", "application/json");
    body = JSON.stringify(opts.json);
  }
  let res: Response;
  try {
    res = await fetch(`/api${path}`, { ...opts, headers, body });
  } catch {
    throw new ApiError(0, "No se pudo conectar con el servidor");
  }
  const text = await res.text();
  const data = text ? (() => { try { return JSON.parse(text); } catch { return text; } })() : null;
  if (!res.ok) {
    if (res.status === 401 && path !== "/auth/login") onUnauthorized?.();
    throw new ApiError(res.status, errorMessage(data, res.status));
  }
  return data as T;
}

const blobCache = new Map<string, string>();

/** Descarga un archivo protegido (imagen, mapa) con el token y devuelve un object URL. */
export async function fileUrl(path: string): Promise<string> {
  if (blobCache.has(path)) return blobCache.get(path)!;
  const res = await fetch(`/api/files/${path}`, { headers: { Authorization: `Bearer ${tokenStore.get() ?? ""}` } });
  if (!res.ok) throw new ApiError(res.status, "No se pudo cargar la imagen");
  const url = URL.createObjectURL(await res.blob());
  blobCache.set(path, url);
  return url;
}

export function clearFileCache() {
  blobCache.forEach((u) => URL.revokeObjectURL(u));
  blobCache.clear();
}

/** Descarga un archivo de la API (p. ej. el PDF del informe) con el token y lo guarda en el equipo. */
export async function downloadFile(path: string, fallbackName: string): Promise<void> {
  const res = await fetch(`/api${path}`, { headers: { Authorization: `Bearer ${tokenStore.get() ?? ""}` } });
  if (!res.ok) {
    let msg = `Error ${res.status}`;
    try { msg = errorMessage(await res.json(), res.status); } catch { /* sin cuerpo JSON */ }
    throw new ApiError(res.status, msg);
  }
  const name = /filename="([^"]+)"/.exec(res.headers.get("Content-Disposition") ?? "")?.[1] ?? fallbackName;
  const url = URL.createObjectURL(await res.blob());
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}
