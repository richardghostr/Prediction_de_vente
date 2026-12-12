// Client de l'API `/api` : erreurs lisibles, dépôt de fichier avec progression.

export class ApiError extends Error {
  constructor(status, message) { super(message); this.status = status; }
}

async function request(method, path, body) {
  const opt = { method, headers: {} };
  if (body !== undefined) {
    opt.headers["Content-Type"] = "application/json";
    opt.body = JSON.stringify(body);
  }
  let r;
  try {
    r = await fetch("/api" + path, opt);
  } catch {
    throw new ApiError(0, "Serveur injoignable : vérifiez que l'application est lancée.");
  }
  const text = await r.text();
  let data = null;
  try { data = text ? JSON.parse(text) : null; } catch { data = text; }
  if (!r.ok) {
    let msg = data?.detail ?? data ?? r.statusText;
    if (Array.isArray(msg)) msg = msg.map((d) => d.msg).join(" ; ");
    throw new ApiError(r.status, String(msg));
  }
  return data;
}

const q = (o) => {
  const s = new URLSearchParams(Object.entries(o).filter(([, v]) => v != null && v !== "")).toString();
  return s ? "?" + s : "";
};
const sp = (id) => "/spaces/" + encodeURIComponent(id);

export const api = {
  spaces: () => request("GET", "/spaces"),
  createSpace: (name) => request("POST", "/spaces", { name }),
  summary: (id) => request("GET", sp(id)),
  dashboard: (id, horizon) => request("GET", sp(id) + "/dashboard" + q({ horizon })),
  forecasts: (id, horizon) => request("GET", sp(id) + "/forecasts" + q({ horizon })),
  csvUrl: (id, horizon) => "/api" + sp(id) + "/forecasts.csv" + q({ horizon }),
  series: (id, store, product, horizon) => request("GET", sp(id) + "/series" + q({ store, product, horizon })),
  simulate: (id, body) => request("POST", sp(id) + "/simulate", body),
  performance: (id, run) => request("GET", sp(id) + "/performance" + q({ run })),
  quality: (id) => request("GET", sp(id) + "/quality"),
  setExclusions: (id, keys) => request("PUT", sp(id) + "/exclusions", { keys }),
  setUnreliable: (id, apply) => request("PUT", sp(id) + "/unreliable", { apply }),
  train: (id) => request("POST", sp(id) + "/train"),
  job: (id) => request("GET", sp(id) + "/job"),
  importData: (id, body) => request("POST", sp(id) + "/import", body),

  assemble: (id, body) => request("POST", sp(id) + "/assemble", body),

  /** Dépôt d'un ou plusieurs fichiers (`[{file, path}]`) ; `onProgress(fraction)` pendant l'envoi. */
  uploadMany(id, items, onProgress) { return this.upload(id, items, onProgress); },

  /** Dépôt : un CSV seul (`file`) ou une liste `[{file, path}]` (dossier, ZIP, Excel, plusieurs fichiers). */
  upload(id, file, onProgress) {
    return new Promise((resolve, reject) => {
      const x = new XMLHttpRequest();
      x.open("POST", "/api" + sp(id) + "/upload");
      x.upload.onprogress = (e) => e.lengthComputable && onProgress?.(e.loaded / e.total);
      x.onload = () => {
        let d = null;
        try { d = JSON.parse(x.responseText); } catch { /* */ }
        if (x.status >= 200 && x.status < 300) resolve(d);
        else reject(new ApiError(x.status, d?.detail || x.statusText || "Échec du dépôt"));
      };
      x.onerror = () => reject(new ApiError(0, "Connexion interrompue pendant le dépôt."));
      const f = new FormData();
      if (Array.isArray(file)) file.forEach((it) => f.append("files", it.file, it.path || it.file.name));
      else f.append("file", file);
      x.send(f);
    });
  },
};
